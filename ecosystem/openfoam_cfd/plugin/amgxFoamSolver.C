#include "lduMatrix.H"
#include "addToRunTimeSelectionTable.H"
#include "Pstream.H"
#include <amgx_c.h>
#include <dlfcn.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace Foam {
namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
void check(AMGX_RC rc, const char* operation) {
    if (rc != AMGX_RC_OK) throw std::runtime_error(std::string(operation)+" returned "+std::to_string(int(rc)));
}
std::string environment(const char* key) {
    const char* value=std::getenv(key);
    return value ? value : "";
}
std::string jsonString(const std::string& value) {
    std::string out="\"";
    for (char c : value) {
        if (c=='"' || c=='\\') out+='\\';
        if (c=='\n') out+="\\n"; else out+=c;
    }
    return out+'"';
}
std::ofstream traceFile(const char* variable, const char* header) {
    const std::string path=environment(variable);
    if (path.empty()) throw std::runtime_error(std::string("Set ")+variable+" to a writable trace file");
    std::ofstream stream(path.c_str());
    if (!stream) throw std::runtime_error("Cannot open "+path);
    stream<<std::setprecision(17)<<header<<'\n';
    return stream;
}

struct Context {
    AMGX_config_handle config=nullptr;
    AMGX_resources_handle resources=nullptr;
    AMGX_matrix_handle matrix=nullptr;
    AMGX_vector_handle rhs=nullptr, solution=nullptr;
    AMGX_solver_handle solver=nullptr;
    bool initialized=false;
    unsigned calls=0, resourceCreations=0;
    double tolerance=-1;
    std::string configPath, libraryPath;
    void* library=nullptr;
    int (*synchronize)()=nullptr;
    std::vector<int> rows, columns, diagonalSlots, upperSlots, lowerSlots;
    std::vector<label> lowerAddress, upperAddress;
    std::vector<double> coefficients, previousCoefficients, b, x;
    std::ofstream trace;

    explicit Context(const std::string& path) : configPath(path) {
        try {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<void*>(&AMGX_initialize), &info) || !info.dli_fname)
                throw std::runtime_error("Cannot identify the linked AMGX library");
            libraryPath=info.dli_fname;
            library=dlopen(libraryPath.c_str(),RTLD_NOW|RTLD_NOLOAD);
            if (!library) throw std::runtime_error(dlerror());
            synchronize=reinterpret_cast<int(*)()>(dlsym(library,"hipDeviceSynchronize"));
            if (!synchronize) throw std::runtime_error("Linked AMGX requires an accessible native HIP runtime");
            check(AMGX_initialize(),"AMGX_initialize"); initialized=true;
            check(AMGX_config_create_from_file(&config,path.c_str()),"config_create_from_file");
            check(AMGX_resources_create_simple(&resources,config),"resources_create_simple"); ++resourceCreations;
            check(AMGX_matrix_create(&matrix,resources,AMGX_mode_dDDI),"matrix_create");
            check(AMGX_vector_create(&rhs,resources,AMGX_mode_dDDI),"vector_create rhs");
            check(AMGX_vector_create(&solution,resources,AMGX_mode_dDDI),"vector_create solution");
            trace=traceFile("AMGX_FOAM_TIMINGS","call,pid,n,nnz,action,csr_ms,upload_ms,setup_ms,solve_ms,download_ms,verify_ms,total_ms,iterations,status,initial_residual,final_residual,norm_factor");
            Info<<"AMGX_NATIVE initialized pid="<<::getpid()<<" library="<<libraryPath<<endl;
        } catch (...) { close(); throw; }
    }
    void sync() {
        const int rc=synchronize();
        if (rc) throw std::runtime_error("hipDeviceSynchronize returned "+std::to_string(rc));
    }
    bool setTolerance(double target) {
        if (solver && tolerance==target) return false;
        if (solver) { check(AMGX_solver_destroy(solver),"solver_destroy"); solver=nullptr; }
        std::ostringstream parameters;
        parameters<<std::setprecision(17)<<"config_version=2, main:norm=L1, main:convergence=ABSOLUTE, main:monitor_residual=1, main:tolerance="<<target;
        check(AMGX_config_add_parameters(&config,parameters.str().c_str()),"config_add_parameters");
        check(AMGX_solver_create(&solver,resources,AMGX_mode_dDDI,config),"solver_create");
        tolerance=target;
        return true;
    }
    bool samePattern(const labelUList& lo,const labelUList& up,label n) const {
        return rows.size()==size_t(n+1) && lowerAddress.size()==size_t(lo.size())
            && upperAddress.size()==size_t(up.size())
            && std::equal(lowerAddress.begin(),lowerAddress.end(),lo.begin())
            && std::equal(upperAddress.begin(),upperAddress.end(),up.begin());
    }
    void pattern(const labelUList& lo,const labelUList& up,label n) {
        const long long nnz=static_cast<long long>(n)+2LL*lo.size();
        if (n<=0 || nnz>std::numeric_limits<int>::max()) throw std::runtime_error("CSR exceeds nonempty Int32 range");
        rows.assign(n+1,0);
        for (label i=0;i<n;++i) rows[i+1]=1;
        forAll(lo,f) {
            if (lo[f]<0 || up[f]<0 || lo[f]>=n || up[f]>=n || lo[f]==up[f])
                throw std::runtime_error("Invalid LDU face addressing");
            ++rows[lo[f]+1]; ++rows[up[f]+1];
        }
        for (label i=0;i<n;++i) rows[i+1]+=rows[i];
        struct Entry { int column,index,kind; };
        std::vector<Entry> entries(rows[n]);
        std::vector<int> next(rows);
        for (label i=0;i<n;++i) entries[next[i]++]={i,i,0};
        forAll(lo,f) {
            entries[next[lo[f]]++]={up[f],f,1};
            entries[next[up[f]]++]={lo[f],f,2};
        }
        columns.resize(rows[n]); diagonalSlots.resize(n); upperSlots.resize(lo.size()); lowerSlots.resize(lo.size());
        for (label i=0;i<n;++i) {
            std::sort(entries.begin()+rows[i],entries.begin()+rows[i+1],[](const Entry& a,const Entry& b){return a.column<b.column;});
            for (int j=rows[i];j<rows[i+1];++j) {
                const Entry& e=entries[j]; columns[j]=e.column;
                if (j>rows[i] && columns[j-1]==e.column) throw std::runtime_error("Duplicate LDU neighbour in CSR row");
                if (e.kind==0) diagonalSlots[e.index]=j;
                else if (e.kind==1) upperSlots[e.index]=j;
                else lowerSlots[e.index]=j;
            }
        }
        lowerAddress.assign(lo.begin(),lo.end()); upperAddress.assign(up.begin(),up.end());
        coefficients.resize(rows[n]); b.resize(n); x.resize(n);
    }
    void values(const lduMatrix& a) {
        const scalarField& diag=a.diag();
        const scalarField& upper=a.upper();
        const scalarField& lower=a.lower();
        forAll(diag,i) coefficients[diagonalSlots[i]]=diag[i];
        forAll(upper,f) coefficients[upperSlots[f]]=upper[f];
        forAll(lower,f) coefficients[lowerSlots[f]]=lower[f];
        for (double v:coefficients) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite matrix coefficient");
    }
    void close() noexcept {
        if (!initialized) { if(library) dlclose(library); library=nullptr; return; }
        unsigned errors=0;
        auto release=[&errors](AMGX_RC rc,const char* name) {
            if (rc!=AMGX_RC_OK) { ++errors; std::cerr<<name<<" failed: "<<int(rc)<<std::endl; }
        };
        if (solver) release(AMGX_solver_destroy(solver),"solver_destroy");
        if (solution) release(AMGX_vector_destroy(solution),"vector_destroy solution");
        if (rhs) release(AMGX_vector_destroy(rhs),"vector_destroy rhs");
        if (matrix) release(AMGX_matrix_destroy(matrix),"matrix_destroy");
        if (resources) release(AMGX_resources_destroy(resources),"resources_destroy");
        if (config) release(AMGX_config_destroy(config),"config_destroy");
        release(AMGX_finalize(),"AMGX_finalize"); initialized=false;
        const std::string path=environment("AMGX_FOAM_LIFECYCLE");
        if (!path.empty()) {
            std::ofstream out(path.c_str());
            out<<"{\"execution\":\"in_process\",\"pid\":"<<::getpid()<<",\"initializations\":1,\"resource_creations\":"<<resourceCreations<<",\"finalizations\":1,\"solve_calls\":"<<calls<<",\"cleanup_errors\":"<<errors<<",\"library\":"<<jsonString(libraryPath)<<"}\n";
            if (!out) std::cerr<<"Cannot write AMGX lifecycle file "<<path<<std::endl;
        }
        if (library) { dlclose(library); }
        library=nullptr;
    }
    ~Context() { close(); }
};
Context& context(const std::string& path) {
    static Context instance(path);
    if (path!=instance.configPath) throw std::runtime_error("AMGX configuration cannot change within one process");
    return instance;
}
}

class amgxFoamSolver : public lduMatrix::solver {
public:
    TypeName("AMGX");
    amgxFoamSolver(const word& name,const lduMatrix& matrix,
        const FieldField<Field,scalar>& bou,const FieldField<Field,scalar>& internal,
        const lduInterfaceFieldPtrsList& interfaces,const dictionary& controls)
    : lduMatrix::solver(name,matrix,bou,internal,interfaces,controls) {}
    virtual solverPerformance solve(scalarField& psi,const scalarField& source,const direction cmpt=0) const {
        if (Pstream::parRun() || sizeof(scalar)!=8 || sizeof(label)!=4)
            FatalErrorInFunction<<"AMGX requires serial DP/Int32"<<exit(FatalError);
        forAll(interfaces_,i) if (interfaces_.set(i))
            FatalErrorInFunction<<"Coupled boundaries are not supported"<<exit(FatalError);
        try {
            const auto begin=Clock::now();
            solverPerformance perf(typeName,fieldName_);
            scalarField Apsi(psi.size()),tmp(psi.size());
            matrix_.Amul(Apsi,psi,interfaceBouCoeffs_,interfaces_,cmpt);
            const scalar scale=normFactor(psi,source,Apsi,tmp);
            if (!(scale>0) || !std::isfinite(scale)) throw std::runtime_error("Invalid OpenFOAM normFactor");
            perf.initialResidual()=gSumMag(source-Apsi)/scale;
            const double target=std::max(double(tolerance_),double(relTol_)*perf.initialResidual());
            if (!(target>0)) throw std::runtime_error("A positive pressure tolerance is required");
            std::string path=environment("AMGX_FOAM_CONFIG");
            const fileName configPath=controlDict_.lookupOrDefault<fileName>("amgxConfig",fileName(path));
            if (configPath.empty()) throw std::runtime_error("Set AMGX_FOAM_CONFIG or amgxConfig");
            Context& ctx=context(configPath.c_str());
            const bool newSolver=ctx.setTolerance(target);
            const label n=psi.size();
            const labelUList& lo=matrix_.lduAddr().lowerAddr();
            const labelUList& up=matrix_.lduAddr().upperAddr();
            const bool structureChanged=!ctx.samePattern(lo,up,n);
            if (structureChanged) ctx.pattern(lo,up,n);
            ctx.values(matrix_);
            const bool changed=structureChanged || ctx.coefficients!=ctx.previousCoefficients;
            for (label i=0;i<n;++i) {
                ctx.b[i]=source[i]/scale; ctx.x[i]=psi[i]/scale;
                if (!std::isfinite(ctx.b[i]) || !std::isfinite(ctx.x[i])) throw std::runtime_error("Nonfinite pressure vector");
            }
            ctx.sync();
            const double csrMs=milliseconds(begin);
            auto start=Clock::now();
            if (structureChanged) check(AMGX_matrix_upload_all(ctx.matrix,n,ctx.coefficients.size(),1,1,ctx.rows.data(),ctx.columns.data(),ctx.coefficients.data(),nullptr),"matrix_upload_all");
            else if (changed) check(AMGX_matrix_replace_coefficients(ctx.matrix,n,ctx.coefficients.size(),ctx.coefficients.data(),nullptr),"matrix_replace_coefficients");
            check(AMGX_vector_upload(ctx.rhs,n,1,ctx.b.data()),"vector_upload rhs");
            check(AMGX_vector_upload(ctx.solution,n,1,ctx.x.data()),"vector_upload solution");
            ctx.sync(); const double uploadMs=milliseconds(start);
            start=Clock::now();
            std::string action="rhs_only";
            if (structureChanged || newSolver) { check(AMGX_solver_setup(ctx.solver,ctx.matrix),"solver_setup"); action="setup"; }
            else if (changed) { check(AMGX_solver_resetup(ctx.solver,ctx.matrix),"solver_resetup"); action="resetup"; }
            ctx.sync(); const double setupMs=milliseconds(start);
            start=Clock::now();
            ++ctx.calls;
            check(AMGX_solver_solve(ctx.solver,ctx.rhs,ctx.solution),"solver_solve");
            ctx.sync(); const double solveMs=milliseconds(start);
            AMGX_SOLVE_STATUS status=AMGX_SOLVE_FAILED;
            int iterations=0;
            check(AMGX_solver_get_status(ctx.solver,&status),"solver_get_status");
            check(AMGX_solver_get_iterations_number(ctx.solver,&iterations),"solver_get_iterations_number");
            if (status!=AMGX_SOLVE_SUCCESS) throw std::runtime_error("AMGX did not converge: "+std::to_string(int(status)));
            start=Clock::now();
            check(AMGX_vector_download(ctx.solution,ctx.x.data()),"vector_download");
            ctx.sync(); const double downloadMs=milliseconds(start);
            start=Clock::now();
            for (label i=0;i<n;++i) psi[i]=ctx.x[i]*scale;
            matrix_.Amul(Apsi,psi,interfaceBouCoeffs_,interfaces_,cmpt);
            perf.finalResidual()=gSumMag(source-Apsi)/scale;
            perf.nIterations()=iterations;
            perf.checkConvergence(tolerance_,relTol_);
            if (!std::isfinite(perf.finalResidual()) || !perf.converged()) throw std::runtime_error("AMGX failed true OpenFOAM normalized L1 residual check");
            const double verifyMs=milliseconds(start);
            if (changed) ctx.previousCoefficients=ctx.coefficients;
            const double totalMs=milliseconds(begin);
            ctx.trace<<ctx.calls<<','<<::getpid()<<','<<n<<','<<ctx.columns.size()<<','<<action<<','<<csrMs<<','<<uploadMs<<','<<setupMs<<','<<solveMs<<','<<downloadMs<<','<<verifyMs<<','<<totalMs<<','<<iterations<<','<<int(status)<<','<<perf.initialResidual()<<','<<perf.finalResidual()<<','<<scale<<'\n';
            ctx.trace.flush();
            if (!ctx.trace) throw std::runtime_error("Cannot write pressure timings");
            Info<<"AMGX_NATIVE action="<<action<<" solve_ms="<<solveMs<<" total_ms="<<totalMs<<endl;
            return perf;
        } catch (const std::exception& e) { FatalErrorInFunction<<e.what()<<exit(FatalError); }
        return solverPerformance(typeName,fieldName_);
    }
};

// Timing only: the delegate is the distribution's unchanged native GAMG solver.
class timedGAMG : public lduMatrix::solver {
    autoPtr<lduMatrix::solver> native_;
    double setupMs_;
public:
    TypeName("timedGAMG");
    timedGAMG(const word& name,const lduMatrix& matrix,
        const FieldField<Field,scalar>& bou,const FieldField<Field,scalar>& internal,
        const lduInterfaceFieldPtrsList& interfaces,const dictionary& controls)
    : lduMatrix::solver(name,matrix,bou,internal,interfaces,controls),native_(nullptr),setupMs_(0) {
        dictionary nativeControls(controls); nativeControls.set("solver",word("GAMG"));
        const auto begin=Clock::now();
        native_.reset(lduMatrix::solver::New(name,matrix,bou,internal,interfaces,nativeControls).ptr());
        setupMs_=milliseconds(begin);
    }
    virtual solverPerformance solve(scalarField& psi,const scalarField& source,const direction cmpt=0) const {
        static std::ofstream trace=traceFile("FOAM_CPU_TIMINGS","call,pid,n,setup_ms,solve_ms,total_ms,iterations,initial_residual,final_residual");
        static unsigned calls=0;
        const auto begin=Clock::now();
        solverPerformance perf=native_->solve(psi,source,cmpt);
        const double solveMs=milliseconds(begin);
        trace<<++calls<<','<<::getpid()<<','<<psi.size()<<','<<setupMs_<<','<<solveMs<<','<<setupMs_+solveMs<<','<<perf.nIterations()<<','<<perf.initialResidual()<<','<<perf.finalResidual()<<'\n';
        trace.flush();
        if (!trace) FatalErrorInFunction<<"Cannot write native GAMG timings"<<exit(FatalError);
        return perf;
    }
};
defineTypeNameAndDebug(amgxFoamSolver,0);
defineTypeNameAndDebug(timedGAMG,0);
lduMatrix::solver::addsymMatrixConstructorToTable<amgxFoamSolver> addAMGXSym;
lduMatrix::solver::addasymMatrixConstructorToTable<amgxFoamSolver> addAMGXAsym;
lduMatrix::solver::addsymMatrixConstructorToTable<timedGAMG> addTimedGAMG;
}
