#include "lduMatrix.H"
#include "addToRunTimeSelectionTable.H"
#include "Pstream.H"
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace Foam {
namespace {
struct Bridge {
    int fd=-1;
    std::vector<int> rows, cols;
    std::vector<double> coeffs;
    ~Bridge() { if(fd>=0) ::close(fd); }
    void io(void *p,size_t size,bool out=false) {
        char *b=static_cast<char*>(p);
        while(size) {
            ssize_t n=out?::send(fd,b,size,MSG_NOSIGNAL) : ::recv(fd,b,size,0);
            if(n<=0) throw std::runtime_error("AMGX TCP transport failed");
            b+=n;size-=n;
        }
    }
    void connect() {
        if(fd>=0)return;
        fd=::socket(AF_INET,SOCK_STREAM,0);
        sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(19070);
        const char *host=std::getenv("AMGX_HOST"); if(!host)host="127.0.0.1";
        if(::inet_pton(AF_INET,host,&a.sin_addr)!=1 || ::connect(fd,(sockaddr*)&a,sizeof(a)))
            throw std::runtime_error("Cannot connect to Windows AMGX daemon");
        int one=1;::setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));
        timeval timeout{300,0};::setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        ::setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
    }
};
Bridge bridge; // icoFoam recreates solver objects: connection and hierarchy persist.
}
class amgxFoamSolver : public lduMatrix::solver {
public:
    TypeName("AMGX");
    amgxFoamSolver(const word& name,const lduMatrix& matrix,
      const FieldField<Field,scalar>& bou,const FieldField<Field,scalar>& internal,
      const lduInterfaceFieldPtrsList& interfaces,const dictionary& controls)
    : lduMatrix::solver(name,matrix,bou,internal,interfaces,controls) {}
    virtual solverPerformance solve(scalarField& psi,const scalarField& source,const direction cmpt=0) const {
        if(Pstream::parRun() || sizeof(scalar)!=8 || sizeof(label)!=4)
            FatalErrorInFunction<<"AMGX bridge requires serial DP/Int32"<<exit(FatalError);
        forAll(interfaces_,i) if(interfaces_.set(i))
            FatalErrorInFunction<<"Coupled boundaries unsupported by serial CSR bridge"<<exit(FatalError);
        solverPerformance perf(typeName,fieldName_);
        scalarField Apsi(psi.size()),tmp(psi.size());
        matrix_.Amul(Apsi,psi,interfaceBouCoeffs_,interfaces_,cmpt);
        const scalar scale=normFactor(psi,source,Apsi,tmp);
        perf.initialResidual()=gSumMag(source-Apsi)/scale;
        perf.finalResidual()=perf.initialResidual();
        // Keep a pressure call in the trace even for an already converged RHS.
        const label n=psi.size(); const labelUList& lo=matrix_.lduAddr().lowerAddr();
        const labelUList& up=matrix_.lduAddr().upperAddr();
        std::vector<int> row(n+1,0);
        for(label i=0;i<n;++i)row[i+1]=1;
        forAll(lo,f){++row[lo[f]+1];++row[up[f]+1];}
        for(label i=0;i<n;++i)row[i+1]+=row[i];
        std::vector<std::pair<int,double>> entries(row[n]);std::vector<int> pos(row);
        for(label i=0;i<n;++i)entries[pos[i]++]={i,matrix_.diag()[i]};
        forAll(lo,f) {
            entries[pos[lo[f]]++]={up[f],matrix_.upper()[f]};
            entries[pos[up[f]]++]={lo[f],matrix_.lower()[f]};
        }
        for(label i=0;i<n;++i)std::sort(entries.begin()+row[i],entries.begin()+row[i+1]);
        std::vector<int> col(row[n]);std::vector<double> val(row[n]),b(n),x(n);
        for(size_t i=0;i<val.size();++i){col[i]=entries[i].first;val[i]=entries[i].second;}
        for(label i=0;i<n;++i){b[i]=source[i]/scale;x[i]=psi[i]/scale;}
        const bool init=(row!=bridge.rows || col!=bridge.cols);
        const bool changed=!init && val!=bridge.coeffs;
        uint32_t h[6]={0x414d4758,1,init?1u:2u,uint32_t(n),uint32_t(val.size()),changed?1u:0u};
        const auto start=std::chrono::steady_clock::now();
        try {
            bridge.connect();bridge.io(h,sizeof(h),true);
            if(init){bridge.io(row.data(),row.size()*4,true);bridge.io(col.data(),col.size()*4,true);}
            if(init || changed)bridge.io(val.data(),val.size()*8,true);
            bridge.io(b.data(),b.size()*8,true);bridge.io(x.data(),x.size()*8,true);
            int reply[3];double timing[4];bridge.io(reply,sizeof(reply));bridge.io(timing,sizeof(timing));
            bridge.io(x.data(),x.size()*8);
            if(reply[0]!=0)throw std::runtime_error("AMGX solver did not converge, status="+std::to_string(reply[0]));
            perf.nIterations()=reply[1];
            for(label i=0;i<n;++i)psi[i]=x[i]*scale;
            matrix_.Amul(Apsi,psi,interfaceBouCoeffs_,interfaces_,cmpt);
            perf.finalResidual()=gSumMag(source-Apsi)/scale;
            perf.checkConvergence(tolerance_,relTol_);
            if(!perf.converged())throw std::runtime_error("AMGX solution fails OpenFOAM normalized residual tolerance");
            bridge.rows.swap(row);bridge.cols.swap(col);bridge.coeffs.swap(val);
            double total=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            Info<<"AMGX_BRIDGE action="<<reply[2]<<" upload_ms="<<timing[0]<<" setup_ms="<<timing[1]
                <<" solve_ms="<<timing[2]<<" bridge_ms="<<total<<" normalized_residual="<<perf.finalResidual()<<endl;
        } catch(const std::exception& e) { FatalErrorInFunction<<e.what()<<exit(FatalError); }
        return perf;
    }
};
defineTypeNameAndDebug(amgxFoamSolver,0);
lduMatrix::solver::addsymMatrixConstructorToTable<amgxFoamSolver> addAMGXSym;
}
