#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <hip/hip_runtime_api.h>
#include <amgx_c.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
static void ck(AMGX_RC e) { if(e!=AMGX_RC_OK) throw std::runtime_error("AMGX error "+std::to_string(int(e))); }
static void syncgpu() { auto e=hipDeviceSynchronize(); if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static bool transfer(SOCKET s,void *p,size_t n,bool out) {
    char *b=static_cast<char*>(p);
    while(n) { int k=out?send(s,b,int(std::min(n,size_t(1<<26))),0):recv(s,b,int(std::min(n,size_t(1<<26))),0); if(k<=0)return false; b+=k;n-=k; }
    return true;
}
static void io(SOCKET s,void *p,size_t n,bool out=false) { if(!transfer(s,p,n,out))throw std::runtime_error("socket closed"); }
static void quiet(const char*,int) {}
int main(int argc,char **argv) {
    const char *bindip=argc>1?argv[1]:"127.0.0.1";
    WSADATA w; if(WSAStartup(MAKEWORD(2,2),&w))return 1;
    SOCKET listener=INVALID_SOCKET,peer=INVALID_SOCKET;
    AMGX_config_handle cfg=nullptr; AMGX_resources_handle res=nullptr;
    AMGX_matrix_handle A=nullptr; AMGX_vector_handle b=nullptr,x=nullptr; AMGX_solver_handle solver=nullptr;
    bool initialized=false; int exitCode=0;
    try {
        hipDeviceProp_t props{};
        if(hipGetDeviceProperties(&props,0)!=hipSuccess)throw std::runtime_error("Cannot query HIP GPU");
        std::printf("HIP GPU: %s (%s)\n",props.name,props.gcnArchName);
        ck(AMGX_initialize());initialized=true; ck(AMGX_register_print_callback(quiet));
        ck(AMGX_config_create_from_file(&cfg,"amgx.json"));
        ck(AMGX_resources_create_simple(&res,cfg));
        ck(AMGX_matrix_create(&A,res,AMGX_mode_dDDI));
        ck(AMGX_vector_create(&b,res,AMGX_mode_dDDI));ck(AMGX_vector_create(&x,res,AMGX_mode_dDDI));
        ck(AMGX_solver_create(&solver,res,AMGX_mode_dDDI,cfg));
        listener=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(19070);
        if(inet_pton(AF_INET,bindip,&addr.sin_addr)!=1 || bind(listener,(sockaddr*)&addr,sizeof(addr)) || listen(listener,4))throw std::runtime_error("bind/listen failed");
        std::ofstream log("gpu_timings.csv"); log<<"call,action,n,nnz,iterations,upload_ms,setup_ms,solve_ms,residual_l1,status\n";
        std::printf("READY %s:19070\n",bindip);std::fflush(stdout);
        bool running=true,have=false; unsigned call=0;int oldn=0,oldnnz=0;
        std::vector<int> row,col;std::vector<double> values,rhs,sol;
        while(running) {
            peer=accept(listener,nullptr,nullptr);if(peer==INVALID_SOCKET)throw std::runtime_error("accept failed");
            int one=1;setsockopt(peer,IPPROTO_TCP,TCP_NODELAY,(char*)&one,sizeof(one));
            unsigned h[6];
            while(transfer(peer,h,sizeof(h),false)) {
                if(h[0]!=0x414d4758 || h[1]!=1)throw std::runtime_error("protocol mismatch");
                if(h[2]==3) { int ok=0;io(peer,&ok,4,true);running=false;break; }
                if(h[2]==4) { int ok=0;io(peer,&ok,4,true);continue; }
                int n=int(h[3]),nnz=int(h[4]);
                if(n<=0 || n>2000000 || nnz<n || nnz>16000000 || (h[2]!=1 && h[2]!=2))throw std::runtime_error("invalid request bounds");
                bool init=h[2]==1,changed=h[5]!=0;
                if(!init && (!have || n!=oldn || nnz!=oldnnz))throw std::runtime_error("update without matching matrix");
                row.resize(n+1);col.resize(nnz);values.resize(nnz);rhs.resize(n);sol.resize(n);
                if(init) {io(peer,row.data(),row.size()*4);io(peer,col.data(),col.size()*4);}
                if(init || changed)io(peer,values.data(),values.size()*8);
                io(peer,rhs.data(),rhs.size()*8);io(peer,sol.data(),sol.size()*8);
                auto t=Clock::now();
                if(init)ck(AMGX_matrix_upload_all(A,n,nnz,1,1,row.data(),col.data(),values.data(),nullptr));
                else if(changed)ck(AMGX_matrix_replace_coefficients(A,n,nnz,values.data(),nullptr));
                ck(AMGX_vector_upload(b,n,1,rhs.data()));ck(AMGX_vector_upload(x,n,1,sol.data()));syncgpu();
                double upload=ms(t),setup=0;t=Clock::now();
                if(init)ck(AMGX_solver_setup(solver,A));
                else if(changed)ck(AMGX_solver_resetup(solver,A));
                syncgpu();if(init || changed)setup=ms(t);
                t=Clock::now();ck(AMGX_solver_solve(solver,b,x));syncgpu();double solve=ms(t);
                AMGX_SOLVE_STATUS status;int iterations=0;
                ck(AMGX_solver_get_status(solver,&status));ck(AMGX_solver_get_iterations_number(solver,&iterations));
                double residual=0;ck(AMGX_solver_get_iteration_residual(solver,iterations,0,&residual));
                ck(AMGX_vector_download(x,sol.data()));
                int reply[3]={int(status),iterations,init?1:(changed?2:0)};double timings[4]={upload,setup,solve,residual};
                io(peer,reply,sizeof(reply),true);io(peer,timings,sizeof(timings),true);io(peer,sol.data(),sol.size()*8,true);
                log<<++call<<','<<reply[2]<<','<<n<<','<<nnz<<','<<iterations<<','<<upload<<','<<setup<<','<<solve<<','<<residual<<','<<int(status)<<'\n';log.flush();
                have=true;oldn=n;oldnnz=nnz;
            }
            closesocket(peer);peer=INVALID_SOCKET;
        }
    } catch(const std::exception &e) { std::fprintf(stderr,"FATAL: %s\n",e.what());exitCode=1; }
    if(peer!=INVALID_SOCKET)closesocket(peer);if(listener!=INVALID_SOCKET)closesocket(listener);
    if(solver)AMGX_solver_destroy(solver);if(x)AMGX_vector_destroy(x);if(b)AMGX_vector_destroy(b);
    if(A)AMGX_matrix_destroy(A);if(res)AMGX_resources_destroy(res);if(cfg)AMGX_config_destroy(cfg);
    if(initialized)AMGX_finalize();WSACleanup();return exitCode;
}
