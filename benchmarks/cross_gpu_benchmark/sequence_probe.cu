#include <error.h>
#include <thrust_wrapper.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <cstdio>
int main() {
    for (int n : {0, 1, 255, 256, 257, 1025}) {
        amgx::thrust::device_vector<int> values(n);
        thrust_wrapper::sequence<AMGX_device>(values.begin(), values.end(), 7);
        amgx::thrust::host_vector<int> result(values);
        for (int i=0;i<n;++i) if(result[i]!=i+7) return 1;
        thrust_wrapper::sequence<AMGX_device>(values.begin(), values.end());
        result=values;
        for (int i=0;i<n;++i) if(result[i]!=i) return 2;
    }
    std::puts("CUDA 13 sequence: empty, boundary lengths and nonzero starts passed");
}
