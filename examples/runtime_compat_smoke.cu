// SPDX-License-Identifier: BSD-3-Clause
// Standalone runtime/warp regression, independent of the AMGX library build:
// nvcc -std=c++17 -DTHRUST_CUB_WRAPPED_NAMESPACE=amgx -Iinclude examples/runtime_compat_smoke.cu -o runtime_compat_smoke
// hipcc -std=c++17 --offload-arch=gfx1201 -DTHRUST_CUB_WRAPPED_NAMESPACE=amgx -Iinclude examples/runtime_compat_smoke.cu -o runtime_compat_smoke
#include "amgx_hip_compat.h"
#ifndef AMGX_USE_HIP
#include <cuda_runtime.h>
#endif
#include "sm_utils.inl"
#include <cusp/detail/device/texture.h>
#include <matrix_coloring/coloring_utils.h>
#include <climits>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void runtime_compat_test(int *errors, const float *values)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int base = tid & ~31;
    const int active = min(32, static_cast<int>(blockDim.x) - base);
    const unsigned int active_mask = 0xffffffffu >> (32 - active);
#define EXPECT(condition) do { if (!(condition)) atomicAdd(errors, 1); } while (0)
    EXPECT(utils::lane_id() == lane);
    EXPECT(utils::warp_id() == tid / 32);
    EXPECT(static_cast<unsigned>(utils::lane_mask_lt()) == ((1u << lane) - 1));
    EXPECT(utils::activemask() == active_mask);
    EXPECT(utils::ballot((tid & 1) == 0) == (0x55555555u & active_mask));
    EXPECT(utils::ballot(1, active_mask) == active_mask);
    EXPECT(utils::any(tid < 32) == (base == 0));
    EXPECT(utils::all(tid >= 32) == (base != 0));
    EXPECT(utils::all(1) == 1);
    EXPECT(utils::all(0) == 0);
    EXPECT(amgx::subwarp<32>::mask() == 0xffffffffu);

    const int inputs[] = {0, 1, -1, INT_MIN, INT_MAX, 0x40000000};
    for (int value : inputs)
    {
        int expected = -1;
        for (int bit = 0; bit < 32; ++bit)
            if (static_cast<unsigned>(value) & (1u << bit)) expected = bit;
        EXPECT(utils::bfind(value) == expected);
        const int counts[] = {0, 1, 31, 32, 33, 255, 256, 257, -1};
        for (int count : counts)
        {
            const unsigned bits = static_cast<unsigned>(count) & 255u;
            const unsigned mask = bits >= 32 ? ~0u : ((1u << bits) - 1u);
            EXPECT(static_cast<unsigned>(utils::bfe(value, count)) == (static_cast<unsigned>(value) & mask));
        }
    }
    const unsigned long long wide[] = {0ull, 1ull, 1ull << 63, ~0ull};
    for (auto value : wide)
    {
        int expected = -1;
        for (int bit = 0; bit < 64; ++bit)
            if (value & (1ull << bit)) expected = bit;
        EXPECT(utils::bfind(value) == expected);
    }

    EXPECT(utils::Ld<utils::LD_CG>::load(values + tid) == tid);
    EXPECT(utils::Ld<utils::LD_CA>::load(values + tid) == tid);
    EXPECT(utils::Ld<utils::LD_NC>::load(values + tid) == tid);
    EXPECT(fetch_x<true>(tid, values) == tid);
    if (active == 32)
    {
        EXPECT(utils::shfl(tid, 0) == base);
        EXPECT(utils::shfl(tid, 0, 16) == (tid & ~15));
        EXPECT(utils::shfl_xor(tid, 1) == (tid ^ 1));
        EXPECT(utils::shfl_down(tid, 1) == (lane == 31 ? tid : tid + 1));
        EXPECT(utils::shfl_up(tid, 1) == (lane == 0 ? tid : tid - 1));
        const cuComplex z = make_cuComplex(tid, -tid);
        const cuDoubleComplex zz = make_cuDoubleComplex(tid, -tid);
        EXPECT(cuCrealf(utils::shfl(z, 0)) == base);
        EXPECT(cuCrealf(utils::shfl_xor(z, 1)) == (tid ^ 1));
        EXPECT(cuCrealf(utils::shfl_up(z, 1)) == (lane == 0 ? tid : tid - 1));
        EXPECT(cuCrealf(utils::shfl_down(z, 1)) == (lane == 31 ? tid : tid + 1));
        // Non-default width/mask catches the old complex argument-order bug.
        const unsigned mask16 = lane < 16 ? 0xffffu : 0xffff0000u;
        EXPECT(cuCreal(utils::shfl(zz, 0, 16, mask16)) == (tid & ~15));
        EXPECT(cuCreal(utils::shfl_xor(zz, 1, 16, mask16)) == (tid ^ 1));
        EXPECT(cuCreal(utils::shfl_up(zz, 1)) == (lane == 0 ? tid : tid - 1));
        EXPECT(cuCreal(utils::shfl_down(zz, 1)) == (lane == 31 ? tid : tid + 1));
    }
    utils::syncwarp(active_mask);
#undef EXPECT
}

int main()
{
    cudaDeviceProp properties;
    int device;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&properties, device));
    // 128 floats + one error counter: 516 bytes of device storage.
    float values[128];
    for (int i = 0; i < 128; ++i) values[i] = static_cast<float>(i);
    float *device_values;
    int *device_errors;
    cudaStream_t stream;
    cudaEvent_t done;
    check(cudaStreamCreate(&stream));
    check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    check(cudaMalloc(&device_values, sizeof(values)));
    check(cudaMalloc(&device_errors, sizeof(int)));
    check(cudaMemcpyAsync(device_values, values, sizeof(values), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(device_errors, 0, sizeof(int), stream));
#ifdef AMGX_USE_HIP
    bind_x(device_values);
#endif
    runtime_compat_test<<<1, 128, 0, stream>>>(device_errors, device_values);
    check(cudaGetLastError());
    runtime_compat_test<<<1, 65, 0, stream>>>(device_errors, device_values);
    check(cudaGetLastError());
    check(cudaEventRecord(done, stream));
    check(cudaEventSynchronize(done));
    int errors;
    check(cudaMemcpy(&errors, device_errors, sizeof(int), cudaMemcpyDeviceToHost));
#ifdef AMGX_USE_HIP
    unbind_x(device_values);
#endif
    check(cudaFree(device_errors));
    check(cudaFree(device_values));
    check(cudaEventDestroy(done));
    check(cudaStreamDestroy(stream));
    std::printf("runtime compatibility: %d failures (128 + 65 threads, native warp %d)\n", errors, properties.warpSize);
    return errors == 0 ? 0 : 1;
}
