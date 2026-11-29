// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// This header may be included before any AMGX or vendor header, from C or C++.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(AMGX_USE_HIP)
#ifndef AMGX_USE_HIP
#define AMGX_USE_HIP 1
#endif
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <hip/library_types.h>
#include <hiprand/hiprand.h>
#include <stddef.h>
#include <hip/amd_detail/amd_hip_math_constants.h>

#ifdef __cplusplus
namespace thrust {}
namespace amgx { namespace thrust { using namespace ::thrust; } }
#endif

#if defined(__cplusplus) && defined(__HIPCC__)
#include <hipcub/hipcub.hpp>
// CUDA Thrust exposes CUB in the configured AMGX wrapper namespace.
namespace amgx { namespace cub = ::hipcub; }
#endif

#define CUDART_INF_F HIP_INF_F
#define CUDART_NAN_F HIP_NAN_F
#define CUDART_MIN_DENORM_F HIP_MIN_DENORM_F
#define CUDART_MAX_NORMAL_F HIP_MAX_NORMAL_F
#define CUDART_NEG_ZERO_F HIP_NEG_ZERO_F
#define CUDART_ZERO_F HIP_ZERO_F
#define CUDART_ONE_F HIP_ONE_F
#define CUDART_SQRT_HALF_F HIP_SQRT_HALF_F
#define CUDART_SQRT_HALF_HI_F HIP_SQRT_HALF_HI_F
#define CUDART_SQRT_HALF_LO_F HIP_SQRT_HALF_LO_F
#define CUDART_SQRT_TWO_F HIP_SQRT_TWO_F
#define CUDART_THIRD_F HIP_THIRD_F
#define CUDART_PIO4_F HIP_PIO4_F
#define CUDART_PIO2_F HIP_PIO2_F
#define CUDART_3PIO4_F HIP_3PIO4_F
#define CUDART_2_OVER_PI_F HIP_2_OVER_PI_F
#define CUDART_SQRT_2_OVER_PI_F HIP_SQRT_2_OVER_PI_F
#define CUDART_PI_F HIP_PI_F
#define CUDART_L2E_F HIP_L2E_F
#define CUDART_L2T_F HIP_L2T_F
#define CUDART_LG2_F HIP_LG2_F
#define CUDART_LGE_F HIP_LGE_F
#define CUDART_LN2_F HIP_LN2_F
#define CUDART_LNT_F HIP_LNT_F
#define CUDART_LNPI_F HIP_LNPI_F
#define CUDART_TWO_TO_M126_F HIP_TWO_TO_M126_F
#define CUDART_TWO_TO_126_F HIP_TWO_TO_126_F
#define CUDART_NORM_HUGE_F HIP_NORM_HUGE_F
#define CUDART_TWO_TO_23_F HIP_TWO_TO_23_F
#define CUDART_TWO_TO_24_F HIP_TWO_TO_24_F
#define CUDART_TWO_TO_31_F HIP_TWO_TO_31_F
#define CUDART_TWO_TO_32_F HIP_TWO_TO_32_F
#define CUDART_REMQUO_BITS_F HIP_REMQUO_BITS_F
#define CUDART_REMQUO_MASK_F HIP_REMQUO_MASK_F
#define CUDART_TRIG_PLOSS_F HIP_TRIG_PLOSS_F
#define CUDART_INF HIP_INF
#define CUDART_NAN HIP_NAN
#define CUDART_NEG_ZERO HIP_NEG_ZERO
#define CUDART_MIN_DENORM HIP_MIN_DENORM
#define CUDART_ZERO HIP_ZERO
#define CUDART_ONE HIP_ONE
#define CUDART_SQRT_TWO HIP_SQRT_TWO
#define CUDART_SQRT_HALF HIP_SQRT_HALF
#define CUDART_SQRT_HALF_HI HIP_SQRT_HALF_HI
#define CUDART_SQRT_HALF_LO HIP_SQRT_HALF_LO
#define CUDART_THIRD HIP_THIRD
#define CUDART_TWOTHIRD HIP_TWOTHIRD
#define CUDART_PIO4 HIP_PIO4
#define CUDART_PIO4_HI HIP_PIO4_HI
#define CUDART_PIO4_LO HIP_PIO4_LO
#define CUDART_PIO2 HIP_PIO2
#define CUDART_PIO2_HI HIP_PIO2_HI
#define CUDART_PIO2_LO HIP_PIO2_LO
#define CUDART_3PIO4 HIP_3PIO4
#define CUDART_2_OVER_PI HIP_2_OVER_PI
#define CUDART_PI HIP_PI
#define CUDART_PI_HI HIP_PI_HI
#define CUDART_PI_LO HIP_PI_LO
#define CUDART_SQRT_2PI HIP_SQRT_2PI
#define CUDART_SQRT_2PI_HI HIP_SQRT_2PI_HI
#define CUDART_SQRT_2PI_LO HIP_SQRT_2PI_LO
#define CUDART_SQRT_PIO2 HIP_SQRT_PIO2
#define CUDART_SQRT_PIO2_HI HIP_SQRT_PIO2_HI
#define CUDART_SQRT_PIO2_LO HIP_SQRT_PIO2_LO
#define CUDART_SQRT_2OPI HIP_SQRT_2OPI
#define CUDART_L2E HIP_L2E
#define CUDART_L2E_HI HIP_L2E_HI
#define CUDART_L2E_LO HIP_L2E_LO
#define CUDART_L2T HIP_L2T
#define CUDART_LG2 HIP_LG2
#define CUDART_LG2_HI HIP_LG2_HI
#define CUDART_LG2_LO HIP_LG2_LO
#define CUDART_LGE HIP_LGE
#define CUDART_LGE_HI HIP_LGE_HI
#define CUDART_LGE_LO HIP_LGE_LO
#define CUDART_LN2 HIP_LN2
#define CUDART_LN2_HI HIP_LN2_HI
#define CUDART_LN2_LO HIP_LN2_LO
#define CUDART_LNT HIP_LNT
#define CUDART_LNT_HI HIP_LNT_HI
#define CUDART_LNT_LO HIP_LNT_LO
#define CUDART_LNPI HIP_LNPI
#define CUDART_LN2_X_1024 HIP_LN2_X_1024
#define CUDART_LN2_X_1025 HIP_LN2_X_1025
#define CUDART_LN2_X_1075 HIP_LN2_X_1075
#define CUDART_LG2_X_1024 HIP_LG2_X_1024
#define CUDART_LG2_X_1075 HIP_LG2_X_1075
#define CUDART_TWO_TO_23 HIP_TWO_TO_23
#define CUDART_TWO_TO_52 HIP_TWO_TO_52
#define CUDART_TWO_TO_53 HIP_TWO_TO_53
#define CUDART_TWO_TO_54 HIP_TWO_TO_54
#define CUDART_TWO_TO_M54 HIP_TWO_TO_M54
#define CUDART_TWO_TO_M1022 HIP_TWO_TO_M1022
#define CUDART_TRIG_PLOSS HIP_TRIG_PLOSS
#define CUDART_DBL2INT_CVT HIP_DBL2INT_CVT

// Compatibility gates only; backend-specific features must test AMGX_USE_HIP.
#ifndef CUDA_VERSION
#define CUDA_VERSION 12000
#endif
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif

// CUDA complex values have no vector arithmetic. Keep that property on HIP.
typedef struct __attribute__((aligned(8))) amgx_hip_cuComplex { float x, y; } cuFloatComplex;
typedef cuFloatComplex cuComplex;
typedef struct __attribute__((aligned(16))) amgx_hip_cuDoubleComplex { double x, y; } cuDoubleComplex;
#ifdef __cplusplus
static_assert(sizeof(cuComplex) == sizeof(hipComplex), "complex float ABI size");
static_assert(alignof(cuComplex) == alignof(hipComplex), "complex float ABI alignment");
static_assert(offsetof(cuComplex, x) == offsetof(hipComplex, x) && offsetof(cuComplex, y) == offsetof(hipComplex, y), "complex float ABI offsets");
static_assert(sizeof(cuDoubleComplex) == sizeof(hipDoubleComplex), "complex double ABI size");
static_assert(alignof(cuDoubleComplex) == alignof(hipDoubleComplex), "complex double ABI alignment");
static_assert(offsetof(cuDoubleComplex, x) == offsetof(hipDoubleComplex, x) && offsetof(cuDoubleComplex, y) == offsetof(hipDoubleComplex, y), "complex double ABI offsets");
#endif

// Arithmetic adapted from AMD amd_hip_complex.h.
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates. SPDX-License-Identifier: MIT
__host__ __device__ static inline float cuCrealf(cuFloatComplex z) { return z.x; }

__host__ __device__ static inline float cuCimagf(cuFloatComplex z) { return z.y; }

__host__ __device__ static inline cuFloatComplex make_cuFloatComplex(float a, float b) {
  cuFloatComplex z;
  z.x = a;
  z.y = b;
  return z;
}

__host__ __device__ static inline cuFloatComplex cuConjf(cuFloatComplex z) {
  cuFloatComplex ret;
  ret.x = z.x;
  ret.y = -z.y;
  return ret;
}

__host__ __device__ static inline float cuCsqabsf(cuFloatComplex z) { return z.x * z.x + z.y * z.y; }

__host__ __device__ static inline cuFloatComplex cuCaddf(cuFloatComplex p, cuFloatComplex q) {
  return make_cuFloatComplex(p.x + q.x, p.y + q.y);
}

__host__ __device__ static inline cuFloatComplex cuCsubf(cuFloatComplex p, cuFloatComplex q) {
  return make_cuFloatComplex(p.x - q.x, p.y - q.y);
}

__host__ __device__ static inline cuFloatComplex cuCmulf(cuFloatComplex p, cuFloatComplex q) {
  return make_cuFloatComplex(p.x * q.x - p.y * q.y, p.y * q.x + p.x * q.y);
}

__host__ __device__ static inline cuFloatComplex cuCdivf(cuFloatComplex p, cuFloatComplex q) {
  // Normalize before squaring to retain the full floating-point exponent range.
  float scale = fmaxf(fabsf(q.x), fabsf(q.y));
  float br = q.x / scale, bi = q.y / scale;
  float ar = p.x / scale, ai = p.y / scale;
  float denominator = br * br + bi * bi;
  return make_cuFloatComplex((ar * br + ai * bi) / denominator,
                     (ai * br - ar * bi) / denominator);
}

__host__ __device__ static inline float cuCabsf(cuFloatComplex z) { return hypotf(z.x, z.y); }




__host__ __device__ static inline double cuCreal(cuDoubleComplex z) { return z.x; }

__host__ __device__ static inline double cuCimag(cuDoubleComplex z) { return z.y; }

__host__ __device__ static inline cuDoubleComplex make_cuDoubleComplex(double a, double b) {
  cuDoubleComplex z;
  z.x = a;
  z.y = b;
  return z;
}

__host__ __device__ static inline cuDoubleComplex cuConj(cuDoubleComplex z) {
  cuDoubleComplex ret;
  ret.x = z.x;
  ret.y = -z.y;
  return ret;
}

__host__ __device__ static inline double cuCsqabs(cuDoubleComplex z) { return z.x * z.x + z.y * z.y; }

__host__ __device__ static inline cuDoubleComplex cuCadd(cuDoubleComplex p, cuDoubleComplex q) {
  return make_cuDoubleComplex(p.x + q.x, p.y + q.y);
}

__host__ __device__ static inline cuDoubleComplex cuCsub(cuDoubleComplex p, cuDoubleComplex q) {
  return make_cuDoubleComplex(p.x - q.x, p.y - q.y);
}

__host__ __device__ static inline cuDoubleComplex cuCmul(cuDoubleComplex p, cuDoubleComplex q) {
  return make_cuDoubleComplex(p.x * q.x - p.y * q.y, p.y * q.x + p.x * q.y);
}

__host__ __device__ static inline cuDoubleComplex cuCdiv(cuDoubleComplex p, cuDoubleComplex q) {
  // Normalize before squaring to retain the full floating-point exponent range.
  double scale = fmax(fabs(q.x), fabs(q.y));
  double br = q.x / scale, bi = q.y / scale;
  double ar = p.x / scale, ai = p.y / scale;
  double denominator = br * br + bi * bi;
  return make_cuDoubleComplex((ar * br + ai * bi) / denominator,
                     (ai * br - ar * bi) / denominator);
}

__host__ __device__ static inline double cuCabs(cuDoubleComplex z) { return hypot(z.x, z.y); }



__host__ __device__ static inline cuComplex make_cuComplex(float x, float y) {
  return make_cuFloatComplex(x, y);
}

__host__ __device__ static inline cuFloatComplex cuComplexDoubleToFloat(cuDoubleComplex z) {
  return make_cuFloatComplex((float)z.x, (float)z.y);
}

__host__ __device__ static inline cuDoubleComplex cuComplexFloatToDouble(cuFloatComplex z) {
  return make_cuDoubleComplex((double)z.x, (double)z.y);
}

__host__ __device__ static inline cuComplex cuCfmaf(cuComplex p, cuComplex q, cuComplex r) {
  float real = (p.x * q.x) + r.x;
  float imag = (q.x * p.y) + r.y;

  real = -(p.y * q.y) + real;
  imag = (p.x * q.y) + imag;

  return make_cuComplex(real, imag);
}

__host__ __device__ static inline cuDoubleComplex cuCfma(cuDoubleComplex p, cuDoubleComplex q,
                                                       cuDoubleComplex r) {
  double real = (p.x * q.x) + r.x;
  double imag = (q.x * p.y) + r.y;

  real = -(p.y * q.y) + real;
  imag = (p.x * q.y) + imag;

  return make_cuDoubleComplex(real, imag);
}


#ifdef __cplusplus
#ifdef __HIPCC__
template<typename T> __device__ __forceinline__ T amgx_hip_ldg(const T *p) { return __ldg(p); }
__device__ __forceinline__ cuComplex amgx_hip_ldg(const cuComplex *p)
{
    return make_cuComplex(__ldg(&p->x), __ldg(&p->y));
}
__device__ __forceinline__ cuDoubleComplex amgx_hip_ldg(const cuDoubleComplex *p)
{
    return make_cuDoubleComplex(__ldg(&p->x), __ldg(&p->y));
}
#endif

// Convert only at HIP library boundaries; never permit implicit vector arithmetic.
template<typename T> inline T amgx_hip_library_arg(T value) { return value; }
inline hipComplex *amgx_hip_library_arg(cuComplex *p) { return reinterpret_cast<hipComplex *>(p); }
inline const hipComplex *amgx_hip_library_arg(const cuComplex *p) { return reinterpret_cast<const hipComplex *>(p); }
inline hipDoubleComplex *amgx_hip_library_arg(cuDoubleComplex *p) { return reinterpret_cast<hipDoubleComplex *>(p); }
inline const hipDoubleComplex *amgx_hip_library_arg(const cuDoubleComplex *p) { return reinterpret_cast<const hipDoubleComplex *>(p); }
template<typename Function, typename... Args>
inline auto amgx_hip_library_call(Function function, Args... args)
    -> decltype(function(amgx_hip_library_arg(args)...))
{
    return function(amgx_hip_library_arg(args)...);
}
template<typename T>
inline hipError_t amgx_hip_host_get_device_pointer(T **device, void *host, unsigned int flags)
{
    return hipHostGetDevicePointer(reinterpret_cast<void **>(device), host, flags);
}
#else
#define amgx_hip_host_get_device_pointer hipHostGetDevicePointer
#endif

#define curandGenerator_t hiprandGenerator_t
#define curandStatus_t hiprandStatus_t
#define curandCreateGenerator hiprandCreateGenerator
#define curandDestroyGenerator hiprandDestroyGenerator
#define curandGenerateUniform hiprandGenerateUniform
#define curandGenerateUniformDouble hiprandGenerateUniformDouble
#define curandSetPseudoRandomGeneratorSeed hiprandSetPseudoRandomGeneratorSeed
#define curandSetStream hiprandSetStream
#define CURAND_RNG_PSEUDO_DEFAULT HIPRAND_RNG_PSEUDO_DEFAULT
#define CURAND_STATUS_SUCCESS HIPRAND_STATUS_SUCCESS

#define CUDA_C_32F HIP_C_32F
#define CUDA_C_64F HIP_C_64F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_32I HIP_R_32I
#define CUDA_R_64F HIP_R_64F
#define CUDA_R_8I HIP_R_8I
#define cudaAccessPropertyPersisting hipAccessPropertyPersisting
#define cudaAccessPropertyStreaming hipAccessPropertyStreaming
#define cudaBindTexture hipBindTexture
#define cudaDataType hipDataType
#define cudaDataType_t hipDataType
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetMemPool hipDeviceGetMemPool
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceReset hipDeviceReset
#define cudaDeviceSetLimit hipDeviceSetLimit
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaError hipError_t
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDefault hipEventDefault
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventInterprocess hipEventInterprocess
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeAsync hipFreeAsync
#define cudaFreeHost hipFreeHost
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncCache hipFuncCache_t
#define cudaFuncCachePreferL1 hipFuncCachePreferL1
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostGetDevicePointer amgx_hip_host_get_device_pointer
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostUnregister hipHostUnregister
#define cudaIpcCloseMemHandle hipIpcCloseMemHandle
#define cudaIpcEventHandle_t hipIpcEventHandle_t
#define cudaIpcGetEventHandle hipIpcGetEventHandle
#define cudaIpcGetMemHandle hipIpcGetMemHandle
#define cudaIpcMemHandle_t hipIpcMemHandle_t
#define cudaIpcMemLazyEnablePeerAccess hipIpcMemLazyEnablePeerAccess
#define cudaIpcOpenEventHandle hipIpcOpenEventHandle
#define cudaIpcOpenMemHandle hipIpcOpenMemHandle
#define cudaMalloc hipMalloc
#define cudaMallocAsync hipMallocAsync
#define cudaMallocHost hipHostMalloc
#define cudaMallocManaged hipMallocManaged
#define cudaMemAttachGlobal hipMemAttachGlobal
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMemPool_t hipMemPool_t
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemoryType hipMemoryType
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaMemoryTypeManaged hipMemoryTypeManaged
#define cudaMemoryTypeUnregistered hipMemoryTypeUnregistered
#define cudaMemset hipMemset
#define cudaMemset2D hipMemset2D
#define cudaMemset2DAsync hipMemset2DAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaPointerAttributes hipPointerAttribute_t
#define cudaDevAttrMemoryPoolsSupported hipDeviceAttributeMemoryPoolsSupported
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamAttrValue hipStreamAttrValue
#define cudaStreamAttributeAccessPolicyWindow hipStreamAttributeAccessPolicyWindow
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDefault hipStreamDefault
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSetAttribute hipStreamSetAttribute
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess
#define cudaUnbindTexture hipUnbindTexture
#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop
#define cudaFuncSetAttribute amgx_hip_func_set_attribute
#define cudaFuncSetCacheConfig amgx_hip_func_set_cache_config

#ifdef __cplusplus
// CUDA accepts kernel function pointers here; HIP's C entry points take void*.
template<typename Kernel>
inline hipError_t amgx_hip_func_set_attribute(Kernel kernel, hipFuncAttribute attr, int value)
{
    return hipFuncSetAttribute(reinterpret_cast<const void *>(kernel), attr, value);
}
template<typename Kernel>
inline hipError_t amgx_hip_func_set_cache_config(Kernel kernel, hipFuncCache_t config)
{
    return hipFuncSetCacheConfig(reinterpret_cast<const void *>(kernel), config);
}
#else
#define amgx_hip_func_set_attribute hipFuncSetAttribute
#define amgx_hip_func_set_cache_config hipFuncSetCacheConfig
#endif

// NVTX is an optional CUDA profiling annotation, with no execution semantics.
#define nvtxRangePushA(message) ((void)(message), 0)
#define nvtxRangePop() (0)
#endif // HIP backend

// Cache policy hints do not change values. HIP's read-only loads are the
// supported counterpart; keep CUDA's cache modifiers on the NVIDIA backend.
#ifdef AMGX_USE_HIP
#define AMGX_LDG amgx_hip_ldg
#define AMGX_LDCG amgx_hip_ldg
#define AMGX_LDCA amgx_hip_ldg
#define AMGX_LDCS amgx_hip_ldg
#define AMGX_LDLU amgx_hip_ldg
#else
#define AMGX_LDG __ldg
#define AMGX_LDCG __ldcg
#define AMGX_LDCA __ldca
#define AMGX_LDCS __ldcs
#define AMGX_LDLU __ldlu
#endif
