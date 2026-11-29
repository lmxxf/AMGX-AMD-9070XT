// SPDX-FileCopyrightText: 2008 - 2025 NVIDIA CORPORATION. All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(AMGX_USE_HIP)
#include "amgx_hip_compat.h"
#else

#include <cuda.h>
#endif
#include <cusp/complex.h>
#include <cusp/exception.h>
#include <cusp/detail/device/utils.h>

#ifdef AMGX_USE_HIP
// HIP kernels cache through their explicit input pointer, so binding is unnecessary.
template<typename T> inline void bind_x(const T *) {}
template<typename T> inline void unbind_x(const T *) {}
template<bool UseCache, typename T>
__device__ inline T fetch_x(const int &i, const T *x)
{
    return UseCache ? __ldg(x + i) : x[i];
}
template<bool UseCache, typename T>
__device__ inline cusp::complex<T> fetch_x(const int &i, const cusp::complex<T> *x)
{
    const T *parts = reinterpret_cast<const T *>(x + i);
    return UseCache ? cusp::complex<T>(__ldg(parts), __ldg(parts + 1)) : x[i];
}
#else
#ifdef CUSP_USE_TEXTURE_MEMORY    
// These textures are (optionally) used to cache the 'x' vector in y += A*x
texture<float,1> tex_x_float;
texture<int2,1>  tex_x_double;
#endif

inline void bind_x(const float * x)
{   
#ifdef CUSP_USE_TEXTURE_MEMORY    
    size_t offset = size_t(-1);
    CUDA_SAFE_CALL(cudaBindTexture(&offset, tex_x_float, x));
    if (offset != 0)
        throw cusp::invalid_input_exception("memory is not aligned, refusing to use texture cache");
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}

// Use int2 to pull doubles through texture cache
inline void bind_x(const double * x)
{   
#ifdef CUSP_USE_TEXTURE_MEMORY    
    size_t offset = size_t(-1);
    CUDA_SAFE_CALL(cudaBindTexture(&offset, tex_x_double, x));
    if (offset != 0)
        throw cusp::invalid_input_exception("memory is not aligned, refusing to use texture cache");
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}


inline void bind_x(const cusp::complex<float> * x)
{   
#ifdef CUSP_USE_TEXTURE_MEMORY    
    size_t offset = size_t(-1);
    CUDA_SAFE_CALL(cudaBindTexture(&offset, tex_x_float, x));
    if (offset != 0)
        throw cusp::invalid_input_exception("memory is not aligned, refusing to use texture cache");
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}

// Use int2 to pull doubles through texture cache
inline void bind_x(const cusp::complex<double> * x)
{   
#ifdef CUSP_USE_TEXTURE_MEMORY    
    size_t offset = size_t(-1);
    CUDA_SAFE_CALL(cudaBindTexture(&offset, tex_x_double, x));
    if (offset != 0)
        throw cusp::invalid_input_exception("memory is not aligned, refusing to use texture cache");
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}


// Note: x is unused, but distinguishes the two unbind functions
inline void unbind_x(const float * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    CUDA_SAFE_CALL(cudaUnbindTexture(tex_x_float));
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}
inline void unbind_x(const double * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    CUDA_SAFE_CALL(cudaUnbindTexture(tex_x_double));
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}
inline void unbind_x(const cusp::complex<float> * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    CUDA_SAFE_CALL(cudaUnbindTexture(tex_x_float));
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}

inline void unbind_x(const cusp::complex<double> * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    CUDA_SAFE_CALL(cudaUnbindTexture(tex_x_double));
#else
    throw cusp::runtime_exception("texture support was not enabled");
#endif
}

template <bool UseCache>
__inline__ __device__ float fetch_x(const int& i, const float * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    if (UseCache)
        return tex1Dfetch(tex_x_float, i);
    else
#endif
        return x[i];
}

template <bool UseCache>
__inline__ __device__ double fetch_x(const int& i, const double * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    if (UseCache)
    {
        int2 v = tex1Dfetch(tex_x_double, i);
        return __hiloint2double(v.y, v.x);
    }
    else
#endif // CUSP_USE_TEXTURE_MEMORY
        return x[i];
}


template <bool UseCache>
__inline__ __device__ cusp::complex<float> fetch_x(const int& i, const cusp::complex<float> * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    if (UseCache)
      return cusp::complex<float>(tex1Dfetch(tex_x_float, i*2),tex1Dfetch(tex_x_float, i*2+1));
    else
#endif
        return x[i];
}

template <bool UseCache>
__inline__ __device__ cusp::complex<double> fetch_x(const int& i, const cusp::complex<double> * x)
{
#ifdef CUSP_USE_TEXTURE_MEMORY
    if (UseCache)
      {
	int2 vr = tex1Dfetch(tex_x_double, i*2);
	int2 vi = tex1Dfetch(tex_x_double, i*2+1);
        return cusp::complex<double>(__hiloint2double(vr.y, vr.x),__hiloint2double(vi.y, vi.x));
    }
    else
#endif // CUSP_USE_TEXTURE_MEMORY
        return x[i];
}


#endif // AMGX_USE_HIP
