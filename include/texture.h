// SPDX-FileCopyrightText: 2011 - 2025 NVIDIA CORPORATION. All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <error.h>
#include <cutil.h>
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(AMGX_USE_HIP)
#include "amgx_hip_compat.h"
#else

#include "cuda_runtime.h"
#endif

namespace amgx
{


template <typename T_ELEM> __inline__ __device__ T_ELEM __cachingLoad(const T_ELEM *addr)
{
    return AMGX_LDG(addr);
}

}
