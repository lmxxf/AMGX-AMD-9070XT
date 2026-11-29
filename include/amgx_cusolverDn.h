// SPDX-FileCopyrightText: 2011 - 2025 NVIDIA CORPORATION. All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

//
// LU factorization
//

#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(AMGX_USE_HIP)
#ifndef AMGX_USE_HIP
#define AMGX_USE_HIP 1
#endif
#endif

#ifdef AMGX_USE_HIP
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>

// The Dn compatibility API retains cuSOLVER workspace and device-info contracts.
// The non-Dn hipSOLVER entry points have additional workspace arguments.
#define CUSOLVER_STATUS_SUCCESS HIPSOLVER_STATUS_SUCCESS
#define cusolverDnCgetrf hipsolverDnCgetrf
#define cusolverDnCgetrf_bufferSize hipsolverDnCgetrf_bufferSize
#define cusolverDnCgetrs hipsolverDnCgetrs
#define cusolverDnCreate hipsolverDnCreate
#define cusolverDnDestroy hipsolverDnDestroy
#define cusolverDnDgetrf hipsolverDnDgetrf
#define cusolverDnDgetrf_bufferSize hipsolverDnDgetrf_bufferSize
#define cusolverDnDgetrs hipsolverDnDgetrs
#define cusolverDnHandle_t hipsolverHandle_t
#define cusolverDnSetStream hipsolverDnSetStream
#define cusolverDnSgetrf hipsolverDnSgetrf
#define cusolverDnSgetrf_bufferSize hipsolverDnSgetrf_bufferSize
#define cusolverDnSgetrs hipsolverDnSgetrs
#define cusolverDnZgetrf hipsolverDnZgetrf
#define cusolverDnZgetrf_bufferSize hipsolverDnZgetrf_bufferSize
#define cusolverDnZgetrs hipsolverDnZgetrs
#define cusolverStatus_t hipsolverStatus_t
#ifndef cuComplex
#define cuComplex hipFloatComplex
#endif
#ifndef cuDoubleComplex
#define cuDoubleComplex hipDoubleComplex
#endif
#ifndef cublasOperation_t
#define cublasOperation_t hipblasOperation_t
#endif
#else
#include "cusolverDn.h"
#endif

namespace amgx
{

cusolverStatus_t
cusolverDnXgetrf_bufferSize (cusolverDnHandle_t handle,
                             int m,
                             int n,
                             float *A,
                             int lda,
                             int *Lwork );
cusolverStatus_t
cusolverDnXgetrf_bufferSize (cusolverDnHandle_t handle,
                             int m,
                             int n,
                             double *A,
                             int lda,
                             int *Lwork );

cusolverStatus_t
cusolverDnXgetrf_bufferSize (cusolverDnHandle_t handle,
                             int m,
                             int n,
                             cuComplex *A,
                             int lda,
                             int *Lwork );

cusolverStatus_t
cusolverDnXgetrf_bufferSize (cusolverDnHandle_t handle,
                             int m,
                             int n,
                             cuDoubleComplex *A,
                             int lda,
                             int *Lwork );

cusolverStatus_t
cusolverDnXgetrf (cusolverDnHandle_t handle,
                  int m,
                  int n,
                  float *A,
                  int lda,
                  float *wspace,
                  int *devIpiv,
                  int *info);

cusolverStatus_t
cusolverDnXgetrf (cusolverDnHandle_t handle,
                  int m,
                  int n,
                  double *A,
                  int lda,
                  double *wspace,
                  int *devIpiv,
                  int *info);
cusolverStatus_t
cusolverDnXgetrf (cusolverDnHandle_t handle,
                  int m,
                  int n,
                  cuComplex *A,
                  int lda,
                  cuComplex *wspace,
                  int *devIpiv,
                  int *info);

cusolverStatus_t
cusolverDnXgetrf (cusolverDnHandle_t handle,
                  int m,
                  int n,
                  cuDoubleComplex *A,
                  int lda,
                  cuDoubleComplex *wspace,
                  int *devIpiv,
                  int *info);

//
// solve
//
cusolverStatus_t cusolverDnXgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const float *A,
                                  int lda,
                                  const int *devIpiv,
                                  float *B,
                                  int ldb,
                                  int *devInfo );

cusolverStatus_t cusolverDnXgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const double *A,
                                  int lda,
                                  const int *devIpiv,
                                  double *B,
                                  int ldb,
                                  int *devInfo );

cusolverStatus_t cusolverDnXgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const cuComplex *A,
                                  int lda,
                                  const int *devIpiv,
                                  cuComplex *B,
                                  int ldb,
                                  int *devInfo );

cusolverStatus_t cusolverDnXgetrs(cusolverDnHandle_t handle,
                                  cublasOperation_t trans,
                                  int n,
                                  int nrhs,
                                  const cuDoubleComplex *A,
                                  int lda,
                                  const int *devIpiv,
                                  cuDoubleComplex *B,
                                  int ldb,
                                  int *devInfo );

} // namespace amgx