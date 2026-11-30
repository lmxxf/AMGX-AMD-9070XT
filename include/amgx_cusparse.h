// SPDX-FileCopyrightText: 2011 - 2025 NVIDIA CORPORATION. All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(AMGX_USE_HIP)
#ifndef AMGX_USE_HIP
#define AMGX_USE_HIP 1
#endif
#endif

#ifdef AMGX_USE_HIP
#include "amgx_hip_compat.h"
#include <hipsparse/hipsparse.h>

// Keep the AMGX interface shared; these names bind only to the HIP library.
#define CUSPARSE_ACTION_NUMERIC HIPSPARSE_ACTION_NUMERIC
#define CUSPARSE_CSR2CSC_ALG1 HIPSPARSE_CSR2CSC_ALG1
#define CUSPARSE_CSRMV_ALG1 HIPSPARSE_SPMV_CSR_ALG1
#define CUSPARSE_CSRMV_ALG2 HIPSPARSE_SPMV_CSR_ALG2
#define CUSPARSE_DIRECTION_COLUMN HIPSPARSE_DIRECTION_COLUMN
#define CUSPARSE_DIRECTION_ROW HIPSPARSE_DIRECTION_ROW
#define CUSPARSE_INDEX_32I HIPSPARSE_INDEX_32I
#define CUSPARSE_INDEX_64I HIPSPARSE_INDEX_64I
#define CUSPARSE_INDEX_BASE_ZERO HIPSPARSE_INDEX_BASE_ZERO
#define CUSPARSE_OPERATION_NON_TRANSPOSE HIPSPARSE_OPERATION_NON_TRANSPOSE
#define CUSPARSE_ORDER_COL HIPSPARSE_ORDER_COL
#define CUSPARSE_SPGEMM_ALG1 HIPSPARSE_SPGEMM_ALG1
#define CUSPARSE_SPGEMM_ALG2 HIPSPARSE_SPGEMM_ALG2
#define CUSPARSE_SPGEMM_ALG3 HIPSPARSE_SPGEMM_ALG3
#define CUSPARSE_SPGEMM_DEFAULT HIPSPARSE_SPGEMM_DEFAULT
#define CUSPARSE_SPMM_ALG_DEFAULT HIPSPARSE_SPMM_ALG_DEFAULT
#define CUSPARSE_SPMV_CSR_ALG1 HIPSPARSE_SPMV_CSR_ALG1
#define CUSPARSE_SPMV_CSR_ALG2 HIPSPARSE_SPMV_CSR_ALG2
#define CUSPARSE_STATUS_ALLOC_FAILED HIPSPARSE_STATUS_ALLOC_FAILED
#define CUSPARSE_STATUS_ARCH_MISMATCH HIPSPARSE_STATUS_ARCH_MISMATCH
#define CUSPARSE_STATUS_EXECUTION_FAILED HIPSPARSE_STATUS_EXECUTION_FAILED
#define CUSPARSE_STATUS_INTERNAL_ERROR HIPSPARSE_STATUS_INTERNAL_ERROR
#define CUSPARSE_STATUS_INVALID_VALUE HIPSPARSE_STATUS_INVALID_VALUE
#define CUSPARSE_STATUS_MAPPING_ERROR HIPSPARSE_STATUS_MAPPING_ERROR
#define CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED
#define CUSPARSE_STATUS_NOT_INITIALIZED HIPSPARSE_STATUS_NOT_INITIALIZED
#define CUSPARSE_STATUS_SUCCESS HIPSPARSE_STATUS_SUCCESS
#define cusparseCbsrmv(...) amgx_hip_library_call(hipsparseCbsrmv, __VA_ARGS__)
#define cusparseCbsrxmv(...) amgx_hip_library_call(hipsparseCbsrxmv, __VA_ARGS__)
#define cusparseCreate hipsparseCreate
#define cusparseCreateCsr hipsparseCreateCsr
#define cusparseCreateDnMat hipsparseCreateDnMat
#define cusparseCreateDnVec hipsparseCreateDnVec
#define cusparseCreateMatDescr hipsparseCreateMatDescr
#define cusparseCsr2cscEx2 hipsparseCsr2cscEx2
#define cusparseCsr2cscEx2_bufferSize hipsparseCsr2cscEx2_bufferSize
#define cusparseCsrSetPointers hipsparseCsrSetPointers
#define cusparseDbsrmv hipsparseDbsrmv
#define cusparseDbsrxmv hipsparseDbsrxmv
#define cusparseDestroy hipsparseDestroy
#define cusparseDestroyDnMat hipsparseDestroyDnMat
#define cusparseDestroyDnVec hipsparseDestroyDnVec
#define cusparseDestroyMatDescr hipsparseDestroyMatDescr
#define cusparseDestroySpMat hipsparseDestroySpMat
#define cusparseDirection_t hipsparseDirection_t
#define cusparseDnMatDescr_t hipsparseDnMatDescr_t
#define cusparseDnVecDescr_t hipsparseDnVecDescr_t
#define cusparseGetMatDiagType hipsparseGetMatDiagType
#define cusparseGetMatFillMode hipsparseGetMatFillMode
#define cusparseGetMatIndexBase hipsparseGetMatIndexBase
#define cusparseGetMatType hipsparseGetMatType
#define cusparseHandle_t hipsparseHandle_t
#define cusparseIndexType_t hipsparseIndexType_t
#define cusparseMatDescr_t hipsparseMatDescr_t
#define cusparseOperation_t hipsparseOperation_t
#define cusparseSbsrmv hipsparseSbsrmv
#define cusparseSbsrxmv hipsparseSbsrxmv
#define cusparseSetMatDiagType hipsparseSetMatDiagType
#define cusparseSetMatFillMode hipsparseSetMatFillMode
#define cusparseSetMatIndexBase hipsparseSetMatIndexBase
#define cusparseSetMatType hipsparseSetMatType
#define cusparseSetStream hipsparseSetStream
#define cusparseSpGEMMAlg_t hipsparseSpGEMMAlg_t
#define cusparseSpGEMMDescr_t hipsparseSpGEMMDescr_t
#define cusparseSpGEMM_compute hipsparseSpGEMM_compute
#define cusparseSpGEMM_copy hipsparseSpGEMM_copy
#define cusparseSpGEMM_createDescr hipsparseSpGEMM_createDescr
#define cusparseSpGEMM_destroyDescr hipsparseSpGEMM_destroyDescr
#define cusparseSpGEMM_workEstimation hipsparseSpGEMM_workEstimation
#define cusparseSpMM hipsparseSpMM
#define cusparseSpMM_bufferSize hipsparseSpMM_bufferSize
#define cusparseSpMV hipsparseSpMV
#define cusparseSpMVAlg_t hipsparseSpMVAlg_t
#define cusparseSpMV_bufferSize hipsparseSpMV_bufferSize
#define cusparseSpMatDescr_t hipsparseSpMatDescr_t
#define cusparseSpMatGetSize hipsparseSpMatGetSize
#define cusparseZbsrmv(...) amgx_hip_library_call(hipsparseZbsrmv, __VA_ARGS__)
#define cusparseZbsrxmv(...) amgx_hip_library_call(hipsparseZbsrxmv, __VA_ARGS__)
#ifndef cudaStream_t
#define cudaStream_t hipStream_t
#endif
#ifndef cudaDataType
#define cudaDataType hipDataType
#endif
#ifndef CUDA_R_32F
#define CUDA_R_32F HIP_R_32F
#endif
#ifndef CUDA_R_64F
#define CUDA_R_64F HIP_R_64F
#endif
#ifndef CUDA_C_32F
#define CUDA_C_32F HIP_C_32F
#endif
#ifndef CUDA_C_64F
#define CUDA_C_64F HIP_C_64F
#endif
#else
#include <cusparse_v2.h>
#endif

namespace amgx
{

//-------------------------------------------------------
// global CUSPARSE object
//-------------------------------------------------------

class Cusparse;
//extern Cusparse cusparse;

//-------------------------------------------------------
// CUSPARSE errors
//-------------------------------------------------------

#define cusparseCheckError(status) {\
    switch(status) {\
    case CUSPARSE_STATUS_SUCCESS:                   break;\
    case CUSPARSE_STATUS_NOT_INITIALIZED:           FatalError("CUSPARSE_STATUS_NOT_INITIALIZED", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_ALLOC_FAILED:              FatalError("CUSPARSE_STATUS_ALLOC_FAILED", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_INVALID_VALUE:             FatalError("CUSPARSE_STATUS_INVALID_VALUE", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_ARCH_MISMATCH:             FatalError("CUSPARSE_STATUS_ARCH_MISMATCH", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_MAPPING_ERROR:             FatalError("CUSPARSE_STATUS_MAPPING_ERROR", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_EXECUTION_FAILED:          FatalError("CUSPARSE_STATUS_EXECUTION_FAILED", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_INTERNAL_ERROR:            FatalError("CUSPARSE_STATUS_INTERNAL_ERROR", AMGX_ERR_CUDA_FAILURE);\
    case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: FatalError("CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED", AMGX_ERR_NOT_IMPLEMENTED);\
    default:                                        FatalError("unknown CUSPARSE error", AMGX_ERR_CUDA_FAILURE);\
    }\
}

} // namespace amgx


#include <error.h>
#include <matrix.h>
#include <vector.h>
#include <types.h>
#include <thrust/sequence.h>
#ifdef AMGX_USE_HIP
#include <vector>
#include <mutex>
#include <thread>
#endif

#include "amgx_types/util.h"

namespace amgx
{

//-------------------------------------------------------
// C++ CUSPARSE API for NVAMG
//-------------------------------------------------------

// The generic cuSPARSE routines must be used to achieve the same functionality
class Cusparse
{
    private:
        // global CUSPARSE handle for nvAMG
        cusparseHandle_t m_handle;

        // Determinism flag for SpMV algorithm selection
        bool m_determinism_flag;
#ifdef AMGX_USE_HIP
        struct Workspace
        {
            int device;
            cudaStream_t stream;
            unsigned slot;
            void *data;
            size_t capacity;
            cudaEvent_t ready;
            std::thread::id thread;
        };
        std::vector<Workspace> m_workspaces;
        std::mutex m_workspace_mutex;
        void release_workspaces();
#endif

    public:
        // Which columns should be used in A.x?
        // ALL_COLORS works always
        // !!! All other choices require color-sorted column indices in A !!!
        enum ColumnColorSelector
        {
            ALL_COLORS,        // use all columns
            SMALLER_COLORS,    // use only columns with colColor < rowColor
            LARGER_COLORS,     // use only columns with colColor > rowColor
            DIAG_COL           // use only the diagonal
        };

        // Constructor.
        Cusparse();

        // Destructor.
        ~Cusparse();

        // Get the singleton instance of the class.
        static Cusparse &get_instance();

        // Destroy handle
        void destroy_handle()
        {
            if (m_handle != 0)
            {
#ifdef AMGX_USE_HIP
                release_workspaces();
#endif
                cusparseCheckError( cusparseDestroy(m_handle) );
            }

            m_handle = 0;
        }

        void create_handle()
        {
            if (m_handle == 0)
            {
                cusparseCheckError( cusparseCreate(&m_handle) );
            }
        }

#ifdef AMGX_USE_HIP
        // Scratch only: never retain matrix pointers or structure-dependent analysis.
        // Slots separate overlapping SpGEMM stages; streams/devices never share storage.
        void *get_workspace(size_t bytes, cudaStream_t stream, unsigned slot);
        void finish_workspace(cudaStream_t stream, unsigned slot);
#endif

        // Get the handle.
        inline cusparseHandle_t get_handle() { return m_handle; }

        // Determinism flag for SpMV algorithm selection
        inline bool is_deterministic() const { return m_determinism_flag; }
        inline void set_determinism_flag(bool flag) { m_determinism_flag = flag; }

        // TODO : here we declare alpha and beta consts as lower precision (VecPrec),
        // however when mixed precision for bsrmv will be supported those constants will
        // likely be of higher precision and we should switch them to VecPrec.

        // operate on all rows and columns y= alpha*A.x + beta*y
        template <class TConfig>
        static void bsrmv( const typename TConfig::VecPrec alphaConst,
                           Matrix<TConfig> &A,
                           Vector<TConfig> &x,
                           const typename TConfig::VecPrec betaConst,
                           Vector<TConfig> &y,
                           ViewType view = OWNED );

        template <class TConfig>
        static void bsrmv_with_mask( const typename TConfig::VecPrec alphaConst,
                                     Matrix<TConfig> &A,
                                     Vector<TConfig> &x,
                                     const typename TConfig::VecPrec betaConst,
                                     Vector<TConfig> &y );

        template <class TConfig>
        static void bsrmv_with_mask_restriction( const typename TConfig::VecPrec alphaConst,
                Matrix<TConfig> &A,
                Vector<TConfig> &x,
                const typename TConfig::VecPrec betaConst,
                Vector<TConfig> &y,
                Matrix<TConfig> &P);


        template <class TConfig>
        static void bsrxmv( const typename TConfig::VecPrec alphaConst,
                            Matrix<TConfig> &A,
                            Vector<TConfig> &x,
                            const typename TConfig::VecPrec betaConst,
                            Vector<TConfig> &y,
                            typename Matrix<TConfig>::IVector &mask,
                            ViewType view = OWNED );

        // E is a vector that represents a diagonal matrix
        // operate on all rows and columns
        // y= alpha*E.x + beta*y
        template <class TConfig>
        static void bsrmv( const typename TConfig::VecPrec alphaConst,
                           Matrix<TConfig> &A,
                           const typename Matrix<TConfig>::MVector &E,
                           Vector<TConfig> &x,
                           const typename TConfig::VecPrec betaConst,
                           Vector<TConfig> &y,
                           ViewType view = OWNED );

        // operate only on columns specified by columnColorSelector, see enum ColumnColorSelector above
        // operate only on rows of specified color, given by A.offsets_rows_per_color, A.sorted_rows_by_color
        // y= alpha*A.x + beta*y
        template <class TConfig>
        static void bsrmv( ColumnColorSelector columnColorSelector,
                           const int color,
                           const typename TConfig::VecPrec alphaConst,
                           Matrix<TConfig> &A,
                           Vector<TConfig> &x,
                           const typename TConfig::VecPrec betaConst,
                           Vector<TConfig> &y,
                           ViewType view = OWNED );

        // E is a vector that represents a diagonal matrix
        // operate only on rows of specified color, given by A.offsets_rows_per_color, A.sorted_rows_by_color
        // y= alpha*E.x + beta*y
        template <class TConfig>
        static void bsrmv( const int color,
                           typename TConfig::VecPrec alphaConst,
                           Matrix<TConfig> &A,
                           const typename Matrix<TConfig>::MVector &E,
                           Vector<TConfig> &x,
                           typename TConfig::VecPrec betaConst,
                           Vector<TConfig> &y,
                           ViewType view = OWNED );

        template <class TConfig>
        static void csrmm(typename TConfig::VecPrec alpha,
                          Matrix<TConfig> &A,
                          Vector<TConfig> &V,
                          typename TConfig::VecPrec beta,
                          Vector<TConfig> &Res);


        template <class TConfig>
        static void transpose(const Matrix<TConfig> &A, Matrix<TConfig> &B);

        template <class TConfig>
        static void transpose(const Matrix<TConfig> &A, Matrix<TConfig> &B, const int nRows, const int nNz);

    private:

        template <class TConfig>
        static void bsrmv_internal( typename TConfig::VecPrec alphaConst,
                                    const Matrix<TConfig> &A,
                                    const Vector<TConfig> &x,
                                    const typename TConfig::VecPrec betaConst,
                                    Vector<TConfig> &y,
                                    ViewType view,
                                    const cudaStream_t &stream);


        template <class TConfig>
        static void bsrmv_internal_with_mask( typename TConfig::VecPrec alphaConst,
                                              const Matrix<TConfig> &A,
                                              const Vector<TConfig> &x,
                                              const typename TConfig::VecPrec betaConst,
                                              Vector<TConfig> &y,
                                              ViewType view,
                                              const cudaStream_t &stream);

        template <class TConfig>
        static void bsrmv_internal_with_mask_restriction( typename TConfig::VecPrec alphaConst,
                const Matrix<TConfig> &A,
                const Vector<TConfig> &x,
                const typename TConfig::VecPrec betaConst,
                Vector<TConfig> &y,
                ViewType view,
                const cudaStream_t &stream,
                Matrix<TConfig> &P);



        template <class TConfig>
        static void bsrmv_internal( const typename TConfig::VecPrec alphaConst,
                                    const Matrix<TConfig> &A,
                                    const typename Matrix<TConfig>::MVector &E,
                                    const Vector<TConfig> &x,
                                    const typename TConfig::VecPrec betaConst,
                                    Vector<TConfig> &y,
                                    ViewType view,
                                    const cudaStream_t &stream);

        template <class TConfig>
        static void bsrmv_internal( ColumnColorSelector columnColorSelector,
                                    const int color,
                                    const typename TConfig::VecPrec alphaConst,
                                    const Matrix<TConfig> &A,
                                    const Vector<TConfig> &x,
                                    const typename TConfig::VecPrec betaConst,
                                    Vector<TConfig> &y,
                                    ViewType view,
                                    const cudaStream_t &stream);

        template <class TConfig>
        static void bsrmv_internal( const int color,
                                    const typename TConfig::VecPrec alphaConst,
                                    const Matrix<TConfig> &A,
                                    const typename Matrix<TConfig>::MVector &E,
                                    const Vector<TConfig> &x,
                                    const typename TConfig::VecPrec betaConst,
                                    Vector<TConfig> &y,
                                    ViewType view,
                                    const cudaStream_t &stream);
        // real-valued declarations
        // overloaded C++ wrappers for cusparse?bsrmv
        static inline void bsrmv( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans,
                                  int mb, int nb, int nnzb,
                                  const float *alpha,
                                  const cusparseMatDescr_t descr,
                                  const float *bsrVal,
                                  const int *bsrMaskPtr,
                                  const int *bsrRowPtr,
                                  const int *bsrColInd,
                                  int rowOff,
                                  int blockDim,
                                  const float *x,
                                  const float *beta,
                                  float *y,
                                  const cudaStream_t& stream);

        static inline void bsrmv( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans,
                                  int mb, int nb, int nnzb,
                                  const double *alpha,
                                  const cusparseMatDescr_t descr,
                                  const double *bsrVal,
                                  const int *bsrMaskPtr,
                                  const int *bsrRowPtr,
                                  const int *bsrColInd,
                                  int rowOff,
                                  int blockDim,
                                  const double *x,
                                  const double *beta,
                                  double *y,
                                  const cudaStream_t& stream);

        static inline void bsrmv( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans,
                                  int mb, int nb, int nnzb,
                                  const double *alpha,
                                  const cusparseMatDescr_t descr,
                                  const float *bsrVal,
                                  const int *bsrMaskPtr,
                                  const int *bsrRowPtr,
                                  const int *bsrColInd,
                                  int rowOff,
                                  int blockDim,
                                  const double *x,
                                  const double *beta,
                                  double *y,
                                  const cudaStream_t& stream);

        // overloaded C++ wrappers for cusparse?bsrxmv
        // bsrxmv
        // matrix - float
        // vector - float
        static inline void bsrxmv_internal( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans, int sizeOfMask,
                                            int mb, int nb, int nnzb,
                                            const float *alpha,
                                            const cusparseMatDescr_t descr,
                                            const float *bsrVal,
                                            const int *bsrMaskPtr,
                                            const int *bsrRowPtr,
                                            const int *bsrEndPtr,
                                            const int *bsrColInd,
                                            int blockDim,
                                            const float *x,
                                            const float *beta,
                                            float *y);

        // bsrxmv
        // matrix - float
        // vector - double
        static inline void bsrxmv_internal( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans, int sizeOfMask,
                                            int mb, int nb, int nnzb,
                                            const double *alpha,
                                            const cusparseMatDescr_t descr,
                                            const float *bsrVal,
                                            const int *bsrMaskPtr,
                                            const int *bsrRowPtr,
                                            const int *bsrEndPtr,
                                            const int *bsrColInd,
                                            int blockDim,
                                            const double *x,
                                            const double *beta,
                                            double *y);
        // bsrxmv
        // matrix - double
        // vector - double
        static inline void bsrxmv_internal( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans, int sizeOfMask,
                                            int mb, int nb, int nnzb,
                                            const double *alpha,
                                            const cusparseMatDescr_t descr,
                                            const double *bsrVal,
                                            const int *bsrMaskPtr,
                                            const int *bsrRowPtr,
                                            const int *bsrEndPtr,
                                            const int *bsrColInd,
                                            int blockDim,
                                            const double *x,
                                            const double *beta,
                                            double *y);

        // complex-valued declarations
        // overloaded C++ wrappers for cusparse?bsrmv
        static inline void bsrmv( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans,
                                  int mb, int nb, int nnzb,
                                  const cuComplex *alpha,
                                  const cusparseMatDescr_t descr,
                                  const cuComplex *bsrVal,
                                  const int *bsrMaskPtr,
                                  const int *bsrRowPtr,
                                  const int *bsrColInd,
                                  int rowOff,
                                  int blockDim,
                                  const cuComplex *x,
                                  const cuComplex *beta,
                                  cuComplex *y,
                                  const cudaStream_t& stream);

        static inline void bsrmv( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans,
                                  int mb, int nb, int nnzb,
                                  const cuDoubleComplex *alpha,
                                  const cusparseMatDescr_t descr,
                                  const cuDoubleComplex *bsrVal,
                                  const int *bsrMaskPtr,
                                  const int *bsrRowPtr,
                                  const int *bsrColInd,
                                  int rowOff,
                                  int blockDim,
                                  const cuDoubleComplex *x,
                                  const cuDoubleComplex *beta,
                                  cuDoubleComplex *y,
                                  const cudaStream_t& stream);

        static inline void bsrmv( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans,
                                  int mb, int nb, int nnzb,
                                  const cuDoubleComplex *alpha,
                                  const cusparseMatDescr_t descr,
                                  const cuComplex *bsrVal,
                                  const int *bsrMaskPtr,
                                  const int *bsrRowPtr,
                                  const int *bsrColInd,
                                  int rowOff,
                                  int blockDim,
                                  const cuDoubleComplex *x,
                                  const cuDoubleComplex *beta,
                                  cuDoubleComplex *y,
                                  const cudaStream_t& stream);

        // overloaded C++ wrappers for cusparse?bsrxmv
        // bsrxmv
        // matrix - cuComplex
        // vector - cuComplex
        static inline void bsrxmv_internal( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans, int sizeOfMask,
                                            int mb, int nb, int nnzb,
                                            const cuComplex *alpha,
                                            const cusparseMatDescr_t descr,
                                            const cuComplex *bsrVal,
                                            const int *bsrMaskPtr,
                                            const int *bsrRowPtr,
                                            const int *bsrEndPtr,
                                            const int *bsrColInd,
                                            int blockDim,
                                            const cuComplex *x,
                                            const cuComplex *beta,
                                            cuComplex *y);

        // bsrxmv
        // matrix - cuComplex
        // vector - cuDoubleComplex
        static inline void bsrxmv_internal( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans, int sizeOfMask,
                                            int mb, int nb, int nnzb,
                                            const cuDoubleComplex *alpha,
                                            const cusparseMatDescr_t descr,
                                            const cuComplex *bsrVal,
                                            const int *bsrMaskPtr,
                                            const int *bsrRowPtr,
                                            const int *bsrEndPtr,
                                            const int *bsrColInd,
                                            int blockDim,
                                            const cuDoubleComplex *x,
                                            const cuDoubleComplex *beta,
                                            cuDoubleComplex *y);
        // bsrxmv
        // matrix - cuDoubleComplex
        // vector - cuDoubleComplex
        static inline void bsrxmv_internal( cusparseHandle_t handle, cusparseDirection_t dir, cusparseOperation_t trans, int sizeOfMask,
                                            int mb, int nb, int nnzb,
                                            const cuDoubleComplex *alpha,
                                            const cusparseMatDescr_t descr,
                                            const cuDoubleComplex *bsrVal,
                                            const int *bsrMaskPtr,
                                            const int *bsrRowPtr,
                                            const int *bsrEndPtr,
                                            const int *bsrColInd,
                                            int blockDim,
                                            const cuDoubleComplex *x,
                                            const cuDoubleComplex *beta,
                                            cuDoubleComplex *y);
};

} // namespace amgx
