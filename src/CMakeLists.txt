# SPDX-FileCopyrightText: 2011 - 2025 NVIDIA CORPORATION. All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required (VERSION 3.18)

#select all sources
FILE(GLOB_RECURSE SRCS "*.cu")
list(FILTER SRCS EXCLUDE REGEX "/src/tests/")
list(FILTER SRCS EXCLUDE REGEX "/utest.cu")

if(AMGX_BACKEND STREQUAL "HIP")
  amgx_hip_sources(${SRCS} testframework.cu test_utils.cu unit_test.cu utest.cu)
endif()
target_sources(amgx_libs PRIVATE ${SRCS})

target_include_directories(amgx_libs PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include)

set(AMGX_INCLUDES ../include)

set(tests_all ${tests_all} testframework.cu test_utils.cu unit_test.cu)

add_library(amgx_tests_libs OBJECT ${tests_all})

target_include_directories(amgx_tests_libs PRIVATE ${AMGX_INCLUDES}) 

add_library(amgx_tests_library STATIC $<TARGET_OBJECTS:amgx_tests_libs>)

if(AMGX_BACKEND STREQUAL "HIP")
  target_link_libraries(amgx_tests_libs PUBLIC amgx_hip)
else()
  target_link_libraries(amgx_tests_libs Thrust)
endif()

add_dependencies(amgx_tests_library amgx)

target_link_libraries(amgx_tests_library amgx)

add_executable(amgx_tests_launcher utest.cu $<TARGET_OBJECTS:amgx_tests_libs>)

# Native Windows loading searches System32 before PATH. Keep the test launcher
# on the same SDK HIP runtime as the headers, import libraries and ctypes runs.
if(AMGX_BACKEND STREQUAL "HIP" AND WIN32)
  file(GLOB amgx_test_hip_runtime "${AMGX_ROCM_ROOT}/bin/amdhip64*.dll")
  list(LENGTH amgx_test_hip_runtime amgx_test_hip_runtime_count)
  if(NOT amgx_test_hip_runtime_count EQUAL 1)
    message(FATAL_ERROR "Expected one SDK HIP runtime DLL, found: ${amgx_test_hip_runtime}")
  endif()
  add_custom_command(TARGET amgx_tests_launcher POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${amgx_test_hip_runtime}" "$<TARGET_FILE_DIR:amgx_tests_launcher>"
    VERBATIM)
endif()

# Register test translation units on the executable: Windows must retain their
# static registration objects even when no ordinary symbols reference them.
option(AMGX_BUILD_SELF_CONTAINED_TESTS "Build official tests without external matrix fixtures" OFF)
option(AMGX_BUILD_CORE_TESTS "Register official vector, norm, configuration and version tests" OFF)
if(AMGX_BUILD_SELF_CONTAINED_TESTS)
  set(core_tests
    tests/IDR_Convergence_Poisson.cu
    tests/IDRmsync_Convergence_Poisson.cu
    tests/aggregates_coarse_generator.cu
    tests/aggregates_coarsening_factor.cu
    tests/aggregates_determinism_test.cu
    tests/aggregates_diagonal_outside_test.cu
    tests/amg_levels_reuse.cu
    tests/block_conversion.cu
    tests/capi_graceful_failure.cu
    tests/capi_upload_tests.cu
    tests/classical_pmis.cu
    tests/classical_strength.cu
    tests/classical_strength_affinity.cu
    tests/config_parsing.cu
    tests/csr_multiply.cu
    tests/csr_sparsity.cu
    tests/csr_sparsity_ilu1.cu
    tests/dense_lu.cu
    tests/factories.cu
    tests/fgmres_convergence_poisson.cu
    tests/fgmres_zero_initial_residual.cu
    tests/generated_matrix_distributed_io.cu
    tests/generated_matrix_io.cu
    tests/generic_spmv.cu
    tests/large_matrices_support.cu
    tests/low_deg_determinism.cu
    tests/matrix_tests.cu
    tests/matrix_vector_multiply_tests.cu
    tests/nested_amg_equivalence.cu
    tests/nested_solvers.cu
    tests/norm_tests.cu
    tests/object_destruction.cu
    tests/permute_tests.cu
    tests/random_matrix_generation.cu
    tests/scalar_smoother_poisson.cu
    tests/smoother_block_poisson.cu
    tests/smoother_blocksizes.cu
    tests/smoother_cusparse.cu
    tests/smoother_nan_random.cu
    tests/template_config.cu
    tests/template_test.cu
    tests/truncate_count_test.cu
    tests/valid_coloring.cu
    tests/vector_tests.cu
    tests/version_test.cu
    tests/zero_in_diagonal_handling.cu
    tests/zero_off_diagonal_handling.cu
    tests/zero_values_handling.cu
  )
elseif(AMGX_BUILD_CORE_TESTS)
  set(core_tests tests/vector_tests.cu tests/norm_tests.cu tests/config_parsing.cu tests/version_test.cu)
endif()
if(core_tests)
  if(AMGX_BACKEND STREQUAL "HIP")
    amgx_hip_sources(${core_tests})
  endif()
  target_sources(amgx_tests_launcher PRIVATE ${core_tests})
endif()

# CMAKE_CUDA_ARCHITECTURES automatically inherits to all targets
# No need to set per-target properties

target_compile_options(amgx_tests_launcher PUBLIC $<$<COMPILE_LANGUAGE:CUDA>: ${CUDA_NVCC_FLAGS} >)
target_compile_options(amgx_tests_libs PUBLIC $<$<COMPILE_LANGUAGE:CUDA>: ${CUDA_NVCC_FLAGS} >)
target_compile_options(amgx_tests_library PUBLIC $<$<COMPILE_LANGUAGE:CUDA>: ${CUDA_NVCC_FLAGS} >)

target_include_directories(amgx_tests_launcher PRIVATE ${AMGX_INCLUDES}) 

# create executables for host and device, scalar and block version

GET_FILENAME_COMPONENT(CMAKE_C_COMPILER_NAME "${CMAKE_C_COMPILER}" NAME)
if(AMGX_BACKEND STREQUAL "HIP")
    set(libs_all amgx_hip)
ELSEIF(WIN32)
    set(libs_all CUDA::cusparse CUDA::cublas)
ELSE()
    set(libs_all CUDA::cusparse CUDA::cublas rt dl)
ENDIF()

target_link_libraries(amgx_tests_launcher amgx_tests_library amgxsh ${libs_all})

if(MPI_FOUND)
    target_link_libraries(amgx_tests_launcher MPI::MPI_CXX)
endif(MPI_FOUND)

if(NOT ${CMAKE_BUILD_TYPE} MATCHES "Release")
  install(TARGETS amgx_tests_launcher DESTINATION "lib/tests")
endif(NOT ${CMAKE_BUILD_TYPE} MATCHES "Release")

#copy configs to build directory
add_custom_target(copy_configs ALL)
add_custom_command(TARGET copy_configs POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/configs" "${CMAKE_BINARY_DIR}/configs")

install(FILES 
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/AGGREGATION_DILU.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/AGGREGATION_GS.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/AGGREGATION_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/AGGREGATION_MULTI_PAIRWISE.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/CG_DILU.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/CLASSICAL_CG_CYCLE.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/CLASSICAL_CGF_CYCLE.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/CLASSICAL_F_CYCLE.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/CLASSICAL_V_CYCLE.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/CLASSICAL_W_CYCLE.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/FGMRES_AGGREGATION_DILU.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/FGMRES_AGGREGATION_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/FGMRES_CLASSICAL_AGGRESSIVE_HMIS.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/FGMRES_CLASSICAL_AGGRESSIVE_PMIS.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/FGMRES_NOPREC.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/GMRES_AMG_D2.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/IDR_DILU.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/IDRMSYNC_DILU.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PBICGSTAB_AGGREGATION_W_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PBICGSTAB_CLASSICAL_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PBICGSTAB_NOPREC.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCG_AGGREGATION_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCG_CLASSICAL_F_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCG_CLASSICAL_V_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCG_CLASSICAL_W_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCG_DILU.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCG_NOPREC.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCGF_CLASSICAL_F_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCGF_CLASSICAL_V_JACOBI.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/PCGF_CLASSICAL_W_JACOBI.json"
    DESTINATION "lib/configs")

install(FILES 
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/ARNOLDI"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/INVERSE_FGMRES"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/JACOBI_DAVIDSON"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/LANCZOS"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/LOBPCG"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/PAGERANK"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/POWER_ITERATION"
    "${CMAKE_CURRENT_SOURCE_DIR}/configs/eigen_configs/SUBSPACE_ITERATION"
    DESTINATION "lib/configs/eigen_configs")

