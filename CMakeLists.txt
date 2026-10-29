cmake_minimum_required(VERSION 3.21)

# Legacy .c files include CUDA and C++ headers and were originally compiled
# with mpicxx. Preserve that behaviour by treating them as C++ sources.
project(hit_cuda_mpi LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(HIT_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/run.conf" CACHE FILEPATH
    "libconfig run configuration used to derive NSS and RES")
if(NOT EXISTS "${HIT_CONFIG_FILE}")
    message(FATAL_ERROR "HIT_CONFIG_FILE does not exist: ${HIT_CONFIG_FILE}")
endif()

file(READ "${HIT_CONFIG_FILE}" _hit_run_config)
string(REGEX MATCH "NSS[ \t]*=[ \t]*([0-9]+)" _hit_nss_match "${_hit_run_config}")
if(NOT _hit_nss_match)
    message(FATAL_ERROR "Could not read application.NSS from ${HIT_CONFIG_FILE}")
endif()
set(_hit_nss_default "${CMAKE_MATCH_1}")
string(REGEX MATCH "RES[ \t]*=[ \t]*([0-9]+(\\.[0-9]+)?)" _hit_res_match "${_hit_run_config}")
if(NOT _hit_res_match)
    message(FATAL_ERROR "Could not read application.RES from ${HIT_CONFIG_FILE}")
endif()
set(_hit_res_default "${CMAKE_MATCH_1}")

set(HIT_NSS "${_hit_nss_default}" CACHE STRING "Grid resolution (NSS macro)")
set(HIT_RES "${_hit_res_default}" CACHE STRING "Domain resolution (RES macro)")

set(HIT_CPU_SOURCES
    src/async_checkpoint.c
    src/calcT.c
    src/check.c
    src/F.c
    src/fft.c
    src/fft_overlap.c
    src/hit_cuda_mpi.c
    src/hit_mpi.c
    src/main.c
    src/memory.c
    src/mpi_context.c
    src/output_paths.c
    src/random.c
    src/RK2.c
    src/RK3.c
    src/setUp.c
    src/statistics.c
    src/timing.c
    src/probes.c)
set(HIT_CUDA_SOURCES
    src/calc_conv_rotor_new.cu
    src/calcT_kernel.cu
    src/calc_U_W.cu
    src/dealias.cu
    src/forcingCoefficient.cu
    src/imposeSymetry.cu
    src/kernelCheck.cu
    src/phaseShift.cu
    src/RK2_kernels.cu
    src/RK3_kernels.cu
    src/routineCheck.cu
    src/statisticsKernels.cu
    src/probeKernels.cu
    src/transpose_kernels.cu)

foreach(_source IN LISTS HIT_CPU_SOURCES HIT_CUDA_SOURCES)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
        message(FATAL_ERROR "Required solver source is missing: ${_source}")
    endif()
endforeach()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C HL)
add_subdirectory(third_party/libconfig-1.4.9 EXCLUDE_FROM_ALL)

add_executable(hitMPI ${HIT_CPU_SOURCES} ${HIT_CUDA_SOURCES})
option(HIT_ENABLE_TIMING "Collect low-overhead solver timings" ON)
option(HIT_ENABLE_GPU_TIMING "Collect CUDA-event timings (adds device synchronization)" OFF)
if(HIT_ENABLE_GPU_TIMING AND NOT HIT_ENABLE_TIMING)
    message(FATAL_ERROR "HIT_ENABLE_GPU_TIMING requires HIT_ENABLE_TIMING=ON")
endif()
set_source_files_properties(${HIT_CPU_SOURCES} PROPERTIES LANGUAGE CXX)
target_include_directories(hitMPI PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${HDF5_INCLUDE_DIRS})
target_compile_definitions(hitMPI PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
if(HIT_ENABLE_TIMING)
    target_compile_definitions(hitMPI PRIVATE HIT_ENABLE_TIMING=1)
endif()
if(HIT_ENABLE_GPU_TIMING)
    target_compile_definitions(hitMPI PRIVATE HIT_ENABLE_GPU_TIMING=1)
endif()
target_link_libraries(hitMPI PRIVATE
    MPI::MPI_CXX
    CUDA::cudart
    CUDA::cufft
    CUDA::cublas
    CUDA::cuda_driver
    ${HDF5_LIBRARIES}
    libconfig::libconfig)
set_target_properties(hitMPI PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

message(STATUS "HIT configuration: NSS=${HIT_NSS}, RES=${HIT_RES}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

option(HIT_BUILD_STATISTICS_TESTS "Build analytic CUDA/MPI statistics regression" OFF)
if(HIT_BUILD_STATISTICS_TESTS)
    set(_probe_integration_cpu ${HIT_CPU_SOURCES})
    list(REMOVE_ITEM _probe_integration_cpu src/main.c)
    add_executable(probe_integration_test
        tests/probe_integration_test.cpp ${_probe_integration_cpu} ${HIT_CUDA_SOURCES})
    target_include_directories(probe_integration_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(probe_integration_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(probe_integration_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cufft CUDA::cublas CUDA::cuda_driver
        ${HDF5_LIBRARIES} libconfig::libconfig)
    set_target_properties(probe_integration_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_executable(probe_test tests/probe_test.cu src/probeKernels.cu)
    target_include_directories(probe_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(probe_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(probe_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cublas CUDA::cufft libconfig::libconfig)
    add_executable(statistics_test tests/statistics_test.cu src/statisticsKernels.cu)
    target_include_directories(statistics_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(statistics_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(statistics_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cublas CUDA::cufft libconfig::libconfig)
endif()
