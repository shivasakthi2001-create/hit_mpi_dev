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
    # Define shared power/viscosity once and link the startup/runtime controller.
    src/runtime_parameters.c
    src/forcing_runtime.c
    src/async_checkpoint.c
    src/checkpoint_output.c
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
    src/directionalCorrelation.c
    src/velocityPdf.c
    src/timing.c
    src/probes.c)
set(HIT_CUDA_SOURCES
    src/calc_conv_rotor_new.cu
    src/calcT_kernel.cu
    src/calc_U_W.cu
    src/dealias.cu
    # Compile both force methods; run.conf selects one at startup without rebuild.
    src/forcingAlvelius.cu
    src/forcingCoefficient.cu
    # Plane-only Hermitian repair and read-only checkpoint inspection.
    src/symmetryDirect.cu
    src/imposeSymetry.cu
    src/kernelCheck.cu
    src/phaseShift.cu
    src/RK2_kernels.cu
    src/RK3_kernels.cu
    src/routineCheck.cu
    src/statisticsKernels.cu
    src/directionalCorrelation.cu
    src/velocityPdf.cu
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

# Solver feature choices live in run.conf so the configuration documents the
# executable variant. CMake translates those choices into compile definitions
# for features whose disabled path must compile away completely.
set(HIT_ENABLE_TIMING ON)
set(HIT_ENABLE_GPU_TIMING OFF)
set(HIT_ENABLE_NVTX OFF)
string(REGEX MATCH "timing[ \t\r\n]*:[ \t\r\n]*\\{[^}]*enabled[ \t]*=[ \t]*(true|false)"
       _hit_timing_match "${_hit_run_config}")
if(_hit_timing_match)
    if(CMAKE_MATCH_1 STREQUAL "false")
        set(HIT_ENABLE_TIMING OFF)
    endif()
endif()
string(REGEX MATCH "timing[ \t\r\n]*:[ \t\r\n]*\\{[^}]*gpu[ \t]*=[ \t]*(true|false)"
       _hit_gpu_timing_match "${_hit_run_config}")
if(_hit_gpu_timing_match AND CMAKE_MATCH_1 STREQUAL "true")
    set(HIT_ENABLE_GPU_TIMING ON)
endif()
string(REGEX MATCH "nvtx[ \t\r\n]*:[ \t\r\n]*\\{[^}]*enabled[ \t]*=[ \t]*(true|false)"
       _hit_nvtx_match "${_hit_run_config}")
if(_hit_nvtx_match AND CMAKE_MATCH_1 STREQUAL "true")
    set(HIT_ENABLE_NVTX ON)
endif()
if(HIT_ENABLE_GPU_TIMING AND NOT HIT_ENABLE_TIMING)
    message(FATAL_ERROR "performance.timing.gpu requires performance.timing.enabled=true")
endif()
set_source_files_properties(${HIT_CPU_SOURCES} PROPERTIES LANGUAGE CXX)
target_include_directories(hitMPI PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${HDF5_INCLUDE_DIRS})
target_compile_definitions(hitMPI PRIVATE NSS=${HIT_NSS} RES=${HIT_RES}
    HIT_CONFIG_TIMING_ENABLED=$<BOOL:${HIT_ENABLE_TIMING}>
    HIT_CONFIG_GPU_TIMING_ENABLED=$<BOOL:${HIT_ENABLE_GPU_TIMING}>
    HIT_CONFIG_NVTX_ENABLED=$<BOOL:${HIT_ENABLE_NVTX}>)
if(HIT_ENABLE_TIMING)
    target_compile_definitions(hitMPI PRIVATE HIT_ENABLE_TIMING=1)
endif()
if(HIT_ENABLE_GPU_TIMING)
    target_compile_definitions(hitMPI PRIVATE HIT_ENABLE_GPU_TIMING=1)
endif()
if(HIT_ENABLE_NVTX)
    target_compile_definitions(hitMPI PRIVATE USE_NVTX=1)
endif()
target_link_libraries(hitMPI PRIVATE
    MPI::MPI_CXX
    CUDA::cudart
    CUDA::cufft
    CUDA::cublas
    CUDA::cuda_driver
    ${HDF5_LIBRARIES}
    libconfig::libconfig)
if(HIT_ENABLE_NVTX)
    if(TARGET CUDA::nvtx3)
        target_compile_definitions(hitMPI PRIVATE HIT_USE_NVTX3=1)
        target_link_libraries(hitMPI PRIVATE CUDA::nvtx3)
    elseif(TARGET CUDA::nvToolsExt)
        target_link_libraries(hitMPI PRIVATE CUDA::nvToolsExt)
    else()
        message(FATAL_ERROR "NVTX was enabled in run.conf, but CUDAToolkit exposes no NVTX target")
    endif()
endif()
set_target_properties(hitMPI PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

message(STATUS "HIT configuration: NSS=${HIT_NSS}, RES=${HIT_RES}")
message(STATUS "HIT features: timing=${HIT_ENABLE_TIMING}, GPU timing=${HIT_ENABLE_GPU_TIMING}, NVTX=${HIT_ENABLE_NVTX}")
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
    target_compile_definitions(probe_integration_test PRIVATE
        HIT_CONFIG_TIMING_ENABLED=$<BOOL:${HIT_ENABLE_TIMING}>
        HIT_CONFIG_GPU_TIMING_ENABLED=$<BOOL:${HIT_ENABLE_GPU_TIMING}>
        HIT_CONFIG_NVTX_ENABLED=$<BOOL:${HIT_ENABLE_NVTX}>)
    if(HIT_ENABLE_TIMING)
        target_compile_definitions(probe_integration_test PRIVATE HIT_ENABLE_TIMING=1)
    endif()
    if(HIT_ENABLE_GPU_TIMING)
        target_compile_definitions(probe_integration_test PRIVATE HIT_ENABLE_GPU_TIMING=1)
    endif()
    if(HIT_ENABLE_NVTX)
        target_compile_definitions(probe_integration_test PRIVATE USE_NVTX=1)
        if(TARGET CUDA::nvtx3)
            target_compile_definitions(probe_integration_test PRIVATE HIT_USE_NVTX3=1)
            target_link_libraries(probe_integration_test PRIVATE CUDA::nvtx3)
        else()
            target_link_libraries(probe_integration_test PRIVATE CUDA::nvToolsExt)
        endif()
    endif()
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
    # Statistics now read the shared runtime viscosity; standalone linking needs
    # its definition even though this target does not initialize forcing itself.
    add_executable(statistics_test tests/statistics_test.cu src/statisticsKernels.cu src/runtime_parameters.c)
    target_include_directories(statistics_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(statistics_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(statistics_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cublas CUDA::cufft libconfig::libconfig)
endif()

# Independent generator tests share the existing validation build switch. They
# are not linked into hitMPI and do not select or change simulation forcing.
if(HIT_BUILD_STATISTICS_TESTS)
    add_executable(forcing_alvelius_core_test tests/forcing_alvelius_core_test.cpp)
    target_include_directories(forcing_alvelius_core_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_executable(forcing_alvelius_cuda_test tests/forcing_alvelius_cuda_test.cu src/forcingAlvelius.cu)
    target_include_directories(forcing_alvelius_cuda_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(forcing_alvelius_cuda_test PRIVATE OMPI_SKIP_MPICXX=1)
    target_link_libraries(forcing_alvelius_cuda_test PRIVATE MPI::MPI_CXX CUDA::cudart)
    # Use the MPI C++ wrapper even though this target contains only CUDA sources.
    set_target_properties(forcing_alvelius_cuda_test PROPERTIES LINKER_LANGUAGE CXX)
endif()

if(HIT_BUILD_STATISTICS_TESTS)
    add_executable(forcing_metadata_fixture tests/forcing_metadata_fixture.cpp)
    target_include_directories(forcing_metadata_fixture PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(forcing_metadata_fixture PRIVATE ${HDF5_LIBRARIES})
endif()

# Analytic directional covariance test uses the exact production CUDA backend.
if(HIT_BUILD_STATISTICS_TESTS)
    add_executable(directional_correlation_test
        tests/directional_correlation_test.cu src/directionalCorrelation.cu)
    target_include_directories(directional_correlation_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(directional_correlation_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(directional_correlation_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cublas CUDA::cufft libconfig::libconfig)
    set_target_properties(directional_correlation_test PROPERTIES LINKER_LANGUAGE CXX)
endif()

# Exercise the production hard-link/atomic-publication path without GPU work.
if(HIT_BUILD_STATISTICS_TESTS)
    add_executable(checkpoint_publication_test tests/checkpoint_publication_test.cpp
        src/checkpoint_output.c src/output_paths.c)
    target_include_directories(checkpoint_publication_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(checkpoint_publication_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(checkpoint_publication_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cublas CUDA::cufft libconfig::libconfig)
endif()

# Full-grid PDF fixture uses the production CUDA backend, with an independent
# CPU binary-search reference and padding/nonfinite/boundary coverage.
if(HIT_BUILD_STATISTICS_TESTS)
    add_executable(velocity_pdf_test tests/velocity_pdf_test.cu src/velocityPdf.cu)
    target_include_directories(velocity_pdf_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" ${HDF5_INCLUDE_DIRS})
    target_compile_definitions(velocity_pdf_test PRIVATE NSS=${HIT_NSS} RES=${HIT_RES})
    target_link_libraries(velocity_pdf_test PRIVATE
        MPI::MPI_CXX CUDA::cudart CUDA::cublas CUDA::cufft libconfig::libconfig)
    set_target_properties(velocity_pdf_test PROPERTIES LINKER_LANGUAGE CXX)
endif()

# Portable tests for restart-indexed phase shifts use the production core.
if(HIT_BUILD_STATISTICS_TESTS)
    add_executable(phase_shift_core_test tests/phase_shift_core_test.cpp)
    target_include_directories(phase_shift_core_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
endif()

# Standalone spectral cropper: explicit target only, not part of solver builds.
# Its source and target grid sizes are command-line arguments, not NSS macros.
add_executable(crop_sergio_ic EXCLUDE_FROM_ALL crop_sergio_ic.cu)
target_include_directories(crop_sergio_ic PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(crop_sergio_ic PRIVATE CUDA::cudart CUDA::cufft ${HDF5_LIBRARIES})
