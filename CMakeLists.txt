cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(TensaraProblems LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(DEFINED CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCHITECTURES}")
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

add_library(tensara_harness INTERFACE)
target_include_directories(tensara_harness INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(tensara_harness INTERFACE CUDA::cudart)

function(add_tensara_problem target_name)
  add_executable(${target_name} ${ARGN})
  target_link_libraries(${target_name} PRIVATE tensara_harness)
  target_compile_options(${target_name} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
endfunction()

add_tensara_problem(vec_add
  problems/vec_add/main.cu
  problems/vec_add/kernel.cu
)

add_tensara_problem(1d_conv
  problems/1d_conv/main.cu
  problems/1d_conv/kernel.cu
)

add_tensara_problem(matvec
  problems/matvec/main.cu
  problems/matvec/kernel.cu
)
