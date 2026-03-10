cmake_minimum_required(VERSION 3.24)
project(ton_vanity_v4r2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(OpenSSL REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Avoid PTX JIT mismatch ("unsupported toolchain") by default:
# build native real GPU code. Can be overridden with -DTON_CUDA_SM=120, etc.
set(TON_CUDA_SM "" CACHE STRING "Force CUDA SM arch (e.g. 120 for RTX 50xx)")
if(TON_CUDA_SM)
  set(CMAKE_CUDA_ARCHITECTURES "${TON_CUDA_SM}-real")
else()
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_executable(ton_vanity_v4r2
  src/main.cu
)
target_include_directories(ton_vanity_v4r2 PRIVATE
  ${OPENSSL_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_ed25519
)
target_link_libraries(ton_vanity_v4r2 PRIVATE OpenSSL::Crypto CUDA::cudart)

if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  target_compile_options(ton_vanity_v4r2 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo>)
endif()
