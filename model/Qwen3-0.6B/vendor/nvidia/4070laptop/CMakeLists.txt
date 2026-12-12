cmake_minimum_required(VERSION 3.24)
project(qwen3_06b_megakernel LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)

add_library(qwen3_06b_megakernel SHARED src/qwen3_decode.cu)
target_compile_options(qwen3_06b_megakernel PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo>)
set_target_properties(qwen3_06b_megakernel PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON)
