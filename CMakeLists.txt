cmake_minimum_required(VERSION 3.16)
project(wasmnx LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(EMSCRIPTEN)
    add_compile_options(-sMEMORY64=1 -msimd128 -mrelaxed-simd)
    add_link_options(-sMEMORY64=1)
endif()

add_subdirectory(third_party/dynarmic)
add_subdirectory(src/runtime)
add_subdirectory(src/recompiler)
add_subdirectory(src/gpu)
add_subdirectory(src/shader_wgsl)
