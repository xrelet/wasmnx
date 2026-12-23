cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(wasmnx_shader_wgsl LANGUAGES CXX)
endif()

add_subdirectory(../../third_party/shader_recompiler shader_recompiler)

add_library(shader_wgsl STATIC
    maxwell_to_wgsl.cpp
    specialize_branches.cpp
    emit_wgsl.cpp
    emit_alu.cpp
    emit_memory.cpp
    emit_texture.cpp
    emit_warp.cpp)
target_compile_features(shader_wgsl PUBLIC cxx_std_20)
target_include_directories(shader_wgsl PUBLIC ..)
target_link_libraries(shader_wgsl PRIVATE shader_recompiler)
if(EMSCRIPTEN)
    target_compile_options(shader_wgsl INTERFACE -sMEMORY64=1 -msimd128 -mrelaxed-simd -fwasm-exceptions)
    target_link_options(shader_wgsl INTERFACE -sMEMORY64=1 -fwasm-exceptions)
endif()

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(../../tests/shader_wgsl tests)
endif()
