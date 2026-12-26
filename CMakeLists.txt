cmake_minimum_required(VERSION 3.16)
project(wasmnx LANGUAGES C CXX)
include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(EMSCRIPTEN)
    add_compile_options(-sMEMORY64=1 -matomics -mbulk-memory -msimd128 -mrelaxed-simd -fwasm-exceptions)
    add_link_options(-sMEMORY64=1 -fwasm-exceptions)
endif()

add_subdirectory(third_party/dynarmic)
add_subdirectory(third_party/opus)
add_subdirectory(third_party/bc7enc)
add_subdirectory(src/audio)
add_subdirectory(src/video)
add_subdirectory(src/shader_wgsl)
add_subdirectory(src/runtime)
add_subdirectory(src/recompiler)
add_subdirectory(src/package)
add_subdirectory(src/gpu)
add_subdirectory(src/interpose)
add_subdirectory(src/firmware)
add_subdirectory(src/emulator)

if(BUILD_TESTING AND NOT EMSCRIPTEN)
    add_executable(video_tests
        tests/video/test_nvdec_vic.cpp
    )
    target_link_libraries(video_tests PRIVATE
        wasmnx_video
        wasmnx_gpu
        wasmnx_runtime
    )
    target_compile_options(video_tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME video_tests COMMAND video_tests)
    set_tests_properties(video_tests PROPERTIES TIMEOUT 30)
endif()
