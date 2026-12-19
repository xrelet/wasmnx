cmake_minimum_required(VERSION 3.16)

# Standalone builds use cmake -S src/audio -B build-audio -DCMAKE_CXX_COMPILER=clang++
# With a read-only SDK, export EM_CACHE="$PWD/build-wasm/em-cache" before
# emcmake cmake -S src/audio -B build-wasm and keep it set for the build.
# Or add_subdirectory(src/audio) and link wasmnx_audio from the runtime.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(wasmnx_audio LANGUAGES CXX)
    include(CTest)
endif()

add_library(wasmnx_audio STATIC
    audren_dsp.cpp
    effects.cpp
    kernels.cpp
    sinks.cpp
    update.cpp
    voice.cpp
)
target_include_directories(wasmnx_audio PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(wasmnx_audio PUBLIC cxx_std_20)
set_target_properties(wasmnx_audio PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(wasmnx_audio PRIVATE -Wall -Wextra -Wpedantic)

option(WASMNX_AUDIO_PTHREADS "Enable Emscripten pthreads for standalone audio_tests" OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(WASMNX_AUDIO_PTHREADS ON CACHE BOOL "" FORCE)
endif()

if(EMSCRIPTEN)
    if(WASMNX_AUDIO_PTHREADS)
        target_compile_options(wasmnx_audio PUBLIC -sMEMORY64=1 -pthread -msimd128 -mrelaxed-simd)
        target_link_options(wasmnx_audio PUBLIC -sMEMORY64=1 -pthread)
    else()
        target_compile_options(wasmnx_audio PUBLIC -sMEMORY64=1 -msimd128 -mrelaxed-simd)
        target_link_options(wasmnx_audio PUBLIC -sMEMORY64=1)
    endif()
endif()

if(BUILD_TESTING AND (NOT EMSCRIPTEN OR WASMNX_AUDIO_PTHREADS))
    add_executable(audio_tests ../../tests/audio/audren_tests.cpp)
    target_link_libraries(audio_tests PRIVATE wasmnx_audio)
    target_compile_options(audio_tests PRIVATE -Wall -Wextra -Wpedantic)
    if(EMSCRIPTEN)
        set_target_properties(audio_tests PROPERTIES SUFFIX ".mjs")
        target_link_options(audio_tests PRIVATE -sSTACK_SIZE=1048576 -sEXIT_RUNTIME=1 -sPTHREAD_POOL_SIZE=1)
    else()
        find_package(Threads REQUIRED)
        target_link_libraries(audio_tests PRIVATE Threads::Threads)
    endif()
    add_test(NAME audren_dsp COMMAND audio_tests)
    set_tests_properties(audren_dsp PROPERTIES TIMEOUT 30)
endif()
