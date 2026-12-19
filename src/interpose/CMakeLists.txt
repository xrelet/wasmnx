cmake_minimum_required(VERSION 3.16)

# Standalone native build:
#   cmake -S src/interpose -B build-interpose -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-interpose -j && ./build-interpose/test_interpose
#
# Standalone Emscripten WASM64 build (requires Emscripten SDK):
#   source "$EMSDK/emsdk_env.sh"
#   export EM_CACHE="$PWD/build-interpose-wasm/em-cache"
#   emcmake cmake -S src/interpose -B build-interpose-wasm -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-interpose-wasm -j
#   node ./build-interpose-wasm/test_interpose.js
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(wasmnx_interpose_standalone LANGUAGES CXX)
    include(CTest)
endif()

option(WASMNX_BUILD_INTERPOSE_TESTS "Build wasmnx_interpose unit tests" ON)

add_library(wasmnx_interpose STATIC
    nvn_exports_table.cpp
    libc_hooks.cpp
    interpose_registry.cpp
)
target_include_directories(wasmnx_interpose PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
)
target_compile_features(wasmnx_interpose PUBLIC cxx_std_20)
set_target_properties(wasmnx_interpose PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(wasmnx_interpose PRIVATE -Wall -Wextra -Wpedantic)

if(EMSCRIPTEN)
    target_compile_options(wasmnx_interpose PUBLIC -sMEMORY64=1 -msimd128 -mrelaxed-simd)
    target_link_options(wasmnx_interpose PUBLIC -sMEMORY64=1)
endif()

if(WASMNX_BUILD_INTERPOSE_TESTS)
    add_executable(test_interpose
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/interpose/test_interpose.cpp"
    )
    target_link_libraries(test_interpose PRIVATE wasmnx_interpose)
    target_compile_options(test_interpose PRIVATE -Wall -Wextra -Wpedantic)
    if(EMSCRIPTEN)
        set_target_properties(test_interpose PROPERTIES SUFFIX ".mjs")
        target_link_options(test_interpose PRIVATE
            -sMEMORY64=1
            -sEXPORT_ES6=1
            -sALLOW_MEMORY_GROWTH=1
            -sINITIAL_MEMORY=33554432
            -sSTACK_SIZE=1048576
            -sEXIT_RUNTIME=1
        )
    endif()
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        add_test(NAME wasmnx_interpose_tests COMMAND test_interpose)
    endif()
endif()
