cmake_minimum_required(VERSION 3.16)

# Standalone native build:
#   cmake -S src/firmware -B build-firmware -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
# Standalone Emscripten WASM64 build:
#   EM_CACHE="$PWD/build-firmware-wasm/em-cache" emcmake cmake -S src/firmware -B build-firmware-wasm -DCMAKE_BUILD_TYPE=Release
# Integrated build:
#   add_subdirectory(src/firmware) from root CMakeLists.txt (links existing wasmnx_runtime target).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(wasmnx_firmware LANGUAGES CXX)
    include(CTest)
endif()

option(WASMNX_FIRMWARE_BUILD_TESTS "Build wasmnx_firmware test executable" ON)

add_library(wasmnx_firmware STATIC
    zip_reader.cpp
    shared_font.cpp
    timezone.cpp
    firmware.cpp
)

target_include_directories(wasmnx_firmware PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
)
target_compile_features(wasmnx_firmware PUBLIC cxx_std_20)
set_target_properties(wasmnx_firmware PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(wasmnx_firmware PRIVATE -Wall -Wextra -Wpedantic)

if(EMSCRIPTEN)
    target_compile_options(wasmnx_firmware PUBLIC -sMEMORY64=1 -msimd128 -mrelaxed-simd)
    target_link_options(wasmnx_firmware PUBLIC -sMEMORY64=1)
endif()

if(TARGET wasmnx_runtime)
    target_link_libraries(wasmnx_firmware PUBLIC wasmnx_runtime)
else()
    add_library(wasmnx_firmware_fs STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/fs/crypto.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/fs/keystore.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/fs/pfs0.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/fs/romfs.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/fs/nca.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/fs/nsp.cpp"
    )
    target_include_directories(wasmnx_firmware_fs PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
    target_compile_features(wasmnx_firmware_fs PUBLIC cxx_std_20)
    set_target_properties(wasmnx_firmware_fs PROPERTIES CXX_EXTENSIONS OFF)
    if(EMSCRIPTEN)
        target_compile_options(wasmnx_firmware_fs PUBLIC -sMEMORY64=1 -msimd128 -mrelaxed-simd)
        target_link_options(wasmnx_firmware_fs PUBLIC -sMEMORY64=1)
    endif()
    target_link_libraries(wasmnx_firmware PUBLIC wasmnx_firmware_fs)
endif()

if(WASMNX_FIRMWARE_BUILD_TESTS)
    add_executable(test_firmware
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/firmware/test_firmware.cpp"
    )
    target_link_libraries(test_firmware PRIVATE wasmnx_firmware)
    if(TARGET wasmnx_recompiler)
        target_link_libraries(test_firmware PRIVATE wasmnx_recompiler)
        target_compile_definitions(test_firmware PRIVATE WASMNX_FIRMWARE_TEST_HAS_RECOMPILER=1)
    endif()
    target_compile_features(test_firmware PRIVATE cxx_std_20)
    set_target_properties(test_firmware PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(test_firmware PRIVATE -Wall -Wextra -Wpedantic)

    if(EMSCRIPTEN)
        set_target_properties(test_firmware PROPERTIES SUFFIX ".mjs")
        target_link_options(test_firmware PRIVATE
            -sMEMORY64=1
            -sSTACK_SIZE=1048576
            -sALLOW_MEMORY_GROWTH=1
            -sINITIAL_MEMORY=134217728
            -sMAXIMUM_MEMORY=4294967296
            -sEXIT_RUNTIME=1
        )
    else()
        if(BUILD_TESTING)
            add_test(NAME firmware_tests COMMAND test_firmware)
            set_tests_properties(firmware_tests PROPERTIES TIMEOUT 60)
        endif()
    endif()
endif()
