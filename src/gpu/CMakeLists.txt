add_library(wasmnx_gpu STATIC
    texture/block_linear.cpp
    texture/bcn_encoder.cpp
    texture/bc_transcoder.cpp
    shader/maxwell_decoder.cpp
    shader/wgsl_compiler.cpp
    shader/translation_cache.cpp
    nvn/nvn_runtime.cpp
    nvn/nvn_dispatcher.cpp
    gles/glsl_to_wgsl.cpp
    gles/gles_runtime.cpp
    vulkan/spirv_to_wgsl.cpp
    vulkan/vk_runtime.cpp
)

target_include_directories(wasmnx_gpu PUBLIC
    ${PROJECT_SOURCE_DIR}/src
)

target_compile_features(wasmnx_gpu PUBLIC cxx_std_20)
target_link_libraries(wasmnx_gpu PRIVATE wasmnx_bcn wasmnx_bc7decomp)
if(TARGET shader_wgsl)
    target_link_libraries(wasmnx_gpu PUBLIC shader_wgsl)
    target_compile_definitions(wasmnx_gpu PRIVATE WASMNX_HAS_YUZU_SHADER_WGSL=1)

    # Cached translations are only valid for the translator that wrote them.
    file(GLOB_RECURSE translator_sources CONFIGURE_DEPENDS
        ${PROJECT_SOURCE_DIR}/src/shader_wgsl/*.cpp
        ${PROJECT_SOURCE_DIR}/src/shader_wgsl/*.hpp
        ${PROJECT_SOURCE_DIR}/third_party/shader_recompiler/*.cpp
        ${PROJECT_SOURCE_DIR}/third_party/shader_recompiler/*.h
        ${PROJECT_SOURCE_DIR}/third_party/shader_recompiler/*.hpp
        ${PROJECT_SOURCE_DIR}/third_party/shader_recompiler/*.inc
    )
    list(APPEND translator_sources
        ${CMAKE_CURRENT_SOURCE_DIR}/shader/translation_cache.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/nvn/nvn_runtime.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/shader/wgsl_compiler.cpp
    )
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${translator_sources})
    set(translator_hashes "")
    foreach(source ${translator_sources})
        file(SHA256 ${source} source_hash)
        string(APPEND translator_hashes ${source_hash})
    endforeach()
    string(SHA256 translator_version "${translator_hashes}")
    string(SUBSTRING ${translator_version} 0 16 translator_version)
    set_source_files_properties(shader/translation_cache.cpp PROPERTIES
        COMPILE_DEFINITIONS WASMNX_SHADER_TRANSLATOR_VERSION="${translator_version}")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(wasmnx_gpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(EMSCRIPTEN)
    add_executable(wasmnx_gpu_wasm
        nvn/wasm_entry.cpp
    )
    set_target_properties(wasmnx_gpu_wasm PROPERTIES SUFFIX ".mjs")
    target_link_libraries(wasmnx_gpu_wasm PRIVATE wasmnx_gpu)
    target_link_options(wasmnx_gpu_wasm PRIVATE
        -sMEMORY64=1
        -sMODULARIZE=1
        -sEXPORT_ES6=1
        -sALLOW_MEMORY_GROWTH=1
        --no-entry
        "-sEXPORTED_RUNTIME_METHODS=['HEAPU8','HEAPU32']"
        "-sEXPORTED_FUNCTIONS=['_wasmnx_gpu_create','_wasmnx_gpu_destroy','_wasmnx_gpu_get_proc_address','_wasmnx_gpu_invoke','_wasmnx_gpu_cmd_stream_ptr','_wasmnx_gpu_cmd_stream_size','_wasmnx_gpu_cmd_stream_clear','_malloc','_free']"
    )
endif()

option(WASMNX_BUILD_GPU_TESTS "Build WasmNX GPU unit and integration tests" ON)
if(WASMNX_BUILD_GPU_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/gpu/test_gpu.cpp")
    add_executable(wasmnx_gpu_tests
        ${PROJECT_SOURCE_DIR}/tests/gpu/test_gpu.cpp
    )
    target_link_libraries(wasmnx_gpu_tests PRIVATE wasmnx_gpu)
    if(TARGET wasmnx_bc7decomp)
        target_link_libraries(wasmnx_gpu_tests PRIVATE wasmnx_bcn wasmnx_bc7decomp)
        target_compile_definitions(wasmnx_gpu_tests PRIVATE WASMNX_HAS_BCN_TESTS=1)
    endif()
    target_compile_features(wasmnx_gpu_tests PRIVATE cxx_std_20)
    if(EMSCRIPTEN)
        set_target_properties(wasmnx_gpu_tests PROPERTIES SUFFIX ".mjs")
        target_link_options(wasmnx_gpu_tests PRIVATE
            -sMEMORY64=1
            -sEXPORT_ES6=1
            -sALLOW_MEMORY_GROWTH=1
            -sINITIAL_MEMORY=67108864
        )
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(wasmnx_gpu_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(WASMNX_BUILD_GPU_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/gpu/test_gles_vk.cpp")
    add_executable(test_gles_vk
        ${PROJECT_SOURCE_DIR}/tests/gpu/test_gles_vk.cpp
    )
    target_link_libraries(test_gles_vk PRIVATE wasmnx_gpu)
    if(TARGET wasmnx_recompiler)
        target_link_libraries(test_gles_vk PRIVATE wasmnx_recompiler)
        target_compile_definitions(test_gles_vk PRIVATE WASMNX_TEST_WITH_RECOMPILER=1)
    endif()
    target_compile_features(test_gles_vk PRIVATE cxx_std_20)
    if(EMSCRIPTEN)
        set_target_properties(test_gles_vk PROPERTIES SUFFIX ".mjs")
        target_link_options(test_gles_vk PRIVATE
            -sMEMORY64=1
            -sEXPORT_ES6=1
            -sALLOW_MEMORY_GROWTH=1
            -sINITIAL_MEMORY=67108864
        )
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test_gles_vk PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME test_gles_vk COMMAND test_gles_vk)
endif()
