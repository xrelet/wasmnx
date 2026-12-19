add_executable(test_shader_wgsl test_shader_wgsl.cpp)
target_link_libraries(test_shader_wgsl PRIVATE shader_wgsl)
if(EMSCRIPTEN)
    # The repository package is ESM. This standalone Emscripten launcher uses require().
    set_target_properties(test_shader_wgsl PROPERTIES SUFFIX ".cjs")
    # Only the test runner writes generated modules to the host filesystem.
    target_link_options(test_shader_wgsl PRIVATE
        -sENVIRONMENT=node -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=4MB -sEXIT_RUNTIME=1)
endif()

set(modules "${CMAKE_CURRENT_BINARY_DIR}/wgsl")
file(MAKE_DIRECTORY "${modules}")
add_test(NAME shader_wgsl.translate COMMAND test_shader_wgsl --out-dir "${modules}" WORKING_DIRECTORY "${modules}")
set_tests_properties(shader_wgsl.translate PROPERTIES FIXTURES_SETUP shader_modules TIMEOUT 60)

# Build the image under validator/ and pass -DWASMNX_NAGA_IMAGE=wasmnx-naga
# to validate the actual output of either the native or the Node WASM64 test.
set(WASMNX_NAGA_IMAGE "" CACHE STRING "Docker image containing naga-cli for WGSL validation")
if(WASMNX_NAGA_IMAGE)
    add_test(NAME shader_wgsl.validate COMMAND docker run --rm --network none
        -v "${modules}:/w:ro" "${WASMNX_NAGA_IMAGE}" sh -ec "naga --bulk-validate /w/*.wgsl")
    set_tests_properties(shader_wgsl.validate PROPERTIES FIXTURES_REQUIRED shader_modules TIMEOUT 60)
endif()

# Optional semantic checks on a software WebGPU adapter, without any JS packages.
set(WASMNX_WEBGPU_CHROME "" CACHE FILEPATH "Chrome executable for WebGPU readback tests")
if(WASMNX_WEBGPU_CHROME)
    find_program(WASMNX_NODE node NO_CMAKE_FIND_ROOT_PATH REQUIRED)
    add_test(NAME shader_wgsl.webgpu COMMAND "${WASMNX_NODE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/webgpu.mjs" "${WASMNX_WEBGPU_CHROME}"
        WORKING_DIRECTORY "${modules}")
    set_tests_properties(shader_wgsl.webgpu PROPERTIES FIXTURES_REQUIRED shader_modules TIMEOUT 45)
endif()
