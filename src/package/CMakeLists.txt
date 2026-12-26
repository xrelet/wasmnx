add_library(wasmnx_package STATIC
    package_builder.cpp
    ${CMAKE_SOURCE_DIR}/src/loader/nso.cpp
    ${CMAKE_SOURCE_DIR}/src/runtime/fs/crypto.cpp
    ${CMAKE_SOURCE_DIR}/src/runtime/fs/keystore.cpp
    ${CMAKE_SOURCE_DIR}/src/runtime/fs/nca.cpp
    ${CMAKE_SOURCE_DIR}/src/runtime/fs/nsp.cpp
    ${CMAKE_SOURCE_DIR}/src/runtime/fs/pfs0.cpp
    ${CMAKE_SOURCE_DIR}/src/runtime/fs/romfs.cpp
)
target_include_directories(wasmnx_package PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_options(wasmnx_package PRIVATE -Wall -Wextra)

if(EMSCRIPTEN)
    add_executable(wasmnx_package_wasm bindings.cpp)
    target_link_libraries(wasmnx_package_wasm PRIVATE wasmnx_package)
    set_target_properties(wasmnx_package_wasm PROPERTIES
        OUTPUT_NAME "wasmnx_package"
        SUFFIX ".mjs"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    target_link_options(wasmnx_package_wasm PRIVATE
        -lembind
        -sMODULARIZE=1
        -sEXPORT_ES6=1
        -sEXPORT_NAME=createWasmNxPackage
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=67108864
        -sMAXIMUM_MEMORY=4294967296
        -sSTACK_SIZE=1048576
        -sENVIRONMENT=web,worker,node
    )
elseif(BUILD_TESTING)
    add_executable(test_package ${PROJECT_SOURCE_DIR}/tests/package/test_package.cpp)
    target_link_libraries(test_package PRIVATE wasmnx_package)
    add_test(NAME test_package COMMAND test_package)
endif()
