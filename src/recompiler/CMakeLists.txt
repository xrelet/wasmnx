add_library(wasmnx_recompiler STATIC
    ${CMAKE_SOURCE_DIR}/src/loader/nso.cpp
    wasm_writer.cpp
    interpose.cpp
    cfg.cpp
    ir_to_wasm.cpp
    reg_flow.cpp
    structure.cpp
    recompiler.cpp
)

target_include_directories(wasmnx_recompiler PUBLIC
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(wasmnx_recompiler PUBLIC
    dynarmic_a64_ir
)

target_compile_options(wasmnx_recompiler PRIVATE
    -Wall
    -Wextra
    -Wno-unused-parameter
)

if(EMSCRIPTEN)
    add_executable(wasmnx_recomp_wasm
        ${CMAKE_SOURCE_DIR}/src/wasm_api/bindings.cpp
    )
    target_link_libraries(wasmnx_recomp_wasm PRIVATE wasmnx_recompiler)
    set_target_properties(wasmnx_recomp_wasm PROPERTIES
        OUTPUT_NAME "wasmnx_recomp_wasm"
        SUFFIX ".mjs"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    target_link_options(wasmnx_recomp_wasm PRIVATE
        -lembind
        -sMEMORY64=1
        -sMODULARIZE=1
        -sEXPORT_ES6=1
        -sEXPORT_NAME=createWasmNxRecompiler
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=134217728
        -sMAXIMUM_MEMORY=4294967296
        -sSTACK_SIZE=4194304
        -sENVIRONMENT=web,worker,node
        "-sEXPORTED_RUNTIME_METHODS=['getExceptionMessage']"
    )
else()
    add_executable(wasmnx_recomp
        ${CMAKE_SOURCE_DIR}/src/cli/main.cpp
    )
    target_link_libraries(wasmnx_recomp PRIVATE wasmnx_recompiler)
    set_target_properties(wasmnx_recomp PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    if(BUILD_TESTING)
        add_executable(test_cfg ${PROJECT_SOURCE_DIR}/tests/recompiler/test_cfg.cpp)
        target_link_libraries(test_cfg PRIVATE wasmnx_recompiler)
        add_test(NAME test_cfg COMMAND test_cfg)
    endif()
endif()
