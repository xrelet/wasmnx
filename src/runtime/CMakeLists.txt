add_library(wasmnx_runtime STATIC
    memory.cpp
    host_helpers.cpp
    process_loader.cpp
    fs/crypto.cpp
    fs/keystore.cpp
    fs/pfs0.cpp
    fs/romfs.cpp
    fs/nca.cpp
    fs/nsp.cpp
    ipc/ipc_message.cpp
    kernel/kernel.cpp
    ldn/ldn_service.cpp
    ldn/virtual_network.cpp
    services/sm.cpp
    services/fsp_srv.cpp
    services/hid.cpp
    services/vi_dispdrv.cpp
    services/am.cpp
    services/apm_set_time_acc.cpp
    services/audren.cpp
    services/friend_service.cpp
    services/icon_resize.cpp
    services/lm_nvdrv_misc.cpp
    services/mii_database.cpp
    services/ro.cpp
    services/system_applets.cpp
)

target_compile_features(wasmnx_runtime PUBLIC cxx_std_20)
target_include_directories(wasmnx_runtime PUBLIC
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/third_party
)
target_link_libraries(wasmnx_runtime PUBLIC dynarmic_a64_ir opus)
target_compile_definitions(wasmnx_runtime PRIVATE WASMNX_HAS_LIBOPUS=1)
if(TARGET wasmnx_audio)
    target_link_libraries(wasmnx_runtime PUBLIC wasmnx_audio)
    target_compile_definitions(wasmnx_runtime PRIVATE WASMNX_HAS_AUDIO_DSP=1)
endif()
if(TARGET wasmnx_video)
    target_link_libraries(wasmnx_runtime PUBLIC wasmnx_video)
endif()

if(EMSCRIPTEN)
    # Build a standalone WASM64 link check executable to verify zero unresolved symbols on em++
    add_executable(wasmnx_runtime_wasm64_check
        ${CMAKE_SOURCE_DIR}/tests/runtime/wasm64_link_check.cpp
    )
    target_link_libraries(wasmnx_runtime_wasm64_check PRIVATE wasmnx_runtime)
    set_target_properties(wasmnx_runtime_wasm64_check PROPERTIES SUFFIX ".mjs")
    target_link_options(wasmnx_runtime_wasm64_check PRIVATE
        -sMEMORY64=1
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=134217728
        -sMAXIMUM_MEMORY=4294967296
    )
else()
    add_executable(test_runtime
        ${CMAKE_SOURCE_DIR}/tests/runtime/test_runtime.cpp
    )
    target_link_libraries(test_runtime PRIVATE wasmnx_runtime)
endif()
