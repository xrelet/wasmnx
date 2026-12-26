add_library(wasmnx_emulator_lib STATIC
    emulator.cpp
)

target_include_directories(wasmnx_emulator_lib PUBLIC
    ${PROJECT_SOURCE_DIR}/src
)
target_compile_features(wasmnx_emulator_lib PUBLIC cxx_std_20)
target_link_libraries(wasmnx_emulator_lib PUBLIC
    wasmnx_runtime
    wasmnx_recompiler
    wasmnx_gpu
    wasmnx_interpose
    wasmnx_firmware
)

if(EMSCRIPTEN)
    add_executable(wasmnx_emulator
        wasm_entry.cpp
    )
    set_target_properties(wasmnx_emulator PROPERTIES
        SUFFIX ".mjs"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/core_worker_post.js"
    )
    target_link_libraries(wasmnx_emulator PRIVATE wasmnx_emulator_lib)
    target_link_options(wasmnx_emulator PRIVATE
        -sMEMORY64=1
        -pthread
        -sPTHREAD_POOL_SIZE=0
        -sMODULARIZE=1
        -sEXPORT_ES6=1
        -sALLOW_MEMORY_GROWTH=1
        -sINITIAL_MEMORY=67108864
        -sMAXIMUM_MEMORY=4294967296
        -sSTACK_SIZE=2097152
        -fwasm-exceptions
        --no-entry
        --post-js ${CMAKE_CURRENT_SOURCE_DIR}/core_worker_post.js
        "-sEXPORTED_RUNTIME_METHODS=['wasmExports','wasmMemory','HEAPU8','HEAPU32','HEAPF32','UTF8ToString','stringToUTF8','lengthBytesUTF8','getExceptionMessage','PThread']"
        "-sEXPORTED_FUNCTIONS=['_malloc','_free','_wasmnx_emu_create','_wasmnx_emu_destroy','_wasmnx_emu_reduce_memory_use','_wasmnx_emu_release_boot_scratch','_wasmnx_emu_program_id','_wasmnx_emu_savedata_dirty','_wasmnx_emu_export_savedata_size','_wasmnx_emu_export_savedata_ptr','_wasmnx_emu_import_savedata','_wasmnx_emu_shader_cache_version','_wasmnx_emu_load_shader_cache','_wasmnx_emu_take_shader_cache','_wasmnx_emu_shader_cache_ptr','_wasmnx_emu_enable_shader_dump','_wasmnx_emu_take_shader_dump','_wasmnx_emu_shader_dump_ptr','_wasmnx_emu_ram_base_ptr','_wasmnx_emu_main_ctx_ptr','_wasmnx_emu_entry_pc','_wasmnx_emu_load_nso','_wasmnx_emu_load_nsp','_wasmnx_emu_begin_load_nsp_streamed','_wasmnx_emu_step_load_nsp_streamed','_wasmnx_emu_blob_pending','_wasmnx_emu_blob_pending_ctx','_wasmnx_emu_blob_pending_id','_wasmnx_emu_blob_pending_offset','_wasmnx_emu_blob_pending_size','_wasmnx_emu_blob_pending_id_ctx','_wasmnx_emu_blob_pending_offset_ctx','_wasmnx_emu_blob_pending_size_ctx','_wasmnx_emu_blob_staging_ptr','_wasmnx_emu_blob_feed_chunk','_wasmnx_emu_retry_pending_svc','_wasmnx_emu_load_firmware','_wasmnx_emu_load_firmware_take','_wasmnx_emu_begin_load_firmware_streamed','_wasmnx_emu_step_load_firmware_streamed','_wasmnx_emu_firmware_manifest_json','_wasmnx_emu_firmware_display_title','_wasmnx_emu_firmware_display_version','_wasmnx_emu_export_system_version_ptr','_wasmnx_emu_export_shared_font_ptr','_wasmnx_emu_export_shared_font_size','_wasmnx_emu_export_shared_font_table_ptr','_wasmnx_emu_attach_preloaded_firmware','_wasmnx_emu_export_sysdata_romfs_size','_wasmnx_emu_export_sysdata_romfs_ptr','_wasmnx_emu_attach_preloaded_sysdata','_wasmnx_emu_load_firmware_applet','_wasmnx_emu_load_firmware_applet_take','_wasmnx_emu_register_title','_wasmnx_emu_register_title_from_nsp','_wasmnx_emu_register_vgc_title','_wasmnx_emu_clear_titles','_wasmnx_emu_extract_nsp_metadata','_wasmnx_emu_extracted_meta_json','_wasmnx_emu_extracted_cnmt_ptr','_wasmnx_emu_extracted_cnmt_size','_wasmnx_emu_extracted_nacp_ptr','_wasmnx_emu_extracted_nacp_size','_wasmnx_emu_extracted_icon_ptr','_wasmnx_emu_extracted_icon_size','_wasmnx_emu_clear_applet_in_data','_wasmnx_emu_push_applet_in_data','_wasmnx_emu_pop_applet_out_data_size','_wasmnx_emu_pop_applet_out_data_ptr','_wasmnx_emu_pop_applet_interactive_out_data_size','_wasmnx_emu_pop_applet_interactive_out_data_ptr','_wasmnx_emu_push_applet_interactive_in_data','_wasmnx_emu_push_caller_interactive_out_data','_wasmnx_emu_pop_caller_interactive_in_data_size','_wasmnx_emu_pop_caller_interactive_in_data_ptr','_wasmnx_emu_set_lle_library_applets_available','_wasmnx_emu_set_caller_applet_identity','_wasmnx_emu_pop_pending_applet','_wasmnx_emu_pending_applet_mode','_wasmnx_emu_pending_applet_suspend_caller','_wasmnx_emu_take_wound_state','_wasmnx_emu_wound_state_ptr','_wasmnx_emu_restore_wound_state','_wasmnx_emu_focus_suspend_mask','_wasmnx_emu_set_capture_image','_wasmnx_emu_pending_applet_in_data_count','_wasmnx_emu_pending_applet_in_data_ptr','_wasmnx_emu_pending_applet_in_data_size','_wasmnx_emu_clear_pending_completion_out_data','_wasmnx_emu_push_completion_out_data','_wasmnx_emu_complete_library_applet','_wasmnx_emu_applet_exit_requested','_wasmnx_emu_push_applet_message','_wasmnx_emu_set_focus_state','_wasmnx_emu_set_application_running','_wasmnx_emu_clear_requested_launch_title_id','_wasmnx_emu_pop_host_window_event','_wasmnx_emu_fatal_error_json','_wasmnx_emu_overlay_status','_wasmnx_emu_home_button_block_mask','_wasmnx_emu_push_ovln_message','_wasmnx_emu_notify_friend_online','_wasmnx_emu_requested_launch_title_id','_wasmnx_emu_consume_requested_launch_user_uid','_wasmnx_emu_set_nacp_launch_flags','_wasmnx_emu_loaded_logo_png_ptr','_wasmnx_emu_loaded_logo_png_size','_wasmnx_emu_loaded_logo_gif_ptr','_wasmnx_emu_loaded_logo_gif_size','_wasmnx_emu_set_logo_assets','_wasmnx_emu_module_count','_wasmnx_emu_module_base_va','_wasmnx_emu_module_name','_wasmnx_emu_module_raw_ptr','_wasmnx_emu_module_raw_size','_wasmnx_emu_set_trace','_wasmnx_emu_build_trampolines','_wasmnx_emu_trampolines_ptr','_wasmnx_emu_trampolines_size','_wasmnx_emu_trampolines_json','_wasmnx_emu_recompile_module','_wasmnx_emu_module_wasm_ptr','_wasmnx_emu_module_wasm_size','_wasmnx_emu_module_meta_json','_wasmnx_emu_register_dispatch','_wasmnx_emu_unregister_dispatch_range','_wasmnx_emu_pending_dynamic_module_count','_wasmnx_emu_pending_unloaded_module_count','_wasmnx_emu_pop_pending_dynamic_module','_wasmnx_emu_dynamic_module_meta_json','_wasmnx_emu_dynamic_module_raw_ptr','_wasmnx_emu_dynamic_module_raw_size','_wasmnx_emu_pop_unloaded_dynamic_module','_wasmnx_emu_drain_gpu_cmds','_wasmnx_emu_gpu_drain_ready','_wasmnx_emu_last_gpu_bank','_wasmnx_emu_gpu_cmds_ptr','_wasmnx_emu_gpu_cmds_ptr_bank','_wasmnx_emu_gpu_drain_complete','_wasmnx_emu_drain_audio_f32','_wasmnx_emu_audio_ptr','_wasmnx_emu_set_audio_buffered','_wasmnx_emu_video_pending_count','_wasmnx_emu_video_pop_job_json','_wasmnx_emu_video_write_guest_bytes','_wasmnx_emu_gpu_readback_count','_wasmnx_emu_gpu_pop_readback_json','_wasmnx_emu_complete_sample_report','_wasmnx_emu_complete_target_read','_wasmnx_bcn_encode_rgba8','_wasmnx_bc_to_astc','_wasmnx_bc_unpack','_wasmnx_emu_log_count','_wasmnx_emu_get_log','_wasmnx_emu_last_error','_wasmnx_emu_describe_threads','_wasmnx_emu_svc_count','_wasmnx_emu_interpose_count','_wasmnx_emu_thread_count','_wasmnx_emu_thread_ctx_ptr','_wasmnx_emu_thread_state','_wasmnx_emu_thread_host_core','_wasmnx_emu_thread_priority','_wasmnx_emu_set_worker_core_id','_wasmnx_emu_spawn_core_worker','_wasmnx_emu_is_core_worker_ready','_wasmnx_emu_poll_scheduler','_wasmnx_emu_next_deadline_ms','_wasmnx_emu_start_replay_thread','_wasmnx_emu_queued_presents','_wasmnx_emu_gpu_frame_ready','_wasmnx_emu_signal_vsync','_wasmnx_emu_write_hid','_wasmnx_emu_set_pad_input','_wasmnx_emu_set_touch_input','_wasmnx_emu_set_settings_json','_wasmnx_emu_settings_dirty','_wasmnx_emu_get_settings_json','_wasmnx_emu_net_set_enabled','_wasmnx_emu_net_configure','_wasmnx_emu_net_pending','_wasmnx_emu_net_pop_outbound','_wasmnx_emu_net_out_ptr','_wasmnx_emu_net_in_ptr','_wasmnx_emu_net_push_inbound','_wasmnx_emu_net_peer_lost','_wasmnx_emu_set_friends','_wasmnx_emu_net_ldn_state','_wasmnx_host_svc','_wasmnx_host_resolve_pc','_wasmnx_host_interpose','_wasmnx_host_mem_read_slow','_wasmnx_host_mem_write_slow','_wasmnx_host_mem_read_128','_wasmnx_host_mem_write_128','_wasmnx_host_excl_read','_wasmnx_host_excl_write','_wasmnx_host_excl_read_128','_wasmnx_host_excl_write_128','_wasmnx_host_excl_clear','_wasmnx_host_get_cntpct','_wasmnx_host_data_cache_op','_wasmnx_host_exception_raised','_wasmnx_host_fallback_block','_wasmnx_host_fp_helper','_wasmnx_host_vec_helper']"
    )
elseif(BUILD_TESTING)
    add_executable(test_multicore
        ${PROJECT_SOURCE_DIR}/tests/emulator/test_multicore.cpp
    )
    target_link_libraries(test_multicore PRIVATE wasmnx_emulator_lib)
    add_test(NAME test_multicore COMMAND test_multicore)
    set_tests_properties(test_multicore PROPERTIES TIMEOUT 30)
endif()
