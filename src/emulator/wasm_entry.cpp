#ifdef __EMSCRIPTEN__

#include <emscripten.h>
#include <pthread.h>
#include <wasm_simd128.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "common/abi.hpp"
#include "emulator/emulator.hpp"
#include "gpu/texture/bc_transcoder.hpp"
#include "gpu/texture/bcn_encoder.hpp"
#include "runtime/ldn/virtual_network.hpp"
#include "runtime/services/friend_service.hpp"

namespace {

std::unique_ptr<wasmnx::emulator::WasmNxEmulator> g_emu;
wasmnx::runtime::HostPadStates g_pad_states{};
wasmnx::runtime::HostMotionState g_motion_state{};
std::array<wasmnx::runtime::HidVibrationValue, 2> g_vibration{};
wasmnx::emulator::TrampolineModule g_trampolines;
std::array<wasmnx::u32, 3> g_present_hook_ids{};
std::string g_trampolines_json;
std::array<std::vector<wasmnx::u8>, 2> g_last_gpu_streams;
std::atomic<uint32_t> g_last_gpu_bank{0};
std::string g_last_log;
std::vector<wasmnx::f32> g_audio_scratch;
wasmnx::video::VideoJob g_active_video_job;
std::string g_active_video_job_json;
wasmnx::runtime::HorizonServices::DynamicNroModuleInfo g_active_dyn_mod;
std::string g_active_dyn_mod_json;
std::string g_active_gpu_readback_json;
std::vector<wasmnx::u8> g_last_applet_out_data;
std::vector<wasmnx::u8> g_last_applet_interactive_out_data;
std::vector<wasmnx::u8> g_last_caller_interactive_in_data;
wasmnx::runtime::PendingLibraryAppletRequest g_pending_applet_req;
std::vector<wasmnx::u8> g_wound_state;
std::vector<std::vector<wasmnx::u8>> g_pending_completion_out_data;
std::string g_firmware_manifest_json;
std::string g_fatal_error_json;
std::string g_firmware_display_title;
std::string g_firmware_display_version;
std::array<uint32_t, 21> g_exported_font_table{};
std::vector<wasmnx::u8> g_last_sysdata_romfs;
std::vector<wasmnx::u8> g_last_savedata_archive;
std::vector<wasmnx::u8> g_new_shader_cache_entries;
std::vector<wasmnx::u8> g_shader_dump;
wasmnx::emulator::ExtractedNspMetadata g_extracted_meta;
std::string g_extracted_meta_json;
std::string g_last_settings_json;
thread_local std::string g_last_exception;

constexpr uint32_t kMaxCoreWorkers = 4;
std::array<std::atomic<uint32_t>, kMaxCoreWorkers> g_core_worker_ready{};

std::string EscapeJsonString(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void RecordException(const char* op, const std::exception& e) {
    g_last_exception = std::string(op) + ": " + (e.what() ? e.what() : "std::exception");
}

void RecordUnknownException(const char* op) {
    g_last_exception = std::string(op) + ": unknown C++ exception";
}

// JS hook writing biased PTEs atomically into the external shared Memory 1 ("pt")
EM_JS(void, js_write_pt_u64, (uint64_t page_index, uint64_t biased_pte), {
    if (Module._ptView) {
        Atomics.store(Module._ptView, Number(page_index), biased_pte);
    }
});

// Installed on each spawned Emscripten pthread Core Worker before unwinding into live JS event loop.
EM_JS(void, js_core_worker_install_attach_hook, (uint32_t core_id), {
    if (typeof self === 'undefined' || self.__wasmnxAttachHookInstalled) return;
    self.__wasmnxAttachHookInstalled = true;
    var origOnMessage = self.onmessage;
    self.onmessage = function(e) {
        if (e && e.data && e.data.cmd === 'wasmnx-core-attach') {
            if (typeof globalThis.__wasmnxCoreWorkerAttach === 'function') {
                globalThis.__wasmnxCoreWorkerAttach(Module, e.data, core_id);
            }
            return;
        }
        if (origOnMessage) return origOnMessage(e);
    };
});

void* CoreWorkerThreadEntry(void* arg) {
    const uint32_t core_id = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(arg));
    wasmnx::runtime::HorizonKernel::SetCurrentWorkerCoreId(core_id);
    js_core_worker_install_attach_hook(core_id);
    if (core_id < kMaxCoreWorkers) {
        g_core_worker_ready[core_id].store(1u, std::memory_order_release);
    }
    // Keep the Emscripten pthread worker alive on its own 2 MiB linear stack & TLS
    // so it can execute JSPI guest fibers from its dedicated MessagePort event loop.
    emscripten_exit_with_live_runtime();
    return nullptr;
}

void EmscriptenPteMirror(void*, wasmnx::u64 page_index, wasmnx::u64 biased_pte) {
    js_write_pt_u64(page_index, biased_pte);
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_create(uint64_t ram_bytes, uint32_t system_applet_profile) {
    g_last_exception.clear();
    try {
        auto profile = system_applet_profile
                           ? wasmnx::runtime::ServiceProfile::SystemApplet
                           : wasmnx::runtime::ServiceProfile::Application;
        g_emu = std::make_unique<wasmnx::emulator::WasmNxEmulator>(ram_bytes, profile);
        const auto ram_bias = reinterpret_cast<wasmnx::u64>(g_emu->Memory().RamData());
        g_emu->Memory().SetPteMirror(&EmscriptenPteMirror, nullptr, ram_bias);
        return 1;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_create", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_create");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_reduce_memory_use() {
    if (g_emu) g_emu->ReduceMemoryUse();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_destroy() {
    for (auto& ready : g_core_worker_ready) {
        ready.store(0u, std::memory_order_release);
    }
    g_trampolines = {};
    g_trampolines_json = {};
    g_last_gpu_streams[0] = {};
    g_last_gpu_streams[1] = {};
    g_last_gpu_bank.store(0u, std::memory_order_release);
    g_last_log = {};
    g_audio_scratch = {};
    g_active_video_job = {};
    g_active_video_job_json = {};
    g_active_dyn_mod = {};
    g_active_dyn_mod_json = {};
    g_active_gpu_readback_json = {};
    g_last_applet_out_data = {};
    g_last_applet_interactive_out_data = {};
    g_last_caller_interactive_in_data = {};
    g_pending_applet_req = {};
    g_pending_completion_out_data = {};
    g_firmware_manifest_json = {};
    g_fatal_error_json = {};
    g_firmware_display_title = {};
    g_firmware_display_version = {};
    g_last_sysdata_romfs = {};
    g_last_savedata_archive = {};
    g_extracted_meta = {};
    g_extracted_meta_json = {};
    g_last_settings_json = {};
    g_last_exception = {};
    wasmnx::runtime::ldn::DefaultNetwork().Reset();
    g_emu.reset();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_release_boot_scratch() {
    g_trampolines = {};
    g_trampolines_json = {};
    if (g_emu) {
        g_emu->ReleaseBootScratch();
    }
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_program_id() {
    return g_emu ? g_emu->Kernel().Process().ProgramId() : 0;
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_savedata_dirty() {
    if (!g_emu) return 0;
    auto fs = g_emu->Services().SaveDataFs();
    return (fs && fs->ConsumeDirty()) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_export_savedata_size() {
    g_last_exception.clear();
    g_last_savedata_archive.clear();
    if (!g_emu) return 0;
    auto fs = g_emu->Services().SaveDataFs();
    if (!fs) return 0;
    try {
        g_last_savedata_archive = fs->Serialize();
        return static_cast<uint32_t>(g_last_savedata_archive.size());
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_export_savedata_size", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_export_savedata_size");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_export_savedata_ptr() {
    return g_last_savedata_archive.data();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_import_savedata(const uint8_t* ptr, uint32_t len) {
    g_last_exception.clear();
    if (!g_emu || !ptr || len == 0) return 0;
    auto fs = g_emu->Services().SaveDataFs();
    if (!fs) return 0;
    try {
        return fs->Deserialize({ptr, len}) ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_import_savedata", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_import_savedata");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_shader_cache_version() {
    return wasmnx::gpu::ShaderTranslationCache::Version();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_load_shader_cache(const uint8_t* ptr, uint32_t len) {
    if (g_emu && ptr) g_emu->Gpu().Runtime().TranslationCache().Load({ptr, len});
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_take_shader_cache() {
    g_new_shader_cache_entries.clear();
    if (g_emu) g_new_shader_cache_entries = g_emu->Gpu().Runtime().TranslationCache().TakePending();
    return static_cast<uint32_t>(g_new_shader_cache_entries.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_shader_cache_ptr() {
    return g_new_shader_cache_entries.data();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_enable_shader_dump() {
    if (g_emu) g_emu->Gpu().Runtime().Dump().Enable();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_take_shader_dump() {
    g_shader_dump.clear();
    if (g_emu) g_shader_dump = g_emu->Gpu().Runtime().Dump().Take();
    return static_cast<uint32_t>(g_shader_dump.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_shader_dump_ptr() {
    return g_shader_dump.data();
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_ram_base_ptr() {
    return g_emu ? reinterpret_cast<uint64_t>(g_emu->Memory().RamData()) : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_main_ctx_ptr() {
    if (!g_emu) return 0;
    auto* ctx = g_emu->MainThreadContext();
    return ctx ? reinterpret_cast<uint64_t>(ctx) : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_entry_pc() {
    return g_emu ? g_emu->EntryPc() : 0;
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_load_nso(const char* name, const uint8_t* bytes, uint64_t len, uint64_t stack_size) {
    g_last_exception.clear();
    if (!g_emu || !bytes || len == 0) return 0;
    try {
        return g_emu->LoadSingleNso(name ? name : "main", {bytes, static_cast<size_t>(len)},
                                    stack_size ? stack_size : 0x100000ULL)
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_load_nso", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_load_nso");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_load_nsp(const uint8_t* base_bytes, uint64_t base_len,
                                             const uint8_t* upd_bytes, uint64_t upd_len,
                                             const char* prod_keys, const char* title_keys) {
    g_last_exception.clear();
    if (!g_emu || !base_bytes || base_len == 0) return 0;
    try {
        std::span<const wasmnx::u8> base{base_bytes, static_cast<size_t>(base_len)};
        std::span<const wasmnx::u8> upd;
        if (upd_bytes && upd_len > 0) upd = {upd_bytes, static_cast<size_t>(upd_len)};
        return g_emu->LoadNspBuffers(base, upd,
                                     prod_keys ? prod_keys : "",
                                     title_keys ? title_keys : "")
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_load_nsp", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_load_nsp");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_begin_load_nsp_streamed(uint64_t base_size, uint64_t update_size,
                                                            const char* prod_keys, const char* title_keys) {
    g_last_exception.clear();
    if (!g_emu || base_size == 0) return 0;
    try {
        return g_emu->BeginLoadNspStreamed(base_size, update_size,
                                           prod_keys ? prod_keys : "",
                                           title_keys ? title_keys : "")
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_begin_load_nsp_streamed", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_begin_load_nsp_streamed");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_step_load_nsp_streamed() {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        return g_emu->StepLoadNspStreamed();
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_step_load_nsp_streamed", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_step_load_nsp_streamed");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_blob_pending() {
    return (g_emu && g_emu->HasPendingBlobRead()) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_blob_pending_ctx(wasmnx::abi::CpuContext* ctx) {
    return (g_emu && ctx && g_emu->HasPendingBlobReadForThread(ctx->thread_id)) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_blob_pending_id() {
    return g_emu ? g_emu->BlobPendingId() : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_blob_pending_offset() {
    return g_emu ? g_emu->BlobPendingOffset() : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_blob_pending_size() {
    return g_emu ? g_emu->BlobPendingSize() : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_blob_pending_id_ctx(wasmnx::abi::CpuContext* ctx) {
    return (g_emu && ctx) ? g_emu->BlobPendingIdForThread(ctx->thread_id) : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_blob_pending_offset_ctx(wasmnx::abi::CpuContext* ctx) {
    return (g_emu && ctx) ? g_emu->BlobPendingOffsetForThread(ctx->thread_id) : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_blob_pending_size_ctx(wasmnx::abi::CpuContext* ctx) {
    return (g_emu && ctx) ? g_emu->BlobPendingSizeForThread(ctx->thread_id) : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_blob_staging_ptr(uint32_t size) {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        return reinterpret_cast<uint64_t>(g_emu->BlobStagingPtr(size));
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_blob_staging_ptr", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_blob_staging_ptr");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_blob_feed_chunk(uint32_t blob_id, uint64_t offset, uint32_t actual_size) {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        return g_emu->BlobFeedChunk(blob_id, offset, actual_size) ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_blob_feed_chunk", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_blob_feed_chunk");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_retry_pending_svc(wasmnx::abi::CpuContext* ctx) {
    g_last_exception.clear();
    if (!g_emu || !ctx) return 0;
    try {
        return g_emu->RetryPendingSvc(ctx) ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_retry_pending_svc", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_retry_pending_svc");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_load_firmware_take(uint8_t* zip_bytes, uint64_t zip_len,
                                                       const char* prod_keys) {
    g_last_exception.clear();
    if (!zip_bytes || zip_len == 0) {
        if (zip_bytes) std::free(zip_bytes);
        return 0;
    }
    auto storage = std::make_shared<wasmnx::runtime::fs::OwnedMallocStorage>(
        zip_bytes, static_cast<size_t>(zip_len));
    if (!g_emu) return 0;
    try {
        const bool ok = g_emu->LoadFirmwareZipStorage(std::move(storage), prod_keys ? prod_keys : "");
        if (ok) {
            g_firmware_display_title = g_emu->FirmwareDisplayTitle();
            g_firmware_display_version = g_emu->FirmwareDisplayVersion();
        }
        return ok ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_load_firmware_take", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_load_firmware_take");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_begin_load_firmware_streamed(uint64_t zip_size, const char* prod_keys) {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        return g_emu->BeginLoadFirmwareStreamed(zip_size, prod_keys ? prod_keys : "") ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_begin_load_firmware_streamed", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_begin_load_firmware_streamed");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_step_load_firmware_streamed() {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        return g_emu->StepLoadFirmwareStreamed();
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_step_load_firmware_streamed", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_step_load_firmware_streamed");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_firmware_manifest_json() {
    g_firmware_manifest_json.clear();
    if (!g_emu || !g_emu->Firmware()) {
        g_firmware_manifest_json = "{}";
        return g_firmware_manifest_json.c_str();
    }
    const auto* fw = g_emu->Firmware();
    std::string out = "{\"applets\":{";
    bool first = true;
    for (const auto& a : fw->Applets()) {
        if (!first) out += ',';
        first = false;
        char pid_buf[24];
        std::snprintf(pid_buf, sizeof(pid_buf), "%016llx",
                      static_cast<unsigned long long>(a.program_id));
        out += '"';
        out += pid_buf;
        out += "\":\"";
        out += EscapeJsonString(a.nca_entry);
        out += '"';
    }
    out += "},\"sysdata\":{";
    first = true;
    for (const auto& [did, info] : fw->SystemDataEntries()) {
        if (!first) out += ',';
        first = false;
        char did_buf[24];
        std::snprintf(did_buf, sizeof(did_buf), "%016llx",
                      static_cast<unsigned long long>(did));
        out += '"';
        out += did_buf;
        out += "\":{\"entry\":\"";
        out += EscapeJsonString(info.nca_entry);
        out += "\",\"size\":";
        out += std::to_string(info.nca_size);
        out += '}';
    }
    out += "},\"browserCoreDll\":\"";
    out += EscapeJsonString(fw->BrowserCoreDllEntry());
    out += "\"}";
    g_firmware_manifest_json = std::move(out);
    return g_firmware_manifest_json.c_str();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_load_firmware(const uint8_t* zip_bytes, uint64_t zip_len,
                                                  const char* prod_keys) {
    g_last_exception.clear();
    if (!g_emu || !zip_bytes || zip_len == 0) return 0;
    try {
        const bool ok = g_emu->LoadFirmwareZip({zip_bytes, static_cast<size_t>(zip_len)},
                                               prod_keys ? prod_keys : "");
        if (ok) {
            g_firmware_display_title = g_emu->FirmwareDisplayTitle();
            g_firmware_display_version = g_emu->FirmwareDisplayVersion();
        }
        return ok ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_load_firmware", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_load_firmware");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_firmware_display_title() {
    if (g_emu && g_firmware_display_title.empty()) {
        g_firmware_display_title = g_emu->FirmwareDisplayTitle();
    }
    return g_firmware_display_title.c_str();
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_firmware_display_version() {
    if (g_emu && g_firmware_display_version.empty()) {
        g_firmware_display_version = g_emu->FirmwareDisplayVersion();
    }
    return g_firmware_display_version.c_str();
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_export_system_version_ptr() {
    if (!g_emu || !g_emu->Firmware() || !g_emu->Firmware()->HasSystemVersion()) return nullptr;
    return reinterpret_cast<const uint8_t*>(&g_emu->Firmware()->GetSystemVersion().raw);
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_export_shared_font_ptr() {
    if (!g_emu || !g_emu->Firmware()) return nullptr;
    const auto& mem = g_emu->Firmware()->SharedFonts().SharedMemory();
    return mem.empty() ? nullptr : mem.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_export_shared_font_size() {
    if (!g_emu || !g_emu->Firmware()) return 0;
    return static_cast<uint32_t>(g_emu->Firmware()->SharedFonts().SharedMemory().size());
}

EMSCRIPTEN_KEEPALIVE const uint32_t* wasmnx_emu_export_shared_font_table_ptr() {
    if (!g_emu || !g_emu->Firmware()) return nullptr;
    const auto& packer = g_emu->Firmware()->SharedFonts();
    for (uint32_t i = 0; i < 7; ++i) {
        const auto& slot = packer.Entry(static_cast<wasmnx::firmware::SharedFontType>(i));
        g_exported_font_table[i * 3 + 0] = slot.shared_memory_offset;
        g_exported_font_table[i * 3 + 1] = slot.size;
        g_exported_font_table[i * 3 + 2] = slot.loaded ? 1u : 0u;
    }
    return g_exported_font_table.data();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_attach_preloaded_firmware(const uint8_t* sv_ptr, uint32_t sv_len,
                                                              const uint8_t* font_ptr, uint32_t font_len,
                                                              const uint32_t* table_ptr) {
    if (!g_emu || !table_ptr) return 0;
    std::array<wasmnx::runtime::SharedFontEntryInfo, 7> entries{};
    for (uint32_t i = 0; i < 7; ++i) {
        entries[i].offset = table_ptr[i * 3 + 0];
        entries[i].size = table_ptr[i * 3 + 1];
        entries[i].loaded = table_ptr[i * 3 + 2] != 0u;
    }
    std::span<const wasmnx::u8> sv = (sv_ptr && sv_len > 0)
        ? std::span<const wasmnx::u8>(sv_ptr, sv_len)
        : std::span<const wasmnx::u8>{};
    std::span<const wasmnx::u8> font = (font_ptr && font_len > 0)
        ? std::span<const wasmnx::u8>(font_ptr, font_len)
        : std::span<const wasmnx::u8>{};
    return g_emu->AttachPreloadedFirmware(sv, font, entries) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_export_sysdata_romfs_size(uint64_t data_id) {
    g_last_exception.clear();
    g_last_sysdata_romfs.clear();
    if (!g_emu) return 0;
    try {
        g_last_sysdata_romfs = g_emu->ExportSystemDataRomFs(data_id);
        return static_cast<uint32_t>(g_last_sysdata_romfs.size());
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_export_sysdata_romfs_size", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_export_sysdata_romfs_size");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_export_sysdata_romfs_ptr() {
    return g_last_sysdata_romfs.empty() ? nullptr : g_last_sysdata_romfs.data();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_attach_preloaded_sysdata(uint64_t data_id,
                                                             const uint8_t* ptr,
                                                             uint32_t len) {
    g_last_exception.clear();
    if (!g_emu || !ptr || len == 0) return 0;
    try {
        return g_emu->AttachPreloadedSystemDataRomFs(data_id, {ptr, len}) ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_attach_preloaded_sysdata", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_attach_preloaded_sysdata");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_load_firmware_applet_take(uint64_t program_id,
                                                              uint8_t* zip_bytes, uint64_t zip_len,
                                                              const char* prod_keys) {
    g_last_exception.clear();
    std::shared_ptr<wasmnx::runtime::fs::IStorage> storage;
    if (zip_bytes && zip_len > 0) {
        storage = std::make_shared<wasmnx::runtime::fs::OwnedMallocStorage>(
            zip_bytes, static_cast<size_t>(zip_len));
    } else if (zip_bytes) {
        std::free(zip_bytes);
    }
    if (!g_emu) return 0;
    try {
        return g_emu->LoadFirmwareAppletStorage(program_id, std::move(storage),
                                                prod_keys ? prod_keys : "")
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_load_firmware_applet_take", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_load_firmware_applet_take");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_load_firmware_applet(uint64_t program_id,
                                                         const uint8_t* zip_bytes, uint64_t zip_len,
                                                         const char* prod_keys) {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        std::span<const wasmnx::u8> zip_span;
        if (zip_bytes && zip_len > 0) zip_span = {zip_bytes, static_cast<size_t>(zip_len)};
        return g_emu->LoadFirmwareApplet(program_id, zip_span, prod_keys ? prod_keys : "") ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_load_firmware_applet", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_load_firmware_applet");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_register_title(uint64_t title_id, const char* name,
                                                   const char* author, const char* version,
                                                   const uint8_t* icon_jpeg, uint32_t icon_len) {
    g_last_exception.clear();
    if (!g_emu || title_id == 0) return 0;
    try {
        std::span<const wasmnx::u8> icon_span;
        if (icon_jpeg && icon_len > 0) icon_span = {icon_jpeg, icon_len};
        return g_emu->RegisterTitle(title_id, name ? name : "Switch Title",
                                    author ? author : "Nintendo",
                                    version ? version : "1.0.0", icon_span)
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_register_title", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_register_title");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_register_title_from_nsp(const uint8_t* nsp_bytes, uint64_t nsp_len,
                                                            const char* prod_keys) {
    g_last_exception.clear();
    if (!g_emu || !nsp_bytes || nsp_len == 0) return 0;
    try {
        return g_emu->RegisterTitleFromNspBuffer(
                   {nsp_bytes, static_cast<size_t>(nsp_len)},
                   prod_keys ? prod_keys : "")
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_register_title_from_nsp", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_register_title_from_nsp");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_register_vgc_title(uint64_t title_id, uint32_t version, int inserted,
                                                       const char* name, const char* author,
                                                       const char* display_version,
                                                       const uint8_t* nacp_ptr, uint32_t nacp_len,
                                                       const uint8_t* icon_ptr, uint32_t icon_len) {
    g_last_exception.clear();
    if (!g_emu || title_id == 0) return 0;
    try {
        std::span<const wasmnx::u8> nacp_span;
        if (nacp_ptr && nacp_len > 0) nacp_span = {nacp_ptr, nacp_len};
        std::span<const wasmnx::u8> icon_span;
        if (icon_ptr && icon_len > 0) icon_span = {icon_ptr, icon_len};
        return g_emu->RegisterVgcTitle(
                   title_id, version, inserted != 0,
                   name ? name : "",
                   author ? author : "",
                   display_version ? display_version : "",
                   nacp_span, icon_span)
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_register_vgc_title", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_register_vgc_title");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_clear_titles() {
    if (g_emu) g_emu->ClearTitles();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_extract_nsp_metadata(const uint8_t* nsp_bytes, uint64_t nsp_len,
                                                         const char* prod_keys) {
    g_last_exception.clear();
    g_extracted_meta = {};
    g_extracted_meta_json.clear();
    if (!nsp_bytes || nsp_len == 0) return 0;
    try {
        std::span<const wasmnx::u8> nsp_span{nsp_bytes, static_cast<size_t>(nsp_len)};
        bool ok = false;
        if (g_emu) {
            ok = g_emu->ExtractNspMetadata(nsp_span, prod_keys ? prod_keys : "", g_extracted_meta);
        } else {
            wasmnx::runtime::fs::KeyStore temp_keys;
            if (prod_keys && prod_keys[0] != '\0') {
                temp_keys.LoadProdKeysText(prod_keys);
            }
            ok = wasmnx::emulator::WasmNxEmulator::ExtractNspMetadataWithKeys(
                nsp_span, temp_keys, g_extracted_meta);
        }
        if (!ok) return 0;

        char tid_hex[24];
        std::snprintf(tid_hex, sizeof(tid_hex), "%016llx",
                      static_cast<unsigned long long>(g_extracted_meta.title_id));
        char raw_tid_hex[24];
        std::snprintf(raw_tid_hex, sizeof(raw_tid_hex), "%016llx",
                      static_cast<unsigned long long>(
                          g_extracted_meta.raw_title_id ? g_extracted_meta.raw_title_id : g_extracted_meta.title_id));
        g_extracted_meta_json = "{\"title_id\":\"";
        g_extracted_meta_json += tid_hex;
        g_extracted_meta_json += "\",\"raw_title_id\":\"";
        g_extracted_meta_json += raw_tid_hex;
        g_extracted_meta_json += "\",\"content_meta_type\":";
        g_extracted_meta_json += std::to_string(static_cast<unsigned>(g_extracted_meta.content_meta_type));
        g_extracted_meta_json += ",\"is_update\":";
        g_extracted_meta_json += g_extracted_meta.is_update ? "true" : "false";
        g_extracted_meta_json += ",\"is_dlc\":";
        g_extracted_meta_json += g_extracted_meta.is_dlc ? "true" : "false";
        g_extracted_meta_json += ",\"version\":";
        g_extracted_meta_json += std::to_string(g_extracted_meta.version);
        g_extracted_meta_json += ",\"name\":\"";
        g_extracted_meta_json += EscapeJsonString(g_extracted_meta.name);
        g_extracted_meta_json += "\",\"author\":\"";
        g_extracted_meta_json += EscapeJsonString(g_extracted_meta.author);
        g_extracted_meta_json += "\",\"display_version\":\"";
        g_extracted_meta_json += EscapeJsonString(g_extracted_meta.display_version);
        g_extracted_meta_json += "\",\"cnmt_size\":";
        g_extracted_meta_json += std::to_string(g_extracted_meta.cnmt_raw.size());
        g_extracted_meta_json += ",\"nacp_size\":";
        g_extracted_meta_json += std::to_string(g_extracted_meta.nacp_raw.size());
        g_extracted_meta_json += ",\"icon_size\":";
        g_extracted_meta_json += std::to_string(g_extracted_meta.icon_jpeg.size());
        g_extracted_meta_json += "}";
        return 1;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_extract_nsp_metadata", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_extract_nsp_metadata");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_extracted_meta_json() {
    return g_extracted_meta_json.c_str();
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_extracted_cnmt_ptr() {
    return g_extracted_meta.cnmt_raw.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_extracted_cnmt_size() {
    return static_cast<uint32_t>(g_extracted_meta.cnmt_raw.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_extracted_nacp_ptr() {
    return g_extracted_meta.nacp_raw.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_extracted_nacp_size() {
    return static_cast<uint32_t>(g_extracted_meta.nacp_raw.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_extracted_icon_ptr() {
    return g_extracted_meta.icon_jpeg.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_extracted_icon_size() {
    return static_cast<uint32_t>(g_extracted_meta.icon_jpeg.size());
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_clear_applet_in_data() {
    if (g_emu) g_emu->Services().ClearLibraryAppletInData();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_push_applet_in_data(const uint8_t* data, uint32_t len) {
    if (!g_emu || !data || len == 0) return;
    g_emu->Services().PushLibraryAppletInData(std::vector<wasmnx::u8>(data, data + len));
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pop_applet_out_data_size() {
    if (!g_emu) return 0;
    auto out = g_emu->Services().PopLibraryAppletOutData();
    if (!out) {
        g_last_applet_out_data.clear();
        return 0;
    }
    g_last_applet_out_data = std::move(*out);
    return static_cast<uint32_t>(g_last_applet_out_data.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_pop_applet_out_data_ptr() {
    return g_last_applet_out_data.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pop_applet_interactive_out_data_size() {
    if (!g_emu) return 0;
    auto out = g_emu->Services().PopLibraryAppletInteractiveOutData();
    if (!out) {
        g_last_applet_interactive_out_data.clear();
        return 0;
    }
    g_last_applet_interactive_out_data = std::move(*out);
    return static_cast<uint32_t>(g_last_applet_interactive_out_data.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_pop_applet_interactive_out_data_ptr() {
    return g_last_applet_interactive_out_data.data();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_push_applet_interactive_in_data(const uint8_t* data, uint32_t len) {
    if (!g_emu || !data || len == 0) return;
    g_emu->Services().PushLibraryAppletInteractiveInData(std::vector<wasmnx::u8>(data, data + len));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_push_caller_interactive_out_data(const uint8_t* data, uint32_t len) {
    if (!g_emu || !data || len == 0) return;
    g_emu->Services().DeliverLibraryAppletInteractiveOutData(std::vector<wasmnx::u8>(data, data + len));
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pop_caller_interactive_in_data_size() {
    if (!g_emu) return 0;
    auto data = g_emu->Services().PopLibraryAppletInteractiveInData();
    if (!data) {
        g_last_caller_interactive_in_data.clear();
        return 0;
    }
    g_last_caller_interactive_in_data = std::move(*data);
    return static_cast<uint32_t>(g_last_caller_interactive_in_data.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_pop_caller_interactive_in_data_ptr() {
    return g_last_caller_interactive_in_data.data();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_lle_library_applets_available(int available) {
    if (g_emu) g_emu->Services().SetLleLibraryAppletsAvailable(available != 0);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_caller_applet_identity(uint32_t applet_id, uint64_t program_id) {
    if (g_emu) g_emu->Services().SetCallerAppletIdentity(applet_id, program_id);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pop_pending_applet() {
    g_pending_applet_req = {};
    if (!g_emu) return 0;
    auto req = g_emu->Services().PopPendingLibraryAppletRequest();
    if (!req) return 0;
    g_pending_applet_req = std::move(*req);
    return g_pending_applet_req.applet_id;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pending_applet_mode() {
    return g_pending_applet_req.mode;
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_pending_applet_suspend_caller() {
    return g_pending_applet_req.suspend_caller_out_of_focus ? 1 : 0;
}

// Packs what the caller of a winding applet request needs back when it is relaunched.
// Returns 0 when the pending request does not wind its caller.
EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_take_wound_state() {
    g_wound_state.clear();
    if (!g_emu || !g_pending_applet_req.winds_caller) return 0;
    const auto state = g_emu->Services().TakeWoundAppletState(g_pending_applet_req);
    auto put = [](uint32_t v) {
        const auto* p = reinterpret_cast<const wasmnx::u8*>(&v);
        g_wound_state.insert(g_wound_state.end(), p, p + sizeof(v));
    };
    auto put_list = [&put](const std::vector<std::vector<wasmnx::u8>>& list) {
        put(static_cast<uint32_t>(list.size()));
        for (const auto& buf : list) {
            put(static_cast<uint32_t>(buf.size()));
            g_wound_state.insert(g_wound_state.end(), buf.begin(), buf.end());
        }
    };
    put(state.applet_id);
    put(state.mode);
    put_list(state.in_data);
    put_list(state.context);
    return static_cast<uint32_t>(g_wound_state.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_wound_state_ptr() {
    return g_wound_state.data();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_restore_wound_state(const uint8_t* data, uint32_t len) {
    if (!g_emu || !data) return 0;
    uint32_t off = 0;
    auto get = [&](uint32_t& v) {
        if (len - off < sizeof(v)) return false;
        std::memcpy(&v, data + off, sizeof(v));
        off += sizeof(v);
        return true;
    };
    auto get_list = [&](std::vector<std::vector<wasmnx::u8>>& list) {
        uint32_t count = 0;
        if (!get(count)) return false;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t size = 0;
            if (!get(size) || len - off < size) return false;
            list.emplace_back(data + off, data + off + size);
            off += size;
        }
        return true;
    };
    wasmnx::runtime::WoundAppletState state{};
    if (!get(state.applet_id) || !get(state.mode) || !get_list(state.in_data) || !get_list(state.context)) {
        return 0;
    }
    g_emu->Services().RestoreWoundApplet(std::move(state));
    return 1;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_focus_suspend_mask() {
    return g_emu ? g_emu->Services().FocusSuspendMask() : 2u;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_capture_image(uint32_t kind, const uint8_t* rgba, uint32_t size) {
    if (!g_emu) return;
    if (!rgba || size == 0) {
        g_emu->Services().SetCaptureImage(kind, {});
    } else {
        g_emu->Services().SetCaptureImage(kind, {rgba, size});
    }
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pending_applet_in_data_count() {
    return static_cast<uint32_t>(g_pending_applet_req.in_data_buffers.size());
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_pending_applet_in_data_ptr(uint32_t idx) {
    return idx < g_pending_applet_req.in_data_buffers.size()
               ? g_pending_applet_req.in_data_buffers[idx].data()
               : nullptr;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pending_applet_in_data_size(uint32_t idx) {
    return idx < g_pending_applet_req.in_data_buffers.size()
               ? static_cast<uint32_t>(g_pending_applet_req.in_data_buffers[idx].size())
               : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_clear_pending_completion_out_data() {
    g_pending_completion_out_data.clear();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_push_completion_out_data(const uint8_t* data, uint32_t len) {
    if (!data || len == 0) return;
    g_pending_completion_out_data.emplace_back(data, data + len);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_complete_library_applet(uint32_t result) {
    if (!g_emu) {
        g_pending_completion_out_data.clear();
        return;
    }
    auto out_bufs = std::move(g_pending_completion_out_data);
    g_pending_completion_out_data.clear();
    g_emu->Services().CompleteActiveLibraryApplet(result, std::move(out_bufs));
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_applet_exit_requested() {
    return (g_emu && g_emu->Services().LibraryAppletExitRequested()) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_push_applet_message(uint32_t msg) {
    if (g_emu) g_emu->Services().PushAppletMessage(msg);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_focus_state(uint32_t focus_state) {
    if (g_emu) g_emu->Services().SetCurrentFocusState(static_cast<wasmnx::u8>(focus_state));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_application_running(uint64_t title_id, int running) {
    if (g_emu) g_emu->Services().SetRunningApplication(title_id, running != 0);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_clear_requested_launch_title_id() {
    if (g_emu) g_emu->Services().ClearRequestedLaunchTitleId();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pop_host_window_event() {
    return g_emu ? static_cast<uint32_t>(g_emu->Services().PopHostWindowEvent()) : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_fatal_error_json() {
    g_fatal_error_json.clear();
    if (!g_emu || !g_emu->Services().HasFatalError()) {
        return "";
    }
    const auto rep = g_emu->Services().CopyFatalError();
    const uint32_t mod = rep.error_code & 0x1FFu;
    const uint32_t desc = (rep.error_code >> 9) & 0x1FFFu;
    char head[320];
    std::snprintf(
        head, sizeof(head),
        "{\"errorCode\":%u,\"codeText\":\"%u-%04u\",\"rawHex\":\"0x%08x\","
        "\"module\":%u,\"description\":%u,\"policy\":%u,"
        "\"programId\":\"%016llx\",\"pc\":\"0x%llx\",\"lr\":\"0x%llx\","
        "\"sp\":\"0x%llx\",\"startAddress\":\"0x%llx\",\"backtrace\":[",
        rep.error_code, 2000u + mod, desc, rep.error_code,
        mod, desc, rep.policy,
        static_cast<unsigned long long>(rep.program_id),
        static_cast<unsigned long long>(rep.pc),
        static_cast<unsigned long long>(rep.lr),
        static_cast<unsigned long long>(rep.sp),
        static_cast<unsigned long long>(rep.start_address));
    g_fatal_error_json = head;
    for (std::size_t i = 0; i < rep.backtrace.size(); ++i) {
        if (i > 0) g_fatal_error_json += ',';
        char frame[32];
        std::snprintf(frame, sizeof(frame), "\"0x%llx\"",
                      static_cast<unsigned long long>(rep.backtrace[i]));
        g_fatal_error_json += frame;
    }
    g_fatal_error_json += "]}";
    return g_fatal_error_json.c_str();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_overlay_status() {
    return g_emu ? g_emu->Services().OverlayStatusMask() : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_home_button_block_mask() {
    return g_emu ? g_emu->Services().HomeButtonBlockMask() : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_push_ovln_message(uint32_t tag) {
    if (g_emu) g_emu->Services().PushOvlnMessage(tag);
}

// Asks the overlay applet for its "friend is online" notification.
EMSCRIPTEN_KEEPALIVE void wasmnx_emu_notify_friend_online(const uint8_t* uid, uint64_t friend_id) {
    if (!g_emu) return;
    constexpr uint32_t kFriendOnlineTag = 7002;
    // The applet ignores friends who were away for less than half an hour.
    constexpr uint32_t kSecondsAway = 3600;
    std::array<wasmnx::u8, 0x20> payload{};
    std::memcpy(payload.data(), uid, 16);
    std::memcpy(payload.data() + 0x10, &friend_id, sizeof(friend_id));
    std::memcpy(payload.data() + 0x18, &kSecondsAway, sizeof(kSecondsAway));
    g_emu->Services().PushOvlnMessage(kFriendOnlineTag, payload);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_requested_launch_title_id() {
    return g_emu ? g_emu->Services().RequestedLaunchTitleId() : 0;
}

static std::string g_requested_launch_user_uid;

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_consume_requested_launch_user_uid() {
    g_requested_launch_user_uid.clear();
    if (g_emu) {
        g_requested_launch_user_uid = g_emu->Services().ConsumeRequestedLaunchUserUidHex();
    }
    return g_requested_launch_user_uid.c_str();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_nacp_launch_flags(uint32_t startup_user_account,
                                                           uint32_t logo_handling,
                                                           int has_explicit_preselected_user) {
    if (!g_emu) return;
    g_emu->Services().SetNacpLaunchFlags(static_cast<wasmnx::u8>(startup_user_account),
                                         static_cast<wasmnx::u8>(logo_handling));
    g_emu->Services().SetExplicitPreselectedUser(has_explicit_preselected_user != 0);
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_loaded_logo_png_ptr() {
    if (!g_emu || g_emu->LoadedLogoNintendoPng().empty()) return nullptr;
    return g_emu->LoadedLogoNintendoPng().data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_loaded_logo_png_size() {
    return g_emu ? static_cast<uint32_t>(g_emu->LoadedLogoNintendoPng().size()) : 0;
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_loaded_logo_gif_ptr() {
    if (!g_emu || g_emu->LoadedLogoStartupGif().empty()) return nullptr;
    return g_emu->LoadedLogoStartupGif().data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_loaded_logo_gif_size() {
    return g_emu ? static_cast<uint32_t>(g_emu->LoadedLogoStartupGif().size()) : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_logo_assets(uint64_t app_id,
                                                     uint64_t png_ptr,
                                                     uint32_t png_size,
                                                     uint64_t gif_ptr,
                                                     uint32_t gif_size) {
    if (!g_emu) return;
    std::span<const wasmnx::u8> png_span;
    std::span<const wasmnx::u8> gif_span;
    if (png_ptr != 0 && png_size > 0) {
        png_span = std::span<const wasmnx::u8>(
            reinterpret_cast<const wasmnx::u8*>(static_cast<uintptr_t>(png_ptr)), png_size);
    }
    if (gif_ptr != 0 && gif_size > 0) {
        gif_span = std::span<const wasmnx::u8>(
            reinterpret_cast<const wasmnx::u8*>(static_cast<uintptr_t>(gif_ptr)), gif_size);
    }
    g_emu->Services().SetLogoAssets(app_id, png_span, gif_span);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_module_count() {
    return g_emu ? g_emu->ModuleCount() : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_module_base_va(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? m->base_va : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_module_name(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? m->name.c_str() : "";
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_module_raw_ptr(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? m->raw_nso_bytes.data() : nullptr;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_module_raw_size(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? static_cast<uint32_t>(m->raw_nso_bytes.size()) : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_trace(int enabled) {
    if (g_emu) g_emu->SetTrace(enabled != 0);
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_build_trampolines() {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        g_trampolines = g_emu->BuildInterposeTrampolines();
        const wasmnx::u32 present_hook_id = g_emu->Gpu().GetHookId("nvnQueuePresentTexture");
        const wasmnx::u32 egl_swap_hook_id = wasmnx::interpose::FindEglGlesHookId("eglSwapBuffers").value_or(0);
        const wasmnx::u32 vk_present_hook_id = wasmnx::interpose::FindVulkanHookId("vkQueuePresentKHR").value_or(0);
        g_present_hook_ids = {present_hook_id, egl_swap_hook_id, vk_present_hook_id};
        g_trampolines_json = "{\"next_free_slot\":";
        g_trampolines_json += std::to_string(g_trampolines.next_free_slot);
        g_trampolines_json += ",\"present_hook_id\":";
        g_trampolines_json += std::to_string(present_hook_id);
        g_trampolines_json += ",\"egl_swap_hook_id\":";
        g_trampolines_json += std::to_string(egl_swap_hook_id);
        g_trampolines_json += ",\"vk_present_hook_id\":";
        g_trampolines_json += std::to_string(vk_present_hook_id);
        g_trampolines_json += ",\"entries\":[";
        for (size_t i = 0; i < g_trampolines.entries.size(); ++i) {
            if (i > 0) g_trampolines_json.push_back(',');
            const auto& e = g_trampolines.entries[i];
            g_trampolines_json += "{\"slot\":";
            g_trampolines_json += std::to_string(e.table_slot);
            g_trampolines_json += ",\"hook_id\":";
            g_trampolines_json += std::to_string(e.hook_id);
            g_trampolines_json += ",\"export\":\"";
            g_trampolines_json += e.export_name;
            g_trampolines_json += "\"}";
        }
        g_trampolines_json += "]}";
        return 1;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_build_trampolines", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_build_trampolines");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_trampolines_ptr() {
    return g_trampolines.wasm_binary.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_trampolines_size() {
    return static_cast<uint32_t>(g_trampolines.wasm_binary.size());
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_trampolines_json() {
    return g_trampolines_json.c_str();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_recompile_module(uint32_t mod_idx, int interpose_libc) {
    g_last_exception.clear();
    if (!g_emu) return 0;
    try {
        return g_emu->RecompileModule(mod_idx, interpose_libc != 0) != nullptr ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_recompile_module", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_recompile_module");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_module_wasm_ptr(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? m->recompiled.wasm_binary.data() : nullptr;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_module_wasm_size(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? static_cast<uint32_t>(m->recompiled.wasm_binary.size()) : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_module_meta_json(uint32_t mod_idx) {
    auto* m = g_emu ? g_emu->GetModule(mod_idx) : nullptr;
    return m ? m->recompiled.metadata_json.c_str() : "";
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_register_dispatch(uint64_t guest_pc, uint32_t table_slot) {
    if (g_emu) g_emu->RegisterDispatchSlot(guest_pc, table_slot);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_unregister_dispatch_range(uint64_t start_va, uint64_t end_va) {
    if (g_emu) g_emu->UnregisterDispatchRange(start_va, end_va);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pending_dynamic_module_count() {
    return g_emu ? g_emu->PendingDynamicModuleCount() : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_pending_unloaded_module_count() {
    return g_emu ? g_emu->PendingUnloadedModuleCount() : 0;
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_pop_pending_dynamic_module() {
    g_active_dyn_mod = {};
    g_active_dyn_mod_json.clear();
    if (!g_emu || !g_emu->PopPendingDynamicModule(g_active_dyn_mod)) {
        return 0;
    }
    char mid_hex[65]{};
    for (size_t i = 0; i < g_active_dyn_mod.module_id.size(); ++i) {
        std::snprintf(mid_hex + i * 2, 3, "%02x", g_active_dyn_mod.module_id[i]);
    }
    g_active_dyn_mod_json = "{\"base_va\":";
    g_active_dyn_mod_json += std::to_string(g_active_dyn_mod.base_va);
    g_active_dyn_mod_json += ",\"total_size\":";
    g_active_dyn_mod_json += std::to_string(g_active_dyn_mod.total_size);
    g_active_dyn_mod_json += ",\"text_offset\":";
    g_active_dyn_mod_json += std::to_string(g_active_dyn_mod.text_offset);
    g_active_dyn_mod_json += ",\"text_size\":";
    g_active_dyn_mod_json += std::to_string(g_active_dyn_mod.text_size);
    g_active_dyn_mod_json += ",\"aligned_header\":";
    g_active_dyn_mod_json += g_active_dyn_mod.aligned_header ? "true" : "false";
    g_active_dyn_mod_json += ",\"module_id_hex\":\"";
    g_active_dyn_mod_json += mid_hex;
    g_active_dyn_mod_json += "\"}";
    return 1;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_dynamic_module_meta_json() {
    return g_active_dyn_mod_json.c_str();
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_dynamic_module_raw_ptr() {
    return g_active_dyn_mod.raw_nro_bytes.data();
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_dynamic_module_raw_size() {
    return static_cast<uint32_t>(g_active_dyn_mod.raw_nro_bytes.size());
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_pop_unloaded_dynamic_module() {
    return g_emu ? g_emu->PopPendingUnloadedModule() : 0;
}

/// Returns the size of the stream, or -1 when it can't be drained yet.
EMSCRIPTEN_KEEPALIVE int32_t wasmnx_emu_drain_gpu_cmds() {
    if (!g_emu) return 0;
    wasmnx::u32 bank = 0;
    auto stream = g_emu->DrainGpuCommandsBank(bank);
    if (!stream) return -1;
    const int32_t sz = static_cast<int32_t>(stream->size());
    const uint32_t slot = bank & 1u;
    g_last_gpu_streams[slot] = std::move(*stream);
    g_last_gpu_bank.store(slot, std::memory_order_release);
    return sz;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_gpu_drain_ready() {
    return (g_emu && g_emu->GpuDrainReady()) ? 1u : 0u;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_start_replay_thread() {
    if (!g_emu) return;
    g_emu->StartReplayThread([] {
        MAIN_THREAD_ASYNC_EM_ASM({
            if (Module.onGpuReplayed) Module.onGpuReplayed();
        });
    });
}

/// Number of the last frame the game queued for the replay thread, or 0 without one.
EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_queued_presents() {
    return g_emu ? g_emu->Gpu().Runtime().QueuedPresents() : 0u;
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_gpu_frame_ready(uint32_t frame) {
    return !g_emu || g_emu->GpuFrameReady(frame) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_present_interval() {
    return g_emu ? g_emu->Gpu().Runtime().CmdWriter().LastSwapInterval() : 1u;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_last_gpu_bank() {
    return g_last_gpu_bank.load(std::memory_order_acquire);
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_gpu_cmds_ptr() {
    const uint32_t slot = g_last_gpu_bank.load(std::memory_order_acquire) & 1u;
    return g_last_gpu_streams[slot].data();
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_gpu_cmds_ptr_bank(uint32_t bank) {
    return g_last_gpu_streams[bank & 1u].data();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_gpu_drain_complete(uint32_t bank) {
    if (g_emu) g_emu->CompleteGpuDrain(bank & 1u);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_drain_audio_f32(uint32_t max_frames) {
    if (!g_emu || max_frames == 0) return 0;
    g_audio_scratch.resize(static_cast<size_t>(max_frames) * 2);
    return g_emu->DrainAudioFramesF32(g_audio_scratch.data(), max_frames);
}

EMSCRIPTEN_KEEPALIVE const float* wasmnx_emu_audio_ptr() {
    return g_audio_scratch.data();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_audio_buffered(uint32_t frames) {
    if (g_emu) g_emu->Services().SetHostAudioBufferedFrames(frames);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_video_pending_count() {
    return g_emu ? g_emu->Services().Video().PendingJobCount() : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_video_pop_job_json() {
    if (!g_emu || !g_emu->Services().Video().PopNextJob(g_active_video_job)) {
        g_active_video_job = {};
        g_active_video_job_json.clear();
        return "";
    }
    g_active_video_job_json = wasmnx::video::VideoSubsystem::SerializeJobToJson(g_active_video_job);
    return g_active_video_job_json.c_str();
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_video_write_guest_bytes(uint64_t guest_va, const uint8_t* src_ptr, uint32_t size) {
    if (!g_emu || !src_ptr || size == 0) return 0;
    const bool ok = g_emu->Memory().WriteBytes(guest_va, src_ptr, size);
    if (ok) {
        g_emu->MarkGpuRangeDirtyFromHost(guest_va, size);
    }
    return ok ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_gpu_readback_count() {
    return g_emu ? g_emu->PendingGpuReadbackCount() : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_gpu_pop_readback_json() {
    wasmnx::gpu::PendingGpuReadback job{};
    if (!g_emu || !g_emu->PopPendingGpuReadback(job)) {
        g_active_gpu_readback_json.clear();
        return "";
    }
    g_active_gpu_readback_json = wasmnx::gpu::NvnRuntime::SerializeReadbackToJson(job);
    return g_active_gpu_readback_json.c_str();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_complete_sample_report(uint64_t gpu_addr, uint64_t samples, uint32_t seq) {
    if (g_emu) g_emu->CompleteSampleReport(gpu_addr, samples, seq);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_complete_target_read(uint32_t seq, const uint8_t* pixels, uint32_t size) {
    if (g_emu) g_emu->CompleteTargetRead(seq, {pixels, pixels ? size : 0u});
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_bcn_encode_rgba8(uint32_t mode,
                                                      const uint8_t* rgba_ptr,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      uint8_t* out_ptr,
                                                      uint32_t out_cap) {
    if (!rgba_ptr || !out_ptr || width == 0 || height == 0 || out_cap == 0) {
        return 0;
    }
    const auto fmt = static_cast<wasmnx::gpu::BcnRecompressFormat>(mode);
    return wasmnx::gpu::EncodeRgba8ToBcn(rgba_ptr, width, height, fmt, out_ptr, out_cap);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_bc_to_astc(uint32_t format, uint32_t swizzle, const uint8_t* src,
                                                uint32_t src_row_bytes, uint32_t blocks_x, uint32_t blocks_y,
                                                uint8_t* out, uint32_t out_cap) {
    return wasmnx::gpu::TranscodeBcToAstc4x4(src, src_row_bytes, blocks_x, blocks_y,
                                             static_cast<wasmnx::gpu::BcSourceFormat>(format), swizzle, out, out_cap);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_bc_unpack(uint32_t channels, uint32_t is_signed, const uint8_t* src,
                                               uint32_t src_row_bytes, uint32_t blocks_x, uint32_t blocks_y,
                                               uint8_t* out, uint32_t out_cap) {
    return wasmnx::gpu::UnpackBc4Or5(src, src_row_bytes, blocks_x, blocks_y, channels, is_signed != 0, out, out_cap);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_log_count() {
    return g_emu ? g_emu->Kernel().LogCountSafe() : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_get_log(uint32_t idx) {
    if (!g_emu) return "";
    g_last_log = g_emu->Kernel().CopyLogSafe(idx);
    return g_last_log.c_str();
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_last_error() {
    if (!g_last_exception.empty()) return g_last_exception.c_str();
    return g_emu ? g_emu->LastError().c_str() : "not initialized";
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_svc_count() {
    return g_emu ? g_emu->SvcCount() : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_interpose_count() {
    return g_emu ? g_emu->InterposeCount() : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_thread_count() {
    if (!g_emu) return 0;
    return g_emu->Kernel().Process().ThreadCountSafe();
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_describe_threads() {
    static std::string text;
    text = g_emu ? g_emu->Kernel().DescribeThreads() : std::string{};
    return text.c_str();
}

EMSCRIPTEN_KEEPALIVE void* wasmnx_emu_thread_ctx_ptr(uint32_t idx) {
    if (!g_emu) return nullptr;
    auto t = g_emu->Kernel().Process().ThreadAtSafe(idx);
    if (!t) return nullptr;
    return g_emu->Memory().GetCpuContext(t->Slot());
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_thread_state(uint32_t idx) {
    if (!g_emu) return 3;
    auto t = g_emu->Kernel().Process().ThreadAtSafe(idx);
    if (!t) return 3;
    // A paused thread must not be started or resumed, whatever it waits for
    if (t->State() == wasmnx::runtime::ThreadState::Running && g_emu->Kernel().IsThreadPaused(t->Slot())) {
        return static_cast<uint32_t>(wasmnx::runtime::ThreadState::Waiting);
    }
    return static_cast<uint32_t>(t->State());
}

EMSCRIPTEN_KEEPALIVE int32_t wasmnx_emu_thread_host_core(uint32_t idx) {
    if (!g_emu) return 0;
    auto t = g_emu->Kernel().Process().ThreadAtSafe(idx);
    if (!t) return 0;
    return t->HostCore();
}

EMSCRIPTEN_KEEPALIVE int32_t wasmnx_emu_thread_priority(uint32_t idx) {
    if (!g_emu) return 63;
    auto t = g_emu->Kernel().Process().ThreadAtSafe(idx);
    if (!t) return 63;
    return t->Priority();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_worker_core_id(uint32_t core_id) {
    wasmnx::runtime::HorizonKernel::SetCurrentWorkerCoreId(core_id);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_spawn_core_worker(uint32_t core_id) {
    if (core_id >= kMaxCoreWorkers) return 0;
    g_core_worker_ready[core_id].store(0u, std::memory_order_release);
    pthread_t tid{};
    if (pthread_create(&tid, nullptr, &CoreWorkerThreadEntry,
                       reinterpret_cast<void*>(static_cast<uintptr_t>(core_id))) != 0) {
        return 0;
    }
    pthread_detach(tid);
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tid));
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_is_core_worker_ready(uint32_t core_id) {
    if (core_id >= kMaxCoreWorkers) return 0;
    return g_core_worker_ready[core_id].load(std::memory_order_acquire);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_poll_scheduler(int expire_if_stalled) {
    if (!g_emu) return 0;
    return g_emu->Kernel().PollWaitingThreads(expire_if_stalled != 0);
}

EMSCRIPTEN_KEEPALIVE double wasmnx_emu_next_deadline_ms() {
    return g_emu ? g_emu->Kernel().MsUntilNextDeadline() : -1.0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_signal_vsync() {
    if (g_emu) g_emu->Services().SignalVsync();
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_write_hid(uint32_t offset, const uint8_t* data, uint32_t size) {
    if (!g_emu || !data || size == 0) return;
    if (auto shmem = g_emu->Services().HidSharedMemory()) {
        shmem->WriteHost(offset, data, size);
    }
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_pad_input(uint64_t buttons, int32_t lx, int32_t ly,
                                                   int32_t rx, int32_t ry) {
    if (!g_emu) return;
    wasmnx::runtime::HidPadInput pad{};
    pad.buttons = buttons;
    pad.lstick_x = lx;
    pad.lstick_y = ly;
    pad.rstick_x = rx;
    pad.rstick_y = ry;
    g_emu->Services().SetPadInput(0, pad);  // Player 1 Pro Controller
    g_emu->Services().SetPadInput(8, pad);  // Handheld
}

// The page writes controller state here in place. The address is fixed for the module's lifetime.
EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_pad_states_ptr() {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_pad_states.data()));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_publish_pads() {
    if (g_emu) g_emu->Services().PublishPadStates(g_pad_states);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_controller_assignment() {
    return g_emu ? g_emu->Services().ControllerAssignment() : ~0u;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_controller_assignment(uint32_t packed) {
    if (g_emu) g_emu->Services().SetControllerAssignment(packed);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_motion_state_ptr() {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&g_motion_state));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_publish_motion() {
    if (g_emu) g_emu->Services().PublishMotion(g_motion_state);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_emu_take_vibration() {
    if (g_emu) g_vibration = g_emu->Services().TakeVibration();
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_vibration.data()));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_touch_input(uint32_t active, uint32_t x, uint32_t y) {
    if (g_emu) g_emu->Services().SetTouchInput(active != 0, x, y);
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_set_settings_json(const char* json) {
    g_last_exception.clear();
    if (!g_emu || !json) return 0;
    try {
        return g_emu->ApplySystemSettingsJson(json) ? 1 : 0;
    } catch (const std::exception& e) {
        RecordException("wasmnx_emu_set_settings_json", e);
        return 0;
    } catch (...) {
        RecordUnknownException("wasmnx_emu_set_settings_json");
        return 0;
    }
}

EMSCRIPTEN_KEEPALIVE int wasmnx_emu_settings_dirty() {
    return (g_emu && g_emu->ConsumeSettingsDirty()) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE const char* wasmnx_emu_get_settings_json() {
    if (!g_emu) return "";
    g_last_settings_json = g_emu->ExportSystemSettingsJson();
    return g_last_settings_json.c_str();
}

// ============================================================================
// Direct WASM-to-WASM HostImport Exports (all 18 functions from abi.hpp!)
// Wired directly into recompiled NSO .wasm `env` imports — ZERO JS crossing!
// ============================================================================
EMSCRIPTEN_KEEPALIVE void wasmnx_host_svc(wasmnx::abi::CpuContext* ctx, uint32_t imm) {
    if (!g_emu) return;
    try {
        g_emu->HandleSvc(ctx, imm);
    } catch (const std::exception& e) {
        RecordException("wasmnx_host_svc", e);
        g_emu->Kernel().AppendLog(std::string("[host] svc exception: ") + e.what());
        if (ctx) ctx->halt_reason = static_cast<wasmnx::u32>(wasmnx::abi::HaltReason::Break);
    } catch (...) {
        RecordUnknownException("wasmnx_host_svc");
        g_emu->Kernel().AppendLog("[host] unknown svc exception");
        if (ctx) ctx->halt_reason = static_cast<wasmnx::u32>(wasmnx::abi::HaltReason::Break);
    }
}

EMSCRIPTEN_KEEPALIVE int32_t wasmnx_host_resolve_pc(uint64_t pc) {
    return g_emu ? g_emu->ResolvePc(pc) : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_interpose(wasmnx::abi::CpuContext* ctx, uint32_t hook_id) {
    if (!g_emu) return;
    try {
        g_emu->HandleInterpose(ctx, hook_id);
    } catch (const std::exception& e) {
        RecordException("wasmnx_host_interpose", e);
        g_emu->Kernel().AppendLog(std::string("[host] interpose exception: ") + e.what());
        if (ctx) ctx->halt_reason = static_cast<wasmnx::u32>(wasmnx::abi::HaltReason::Break);
    } catch (...) {
        RecordUnknownException("wasmnx_host_interpose");
        g_emu->Kernel().AppendLog("[host] unknown interpose exception");
        if (ctx) ctx->halt_reason = static_cast<wasmnx::u32>(wasmnx::abi::HaltReason::Break);
    }
}

// Runs a hook called from a trampoline. Returns whether the host has to follow up: to wait for a present or
// a GPU readback, and every so often to let other threads of this core run.
EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_host_interpose_direct(wasmnx::abi::CpuContext* ctx, uint32_t hook_id) {
    constexpr uint32_t kHostCheckInterval = 32;
    static thread_local uint32_t calls = 0;
    wasmnx_host_interpose(ctx, hook_id);
    if (++calls % kHostCheckInterval == 0) return 1;
    const bool is_present = std::ranges::find(g_present_hook_ids, hook_id) != g_present_hook_ids.end();
    return is_present || wasmnx_emu_gpu_readback_count() > 0 ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_host_mem_read_slow(wasmnx::abi::CpuContext* ctx, uint64_t va, uint32_t size) {
    return g_emu ? g_emu->MemReadSlow(ctx, va, size) : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_mem_write_slow(wasmnx::abi::CpuContext* ctx, uint64_t va, uint64_t val, uint32_t size) {
    if (g_emu) g_emu->MemWriteSlow(ctx, va, val, size);
}

EMSCRIPTEN_KEEPALIVE v128_t wasmnx_host_mem_read_128(wasmnx::abi::CpuContext* ctx, uint64_t va) {
    if (!g_emu) return wasm_i64x2_splat(0);
    auto v = g_emu->MemRead128(ctx, va);
    return wasm_i64x2_make(static_cast<int64_t>(v.lo), static_cast<int64_t>(v.hi));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_mem_write_128(wasmnx::abi::CpuContext* ctx, uint64_t va, v128_t val) {
    if (!g_emu) return;
    const uint64_t lo = static_cast<uint64_t>(wasm_i64x2_extract_lane(val, 0));
    const uint64_t hi = static_cast<uint64_t>(wasm_i64x2_extract_lane(val, 1));
    g_emu->MemWrite128(ctx, va, lo, hi);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_host_excl_read(wasmnx::abi::CpuContext* ctx, uint64_t va, uint32_t size) {
    return g_emu ? g_emu->ExclRead(ctx, va, size) : 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_host_excl_write(wasmnx::abi::CpuContext* ctx, uint64_t va, uint64_t val, uint32_t size) {
    return g_emu ? g_emu->ExclWrite(ctx, va, val, size) : 1;
}

EMSCRIPTEN_KEEPALIVE v128_t wasmnx_host_excl_read_128(wasmnx::abi::CpuContext* ctx, uint64_t va) {
    if (!g_emu) return wasm_i64x2_splat(0);
    auto v = g_emu->ExclRead128(ctx, va);
    return wasm_i64x2_make(static_cast<int64_t>(v.lo), static_cast<int64_t>(v.hi));
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_host_excl_write_128(wasmnx::abi::CpuContext* ctx, uint64_t va, uint64_t lo, uint64_t hi) {
    return g_emu ? g_emu->ExclWrite128(ctx, va, lo, hi) : 1;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_excl_clear(wasmnx::abi::CpuContext* ctx) {
    if (g_emu) g_emu->ExclClear(ctx);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_host_get_cntpct(wasmnx::abi::CpuContext* ctx) {
    return g_emu ? g_emu->GetCntpct(ctx) : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_data_cache_op(wasmnx::abi::CpuContext* ctx, uint64_t va, uint32_t op) {
    if (g_emu) g_emu->DataCacheOp(ctx, va, op);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_exception_raised(wasmnx::abi::CpuContext* ctx, uint64_t pc, uint32_t exc) {
    if (g_emu) g_emu->ExceptionRaised(ctx, pc, exc);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_fallback_block(wasmnx::abi::CpuContext* ctx, uint64_t pc) {
    if (g_emu) g_emu->FallbackBlock(ctx, pc);
}

EMSCRIPTEN_KEEPALIVE uint64_t wasmnx_host_fp_helper(wasmnx::abi::CpuContext* ctx, uint32_t op, uint64_t a, uint64_t b, uint64_t c) {
    return g_emu ? g_emu->FpHelper(ctx, op, a, b, c) : 0;
}

EMSCRIPTEN_KEEPALIVE void wasmnx_host_vec_helper(wasmnx::abi::CpuContext* ctx, uint32_t op, uint32_t rd, uint32_t rn, uint32_t rm, uint32_t imm) {
    if (g_emu) g_emu->VecHelper(ctx, op, rd, rn, rm, imm);
}

// ---------------------------------------------------------------------------
// Local wireless bridge: the page moves LDN frames between this instance and its room.
// ---------------------------------------------------------------------------

namespace {
constexpr std::size_t kNetFrameBufferSize =
    wasmnx::runtime::ldn::kFrameHeaderSize + wasmnx::runtime::ldn::kMaxFramePayload;
alignas(16) std::array<wasmnx::u8, kNetFrameBufferSize> g_net_out{};
alignas(16) std::array<wasmnx::u8, kNetFrameBufferSize> g_net_in{};
}  // namespace

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_net_set_enabled(int enabled) {
    wasmnx::runtime::ldn::DefaultNetwork().SetEnabled(enabled != 0);
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_net_configure(uint32_t local_ip, uint32_t netmask, int online) {
    wasmnx::runtime::ldn::DefaultNetwork().Configure(local_ip, netmask, online != 0);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_net_pending() {
    return static_cast<uint32_t>(wasmnx::runtime::ldn::DefaultNetwork().OutboundCount());
}

// Moves the oldest outbound frame into the out buffer; returns its size or 0.
EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_net_pop_outbound() {
    return static_cast<uint32_t>(
        wasmnx::runtime::ldn::DefaultNetwork().PopOutbound(g_net_out.data(), g_net_out.size()));
}

EMSCRIPTEN_KEEPALIVE const uint8_t* wasmnx_emu_net_out_ptr() {
    return g_net_out.data();
}

EMSCRIPTEN_KEEPALIVE uint8_t* wasmnx_emu_net_in_ptr() {
    return g_net_in.data();
}

// Delivers the frame the page wrote into the in buffer.
EMSCRIPTEN_KEEPALIVE void wasmnx_emu_net_push_inbound(uint32_t size) {
    if (size > g_net_in.size()) return;
    wasmnx::runtime::ldn::DefaultNetwork().PushInbound(g_net_in.data(), size);
}

// Players of the current room, as packed 0x38 byte records:
// u64 id, u64 application id, char name[0x21], u8 playing, padding.
EMSCRIPTEN_KEEPALIVE void wasmnx_emu_set_friends(const uint8_t* records, uint32_t count) {
    constexpr std::size_t kRecordSize = 0x150;
    std::vector<wasmnx::runtime::FriendEntry> friends(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* r = records + i * kRecordSize;
        std::memcpy(&friends[i].id, r, 8);
        std::memcpy(&friends[i].application_id, r + 8, 8);
        const char* name = reinterpret_cast<const char*>(r + 0x10);
        friends[i].name.assign(name, strnlen(name, 0x20));
        friends[i].playing = r[0x31] != 0;

        const auto picture = [r](std::size_t pointer_offset, std::size_t size_offset) {
            const uint8_t* data = nullptr;
            uint32_t size = 0;
            std::memcpy(&data, r + pointer_offset, sizeof(data));
            std::memcpy(&size, r + size_offset, sizeof(size));
            return std::vector<wasmnx::u8>(data, data + size);
        };
        friends[i].image_jpeg = picture(0x38, 0x34);
        const char* game = reinterpret_cast<const char*>(r + 0x50);
        if (friends[i].application_id == 0 || game[0] == '\0') continue;
        auto title = std::make_shared<wasmnx::runtime::InstalledTitleEntry>();
        title->title_id = friends[i].application_id;
        title->name.assign(game, strnlen(game, 0xFF));
        title->icon_jpeg = picture(0x40, 0x48);
        title->nacp_raw = wasmnx::runtime::HorizonServices::BuildDefaultNacp(title->name, "", "", title->title_id);
        friends[i].title = std::move(title);
    }
    wasmnx::runtime::DefaultFriendList().Set(std::move(friends));
}

EMSCRIPTEN_KEEPALIVE void wasmnx_emu_net_peer_lost(uint32_t ip) {
    wasmnx::runtime::ldn::DefaultNetwork().OnPeerLost(ip);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasmnx_emu_net_ldn_state() {
    return static_cast<uint32_t>(wasmnx::runtime::ldn::DefaultNetwork().LdnState());
}

}  // extern "C"

#endif  // __EMSCRIPTEN__
