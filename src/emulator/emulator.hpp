#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "common/yielding_mutex.hpp"
#include "firmware/firmware.hpp"
#include "gpu/gles/gles_runtime.hpp"
#include "gpu/nvn/nvn_dispatcher.hpp"
#include "gpu/vulkan/vk_runtime.hpp"
#include "interpose/interpose_registry.hpp"
#include "loader/nso.hpp"
#include "recompiler/recompiler.hpp"
#include "runtime/fs/nsp.hpp"
#include "runtime/fs/storage.hpp"
#include "runtime/host_helpers.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/memory.hpp"
#include "runtime/process_loader.hpp"
#include "runtime/services/services.hpp"

namespace wasmnx::emulator {

struct LoadedRecompiledModule {
    std::string name;
    VAddr base_va = 0;
    u64 image_size = 0;
    std::vector<u8> raw_nso_bytes;
    recompiler::RecompileResult recompiled;
};

struct TrampolineEntry {
    u32 table_slot = 0;
    u32 hook_id = 0;
    VAddr synthetic_pc = 0;
    std::string export_name;
};

struct TrampolineModule {
    std::vector<u8> wasm_binary;
    std::vector<TrampolineEntry> entries;
    u32 next_free_slot = 1;
};

struct ExtractedNspMetadata {
    u64 title_id = 0;
    u64 raw_title_id = 0;
    u32 version = 0;
    u8 content_meta_type = 0;
    bool is_update = false;
    bool is_dlc = false;
    std::string name;
    std::string author;
    std::string display_version;
    std::vector<u8> cnmt_raw;
    std::vector<u8> nacp_raw;
    std::vector<u8> icon_jpeg;
};

// Unified WasmNX full-stack emulator engine.
// Combines GuestMemory (zero-copy WASM64 ram + mirrored pt), HorizonKernel, HorizonServices
// (with Track B audren DSP + Track C firmware SharedFont), NvnDispatcher (with Track A Yuzu
// shader_wgsl + SIMD128 block_linear), Track E libc/NVN interpose, and the multi-value
// AArch64-to-WASM64 AOT recompiler.
class WasmNxEmulator {
public:
    explicit WasmNxEmulator(
        u64 ram_bytes = 256ULL * 1024 * 1024,
        runtime::ServiceProfile service_profile = runtime::ServiceProfile::Application);
    ~WasmNxEmulator();

    WasmNxEmulator(const WasmNxEmulator&) = delete;
    WasmNxEmulator& operator=(const WasmNxEmulator&) = delete;

    // Accessors
    runtime::GuestMemory& Memory() { return memory_; }
    runtime::HorizonKernel& Kernel() { return kernel_; }
    runtime::HorizonServices& Services() { return services_; }
    gpu::NvnDispatcher& Gpu() { return gpu_; }
    const runtime::LoadedProcessInfo& ProcessInfo() const { return proc_info_; }

    // Configure optional firmware ZIP (extracts SharedFonts -> pl:u, SystemVersion -> set:sys)
    bool LoadFirmwareZip(std::span<const u8> zip_bytes, std::string_view prod_keys_text);
    bool LoadFirmwareZipStorage(std::shared_ptr<runtime::fs::IStorage> zip_storage,
                                std::string_view prod_keys_text);
    // Loads the firmware from blob 0, read in pieces through the pending blob reads.
    // The step returns 1 when done, 2 when it waits for a read and 0 on failure.
    bool BeginLoadFirmwareStreamed(u64 zip_size, std::string_view prod_keys_text);
    i32 StepLoadFirmwareStreamed();
    bool AttachPreloadedFirmware(std::span<const u8> system_version_raw,
                                 std::span<const u8> shared_font_mem,
                                 const std::array<runtime::SharedFontEntryInfo, 7>& entries);
    bool AttachPreloadedSystemDataRomFs(u64 data_id, std::span<const u8> romfs_bytes);
    std::vector<u8> ExportSystemDataRomFs(u64 data_id) const;
    const firmware::FirmwarePackage* Firmware() const { return firmware_.get(); }
    std::string FirmwareDisplayTitle() const;
    std::string FirmwareDisplayVersion() const;

    // Load any Switch System / Library Applet (e.g. qlaunch 0x0100000000001000, swkbd 0x1008, miiEdit 0x1009)
    // directly from an attached or provided Firmware.*.zip archive with auto-detected static NVN hooks.
    bool LoadFirmwareApplet(u64 program_id,
                            std::span<const u8> zip_bytes,
                            std::string_view prod_keys_text);
    bool LoadFirmwareAppletStorage(u64 program_id,
                                   std::shared_ptr<runtime::fs::IStorage> zip_storage,
                                   std::string_view prod_keys_text);

    // Register installed titles in ns:am2 for Home Menu (qlaunch) display.
    bool RegisterTitle(u64 title_id, std::string_view name, std::string_view author,
                       std::string_view display_version, std::span<const u8> icon_jpeg = {});
    bool RegisterVgcTitle(u64 title_id, u32 version, bool inserted,
                          std::string_view name, std::string_view author,
                          std::string_view display_version,
                          std::span<const u8> nacp_raw = {},
                          std::span<const u8> icon_jpeg = {});
    void ClearTitles();
    bool RegisterTitleFromNspBuffer(std::span<const u8> nsp_bytes,
                                    std::string_view prod_keys_text);
    bool ExtractNspMetadata(std::span<const u8> nsp_bytes,
                            std::string_view prod_keys_text,
                            ExtractedNspMetadata& out);
    static bool ExtractNspMetadataWithKeys(std::span<const u8> nsp_bytes,
                                           runtime::fs::KeyStore& keys,
                                           ExtractedNspMetadata& out);

    // Load a single standalone NSO (e.g. Track D guest test NSOs)
    bool LoadSingleNso(std::string_view name, std::span<const u8> nso_bytes,
                       u64 stack_size = 0x100000ULL);

    // Load a retail Base NSP + optional Update NSP (in-memory buffers or paths)
    bool LoadNspFiles(const std::string& base_nsp_path,
                      const std::string& update_nsp_path,
                      const std::string& prod_keys_path,
                      const std::string& title_keys_path);
    bool LoadNspBuffers(std::span<const u8> base_nsp,
                        std::span<const u8> update_nsp,
                        std::string_view prod_keys_text,
                        std::string_view title_keys_text);

    // Smaller buffers and file cache, for applets and phones. Call before loading a program.
    void ReduceMemoryUse();

    // Zero-full-RAM on-demand streamed NSP loading (reads 1 MiB blocks via BlobReadCoordinator)
    bool BeginLoadNspStreamed(u64 base_size, u64 update_size,
                              std::string_view prod_keys_text,
                              std::string_view title_keys_text);
    // Returns: 1 = done, 2 = need_chunk, 0 = error (see LastError())
    i32 StepLoadNspStreamed();

    bool HasPendingBlobRead() const { return blob_coord_ && blob_coord_->HasPendingRead(); }
    bool HasPendingBlobReadForThread(u32 thread_id) const {
        return blob_coord_ && blob_coord_->HasPendingReadForThread(thread_id);
    }
    u32 BlobPendingId() const { return blob_coord_ ? blob_coord_->Pending().blob_id : 0; }
    u64 BlobPendingOffset() const { return blob_coord_ ? blob_coord_->Pending().offset : 0; }
    u32 BlobPendingSize() const { return blob_coord_ ? blob_coord_->Pending().length : 0; }
    u32 BlobPendingIdForThread(u32 thread_id) const {
        return blob_coord_ ? blob_coord_->PendingForThread(thread_id).blob_id : 0;
    }
    u64 BlobPendingOffsetForThread(u32 thread_id) const {
        return blob_coord_ ? blob_coord_->PendingForThread(thread_id).offset : 0;
    }
    u32 BlobPendingSizeForThread(u32 thread_id) const {
        return blob_coord_ ? blob_coord_->PendingForThread(thread_id).length : 0;
    }
    u8* BlobStagingPtr(u32 size) { return blob_coord_ ? blob_coord_->StagingBuffer(size) : nullptr; }
    bool BlobFeedChunk(u32 blob_id, u64 offset, u32 actual_size) {
        return blob_coord_ && blob_coord_->FeedChunkFromStaging(blob_id, offset, actual_size);
    }
    bool RetryPendingSvc(abi::CpuContext* ctx) {
        std::lock_guard lock(svc_mutex_);
        return kernel_.RetryPendingSvc(ctx);
    }
    std::shared_ptr<runtime::fs::BlobReadCoordinator> BlobCoordinator() const { return blob_coord_; }

    // Build tiny WASM64 module containing multi-value trampolines for slot 0 (fallback) +
    // every NVN proc & libc hook, and register their synthetic PCs in pc_to_slot_.
    TrampolineModule BuildInterposeTrampolines();

    // Free raw NSO & boot-only scratch buffers once the host has extracted them for AOT compilation.
    void ReleaseBootScratch();

    // Recompile loaded NSO index [0..ModuleCount()-1] to WASM64
    const LoadedRecompiledModule* RecompileModule(u32 module_index,
                                                  bool interpose_libc = false);
    u32 ModuleCount() const { return static_cast<u32>(modules_.size()); }
    const LoadedRecompiledModule* GetModule(u32 idx) const {
        return idx < modules_.size() ? &modules_[idx] : nullptr;
    }

    // Register / unregister guest PC -> env.dispatch table slot mappings
    void RegisterDispatchSlot(VAddr guest_pc, u32 table_slot);
    void UnregisterDispatchRange(VAddr start_va, VAddr end_va);

    // Dynamic NRO module queue (populated by ldr:ro / ro:1 Map/UnmapManualLoadModuleMemory)
    u32 PendingDynamicModuleCount() const;
    u32 PendingUnloadedModuleCount() const;
    bool PopPendingDynamicModule(runtime::HorizonServices::DynamicNroModuleInfo& out);
    VAddr PopPendingUnloadedModule();

    // All 18 HostImport implementations matching src/common/abi.hpp
    void HandleSvc(abi::CpuContext* ctx, u32 imm);
    i32  ResolvePc(VAddr pc) const;
    void HandleInterpose(abi::CpuContext* ctx, u32 hook_id);
    u64  MemReadSlow(abi::CpuContext* ctx, VAddr va, u32 size);
    void MemWriteSlow(abi::CpuContext* ctx, VAddr va, u64 val, u32 size);
    runtime::U128 MemRead128(abi::CpuContext* ctx, VAddr va);
    void MemWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi);
    u64  ExclRead(abi::CpuContext* ctx, VAddr va, u32 size);
    u32  ExclWrite(abi::CpuContext* ctx, VAddr va, u64 val, u32 size);
    runtime::U128 ExclRead128(abi::CpuContext* ctx, VAddr va);
    u32  ExclWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi);
    void ExclClear(abi::CpuContext* ctx);
    u64  GetCntpct(abi::CpuContext* ctx);
    void DataCacheOp(abi::CpuContext* ctx, VAddr va, u32 op);
    void ExceptionRaised(abi::CpuContext* ctx, VAddr pc, u32 exc);
    void FallbackBlock(abi::CpuContext* ctx, VAddr pc);
    u64  FpHelper(abi::CpuContext* ctx, u32 op, u64 a, u64 b, u64 c);
    void VecHelper(abi::CpuContext* ctx, u32 op, u32 rd, u32 rn, u32 rm, u32 imm);

    // System Settings & RTC/TimeZone JSON persistence bridge
    bool ApplySystemSettingsJson(std::string_view json);
    std::string ExportSystemSettingsJson() const;
    bool ConsumeSettingsDirty();

    // GPU & Audio drains
    std::vector<u8> DrainGpuCommands() {
        std::lock_guard lock(nvn_mutex_);
        gles_.OnCommandsDrained();
        return gpu_.DrainCommandStream();
    }
    /// Returns nothing during a replay, because the stream can't be split in the middle of a submit.
    std::optional<std::vector<u8>> DrainGpuCommandsBank(u32& out_bank) {
        std::lock_guard lock(nvn_mutex_);
        if (gpu_.Runtime().IsReplaying()) return std::nullopt;
        u32 gles_bank = 0;
        gles_.OnCommandsDrainedBank(gles_bank);
        auto stream = gpu_.DrainCommandStreamBank(out_bank);
        // Keep gles bank synchronized with NVN bank (both start at 0 and alternate together)
        (void)gles_bank;
        return stream;
    }
    /// False while a guest core is recording commands, when a drain would have to wait for it.
    bool GpuDrainReady() {
        std::unique_lock lock(nvn_mutex_, std::try_to_lock);
        return lock.owns_lock() && !gpu_.Runtime().IsReplaying();
    }
    /// Lets submits and presents return to the game while another thread replays their commands.
    /// `on_replayed` runs on that thread after each one.
    void StartReplayThread(std::function<void()> on_replayed);
    /// Whether the frame with this number is in the command stream and the stream can be drained.
    bool GpuFrameReady(u32 frame) {
        std::lock_guard lock(nvn_mutex_);
        const gpu::NvnRuntime& runtime = gpu_.Runtime();
        return !runtime.IsReplaying() && static_cast<i32>(runtime.ReplayedPresents() - frame) >= 0;
    }
    void CompleteGpuDrain(u32 bank) {
        std::lock_guard lock(nvn_mutex_);
        gpu_.CompleteCommandStreamDrain(bank);
        gles_.CompleteDrain(bank);
    }
    void MarkGpuRangeDirtyFromHost(VAddr guest_va, u64 size) {
        std::lock_guard lock(nvn_mutex_);
        gpu_.Runtime().MarkRangeDirtyFromHost(guest_va, size);
    }
    u32 PendingGpuReadbackCount() const {
        return gpu_.Runtime().PendingReadbackCount();
    }
    bool PopPendingGpuReadback(gpu::PendingGpuReadback& out) {
        std::lock_guard lock(nvn_mutex_);
        return gpu_.Runtime().PopPendingReadback(out);
    }
    void CompleteSampleReport(u64 gpu_addr, u64 samples, u32 seq) {
        std::lock_guard lock(nvn_mutex_);
        gpu_.Runtime().CompleteSampleReport(gpu_mem_cb_, gpu_addr, samples, seq);
    }
    void CompleteTargetRead(u32 seq, std::span<const u8> pixels) {
        std::lock_guard lock(nvn_mutex_);
        gpu_.Runtime().CompleteTargetRead(gpu_mem_cb_, seq, pixels);
    }
    u32 DrainAudioFramesF32(f32* out_lr, u32 max_frames) {
        return services_.AudioRing().PopFramesF32(out_lr, max_frames);
    }

    // Main thread entry info
    abi::CpuContext* MainThreadContext();
    VAddr EntryPc() const { return proc_info_.entry_pc; }
    u64 SvcCount() const { return svc_count_.load(std::memory_order_relaxed); }
    u64 InterposeCount() const { return interpose_count_.load(std::memory_order_relaxed); }
    void SetTrace(bool enabled) {
        trace_.store(enabled, std::memory_order_relaxed);
        kernel_.SetTraceIpc(enabled);
    }
    const std::string& LastError() const { return last_error_; }

    // Extracted NCA Section 2 boot logo assets (NintendoLogo.png & StartupMovie.gif)
    const std::vector<u8>& LoadedLogoNintendoPng() const { return loaded_logo_png_; }
    const std::vector<u8>& LoadedLogoStartupGif() const { return loaded_logo_gif_; }

private:
    bool ExtractLoadedNspLogos(bool allow_async_retry);
    void AttachFirmware(std::unique_ptr<firmware::FirmwarePackage> fw);
    void InstallSystemDataRomFsProvider();
    // Consumes the segments and raw bytes, which are large, to keep few copies at a time.
    bool LoadLoadedNsosAndLink(std::vector<runtime::fs::LoadedNso>& loaded_nsos,
                               std::vector<std::vector<u8>>& raw_nsos,
                               u64 program_id, u64 stack_size);
    void ApplyMultiNsoDynamicRelocations();

    runtime::GuestMemory memory_;
    runtime::HorizonKernel kernel_;
    runtime::HorizonServices services_;
    gpu::NvnDispatcher gpu_;
    gpu::GlesRuntime gles_;
    gpu::VulkanRuntime vk_;
    gpu::GuestMemCallbacks gpu_mem_cb_{};
    interpose::MemoryAccessor libc_mem_acc_{};

    runtime::fs::KeyStore keys_;
    runtime::fs::NspPackage nsp_;
    std::unique_ptr<firmware::FirmwarePackage> firmware_;
    std::unordered_map<u64, std::shared_ptr<runtime::fs::IStorage>> preloaded_sysdata_;
    std::unique_ptr<firmware::FirmwarePackage> streamed_firmware_;

    enum class StreamedLoadStage : u8 {
        Idle = 0,
        OpenBaseNsp,
        ApplyUpdateNsp,
        OpenExeFs,
        ReadNpdm,
        LoadNsos,
        OpenRomFs,
        MountRomFs,
        LoadLogo,
        Finalize,
        Done,
    };

    bool low_memory_ = false;
    std::shared_ptr<runtime::fs::BlobReadCoordinator> blob_coord_;
    StreamedLoadStage streamed_stage_ = StreamedLoadStage::Idle;
    std::shared_ptr<runtime::fs::PagedBlobStorage> streamed_base_storage_;
    std::shared_ptr<runtime::fs::PagedBlobStorage> streamed_update_storage_;
    runtime::fs::Pfs0 streamed_exefs_;
    u64 streamed_stack_size_ = 0x100000ULL;
    std::size_t streamed_nso_order_idx_ = 0;
    std::shared_ptr<runtime::fs::IStorage> streamed_cur_nso_file_;
    std::string streamed_cur_nso_name_;
    std::vector<u8> streamed_cur_nso_raw_;
    std::size_t streamed_cur_nso_read_off_ = 0;
    std::vector<runtime::fs::LoadedNso> streamed_loaded_nsos_;
    std::vector<std::vector<u8>> streamed_raw_nsos_;
    std::shared_ptr<runtime::fs::IStorage> streamed_romfs_storage_;

    runtime::LoadedProcessInfo proc_info_;
    std::vector<LoadedRecompiledModule> modules_;
    std::vector<VAddr> nvn_private0_vas_;

    // Guest PC -> env.dispatch table slot (0 = fallback)
    // Per-core direct-mapped cache indexed by HorizonKernel::CurrentWorkerCoreId() & 3u
    // so concurrent CPU cores never race on PC lookups and never contend on cache hits.
    struct PcCacheEntry {
        VAddr pc = ~VAddr{0};
        i32 slot = 0;
    };
    static constexpr size_t kPcCacheSize = 16384;
    static constexpr size_t kPcCacheMask = kPcCacheSize - 1;
    static constexpr size_t kMaxCoreCaches = 4;
    mutable std::shared_mutex dispatch_mutex_;
    std::atomic<u64> dispatch_gen_{0};
    mutable std::array<u64, kMaxCoreCaches> pc_cache_gen_{0, 0, 0, 0};
    mutable std::array<std::array<PcCacheEntry, kPcCacheSize>, kMaxCoreCaches> pc_cache_{};
    std::unordered_map<VAddr, u32> pc_to_slot_;
    // hook_id -> env.dispatch table slot
    std::unordered_map<u32, u32> hook_to_slot_;
    u32 next_dispatch_slot_ = 1;

    // Coarse runtime serialization locks (strict order: svc_mutex_ -> nvn_mutex_ -> kernel/memory)
    mutable std::recursive_mutex svc_mutex_;
    mutable YieldingMutex nvn_mutex_;
    std::mutex nvn_record_mutex_;  // Taken after nvn_mutex_
    std::condition_variable_any replay_done_;
    std::condition_variable_any replay_work_;
    std::function<void()> on_replayed_;
    bool replay_running_ = false;
    bool replay_stop_ = false;
    void ReplayLoop();
    void StopReplayThread();
    bool InvokeNvn(abi::CpuContext& ctx, u32 hook_id);
    void FinishSubmits(std::unique_lock<YieldingMutex>& lock);

    mutable std::mutex dynamic_mod_mutex_;
    std::deque<runtime::HorizonServices::DynamicNroModuleInfo> pending_dynamic_modules_;
    std::deque<VAddr> pending_unloaded_modules_;

    std::atomic<u64> svc_count_{0};
    std::atomic<u64> interpose_count_{0};
    std::vector<u8> loaded_logo_png_;
    std::vector<u8> loaded_logo_gif_;
    bool gl_vk_scratch_mapped_ = false;
    std::atomic<bool> trace_{false};
    std::string last_error_;
};

}  // namespace wasmnx::emulator
