#include "emulator/emulator.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "common/nso_format.hpp"
#include "interpose/libc_hooks.hpp"
#include "recompiler/wasm_writer.hpp"

namespace wasmnx::emulator {

namespace {

bool GpuMemRead(void* user, VAddr va, void* dst, size_t size) {
    return static_cast<runtime::GuestMemory*>(user)->ReadBytes(va, dst, size);
}

bool GpuMemWrite(void* user, VAddr va, const void* src, size_t size) {
    return static_cast<runtime::GuestMemory*>(user)->WriteBytes(va, src, size);
}

PAddr GpuMemTranslate(void* user, VAddr va) {
    auto* mem = static_cast<runtime::GuestMemory*>(user);
    PAddr pa = 0;
    if (!mem->Translate(va, pa, abi::kPteValid)) {
        return 0;
    }
    return mem->PteRamBaseBias() + pa;
}

u32 ParseMainNpdmStackSize(const runtime::fs::NspPackage& nsp) {
    runtime::fs::Pfs0 exefs;
    if (!nsp.OpenExeFs(exefs)) return 0;
    auto f = exefs.OpenFile("main.npdm");
    if (!f || f->GetSize() < 0x20) return 0;
    std::array<u8, 0x20> hdr{};
    if (f->Read(0, hdr.data(), hdr.size()) != hdr.size()) return 0;
    if (std::memcmp(hdr.data(), "META", 4) != 0) return 0;
    u32 stack_sz = 0;
    std::memcpy(&stack_sz, hdr.data() + 0x1C, 4);
    return stack_sz;
}

}  // namespace

WasmNxEmulator::WasmNxEmulator(u64 ram_bytes, runtime::ServiceProfile service_profile)
    : memory_(ram_bytes),
      kernel_(memory_),
      services_(kernel_, service_profile) {
    gpu_mem_cb_.user_data = &memory_;
    gpu_mem_cb_.read_fn = &GpuMemRead;
    gpu_mem_cb_.write_fn = &GpuMemWrite;
    gpu_mem_cb_.translate_fn = &GpuMemTranslate;

    libc_mem_acc_ = interpose::MemoryAccessor::FromGuestMemory(memory_);
}

WasmNxEmulator::~WasmNxEmulator() = default;

bool WasmNxEmulator::LoadFirmwareZip(std::span<const u8> zip_bytes, std::string_view prod_keys_text) {
    if (!prod_keys_text.empty()) {
        keys_.LoadProdKeysText(prod_keys_text);
    }
    auto fw = std::make_unique<firmware::FirmwarePackage>();
    if (!fw->LoadFromZipMemory(zip_bytes, keys_)) {
        last_error_ = "Failed to load firmware ZIP: " + fw->LastError();
        return false;
    }
    const auto& packer = fw->SharedFonts();
    if (packer.LoadedCount() > 0) {
        std::array<runtime::SharedFontEntryInfo, 6> entries{};
        for (u32 i = 0; i < 6; ++i) {
            const auto& slot = packer.Entry(static_cast<firmware::SharedFontType>(i));
            entries[i].offset = slot.shared_memory_offset;
            entries[i].size = slot.size;
            entries[i].loaded = slot.loaded;
        }
        services_.AttachSharedFont(packer.SharedMemory(), entries);
    }
    firmware_ = std::move(fw);
    return true;
}

bool WasmNxEmulator::LoadSingleNso(std::string_view name, std::span<const u8> nso_bytes, u64 stack_size) {
    runtime::fs::LoadedNso parsed;
    if (!runtime::fs::ParseNso(name, nso_bytes, parsed)) {
        last_error_ = "Failed to parse NSO0 binary";
        return false;
    }
    std::vector<runtime::fs::LoadedNso> nsos;
    nsos.push_back(std::move(parsed));
    std::vector<std::vector<u8>> raws;
    raws.emplace_back(nso_bytes.begin(), nso_bytes.end());
    return LoadLoadedNsosAndLink(nsos, raws, 0x0100000000010000ULL, stack_size);
}

bool WasmNxEmulator::LoadNspFiles(const std::string& base_nsp_path,
                                  const std::string& update_nsp_path,
                                  const std::string& prod_keys_path,
                                  const std::string& title_keys_path) {
    if (!prod_keys_path.empty()) keys_.LoadProdKeysFile(prod_keys_path);
    if (!title_keys_path.empty()) keys_.LoadTitleKeysFile(title_keys_path);
    if (!nsp_.OpenFile(base_nsp_path, keys_)) {
        last_error_ = "Failed to open Base NSP";
        return false;
    }
    if (!update_nsp_path.empty() && !nsp_.ApplyUpdateFile(update_nsp_path, keys_)) {
        last_error_ = "Failed to apply Update NSP";
        return false;
    }

    auto romfs_storage = nsp_.OpenRomFsStorage();
    if (romfs_storage) {
        services_.MountRomFs(romfs_storage);
    }

    std::vector<runtime::fs::LoadedNso> loaded_nsos;
    if (!nsp_.LoadExeFsNsos(loaded_nsos) || loaded_nsos.empty()) {
        last_error_ = "Failed to load ExeFS NSOs from NSP";
        return false;
    }

    runtime::fs::Pfs0 exefs;
    if (!nsp_.OpenExeFs(exefs)) {
        last_error_ = "Failed to open ExeFS PFS0";
        return false;
    }
    std::vector<std::vector<u8>> raws;
    raws.reserve(loaded_nsos.size());
    for (const auto& nso : loaded_nsos) {
        auto f = exefs.OpenFile(nso.name);
        if (!f) {
            last_error_ = "Missing ExeFS NSO file: " + nso.name;
            return false;
        }
        std::vector<u8> buf(static_cast<size_t>(f->GetSize()));
        f->Read(0, buf.data(), buf.size());
        raws.push_back(std::move(buf));
    }

    u64 stack_sz = ParseMainNpdmStackSize(nsp_);
    if (stack_sz < 0x100000ULL) stack_sz = 0x100000ULL;

    return LoadLoadedNsosAndLink(loaded_nsos, raws, nsp_.ProgramId(), stack_sz);
}

bool WasmNxEmulator::LoadNspBuffers(std::span<const u8> base_nsp,
                                    std::span<const u8> update_nsp,
                                    std::string_view prod_keys_text,
                                    std::string_view title_keys_text) {
    if (!prod_keys_text.empty()) keys_.LoadProdKeysText(prod_keys_text);
    if (!title_keys_text.empty()) keys_.LoadTitleKeysText(title_keys_text);

    auto base_st = std::make_shared<runtime::fs::MemoryStorage>(
        std::vector<u8>(base_nsp.begin(), base_nsp.end()));
    if (!nsp_.Open(base_st, keys_)) {
        last_error_ = "Failed to open Base NSP buffer";
        return false;
    }
    if (!update_nsp.empty()) {
        auto upd_st = std::make_shared<runtime::fs::MemoryStorage>(
            std::vector<u8>(update_nsp.begin(), update_nsp.end()));
        if (!nsp_.ApplyUpdate(upd_st, keys_)) {
            last_error_ = "Failed to apply Update NSP buffer";
            return false;
        }
    }

    auto romfs_storage = nsp_.OpenRomFsStorage();
    if (romfs_storage) {
        services_.MountRomFs(romfs_storage);
    }

    std::vector<runtime::fs::LoadedNso> loaded_nsos;
    if (!nsp_.LoadExeFsNsos(loaded_nsos) || loaded_nsos.empty()) {
        last_error_ = "Failed to load ExeFS NSOs";
        return false;
    }

    runtime::fs::Pfs0 exefs;
    if (!nsp_.OpenExeFs(exefs)) return false;
    std::vector<std::vector<u8>> raws;
    raws.reserve(loaded_nsos.size());
    for (const auto& nso : loaded_nsos) {
        auto f = exefs.OpenFile(nso.name);
        if (!f) return false;
        std::vector<u8> buf(static_cast<size_t>(f->GetSize()));
        f->Read(0, buf.data(), buf.size());
        raws.push_back(std::move(buf));
    }

    u64 stack_sz = ParseMainNpdmStackSize(nsp_);
    if (stack_sz < 0x100000ULL) stack_sz = 0x100000ULL;

    return LoadLoadedNsosAndLink(loaded_nsos, raws, nsp_.ProgramId(), stack_sz);
}

bool WasmNxEmulator::LoadLoadedNsosAndLink(const std::vector<runtime::fs::LoadedNso>& loaded_nsos,
                                           const std::vector<std::vector<u8>>& raw_nsos,
                                           u64 program_id, u64 stack_size) {
    kernel_.Process().SetProgramId(program_id);
    proc_info_ = {};
    const Result r = runtime::ProcessLoader::LoadNsos(kernel_, loaded_nsos, proc_info_, stack_size);
    if (r.IsFailure()) {
        last_error_ = "ProcessLoader::LoadNsos failed";
        return false;
    }
    proc_info_.program_id = program_id;

    modules_.clear();
    modules_.reserve(loaded_nsos.size());
    for (size_t i = 0; i < loaded_nsos.size(); ++i) {
        LoadedRecompiledModule m;
        m.name = loaded_nsos[i].name;
        m.base_va = proc_info_.modules[i].base_va;
        m.image_size = proc_info_.modules[i].total_size;
        m.raw_nso_bytes = raw_nsos[i];
        modules_.push_back(std::move(m));
    }

    ApplyMultiNsoDynamicRelocations();
    return true;
}

void WasmNxEmulator::ApplyMultiNsoDynamicRelocations() {
    // Parse each module's MOD0/ELF dynamic section to build the global symbol map and apply relocations
    std::vector<loader::LoadedModule> parsed_mods(modules_.size());
    std::unordered_map<std::string, VAddr> global_symbols;

    for (size_t i = 0; i < modules_.size(); ++i) {
        std::string err;
        if (!loader::ParseNso(modules_[i].raw_nso_bytes, parsed_mods[i], &err)) {
            continue;
        }
        const VAddr base = modules_[i].base_va;
        for (const auto& sym : parsed_mods[i].symbols) {
            if (sym.IsDefined() && !sym.name.empty() && sym.offset != 0) {
                global_symbols.emplace(sym.name, base + sym.offset);
            }
        }
        // Disable NVN inline command-buffer fastpaths if module exports nvnPrivate0 (Switch NVN ABI style)
        if (parsed_mods[i].nvn_private0_offset.has_value()) {
            const VAddr priv_va = base + *parsed_mods[i].nvn_private0_offset;
            const u32 zero = 0;
            memory_.WriteBytes(priv_va, &zero, sizeof(zero));
        }
    }

    // Override nvnBootstrapLoader globally so PLT/GOT imports in main/subsdk resolve directly to our hook PC!
    global_symbols["nvnBootstrapLoader"] =
        gpu::NvnDispatcher::HookIdToGuestPc(abi::kHookNvnBootstrapLoader);

    for (size_t i = 0; i < modules_.size(); ++i) {
        const auto& mod = parsed_mods[i];
        const VAddr base = modules_[i].base_va;
        for (const auto& rel : mod.relocations) {
            const VAddr target_va = base + rel.offset;
            u64 val = 0;
            bool write = false;

            if (rel.type == kRAarch64Relative) {
                val = static_cast<u64>(static_cast<i64>(base) + rel.addend);
                write = true;
            } else if (rel.type == kRAarch64Abs64 ||
                       rel.type == kRAarch64GlobDat ||
                       rel.type == kRAarch64JumpSlot) {
                if (rel.sym_index < mod.symbols.size()) {
                    const auto& sym = mod.symbols[rel.sym_index];
                    auto it = global_symbols.find(sym.name);
                    if (it != global_symbols.end()) {
                        val = static_cast<u64>(static_cast<i64>(it->second) + rel.addend);
                        write = true;
                    } else if (sym.IsDefined() && sym.offset != 0) {
                        val = static_cast<u64>(static_cast<i64>(base + sym.offset) + rel.addend);
                        write = true;
                    }
                }
            }

            if (write) {
                memory_.WriteBytes(target_va, &val, sizeof(val));
            }
        }
    }
}

TrampolineModule WasmNxEmulator::BuildInterposeTrampolines() {
    using namespace wasmnx::wasm;

    TrampolineModule out;
    ModuleWriter mod;

    // Type 0: interpose(ctx: i64, hook_id: i32) -> ()
    const u32 ty_interpose = mod.AddType({{ValType::I64, ValType::I32}, {}});
    // Type 1: fallback_block(ctx: i64, pc: i64) -> ()
    const u32 ty_fallback = mod.AddType({{ValType::I64, ValType::I64}, {}});
    // Type 2: multi-value dispatch fn (ctx, x0, x1, x2, x3, sp) -> (x0, x1, x2, x3, sp)
    const u32 ty_mv = mod.AddType({
        {ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64},
        {ValType::I64, ValType::I64, ValType::I64, ValType::I64, ValType::I64}});

    const u32 fn_interpose = mod.ImportFunc(abi::kImportModule, "interpose", ty_interpose);
    const u32 fn_fallback = mod.ImportFunc(abi::kImportModule, "fallback_block", ty_fallback);
    mod.ImportMemory64(abi::kImportModule, abi::kImportRam, 1, true, 262144, true);

    auto emit_spill_call_reload = [&](FuncBuilder& cb, u32 hook_id, bool is_fallback) {
        auto spill = [&](u32 local_idx, u32 off) {
            cb.LocalGet(0);
            cb.LocalGet(local_idx);
            cb.I64Store(3, off, 0);
        };
        spill(1, abi::kOffX + 0);
        spill(2, abi::kOffX + 8);
        spill(3, abi::kOffX + 16);
        spill(4, abi::kOffX + 24);
        spill(5, abi::kOffSp);

        if (is_fallback) {
            cb.LocalGet(0);
            cb.LocalGet(0);
            cb.I64Load(3, abi::kOffPc, 0);
            cb.Call(fn_fallback);
        } else {
            cb.LocalGet(0);
            cb.I32Const(static_cast<i32>(hook_id));
            cb.Call(fn_interpose);
        }

        auto reload = [&](u32 off) {
            cb.LocalGet(0);
            cb.I64Load(3, off, 0);
        };
        reload(abi::kOffX + 0);
        reload(abi::kOffX + 8);
        reload(abi::kOffX + 16);
        reload(abi::kOffX + 24);
        reload(abi::kOffSp);
    };

    // Slot 0: fallback trampoline
    {
        FuncBuilder cb(6);
        emit_spill_call_reload(cb, 0, true);
        const u32 fidx = mod.AddFunction(ty_mv, cb.Finish());
        mod.AddExport("t_fallback", ExportKind::Func, fidx);
        out.entries.push_back(TrampolineEntry{0, 0, 0, "t_fallback"});
    }

    u32 slot = 1;
    auto add_hook = [&](u32 hook_id) {
        if (hook_to_slot_.count(hook_id)) return;
        FuncBuilder cb(6);
        emit_spill_call_reload(cb, hook_id, false);
        const u32 fidx = mod.AddFunction(ty_mv, cb.Finish());
        char name[32];
        std::snprintf(name, sizeof(name), "t_%x", hook_id);
        mod.AddExport(name, ExportKind::Func, fidx);

        const VAddr synth_pc = gpu::NvnDispatcher::HookIdToGuestPc(hook_id);
        hook_to_slot_[hook_id] = slot;
        pc_to_slot_[synth_pc] = slot;
        out.entries.push_back(TrampolineEntry{slot, hook_id, synth_pc, name});
        ++slot;
    };

    // Add nvnBootstrapLoader + all registered NvnDispatcher exports
    add_hook(abi::kHookNvnBootstrapLoader);
    const size_t nvn_count = gpu_.ExportCount();
    for (size_t i = 0; i < nvn_count; ++i) {
        add_hook(abi::kHookNvnBase + static_cast<u32>(i));
    }
    // Add all Track E libc/libm hooks
    for (u32 i = 0; i <= 23; ++i) {
        add_hook(abi::kHookLibcBase + i);
    }

    next_dispatch_slot_ = slot;
    out.next_free_slot = slot;
    out.wasm_binary = mod.Finish();
    return out;
}

const LoadedRecompiledModule* WasmNxEmulator::RecompileModule(u32 module_index, bool interpose_libc) {
    if (module_index >= modules_.size()) {
        last_error_ = "Invalid module index";
        return nullptr;
    }
    auto& m = modules_[module_index];
    recompiler::RecompileOptions opts;
    opts.base_vaddr = m.base_va;
    opts.memory_mode = abi::MemoryMode::PageTable;
    opts.interpose.interpose_nvn = true;
    opts.interpose.interpose_libc = interpose_libc;
    opts.extra_entry_offsets.push_back(0);  // Always include NSO .text+0 Switch entrypoint (b _start)
    opts.run_optimizations = true;

    m.recompiled = recompiler::RecompileNso(m.raw_nso_bytes, opts);
    if (!m.recompiled.ok) {
        last_error_ = m.recompiled.error;
        return nullptr;
    }
    return &m;
}

void WasmNxEmulator::RegisterDispatchSlot(VAddr guest_pc, u32 table_slot) {
    pc_to_slot_[guest_pc] = table_slot;
}

abi::CpuContext* WasmNxEmulator::MainThreadContext() {
    if (!proc_info_.main_thread) return nullptr;
    return memory_.GetCpuContext(proc_info_.main_thread->Slot());
}

// ============================================================================
// 18 HostImport Implementations
// ============================================================================
void WasmNxEmulator::HandleSvc(abi::CpuContext* ctx, u32 imm) {
    if (!ctx) return;
    ++svc_count_;
    if (imm == 0x07) {  // svcExitProcess: preserve X0 return value for test inspection
        const u64 exit_code = ctx->x[0];
        kernel_.DispatchSvc(ctx, imm);
        ctx->x[0] = exit_code;
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::Exit);
        return;
    }
    kernel_.DispatchSvc(ctx, imm);
}

i32 WasmNxEmulator::ResolvePc(VAddr pc) const {
    auto it = pc_to_slot_.find(pc);
    if (it != pc_to_slot_.end()) {
        return static_cast<i32>(it->second);
    }
    // Check synthetic interpose PC range directly
    const u32 hook_id = gpu::NvnDispatcher::GuestPcToHookId(pc);
    if (hook_id != 0) {
        auto hit = hook_to_slot_.find(hook_id);
        if (hit != hook_to_slot_.end()) {
            return static_cast<i32>(hit->second);
        }
    }
    return 0;  // Slot 0 = fallback_block
}

void WasmNxEmulator::HandleInterpose(abi::CpuContext* ctx, u32 hook_id) {
    if (!ctx) return;
    ++interpose_count_;
    // Simulate AArch64 RET (PC = X30) so tail calls & dispatch loops resume at caller's LR
    ctx->pc = ctx->x[30];
    if (hook_id == abi::kHookNvnBootstrapLoader ||
        (hook_id >= abi::kHookNvnBase && hook_id < abi::kHookNvnBase + 0x1000u)) {
        if (!gpu_.Invoke(*ctx, gpu_mem_cb_, hook_id)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "[nvn] Unhandled hook_id=0x%x", hook_id);
            kernel_.AppendLog(buf);
            ctx->x[0] = 0;
        }
        return;
    }
    if (hook_id >= abi::kHookLibcBase && hook_id < abi::kHookLibcBase + 0x100u) {
        interpose::DispatchLibc(hook_id, *ctx, libc_mem_acc_);
        return;
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "[interpose] Unknown hook_id=0x%x", hook_id);
    kernel_.AppendLog(buf);
}

u64 WasmNxEmulator::MemReadSlow(abi::CpuContext* ctx, VAddr va, u32 size) {
    return memory_.MemReadSlow(ctx, va, size);
}

void WasmNxEmulator::MemWriteSlow(abi::CpuContext* ctx, VAddr va, u64 val, u32 size) {
    memory_.MemWriteSlow(ctx, va, val, size);
}

runtime::U128 WasmNxEmulator::MemRead128(abi::CpuContext* ctx, VAddr va) {
    return memory_.MemRead128(ctx, va);
}

void WasmNxEmulator::MemWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi) {
    memory_.MemWrite128(ctx, va, runtime::U128{lo, hi});
}

u64 WasmNxEmulator::ExclRead(abi::CpuContext* ctx, VAddr va, u32 size) {
    return memory_.ExclRead(ctx, va, size);
}

u32 WasmNxEmulator::ExclWrite(abi::CpuContext* ctx, VAddr va, u64 val, u32 size) {
    return memory_.ExclWrite(ctx, va, val, size);
}

runtime::U128 WasmNxEmulator::ExclRead128(abi::CpuContext* ctx, VAddr va) {
    return memory_.ExclRead128(ctx, va);
}

u32 WasmNxEmulator::ExclWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi) {
    return memory_.ExclWrite128(ctx, va, lo, hi);
}

void WasmNxEmulator::ExclClear(abi::CpuContext* ctx) {
    memory_.ExclClear(ctx);
}

u64 WasmNxEmulator::GetCntpct(abi::CpuContext*) {
    return runtime::GetCntpct();
}

void WasmNxEmulator::DataCacheOp(abi::CpuContext* ctx, VAddr va, u32 op) {
    runtime::DataCacheOp(memory_, ctx, va, op);
}

void WasmNxEmulator::ExceptionRaised(abi::CpuContext* ctx, VAddr pc, u32 exc) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "[cpu] Exception=%u at PC=0x%llx",
                  exc, static_cast<unsigned long long>(pc));
    kernel_.AppendLog(buf);
    if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::Break);
}

void WasmNxEmulator::FallbackBlock(abi::CpuContext* ctx, VAddr pc) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "[cpu] Unresolved PC=0x%llx",
                  static_cast<unsigned long long>(pc));
    kernel_.AppendLog(buf);
    if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::Unimpl);
}

u64 WasmNxEmulator::FpHelper(abi::CpuContext* ctx, u32 op, u64 a, u64 b, u64 c) {
    return runtime::FpHelper(ctx, op, a, b, c);
}

void WasmNxEmulator::VecHelper(abi::CpuContext* ctx, u32 op, u32 rd, u32 rn, u32 rm, u32 imm) {
    runtime::VecHelper(ctx, op, rd, rn, rm, imm);
}

}  // namespace wasmnx::emulator
