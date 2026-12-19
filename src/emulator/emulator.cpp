#include "emulator/emulator.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
    gpu_.Runtime().EnableUploadStaging(32ULL * 1024 * 1024);

    services_.Video().SetFindNvnTextureCallback([this](VAddr guest_va) -> u32 {
        const u32 tex_id = gpu_.Runtime().FindTextureIdAtGuestVa(guest_va);
        if (tex_id != 0) {
            gpu_.Runtime().MarkTextureHostVideoOwned(tex_id);
        }
        return tex_id;
    });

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
    if (fw->HasSystemVersion()) {
        const auto& raw_sv = fw->GetSystemVersion().raw;
        services_.AttachSystemVersion(std::span<const u8>(
            reinterpret_cast<const u8*>(&raw_sv), sizeof(raw_sv)));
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

bool WasmNxEmulator::LoadFirmwareApplet(u64 program_id,
                                        std::span<const u8> zip_bytes,
                                        std::string_view prod_keys_text) {
    if (!prod_keys_text.empty()) {
        keys_.LoadProdKeysText(prod_keys_text);
    }
    if (!zip_bytes.empty() || !firmware_) {
        if (!LoadFirmwareZip(zip_bytes, prod_keys_text)) {
            return false;
        }
    }
    firmware::FirmwareAppletPackage applet;
    if (!firmware_->LoadApplet(program_id, keys_, applet)) {
        last_error_ = "Failed to load firmware applet: " + firmware_->LastError();
        return false;
    }

    // Map well-known Switch System / Library Applet Program IDs to Horizon AppletId
    u32 applet_id = 0x0F;  // Default: qlaunch
    switch (program_id) {
        case 0x0100000000001000ULL: applet_id = 0x0F; break;  // qlaunch (Home Menu)
        case 0x0100000000001001ULL: applet_id = 0x0A; break;  // auth
        case 0x0100000000001002ULL: applet_id = 0x0B; break;  // cabinet
        case 0x0100000000001003ULL: applet_id = 0x0C; break;  // controller
        case 0x0100000000001004ULL: applet_id = 0x0D; break;  // dataErase
        case 0x0100000000001005ULL: applet_id = 0x0E; break;  // error
        case 0x0100000000001006ULL: applet_id = 0x0F; break;  // netConnect
        case 0x0100000000001007ULL: applet_id = 0x10; break;  // playerSelect
        case 0x0100000000001008ULL: applet_id = 0x11; break;  // swkbd
        case 0x0100000000001009ULL: applet_id = 0x12; break;  // miiEdit
        case 0x010000000000100CULL: applet_id = 0x13; break;  // overlayDisp
        case 0x010000000000100DULL: applet_id = 0x14; break;  // photoViewer
        case 0x0100000000001013ULL: applet_id = 0x19; break;  // myPage
        default: break;
    }
    services_.SetSystemAppletKind(applet_id);

    if (applet.romfs_storage) {
        services_.MountRomFs(applet.romfs_storage);
    }

    std::vector<std::vector<u8>> raws;
    raws.reserve(applet.raw_nsos.size());
    for (auto& p : applet.raw_nsos) {
        raws.push_back(std::move(p.second));
    }

    u64 stack_sz = 0x200000ULL;
    if (applet.npdm_bytes.size() >= 0x20 && std::memcmp(applet.npdm_bytes.data(), "META", 4) == 0) {
        u32 npdm_stack = 0;
        std::memcpy(&npdm_stack, applet.npdm_bytes.data() + 0x1C, 4);
        if (npdm_stack > stack_sz) stack_sz = npdm_stack;
    }

    return LoadLoadedNsosAndLink(applet.nsos, raws, program_id, stack_sz);
}

bool WasmNxEmulator::RegisterTitle(u64 title_id, std::string_view name, std::string_view author,
                                   std::string_view display_version, std::span<const u8> icon_jpeg) {
    if (title_id == 0) return false;
    runtime::InstalledTitleEntry entry;
    entry.title_id = title_id;
    entry.name = std::string(name);
    entry.author = std::string(author);
    entry.display_version = std::string(display_version.empty() ? "1.0.0" : display_version);
    entry.nacp_raw = runtime::HorizonServices::BuildDefaultNacp(
        entry.name, entry.author, entry.display_version, title_id);
    if (!icon_jpeg.empty()) {
        entry.icon_jpeg.assign(icon_jpeg.begin(), icon_jpeg.end());
    }
    services_.RegisterTitle(std::move(entry));
    return true;
}

bool WasmNxEmulator::RegisterTitleFromNspBuffer(std::span<const u8> nsp_bytes,
                                                std::string_view prod_keys_text) {
    if (!prod_keys_text.empty()) {
        keys_.LoadProdKeysText(prod_keys_text);
    }
    auto st = std::make_shared<runtime::fs::MemoryStorage>(
        std::vector<u8>(nsp_bytes.begin(), nsp_bytes.end()));
    runtime::fs::Pfs0 pfs0;
    if (!pfs0.Open(st)) return false;

    // Parse tickets first so encrypted NCAs open cleanly
    for (const auto& e : pfs0.Entries()) {
        if (e.name.size() >= 4 && e.name.substr(e.name.size() - 4) == ".tik") {
            if (auto tst = pfs0.OpenFile(e)) {
                auto bytes = tst->ReadAll();
                keys_.ParseAndAddTicket(bytes);
            }
        }
    }

    u64 title_id = 0;
    std::vector<u8> nacp_raw;
    std::vector<u8> icon_jpeg;
    for (const auto& e : pfs0.Entries()) {
        if (e.name.size() < 4 || e.name.substr(e.name.size() - 4) != ".nca") continue;
        if (e.name.size() >= 9 && e.name.substr(e.name.size() - 9) == ".cnmt.nca") continue;
        auto nst = pfs0.OpenFile(e);
        if (!nst) continue;
        runtime::fs::Nca nca;
        if (!nca.Open(nst, keys_)) continue;
        if (nca.ContentType() == runtime::fs::NcaContentType::Program && title_id == 0) {
            title_id = nca.ProgramId() & ~0xFFFULL;
        } else if (nca.ContentType() == runtime::fs::NcaContentType::Control) {
            if (title_id == 0) title_id = nca.ProgramId() & ~0xFFFULL;
            auto rfs_st = nca.OpenRomFsStorage(nullptr);
            if (rfs_st) {
                runtime::fs::RomFs romfs;
                if (romfs.Open(rfs_st)) {
                    if (auto nf = romfs.OpenFile("/control.nacp")) {
                        nacp_raw = nf->ReadAll();
                    }
                    static constexpr const char* kIcons[] = {
                        "/icon_AmericanEnglish.dat", "/icon_BritishEnglish.dat",
                        "/icon_Japanese.dat", "/icon_French.dat", "/icon_German.dat",
                    };
                    for (const char* icon_path : kIcons) {
                        if (auto icf = romfs.OpenFile(icon_path)) {
                            icon_jpeg = icf->ReadAll();
                            if (!icon_jpeg.empty()) break;
                        }
                    }
                }
            }
        }
    }

    if (title_id == 0) return false;
    runtime::InstalledTitleEntry entry;
    entry.title_id = title_id;
    if (nacp_raw.size() >= 0x4000) {
        entry.nacp_raw = std::move(nacp_raw);
        // Extract AmericanEnglish title + publisher strings from NACP entry 0
        auto read_cstr = [](const u8* p, size_t max_len) {
            size_t n = 0;
            while (n < max_len && p[n] != '\0') ++n;
            return std::string(reinterpret_cast<const char*>(p), n);
        };
        entry.name = read_cstr(entry.nacp_raw.data(), 0x200);
        entry.author = read_cstr(entry.nacp_raw.data() + 0x200, 0x100);
        entry.display_version = read_cstr(entry.nacp_raw.data() + 0x3060, 0x10);
    } else {
        entry.name = "Switch Title";
        entry.author = "Unknown";
        entry.display_version = "1.0.0";
        entry.nacp_raw = runtime::HorizonServices::BuildDefaultNacp(
            entry.name, entry.author, entry.display_version, title_id);
    }
    entry.icon_jpeg = std::move(icon_jpeg);
    services_.RegisterTitle(std::move(entry));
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
    // Parse each module's MOD0/ELF dynamic section to locate nvnPrivate0 (and
    // apply relocations when booting standalone NSOs without rtld).
    // When rtld is present as module 0, Horizon's real rtld performs dynamic
    // linking and lazy PLT setup itself: pre-applying R_AARCH64_JUMP_SLOT would
    // clobber the initial PLT0 offsets that rtld validates (causing svcBreak).
    const bool has_rtld = !modules_.empty() && modules_[0].name == "rtld";
    nvn_private0_vas_.clear();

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
            nvn_private0_vas_.push_back(priv_va);
            const u32 zero = 0;
            memory_.WriteBytes(priv_va, &zero, sizeof(zero));
        }

        // Auto-detect game's NintendoSDK NVN API major version from sdk/subsdk .rodata
        // (NintendoSDK 1.x-10.x use NVN 53.x; NintendoSDK 11.x+ use NVN 55.x)
        static constexpr std::string_view kNvnTag = "NintendoSDK_NVN-";
        const auto& img = parsed_mods[i].image;
        const std::string_view img_sv(reinterpret_cast<const char*>(img.data()), img.size());
        const size_t pos = img_sv.find(kNvnTag);
        if (pos != std::string_view::npos && pos + kNvnTag.size() < img_sv.size()) {
            const int sdk_major = std::atoi(img_sv.data() + pos + kNvnTag.size());
            if (sdk_major > 0 && sdk_major < 11) {
                gpu_.Runtime().SetDeviceInfo(0, 53);   // NVN_DEVICE_INFO_API_MAJOR_VERSION
                gpu_.Runtime().SetDeviceInfo(1, 300);  // NVN_DEVICE_INFO_API_MINOR_VERSION
            } else if (sdk_major >= 11) {
                gpu_.Runtime().SetDeviceInfo(0, 55);
                gpu_.Runtime().SetDeviceInfo(1, 13);
            }
        } else if (parsed_mods[i].nvn_api_major_hint.has_value()) {
            gpu_.Runtime().SetDeviceInfo(0, static_cast<i32>(*parsed_mods[i].nvn_api_major_hint));
            gpu_.Runtime().SetDeviceInfo(1, static_cast<i32>(parsed_mods[i].nvn_api_minor_hint.value_or(0)));
        } else if (parsed_mods[i].static_nvn_detected) {
            // Modern statically linked Switch applets (Firmware 11.x-23.x) default to NVN 55.15
            gpu_.Runtime().SetDeviceInfo(0, 55);
            gpu_.Runtime().SetDeviceInfo(1, 15);
        }
    }

    if (has_rtld) {
        return;
    }

    // Override nvnBootstrapLoader globally so PLT/GOT imports in standalone NSOs resolve directly to our hook PC!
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
    if (trace_ && svc_count_ <= 200) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[svc#%llu] id=0x%02x x0=0x%llx x1=0x%llx x2=0x%llx pc=0x%llx",
                      static_cast<unsigned long long>(svc_count_), imm,
                      static_cast<unsigned long long>(ctx->x[0]),
                      static_cast<unsigned long long>(ctx->x[1]),
                      static_cast<unsigned long long>(ctx->x[2]),
                      static_cast<unsigned long long>(ctx->pc));
        kernel_.AppendLog(buf);
    }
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
        if (hook_id == abi::kHookNvnBootstrapLoader) {
            const u32 zero = 0;
            for (VAddr priv_va : nvn_private0_vas_) {
                memory_.WriteBytes(priv_va, &zero, sizeof(zero));
            }
        }
        const u64 x0_in = ctx->x[0];
        const u64 x1_in = ctx->x[1];
        const bool ok = gpu_.Invoke(*ctx, gpu_mem_cb_, hook_id);
        const std::string_view name = (hook_id == abi::kHookNvnBootstrapLoader)
            ? std::string_view("nvnBootstrapLoader")
            : gpu_.GetExportName(hook_id);
        if (!ok) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "[nvn] UNHANDLED hook_id=0x%x (%.*s) x0=0x%llx x1=0x%llx",
                          hook_id, static_cast<int>(name.size()), name.data(),
                          static_cast<unsigned long long>(x0_in), static_cast<unsigned long long>(x1_in));
            kernel_.AppendLog(buf);
            ctx->x[0] = 0;
        } else if (trace_ && interpose_count_ <= 900) {
            if (name != "nvnDeviceGetProcAddress") {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "[nvn#%llu] %.*s (0x%x) x0=0x%llx x1=0x%llx -> ret=0x%llx",
                              static_cast<unsigned long long>(interpose_count_),
                              static_cast<int>(name.size()), name.data(), hook_id,
                              static_cast<unsigned long long>(x0_in),
                              static_cast<unsigned long long>(x1_in),
                              static_cast<unsigned long long>(ctx->x[0]));
                kernel_.AppendLog(buf);
            } else if (ctx->x[0] == 0) {
                std::string sym;
                memory_.ReadCString(x1_in, sym, 128);
                char buf[160];
                std::snprintf(buf, sizeof(buf), "[nvn#%llu] GetProcAddress MISS: '%s'",
                              static_cast<unsigned long long>(interpose_count_), sym.c_str());
                kernel_.AppendLog(buf);
            }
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
    u64 v = memory_.MemReadSlow(ctx, va, size);
    if (ctx && ctx->halt_reason == static_cast<u32>(abi::HaltReason::MemFault)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[mem] READ FAULT va=0x%llx sz=%u pc=0x%llx used_ram=%lluMB/%lluMB",
                      static_cast<unsigned long long>(va), size,
                      static_cast<unsigned long long>(ctx->pc),
                      static_cast<unsigned long long>(memory_.UsedPhysicalBytes() >> 20),
                      static_cast<unsigned long long>(memory_.TotalPhysicalBytes() >> 20));
        kernel_.AppendLog(buf);
    }
    return v;
}

void WasmNxEmulator::MemWriteSlow(abi::CpuContext* ctx, VAddr va, u64 val, u32 size) {
    memory_.MemWriteSlow(ctx, va, val, size);
    if (ctx && ctx->halt_reason == static_cast<u32>(abi::HaltReason::MemFault)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[mem] WRITE FAULT va=0x%llx sz=%u pc=0x%llx used_ram=%lluMB/%lluMB",
                      static_cast<unsigned long long>(va), size,
                      static_cast<unsigned long long>(ctx->pc),
                      static_cast<unsigned long long>(memory_.UsedPhysicalBytes() >> 20),
                      static_cast<unsigned long long>(memory_.TotalPhysicalBytes() >> 20));
        kernel_.AppendLog(buf);
    }
}

runtime::U128 WasmNxEmulator::MemRead128(abi::CpuContext* ctx, VAddr va) {
    auto v = memory_.MemRead128(ctx, va);
    if (ctx && ctx->halt_reason == static_cast<u32>(abi::HaltReason::MemFault)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[mem] READ128 FAULT va=0x%llx pc=0x%llx used_ram=%lluMB/%lluMB",
                      static_cast<unsigned long long>(va),
                      static_cast<unsigned long long>(ctx->pc),
                      static_cast<unsigned long long>(memory_.UsedPhysicalBytes() >> 20),
                      static_cast<unsigned long long>(memory_.TotalPhysicalBytes() >> 20));
        kernel_.AppendLog(buf);
    }
    return v;
}

void WasmNxEmulator::MemWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi) {
    memory_.MemWrite128(ctx, va, runtime::U128{lo, hi});
    if (ctx && ctx->halt_reason == static_cast<u32>(abi::HaltReason::MemFault)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[mem] WRITE128 FAULT va=0x%llx pc=0x%llx used_ram=%lluMB/%lluMB",
                      static_cast<unsigned long long>(va),
                      static_cast<unsigned long long>(ctx->pc),
                      static_cast<unsigned long long>(memory_.UsedPhysicalBytes() >> 20),
                      static_cast<unsigned long long>(memory_.TotalPhysicalBytes() >> 20));
        kernel_.AppendLog(buf);
    }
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
