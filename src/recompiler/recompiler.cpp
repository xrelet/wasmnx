#include "recompiler/recompiler.hpp"
#include "interpose/interpose_registry.hpp"

#include <cstdio>
#include <sstream>
#include <unordered_set>

namespace wasmnx::recompiler {

namespace {

std::optional<u32> FindEglGlesHookWithAlias(std::string_view name) {
    if (auto hook = interpose::FindEglGlesHookId(name)) {
        return hook;
    }
    constexpr std::string_view kSuffixes[] = {"OES", "EXT", "ARB", "KHR", "NV", "ANGLE", "APPLE"};
    for (auto suf : kSuffixes) {
        if (name.size() > suf.size() + 3 && name.ends_with(suf)) {
            if (auto hook = interpose::FindEglGlesHookId(name.substr(0, name.size() - suf.size()))) {
                return hook;
            }
        }
    }
    return std::nullopt;
}

bool IsEglSymbolName(std::string_view name) {
    return name.size() > 3 && name.starts_with("egl") && name[3] >= 'A' && name[3] <= 'Z';
}

bool IsGlSymbolName(std::string_view name) {
    return name.size() > 2 && name.starts_with("gl") && name[2] >= 'A' && name[2] <= 'Z';
}

std::string EscapeJson(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<u8>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<u8>(c)));
                out += buf;
            } else {
                out.push_back(c);
            }
            break;
        }
    }
    return out;
}

void AppendU64Dec(std::string& out, u64 v) {
    char buf[24];
    int n = std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    if (n > 0) out.append(buf, static_cast<size_t>(n));
}

void AppendHexU64(std::string& out, u64 v) {
    char buf[24];
    int n = std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
    if (n > 0) out.append(buf, static_cast<size_t>(n));
}

std::string BuildMetadataJsonFromLifted(const loader::LoadedModule& mod,
                                        const RecompileOptions& opts,
                                        const LiftedModule& lifted,
                                        const EmitStats& stats,
                                        u32 shard_begin,
                                        u32 shard_end) {
    const size_t fn_count = shard_end - shard_begin;
    std::string out;
    out.reserve(fn_count * (opts.compact_metadata ? 46 : 112) + 512);
    out += "{\"version\":1,\"calling_convention\":\"multivalue_x0_x3_sp\",\"module\":\"";
    out += EscapeJson(mod.module_name);
    out += "\",\"base_vaddr\":\"";
    AppendHexU64(out, opts.base_vaddr);
    out += "\",\"memory_mode\":";
    AppendU64Dec(out, static_cast<u32>(opts.memory_mode));
    if (opts.shard_count > 1) {
        out += ",\"shard_index\":";
        AppendU64Dec(out, opts.shard_index);
        out += ",\"shard_count\":";
        AppendU64Dec(out, opts.shard_count);
    }
    out += ",\"image_size\":";
    AppendU64Dec(out, mod.virtual_size ? mod.virtual_size : mod.image.size());
    out += ",\"text_offset\":";
    AppendU64Dec(out, mod.text_offset);
    out += ",\"text_size\":";
    AppendU64Dec(out, mod.text_size);
    out += ",\"ro_offset\":";
    AppendU64Dec(out, mod.ro_offset);
    out += ",\"ro_size\":";
    AppendU64Dec(out, mod.ro_size);
    out += ",\"data_offset\":";
    AppendU64Dec(out, mod.data_offset);
    out += ",\"data_size\":";
    AppendU64Dec(out, mod.data_size);
    out += ",\"bss_offset\":";
    AppendU64Dec(out, mod.bss_offset);
    out += ",\"bss_size\":";
    AppendU64Dec(out, mod.bss_size);

    if (mod.nvn_bootstrap_loader_offset.has_value()) {
        out += ",\"nvnBootstrapLoader\":\"";
        AppendHexU64(out, opts.base_vaddr + *mod.nvn_bootstrap_loader_offset);
        out += '"';
    }
    if (mod.static_nvn_detected) {
        out += ",\"static_nvn_detected\":true";
    }
    if (mod.nvn_private0_offset.has_value()) {
        out += ",\"nvnPrivate0\":\"";
        AppendHexU64(out, opts.base_vaddr + *mod.nvn_private0_offset);
        out += '"';
    }

    out += ",\"stats\":{\"functions\":";
    AppendU64Dec(out, stats.total_functions);
    out += ",\"interposed\":";
    AppendU64Dec(out, stats.interposed_functions);
    out += ",\"blocks\":";
    AppendU64Dec(out, stats.total_blocks);
    out += ",\"ir_insts\":";
    AppendU64Dec(out, stats.total_ir_insts);
    out += ",\"fp_helper_calls\":";
    AppendU64Dec(out, stats.fp_helper_calls);
    out += ",\"vec_helper_calls\":";
    AppendU64Dec(out, stats.vec_helper_calls);
    out += "},\"functions\":[";

    for (u32 idx = shard_begin; idx < shard_end; ++idx) {
        const auto& fn = lifted.functions[idx];
        if (idx > shard_begin) out.push_back(',');
        if (opts.compact_metadata) {
            out += "{\"vaddr\":\"";
            AppendHexU64(out, fn.vaddr);
            out += "\",\"dispatch_export\":\"";
            out += fn.dispatch_export;
            out += "\"}";
        } else {
            out += "{\"idx\":";
            AppendU64Dec(out, fn.func_index);
            out += ",\"wasm_idx\":";
            AppendU64Dec(out, static_cast<u32>(abi::HostImport::Count) + (idx - shard_begin));
            out += ",\"offset\":";
            AppendU64Dec(out, fn.offset);
            out += ",\"vaddr\":\"";
            AppendHexU64(out, fn.vaddr);
            out += "\",\"export\":\"";
            out += EscapeJson(fn.export_name);
            out += "\",\"dispatch_export\":\"";
            out += EscapeJson(fn.dispatch_export);
            out += '"';
            if (!fn.symbol_name.empty()) {
                out += ",\"symbol\":\"";
                out += EscapeJson(fn.symbol_name);
                out += '"';
            }
            out += ",\"blocks\":";
            AppendU64Dec(out, fn.lifted_block_count ? fn.lifted_block_count
                                                    : static_cast<u32>(fn.blocks.size()));
            if (fn.is_interposed) {
                out += ",\"interposed\":true,\"hook_id\":";
                AppendU64Dec(out, fn.hook_id);
            }
            out.push_back('}');
        }
    }
    out += "]}";
    return out;
}

RecompileResult RecompileLoadedModuleImpl(loader::LoadedModule& mod,
                                          const RecompileOptions& opts,
                                          bool consume_mod) {
    RecompileResult res;
    res.module_name = mod.module_name;
    res.image_size  = mod.virtual_size ? mod.virtual_size : mod.image.size();
    res.text_offset = mod.text_offset;
    res.text_size   = mod.text_size;
    res.ro_offset   = mod.ro_offset;
    res.ro_size     = mod.ro_size;
    res.data_offset = mod.data_offset;
    res.data_size   = mod.data_size;
    res.bss_offset  = mod.bss_offset;
    res.bss_size    = mod.bss_size;
    res.nvn_bootstrap_loader_offset = mod.nvn_bootstrap_loader_offset;
    res.nvn_private0_offset         = mod.nvn_private0_offset;
    res.static_nvn_detected         = mod.static_nvn_detected;

    if (mod.text_size < 4) {
        res.error = "Module contains no executable AArch64 instructions";
        return res;
    }

    InterposeConfig effective_interpose = opts.interpose;
    if (effective_interpose.interpose_nvn) {
        std::unordered_set<u64> hooked_offsets;
        for (const auto& [off, _] : effective_interpose.offset_hooks) {
            hooked_offsets.insert(off);
        }
        if (mod.nvn_bootstrap_loader_offset.has_value()) {
            effective_interpose.offset_hooks.try_emplace(
                *mod.nvn_bootstrap_loader_offset, abi::kHookNvnBootstrapLoader);
            hooked_offsets.insert(*mod.nvn_bootstrap_loader_offset);
        }
        bool exports_known_egl_gles = false;
        for (const auto& sym : mod.symbols) {
            if (sym.name.empty()) continue;
            if (auto hook = FindEglGlesHookWithAlias(sym.name)) {
                effective_interpose.custom_hooks.try_emplace(sym.name, *hook);
                if (sym.IsDefined()) {
                    exports_known_egl_gles = true;
                    hooked_offsets.insert(sym.offset);
                }
            } else if (auto vhook = interpose::FindVulkanHookId(sym.name)) {
                effective_interpose.custom_hooks.try_emplace(sym.name, *vhook);
                if (sym.IsDefined()) {
                    hooked_offsets.insert(sym.offset);
                }
            }
        }
        if (exports_known_egl_gles) {
            for (const auto& sym : mod.symbols) {
                if (sym.name.empty() || !sym.IsDefined()) continue;
                if (effective_interpose.custom_hooks.contains(sym.name)) continue;
                if (hooked_offsets.contains(sym.offset)) continue;
                if (IsEglSymbolName(sym.name)) {
                    effective_interpose.custom_hooks.try_emplace(
                        sym.name, interpose::kEglGlesNoopEglHookId);
                } else if (IsGlSymbolName(sym.name)) {
                    effective_interpose.custom_hooks.try_emplace(
                        sym.name, interpose::kEglGlesNoopGlHookId);
                }
            }
        }
    }
    InterposeTable interpose(effective_interpose);

    CfgOptions cfg_opts;
    cfg_opts.base_vaddr = opts.base_vaddr;
    cfg_opts.extra_entry_offsets = opts.extra_entry_offsets;
    cfg_opts.run_optimizations = opts.run_optimizations;

    LiftedModule lifted = DiscoverModuleFunctions(mod, interpose, cfg_opts);
    if (lifted.functions.empty()) {
        res.error = "CFG recovery produced zero functions";
        return res;
    }

    EmitOptions emit_opts;
    emit_opts.memory_mode = opts.memory_mode;
    emit_opts.dispatch_base_slot = opts.dispatch_base_slot;
    emit_opts.export_symbol_names = opts.export_symbol_names;
    emit_opts.emit_thin_entry_wrappers = opts.emit_thin_entry_wrappers;
    emit_opts.shard_index = opts.shard_index;
    emit_opts.shard_count = opts.shard_count;
    emit_opts.run_optimizations = opts.run_optimizations;
    emit_opts.tail_call_other_modules = opts.tail_call_other_modules;

    u32 shard_begin = 0;
    u32 shard_end = static_cast<u32>(lifted.functions.size());
    ComputeShardFuncRange(static_cast<u32>(lifted.functions.size()),
                          emit_opts.shard_index, emit_opts.shard_count,
                          shard_begin, shard_end);

    wasm::ModuleWriter writer = EmitWasmModuleWriterStreaming(
        lifted, emit_opts,
        [&](LiftedFunction& fn) { LiftSingleFunction(mod, lifted, fn, cfg_opts); },
        &res.stats);

    // Release the large decompressed NSO image and symbol table as soon as code emission finishes.
    if (consume_mod) {
        mod.image.clear();
        mod.image.shrink_to_fit();
        mod.symbols.clear();
        mod.symbols.shrink_to_fit();
    }

    res.metadata_json =
        BuildMetadataJsonFromLifted(mod, opts, lifted, res.stats, shard_begin, shard_end);

    if (!opts.compact_metadata) {
        res.functions.reserve(shard_end - shard_begin);
        for (u32 idx = shard_begin; idx < shard_end; ++idx) {
            auto& fn = lifted.functions[idx];
            RecompiledFunctionMeta m;
            m.func_index      = fn.func_index;
            m.wasm_func_index = static_cast<u32>(abi::HostImport::Count) + (idx - shard_begin);
            m.offset          = fn.offset;
            m.vaddr           = fn.vaddr;
            m.export_name     = std::move(fn.export_name);
            m.dispatch_export = std::move(fn.dispatch_export);
            m.symbol_name     = std::move(fn.symbol_name);
            m.block_count     = fn.lifted_block_count ? fn.lifted_block_count
                                                      : static_cast<u32>(fn.blocks.size());
            m.is_interposed   = fn.is_interposed;
            m.hook_id         = fn.hook_id;
            res.functions.push_back(std::move(m));
        }
    }

    // Free CFG structures before assembling the final contiguous WASM binary.
    lifted.functions.clear();
    lifted.functions.shrink_to_fit();
    std::unordered_map<VAddr, u32>{}.swap(lifted.vaddr_to_func);

    if (opts.embed_metadata_section) {
        std::vector<u8> meta_bytes(res.metadata_json.begin(), res.metadata_json.end());
        writer.AddCustomSection("wasmnx.meta", std::move(meta_bytes));
    }

    res.wasm_binary = writer.TakeBinary();
    res.ok = true;
    return res;
}

}  // namespace

RecompileResult RecompileLoadedModule(const loader::LoadedModule& mod,
                                      const RecompileOptions& opts) {
    return RecompileLoadedModuleImpl(const_cast<loader::LoadedModule&>(mod), opts, false);
}

RecompileResult RecompileLoadedModuleConsume(loader::LoadedModule&& mod,
                                             const RecompileOptions& opts) {
    return RecompileLoadedModuleImpl(mod, opts, true);
}

RecompileResult RecompileNso(std::span<const u8> nso_bytes,
                             const RecompileOptions& opts) {
    loader::LoadedModule mod;
    std::string err;
    if (!loader::ParseNso(nso_bytes, mod, &err)) {
        RecompileResult res;
        res.error = std::move(err);
        return res;
    }
    return RecompileLoadedModule(mod, opts);
}

RecompileResult RecompileElf64(std::span<const u8> elf_bytes,
                               const RecompileOptions& opts) {
    loader::LoadedModule mod;
    std::string err;
    if (!loader::ParseElf64(elf_bytes, mod, &err)) {
        RecompileResult res;
        res.error = std::move(err);
        return res;
    }
    return RecompileLoadedModule(mod, opts);
}

RecompileResult RecompileRaw(std::span<const u8> code_bytes,
                             const RecompileOptions& opts) {
    loader::LoadedModule mod = loader::LoadRawCode(code_bytes, "raw");
    return RecompileLoadedModule(mod, opts);
}

}  // namespace wasmnx::recompiler
