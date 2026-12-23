#include <cstring>
#include <string>
#include <vector>

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "common/abi.hpp"
#include "loader/nso.hpp"
#include "recompiler/recompiler.hpp"

namespace {

using namespace wasmnx;
using emscripten::val;

std::vector<u8> BytesFromJs(const val& input) {
    const size_t len = static_cast<size_t>(input["byteLength"].as<double>());
    std::vector<u8> buf(len);
    if (len > 0) {
        val mem_view = val(emscripten::typed_memory_view(len, buf.data()));
        mem_view.call<void>("set", input);
    }
    return buf;
}

val BytesToJs(std::span<const u8> data) {
    val u8_arr = val::global("Uint8Array").new_(static_cast<u32>(data.size()));
    if (!data.empty()) {
        val src_view = val(emscripten::typed_memory_view(data.size(), data.data()));
        u8_arr.call<void>("set", src_view);
    }
    return u8_arr;
}

recompiler::RecompileOptions ParseJsOptions(const val& js_opts) {
    recompiler::RecompileOptions opts;
    if (js_opts.isUndefined() || js_opts.isNull()) {
        return opts;
    }

    if (js_opts.hasOwnProperty("baseVaddr")) {
        const val bv = js_opts["baseVaddr"];
        if (bv.typeOf().as<std::string>() == "bigint") {
            opts.base_vaddr = bv.as<u64>();
        } else if (bv.typeOf().as<std::string>() == "string") {
            opts.base_vaddr = std::strtoull(bv.as<std::string>().c_str(), nullptr, 0);
        } else {
            opts.base_vaddr = static_cast<u64>(bv.as<double>());
        }
    }

    if (js_opts.hasOwnProperty("memoryMode")) {
        const val mm = js_opts["memoryMode"];
        if (mm.typeOf().as<std::string>() == "string") {
            const std::string s = mm.as<std::string>();
            opts.memory_mode = (s == "direct") ? abi::MemoryMode::Direct : abi::MemoryMode::PageTable;
        } else {
            opts.memory_mode = static_cast<abi::MemoryMode>(mm.as<u32>());
        }
    }

    if (js_opts.hasOwnProperty("dispatchBaseSlot")) {
        opts.dispatch_base_slot = js_opts["dispatchBaseSlot"].as<i32>();
    }
    if (js_opts.hasOwnProperty("exportSymbolNames")) {
        opts.export_symbol_names = js_opts["exportSymbolNames"].as<bool>();
    }
    if (js_opts.hasOwnProperty("emitThinEntryWrappers")) {
        opts.emit_thin_entry_wrappers = js_opts["emitThinEntryWrappers"].as<bool>();
    }
    if (js_opts.hasOwnProperty("embedMetadataSection")) {
        opts.embed_metadata_section = js_opts["embedMetadataSection"].as<bool>();
    }
    if (js_opts.hasOwnProperty("compactMetadata")) {
        opts.compact_metadata = js_opts["compactMetadata"].as<bool>();
    }
    if (js_opts.hasOwnProperty("shardIndex")) {
        opts.shard_index = js_opts["shardIndex"].as<u32>();
    }
    if (js_opts.hasOwnProperty("shardCount")) {
        opts.shard_count = js_opts["shardCount"].as<u32>();
    }
    if (js_opts.hasOwnProperty("runOptimizations")) {
        opts.run_optimizations = js_opts["runOptimizations"].as<bool>();
    }
    if (js_opts.hasOwnProperty("tailCallOtherModules")) {
        opts.tail_call_other_modules = js_opts["tailCallOtherModules"].as<bool>();
    }
    if (js_opts.hasOwnProperty("interposeNvn")) {
        opts.interpose.interpose_nvn = js_opts["interposeNvn"].as<bool>();
    }
    if (js_opts.hasOwnProperty("interposeLibc")) {
        opts.interpose.interpose_libc = js_opts["interposeLibc"].as<bool>();
    }
    if (js_opts.hasOwnProperty("extraEntryOffsets")) {
        const val arr = js_opts["extraEntryOffsets"];
        const u32 n = arr["length"].as<u32>();
        for (u32 i = 0; i < n; ++i) {
            const val elem = arr[i];
            if (elem.typeOf().as<std::string>() == "bigint") {
                opts.extra_entry_offsets.push_back(elem.as<u64>());
            } else {
                opts.extra_entry_offsets.push_back(static_cast<u64>(elem.as<double>()));
            }
        }
    }
    if (js_opts.hasOwnProperty("customHooks")) {
        const val hooks = js_opts["customHooks"];
        const val keys = val::global("Object").call<val>("keys", hooks);
        const u32 n = keys["length"].as<u32>();
        for (u32 i = 0; i < n; ++i) {
            const std::string k = keys[i].as<std::string>();
            opts.interpose.custom_hooks[k] = hooks[k].as<u32>();
        }
    }
    return opts;
}

val PackResult(recompiler::RecompileResult&& res, std::span<const u8> flat_image) {
    val obj = val::object();
    obj.set("ok", res.ok);
    obj.set("error", res.error);
    obj.set("metadataJson", res.metadata_json);
    res.metadata_json.clear();
    res.metadata_json.shrink_to_fit();
    obj.set("wasm", BytesToJs(res.wasm_binary));
    res.wasm_binary.clear();
    res.wasm_binary.shrink_to_fit();
    obj.set("image", BytesToJs(flat_image));
    return obj;
}

val JsRecompileNso(val nso_u8, val js_opts) {
    const char* stage = "copy_input";
    try {
        stage = "parse_options";
        const auto opts = ParseJsOptions(js_opts);
        const bool include_image = js_opts.isUndefined() || js_opts.isNull() ||
                                   !js_opts.hasOwnProperty("includeImage") ||
                                   js_opts["includeImage"].as<bool>();
        loader::LoadedModule mod;
        {
            stage = "copy_input";
            std::vector<u8> bytes = BytesFromJs(nso_u8);
            stage = "parse_nso";
            std::string err;
            if (!loader::ParseNso(bytes, mod, &err)) {
                recompiler::RecompileResult fail;
                fail.ok = false;
                fail.error = std::move(err);
                return PackResult(std::move(fail), {});
            }
            // `bytes` is freed immediately on scope exit before CFG discovery & WASM emission!
        }
        stage = "recompile";
        recompiler::RecompileResult res = include_image
            ? recompiler::RecompileLoadedModule(mod, opts)
            : recompiler::RecompileLoadedModuleConsume(std::move(mod), opts);
        stage = "pack_result";
        return PackResult(std::move(res),
                          include_image ? std::span<const u8>(mod.image) : std::span<const u8>{});
    } catch (const std::exception& e) {
        recompiler::RecompileResult fail;
        fail.ok = false;
        fail.error = std::string("C++ exception in recompile_nso [") + stage + "] (" +
                     typeid(e).name() + "): " + (e.what() ? e.what() : "(null)");
        return PackResult(std::move(fail), {});
    } catch (...) {
        recompiler::RecompileResult fail;
        fail.ok = false;
        fail.error = std::string("Unknown C++ exception in recompile_nso [") + stage + "]";
        return PackResult(std::move(fail), {});
    }
}

val JsRecompileElf(val elf_u8, val js_opts) {
    try {
        const auto opts = ParseJsOptions(js_opts);
        loader::LoadedModule mod;
        {
            std::vector<u8> bytes = BytesFromJs(elf_u8);
            std::string err;
            if (!loader::ParseElf64(bytes, mod, &err)) {
                recompiler::RecompileResult fail;
                fail.ok = false;
                fail.error = std::move(err);
                return PackResult(std::move(fail), {});
            }
        }
        auto res = recompiler::RecompileLoadedModule(mod, opts);
        return PackResult(std::move(res), mod.image);
    } catch (const std::exception& e) {
        recompiler::RecompileResult fail;
        fail.ok = false;
        fail.error = std::string("C++ exception in recompile_elf: ") + e.what();
        return PackResult(std::move(fail), {});
    } catch (...) {
        recompiler::RecompileResult fail;
        fail.ok = false;
        fail.error = "Unknown C++ exception in recompile_elf";
        return PackResult(std::move(fail), {});
    }
}

val JsRecompileRaw(val code_u8, val js_opts) {
    try {
        const std::vector<u8> bytes = BytesFromJs(code_u8);
        const auto opts = ParseJsOptions(js_opts);
        const loader::LoadedModule mod = loader::LoadRawCode(bytes, "raw");
        auto res = recompiler::RecompileLoadedModule(mod, opts);
        return PackResult(std::move(res), mod.image);
    } catch (const std::exception& e) {
        recompiler::RecompileResult fail;
        fail.ok = false;
        fail.error = std::string("C++ exception in recompile_raw: ") + e.what();
        return PackResult(std::move(fail), {});
    } catch (...) {
        recompiler::RecompileResult fail;
        fail.ok = false;
        fail.error = "Unknown C++ exception in recompile_raw";
        return PackResult(std::move(fail), {});
    }
}

}  // namespace

EMSCRIPTEN_BINDINGS(wasmnx_recompiler_bindings) {
    emscripten::function("recompile_nso", &JsRecompileNso);
    emscripten::function("recompile_elf", &JsRecompileElf);
    emscripten::function("recompile_raw", &JsRecompileRaw);
}
