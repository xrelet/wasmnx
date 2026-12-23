#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "common/abi.hpp"
#include "common/nso_format.hpp"
#include "loader/nso.hpp"
#include "recompiler/recompiler.hpp"

namespace {

bool ReadFile(const std::string& path, std::vector<wasmnx::u8>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    if (sz > 0) {
        f.read(reinterpret_cast<char*>(out.data()), sz);
    }
    return f.good() || f.eof();
}

bool WriteFile(const std::string& path, std::span<const wasmnx::u8> data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (!data.empty()) {
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    return f.good();
}

bool WriteTextFile(const std::string& path, std::string_view text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    return f.good();
}

void PrintUsage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " <input.nso|elf|bin> -o <output.wasm> [options]\n"
              << "Options:\n"
              << "  --nso | --elf | --raw     Force input format (default: auto-detect)\n"
              << "  --mode pagetable|direct   Memory addressing mode (default: pagetable)\n"
              << "  --base <hex>              Guest base virtual address (default: 0x8000000)\n"
              << "  --entry <hex>             Additional module-relative entry offset (repeatable)\n"
              << "  --shard <i>/<n>           Emit only part i of n, like the web build does for large modules\n"
              << "  --dispatch-base <int>     Emit active elem segment at table slot (-1 = off)\n"
              << "  --interpose-libc          Enable memcpy/memset/memmove/strlen interposition\n"
              << "  --no-interpose-nvn        Disable nvnBootstrapLoader interposition\n"
              << "  --hook <sym>=<id>         Custom symbol interposition hook\n"
              << "  --hook-addr <hex>=<id>    Interpose function at module-relative offset (e.g. static NVN)\n"
              << "  --meta-out <path.json>    Write metadata JSON to file\n"
              << "  --image-out <path.bin>    Write assembled flat virtual image to file\n"
              << "  --pack-nso <path.nso>     Pack loaded module to LZ4-compressed NSO0 and exit\n"
              << "  --no-opt                  Disable Dynarmic IR optimization passes\n"
              << "  --stats                   Print recompilation statistics\n";
}

}  // namespace

int main(int argc, char** argv) {
    using namespace wasmnx;

    std::string input_path;
    std::string output_path;
    std::string meta_path;
    std::string image_path;
    std::string pack_nso_path;
    enum class InputKind { Auto, Nso, Elf, Raw } input_kind = InputKind::Auto;

    recompiler::RecompileOptions opts;
    bool print_stats = false;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        } else if (arg == "-o" || arg == "--output") {
            output_path = need_val("-o");
        } else if (arg == "--meta-out") {
            meta_path = need_val("--meta-out");
        } else if (arg == "--image-out") {
            image_path = need_val("--image-out");
        } else if (arg == "--pack-nso") {
            pack_nso_path = need_val("--pack-nso");
        } else if (arg == "--nso") {
            input_kind = InputKind::Nso;
        } else if (arg == "--elf") {
            input_kind = InputKind::Elf;
        } else if (arg == "--raw") {
            input_kind = InputKind::Raw;
        } else if (arg == "--mode") {
            std::string_view m = need_val("--mode");
            if (m == "direct") {
                opts.memory_mode = abi::MemoryMode::Direct;
            } else if (m == "pagetable") {
                opts.memory_mode = abi::MemoryMode::PageTable;
            } else {
                std::cerr << "Unknown --mode: " << m << "\n";
                return 1;
            }
        } else if (arg == "--base") {
            opts.base_vaddr = std::strtoull(need_val("--base"), nullptr, 0);
        } else if (arg == "--entry") {
            opts.extra_entry_offsets.push_back(std::strtoull(need_val("--entry"), nullptr, 0));
        } else if (arg == "--shard") {
            const std::string spec = need_val("--shard");
            unsigned index = 0, count = 0;
            if (std::sscanf(spec.c_str(), "%u/%u", &index, &count) != 2 || index == 0 || index > count) {
                std::cerr << "Invalid --shard syntax, expected index/count starting at 1/count\n";
                return 1;
            }
            opts.shard_index = index - 1;
            opts.shard_count = count;
        } else if (arg == "--dispatch-base") {
            opts.dispatch_base_slot = static_cast<i32>(std::strtol(need_val("--dispatch-base"), nullptr, 0));
        } else if (arg == "--interpose-libc") {
            opts.interpose.interpose_libc = true;
        } else if (arg == "--no-interpose-nvn") {
            opts.interpose.interpose_nvn = false;
        } else if (arg == "--hook") {
            std::string spec = need_val("--hook");
            auto eq = spec.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                std::cerr << "Invalid --hook syntax, expected sym=id\n";
                return 1;
            }
            opts.interpose.custom_hooks[spec.substr(0, eq)] =
                static_cast<u32>(std::strtoul(spec.c_str() + eq + 1, nullptr, 0));
        } else if (arg == "--hook-addr") {
            std::string spec = need_val("--hook-addr");
            auto eq = spec.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                std::cerr << "Invalid --hook-addr syntax, expected hex_offset=id\n";
                return 1;
            }
            const u64 off = std::strtoull(spec.substr(0, eq).c_str(), nullptr, 0);
            const u32 hid = static_cast<u32>(std::strtoul(spec.c_str() + eq + 1, nullptr, 0));
            opts.interpose.offset_hooks[off] = hid;
        } else if (arg == "--no-opt") {
            opts.run_optimizations = false;
        } else if (arg == "--no-cross-module-tail-calls") {
            opts.tail_call_other_modules = false;
        } else if (arg == "--stats") {
            print_stats = true;
        } else if (!arg.empty() && arg[0] != '-') {
            input_path = std::string(arg);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty() || (output_path.empty() && pack_nso_path.empty())) {
        PrintUsage(argv[0]);
        return 1;
    }

    std::vector<u8> input_bytes;
    if (!ReadFile(input_path, input_bytes)) {
        std::cerr << "Failed to read input file: " << input_path << "\n";
        return 1;
    }

    if (input_kind == InputKind::Auto) {
        if (input_bytes.size() >= 4) {
            u32 magic = 0;
            std::memcpy(&magic, input_bytes.data(), 4);
            if (magic == kNsoMagic) {
                input_kind = InputKind::Nso;
            } else if (input_bytes[0] == 0x7F && input_bytes[1] == 'E' &&
                       input_bytes[2] == 'L' && input_bytes[3] == 'F') {
                input_kind = InputKind::Elf;
            } else {
                input_kind = InputKind::Raw;
            }
        } else {
            input_kind = InputKind::Raw;
        }
    }

    loader::LoadedModule mod;
    std::string err;
    if (input_kind == InputKind::Nso) {
        if (!loader::ParseNso(input_bytes, mod, &err)) {
            std::cerr << "NSO parse error: " << err << "\n";
            return 1;
        }
    } else if (input_kind == InputKind::Elf) {
        if (!loader::ParseElf64(input_bytes, mod, &err)) {
            std::cerr << "ELF64 parse error: " << err << "\n";
            return 1;
        }
    } else {
        mod = loader::LoadRawCode(input_bytes, input_path);
    }

    if (!pack_nso_path.empty()) {
        std::vector<u8> nso_out = loader::BuildNso(mod, true);
        if (!WriteFile(pack_nso_path, nso_out)) {
            std::cerr << "Failed to write packed NSO: " << pack_nso_path << "\n";
            return 1;
        }
        if (output_path.empty()) {
            return 0;
        }
    }

    if (!image_path.empty()) {
        if (!WriteFile(image_path, mod.image)) {
            std::cerr << "Failed to write image file: " << image_path << "\n";
            return 1;
        }
    }

    recompiler::RecompileResult res = recompiler::RecompileLoadedModule(mod, opts);
    if (!res.ok) {
        std::cerr << "Recompilation failed: " << res.error << "\n";
        return 1;
    }

    if (!WriteFile(output_path, res.wasm_binary)) {
        std::cerr << "Failed to write WASM output: " << output_path << "\n";
        return 1;
    }

    if (!meta_path.empty()) {
        if (!WriteTextFile(meta_path, res.metadata_json)) {
            std::cerr << "Failed to write metadata JSON: " << meta_path << "\n";
            return 1;
        }
    }

    if (print_stats) {
        std::cout << "Recompiled " << input_path << " -> " << output_path
                  << " (" << res.wasm_binary.size() << " bytes)\n"
                  << "  Functions:  " << res.stats.total_functions
                  << " (interposed: " << res.stats.interposed_functions << ")\n"
                  << "  Blocks:     " << res.stats.total_blocks << "\n"
                  << "  IR Insts:   " << res.stats.total_ir_insts << "\n"
                  << "  FpHelper:   " << res.stats.fp_helper_calls << "\n"
                  << "  VecHelper:  " << res.stats.vec_helper_calls << "\n";
        if (res.nvn_bootstrap_loader_offset.has_value()) {
            std::printf("  nvnBootstrapLoader @ 0x%llx\n",
                        static_cast<unsigned long long>(opts.base_vaddr + *res.nvn_bootstrap_loader_offset));
        }
        if (res.nvn_private0_offset.has_value()) {
            std::printf("  nvnPrivate0        @ 0x%llx\n",
                        static_cast<unsigned long long>(opts.base_vaddr + *res.nvn_private0_offset));
        }
        if (!res.stats.unimplemented_opcodes.empty()) {
            std::cout << "  VecHelper fallback opcodes:\n";
            for (const auto& [name, cnt] : res.stats.unimplemented_opcodes) {
                std::cout << "    " << name << ": " << cnt << "\n";
            }
        }
    }

    return 0;
}
