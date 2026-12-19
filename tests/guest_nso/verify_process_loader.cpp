#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/abi.hpp"
#include "common/nso_format.hpp"
#include "runtime/fs/crypto.hpp"
#include "runtime/fs/nsp.hpp"
#include "runtime/fs/pfs0.hpp"
#include "runtime/fs/storage.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/memory.hpp"
#include "runtime/process_loader.hpp"

using namespace wasmnx;
using namespace wasmnx::runtime;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

namespace {

bool ReadFileBytes(const std::filesystem::path& p, std::vector<u8>& out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<std::size_t>(sz));
    f.seekg(0, std::ios::beg);
    return f.read(reinterpret_cast<char*>(out.data()), sz).good();
}

// Build an in-memory PFS0 container containing a single NSO file to verify fs::Pfs0 compatibility
std::vector<u8> BuildPfs0WithSingleFile(const std::string& filename, const std::vector<u8>& file_data) {
    std::string strtab = filename;
    strtab.push_back('\0');
    while ((strtab.size() & 3u) != 0u) strtab.push_back('\0');

    std::vector<u8> out;
    out.reserve(16 + 24 + strtab.size() + file_data.size());

    auto push_u32 = [&](u32 v) {
        u8 b[4];
        std::memcpy(b, &v, 4);
        out.insert(out.end(), b, b + 4);
    };
    auto push_u64 = [&](u64 v) {
        u8 b[8];
        std::memcpy(b, &v, 8);
        out.insert(out.end(), b, b + 8);
    };

    // Pfs0HeaderRaw (16 bytes)
    push_u32(kPfs0Magic);
    push_u32(1);
    push_u32(static_cast<u32>(strtab.size()));
    push_u32(0);

    // Pfs0FileEntryRaw (24 bytes)
    push_u64(0);
    push_u64(file_data.size());
    push_u32(0);
    push_u32(0);

    out.insert(out.end(), strtab.begin(), strtab.end());
    out.insert(out.end(), file_data.begin(), file_data.end());
    return out;
}

bool ContainsBytes(const std::vector<u8>& haystack, const void* needle, std::size_t n) {
    if (n == 0 || haystack.size() < n) return false;
    const u8* nb = static_cast<const u8*>(needle);
    for (std::size_t i = 0; i + n <= haystack.size(); ++i) {
        if (std::memcmp(haystack.data() + i, nb, n) == 0) return true;
    }
    return false;
}

int VerifyOneNso(const std::filesystem::path& path, bool expect_nvn_bootstrap, bool expect_rela) {
    std::vector<u8> raw;
    CHECK(ReadFileBytes(path, raw));

    // 1. Verify PFS0 container open + extraction via WasmNX fs::Pfs0
    std::vector<u8> pfs0_bytes = BuildPfs0WithSingleFile("main", raw);
    auto pfs0_storage = std::make_shared<fs::MemoryStorage>(std::move(pfs0_bytes));
    fs::Pfs0 pfs0;
    CHECK(pfs0.Open(pfs0_storage));
    auto main_st = pfs0.OpenFile("main");
    CHECK(main_st != nullptr);
    auto extracted = main_st->ReadAll();
    CHECK(extracted == raw);

    // 2. Parse & decompress NSO0 using WasmNX fs::ParseNso (tests C++ DecompressLz4Block!)
    fs::LoadedNso nso;
    CHECK(fs::ParseNso(path.stem().string(), raw, nso));
    CHECK(nso.header.magic == kNsoMagic);
    CHECK(!nso.text.empty());
    CHECK(!nso.ro.empty());
    CHECK(!nso.data.empty());

    // 3. Cross-check SHA-256 hashes of decompressed segments via WasmNX fs::Sha256
    if ((nso.header.flags & (1u << 3)) != 0) {
        auto h = fs::Sha256::Hash(nso.text.data(), nso.text.size());
        CHECK(std::memcmp(h.data(), nso.header.text_hash.data(), 32) == 0);
    }
    if ((nso.header.flags & (1u << 4)) != 0) {
        auto h = fs::Sha256::Hash(nso.ro.data(), nso.ro.size());
        CHECK(std::memcmp(h.data(), nso.header.ro_hash.data(), 32) == 0);
    }
    if ((nso.header.flags & (1u << 5)) != 0) {
        auto h = fs::Sha256::Hash(nso.data.data(), nso.data.size());
        CHECK(std::memcmp(h.data(), nso.header.data_hash.data(), 32) == 0);
    }

    // 4. Verify .dynsym symbols parsed by ParseNso
    const auto* start_sym = nso.FindSymbol("_start");
    const auto* main_sym = nso.FindSymbol("main");
    CHECK(start_sym != nullptr && start_sym->is_defined());
    CHECK(main_sym != nullptr && main_sym->is_defined());

    const auto* nvn_sym = nso.FindSymbol("nvnBootstrapLoader");
    if (expect_nvn_bootstrap) {
        CHECK(nvn_sym != nullptr);
        CHECK(nvn_sym->is_defined());
        CHECK(nvn_sym->value > 0 && nvn_sym->value < nso.text.size());

        // Also verify embedded Maxwell VS & FS SPH headers + EXIT opcode exist in .ro
        const u32 vs_sph0 = (1u) | (3u << 5) | (1u << 10) | (1u << 17);
        const u32 fs_sph0 = (2u) | (3u << 5) | (5u << 10) | (1u << 14) | (1u << 17);
        const u64 maxwell_exit = 0xE30000000007000FULL;
        CHECK(ContainsBytes(nso.ro, &vs_sph0, sizeof(vs_sph0)));
        CHECK(ContainsBytes(nso.ro, &fs_sph0, sizeof(fs_sph0)));
        CHECK(ContainsBytes(nso.ro, &maxwell_exit, sizeof(maxwell_exit)));
    }

    // 5. Load NSO into GuestMemory + HorizonKernel using WasmNX ProcessLoader::LoadNsos!
    GuestMemory mem(64ULL * 1024 * 1024);
    HorizonKernel kernel(mem, 0x0100D00000001000ULL);
    LoadedProcessInfo pinfo{};

    std::vector<fs::LoadedNso> list;
    list.push_back(nso);
    Result lr = ProcessLoader::LoadNsos(kernel, list, pinfo);
    CHECK(lr.IsSuccess());
    CHECK(pinfo.modules.size() == 1);
    CHECK(pinfo.entry_pc == abi::kCodeRegionBase);
    CHECK(pinfo.main_thread != nullptr);
    CHECK(pinfo.main_thread_handle != kInvalidHandle);

    const auto& mod = pinfo.modules[0];
    CHECK(mod.base_va == abi::kCodeRegionBase);
    CHECK(mod.text_va == mod.base_va);

    // 6. Verify page permissions in Memory 1 ("pt") for text (RX), ro (R), data+bss (RW)
    u64 pte_text = mem.ReadPte(mod.text_va);
    CHECK((pte_text & (abi::kPteValid | abi::kPteRead | abi::kPteExec | abi::kPteWrite)) ==
          (abi::kPteValid | abi::kPteRead | abi::kPteExec));

    u64 pte_ro = mem.ReadPte(mod.ro_va);
    CHECK((pte_ro & (abi::kPteValid | abi::kPteRead | abi::kPteExec | abi::kPteWrite)) ==
          (abi::kPteValid | abi::kPteRead));

    u64 pte_data = mem.ReadPte(mod.data_va);
    CHECK((pte_data & (abi::kPteValid | abi::kPteRead | abi::kPteWrite | abi::kPteExec)) ==
          (abi::kPteValid | abi::kPteRead | abi::kPteWrite));

    // 7. Read back entry instruction, MOD0 header, and .dynamic directly from mapped GuestMemory!
    u32 entry_insn = 0, mod0_off = 0;
    CHECK(mem.Read<u32>(mod.text_va + 0, entry_insn));
    CHECK(mem.Read<u32>(mod.text_va + 4, mod0_off));
    CHECK((entry_insn & 0xFC000000u) == 0x14000000u);  // AArch64 B <imm26>

    VAddr mod0_va = mod.text_va + mod0_off;
    Mod0Header mod0{};
    CHECK(mem.Read<Mod0Header>(mod0_va, mod0));
    CHECK(mod0.magic == kMod0Magic);

    VAddr dyn_va = static_cast<VAddr>(static_cast<i64>(mod0_va) + mod0.dynamic_offset);
    VAddr bss_s_va = static_cast<VAddr>(static_cast<i64>(mod0_va) + mod0.bss_start_offset);
    VAddr bss_e_va = static_cast<VAddr>(static_cast<i64>(mod0_va) + mod0.bss_end_offset);
    CHECK(bss_s_va == mod.bss_va);
    CHECK(bss_e_va >= bss_s_va && (bss_e_va - bss_s_va) <= mod.bss_size);

    bool saw_strtab = false, saw_symtab = false, saw_rela = false;
    u64 rela_sz = 0;
    for (u64 idx = 0; idx < 64; ++idx) {
        Elf64Dyn d{};
        CHECK(mem.Read<Elf64Dyn>(dyn_va + idx * sizeof(Elf64Dyn), d));
        if (d.d_tag == kDtNull) break;
        if (d.d_tag == kDtStrTab) saw_strtab = true;
        if (d.d_tag == kDtSymTab) saw_symtab = true;
        if (d.d_tag == kDtRela) saw_rela = true;
        if (d.d_tag == kDtRelaSz) rela_sz = d.d_val;
    }
    CHECK(saw_strtab && saw_symtab);
    if (expect_rela) {
        CHECK(saw_rela && rela_sz > 0);
    }

    // 8. Verify CpuContext initialization for main thread
    abi::CpuContext* ctx = mem.GetCpuContext(0);
    CHECK(ctx != nullptr);
    CHECK(ctx->pc == pinfo.entry_pc);
    CHECK(ctx->sp == pinfo.stack_base + pinfo.stack_size);
    CHECK(ctx->tpidrro_el0 == abi::kTlsRegionBase);
    CHECK(mem.ReadOr<Handle>(ctx->tpidrro_el0 + 0x110) == pinfo.main_thread_handle);

    std::printf("[PROCESS_LOADER OK] %-20s base=0x%llx text=0x%zx ro=0x%zx data=0x%zx bss=0x%x syms=%zu%s\n",
                path.filename().string().c_str(),
                static_cast<unsigned long long>(mod.base_va),
                nso.text.size(), nso.ro.size(), nso.data.size(), nso.bss_size,
                nso.symbols.size(),
                nvn_sym ? " [nvnBootstrapLoader FOUND]" : "");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <nso_dir>\n", argv[0]);
        return 2;
    }
    const std::filesystem::path dir(argv[1]);

    struct Spec {
        const char* file;
        bool expect_nvn;
        bool expect_rela;
    };
    const Spec specs[] = {
        {"01_alu_neon.nso",      false, true},
        {"02_memory_alias.nso",  false, false},
        {"03_ipc_services.nso",  false, false},
        {"04_threads_mutex.nso", false, false},
        {"05_nvn_triangle.nso",  true,  false},
    };

    for (const auto& s : specs) {
        if (VerifyOneNso(dir / s.file, s.expect_nvn, s.expect_rela) != 0) {
            std::fprintf(stderr, "FAILED verifying %s\n", s.file);
            return 1;
        }
    }

    // Also verify uncompressed variant if generated
    const auto uncomp = dir / "05_nvn_triangle_uncompressed.nso";
    if (std::filesystem::exists(uncomp)) {
        if (VerifyOneNso(uncomp, true, false) != 0) {
            std::fprintf(stderr, "FAILED verifying %s\n", uncomp.c_str());
            return 1;
        }
    }

    std::printf("ALL 5 GUEST NSOs PARSED AND LOADED CLEANLY BY WASMNX PROCESSLOADER!\n");
    return 0;
}
