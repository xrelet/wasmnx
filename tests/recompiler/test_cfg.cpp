#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "loader/nso.hpp"
#include "recompiler/cfg.hpp"

using namespace wasmnx;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "CHECK failed: %s (line %d)\n", #cond, __LINE__); \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {

constexpr u32 kNop = 0xD503201F;
constexpr u32 kRet = 0xD65F03C0;

constexpr u32 Bl(i32 words) {
    return 0x94000000u | (static_cast<u32>(words) & 0x03FFFFFFu);
}

loader::LoadedModule MakeModule(const std::vector<u32>& code) {
    loader::LoadedModule mod;
    mod.image.resize(code.size() * 4);
    std::memcpy(mod.image.data(), code.data(), mod.image.size());
    mod.virtual_size = mod.image.size();
    mod.text_size = mod.image.size();
    return mod;
}

// A function ending in a call that never returns must not absorb the functions behind it.
void TestNoreturnCallAtEndOfFunction() {
    const auto mod = MakeModule({
        Bl(6), kNop,        // 0x00: calls 0x18, then padding
        Bl(4), 0,           // 0x08: the same with zero padding
        Bl(2), kRet,        // 0x10: a call that does return
        kRet, kNop,         // 0x18
        Bl(-4), Bl(-7),     // 0x20: refers to 0x10 and 0x08 so that they are known functions
        Bl(-10), kRet,
    });
    recompiler::CfgOptions options;
    options.base_vaddr = 0x8000000;
    options.extra_entry_offsets = {0, 0x20};
    const auto lifted = recompiler::RecoverAndLiftCfg(mod, recompiler::InterposeTable{}, options);
    auto blocks = [&](u64 offset) {
        return lifted.functions[lifted.vaddr_to_func.at(options.base_vaddr + offset)].blocks.size();
    };
    CHECK(blocks(0x00) == 1);
    CHECK(blocks(0x08) == 1);
    CHECK(blocks(0x10) == 2);
    CHECK(blocks(0x18) == 1);
}

}  // namespace

int main() {
    TestNoreturnCallAtEndOfFunction();
    std::puts("ALL CFG TESTS PASSED!");
    return 0;
}
