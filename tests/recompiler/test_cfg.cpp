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

// The unwinder resumes a function at its landing pads, so each needs an entry of its own.
void TestLandingPadsAreEntries() {
    auto mod = MakeModule({
        Bl(4), kRet,  // 0x00: may throw
        kNop, kRet,   // 0x08: landing pad
        kRet, kNop,   // 0x10
    });
    const u64 lsda = mod.image.size();
    // No pad base, no type table, ULEB128 call sites: [0, 4) -> 0x08, [4, 8) -> none
    for (const u8 b : {0xFF, 0xFF, 0x01, 8, 0, 4, 8, 0, 4, 4, 0, 0}) mod.image.push_back(b);
    mod.eh_fdes.push_back({0, 0x10, lsda});

    recompiler::CfgOptions options;
    options.base_vaddr = 0x8000000;
    const auto lifted = recompiler::RecoverAndLiftCfg(mod, recompiler::InterposeTable{}, options);
    CHECK(lifted.functions.size() == 3);
    for (const u64 offset : {0x00, 0x08}) {
        const auto& fn = lifted.functions[lifted.vaddr_to_func.at(options.base_vaddr + offset)];
        CHECK(fn.catch_begin == options.base_vaddr && fn.catch_end == options.base_vaddr + 0x10);
    }
    CHECK(lifted.functions[lifted.vaddr_to_func.at(options.base_vaddr + 0x10)].catch_begin == 0);
}

// longjmp returns to the address behind a setjmp call, so that needs an entry of its own too.
void TestSetjmpReturnsAreEntries() {
    auto mod = MakeModule({
        kNop, Bl(5), kNop, kRet,  // 0x00: calls the stub at 0x18
        Bl(5), kRet,              // 0x10: calls the function at 0x24
        0x90000010,               // 0x18: adrp x16, 0x0
        0xF9402211,               // 0x1C: ldr x17, [x16, #0x40]
        0xD61F0220,               // 0x20: br x17
        kRet,                     // 0x24
    });
    mod.symbols.push_back({"setjmp", 0, 0, 2, 1, 0, 0});
    mod.symbols.push_back({"_setjmp", 0x24, 4, 2, 1, 1, 1});
    mod.relocations.push_back({0x40, 1026, 0, 0, true});

    recompiler::CfgOptions options;
    options.base_vaddr = 0x8000000;
    options.extra_entry_offsets = {0};
    mod.eh_fdes.push_back({0, 0x10, 0});
    mod.eh_fdes.push_back({0x10, 0x8, 0});
    const auto lifted = recompiler::RecoverAndLiftCfg(mod, recompiler::InterposeTable{}, options);
    const auto catches = [&](u64 offset, u64 begin, u64 end) {
        const auto& fn = lifted.functions[lifted.vaddr_to_func.at(options.base_vaddr + offset)];
        return fn.catch_begin == options.base_vaddr + begin && fn.catch_end == options.base_vaddr + end;
    };
    CHECK(catches(0x00, 0x00, 0x10));
    CHECK(catches(0x08, 0x00, 0x10));
    CHECK(catches(0x10, 0x10, 0x18));
    CHECK(catches(0x14, 0x10, 0x18));
    CHECK(lifted.functions.size() == 6);
}

// Cases that cannot happen point just past the function. Those behind them in the table still count.
void TestJumpTableWithUnreachableCases() {
    auto mod = MakeModule({
        0x10000129,  // 0x00: adr x9, 0x24 (table)
        0x1000008A,  // 0x04: adr x10, 0x14
        0x7868792B,  // 0x08: ldrh w11, [x9, x8, lsl #1]
        0x8B0B094A,  // 0x0C: add x10, x10, x11, lsl #2
        0xD61F0140,  // 0x10: br x10
        kRet, kRet,  // 0x14, 0x18: cases
        kRet, kNop,  // 0x1C: next function
    });
    for (const u8 b : {0, 0, 2, 0, 1, 0, 0xFF, 0xFF}) mod.image.push_back(b);

    recompiler::CfgOptions options;
    options.base_vaddr = 0x8000000;
    options.extra_entry_offsets = {0, 0x1C};
    const auto lifted = recompiler::RecoverAndLiftCfg(mod, recompiler::InterposeTable{}, options);
    const auto& fn = lifted.functions[lifted.vaddr_to_func.at(options.base_vaddr)];
    CHECK(fn.pc_to_block.contains(options.base_vaddr + 0x14));
    CHECK(fn.pc_to_block.contains(options.base_vaddr + 0x18));
    CHECK(!fn.pc_to_block.contains(options.base_vaddr + 0x1C));
}

}  // namespace

int main() {
    TestNoreturnCallAtEndOfFunction();
    TestLandingPadsAreEntries();
    TestSetjmpReturnsAreEntries();
    TestJumpTableWithUnreachableCases();
    std::puts("ALL CFG TESTS PASSED!");
    return 0;
}
