#include "emulator/emulator.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_set>

#include "common/nso_format.hpp"
#include "firmware/zip_reader.hpp"
#include "interpose/libc_hooks.hpp"
#include "recompiler/wasm_writer.hpp"

namespace wasmnx::emulator {

namespace {

// Small SystemData archives that most programs open. The host keeps them between launches.
constexpr std::array<u64, 5> kExportedSystemData = {
    0x0100000000000802ULL,  // MiiModel
    0x0100000000000807ULL,  // NgWord
    0x0100000000000809ULL,  // SystemVersion
    0x010000000000080EULL,  // TimeZoneBinary
    0x0100000000000823ULL,  // NgWord2
};
constexpr u64 kMaxExportedSystemDataBytes = 16ULL * 1024 * 1024;

bool LooksLikeCorruptTitleText(std::string_view text) {
    if (text.empty()) return true;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const u8 c = static_cast<u8>(text[i]);
        if (c < 0x20 || c == 0x7F) return true;
        // UTF-8 U+FFFD replacement character (EF BF BD) from earlier raw-deflate decoding
        if (c == 0xEF && i + 2 < text.size() &&
            static_cast<u8>(text[i + 1]) == 0xBF &&
            static_cast<u8>(text[i + 2]) == 0xBD) {
            return true;
        }
    }
    return false;
}

void ExtractNacpLanguageFields(std::span<const u8> nacp_raw,
                               std::string& out_name,
                               std::string& out_author,
                               std::string& out_display_version,
                               bool overwrite_existing) {
    if (nacp_raw.size() < 0x4000) return;
    auto read_cstr = [](const u8* p, std::size_t max_len) {
        std::size_t n = 0;
        while (n < max_len && p[n] != '\0') ++n;
        return std::string(reinterpret_cast<const char*>(p), n);
    };

    const bool compressed = nacp_raw[0x3215] == 1u;
    const bool need_name = overwrite_existing || out_name.empty() ||
                           (compressed && LooksLikeCorruptTitleText(out_name));
    const bool need_author = overwrite_existing || out_author.empty() ||
                             (compressed && LooksLikeCorruptTitleText(out_author));

    if (need_name || need_author) {
        std::vector<u8> inflated;
        std::span<const u8> table_bytes;
        std::size_t max_entries = 16;

        if (compressed) {
            u16 comp_sz = 0;
            std::memcpy(&comp_sz, nacp_raw.data(), sizeof(comp_sz));
            if (comp_sz > 0 && static_cast<std::size_t>(comp_sz) + 2u <= 0x3000u) {
                if (firmware::InflateRaw(nacp_raw.subspan(2, comp_sz), inflated, 32u * 0x300u) &&
                    inflated.size() >= 0x300u) {
                    table_bytes = inflated;
                    max_entries = std::min<std::size_t>(inflated.size() / 0x300u, 32u);
                }
            }
        } else {
            table_bytes = nacp_raw.first(0x3000u);
            max_entries = 16u;
        }

        for (std::size_t i = 0; i < max_entries; ++i) {
            const u8* entry_ptr = table_bytes.data() + i * 0x300u;
            std::string cand = read_cstr(entry_ptr, 0x200u);
            if (!cand.empty()) {
                if (need_name) out_name = std::move(cand);
                if (need_author) {
                    std::string auth = read_cstr(entry_ptr + 0x200u, 0x100u);
                    if (!auth.empty()) out_author = std::move(auth);
                }
                break;
            }
        }
    }

    if (overwrite_existing || out_display_version.empty()) {
        std::string ver = read_cstr(nacp_raw.data() + 0x3060u, 0x10u);
        if (!ver.empty()) out_display_version = std::move(ver);
    }
}

bool GpuMemRead(void* user, VAddr va, void* dst, size_t size) {
    return static_cast<runtime::GuestMemory*>(user)->ReadBytes(va, dst, size);
}

bool GpuMemWrite(void* user, VAddr va, const void* src, size_t size) {
    return static_cast<runtime::GuestMemory*>(user)->WriteBytes(va, src, size);
}

bool GpuMemHash(void* user, VAddr va, u64 size, u64& out) {
    return static_cast<runtime::GuestMemory*>(user)->HashBytes(va, size, out);
}

PAddr GpuMemTranslate(void* user, VAddr va) {
    auto* mem = static_cast<runtime::GuestMemory*>(user);
    PAddr pa = 0;
    if (!mem->Translate(va, pa, abi::kPteValid)) {
        return 0;
    }
    return mem->PteRamBaseBias() + pa;
}

struct ParsedNpdmHeader {
    u32 stack_size = 0;
    u32 system_resource_size = 0;
    bool is_64bit = true;
    bool valid = false;
    std::vector<u8> raw_bytes;
};

ParsedNpdmHeader ParseMainNpdmHeader(const runtime::fs::NspPackage& nsp) {
    ParsedNpdmHeader info{};
    runtime::fs::Pfs0 exefs;
    if (!nsp.OpenExeFs(exefs)) return info;
    auto f = exefs.OpenFile("main.npdm");
    if (!f || f->GetSize() < 0x20 || f->GetSize() > 65536u) return info;
    info.raw_bytes.resize(static_cast<std::size_t>(f->GetSize()));
    if (f->Read(0, info.raw_bytes.data(), info.raw_bytes.size()) != info.raw_bytes.size()) {
        info.raw_bytes.clear();
        return info;
    }
    if (std::memcmp(info.raw_bytes.data(), "META", 4) != 0) return info;
    info.valid = true;
    info.is_64bit = (info.raw_bytes[0x0C] & 1u) != 0;
    std::memcpy(&info.system_resource_size, info.raw_bytes.data() + 0x14, 4);
    std::memcpy(&info.stack_size, info.raw_bytes.data() + 0x1C, 4);
    return info;
}

constexpr const char* kUnsupported32BitError =
    "This title uses 32-bit ARM (AArch32), which WasmNX does not support (only 64-bit AArch64 titles are supported).";

void PatchFirmwareAppletMainNso(u64 program_id, runtime::fs::LoadedNso& nso,
                                std::vector<u8>& raw, u64& out_qlaunch_heap_sz) {
    if (nso.name != "main") return;
    bool patched = false;
    u8 tag29 = 0;
    u8 tag30 = 0;
    u8 tag31 = 0;

    // 1. qlaunch RootHeap relocation + +16 MiB headroom:
    // On retail Switch hardware, qlaunch enables System Buffer Sharing and maps its 7.50 MiB
    // display swapchain via private NVX nvmap extensions outside its fixed ~47.58 MiB static
    // .bss RootHeap. Under standard ManagedDisplayLayer + NVN Window, relocate qlaunch's
    // RootHeap slice to kHeapSpareBase with +16 MiB headroom.
    if (program_id == 0x0100000000001000ULL) {
        for (size_t off = 0; off + 20 <= nso.text.size(); off += 4) {
            u32 w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
            std::memcpy(&w0, nso.text.data() + off + 0, 4);
            std::memcpy(&w1, nso.text.data() + off + 4, 4);
            std::memcpy(&w2, nso.text.data() + off + 8, 4);
            std::memcpy(&w3, nso.text.data() + off + 12, 4);
            std::memcpy(&w4, nso.text.data() + off + 16, 4);
            if ((w0 & 0xFFC003FFu) == 0xF9400109u &&   // ldr  x9, [x8, #imm]
                (w1 & 0xFFE0001Fu) == 0x5280000Au &&   // movz w10, #lo
                (w2 & 0xFFE0001Fu) == 0x72A0000Au &&   // movk w10, #hi, lsl #16
                (w3 & 0xFFC07FFFu) == 0xA9002BA9u &&   // stp  x9, x10, [x29, #simm]
                w4 == 0x8B0A0129u) {                   // add  x9, x9, x10
                const u32 lo = (w1 >> 5) & 0xFFFFu;
                const u32 hi = (w2 >> 5) & 0xFFFFu;
                const u64 orig_sz = (static_cast<u64>(hi) << 16) | lo;
                if (orig_sz >= 0x2000000ULL && orig_sz <= 0x3600000ULL) {
                    constexpr u32 kExtraHi = 0x100u;  // +16 MiB
                    constexpr VAddr kQlaunchRelocHeapBase = abi::kHeapSpareBase;
                    static_assert((kQlaunchRelocHeapBase & 0xFFFFFFFFULL) == 0 &&
                                  (kQlaunchRelocHeapBase >> 32) <= 0xFFFFULL);
                    const u32 new_w0 = 0xD2C00009u |
                        (static_cast<u32>((kQlaunchRelocHeapBase >> 32) & 0xFFFFu) << 5);
                    const u32 new_w2 = 0x72A0000Au | (((hi + kExtraHi) & 0xFFFFu) << 5);
                    std::memcpy(nso.text.data() + off + 0, &new_w0, 4);
                    std::memcpy(nso.text.data() + off + 8, &new_w2, 4);
                    tag30 ^= static_cast<u8>((kQlaunchRelocHeapBase >> 32) & 0xFFu);
                    tag31 ^= static_cast<u8>(kExtraHi & 0xFFu);
                    out_qlaunch_heap_sz = orig_sz + (static_cast<u64>(kExtraHi) << 16);
                    patched = true;
                    break;
                }
            }
        }
    }

    // 2. Universal CaptureManager::AcquireCaptureImage copy-capture fallback:
    // FW 20+/23.6.0 system applets (qlaunch, playerSelect, swkbd, myPage) hardcode
    // use_copy_capture_mask = 0 and expect ISelfController::IsSystemBufferSharingEnabled (cmd=41)
    // to succeed. When running on standard ManagedDisplayLayer + NVN Window (cmd=41 -> NotSupported),
    // both use_copy_capture ([sp,#4]) and use_shared_buffer ([sp,#5]) become 0, causing CaptureImage::Load
    // to return false and the caller to enter an infinite SleepThread(100s) loop.
    // Rewrite `and wD, wA, #1` -> `eor wD, wE, #1` so copy-capture (IDisplayController cmd=5/6/7)
    // activates whenever system buffer sharing is disabled.
    for (size_t off = 0; off + 20 <= nso.text.size(); off += 4) {
        u32 w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
        std::memcpy(&w0, nso.text.data() + off + 0, 4);
        std::memcpy(&w1, nso.text.data() + off + 4, 4);
        std::memcpy(&w2, nso.text.data() + off + 8, 4);
        std::memcpy(&w3, nso.text.data() + off + 12, 4);
        std::memcpy(&w4, nso.text.data() + off + 16, 4);
        if ((w0 & 0xFFE0FC00u) == 0x1AC02400u &&   // lsr  wA, wB, wC
            (w1 & 0xFFC00000u) == 0x39400000u &&   // ldrb wE, [x?, #imm]
            (w2 & 0xFFFFFC00u) == 0x12000000u) {   // and  wD, wA, #1
            const u32 rd0 = w0 & 0x1Fu;
            const u32 rn1 = (w1 >> 5) & 0x1Fu;
            const u32 rd1 = w1 & 0x1Fu;
            const u32 rn2 = (w2 >> 5) & 0x1Fu;
            const u32 rd2 = w2 & 0x1Fu;
            if (rn2 == rd0 &&
                rn1 != rd2 && rd0 != rd1 && rd0 != rd2 &&
                w3 == (0x390013E0u | rd2) &&       // strb wD, [sp, #4]
                w4 == (0x390017E0u | rd1)) {       // strb wE, [sp, #5]
                // Keep wD = 0 so CaptureManager's slot-matching loop (`cmp [slot+0x4c/0x6c/0x8c], wD`)
                // continues to match all 3 slots (each initialized with flag=0), while storing
                // `use_copy_capture = !is_system_buffer_sharing_enabled` (`wA = wE ^ 1`) to [sp, #4].
                const u32 new_w0 = 0x2A1F03E0u | rd2;                  // mov  wD, wzr
                const u32 new_w2 = 0x52000000u | (rd1 << 5) | rd0;     // eor  wA, wE, #1
                const u32 new_w3 = 0x390013E0u | rd0;                  // strb wA, [sp, #4]
                std::memcpy(nso.text.data() + off + 0,  &new_w0, 4);
                std::memcpy(nso.text.data() + off + 8,  &new_w2, 4);
                std::memcpy(nso.text.data() + off + 12, &new_w3, 4);
                tag29 ^= 0xA6u;
                patched = true;
                break;
            }
        }
    }

    // 3. Copy-capture 0x384000-byte (1280x720 RGBA8) buffer allocation 3-tier heap trampoline:
    // Because FW 20+/23.6.0 applets initialize each CaptureManager slot's sub-heap to only 0x5E8
    // bytes (metadata only, expecting shared buffers), the copy-capture path's 0x384000-byte
    // allocation OOMs and leaves the capture buffer NULL and NVN texture handle at 0xFFFFFFFF.
    // Replace only w7 (`bl <alloc>`) with a call to a small AArch64 trampoline placed in unused
    // .text slack before ro.memory_offset (or trailing zero padding). The trampoline tries:
    //   Tier 1: slot->mParent ([slot + 0x40], e.g. ConstHeap with ~6 MiB free)
    //   Tier 2: grandparent's tail child ([grandparent + 0x48] - 0x60, e.g. active scene heap)
    //   Tier 3: NULL (sead::HeapMgr::getCurrentHeap())
    // CaptureImage::Finalize frees with heap=NULL (findContainHeap), so any heap frees cleanly.
    for (size_t off = 0; off + 32 <= nso.text.size(); off += 4) {
        u32 w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
        std::memcpy(&w0, nso.text.data() + off + 0, 4);
        std::memcpy(&w1, nso.text.data() + off + 4, 4);
        std::memcpy(&w2, nso.text.data() + off + 8, 4);
        std::memcpy(&w3, nso.text.data() + off + 12, 4);
        std::memcpy(&w4, nso.text.data() + off + 16, 4);
        std::memcpy(&w5, nso.text.data() + off + 20, 4);
        std::memcpy(&w6, nso.text.data() + off + 24, 4);
        std::memcpy(&w7, nso.text.data() + off + 28, 4);
        if ((w0 & 0xFFC0001Fu) == 0xF9400000u &&   // ldr  x0, [xN, #imm]
            w1 == 0x52880001u &&                   // mov  w1, #0x4000
            w2 == 0x72A00701u &&                   // movk w1, #0x38, lsl #16 (0x384000)
            w3 == 0x52820002u &&                   // mov  w2, #0x1000
            w4 == 0x2A1F03E3u &&                   // mov  w3, wzr
            (w5 & 0xFFFFFFE0u) == 0x52880000u &&   // mov  wR, #0x4000
            (w6 & 0xFFFFFFE0u) == 0x72A00700u &&   // movk wR, #0x38, lsl #16
            (w5 & 0x1Fu) == (w6 & 0x1Fu) &&
            (w7 & 0xFC000000u) == 0x94000000u) {   // bl   <alloc>
            const u32 r = w5 & 0x1Fu;
            if (r >= 19u && r <= 28u) {
                const i32 orig_imm26 = static_cast<i32>(w7 << 6) >> 6;
                const i64 call_off = static_cast<i64>(off + 28);
                const i64 target_off = call_off + static_cast<i64>(orig_imm26) * 4;
                constexpr size_t kTrampInsns = 35;
                constexpr size_t kTrampBytes = kTrampInsns * 4;

                size_t tramp_off = 0;
                bool have_tramp_slot = false;
                const size_t aligned_end = (nso.text.size() + 3u) & ~size_t(3u);
                if (nso.header.ro.memory_offset >= aligned_end + kTrampBytes) {
                    tramp_off = aligned_end;
                    nso.text.resize(tramp_off + kTrampBytes, 0);
                    have_tramp_slot = true;
                } else {
                    size_t zero_tail = 0;
                    for (size_t p = nso.text.size(); p >= 4; p -= 4) {
                        u32 word = 0;
                        std::memcpy(&word, nso.text.data() + p - 4, 4);
                        if (word != 0) break;
                        zero_tail += 4;
                    }
                    if (zero_tail >= kTrampBytes + 16) {
                        tramp_off = nso.text.size() - kTrampBytes;
                        have_tramp_slot = true;
                    }
                }

                auto can_encode_bl = [](i64 from_b, i64 to_b) {
                    const i64 disp = (to_b - from_b) / 4;
                    return ((to_b - from_b) & 3) == 0 && disp >= -(1LL << 25) && disp < (1LL << 25);
                };
                auto encode_bl = [](i64 from_b, i64 to_b) -> u32 {
                    const i64 disp = (to_b - from_b) / 4;
                    return 0x94000000u | (static_cast<u32>(disp) & 0x03FFFFFFu);
                };
                auto encode_cbz = [](u32 rt, i32 insn_delta) -> u32 {
                    return 0xB4000000u | ((static_cast<u32>(insn_delta) & 0x7FFFFu) << 5) | (rt & 31u);
                };
                auto encode_cbnz = [](u32 rt, i32 insn_delta) -> u32 {
                    return 0xB5000000u | ((static_cast<u32>(insn_delta) & 0x7FFFFu) << 5) | (rt & 31u);
                };
                auto encode_beq = [](i32 insn_delta) -> u32 {
                    return 0x54000000u | ((static_cast<u32>(insn_delta) & 0x7FFFFu) << 5);
                };

                if (have_tramp_slot &&
                    target_off >= 0 &&
                    can_encode_bl(call_off, static_cast<i64>(tramp_off)) &&
                    can_encode_bl(static_cast<i64>(tramp_off + 10 * 4), target_off) &&
                    can_encode_bl(static_cast<i64>(tramp_off + 24 * 4), target_off) &&
                    can_encode_bl(static_cast<i64>(tramp_off + 30 * 4), target_off)) {
                    const u32 tramp[kTrampInsns] = {
                        0xA9BD7BFDu,                                                           //  0: stp  x29, x30, [sp, #-48]!
                        0xA90153F3u,                                                           //  1: stp  x19, x20, [sp, #16]
                        0xA9025BF5u,                                                           //  2: stp  x21, x22, [sp, #32]
                        0xAA0003F3u,                                                           //  3: mov  x19, x0
                        0xAA0103F4u,                                                           //  4: mov  x20, x1
                        0xAA0203F5u,                                                           //  5: mov  x21, x2
                        0xAA0303F6u,                                                           //  6: mov  x22, x3
                        encode_cbz(19, 26 - 7),                                                //  7: cbz  x19, .Ltier3 (26)
                        0xF9402260u,                                                           //  8: ldr  x0, [x19, #0x40]
                        encode_cbz(0, 26 - 9),                                                 //  9: cbz  x0, .Ltier3 (26)
                        encode_bl(static_cast<i64>(tramp_off + 10 * 4), target_off),           // 10: bl   <alloc>
                        encode_cbnz(0, 31 - 11),                                               // 11: cbnz x0, .Ldone (31)
                        0xF9402268u,                                                           // 12: ldr  x8, [x19, #0x40]
                        0xF9402108u,                                                           // 13: ldr  x8, [x8, #0x40]
                        encode_cbz(8, 26 - 14),                                                // 14: cbz  x8, .Ltier3 (26)
                        0x91012109u,                                                           // 15: add  x9, x8, #0x48
                        0xF940012Au,                                                           // 16: ldr  x10, [x9]
                        encode_cbz(10, 26 - 17),                                               // 17: cbz  x10, .Ltier3 (26)
                        0xEB09015Fu,                                                           // 18: cmp  x10, x9
                        encode_beq(26 - 19),                                                   // 19: b.eq .Ltier3 (26)
                        0xD1018140u,                                                           // 20: sub  x0, x10, #0x60
                        0xAA1403E1u,                                                           // 21: mov  x1, x20
                        0xAA1503E2u,                                                           // 22: mov  x2, x21
                        0xAA1603E3u,                                                           // 23: mov  x3, x22
                        encode_bl(static_cast<i64>(tramp_off + 24 * 4), target_off),           // 24: bl   <alloc>
                        encode_cbnz(0, 31 - 25),                                               // 25: cbnz x0, .Ldone (31)
                        0xAA1F03E0u,                                                           // 26: mov  x0, xzr (.Ltier3)
                        0xAA1403E1u,                                                           // 27: mov  x1, x20
                        0xAA1503E2u,                                                           // 28: mov  x2, x21
                        0xAA1603E3u,                                                           // 29: mov  x3, x22
                        encode_bl(static_cast<i64>(tramp_off + 30 * 4), target_off),           // 30: bl   <alloc>
                        0xA9425BF5u,                                                           // 31: ldp  x21, x22, [sp, #32] (.Ldone)
                        0xA94153F3u,                                                           // 32: ldp  x19, x20, [sp, #16]
                        0xA8C37BFDu,                                                           // 33: ldp  x29, x30, [sp], #48
                        0xD65F03C0u,                                                           // 34: ret
                    };
                    std::memcpy(nso.text.data() + tramp_off, tramp, sizeof(tramp));
                    const u32 new_w7 = encode_bl(call_off, static_cast<i64>(tramp_off));
                    std::memcpy(nso.text.data() + off + 28, &new_w7, 4);
                    tag29 ^= 0x73u;
                } else {
                    // Fallback when no .text slack exists: redirect to direct parent (ConstHeap).
                    const u32 new_w1 = 0xF9402000u;        // ldr  x0, [x0, #0x40] (parent heap)
                    const u32 new_w2 = 0x52880001u;        // mov  w1, #0x4000
                    const u32 new_w3 = 0x72A00701u;        // movk w1, #0x38, lsl #16
                    const u32 new_w4 = 0x52820002u;        // mov  w2, #0x1000
                    const u32 new_w5 = 0x2A1F03E3u;        // mov  w3, wzr
                    const u32 new_w6 = 0x2A0103E0u | r;    // mov  wR, w1
                    std::memcpy(nso.text.data() + off + 4,  &new_w1, 4);
                    std::memcpy(nso.text.data() + off + 8,  &new_w2, 4);
                    std::memcpy(nso.text.data() + off + 12, &new_w3, 4);
                    std::memcpy(nso.text.data() + off + 16, &new_w4, 4);
                    std::memcpy(nso.text.data() + off + 20, &new_w5, 4);
                    std::memcpy(nso.text.data() + off + 24, &new_w6, 4);
                    tag29 ^= 0x6Du;
                }
                patched = true;
                break;
            }
        }
    }

    if (!patched) return;

    // Rebuild uncompressed NSO0 and mutate build_id so both in-process RecompileModule and
    // external wasmnx_recomp/AOT cache see the exact patched instructions cleanly.
    NsoHeader hdr = nso.header;
    hdr.flags &= ~0x3Fu;  // clear compressed + hash-check flags
    hdr.build_id[29] ^= tag29;
    hdr.build_id[30] ^= tag30;
    hdr.build_id[31] ^= tag31;
    size_t prefix_end = sizeof(NsoHeader);
    if (hdr.module_name_size > 0 &&
        hdr.module_name_offset >= sizeof(NsoHeader) &&
        static_cast<size_t>(hdr.module_name_offset) + hdr.module_name_size <= raw.size()) {
        prefix_end = static_cast<size_t>(hdr.module_name_offset) + hdr.module_name_size;
    }
    const size_t text_off = (prefix_end + 15u) & ~size_t(15u);
    const size_t ro_off = text_off + nso.text.size();
    const size_t data_off = ro_off + nso.ro.size();
    const size_t total_sz = data_off + nso.data.size();

    hdr.text.file_offset = static_cast<u32>(text_off);
    hdr.text.decompressed_size = static_cast<u32>(nso.text.size());
    hdr.text_compressed_size = static_cast<u32>(nso.text.size());
    hdr.ro.file_offset = static_cast<u32>(ro_off);
    hdr.ro.decompressed_size = static_cast<u32>(nso.ro.size());
    hdr.ro_compressed_size = static_cast<u32>(nso.ro.size());
    hdr.data.file_offset = static_cast<u32>(data_off);
    hdr.data.decompressed_size = static_cast<u32>(nso.data.size());
    hdr.data_compressed_size = static_cast<u32>(nso.data.size());

    std::vector<u8> rebuilt(total_sz, 0);
    std::memcpy(rebuilt.data(), &hdr, sizeof(hdr));
    if (prefix_end > sizeof(NsoHeader)) {
        std::memcpy(rebuilt.data() + sizeof(NsoHeader),
                    raw.data() + sizeof(NsoHeader),
                    prefix_end - sizeof(NsoHeader));
    }
    if (!nso.text.empty()) std::memcpy(rebuilt.data() + text_off, nso.text.data(), nso.text.size());
    if (!nso.ro.empty())   std::memcpy(rebuilt.data() + ro_off, nso.ro.data(), nso.ro.size());
    if (!nso.data.empty()) std::memcpy(rebuilt.data() + data_off, nso.data.data(), nso.data.size());
    nso.header = hdr;
    raw = std::move(rebuilt);
}

}  // namespace

void WasmNxEmulator::ReduceMemoryUse() {
    low_memory_ = true;
    gpu_.Runtime().EnableUploadStaging(8ULL * 1024 * 1024);
}

WasmNxEmulator::WasmNxEmulator(u64 ram_bytes, runtime::ServiceProfile service_profile)
    : memory_(ram_bytes),
      kernel_(memory_),
      services_(kernel_, service_profile),
      gles_(gpu_.Runtime().CmdWriter(), 100000),
      vk_(gpu_.Runtime().CmdWriter(), 200000) {
    memory_.SetMaxRam(0xCD500000ULL);  // What svcGetInfo reports to applications
    gpu_mem_cb_.user_data = &memory_;
    gpu_mem_cb_.read_fn = &GpuMemRead;
    gpu_mem_cb_.write_fn = &GpuMemWrite;
    gpu_mem_cb_.translate_fn = &GpuMemTranslate;
    gpu_mem_cb_.hash_fn = &GpuMemHash;
    gpu_.Runtime().EnableUploadStaging(32ULL * 1024 * 1024);
    gles_.EnableUploadStaging(4ULL * 1024 * 1024);

    services_.SetHostRamDirtyCallback([this](VAddr guest_va, u64 size) {
        std::lock_guard lock(nvn_mutex_);
        gpu_.Runtime().MarkRangeDirtyFromHost(guest_va, size);
    });

    services_.Video().SetFindNvnTextureCallback([this](VAddr guest_va) -> u32 {
        std::lock_guard lock(nvn_mutex_);
        const u32 tex_id = gpu_.Runtime().FindTextureIdAtGuestVa(guest_va);
        if (tex_id != 0) {
            gpu_.Runtime().MarkTextureHostVideoOwned(tex_id);
        }
        return tex_id;
    });

    gpu_.Runtime().SetResolveNvMapCallback([this](u32 handle, VAddr& out_va, u64& out_size) -> bool {
        video::NvMapEntry entry{};
        if (!services_.Video().NvMap().GetEntry(static_cast<i32>(handle), entry) || !entry.allocated) {
            return false;
        }
        out_va = entry.guest_va;
        out_size = entry.size;
        return out_va != 0 && out_size != 0;
    });

    libc_mem_acc_ = interpose::MemoryAccessor::FromGuestMemory(memory_);
    services_.SetRoModuleCallbacks(
        [this](runtime::HorizonServices::DynamicNroModuleInfo&& info) {
            loader::LoadedModule parsed;
            if (loader::ParseNro(info.raw_nro_bytes, parsed, nullptr) &&
                parsed.nvn_private0_offset.has_value()) {
                const VAddr priv_va = info.base_va + *parsed.nvn_private0_offset;
                {
                    std::lock_guard lock(nvn_mutex_);
                    nvn_private0_vas_.push_back(priv_va);
                }
                const u32 zero = 0;
                memory_.WriteBytes(priv_va, &zero, sizeof(zero));
            }
            std::lock_guard lock(dynamic_mod_mutex_);
            pending_dynamic_modules_.push_back(std::move(info));
        },
        [this](VAddr base_va, u64 total_size) {
            UnregisterDispatchRange(base_va, base_va + total_size);
            std::lock_guard lock(dynamic_mod_mutex_);
            pending_unloaded_modules_.push_back(base_va);
        });
    InstallSystemDataRomFsProvider();
}

void WasmNxEmulator::InstallSystemDataRomFsProvider() {
    services_.SetSystemDataRomFsProvider([this](u64 data_id) -> std::shared_ptr<runtime::fs::IStorage> {
        if (auto it = preloaded_sysdata_.find(data_id); it != preloaded_sysdata_.end()) {
            return it->second;
        }
        if (firmware_) {
            if (auto st = firmware_->OpenSystemDataRomFs(data_id, keys_)) {
                preloaded_sysdata_.emplace(data_id, st);
                return st;
            }
        }
        return firmware::FirmwarePackage::BuildSyntheticSystemDataRomFs(data_id);
    });
}

WasmNxEmulator::~WasmNxEmulator() {
    StopReplayThread();
    kernel_.SetBlobCoordinator(nullptr);
}

void WasmNxEmulator::ReleaseBootScratch() {
    for (auto& m : modules_) {
        std::vector<u8>{}.swap(m.raw_nso_bytes);
    }
    std::vector<std::vector<u8>>{}.swap(streamed_raw_nsos_);
    std::vector<u8>{}.swap(streamed_cur_nso_raw_);
    std::vector<u8>{}.swap(loaded_logo_png_);
    std::vector<u8>{}.swap(loaded_logo_gif_);
}

bool WasmNxEmulator::LoadFirmwareZipStorage(std::shared_ptr<runtime::fs::IStorage> zip_storage,
                                            std::string_view prod_keys_text) {
    if (!prod_keys_text.empty()) {
        keys_.LoadProdKeysText(prod_keys_text);
    }
    if (!zip_storage) {
        last_error_ = "Firmware ZIP storage is empty";
        return false;
    }
    auto fw = std::make_unique<firmware::FirmwarePackage>();
    if (!fw->LoadFromZipStorage(std::move(zip_storage), keys_)) {
        last_error_ = "Failed to load firmware ZIP: " + fw->LastError();
        return false;
    }
    AttachFirmware(std::move(fw));
    return true;
}

void WasmNxEmulator::AttachFirmware(std::unique_ptr<firmware::FirmwarePackage> fw) {
    if (fw->HasSystemVersion()) {
        const auto& raw_sv = fw->GetSystemVersion().raw;
        services_.AttachSystemVersion(std::span<const u8>(
            reinterpret_cast<const u8*>(&raw_sv), sizeof(raw_sv)));
    }
    const auto& packer = fw->SharedFonts();
    if (packer.LoadedCount() > 0) {
        std::array<runtime::SharedFontEntryInfo, 7> entries{};
        for (u32 i = 0; i < 7; ++i) {
            const auto& slot = packer.Entry(static_cast<firmware::SharedFontType>(i));
            entries[i].offset = slot.shared_memory_offset;
            entries[i].size = slot.size;
            entries[i].loaded = slot.loaded;
        }
        services_.AttachSharedFont(packer.SharedMemory(), entries);
    }
    firmware_ = std::move(fw);
    InstallSystemDataRomFsProvider();
}

bool WasmNxEmulator::BeginLoadFirmwareStreamed(u64 zip_size, std::string_view prod_keys_text) {
    if (zip_size == 0) {
        last_error_ = "Firmware ZIP storage is empty";
        return false;
    }
    if (!prod_keys_text.empty()) keys_.LoadProdKeysText(prod_keys_text);

    // The scan mostly reads small headers spread over the archive
    constexpr u64 kBlockSize = 128ULL << 10;
    constexpr std::size_t kMaxCachedBlocks = 384;
    blob_coord_ = std::make_shared<runtime::fs::BlobReadCoordinator>(kBlockSize, kMaxCachedBlocks);
    streamed_firmware_ = std::make_unique<firmware::FirmwarePackage>();
    streamed_firmware_->BeginLoad(std::make_shared<runtime::fs::PagedBlobStorage>(blob_coord_, 0u, zip_size),
                                  [coord = blob_coord_] { return coord->HasPendingRead(); });
    last_error_.clear();
    return true;
}

i32 WasmNxEmulator::StepLoadFirmwareStreamed() {
    if (streamed_firmware_) {
        switch (streamed_firmware_->StepLoad(keys_)) {
            case firmware::FirmwarePackage::LoadStep::NeedsData:
                return 2;
            case firmware::FirmwarePackage::LoadStep::Failed:
                last_error_ = "Failed to load firmware ZIP: " + streamed_firmware_->LastError();
                streamed_firmware_.reset();
                return 0;
            case firmware::FirmwarePackage::LoadStep::Done:
                AttachFirmware(std::move(streamed_firmware_));
                break;
        }
    }
    if (!firmware_ || !blob_coord_) {
        last_error_ = "Streamed firmware load not initialized";
        return 0;
    }
    for (const u64 data_id : kExportedSystemData) {
        if (preloaded_sysdata_.contains(data_id) || !firmware_->HasSystemData(data_id)) continue;
        auto romfs = firmware_->OpenSystemDataRomFs(data_id, keys_);
        std::vector<u8> bytes;
        if (!blob_coord_->HasPendingRead() && romfs && romfs->GetSize() <= kMaxExportedSystemDataBytes) {
            bytes = romfs->ReadAll();
        }
        if (blob_coord_->HasPendingRead()) return 2;
        preloaded_sysdata_[data_id] = std::make_shared<runtime::fs::MemoryStorage>(std::move(bytes));
    }
    return 1;
}

bool WasmNxEmulator::LoadFirmwareZip(std::span<const u8> zip_bytes, std::string_view prod_keys_text) {
    auto storage = std::make_shared<runtime::fs::MemoryStorage>(
        std::vector<u8>(zip_bytes.begin(), zip_bytes.end()));
    return LoadFirmwareZipStorage(std::move(storage), prod_keys_text);
}

bool WasmNxEmulator::AttachPreloadedFirmware(std::span<const u8> system_version_raw,
                                             std::span<const u8> shared_font_mem,
                                             const std::array<runtime::SharedFontEntryInfo, 7>& entries) {
    if (system_version_raw.size() >= sizeof(firmware::SystemVersionRaw)) {
        services_.AttachSystemVersion(system_version_raw.subspan(0, sizeof(firmware::SystemVersionRaw)));
    }
    if (!shared_font_mem.empty()) {
        services_.AttachSharedFont(shared_font_mem, entries);
    }
    InstallSystemDataRomFsProvider();
    return true;
}

bool WasmNxEmulator::AttachPreloadedSystemDataRomFs(u64 data_id, std::span<const u8> romfs_bytes) {
    if (data_id == 0 || romfs_bytes.empty()) {
        return false;
    }
    std::vector<u8> copy(romfs_bytes.begin(), romfs_bytes.end());
    preloaded_sysdata_[data_id] = std::make_shared<runtime::fs::MemoryStorage>(std::move(copy));
    InstallSystemDataRomFsProvider();
    return true;
}

std::vector<u8> WasmNxEmulator::ExportSystemDataRomFs(u64 data_id) const {
    if (auto it = preloaded_sysdata_.find(data_id); it != preloaded_sysdata_.end()) {
        return it->second->ReadAll();
    }
    if (!firmware_ || data_id == 0 || !firmware_->HasSystemData(data_id)) {
        return {};
    }
    auto st = firmware_->OpenSystemDataRomFs(data_id, keys_);
    if (!st) {
        return {};
    }
    const u64 sz = st->GetSize();
    if (sz == 0 || sz > kMaxExportedSystemDataBytes) {
        return {};
    }
    return st->ReadAll();
}

std::string WasmNxEmulator::FirmwareDisplayTitle() const {
    if (!firmware_ || !firmware_->HasSystemVersion()) return {};
    return firmware_->GetSystemVersion().display_title;
}

std::string WasmNxEmulator::FirmwareDisplayVersion() const {
    if (!firmware_ || !firmware_->HasSystemVersion()) return {};
    return firmware_->GetSystemVersion().display_version;
}

bool WasmNxEmulator::LoadFirmwareApplet(u64 program_id,
                                        std::span<const u8> zip_bytes,
                                        std::string_view prod_keys_text) {
    std::shared_ptr<runtime::fs::IStorage> storage;
    if (!zip_bytes.empty()) {
        storage = std::make_shared<runtime::fs::MemoryStorage>(
            std::vector<u8>(zip_bytes.begin(), zip_bytes.end()));
    }
    return LoadFirmwareAppletStorage(program_id, std::move(storage), prod_keys_text);
}

bool WasmNxEmulator::LoadFirmwareAppletStorage(u64 program_id,
                                               std::shared_ptr<runtime::fs::IStorage> zip_storage,
                                               std::string_view prod_keys_text) {
    if (!prod_keys_text.empty()) {
        keys_.LoadProdKeysText(prod_keys_text);
    }
    if (zip_storage || !firmware_) {
        if (!LoadFirmwareZipStorage(std::move(zip_storage), prod_keys_text)) {
            return false;
        }
    }
    firmware::FirmwareAppletPackage applet;
    if (!firmware_->LoadApplet(program_id, keys_, applet)) {
        last_error_ = "Failed to load firmware applet: " + firmware_->LastError();
        return false;
    }

    // FW 20+/23.6.0 replaced legacy web/shop/loginShare/wifiWebAuth (100A/100B/1010/1011)
    // with 35 KiB no-op shims and moved the real WebKit browser to openWeb (1043) / systemWeb (1042).
    const bool is_legacy_web_shim =
        (program_id == 0x010000000000100AULL || program_id == 0x010000000000100BULL ||
         program_id == 0x0100000000001010ULL || program_id == 0x0100000000001011ULL) &&
        applet.raw_nsos.size() == 1 && applet.raw_nsos[0].second.size() < 65536u;
    if (is_legacy_web_shim) {
        const u64 redirect_pid = (program_id == 0x010000000000100AULL)
            ? 0x0100000000001043ULL   // openWeb
            : 0x0100000000001042ULL;  // systemWeb
        firmware::FirmwareAppletPackage real_applet;
        if (firmware_->LoadApplet(redirect_pid, keys_, real_applet)) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[firmware] Redirected legacy stub applet 0x%016llx -> 0x%016llx",
                          static_cast<unsigned long long>(program_id),
                          static_cast<unsigned long long>(redirect_pid));
            kernel_.AppendLog(msg);
            applet = std::move(real_applet);
            program_id = redirect_pid;
        }
    }

    // Map well-known Switch System / Library Applet Program IDs to Horizon AppletId
    u32 applet_id = 0x03;  // Default: qlaunch
    switch (program_id) {
        case 0x0100000000001000ULL: applet_id = 0x03; break;  // qlaunch (Home Menu)
        case 0x0100000000001001ULL: applet_id = 0x0A; break;  // auth
        case 0x0100000000001002ULL: applet_id = 0x0B; break;  // cabinet
        case 0x0100000000001003ULL: applet_id = 0x0C; break;  // controller
        case 0x0100000000001004ULL: applet_id = 0x0D; break;  // dataErase
        case 0x0100000000001005ULL: applet_id = 0x0E; break;  // error
        case 0x0100000000001006ULL: applet_id = 0x0F; break;  // netConnect
        case 0x0100000000001007ULL: applet_id = 0x10; break;  // playerSelect
        case 0x0100000000001008ULL: applet_id = 0x11; break;  // swkbd
        case 0x0100000000001009ULL: applet_id = 0x12; break;  // miiEdit
        case 0x010000000000100AULL: applet_id = 0x13; break;  // web
        case 0x010000000000100BULL: applet_id = 0x14; break;  // shop
        case 0x010000000000100CULL: applet_id = 0x02; break;  // overlayDisp
        case 0x010000000000100DULL: applet_id = 0x15; break;  // photoViewer
        case 0x010000000000100EULL: applet_id = 0x16; break;  // settings
        case 0x010000000000100FULL: applet_id = 0x17; break;  // offlineWeb
        case 0x0100000000001010ULL: applet_id = 0x18; break;  // loginShare
        case 0x0100000000001011ULL: applet_id = 0x19; break;  // webAuth
        case 0x0100000000001012ULL: applet_id = 0x04; break;  // starter
        case 0x0100000000001013ULL: applet_id = 0x1A; break;  // myPage
        case 0x0100000000001015ULL: applet_id = 0x05; break;  // maintenanceMenu
        case 0x0100000000001042ULL: applet_id = 0x32; break;  // systemWeb
        case 0x0100000000001043ULL: applet_id = 0x33; break;  // openWeb
        case 0x0100000000001048ULL: applet_id = 0x66; break;  // splay (GameShare)
        case 0x0100000000001054ULL: applet_id = 0x66; break;  // splay variant
        default: break;
    }
    services_.SetSystemAppletKind(applet_id);

    // Push Horizon CommonArguments (0x20B) + applet-specific InData storages for system/library applets
    services_.ClearLibraryAppletInData();
    const u32 theme_color = services_.ColorSetId() ? 3u : 0u;
    auto active_uid = services_.ActiveUserId();
    if (runtime::HorizonServices::IsZeroUid(active_uid)) {
        active_uid = services_.DefaultUserId();
    }
    for (auto& buf : runtime::HorizonServices::BuildStandaloneAppletInData(program_id, theme_color, active_uid)) {
        services_.PushLibraryAppletInData(std::move(buf));
    }

    if (applet.romfs_storage) {
        services_.MountRomFs(applet.romfs_storage);
    }

    std::vector<std::vector<u8>> raws;
    raws.reserve(applet.raw_nsos.size());
    for (auto& p : applet.raw_nsos) {
        raws.push_back(std::move(p.second));
    }

    u64 qlaunch_expanded_heap_sz = 0;
    for (size_t i = 0; i < applet.nsos.size() && i < raws.size(); ++i) {
        PatchFirmwareAppletMainNso(program_id, applet.nsos[i], raws[i], qlaunch_expanded_heap_sz);
    }

    u64 stack_sz = 0x200000ULL;
    u64 sys_res_sz = 0;
    if (applet.npdm_bytes.size() >= 0x20 && std::memcmp(applet.npdm_bytes.data(), "META", 4) == 0) {
        u32 npdm_sysres = 0;
        u32 npdm_stack = 0;
        std::memcpy(&npdm_sysres, applet.npdm_bytes.data() + 0x14, 4);
        std::memcpy(&npdm_stack, applet.npdm_bytes.data() + 0x1C, 4);
        sys_res_sz = npdm_sysres;
        if (npdm_stack >= abi::kPageSize) {
            stack_sz = npdm_stack;
        }
    }
    kernel_.SetSystemResourceSize(sys_res_sz);
    services_.SetAllowedServicesFromNpdm(applet.npdm_bytes);

    if (!LoadLoadedNsosAndLink(applet.nsos, raws, program_id, stack_sz)) {
        return false;
    }

    if (qlaunch_expanded_heap_sz > 0) {
        constexpr VAddr kQlaunchRelocHeapBase = abi::kHeapSpareBase;
        const u64 map_sz = (qlaunch_expanded_heap_sz + abi::kPageMask) & ~abi::kPageMask;
        memory_.MapPages(kQlaunchRelocHeapBase, map_sz,
                         runtime::MemoryState::Normal,
                         runtime::MemoryPermission::ReadWrite);
        char logbuf[160];
        std::snprintf(logbuf, sizeof(logbuf),
                      "[qlaunch] Mapped relocated RootHeap @ 0x%llx (0x%llx B)",
                      static_cast<unsigned long long>(kQlaunchRelocHeapBase),
                      static_cast<unsigned long long>(map_sz));
        kernel_.AppendLog(logbuf);
    }
    return true;
}

bool WasmNxEmulator::RegisterTitle(u64 title_id, std::string_view name, std::string_view author,
                                   std::string_view display_version, std::span<const u8> icon_jpeg) {
    return RegisterVgcTitle(title_id, 0x70000u, true, name, author, display_version, {}, icon_jpeg);
}

bool WasmNxEmulator::RegisterVgcTitle(u64 title_id, u32 version, bool inserted,
                                      std::string_view name, std::string_view author,
                                      std::string_view display_version,
                                      std::span<const u8> nacp_raw,
                                      std::span<const u8> icon_jpeg) {
    if (title_id == 0) return false;
    runtime::InstalledTitleEntry entry;
    entry.title_id = title_id;
    entry.version = version ? version : 0x70000u;
    entry.vgc_inserted = inserted;
    entry.name = std::string(name);
    entry.author = std::string(author);
    entry.display_version = std::string(display_version.empty() ? "1.0.0" : display_version);

    if (nacp_raw.size() >= 0x4000) {
        entry.nacp_raw.assign(nacp_raw.begin(), nacp_raw.begin() + 0x4000);
        std::string ver_hint = display_version.empty() ? std::string() : entry.display_version;
        ExtractNacpLanguageFields(entry.nacp_raw, entry.name, entry.author, ver_hint, false);
        if (!ver_hint.empty()) entry.display_version = std::move(ver_hint);
    } else {
        entry.nacp_raw = runtime::HorizonServices::BuildDefaultNacp(
            entry.name, entry.author, entry.display_version, title_id);
    }

    if (!icon_jpeg.empty()) {
        entry.icon_jpeg.assign(icon_jpeg.begin(), icon_jpeg.end());
    }
    services_.RegisterTitle(std::move(entry));
    return true;
}

void WasmNxEmulator::ClearTitles() {
    services_.ClearTitles();
}

bool WasmNxEmulator::ExtractNspMetadataWithKeys(std::span<const u8> nsp_bytes,
                                                runtime::fs::KeyStore& keys,
                                                ExtractedNspMetadata& out) {
    out = {};
    if (nsp_bytes.empty()) return false;
    auto st = std::make_shared<runtime::fs::MemoryStorage>(
        std::vector<u8>(nsp_bytes.begin(), nsp_bytes.end()));
    runtime::fs::Pfs0 pfs0;
    if (!pfs0.Open(st)) return false;

    auto ends_with = [](std::string_view s, std::string_view suffix) {
        return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
    };

    // Parse tickets first so encrypted NCAs open cleanly
    for (const auto& e : pfs0.Entries()) {
        if (ends_with(e.name, ".tik")) {
            if (auto tst = pfs0.OpenFile(e)) {
                auto bytes = tst->ReadAll();
                keys.ParseAndAddTicket(bytes);
            }
        }
    }

    bool has_base_application = false;
    u32 highest_matching_version = 0;
    auto consider_cnmt_raw = [&](std::vector<u8> raw) {
        if (raw.size() < 0x20) return;
        const u8 mtype = raw[0x0C];
        u32 ver = 0;
        std::memcpy(&ver, raw.data() + 0x08, sizeof(ver));
        if (ver > highest_matching_version) {
            highest_matching_version = ver;
        }
        if (mtype == 0x80) {
            has_base_application = true;
            out.cnmt_raw = std::move(raw);
            return;
        }
        if (out.cnmt_raw.empty()) {
            out.cnmt_raw = std::move(raw);
        }
    };

    for (const auto& e : pfs0.Entries()) {
        if (ends_with(e.name, ".cnmt")) {
            if (auto cst = pfs0.OpenFile(e)) {
                consider_cnmt_raw(cst->ReadAll());
            }
            continue;
        }
        if (!ends_with(e.name, ".nca")) continue;
        auto nst = pfs0.OpenFile(e);
        if (!nst) continue;
        runtime::fs::Nca nca;
        if (!nca.Open(nst, keys)) continue;

        if (ends_with(e.name, ".cnmt.nca") || nca.ContentType() == runtime::fs::NcaContentType::Meta) {
            runtime::fs::Pfs0 meta_pfs;
            if (nca.OpenExeFs(meta_pfs)) {
                for (const auto& me : meta_pfs.Entries()) {
                    if (ends_with(me.name, ".cnmt")) {
                        if (auto mf = meta_pfs.OpenFile(me)) {
                            consider_cnmt_raw(mf->ReadAll());
                            break;
                        }
                    }
                }
            }
            continue;
        }

        if (nca.ContentType() == runtime::fs::NcaContentType::Program) {
            if (!nca.IsPatch() && !nca.IsDlc()) {
                has_base_application = true;
                out.raw_title_id = nca.ProgramId();
                out.title_id = nca.ProgramId() & ~0xFFFULL;
                out.is_update = false;
                out.is_dlc = false;
            } else if (!has_base_application) {
                if (out.raw_title_id == 0) out.raw_title_id = nca.ProgramId();
                if (out.title_id == 0) out.title_id = nca.ProgramId() & ~0xFFFULL;
                if (nca.IsPatch()) out.is_update = true;
                if (nca.IsDlc()) out.is_dlc = true;
            }
        } else if (nca.ContentType() == runtime::fs::NcaContentType::Control) {
            if (!has_base_application) {
                if (out.raw_title_id == 0) out.raw_title_id = nca.ProgramId();
                if (out.title_id == 0) out.title_id = nca.ProgramId() & ~0xFFFULL;
                if (nca.IsPatch()) out.is_update = true;
                if (nca.IsDlc()) out.is_dlc = true;
            } else if (out.title_id == 0) {
                out.title_id = nca.ProgramId() & ~0xFFFULL;
            }
            auto rfs_st = nca.OpenRomFsStorage(nullptr);
            if (rfs_st) {
                runtime::fs::RomFs romfs;
                if (romfs.Open(rfs_st)) {
                    if (auto nf = romfs.OpenFile("/control.nacp")) {
                        auto raw = nf->ReadAll();
                        if (raw.size() >= 0x4000) {
                            raw.resize(0x4000);
                            out.nacp_raw = std::move(raw);
                        }
                    }
                    static constexpr const char* kIcons[] = {
                        "/icon_AmericanEnglish.dat", "/icon_BritishEnglish.dat",
                        "/icon_Japanese.dat", "/icon_French.dat", "/icon_German.dat",
                        "/icon_Spanish.dat", "/icon_Italian.dat", "/icon_Dutch.dat",
                        "/icon_Korean.dat", "/icon_SimplifiedChinese.dat",
                        "/icon_TraditionalChinese.dat", "/icon_Portuguese.dat", "/icon_Russian.dat",
                    };
                    for (const char* icon_path : kIcons) {
                        if (auto icf = romfs.OpenFile(icon_path)) {
                            out.icon_jpeg = icf->ReadAll();
                            if (!out.icon_jpeg.empty()) break;
                        }
                    }
                    if (out.icon_jpeg.empty()) {
                        std::vector<runtime::fs::RomFsListItem> items;
                        if (romfs.ListDirectory("/", items)) {
                            for (const auto& it : items) {
                                if (!it.is_directory && it.name.rfind("icon_", 0) == 0 && ends_with(it.name, ".dat")) {
                                    if (auto icf = romfs.OpenFile("/" + it.name)) {
                                        out.icon_jpeg = icf->ReadAll();
                                        if (!out.icon_jpeg.empty()) break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Parse title_id, version, and content_meta_type from .cnmt header if available
    if (out.cnmt_raw.size() >= 0x20) {
        u64 cnmt_tid = 0;
        u32 cnmt_ver = 0;
        std::memcpy(&cnmt_tid, out.cnmt_raw.data() + 0x00, sizeof(cnmt_tid));
        std::memcpy(&cnmt_ver, out.cnmt_raw.data() + 0x08, sizeof(cnmt_ver));
        const u8 meta_type = out.cnmt_raw[0x0C];
        out.content_meta_type = meta_type;
        if (cnmt_tid != 0) {
            out.raw_title_id = cnmt_tid;
            if (out.title_id == 0) {
                out.title_id = cnmt_tid & ~0xFFFULL;
            }
        }
        out.version = std::max(cnmt_ver, highest_matching_version);
        if (has_base_application || meta_type == 0x80) {
            out.is_update = false;
            out.is_dlc = false;
        } else if (meta_type == 0x81) {
            out.is_update = true;
            out.is_dlc = false;
        } else if (meta_type == 0x82) {
            out.is_dlc = true;
            out.is_update = false;
        }
    }
    if (!has_base_application && out.raw_title_id != 0) {
        const u64 low12 = out.raw_title_id & 0xFFFULL;
        if (low12 == 0x800ULL) {
            out.is_update = true;
        } else if (low12 != 0ULL) {
            out.is_dlc = true;
        }
    }

    if (out.title_id == 0) return false;

    if (out.nacp_raw.size() == 0x4000) {
        ExtractNacpLanguageFields(out.nacp_raw, out.name, out.author, out.display_version, true);
    }
    if (out.name.empty()) out.name = "Switch Title";
    if (out.author.empty()) out.author = "Unknown";
    if (out.display_version.empty()) out.display_version = "1.0.0";
    if (out.nacp_raw.size() != 0x4000) {
        out.nacp_raw = runtime::HorizonServices::BuildDefaultNacp(
            out.name, out.author, out.display_version, out.title_id);
    }
    return true;
}

bool WasmNxEmulator::ExtractNspMetadata(std::span<const u8> nsp_bytes,
                                        std::string_view prod_keys_text,
                                        ExtractedNspMetadata& out) {
    if (!prod_keys_text.empty()) {
        keys_.LoadProdKeysText(prod_keys_text);
    }
    return ExtractNspMetadataWithKeys(nsp_bytes, keys_, out);
}

bool WasmNxEmulator::RegisterTitleFromNspBuffer(std::span<const u8> nsp_bytes,
                                                std::string_view prod_keys_text) {
    ExtractedNspMetadata meta;
    if (!ExtractNspMetadata(nsp_bytes, prod_keys_text, meta)) {
        return false;
    }
    if (meta.is_update || meta.is_dlc) {
        return false;
    }
    runtime::InstalledTitleEntry entry;
    entry.title_id = meta.title_id;
    entry.version = meta.version ? meta.version : 0x70000u;
    entry.vgc_inserted = true;
    entry.name = std::move(meta.name);
    entry.author = std::move(meta.author);
    entry.display_version = std::move(meta.display_version);
    entry.nacp_raw = std::move(meta.nacp_raw);
    entry.icon_jpeg = std::move(meta.icon_jpeg);
    entry.cnmt_raw = std::move(meta.cnmt_raw);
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

static bool RejectNonBaseNsp(const runtime::fs::NspPackage& nsp, std::string& out_error) {
    auto format_base_tid = [&](u64 raw_tid) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%016llX",
                      static_cast<unsigned long long>(raw_tid & ~0xFFFULL));
        return std::string(buf);
    };
    const u64 raw_tid = nsp.BaseMetaTitleId() ? nsp.BaseMetaTitleId() : nsp.ProgramId();
    if (nsp.IsBaseUpdateOnly()) {
        out_error = "Cannot boot an update-only NSP without its base game" +
                    (raw_tid ? " (title " + format_base_tid(raw_tid) + ")" : std::string()) +
                    ". Select the base game NSP together with this update, or mount a Game Folder containing the base game.";
        return true;
    }
    if (nsp.IsBaseDlcOnly()) {
        out_error = "Cannot boot a DLC (add-on content) NSP" +
                    (raw_tid ? " for title " + format_base_tid(raw_tid) : std::string()) +
                    ". Select a standalone base game NSP.";
        return true;
    }
    return false;
}

bool WasmNxEmulator::LoadNspFiles(const std::string& base_nsp_path,
                                  const std::string& update_nsp_path,
                                  const std::string& prod_keys_path,
                                  const std::string& title_keys_path) {
    if (!prod_keys_path.empty()) keys_.LoadProdKeysFile(prod_keys_path);
    if (!title_keys_path.empty()) keys_.LoadTitleKeysFile(title_keys_path);
    if (!nsp_.OpenFile(base_nsp_path, keys_)) {
        if (!RejectNonBaseNsp(nsp_, last_error_)) {
            last_error_ = "Failed to open Base NSP (no bootable base game program found)";
        }
        return false;
    }
    if (RejectNonBaseNsp(nsp_, last_error_)) {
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

    const ParsedNpdmHeader npdm = ParseMainNpdmHeader(nsp_);
    if (npdm.valid && !npdm.is_64bit) {
        last_error_ = kUnsupported32BitError;
        return false;
    }
    if (npdm.valid) {
        kernel_.SetSystemResourceSize(npdm.system_resource_size);
        services_.SetAllowedServicesFromNpdm(npdm.raw_bytes);
    }
    u64 stack_sz = npdm.stack_size;
    if (stack_sz < 0x100000ULL) stack_sz = 0x100000ULL;

    ExtractLoadedNspLogos(/*allow_async_retry=*/false);
    return LoadLoadedNsosAndLink(loaded_nsos, raws, nsp_.ProgramId(), stack_sz);
}

bool WasmNxEmulator::ExtractLoadedNspLogos(bool allow_async_retry) {
    loaded_logo_png_.clear();
    loaded_logo_gif_.clear();
    const runtime::fs::Nca* candidates[2] = {nsp_.ActiveProgramNca(), nsp_.BaseProgramNca()};
    for (int c = 0; c < 2; ++c) {
        const auto* nca = candidates[c];
        if (!nca || (c == 1 && nca == candidates[0])) continue;
        runtime::fs::Pfs0 logo_fs;
        if (!nca->OpenLogoPfs0(logo_fs)) {
            if (allow_async_retry && blob_coord_ && blob_coord_->HasPendingRead()) return false;
            continue;
        }
        if (allow_async_retry && blob_coord_ && blob_coord_->HasPendingRead()) return false;
        auto read_entry = [&](const char* name, std::vector<u8>& dst) -> bool {
            if (auto f = logo_fs.OpenFile(name)) {
                const u64 sz = f->GetSize();
                if (sz > 0 && sz <= (4ULL << 20)) {
                    std::vector<u8> tmp(static_cast<std::size_t>(sz));
                    const std::size_t got = f->Read(0, tmp.data(), tmp.size());
                    if (allow_async_retry && blob_coord_ && blob_coord_->HasPendingRead()) return false;
                    if (got == tmp.size()) {
                        dst = std::move(tmp);
                    }
                }
            }
            return true;
        };
        if (!read_entry("NintendoLogo.png", loaded_logo_png_)) return false;
        if (!read_entry("StartupMovie.gif", loaded_logo_gif_)) return false;
        if (!loaded_logo_png_.empty() || !loaded_logo_gif_.empty()) {
            break;
        }
    }
    return true;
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
        if (!RejectNonBaseNsp(nsp_, last_error_)) {
            last_error_ = "Failed to open Base NSP buffer (no bootable base game program found)";
        }
        return false;
    }
    if (RejectNonBaseNsp(nsp_, last_error_)) {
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
        if (const auto* nca = nsp_.ActiveProgramNca(); nca && nca->HasRightsId() && !nca->HasCtrKey()) {
            char rid_hex[33]{};
            const auto& rid = nca->RightsId();
            for (int i = 0; i < 16; ++i) std::snprintf(rid_hex + i * 2, 3, "%02x", rid[i]);
            last_error_ = std::string("Missing title key for Rights ID ") + rid_hex +
                          " (personalized ticket requires matching title.keys or console eticket_rsa_keypair in prod.keys)";
        } else {
            last_error_ = "Failed to load ExeFS NSOs";
        }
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

    const ParsedNpdmHeader npdm = ParseMainNpdmHeader(nsp_);
    if (npdm.valid && !npdm.is_64bit) {
        last_error_ = kUnsupported32BitError;
        return false;
    }
    if (npdm.valid) {
        kernel_.SetSystemResourceSize(npdm.system_resource_size);
        services_.SetAllowedServicesFromNpdm(npdm.raw_bytes);
    }
    u64 stack_sz = npdm.stack_size;
    if (stack_sz < 0x100000ULL) stack_sz = 0x100000ULL;

    ExtractLoadedNspLogos(/*allow_async_retry=*/false);
    return LoadLoadedNsosAndLink(loaded_nsos, raws, nsp_.ProgramId(), stack_sz);
}

bool WasmNxEmulator::BeginLoadNspStreamed(u64 base_size, u64 update_size,
                                          std::string_view prod_keys_text,
                                          std::string_view title_keys_text) {
    if (base_size == 0) {
        last_error_ = "Base NSP size is 0";
        return false;
    }
    if (!prod_keys_text.empty()) keys_.LoadProdKeysText(prod_keys_text);
    if (!title_keys_text.empty()) keys_.LoadTitleKeysText(title_keys_text);

    using Coordinator = runtime::fs::BlobReadCoordinator;
    blob_coord_ = std::make_shared<Coordinator>(Coordinator::kDefaultBlockSize,
                                                low_memory_ ? 8 : Coordinator::kDefaultMaxCachedBlocks);
    kernel_.SetBlobCoordinator(blob_coord_.get());

    streamed_base_storage_ = std::make_shared<runtime::fs::PagedBlobStorage>(blob_coord_, 0u, base_size);
    streamed_update_storage_ = (update_size > 0)
        ? std::make_shared<runtime::fs::PagedBlobStorage>(blob_coord_, 1u, update_size)
        : nullptr;

    streamed_stage_ = StreamedLoadStage::OpenBaseNsp;
    streamed_exefs_ = {};
    streamed_stack_size_ = 0x100000ULL;
    streamed_nso_order_idx_ = 0;
    streamed_cur_nso_file_.reset();
    streamed_cur_nso_name_.clear();
    streamed_cur_nso_raw_.clear();
    streamed_cur_nso_read_off_ = 0;
    streamed_loaded_nsos_.clear();
    streamed_raw_nsos_.clear();
    streamed_romfs_storage_.reset();
    last_error_.clear();
    return true;
}

i32 WasmNxEmulator::StepLoadNspStreamed() {
    if (!blob_coord_ || streamed_stage_ == StreamedLoadStage::Idle) {
        last_error_ = "Streamed NSP load not initialized";
        return 0;
    }
    if (streamed_stage_ == StreamedLoadStage::Done) {
        return 1;
    }
    if (blob_coord_->HasPendingRead()) {
        return 2;
    }

    auto cleanup_temp = [&]() {
        streamed_exefs_ = {};
        streamed_cur_nso_file_.reset();
        streamed_cur_nso_name_.clear();
        streamed_cur_nso_raw_.clear();
        streamed_cur_nso_raw_.shrink_to_fit();
        streamed_cur_nso_read_off_ = 0;
        streamed_loaded_nsos_.clear();
        streamed_loaded_nsos_.shrink_to_fit();
        streamed_raw_nsos_.clear();
        streamed_raw_nsos_.shrink_to_fit();
        streamed_romfs_storage_.reset();
    };

    while (true) {
        switch (streamed_stage_) {
            case StreamedLoadStage::OpenBaseNsp: {
                const bool ok = nsp_.Open(streamed_base_storage_, keys_);
                if (blob_coord_->HasPendingRead()) return 2;
                if (!ok) {
                    cleanup_temp();
                    streamed_stage_ = StreamedLoadStage::Idle;
                    if (!RejectNonBaseNsp(nsp_, last_error_)) {
                        last_error_ = "Failed to open Base NSP (no bootable base game program found)";
                    }
                    return 0;
                }
                if (RejectNonBaseNsp(nsp_, last_error_)) {
                    cleanup_temp();
                    streamed_stage_ = StreamedLoadStage::Idle;
                    return 0;
                }
                streamed_stage_ = streamed_update_storage_
                    ? StreamedLoadStage::ApplyUpdateNsp
                    : StreamedLoadStage::OpenExeFs;
                break;
            }
            case StreamedLoadStage::ApplyUpdateNsp: {
                const bool ok = nsp_.ApplyUpdate(streamed_update_storage_, keys_);
                if (blob_coord_->HasPendingRead()) return 2;
                if (!ok) {
                    cleanup_temp();
                    streamed_stage_ = StreamedLoadStage::Idle;
                    last_error_ = "Failed to apply Update NSP (streamed)";
                    return 0;
                }
                streamed_stage_ = StreamedLoadStage::OpenExeFs;
                break;
            }
            case StreamedLoadStage::OpenExeFs: {
                streamed_exefs_ = {};
                const bool ok = nsp_.OpenExeFs(streamed_exefs_);
                if (blob_coord_->HasPendingRead()) return 2;
                if (!ok) {
                    if (const auto* nca = nsp_.ActiveProgramNca(); nca && nca->HasRightsId() && !nca->HasCtrKey()) {
                        char rid_hex[33]{};
                        const auto& rid = nca->RightsId();
                        for (int i = 0; i < 16; ++i) std::snprintf(rid_hex + i * 2, 3, "%02x", rid[i]);
                        last_error_ = std::string("Missing title key for Rights ID ") + rid_hex +
                                      " (personalized ticket requires matching title.keys or console eticket_rsa_keypair in prod.keys)";
                    } else {
                        last_error_ = "Failed to open ExeFS PFS0 (streamed)";
                    }
                    cleanup_temp();
                    streamed_stage_ = StreamedLoadStage::Idle;
                    return 0;
                }
                streamed_stage_ = StreamedLoadStage::ReadNpdm;
                break;
            }
            case StreamedLoadStage::ReadNpdm: {
                streamed_stack_size_ = 0x100000ULL;
                if (auto f = streamed_exefs_.OpenFile("main.npdm")) {
                    const u64 fsz = f->GetSize();
                    if (fsz >= 0x20 && fsz <= 65536u) {
                        std::vector<u8> npdm_buf(static_cast<std::size_t>(fsz), 0);
                        const std::size_t got = f->Read(0, npdm_buf.data(), npdm_buf.size());
                        if (blob_coord_->HasPendingRead()) return 2;
                        if (got == npdm_buf.size() && std::memcmp(npdm_buf.data(), "META", 4) == 0) {
                            if ((npdm_buf[0x0C] & 1u) == 0) {
                                cleanup_temp();
                                streamed_stage_ = StreamedLoadStage::Idle;
                                last_error_ = kUnsupported32BitError;
                                return 0;
                            }
                            u32 sysres_sz = 0;
                            u32 stack_sz = 0;
                            std::memcpy(&sysres_sz, npdm_buf.data() + 0x14, 4);
                            std::memcpy(&stack_sz, npdm_buf.data() + 0x1C, 4);
                            kernel_.SetSystemResourceSize(sysres_sz);
                            services_.SetAllowedServicesFromNpdm(npdm_buf);
                            if (stack_sz > streamed_stack_size_) {
                                streamed_stack_size_ = stack_sz;
                            }
                        }
                    }
                }
                streamed_nso_order_idx_ = 0;
                streamed_cur_nso_file_.reset();
                streamed_cur_nso_name_.clear();
                streamed_cur_nso_raw_.clear();
                streamed_cur_nso_read_off_ = 0;
                streamed_loaded_nsos_.clear();
                streamed_raw_nsos_.clear();
                streamed_stage_ = StreamedLoadStage::LoadNsos;
                break;
            }
            case StreamedLoadStage::LoadNsos: {
                static constexpr const char* kLoadOrder[] = {
                    "rtld", "main",
                    "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4",
                    "subsdk5", "subsdk6", "subsdk7", "subsdk8", "subsdk9",
                    "sdk"
                };
                constexpr std::size_t kLoadOrderCount = sizeof(kLoadOrder) / sizeof(kLoadOrder[0]);
                constexpr std::size_t kNsoReadChunk = 1ULL << 20;  // 1 MiB incremental chunks

                while (streamed_nso_order_idx_ < kLoadOrderCount) {
                    if (!streamed_cur_nso_file_) {
                        const char* name = kLoadOrder[streamed_nso_order_idx_];
                        const runtime::fs::Pfs0Entry* e = streamed_exefs_.FindEntry(name);
                        if (!e) {
                            ++streamed_nso_order_idx_;
                            continue;
                        }
                        auto f = streamed_exefs_.OpenFile(*e);
                        if (!f) {
                            cleanup_temp();
                            streamed_stage_ = StreamedLoadStage::Idle;
                            last_error_ = std::string("Missing ExeFS NSO file: ") + name;
                            return 0;
                        }
                        streamed_cur_nso_file_ = std::move(f);
                        streamed_cur_nso_name_ = name;
                        streamed_cur_nso_raw_.resize(static_cast<std::size_t>(streamed_cur_nso_file_->GetSize()));
                        streamed_cur_nso_read_off_ = 0;
                    }

                    const std::size_t total_sz = streamed_cur_nso_raw_.size();
                    while (streamed_cur_nso_read_off_ < total_sz) {
                        const std::size_t chunk = std::min(kNsoReadChunk, total_sz - streamed_cur_nso_read_off_);
                        const std::size_t got = streamed_cur_nso_file_->Read(
                            streamed_cur_nso_read_off_,
                            streamed_cur_nso_raw_.data() + streamed_cur_nso_read_off_,
                            chunk);
                        if (blob_coord_->HasPendingRead()) return 2;
                        if (got == 0) {
                            cleanup_temp();
                            streamed_stage_ = StreamedLoadStage::Idle;
                            last_error_ = "Unexpected EOF reading ExeFS NSO: " + streamed_cur_nso_name_;
                            return 0;
                        }
                        streamed_cur_nso_read_off_ += got;
                    }

                    runtime::fs::LoadedNso parsed;
                    if (!runtime::fs::ParseNso(streamed_cur_nso_name_, streamed_cur_nso_raw_, parsed)) {
                        cleanup_temp();
                        streamed_stage_ = StreamedLoadStage::Idle;
                        last_error_ = "Failed to parse ExeFS NSO: " + streamed_cur_nso_name_;
                        return 0;
                    }
                    streamed_loaded_nsos_.push_back(std::move(parsed));
                    streamed_raw_nsos_.push_back(std::move(streamed_cur_nso_raw_));
                    streamed_cur_nso_file_.reset();
                    streamed_cur_nso_name_.clear();
                    streamed_cur_nso_raw_.clear();
                    streamed_cur_nso_read_off_ = 0;
                    ++streamed_nso_order_idx_;
                }

                if (streamed_loaded_nsos_.empty()) {
                    cleanup_temp();
                    streamed_stage_ = StreamedLoadStage::Idle;
                    last_error_ = "Failed to load ExeFS NSOs (streamed)";
                    return 0;
                }
                streamed_stage_ = StreamedLoadStage::OpenRomFs;
                break;
            }
            case StreamedLoadStage::OpenRomFs: {
                auto romfs_storage = nsp_.OpenRomFsStorage();
                if (blob_coord_->HasPendingRead()) return 2;
                streamed_romfs_storage_ = std::move(romfs_storage);
                streamed_stage_ = streamed_romfs_storage_
                    ? StreamedLoadStage::MountRomFs
                    : StreamedLoadStage::LoadLogo;
                break;
            }
            case StreamedLoadStage::MountRomFs: {
                services_.MountRomFs(streamed_romfs_storage_);
                if (blob_coord_->HasPendingRead()) return 2;
                streamed_stage_ = StreamedLoadStage::LoadLogo;
                break;
            }
            case StreamedLoadStage::LoadLogo: {
                if (!ExtractLoadedNspLogos(/*allow_async_retry=*/true)) {
                    if (blob_coord_->HasPendingRead()) return 2;
                }
                streamed_stage_ = StreamedLoadStage::Finalize;
                break;
            }
            case StreamedLoadStage::Finalize: {
                const bool ok = LoadLoadedNsosAndLink(
                    streamed_loaded_nsos_, streamed_raw_nsos_, nsp_.ProgramId(), streamed_stack_size_);
                cleanup_temp();
                if (!ok) {
                    streamed_stage_ = StreamedLoadStage::Idle;
                    return 0;
                }
                streamed_stage_ = StreamedLoadStage::Done;
                return 1;
            }
            case StreamedLoadStage::Done:
                return 1;
            case StreamedLoadStage::Idle:
            default:
                last_error_ = "Invalid streamed NSP load stage";
                return 0;
        }
    }
}

bool WasmNxEmulator::LoadLoadedNsosAndLink(std::vector<runtime::fs::LoadedNso>& loaded_nsos,
                                           std::vector<std::vector<u8>>& raw_nsos,
                                           u64 program_id, u64 stack_size) {
    kernel_.Process().SetProgramId(program_id);
    proc_info_ = {};
    const Result r = runtime::ProcessLoader::LoadNsos(kernel_, loaded_nsos, proc_info_, stack_size);
    if (r.IsFailure()) {
        last_error_ = "ProcessLoader::LoadNsos failed";
        return false;
    }
    proc_info_.program_id = program_id;

    // Back synthetic interpose stub addresses [kInterposeRegionBase - 4 KiB .. +256 KiB) with
    // a single read-only 4 KiB physical page filled with the CFI indirect-call sentinel 0xE7FFDEFE
    // so CFI-enabled binaries (e.g. FW 20+/23.6.0 openWeb/systemWeb) pass [stub_pc - 4] checks.
    {
        constexpr VAddr kStubGuardBase = abi::kInterposeRegionBase - abi::kPageSize;
        constexpr u64 kStubGuardPages = 65u;  // 4 KiB guard below + 256 KiB stubs
        PAddr existing_pa = 0;
        if (!memory_.Translate(abi::kInterposeRegionBase, existing_pa)) {
            std::vector<PAddr> cfi_page;
            if (memory_.AllocatePhysicalPages(1u, cfi_page).IsSuccess() && !cfi_page.empty()) {
                u32* words = reinterpret_cast<u32*>(memory_.RamData() + cfi_page[0]);
                for (u32 i = 0; i < abi::kPageSize / 4u; ++i) {
                    words[i] = 0xE7FFDEFEu;
                }
                std::vector<PAddr> repeated(kStubGuardPages, cfi_page[0]);
                memory_.MapPhysicalPages(kStubGuardBase, repeated,
                                         runtime::MemoryState::Kernel,
                                         runtime::MemoryPermission::Read);
                memory_.ReleasePhysicalPages(cfi_page);
            }
        }
    }

    modules_.clear();
    modules_.reserve(loaded_nsos.size());
    for (size_t i = 0; i < loaded_nsos.size(); ++i) {
        LoadedRecompiledModule m;
        m.name = loaded_nsos[i].name;
        m.base_va = proc_info_.modules[i].base_va;
        m.image_size = proc_info_.modules[i].total_size;
        m.raw_nso_bytes = std::move(raw_nsos[i]);
        modules_.push_back(std::move(m));
    }
    loaded_nsos.clear();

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
        if (!has_rtld) {
            for (const auto& sym : parsed_mods[i].symbols) {
                if (sym.IsDefined() && !sym.name.empty() && sym.offset != 0) {
                    global_symbols.emplace(sym.name, base + sym.offset);
                }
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
                gpu_.Runtime().SetDeviceInfo(1, 16);
            }
        } else if (parsed_mods[i].nvn_api_major_hint.has_value()) {
            gpu_.Runtime().SetDeviceInfo(0, static_cast<i32>(*parsed_mods[i].nvn_api_major_hint));
            gpu_.Runtime().SetDeviceInfo(1, static_cast<i32>(parsed_mods[i].nvn_api_minor_hint.value_or(0)));
        } else if (parsed_mods[i].static_nvn_detected) {
            // Modern statically linked Switch applets (Firmware 11.x-23.x) default to NVN 55.15
            gpu_.Runtime().SetDeviceInfo(0, 55);
            gpu_.Runtime().SetDeviceInfo(1, 15);
        }
        if (has_rtld) parsed_mods[i] = {};  // Unpacked images are large and rtld does the linking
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

    // Type 3: interpose_direct(ctx: i64, hook_id: i32) -> needs_host
    const u32 ty_direct = mod.AddType({{ValType::I64, ValType::I32}, {ValType::I32}});

    // Hooks run without leaving WASM. The suspending host import only follows when there is work for it.
    const u32 fn_direct = mod.ImportFunc(abi::kImportModule, "interpose_direct", ty_direct);
    const u32 fn_after = mod.ImportFunc(abi::kImportModule, "interpose_after", ty_interpose);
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
            cb.Call(fn_direct);
            cb.If();
            cb.LocalGet(0);
            cb.I32Const(static_cast<i32>(hook_id));
            cb.Call(fn_after);
            cb.End();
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
        {
            std::unique_lock lock(dispatch_mutex_);
            hook_to_slot_[hook_id] = slot;
            pc_to_slot_[synth_pc] = slot;
        }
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
    // Add all EGL / OpenGL ES / Desktop GL interpose hooks
    for (u32 i = 0; i < static_cast<u32>(interpose::kEglGlesSymbolNames.size()); ++i) {
        add_hook(abi::kHookEglGlesBase + i);
    }
    // Add all Vulkan interpose hooks
    for (u32 i = 0; i < static_cast<u32>(interpose::kVulkanSymbolNames.size()); ++i) {
        add_hook(abi::kHookVulkanBase + i);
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

    // Decode ELF DT_RELR (packed relative relocations used by FW 18-23.x Switch applets such as
    // qlaunch, swkbd, miiEdit) so hand-written assembly function pointers in GOT/.data.rel.ro
    // without .eh_frame entries (e.g. libjpeg-turbo NEON jsimd_ycc_*_convert_neon) are discovered.
    loader::LoadedModule parsed;
    std::string parse_err;
    if (loader::ParseNso(m.raw_nso_bytes, parsed, &parse_err)) {
        const auto& img = parsed.image;
        if (img.size() >= 8) {
            u32 mod0_off = 0;
            std::memcpy(&mod0_off, img.data() + 4, 4);
            if (static_cast<u64>(mod0_off) + sizeof(Mod0Header) <= img.size()) {
                Mod0Header mod0{};
                std::memcpy(&mod0, img.data() + mod0_off, sizeof(mod0));
                if (mod0.magic == kMod0Magic) {
                    const i64 dyn_signed = static_cast<i64>(mod0_off) + mod0.dynamic_offset;
                    if (dyn_signed >= 0 && static_cast<u64>(dyn_signed) + sizeof(Elf64Dyn) <= img.size()) {
                        u64 relr_off = 0;
                        u64 relr_sz = 0;
                        for (u64 pos = static_cast<u64>(dyn_signed), n = 0;
                             n < 2048 && pos + sizeof(Elf64Dyn) <= img.size();
                             pos += sizeof(Elf64Dyn), ++n) {
                            Elf64Dyn d{};
                            std::memcpy(&d, img.data() + pos, sizeof(d));
                            if (d.d_tag == kDtNull) break;
                            if (d.d_tag == 36) relr_off = d.d_val;       // DT_RELR
                            else if (d.d_tag == 35) relr_sz = d.d_val;   // DT_RELRSZ
                        }
                        if (relr_off != 0 && relr_sz >= 8 && relr_off + relr_sz <= img.size()) {
                            const u64 text_start = parsed.text_offset;
                            const u64 text_end = parsed.text_offset + parsed.text_size;
                            std::unordered_set<u64> seen;
                            auto record_loc = [&](u64 loc) {
                                if (loc + 8 <= img.size()) {
                                    u64 target = 0;
                                    std::memcpy(&target, img.data() + loc, 8);
                                    if (target >= text_start && target < text_end &&
                                        (target & 3ULL) == 0 && seen.insert(target).second) {
                                        opts.extra_entry_offsets.push_back(target);
                                    }
                                }
                            };
                            u64 where = 0;
                            for (u64 p = relr_off; p + 8 <= relr_off + relr_sz; p += 8) {
                                u64 entry = 0;
                                std::memcpy(&entry, img.data() + p, 8);
                                if ((entry & 1ULL) == 0) {
                                    where = entry;
                                    record_loc(where);
                                    where += 8;
                                } else {
                                    u64 bm = entry >> 1;
                                    for (u32 bit = 0; bit < 63; ++bit) {
                                        if ((bm & (1ULL << bit)) != 0) {
                                            record_loc(where + static_cast<u64>(bit) * 8);
                                        }
                                    }
                                    where += 63ULL * 8;
                                }
                            }
                        }
                    }
                }
            }
        }
        m.recompiled = recompiler::RecompileLoadedModule(parsed, opts);
        if (!m.recompiled.ok) {
            last_error_ = m.recompiled.error;
            return nullptr;
        }
        return &m;
    }

    m.recompiled = recompiler::RecompileNso(m.raw_nso_bytes, opts);
    if (!m.recompiled.ok) {
        last_error_ = m.recompiled.error;
        return nullptr;
    }
    return &m;
}

void WasmNxEmulator::RegisterDispatchSlot(VAddr guest_pc, u32 table_slot) {
    std::unique_lock lock(dispatch_mutex_);
    pc_to_slot_[guest_pc] = table_slot;
}

void WasmNxEmulator::UnregisterDispatchRange(VAddr start_va, VAddr end_va) {
    if (end_va <= start_va) return;
    std::unique_lock lock(dispatch_mutex_);
    for (auto it = pc_to_slot_.begin(); it != pc_to_slot_.end();) {
        if (it->first >= start_va && it->first < end_va) {
            it = pc_to_slot_.erase(it);
        } else {
            ++it;
        }
    }
    dispatch_gen_.fetch_add(1, std::memory_order_release);
}

u32 WasmNxEmulator::PendingDynamicModuleCount() const {
    std::lock_guard lock(dynamic_mod_mutex_);
    return static_cast<u32>(pending_dynamic_modules_.size());
}

u32 WasmNxEmulator::PendingUnloadedModuleCount() const {
    std::lock_guard lock(dynamic_mod_mutex_);
    return static_cast<u32>(pending_unloaded_modules_.size());
}

bool WasmNxEmulator::PopPendingDynamicModule(runtime::HorizonServices::DynamicNroModuleInfo& out) {
    std::lock_guard lock(dynamic_mod_mutex_);
    if (pending_dynamic_modules_.empty()) return false;
    out = std::move(pending_dynamic_modules_.front());
    pending_dynamic_modules_.pop_front();
    return true;
}

VAddr WasmNxEmulator::PopPendingUnloadedModule() {
    std::lock_guard lock(dynamic_mod_mutex_);
    if (pending_unloaded_modules_.empty()) return 0;
    const VAddr base_va = pending_unloaded_modules_.front();
    pending_unloaded_modules_.pop_front();
    return base_va;
}

bool WasmNxEmulator::ApplySystemSettingsJson(std::string_view json) {
    return services_.ApplySystemSettingsJson(json);
}

std::string WasmNxEmulator::ExportSystemSettingsJson() const {
    return services_.ExportSystemSettingsJson();
}

bool WasmNxEmulator::ConsumeSettingsDirty() {
    return services_.ConsumeSettingsDirty();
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
    const u64 count = svc_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    const bool trace = trace_.load(std::memory_order_relaxed);
    // Pure lock-free fast path for high-frequency read-only SVCs (GetCurrentProcessorNumber & GetSystemTick)
    if (!trace && (imm == 0x10u || imm == 0x1Eu)) {
        kernel_.DispatchSvc(ctx, imm);
        return;
    }
    std::unique_lock lock(svc_mutex_);
    if (trace && (imm != 0x0b || count <= 300) && count <= 1200) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "[svc#%llu t=%u] id=0x%02x x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx pc=0x%llx",
                      static_cast<unsigned long long>(count), ctx->thread_id, imm,
                      static_cast<unsigned long long>(ctx->x[0]),
                      static_cast<unsigned long long>(ctx->x[1]),
                      static_cast<unsigned long long>(ctx->x[2]),
                      static_cast<unsigned long long>(ctx->x[3]),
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
    if (auto* pausing = kernel_.TakePausingThread()) {
        // The thread may be running on another core, and may need this lock to reach its next yield point.
        lock.unlock();
        kernel_.WaitUntilStopped(pausing);
    }
}

i32 WasmNxEmulator::ResolvePc(VAddr pc) const {
    const u32 core = runtime::HorizonKernel::CurrentWorkerCoreId() & (kMaxCoreCaches - 1);
    const u64 gen = dispatch_gen_.load(std::memory_order_acquire);
    if (__builtin_expect(pc_cache_gen_[core] != gen, 0)) {
        for (auto& entry : pc_cache_[core]) {
            entry.pc = ~VAddr{0};
            entry.slot = 0;
        }
        pc_cache_gen_[core] = gen;
    }
    auto& cached = pc_cache_[core][(pc >> 2) & kPcCacheMask];
    if (__builtin_expect(cached.pc == pc, 1)) {
        return cached.slot;
    }
    std::shared_lock lock(dispatch_mutex_);
    auto it = pc_to_slot_.find(pc);
    if (it != pc_to_slot_.end()) {
        const i32 slot = static_cast<i32>(it->second);
        cached = {pc, slot};
        return slot;
    }
    // Check synthetic interpose PC range directly
    const u32 hook_id = gpu::NvnDispatcher::GuestPcToHookId(pc);
    if (hook_id != 0) {
        auto hit = hook_to_slot_.find(hook_id);
        if (hit != hook_to_slot_.end()) {
            const i32 slot = static_cast<i32>(hit->second);
            cached = {pc, slot};
            return slot;
        }
    }
    return 0;  // Slot 0 = fallback_block
}

bool WasmNxEmulator::InvokeNvn(abi::CpuContext& ctx, u32 hook_id) {
    switch (gpu_.CallScope(hook_id)) {
        case gpu::NvnCallScope::Stateless:
            return gpu_.Invoke(ctx, gpu_mem_cb_, hook_id);
        case gpu::NvnCallScope::Recording: {
            std::lock_guard record_lock(nvn_record_mutex_);
            return gpu_.Invoke(ctx, gpu_mem_cb_, hook_id);
        }
        case gpu::NvnCallScope::Shared: {
            std::lock_guard lock(nvn_mutex_);
            std::lock_guard record_lock(nvn_record_mutex_);
            return gpu_.Invoke(ctx, gpu_mem_cb_, hook_id);
        }
        case gpu::NvnCallScope::Queue: {
            std::unique_lock lock(nvn_mutex_);
            const bool ok = gpu_.Invoke(ctx, gpu_mem_cb_, hook_id);
            if (gpu_.Runtime().MustReplayNow()) FinishSubmits(lock);
            replay_work_.notify_one();
            return ok;
        }
        case gpu::NvnCallScope::Idle:
            break;
    }
    std::unique_lock lock(nvn_mutex_);
    FinishSubmits(lock);
    std::lock_guard record_lock(nvn_record_mutex_);
    return gpu_.Invoke(ctx, gpu_mem_cb_, hook_id);
}

void WasmNxEmulator::FinishSubmits(std::unique_lock<YieldingMutex>& lock) {
    gpu::NvnRuntime& runtime = gpu_.Runtime();
    while (runtime.HasPendingSubmits()) {
        if (runtime.IsReplaying()) {
            replay_done_.wait(lock);
            continue;
        }
        runtime.ReplayNextSubmit(gpu_mem_cb_);
        replay_done_.notify_all();
        if (on_replayed_) on_replayed_();
    }
}

void WasmNxEmulator::StartReplayThread(std::function<void()> on_replayed) {
    {
        std::lock_guard lock(nvn_mutex_);
        if (gpu_.Runtime().DefersSubmits()) return;
        on_replayed_ = std::move(on_replayed);
        gpu_.Runtime().DeferSubmits(nvn_mutex_);
    }
    // Detached because joining a thread that the browser has not started yet would hang the page.
    std::thread([this] { ReplayLoop(); }).detach();
}

void WasmNxEmulator::StopReplayThread() {
    std::unique_lock lock(nvn_mutex_);
    replay_stop_ = true;
    replay_work_.notify_all();
    replay_done_.wait(lock, [this] { return !replay_running_; });
}

void WasmNxEmulator::ReplayLoop() {
    std::unique_lock lock(nvn_mutex_);
    replay_running_ = !replay_stop_;
    while (!replay_stop_) {
        if (!gpu_.Runtime().HasPendingSubmits()) {
            replay_work_.wait(lock);
            continue;
        }
        try {
            FinishSubmits(lock);
        } catch (const std::exception& e) {
            kernel_.AppendLog(std::string("[GPU] Replaying a submit failed: ") + e.what());
        }
    }
    replay_running_ = false;
    replay_done_.notify_all();
}

void WasmNxEmulator::HandleInterpose(abi::CpuContext* ctx, u32 hook_id) {
    if (!ctx) return;
    if (hook_id == 0xFFFFu) return;  // Cooperative loop back-edge yield hook
    const u64 count = interpose_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    // Simulate AArch64 RET (PC = X30) so tail calls & dispatch loops resume at caller's LR
    ctx->pc = ctx->x[30];
    if (hook_id >= abi::kHookLibcBase && hook_id < abi::kHookLibcBase + 0x100u) {
        interpose::DispatchLibc(hook_id, *ctx, libc_mem_acc_);
        return;
    }
    if (hook_id == abi::kHookNvnBootstrapLoader ||
        (hook_id >= abi::kHookNvnBase && hook_id < abi::kHookNvnBase + 0x1000u)) {
        if (hook_id == abi::kHookNvnBootstrapLoader) {
            std::lock_guard lock(nvn_mutex_);
            const u32 zero = 0;
            for (VAddr priv_va : nvn_private0_vas_) {
                memory_.WriteBytes(priv_va, &zero, sizeof(zero));
            }
        }
        const u64 x0_in = ctx->x[0];
        const u64 x1_in = ctx->x[1];
        const bool ok = InvokeNvn(*ctx, hook_id);
        const bool traced = trace_.load(std::memory_order_relaxed) && count <= 6000;
        if (ok && !traced) return;
        const std::string_view name = gpu_.GetExportName(hook_id);
        if (!ok) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "[nvn] UNHANDLED hook_id=0x%x (%.*s) x0=0x%llx x1=0x%llx",
                          hook_id, static_cast<int>(name.size()), name.data(),
                          static_cast<unsigned long long>(x0_in), static_cast<unsigned long long>(x1_in));
            kernel_.AppendLog(buf);
            ctx->x[0] = 0;
        } else {
            if (name != "nvnDeviceGetProcAddress") {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "[nvn#%llu t=%u] %.*s (0x%x) x0=0x%llx x1=0x%llx -> ret=0x%llx",
                              static_cast<unsigned long long>(count),
                              ctx->thread_id,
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
                              static_cast<unsigned long long>(count), sym.c_str());
                kernel_.AppendLog(buf);
            }
        }
        return;
    }
    if (hook_id >= abi::kHookEglGlesBase && hook_id < abi::kHookEglGlesBase + 0x1000u) {
        std::lock_guard lock(nvn_mutex_);
        if (!gl_vk_scratch_mapped_) {
            constexpr u64 kScratchSize = 2ULL * 1024 * 1024;
            constexpr VAddr kScratchVa = abi::kAliasRegionBase + abi::kAliasRegionSize - kScratchSize;
            if (memory_.MapPages(kScratchVa, kScratchSize, runtime::MemoryState::Normal,
                                 runtime::MemoryPermission::ReadWrite).IsSuccess()) {
                gles_.SetGuestScratchArena(kScratchVa, kScratchSize);
                vk_.SetGuestScratchArena(kScratchVa, kScratchSize);
            }
            gl_vk_scratch_mapped_ = true;
        }
        if (!gles_.Dispatch(*ctx, gpu_mem_cb_, hook_id)) {
            const std::string_view name = interpose::GetEglGlesSymbolName(hook_id);
            char buf[128];
            std::snprintf(buf, sizeof(buf), "[gles] UNHANDLED hook_id=0x%x (%.*s)",
                          hook_id, static_cast<int>(name.size()), name.data());
            kernel_.AppendLog(buf);
            ctx->x[0] = 0;
        }
        return;
    }
    if (hook_id >= abi::kHookVulkanBase && hook_id < abi::kHookVulkanBase + 0x1000u) {
        std::lock_guard lock(nvn_mutex_);
        if (!gl_vk_scratch_mapped_) {
            constexpr u64 kScratchSize = 2ULL * 1024 * 1024;
            constexpr VAddr kScratchVa = abi::kAliasRegionBase + abi::kAliasRegionSize - kScratchSize;
            if (memory_.MapPages(kScratchVa, kScratchSize, runtime::MemoryState::Normal,
                                 runtime::MemoryPermission::ReadWrite).IsSuccess()) {
                gles_.SetGuestScratchArena(kScratchVa, kScratchSize);
                vk_.SetGuestScratchArena(kScratchVa, kScratchSize);
            }
            gl_vk_scratch_mapped_ = true;
        }
        if (!vk_.Dispatch(*ctx, gpu_mem_cb_, hook_id)) {
            const std::string_view name = interpose::GetVulkanSymbolName(hook_id);
            char buf[128];
            std::snprintf(buf, sizeof(buf), "[vk] UNHANDLED hook_id=0x%x (%.*s)",
                          hook_id, static_cast<int>(name.size()), name.data());
            kernel_.AppendLog(buf);
            ctx->x[0] = 0;
        }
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
