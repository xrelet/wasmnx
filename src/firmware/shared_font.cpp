#include "firmware/shared_font.hpp"

#include <algorithm>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace wasmnx::firmware {

namespace {

u32 LoadLE32(const u8* p) {
    u32 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void StoreLE32(u8* p, u32 v) {
    std::memcpy(p, &v, sizeof(v));
}

u64 LoadLE64(const u8* p) {
    u64 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void StoreLE64(u8* p, u64 v) {
    std::memcpy(p, &v, sizeof(v));
}

constexpr u32 ByteSwap32(u32 v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8)  |
           ((v & 0x00FF0000u) >> 8)  |
           ((v & 0xFF000000u) >> 24);
}

// High-throughput BFTTF XOR decode loop:
// - WASM64 SIMD128: 64-byte unrolled v128 XOR loop + 16-byte tail
// - Native x86_64/arm64: 32-byte unrolled u64 XOR loop (auto-vectorizes to AVX2/NEON)
void XorBfttfPayload(const u8* __restrict src, u8* __restrict dst, std::size_t len, u32 key) {
    std::size_t i = 0;

#if defined(__wasm_simd128__)
    const v128_t vkey = wasm_i32x4_splat(static_cast<i32>(key));
    for (; i + 64 <= len; i += 64) {
        v128_t a = wasm_v128_xor(wasm_v128_load(src + i + 0),  vkey);
        v128_t b = wasm_v128_xor(wasm_v128_load(src + i + 16), vkey);
        v128_t c = wasm_v128_xor(wasm_v128_load(src + i + 32), vkey);
        v128_t d = wasm_v128_xor(wasm_v128_load(src + i + 48), vkey);
        wasm_v128_store(dst + i + 0,  a);
        wasm_v128_store(dst + i + 16, b);
        wasm_v128_store(dst + i + 32, c);
        wasm_v128_store(dst + i + 48, d);
    }
    for (; i + 16 <= len; i += 16) {
        wasm_v128_store(dst + i, wasm_v128_xor(wasm_v128_load(src + i), vkey));
    }
#endif

    const u64 key64 = static_cast<u64>(key) | (static_cast<u64>(key) << 32);
    for (; i + 32 <= len; i += 32) {
        StoreLE64(dst + i + 0,  LoadLE64(src + i + 0)  ^ key64);
        StoreLE64(dst + i + 8,  LoadLE64(src + i + 8)  ^ key64);
        StoreLE64(dst + i + 16, LoadLE64(src + i + 16) ^ key64);
        StoreLE64(dst + i + 24, LoadLE64(src + i + 24) ^ key64);
    }
    for (; i + 8 <= len; i += 8) {
        StoreLE64(dst + i, LoadLE64(src + i) ^ key64);
    }
    for (; i + 4 <= len; i += 4) {
        StoreLE32(dst + i, LoadLE32(src + i) ^ key);
    }

    const u8 key_bytes[4] = {
        static_cast<u8>(key & 0xFFu),
        static_cast<u8>((key >> 8) & 0xFFu),
        static_cast<u8>((key >> 16) & 0xFFu),
        static_cast<u8>((key >> 24) & 0xFFu),
    };
    for (; i < len; ++i) {
        dst[i] = src[i] ^ key_bytes[i & 3u];
    }
}

constexpr std::array<u32, 3> kKnownBfttfKeys = {
    SharedFontPacker::kBfttfKeySwitchV1,  // 0x06186249 (Switch primary key)
    SharedFontPacker::kBfttfKeySwitchV2,  // 0x028501A6 (Switch secondary key)
    0x6F21724Fu,                          // LE form of legacy 0x4F72216F
};

constexpr std::array<SharedFontType, SharedFontPacker::kFontCount> kDefaultPriority = {
    SharedFontType::NintendoExtension2,
    SharedFontType::NintendoExtension,
    SharedFontType::Standard,
    SharedFontType::ExtendedChineseSimplified,
    SharedFontType::ChineseSimplified,
    SharedFontType::ChineseTraditional,
    SharedFontType::Korean,
};

constexpr std::array<SharedFontType, SharedFontPacker::kFontCount> kChineseSimplePriority = {
    SharedFontType::NintendoExtension2,
    SharedFontType::NintendoExtension,
    SharedFontType::ExtendedChineseSimplified,
    SharedFontType::ChineseSimplified,
    SharedFontType::ChineseTraditional,
    SharedFontType::Korean,
    SharedFontType::Standard,
};

constexpr std::array<SharedFontType, SharedFontPacker::kFontCount> kChineseTraditionalPriority = {
    SharedFontType::NintendoExtension2,
    SharedFontType::NintendoExtension,
    SharedFontType::ChineseTraditional,
    SharedFontType::ExtendedChineseSimplified,
    SharedFontType::ChineseSimplified,
    SharedFontType::Korean,
    SharedFontType::Standard,
};

constexpr std::array<SharedFontType, SharedFontPacker::kFontCount> kKoreanPriority = {
    SharedFontType::NintendoExtension2,
    SharedFontType::NintendoExtension,
    SharedFontType::Korean,
    SharedFontType::ExtendedChineseSimplified,
    SharedFontType::ChineseSimplified,
    SharedFontType::ChineseTraditional,
    SharedFontType::Standard,
};

}  // namespace

const char* SharedFontPacker::FontTypeName(SharedFontType type) {
    switch (type) {
        case SharedFontType::Standard:                  return "FontStandard";
        case SharedFontType::ChineseSimplified:         return "FontChineseSimplified";
        case SharedFontType::ExtendedChineseSimplified: return "FontExtendedChineseSimplified";
        case SharedFontType::ChineseTraditional:        return "FontChineseTraditional";
        case SharedFontType::Korean:                    return "FontKorean";
        case SharedFontType::NintendoExtension:         return "FontNintendoExtension";
        case SharedFontType::NintendoExtension2:        return "FontNintendoExtension2";
        default:                                        return "Unknown";
    }
}

bool SharedFontPacker::IsValidTrueTypeMagic(std::span<const u8> ttf) {
    if (ttf.size() < 4) return false;
    const bool is_ttf  = (ttf[0] == 0x00 && ttf[1] == 0x01 && ttf[2] == 0x00 && ttf[3] == 0x00);
    const bool is_otto = (ttf[0] == 'O'  && ttf[1] == 'T'  && ttf[2] == 'T'  && ttf[3] == 'O');
    const bool is_true = (ttf[0] == 't'  && ttf[1] == 'r'  && ttf[2] == 'u'  && ttf[3] == 'e');
    const bool is_ttcf = (ttf[0] == 't'  && ttf[1] == 't'  && ttf[2] == 'c'  && ttf[3] == 'f');
    return is_ttf || is_otto || is_true || is_ttcf;
}

bool SharedFontPacker::DecodeBfttf(std::span<const u8> bfttf, std::vector<u8>& out_ttf,
                                   u32* out_used_key, u32* out_raw_size_word) {
    out_ttf.clear();
    if (bfttf.size() < kBfttfHeaderSize + 4) return false;

    const u32 magic = LoadLE32(bfttf.data());
    const u32 raw_size_word = LoadLE32(bfttf.data() + 4);

    if (magic == kBfttfDecodedMagic) {
        out_ttf.assign(bfttf.begin() + kBfttfHeaderSize, bfttf.end());
        if (!IsValidTrueTypeMagic(out_ttf)) {
            out_ttf.clear();
            return false;
        }
        if (out_used_key) *out_used_key = 0;
        if (out_raw_size_word) *out_raw_size_word = raw_size_word;
        return true;
    }

    bool matched = false;
    u32 key = 0;
    for (u32 candidate : kKnownBfttfKeys) {
        if ((magic ^ candidate) == kBfttfDecodedMagic) {
            key = candidate;
            matched = true;
            break;
        }
    }
    if (!matched) {
        // Derive BFTTF XOR key dynamically (supports any firmware revision key, validated by TTF magic below).
        key = magic ^ kBfttfDecodedMagic;
    }

    // Header bytes [4..7] store the decoded TTF size in big-endian, XORed with the key.
    const u32 decoded_size = ByteSwap32(raw_size_word ^ key);
    const std::size_t max_payload = bfttf.size() - kBfttfHeaderSize;
    if (decoded_size < 4 || decoded_size > bfttf.size()) {
        return false;
    }

    const std::size_t ttf_size = std::min<std::size_t>(decoded_size, max_payload);
    out_ttf.resize(ttf_size);

    XorBfttfPayload(bfttf.data() + kBfttfHeaderSize, out_ttf.data(), ttf_size, key);

    if (!IsValidTrueTypeMagic(out_ttf)) {
        out_ttf.clear();
        return false;
    }

    if (out_used_key) *out_used_key = key;
    if (out_raw_size_word) *out_raw_size_word = raw_size_word;
    return true;
}

void SharedFontPacker::Reset() {
    staged_ = {};
    entries_ = {};
    for (std::size_t i = 0; i < kFontCount; ++i) {
        entries_[i].type = static_cast<SharedFontType>(i);
    }
    shared_memory_.clear();
    used_bytes_ = 0;
    packed_ = false;
}

bool SharedFontPacker::AddBfttfFont(SharedFontType type, std::span<const u8> bfttf,
                                    u64 source_program_id, std::string filename) {
    const std::size_t idx = static_cast<std::size_t>(type);
    if (idx >= kFontCount) return false;

    std::vector<u8> decoded;
    u32 key = 0;
    u32 raw_size_word = 0;
    if (!DecodeBfttf(bfttf, decoded, &key, &raw_size_word)) {
        return false;
    }

    StagedFont& sf = staged_[idx];
    sf.present = true;
    sf.source_program_id = source_program_id;
    sf.filename = std::move(filename);
    sf.xor_key = key;
    sf.raw_size_word = raw_size_word;
    sf.ttf_data = std::move(decoded);
    packed_ = false;
    return true;
}

bool SharedFontPacker::Pack(bool release_staged) {
    shared_memory_.assign(kSharedMemorySize, 0);
    entries_ = {};
    used_bytes_ = 0;
    packed_ = false;

    std::size_t offset = 0;
    for (std::size_t i = 0; i < kFontCount; ++i) {
        entries_[i].type = static_cast<SharedFontType>(i);
        const StagedFont& sf = staged_[i];
        if (!sf.present) continue;

        const std::size_t ttf_size = sf.ttf_data.size();
        const std::size_t padded_payload = (ttf_size + 3u) & ~std::size_t{3};
        const std::size_t block_size = kBfttfHeaderSize + padded_payload;
        if (offset + block_size > kSharedMemorySize) {
            return false;
        }

        // Write Horizon pl:u in-place decoded BFTTF header (magic = 0x18029A7F, encrypted size word).
        StoreLE32(shared_memory_.data() + offset, kBfttfDecodedMagic);
        u32 size_word = sf.raw_size_word;
        if (size_word == 0) {
            const u32 key = sf.xor_key != 0 ? sf.xor_key : kBfttfKeySwitchV1;
            size_word = ByteSwap32(static_cast<u32>(ttf_size)) ^ key;
        }
        StoreLE32(shared_memory_.data() + offset + 4, size_word);

        std::memcpy(shared_memory_.data() + offset + kBfttfHeaderSize, sf.ttf_data.data(), ttf_size);

        SharedFontEntry& entry = entries_[i];
        entry.type = static_cast<SharedFontType>(i);
        entry.source_program_id = sf.source_program_id;
        entry.filename = sf.filename;
        entry.header_offset = static_cast<u32>(offset);
        entry.shared_memory_offset = static_cast<u32>(offset + kBfttfHeaderSize);
        entry.size = static_cast<u32>(ttf_size);
        entry.xor_key = sf.xor_key;
        entry.loaded = true;

        offset += block_size;
    }

    used_bytes_ = offset;
    packed_ = true;
    if (release_staged) {
        for (auto& sf : staged_) {
            std::vector<u8>().swap(sf.ttf_data);
            sf.present = false;
        }
    }
    return true;
}

std::size_t SharedFontPacker::LoadedCount() const {
    std::size_t n = 0;
    for (const auto& e : entries_) {
        if (e.loaded) ++n;
    }
    return n;
}

std::span<const u8> SharedFontPacker::GetFontData(SharedFontType type) const {
    const std::size_t idx = static_cast<std::size_t>(type);
    if (!packed_ || idx >= kFontCount) return {};
    const SharedFontEntry& e = entries_[idx];
    if (!e.loaded) return {};
    if (static_cast<std::size_t>(e.shared_memory_offset) + e.size > shared_memory_.size()) {
        return {};
    }
    return std::span<const u8>(shared_memory_.data() + e.shared_memory_offset, e.size);
}

bool SharedFontPacker::GetFontsInOrderOfPriority(std::string_view language_code,
                                                 std::array<u32, kFontCount>& out_types,
                                                 std::array<u32, kFontCount>& out_offsets,
                                                 std::array<u32, kFontCount>& out_sizes,
                                                 u32& out_count) const {
    out_count = 0;
    out_types.fill(0);
    out_offsets.fill(0);
    out_sizes.fill(0);

    if (auto nul = language_code.find('\0'); nul != std::string_view::npos) {
        language_code = language_code.substr(0, nul);
    }

    const auto& priority = [&]() -> const std::array<SharedFontType, kFontCount>& {
        if (language_code == "zh-CN" || language_code == "zh-Hans") return kChineseSimplePriority;
        if (language_code == "zh-TW" || language_code == "zh-Hant") return kChineseTraditionalPriority;
        if (language_code == "ko") return kKoreanPriority;
        return kDefaultPriority;
    }();

    for (std::size_t i = 0; i < kFontCount; ++i) {
        const SharedFontEntry& e = entries_[static_cast<std::size_t>(priority[i])];
        if (!e.loaded) return false;
    }

    for (std::size_t i = 0; i < kFontCount; ++i) {
        const SharedFontEntry& e = entries_[static_cast<std::size_t>(priority[i])];
        out_types[i] = static_cast<u32>(priority[i]);
        out_offsets[i] = e.shared_memory_offset;
        out_sizes[i] = e.size;
    }
    out_count = static_cast<u32>(kFontCount);
    return true;
}

}  // namespace wasmnx::firmware
