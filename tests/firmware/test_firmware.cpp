#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "firmware/firmware.hpp"
#include "firmware/shared_font.hpp"
#include "firmware/timezone.hpp"
#include "firmware/zip_reader.hpp"
#include "runtime/fs/keystore.hpp"
#include "runtime/fs/romfs.hpp"

#ifdef WASMNX_FIRMWARE_TEST_HAS_RECOMPILER
#include "common/abi.hpp"
#include "loader/nso.hpp"
#include "recompiler/recompiler.hpp"
#endif

using namespace wasmnx;
using namespace wasmnx::firmware;

namespace {

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) CheckImpl((expr), #expr, __LINE__)

void AppendLE16(std::vector<u8>& buf, u16 v) {
    buf.push_back(static_cast<u8>(v & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 8) & 0xFFu));
}

void AppendLE32(std::vector<u8>& buf, u32 v) {
    buf.push_back(static_cast<u8>(v & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 24) & 0xFFu));
}

void AppendBE32(std::vector<u8>& buf, u32 v) {
    buf.push_back(static_cast<u8>((v >> 24) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<u8>(v & 0xFFu));
}

void AppendBE64(std::vector<u8>& buf, i64 sv) {
    u64 v = static_cast<u64>(sv);
    for (int i = 7; i >= 0; --i) {
        buf.push_back(static_cast<u8>((v >> (i * 8)) & 0xFFu));
    }
}

struct SyntheticZipEntry {
    std::string name;
    u16 method = 0;
    std::vector<u8> compressed;
    std::vector<u8> uncompressed;
};

std::vector<u8> BuildSyntheticZip(const std::vector<SyntheticZipEntry>& items) {
    std::vector<u8> zip;
    std::vector<u32> offsets;
    offsets.reserve(items.size());

    for (const auto& item : items) {
        offsets.push_back(static_cast<u32>(zip.size()));
        u32 crc = ComputeCrc32(item.uncompressed);
        AppendLE32(zip, 0x04034B50u);
        AppendLE16(zip, 20);
        AppendLE16(zip, 0);
        AppendLE16(zip, item.method);
        AppendLE16(zip, 0);
        AppendLE16(zip, 0);
        AppendLE32(zip, crc);
        AppendLE32(zip, static_cast<u32>(item.compressed.size()));
        AppendLE32(zip, static_cast<u32>(item.uncompressed.size()));
        AppendLE16(zip, static_cast<u16>(item.name.size()));
        AppendLE16(zip, 0);
        zip.insert(zip.end(), item.name.begin(), item.name.end());
        zip.insert(zip.end(), item.compressed.begin(), item.compressed.end());
    }

    u32 cd_offset = static_cast<u32>(zip.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        u32 crc = ComputeCrc32(item.uncompressed);
        AppendLE32(zip, 0x02014B50u);
        AppendLE16(zip, 20);
        AppendLE16(zip, 20);
        AppendLE16(zip, 0);
        AppendLE16(zip, item.method);
        AppendLE16(zip, 0);
        AppendLE16(zip, 0);
        AppendLE32(zip, crc);
        AppendLE32(zip, static_cast<u32>(item.compressed.size()));
        AppendLE32(zip, static_cast<u32>(item.uncompressed.size()));
        AppendLE16(zip, static_cast<u16>(item.name.size()));
        AppendLE16(zip, 0);
        AppendLE16(zip, 0);
        AppendLE16(zip, 0);
        AppendLE16(zip, 0);
        AppendLE32(zip, 0);
        AppendLE32(zip, offsets[i]);
        zip.insert(zip.end(), item.name.begin(), item.name.end());
    }
    u32 cd_size = static_cast<u32>(zip.size()) - cd_offset;

    AppendLE32(zip, 0x06054B50u);
    AppendLE16(zip, 0);
    AppendLE16(zip, 0);
    AppendLE16(zip, static_cast<u16>(items.size()));
    AppendLE16(zip, static_cast<u16>(items.size()));
    AppendLE32(zip, cd_size);
    AppendLE32(zip, cd_offset);
    AppendLE16(zip, 0);
    return zip;
}

std::vector<u8> EncodeSyntheticBfttf(std::span<const u8> ttf, u32 key_le) {
    auto bswap32 = [](u32 v) {
        return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
               ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
    };
    const std::size_t padded = (ttf.size() + 3u) & ~std::size_t{3};
    std::vector<u8> out(8 + padded, 0);
    u32 enc_magic = SharedFontPacker::kBfttfDecodedMagic ^ key_le;
    u32 enc_size  = bswap32(static_cast<u32>(ttf.size())) ^ key_le;
    std::memcpy(out.data() + 0, &enc_magic, 4);
    std::memcpy(out.data() + 4, &enc_size, 4);
    std::memcpy(out.data() + 8, ttf.data(), ttf.size());
    for (std::size_t i = 0; i < padded; i += 4) {
        u32 w = 0;
        std::memcpy(&w, out.data() + 8 + i, 4);
        w ^= key_le;
        std::memcpy(out.data() + 8 + i, &w, 4);
    }
    return out;
}

void TestCrc32AndInflateAndZip() {
    // 1. Standard IEEE CRC-32 check vector: "123456789" -> 0xCBF43926
    const char* check_str = "123456789";
    CHECK(ComputeCrc32(std::span<const u8>(reinterpret_cast<const u8*>(check_str), 9)) == 0xCBF43926u);
    CHECK(ComputeCrc32({}) == 0x00000000u);

    // 2. Stored DEFLATE block (btype=0)
    {
        const std::string payload = "StoredBlockPayload-WasmNX";
        std::vector<u8> raw;
        raw.push_back(0x01);  // bfinal=1, btype=0
        AppendLE16(raw, static_cast<u16>(payload.size()));
        AppendLE16(raw, static_cast<u16>(~payload.size()));
        raw.insert(raw.end(), payload.begin(), payload.end());

        std::vector<u8> out;
        CHECK(InflateRaw(raw, out, payload.size()));
        CHECK(out.size() == payload.size());
        CHECK(std::memcmp(out.data(), payload.data(), payload.size()) == 0);
    }

    // 3. Fixed Huffman DEFLATE block (btype=1, real zlib stream)
    static constexpr u8 kFixedComp[] = {
        0xF3, 0x48, 0xCD, 0xC9, 0xC9, 0x57, 0x08, 0x4F, 0x2C, 0xCE, 0xF5, 0x8B, 0x50,
        0x70, 0x49, 0x4D, 0xCB, 0x49, 0x2C, 0x49, 0x55, 0x54, 0x70, 0xC4, 0x02, 0x14,
        0x0C, 0x0C, 0x8D, 0x8C, 0x4D, 0x4C, 0xCD, 0xCC, 0x2D, 0x2C, 0x01
    };
    const std::string fixed_expected = "Hello WasmNX Deflate! AAAAAAAAAAAAAAAAAAAA 0123456789";
    {
        std::vector<u8> out;
        CHECK(InflateRaw(kFixedComp, out, fixed_expected.size()));
        CHECK(out.size() == fixed_expected.size());
        CHECK(std::memcmp(out.data(), fixed_expected.data(), fixed_expected.size()) == 0);
        CHECK(ComputeCrc32(out) == 0xD52B04B6u);
    }

    // 4. Dynamic Huffman DEFLATE block (btype=2, real zlib stream with RLE + matches + >10-bit codes)
    static constexpr u8 kDynComp[] = {
        0xB5, 0x51, 0xCB, 0x42, 0x1C, 0x31, 0x0C, 0xFB, 0xA5, 0xBE, 0x29, 0x57, 0x16, 0x76, 0x97, 0x85,
        0x0E, 0xCC, 0x14, 0xB8, 0x4B, 0x56, 0x92, 0xC9, 0xE3, 0xFF, 0xCF, 0x55, 0xB6, 0xBF, 0xD0, 0xCE,
        0x21, 0xE3, 0xC4, 0x96, 0x2D, 0xC9, 0x24, 0x2A, 0x1E, 0xA5, 0x86, 0x03, 0x7A, 0x04, 0xC7, 0x20,
        0x82, 0x52, 0x0F, 0xE0, 0x98, 0x05, 0x8C, 0x92, 0x94, 0x45, 0x10, 0x48, 0xC8, 0x40, 0x3C, 0x8B,
        0x0C, 0xAD, 0x3E, 0xF7, 0x80, 0x4F, 0xA3, 0x24, 0xA8, 0x62, 0xA9, 0x11, 0x39, 0xCE, 0x9A, 0xAF,
        0x8A, 0xEE, 0xCC, 0x0C, 0xDC, 0x6A, 0x40, 0x23, 0xDA, 0xE0, 0x21, 0x5A, 0x5E, 0x41, 0xED, 0x6C,
        0x6A, 0xE2, 0x13, 0x86, 0x2F, 0xA4, 0x52, 0x4A, 0x0F, 0x57, 0x4C, 0x44, 0xAA, 0x72, 0x73, 0xCF,
        0x72, 0x77, 0x25, 0xF7, 0x75, 0xD6, 0x15, 0x8C, 0x8E, 0x8B, 0x13, 0xA5, 0x22, 0x1C, 0x02, 0x59,
        0xE1, 0x67, 0x83, 0x1D, 0xBE, 0xBD, 0x80, 0x81, 0xD0, 0x03, 0x8B, 0xF0, 0xEA, 0x97, 0xF0, 0xED,
        0x1D, 0xEA, 0xED, 0x1A, 0xAF, 0xEE, 0x17, 0x83, 0x97, 0x2D, 0xAE, 0x3A, 0x4C, 0xC8, 0xB2, 0x0C,
        0xF1, 0xBF, 0xF6, 0x82, 0x4A, 0x6E, 0x56, 0x17, 0x5C, 0x03, 0xCD, 0xBF, 0x38, 0x78, 0xEE, 0x49,
        0xDD, 0x32, 0x20, 0xE3, 0xC8, 0x57, 0xBB, 0x53, 0x14, 0x89, 0x7A, 0x27, 0xF6, 0xCC, 0x36, 0x76,
        0x53, 0xA9, 0x3C, 0x75, 0x4C, 0x0E, 0x23, 0xE6, 0x78, 0x33, 0xAD, 0xC4, 0xC9, 0x77, 0x4C, 0x7A,
        0xB6, 0x68, 0x39, 0xDA, 0x82, 0xE5, 0x03, 0xF7, 0x6F, 0x85, 0xF8, 0x10, 0xA2, 0x74, 0x17, 0xB1,
        0xCC, 0xE4, 0x2F, 0x4E, 0xC6, 0x93, 0x1E, 0xE3, 0x3E, 0x12, 0xCA, 0x6A, 0x3D, 0xE2, 0xB2, 0x07,
        0xD3, 0x94, 0xE5, 0x01, 0xB6, 0xDB, 0x46, 0xA1, 0xEE, 0xD4, 0x65, 0xB7, 0x8C, 0xF0, 0x9E, 0x6C,
        0x73, 0xFC, 0xC5, 0x95, 0x62, 0xEC, 0xD0, 0x93, 0xE9, 0x0D, 0xA9, 0x4E, 0x23, 0x22, 0x57, 0x5B,
        0x78, 0xE2, 0x9D, 0xCE, 0x9E, 0x64, 0x80, 0x15, 0x58, 0x6E, 0x8F, 0x05, 0x93, 0x20, 0xB6, 0x83,
        0x89, 0x2D, 0x59, 0xC9, 0x1D, 0xDC, 0x3F, 0xBC, 0xCE, 0x59, 0x30, 0xE6, 0x64, 0xEC, 0x8A, 0x9A,
        0xCC, 0x6F, 0x5D, 0x9C, 0x61, 0x64, 0x9D, 0x9D, 0x6A, 0x0E, 0x1F, 0x0D, 0x1E, 0x2E, 0x60, 0x57,
        0xB9, 0x7B, 0x69, 0x75, 0xDF, 0xF2, 0xD1, 0x7B, 0x3D, 0xE3, 0xB7, 0x5D, 0x9C, 0xAB, 0xE2, 0xE6,
        0x51, 0x9D, 0x23, 0x19, 0x66, 0x36, 0x56, 0x37, 0x19, 0x1E, 0x3E, 0x7F, 0xF9, 0xFA, 0xED, 0xFB,
        0x8F, 0x9B, 0x9F, 0xB7, 0x9F, 0xFE, 0x5F, 0xB4, 0xFE, 0xE3, 0xEF, 0x0F,
    };
    std::vector<u8> dyn_expected;
    u32 state = 0x13579BDFu;
    for (int i = 0; i < 600; ++i) {
        state = (state * 1103515245u + 12345u) & 0x7FFFFFFFu;
        u32 r = (state >> 16) & 0xFFu;
        if (r < 180) dyn_expected.push_back(static_cast<u8>('a' + (r % 4)));
        else if (r < 235) dyn_expected.push_back(static_cast<u8>('e' + (r % 8)));
        else dyn_expected.push_back(static_cast<u8>('A' + (r % 26)));
    }
    for (int i = 0; i < 10; ++i) {
        const char* s = "1234567890";
        dyn_expected.insert(dyn_expected.end(), s, s + 10);
    }
    dyn_expected.insert(dyn_expected.end(), 80, static_cast<u8>('Q'));

    {
        std::vector<u8> out;
        CHECK(InflateRaw(kDynComp, out, 0));  // Also verify auto-growth without expected_size
        CHECK(out == dyn_expected);
        CHECK(ComputeCrc32(out) == 0x988E3548u);
    }

    // 5. Full in-memory ZIP reader with Stored + Fixed Deflate + Dynamic Deflate entries
    std::vector<u8> stored_bytes(fixed_expected.begin(), fixed_expected.end());
    std::vector<SyntheticZipEntry> zip_items = {
        {"stored.bin", ZipReader::kMethodStored, stored_bytes, stored_bytes},
        {"fixed.txt", ZipReader::kMethodDeflate,
         std::vector<u8>(std::begin(kFixedComp), std::end(kFixedComp)), stored_bytes},
        {"dynamic.bin", ZipReader::kMethodDeflate,
         std::vector<u8>(std::begin(kDynComp), std::end(kDynComp)), dyn_expected},
    };
    std::vector<u8> zip_buf = BuildSyntheticZip(zip_items);

    ZipReader reader;
    CHECK(reader.Open(zip_buf));
    CHECK(reader.IsOpen());
    CHECK(reader.Entries().size() == 3);

    const ZipEntry* e_stored = reader.FindEntry("stored.bin");
    const ZipEntry* e_fixed  = reader.FindEntry("fixed.txt");
    const ZipEntry* e_dyn    = reader.FindEntry("dynamic.bin");
    CHECK(e_stored != nullptr && e_fixed != nullptr && e_dyn != nullptr);

    if (e_stored && e_fixed && e_dyn) {
        std::vector<u8> out_s, out_f, out_d;
        CHECK(reader.ExtractEntry(*e_stored, out_s) && out_s == stored_bytes);
        CHECK(reader.ExtractEntry(*e_fixed, out_f) && out_f == stored_bytes);
        CHECK(reader.ExtractEntry(*e_dyn, out_d) && out_d == dyn_expected);

        auto st_s = reader.OpenEntryStorage(*e_stored);
        auto st_d = reader.OpenEntryStorage(*e_dyn);
        CHECK(st_s != nullptr && st_s->ReadAll() == stored_bytes);
        CHECK(st_d != nullptr && st_d->ReadAll() == dyn_expected);

        // Verify fast prefix extraction (used for Deflate NCA header peeking)
        std::vector<u8> pref_s, pref_d;
        CHECK(reader.ExtractEntryPrefix(*e_stored, 16, pref_s));
        CHECK(pref_s.size() == 16 && std::memcmp(pref_s.data(), stored_bytes.data(), 16) == 0);
        CHECK(reader.ExtractEntryPrefix(*e_dyn, 64, pref_d));
        CHECK(pref_d.size() == 64 && std::memcmp(pref_d.data(), dyn_expected.data(), 64) == 0);
    }
}

void TestSyntheticSharedFontPacker() {
    SharedFontPacker packer;
    packer.Reset();

    // Exercise 64-byte SIMD128 unrolled loop + 16-byte + 8-byte + 4-byte + odd-byte tail across both keys
    for (u32 i = 0; i < SharedFontPacker::kFontCount; ++i) {
        std::size_t sz = 256 + i * 73 + (i % 4);
        std::vector<u8> ttf(sz);
        if (i % 2 == 0) {
            ttf[0] = 0x00; ttf[1] = 0x01; ttf[2] = 0x00; ttf[3] = 0x00;
        } else {
            ttf[0] = 'O'; ttf[1] = 'T'; ttf[2] = 'T'; ttf[3] = 'O';
        }
        for (std::size_t k = 4; k < sz; ++k) {
            ttf[k] = static_cast<u8>((k * 37 + i * 13) & 0xFFu);
        }

        u32 key = (i % 2 == 0) ? SharedFontPacker::kBfttfKeySwitchV1 : SharedFontPacker::kBfttfKeySwitchV2;
        auto bfttf = EncodeSyntheticBfttf(ttf, key);
        auto ft = static_cast<SharedFontType>(i);
        CHECK(packer.AddBfttfFont(ft, bfttf, 0x0100000000000810ULL + i, "synthetic.bfttf"));
    }

    CHECK(packer.Pack());
    CHECK(packer.HasAllFonts());
    CHECK(packer.SharedMemory().size() == SharedFontPacker::kSharedMemorySize);

    for (u32 i = 0; i < SharedFontPacker::kFontCount; ++i) {
        auto ft = static_cast<SharedFontType>(i);
        const auto& e = packer.Entry(ft);
        CHECK(e.loaded);
        CHECK(e.shared_memory_offset == e.header_offset + 8);
        u32 magic = 0;
        std::memcpy(&magic, packer.SharedMemory().data() + e.header_offset, 4);
        CHECK(magic == SharedFontPacker::kBfttfDecodedMagic);
        auto data = packer.GetFontData(ft);
        CHECK(data.size() == e.size);
        CHECK(SharedFontPacker::IsValidTrueTypeMagic(data));
    }

    std::array<u32, SharedFontPacker::kFontCount> types{}, offsets{}, sizes{};
    u32 count = 0;
    CHECK(packer.GetFontsInOrderOfPriority("zh-CN", types, offsets, sizes, count));
    CHECK(count == SharedFontPacker::kFontCount);
    CHECK(types[0] == static_cast<u32>(SharedFontType::NintendoExtension2));
    CHECK(types[1] == static_cast<u32>(SharedFontType::NintendoExtension));
    CHECK(types[2] == static_cast<u32>(SharedFontType::ExtendedChineseSimplified));
    CHECK(packer.GetFontsInOrderOfPriority("ko", types, offsets, sizes, count));
    CHECK(types[2] == static_cast<u32>(SharedFontType::Korean));
}

void TestSyntheticTimeZones() {
    // 1. Horizon single-block TZif2 UTC binary
    static constexpr u8 kFallbackUtc[] = {
        0x54, 0x5A, 0x69, 0x66, 0x32, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x55, 0x54, 0x43, 0x00, 0x0A, 0x55, 0x54, 0x43, 0x30, 0x0A,
    };
    auto rule_box = std::make_unique<TimeZoneRule>();
    TimeZoneRule& utc_rule = *rule_box;
    CHECK(TimeZoneParser::ParseTimeZoneBinary(kFallbackUtc, utc_rule));
    CalendarInfo cal{};
    CHECK(TimeZoneParser::ToCalendarTime(utc_rule, 0, cal));
    CHECK(cal.time.year == 1970 && cal.time.month == 1 && cal.time.day == 1 &&
          cal.time.hour == 0 && cal.time.minute == 0 && cal.time.second == 0);
    CHECK(cal.additional_info.day_of_week == 4 && cal.additional_info.day_of_year == 0);
    CHECK(cal.additional_info.TimeZoneAbbreviation() == "UTC");

    // Leap day 2000-02-29 12:34:56 UTC -> 951827696
    CHECK(TimeZoneParser::ToCalendarTime(utc_rule, 951827696LL, cal));
    CHECK(cal.time.year == 2000 && cal.time.month == 2 && cal.time.day == 29 &&
          cal.time.hour == 12 && cal.time.minute == 34 && cal.time.second == 56);
    i64 rt = 0;
    CHECK(TimeZoneParser::ToPosixTime(utc_rule, cal.time, rt) && rt == 951827696LL);

    // 2. Standard RFC 8536 two-block TZif2 file (v1 prefix + v2 64-bit block + POSIX footer)
    std::vector<u8> rfc_tzif2;
    auto push_tzif_block = [&](u8 ver, bool is64) {
        rfc_tzif2.insert(rfc_tzif2.end(), {'T', 'Z', 'i', 'f', ver});
        rfc_tzif2.insert(rfc_tzif2.end(), 15, 0);
        AppendBE32(rfc_tzif2, 0);  // ttisgmtcnt
        AppendBE32(rfc_tzif2, 0);  // ttisstdcnt
        AppendBE32(rfc_tzif2, 0);  // leapcnt
        AppendBE32(rfc_tzif2, 1);  // timecnt
        AppendBE32(rfc_tzif2, 1);  // typecnt
        AppendBE32(rfc_tzif2, 4);  // charcnt
        if (is64) AppendBE64(rfc_tzif2, 0);
        else AppendBE32(rfc_tzif2, 0);
        rfc_tzif2.push_back(0);  // type idx 0
        AppendBE32(rfc_tzif2, static_cast<u32>(-18000));  // EST -05:00
        rfc_tzif2.push_back(0);  // isdst=0
        rfc_tzif2.push_back(0);  // abbr_idx=0
        rfc_tzif2.insert(rfc_tzif2.end(), {'E', 'S', 'T', '\0'});
    };
    push_tzif_block('2', false);  // v1 32-bit section
    push_tzif_block('2', true);   // v2 64-bit section
    const std::string footer = "\nEST5EDT,M3.2.0,M11.1.0\n";
    rfc_tzif2.insert(rfc_tzif2.end(), footer.begin(), footer.end());

    TimeZoneRule& ny_rule = *rule_box;
    CHECK(TimeZoneParser::ParseTimeZoneBinary(rfc_tzif2, ny_rule));
    // 2026-07-15 12:00:00 UTC = 1784116800 -> 08:00:00 EDT (-14400, is_dst=1)
    CHECK(TimeZoneParser::ToCalendarTime(ny_rule, 1784116800LL, cal));
    CHECK(cal.time.year == 2026 && cal.time.month == 7 && cal.time.day == 15 && cal.time.hour == 8);
    CHECK(cal.additional_info.is_dst == 1 && cal.additional_info.gmt_offset == -14400);
    CHECK(cal.additional_info.TimeZoneAbbreviation() == "EDT");

    // DST fall-back ambiguity: 2026-11-01 01:30:00 happens twice in America/New_York
    CalendarTime ambig{};
    ambig.year = 2026; ambig.month = 11; ambig.day = 1; ambig.hour = 1; ambig.minute = 30; ambig.second = 0;
    auto ambig_times = TimeZoneParser::ToPosixTimes(ny_rule, ambig);
    CHECK(ambig_times.size() == 2);
    if (ambig_times.size() == 2) {
        CHECK(ambig_times[1] - ambig_times[0] == 3600);
    }

    // DST spring-forward gap: 2026-03-08 02:30:00 does not exist in America/New_York
    CalendarTime gap{};
    gap.year = 2026; gap.month = 3; gap.day = 8; gap.hour = 2; gap.minute = 30; gap.second = 0;
    auto gap_times = TimeZoneParser::ToPosixTimes(ny_rule, gap);
    CHECK(gap_times.empty());

    // 3. Standard TZif v1 (version=0, 32-bit timestamps) with 1 leap-second entry + isstd/isgmt flags
    std::vector<u8> tzif_v1;
    tzif_v1.insert(tzif_v1.end(), {'T', 'Z', 'i', 'f', 0});
    tzif_v1.insert(tzif_v1.end(), 15, 0);
    AppendBE32(tzif_v1, 1);  // ttisgmtcnt
    AppendBE32(tzif_v1, 1);  // ttisstdcnt
    AppendBE32(tzif_v1, 1);  // leapcnt
    AppendBE32(tzif_v1, 1);  // timecnt
    AppendBE32(tzif_v1, 1);  // typecnt
    AppendBE32(tzif_v1, 4);  // charcnt
    AppendBE32(tzif_v1, 0);  // transition time at 1970-01-01
    tzif_v1.push_back(0);    // type 0
    AppendBE32(tzif_v1, 32400);  // JST +09:00
    tzif_v1.push_back(0);        // isdst=0
    tzif_v1.push_back(0);        // abbr_idx=0
    tzif_v1.insert(tzif_v1.end(), {'J', 'S', 'T', '\0'});
    AppendBE32(tzif_v1, 78796800);  // 1 leap second record (4-byte time + 4-byte corr)
    AppendBE32(tzif_v1, 1);
    tzif_v1.push_back(1);  // isstd[0]
    tzif_v1.push_back(1);  // isgmt[0]

    TimeZoneRule& v1_rule = *rule_box;
    CHECK(TimeZoneParser::ParseTimeZoneBinary(tzif_v1, v1_rule));
    CHECK(v1_rule.type_count == 1 && v1_rule.ttis[0].gmt_offset == 32400);
    CHECK(v1_rule.ttis[0].is_std == 1 && v1_rule.ttis[0].is_gmt == 1);
    CHECK(TimeZoneParser::ToCalendarTime(v1_rule, 0, cal));
    CHECK(cal.time.year == 1970 && cal.time.month == 1 && cal.time.day == 1 && cal.time.hour == 9);
    CHECK(cal.additional_info.TimeZoneAbbreviation() == "JST");
}

std::vector<u8> BuildSyntheticAppletNca(u64 program_id, u8 key_gen_raw, u8 encryption_type,
                                        std::span<const u8> section0_payload = {}) {
    const std::size_t payload_sectors =
        std::max<std::size_t>(1, (section0_payload.size() + 0x1FFu) / 0x200u);
    std::vector<u8> nca(0xC00 + payload_sectors * 0x200u, 0);
    // Plaintext NCA3 magic at 0x200
    nca[0x200] = 'N'; nca[0x201] = 'C'; nca[0x202] = 'A'; nca[0x203] = '3';
    nca[0x205] = 0;  // NcaContentType::Program
    nca[0x206] = (key_gen_raw <= 2) ? key_gen_raw : 2;
    nca[0x207] = 2;  // key_index = 2 (system)
    const u64 content_size = nca.size();
    std::memcpy(nca.data() + 0x208, &content_size, sizeof(content_size));
    std::memcpy(nca.data() + 0x210, &program_id, sizeof(program_id));
    nca[0x220] = key_gen_raw;

    // FsInfo[0]: sectors [6, 6 + payload_sectors)
    const u32 start_sec = 6;
    const u32 end_sec = static_cast<u32>(6 + payload_sectors);
    std::memcpy(nca.data() + 0x240, &start_sec, sizeof(start_sec));
    std::memcpy(nca.data() + 0x244, &end_sec, sizeof(end_sec));

    // NcaFsHeader[0] at 0x400: PartitionFs (ExeFS), HashType::None, requested encryption_type
    nca[0x400 + 2] = 1;  // PartitionFs
    nca[0x400 + 3] = 1;  // None
    nca[0x400 + 4] = encryption_type;

    if (!section0_payload.empty()) {
        std::memcpy(nca.data() + 0xC00, section0_payload.data(), section0_payload.size());
    }
    return nca;
}

// Loads a ZIP through storage that never has its data at the first attempt.
FirmwarePackage::LoadStep LoadStreamed(FirmwarePackage& fw, const std::vector<u8>& zip,
                                       const runtime::fs::KeyStore& keys, int& reads) {
    constexpr u64 kBlockSize = 256;
    auto coord = std::make_shared<runtime::fs::BlobReadCoordinator>(kBlockSize, 1024);
    fw.BeginLoad(std::make_shared<runtime::fs::PagedBlobStorage>(coord, 0u, zip.size()),
                 [coord] { return coord->HasPendingRead(); });
    auto step = fw.StepLoad(keys);
    for (reads = 0; step == FirmwarePackage::LoadStep::NeedsData && reads < 10000; ++reads) {
        const auto want = coord->Pending();
        CHECK(coord->FeedChunk(want.blob_id, want.offset, zip.data() + want.offset, want.length));
        step = fw.StepLoad(keys);
    }
    return step;
}

// A read larger than the block cache still completes, and the cache shrinks again afterwards.
void TestReadLargerThanBlockCache() {
    constexpr u64 kBlockSize = 256;
    std::vector<u8> blob(kBlockSize * 40);
    for (std::size_t i = 0; i < blob.size(); ++i) blob[i] = static_cast<u8>(i * 7 + i / 256);
    auto coord = std::make_shared<runtime::fs::BlobReadCoordinator>(kBlockSize, 8);
    const runtime::fs::PagedBlobStorage storage(coord, 0u, blob.size());

    int feeds = 0;
    auto feed = [&] {
        const auto want = coord->Pending();
        CHECK(coord->FeedChunk(want.blob_id, want.offset, blob.data() + want.offset, want.length));
        ++feeds;
    };
    // One request made of two reads that do not fit in the cache together
    std::vector<u8> first(kBlockSize * 20), second(kBlockSize * 20);
    while (feeds < 200) {
        coord->ClearPending();
        storage.Read(0, first.data(), first.size());
        if (!coord->HasPendingRead()) storage.Read(first.size(), second.data(), second.size());
        if (!coord->HasPendingRead()) break;
        feed();
    }
    CHECK(feeds == 40);
    CHECK(std::equal(first.begin(), first.end(), blob.begin()));
    CHECK(std::equal(second.begin(), second.end(), blob.begin() + static_cast<std::ptrdiff_t>(first.size())));

    coord->ClearPending();
    coord->FeedChunk(1u, 0, blob.data(), kBlockSize);
    u8 byte = 0;
    CHECK(storage.Read(0, &byte, 1) == 0);  // Evicted once nothing needs it
    CHECK(coord->HasPendingRead());
}

// Two guest threads miss the same block. Loading it for one must not hide the miss from the other,
// which would then take its empty read for the result.
void TestThreadsWaitingForTheSameBlock() {
    using runtime::fs::BlobReadCoordinator;
    constexpr u64 kBlockSize = 256;
    std::vector<u8> blob(kBlockSize, 0x5a);
    auto coord = std::make_shared<BlobReadCoordinator>(kBlockSize, 8);
    const runtime::fs::PagedBlobStorage storage(coord, 0u, blob.size());

    u8 byte = 0;
    for (const u32 thread : {1u, 2u}) {
        const BlobReadCoordinator::ScopedRequestThread scope(thread);
        coord->ClearPending();
        CHECK(storage.Read(0, &byte, 1) == 0);
    }
    CHECK(coord->FeedChunk(0u, 0, blob.data(), kBlockSize));
    for (const u32 thread : {1u, 2u}) {
        const BlobReadCoordinator::ScopedRequestThread scope(thread);
        CHECK(coord->HasPendingReadForThread(thread));
        coord->ClearPendingForThread(thread);
        CHECK(storage.Read(0, &byte, 1) == 1);
        CHECK(byte == 0x5a);
        CHECK(!coord->HasPendingReadForThread(thread));
    }
}

void TestLoadAppletErrorReporting() {
    constexpr u64 kOldAppletPid   = 0x0100000000001005ULL;  // keygen 1 -> master_key_00
    constexpr u64 kNewerAppletPid = 0x0100000000001000ULL;  // keygen 0x16 -> master_key_0x15
    constexpr u64 kEmptyExeFsPid  = 0x0100000000001008ULL;  // keygen 1, valid empty PFS0

    // Synthetic test-only keys: header_key + key_area_key_system_00 only (no newer master_key_15)
    runtime::fs::KeyStore old_keys;
    CHECK(old_keys.LoadProdKeysText(
        "header_key = 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\n"
        "key_area_key_system_00 = 202122232425262728292a2b2c2d2e2f\n"));

    runtime::fs::KeyStore empty_keys;

    // 1. Archive containing ONLY a newer-generation applet NCA fails LoadFromZipMemory with master_key_0x15
    const auto newer_nca = BuildSyntheticAppletNca(kNewerAppletPid, 0x16, /*AesCtr=*/3);
    {
        std::vector<SyntheticZipEntry> entries = {
            {"newer_qlaunch.nca", ZipReader::kMethodStored, newer_nca, newer_nca},
        };
        const auto zip = BuildSyntheticZip(entries);
        FirmwarePackage fw;
        CHECK(!fw.LoadFromZipMemory(zip, old_keys));
        CHECK(!fw.LastError().empty());
        CHECK(fw.LastError().find("master_key_0x15") != std::string::npos);
    }

    // 2. Archive containing both an older-keyed applet (so ZIP loads) and a newer-keyed applet
    //    produces descriptive LoadApplet errors on every failure path.
    const auto old_bad_exefs_nca = BuildSyntheticAppletNca(kOldAppletPid, 0x01, /*AesCtr=*/3);
    std::vector<u8> empty_pfs0(0x20, 0);
    empty_pfs0[0] = 'P'; empty_pfs0[1] = 'F'; empty_pfs0[2] = 'S'; empty_pfs0[3] = '0';
    const auto empty_exefs_nca = BuildSyntheticAppletNca(kEmptyExeFsPid, 0x01, /*None=*/1, empty_pfs0);
    {
        std::vector<SyntheticZipEntry> entries = {
            {"old_error.nca", ZipReader::kMethodStored, old_bad_exefs_nca, old_bad_exefs_nca},
            {"newer_qlaunch.nca", ZipReader::kMethodStored, newer_nca, newer_nca},
            {"empty_swkbd.nca", ZipReader::kMethodStored, empty_exefs_nca, empty_exefs_nca},
        };
        const auto zip = BuildSyntheticZip(entries);
        FirmwarePackage fw;
        CHECK(fw.LoadFromZipMemory(zip, old_keys));

        FirmwarePackage streamed;
        int reads = 0;
        CHECK(LoadStreamed(streamed, zip, old_keys, reads) == FirmwarePackage::LoadStep::Done);
        CHECK(reads > 3);
        CHECK(streamed.ScannedNcaCount() == fw.ScannedNcaCount());
        CHECK(streamed.DecryptedNcaCount() == fw.DecryptedNcaCount());
        CHECK(streamed.Applets().size() == fw.Applets().size());
        CHECK(LoadStreamed(streamed, zip, empty_keys, reads) == FirmwarePackage::LoadStep::Failed);

        FirmwareAppletPackage out;

        // Missing master_key_0x15 for newer applet
        CHECK(!fw.LoadApplet(kNewerAppletPid, old_keys, out));
        CHECK(!fw.LastError().empty());
        CHECK(fw.LastError().find("master_key_0x15") != std::string::npos);
        CHECK(fw.LastError().find("0x0100000000001000") != std::string::npos);

        // Missing header_key
        CHECK(!fw.LoadApplet(kNewerAppletPid, empty_keys, out));
        CHECK(fw.LastError().find("header_key") != std::string::npos);

        // Applet not found
        CHECK(!fw.LoadApplet(0x0100000000001999ULL, old_keys, out));
        CHECK(fw.LastError().find("was not found") != std::string::npos);
        CHECK(fw.LastError().find("0x0100000000001999") != std::string::npos);

        // Decryption / PFS0 header failure
        CHECK(!fw.LoadApplet(kOldAppletPid, old_keys, out));
        CHECK(fw.LastError().find("Failed to decrypt ExeFS") != std::string::npos);

        // Valid ExeFS with zero NSO modules
        CHECK(!fw.LoadApplet(kEmptyExeFsPid, old_keys, out));
        CHECK(fw.LastError().find("no executable NSO modules") != std::string::npos);
    }
}

#ifdef WASMNX_FIRMWARE_TEST_HAS_RECOMPILER

void TestSyntheticStaticNvnAutoHook() {
    // Construct a stripped synthetic NSO0 with ZERO .dynsym symbols containing:
    //  - .rodata @ 0x1000: "nvnDeviceInitialize\0" @ 0x1010, "nvnDeviceGetProcAddress\0" @ 0x1040
    //  - .text   @ 0x0000:
    //      0x00: ADRP X1, 0x1000 ; ADD X1, X1, #0x40 ; BLR X19   (nvnLoadCProcs-style noise, must be ignored)
    //      0x0C: MOVZ W0, #53 ; MOVZ W1, #308                    (NVN API version hint)
    //      0x14: ADRP X8, 0x1000 ; ADD X0, X8, #0x40 ; BL 0x40   (bootstrap caller into static stub)
    //      0x20: RET
    //      0x40: STP X29, X30, [SP, #-0x10]! ; MOV X1, X0 ; MOV X0, XZR ; LDP X29, X30, [SP], #0x10 ; BR X8
    loader::LoadedModule synthetic;
    synthetic.module_name = "synthetic_stripped_nvn";
    synthetic.text_offset = 0x0000;
    synthetic.text_size = 0x0080;
    synthetic.ro_offset = 0x1000;
    synthetic.ro_size = 0x0100;
    synthetic.image.assign(0x2000, 0);

    auto emit_u32 = [&](u64 off, u32 insn) {
        std::memcpy(synthetic.image.data() + off, &insn, 4);
    };

    emit_u32(0x00, 0xB0000001u);  // ADRP X1, 0x1000
    emit_u32(0x04, 0x91010021u);  // ADD  X1, X1, #0x40
    emit_u32(0x08, 0xD63F0260u);  // BLR  X19
    emit_u32(0x0C, 0x528006A0u);  // MOVZ W0, #53
    emit_u32(0x10, 0x52802681u);  // MOVZ W1, #308
    emit_u32(0x14, 0xB0000008u);  // ADRP X8, 0x1000
    emit_u32(0x18, 0x91010100u);  // ADD  X0, X8, #0x40
    emit_u32(0x1C, 0x94000009u);  // BL   0x40
    emit_u32(0x20, 0xD65F03C0u);  // RET

    // Static nvnBootstrapLoader stub at 0x40
    emit_u32(0x40, 0xA9BF7BFDu);  // STP X29, X30, [SP, #-0x10]!
    emit_u32(0x44, 0xAA0003E1u);  // MOV X1, X0
    emit_u32(0x48, 0xAA1F03E0u);  // MOV X0, XZR
    emit_u32(0x4C, 0xA8C17BFDu);  // LDP X29, X30, [SP], #0x10
    emit_u32(0x50, 0xD61F0100u);  // BR  X8

    const char* s_init = "nvnDeviceInitialize";
    const char* s_get  = "nvnDeviceGetProcAddress";
    std::memcpy(synthetic.image.data() + 0x1010, s_init, std::strlen(s_init) + 1);
    std::memcpy(synthetic.image.data() + 0x1040, s_get, std::strlen(s_get) + 1);

    const std::vector<u8> raw_nso = loader::BuildNso(synthetic, /*compress=*/true);

    // 1. ParseNso must auto-detect static nvnBootstrapLoader at 0x40 with zero .dynsym symbols
    loader::LoadedModule parsed;
    std::string err;
    CHECK(loader::ParseNso(raw_nso, parsed, &err));
    CHECK(parsed.symbols.empty());
    CHECK(parsed.nvn_bootstrap_loader_offset.has_value());
    CHECK(parsed.nvn_bootstrap_loader_offset.value_or(0) == 0x40ULL);
    CHECK(parsed.static_nvn_detected);
    CHECK(parsed.nvn_api_major_hint.has_value() && *parsed.nvn_api_major_hint == 53u);
    CHECK(parsed.nvn_api_minor_hint.has_value() && *parsed.nvn_api_minor_hint == 308u);

    // 2. RecompileNso with interpose_nvn=true must automatically interpose offset 0x40 -> kHookNvnBootstrapLoader
    recompiler::RecompileOptions opts;
    opts.base_vaddr = abi::kCodeRegionBase;
    opts.interpose.interpose_nvn = true;
    opts.extra_entry_offsets.push_back(0);
    auto res = recompiler::RecompileNso(raw_nso, opts);
    CHECK(res.ok);
    CHECK(res.static_nvn_detected);
    CHECK(res.nvn_bootstrap_loader_offset.has_value() && *res.nvn_bootstrap_loader_offset == 0x40ULL);
    CHECK(!res.wasm_binary.empty());

    bool found_hooked_stub = false;
    for (const auto& fn : res.functions) {
        if (fn.offset == 0x40ULL) {
            found_hooked_stub = true;
            CHECK(fn.is_interposed);
            CHECK(fn.hook_id == abi::kHookNvnBootstrapLoader);
        }
    }
    CHECK(found_hooked_stub);

    // 3. RecompileNso with interpose_nvn=false must NOT interpose offset 0x40
    opts.interpose.interpose_nvn = false;
    auto res_no_hook = recompiler::RecompileNso(raw_nso, opts);
    CHECK(res_no_hook.ok);
    for (const auto& fn : res_no_hook.functions) {
        if (fn.offset == 0x40ULL) {
            CHECK(!fn.is_interposed);
        }
    }

    // 4. Dynamic-symbol NSO exporting nvnBootstrapLoader must use .dynsym without triggering static detection
    loader::Symbol dyn_sym{};
    dyn_sym.name = "nvnBootstrapLoader";
    dyn_sym.offset = 0x40ULL;
    dyn_sym.size = 0x14ULL;
    dyn_sym.type = 2;  // STT_FUNC
    dyn_sym.bind = 1;  // STB_GLOBAL
    dyn_sym.shndx = 1;
    synthetic.symbols.push_back(dyn_sym);
    const std::vector<u8> dyn_nso = loader::BuildNso(synthetic, /*compress=*/true);

    loader::LoadedModule parsed_dyn;
    CHECK(loader::ParseNso(dyn_nso, parsed_dyn, &err));
    CHECK(!parsed_dyn.static_nvn_detected);
    CHECK(parsed_dyn.nvn_bootstrap_loader_offset.has_value() && *parsed_dyn.nvn_bootstrap_loader_offset == 0x40ULL);

    std::printf("Synthetic stripped NSO static NVN auto-hook test PASSED (stub @ 0x40 -> hook %u)\n",
                abi::kHookNvnBootstrapLoader);
}

#endif  // WASMNX_FIRMWARE_TEST_HAS_RECOMPILER

#if !defined(__EMSCRIPTEN__) || defined(WASMNX_TEST_NODERAWFS)

bool FileExists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

void TestRealFirmware23_6_0(const std::string& fw_zip_path, const std::string& prod_keys_path) {
    runtime::fs::KeyStore keys;
    // SECURITY: Load keys silently; never log or expose any key bytes.
    CHECK(keys.LoadProdKeysFile(prod_keys_path));
    CHECK(keys.HasHeaderKey());

    // Read full firmware ZIP into memory to exercise the exact browser WASM64 in-memory path.
    std::ifstream f(fw_zip_path, std::ios::binary | std::ios::ate);
    CHECK(f.good());
    std::streamsize sz = f.tellg();
    CHECK(sz > 0);
    f.seekg(0, std::ios::beg);
    std::vector<u8> zip_bytes(static_cast<std::size_t>(sz));
    CHECK(f.read(reinterpret_cast<char*>(zip_bytes.data()), sz).good());

    auto t0 = std::chrono::steady_clock::now();
    FirmwarePackage fw;
    bool loaded = fw.LoadFromZipMemory(zip_bytes, keys);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(loaded);
    if (!loaded) {
        std::fprintf(stderr, "FirmwarePackage::LoadFromZipMemory failed: %s\n", fw.LastError().c_str());
        return;
    }

    std::printf("Loaded Firmware ZIP in memory (%.1f MiB) in %.1f ms (scanned %zu NCAs, decrypted %zu)\n",
                static_cast<double>(zip_bytes.size()) / (1024.0 * 1024.0), ms,
                fw.ScannedNcaCount(), fw.DecryptedNcaCount());

    // 1. Verify SystemVersion (0100000000000809)
    CHECK(fw.HasSystemVersion());
    const auto& sv = fw.GetSystemVersion();
    std::printf("SystemVersion: %u.%u.%u (rev %u.%u) platform='%s' display='%s' title='%s'\n",
                sv.major, sv.minor, sv.micro, sv.revision_major, sv.revision_minor,
                sv.platform.c_str(), sv.display_version.c_str(), sv.display_title.c_str());
    CHECK(sv.major == 23);
    CHECK(sv.minor == 6);
    CHECK(sv.micro == 0);
    CHECK(sv.platform == "NX");
    CHECK(sv.display_version == "23.6.0");
    CHECK(!sv.version_hash.empty());
    CHECK(!sv.display_title.empty());

    // 2. Verify all 6 SharedFonts + 0x1100000 SharedMemory image
    const auto& fonts = fw.SharedFonts();
    CHECK(fw.HasAllSharedFonts());
    CHECK(fonts.LoadedCount() == SharedFontPacker::kFontCount);
    CHECK(fonts.SharedMemory().size() == SharedFontPacker::kSharedMemorySize);
    CHECK(fonts.UsedBytes() > 0 && fonts.UsedBytes() <= SharedFontPacker::kSharedMemorySize);

    std::printf("SharedFonts packed: %zu/%zu fonts, used 0x%zX / 0x%zX bytes (%.2f MiB)\n",
                fonts.LoadedCount(), SharedFontPacker::kFontCount,
                fonts.UsedBytes(), SharedFontPacker::kSharedMemorySize,
                static_cast<double>(fonts.UsedBytes()) / (1024.0 * 1024.0));

    for (u32 i = 0; i < SharedFontPacker::kFontCount; ++i) {
        auto ft = static_cast<SharedFontType>(i);
        const auto& e = fonts.Entry(ft);
        auto data = fonts.GetFontData(ft);
        CHECK(e.loaded);
        CHECK(e.size > 1024);
        CHECK(e.shared_memory_offset == e.header_offset + 8);
        CHECK(SharedFontPacker::IsValidTrueTypeMagic(data));

        u32 dec_magic = 0;
        std::memcpy(&dec_magic, fonts.SharedMemory().data() + e.header_offset, 4);
        CHECK(dec_magic == SharedFontPacker::kBfttfDecodedMagic);

        std::printf("  [%u] %-29s pid=%016llX file=%-38s off=0x%07X size=%7u magic=%02X %02X %02X %02X\n",
                    i, SharedFontPacker::FontTypeName(ft),
                    static_cast<unsigned long long>(e.source_program_id),
                    e.filename.c_str(), e.shared_memory_offset, e.size,
                    data.size() >= 4 ? data[0] : 0, data.size() >= 4 ? data[1] : 0,
                    data.size() >= 4 ? data[2] : 0, data.size() >= 4 ? data[3] : 0);
    }

    // 3. Verify TimeZoneBinary (010000000000080E) + TZif parsing + Calendar conversions
    CHECK(fw.HasTimeZoneBinary());
    const auto& tzdb = fw.TimeZones();
    std::printf("TimeZoneBinary: version='%s', binaryList=%zu entries, zoneinfo=%zu files\n",
                tzdb.version.c_str(), tzdb.location_names.size(), tzdb.zoneinfo.size());
    CHECK(!tzdb.version.empty());
    CHECK(tzdb.location_names.size() > 100);
    CHECK(tzdb.zoneinfo.size() > 100);

    // Parse EVERY single TZif binary in the firmware archive to ensure 100% compatibility
    auto rule_buf = std::make_unique<TimeZoneRule>();
    std::size_t tz_parsed_ok = 0;
    for (const auto& [name, raw] : tzdb.zoneinfo) {
        if (TimeZoneParser::ParseTimeZoneBinary(raw, *rule_buf)) {
            ++tz_parsed_ok;
        } else {
            std::fprintf(stderr, "Failed to parse TZif for '%s' (%zu bytes)\n", name.c_str(), raw.size());
        }
    }
    CHECK(tz_parsed_ok == tzdb.zoneinfo.size());
    std::printf("Parsed %zu/%zu firmware TZif files successfully\n", tz_parsed_ok, tzdb.zoneinfo.size());

    // Verify specific cities across Winter (2026-01-15 12:00:00 UTC) & Summer (2026-07-15 12:00:00 UTC)
    constexpr i64 kWinter2026 = 1768478400LL;  // 2026-01-15 12:00:00 UTC (Thursday)
    constexpr i64 kSummer2026 = 1784116800LL;  // 2026-07-15 12:00:00 UTC (Wednesday)

    struct TzExpect {
        const char* name;
        i8 win_hour; i32 win_off; u8 win_dst; const char* win_abbr;
        i8 sum_hour; i32 sum_off; u8 sum_dst; const char* sum_abbr;
    };
    const TzExpect checks[] = {
        {"UTC",              12,      0, 0, "UTC",  12,      0, 0, "UTC"},
        {"America/New_York",  7, -18000, 0, "EST",   8, -14400, 1, "EDT"},
        {"Europe/Berlin",    13,   3600, 0, "CET",  14,   7200, 1, "CEST"},
        {"Asia/Tokyo",       21,  32400, 0, "JST",  21,  32400, 0, "JST"},
    };

    for (const auto& c : checks) {
        TimeZoneRule& rule = *rule_buf;
        CHECK(tzdb.ParseRule(c.name, rule));

        CalendarInfo win{}, sum{};
        CHECK(TimeZoneParser::ToCalendarTime(rule, kWinter2026, win));
        CHECK(win.time.year == 2026 && win.time.month == 1 && win.time.day == 15);
        CHECK(win.time.hour == c.win_hour && win.time.minute == 0 && win.time.second == 0);
        CHECK(win.additional_info.gmt_offset == c.win_off);
        CHECK(win.additional_info.is_dst == c.win_dst);
        CHECK(win.additional_info.TimeZoneAbbreviation() == c.win_abbr);

        i64 rt_win = 0;
        CHECK(TimeZoneParser::ToPosixTime(rule, win.time, rt_win));
        CHECK(rt_win == kWinter2026);

        CHECK(TimeZoneParser::ToCalendarTime(rule, kSummer2026, sum));
        CHECK(sum.time.year == 2026 && sum.time.month == 7 && sum.time.day == 15);
        CHECK(sum.time.hour == c.sum_hour && sum.time.minute == 0 && sum.time.second == 0);
        CHECK(sum.additional_info.gmt_offset == c.sum_off);
        CHECK(sum.additional_info.is_dst == c.sum_dst);
        CHECK(sum.additional_info.TimeZoneAbbreviation() == c.sum_abbr);

        i64 rt_sum = 0;
        CHECK(TimeZoneParser::ToPosixTime(rule, sum.time, rt_sum));
        CHECK(rt_sum == kSummer2026);

        std::printf("  %-18s Jan=%02d:00 %-4s (off=%+6d dst=%u)  Jul=%02d:00 %-4s (off=%+6d dst=%u)\n",
                    c.name,
                    win.time.hour, std::string(win.additional_info.TimeZoneAbbreviation()).c_str(),
                    win.additional_info.gmt_offset, win.additional_info.is_dst,
                    sum.time.hour, std::string(sum.additional_info.TimeZoneAbbreviation()).c_str(),
                    sum.additional_info.gmt_offset, sum.additional_info.is_dst);
    }

    // Verify exact 2026 DST transition boundary on real America/New_York TZif
    {
        TimeZoneRule& ny = *rule_buf;
        CHECK(tzdb.ParseRule("America/New_York", ny));
        // 2026-03-08 06:59:59 UTC -> 01:59:59 EST; +1s -> 03:00:00 EDT
        constexpr i64 kBeforeDst = 1772953199LL;
        CalendarInfo b{}, a{};
        CHECK(TimeZoneParser::ToCalendarTime(ny, kBeforeDst, b));
        CHECK(TimeZoneParser::ToCalendarTime(ny, kBeforeDst + 1, a));
        CHECK(b.time.hour == 1 && b.time.minute == 59 && b.time.second == 59 && b.additional_info.is_dst == 0);
        CHECK(a.time.hour == 3 && a.time.minute == 0 && a.time.second == 0 && a.additional_info.is_dst == 1);
    }

    // Verify Southern Hemisphere reversed DST (Australia/Sydney) and half-hour offset (Asia/Kolkata)
    {
        TimeZoneRule& rule = *rule_buf;
        CHECK(tzdb.ParseRule("Australia/Sydney", rule));
        CalendarInfo syd_jan{}, syd_jul{}, kol_jan{};
        CHECK(TimeZoneParser::ToCalendarTime(rule, kWinter2026, syd_jan));
        CHECK(TimeZoneParser::ToCalendarTime(rule, kSummer2026, syd_jul));
        // January is summer in Sydney (AEDT UTC+11, is_dst=1); July is winter (AEST UTC+10, is_dst=0)
        CHECK(syd_jan.additional_info.gmt_offset == 39600 && syd_jan.additional_info.is_dst == 1);
        CHECK(syd_jul.additional_info.gmt_offset == 36000 && syd_jul.additional_info.is_dst == 0);

        CHECK(tzdb.ParseRule("Asia/Kolkata", rule));
        CHECK(TimeZoneParser::ToCalendarTime(rule, kWinter2026, kol_jan));
        CHECK(kol_jan.time.hour == 17 && kol_jan.time.minute == 30);
        CHECK(kol_jan.additional_info.gmt_offset == 19800 && kol_jan.additional_info.is_dst == 0);
    }

    // 4. Verify System Applet Indexing & On-Demand Extraction + Static NVN Auto-Detection
    CHECK(ms < 500.0);
    const auto& applets = fw.Applets();
    std::printf("Indexed %zu System Applets from Firmware 23.6.0:\n", applets.size());
    for (const auto& app : applets) {
        std::printf("  pid=%016llX name=%-16s size=%8llu romfs=%s entry=%s\n",
                    static_cast<unsigned long long>(app.program_id),
                    app.name.c_str(),
                    static_cast<unsigned long long>(app.nca_size),
                    app.has_romfs ? "yes" : "no",
                    app.nca_entry.c_str());
    }

    struct ExpectedApplet {
        u64 pid;
        const char* name;
    };
    const ExpectedApplet expected_applets[] = {
        {0x0100000000001000ULL, "qlaunch"},
        {0x0100000000001008ULL, "swkbd"},
        {0x0100000000001009ULL, "miiEdit"},
        {0x0100000000001007ULL, "playerSelect"},
        {0x0100000000001003ULL, "controller"},
        {0x0100000000001005ULL, "error"},
        {0x010000000000100CULL, "overlayDisp"},
    };
    for (const auto& exp : expected_applets) {
        const auto* info = fw.FindApplet(exp.pid);
        CHECK(info != nullptr);
        if (info) {
            CHECK(info->name == exp.name);
            CHECK(info->nca_size > 0);
            CHECK(!info->nca_entry.empty());
        }
    }

    // Verify SystemData RomFS on-demand indexing & mounting (for fsp-srv OpenDataStorageByDataId)
    CHECK(fw.HasSystemData(FirmwarePackage::kSystemVersionProgramId));
    CHECK(fw.HasSystemData(FirmwarePackage::kTimeZoneBinaryProgramId));
    CHECK(fw.HasSystemData(FirmwarePackage::kFontStandardId));
    CHECK(fw.HasSystemData(0x0100000000000802ULL));  // MiiModel (PublicData NCA)
    CHECK(fw.SystemDataIds().size() >= 10);
    {
        auto mii_st = fw.OpenSystemDataRomFs(0x0100000000000802ULL, keys);
        CHECK(mii_st != nullptr && mii_st->GetSize() > 0);
    }
    {
        auto sysver_st = fw.OpenSystemDataRomFs(FirmwarePackage::kSystemVersionProgramId, keys);
        CHECK(sysver_st != nullptr && sysver_st->GetSize() > 0);
        if (sysver_st) {
            runtime::fs::RomFs sysver_rfs;
            CHECK(sysver_rfs.Open(sysver_st));
            auto f = sysver_rfs.OpenFile("/file");
            CHECK(f != nullptr && f->GetSize() >= sizeof(SystemVersionRaw));
        }
    }

    // Verify LoadApplet on qlaunch, swkbd, miiEdit (checking non-empty raw_nsos, npdm_bytes, romfs_storage)
    const u64 load_check_pids[] = {
        0x0100000000001000ULL,  // qlaunch
        0x0100000000001008ULL,  // swkbd
        0x0100000000001009ULL,  // miiEdit
    };
    for (u64 pid : load_check_pids) {
        FirmwareAppletPackage pkg;
        CHECK(fw.LoadApplet(pid, keys, pkg));
        CHECK(pkg.program_id == pid);
        CHECK(!pkg.name.empty());
        CHECK(pkg.npdm_bytes.size() >= 0x30);
        CHECK(!pkg.nsos.empty());
        CHECK(pkg.nsos.size() == pkg.raw_nsos.size());
        CHECK(pkg.romfs_storage != nullptr);
        if (pkg.romfs_storage) {
            runtime::fs::RomFs romfs;
            CHECK(romfs.Open(pkg.romfs_storage));
        }
    }

#ifdef WASMNX_FIRMWARE_TEST_HAS_RECOMPILER
    // Run loader::ParseNso on EVERY extracted graphical applet's `main` NSO and check static NVN detection
    struct ExpectedNvnApplet {
        u64 pid;
        const char* name;
        u64 exact_offset;  // 0 means any valid detected offset
    };
    const ExpectedNvnApplet nvn_applets[] = {
        {0x0100000000001000ULL, "qlaunch",      0x3bb070ULL},
        {0x0100000000001008ULL, "swkbd",        0x2aca60ULL},
        {0x0100000000001009ULL, "miiEdit",      0x25cd40ULL},
        {0x0100000000001007ULL, "playerSelect", 0ULL},
        {0x0100000000001003ULL, "controller",   0ULL},
        {0x0100000000001005ULL, "error",        0ULL},
        {0x010000000000100CULL, "overlayDisp",  0ULL},
        {0x010000000000100DULL, "photoViewer",  0ULL},
        {0x0100000000001013ULL, "myPage",       0ULL},
        {0x0100000000001002ULL, "cabinet",      0ULL},
        {0x0100000000001012ULL, "starter",      0ULL},
        {0x0100000000001006ULL, "netConnect",   0ULL},
        {0x0100000000001001ULL, "auth",         0ULL},
        {0x0100000000001004ULL, "dataErase",    0ULL},
        {0x0100000000001015ULL, "maintenance",  0ULL},
    };

    std::printf("Static NVN Bootstrap Detection across Firmware 23.6.0 System Applets:\n");
    for (const auto& spec : nvn_applets) {
        if (!fw.FindApplet(spec.pid)) continue;
        FirmwareAppletPackage pkg;
        CHECK(fw.LoadApplet(spec.pid, keys, pkg));

        const std::vector<u8>* main_raw = nullptr;
        for (const auto& [nso_name, bytes] : pkg.raw_nsos) {
            if (nso_name == "main") {
                main_raw = &bytes;
                break;
            }
        }
        CHECK(main_raw != nullptr);
        if (!main_raw) continue;

        loader::LoadedModule mod;
        std::string parse_err;
        CHECK(loader::ParseNso(*main_raw, mod, &parse_err));
        CHECK(mod.nvn_bootstrap_loader_offset.has_value());
        CHECK(mod.static_nvn_detected);
        if (spec.exact_offset != 0) {
            CHECK(mod.nvn_bootstrap_loader_offset.value_or(0) == spec.exact_offset);
        }

        std::printf("  %-14s (%016llX): syms=%zu text=0x%llx nvnBootstrapLoader=0x%llx static=%d",
                    pkg.name.c_str(),
                    static_cast<unsigned long long>(spec.pid),
                    mod.symbols.size(),
                    static_cast<unsigned long long>(mod.text_size),
                    static_cast<unsigned long long>(mod.nvn_bootstrap_loader_offset.value_or(0)),
                    mod.static_nvn_detected ? 1 : 0);
        if (mod.nvn_api_major_hint.has_value() && mod.nvn_api_minor_hint.has_value()) {
            std::printf(" api_hint=%u.%u", *mod.nvn_api_major_hint, *mod.nvn_api_minor_hint);
        }
        std::printf("\n");
    }
#endif
}

#endif  // !defined(__EMSCRIPTEN__) || defined(WASMNX_TEST_NODERAWFS)

}  // namespace

int main(int argc, char** argv) {
    TestCrc32AndInflateAndZip();
    TestSyntheticSharedFontPacker();
    TestSyntheticTimeZones();
    TestReadLargerThanBlockCache();
    TestThreadsWaitingForTheSameBlock();
    TestLoadAppletErrorReporting();
    {
        // Verify synthetic NgWord (0x0807) and NgWord2 (0x0823) SystemData RomFS fallbacks.
        for (u64 did : {0x0100000000000807ULL, 0x0100000000000823ULL}) {
            auto st = FirmwarePackage::BuildSyntheticSystemDataRomFs(did);
            CHECK(st != nullptr && st->GetSize() > 0);
            if (st) {
                runtime::fs::RomFs rfs;
                CHECK(rfs.Open(st));
                auto ver = rfs.OpenFile("/version.dat");
                CHECK(ver != nullptr && ver->GetSize() == 4);
            }
        }
        CHECK(FirmwarePackage::BuildSyntheticSystemDataRomFs(0x0100000000000999ULL) == nullptr);
    }
#ifdef WASMNX_FIRMWARE_TEST_HAS_RECOMPILER
    TestSyntheticStaticNvnAutoHook();
#endif

#if !defined(__EMSCRIPTEN__) || defined(WASMNX_TEST_NODERAWFS)
    const char* env_fw = std::getenv("WASMNX_TEST_FIRMWARE");
    const char* env_keys = std::getenv("WASMNX_TEST_KEYS");
    const std::string fw_path = (argc >= 2) ? argv[1] : (env_fw ? env_fw : "");
    const std::string keys_path = (argc >= 3) ? argv[2] : (env_keys ? env_keys : "");
    if (!fw_path.empty() && !keys_path.empty() && FileExists(fw_path) && FileExists(keys_path)) {
        TestRealFirmware23_6_0(fw_path, keys_path);
    } else {
        std::printf("Skipping real firmware archive check (pass argv[1..2] or set WASMNX_TEST_FIRMWARE and WASMNX_TEST_KEYS)\n");
    }
#else
    (void)argc;
    (void)argv;
#endif

    if (g_failures != 0) {
        std::fprintf(stderr, "test_firmware FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_firmware PASSED\n");
    return 0;
}
