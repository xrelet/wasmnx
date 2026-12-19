#include "firmware/zip_reader.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace wasmnx::firmware {

namespace {

template <typename T>
inline T LoadLE(const u8* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

constexpr u32 kLocalHeaderSig      = 0x04034B50u;
constexpr u32 kCentralDirSig       = 0x02014B50u;
constexpr u32 kEocdSig             = 0x06054B50u;
constexpr u32 kZip64EocdSig        = 0x06064B50u;
constexpr u32 kZip64EocdLocatorSig = 0x07064B50u;

// Slicing-by-4 IEEE 802.3 CRC-32 lookup tables (4 KiB, compile-time generated).
constexpr std::array<std::array<u32, 256>, 4> MakeCrc32Tables() {
    std::array<std::array<u32, 256>, 4> tables{};
    for (u32 i = 0; i < 256; ++i) {
        u32 c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        tables[0][i] = c;
    }
    for (int s = 1; s < 4; ++s) {
        for (u32 i = 0; i < 256; ++i) {
            u32 prev = tables[s - 1][i];
            tables[s][i] = (prev >> 8) ^ tables[0][prev & 0xFFu];
        }
    }
    return tables;
}

constexpr auto kCrc32Tables = MakeCrc32Tables();

// ============================================================================
// Pure C++20 RFC 1951 Inflate (raw DEFLATE, tuned for WASM64 + native)
// ============================================================================
class BitReader {
public:
    explicit BitReader(std::span<const u8> data) : data_(data.data()), size_(data.size()) {}

    inline void Refill() {
        if (pos_ + 8 <= size_) [[likely]] {
            const int add_bytes = (63 - bits_) >> 3;
            if (add_bytes > 0) {
                const u64 w = LoadLE<u64>(data_ + pos_) & ((1ULL << (add_bytes * 8)) - 1ULL);
                buf_ |= w << bits_;
                pos_ += static_cast<std::size_t>(add_bytes);
                bits_ += add_bytes * 8;
            }
        } else {
            while (bits_ <= 56 && pos_ < size_) {
                buf_ |= static_cast<u64>(data_[pos_++]) << bits_;
                bits_ += 8;
            }
        }
    }

    inline int AvailableBits() const { return bits_; }

    inline u32 PeekBits(int n) const {
        return static_cast<u32>(buf_ & ((1ULL << n) - 1ULL));
    }

    inline void ConsumeBits(int n) {
        buf_ >>= n;
        bits_ -= n;
    }

    inline bool ReadBits(int n, u32& out) {
        if (n == 0) {
            out = 0;
            return true;
        }
        if (bits_ < n) {
            Refill();
            if (bits_ < n) return false;
        }
        out = static_cast<u32>(buf_ & ((1ULL << n) - 1ULL));
        buf_ >>= n;
        bits_ -= n;
        return true;
    }

    void AlignToByte() {
        int discard = bits_ & 7;
        buf_ >>= discard;
        bits_ -= discard;
        std::size_t buffered_bytes = static_cast<std::size_t>(bits_ / 8);
        pos_ -= buffered_bytes;
        buf_ = 0;
        bits_ = 0;
    }

    bool ReadAlignedBytes(u8* dst, std::size_t count) {
        if (count > size_ - pos_) return false;
        if (count > 0) {
            std::memcpy(dst, data_ + pos_, count);
            pos_ += count;
        }
        return true;
    }

private:
    const u8* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
    u64 buf_ = 0;
    int bits_ = 0;
};

constexpr u32 ReverseBits(u32 code, int len) {
    u32 r = 0;
    for (int i = 0; i < len; ++i) {
        r = (r << 1) | (code & 1u);
        code >>= 1;
    }
    return r;
}

struct HuffmanDecoder {
    static constexpr int kMaxBits = 15;
    static constexpr int kFastBits = 10;
    static constexpr std::size_t kFastSize = 1u << kFastBits;

    std::array<u16, kMaxBits + 1> counts{};
    std::array<u16, 288> symbols{};
    std::array<u16, kFastSize> fast{};  // (len << 12) | sym (len in 1..10, sym < 288), 0 if slow-path
    bool empty = true;

    bool Build(std::span<const u8> lengths) {
        counts.fill(0);
        fast.fill(0);
        empty = true;

        if (lengths.size() > symbols.size()) return false;

        std::size_t non_zero = 0;
        for (u8 len : lengths) {
            if (len > kMaxBits) return false;
            if (len > 0) {
                ++counts[len];
                ++non_zero;
            }
        }

        if (non_zero == 0) {
            return true;
        }

        i32 left = 1;
        for (int len = 1; len <= kMaxBits; ++len) {
            left <<= 1;
            left -= static_cast<i32>(counts[len]);
            if (left < 0) return false;
        }
        if (left > 0 && non_zero > 1) {
            return false;
        }

        std::array<u16, kMaxBits + 1> offs{};
        offs[1] = 0;
        for (int len = 1; len < kMaxBits; ++len) {
            offs[len + 1] = static_cast<u16>(offs[len] + counts[len]);
        }

        for (std::size_t sym = 0; sym < lengths.size(); ++sym) {
            u8 len = lengths[sym];
            if (len != 0) {
                symbols[offs[len]++] = static_cast<u16>(sym);
            }
        }

        u32 code = 0;
        std::size_t idx = 0;
        for (int len = 1; len <= kFastBits; ++len) {
            u16 c = counts[len];
            for (u16 i = 0; i < c; ++i) {
                u16 sym = symbols[idx++];
                u32 rev = ReverseBits(code, len);
                u32 step = 1u << len;
                u16 entry = static_cast<u16>((static_cast<u32>(len) << 12) | static_cast<u32>(sym));
                for (u32 slot = rev; slot < kFastSize; slot += step) {
                    fast[slot] = entry;
                }
                ++code;
            }
            code <<= 1;
        }

        empty = false;
        return true;
    }

    inline bool Decode(BitReader& br, u16& out_sym) const {
        if (empty) [[unlikely]] return false;

        if (br.AvailableBits() < kFastBits) {
            br.Refill();
        }
        if (br.AvailableBits() >= kFastBits) [[likely]] {
            u16 entry = fast[br.PeekBits(kFastBits)];
            if (entry != 0) [[likely]] {
                br.ConsumeBits(static_cast<int>(entry >> 12));
                out_sym = static_cast<u16>(entry & 0x0FFFu);
                return true;
            }
        }

        i32 code = 0;
        i32 first = 0;
        i32 index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            u32 bit = 0;
            if (!br.ReadBits(1, bit)) return false;
            code |= static_cast<i32>(bit);
            i32 count = counts[len];
            if (code - count < first) {
                out_sym = symbols[static_cast<std::size_t>(index + (code - first))];
                return true;
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        return false;
    }
};

bool BuildFixedTrees(HuffmanDecoder& litlen, HuffmanDecoder& dist) {
    std::array<u8, 288> ll_lens{};
    for (int i = 0; i <= 143; ++i) ll_lens[i] = 8;
    for (int i = 144; i <= 255; ++i) ll_lens[i] = 9;
    for (int i = 256; i <= 279; ++i) ll_lens[i] = 7;
    for (int i = 280; i <= 287; ++i) ll_lens[i] = 8;

    std::array<u8, 32> dist_lens{};
    dist_lens.fill(5);

    return litlen.Build(ll_lens) && dist.Build(dist_lens);
}

void EnsureOutCapacity(std::vector<u8>& out, std::size_t needed, u8*& dst, std::size_t& cap) {
    std::size_t new_cap = cap ? cap : 4096;
    while (new_cap < needed) {
        new_cap = new_cap <= (new_cap * 2) ? new_cap * 2 : needed;
    }
    out.resize(new_cap);
    dst = out.data();
    cap = new_cap;
}

template <bool StopAtLimit>
bool DecodeHuffmanBlock(BitReader& br, const HuffmanDecoder& litlen, const HuffmanDecoder& dist,
                        std::vector<u8>& out, std::size_t& out_pos, std::size_t limit) {
    static constexpr std::array<u16, 29> kLenBase = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr std::array<u8, 29> kLenExtra = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr std::array<u16, 30> kDistBase = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static constexpr std::array<u8, 30> kDistExtra = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    u8* dst = out.data();
    std::size_t cap = out.size();

    while (true) {
        if constexpr (StopAtLimit) {
            if (out_pos >= limit) return true;
        }
        u16 sym = 0;
        if (!litlen.Decode(br, sym)) [[unlikely]] return false;

        if (sym < 256) {
            if (out_pos >= cap) [[unlikely]] {
                EnsureOutCapacity(out, out_pos + 1, dst, cap);
            }
            dst[out_pos++] = static_cast<u8>(sym);
        } else if (sym == 256) {
            return true;
        } else if (sym <= 285) {
            const std::size_t lidx = static_cast<std::size_t>(sym - 257);
            u32 extra = 0;
            if (!br.ReadBits(kLenExtra[lidx], extra)) [[unlikely]] return false;
            const std::size_t length = static_cast<std::size_t>(kLenBase[lidx]) + extra;

            u16 dsym = 0;
            if (!dist.Decode(br, dsym)) [[unlikely]] return false;
            if (dsym >= kDistBase.size()) [[unlikely]] return false;

            u32 dextra = 0;
            if (!br.ReadBits(kDistExtra[dsym], dextra)) [[unlikely]] return false;
            const std::size_t distance = static_cast<std::size_t>(kDistBase[dsym]) + dextra;
            if (distance == 0 || distance > out_pos) [[unlikely]] return false;

            if (out_pos + length > cap) [[unlikely]] {
                EnsureOutCapacity(out, out_pos + length, dst, cap);
            }

            u8* wp = dst + out_pos;
            const u8* rp = wp - distance;
            if (distance >= length) [[likely]] {
                std::memcpy(wp, rp, length);
            } else if (distance == 1) {
                std::memset(wp, rp[0], length);
            } else if (distance >= 8) {
                std::size_t rem = length;
                while (rem >= distance) {
                    std::memcpy(wp, rp, distance);
                    wp += distance;
                    rp += distance;
                    rem -= distance;
                }
                if (rem > 0) {
                    std::memcpy(wp, rp, rem);
                }
            } else {
                for (std::size_t i = 0; i < length; ++i) {
                    wp[i] = rp[i];
                }
            }
            out_pos += length;
        } else {
            return false;
        }
    }
}

template <bool StopAtLimit>
bool InflateRawImpl(std::span<const u8> compressed, std::vector<u8>& out,
                    std::size_t expected_size, std::size_t limit) {
    out.clear();
    if constexpr (StopAtLimit) {
        if (limit == 0) return true;
    }

    const std::size_t initial_cap = StopAtLimit
                                        ? (limit + 258)
                                        : (expected_size > 0
                                               ? expected_size
                                               : std::max<std::size_t>(compressed.size() * 2, 4096));
    out.resize(initial_cap);
    std::size_t out_pos = 0;

    BitReader br(compressed);
    HuffmanDecoder ll_tree{};
    HuffmanDecoder dist_tree{};
    bool fixed_loaded = false;

    u32 bfinal = 0;
    do {
        if constexpr (StopAtLimit) {
            if (out_pos >= limit) break;
        }
        u32 btype = 0;
        if (!br.ReadBits(1, bfinal) || !br.ReadBits(2, btype)) {
            out.clear();
            return false;
        }

        if (btype == 0) {
            br.AlignToByte();
            u8 hdr[4]{};
            if (!br.ReadAlignedBytes(hdr, 4)) {
                out.clear();
                return false;
            }
            u16 len = LoadLE<u16>(hdr + 0);
            u16 nlen = LoadLE<u16>(hdr + 2);
            if (static_cast<u16>(len ^ 0xFFFFu) != nlen) {
                out.clear();
                return false;
            }

            std::size_t to_read = len;
            if constexpr (StopAtLimit) {
                if (out_pos + to_read > limit) {
                    to_read = limit - out_pos;
                }
            }
            if (out_pos + to_read > out.size()) {
                u8* dst = out.data();
                std::size_t cap = out.size();
                EnsureOutCapacity(out, out_pos + to_read, dst, cap);
            }
            if (!br.ReadAlignedBytes(out.data() + out_pos, to_read)) {
                out.clear();
                return false;
            }
            out_pos += to_read;
            if constexpr (StopAtLimit) {
                if (out_pos >= limit) break;
            }
        } else if (btype == 1) {
            if (!fixed_loaded) {
                if (!BuildFixedTrees(ll_tree, dist_tree)) {
                    out.clear();
                    return false;
                }
                fixed_loaded = true;
            }
            if (!DecodeHuffmanBlock<StopAtLimit>(br, ll_tree, dist_tree, out, out_pos, limit)) {
                out.clear();
                return false;
            }
        } else if (btype == 2) {
            fixed_loaded = false;
            u32 hlit_raw = 0, hdist_raw = 0, hclen_raw = 0;
            if (!br.ReadBits(5, hlit_raw) || !br.ReadBits(5, hdist_raw) || !br.ReadBits(4, hclen_raw)) {
                out.clear();
                return false;
            }
            std::size_t hlit = hlit_raw + 257;
            std::size_t hdist = hdist_raw + 1;
            std::size_t hclen = hclen_raw + 4;
            if (hlit > 286 || hdist > 32) {
                out.clear();
                return false;
            }

            static constexpr std::array<u8, 19> kClOrder = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
            };
            std::array<u8, 19> cl_lens{};
            for (std::size_t i = 0; i < hclen; ++i) {
                u32 v = 0;
                if (!br.ReadBits(3, v)) {
                    out.clear();
                    return false;
                }
                cl_lens[kClOrder[i]] = static_cast<u8>(v);
            }

            // Reuse ll_tree temporarily to decode code-length symbols (saves 2.6 KiB stack).
            if (!ll_tree.Build(cl_lens) || ll_tree.empty) {
                out.clear();
                return false;
            }

            std::array<u8, 286 + 32> all_lens{};
            const std::size_t total_lens = hlit + hdist;
            std::size_t idx = 0;
            while (idx < total_lens) {
                u16 sym = 0;
                if (!ll_tree.Decode(br, sym)) {
                    out.clear();
                    return false;
                }
                if (sym < 16) {
                    all_lens[idx++] = static_cast<u8>(sym);
                } else if (sym == 16) {
                    if (idx == 0) {
                        out.clear();
                        return false;
                    }
                    u32 rep = 0;
                    if (!br.ReadBits(2, rep)) {
                        out.clear();
                        return false;
                    }
                    std::size_t count = rep + 3;
                    if (idx + count > total_lens) {
                        out.clear();
                        return false;
                    }
                    u8 prev = all_lens[idx - 1];
                    for (std::size_t k = 0; k < count; ++k) all_lens[idx++] = prev;
                } else if (sym == 17) {
                    u32 rep = 0;
                    if (!br.ReadBits(3, rep)) {
                        out.clear();
                        return false;
                    }
                    std::size_t count = rep + 3;
                    if (idx + count > total_lens) {
                        out.clear();
                        return false;
                    }
                    for (std::size_t k = 0; k < count; ++k) all_lens[idx++] = 0;
                } else if (sym == 18) {
                    u32 rep = 0;
                    if (!br.ReadBits(7, rep)) {
                        out.clear();
                        return false;
                    }
                    std::size_t count = rep + 11;
                    if (idx + count > total_lens) {
                        out.clear();
                        return false;
                    }
                    for (std::size_t k = 0; k < count; ++k) all_lens[idx++] = 0;
                } else {
                    out.clear();
                    return false;
                }
            }

            if (all_lens[256] == 0) {
                out.clear();
                return false;
            }

            if (!ll_tree.Build(std::span<const u8>(all_lens.data(), hlit)) ||
                !dist_tree.Build(std::span<const u8>(all_lens.data() + hlit, hdist))) {
                out.clear();
                return false;
            }

            if (!DecodeHuffmanBlock<StopAtLimit>(br, ll_tree, dist_tree, out, out_pos, limit)) {
                out.clear();
                return false;
            }
        } else {
            out.clear();
            return false;
        }
    } while (bfinal == 0);

    if constexpr (StopAtLimit) {
        out.resize(std::min(out_pos, limit));
    } else {
        out.resize(out_pos);
    }
    return true;
}

}  // namespace

u32 ComputeCrc32(std::span<const u8> data) {
    u32 crc = 0xFFFFFFFFu;
    const u8* p = data.data();
    std::size_t n = data.size();

    while (n >= 4) {
        u32 v = LoadLE<u32>(p) ^ crc;
        crc = kCrc32Tables[3][v & 0xFFu] ^
              kCrc32Tables[2][(v >> 8) & 0xFFu] ^
              kCrc32Tables[1][(v >> 16) & 0xFFu] ^
              kCrc32Tables[0][(v >> 24) & 0xFFu];
        p += 4;
        n -= 4;
    }
    while (n > 0) {
        crc = kCrc32Tables[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        --n;
    }
    return crc ^ 0xFFFFFFFFu;
}

bool InflateRaw(std::span<const u8> compressed, std::vector<u8>& out, std::size_t expected_size) {
    return InflateRawImpl<false>(compressed, out, expected_size, 0);
}

bool InflateRawPrefix(std::span<const u8> compressed, std::size_t max_bytes, std::vector<u8>& out) {
    return InflateRawImpl<true>(compressed, out, max_bytes, max_bytes);
}

// ============================================================================
// ZipReader
// ============================================================================
bool ZipReader::Open(std::span<const u8> data) {
    return Open(std::make_shared<runtime::fs::MemoryStorage>(data.data(), data.size()));
}

bool ZipReader::Open(std::shared_ptr<runtime::fs::IStorage> storage) {
    open_ = false;
    entries_.clear();
    storage_ = std::move(storage);
    if (!storage_) return false;

    const u64 file_size = storage_->GetSize();
    if (file_size < 22) return false;

    const u64 max_tail = std::min<u64>(file_size, 22ULL + 65535ULL);
    const u64 tail_start = file_size - max_tail;
    std::vector<u8> tail(static_cast<std::size_t>(max_tail));
    if (storage_->Read(tail_start, tail.data(), tail.size()) != tail.size()) {
        return false;
    }

    bool found_eocd = false;
    u64 eocd_file_offset = 0;
    std::size_t eocd_rel = 0;
    for (std::size_t i = tail.size() - 22; ; --i) {
        if (LoadLE<u32>(tail.data() + i) == kEocdSig) {
            u16 comment_len = LoadLE<u16>(tail.data() + i + 20);
            if (i + 22 + comment_len == tail.size()) {
                found_eocd = true;
                eocd_rel = i;
                eocd_file_offset = tail_start + i;
                break;
            }
        }
        if (i == 0) break;
    }
    if (!found_eocd) return false;

    const u8* eocd = tail.data() + eocd_rel;
    u64 total_entries = LoadLE<u16>(eocd + 10);
    u64 cd_size = LoadLE<u32>(eocd + 12);
    u64 cd_offset = LoadLE<u32>(eocd + 16);

    if (eocd_file_offset >= 20 &&
        (total_entries == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_offset == 0xFFFFFFFFu)) {
        std::array<u8, 20> loc{};
        if (storage_->Read(eocd_file_offset - 20, loc.data(), loc.size()) == loc.size() &&
            LoadLE<u32>(loc.data()) == kZip64EocdLocatorSig) {
            u64 z64_off = LoadLE<u64>(loc.data() + 8);
            std::array<u8, 56> z64{};
            if (z64_off + z64.size() <= file_size &&
                storage_->Read(z64_off, z64.data(), z64.size()) == z64.size() &&
                LoadLE<u32>(z64.data()) == kZip64EocdSig) {
                total_entries = LoadLE<u64>(z64.data() + 32);
                cd_size = LoadLE<u64>(z64.data() + 40);
                cd_offset = LoadLE<u64>(z64.data() + 48);
            }
        }
    }

    if (cd_offset > file_size || cd_size > file_size - cd_offset) {
        return false;
    }

    std::vector<u8> cd(static_cast<std::size_t>(cd_size));
    if (!cd.empty() && storage_->Read(cd_offset, cd.data(), cd.size()) != cd.size()) {
        return false;
    }

    entries_.reserve(static_cast<std::size_t>(std::min<u64>(total_entries, 100000)));
    std::size_t pos = 0;
    for (u64 i = 0; i < total_entries; ++i) {
        if (pos + 46 > cd.size()) return false;
        const u8* hdr = cd.data() + pos;
        if (LoadLE<u32>(hdr + 0) != kCentralDirSig) return false;

        u16 method = LoadLE<u16>(hdr + 10);
        u32 crc = LoadLE<u32>(hdr + 16);
        u64 csize = LoadLE<u32>(hdr + 20);
        u64 usize = LoadLE<u32>(hdr + 24);
        u16 name_len = LoadLE<u16>(hdr + 28);
        u16 extra_len = LoadLE<u16>(hdr + 30);
        u16 comment_len = LoadLE<u16>(hdr + 32);
        u64 lfh_off = LoadLE<u32>(hdr + 42);

        if (pos + 46 + name_len + extra_len + comment_len > cd.size()) {
            return false;
        }

        const char* name_ptr = reinterpret_cast<const char*>(hdr + 46);
        const u8* extra_ptr = hdr + 46 + name_len;

        if (usize == 0xFFFFFFFFu || csize == 0xFFFFFFFFu || lfh_off == 0xFFFFFFFFu) {
            std::size_t ep = 0;
            while (ep + 4 <= extra_len) {
                u16 tag = LoadLE<u16>(extra_ptr + ep);
                u16 sz = LoadLE<u16>(extra_ptr + ep + 2);
                ep += 4;
                if (ep + sz > extra_len) break;
                if (tag == 0x0001u) {
                    std::size_t fp = ep;
                    if (usize == 0xFFFFFFFFu && fp + 8 <= ep + sz) {
                        usize = LoadLE<u64>(extra_ptr + fp);
                        fp += 8;
                    }
                    if (csize == 0xFFFFFFFFu && fp + 8 <= ep + sz) {
                        csize = LoadLE<u64>(extra_ptr + fp);
                        fp += 8;
                    }
                    if (lfh_off == 0xFFFFFFFFu && fp + 8 <= ep + sz) {
                        lfh_off = LoadLE<u64>(extra_ptr + fp);
                        fp += 8;
                    }
                    break;
                }
                ep += sz;
            }
        }

        ZipEntry entry{};
        entry.name.assign(name_ptr, name_len);
        entry.compression_method = method;
        entry.crc32 = crc;
        entry.compressed_size = csize;
        entry.uncompressed_size = usize;
        entry.local_header_offset = lfh_off;
        entry.is_directory = !entry.name.empty() && entry.name.back() == '/';
        entries_.push_back(std::move(entry));

        pos += 46u + name_len + extra_len + comment_len;
    }

    open_ = true;
    return true;
}

const ZipEntry* ZipReader::FindEntry(std::string_view name) const {
    for (const auto& e : entries_) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

bool ZipReader::ResolveDataOffset(const ZipEntry& entry, u64& out_data_offset) const {
    if (!open_ || !storage_) return false;
    const u64 file_size = storage_->GetSize();
    if (entry.local_header_offset + 30 > file_size) return false;

    std::array<u8, 30> lfh{};
    if (storage_->Read(entry.local_header_offset, lfh.data(), lfh.size()) != lfh.size()) {
        return false;
    }
    if (LoadLE<u32>(lfh.data()) != kLocalHeaderSig) return false;

    u16 name_len = LoadLE<u16>(lfh.data() + 26);
    u16 extra_len = LoadLE<u16>(lfh.data() + 28);
    u64 data_off = entry.local_header_offset + 30ULL + name_len + extra_len;
    if (data_off > file_size || entry.compressed_size > file_size - data_off) {
        return false;
    }

    out_data_offset = data_off;
    return true;
}

bool ZipReader::ExtractEntry(const ZipEntry& entry, std::vector<u8>& out) const {
    out.clear();
    u64 data_off = 0;
    if (!ResolveDataOffset(entry, data_off)) return false;

    if (entry.compression_method == kMethodStored) {
        if (entry.compressed_size != entry.uncompressed_size) return false;
        out.resize(static_cast<std::size_t>(entry.uncompressed_size));
        if (!out.empty() && storage_->Read(data_off, out.data(), out.size()) != out.size()) {
            out.clear();
            return false;
        }
    } else if (entry.compression_method == kMethodDeflate) {
        std::vector<u8> comp(static_cast<std::size_t>(entry.compressed_size));
        if (!comp.empty() && storage_->Read(data_off, comp.data(), comp.size()) != comp.size()) {
            return false;
        }
        if (!InflateRaw(comp, out, static_cast<std::size_t>(entry.uncompressed_size))) {
            out.clear();
            return false;
        }
        if (out.size() != entry.uncompressed_size) {
            out.clear();
            return false;
        }
    } else {
        return false;
    }

    if (ComputeCrc32(out) != entry.crc32) {
        out.clear();
        return false;
    }
    return true;
}

bool ZipReader::ExtractEntryPrefix(const ZipEntry& entry, std::size_t max_bytes, std::vector<u8>& out) const {
    out.clear();
    u64 data_off = 0;
    if (!ResolveDataOffset(entry, data_off)) return false;

    const std::size_t want = static_cast<std::size_t>(std::min<u64>(max_bytes, entry.uncompressed_size));
    if (want == 0) return true;

    if (entry.compression_method == kMethodStored) {
        if (entry.compressed_size != entry.uncompressed_size) return false;
        out.resize(want);
        if (storage_->Read(data_off, out.data(), want) != want) {
            out.clear();
            return false;
        }
        return true;
    }

    if (entry.compression_method == kMethodDeflate) {
        // Bound compressed read: at worst stored-block overhead + Huffman headers fit well within 2*want + 16 KiB.
        const std::size_t comp_read = static_cast<std::size_t>(
            std::min<u64>(entry.compressed_size, static_cast<u64>(want) * 2ULL + 16384ULL));
        std::vector<u8> comp(comp_read);
        if (storage_->Read(data_off, comp.data(), comp.size()) != comp.size()) {
            return false;
        }
        if (InflateRawPrefix(comp, want, out) && out.size() == want) {
            return true;
        }
        // Fallback if compressed prefix needed more input bytes than heuristic bound.
        if (comp_read < entry.compressed_size) {
            comp.resize(static_cast<std::size_t>(entry.compressed_size));
            if (storage_->Read(data_off, comp.data(), comp.size()) != comp.size()) {
                out.clear();
                return false;
            }
            return InflateRawPrefix(comp, want, out) && out.size() == want;
        }
        out.clear();
        return false;
    }

    return false;
}

std::shared_ptr<runtime::fs::IStorage> ZipReader::OpenEntryStorage(const ZipEntry& entry) const {
    if (!open_ || !storage_) return nullptr;

    if (entry.compression_method == kMethodStored) {
        if (entry.compressed_size != entry.uncompressed_size) return nullptr;
        u64 data_off = 0;
        if (!ResolveDataOffset(entry, data_off)) return nullptr;
        return std::make_shared<runtime::fs::SubStorage>(storage_, data_off, entry.uncompressed_size);
    }

    if (entry.compression_method == kMethodDeflate) {
        std::vector<u8> inflated;
        if (!ExtractEntry(entry, inflated)) return nullptr;
        return std::make_shared<runtime::fs::MemoryStorage>(std::move(inflated));
    }

    return nullptr;
}

}  // namespace wasmnx::firmware
