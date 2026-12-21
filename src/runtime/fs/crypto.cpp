#include "runtime/fs/crypto.hpp"

#include <algorithm>
#include <cstring>

namespace wasmnx::runtime::fs {

namespace {

constexpr std::array<u8, 256> kSbox = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

constexpr std::array<u8, 256> kInvSbox = {
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d
};

constexpr std::array<u8, 10> kRcon = {
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36
};

constexpr u8 XTime(u8 x) {
    return static_cast<u8>((x << 1) ^ ((x & 0x80) ? 0x1b : 0x00));
}

struct AesEncTables {
    std::array<u32, 256> te0{};
    std::array<u32, 256> te1{};
    std::array<u32, 256> te2{};
    std::array<u32, 256> te3{};
};

constexpr AesEncTables MakeAesEncTables() {
    AesEncTables t{};
    for (int i = 0; i < 256; ++i) {
        const u32 s = kSbox[static_cast<std::size_t>(i)];
        const u32 s2 = XTime(static_cast<u8>(s));
        const u32 s3 = s2 ^ s;
        t.te0[static_cast<std::size_t>(i)] = (s2 << 24) | (s << 16) | (s << 8) | s3;
        t.te1[static_cast<std::size_t>(i)] = (s3 << 24) | (s2 << 16) | (s << 8) | s;
        t.te2[static_cast<std::size_t>(i)] = (s << 24) | (s3 << 16) | (s2 << 8) | s;
        t.te3[static_cast<std::size_t>(i)] = (s << 24) | (s << 16) | (s3 << 8) | s2;
    }
    return t;
}

constexpr AesEncTables kAesTe = MakeAesEncTables();

inline u8 GfMul(u8 a, u8 b) {
    u8 p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1) p ^= a;
        a = XTime(a);
        b >>= 1;
    }
    return p;
}

inline u32 LoadBE32(const u8* p) {
    return (static_cast<u32>(p[0]) << 24) |
           (static_cast<u32>(p[1]) << 16) |
           (static_cast<u32>(p[2]) << 8)  |
           static_cast<u32>(p[3]);
}

inline void StoreBE32(u8* p, u32 v) {
    p[0] = static_cast<u8>(v >> 24);
    p[1] = static_cast<u8>(v >> 16);
    p[2] = static_cast<u8>(v >> 8);
    p[3] = static_cast<u8>(v);
}

inline void StoreBE64(u8* p, u64 v) {
    for (int i = 7; i >= 0; --i) {
        p[i] = static_cast<u8>(v & 0xFF);
        v >>= 8;
    }
}

inline u32 SubWord(u32 w) {
    return (static_cast<u32>(kSbox[(w >> 24) & 0xFF]) << 24) |
           (static_cast<u32>(kSbox[(w >> 16) & 0xFF]) << 16) |
           (static_cast<u32>(kSbox[(w >> 8) & 0xFF]) << 8) |
           static_cast<u32>(kSbox[w & 0xFF]);
}

inline u32 RotWord(u32 w) {
    return (w << 8) | (w >> 24);
}

inline void AddRoundKey(u8 s[16], const u32* rk) {
    for (int c = 0; c < 4; ++c) {
        u32 w = rk[c];
        s[c * 4 + 0] ^= static_cast<u8>(w >> 24);
        s[c * 4 + 1] ^= static_cast<u8>(w >> 16);
        s[c * 4 + 2] ^= static_cast<u8>(w >> 8);
        s[c * 4 + 3] ^= static_cast<u8>(w);
    }
}

inline void IncrementBE128(u8 ctr[16]) {
    for (int i = 15; i >= 0; --i) {
        if (++ctr[i] != 0) break;
    }
}

inline void MultiplyXtsTweak(u8 tweak[16]) {
    u8 carry = 0;
    for (int i = 0; i < 16; ++i) {
        u8 next_carry = static_cast<u8>(tweak[i] >> 7);
        tweak[i] = static_cast<u8>((tweak[i] << 1) | carry);
        carry = next_carry;
    }
    if (carry) {
        tweak[0] ^= 0x87;
    }
}

constexpr std::array<u32, 64> kSha256K = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

inline u32 Ror32(u32 v, u32 n) {
    return (v >> n) | (v << (32 - n));
}

}  // namespace

Aes128::Aes128(const Key128& key) {
    SetKey(key);
}

void Aes128::SetKey(const Key128& key) {
    for (int i = 0; i < 4; ++i) {
        enc_rk_[i] = LoadBE32(key.data() + i * 4);
    }
    for (int i = 4; i < 44; ++i) {
        u32 tmp = enc_rk_[i - 1];
        if ((i % 4) == 0) {
            tmp = SubWord(RotWord(tmp)) ^ (static_cast<u32>(kRcon[(i / 4) - 1]) << 24);
        }
        enc_rk_[i] = enc_rk_[i - 4] ^ tmp;
    }
    // Decryption uses reversed round keys (standard InvShiftRows / InvSubBytes / AddRoundKey / InvMixColumns)
    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c < 4; ++c) {
            dec_rk_[r * 4 + c] = enc_rk_[(10 - r) * 4 + c];
        }
    }
}

void Aes128::EncryptBlock(const u8 in[16], u8 out[16]) const {
    const u32* rk = enc_rk_.data();
    u32 s0 = LoadBE32(in + 0) ^ rk[0];
    u32 s1 = LoadBE32(in + 4) ^ rk[1];
    u32 s2 = LoadBE32(in + 8) ^ rk[2];
    u32 s3 = LoadBE32(in + 12) ^ rk[3];

    const auto& te0 = kAesTe.te0;
    const auto& te1 = kAesTe.te1;
    const auto& te2 = kAesTe.te2;
    const auto& te3 = kAesTe.te3;

    u32 t0, t1, t2, t3;
    for (int r = 1; r <= 7; r += 2) {
        const u32* k1 = rk + r * 4;
        t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFFu] ^ te2[(s2 >> 8) & 0xFFu] ^ te3[s3 & 0xFFu] ^ k1[0];
        t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFFu] ^ te2[(s3 >> 8) & 0xFFu] ^ te3[s0 & 0xFFu] ^ k1[1];
        t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFFu] ^ te2[(s0 >> 8) & 0xFFu] ^ te3[s1 & 0xFFu] ^ k1[2];
        t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFFu] ^ te2[(s1 >> 8) & 0xFFu] ^ te3[s2 & 0xFFu] ^ k1[3];

        const u32* k2 = k1 + 4;
        s0 = te0[t0 >> 24] ^ te1[(t1 >> 16) & 0xFFu] ^ te2[(t2 >> 8) & 0xFFu] ^ te3[t3 & 0xFFu] ^ k2[0];
        s1 = te0[t1 >> 24] ^ te1[(t2 >> 16) & 0xFFu] ^ te2[(t3 >> 8) & 0xFFu] ^ te3[t0 & 0xFFu] ^ k2[1];
        s2 = te0[t2 >> 24] ^ te1[(t3 >> 16) & 0xFFu] ^ te2[(t0 >> 8) & 0xFFu] ^ te3[t1 & 0xFFu] ^ k2[2];
        s3 = te0[t3 >> 24] ^ te1[(t0 >> 16) & 0xFFu] ^ te2[(t1 >> 8) & 0xFFu] ^ te3[t2 & 0xFFu] ^ k2[3];
    }

    // Round 9
    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFFu] ^ te2[(s2 >> 8) & 0xFFu] ^ te3[s3 & 0xFFu] ^ rk[36];
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFFu] ^ te2[(s3 >> 8) & 0xFFu] ^ te3[s0 & 0xFFu] ^ rk[37];
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFFu] ^ te2[(s0 >> 8) & 0xFFu] ^ te3[s1 & 0xFFu] ^ rk[38];
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFFu] ^ te2[(s1 >> 8) & 0xFFu] ^ te3[s2 & 0xFFu] ^ rk[39];

    // Round 10 (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
    s0 = (static_cast<u32>(kSbox[t0 >> 24]) << 24) |
         (static_cast<u32>(kSbox[(t1 >> 16) & 0xFFu]) << 16) |
         (static_cast<u32>(kSbox[(t2 >> 8) & 0xFFu]) << 8) |
         static_cast<u32>(kSbox[t3 & 0xFFu]);
    s1 = (static_cast<u32>(kSbox[t1 >> 24]) << 24) |
         (static_cast<u32>(kSbox[(t2 >> 16) & 0xFFu]) << 16) |
         (static_cast<u32>(kSbox[(t3 >> 8) & 0xFFu]) << 8) |
         static_cast<u32>(kSbox[t0 & 0xFFu]);
    s2 = (static_cast<u32>(kSbox[t2 >> 24]) << 24) |
         (static_cast<u32>(kSbox[(t3 >> 16) & 0xFFu]) << 16) |
         (static_cast<u32>(kSbox[(t0 >> 8) & 0xFFu]) << 8) |
         static_cast<u32>(kSbox[t1 & 0xFFu]);
    s3 = (static_cast<u32>(kSbox[t3 >> 24]) << 24) |
         (static_cast<u32>(kSbox[(t0 >> 16) & 0xFFu]) << 16) |
         (static_cast<u32>(kSbox[(t1 >> 8) & 0xFFu]) << 8) |
         static_cast<u32>(kSbox[t2 & 0xFFu]);

    StoreBE32(out + 0, s0 ^ rk[40]);
    StoreBE32(out + 4, s1 ^ rk[41]);
    StoreBE32(out + 8, s2 ^ rk[42]);
    StoreBE32(out + 12, s3 ^ rk[43]);
}

void Aes128::DecryptBlock(const u8 in[16], u8 out[16]) const {
    u8 s[16];
    std::memcpy(s, in, 16);
    AddRoundKey(s, dec_rk_.data());

    for (int r = 1; r <= 10; ++r) {
        // InvShiftRows
        u8 t;
        t = s[13]; s[13] = s[9]; s[9] = s[5]; s[5] = s[1]; s[1] = t;
        t = s[2]; s[2] = s[10]; s[10] = t; t = s[6]; s[6] = s[14]; s[14] = t;
        t = s[3]; s[3] = s[7]; s[7] = s[11]; s[11] = s[15]; s[15] = t;

        // InvSubBytes
        for (int i = 0; i < 16; ++i) s[i] = kInvSbox[s[i]];

        AddRoundKey(s, dec_rk_.data() + r * 4);

        // InvMixColumns (except final round)
        if (r < 10) {
            for (int c = 0; c < 4; ++c) {
                u8* col = s + c * 4;
                u8 a0 = col[0], a1 = col[1], a2 = col[2], a3 = col[3];
                col[0] = static_cast<u8>(GfMul(a0, 0x0e) ^ GfMul(a1, 0x0b) ^ GfMul(a2, 0x0d) ^ GfMul(a3, 0x09));
                col[1] = static_cast<u8>(GfMul(a0, 0x09) ^ GfMul(a1, 0x0e) ^ GfMul(a2, 0x0b) ^ GfMul(a3, 0x0d));
                col[2] = static_cast<u8>(GfMul(a0, 0x0d) ^ GfMul(a1, 0x09) ^ GfMul(a2, 0x0e) ^ GfMul(a3, 0x0b));
                col[3] = static_cast<u8>(GfMul(a0, 0x0b) ^ GfMul(a1, 0x0d) ^ GfMul(a2, 0x09) ^ GfMul(a3, 0x0e));
            }
        }
    }

    std::memcpy(out, s, 16);
}

void Aes128EcbEncrypt(const Key128& key, const u8* in, u8* out, std::size_t len) {
    Aes128 aes(key);
    for (std::size_t off = 0; off + 16 <= len; off += 16) {
        aes.EncryptBlock(in + off, out + off);
    }
}

void Aes128EcbDecrypt(const Key128& key, const u8* in, u8* out, std::size_t len) {
    Aes128 aes(key);
    for (std::size_t off = 0; off + 16 <= len; off += 16) {
        aes.DecryptBlock(in + off, out + off);
    }
}

void Aes128CtrCrypt(const Key128& key, const u8 iv[16], const u8* in, u8* out, std::size_t len) {
    Aes128 aes(key);
    u8 ctr[16];
    std::memcpy(ctr, iv, 16);
    u8 keystream[16];
    std::size_t off = 0;
    while (off < len) {
        aes.EncryptBlock(ctr, keystream);
        IncrementBE128(ctr);
        std::size_t chunk = std::min<std::size_t>(16, len - off);
        for (std::size_t i = 0; i < chunk; ++i) {
            out[off + i] = static_cast<u8>(in[off + i] ^ keystream[i]);
        }
        off += chunk;
    }
}

void Aes128::CtrCryptSection(u64 upper_iv, u64 section_file_offset,
                             const u8* in, u8* out, std::size_t len) const {
    if (len == 0) return;
    u64 block_idx = section_file_offset >> 4;
    std::size_t sub_off = static_cast<std::size_t>(section_file_offset & 0xF);

    u8 ctr[16];
    StoreBE64(ctr, upper_iv);
    StoreBE64(ctr + 8, block_idx);

    u8 keystream[16];
    std::size_t pos = 0;
    if (sub_off != 0) {
        EncryptBlock(ctr, keystream);
        IncrementBE128(ctr);
        const std::size_t chunk = std::min<std::size_t>(16 - sub_off, len);
        for (std::size_t i = 0; i < chunk; ++i) {
            out[i] = static_cast<u8>(in[i] ^ keystream[sub_off + i]);
        }
        pos += chunk;
    }

    while (pos + 16 <= len) {
        EncryptBlock(ctr, keystream);
        IncrementBE128(ctr);
        u64 a0, a1, k0, k1;
        std::memcpy(&a0, in + pos, 8);
        std::memcpy(&a1, in + pos + 8, 8);
        std::memcpy(&k0, keystream, 8);
        std::memcpy(&k1, keystream + 8, 8);
        a0 ^= k0;
        a1 ^= k1;
        std::memcpy(out + pos, &a0, 8);
        std::memcpy(out + pos + 8, &a1, 8);
        pos += 16;
    }

    if (pos < len) {
        EncryptBlock(ctr, keystream);
        const std::size_t rem = len - pos;
        for (std::size_t i = 0; i < rem; ++i) {
            out[pos + i] = static_cast<u8>(in[pos + i] ^ keystream[i]);
        }
    }
}

void Aes128CtrCryptSection(const Key128& key, u64 upper_iv, u64 section_file_offset,
                           const u8* in, u8* out, std::size_t len) {
    if (len == 0) return;
    Aes128 aes(key);
    aes.CtrCryptSection(upper_iv, section_file_offset, in, out, len);
}

void Aes128XtsDecrypt(const Key128& data_key, const Key128& tweak_key,
                      u64 first_sector, std::size_t sector_size,
                      const u8* in, u8* out, std::size_t len) {
    if (len == 0 || sector_size == 0 || (sector_size % 16) != 0) return;
    Aes128 aes_data(data_key);
    Aes128 aes_tweak(tweak_key);

    u64 sector = first_sector;
    std::size_t pos = 0;
    while (pos < len) {
        u8 iv[16] = {};
        // Switch XTS uses big-endian sector number in bytes [8..15]
        StoreBE64(iv + 8, sector);
        u8 tweak[16];
        aes_tweak.EncryptBlock(iv, tweak);

        std::size_t sec_bytes = std::min(sector_size, len - pos);
        for (std::size_t off = 0; off + 16 <= sec_bytes; off += 16) {
            u8 tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = static_cast<u8>(in[pos + off + i] ^ tweak[i]);
            aes_data.DecryptBlock(tmp, tmp);
            for (int i = 0; i < 16; ++i) out[pos + off + i] = static_cast<u8>(tmp[i] ^ tweak[i]);
            MultiplyXtsTweak(tweak);
        }
        pos += sec_bytes;
        ++sector;
    }
}

void Aes128XtsEncrypt(const Key128& data_key, const Key128& tweak_key,
                      u64 first_sector, std::size_t sector_size,
                      const u8* in, u8* out, std::size_t len) {
    if (len == 0 || sector_size == 0 || (sector_size % 16) != 0) return;
    Aes128 aes_data(data_key);
    Aes128 aes_tweak(tweak_key);

    u64 sector = first_sector;
    std::size_t pos = 0;
    while (pos < len) {
        u8 iv[16] = {};
        StoreBE64(iv + 8, sector);
        u8 tweak[16];
        aes_tweak.EncryptBlock(iv, tweak);

        std::size_t sec_bytes = std::min(sector_size, len - pos);
        for (std::size_t off = 0; off + 16 <= sec_bytes; off += 16) {
            u8 tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = static_cast<u8>(in[pos + off + i] ^ tweak[i]);
            aes_data.EncryptBlock(tmp, tmp);
            for (int i = 0; i < 16; ++i) out[pos + off + i] = static_cast<u8>(tmp[i] ^ tweak[i]);
            MultiplyXtsTweak(tweak);
        }
        pos += sec_bytes;
        ++sector;
    }
}

Sha256::Sha256() {
    Reset();
}

void Sha256::Reset() {
    state_ = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    bit_len_ = 0;
    buf_len_ = 0;
}

void Sha256::Transform(const u8 block[64]) {
    u32 w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = LoadBE32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        u32 s0 = Ror32(w[i - 15], 7) ^ Ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        u32 s1 = Ror32(w[i - 2], 17) ^ Ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    u32 a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    u32 e = state_[4], f = state_[5], g = state_[6], h = state_[7];

    for (int i = 0; i < 64; ++i) {
        u32 s1 = Ror32(e, 6) ^ Ror32(e, 11) ^ Ror32(e, 25);
        u32 ch = (e & f) ^ (~e & g);
        u32 t1 = h + s1 + ch + kSha256K[i] + w[i];
        u32 s0 = Ror32(a, 2) ^ Ror32(a, 13) ^ Ror32(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = s0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256::Update(const void* data, std::size_t len) {
    const u8* p = static_cast<const u8*>(data);
    while (len > 0) {
        std::size_t take = std::min(len, 64 - buf_len_);
        std::memcpy(buf_.data() + buf_len_, p, take);
        buf_len_ += take;
        p += take;
        len -= take;
        if (buf_len_ == 64) {
            Transform(buf_.data());
            bit_len_ += 512;
            buf_len_ = 0;
        }
    }
}

Sha256Digest Sha256::Final() {
    u64 total_bits = bit_len_ + static_cast<u64>(buf_len_) * 8;
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
        std::memset(buf_.data() + buf_len_, 0, 64 - buf_len_);
        Transform(buf_.data());
        buf_len_ = 0;
    }
    std::memset(buf_.data() + buf_len_, 0, 56 - buf_len_);
    StoreBE64(buf_.data() + 56, total_bits);
    Transform(buf_.data());

    Sha256Digest out{};
    for (int i = 0; i < 8; ++i) {
        StoreBE32(out.data() + i * 4, state_[i]);
    }
    return out;
}

Sha256Digest Sha256::Hash(const void* data, std::size_t len) {
    Sha256 sha;
    sha.Update(data, len);
    return sha.Final();
}

namespace {

constexpr std::size_t kRsa2048Limbs = 64;
using BigU2048 = std::array<u32, kRsa2048Limbs>;

BigU2048 LoadBigEndian2048(const Rsa2048Block& bytes) {
    BigU2048 out{};
    for (std::size_t i = 0; i < kRsa2048Limbs; ++i) {
        out[kRsa2048Limbs - 1 - i] = LoadBE32(bytes.data() + i * 4);
    }
    return out;
}

void StoreBigEndian2048(const BigU2048& val, Rsa2048Block& out) {
    for (std::size_t i = 0; i < kRsa2048Limbs; ++i) {
        StoreBE32(out.data() + i * 4, val[kRsa2048Limbs - 1 - i]);
    }
}

int Cmp2048(const BigU2048& a, const BigU2048& b) {
    for (std::size_t i = kRsa2048Limbs; i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

void SubInPlace2048(BigU2048& a, const BigU2048& b) {
    u64 borrow = 0;
    for (std::size_t i = 0; i < kRsa2048Limbs; ++i) {
        u64 diff = static_cast<u64>(a[i]) - static_cast<u64>(b[i]) - borrow;
        a[i] = static_cast<u32>(diff);
        borrow = (diff >> 63) & 1ULL;
    }
}

bool IsGreaterThanOne2048(const BigU2048& a) {
    for (std::size_t i = 1; i < kRsa2048Limbs; ++i) {
        if (a[i] != 0) return true;
    }
    return a[0] > 1;
}

BigU2048 MontMul2048(const BigU2048& a, const BigU2048& b, const BigU2048& mod, u32 n0_prime) {
    std::array<u32, kRsa2048Limbs + 1> t{};
    for (std::size_t i = 0; i < kRsa2048Limbs; ++i) {
        const u64 ai = a[i];
        u64 c = 0;
        for (std::size_t j = 0; j < kRsa2048Limbs; ++j) {
            u64 prod = ai * static_cast<u64>(b[j]) + static_cast<u64>(t[j]) + c;
            t[j] = static_cast<u32>(prod);
            c = prod >> 32;
        }
        u64 sum = static_cast<u64>(t[kRsa2048Limbs]) + c;
        t[kRsa2048Limbs] = static_cast<u32>(sum);
        const u32 t_extra = static_cast<u32>(sum >> 32);

        const u64 m = static_cast<u32>(t[0] * n0_prime);
        u64 prod0 = m * static_cast<u64>(mod[0]) + static_cast<u64>(t[0]);
        c = prod0 >> 32;
        for (std::size_t j = 1; j < kRsa2048Limbs; ++j) {
            u64 prod = m * static_cast<u64>(mod[j]) + static_cast<u64>(t[j]) + c;
            t[j - 1] = static_cast<u32>(prod);
            c = prod >> 32;
        }
        sum = static_cast<u64>(t[kRsa2048Limbs]) + c;
        t[kRsa2048Limbs - 1] = static_cast<u32>(sum);
        t[kRsa2048Limbs] = t_extra + static_cast<u32>(sum >> 32);
    }

    BigU2048 res{};
    std::memcpy(res.data(), t.data(), kRsa2048Limbs * sizeof(u32));
    if (t[kRsa2048Limbs] != 0 || Cmp2048(res, mod) >= 0) {
        SubInPlace2048(res, mod);
    }
    return res;
}

void ApplyMgf1Sha256Xor(u8* target, std::size_t target_len, const u8* seed, std::size_t seed_len) {
    u32 counter = 0;
    std::size_t pos = 0;
    while (pos < target_len) {
        u8 ctr_be[4];
        StoreBE32(ctr_be, counter++);
        Sha256 sha;
        sha.Update(seed, seed_len);
        sha.Update(ctr_be, 4);
        Sha256Digest digest = sha.Final();
        const std::size_t take = std::min<std::size_t>(digest.size(), target_len - pos);
        for (std::size_t i = 0; i < take; ++i) {
            target[pos + i] ^= digest[i];
        }
        pos += take;
    }
}

}  // namespace

bool Rsa2048ModExp(const Rsa2048Block& base, const Rsa2048Block& exp,
                   const Rsa2048Block& modulus, Rsa2048Block& out) {
    const BigU2048 mod = LoadBigEndian2048(modulus);
    if ((mod[0] & 1u) == 0 || !IsGreaterThanOne2048(mod)) {
        return false;
    }

    BigU2048 s = LoadBigEndian2048(base);
    if (Cmp2048(s, mod) >= 0) {
        // Reduce once if base >= modulus; reject wildly out-of-range inputs
        SubInPlace2048(s, mod);
        if (Cmp2048(s, mod) >= 0) return false;
    }

    // Compute n0_prime = -mod[0]^(-1) mod 2^32 via Hensel lifting
    u32 inv = 1;
    for (int i = 0; i < 5; ++i) {
        inv *= 2u - mod[0] * inv;
    }
    const u32 n0_prime = 0u - inv;

    // Compute R^2 mod N = 2^4096 mod N via repeated doubling
    BigU2048 r2{};
    r2[0] = 1;
    for (int bit = 0; bit < 4096; ++bit) {
        u32 carry = 0;
        for (std::size_t i = 0; i < kRsa2048Limbs; ++i) {
            u32 next_carry = r2[i] >> 31;
            r2[i] = (r2[i] << 1) | carry;
            carry = next_carry;
        }
        if (carry != 0 || Cmp2048(r2, mod) >= 0) {
            SubInPlace2048(r2, mod);
        }
    }

    BigU2048 one{};
    one[0] = 1;

    const BigU2048 base_mont = MontMul2048(s, r2, mod, n0_prime);
    BigU2048 acc = MontMul2048(one, r2, mod, n0_prime);

    const BigU2048 e = LoadBigEndian2048(exp);
    // Find highest set bit in exponent to skip leading zeros
    int top_bit = -1;
    for (int limb = static_cast<int>(kRsa2048Limbs) - 1; limb >= 0; --limb) {
        if (e[static_cast<std::size_t>(limb)] != 0) {
            for (int b = 31; b >= 0; --b) {
                if ((e[static_cast<std::size_t>(limb)] >> b) & 1u) {
                    top_bit = limb * 32 + b;
                    break;
                }
            }
            break;
        }
    }

    for (int bit = top_bit; bit >= 0; --bit) {
        acc = MontMul2048(acc, acc, mod, n0_prime);
        if ((e[static_cast<std::size_t>(bit / 32)] >> (bit % 32)) & 1u) {
            acc = MontMul2048(acc, base_mont, mod, n0_prime);
        }
    }

    const BigU2048 result = MontMul2048(acc, one, mod, n0_prime);
    StoreBigEndian2048(result, out);
    return true;
}

bool Rsa2048OaepSha256Decrypt(const Rsa2048Block& ciphertext,
                              const Rsa2048Block& private_exp,
                              const Rsa2048Block& modulus,
                              u8* out, std::size_t out_max, std::size_t& out_len) {
    out_len = 0;
    Rsa2048Block em{};
    if (!Rsa2048ModExp(ciphertext, private_exp, modulus, em)) {
        return false;
    }

    // RFC 8017 Section 7.1.2: EM = Y || maskedSeed (32 B) || maskedDB (223 B)
    if (em[0] != 0x00) {
        return false;
    }

    constexpr std::size_t kHashLen = 32;
    constexpr std::size_t kDbLen = em.size() - 1 - kHashLen;  // 223 = 0xDF
    u8* seed = em.data() + 1;
    u8* db = em.data() + 1 + kHashLen;

    ApplyMgf1Sha256Xor(seed, kHashLen, db, kDbLen);
    ApplyMgf1Sha256Xor(db, kDbLen, seed, kHashLen);

    // Verify lHash == SHA256("")
    const Sha256Digest empty_hash = Sha256::Hash("", 0);
    u8 hash_diff = 0;
    for (std::size_t i = 0; i < kHashLen; ++i) {
        hash_diff |= static_cast<u8>(db[i] ^ empty_hash[i]);
    }
    if (hash_diff != 0) {
        return false;
    }

    // Parse PS (0x00*) || 0x01 || M
    std::size_t idx = kHashLen;
    while (idx < kDbLen && db[idx] == 0x00) {
        ++idx;
    }
    if (idx >= kDbLen || db[idx] != 0x01) {
        return false;
    }
    ++idx;

    const std::size_t msg_len = kDbLen - idx;
    if (msg_len == 0 || msg_len > out_max) {
        return false;
    }
    std::memcpy(out, db + idx, msg_len);
    out_len = msg_len;
    return true;
}

}  // namespace wasmnx::runtime::fs
