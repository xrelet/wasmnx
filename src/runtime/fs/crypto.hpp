#pragma once

#include <array>
#include <cstddef>
#include <span>

#include "common/types.hpp"

namespace wasmnx::runtime::fs {

using Key128 = std::array<u8, 16>;
using Key256 = std::array<u8, 32>;
using Sha256Digest = std::array<u8, 32>;
using Rsa2048Block = std::array<u8, 256>;

// Pure portable C++20 AES-128 cipher (no external crypto library dependencies)
class Aes128 {
public:
    Aes128() = default;
    explicit Aes128(const Key128& key);

    void SetKey(const Key128& key);
    void EncryptBlock(const u8 in[16], u8 out[16]) const;
    void DecryptBlock(const u8 in[16], u8 out[16]) const;
    void CtrCryptSection(u64 upper_iv, u64 section_file_offset,
                         const u8* in, u8* out, std::size_t len) const;

private:
    std::array<u32, 44> enc_rk_{};
    std::array<u32, 44> dec_rk_{};
};

// One-shot AES-128 ECB
void Aes128EcbEncrypt(const Key128& key, const u8* in, u8* out, std::size_t len);
void Aes128EcbDecrypt(const Key128& key, const u8* in, u8* out, std::size_t len);

// AES-128 CTR with 128-bit big-endian counter (matches Nintendo Switch / Horizon)
// counter_iv is initial 16-byte big-endian counter for byte 0 of this call (block-aligned),
// OR use Aes128CtrCryptAtOffset for arbitrary byte offsets within an NCA section!
void Aes128CtrCrypt(const Key128& key, const u8 iv[16], const u8* in, u8* out, std::size_t len);

// Convenience: build Switch NCA CTR IV (upper_iv BE64 || (abs_offset >> 4) BE64) and decrypt arbitrary offset/len
void Aes128CtrCryptSection(const Key128& key, u64 upper_iv, u64 section_file_offset,
                           const u8* in, u8* out, std::size_t len);

// Nintendo Switch AES-128-XTS (big-endian 64-bit sector number in tweak[8..15], 0x200 sector size)
void Aes128XtsDecrypt(const Key128& data_key, const Key128& tweak_key,
                      u64 first_sector, std::size_t sector_size,
                      const u8* in, u8* out, std::size_t len);
void Aes128XtsEncrypt(const Key128& data_key, const Key128& tweak_key,
                      u64 first_sector, std::size_t sector_size,
                      const u8* in, u8* out, std::size_t len);

// Pure portable C++20 SHA-256
class Sha256 {
public:
    Sha256();
    void Reset();
    void Update(const void* data, std::size_t len);
    Sha256Digest Final();

    static Sha256Digest Hash(const void* data, std::size_t len);

private:
    void Transform(const u8 block[64]);

    std::array<u32, 8> state_{};
    u64 bit_len_ = 0;
    std::array<u8, 64> buf_{};
    std::size_t buf_len_ = 0;
};

// Pure portable C++20 2048-bit RSA modular exponentiation: out = base^exp mod modulus.
// All operands are 256-byte big-endian unsigned integers; modulus must be odd and > 1.
bool Rsa2048ModExp(const Rsa2048Block& base, const Rsa2048Block& exp,
                   const Rsa2048Block& modulus, Rsa2048Block& out);

// RFC 8017 RSAES-OAEP-SHA256 decryption (empty label) for 2048-bit keys.
// Writes up to out_max bytes into out and sets out_len on success.
bool Rsa2048OaepSha256Decrypt(const Rsa2048Block& ciphertext,
                              const Rsa2048Block& private_exp,
                              const Rsa2048Block& modulus,
                              u8* out, std::size_t out_max, std::size_t& out_len);

}  // namespace wasmnx::runtime::fs
