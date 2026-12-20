#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/crypto.hpp"

namespace wasmnx::runtime::fs {

// Parses Switch prod.keys / title.keys in memory and derives NCA header, area, and title keys.
// SECURITY: Never prints, logs, or exposes key material to stdout/stderr/logs.
class KeyStore {
public:
    static constexpr std::size_t kMaxKeyGenerations = 32;
    static constexpr std::size_t kMasterKeyVectorCount = 0x17;  // Generations 0x00..0x16 (FW 1.0.0 .. 23.0.0+)

    bool LoadProdKeysText(std::string_view text);
    bool LoadProdKeysFile(const std::string& path);

    bool LoadTitleKeysText(std::string_view text);
    bool LoadTitleKeysFile(const std::string& path);

    // Populate older master keys from the highest valid master_key_XX via AES-128-ECB vector chain,
    // then derive header_key, titlekek_XX, and key_area_key_{application,ocean,system}_XX.
    void DeriveKeys();

    bool TestKeyGeneration(std::size_t gen) const;
    bool PopulateOldMasterKeys();

    // Testable helpers accepting custom vector tables (no secret keys embedded in tests)
    static bool TestKeyGenerationWithVectors(const Key128& candidate_key, std::size_t gen,
                                             std::span<const Key128> vectors);
    bool PopulateOldMasterKeysWithVectors(std::span<const Key128> vectors);

    // Register a decrypted or ticket-encrypted title key for a 16-byte RightsId
    void AddDecryptedTitleKey(const Key128& rights_id, const Key128& title_key);
    bool ParseAndAddTicket(std::span<const u8> ticket_bytes);

    bool HasHeaderKey() const { return has_header_key_; }
    Key256 GetHeaderKey() const { return header_key_; }
    std::optional<Key128> GetMasterKey(std::size_t gen) const;

    // key_index: 0=application, 1=ocean, 2=system
    // key_gen_raw: NcaHeader::GetProperKeyGeneration() (0 or 1 -> index 0, 2 -> index 1, ...)
    std::optional<Key128> GetKeyAreaKey(u8 key_index, u8 key_gen_raw) const;
    std::optional<Key128> GetTitleKek(u8 key_gen_raw) const;
    std::optional<Key128> GetTitleKey(const Key128& rights_id, u8 key_gen_raw) const;

    static u8 NormalizeKeyGen(u8 key_gen_raw) {
        return key_gen_raw > 0 ? static_cast<u8>(key_gen_raw - 1) : 0;
    }

private:
    struct RightsIdHash {
        std::size_t operator()(const Key128& k) const noexcept {
            u64 a = 0, b = 0;
            for (int i = 0; i < 8; ++i) a = (a << 8) | k[i];
            for (int i = 8; i < 16; ++i) b = (b << 8) | k[i];
            return static_cast<std::size_t>(a ^ (b * 0x9e3779b97f4a7c15ULL));
        }
    };

    static bool ParseHex(std::string_view hex, u8* out, std::size_t expected_bytes);
    static std::string_view Trim(std::string_view s);
    static bool ParseIndexedKey(std::string_view name, std::string_view prefix, u8& out_idx);

    bool has_header_key_ = false;
    Key256 header_key_{};

    std::optional<Key128> aes_kek_gen_source_;
    std::optional<Key128> aes_key_gen_source_;
    std::optional<Key128> header_kek_source_;
    std::optional<Key256> header_key_source_;
    std::optional<Key128> titlekek_source_;
    std::array<std::optional<Key128>, 3> key_area_key_sources_;

    std::array<std::optional<Key128>, kMaxKeyGenerations> master_keys_;
    std::array<std::optional<Key128>, kMaxKeyGenerations> titlekeks_;
    std::array<std::array<std::optional<Key128>, kMaxKeyGenerations>, 3> key_area_keys_;

    // Console ETicket RSA-2048 keypairs for personalized ticket decryption (supports multiple consoles)
    struct EticketRsaKeyPair {
        Rsa2048Block private_exp{};  // D (256 B BE)
        Rsa2048Block modulus{};      // N (256 B BE)
        Key128 public_exp{};         // E (16 B, first 4 B BE)
    };
    void AddEticketRsaKeyPair(const EticketRsaKeyPair& kp);

    std::vector<EticketRsaKeyPair> eticket_rsa_keypairs_;
    std::optional<Key128> eticket_rsa_kek_;
    std::vector<std::array<u8, 576>> eticket_extended_keks_;

    // Decrypted title keys (from title.keys or decrypted from .tik)
    std::unordered_map<Key128, Key128, RightsIdHash> decrypted_title_keys_;
    // Encrypted title keys from tickets (if loaded before prod.keys)
    struct EncryptedTicketKey {
        Key128 enc_key{};
        u8 key_gen_raw = 0;
    };
    std::unordered_map<Key128, EncryptedTicketKey, RightsIdHash> encrypted_title_keys_;
};

}  // namespace wasmnx::runtime::fs
