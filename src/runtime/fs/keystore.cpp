#include "runtime/fs/keystore.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>

namespace wasmnx::runtime::fs {

namespace {

// Production Master Key backward derivation vectors (Atmosphere fusee / LibHac):
// Entry 0 is AES-128-ECB(MK_00, 0^16); entry i (i >= 1) is AES-128-ECB(MK_i, MK_{i-1}).
// Covers 23 generations (0x00 .. 0x16, Firmware 1.0.0 through 23.0.0+).
constexpr std::array<Key128, KeyStore::kMasterKeyVectorCount> kMasterKeyVectorsProd = {{
    { 0x0C, 0xF0, 0x59, 0xAC, 0x85, 0xF6, 0x26, 0x65, 0xE1, 0xE9, 0x19, 0x55, 0xE6, 0xF2, 0x67, 0x3D },  // 0x00
    { 0x29, 0x4C, 0x04, 0xC8, 0xEB, 0x10, 0xED, 0x9D, 0x51, 0x64, 0x97, 0xFB, 0xF3, 0x4D, 0x50, 0xDD },  // 0x01
    { 0xDE, 0xCF, 0xEB, 0xEB, 0x10, 0xAE, 0x74, 0xD8, 0xAD, 0x7C, 0xF4, 0x9E, 0x62, 0xE0, 0xE8, 0x72 },  // 0x02
    { 0x0A, 0x0D, 0xDF, 0x34, 0x22, 0x06, 0x6C, 0xA4, 0xE6, 0xB1, 0xEC, 0x71, 0x85, 0xCA, 0x4E, 0x07 },  // 0x03
    { 0x6E, 0x7D, 0x2D, 0xC3, 0x0F, 0x59, 0xC8, 0xFA, 0x87, 0xA8, 0x2E, 0xD5, 0x89, 0x5E, 0xF3, 0xE9 },  // 0x04
    { 0xEB, 0xF5, 0x6F, 0x83, 0x61, 0x9E, 0xF8, 0xFA, 0xE0, 0x87, 0xD7, 0xA1, 0x4E, 0x25, 0x36, 0xEE },  // 0x05
    { 0x1E, 0x1E, 0x22, 0xC0, 0x5A, 0x33, 0x3C, 0xB9, 0x0B, 0xA9, 0x03, 0x04, 0xBA, 0xDB, 0x07, 0x57 },  // 0x06
    { 0xA4, 0xD4, 0x52, 0x6F, 0xD1, 0xE4, 0x36, 0xAA, 0x9F, 0xCB, 0x61, 0x27, 0x1C, 0x67, 0x65, 0x1F },  // 0x07
    { 0xEA, 0x60, 0xB3, 0xEA, 0xCE, 0x8F, 0x24, 0x46, 0x7D, 0x33, 0x9C, 0xD1, 0xBC, 0x24, 0x98, 0x29 },  // 0x08
    { 0x4D, 0xD9, 0x98, 0x42, 0x45, 0x0D, 0xB1, 0x3C, 0x52, 0x0C, 0x9A, 0x44, 0xBB, 0xAD, 0xAF, 0x80 },  // 0x09
    { 0xB8, 0x96, 0x9E, 0x4A, 0x00, 0x0D, 0xD6, 0x28, 0xB3, 0xD1, 0xDB, 0x68, 0x5F, 0xFB, 0xE1, 0x2A },  // 0x0A
    { 0xC1, 0x8D, 0x16, 0xBB, 0x2A, 0xE4, 0x1D, 0xD4, 0xC2, 0xC1, 0xB6, 0x40, 0x94, 0x35, 0x63, 0x98 },  // 0x0B
    { 0xA3, 0x24, 0x65, 0x75, 0xEA, 0xCC, 0x6E, 0x8D, 0xFB, 0x5A, 0x16, 0x50, 0x74, 0xD2, 0x15, 0x06 },  // 0x0C
    { 0x83, 0x67, 0xAF, 0x01, 0xCF, 0x93, 0xA1, 0xAB, 0x80, 0x45, 0xF7, 0x3F, 0x72, 0xFD, 0x3B, 0x38 },  // 0x0D
    { 0xB1, 0x81, 0xA6, 0x0D, 0x72, 0xC7, 0xEE, 0x15, 0x21, 0xF3, 0xC0, 0xB5, 0x6B, 0x61, 0x6D, 0xE7 },  // 0x0E
    { 0xAF, 0x11, 0x4C, 0x67, 0x17, 0x7A, 0x52, 0x43, 0xF7, 0x70, 0x2F, 0xC7, 0xEF, 0x81, 0x72, 0x16 },  // 0x0F
    { 0x25, 0x12, 0x8B, 0xCB, 0xB5, 0x46, 0xA1, 0xF8, 0xE0, 0x52, 0x15, 0xB7, 0x0B, 0x57, 0x00, 0xBD },  // 0x10
    { 0x58, 0x15, 0xD2, 0xF6, 0x8A, 0xE8, 0x19, 0xAB, 0xFB, 0x2D, 0x52, 0x9D, 0xE7, 0x55, 0xF3, 0x93 },  // 0x11
    { 0x4A, 0x01, 0x3B, 0xC7, 0x44, 0x6E, 0x45, 0xBD, 0xE6, 0x5E, 0x2B, 0xEC, 0x07, 0x37, 0x52, 0x86 },  // 0x12
    { 0x97, 0xE4, 0x11, 0xAB, 0x22, 0x72, 0x1A, 0x1F, 0x70, 0x5C, 0x00, 0xB3, 0x96, 0x30, 0x05, 0x28 },  // 0x13
    { 0xF7, 0x92, 0xC0, 0xEC, 0xF3, 0xA4, 0x8C, 0xB7, 0x0D, 0xB3, 0xF3, 0xAB, 0x10, 0x9B, 0x18, 0xBA },  // 0x14
    { 0x14, 0xCB, 0x60, 0x29, 0x3D, 0xE0, 0xFB, 0xF2, 0x5B, 0x60, 0xB6, 0xC5, 0x2E, 0x77, 0x8F, 0x98 },  // 0x15
    { 0x26, 0x87, 0xDF, 0x21, 0x44, 0xD4, 0x5F, 0x4E, 0x61, 0x03, 0x9E, 0xF3, 0x40, 0x04, 0xC3, 0x87 },  // 0x16
}};

bool IsZeroKey(const Key128& key) {
    u8 acc = 0;
    for (u8 b : key) acc |= b;
    return acc == 0;
}

int HexVal(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

Key128 GenerateAesKek(const Key128& master_key, const Key128& kek_source,
                      const Key128& aes_kek_gen_source, const Key128& aes_key_gen_source) {
    Key128 kek{};
    Aes128EcbDecrypt(master_key, aes_kek_gen_source.data(), kek.data(), 16);
    Key128 src_kek{};
    Aes128EcbDecrypt(kek, kek_source.data(), src_kek.data(), 16);
    Key128 out{};
    Aes128EcbDecrypt(src_kek, aes_key_gen_source.data(), out.data(), 16);
    return out;
}

}  // namespace

std::string_view KeyStore::Trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

bool KeyStore::ParseHex(std::string_view hex, u8* out, std::size_t expected_bytes) {
    if (hex.size() != expected_bytes * 2) return false;
    for (std::size_t i = 0; i < expected_bytes; ++i) {
        int hi = HexVal(hex[i * 2]);
        int lo = HexVal(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<u8>((hi << 4) | lo);
    }
    return true;
}

bool KeyStore::ParseIndexedKey(std::string_view name, std::string_view prefix, u8& out_idx) {
    if (name.size() != prefix.size() + 2) return false;
    if (name.substr(0, prefix.size()) != prefix) return false;
    int hi = HexVal(name[prefix.size()]);
    int lo = HexVal(name[prefix.size() + 1]);
    if (hi < 0 || lo < 0) return false;
    u32 idx = static_cast<u32>((hi << 4) | lo);
    if (idx >= kMaxKeyGenerations) return false;
    out_idx = static_cast<u8>(idx);
    return true;
}

bool KeyStore::LoadProdKeysText(std::string_view text) {
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = Trim(text.substr(pos, nl - pos));
        pos = nl + 1;

        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;

        std::string_view name = Trim(line.substr(0, eq));
        std::string_view val = Trim(line.substr(eq + 1));

        // Strip trailing inline comments if any
        if (std::size_t hash = val.find('#'); hash != std::string_view::npos) {
            val = Trim(val.substr(0, hash));
        }

        u8 idx = 0;
        if (name == "header_key") {
            Key256 k{};
            if (ParseHex(val, k.data(), 32)) {
                header_key_ = k;
                has_header_key_ = true;
            }
        } else if (name == "header_kek_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) header_kek_source_ = k;
        } else if (name == "header_key_source") {
            Key256 k{};
            if (ParseHex(val, k.data(), 32)) header_key_source_ = k;
        } else if (name == "aes_kek_generation_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) aes_kek_gen_source_ = k;
        } else if (name == "aes_key_generation_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) aes_key_gen_source_ = k;
        } else if (name == "titlekek_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) titlekek_source_ = k;
        } else if (name == "key_area_key_application_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) key_area_key_sources_[0] = k;
        } else if (name == "key_area_key_ocean_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) key_area_key_sources_[1] = k;
        } else if (name == "key_area_key_system_source") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) key_area_key_sources_[2] = k;
        } else if (name == "eticket_rsa_keypair" ||
                   (name.size() > 20 && name.substr(0, 20) == "eticket_rsa_keypair_")) {
            std::array<u8, 528> raw{};
            if (ParseHex(val, raw.data(), raw.size())) {
                EticketRsaKeyPair kp{};
                std::memcpy(kp.private_exp.data(), raw.data(), 256);
                std::memcpy(kp.modulus.data(), raw.data() + 256, 256);
                std::memcpy(kp.public_exp.data(), raw.data() + 512, 16);
                AddEticketRsaKeyPair(kp);
            }
        } else if (name == "eticket_rsa_kek") {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) eticket_rsa_kek_ = k;
        } else if (name == "eticket_extended_kek" ||
                   (name.size() > 21 && name.substr(0, 21) == "eticket_extended_kek_")) {
            std::array<u8, 576> raw{};
            if (ParseHex(val, raw.data(), raw.size())) {
                if (std::find(eticket_extended_keks_.begin(), eticket_extended_keks_.end(), raw) ==
                    eticket_extended_keks_.end()) {
                    eticket_extended_keks_.push_back(raw);
                }
            }
        } else if (ParseIndexedKey(name, "master_key_", idx)) {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) master_keys_[idx] = k;
        } else if (ParseIndexedKey(name, "titlekek_", idx)) {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) titlekeks_[idx] = k;
        } else if (ParseIndexedKey(name, "key_area_key_application_", idx)) {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) key_area_keys_[0][idx] = k;
        } else if (ParseIndexedKey(name, "key_area_key_ocean_", idx)) {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) key_area_keys_[1][idx] = k;
        } else if (ParseIndexedKey(name, "key_area_key_system_", idx)) {
            Key128 k{};
            if (ParseHex(val, k.data(), 16)) key_area_keys_[2][idx] = k;
        }
    }
    DeriveKeys();
    return has_header_key_;
}

bool KeyStore::LoadProdKeysFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    return LoadProdKeysText(ss.str());
}

bool KeyStore::LoadTitleKeysText(std::string_view text) {
    std::size_t pos = 0;
    bool loaded_any = false;
    while (pos < text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) nl = text.size();
        std::string_view line = Trim(text.substr(pos, nl - pos));
        pos = nl + 1;

        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;

        std::string_view rid_hex = Trim(line.substr(0, eq));
        std::string_view key_hex = Trim(line.substr(eq + 1));
        Key128 rid{}, key{};
        if (ParseHex(rid_hex, rid.data(), 16) && ParseHex(key_hex, key.data(), 16)) {
            // Standard Switch title.keys entries (Lockpick_RCM / LibHac ExternalKeySet) store
            // the titlekek-encrypted title key; decrypted on lookup using derived titlekek_XX.
            if (encrypted_title_keys_.find(rid) == encrypted_title_keys_.end()) {
                encrypted_title_keys_[rid] = EncryptedTicketKey{key, 0};
            }
            loaded_any = true;
        }
    }
    return loaded_any;
}

bool KeyStore::LoadTitleKeysFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    return LoadTitleKeysText(ss.str());
}

bool KeyStore::TestKeyGenerationWithVectors(const Key128& candidate_key, std::size_t gen,
                                            std::span<const Key128> vectors) {
    if (gen >= vectors.size() || IsZeroKey(candidate_key)) {
        return false;
    }

    Key128 key = candidate_key;
    for (std::size_t i = gen; i > 0; --i) {
        Key128 next{};
        Aes128EcbDecrypt(key, vectors[i].data(), next.data(), 16);
        key = next;
    }

    Key128 check{};
    Aes128EcbDecrypt(key, vectors[0].data(), check.data(), 16);
    return IsZeroKey(check);
}

bool KeyStore::TestKeyGeneration(std::size_t gen) const {
    if (gen >= kMasterKeyVectorCount || gen >= kMaxKeyGenerations) {
        return false;
    }
    if (!master_keys_[gen]) {
        return false;
    }
    return TestKeyGenerationWithVectors(*master_keys_[gen], gen, kMasterKeyVectorsProd);
}

bool KeyStore::PopulateOldMasterKeysWithVectors(std::span<const Key128> vectors) {
    const std::size_t limit = std::min(vectors.size(), kMaxKeyGenerations);
    if (limit == 0) return false;

    std::size_t newest_gen = limit;
    for (std::size_t i = limit; i-- > 0;) {
        if (master_keys_[i] && !IsZeroKey(*master_keys_[i])) {
            newest_gen = i;
            break;
        }
    }

    if (newest_gen == limit) {
        return false;
    }

    // Do not overwrite or populate older generations unless the newest master key validates
    if (!TestKeyGenerationWithVectors(*master_keys_[newest_gen], newest_gen, vectors)) {
        return false;
    }

    for (std::size_t i = newest_gen; i > 0; --i) {
        Key128 prev{};
        Aes128EcbDecrypt(*master_keys_[i], vectors[i].data(), prev.data(), 16);
        master_keys_[i - 1] = prev;
    }
    return true;
}

bool KeyStore::PopulateOldMasterKeys() {
    return PopulateOldMasterKeysWithVectors(kMasterKeyVectorsProd);
}

void KeyStore::DeriveKeys() {
    // First derive all older master_key_00..g-1 from the highest valid master_key_g
    PopulateOldMasterKeys();

    // Derive header_key if missing and master_key_00 + sources exist
    if (!has_header_key_ && master_keys_[0] && header_kek_source_ && header_key_source_ &&
        aes_kek_gen_source_ && aes_key_gen_source_) {
        Key128 header_kek = GenerateAesKek(*master_keys_[0], *header_kek_source_,
                                           *aes_kek_gen_source_, *aes_key_gen_source_);
        Aes128EcbDecrypt(header_kek, header_key_source_->data(), header_key_.data(), 32);
        has_header_key_ = true;
    }

    for (std::size_t gen = 0; gen < kMaxKeyGenerations; ++gen) {
        if (!master_keys_[gen]) continue;

        if (!titlekeks_[gen] && titlekek_source_) {
            Key128 tk{};
            Aes128EcbDecrypt(*master_keys_[gen], titlekek_source_->data(), tk.data(), 16);
            titlekeks_[gen] = tk;
        }

        if (aes_kek_gen_source_ && aes_key_gen_source_) {
            for (std::size_t kidx = 0; kidx < 3; ++kidx) {
                if (!key_area_keys_[kidx][gen] && key_area_key_sources_[kidx]) {
                    key_area_keys_[kidx][gen] = GenerateAesKek(*master_keys_[gen],
                                                               *key_area_key_sources_[kidx],
                                                               *aes_kek_gen_source_,
                                                               *aes_key_gen_source_);
                }
            }
        }
    }

    // Derive ETicket RSA-2048 keypairs from any loaded eticket_extended_kek_* + eticket_rsa_kek
    if (eticket_rsa_kek_ && !eticket_extended_keks_.empty()) {
        for (const auto& ext_kek : eticket_extended_keks_) {
            std::array<u8, 560> dec{};
            Aes128CtrCrypt(*eticket_rsa_kek_, ext_kek.data(),
                           ext_kek.data() + 16, dec.data(), dec.size());
            EticketRsaKeyPair kp{};
            std::memcpy(kp.private_exp.data(), dec.data(), 256);
            std::memcpy(kp.modulus.data(), dec.data() + 256, 256);
            std::memcpy(kp.public_exp.data(), dec.data() + 512, 16);
            AddEticketRsaKeyPair(kp);
        }
    }
}

void KeyStore::AddEticketRsaKeyPair(const EticketRsaKeyPair& kp) {
    for (const auto& existing : eticket_rsa_keypairs_) {
        if (existing.modulus == kp.modulus) {
            return;
        }
    }
    eticket_rsa_keypairs_.push_back(kp);
}

std::optional<Key128> KeyStore::GetMasterKey(std::size_t gen) const {
    if (gen >= kMaxKeyGenerations) return std::nullopt;
    return master_keys_[gen];
}

void KeyStore::AddDecryptedTitleKey(const Key128& rights_id, const Key128& title_key) {
    decrypted_title_keys_[rights_id] = title_key;
}

bool KeyStore::ParseAndAddTicket(std::span<const u8> ticket_bytes) {
    if (ticket_bytes.size() < 0x2B0) return false;

    u32 sig_type = 0;
    std::memcpy(&sig_type, ticket_bytes.data(), 4);

    std::size_t body_off = 0;
    switch (sig_type) {
        case 0x00010000:  // RSA-4096 SHA1
        case 0x00010003:  // RSA-4096 SHA256
            body_off = 0x240;
            break;
        case 0x00010001:  // RSA-2048 SHA1
        case 0x00010004:  // RSA-2048 SHA256
            body_off = 0x140;
            break;
        case 0x00010002:  // ECDSA SHA1
        case 0x00010005:  // ECDSA SHA256
            body_off = 0x80;
            break;
        default:
            // Try big-endian interpretation just in case
            if (sig_type == 0x04000100) body_off = 0x140;
            else return false;
    }

    if (ticket_bytes.size() < body_off + 0x170) return false;

    const u8* body = ticket_bytes.data() + body_off;
    const u8 title_key_type = body[0x141];
    const u8 key_gen = body[0x145];
    Key128 enc_title_key{};

    if (title_key_type == 0) {
        // Common ticket: first 16 bytes of title_key_block are titlekek-encrypted title key
        std::memcpy(enc_title_key.data(), body + 0x040, 16);
    } else if (title_key_type == 1) {
        // Personalized ticket: try every registered console ETicket RSA-2048 keypair
        if (eticket_rsa_keypairs_.empty()) {
            return false;
        }
        Rsa2048Block ciphertext{};
        std::memcpy(ciphertext.data(), body + 0x040, ciphertext.size());
        bool decrypted = false;
        for (const auto& kp : eticket_rsa_keypairs_) {
            std::size_t out_len = 0;
            if (Rsa2048OaepSha256Decrypt(ciphertext, kp.private_exp, kp.modulus,
                                         enc_title_key.data(), enc_title_key.size(), out_len) &&
                out_len == 16) {
                decrypted = true;
                break;
            }
        }
        if (!decrypted) {
            return false;
        }
    } else {
        return false;
    }

    Key128 rights_id{};
    std::memcpy(rights_id.data(), body + 0x160, 16);

    encrypted_title_keys_[rights_id] = EncryptedTicketKey{enc_title_key, key_gen};
    return true;
}

std::optional<Key128> KeyStore::GetKeyAreaKey(u8 key_index, u8 key_gen_raw) const {
    if (key_index >= 3) return std::nullopt;
    u8 idx = NormalizeKeyGen(key_gen_raw);
    if (idx >= kMaxKeyGenerations) return std::nullopt;
    return key_area_keys_[key_index][idx];
}

std::optional<Key128> KeyStore::GetTitleKek(u8 key_gen_raw) const {
    u8 idx = NormalizeKeyGen(key_gen_raw);
    if (idx >= kMaxKeyGenerations) return std::nullopt;
    return titlekeks_[idx];
}

std::optional<Key128> KeyStore::GetTitleKey(const Key128& rights_id, u8 key_gen_raw) const {
    if (auto it = encrypted_title_keys_.find(rights_id); it != encrypted_title_keys_.end()) {
        // Prefer NCA's key generation if non-zero, otherwise ticket's key generation
        u8 kg = key_gen_raw != 0 ? key_gen_raw : it->second.key_gen_raw;
        auto tkek = GetTitleKek(kg);
        if (tkek) {
            Key128 dec{};
            Aes128EcbDecrypt(*tkek, it->second.enc_key.data(), dec.data(), 16);
            return dec;
        }
    }
    if (auto it = decrypted_title_keys_.find(rights_id); it != decrypted_title_keys_.end()) {
        return it->second;
    }
    return std::nullopt;
}

}  // namespace wasmnx::runtime::fs
