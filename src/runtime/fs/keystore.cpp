#include "runtime/fs/keystore.hpp"

#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>

namespace wasmnx::runtime::fs {

namespace {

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
            decrypted_title_keys_[rid] = key;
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

void KeyStore::DeriveKeys() {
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
    if (title_key_type != 0) {
        // Personalized ticket (RSA-encrypted) cannot be decrypted without console ETicket key
        return false;
    }

    const u8 key_gen = body[0x145];
    Key128 enc_title_key{};
    std::memcpy(enc_title_key.data(), body + 0x040, 16);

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
