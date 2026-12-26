#include "runtime/fs/nca.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

#include "runtime/fs/nsp.hpp"

namespace wasmnx::runtime::fs {

namespace {

constexpr u32 kBktrMagic = 0x52544B42u;  // "BKTR"
constexpr std::size_t kBktrNodeSize = 16384;

template <typename T>
T LoadLE(const u8* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

struct BktrHeader {
    u32 magic;
    u32 version;
    i32 entry_count;
    i32 reserved;
};
static_assert(sizeof(BktrHeader) == 16);

struct BktrNodeHeader {
    i32 index;
    i32 count;
    i64 offset;  // end_offset for L1 offset node, next_offset for leaf entry node
};
static_assert(sizeof(BktrNodeHeader) == 16);

struct AesCtrExEntry {
    i64 offset = 0;
    u8 encryption_value = 0;  // 0 = encrypted, 1 = not encrypted
    i32 generation = 0;
};

struct IndirectEntry {
    i64 virt_offset = 0;
    i64 phys_offset = 0;
    i32 storage_index = 0;  // 0 = base, 1 = patch
};

struct CompressionEntry {
    i64 virt_offset = 0;
    i64 phys_offset = 0;
    u8 compression_type = 0;   // 0 = None, 1 = Zeroed, 3 = Lz4
    u8 compression_level = 0;
    u16 reserved = 0;
    u32 phys_size = 0;
};

i64 QueryNodeStorageSize(std::size_t node_size, std::size_t entry_size, i32 entry_count) {
    if (entry_count <= 0) return 0;
    const i32 entries_per_node = static_cast<i32>((node_size - sizeof(BktrNodeHeader)) / entry_size);
    const i32 offsets_per_node = static_cast<i32>((node_size - sizeof(BktrNodeHeader)) / sizeof(i64));
    const i32 entry_sets = (entry_count + entries_per_node - 1) / entries_per_node;
    i32 l2_count = 0;
    if (entry_sets > offsets_per_node) {
        const i32 tmp = (entry_sets + offsets_per_node - 1) / offsets_per_node;
        l2_count = (entry_sets - (offsets_per_node - (tmp - 1)) + offsets_per_node - 1) / offsets_per_node;
    }
    return static_cast<i64>(1 + l2_count) * static_cast<i64>(node_size);
}

// Flat-loaded BucketTree for AesCtrExStorage
class AesCtrExStorage final : public IStorage {
public:
    bool Init(std::shared_ptr<IStorage> raw_section,
              std::shared_ptr<IStorage> meta_storage,
              const std::array<u8, 16>& hdr_bytes,
              Key128 key, u32 secure_value, u64 counter_base_offset) {
        raw_section_ = std::move(raw_section);
        key_ = key;
        secure_value_ = secure_value;
        counter_base_offset_ = counter_base_offset;

        BktrHeader hdr{};
        std::memcpy(&hdr, hdr_bytes.data(), sizeof(hdr));
        if (hdr.magic != kBktrMagic || hdr.entry_count < 0) return false;
        if (hdr.entry_count == 0) {
            end_offset_ = raw_section_ ? raw_section_->GetSize() : 0;
            return true;
        }

        // Read L1 node header to obtain end_offset
        BktrNodeHeader l1_hdr{};
        if (!meta_storage || !meta_storage->ReadObject(0, l1_hdr)) return false;
        end_offset_ = static_cast<u64>(l1_hdr.offset);

        const std::size_t entry_raw_size = 16;
        const i64 node_storage_size = QueryNodeStorageSize(kBktrNodeSize, entry_raw_size, hdr.entry_count);
        const i32 entries_per_node = static_cast<i32>((kBktrNodeSize - sizeof(BktrNodeHeader)) / entry_raw_size);
        const i32 bucket_count = (hdr.entry_count + entries_per_node - 1) / entries_per_node;

        entries_.reserve(static_cast<std::size_t>(hdr.entry_count));
        std::vector<u8> node_buf(kBktrNodeSize);
        for (i32 b = 0; b < bucket_count; ++b) {
            u64 off = static_cast<u64>(node_storage_size) + static_cast<u64>(b) * kBktrNodeSize;
            if (meta_storage->Read(off, node_buf.data(), kBktrNodeSize) < sizeof(BktrNodeHeader)) {
                return false;
            }
            BktrNodeHeader nh{};
            std::memcpy(&nh, node_buf.data(), sizeof(nh));
            for (i32 i = 0; i < nh.count; ++i) {
                const u8* ep = node_buf.data() + sizeof(BktrNodeHeader) + static_cast<std::size_t>(i) * entry_raw_size;
                AesCtrExEntry e{};
                e.offset = LoadLE<i64>(ep + 0);
                e.encryption_value = ep[8];
                e.generation = LoadLE<i32>(ep + 12);
                entries_.push_back(e);
            }
        }
        return !entries_.empty();
    }

    u64 GetSize() const override { return end_offset_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!raw_section_ || offset >= end_offset_ || size == 0) return 0;
        std::size_t total = static_cast<std::size_t>(std::min<u64>(size, end_offset_ - offset));
        if (entries_.empty()) {
            return raw_section_->Read(offset, dst, total);
        }

        u8* out = static_cast<u8*>(dst);
        std::size_t done = 0;
        while (done < total) {
            u64 cur = offset + done;
            // Binary search for last entry with e.offset <= cur
            auto it = std::upper_bound(entries_.begin(), entries_.end(), static_cast<i64>(cur),
                                       [](i64 val, const AesCtrExEntry& e) { return val < e.offset; });
            if (it == entries_.begin()) break;
            --it;
            u64 entry_end = (std::next(it) != entries_.end()) ? static_cast<u64>(std::next(it)->offset) : end_offset_;
            std::size_t chunk = static_cast<std::size_t>(std::min<u64>(total - done, entry_end - cur));
            std::size_t got = raw_section_->Read(cur, out + done, chunk);
            if (got == 0) break;

            if (it->encryption_value == 0) {
                u64 upper_iv = (static_cast<u64>(secure_value_) << 32) | static_cast<u32>(it->generation);
                Aes128CtrCryptSection(key_, upper_iv, counter_base_offset_ + cur, out + done, out + done, got);
            }
            done += got;
        }
        return done;
    }

private:
    std::shared_ptr<IStorage> raw_section_;
    Key128 key_{};
    u32 secure_value_ = 0;
    u64 counter_base_offset_ = 0;
    u64 end_offset_ = 0;
    std::vector<AesCtrExEntry> entries_;
};

// Flat-loaded BucketTree for IndirectStorage (Base + Update merging)
class IndirectStorage final : public IStorage {
public:
    bool Init(std::shared_ptr<IStorage> base_storage,
              std::shared_ptr<IStorage> patch_storage,
              std::shared_ptr<IStorage> meta_storage,
              const std::array<u8, 16>& hdr_bytes) {
        storages_[0] = std::move(base_storage);
        storages_[1] = std::move(patch_storage);

        BktrHeader hdr{};
        std::memcpy(&hdr, hdr_bytes.data(), sizeof(hdr));
        if (hdr.magic != kBktrMagic || hdr.entry_count <= 0) return false;

        BktrNodeHeader l1_hdr{};
        if (!meta_storage || !meta_storage->ReadObject(0, l1_hdr)) return false;
        end_offset_ = static_cast<u64>(l1_hdr.offset);

        const std::size_t entry_raw_size = 20;
        const i64 node_storage_size = QueryNodeStorageSize(kBktrNodeSize, entry_raw_size, hdr.entry_count);
        const i32 entries_per_node = static_cast<i32>((kBktrNodeSize - sizeof(BktrNodeHeader)) / entry_raw_size);
        const i32 bucket_count = (hdr.entry_count + entries_per_node - 1) / entries_per_node;

        entries_.reserve(static_cast<std::size_t>(hdr.entry_count));
        std::vector<u8> node_buf(kBktrNodeSize);
        for (i32 b = 0; b < bucket_count; ++b) {
            u64 off = static_cast<u64>(node_storage_size) + static_cast<u64>(b) * kBktrNodeSize;
            if (meta_storage->Read(off, node_buf.data(), kBktrNodeSize) < sizeof(BktrNodeHeader)) {
                return false;
            }
            BktrNodeHeader nh{};
            std::memcpy(&nh, node_buf.data(), sizeof(nh));
            for (i32 i = 0; i < nh.count; ++i) {
                const u8* ep = node_buf.data() + sizeof(BktrNodeHeader) + static_cast<std::size_t>(i) * entry_raw_size;
                IndirectEntry e{};
                e.virt_offset = LoadLE<i64>(ep + 0);
                e.phys_offset = LoadLE<i64>(ep + 8);
                e.storage_index = LoadLE<i32>(ep + 16);
                entries_.push_back(e);
            }
        }
        return !entries_.empty();
    }

    u64 GetSize() const override { return end_offset_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (offset >= end_offset_ || size == 0 || entries_.empty()) return 0;
        std::size_t total = static_cast<std::size_t>(std::min<u64>(size, end_offset_ - offset));
        u8* out = static_cast<u8*>(dst);
        std::size_t done = 0;
        while (done < total) {
            u64 cur = offset + done;
            auto it = std::upper_bound(entries_.begin(), entries_.end(), static_cast<i64>(cur),
                                       [](i64 val, const IndirectEntry& e) { return val < e.virt_offset; });
            if (it == entries_.begin()) break;
            --it;
            u64 entry_end = (std::next(it) != entries_.end()) ? static_cast<u64>(std::next(it)->virt_offset) : end_offset_;
            std::size_t chunk = static_cast<std::size_t>(std::min<u64>(total - done, entry_end - cur));
            if (it->storage_index < 0 || it->storage_index > 1 || !storages_[it->storage_index]) break;
            u64 phys_off = static_cast<u64>(it->phys_offset) + (cur - static_cast<u64>(it->virt_offset));
            std::size_t got = storages_[it->storage_index]->Read(phys_off, out + done, chunk);
            if (got == 0) break;
            done += got;
        }
        return done;
    }

private:
    std::array<std::shared_ptr<IStorage>, 2> storages_;
    u64 end_offset_ = 0;
    std::vector<IndirectEntry> entries_;
};

// Flat-loaded BucketTree for NCA CompressedStorage (NcaCompressionInfo)
class CompressedStorage final : public IStorage {
public:
    bool Init(std::shared_ptr<IStorage> data_storage,
              std::shared_ptr<IStorage> meta_storage,
              const std::array<u8, 16>& hdr_bytes) {
        data_ = std::move(data_storage);
        if (!data_ || !meta_storage) return false;

        BktrHeader hdr{};
        std::memcpy(&hdr, hdr_bytes.data(), sizeof(hdr));
        if (hdr.magic != kBktrMagic || hdr.entry_count < 0) return false;
        if (hdr.entry_count == 0) {
            end_offset_ = data_->GetSize();
            return true;
        }

        BktrNodeHeader l1_hdr{};
        if (!meta_storage->ReadObject(0, l1_hdr)) return false;
        if (l1_hdr.offset < 0) return false;
        end_offset_ = static_cast<u64>(l1_hdr.offset);

        constexpr std::size_t kEntryRawSize = 24;
        const i64 node_storage_size = QueryNodeStorageSize(kBktrNodeSize, kEntryRawSize, hdr.entry_count);
        const i32 entries_per_node = static_cast<i32>((kBktrNodeSize - sizeof(BktrNodeHeader)) / kEntryRawSize);
        const i32 bucket_count = (hdr.entry_count + entries_per_node - 1) / entries_per_node;
        const u64 meta_size = meta_storage->GetSize();

        entries_.reserve(static_cast<std::size_t>(hdr.entry_count));
        std::vector<u8> node_buf(kBktrNodeSize);
        for (i32 b = 0; b < bucket_count; ++b) {
            const u64 off = static_cast<u64>(node_storage_size) + static_cast<u64>(b) * kBktrNodeSize;
            if (off >= meta_size) return false;
            const std::size_t want = static_cast<std::size_t>(std::min<u64>(kBktrNodeSize, meta_size - off));
            if (want < sizeof(BktrNodeHeader)) return false;
            // Short read (including PagedBlobStorage cache miss) aborts Init cleanly so caller can fetch & retry.
            if (meta_storage->Read(off, node_buf.data(), want) != want) {
                return false;
            }
            BktrNodeHeader nh{};
            std::memcpy(&nh, node_buf.data(), sizeof(nh));
            if (nh.count < 0 ||
                sizeof(BktrNodeHeader) + static_cast<std::size_t>(nh.count) * kEntryRawSize > want) {
                return false;
            }
            for (i32 i = 0; i < nh.count; ++i) {
                const u8* ep = node_buf.data() + sizeof(BktrNodeHeader) + static_cast<std::size_t>(i) * kEntryRawSize;
                CompressionEntry e{};
                e.virt_offset = LoadLE<i64>(ep + 0);
                e.phys_offset = LoadLE<i64>(ep + 8);
                e.compression_type = ep[16];
                e.compression_level = ep[17];
                e.reserved = LoadLE<u16>(ep + 18);
                e.phys_size = LoadLE<u32>(ep + 20);
                entries_.push_back(e);
            }
        }
        return !entries_.empty();
    }

    u64 GetSize() const override { return end_offset_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!data_ || !dst || offset >= end_offset_ || size == 0) return 0;
        const std::size_t total = static_cast<std::size_t>(std::min<u64>(size, end_offset_ - offset));
        if (entries_.empty()) {
            return data_->Read(offset, dst, total);
        }

        u8* out = static_cast<u8*>(dst);
        std::size_t done = 0;
        while (done < total) {
            const u64 cur = offset + done;
            auto it = std::upper_bound(entries_.begin(), entries_.end(), static_cast<i64>(cur),
                                       [](i64 val, const CompressionEntry& e) { return val < e.virt_offset; });
            if (it == entries_.begin()) break;
            --it;

            const std::size_t entry_idx = static_cast<std::size_t>(std::distance(entries_.begin(), it));
            const u64 entry_start = static_cast<u64>(it->virt_offset);
            const u64 entry_end = (std::next(it) != entries_.end())
                                      ? static_cast<u64>(std::next(it)->virt_offset)
                                      : end_offset_;
            if (entry_end <= entry_start || cur >= entry_end) break;

            const u64 entry_virt_size = entry_end - entry_start;
            const u64 in_entry_off = cur - entry_start;
            const std::size_t chunk = static_cast<std::size_t>(std::min<u64>(total - done, entry_end - cur));

            if (it->compression_type == 0) {  // None
                if (it->phys_offset < 0) break;
                const u64 phys_off = static_cast<u64>(it->phys_offset) + in_entry_off;
                const std::size_t got = data_->Read(phys_off, out + done, chunk);
                done += got;
                if (got < chunk) break;
            } else if (it->compression_type == 1) {  // Zeroed
                std::memset(out + done, 0, chunk);
                done += chunk;
            } else if (it->compression_type == 3) {  // Lz4
                if (it->phys_offset < 0 || it->phys_size == 0 ||
                    entry_virt_size == 0 || entry_virt_size > (64ULL << 20)) {
                    break;
                }
                bool hit = false;
                {
                    std::lock_guard lock(cache_mutex_);
                    for (auto& slot : cache_) {
                        if (slot.valid && slot.entry_index == entry_idx &&
                            in_entry_off + chunk <= slot.data.size()) {
                            slot.last_used = ++cache_clock_;
                            std::memcpy(out + done, slot.data.data() + in_entry_off, chunk);
                            hit = true;
                            break;
                        }
                    }
                }
                if (!hit) {
                    std::vector<u8> comp(it->phys_size);
                    const std::size_t got = data_->Read(static_cast<u64>(it->phys_offset), comp.data(), comp.size());
                    if (got < comp.size()) {
                        // Short read (including PagedBlobStorage cache miss): stop cleanly for caller retry.
                        break;
                    }
                    std::vector<u8> decomp(static_cast<std::size_t>(entry_virt_size));
                    if (!DecompressLz4Block(comp.data(), comp.size(), decomp.data(), decomp.size())) {
                        break;
                    }
                    std::memcpy(out + done, decomp.data() + in_entry_off, chunk);
                    std::lock_guard lock(cache_mutex_);
                    std::size_t victim = 0;
                    for (std::size_t i = 0; i < kCacheSlots; ++i) {
                        if (!cache_[i].valid) {
                            victim = i;
                            break;
                        }
                        if (cache_[i].last_used < cache_[victim].last_used) {
                            victim = i;
                        }
                    }
                    cache_[victim].valid = true;
                    cache_[victim].entry_index = entry_idx;
                    cache_[victim].last_used = ++cache_clock_;
                    cache_[victim].data = std::move(decomp);
                }
                done += chunk;
            } else {
                break;
            }
        }
        return done;
    }

private:
    struct CacheSlot {
        bool valid = false;
        std::size_t entry_index = 0;
        u64 last_used = 0;
        std::vector<u8> data;
    };
    static constexpr std::size_t kCacheSlots = 16;

    std::shared_ptr<IStorage> data_;
    u64 end_offset_ = 0;
    std::vector<CompressionEntry> entries_;
    mutable std::mutex cache_mutex_;
    mutable std::array<CacheSlot, kCacheSlots> cache_{};
    mutable u64 cache_clock_ = 0;
};

}  // namespace

bool Nca::Open(std::shared_ptr<IStorage> storage, const KeyStore& keys) {
    open_ = false;
    has_ctr_key_ = false;
    sections_ = {};
    storage_ = std::move(storage);
    if (!storage_ || storage_->GetSize() < 0xC00) return false;

    std::array<u8, 0xC00> raw_hdr{};
    if (storage_->Read(0, raw_hdr.data(), raw_hdr.size()) != raw_hdr.size()) return false;

    std::array<u8, 0xC00> dec_hdr{};
    // Check if header is already plaintext
    u32 plain_magic = LoadLE<u32>(raw_hdr.data() + 0x200);
    if (plain_magic == kNca3Magic || plain_magic == kNca2Magic) {
        dec_hdr = raw_hdr;
    } else {
        if (!keys.HasHeaderKey()) return false;
        Key256 hkey = keys.GetHeaderKey();
        Key128 k0{}, k1{};
        std::memcpy(k0.data(), hkey.data(), 16);
        std::memcpy(k1.data(), hkey.data() + 16, 16);
        // Decrypt sectors 0..5 (0x000..0xBFF) for NCA3
        Aes128XtsDecrypt(k0, k1, 0, kSectorSize, raw_hdr.data(), dec_hdr.data(), dec_hdr.size());
        u32 magic = LoadLE<u32>(dec_hdr.data() + 0x200);
        if (magic == kNca2Magic) {
            // NCA2 encrypts each FS header (0x400, 0x600, 0x800, 0xA00) independently with sector 0
            for (int i = 0; i < 4; ++i) {
                Aes128XtsDecrypt(k0, k1, 0, kSectorSize,
                                 raw_hdr.data() + 0x400 + i * 0x200,
                                 dec_hdr.data() + 0x400 + i * 0x200, 0x200);
            }
        } else if (magic != kNca3Magic) {
            return false;
        }
    }

    header_ = dec_hdr;
    content_type_ = static_cast<NcaContentType>(dec_hdr[0x205]);
    u8 key_gen_1 = dec_hdr[0x206];
    key_index_ = dec_hdr[0x207];
    content_size_ = LoadLE<u64>(dec_hdr.data() + 0x208);
    program_id_ = LoadLE<u64>(dec_hdr.data() + 0x210);
    u8 key_gen_2 = dec_hdr[0x220];
    key_generation_ = std::max(key_gen_1, key_gen_2);

    std::memcpy(rights_id_.data(), dec_hdr.data() + 0x230, 16);
    has_rights_id_ = false;
    for (u8 b : rights_id_) {
        if (b != 0) {
            has_rights_id_ = true;
            break;
        }
    }

    // Derive body decryption key(s)
    if (has_rights_id_) {
        auto tk = keys.GetTitleKey(rights_id_, key_generation_);
        if (tk) {
            ctr_key_ = *tk;
            has_ctr_key_ = true;
        }
    } else {
        auto kak = keys.GetKeyAreaKey(key_index_, key_generation_);
        if (kak) {
            // Encrypted key area is at 0x300 (4 x 16 bytes: 0=xts0, 1=xts1, 2=ctr, 3=ctrex)
            Aes128EcbDecrypt(*kak, dec_hdr.data() + 0x300, xts_key0_.data(), 16);
            Aes128EcbDecrypt(*kak, dec_hdr.data() + 0x310, xts_key1_.data(), 16);
            Aes128EcbDecrypt(*kak, dec_hdr.data() + 0x320, ctr_key_.data(), 16);
            has_ctr_key_ = true;
        }
    }

    // Parse 4 FsInfo entries (0x240..0x27F) and 4 NcaFsHeaders (0x400..0xBFF)
    for (int i = 0; i < 4; ++i) {
        const u8* fi = dec_hdr.data() + 0x240 + i * 0x10;
        u32 start_sec = LoadLE<u32>(fi + 0);
        u32 end_sec = LoadLE<u32>(fi + 4);
        if (start_sec == 0 && end_sec == 0) continue;
        if (end_sec <= start_sec) continue;

        const u8* fsh = dec_hdr.data() + 0x400 + i * 0x200;
        NcaSectionSummary sec{};
        sec.present = true;
        sec.offset = static_cast<u64>(start_sec) * kSectorSize;
        sec.size = static_cast<u64>(end_sec - start_sec) * kSectorSize;
        sec.fs_type = static_cast<NcaFsType>(fsh[2]);
        sec.hash_type = static_cast<NcaHashType>(fsh[3]);
        sec.encryption_type = static_cast<NcaEncryptionType>(fsh[4]);

        // Determine inner filesystem data offset/size inside section
        if (sec.hash_type == NcaHashType::HierarchicalSha256) {
            // HierarchicalSha256Data starts at fsh + 0x08:
            // +0x00: master_hash[0x20], +0x20: block_size(4), +0x24: layer_count(4),
            // +0x28: Region hash_layer_region[5] (each 16 bytes: i64 offset, i64 size)
            i32 layer_count = LoadLE<i32>(fsh + 0x08 + 0x24);
            if (layer_count >= 1 && layer_count <= 5) {
                const u8* reg = fsh + 0x08 + 0x28 + static_cast<std::size_t>(layer_count - 1) * 16;
                sec.fs_data_offset = static_cast<u64>(LoadLE<i64>(reg + 0));
                sec.fs_data_size = static_cast<u64>(LoadLE<i64>(reg + 8));
            }
        } else if (sec.hash_type == NcaHashType::HierarchicalIntegrity) {
            // IntegrityMetaInfo starts at fsh + 0x08:
            // +0x00: magic("IVFC", 4), +0x04: version(4), +0x08: master_hash_size(4),
            // +0x0C: max_layers(4), +0x10: LevelInfo[6] (each 24 bytes: i64 offset, i64 size, i32 block_order, u8 pad[4])
            u32 max_layers = LoadLE<u32>(fsh + 0x08 + 0x0C);
            if (max_layers >= 2 && max_layers <= 7) {
                const u8* lvl = fsh + 0x08 + 0x10 + static_cast<std::size_t>(max_layers - 2) * 24;
                sec.fs_data_offset = static_cast<u64>(LoadLE<i64>(lvl + 0));
                sec.fs_data_size = static_cast<u64>(LoadLE<i64>(lvl + 8));
            }
        } else {
            sec.fs_data_offset = 0;
            sec.fs_data_size = sec.size;
        }

        // NcaPatchInfo at fsh + 0x100 (0x40 bytes)
        sec.indirect_offset = static_cast<u64>(LoadLE<i64>(fsh + 0x100));
        sec.indirect_size = static_cast<u64>(LoadLE<i64>(fsh + 0x108));
        std::memcpy(sec.indirect_header.data(), fsh + 0x110, 16);
        sec.aes_ctr_ex_offset = static_cast<u64>(LoadLE<i64>(fsh + 0x120));
        sec.aes_ctr_ex_size = static_cast<u64>(LoadLE<i64>(fsh + 0x128));
        std::memcpy(sec.aes_ctr_ex_header.data(), fsh + 0x130, 16);
        sec.has_bktr_indirect = (sec.indirect_size != 0);
        sec.has_bktr_aes_ctr_ex = (sec.aes_ctr_ex_size != 0);

        // NcaAesCtrUpperIv at fsh + 0x140 (8 bytes: u32 generation, u32 secure_value)
        sec.aes_ctr_upper_iv = LoadLE<u64>(fsh + 0x140);

        // NcaCompressionInfo at fsh + 0x178 (0x28 bytes: table_offset, table_size, BktrHeader[16])
        const i64 comp_off = LoadLE<i64>(fsh + 0x178);
        const i64 comp_sz = LoadLE<i64>(fsh + 0x180);
        if (comp_off >= 0 && comp_sz > 0) {
            sec.compression_offset = static_cast<u64>(comp_off);
            sec.compression_size = static_cast<u64>(comp_sz);
            std::memcpy(sec.compression_header.data(), fsh + 0x188, 16);
            sec.has_compression = (LoadLE<u32>(fsh + 0x188) == kBktrMagic);
        }

        sections_[i] = sec;
    }

    open_ = true;
    return true;
}

std::shared_ptr<IStorage> Nca::OpenRawSection(int idx, const Nca* base_nca) const {
    if (!open_ || idx < 0 || idx >= 4) return nullptr;
    const auto& sec = sections_[idx];
    if (!sec.present || sec.size == 0) return nullptr;

    auto raw_sub = std::make_shared<SubStorage>(storage_, sec.offset, sec.size);
    std::shared_ptr<IStorage> dec_storage;

    if (sec.has_bktr_aes_ctr_ex) {
        if (!has_ctr_key_) return nullptr;
        auto meta_raw = std::make_shared<SubStorage>(raw_sub, sec.aes_ctr_ex_offset, sec.aes_ctr_ex_size);
        auto meta_dec = std::make_shared<AesCtrStorage>(
            meta_raw, ctr_key_, sec.aes_ctr_upper_iv, sec.offset + sec.aes_ctr_ex_offset);
        auto ex = std::make_shared<AesCtrExStorage>();
        u32 secure_value = static_cast<u32>(sec.aes_ctr_upper_iv >> 32);
        auto data_sub = std::make_shared<SubStorage>(raw_sub, 0, sec.aes_ctr_ex_offset);
        if (!ex->Init(data_sub, meta_dec, sec.aes_ctr_ex_header, ctr_key_, secure_value, sec.offset)) {
            return nullptr;
        }
        dec_storage = ex;
    } else {
        switch (sec.encryption_type) {
            case NcaEncryptionType::None:
                dec_storage = raw_sub;
                break;
            case NcaEncryptionType::AesXts:
                if (!has_ctr_key_) return nullptr;
                dec_storage = std::make_shared<AesXtsStorage>(raw_sub, xts_key0_, xts_key1_, 0, kSectorSize);
                break;
            case NcaEncryptionType::AesCtr:
            case NcaEncryptionType::AesCtrSkipLayerHash:
                if (!has_ctr_key_) return nullptr;
                dec_storage = std::make_shared<AesCtrStorage>(raw_sub, ctr_key_, sec.aes_ctr_upper_iv, sec.offset);
                break;
            default:
                return nullptr;
        }
    }

    if (sec.has_bktr_indirect) {
        if (!base_nca || !has_ctr_key_) return nullptr;
        int base_idx = base_nca->FindSectionByType(sec.fs_type);
        if (base_idx < 0) return nullptr;
        auto base_raw = base_nca->OpenRawSection(base_idx, nullptr);
        if (!base_raw) return nullptr;

        auto ind_meta_raw = std::make_shared<SubStorage>(raw_sub, sec.indirect_offset, sec.indirect_size);
        auto ind_meta_dec = std::make_shared<AesCtrStorage>(
            ind_meta_raw, ctr_key_, sec.aes_ctr_upper_iv, sec.offset + sec.indirect_offset);

        auto ind = std::make_shared<IndirectStorage>();
        if (!ind->Init(base_raw, dec_storage, ind_meta_dec, sec.indirect_header)) {
            return nullptr;
        }
        return ind;
    }

    return dec_storage;
}

std::shared_ptr<IStorage> Nca::OpenFsSection(int idx, const Nca* base_nca) const {
    if (!open_ || idx < 0 || idx >= 4) return nullptr;
    const auto& sec = sections_[idx];
    if (!sec.present) return nullptr;

    auto raw = OpenRawSection(idx, base_nca);
    if (!raw) return nullptr;

    std::shared_ptr<IStorage> fs_st = (sec.fs_data_size == 0)
        ? raw
        : std::make_shared<SubStorage>(raw, sec.fs_data_offset, sec.fs_data_size);

    if (sec.has_compression) {
        const u64 fs_sz = fs_st->GetSize();
        if (sec.compression_offset > fs_sz || sec.compression_size == 0 ||
            sec.compression_size > fs_sz - sec.compression_offset) {
            return nullptr;
        }
        auto data_sub = std::make_shared<SubStorage>(fs_st, 0, sec.compression_offset);
        auto meta_sub = std::make_shared<SubStorage>(fs_st, sec.compression_offset, sec.compression_size);
        auto comp = std::make_shared<CompressedStorage>();
        if (!comp->Init(std::move(data_sub), std::move(meta_sub), sec.compression_header)) {
            return nullptr;
        }
        return comp;
    }

    return fs_st;
}

int Nca::FindSectionByType(NcaFsType type) const {
    for (int i = 0; i < 4; ++i) {
        if (sections_[i].present && sections_[i].fs_type == type) {
            return i;
        }
    }
    return -1;
}

bool Nca::OpenExeFs(Pfs0& out_exefs) const {
    int idx = FindSectionByType(NcaFsType::PartitionFs);
    if (idx < 0) return false;
    auto st = OpenFsSection(idx);
    if (!st) return false;
    return out_exefs.Open(st);
}

bool Nca::OpenLogoPfs0(Pfs0& out_logo) const {
    // Program NCA Section 2 is the plaintext Logo PartitionFs (NintendoLogo.png & StartupMovie.gif).
    if (!open_ || !sections_[2].present || sections_[2].fs_type != NcaFsType::PartitionFs) {
        return false;
    }
    auto st = OpenFsSection(2);
    if (!st) return false;
    return out_logo.Open(st);
}

std::shared_ptr<IStorage> Nca::OpenRomFsStorage(const Nca* base_nca) const {
    int idx = FindSectionByType(NcaFsType::RomFs);
    if (idx < 0) return nullptr;
    return OpenFsSection(idx, base_nca);
}

bool Nca::OpenRomFs(RomFs& out_romfs, const Nca* base_nca) const {
    auto st = OpenRomFsStorage(base_nca);
    if (!st) return false;
    return out_romfs.Open(st);
}

}  // namespace wasmnx::runtime::fs
