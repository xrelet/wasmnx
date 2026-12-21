#include "runtime/fs/nsp.hpp"

#include <algorithm>
#include <cstring>

namespace wasmnx::runtime::fs {

namespace {

bool EndsWith(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool ExtractSegment(std::span<const u8> raw, const NsoSegmentHeader& seg,
                    u32 compressed_size, bool is_compressed, std::vector<u8>& out) {
    out.assign(seg.decompressed_size, 0);
    if (seg.decompressed_size == 0) return true;

    if (is_compressed) {
        if (static_cast<u64>(seg.file_offset) + compressed_size > raw.size()) return false;
        return DecompressLz4Block(raw.data() + seg.file_offset, compressed_size, out.data(), out.size());
    } else {
        if (static_cast<u64>(seg.file_offset) + seg.decompressed_size > raw.size()) return false;
        std::memcpy(out.data(), raw.data() + seg.file_offset, seg.decompressed_size);
        return true;
    }
}

}  // namespace

const NsoSymbolInfo* LoadedNso::FindSymbol(std::string_view sym_name) const {
    for (const auto& s : symbols) {
        if (s.name == sym_name) return &s;
    }
    return nullptr;
}

bool DecompressLz4BlockPartial(const u8* src, std::size_t src_size, u8* dst, std::size_t dst_cap,
                               std::size_t& out_written) {
    out_written = 0;
    std::size_t ip = 0;
    std::size_t op = 0;

    while (ip < src_size) {
        u8 token = src[ip++];
        std::size_t lit_len = token >> 4;
        if (lit_len == 15) {
            while (ip < src_size) {
                u8 b = src[ip++];
                lit_len += b;
                if (b != 255) break;
            }
        }
        if (ip + lit_len > src_size || op + lit_len > dst_cap) return false;
        if (lit_len > 0) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip >= src_size) break;

        if (ip + 2 > src_size) return false;
        std::size_t offset = static_cast<std::size_t>(src[ip]) | (static_cast<std::size_t>(src[ip + 1]) << 8);
        ip += 2;
        if (offset == 0 || offset > op) return false;

        std::size_t match_len = (token & 0x0F) + 4;
        if ((token & 0x0F) == 15) {
            while (ip < src_size) {
                u8 b = src[ip++];
                match_len += b;
                if (b != 255) break;
            }
        }
        if (op + match_len > dst_cap) return false;

        // Byte-by-byte copy handles overlapping matches (offset < match_len)
        std::size_t match_pos = op - offset;
        for (std::size_t i = 0; i < match_len; ++i) {
            dst[op++] = dst[match_pos + i];
        }
    }

    out_written = op;
    return true;
}

bool DecompressLz4Block(const u8* src, std::size_t src_size, u8* dst, std::size_t dst_size) {
    std::size_t written = 0;
    return DecompressLz4BlockPartial(src, src_size, dst, dst_size, written) && written == dst_size;
}

bool ParseNso(std::string_view name, std::span<const u8> raw_nso, LoadedNso& out_nso) {
    out_nso = {};
    if (raw_nso.size() < sizeof(NsoHeader)) return false;

    NsoHeader hdr{};
    std::memcpy(&hdr, raw_nso.data(), sizeof(hdr));
    if (hdr.magic != kNsoMagic) return false;

    out_nso.name = std::string(name);
    out_nso.header = hdr;
    out_nso.bss_size = hdr.bss_size;

    const bool text_comp = (hdr.flags & 0x1) != 0;
    const bool ro_comp   = (hdr.flags & 0x2) != 0;
    const bool data_comp = (hdr.flags & 0x4) != 0;

    if (!ExtractSegment(raw_nso, hdr.text, hdr.text_compressed_size, text_comp, out_nso.text)) return false;
    if (!ExtractSegment(raw_nso, hdr.ro, hdr.ro_compressed_size, ro_comp, out_nso.ro)) return false;
    if (!ExtractSegment(raw_nso, hdr.data, hdr.data_compressed_size, data_comp, out_nso.data)) return false;

    // Extract dynamic symbols from NSO ro segment (dynstr_offset/dynsym_offset are relative to ro!)
    if (hdr.dynsym_size >= sizeof(Elf64Sym) && hdr.dynstr_size > 0 &&
        static_cast<u64>(hdr.dynsym_offset) + hdr.dynsym_size <= out_nso.ro.size() &&
        static_cast<u64>(hdr.dynstr_offset) + hdr.dynstr_size <= out_nso.ro.size()) {
        const std::size_t sym_count = hdr.dynsym_size / sizeof(Elf64Sym);
        const char* strtab = reinterpret_cast<const char*>(out_nso.ro.data() + hdr.dynstr_offset);
        out_nso.symbols.reserve(sym_count);
        for (std::size_t i = 0; i < sym_count; ++i) {
            Elf64Sym sym{};
            std::memcpy(&sym, out_nso.ro.data() + hdr.dynsym_offset + i * sizeof(Elf64Sym), sizeof(sym));
            if (sym.st_name >= hdr.dynstr_size) continue;
            const char* s = strtab + sym.st_name;
            std::size_t max_len = hdr.dynstr_size - sym.st_name;
            std::size_t slen = 0;
            while (slen < max_len && s[slen] != '\0') ++slen;
            if (slen == 0) continue;
            out_nso.symbols.push_back(NsoSymbolInfo{
                std::string(s, slen),
                sym.st_value,
                sym.st_size,
                sym.st_info,
                sym.st_shndx,
            });
        }
    }

    return true;
}

std::unique_ptr<Nca> NspPackage::FindProgramNca(const Pfs0& container, KeyStore& keys,
                                                std::unique_ptr<Nca>* out_bundled_patch) {
    if (out_bundled_patch) out_bundled_patch->reset();

    // First parse all tickets (.tik) in the container so title keys are available
    for (const auto& entry : container.Entries()) {
        if (EndsWith(entry.name, ".tik")) {
            auto st = container.OpenFile(entry);
            if (st) {
                auto bytes = st->ReadAll();
                if (entry.size > 0 && bytes.size() < entry.size) {
                    // Streamed storage cache miss: bail so caller fetches the missing block and retries
                    return nullptr;
                }
                keys.ParseAndAddTicket(bytes);
            }
        }
    }

    // Find Program NCAs (skip .cnmt.nca). SuperXCIs can bundle both a Base Program NCA
    // and a matching Patch/Update Program NCA in the same "secure" HFS0 partition.
    std::unique_ptr<Nca> best_base;
    u64 best_base_size = 0;
    std::unique_ptr<Nca> best_patch;
    u64 best_patch_size = 0;
    for (const auto& entry : container.Entries()) {
        if (!EndsWith(entry.name, ".nca") || EndsWith(entry.name, ".cnmt.nca")) continue;
        auto st = container.OpenFile(entry);
        if (!st) continue;
        auto nca = std::make_unique<Nca>();
        if (nca->Open(st, keys) && nca->ContentType() == NcaContentType::Program) {
            if (nca->IsPatch()) {
                if (entry.size > best_patch_size) {
                    best_patch_size = entry.size;
                    best_patch = std::move(nca);
                }
            } else {
                if (entry.size > best_base_size) {
                    best_base_size = entry.size;
                    best_base = std::move(nca);
                }
            }
        }
    }

    if (best_base) {
        if (out_bundled_patch && best_patch &&
            (best_patch->ProgramId() & ~0xFFFULL) == (best_base->ProgramId() & ~0xFFFULL)) {
            *out_bundled_patch = std::move(best_patch);
        }
        return best_base;
    }
    return best_patch;
}

void NspPackage::InspectContentMeta(const Pfs0& container, KeyStore& keys,
                                    u8& out_meta_type, u64& out_title_id) {
    out_meta_type = 0;
    out_title_id = 0;
    auto consider_cnmt = [&](const std::array<u8, 0x20>& hdr) {
        u64 tid = 0;
        std::memcpy(&tid, hdr.data(), sizeof(tid));
        const u8 mtype = hdr[0x0C];
        // Prefer Application (0x80) over Patch (0x81) / AddOnContent (0x82) in multi-content XCIs
        if (out_meta_type == 0x80) return;
        if (out_title_id == 0 || mtype == 0x80) {
            out_title_id = tid;
            out_meta_type = mtype;
        }
    };
    for (const auto& entry : container.Entries()) {
        if (EndsWith(entry.name, ".cnmt") && !EndsWith(entry.name, ".cnmt.nca") && entry.size >= 0x20) {
            auto st = container.OpenFile(entry);
            if (!st) continue;
            std::array<u8, 0x20> hdr{};
            if (st->Read(0, hdr.data(), hdr.size()) == hdr.size()) {
                consider_cnmt(hdr);
                if (out_meta_type == 0x80) return;
            }
        }
    }
    for (const auto& entry : container.Entries()) {
        if (!EndsWith(entry.name, ".cnmt.nca")) continue;
        auto st = container.OpenFile(entry);
        if (!st) continue;
        Nca nca;
        if (!nca.Open(st, keys)) continue;
        Pfs0 meta_pfs;
        if (!nca.OpenExeFs(meta_pfs)) continue;
        for (const auto& me : meta_pfs.Entries()) {
            if (!EndsWith(me.name, ".cnmt") || me.size < 0x20) continue;
            auto mf = meta_pfs.OpenFile(me);
            if (!mf) continue;
            std::array<u8, 0x20> hdr{};
            if (mf->Read(0, hdr.data(), hdr.size()) == hdr.size()) {
                consider_cnmt(hdr);
                if (out_meta_type == 0x80) return;
            }
        }
    }
}

bool NspPackage::IsBaseUpdateOnly() const {
    if (base_meta_type_ == 0x81) return true;  // ContentMetaType::Patch
    if (base_meta_title_id_ != 0 && (base_meta_title_id_ & 0xFFFULL) == 0x800ULL) return true;
    if (base_program_nca_ && base_program_nca_->IsPatch()) return true;
    return false;
}

bool NspPackage::IsBaseDlcOnly() const {
    if (base_meta_type_ == 0x82) return true;  // ContentMetaType::AddOnContent
    if (base_meta_title_id_ != 0) {
        const u64 low12 = base_meta_title_id_ & 0xFFFULL;
        if (low12 != 0ULL && low12 != 0x800ULL) return true;
    }
    if (base_program_nca_ && base_program_nca_->IsDlc()) return true;
    return false;
}

bool NspPackage::Open(std::shared_ptr<IStorage> storage, KeyStore& keys) {
    open_ = false;
    base_meta_type_ = 0;
    base_meta_title_id_ = 0;
    base_program_nca_.reset();
    patch_program_nca_.reset();

    if (!pfs0_.Open(std::move(storage))) return false;
    base_program_nca_ = FindProgramNca(pfs0_, keys, &patch_program_nca_);
    InspectContentMeta(pfs0_, keys, base_meta_type_, base_meta_title_id_);
    if (!base_program_nca_) return false;

    open_ = true;
    return true;
}

bool NspPackage::OpenFile(const std::string& path, KeyStore& keys) {
    auto st = FileStorage::Open(path);
    if (!st) return false;
    return Open(std::move(st), keys);
}

bool NspPackage::ApplyUpdate(std::shared_ptr<IStorage> update_storage, KeyStore& keys) {
    if (!open_) return false;
    if (!update_pfs0_.Open(std::move(update_storage))) return false;
    patch_program_nca_ = FindProgramNca(update_pfs0_, keys);
    return patch_program_nca_ != nullptr;
}

bool NspPackage::ApplyUpdateFile(const std::string& update_path, KeyStore& keys) {
    auto st = FileStorage::Open(update_path);
    if (!st) return false;
    return ApplyUpdate(std::move(st), keys);
}

u64 NspPackage::ProgramId() const {
    const Nca* nca = ActiveProgramNca();
    return nca ? nca->ProgramId() : 0;
}

bool NspPackage::OpenExeFs(Pfs0& out_exefs) const {
    const Nca* nca = ActiveProgramNca();
    if (!nca) return false;
    return nca->OpenExeFs(out_exefs);
}

bool NspPackage::LoadExeFsNsos(std::vector<LoadedNso>& out_nsos) const {
    out_nsos.clear();
    Pfs0 exefs;
    if (!OpenExeFs(exefs)) return false;

    // Canonical Horizon NSO load order
    static constexpr const char* kLoadOrder[] = {
        "rtld", "main",
        "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4",
        "subsdk5", "subsdk6", "subsdk7", "subsdk8", "subsdk9",
        "sdk"
    };

    for (const char* name : kLoadOrder) {
        const Pfs0Entry* e = exefs.FindEntry(name);
        if (!e) continue;
        auto st = exefs.OpenFile(*e);
        if (!st) return false;
        auto raw = st->ReadAll();
        LoadedNso nso;
        if (!ParseNso(name, raw, nso)) return false;
        out_nsos.push_back(std::move(nso));
    }
    return !out_nsos.empty();
}

std::shared_ptr<IStorage> NspPackage::OpenRomFsStorage() const {
    if (patch_program_nca_) {
        auto st = patch_program_nca_->OpenRomFsStorage(base_program_nca_.get());
        if (st) return st;
    }
    if (base_program_nca_) {
        return base_program_nca_->OpenRomFsStorage(nullptr);
    }
    return nullptr;
}

bool NspPackage::OpenRomFs(RomFs& out_romfs) const {
    auto st = OpenRomFsStorage();
    if (!st) return false;
    return out_romfs.Open(std::move(st));
}

}  // namespace wasmnx::runtime::fs
