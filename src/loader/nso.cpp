#include "loader/nso.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace wasmnx::loader {

namespace {

template <typename T>
bool ReadLe(std::span<const u8> buf, u64 offset, T& out) {
    if (offset > buf.size() || sizeof(T) > buf.size() - offset) {
        return false;
    }
    std::memcpy(&out, buf.data() + offset, sizeof(T));
    return true;
}

u64 AlignUp(u64 v, u64 align) {
    return (v + align - 1) & ~(align - 1);
}

std::string ReadCString(std::span<const u8> buf, u64 offset, u64 max_end) {
    if (offset >= buf.size() || offset >= max_end) {
        return {};
    }
    const u64 limit = std::min<u64>(buf.size(), max_end);
    u64 end = offset;
    while (end < limit && buf[end] != 0) {
        ++end;
    }
    return std::string(reinterpret_cast<const char*>(buf.data() + offset), static_cast<size_t>(end - offset));
}

// DWARF EH pointer encoding constants
constexpr u8 kDwEhPeAbsPtr = 0x00;
constexpr u8 kDwEhPeOmit   = 0xFF;
constexpr u8 kDwEhPeUleb128 = 0x01;
constexpr u8 kDwEhPeUdata2  = 0x02;
constexpr u8 kDwEhPeUdata4  = 0x03;
constexpr u8 kDwEhPeUdata8  = 0x04;
constexpr u8 kDwEhPeSleb128 = 0x09;
constexpr u8 kDwEhPeSdata2  = 0x0A;
constexpr u8 kDwEhPeSdata4  = 0x0B;
constexpr u8 kDwEhPeSdata8  = 0x0C;

constexpr u8 kDwEhPePcRel   = 0x10;
constexpr u8 kDwEhPeDataRel = 0x30;

bool ReadUleb128(std::span<const u8> buf, u64& pos, u64& out) {
    u64 result = 0;
    u32 shift = 0;
    while (pos < buf.size()) {
        const u8 byte = buf[pos++];
        if (shift < 64) {
            result |= static_cast<u64>(byte & 0x7Fu) << shift;
        }
        if ((byte & 0x80u) == 0) {
            out = result;
            return true;
        }
        shift += 7;
        if (shift > 70) {
            return false;
        }
    }
    return false;
}

bool ReadSleb128(std::span<const u8> buf, u64& pos, i64& out) {
    u64 result = 0;
    u32 shift = 0;
    u8 byte = 0;
    while (pos < buf.size()) {
        byte = buf[pos++];
        if (shift < 64) {
            result |= static_cast<u64>(byte & 0x7Fu) << shift;
        }
        shift += 7;
        if ((byte & 0x80u) == 0) {
            if (shift < 64 && (byte & 0x40u) != 0) {
                result |= (~0ULL) << shift;
            }
            out = static_cast<i64>(result);
            return true;
        }
        if (shift > 70) {
            return false;
        }
    }
    return false;
}

bool ReadEncodedPointer(std::span<const u8> buf, u64& pos, u8 enc, u64 datarel_base, u64& out) {
    if (enc == kDwEhPeOmit) {
        out = 0;
        return true;
    }
    const u64 field_pos = pos;
    const u8 fmt = enc & 0x0Fu;
    const u8 app = enc & 0x70u;

    i64 signed_val = 0;
    u64 unsigned_val = 0;
    bool is_signed = false;

    switch (fmt) {
    case kDwEhPeAbsPtr:
    case kDwEhPeUdata8: {
        if (!ReadLe<u64>(buf, pos, unsigned_val)) return false;
        pos += 8;
        break;
    }
    case kDwEhPeUdata4: {
        u32 v = 0;
        if (!ReadLe<u32>(buf, pos, v)) return false;
        pos += 4;
        unsigned_val = v;
        break;
    }
    case kDwEhPeUdata2: {
        u16 v = 0;
        if (!ReadLe<u16>(buf, pos, v)) return false;
        pos += 2;
        unsigned_val = v;
        break;
    }
    case kDwEhPeUleb128: {
        if (!ReadUleb128(buf, pos, unsigned_val)) return false;
        break;
    }
    case kDwEhPeSdata8: {
        if (!ReadLe<i64>(buf, pos, signed_val)) return false;
        pos += 8;
        is_signed = true;
        break;
    }
    case kDwEhPeSdata4: {
        i32 v = 0;
        if (!ReadLe<i32>(buf, pos, v)) return false;
        pos += 4;
        signed_val = v;
        is_signed = true;
        break;
    }
    case kDwEhPeSdata2: {
        i16 v = 0;
        if (!ReadLe<i16>(buf, pos, v)) return false;
        pos += 2;
        signed_val = v;
        is_signed = true;
        break;
    }
    case kDwEhPeSleb128: {
        if (!ReadSleb128(buf, pos, signed_val)) return false;
        is_signed = true;
        break;
    }
    default:
        return false;
    }

    u64 base = 0;
    if (app == kDwEhPePcRel) {
        base = field_pos;
    } else if (app == kDwEhPeDataRel) {
        base = datarel_base;
    } else if (app != 0) {
        return false;
    }

    if (is_signed) {
        out = static_cast<u64>(static_cast<i64>(base) + signed_val);
    } else {
        out = base + unsigned_val;
    }
    return true;
}

struct CieEncodings {
    u8 fde = kDwEhPeAbsPtr;
    u8 lsda = kDwEhPeOmit;
};

// Parse CIE augmentation to find the FDE and LSDA pointer encodings
CieEncodings ParseCieEncodings(std::span<const u8> image, u64 cie_start, u64 cie_end) {
    CieEncodings enc;
    u64 pos = cie_start;
    u32 len32 = 0;
    if (!ReadLe<u32>(image, pos, len32)) return enc;
    pos += 4;
    if (len32 == 0xFFFFFFFFu) {
        pos += 8;
    }
    u32 cie_id = 0;
    if (!ReadLe<u32>(image, pos, cie_id) || cie_id != 0) return enc;
    pos += 4;
    if (pos >= cie_end) return enc;
    const u8 version = image[pos++];
    const u64 aug_start = pos;
    while (pos < cie_end && image[pos] != 0) {
        ++pos;
    }
    if (pos >= cie_end) return enc;
    const std::string aug(reinterpret_cast<const char*>(image.data() + aug_start),
                          static_cast<size_t>(pos - aug_start));
    ++pos;  // skip null terminator

    if (version >= 4) {
        pos += 2;  // address_size + segment_size
    }
    u64 code_align = 0;
    i64 data_align = 0;
    u64 ret_reg = 0;
    if (!ReadUleb128(image, pos, code_align)) return enc;
    if (!ReadSleb128(image, pos, data_align)) return enc;
    if (version == 1) {
        if (pos >= cie_end) return enc;
        ++pos;
    } else {
        if (!ReadUleb128(image, pos, ret_reg)) return enc;
    }

    if (aug.empty() || aug[0] != 'z') {
        return enc;
    }
    u64 aug_len = 0;
    if (!ReadUleb128(image, pos, aug_len)) return enc;
    const u64 aug_data_end = std::min<u64>(cie_end, pos + aug_len);

    for (size_t i = 1; i < aug.size() && pos < aug_data_end; ++i) {
        const char ch = aug[i];
        if (ch == 'R') {
            enc.fde = image[pos++];
        } else if (ch == 'L') {
            enc.lsda = image[pos++];
        } else if (ch == 'P') {
            const u8 pers_enc = image[pos++];
            u64 dummy = 0;
            if (!ReadEncodedPointer(image, pos, pers_enc, 0, dummy)) {
                return enc;
            }
        } else if (ch == 'S') {
            // signal frame flag, no data
        } else {
            break;
        }
    }
    return enc;
}

void ParseEhFrameSection(std::span<const u8> image, u64 eh_frame_start, u64 eh_frame_end,
                         std::vector<EhFde>& out_fdes) {
    if (eh_frame_start >= image.size()) return;
    const u64 limit = std::min<u64>(image.size(), eh_frame_end);
    std::unordered_map<u64, CieEncodings> cie_encodings;

    u64 pos = eh_frame_start;
    while (pos + 4 <= limit) {
        const u64 rec_start = pos;
        u32 len32 = 0;
        if (!ReadLe<u32>(image, pos, len32)) break;
        pos += 4;
        if (len32 == 0) break;  // terminator

        u64 rec_len = len32;
        if (len32 == 0xFFFFFFFFu) {
            if (!ReadLe<u64>(image, pos, rec_len)) break;
            pos += 8;
        }
        const u64 rec_end = pos + rec_len;
        if (rec_end > limit || rec_end <= pos) break;

        u32 cie_ptr = 0;
        if (!ReadLe<u32>(image, pos, cie_ptr)) break;
        const u64 cie_ptr_pos = pos;
        pos += 4;

        if (cie_ptr == 0) {
            cie_encodings[rec_start] = ParseCieEncodings(image, rec_start, rec_end);
        } else {
            const u64 cie_start = cie_ptr_pos - cie_ptr;
            CieEncodings enc;
            auto it = cie_encodings.find(cie_start);
            if (it != cie_encodings.end()) {
                enc = it->second;
            } else if (cie_start < rec_start) {
                enc = ParseCieEncodings(image, cie_start, rec_start);
                cie_encodings[cie_start] = enc;
            }

            u64 pc_begin = 0;
            u64 pc_range = 0;
            if (ReadEncodedPointer(image, pos, enc.fde, 0, pc_begin) &&
                ReadEncodedPointer(image, pos, static_cast<u8>(enc.fde & 0x0Fu), 0, pc_range)) {
                if (pc_range > 0) {
                    u64 aug_len = 0;
                    u64 lsda = 0;
                    if (enc.lsda != kDwEhPeOmit && ReadUleb128(image, pos, aug_len) && aug_len > 0) {
                        const u64 field = pos;
                        // A null pointer is stored as 0 before the pc-relative base is added.
                        if (!ReadEncodedPointer(image, pos, enc.lsda, 0, lsda) || lsda == field) lsda = 0;
                    }
                    out_fdes.push_back(EhFde{pc_begin, pc_range, lsda});
                }
            }
        }
        pos = rec_end;
    }
}

void ParseEhFrameHdr(std::span<const u8> image, u64 hdr_start, u64 hdr_end,
                     std::vector<EhFde>& out_fdes) {
    if (hdr_start + 4 > image.size() || hdr_start >= hdr_end) return;
    u64 pos = hdr_start;
    const u8 version = image[pos++];
    if (version != 1) return;
    const u8 eh_frame_ptr_enc = image[pos++];
    const u8 fde_count_enc = image[pos++];
    const u8 table_enc = image[pos++];

    u64 eh_frame_ptr = 0;
    u64 fde_count = 0;
    if (!ReadEncodedPointer(image, pos, eh_frame_ptr_enc, hdr_start, eh_frame_ptr)) return;
    if (!ReadEncodedPointer(image, pos, fde_count_enc, hdr_start, fde_count)) return;

    // First try walking .eh_frame directly if we have a valid pointer, because it gives exact FDE sizes
    if (eh_frame_ptr_enc != kDwEhPeOmit && eh_frame_ptr < image.size()) {
        ParseEhFrameSection(image, eh_frame_ptr, image.size(), out_fdes);
    }

    // Also inspect the binary-search table in .eh_frame_hdr to catch any entries missed above
    if (table_enc != kDwEhPeOmit && fde_count > 0 && fde_count < 1'000'000) {
        std::unordered_set<u64> seen;
        seen.reserve(out_fdes.size());
        for (const auto& fde : out_fdes) {
            seen.insert(fde.start_offset);
        }
        for (u64 i = 0; i < fde_count && pos < hdr_end; ++i) {
            u64 init_loc = 0;
            u64 fde_addr = 0;
            if (!ReadEncodedPointer(image, pos, table_enc, hdr_start, init_loc)) break;
            if (!ReadEncodedPointer(image, pos, table_enc, hdr_start, fde_addr)) break;
            if (seen.insert(init_loc).second) {
                // Try reading range from FDE if valid
                u64 range = 0;
                if (fde_addr + 16 <= image.size()) {
                    u32 fde_len = 0;
                    u32 cie_off = 0;
                    if (ReadLe<u32>(image, fde_addr, fde_len) && fde_len > 8 && fde_len != 0xFFFFFFFFu &&
                        ReadLe<u32>(image, fde_addr + 4, cie_off) && cie_off != 0 &&
                        fde_addr + 4 >= cie_off) {
                        const u64 cie_start = (fde_addr + 4) - cie_off;
                        const u8 fde_enc = ParseCieEncodings(image, cie_start, fde_addr).fde;
                        u64 p = fde_addr + 8;
                        u64 pc_b = 0;
                        u64 pc_r = 0;
                        if (ReadEncodedPointer(image, p, fde_enc, 0, pc_b) &&
                            ReadEncodedPointer(image, p, static_cast<u8>(fde_enc & 0x0Fu), 0, pc_r)) {
                            range = pc_r;
                        }
                    }
                }
                out_fdes.push_back(EhFde{init_loc, range});
            }
        }
    }
}

void RecordWellKnownSymbols(LoadedModule& out) {
    out.symbol_by_name.clear();
    out.nvn_bootstrap_loader_offset.reset();
    out.nvn_private0_offset.reset();
    out.imports_nvn_bootstrap_loader = false;
    out.imports_nvn_private0 = false;
    out.static_nvn_detected = false;
    out.nvn_api_major_hint.reset();
    out.nvn_api_minor_hint.reset();

    for (u32 i = 0; i < out.symbols.size(); ++i) {
        const auto& sym = out.symbols[i];
        if (!sym.name.empty()) {
            // Prefer defined symbol over undefined if duplicate names exist
            auto it = out.symbol_by_name.find(sym.name);
            if (it == out.symbol_by_name.end() || (!out.symbols[it->second].IsDefined() && sym.IsDefined())) {
                out.symbol_by_name[sym.name] = i;
            }
        }
        if (sym.name == "nvnBootstrapLoader") {
            if (sym.IsDefined()) {
                out.nvn_bootstrap_loader_offset = sym.offset;
            } else {
                out.imports_nvn_bootstrap_loader = true;
            }
        } else if (sym.name == "nvnPrivate0") {
            if (sym.IsDefined()) {
                out.nvn_private0_offset = sym.offset;
            } else {
                out.imports_nvn_private0 = true;
            }
        }
    }
}

void ParseDynSymTable(std::span<const u8> image, u64 symtab_off, u64 sym_count, u64 syment,
                      u64 strtab_off, u64 strsz, LoadedModule& out) {
    if (syment == 0) syment = sizeof(Elf64Sym);
    if (syment < sizeof(Elf64Sym) || symtab_off >= image.size()) return;
    const u64 max_syms = (image.size() - symtab_off) / syment;
    const u64 count = std::min<u64>(sym_count, max_syms);
    const u64 str_end = strsz > 0 ? std::min<u64>(image.size(), strtab_off + strsz) : image.size();

    out.symbols.reserve(static_cast<size_t>(count));
    for (u64 i = 0; i < count; ++i) {
        Elf64Sym raw{};
        if (!ReadLe<Elf64Sym>(image, symtab_off + i * syment, raw)) break;
        Symbol s;
        s.index = static_cast<u32>(i);
        s.name = ReadCString(image, strtab_off + raw.st_name, str_end);
        s.offset = raw.st_value;
        s.size = raw.st_size;
        s.type = raw.st_info & 0x0Fu;
        s.bind = raw.st_info >> 4;
        s.shndx = raw.st_shndx;
        out.symbols.push_back(std::move(s));
    }
}

void ParseRelaTable(std::span<const u8> image, u64 rela_off, u64 rela_sz, u64 rela_ent,
                    bool is_plt, std::vector<Relocation>& out_relas) {
    if (rela_ent == 0) rela_ent = sizeof(Elf64Rela);
    if (rela_ent < sizeof(Elf64Rela) || rela_off >= image.size() || rela_sz == 0) return;
    const u64 count = std::min<u64>(rela_sz / rela_ent, (image.size() - rela_off) / rela_ent);
    for (u64 i = 0; i < count; ++i) {
        Elf64Rela raw{};
        if (!ReadLe<Elf64Rela>(image, rela_off + i * rela_ent, raw)) break;
        Relocation r;
        r.offset = raw.r_offset;
        r.type = static_cast<u32>(raw.r_info & 0xFFFFFFFFULL);
        r.sym_index = static_cast<u32>(raw.r_info >> 32);
        r.addend = raw.r_addend;
        r.is_plt = is_plt;
        out_relas.push_back(r);
    }
}

u64 InferGnuHashSymCount(std::span<const u8> image, u64 gnu_hash_off) {
    u32 nbuckets = 0, symoffset = 0, bloom_size = 0, bloom_shift = 0;
    if (!ReadLe<u32>(image, gnu_hash_off + 0, nbuckets)) return 0;
    if (!ReadLe<u32>(image, gnu_hash_off + 4, symoffset)) return 0;
    if (!ReadLe<u32>(image, gnu_hash_off + 8, bloom_size)) return 0;
    if (!ReadLe<u32>(image, gnu_hash_off + 12, bloom_shift)) return 0;
    (void)bloom_shift;

    const u64 buckets_off = gnu_hash_off + 16 + static_cast<u64>(bloom_size) * 8;
    const u64 chains_off = buckets_off + static_cast<u64>(nbuckets) * 4;
    if (chains_off > image.size()) return 0;

    u32 max_sym = symoffset;
    for (u32 i = 0; i < nbuckets; ++i) {
        u32 b = 0;
        if (!ReadLe<u32>(image, buckets_off + static_cast<u64>(i) * 4, b)) break;
        if (b > max_sym) max_sym = b;
    }
    if (max_sym < symoffset) return symoffset;

    u64 idx = max_sym;
    while (true) {
        u32 chain = 0;
        const u64 off = chains_off + (idx - symoffset) * 4;
        if (!ReadLe<u32>(image, off, chain)) break;
        ++idx;
        if ((chain & 1u) != 0) break;  // end-of-chain sentinel
        if (idx > 2'000'000) break;
    }
    return idx;
}

void ParseDynamicSection(std::span<const u8> image, u64 dynamic_off,
                         u64 hint_dynsym_count, LoadedModule& out) {
    u64 strtab = 0, strsz = 0, symtab = 0, syment = sizeof(Elf64Sym);
    u64 rela = 0, relasz = 0, relaent = sizeof(Elf64Rela);
    u64 relr = 0, relrsz = 0;
    u64 jmprel = 0, pltrelsz = 0;
    u64 dt_hash = 0, dt_gnu_hash = 0;
    u64 init_arr = 0, init_arr_sz = 0;
    bool has_symtab = false;
    bool has_strtab = false;

    for (u64 pos = dynamic_off; pos + sizeof(Elf64Dyn) <= image.size(); pos += sizeof(Elf64Dyn)) {
        Elf64Dyn dyn{};
        if (!ReadLe<Elf64Dyn>(image, pos, dyn)) break;
        if (dyn.d_tag == kDtNull) break;

        switch (dyn.d_tag) {
        case kDtStrTab:      strtab = dyn.d_val; has_strtab = true; break;
        case kDtStrSz:       strsz = dyn.d_val; break;
        case kDtSymTab:      symtab = dyn.d_val; has_symtab = true; break;
        case kDtSymEnt:      syment = dyn.d_val; break;
        case kDtRela:        rela = dyn.d_val; break;
        case kDtRelaSz:      relasz = dyn.d_val; break;
        case kDtRelaEnt:     relaent = dyn.d_val; break;
        case 35:             relrsz = dyn.d_val; break;  // DT_RELRSZ
        case 36:             relr = dyn.d_val; break;    // DT_RELR
        case kDtJmpRel:      jmprel = dyn.d_val; break;
        case kDtPltRelSz:    pltrelsz = dyn.d_val; break;
        case kDtHash:        dt_hash = dyn.d_val; break;
        case kDtGnuHash:     dt_gnu_hash = dyn.d_val; break;
        case kDtInit:        out.init_offset = dyn.d_val; break;
        case kDtFini:        out.fini_offset = dyn.d_val; break;
        case kDtInitArray:   init_arr = dyn.d_val; break;
        case kDtInitArraySz: init_arr_sz = dyn.d_val; break;
        default: break;
        }
    }

    if (init_arr != 0 && init_arr_sz >= 8 && init_arr < image.size()) {
        const u64 cnt = std::min<u64>(init_arr_sz / 8, (image.size() - init_arr) / 8);
        for (u64 i = 0; i < cnt; ++i) {
            u64 fn_off = 0;
            if (ReadLe<u64>(image, init_arr + i * 8, fn_off) && fn_off != 0) {
                out.init_array.push_back(fn_off);
            }
        }
    }

    if (rela != 0 && relasz != 0) {
        ParseRelaTable(image, rela, relasz, relaent, false, out.relocations);
    }
    if (jmprel != 0 && pltrelsz != 0) {
        ParseRelaTable(image, jmprel, pltrelsz, sizeof(Elf64Rela), true, out.relocations);
    }
    if (relr != 0 && relrsz >= 8 && relr + relrsz <= image.size()) {
        const u64 text_start = out.text_offset;
        const u64 text_end = out.text_offset + out.text_size;
        std::unordered_set<u64> seen;
        auto record_loc = [&](u64 loc) {
            u64 target = 0;
            if (ReadLe<u64>(image, loc, target) &&
                target >= text_start && target < text_end &&
                (target & 3ULL) == 0 && seen.insert(target).second) {
                out.relr_code_targets.push_back(target);
            }
        };
        u64 where = 0;
        for (u64 p = relr; p + 8 <= relr + relrsz; p += 8) {
            u64 entry = 0;
            if (!ReadLe<u64>(image, p, entry)) break;
            if ((entry & 1ULL) == 0) {
                where = entry;
                record_loc(where);
                where += 8;
            } else {
                const u64 bm = entry >> 1;
                for (u32 bit = 0; bit < 63; ++bit) {
                    if ((bm & (1ULL << bit)) != 0) {
                        record_loc(where + static_cast<u64>(bit) * 8);
                    }
                }
                where += 63ULL * 8;
            }
        }
    }

    if (has_symtab && has_strtab) {
        u64 sym_count = 0;
        if (dt_hash != 0 && dt_hash + 8 <= image.size()) {
            u32 nchain = 0;
            if (ReadLe<u32>(image, dt_hash + 4, nchain)) {
                sym_count = nchain;
            }
        }
        if (sym_count == 0 && dt_gnu_hash != 0) {
            sym_count = InferGnuHashSymCount(image, dt_gnu_hash);
        }
        if (sym_count == 0 && hint_dynsym_count > 0) {
            sym_count = hint_dynsym_count;
        }
        if (sym_count == 0 && strtab > symtab && syment >= sizeof(Elf64Sym)) {
            sym_count = (strtab - symtab) / syment;
        }
        if (sym_count > 0) {
            ParseDynSymTable(image, symtab, sym_count, syment, strtab, strsz, out);
        }
    }
}

// Standard ELF64 headers for ParseElf64
struct Elf64Ehdr {
    u8 e_ident[16];
    u16 e_type;
    u16 e_machine;
    u32 e_version;
    u64 e_entry;
    u64 e_phoff;
    u64 e_shoff;
    u32 e_flags;
    u16 e_ehsize;
    u16 e_phentsize;
    u16 e_phnum;
    u16 e_shentsize;
    u16 e_shnum;
    u16 e_shstrndx;
};

struct Elf64Phdr {
    u32 p_type;
    u32 p_flags;
    u64 p_offset;
    u64 p_vaddr;
    u64 p_paddr;
    u64 p_filesz;
    u64 p_memsz;
    u64 p_align;
};

struct Elf64Shdr {
    u32 sh_name;
    u32 sh_type;
    u64 sh_flags;
    u64 sh_addr;
    u64 sh_offset;
    u64 sh_size;
    u32 sh_link;
    u32 sh_info;
    u64 sh_addralign;
    u64 sh_entsize;
};

i64 SignExtendBits(u64 val, unsigned bits) {
    const u64 shift = 64 - bits;
    return static_cast<i64>(val << shift) >> shift;
}

bool IsAsciiIdentChar(u8 ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_';
}

std::vector<u64> FindNullTerminatedRoStrings(std::span<const u8> image,
                                             u64 ro_start,
                                             u64 ro_end,
                                             std::string_view needle) {
    std::vector<u64> matches;
    if (needle.empty() || ro_end <= ro_start || ro_end > image.size()) {
        return matches;
    }
    const u64 need_len = needle.size();
    if (ro_end - ro_start < need_len + 1) {
        return matches;
    }
    const u8* begin = image.data() + ro_start;
    const u8* end = image.data() + ro_end;
    const u8* cur = begin;
    while (cur < end) {
        const auto* hit = static_cast<const u8*>(
            std::memchr(cur, static_cast<unsigned char>(needle[0]), static_cast<size_t>(end - cur)));
        if (!hit) break;
        const u64 pos = static_cast<u64>(hit - image.data());
        if (pos + need_len < ro_end &&
            std::memcmp(hit, needle.data(), need_len) == 0 &&
            image[pos + need_len] == 0) {
            if (pos == ro_start || !IsAsciiIdentChar(image[pos - 1])) {
                matches.push_back(pos);
            }
        }
        cur = hit + 1;
    }
    return matches;
}

bool IsValidA64FunctionPrologue(u32 insn) {
    // STP Xt1, Xt2, [SP, #imm]! (64-bit GPR pre-index on SP)
    if ((insn & 0xFFC003E0u) == 0xA98003E0u) {
        return true;
    }
    // STP Dt1/Qt1, Dt2/Qt2, [SP, #imm]! (SIMD/FP pre-index on SP, opc != 3)
    if ((insn & 0x3FC003E0u) == 0x2D8003E0u && ((insn >> 30) != 3u)) {
        return true;
    }
    // STR Wt/Xt, [SP, #imm]! (32/64-bit GPR pre-index on SP)
    if ((insn & 0xBFE00FE0u) == 0xB8000FE0u) {
        return true;
    }
    // SUB SP, SP, #imm (64-bit immediate)
    if ((insn & 0xFF8003FFu) == 0xD10003FFu) {
        return true;
    }
    return false;
}

bool ValidateNvnBootstrapTarget(std::span<const u8> image,
                                u64 text_start,
                                u64 text_end,
                                u64 target,
                                bool& out_has_br) {
    out_has_br = false;
    if (target < text_start || target + 4 > text_end || (target & 3u) != 0) {
        return false;
    }
    u32 first = 0;
    if (!ReadLe<u32>(image, target, first)) {
        return false;
    }
    bool valid_prologue = IsValidA64FunctionPrologue(first);
    if (!valid_prologue && first == 0xD3409FD1u && target + 8ULL * 4ULL <= text_end) {
        // Software-PAC prologue (ubfx x17, x30, #0, #40; ...; stp at +0x1C)
        u32 post_pac = 0;
        if (ReadLe<u32>(image, target + 7ULL * 4ULL, post_pac)) {
            valid_prologue = IsValidA64FunctionPrologue(post_pac);
        }
    }
    if (!valid_prologue) {
        return false;
    }

    auto is_cfi_br_trampoline = [&](u64 stub_pc) -> bool {
        if (stub_pc < text_start || stub_pc + 4 > text_end || (stub_pc & 3u) != 0) return false;
        const u64 stub_end = std::min<u64>(text_end, stub_pc + 8ULL * 4ULL);
        for (u64 spc = stub_pc; spc + 4 <= stub_end; spc += 4) {
            u32 si = 0;
            if (!ReadLe<u32>(image, spc, si)) break;
            if ((si & 0xFFFFFC1Fu) == 0xD61F0000u) return true;  // BR Xn
            if ((si & 0xFFFFFC1Fu) == 0xD65F0000u) break;        // RET
        }
        return false;
    };

    bool has_dispatch = false;
    const u64 scan_end = std::min<u64>(text_end, target + 40ULL * 4ULL);
    for (u64 pc = target; pc + 4 <= scan_end; pc += 4) {
        u32 insn = 0;
        if (!ReadLe<u32>(image, pc, insn)) break;
        if ((insn & 0xFFFFFC1Fu) == 0xD61F0000u) {  // BR Xn
            out_has_br = true;
            has_dispatch = true;
        } else if ((insn & 0xFFFFFC1Fu) == 0xD63F0000u) {  // BLR Xn
            has_dispatch = true;
        } else if ((insn & 0xFC000000u) == 0x14000000u ||
                   (insn & 0xFC000000u) == 0x94000000u) {  // B / BL to CFI BR trampoline
            const i64 disp = SignExtendBits(insn & 0x03FFFFFFu, 26) * 4;
            const i64 branch_s = static_cast<i64>(pc) + disp;
            if (branch_s >= 0 && is_cfi_br_trampoline(static_cast<u64>(branch_s))) {
                out_has_br = true;
                has_dispatch = true;
            }
        }
    }
    return has_dispatch;
}

void TryExtractNvnApiVersionHint(std::span<const u8> image,
                                 u64 text_start,
                                 u64 text_end,
                                 u64 caller_pc,
                                 LoadedModule& mod) {
    const u64 win_start = (caller_pc > text_start + 64ULL * 4ULL) ? (caller_pc - 64ULL * 4ULL) : text_start;
    const u64 win_end = std::min<u64>(text_end, caller_pc + 64ULL * 4ULL);

    // Look for adjacent/nearby MOVZ W0, #major and MOVZ W1, #minor (e.g., #53 and #3xx)
    std::optional<u32> last_w0;
    u64 last_w0_pc = 0;
    std::optional<u32> last_w1;
    u64 last_w1_pc = 0;

    for (u64 pc = win_start; pc + 4 <= win_end; pc += 4) {
        u32 insn = 0;
        if (!ReadLe<u32>(image, pc, insn)) break;
        // MOVZ Wd/Xd, #imm16, LSL #0: sf(31) 10 100101 00 imm16(20:5) Rd(4:0)
        if ((insn & 0x7FE00000u) == 0x52800000u) {
            const u32 rd = insn & 0x1Fu;
            const u32 imm16 = (insn >> 5) & 0xFFFFu;
            if (rd == 0) {
                last_w0 = imm16;
                last_w0_pc = pc;
            } else if (rd == 1) {
                last_w1 = imm16;
                last_w1_pc = pc;
            }
            if (last_w0.has_value() && last_w1.has_value()) {
                const u64 dist = (last_w0_pc > last_w1_pc) ? (last_w0_pc - last_w1_pc) : (last_w1_pc - last_w0_pc);
                if (dist <= 4ULL * 4ULL && *last_w0 >= 40u && *last_w0 <= 70u && *last_w1 > 0u && *last_w1 <= 1000u) {
                    mod.nvn_api_major_hint = *last_w0;
                    mod.nvn_api_minor_hint = *last_w1;
                    return;
                }
            }
        }
    }
}

}  // namespace

bool DetectStaticNvnBootstrap(LoadedModule& mod) {
    if (mod.text_size < 8 || mod.ro_size < 24 || mod.image.empty()) {
        return false;
    }

    const auto image = std::span<const u8>(mod.image);
    const u64 text_start = mod.text_offset;
    const u64 text_end = std::min<u64>(mod.text_offset + mod.text_size, image.size());
    const u64 ro_start = mod.ro_offset;
    const u64 ro_end = std::min<u64>(mod.ro_offset + mod.ro_size, image.size());
    if (text_end <= text_start || ro_end <= ro_start) {
        return false;
    }

    const std::vector<u64> get_proc_addrs =
        FindNullTerminatedRoStrings(image, ro_start, ro_end, "nvnDeviceGetProcAddress");
    if (get_proc_addrs.empty()) {
        return false;
    }
    const std::vector<u64> dev_init_addrs =
        FindNullTerminatedRoStrings(image, ro_start, ro_end, "nvnDeviceInitialize");

    struct TargetString {
        u64 addr = 0;
        u64 page = 0;
        u32 off12 = 0;
        bool is_get_proc = false;
    };
    std::vector<TargetString> targets;
    targets.reserve(get_proc_addrs.size() + dev_init_addrs.size());
    std::vector<u64> target_pages;

    auto add_target = [&](u64 addr, bool is_get_proc) {
        const u64 page = addr & ~0xFFFULL;
        targets.push_back(TargetString{addr, page, static_cast<u32>(addr & 0xFFFu), is_get_proc});
        if (std::find(target_pages.begin(), target_pages.end(), page) == target_pages.end()) {
            target_pages.push_back(page);
        }
    };
    for (u64 a : get_proc_addrs) add_target(a, true);
    for (u64 a : dev_init_addrs) add_target(a, false);

    auto find_target_by_va = [&](u64 va) -> const TargetString* {
        for (const auto& t : targets) {
            if (t.addr == va) return &t;
        }
        return nullptr;
    };

    struct Candidate {
        u64 target = 0;
        u32 get_proc_hits = 0;
        u32 dev_init_hits = 0;
        bool has_br = false;
        u64 first_caller_pc = 0;
    };
    std::unordered_map<u64, Candidate> candidates;

    auto scan_bl_after_x0 = [&](u64 x0_ready_pc, bool is_get_proc) {
        for (u64 k = 1; k <= 10; ++k) {
            const u64 bl_pc = x0_ready_pc + k * 4ULL;
            if (bl_pc + 4 > text_end) break;
            u32 ib = 0;
            if (!ReadLe<u32>(image, bl_pc, ib)) break;

            // BL imm26: 100101 imm26
            if ((ib & 0xFC000000u) == 0x94000000u) {
                const i64 disp = SignExtendBits(ib & 0x03FFFFFFu, 26) * 4;
                const i64 target_s = static_cast<i64>(bl_pc) + disp;
                if (target_s >= 0) {
                    const u64 target = static_cast<u64>(target_s);
                    bool has_br = false;
                    if (ValidateNvnBootstrapTarget(image, text_start, text_end, target, has_br)) {
                        auto [it, inserted] = candidates.try_emplace(target);
                        auto& cand = it->second;
                        if (inserted) {
                            cand.target = target;
                            cand.first_caller_pc = x0_ready_pc;
                        }
                        if (is_get_proc) {
                            if (cand.get_proc_hits == 0) {
                                cand.first_caller_pc = x0_ready_pc;
                            }
                            ++cand.get_proc_hits;
                        } else {
                            ++cand.dev_init_hits;
                        }
                        cand.has_br = cand.has_br || has_br;
                    }
                }
                break;  // BL clobbers X0
            }

            // Stop on unconditional B, BR, BLR, RET
            if ((ib & 0xFC000000u) == 0x14000000u ||
                (ib & 0xFFFFFC1Fu) == 0xD61F0000u ||
                (ib & 0xFFFFFC1Fu) == 0xD63F0000u ||
                (ib & 0xFFFFFC1Fu) == 0xD65F0000u) {
                break;
            }
            // Stop if X0 is directly overwritten by ADR/ADRP X0
            if ((ib & 0x1F00001Fu) == 0x10000000u) {
                break;
            }
        }
    };

    for (u64 pc = text_start; pc + 4 <= text_end; pc += 4) {
        u32 insn = 0;
        if (!ReadLe<u32>(image, pc, insn)) break;

        // ADR / ADRP: op(31) immlo(30:29) 10000(28:24) immhi(23:5) Rd(4:0)
        if ((insn & 0x1F000000u) != 0x10000000u) continue;
        const u32 xd = insn & 0x1Fu;
        if (xd == 31) continue;

        const bool is_adrp = (insn >> 31) != 0;
        const u64 immlo = (insn >> 29) & 0x3u;
        const u64 immhi = (insn >> 5) & 0x7FFFFu;
        const i64 imm21 = SignExtendBits((immhi << 2) | immlo, 21);

        if (!is_adrp) {
            const i64 target_s = static_cast<i64>(pc) + imm21;
            if (target_s < 0) continue;
            const TargetString* hit = find_target_by_va(static_cast<u64>(target_s));
            if (!hit) continue;
            if (xd == 0) {
                scan_bl_after_x0(pc, hit->is_get_proc);
            } else {
                // Check for MOV X0, Xd (ORR X0, XZR, Xd) within 1..4 instructions
                for (u64 j = 1; j <= 4; ++j) {
                    const u64 mpc = pc + j * 4ULL;
                    if (mpc + 4 > text_end) break;
                    u32 mi = 0;
                    if (!ReadLe<u32>(image, mpc, mi)) break;
                    if ((mi & 0xFFE0FFFFu) == 0xAA0003E0u && ((mi >> 16) & 0x1Fu) == xd) {
                        scan_bl_after_x0(mpc, hit->is_get_proc);
                        break;
                    }
                    if ((mi & 0xFC000000u) == 0x14000000u ||
                        (mi & 0xFC000000u) == 0x94000000u ||
                        (mi & 0xFFFFFC1Fu) == 0xD61F0000u ||
                        (mi & 0xFFFFFC1Fu) == 0xD63F0000u ||
                        (mi & 0xFFFFFC1Fu) == 0xD65F0000u) {
                        break;
                    }
                }
            }
            continue;
        }

        const u64 page = (pc & ~0xFFFULL) + static_cast<u64>(imm21 << 12);
        if (std::find(target_pages.begin(), target_pages.end(), page) == target_pages.end()) {
            continue;
        }

        // Look ahead 1..6 instructions for ADD X0, Xd, #off12 (or ADD Xk, Xd, #off12 -> MOV X0, Xk)
        bool matched_add = false;
        for (u64 j = 1; j <= 6; ++j) {
            const u64 add_pc = pc + j * 4ULL;
            if (add_pc + 4 > text_end) break;
            u32 i2 = 0;
            if (!ReadLe<u32>(image, add_pc, i2)) break;

            // ADD Xr, Xn, #imm12 (64-bit, sh=0): 1001000100 imm12(21:10) Rn(9:5) Rd(4:0)
            if ((i2 & 0xFFC00000u) == 0x91000000u) {
                const u32 rn = (i2 >> 5) & 0x1Fu;
                const u32 rd = i2 & 0x1Fu;
                if (rn == xd && rd != 31) {
                    const u32 imm12 = (i2 >> 10) & 0xFFFu;
                    const TargetString* hit = find_target_by_va(page + imm12);
                    if (hit) {
                        matched_add = true;
                        if (rd == 0) {
                            scan_bl_after_x0(add_pc, hit->is_get_proc);
                            break;
                        }
                        // Support compiler scheduling: ADD Xk, Xd, #off12 ; ... ; MOV X0, Xk ; ... ; BL
                        for (u64 m = 1; m <= 4; ++m) {
                            const u64 mpc = add_pc + m * 4ULL;
                            if (mpc + 4 > text_end) break;
                            u32 mi = 0;
                            if (!ReadLe<u32>(image, mpc, mi)) break;
                            if ((mi & 0xFFE0FFFFu) == 0xAA0003E0u && ((mi >> 16) & 0x1Fu) == rd) {
                                scan_bl_after_x0(mpc, hit->is_get_proc);
                                break;
                            }
                            if ((mi & 0xFC000000u) == 0x14000000u ||
                                (mi & 0xFC000000u) == 0x94000000u ||
                                (mi & 0xFFFFFC1Fu) == 0xD61F0000u ||
                                (mi & 0xFFFFFC1Fu) == 0xD63F0000u ||
                                (mi & 0xFFFFFC1Fu) == 0xD65F0000u) {
                                break;
                            }
                        }
                        break;
                    }
                }
            }

            // Stop if control leaves the basic block or xd is overwritten by another ADRP/ADR
            if ((i2 & 0xFC000000u) == 0x14000000u ||
                (i2 & 0xFFFFFC1Fu) == 0xD61F0000u ||
                (i2 & 0xFFFFFC1Fu) == 0xD65F0000u) {
                break;
            }
            if ((i2 & 0x1F000000u) == 0x10000000u && (i2 & 0x1Fu) == xd) {
                break;
            }
            // BL/BLR clobbers caller-saved X0..X18
            if (xd <= 18 &&
                ((i2 & 0xFC000000u) == 0x94000000u || (i2 & 0xFFFFFC1Fu) == 0xD63F0000u)) {
                break;
            }
        }

        // If string is page-aligned (off12 == 0) and loaded directly into X0 without ADD
        if (!matched_add && xd == 0) {
            if (const TargetString* exact_page = find_target_by_va(page)) {
                scan_bl_after_x0(pc, exact_page->is_get_proc);
            }
        }
    }

    const Candidate* best = nullptr;
    for (const auto& [_, cand] : candidates) {
        if (cand.get_proc_hits == 0) continue;
        if (!best) {
            best = &cand;
            continue;
        }
        const bool cand_both = cand.dev_init_hits > 0;
        const bool best_both = best->dev_init_hits > 0;
        if (cand_both != best_both) {
            if (cand_both) best = &cand;
            continue;
        }
        if (cand.has_br != best->has_br) {
            if (cand.has_br) best = &cand;
            continue;
        }
        const u32 cand_score = cand.get_proc_hits + cand.dev_init_hits;
        const u32 best_score = best->get_proc_hits + best->dev_init_hits;
        if (cand_score != best_score) {
            if (cand_score > best_score) best = &cand;
            continue;
        }
        if (cand.target < best->target) {
            best = &cand;
        }
    }

    if (!best) {
        return false;
    }

    mod.nvn_bootstrap_loader_offset = best->target;
    mod.static_nvn_detected = true;
    TryExtractNvnApiVersionHint(image, text_start, text_end, best->first_caller_pc, mod);
    return true;
}

const Symbol* LoadedModule::FindSymbol(std::string_view name) const {
    auto it = symbol_by_name.find(std::string(name));
    if (it == symbol_by_name.end()) {
        return nullptr;
    }
    return &symbols[it->second];
}

bool Lz4Decompress(std::span<const u8> src, std::span<u8> dst, size_t* out_written) {
    size_t sp = 0;
    size_t dp = 0;

    while (sp < src.size()) {
        const u8 token = src[sp++];
        size_t lit_len = (token >> 4) & 0x0Fu;
        if (lit_len == 15) {
            while (true) {
                if (sp >= src.size()) return false;
                const u8 extra = src[sp++];
                lit_len += extra;
                if (extra != 255) break;
            }
        }

        if (lit_len > src.size() - sp || lit_len > dst.size() - dp) {
            return false;
        }
        if (lit_len > 0) {
            std::memcpy(dst.data() + dp, src.data() + sp, lit_len);
            sp += lit_len;
            dp += lit_len;
        }

        if (sp == src.size()) {
            break;  // Last sequence ends after literals
        }

        if (src.size() - sp < 2) {
            return false;
        }
        const size_t offset = static_cast<size_t>(src[sp]) | (static_cast<size_t>(src[sp + 1]) << 8);
        sp += 2;
        if (offset == 0 || offset > dp) {
            return false;
        }

        size_t match_len = (token & 0x0Fu) + 4;
        if ((token & 0x0Fu) == 15) {
            while (true) {
                if (sp >= src.size()) return false;
                const u8 extra = src[sp++];
                match_len += extra;
                if (extra != 255) break;
            }
        }

        if (match_len > dst.size() - dp) {
            return false;
        }
        // Byte-by-byte copy handles overlapping matches (offset < match_len) accurately
        size_t match_pos = dp - offset;
        for (size_t i = 0; i < match_len; ++i) {
            dst[dp++] = dst[match_pos++];
        }
    }

    if (out_written) {
        *out_written = dp;
    }
    return dp == dst.size();
}

std::vector<u8> Lz4Compress(std::span<const u8> src) {
    std::vector<u8> out;
    if (src.empty()) {
        return out;
    }

    constexpr size_t kHashLog = 14;
    constexpr size_t kHashSize = 1u << kHashLog;
    constexpr size_t kMinMatch = 4;
    constexpr size_t kLastLiterals = 5;
    constexpr size_t kMaxDistance = 65535;

    std::vector<i32> hash_table(kHashSize, -1);
    auto hash4 = [&](size_t pos) -> u32 {
        u32 v = 0;
        std::memcpy(&v, src.data() + pos, 4);
        return (v * 2654435761u) >> (32 - kHashLog);
    };

    auto emit_length = [&](size_t len) {
        while (len >= 255) {
            out.push_back(255);
            len -= 255;
        }
        out.push_back(static_cast<u8>(len));
    };

    size_t anchor = 0;
    size_t pos = 0;
    const size_t n = src.size();
    const size_t mflimit = n > 12 ? n - 12 : 0;

    while (pos < mflimit) {
        const u32 h = hash4(pos);
        const i32 ref = hash_table[h];
        hash_table[h] = static_cast<i32>(pos);

        if (ref >= 0 && pos - static_cast<size_t>(ref) <= kMaxDistance &&
            std::memcmp(src.data() + ref, src.data() + pos, kMinMatch) == 0) {
            const size_t offset = pos - static_cast<size_t>(ref);
            size_t match_len = kMinMatch;
            const size_t max_match_end = n > kLastLiterals ? n - kLastLiterals : n;
            while (pos + match_len < max_match_end &&
                   src[static_cast<size_t>(ref) + match_len] == src[pos + match_len]) {
                ++match_len;
            }

            const size_t lit_len = pos - anchor;
            const size_t ml_code = match_len - kMinMatch;
            const u8 token = static_cast<u8>(
                (std::min<size_t>(lit_len, 15) << 4) | std::min<size_t>(ml_code, 15));
            out.push_back(token);
            if (lit_len >= 15) {
                emit_length(lit_len - 15);
            }
            out.insert(out.end(), src.data() + anchor, src.data() + pos);
            out.push_back(static_cast<u8>(offset & 0xFFu));
            out.push_back(static_cast<u8>((offset >> 8) & 0xFFu));
            if (ml_code >= 15) {
                emit_length(ml_code - 15);
            }

            pos += match_len;
            anchor = pos;
        } else {
            ++pos;
        }
    }

    // Final literal-only sequence
    const size_t rem = n - anchor;
    const u8 token = static_cast<u8>(std::min<size_t>(rem, 15) << 4);
    out.push_back(token);
    if (rem >= 15) {
        emit_length(rem - 15);
    }
    out.insert(out.end(), src.data() + anchor, src.data() + n);
    return out;
}

bool ParseNro(std::span<const u8> nro_bytes, LoadedModule& out, std::string* err) {
    out = LoadedModule{};
    if (nro_bytes.size() < 0x80) {
        if (err) *err = "NRO buffer smaller than 0x80-byte NroHeader";
        return false;
    }
    u32 magic = 0;
    std::memcpy(&magic, nro_bytes.data() + 0x10, 4);
    if (magic != 0x304F524Eu) {  // "NRO0"
        if (err) *err = "Invalid NRO0 magic";
        return false;
    }

    u32 mod0_off = 0;
    u32 nro_size = 0, flags = 0;
    u32 text_off = 0, text_sz = 0, ro_off = 0, ro_sz = 0, data_off = 0, data_sz = 0, bss_sz = 0;
    u32 dynstr_off = 0, dynstr_sz = 0, dynsym_off = 0, dynsym_sz = 0;
    std::memcpy(&mod0_off, nro_bytes.data() + 0x04, 4);
    std::memcpy(&nro_size, nro_bytes.data() + 0x18, 4);
    std::memcpy(&flags, nro_bytes.data() + 0x1C, 4);
    std::memcpy(&text_off, nro_bytes.data() + 0x20, 4);
    std::memcpy(&text_sz, nro_bytes.data() + 0x24, 4);
    std::memcpy(&ro_off, nro_bytes.data() + 0x28, 4);
    std::memcpy(&ro_sz, nro_bytes.data() + 0x2C, 4);
    std::memcpy(&data_off, nro_bytes.data() + 0x30, 4);
    std::memcpy(&data_sz, nro_bytes.data() + 0x34, 4);
    std::memcpy(&bss_sz, nro_bytes.data() + 0x38, 4);
    std::memcpy(out.build_id.data(), nro_bytes.data() + 0x40, 0x20);
    std::memcpy(&dynstr_off, nro_bytes.data() + 0x70, 4);
    std::memcpy(&dynstr_sz, nro_bytes.data() + 0x74, 4);
    std::memcpy(&dynsym_off, nro_bytes.data() + 0x78, 4);
    std::memcpy(&dynsym_sz, nro_bytes.data() + 0x7C, 4);

    const bool aligned_header = (flags & 1u) != 0;
    if (text_off != 0 || (aligned_header && text_sz <= 0x1000)) {
        if (err) *err = "Invalid NRO0 text layout";
        return false;
    }

    const u64 image_end = static_cast<u64>(data_off) + data_sz;
    if (image_end == 0 || image_end > nro_bytes.size()) {
        if (err) *err = "NRO0 segment range exceeds buffer";
        return false;
    }

    out.text_offset = aligned_header ? 0x1000ULL : 0ULL;
    out.text_size = static_cast<u64>(text_sz) - out.text_offset;
    out.ro_offset = ro_off;
    out.ro_size = ro_sz;
    out.data_offset = data_off;
    out.data_size = data_sz;
    out.bss_offset = image_end;
    out.bss_size = bss_sz;

    const u64 loaded_size = AlignUp(std::max<u64>({image_end, 0x1000ULL}), 0x1000);
    const u64 virtual_size = AlignUp(image_end + bss_sz, 0x1000);
    if (loaded_size > (1024ULL << 20)) {
        if (err) *err = "NRO0 loaded segments exceed 1 GiB sanity limit";
        return false;
    }
    out.virtual_size = virtual_size;
    const u64 alloc_size = (virtual_size <= (16ULL << 20)) ? virtual_size : loaded_size;
    out.image.assign(static_cast<std::size_t>(alloc_size), 0);
    std::memcpy(out.image.data(), nro_bytes.data(), static_cast<std::size_t>(image_end));

    const auto img_span = std::span<const u8>(out.image);
    const u64 hint_dynsym_count = dynsym_sz / sizeof(Elf64Sym);

    if (mod0_off >= 4 && mod0_off + sizeof(Mod0Header) <= out.image.size()) {
        Mod0Header mod0{};
        if (ReadLe<Mod0Header>(img_span, mod0_off, mod0) && mod0.magic == kMod0Magic) {
            out.has_mod0 = true;
            out.mod0_offset = mod0_off;
            const i64 dyn_signed = static_cast<i64>(mod0_off) + mod0.dynamic_offset;
            if (dyn_signed >= 0 && static_cast<u64>(dyn_signed) < out.image.size()) {
                out.dynamic_offset = static_cast<u64>(dyn_signed);
                ParseDynamicSection(img_span, out.dynamic_offset, hint_dynsym_count, out);
            }
            const i64 eh_start_s = static_cast<i64>(mod0_off) + mod0.eh_frame_hdr_start_offset;
            const i64 eh_end_s = static_cast<i64>(mod0_off) + mod0.eh_frame_hdr_end_offset;
            if (eh_start_s > 0 && eh_end_s > eh_start_s &&
                static_cast<u64>(eh_end_s) <= out.image.size()) {
                ParseEhFrameHdr(img_span, static_cast<u64>(eh_start_s),
                                static_cast<u64>(eh_end_s), out.eh_fdes);
            }
        }
    }

    if (out.symbols.empty() && dynsym_sz >= sizeof(Elf64Sym) && dynstr_sz > 0) {
        ParseDynSymTable(img_span, dynsym_off, hint_dynsym_count, sizeof(Elf64Sym),
                         dynstr_off, dynstr_sz, out);
    }

    RecordWellKnownSymbols(out);
    if (!out.nvn_bootstrap_loader_offset.has_value() && !out.imports_nvn_bootstrap_loader) {
        DetectStaticNvnBootstrap(out);
    }
    return true;
}

bool ParseNso(std::span<const u8> nso_bytes, LoadedModule& out, std::string* err) {
    out = LoadedModule{};
    if (nso_bytes.size() >= 0x80) {
        u32 nro_magic = 0;
        std::memcpy(&nro_magic, nso_bytes.data() + 0x10, 4);
        if (nro_magic == 0x304F524Eu) {
            return ParseNro(nso_bytes, out, err);
        }
    }
    if (nso_bytes.size() < sizeof(NsoHeader)) {
        if (err) *err = "NSO buffer smaller than 0x100-byte NsoHeader";
        return false;
    }

    NsoHeader hdr{};
    std::memcpy(&hdr, nso_bytes.data(), sizeof(NsoHeader));
    if (hdr.magic != kNsoMagic) {
        if (err) *err = "Invalid NSO0 magic";
        return false;
    }

    out.build_id = hdr.build_id;
    if (hdr.module_name_size > 1 &&
        static_cast<u64>(hdr.module_name_offset) + hdr.module_name_size <= nso_bytes.size()) {
        out.module_name = ReadCString(nso_bytes, hdr.module_name_offset,
                                      static_cast<u64>(hdr.module_name_offset) + hdr.module_name_size);
    }

    out.text_offset = hdr.text.memory_offset;
    out.text_size = hdr.text.decompressed_size;
    out.ro_offset = hdr.ro.memory_offset;
    out.ro_size = hdr.ro.decompressed_size;
    out.data_offset = hdr.data.memory_offset;
    out.data_size = hdr.data.decompressed_size;
    out.bss_offset = static_cast<u64>(hdr.data.memory_offset) + hdr.data.decompressed_size;
    out.bss_size = hdr.bss_size;

    const u64 end_text = out.text_offset + out.text_size;
    const u64 end_ro = out.ro_offset + out.ro_size;
    const u64 end_data = out.data_offset + out.data_size;
    const u64 end_data_bss = end_data + out.bss_size;
    const u64 loaded_size = AlignUp(std::max({end_text, end_ro, end_data, u64{0x1000}}), 0x1000);
    const u64 virtual_size = AlignUp(std::max({loaded_size, end_data_bss}), 0x1000);
    if (loaded_size > (1024ULL << 20)) {
        if (err) *err = "NSO loaded segments exceed 1 GiB sanity limit";
        return false;
    }
    if (virtual_size > (4096ULL << 20)) {
        if (err) *err = "NSO virtual image exceeds 4 GiB sanity limit";
        return false;
    }
    out.virtual_size = virtual_size;

    // Avoid allocating hundreds of MiB of zero-filled .bss inside the recompiler;
    // keep .bss in `out.image` only for small images (<= 16 MiB) used by standalone raw tests.
    const u64 alloc_size = (virtual_size <= (16ULL << 20)) ? virtual_size : loaded_size;
    out.image.assign(static_cast<size_t>(alloc_size), 0);

    auto load_segment = [&](const NsoSegmentHeader& seg, u32 comp_size, bool compressed,
                            const char* seg_name) -> bool {
        if (seg.decompressed_size == 0) return true;
        const u64 file_size = compressed ? comp_size : seg.decompressed_size;
        if (static_cast<u64>(seg.file_offset) + file_size > nso_bytes.size()) {
            if (err) *err = std::string("NSO ") + seg_name + " segment out of file bounds";
            return false;
        }
        auto dst = std::span<u8>(out.image.data() + seg.memory_offset, seg.decompressed_size);
        auto src = nso_bytes.subspan(seg.file_offset, static_cast<size_t>(file_size));
        if (compressed) {
            if (!Lz4Decompress(src, dst)) {
                if (err) *err = std::string("NSO ") + seg_name + " LZ4 decompression failed";
                return false;
            }
        } else {
            std::memcpy(dst.data(), src.data(), seg.decompressed_size);
        }
        return true;
    };

    if (!load_segment(hdr.text, hdr.text_compressed_size, (hdr.flags & 1u) != 0, ".text")) return false;
    if (!load_segment(hdr.ro, hdr.ro_compressed_size, (hdr.flags & 2u) != 0, ".rodata")) return false;
    if (!load_segment(hdr.data, hdr.data_compressed_size, (hdr.flags & 4u) != 0, ".data")) return false;

    const u64 hint_dynsym_count = hdr.dynsym_size / sizeof(Elf64Sym);
    const auto img_span = std::span<const u8>(out.image);

    // Check for MOD0 header at *(u32*)(.text + 4)
    if (out.text_size >= 8) {
        u32 mod0_off = 0;
        if (ReadLe<u32>(img_span, out.text_offset + 4, mod0_off) &&
            mod0_off >= 4 && mod0_off + sizeof(Mod0Header) <= out.image.size()) {
            Mod0Header mod0{};
            if (ReadLe<Mod0Header>(img_span, mod0_off, mod0) && mod0.magic == kMod0Magic) {
                out.has_mod0 = true;
                out.mod0_offset = mod0_off;
                const i64 dyn_signed = static_cast<i64>(mod0_off) + mod0.dynamic_offset;
                if (dyn_signed >= 0 && static_cast<u64>(dyn_signed) < out.image.size()) {
                    out.dynamic_offset = static_cast<u64>(dyn_signed);
                    ParseDynamicSection(img_span, out.dynamic_offset, hint_dynsym_count, out);
                }

                const i64 eh_start_s = static_cast<i64>(mod0_off) + mod0.eh_frame_hdr_start_offset;
                const i64 eh_end_s = static_cast<i64>(mod0_off) + mod0.eh_frame_hdr_end_offset;
                if (eh_start_s > 0 && eh_end_s > eh_start_s &&
                    static_cast<u64>(eh_end_s) <= out.image.size()) {
                    ParseEhFrameHdr(img_span, static_cast<u64>(eh_start_s),
                                    static_cast<u64>(eh_end_s), out.eh_fdes);
                }
            }
        }
    }

    // Fallback to NSO header's dynsym/dynstr (offsets relative to .rodata) if MOD0 didn't yield symbols
    if (out.symbols.empty() && hdr.dynsym_size >= sizeof(Elf64Sym) && hdr.dynstr_size > 0) {
        const u64 dynsym_off = out.ro_offset + hdr.dynsym_offset;
        const u64 dynstr_off = out.ro_offset + hdr.dynstr_offset;
        ParseDynSymTable(img_span, dynsym_off, hint_dynsym_count, sizeof(Elf64Sym),
                         dynstr_off, hdr.dynstr_size, out);
    }

    RecordWellKnownSymbols(out);
    if (!out.nvn_bootstrap_loader_offset.has_value() && !out.imports_nvn_bootstrap_loader) {
        DetectStaticNvnBootstrap(out);
    }
    return true;
}

bool ParseElf64(std::span<const u8> elf_bytes, LoadedModule& out, std::string* err) {
    out = LoadedModule{};
    if (elf_bytes.size() < sizeof(Elf64Ehdr)) {
        if (err) *err = "ELF64 buffer too small";
        return false;
    }

    Elf64Ehdr ehdr{};
    std::memcpy(&ehdr, elf_bytes.data(), sizeof(Elf64Ehdr));
    if (ehdr.e_ident[0] != 0x7F || ehdr.e_ident[1] != 'E' ||
        ehdr.e_ident[2] != 'L' || ehdr.e_ident[3] != 'F') {
        if (err) *err = "Invalid ELF magic";
        return false;
    }
    if (ehdr.e_ident[4] != 2 || ehdr.e_ident[5] != 1) {  // ELFCLASS64, ELFDATA2LSB
        if (err) *err = "Expected 64-bit little-endian ELF";
        return false;
    }
    if (ehdr.e_machine != 183) {  // EM_AARCH64
        if (err) *err = "Expected EM_AARCH64 (183) ELF";
        return false;
    }

    // Parse section headers first (for names, symbols, .eh_frame, .text/.rodata/.data bounds)
    std::vector<Elf64Shdr> shdrs;
    if (ehdr.e_shoff != 0 && ehdr.e_shnum > 0 && ehdr.e_shentsize >= sizeof(Elf64Shdr)) {
        shdrs.resize(ehdr.e_shnum);
        for (u16 i = 0; i < ehdr.e_shnum; ++i) {
            if (!ReadLe<Elf64Shdr>(elf_bytes, ehdr.e_shoff + static_cast<u64>(i) * ehdr.e_shentsize, shdrs[i])) {
                if (err) *err = "Truncated ELF64 section header table";
                return false;
            }
        }
    }

    auto get_shname = [&](u32 name_off) -> std::string {
        if (ehdr.e_shstrndx >= shdrs.size()) return {};
        const auto& str_sh = shdrs[ehdr.e_shstrndx];
        return ReadCString(elf_bytes, str_sh.sh_offset + name_off, str_sh.sh_offset + str_sh.sh_size);
    };

    // Determine load base and image size from PT_LOAD program headers if present, else alloc sections
    u64 min_vaddr = std::numeric_limits<u64>::max();
    u64 max_vaddr = 0;

    std::vector<Elf64Phdr> phdrs;
    if (ehdr.e_phoff != 0 && ehdr.e_phnum > 0 && ehdr.e_phentsize >= sizeof(Elf64Phdr)) {
        phdrs.resize(ehdr.e_phnum);
        for (u16 i = 0; i < ehdr.e_phnum; ++i) {
            if (!ReadLe<Elf64Phdr>(elf_bytes, ehdr.e_phoff + static_cast<u64>(i) * ehdr.e_phentsize, phdrs[i])) {
                if (err) *err = "Truncated ELF64 program header table";
                return false;
            }
            if (phdrs[i].p_type == 1 && phdrs[i].p_memsz > 0) {  // PT_LOAD
                min_vaddr = std::min(min_vaddr, phdrs[i].p_vaddr);
                max_vaddr = std::max(max_vaddr, phdrs[i].p_vaddr + phdrs[i].p_memsz);
            }
        }
    }

    const bool has_pt_load = (min_vaddr < max_vaddr);
    if (!has_pt_load) {
        // Fallback for relocatable/section-only ELF: lay out SHF_ALLOC sections sequentially
        min_vaddr = 0;
        u64 cursor = 0;
        for (auto& sh : shdrs) {
            if ((sh.sh_flags & 0x2u) != 0 && sh.sh_size > 0) {  // SHF_ALLOC
                const u64 align = std::max<u64>(sh.sh_addralign, 1);
                cursor = AlignUp(cursor, align);
                sh.sh_addr = cursor;
                cursor += sh.sh_size;
            }
        }
        max_vaddr = cursor;
    }

    if (max_vaddr <= min_vaddr) {
        if (err) *err = "ELF64 contains no loadable segments or sections";
        return false;
    }

    const u64 base_vaddr = min_vaddr;
    const u64 image_size = AlignUp(max_vaddr - base_vaddr, 0x1000);
    out.virtual_size = image_size;
    out.image.assign(static_cast<size_t>(image_size), 0);

    if (has_pt_load) {
        for (const auto& ph : phdrs) {
            if (ph.p_type != 1 || ph.p_filesz == 0) continue;
            if (ph.p_offset + ph.p_filesz > elf_bytes.size()) {
                if (err) *err = "ELF64 PT_LOAD out of file bounds";
                return false;
            }
            const u64 dst_off = ph.p_vaddr - base_vaddr;
            std::memcpy(out.image.data() + dst_off, elf_bytes.data() + ph.p_offset, static_cast<size_t>(ph.p_filesz));
        }
    } else {
        for (const auto& sh : shdrs) {
            if ((sh.sh_flags & 0x2u) == 0 || sh.sh_type == 8 || sh.sh_size == 0) continue;  // skip SHT_NOBITS
            if (sh.sh_offset + sh.sh_size > elf_bytes.size()) {
                if (err) *err = "ELF64 section out of file bounds";
                return false;
            }
            const u64 dst_off = sh.sh_addr - base_vaddr;
            std::memcpy(out.image.data() + dst_off, elf_bytes.data() + sh.sh_offset, static_cast<size_t>(sh.sh_size));
        }
    }

    // Track section bounds (.text, .rodata, .data, .bss)
    u64 text_min = std::numeric_limits<u64>::max(), text_max = 0;
    u64 ro_min = std::numeric_limits<u64>::max(), ro_max = 0;
    u64 data_min = std::numeric_limits<u64>::max(), data_max = 0;
    u64 bss_min = std::numeric_limits<u64>::max(), bss_max = 0;

    u64 symtab_idx = std::numeric_limits<u64>::max();
    u64 dynsym_idx = std::numeric_limits<u64>::max();

    for (size_t i = 0; i < shdrs.size(); ++i) {
        const auto& sh = shdrs[i];
        const std::string name = get_shname(sh.sh_name);
        if ((sh.sh_flags & 0x2u) != 0 && sh.sh_size > 0 && sh.sh_addr >= base_vaddr) {
            const u64 off = sh.sh_addr - base_vaddr;
            const u64 end = off + sh.sh_size;
            if ((sh.sh_flags & 0x4u) != 0) {  // SHF_EXECINSTR
                text_min = std::min(text_min, off);
                text_max = std::max(text_max, end);
            } else if (sh.sh_type == 8) {  // SHT_NOBITS (.bss)
                bss_min = std::min(bss_min, off);
                bss_max = std::max(bss_max, end);
            } else if ((sh.sh_flags & 0x1u) != 0) {  // SHF_WRITE (.data)
                data_min = std::min(data_min, off);
                data_max = std::max(data_max, end);
            } else {
                ro_min = std::min(ro_min, off);
                ro_max = std::max(ro_max, end);
            }
        }
        if (sh.sh_type == 2) symtab_idx = i;   // SHT_SYMTAB
        if (sh.sh_type == 11) dynsym_idx = i;  // SHT_DYNSYM

        if (name == ".eh_frame_hdr" && sh.sh_size > 0 && sh.sh_addr >= base_vaddr) {
            ParseEhFrameHdr(out.image, sh.sh_addr - base_vaddr,
                            sh.sh_addr - base_vaddr + sh.sh_size, out.eh_fdes);
        } else if (name == ".eh_frame" && sh.sh_size > 0 && sh.sh_addr >= base_vaddr && out.eh_fdes.empty()) {
            ParseEhFrameSection(out.image, sh.sh_addr - base_vaddr,
                                sh.sh_addr - base_vaddr + sh.sh_size, out.eh_fdes);
        } else if (sh.sh_type == 4 && sh.sh_size > 0) {  // SHT_RELA
            const bool is_plt = (name == ".rela.plt");
            const u64 ent = sh.sh_entsize ? sh.sh_entsize : sizeof(Elf64Rela);
            const u64 cnt = sh.sh_size / ent;
            for (u64 r = 0; r < cnt; ++r) {
                Elf64Rela raw{};
                if (!ReadLe<Elf64Rela>(elf_bytes, sh.sh_offset + r * ent, raw)) break;
                Relocation rel;
                rel.offset = raw.r_offset >= base_vaddr ? raw.r_offset - base_vaddr : raw.r_offset;
                rel.type = static_cast<u32>(raw.r_info & 0xFFFFFFFFULL);
                rel.sym_index = static_cast<u32>(raw.r_info >> 32);
                rel.addend = raw.r_addend;
                rel.is_plt = is_plt;
                out.relocations.push_back(rel);
            }
        }
    }

    if (text_min < text_max) {
        out.text_offset = text_min;
        out.text_size = text_max - text_min;
    } else if (has_pt_load) {
        for (const auto& ph : phdrs) {
            if (ph.p_type == 1 && (ph.p_flags & 1u) != 0) {  // PF_X
                out.text_offset = ph.p_vaddr - base_vaddr;
                out.text_size = ph.p_filesz;
                break;
            }
        }
    }
    if (ro_min < ro_max) {
        out.ro_offset = ro_min;
        out.ro_size = ro_max - ro_min;
    }
    if (data_min < data_max) {
        out.data_offset = data_min;
        out.data_size = data_max - data_min;
    }
    if (bss_min < bss_max) {
        out.bss_offset = bss_min;
        out.bss_size = bss_max - bss_min;
    }

    // Parse symbols from .symtab (preferred, has all functions) and/or .dynsym
    auto parse_elf_symtab = [&](u64 idx) {
        if (idx >= shdrs.size()) return;
        const auto& sym_sh = shdrs[idx];
        if (sym_sh.sh_link >= shdrs.size()) return;
        const auto& str_sh = shdrs[sym_sh.sh_link];
        const u64 ent = sym_sh.sh_entsize ? sym_sh.sh_entsize : sizeof(Elf64Sym);
        const u64 cnt = sym_sh.sh_size / ent;
        for (u64 i = 0; i < cnt; ++i) {
            Elf64Sym raw{};
            if (!ReadLe<Elf64Sym>(elf_bytes, sym_sh.sh_offset + i * ent, raw)) break;
            Symbol s;
            s.index = static_cast<u32>(out.symbols.size());
            s.name = ReadCString(elf_bytes, str_sh.sh_offset + raw.st_name, str_sh.sh_offset + str_sh.sh_size);
            if (raw.st_shndx != 0) {
                if (has_pt_load) {
                    s.offset = raw.st_value >= base_vaddr ? raw.st_value - base_vaddr : raw.st_value;
                } else if (raw.st_shndx < shdrs.size()) {
                    s.offset = shdrs[raw.st_shndx].sh_addr + raw.st_value;
                } else {
                    s.offset = raw.st_value;
                }
            }
            s.size = raw.st_size;
            s.type = raw.st_info & 0x0Fu;
            s.bind = raw.st_info >> 4;
            s.shndx = raw.st_shndx;
            // Skip mapping symbols ($x, $d)
            if (!s.name.empty() && s.name[0] == '$') continue;
            out.symbols.push_back(std::move(s));
        }
    };

    if (symtab_idx < shdrs.size()) {
        parse_elf_symtab(symtab_idx);
    }
    if (out.symbols.empty() && dynsym_idx < shdrs.size()) {
        parse_elf_symtab(dynsym_idx);
    }

    // Check PT_DYNAMIC if present
    for (const auto& ph : phdrs) {
        if (ph.p_type == 2 && ph.p_vaddr >= base_vaddr) {  // PT_DYNAMIC
            out.dynamic_offset = ph.p_vaddr - base_vaddr;
            if (out.symbols.empty()) {
                ParseDynamicSection(out.image, out.dynamic_offset, 0, out);
            }
            break;
        }
    }

    RecordWellKnownSymbols(out);
    if (!out.nvn_bootstrap_loader_offset.has_value() && !out.imports_nvn_bootstrap_loader) {
        DetectStaticNvnBootstrap(out);
    }
    return true;
}

LoadedModule LoadRawCode(std::span<const u8> code, std::string name) {
    LoadedModule mod;
    mod.module_name = std::move(name);
    mod.text_offset = 0;
    mod.text_size = code.size();
    const u64 image_size = AlignUp(std::max<u64>(code.size(), 0x1000), 0x1000);
    mod.virtual_size = image_size;
    mod.image.assign(static_cast<size_t>(image_size), 0);
    if (!code.empty()) {
        std::memcpy(mod.image.data(), code.data(), code.size());
    }
    return mod;
}

std::vector<u8> BuildNso(const LoadedModule& mod, bool compress) {
    // Build contiguous text / ro / data segments; append synthetic .dynstr/.dynsym to .ro if no MOD0
    const u64 text_off = mod.text_offset;
    const u64 text_sz = mod.text_size;
    std::vector<u8> text_buf;
    if (text_sz > 0 && text_off + text_sz <= mod.image.size()) {
        text_buf.assign(mod.image.begin() + static_cast<ptrdiff_t>(text_off),
                        mod.image.begin() + static_cast<ptrdiff_t>(text_off + text_sz));
    }

    u64 ro_off = mod.ro_offset;
    u64 ro_sz = mod.ro_size;
    std::vector<u8> ro_buf;
    if (ro_sz > 0 && ro_off + ro_sz <= mod.image.size()) {
        ro_buf.assign(mod.image.begin() + static_cast<ptrdiff_t>(ro_off),
                      mod.image.begin() + static_cast<ptrdiff_t>(ro_off + ro_sz));
    } else if (!mod.symbols.empty()) {
        ro_off = AlignUp(text_off + text_sz, 0x1000);
    }

    u32 dynstr_off_in_ro = 0;
    u32 dynstr_size = 0;
    u32 dynsym_off_in_ro = 0;
    u32 dynsym_size = 0;

    if (!mod.has_mod0 && !mod.symbols.empty()) {
        // Append .dynstr and .dynsym into ro_buf (preserving original ro_buf bytes at their offsets)
        // Make sure ro_off + ro_buf.size() does not overlap data_offset
        if (mod.data_size == 0 || ro_off + ro_buf.size() <= mod.data_offset) {
            std::vector<u8> dynstr;
            dynstr.push_back(0);
            std::vector<Elf64Sym> dynsym;
            dynsym.push_back(Elf64Sym{});  // STN_UNDEF

            for (const auto& s : mod.symbols) {
                if (s.name.empty()) continue;
                Elf64Sym es{};
                es.st_name = static_cast<u32>(dynstr.size());
                dynstr.insert(dynstr.end(), s.name.begin(), s.name.end());
                dynstr.push_back(0);
                es.st_info = static_cast<u8>((s.bind << 4) | (s.type & 0x0Fu));
                es.st_other = 0;
                es.st_shndx = s.shndx;
                es.st_value = s.offset;
                es.st_size = s.size;
                dynsym.push_back(es);
            }

            // Only embed if there's space before .data (or if .data is empty)
            const u64 aligned_ro = AlignUp(ro_buf.size(), 8);
            const u64 needed = aligned_ro + dynsym.size() * sizeof(Elf64Sym) + dynstr.size();
            if (mod.data_size == 0 || ro_off + needed <= mod.data_offset) {
                ro_buf.resize(static_cast<size_t>(aligned_ro), 0);
                dynsym_off_in_ro = static_cast<u32>(ro_buf.size());
                dynsym_size = static_cast<u32>(dynsym.size() * sizeof(Elf64Sym));
                const u8* sym_ptr = reinterpret_cast<const u8*>(dynsym.data());
                ro_buf.insert(ro_buf.end(), sym_ptr, sym_ptr + dynsym_size);

                dynstr_off_in_ro = static_cast<u32>(ro_buf.size());
                dynstr_size = static_cast<u32>(dynstr.size());
                ro_buf.insert(ro_buf.end(), dynstr.begin(), dynstr.end());
                ro_sz = ro_buf.size();
            }
        }
    }

    const u64 data_off = mod.data_offset;
    const u64 data_sz = mod.data_size;
    std::vector<u8> data_buf;
    if (data_sz > 0 && data_off + data_sz <= mod.image.size()) {
        data_buf.assign(mod.image.begin() + static_cast<ptrdiff_t>(data_off),
                        mod.image.begin() + static_cast<ptrdiff_t>(data_off + data_sz));
    }

    const std::vector<u8> text_enc = (compress && !text_buf.empty()) ? Lz4Compress(text_buf) : text_buf;
    const std::vector<u8> ro_enc   = (compress && !ro_buf.empty())   ? Lz4Compress(ro_buf)   : ro_buf;
    const std::vector<u8> data_enc = (compress && !data_buf.empty()) ? Lz4Compress(data_buf) : data_buf;

    NsoHeader hdr{};
    hdr.magic = kNsoMagic;
    hdr.version = 0;
    hdr.flags = 0;
    if (compress && !text_buf.empty()) hdr.flags |= 1u;
    if (compress && !ro_buf.empty())   hdr.flags |= 2u;
    if (compress && !data_buf.empty()) hdr.flags |= 4u;
    hdr.build_id = mod.build_id;

    std::vector<u8> out(sizeof(NsoHeader), 0);

    // Module name right after header
    if (!mod.module_name.empty()) {
        hdr.module_name_offset = static_cast<u32>(out.size());
        out.insert(out.end(), mod.module_name.begin(), mod.module_name.end());
        out.push_back(0);
        hdr.module_name_size = static_cast<u32>(mod.module_name.size() + 1);
    }

    hdr.text.file_offset = static_cast<u32>(out.size());
    hdr.text.memory_offset = static_cast<u32>(text_off);
    hdr.text.decompressed_size = static_cast<u32>(text_buf.size());
    hdr.text_compressed_size = static_cast<u32>(text_enc.size());
    out.insert(out.end(), text_enc.begin(), text_enc.end());

    hdr.ro.file_offset = static_cast<u32>(out.size());
    hdr.ro.memory_offset = static_cast<u32>(ro_off);
    hdr.ro.decompressed_size = static_cast<u32>(ro_buf.size());
    hdr.ro_compressed_size = static_cast<u32>(ro_enc.size());
    hdr.dynstr_offset = dynstr_off_in_ro;
    hdr.dynstr_size = dynstr_size;
    hdr.dynsym_offset = dynsym_off_in_ro;
    hdr.dynsym_size = dynsym_size;
    out.insert(out.end(), ro_enc.begin(), ro_enc.end());

    hdr.data.file_offset = static_cast<u32>(out.size());
    hdr.data.memory_offset = static_cast<u32>(data_off);
    hdr.data.decompressed_size = static_cast<u32>(data_buf.size());
    hdr.data_compressed_size = static_cast<u32>(data_enc.size());
    hdr.bss_size = static_cast<u32>(mod.bss_size);
    out.insert(out.end(), data_enc.begin(), data_enc.end());

    std::memcpy(out.data(), &hdr, sizeof(NsoHeader));
    return out;
}

std::vector<LandingPad> ReadLandingPads(std::span<const u8> image, const EhFde& fde) {
    std::vector<LandingPad> pads;
    if (fde.lsda_offset == 0 || fde.lsda_offset + 4 > image.size()) return pads;
    u64 pos = fde.lsda_offset;

    u64 pad_base = fde.start_offset;
    const u8 pad_base_enc = image[pos++];
    if (pad_base_enc != kDwEhPeOmit && !ReadEncodedPointer(image, pos, pad_base_enc, 0, pad_base)) return pads;
    if (pos >= image.size()) return pads;
    const u8 type_enc = image[pos++];
    u64 skipped = 0;
    if (type_enc != kDwEhPeOmit && !ReadUleb128(image, pos, skipped)) return pads;
    if (pos >= image.size()) return pads;
    const u8 call_site_enc = image[pos++] & 0x0Fu;
    u64 table_size = 0;
    if (!ReadUleb128(image, pos, table_size)) return pads;

    const u64 fde_end = fde.start_offset + fde.size;
    const u64 table_end = std::min<u64>(image.size(), pos + table_size);
    while (pos < table_end) {
        u64 start = 0, length = 0, pad = 0, action = 0;
        if (!ReadEncodedPointer(image, pos, call_site_enc, 0, start) ||
            !ReadEncodedPointer(image, pos, call_site_enc, 0, length) ||
            !ReadEncodedPointer(image, pos, call_site_enc, 0, pad) || !ReadUleb128(image, pos, action)) {
            break;
        }
        const u64 offset = pad_base + pad;
        if (pad != 0 && offset > fde.start_offset && offset < fde_end) {
            pads.push_back(LandingPad{offset, fde_end - offset});
        }
    }
    return pads;
}

}  // namespace wasmnx::loader
