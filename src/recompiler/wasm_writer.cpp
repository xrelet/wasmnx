#include "recompiler/wasm_writer.hpp"

#include <cstring>

namespace wasmnx::wasm {

namespace {

void EmitSection(ByteBuf& out, u8 id, const ByteBuf& payload) {
    if (payload.Empty()) return;
    out.EmitByte(id);
    out.EmitU32Leb(static_cast<u32>(payload.Size()));
    out.EmitBytes(payload.Data());
}

}  // namespace

void ByteBuf::EmitU32Leb(u32 v) {
    do {
        u8 b = static_cast<u8>(v & 0x7Fu);
        v >>= 7;
        if (v != 0) b |= 0x80u;
        buf_.push_back(b);
    } while (v != 0);
}

void ByteBuf::EmitU64Leb(u64 v) {
    do {
        u8 b = static_cast<u8>(v & 0x7Fu);
        v >>= 7;
        if (v != 0) b |= 0x80u;
        buf_.push_back(b);
    } while (v != 0);
}

void ByteBuf::EmitS32Leb(i32 v) {
    bool more = true;
    while (more) {
        u8 b = static_cast<u8>(v & 0x7F);
        v >>= 7;
        const bool sign = (b & 0x40u) != 0;
        if ((v == 0 && !sign) || (v == -1 && sign)) {
            more = false;
        } else {
            b |= 0x80u;
        }
        buf_.push_back(b);
    }
}

void ByteBuf::EmitS64Leb(i64 v) {
    bool more = true;
    while (more) {
        u8 b = static_cast<u8>(v & 0x7F);
        v >>= 7;
        const bool sign = (b & 0x40u) != 0;
        if ((v == 0 && !sign) || (v == -1 && sign)) {
            more = false;
        } else {
            b |= 0x80u;
        }
        buf_.push_back(b);
    }
}

void ByteBuf::EmitF32(f32 v) {
    u8 raw[4];
    std::memcpy(raw, &v, 4);
    EmitBytes(raw, 4);
}

void ByteBuf::EmitF64(f64 v) {
    u8 raw[8];
    std::memcpy(raw, &v, 8);
    EmitBytes(raw, 8);
}

void ByteBuf::EmitStr(std::string_view s) {
    EmitU32Leb(static_cast<u32>(s.size()));
    EmitBytes(reinterpret_cast<const u8*>(s.data()), s.size());
}

u32 FuncBuilder::AddLocal(ValType type) {
    locals_.push_back(type);
    return next_local_++;
}

void FuncBuilder::BrTable(std::span<const u32> targets, u32 default_target) {
    code_.EmitByte(0x0E);
    code_.EmitU32Leb(static_cast<u32>(targets.size()));
    for (u32 t : targets) {
        code_.EmitU32Leb(t);
    }
    code_.EmitU32Leb(default_target);
}

void FuncBuilder::EmitMemArg(u32 align_log2, u64 offset, u32 mem_idx) {
    if (mem_idx == 0) {
        code_.EmitU32Leb(align_log2);
    } else {
        code_.EmitU32Leb(align_log2 | kMemArgHasMemIdx);
        code_.EmitU32Leb(mem_idx);
    }
    // Memory64 uses u64 LEB128 offsets
    code_.EmitU64Leb(offset);
}

std::vector<u8> FuncBuilder::Finish() const {
    // Run-length encode local declarations
    std::vector<std::pair<u32, ValType>> groups;
    for (ValType t : locals_) {
        if (!groups.empty() && groups.back().second == t) {
            groups.back().first++;
        } else {
            groups.emplace_back(1u, t);
        }
    }

    ByteBuf body;
    body.Reserve(code_.Size() + groups.size() * 4 + 8);
    body.EmitU32Leb(static_cast<u32>(groups.size()));
    for (const auto& [cnt, ty] : groups) {
        body.EmitU32Leb(cnt);
        body.EmitByte(static_cast<u8>(ty));
    }
    body.EmitBytes(code_.Data());
    body.EmitByte(0x0B);  // function end
    return body.Take();
}

u32 ModuleWriter::AddType(FuncType type) {
    for (u32 i = 0; i < types_.size(); ++i) {
        if (types_[i] == type) {
            return i;
        }
    }
    const u32 idx = static_cast<u32>(types_.size());
    types_.push_back(std::move(type));
    return idx;
}

u32 ModuleWriter::ImportFunc(std::string module, std::string name, u32 type_idx) {
    ImportEntry e;
    e.module = std::move(module);
    e.name = std::move(name);
    e.kind = ImportEntry::Kind::Func;
    e.type_idx = type_idx;
    imports_.push_back(std::move(e));
    return num_imported_funcs_++;
}

u32 ModuleWriter::ImportMemory64(std::string module, std::string name, u64 min_pages,
                                 bool has_max, u64 max_pages, bool shared) {
    ImportEntry e;
    e.module = std::move(module);
    e.name = std::move(name);
    e.kind = ImportEntry::Kind::Memory;
    e.mem_flags = kMemFlagMemory64;
    if (has_max || shared) {
        e.mem_flags |= kMemFlagHasMax;
    }
    if (shared) {
        e.mem_flags |= kMemFlagShared;
    }
    e.mem_min = min_pages;
    e.mem_max = max_pages;
    imports_.push_back(std::move(e));
    return num_imported_mems_++;
}

u32 ModuleWriter::ImportTable(std::string module, std::string name, ValType elem_type,
                              u32 min_elems, bool has_max, u32 max_elems) {
    ImportEntry e;
    e.module = std::move(module);
    e.name = std::move(name);
    e.kind = ImportEntry::Kind::Table;
    e.table_elem = elem_type;
    e.table_flags = has_max ? 0x01 : 0x00;
    e.table_min = min_elems;
    e.table_max = max_elems;
    imports_.push_back(std::move(e));
    return num_imported_tables_++;
}

u32 ModuleWriter::AddFunction(u32 type_idx, std::vector<u8> body) {
    const u32 idx = num_imported_funcs_ + static_cast<u32>(func_type_indices_.size());
    func_type_indices_.push_back(type_idx);
    func_bodies_.push_back(std::move(body));
    return idx;
}

void ModuleWriter::AddExport(std::string name, ExportKind kind, u32 index) {
    exports_.push_back(ExportEntry{std::move(name), kind, index});
}

void ModuleWriter::AddActiveElemSegment(u32 table_idx, u32 offset, std::vector<u32> func_indices) {
    elem_segments_.push_back(ActiveElemSegment{table_idx, offset, std::move(func_indices)});
}

void ModuleWriter::AddCustomSection(std::string name, std::vector<u8> payload) {
    custom_sections_.push_back(CustomSection{std::move(name), std::move(payload)});
}

std::vector<u8> ModuleWriter::Finish() const {
    ByteBuf out;
    // WASM magic + version 1
    static constexpr u8 kHeader[8] = {0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00};
    out.EmitBytes(kHeader, 8);

    // Section 1: Type
    if (!types_.empty()) {
        ByteBuf sec;
        sec.EmitU32Leb(static_cast<u32>(types_.size()));
        for (const auto& t : types_) {
            sec.EmitByte(0x60);
            sec.EmitU32Leb(static_cast<u32>(t.params.size()));
            for (ValType p : t.params) sec.EmitByte(static_cast<u8>(p));
            sec.EmitU32Leb(static_cast<u32>(t.results.size()));
            for (ValType r : t.results) sec.EmitByte(static_cast<u8>(r));
        }
        EmitSection(out, 1, sec);
    }

    // Section 2: Import
    if (!imports_.empty()) {
        ByteBuf sec;
        sec.EmitU32Leb(static_cast<u32>(imports_.size()));
        for (const auto& imp : imports_) {
            sec.EmitStr(imp.module);
            sec.EmitStr(imp.name);
            sec.EmitByte(static_cast<u8>(imp.kind));
            switch (imp.kind) {
            case ImportEntry::Kind::Func:
                sec.EmitU32Leb(imp.type_idx);
                break;
            case ImportEntry::Kind::Table:
                sec.EmitByte(static_cast<u8>(imp.table_elem));
                sec.EmitByte(imp.table_flags);
                sec.EmitU32Leb(imp.table_min);
                if (imp.table_flags & 0x01u) {
                    sec.EmitU32Leb(imp.table_max);
                }
                break;
            case ImportEntry::Kind::Memory:
                sec.EmitByte(imp.mem_flags);
                sec.EmitU64Leb(imp.mem_min);
                if (imp.mem_flags & kMemFlagHasMax) {
                    sec.EmitU64Leb(imp.mem_max);
                }
                break;
            }
        }
        EmitSection(out, 2, sec);
    }

    // Section 3: Function
    if (!func_type_indices_.empty()) {
        ByteBuf sec;
        sec.EmitU32Leb(static_cast<u32>(func_type_indices_.size()));
        for (u32 ti : func_type_indices_) {
            sec.EmitU32Leb(ti);
        }
        EmitSection(out, 3, sec);
    }

    // Section 7: Export
    if (!exports_.empty()) {
        ByteBuf sec;
        sec.EmitU32Leb(static_cast<u32>(exports_.size()));
        for (const auto& ex : exports_) {
            sec.EmitStr(ex.name);
            sec.EmitByte(static_cast<u8>(ex.kind));
            sec.EmitU32Leb(ex.index);
        }
        EmitSection(out, 7, sec);
    }

    // Section 9: Element
    if (!elem_segments_.empty()) {
        ByteBuf sec;
        sec.EmitU32Leb(static_cast<u32>(elem_segments_.size()));
        for (const auto& seg : elem_segments_) {
            if (seg.table_idx == 0) {
                sec.EmitByte(0x00);  // active, table 0, funcidx vec
            } else {
                sec.EmitByte(0x02);  // active, explicit tableidx, elemkind 0x00, funcidx vec
                sec.EmitU32Leb(seg.table_idx);
            }
            // Constant offset expression: i32.const offset; end
            sec.EmitByte(0x41);
            sec.EmitS32Leb(static_cast<i32>(seg.offset));
            sec.EmitByte(0x0B);
            if (seg.table_idx != 0) {
                sec.EmitByte(0x00);  // elemkind = funcref
            }
            sec.EmitU32Leb(static_cast<u32>(seg.func_indices.size()));
            for (u32 fi : seg.func_indices) {
                sec.EmitU32Leb(fi);
            }
        }
        EmitSection(out, 9, sec);
    }

    // Section 10: Code
    if (!func_bodies_.empty()) {
        ByteBuf sec;
        sec.EmitU32Leb(static_cast<u32>(func_bodies_.size()));
        for (const auto& body : func_bodies_) {
            sec.EmitU32Leb(static_cast<u32>(body.size()));
            sec.EmitBytes(body);
        }
        EmitSection(out, 10, sec);
    }

    // Section 0: Custom sections
    for (const auto& cs : custom_sections_) {
        ByteBuf sec;
        sec.EmitStr(cs.name);
        sec.EmitBytes(cs.payload);
        EmitSection(out, 0, sec);
    }

    return out.Take();
}

}  // namespace wasmnx::wasm
