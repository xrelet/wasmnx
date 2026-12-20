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

    u8 len_leb[8];
    size_t len_n = 0;
    u32 v = static_cast<u32>(body.size());
    do {
        u8 b = static_cast<u8>(v & 0x7Fu);
        v >>= 7;
        if (v != 0) b |= 0x80u;
        len_leb[len_n++] = b;
    } while (v != 0);

    const size_t entry_bytes = len_n + body.size();
    if (code_chunks_.empty() ||
        code_chunks_.back().size() + entry_bytes > code_chunks_.back().capacity()) {
        std::vector<u8> chunk;
        chunk.reserve(std::max(kCodeChunkCapacity, entry_bytes));
        code_chunks_.push_back(std::move(chunk));
    }
    auto& dst = code_chunks_.back();
    dst.insert(dst.end(), len_leb, len_leb + len_n);
    if (!body.empty()) {
        dst.insert(dst.end(), body.begin(), body.end());
    }
    total_code_bytes_ += entry_bytes;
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
    return const_cast<ModuleWriter*>(this)->FinishImpl(false);
}

std::vector<u8> ModuleWriter::TakeBinary() {
    return FinishImpl(true);
}

std::vector<u8> ModuleWriter::FinishImpl(bool consume) {
    auto uleb32_size = [](u32 v) -> size_t {
        size_t n = 1;
        while (v >= 0x80u) {
            v >>= 7;
            ++n;
        }
        return n;
    };

    // Build all small metadata sections first so we can pre-reserve the exact final buffer size
    // without allocating a second copy of the Code section or triggering vector 2x doubling.
    ByteBuf sec_type;
    if (!types_.empty()) {
        sec_type.EmitU32Leb(static_cast<u32>(types_.size()));
        for (const auto& t : types_) {
            sec_type.EmitByte(0x60);
            sec_type.EmitU32Leb(static_cast<u32>(t.params.size()));
            for (ValType p : t.params) sec_type.EmitByte(static_cast<u8>(p));
            sec_type.EmitU32Leb(static_cast<u32>(t.results.size()));
            for (ValType r : t.results) sec_type.EmitByte(static_cast<u8>(r));
        }
    }

    ByteBuf sec_import;
    if (!imports_.empty()) {
        sec_import.EmitU32Leb(static_cast<u32>(imports_.size()));
        for (const auto& imp : imports_) {
            sec_import.EmitStr(imp.module);
            sec_import.EmitStr(imp.name);
            sec_import.EmitByte(static_cast<u8>(imp.kind));
            switch (imp.kind) {
            case ImportEntry::Kind::Func:
                sec_import.EmitU32Leb(imp.type_idx);
                break;
            case ImportEntry::Kind::Table:
                sec_import.EmitByte(static_cast<u8>(imp.table_elem));
                sec_import.EmitByte(imp.table_flags);
                sec_import.EmitU32Leb(imp.table_min);
                if (imp.table_flags & 0x01u) {
                    sec_import.EmitU32Leb(imp.table_max);
                }
                break;
            case ImportEntry::Kind::Memory:
                sec_import.EmitByte(imp.mem_flags);
                sec_import.EmitU64Leb(imp.mem_min);
                if (imp.mem_flags & kMemFlagHasMax) {
                    sec_import.EmitU64Leb(imp.mem_max);
                }
                break;
            }
        }
    }

    const u32 func_count = static_cast<u32>(func_type_indices_.size());
    ByteBuf sec_func;
    if (func_count > 0) {
        sec_func.Reserve(func_count + 8);
        sec_func.EmitU32Leb(func_count);
        for (u32 ti : func_type_indices_) {
            sec_func.EmitU32Leb(ti);
        }
        if (consume) {
            func_type_indices_.clear();
            func_type_indices_.shrink_to_fit();
        }
    }

    ByteBuf sec_export;
    if (!exports_.empty()) {
        size_t est = 8;
        for (const auto& ex : exports_) est += ex.name.size() + 8;
        sec_export.Reserve(est);
        sec_export.EmitU32Leb(static_cast<u32>(exports_.size()));
        for (const auto& ex : exports_) {
            sec_export.EmitStr(ex.name);
            sec_export.EmitByte(static_cast<u8>(ex.kind));
            sec_export.EmitU32Leb(ex.index);
        }
        if (consume) {
            exports_.clear();
            exports_.shrink_to_fit();
        }
    }

    ByteBuf sec_elem;
    if (!elem_segments_.empty()) {
        sec_elem.EmitU32Leb(static_cast<u32>(elem_segments_.size()));
        for (const auto& seg : elem_segments_) {
            if (seg.table_idx == 0) {
                sec_elem.EmitByte(0x00);
            } else {
                sec_elem.EmitByte(0x02);
                sec_elem.EmitU32Leb(seg.table_idx);
            }
            sec_elem.EmitByte(0x41);
            sec_elem.EmitS32Leb(static_cast<i32>(seg.offset));
            sec_elem.EmitByte(0x0B);
            if (seg.table_idx != 0) {
                sec_elem.EmitByte(0x00);
            }
            sec_elem.EmitU32Leb(static_cast<u32>(seg.func_indices.size()));
            for (u32 fi : seg.func_indices) {
                sec_elem.EmitU32Leb(fi);
            }
        }
        if (consume) {
            elem_segments_.clear();
            elem_segments_.shrink_to_fit();
        }
    }

    auto section_total_bytes = [&](const ByteBuf& sec) -> size_t {
        if (sec.Empty()) return 0;
        return 1 + uleb32_size(static_cast<u32>(sec.Size())) + sec.Size();
    };

    const u64 code_payload_size =
        func_count > 0 ? (uleb32_size(func_count) + total_code_bytes_) : 0;
    const size_t code_section_total =
        func_count > 0
            ? (1 + uleb32_size(static_cast<u32>(code_payload_size)) + static_cast<size_t>(code_payload_size))
            : 0;

    size_t custom_total = 0;
    for (const auto& cs : custom_sections_) {
        const size_t payload = uleb32_size(static_cast<u32>(cs.name.size())) + cs.name.size() + cs.payload.size();
        custom_total += 1 + uleb32_size(static_cast<u32>(payload)) + payload;
    }

    const size_t exact_total = 8 + section_total_bytes(sec_type) + section_total_bytes(sec_import) +
                               section_total_bytes(sec_func) + section_total_bytes(sec_export) +
                               section_total_bytes(sec_elem) + code_section_total + custom_total;

    ByteBuf out;
    out.Reserve(exact_total);
    static constexpr u8 kHeader[8] = {0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00};
    out.EmitBytes(kHeader, 8);

    EmitSection(out, 1, sec_type);
    EmitSection(out, 2, sec_import);
    EmitSection(out, 3, sec_func);
    EmitSection(out, 7, sec_export);
    EmitSection(out, 9, sec_elem);

    // Section 10: Code (streamed straight from flat chunks into pre-reserved `out`!)
    if (func_count > 0) {
        out.EmitByte(10);
        out.EmitU32Leb(static_cast<u32>(code_payload_size));
        out.EmitU32Leb(func_count);
        for (auto& chunk : code_chunks_) {
            if (!chunk.empty()) {
                out.EmitBytes(chunk);
            }
            if (consume) {
                chunk.clear();
                chunk.shrink_to_fit();
            }
        }
        if (consume) {
            code_chunks_.clear();
            code_chunks_.shrink_to_fit();
            total_code_bytes_ = 0;
        }
    }

    // Section 0: Custom sections
    for (auto& cs : custom_sections_) {
        const size_t payload = uleb32_size(static_cast<u32>(cs.name.size())) + cs.name.size() + cs.payload.size();
        out.EmitByte(0);
        out.EmitU32Leb(static_cast<u32>(payload));
        out.EmitStr(cs.name);
        out.EmitBytes(cs.payload);
        if (consume) {
            cs.payload.clear();
            cs.payload.shrink_to_fit();
        }
    }
    if (consume) {
        custom_sections_.clear();
        custom_sections_.shrink_to_fit();
    }

    return out.Take();
}

}  // namespace wasmnx::wasm
