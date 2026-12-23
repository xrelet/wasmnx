#include "recompiler/cfg.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <unordered_set>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"
#include "dynarmic/ir/terminal.h"

namespace wasmnx::recompiler {

namespace {

bool ReadU32Image(const loader::LoadedModule& mod, u64 offset, u32& out) {
    if (offset + 4 > mod.image.size()) return false;
    std::memcpy(&out, mod.image.data() + offset, 4);
    return true;
}

i64 SignExtendBits(u64 val, unsigned bits) {
    const u64 shift = 64 - bits;
    return static_cast<i64>(val << shift) >> shift;
}

// Collect all direct LinkBlock / LinkBlockFast target PCs from a Terminal tree
void CollectTerminalTargets(const Dynarmic::IR::Terminal& term, std::vector<VAddr>& out) {
    std::visit(
        [&](const auto& t) {
            using T = std::decay_t<decltype(t)>;
            if constexpr (std::is_same_v<T, Dynarmic::IR::Term::LinkBlock> ||
                          std::is_same_v<T, Dynarmic::IR::Term::LinkBlockFast>) {
                out.push_back(Dynarmic::A64::LocationDescriptor{t.next}.PC());
            } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::If>>) {
                CollectTerminalTargets(t->then_, out);
                CollectTerminalTargets(t->else_, out);
            } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::CheckBit>>) {
                CollectTerminalTargets(t->then_, out);
                CollectTerminalTargets(t->else_, out);
            } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::CheckHalt>>) {
                CollectTerminalTargets(t->else_, out);
            }
        },
        term);
}

bool TerminalContainsFastDispatch(const Dynarmic::IR::Terminal& term) {
    return std::visit(
        [](const auto& t) -> bool {
            using T = std::decay_t<decltype(t)>;
            if constexpr (std::is_same_v<T, Dynarmic::IR::Term::FastDispatchHint>) {
                return true;
            } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::If>>) {
                return TerminalContainsFastDispatch(t->then_) || TerminalContainsFastDispatch(t->else_);
            } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::CheckBit>>) {
                return TerminalContainsFastDispatch(t->then_) || TerminalContainsFastDispatch(t->else_);
            } else if constexpr (std::is_same_v<T, Dynarmic::IR::Term::RecursiveWrapper<Dynarmic::IR::Term::CheckHalt>>) {
                return TerminalContainsFastDispatch(t->else_);
            }
            return false;
        },
        term);
}

// Recover switch jump-table case target PCs for a block ending in `BR Xn`
void AnalyzeJumpTable(const loader::LoadedModule& mod, VAddr base_vaddr,
                      VAddr func_start_va, VAddr func_limit_va,
                      VAddr block_start_va, VAddr block_end_va,
                      std::optional<u32> cmp_bound,
                      std::vector<VAddr>& out_targets, bool& out_all_valid) {
    struct TableLoadInfo {
        bool valid = false;
        VAddr table_va = 0;
        u32 elem_size = 0;
        bool is_signed = false;
        u32 shift = 0;
    };
    struct TargetExprInfo {
        bool valid = false;
        VAddr base_va = 0;
        VAddr table_va = 0;
        u32 elem_size = 0;
        bool is_signed = false;
        u32 shift = 0;
    };

    std::array<std::optional<u64>, 32> const_reg;
    std::array<TableLoadInfo, 32> tbl_load;
    std::array<TargetExprInfo, 32> target_expr;

    auto read_ro_const_addr = [&](VAddr addr) -> std::optional<u64> {
        if (addr < base_vaddr) return std::nullopt;
        const u64 off = addr - base_vaddr;
        if (off + 8 > mod.image.size()) return std::nullopt;
        const bool in_text = (off >= mod.text_offset && off + 8 <= mod.text_offset + mod.text_size);
        const bool in_ro = (off >= mod.ro_offset && off + 8 <= mod.ro_offset + mod.ro_size);
        if (!in_text && !in_ro) return std::nullopt;
        u64 val = 0;
        std::memcpy(&val, mod.image.data() + off, 8);
        const u64 virt_bound = mod.virtual_size ? mod.virtual_size : mod.image.size();
        if (val >= base_vaddr && val < base_vaddr + virt_bound) {
            return val;
        }
        return std::nullopt;
    };

    // Seed const_reg with loop-invariant ADR/ADRP+ADD/MOV/LDR bases hoisted into the function prologue/preheader
    auto scan_const_range = [&](VAddr range_start, VAddr range_end) {
        for (VAddr pc = range_start; pc < range_end; pc += 4) {
            if (pc < base_vaddr) break;
            u32 insn = 0;
            if (!ReadU32Image(mod, pc - base_vaddr, insn)) break;
            const u32 rd = insn & 0x1Fu;
            const u32 rn = (insn >> 5) & 0x1Fu;
            if (rd == 31) continue;
            if ((insn & 0x1F000000u) == 0x10000000u) {
                const bool is_adrp = (insn >> 31) != 0;
                const u64 immlo = (insn >> 29) & 0x3u;
                const u64 immhi = (insn >> 5) & 0x7FFFFu;
                const i64 imm = SignExtendBits((immhi << 2) | immlo, 21);
                const_reg[rd] = is_adrp ? ((pc & ~0xFFFULL) + static_cast<u64>(imm << 12))
                                        : (pc + static_cast<u64>(imm));
            } else if ((insn & 0xFF800000u) == 0x91000000u) {
                const u64 imm12 = (insn >> 10) & 0xFFFu;
                const u64 shift = ((insn >> 22) & 1u) ? 12 : 0;
                if (rn != 31 && const_reg[rn].has_value()) {
                    const_reg[rd] = *const_reg[rn] + (imm12 << shift);
                }
            } else if ((insn & 0xFF800000u) == 0xD1000000u) {
                const u64 imm12 = (insn >> 10) & 0xFFFu;
                const u64 shift = ((insn >> 22) & 1u) ? 12 : 0;
                if (rn != 31 && const_reg[rn].has_value()) {
                    const_reg[rd] = *const_reg[rn] - (imm12 << shift);
                }
            } else if ((insn & 0xFFE0FFE0u) == 0xAA0003E0u) {
                // MOV Xd, Xm (ORR Xd, XZR, Xm)
                const u32 rm = (insn >> 16) & 0x1Fu;
                if (rm != 31 && const_reg[rm].has_value()) {
                    const_reg[rd] = const_reg[rm];
                }
            } else if ((insn & 0xFF000000u) == 0x58000000u) {
                // LDR Xd, label (64-bit PC-relative literal load)
                const i64 imm = SignExtendBits((insn >> 5) & 0x7FFFFu, 19) * 4;
                if (auto v = read_ro_const_addr(pc + static_cast<u64>(imm))) {
                    const_reg[rd] = *v;
                }
            } else if ((insn & 0xFFC00000u) == 0xF9400000u) {
                // LDR Xd, [Xn, #pimm] (64-bit unsigned immediate load from read-only table)
                const u64 imm12 = (insn >> 10) & 0xFFFu;
                if (rn != 31 && const_reg[rn].has_value()) {
                    if (auto v = read_ro_const_addr(*const_reg[rn] + (imm12 << 3))) {
                        const_reg[rd] = *v;
                    }
                }
            }
        }
    };

    constexpr u64 kLookbackBytes = 32768;
    constexpr u64 kPrologueBytes = 1024;
    if (block_start_va > func_start_va) {
        const VAddr pre_start = (block_start_va - func_start_va <= kLookbackBytes)
                                    ? func_start_va
                                    : (block_start_va - kLookbackBytes);
        if (pre_start > func_start_va) {
            const VAddr prologue_end = std::min(pre_start, func_start_va + kPrologueBytes);
            scan_const_range(func_start_va, prologue_end);
        }
        scan_const_range(pre_start, block_start_va);
    }

    for (VAddr pc = block_start_va; pc < block_end_va; pc += 4) {
        if (pc < base_vaddr) break;
        u32 insn = 0;
        if (!ReadU32Image(mod, pc - base_vaddr, insn)) break;

        const u32 rd = insn & 0x1Fu;
        const u32 rn = (insn >> 5) & 0x1Fu;
        const u32 rm = (insn >> 16) & 0x1Fu;

        // ADR / ADRP: op (bit 31), immlo (30:29), 10000 (28:24), immhi (23:5), Rd (4:0)
        if ((insn & 0x1F000000u) == 0x10000000u) {
            if (rd != 31) {
                const bool is_adrp = (insn >> 31) != 0;
                const u64 immlo = (insn >> 29) & 0x3u;
                const u64 immhi = (insn >> 5) & 0x7FFFFu;
                const i64 imm = SignExtendBits((immhi << 2) | immlo, 21);
                if (is_adrp) {
                    const_reg[rd] = (pc & ~0xFFFULL) + static_cast<u64>(imm << 12);
                } else {
                    const_reg[rd] = pc + static_cast<u64>(imm);
                }
                tbl_load[rd].valid = false;
                target_expr[rd].valid = false;
            }
            continue;
        }

        // ADD (immediate) 64-bit: 100 10001 sh(22) imm12(21:10) Rn(9:5) Rd(4:0)
        if ((insn & 0xFF800000u) == 0x91000000u) {
            if (rd != 31) {
                const u64 imm12 = (insn >> 10) & 0xFFFu;
                const u64 shift = ((insn >> 22) & 1u) ? 12 : 0;
                const u64 delta = imm12 << shift;
                if (rn != 31 && const_reg[rn].has_value()) {
                    const_reg[rd] = *const_reg[rn] + delta;
                    tbl_load[rd].valid = false;
                    target_expr[rd].valid = false;
                } else if (rn != 31 && target_expr[rn].valid) {
                    TargetExprInfo expr = target_expr[rn];
                    expr.base_va += delta;
                    target_expr[rd] = expr;
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                } else {
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    target_expr[rd].valid = false;
                }
            }
            continue;
        }

        // SUB (immediate) 64-bit
        if ((insn & 0xFF800000u) == 0xD1000000u) {
            if (rd != 31) {
                const u64 imm12 = (insn >> 10) & 0xFFFu;
                const u64 shift = ((insn >> 22) & 1u) ? 12 : 0;
                const u64 delta = imm12 << shift;
                if (rn != 31 && const_reg[rn].has_value()) {
                    const_reg[rd] = *const_reg[rn] - delta;
                    tbl_load[rd].valid = false;
                    target_expr[rd].valid = false;
                } else if (rn != 31 && target_expr[rn].valid) {
                    TargetExprInfo expr = target_expr[rn];
                    expr.base_va -= delta;
                    target_expr[rd] = expr;
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                } else {
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    target_expr[rd].valid = false;
                }
            }
            continue;
        }

        // MOV Xd, Xm (ORR Xd, XZR, Xm): 10101010 000 Rm(20:16) 000000 11111 Rd(4:0)
        if ((insn & 0xFFE0FFE0u) == 0xAA0003E0u) {
            if (rd != 31) {
                if (rm != 31) {
                    const_reg[rd] = const_reg[rm];
                    tbl_load[rd] = tbl_load[rm];
                    target_expr[rd] = target_expr[rm];
                } else {
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    target_expr[rd].valid = false;
                }
            }
            continue;
        }

        // MOV Wd, Wm (ORR Wd, WZR, Wm): 00101010 000 Rm(20:16) 000000 11111 Rd(4:0)
        if ((insn & 0xFFE0FFE0u) == 0x2A0003E0u) {
            if (rd != 31) {
                const_reg[rd].reset();
                target_expr[rd].valid = false;
                if (rm != 31 && tbl_load[rm].valid && tbl_load[rm].elem_size <= 4u) {
                    tbl_load[rd] = tbl_load[rm];
                    if (tbl_load[rd].elem_size == 4u) {
                        tbl_load[rd].is_signed = false;
                    }
                } else {
                    tbl_load[rd].valid = false;
                }
            }
            continue;
        }

        // LDR Xd, label (64-bit PC-relative literal load): 01 011 0 00 imm19(23:5) Rt(4:0)
        if ((insn & 0xFF000000u) == 0x58000000u) {
            if (rd != 31) {
                const i64 imm = SignExtendBits((insn >> 5) & 0x7FFFFu, 19) * 4;
                const_reg[rd] = read_ro_const_addr(pc + static_cast<u64>(imm));
                tbl_load[rd].valid = false;
                target_expr[rd].valid = false;
            }
            continue;
        }

        // Load register (unsigned immediate):
        // size(31:30) 111 V=0(26) 01 opc(23:22) imm12(21:10) Rn(9:5) Rt(4:0)
        if ((insn & 0x3F000000u) == 0x39000000u) {
            const u32 size_code = (insn >> 30) & 3u;
            const u32 opc = (insn >> 22) & 3u;
            const bool is_load = (opc == 1u) || (opc >= 2u && size_code < 3u);
            if (is_load && rd != 31) {
                if (size_code == 3u && opc == 1u && rn != 31 && const_reg[rn].has_value()) {
                    const u64 imm12 = (insn >> 10) & 0xFFFu;
                    const_reg[rd] = read_ro_const_addr(*const_reg[rn] + (imm12 << 3));
                } else {
                    const_reg[rd].reset();
                }
                tbl_load[rd].valid = false;
                target_expr[rd].valid = false;
                continue;
            }
        }

        // Load register (register offset):
        // size(31:30) 111 V=0(26) 00 opc(23:22) 1 Rm(20:16) option(15:13) S(12) 10 Rn(9:5) Rt(4:0)
        if ((insn & 0x3F200C00u) == 0x38200800u) {
            const u32 size_code = (insn >> 30) & 3u;
            const u32 opc = (insn >> 22) & 3u;
            // opc == 1: unsigned load, opc == 2/3 (size < 3): signed load (LDRSB/LDRSH/LDRSW); excludes PRFM (size==3,opc==2)
            const bool is_load = (opc == 1u) || (opc >= 2u && size_code < 3u);
            if (is_load && rd != 31) {
                if (rn != 31 && const_reg[rn].has_value()) {
                    const u32 elem_size = 1u << size_code;
                    const bool is_signed = (opc >= 2u);
                    tbl_load[rd] = TableLoadInfo{true, *const_reg[rn], elem_size, is_signed, 0u};
                    if (elem_size == 8u) {
                        // Direct table of 64-bit absolute addresses
                        target_expr[rd] = TargetExprInfo{true, 0, *const_reg[rn], 8u, false, 0u};
                    } else {
                        target_expr[rd].valid = false;
                    }
                    const_reg[rd].reset();
                } else {
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    target_expr[rd].valid = false;
                }
                continue;
            }
        }

        // UBFM / SBFM (LSL, UBFIZ, SBFIZ, UXTB/H, SXTB/H/W) on a table load
        if ((insn & 0xFFC00000u) == 0xD3400000u ||  // UBFM 64-bit
            (insn & 0xFFC00000u) == 0x53000000u ||  // UBFM 32-bit
            (insn & 0xFFC00000u) == 0x93400000u) {  // SBFM 64-bit
            if (rd != 31 && rn != 31 && tbl_load[rn].valid) {
                const bool is_64 = (insn >> 31) != 0;
                const bool is_sbfm = ((insn >> 29) & 3u) == 0u;
                const u32 immr = (insn >> 16) & 0x3Fu;
                const u32 imms = (insn >> 10) & 0x3Fu;
                const u32 reg_bits = is_64 ? 64u : 32u;
                bool matched = false;
                u32 extra_shift = 0;
                bool force_signed = false;
                bool force_unsigned = false;
                if (!is_sbfm && imms + 1u == immr && immr >= reg_bits - 4u && immr < reg_bits) {
                    // LSL Xd/Wd, Xn/Wn, #k (1 <= k <= 4)
                    extra_shift = reg_bits - immr;
                    matched = true;
                } else if (immr == 0u && (imms == 7u || imms == 15u || (is_64 && imms == 31u))) {
                    // SXTB/SXTH/SXTW or UXTB/UXTH
                    force_signed = is_sbfm;
                    force_unsigned = !is_sbfm;
                    matched = true;
                } else if (immr >= reg_bits - 4u && immr < reg_bits &&
                           (imms == 7u || imms == 15u || (is_64 && imms == 31u))) {
                    // SBFIZ / UBFIZ with shift 1..4
                    extra_shift = reg_bits - immr;
                    force_signed = is_sbfm;
                    force_unsigned = !is_sbfm;
                    matched = true;
                }
                if (matched && tbl_load[rn].shift + extra_shift <= 8u) {
                    TableLoadInfo info = tbl_load[rn];
                    info.shift += extra_shift;
                    if (force_signed) info.is_signed = true;
                    if (force_unsigned) info.is_signed = false;
                    tbl_load[rd] = info;
                    const_reg[rd].reset();
                    target_expr[rd].valid = false;
                    continue;
                }
            }
        }

        // ADD (shifted register) 64-bit: 100 01011 shift(23:22) 0 Rm(20:16) imm6(15:10) Rn(9:5) Rd(4:0)
        if ((insn & 0xFF200000u) == 0x8B000000u) {
            const u32 shift_type = (insn >> 22) & 3u;
            const u32 imm6 = (insn >> 10) & 0x3Fu;
            if (rd != 31 && rn != 31 && rm != 31 && shift_type == 0) {  // LSL
                if (const_reg[rn].has_value() && tbl_load[rm].valid) {
                    target_expr[rd] = TargetExprInfo{
                        true, *const_reg[rn], tbl_load[rm].table_va,
                        tbl_load[rm].elem_size, tbl_load[rm].is_signed,
                        tbl_load[rm].shift + imm6};
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    continue;
                }
                if (const_reg[rm].has_value() && tbl_load[rn].valid && imm6 == 0) {
                    target_expr[rd] = TargetExprInfo{
                        true, *const_reg[rm], tbl_load[rn].table_va,
                        tbl_load[rn].elem_size, tbl_load[rn].is_signed,
                        tbl_load[rn].shift};
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    continue;
                }
            }
        }

        // ADD (extended register) 64-bit: 100 01011 00 1 Rm(20:16) option(15:13) imm3(12:10) Rn(9:5) Rd(4:0)
        if ((insn & 0xFFE00000u) == 0x8B200000u) {
            const u32 option = (insn >> 13) & 7u;
            const u32 imm3 = (insn >> 10) & 7u;
            if (rd != 31 && rn != 31 && rm != 31) {
                if (const_reg[rn].has_value() && tbl_load[rm].valid) {
                    const bool sign_ext = (option >= 4u);
                    target_expr[rd] = TargetExprInfo{
                        true, *const_reg[rn], tbl_load[rm].table_va,
                        tbl_load[rm].elem_size, tbl_load[rm].is_signed || sign_ext,
                        tbl_load[rm].shift + imm3};
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    continue;
                }
                if (const_reg[rm].has_value() && tbl_load[rn].valid &&
                    (option == 3u || option == 7u) && imm3 == 0u) {
                    target_expr[rd] = TargetExprInfo{
                        true, *const_reg[rm], tbl_load[rn].table_va,
                        tbl_load[rn].elem_size, tbl_load[rn].is_signed,
                        tbl_load[rn].shift};
                    const_reg[rd].reset();
                    tbl_load[rd].valid = false;
                    continue;
                }
            }
        }

        // BR Xn: 1101011 0 0 00 11111 0000 0 0 Rn(9:5) 00000
        if ((insn & 0xFFFFFC1Fu) == 0xD61F0000u) {
            const auto& expr = target_expr[rn];
            if (expr.valid && expr.table_va >= base_vaddr && expr.elem_size > 0) {
                const u64 table_off = expr.table_va - base_vaddr;
                const u32 max_entries = cmp_bound.value_or(2048u);
                out_all_valid = cmp_bound.has_value();
                for (u32 i = 0; i < max_entries; ++i) {
                    const u64 elem_off = table_off + static_cast<u64>(i) * expr.elem_size;
                    if (elem_off + expr.elem_size > mod.image.size()) {
                        out_all_valid = false;
                        break;
                    }

                    i64 raw = 0;
                    if (expr.elem_size == 1) {
                        u8 v = mod.image[elem_off];
                        raw = expr.is_signed ? static_cast<i64>(static_cast<i8>(v)) : static_cast<i64>(v);
                    } else if (expr.elem_size == 2) {
                        u16 v = 0;
                        std::memcpy(&v, mod.image.data() + elem_off, 2);
                        raw = expr.is_signed ? static_cast<i64>(static_cast<i16>(v)) : static_cast<i64>(v);
                    } else if (expr.elem_size == 4) {
                        u32 v = 0;
                        std::memcpy(&v, mod.image.data() + elem_off, 4);
                        raw = expr.is_signed ? static_cast<i64>(static_cast<i32>(v)) : static_cast<i64>(v);
                    } else if (expr.elem_size == 8) {
                        u64 v = 0;
                        std::memcpy(&v, mod.image.data() + elem_off, 8);
                        raw = static_cast<i64>(v);
                    }

                    const u64 disp = (expr.shift < 64u) ? (static_cast<u64>(raw) << expr.shift) : 0ULL;
                    const VAddr target = expr.base_va + disp;
                    if ((target & 3u) != 0 || target < func_start_va || target >= func_limit_va) {
                        out_all_valid = false;
                        // Compilers point cases that cannot happen at the end of the function
                        if (!cmp_bound.has_value() && target != func_limit_va) break;
                        continue;
                    }
                    out_targets.push_back(target);
                }
            }
            break;
        }
    }
}

// Inspect a block's raw instructions for a trailing CMP reg, #imm12 bound (for switch tables)
std::optional<u32> ExtractSwitchCmpBound(const loader::LoadedModule& mod, VAddr base_vaddr,
                                         VAddr start_va, VAddr end_va) {
    std::optional<u32> bound;
    for (VAddr pc = start_va; pc < end_va; pc += 4) {
        if (pc < base_vaddr) break;
        u32 insn = 0;
        if (!ReadU32Image(mod, pc - base_vaddr, insn)) break;
        // SUBS WZR/XZR, Rn, #imm12 (CMP immediate): sf(31) 11 10001 sh(22) imm12(21:10) Rn(9:5) 11111
        if ((insn & 0x7F80001Fu) == 0x7100001Fu) {
            const u32 sh = (insn >> 22) & 1u;
            const u32 imm12 = (insn >> 10) & 0xFFFu;
            const u32 val = imm12 << (sh ? 12 : 0);
            if (val >= 1 && val <= 1024) {
                bound = val + 1;
            }
        }
        // CCMP Wn/Xn, #imm5, #nzcv, cond: sf(31) 11 11010010 imm5(20:16) cond(15:12) 10 Rn(9:5) 0 nzcv(3:0)
        if ((insn & 0x7FE00C10u) == 0x7A400800u) {
            const u32 imm5 = (insn >> 16) & 0x1Fu;
            if (imm5 >= 1) {
                bound = imm5 + 1;
            }
        }
    }
    return bound;
}

// True if the jump table used by the block [start_va, end_va) is indexed by the register that the block
// before it, [pred_start_va, pred_end_va), compared with #(bound - 1) right before a B.HI or B.LS.
bool IsJumpTableIndexChecked(const loader::LoadedModule& mod, VAddr base_vaddr,
                             VAddr pred_start_va, VAddr pred_end_va,
                             VAddr start_va, VAddr end_va, u32 bound) {
    auto read = [&](VAddr pc) {
        u32 insn = 0;
        ReadU32Image(mod, pc - base_vaddr, insn);
        return insn;
    };
    if (pred_end_va < pred_start_va + 8) return false;
    const u32 branch = read(pred_end_va - 4);
    if ((branch & 0xFF00001Eu) != 0x54000008u) return false;  // B.HI / B.LS
    const VAddr taken_va = pred_end_va - 4 + static_cast<u64>(SignExtendBits((branch >> 5) & 0x7FFFFu, 19) * 4);
    const bool is_ls = (branch & 1u) != 0;
    if (start_va != (is_ls ? taken_va : pred_end_va) || taken_va == pred_end_va) return false;

    // Walk back to the CMP over instructions that leave flags alone and write one general register
    std::array<u32, 32> copy_of;
    for (u32 r = 0; r < 32; ++r) copy_of[r] = r;
    auto track = [&](u32 insn) {
        const u32 rd = insn & 0x1Fu;
        if (rd == 31) return;
        const u32 rm = (insn >> 16) & 0x1Fu;
        const bool is_mov = (insn & 0x7FE0FFE0u) == 0x2A0003E0u;  // MOV (register), W or X
        const u32 source = is_mov && rm != 31 ? copy_of[rm] : 32;
        copy_of[rd] = source;
    };
    auto writes_only_rd = [](u32 insn) {
        return (insn & 0x1F000000u) == 0x10000000u ||   // ADR, ADRP
               (insn & 0x3F800000u) == 0x11000000u ||   // ADD, SUB (immediate) without flags
               (insn & 0x3F000000u) == 0x0B000000u ||   // ADD (register) without flags
               (insn & 0x1F800000u) == 0x12800000u ||   // MOVN, MOVZ, MOVK
               (insn & 0x1F800000u) == 0x13000000u ||   // SBFM, BFM, UBFM
               (insn & 0x7F000000u) == 0x2A000000u ||   // ORR, ORN (register)
               (insn & 0x3F400000u) == 0x39400000u;     // LDR (unsigned immediate)
    };
    VAddr cmp_pc = pred_end_va - 8;
    while (cmp_pc >= pred_start_va && writes_only_rd(read(cmp_pc))) cmp_pc -= 4;
    if (cmp_pc < pred_start_va) return false;
    const u32 cmp = read(cmp_pc);
    if ((cmp & 0x7FC0001Fu) != 0x7100001Fu || ((cmp >> 10) & 0xFFFu) + 1 != bound) return false;
    const u32 index_reg = (cmp >> 5) & 0x1Fu;

    for (VAddr pc = cmp_pc + 4; pc < pred_end_va - 4; pc += 4) track(read(pc));
    for (VAddr pc = start_va; pc < end_va; pc += 4) {
        const u32 insn = read(pc);
        if ((insn & 0x3F200C00u) == 0x38200800u) {  // Load (register offset): the table access
            return copy_of[(insn >> 16) & 0x1Fu] == index_reg;
        }
        if (!writes_only_rd(insn)) return false;
        track(insn);
    }
    return false;
}

// A block runs from a branch target to the next branch, so a target in the middle of it starts another
// block with the same tail. End the first one there, so that every instruction is lifted once.
void SplitOverlappingBlocks(LiftedFunction& fn, const Dynarmic::A64::MemoryReadCodeFuncType& read_code,
                            const Dynarmic::A64::TranslationOptions& tr_opts) {
    std::vector<VAddr> starts;
    starts.reserve(fn.blocks.size());
    for (const auto& lb : fn.blocks) starts.push_back(lb.pc);
    std::sort(starts.begin(), starts.end());

    for (auto& lb : fn.blocks) {
        const auto next = std::upper_bound(starts.begin(), starts.end(), lb.pc);
        if (next == starts.end() || *next >= lb.end_pc) continue;
        const VAddr stop_pc = *next;
        // A branch to itself in place of the first instruction of the next block makes the translator
        // end this one with a link to it
        auto read_until_stop = [&](VAddr va) -> std::optional<u32> {
            constexpr u32 kBranchToSelf = 0x14000000u;
            return va == stop_pc ? std::optional<u32>{kBranchToSelf} : read_code(va);
        };
        LiftedBlock head;
        head.pc = lb.pc;
        head.end_pc = stop_pc;
        head.ir_block = std::make_unique<Dynarmic::IR::Block>(Dynarmic::A64::Translate(
            Dynarmic::A64::LocationDescriptor{lb.pc, Dynarmic::FP::FPCR{}}, read_until_stop, tr_opts));
        lb = std::move(head);
    }
}

// Forgets the targets of every BR whose jump table index is not known to be in bounds
void KeepProvenJumpTables(const loader::LoadedModule& mod, VAddr base_vaddr, LiftedFunction& fn,
                          const std::unordered_map<VAddr, u32>& br_bounds) {
    std::vector<LiftedBlock*> pending;
    for (auto& lb : fn.blocks) {
        if (!lb.br_targets.empty()) pending.push_back(&lb);
    }
    if (pending.empty()) return;

    std::unordered_map<VAddr, std::vector<const LiftedBlock*>> preds;
    for (const auto& lb : fn.blocks) {
        std::vector<VAddr> targets = lb.br_targets;
        if (lb.is_svc) {
            targets.push_back(lb.has_push_rsb ? lb.rsb_return_pc : lb.end_pc);
        } else if (lb.is_isb_or_fpcr) {
            targets.push_back(lb.end_pc);
        } else if (lb.has_push_rsb) {
            targets.push_back(lb.rsb_return_pc);
        } else {
            CollectTerminalTargets(lb.ir_block->GetTerminal(), targets);
        }
        for (VAddr target : targets) preds[target].push_back(&lb);
    }
    for (LiftedBlock* lb : pending) {
        const auto& from = preds[lb->pc];
        const bool proven = lb->pc != fn.vaddr && from.size() == 1 &&
                            IsJumpTableIndexChecked(mod, base_vaddr, from[0]->pc, from[0]->end_pc,
                                                    lb->pc, lb->end_pc, br_bounds.at(lb->pc));
        if (!proven) lb->br_targets.clear();
    }
}

bool IsCall(u32 insn) {
    return (insn & 0xFC000000u) == 0x94000000u ||  // BL
           (insn & 0xFFFFFC1Fu) == 0xD63F0000u;    // BLR
}

bool ReadsFlags(u32 insn) {
    return (insn & 0xFF000000u) == 0x54000000u ||  // B.cond
           (insn & 0x1FE00000u) == 0x1A800000u ||  // CSEL, CSINC, CSINV, CSNEG
           (insn & 0x1FE00000u) == 0x1A400000u ||  // CCMP, CCMN
           (insn & 0x1FE00000u) == 0x1A000000u ||  // ADC, SBC, ADCS, SBCS
           (insn & 0xFF200400u) == 0x1E200400u ||  // FCCMP, FCSEL
           (insn & 0xFFFFFFE0u) == 0xD53B4200u ||  // MRS Xt, NZCV
           (insn & 0xFFFFFF1Fu) == 0xD500401Fu;    // CFINV, XAFLAG, AXFLAG
}

bool WritesFlags(u32 insn) {
    return (insn & 0x3F800000u) == 0x31000000u ||  // ADDS, SUBS (immediate)
           (insn & 0x3F000000u) == 0x2B000000u ||  // ADDS, SUBS (register)
           (insn & 0x7F800000u) == 0x72000000u ||  // ANDS (immediate)
           (insn & 0x7F000000u) == 0x6A000000u ||  // ANDS, BICS (register)
           (insn & 0xFF20FC07u) == 0x1E202000u ||  // FCMP, FCMPE
           (insn & 0xFFFFFFE0u) == 0xD51B4200u;    // MSR NZCV, Xt
}

// The procedure call standard leaves NZCV undefined across calls, so code normally never reads the flags
// that a call returns with. Finds the exceptions among direct calls, for example behind one that never
// returns, and sets LiftedFunction::returns_flags to false for every function whose flags nobody can read.
// Calls through a register or to another module can only rely on the standard.
class ReturnedFlags {
public:
    ReturnedFlags(const loader::LoadedModule& mod, LiftedModule& module)
        : mod_(mod), module_(module), text_start_(module.base_vaddr + mod.text_offset),
          text_end_(text_start_ + mod.text_size) {}

    void Find() {
        for (auto& fn : module_.functions) {
            fn.returns_flags = false;
            // Code that takes arguments in the flags may also return them
            if (!fn.is_interposed && ReadsFlagsFirst(fn.vaddr, false)) {
                for (auto& other : module_.functions) other.returns_flags = true;
                return;
            }
        }
        // From the end, so that code with one call after the other finds the answer at the next call
        known_.assign((text_end_ - text_start_) / 4 + 1, Known::Nothing);
        for (VAddr pc = text_end_ & ~VAddr{3}; pc > text_start_;) {
            pc -= 4;
            if (!IsCall(Read(pc))) continue;
            const bool reads = ReadsFlagsFirst(pc + 4, true);
            known_[(pc + 4 - text_start_) / 4] = reads ? Known::Reads : Known::Ignores;
            if (reads) Mark(CallTarget(pc));
        }
        // The flags a marked function returns with may be those of the last function it calls
        while (!marked_.empty()) {
            LiftedFunction* fn = marked_.back();
            marked_.pop_back();
            if (!fn->is_interposed) MarkLastCallees(fn->vaddr);
        }
    }

private:
    // Straight code from one branch target to the next
    struct Run {
        VAddr begin = 0;
        VAddr end = 0;
        bool leaves = false;  // Ends with a return or a branch to another function
        bool live = false;    // The flags at its start can be the ones that the function returns with
    };

    enum class Known : u8 { Nothing, Ignores, Reads };

    u32 Read(VAddr pc) const {
        u32 insn = 0;
        if (pc >= text_start_ && pc + 4 <= text_end_) ReadU32Image(mod_, pc - module_.base_vaddr, insn);
        return insn;
    }

    LiftedFunction* FunctionAt(VAddr pc) const {
        const auto it = module_.vaddr_to_func.find(pc);
        return it == module_.vaddr_to_func.end() ? nullptr : &module_.functions[it->second];
    }

    LiftedFunction* CallTarget(VAddr pc) const {
        const u32 insn = Read(pc);
        return (insn & 0xFC000000u) == 0x94000000u ? FunctionAt(BranchTarget(pc, insn)) : nullptr;
    }

    void Mark(LiftedFunction* fn) {
        if (fn == nullptr || fn->returns_flags) return;
        fn->returns_flags = true;
        marked_.push_back(fn);
    }

    static VAddr BranchTarget(VAddr pc, u32 insn) {
        i64 offset = 0;
        if ((insn & 0x7C000000u) == 0x14000000u) {
            offset = SignExtendBits(insn & 0x3FFFFFFu, 26);         // B, BL
        } else if ((insn & 0x7E000000u) == 0x36000000u) {
            offset = SignExtendBits((insn >> 5) & 0x3FFFu, 14);     // TBZ, TBNZ
        } else {
            offset = SignExtendBits((insn >> 5) & 0x7FFFFu, 19);    // B.cond, CBZ, CBNZ
        }
        return pc + static_cast<u64>(offset * 4);
    }

    static bool IsConditionalBranch(u32 insn) {
        return (insn & 0xFF000000u) == 0x54000000u || (insn & 0x7C000000u) == 0x34000000u;
    }
    static bool IsBranch(u32 insn) { return (insn & 0xFC000000u) == 0x14000000u; }
    // RET, or BR. Switch cases are not followed: compilers never keep flags across a call and a switch.
    static bool IsReturn(u32 insn) {
        return (insn & 0xFFFFFC1Fu) == 0xD65F0000u || (insn & 0xFFFFFC1Fu) == 0xD61F0000u;
    }
    static bool IsEnd(u32 insn) { return insn == 0 || (insn & 0xFFE0001Fu) == 0xD4200000u; }  // UDF, BRK

    // Whether the code at `start` can read the flags before it writes them, or before it calls something
    bool ReadsFlagsFirst(VAddr start, bool through_calls) {
        pending_.assign(1, start);
        seen_.clear();
        seen_.insert(start);
        while (!pending_.empty()) {
            const VAddr first = pending_.back();
            pending_.pop_back();
            for (VAddr pc = first; pc == first || !seen_.contains(pc); pc += 4) {
                const u32 insn = Read(pc);
                if (pc != start && FunctionAt(pc) != nullptr) break;
                if (IsEnd(insn) || IsReturn(insn)) break;
                if (through_calls) {
                    const Known known = known_[(pc - text_start_) / 4];
                    if (known == Known::Reads) return true;
                    if (known == Known::Ignores) break;
                }
                if (ReadsFlags(insn)) return true;
                if (WritesFlags(insn) || (IsCall(insn) && !through_calls)) break;
                if (IsBranch(insn) || IsConditionalBranch(insn)) {
                    const VAddr target = BranchTarget(pc, insn);
                    if (seen_.insert(target).second) pending_.push_back(target);
                    if (IsBranch(insn)) break;
                }
            }
        }
        return false;
    }

    // Marks every function that a function calls, or branches to, without writing the flags afterwards
    void MarkLastCallees(VAddr entry) {
        std::vector<Run> runs;
        std::unordered_map<VAddr, u32> run_at;
        const auto add_run = [&](VAddr pc) {
            if (run_at.emplace(pc, static_cast<u32>(runs.size())).second) runs.push_back({pc, pc});
        };
        add_run(entry);
        for (size_t i = 0; i < runs.size(); ++i) {
            const VAddr first = runs[i].begin;
            VAddr pc = first;
            bool leaves = false;
            for (;; pc += 4) {
                if (pc != first && run_at.contains(pc)) break;
                if (pc != entry && FunctionAt(pc) != nullptr) {
                    Mark(FunctionAt(pc));
                    leaves = true;
                    break;
                }
                const u32 insn = Read(pc);
                if (IsEnd(insn)) break;
                if (IsConditionalBranch(insn)) add_run(BranchTarget(pc, insn));
                if (IsBranch(insn)) {
                    add_run(BranchTarget(pc, insn));
                    pc += 4;
                    break;
                }
                if (IsReturn(insn)) {
                    leaves = true;
                    pc += 4;
                    break;
                }
            }
            runs[i].end = pc;
            runs[i].leaves = leaves;
        }
        std::vector<u32> backwards(runs.size());
        for (u32 i = 0; i < runs.size(); ++i) backwards[i] = i;
        std::sort(backwards.begin(), backwards.end(), [&](u32 a, u32 b) { return runs[a].begin > runs[b].begin; });
        for (bool changed = true; changed;) {
            changed = false;
            for (u32 i : backwards) {
                Run& run = runs[i];
                const auto next = run_at.find(run.end);
                const bool falls_through = !run.leaves && next != run_at.end() && run.end != run.begin &&
                                           !IsBranch(Read(run.end - 4));
                bool live = run.leaves || (falls_through && runs[next->second].live);
                for (VAddr pc = run.end; pc > run.begin;) {
                    pc -= 4;
                    const u32 insn = Read(pc);
                    if (IsBranch(insn) || IsConditionalBranch(insn)) live |= runs[run_at.at(BranchTarget(pc, insn))].live;
                    if (IsCall(insn) && live) Mark(CallTarget(pc));
                    if (WritesFlags(insn)) live = false;
                }
                if (live != run.live) {
                    run.live = live;
                    changed = true;
                }
            }
        }
    }

    const loader::LoadedModule& mod_;
    LiftedModule& module_;
    VAddr text_start_;
    VAddr text_end_;
    std::vector<LiftedFunction*> marked_;
    std::vector<Known> known_;  // Per instruction: what the code from there on does with the flags
    std::vector<VAddr> pending_;
    std::unordered_set<VAddr> seen_;
};

// Finds direct calls to setjmp, either to the function itself or to the PLT stub of an import
class SetjmpCalls {
public:
    explicit SetjmpCalls(const loader::LoadedModule& mod) : mod_(mod) {
        for (const auto& sym : mod.symbols) {
            if (sym.IsDefined() && IsSetjmp(sym.name)) functions_.insert(sym.offset);
        }
        for (const auto& rel : mod.relocations) {
            if (rel.sym_index < mod.symbols.size() && IsSetjmp(mod.symbols[rel.sym_index].name)) {
                slots_.insert(rel.offset);
            }
        }
    }

    bool Any() const { return !functions_.empty() || !slots_.empty(); }

    bool IsCallAt(u64 offset) const {
        u32 insn = 0;
        if (!ReadU32Image(mod_, offset, insn) || (insn & 0xFC000000u) != 0x94000000u) return false;  // BL
        const u64 target = offset + static_cast<u64>(SignExtendBits(insn & 0x03FFFFFFu, 26) * 4);
        return functions_.contains(target) || slots_.contains(PltSlot(target));
    }

private:
    static bool IsSetjmp(std::string_view name) {
        return name == "setjmp" || name == "_setjmp" || name == "__setjmp" || name == "sigsetjmp" ||
               name == "__sigsetjmp";
    }

    // Address that the stub at `offset` loads its target from: ADRP X16, page; LDR X17, [X16, #imm]
    u64 PltSlot(u64 offset) const {
        u32 adrp = 0, ldr = 0;
        if (!ReadU32Image(mod_, offset, adrp) || !ReadU32Image(mod_, offset + 4, ldr)) return 0;
        if ((adrp & 0x9F00001Fu) != 0x90000010u || (ldr & 0xFFC003FFu) != 0xF9400211u) return 0;
        const u64 pages = ((adrp >> 5) & 0x7FFFFu) << 2 | ((adrp >> 29) & 3u);
        return (offset & ~0xFFFULL) + (static_cast<u64>(SignExtendBits(pages, 21)) << 12) +
               ((ldr >> 10) & 0xFFFu) * 8;
    }

    const loader::LoadedModule& mod_;
    std::unordered_set<u64> functions_;
    std::unordered_set<u64> slots_;
};

}  // namespace

LiftedModule DiscoverModuleFunctions(const loader::LoadedModule& mod,
                                     const InterposeTable& interpose,
                                     const CfgOptions& options) {
    LiftedModule out;
    out.base_vaddr = options.base_vaddr;

    const u64 text_start = mod.text_offset;
    const u64 text_end = std::min<u64>(mod.text_offset + mod.text_size, mod.image.size());
    if (text_end <= text_start) {
        return out;
    }

    auto is_valid_code_off = [&](u64 off) -> bool {
        return off >= text_start && off + 4 <= text_end && (off & 3u) == 0;
    };

    struct EntryInfo {
        u64 offset = 0;
        u64 known_size = 0;
        std::string symbol_name;
    };
    std::unordered_map<u64, EntryInfo> entries;

    auto add_entry = [&](u64 off, u64 size, std::string_view sym_name) {
        if (!is_valid_code_off(off)) return;
        auto& e = entries[off];
        e.offset = off;
        if (size > e.known_size) {
            e.known_size = size;
        }
        if (!sym_name.empty()) {
            // Prefer well-known interposed symbol names or first non-empty name
            if (e.symbol_name.empty() || interpose.Lookup(sym_name).has_value()) {
                e.symbol_name = std::string(sym_name);
            }
        }
    };

    // 1. Symbols from .dynsym / .symtab
    for (const auto& sym : mod.symbols) {
        if (!sym.IsDefined()) continue;
        if (sym.IsFunction() || sym.name == "nvnBootstrapLoader" || sym.name == "nvnPrivate0" ||
            (!sym.name.empty() && (sym.bind == 1 || sym.bind == 2) && is_valid_code_off(sym.offset))) {
            add_entry(sym.offset, sym.size, sym.name);
        }
    }

    // 2. .eh_frame_hdr / .eh_frame FDEs
    for (const auto& fde : mod.eh_fdes) {
        add_entry(fde.start_offset, fde.size, {});
    }

    // 2b. C++ landing pads: only the unwinder jumps there, with a plain indirect branch or RET
    std::unordered_map<u64, std::pair<u64, u64>> catch_ranges;
    for (const auto& fde : mod.eh_fdes) {
        const auto pads = loader::ReadLandingPads(mod.image, fde);
        if (pads.empty()) continue;
        const std::pair range{fde.start_offset, fde.start_offset + fde.size};
        catch_ranges[fde.start_offset] = range;
        for (const auto& pad : pads) {
            add_entry(pad.offset, pad.size, {});
            catch_ranges[pad.offset] = range;
        }
    }

    // 3. DT_INIT / DT_FINI / DT_INIT_ARRAY
    if (mod.init_offset != 0) add_entry(mod.init_offset, 0, {});
    if (mod.fini_offset != 0) add_entry(mod.fini_offset, 0, {});
    for (u64 fn_off : mod.init_array) {
        add_entry(fn_off, 0, {});
    }
    for (u64 fn_off : mod.relr_code_targets) {
        add_entry(fn_off, 0, {});
    }

    // 4. Relocations pointing into .text (including initial .got.plt PLT0 target)
    std::unordered_set<u64> plt0_candidates;
    for (const auto& rel : mod.relocations) {
        if (rel.type == kRAarch64Relative && rel.addend >= 0) {
            add_entry(static_cast<u64>(rel.addend), 0, {});
        } else if (rel.type == kRAarch64Abs64 || rel.type == kRAarch64GlobDat ||
                   rel.type == kRAarch64JumpSlot) {
            if (rel.type == kRAarch64JumpSlot && rel.offset + 8 <= mod.image.size()) {
                u64 init_val = 0;
                std::memcpy(&init_val, mod.image.data() + rel.offset, 8);
                if (is_valid_code_off(init_val)) {
                    add_entry(init_val, 0, {});
                    plt0_candidates.insert(init_val);
                }
            }
            if (rel.sym_index < mod.symbols.size()) {
                const auto& sym = mod.symbols[rel.sym_index];
                if (sym.IsDefined()) {
                    const i64 target = static_cast<i64>(sym.offset) + rel.addend;
                    if (target >= 0) {
                        add_entry(static_cast<u64>(target), sym.size, sym.name);
                    }
                }
            }
        }
    }

    // 4b. Standard AArch64 PLT stubs following each PLT0 (+0x20, stride 0x10):
    //     ADRP X16, ... ; LDR X17, [X16, #imm] ; ADD X16, X16, #imm ; BR X17 (0xd61f0220)
    for (u64 plt0 : plt0_candidates) {
        for (u64 stub = plt0 + 0x20; stub + 0x10 <= text_end; stub += 0x10) {
            u32 i0 = 0, i1 = 0, i2 = 0, i3 = 0;
            if (!ReadU32Image(mod, stub + 0, i0) || !ReadU32Image(mod, stub + 4, i1) ||
                !ReadU32Image(mod, stub + 8, i2) || !ReadU32Image(mod, stub + 12, i3)) {
                break;
            }
            const bool is_adrp_x16 = (i0 & 0x9F00001Fu) == 0x90000010u;
            const bool is_ldr_x17  = (i1 & 0xFFC003FFu) == 0xF9400211u;
            const bool is_add_x16  = (i2 & 0xFF8003FFu) == 0x91000210u;
            const bool is_br_x17   = (i3 == 0xD61F0220u);
            if (!is_adrp_x16 || !is_ldr_x17 || !is_add_x16 || !is_br_x17) {
                break;
            }
            add_entry(stub, 0x10, {});
        }
    }

    // 5. Linear scan of AArch64 BL targets (and rtld's `bl +8; .word rel32` PC-rel idiom) in .text
    for (u64 off = text_start; off + 4 <= text_end; off += 4) {
        u32 insn = 0;
        if (!ReadU32Image(mod, off, insn)) break;
        // BL imm26: 100101 imm26
        if ((insn & 0xFC000000u) == 0x94000000u) {
            const i64 disp = SignExtendBits(insn & 0x03FFFFFFu, 26) * 4;
            const i64 target = static_cast<i64>(off) + disp;
            if (target >= 0) {
                add_entry(static_cast<u64>(target), 0, {});
            }
            // Nintendo rtld PIC idiom: `bl .+8; .word rel32` followed by `ldr wN, [x30]; sxtw; add`
            if (insn == 0x94000002u && off + 8 <= text_end) {
                u32 rel_raw = 0;
                if (ReadU32Image(mod, off + 4, rel_raw)) {
                    const i64 pic_target = static_cast<i64>(off + 4) + static_cast<i32>(rel_raw);
                    if (pic_target >= 0 && is_valid_code_off(static_cast<u64>(pic_target))) {
                        add_entry(static_cast<u64>(pic_target), 0, {});
                    }
                }
            }
        }
    }

    // 5b. Leaf callback functions referenced by ADR or ADRP+ADD into .text (outside FDE interiors
    //     and immediately preceded by a function terminator or alignment pad). Recovers stripped
    //     leaf callbacks (e.g. snprintf/vsnprintf emitters) that have no .eh_frame FDE and no BL.
    {
        struct FdeInterval { u64 start; u64 end; };
        std::vector<FdeInterval> fde_intervals;
        fde_intervals.reserve(mod.eh_fdes.size());
        for (const auto& fde : mod.eh_fdes) {
            if (fde.size > 0) {
                fde_intervals.push_back({fde.start_offset, fde.start_offset + fde.size});
            }
        }
        std::sort(fde_intervals.begin(), fde_intervals.end(),
                  [](const FdeInterval& a, const FdeInterval& b) { return a.start < b.start; });

        auto inside_fde_interior = [&](u64 off) -> bool {
            auto it = std::upper_bound(fde_intervals.begin(), fde_intervals.end(), off,
                                       [](u64 v, const FdeInterval& iv) { return v < iv.start; });
            if (it == fde_intervals.begin()) return false;
            --it;
            return off > it->start && off < it->end;
        };

        auto is_terminator_or_pad = [](u32 insn) -> bool {
            if (insn == 0xD65F03C0u) return true;                 // RET
            if ((insn & 0xFFFFFC1Fu) == 0xD65F0000u) return true; // RET Xn
            if (insn == 0xD65F0BFFu || insn == 0xD65F0FFFu) return true;  // RETAA / RETAB
            if ((insn & 0xFC000000u) == 0x14000000u) return true; // B imm26
            // Note: deliberately exclude BR Xn (0xD61F0000) because LLVM switch jump tables emit
            // `ADR Xd, #16; LDRB/LDRH; ADD Xd, Xd, ..., LSL #2; BR Xd; <case 0>` right before case 0.
            if ((insn & 0xFFE0001Fu) == 0xD4200000u) return true; // BRK
            if (insn == 0xD503201Fu || (insn & 0xFFFF0000u) == 0x00000000u) return true;  // NOP / UDF
            return false;
        };

        auto try_add_adr_leaf = [&](u64 target_off) {
            if (!is_valid_code_off(target_off)) return;
            if (entries.contains(target_off)) return;
            if (inside_fde_interior(target_off)) return;
            if (target_off >= text_start + 4) {
                u32 prev = 0;
                if (!ReadU32Image(mod, target_off - 4, prev) || !is_terminator_or_pad(prev)) {
                    return;
                }
            }
            add_entry(target_off, 0, {});
        };

        for (u64 off = text_start; off + 4 <= text_end; off += 4) {
            u32 insn = 0;
            if (!ReadU32Image(mod, off, insn)) break;
            if ((insn & 0x9F000000u) == 0x10000000u) {
                // ADR Xd, label
                const u64 immlo = (insn >> 29) & 0x3u;
                const u64 immhi = (insn >> 5) & 0x7FFFFu;
                const i64 imm = SignExtendBits((immhi << 2) | immlo, 21);
                const i64 target = static_cast<i64>(off) + imm;
                if (target >= 0) {
                    // Skip short forward ADR into switch jump table targets preceded by BR Xn
                    bool is_switch_base = false;
                    if (imm > 0 && imm <= 32) {
                        for (u64 scan = off + 4; scan < static_cast<u64>(target) && scan + 4 <= text_end; scan += 4) {
                            u32 s = 0;
                            if (ReadU32Image(mod, scan, s) && (s & 0xFFFFFC1Fu) == 0xD61F0000u) {
                                is_switch_base = true;
                                break;
                            }
                        }
                    }
                    if (!is_switch_base) {
                        try_add_adr_leaf(static_cast<u64>(target));
                    }
                }
            } else if ((insn & 0x9F000000u) == 0x90000000u) {
                // ADRP Xd, page + nearby ADD Xm, Xd, #imm12
                const u32 rd = insn & 0x1Fu;
                if (rd == 31) continue;
                const u64 immlo = (insn >> 29) & 0x3u;
                const u64 immhi = (insn >> 5) & 0x7FFFFu;
                const i64 imm = SignExtendBits((immhi << 2) | immlo, 21) << 12;
                const u64 page = (off & ~0xFFFULL) + static_cast<u64>(imm);
                for (u64 k = 1; k <= 6 && off + k * 4 < text_end; ++k) {
                    u32 insn2 = 0;
                    if (!ReadU32Image(mod, off + k * 4, insn2)) break;
                    if ((insn2 & 0xFF800000u) == 0x91000000u) {
                        const u32 rn = (insn2 >> 5) & 0x1Fu;
                        if (rn == rd) {
                            const u64 imm12 = (insn2 >> 10) & 0xFFFu;
                            const u64 shift = ((insn2 >> 22) & 1u) ? 12 : 0;
                            try_add_adr_leaf(page + (imm12 << shift));
                            break;
                        }
                    }
                    if ((insn2 & 0x1Fu) == rd) break;
                }
            }
        }
    }

    // 5c. longjmp returns a second time from setjmp, by then with other code on the host stack. Like a
    //     landing pad, the return address needs an entry of its own.
    if (const SetjmpCalls setjmp_calls{mod}; setjmp_calls.Any()) {
        std::vector<u64> starts;
        starts.reserve(entries.size());
        for (const auto& [off, info] : entries) starts.push_back(off);
        std::sort(starts.begin(), starts.end());

        for (u64 off = text_start; off + 8 <= text_end; off += 4) {
            if (!setjmp_calls.IsCallAt(off)) continue;
            const u64 resume = off + 4;
            const auto next = std::upper_bound(starts.begin(), starts.end(), off);
            if (next == starts.begin()) continue;
            const u64 start = *std::prev(next);
            std::pair<u64, u64> range{start, next == starts.end() ? text_end : *next};
            if (const auto it = catch_ranges.find(start); it != catch_ranges.end()) {
                range = it->second;
            } else if (const u64 size = entries[start].known_size; size != 0 && start + size > resume) {
                range.second = start + size;
            }
            add_entry(start, range.second - start, {});
            add_entry(resume, range.second - resume, {});
            catch_ranges[start] = range;
            catch_ranges[resume] = range;
        }
    }

    // 6. Explicit extra entry points, statically-detected NVN bootstrap, & offset-based interpose hooks
    for (u64 off : options.extra_entry_offsets) {
        add_entry(off, 0, {});
    }
    if (mod.nvn_bootstrap_loader_offset.has_value()) {
        add_entry(*mod.nvn_bootstrap_loader_offset, 0,
                  mod.static_nvn_detected ? std::string_view("nvnBootstrapLoader") : std::string_view{});
    }
    for (const auto& [off, _] : interpose.OffsetHooks()) {
        add_entry(off, 0, {});
    }

    // Fallback: if nothing found (e.g. standalone raw code snippet), start at text_start
    if (entries.empty()) {
        add_entry(text_start, 0, {});
    }

    // Sort function entries by offset
    std::vector<EntryInfo> sorted_entries;
    sorted_entries.reserve(entries.size());
    for (auto& [off, info] : entries) {
        sorted_entries.push_back(std::move(info));
    }
    std::sort(sorted_entries.begin(), sorted_entries.end(),
              [](const EntryInfo& a, const EntryInfo& b) { return a.offset < b.offset; });

    out.functions.resize(sorted_entries.size());
    for (size_t i = 0; i < sorted_entries.size(); ++i) {
        auto& fn = out.functions[i];
        fn.func_index = static_cast<u32>(i);
        fn.offset = sorted_entries[i].offset;
        fn.vaddr = options.base_vaddr + fn.offset;
        fn.known_size = sorted_entries[i].known_size;
        fn.symbol_name = std::move(sorted_entries[i].symbol_name);

        char name_buf[32];
        std::snprintf(name_buf, sizeof(name_buf), "f_%llx", static_cast<unsigned long long>(fn.offset));
        fn.export_name = name_buf;
        std::snprintf(name_buf, sizeof(name_buf), "mv_%llx", static_cast<unsigned long long>(fn.offset));
        fn.dispatch_export = name_buf;

        if (fn.known_size > 0) {
            fn.limit_offset = std::min<u64>(text_end, fn.offset + fn.known_size);
        } else if (i + 1 < sorted_entries.size()) {
            fn.limit_offset = sorted_entries[i + 1].offset;
        } else {
            fn.limit_offset = text_end;
        }

        if (auto it = catch_ranges.find(fn.offset); it != catch_ranges.end()) {
            fn.catch_begin = options.base_vaddr + it->second.first;
            fn.catch_end = options.base_vaddr + it->second.second;
        }

        if (auto hook = interpose.LookupOffset(fn.offset)) {
            fn.is_interposed = true;
            fn.hook_id = *hook;
        } else if (auto hook = interpose.Lookup(fn.symbol_name)) {
            fn.is_interposed = true;
            fn.hook_id = *hook;
        }

        out.vaddr_to_func[fn.vaddr] = fn.func_index;
    }

    if (options.run_optimizations) ReturnedFlags(mod, out).Find();
    return out;
}

void LiftSingleFunction(const loader::LoadedModule& mod,
                        const LiftedModule& module_meta,
                        LiftedFunction& fn,
                        const CfgOptions& options) {
    if (fn.is_interposed) {
        return;
    }

    const u64 text_start = mod.text_offset;
    const u64 text_end = std::min<u64>(mod.image.size(), mod.text_offset + mod.text_size);
    const VAddr text_start_va = options.base_vaddr + text_start;
    const VAddr text_end_va = options.base_vaddr + text_end;

    auto read_code = [&](u64 va) -> std::optional<u32> {
        if (va < text_start_va || va + 4 > text_end_va || (va & 3u) != 0) {
            return std::nullopt;
        }
        u32 insn = 0;
        if (!ReadU32Image(mod, va - options.base_vaddr, insn)) {
            return std::nullopt;
        }
        return insn;
    };

    Dynarmic::A64::TranslationOptions tr_opts;
    tr_opts.define_unpredictable_behaviour = true;
    tr_opts.wall_clock_cntpct = true;
    tr_opts.hook_hint_instructions = false;

    const Dynarmic::Optimization::PolyfillOptions polyfill_opts{
        .sha256 = true,
        .vector_multiply_widen = true,
    };

    // A call to a noreturn function can be the last instruction of its caller. Following the return
    // address there would run through the alignment padding and lift the next functions as well.
    auto only_padding_before_next_function = [&](VAddr va) {
        constexpr VAddr kMaxAlignment = 64;
        for (VAddr pc = va; pc < va + kMaxAlignment; pc += 4) {
            if (pc != fn.vaddr && module_meta.vaddr_to_func.contains(pc)) return true;
            const auto insn = read_code(pc);
            const bool is_padding = insn && (*insn == 0xD503201Fu ||               // NOP
                                             *insn == 0 ||                         // UDF #0
                                             (*insn & 0xFFE0001Fu) == 0xD4200000u); // BRK
            if (!is_padding) return false;
        }
        return false;
    };

    const VAddr func_limit_va = options.base_vaddr + fn.limit_offset;
    std::deque<VAddr> worklist;
    std::unordered_map<VAddr, std::optional<u32>> pred_cmp_bound;
    std::unordered_map<VAddr, u32> br_bounds;
    worklist.push_back(fn.vaddr);

    while (!worklist.empty() && fn.blocks.size() < options.max_blocks_per_function) {
        const VAddr blk_pc = worklist.front();
        worklist.pop_front();

        if (fn.pc_to_block.contains(blk_pc)) continue;
        if (blk_pc < text_start_va || blk_pc + 4 > text_end_va || (blk_pc & 3u) != 0) continue;

        const Dynarmic::A64::LocationDescriptor loc{blk_pc, Dynarmic::FP::FPCR{}};
        auto ir_block = std::make_unique<Dynarmic::IR::Block>(
            Dynarmic::A64::Translate(loc, read_code, tr_opts));

        LiftedBlock lb;
        lb.pc = blk_pc;
        lb.end_pc = Dynarmic::A64::LocationDescriptor{ir_block->EndLocation()}.PC();

        // Inspect block instructions for PushRSB, SVC, ISB, SetFPCR
        for (const auto& inst : *ir_block) {
            switch (inst.GetOpcode()) {
            case Dynarmic::IR::Opcode::PushRSB:
                lb.has_push_rsb = true;
                lb.rsb_return_pc = Dynarmic::A64::LocationDescriptor{
                    Dynarmic::IR::LocationDescriptor{inst.GetArg(0).GetU64()}}.PC();
                break;
            case Dynarmic::IR::Opcode::A64CallSupervisor:
                lb.is_svc = true;
                break;
            case Dynarmic::IR::Opcode::A64InstructionSynchronizationBarrier:
            case Dynarmic::IR::Opcode::A64SetFPCR:
                lb.is_isb_or_fpcr = true;
                break;
            default:
                break;
            }
        }

        const bool has_fast_dispatch = TerminalContainsFastDispatch(ir_block->GetTerminal());
        lb.is_br = (!lb.has_push_rsb && !lb.is_isb_or_fpcr && has_fast_dispatch);

        auto enqueue_intra = [&](VAddr target, std::optional<u32> cmp_b) {
            if (target < text_start_va || target + 4 > text_end_va || (target & 3u) != 0) return;
            // Do not absorb another known function's entry (unless it's our own entry for self-loop)
            if (target != fn.vaddr && module_meta.vaddr_to_func.contains(target)) return;
            if (cmp_b.has_value() && !pred_cmp_bound.contains(target)) {
                pred_cmp_bound[target] = cmp_b;
            }
            if (!fn.pc_to_block.contains(target)) {
                worklist.push_back(target);
            }
        };

        const auto this_cmp_bound = ExtractSwitchCmpBound(mod, options.base_vaddr, lb.pc, lb.end_pc);

        if (lb.is_svc) {
            enqueue_intra(lb.has_push_rsb ? lb.rsb_return_pc : lb.end_pc, std::nullopt);
        } else if (lb.is_isb_or_fpcr) {
            enqueue_intra(lb.end_pc, std::nullopt);
        } else if (lb.has_push_rsb) {
            // BL or BLR: continuation is the return address right after the call instruction
            if (!only_padding_before_next_function(lb.rsb_return_pc)) {
                enqueue_intra(lb.rsb_return_pc, std::nullopt);
            }
        } else {
            // Direct branches (B, B.cond, CBZ, CBNZ, TBZ, TBNZ)
            std::vector<VAddr> targets;
            CollectTerminalTargets(ir_block->GetTerminal(), targets);
            for (VAddr t : targets) {
                if (t >= fn.vaddr && t <= blk_pc) fn.has_loop = true;
                enqueue_intra(t, this_cmp_bound);
            }

            // Indirect branch BR Xn: analyze switch jump tables
            if (lb.is_br) {
                std::optional<u32> bound = this_cmp_bound;
                if (!bound.has_value()) {
                    auto it = pred_cmp_bound.find(blk_pc);
                    if (it != pred_cmp_bound.end()) {
                        bound = it->second;
                    }
                }
                std::vector<VAddr> jt_targets;
                bool all_valid = false;
                AnalyzeJumpTable(mod, options.base_vaddr, fn.catch_begin ? fn.catch_begin : fn.vaddr, func_limit_va,
                                 lb.pc, lb.end_pc, bound, jt_targets, all_valid);
                for (VAddr t : jt_targets) {
                    enqueue_intra(t, std::nullopt);
                }
                if (all_valid && !jt_targets.empty()) {
                    std::sort(jt_targets.begin(), jt_targets.end());
                    jt_targets.erase(std::unique(jt_targets.begin(), jt_targets.end()), jt_targets.end());
                    lb.br_targets = std::move(jt_targets);
                    br_bounds[blk_pc] = *bound;
                }
            }
        }

        const u32 idx = static_cast<u32>(fn.blocks.size());
        fn.pc_to_block[blk_pc] = idx;
        lb.ir_block = std::move(ir_block);
        fn.blocks.push_back(std::move(lb));
    }

    SplitOverlappingBlocks(fn, read_code, tr_opts);
    // The code generator relies on the polyfills, so they run even without the other passes
    for (auto& lb : fn.blocks) {
        Dynarmic::Optimization::PolyfillPass(*lb.ir_block, polyfill_opts);
    }
    if (options.run_optimizations) {
        KeepProvenJumpTables(mod, options.base_vaddr, fn, br_bounds);

        // Run Dynarmic IR optimization passes (matches upstream A64AddressSpace ordering:
        // DCE right after A64GetSetElimination removes dead GetNZCVFromOp pseudo-ops
        // before ConstantPropagation can turn their parent op into Identity).
        for (auto& lb : fn.blocks) {
            Dynarmic::Optimization::A64GetSetElimination(*lb.ir_block);
            Dynarmic::Optimization::DeadCodeElimination(*lb.ir_block);
            Dynarmic::Optimization::ConstantPropagation(*lb.ir_block);
            Dynarmic::Optimization::DeadCodeElimination(*lb.ir_block);
            Dynarmic::Optimization::IdentityRemovalPass(*lb.ir_block);
            Dynarmic::Optimization::NamingPass(*lb.ir_block);
        }
    } else {
        for (auto& lb : fn.blocks) lb.br_targets.clear();
    }
    fn.lifted_block_count = static_cast<u32>(fn.blocks.size());
}

LiftedModule RecoverAndLiftCfg(const loader::LoadedModule& mod,
                               const InterposeTable& interpose,
                               const CfgOptions& options) {
    LiftedModule out = DiscoverModuleFunctions(mod, interpose, options);
    for (auto& fn : out.functions) {
        LiftSingleFunction(mod, out, fn, options);
    }
    return out;
}

}  // namespace wasmnx::recompiler
