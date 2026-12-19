#pragma once

#include <cstdint>
#include <string_view>

#include "common/types.hpp"

namespace wasmnx::gpu {

// Safe bitfield extraction on 64-bit Maxwell SASS instruction words
template <u32 BitPos, u32 BitLen>
inline constexpr u64 ExtractBits(u64 word) {
    static_assert(BitPos < 64 && BitLen > 0 && BitPos + BitLen <= 64);
    if constexpr (BitLen == 64) {
        return word;
    } else {
        return (word >> BitPos) & ((1ULL << BitLen) - 1ULL);
    }
}

template <u32 BitPos, u32 BitLen>
inline constexpr i64 ExtractSignedBits(u64 word) {
    static_assert(BitPos < 64 && BitLen > 0 && BitPos + BitLen <= 64);
    const u64 raw = ExtractBits<BitPos, BitLen>(word);
    if constexpr (BitLen == 64) {
        return static_cast<i64>(raw);
    } else {
        const u64 sign = 1ULL << (BitLen - 1u);
        return static_cast<i64>((raw ^ sign) - sign);
    }
}

// Maxwell instruction stream scheduling word helpers:
// Every 32-byte bundle has a 64-bit scheduling control word at offset % 32 == 0,
// followed by 3 instructions at +8, +16, +24.
inline constexpr bool IsMaxwellSchedWord(u32 code_offset) {
    return (code_offset & 0x1Fu) == 0;
}

inline constexpr u32 AlignMaxwellPc(u32 code_offset) {
    return IsMaxwellSchedWord(code_offset) ? (code_offset + 8u) : code_offset;
}

inline constexpr u32 StepMaxwellPc(u32 code_offset) {
    return code_offset + 8u + ((code_offset & 0x1Fu) == 24u ? 8u : 0u);
}

struct MaxwellPredicate {
    u32 index = 7;     // 0..6 = P0..P6, 7 = PT (always true)
    bool negated = false;

    static constexpr MaxwellPredicate Decode(u64 insn) {
        const u32 raw = static_cast<u32>(ExtractBits<16, 4>(insn));
        return {raw & 7u, (raw & 8u) != 0};
    }

    constexpr bool IsAlwaysTrue() const { return index == 7 && !negated; }
    constexpr bool IsAlwaysFalse() const { return index == 7 && negated; }
};

enum class MaxwellOpcode : u16 {
    Unknown = 0,
    // Control flow & predication
    BRA,
    BRX,
    JMP,
    JMX,
    CAL,
    JCAL,
    RET,
    EXIT,
    KIL,
    SSY,
    SYNC,
    PBK,
    BRK,
    PCNT,
    CONT,
    PEXIT,
    PRET,
    PLONGJMP,
    LONGJMP,
    NOP,
    DEPBAR,
    MEMBAR,
    BAR,
    // Predicate / select / move / special
    MOV_reg,
    MOV_cbuf,
    MOV_imm,
    MOV32I,
    SEL_reg,
    SEL_cbuf,
    SEL_imm,
    PSETP,
    PSET,
    P2R_reg,
    P2R_cbuf,
    P2R_imm,
    R2P_reg,
    R2P_cbuf,
    R2P_imm,
    PRMT_reg,
    PRMT_rc,
    PRMT_cr,
    PRMT_imm,
    S2R,
    CS2R,
    // Constant & attribute I/O
    LDC,
    ALD,
    AST,
    IPA,
    AL2P,
    ISBERD,
    OUT_reg,
    OUT_cbuf,
    OUT_imm,
    // Float ALU
    FADD_reg,
    FADD_cbuf,
    FADD_imm,
    FADD32I,
    FMUL_reg,
    FMUL_cbuf,
    FMUL_imm,
    FMUL32I,
    FFMA_reg,
    FFMA_rc,
    FFMA_cr,
    FFMA_imm,
    FFMA32I,
    FMNMX_reg,
    FMNMX_cbuf,
    FMNMX_imm,
    FSETP_reg,
    FSETP_cbuf,
    FSETP_imm,
    FSET_reg,
    FSET_cbuf,
    FSET_imm,
    FCMP_reg,
    FCMP_rc,
    FCMP_cr,
    FCMP_imm,
    MUFU,
    RRO_reg,
    RRO_cbuf,
    RRO_imm,
    F2I_reg,
    F2I_cbuf,
    F2I_imm,
    I2F_reg,
    I2F_cbuf,
    I2F_imm,
    F2F_reg,
    F2F_cbuf,
    F2F_imm,
    FSWZADD,
    // Integer & Bit ALU
    IADD_reg,
    IADD_cbuf,
    IADD_imm,
    IADD32I,
    IADD3_reg,
    IADD3_cbuf,
    IADD3_imm,
    ISCADD_reg,
    ISCADD_cbuf,
    ISCADD_imm,
    ISCADD32I,
    IMUL_reg,
    IMUL_cbuf,
    IMUL_imm,
    IMUL32I,
    IMAD_reg,
    IMAD_rc,
    IMAD_cr,
    IMAD_imm,
    IMAD32I,
    XMAD_reg,
    XMAD_rc,
    XMAD_cr,
    XMAD_imm,
    IMNMX_reg,
    IMNMX_cbuf,
    IMNMX_imm,
    ISETP_reg,
    ISETP_cbuf,
    ISETP_imm,
    ISET_reg,
    ISET_cbuf,
    ISET_imm,
    ICMP_reg,
    ICMP_rc,
    ICMP_cr,
    ICMP_imm,
    LOP_reg,
    LOP_cbuf,
    LOP_imm,
    LOP32I,
    LOP3_reg,
    LOP3_cbuf,
    LOP3_imm,
    SHL_reg,
    SHL_cbuf,
    SHL_imm,
    SHR_reg,
    SHR_cbuf,
    SHR_imm,
    SHF_l_reg,
    SHF_l_imm,
    SHF_r_reg,
    SHF_r_imm,
    BFE_reg,
    BFE_cbuf,
    BFE_imm,
    BFI_reg,
    BFI_rc,
    BFI_cr,
    BFI_imm,
    POPC_reg,
    POPC_cbuf,
    POPC_imm,
    FLO_reg,
    FLO_cbuf,
    FLO_imm,
    LEA_lo_reg,
    LEA_lo_cbuf,
    LEA_lo_imm,
    LEA_hi_reg,
    LEA_hi_cbuf,
    I2I_reg,
    I2I_cbuf,
    I2I_imm,
    // Texture & Memory
    TEX,
    TEX_b,
    TEXS,
    TLD,
    TLD_b,
    TLDS,
    TLD4,
    TLD4_b,
    TLD4S,
    TXD,
    TXD_b,
    TXQ,
    TXQ_b,
    TMML,
    TMML_b,
    LDG,
    STG,
    LDL,
    STL,
    LDS,
    STS,
    LD,
    ST,
    ATOM,
    ATOM_cas,
    ATOMS,
    ATOMS_cas,
    SULD,
    SUST,
    SHFL,
    VOTE,
};

MaxwellOpcode DecodeMaxwellOpcode(u64 insn);
std::string_view MaxwellOpcodeName(MaxwellOpcode op);

}  // namespace wasmnx::gpu
