#include "gpu/shader/maxwell_decoder.hpp"

#include <algorithm>
#include <array>
#include <bit>

namespace wasmnx::gpu {

namespace {

struct EncodingRule {
    u16 mask;
    u16 value;
    MaxwellOpcode opcode;
};

constexpr EncodingRule MakeRule(const char* pattern, MaxwellOpcode op) {
    u16 mask = 0;
    u16 value = 0;
    u16 bit = 0x8000u;
    while (*pattern != '\0') {
        const char c = *pattern++;
        if (c == ' ') continue;
        if (c == '0') {
            mask |= bit;
        } else if (c == '1') {
            mask |= bit;
            value |= bit;
        }
        bit >>= 1;
    }
    return {mask, value, op};
}

// Exact Maxwell SASS top-16-bit encodings (verified against Maxwell ISA / maxwell.inc)
constexpr std::array kRawRules = {
    MakeRule("1110 1111 1010 0---", MaxwellOpcode::AL2P),
    MakeRule("1110 1111 1101 1---", MaxwellOpcode::ALD),
    MakeRule("1110 1111 1111 0---", MaxwellOpcode::AST),
    MakeRule("1110 1110 1111 ----", MaxwellOpcode::ATOM_cas),
    MakeRule("1110 1101 ---- ----", MaxwellOpcode::ATOM),
    MakeRule("1110 1110 ---- ----", MaxwellOpcode::ATOMS_cas),
    MakeRule("1110 1100 ---- ----", MaxwellOpcode::ATOMS),
    MakeRule("1111 0000 1010 1---", MaxwellOpcode::BAR),
    MakeRule("0101 1100 0000 0---", MaxwellOpcode::BFE_reg),
    MakeRule("0100 1100 0000 0---", MaxwellOpcode::BFE_cbuf),
    MakeRule("0011 100- 0000 0---", MaxwellOpcode::BFE_imm),
    MakeRule("0101 1011 1111 0---", MaxwellOpcode::BFI_reg),
    MakeRule("0101 0011 1111 0---", MaxwellOpcode::BFI_rc),
    MakeRule("0100 1011 1111 0---", MaxwellOpcode::BFI_cr),
    MakeRule("0011 011- 1111 0---", MaxwellOpcode::BFI_imm),
    MakeRule("1110 0010 0100 ----", MaxwellOpcode::BRA),
    MakeRule("1110 0011 0100 ----", MaxwellOpcode::BRK),
    MakeRule("1110 0010 0101 ----", MaxwellOpcode::BRX),
    MakeRule("1110 0010 0110 ----", MaxwellOpcode::CAL),
    MakeRule("1110 0011 0101 ----", MaxwellOpcode::CONT),
    MakeRule("0101 0000 1100 1---", MaxwellOpcode::CS2R),
    MakeRule("1111 0000 1111 0---", MaxwellOpcode::DEPBAR),
    MakeRule("1110 0011 0000 ----", MaxwellOpcode::EXIT),
    MakeRule("0101 1100 1010 1---", MaxwellOpcode::F2F_reg),
    MakeRule("0100 1100 1010 1---", MaxwellOpcode::F2F_cbuf),
    MakeRule("0011 100- 1010 1---", MaxwellOpcode::F2F_imm),
    MakeRule("0101 1100 1011 0---", MaxwellOpcode::F2I_reg),
    MakeRule("0100 1100 1011 0---", MaxwellOpcode::F2I_cbuf),
    MakeRule("0011 100- 1011 0---", MaxwellOpcode::F2I_imm),
    MakeRule("0101 1100 0101 1---", MaxwellOpcode::FADD_reg),
    MakeRule("0100 1100 0101 1---", MaxwellOpcode::FADD_cbuf),
    MakeRule("0011 100- 0101 1---", MaxwellOpcode::FADD_imm),
    MakeRule("0000 10-- ---- ----", MaxwellOpcode::FADD32I),
    MakeRule("0101 1011 1010 ----", MaxwellOpcode::FCMP_reg),
    MakeRule("0101 0011 1010 ----", MaxwellOpcode::FCMP_rc),
    MakeRule("0100 1011 1010 ----", MaxwellOpcode::FCMP_cr),
    MakeRule("0011 011- 1010 ----", MaxwellOpcode::FCMP_imm),
    MakeRule("0101 1001 1--- ----", MaxwellOpcode::FFMA_reg),
    MakeRule("0101 0001 1--- ----", MaxwellOpcode::FFMA_rc),
    MakeRule("0100 1001 1--- ----", MaxwellOpcode::FFMA_cr),
    MakeRule("0011 001- 1--- ----", MaxwellOpcode::FFMA_imm),
    MakeRule("0000 11-- ---- ----", MaxwellOpcode::FFMA32I),
    MakeRule("0101 1100 0011 0---", MaxwellOpcode::FLO_reg),
    MakeRule("0100 1100 0011 0---", MaxwellOpcode::FLO_cbuf),
    MakeRule("0011 100- 0011 0---", MaxwellOpcode::FLO_imm),
    MakeRule("0101 1100 0110 0---", MaxwellOpcode::FMNMX_reg),
    MakeRule("0100 1100 0110 0---", MaxwellOpcode::FMNMX_cbuf),
    MakeRule("0011 100- 0110 0---", MaxwellOpcode::FMNMX_imm),
    MakeRule("0101 1100 0110 1---", MaxwellOpcode::FMUL_reg),
    MakeRule("0100 1100 0110 1---", MaxwellOpcode::FMUL_cbuf),
    MakeRule("0011 100- 0110 1---", MaxwellOpcode::FMUL_imm),
    MakeRule("0001 1110 ---- ----", MaxwellOpcode::FMUL32I),
    MakeRule("0101 1000 ---- ----", MaxwellOpcode::FSET_reg),
    MakeRule("0100 1000 ---- ----", MaxwellOpcode::FSET_cbuf),
    MakeRule("0011 000- ---- ----", MaxwellOpcode::FSET_imm),
    MakeRule("0101 1011 1011 ----", MaxwellOpcode::FSETP_reg),
    MakeRule("0100 1011 1011 ----", MaxwellOpcode::FSETP_cbuf),
    MakeRule("0011 011- 1011 ----", MaxwellOpcode::FSETP_imm),
    MakeRule("0101 0000 1111 1---", MaxwellOpcode::FSWZADD),
    MakeRule("0101 1100 1011 1---", MaxwellOpcode::I2F_reg),
    MakeRule("0100 1100 1011 1---", MaxwellOpcode::I2F_cbuf),
    MakeRule("0011 100- 1011 1---", MaxwellOpcode::I2F_imm),
    MakeRule("0101 1100 1110 0---", MaxwellOpcode::I2I_reg),
    MakeRule("0100 1100 1110 0---", MaxwellOpcode::I2I_cbuf),
    MakeRule("0011 100- 1110 0---", MaxwellOpcode::I2I_imm),
    MakeRule("0101 1100 0001 0---", MaxwellOpcode::IADD_reg),
    MakeRule("0100 1100 0001 0---", MaxwellOpcode::IADD_cbuf),
    MakeRule("0011 100- 0001 0---", MaxwellOpcode::IADD_imm),
    MakeRule("0101 1100 1100 ----", MaxwellOpcode::IADD3_reg),
    MakeRule("0100 1100 1100 ----", MaxwellOpcode::IADD3_cbuf),
    MakeRule("0011 100- 1100 ----", MaxwellOpcode::IADD3_imm),
    MakeRule("0001 110- ---- ----", MaxwellOpcode::IADD32I),
    MakeRule("0101 1011 0100 ----", MaxwellOpcode::ICMP_reg),
    MakeRule("0101 0011 0100 ----", MaxwellOpcode::ICMP_rc),
    MakeRule("0100 1011 0100 ----", MaxwellOpcode::ICMP_cr),
    MakeRule("0011 011- 0100 ----", MaxwellOpcode::ICMP_imm),
    MakeRule("0101 1010 0--- ----", MaxwellOpcode::IMAD_reg),
    MakeRule("0101 0010 0--- ----", MaxwellOpcode::IMAD_rc),
    MakeRule("0100 1010 0--- ----", MaxwellOpcode::IMAD_cr),
    MakeRule("0011 010- 0--- ----", MaxwellOpcode::IMAD_imm),
    MakeRule("1000 00-- ---- ----", MaxwellOpcode::IMAD32I),
    MakeRule("0101 1100 0010 0---", MaxwellOpcode::IMNMX_reg),
    MakeRule("0100 1100 0010 0---", MaxwellOpcode::IMNMX_cbuf),
    MakeRule("0011 100- 0010 0---", MaxwellOpcode::IMNMX_imm),
    MakeRule("0101 1100 0011 1---", MaxwellOpcode::IMUL_reg),
    MakeRule("0100 1100 0011 1---", MaxwellOpcode::IMUL_cbuf),
    MakeRule("0011 100- 0011 1---", MaxwellOpcode::IMUL_imm),
    MakeRule("0001 1111 ---- ----", MaxwellOpcode::IMUL32I),
    MakeRule("1110 0000 ---- ----", MaxwellOpcode::IPA),
    MakeRule("1110 1111 1101 0---", MaxwellOpcode::ISBERD),
    MakeRule("0101 1100 0001 1---", MaxwellOpcode::ISCADD_reg),
    MakeRule("0100 1100 0001 1---", MaxwellOpcode::ISCADD_cbuf),
    MakeRule("0011 100- 0001 1---", MaxwellOpcode::ISCADD_imm),
    MakeRule("0001 01-- ---- ----", MaxwellOpcode::ISCADD32I),
    MakeRule("0101 1011 0101 ----", MaxwellOpcode::ISET_reg),
    MakeRule("0100 1011 0101 ----", MaxwellOpcode::ISET_cbuf),
    MakeRule("0011 011- 0101 ----", MaxwellOpcode::ISET_imm),
    MakeRule("0101 1011 0110 ----", MaxwellOpcode::ISETP_reg),
    MakeRule("0100 1011 0110 ----", MaxwellOpcode::ISETP_cbuf),
    MakeRule("0011 011- 0110 ----", MaxwellOpcode::ISETP_imm),
    MakeRule("1110 0010 0010 ----", MaxwellOpcode::JCAL),
    MakeRule("1110 0010 0001 ----", MaxwellOpcode::JMP),
    MakeRule("1110 0010 0000 ----", MaxwellOpcode::JMX),
    MakeRule("1110 0011 0011 ----", MaxwellOpcode::KIL),
    MakeRule("100- ---- ---- ----", MaxwellOpcode::LD),
    MakeRule("1110 1111 1001 0---", MaxwellOpcode::LDC),
    MakeRule("1110 1110 1101 0---", MaxwellOpcode::LDG),
    MakeRule("1110 1111 0100 0---", MaxwellOpcode::LDL),
    MakeRule("1110 1111 0100 1---", MaxwellOpcode::LDS),
    MakeRule("0101 1011 1101 1---", MaxwellOpcode::LEA_hi_reg),
    MakeRule("0001 10-- ---- ----", MaxwellOpcode::LEA_hi_cbuf),
    MakeRule("0101 1011 1101 0---", MaxwellOpcode::LEA_lo_reg),
    MakeRule("0100 1011 1101 ----", MaxwellOpcode::LEA_lo_cbuf),
    MakeRule("0011 011- 1101 0---", MaxwellOpcode::LEA_lo_imm),
    MakeRule("1110 0011 0001 ----", MaxwellOpcode::LONGJMP),
    MakeRule("0101 1100 0100 0---", MaxwellOpcode::LOP_reg),
    MakeRule("0100 1100 0100 0---", MaxwellOpcode::LOP_cbuf),
    MakeRule("0011 100- 0100 0---", MaxwellOpcode::LOP_imm),
    MakeRule("0101 1011 1110 0---", MaxwellOpcode::LOP3_reg),
    MakeRule("0000 001- ---- ----", MaxwellOpcode::LOP3_cbuf),
    MakeRule("0011 11-- ---- ----", MaxwellOpcode::LOP3_imm),
    MakeRule("0000 01-- ---- ----", MaxwellOpcode::LOP32I),
    MakeRule("1110 1111 1001 1---", MaxwellOpcode::MEMBAR),
    MakeRule("0101 1100 1001 1---", MaxwellOpcode::MOV_reg),
    MakeRule("0100 1100 1001 1---", MaxwellOpcode::MOV_cbuf),
    MakeRule("0011 100- 1001 1---", MaxwellOpcode::MOV_imm),
    MakeRule("0000 0001 0000 ----", MaxwellOpcode::MOV32I),
    MakeRule("0101 0000 1000 0---", MaxwellOpcode::MUFU),
    MakeRule("0101 0000 1011 0---", MaxwellOpcode::NOP),
    MakeRule("1111 1011 1110 0---", MaxwellOpcode::OUT_reg),
    MakeRule("1110 1011 1110 0---", MaxwellOpcode::OUT_cbuf),
    MakeRule("1111 011- 1110 0---", MaxwellOpcode::OUT_imm),
    MakeRule("0101 1100 1110 1---", MaxwellOpcode::P2R_reg),
    MakeRule("0100 1100 1110 1---", MaxwellOpcode::P2R_cbuf),
    MakeRule("0011 1000 1110 1---", MaxwellOpcode::P2R_imm),
    MakeRule("1110 0010 1010 ----", MaxwellOpcode::PBK),
    MakeRule("1110 0010 1011 ----", MaxwellOpcode::PCNT),
    MakeRule("1110 0010 0011 ----", MaxwellOpcode::PEXIT),
    MakeRule("1110 0010 1000 ----", MaxwellOpcode::PLONGJMP),
    MakeRule("0101 1100 0000 1---", MaxwellOpcode::POPC_reg),
    MakeRule("0100 1100 0000 1---", MaxwellOpcode::POPC_cbuf),
    MakeRule("0011 100- 0000 1---", MaxwellOpcode::POPC_imm),
    MakeRule("1110 0010 0111 ----", MaxwellOpcode::PRET),
    MakeRule("0101 1011 1100 ----", MaxwellOpcode::PRMT_reg),
    MakeRule("0101 0011 1100 ----", MaxwellOpcode::PRMT_rc),
    MakeRule("0100 1011 1100 ----", MaxwellOpcode::PRMT_cr),
    MakeRule("0011 011- 1100 ----", MaxwellOpcode::PRMT_imm),
    MakeRule("0101 0000 1000 1---", MaxwellOpcode::PSET),
    MakeRule("0101 0000 1001 0---", MaxwellOpcode::PSETP),
    MakeRule("0101 1100 1111 0---", MaxwellOpcode::R2P_reg),
    MakeRule("0100 1100 1111 0---", MaxwellOpcode::R2P_cbuf),
    MakeRule("0011 100- 1111 0---", MaxwellOpcode::R2P_imm),
    MakeRule("1110 0011 0010 ----", MaxwellOpcode::RET),
    MakeRule("0101 1100 1001 0---", MaxwellOpcode::RRO_reg),
    MakeRule("0100 1100 1001 0---", MaxwellOpcode::RRO_cbuf),
    MakeRule("0011 100- 1001 0---", MaxwellOpcode::RRO_imm),
    MakeRule("1111 0000 1100 1---", MaxwellOpcode::S2R),
    MakeRule("0101 1100 1010 0---", MaxwellOpcode::SEL_reg),
    MakeRule("0100 1100 1010 0---", MaxwellOpcode::SEL_cbuf),
    MakeRule("0011 100- 1010 0---", MaxwellOpcode::SEL_imm),
    MakeRule("0101 1011 1111 1---", MaxwellOpcode::SHF_l_reg),
    MakeRule("0011 011- 1111 1---", MaxwellOpcode::SHF_l_imm),
    MakeRule("0101 1100 1111 1---", MaxwellOpcode::SHF_r_reg),
    MakeRule("0011 100- 1111 1---", MaxwellOpcode::SHF_r_imm),
    MakeRule("1110 1111 0001 0---", MaxwellOpcode::SHFL),
    MakeRule("0101 1100 0100 1---", MaxwellOpcode::SHL_reg),
    MakeRule("0100 1100 0100 1---", MaxwellOpcode::SHL_cbuf),
    MakeRule("0011 100- 0100 1---", MaxwellOpcode::SHL_imm),
    MakeRule("0101 1100 0010 1---", MaxwellOpcode::SHR_reg),
    MakeRule("0100 1100 0010 1---", MaxwellOpcode::SHR_cbuf),
    MakeRule("0011 100- 0010 1---", MaxwellOpcode::SHR_imm),
    MakeRule("1110 0010 1001 ----", MaxwellOpcode::SSY),
    MakeRule("101- ---- ---- ----", MaxwellOpcode::ST),
    MakeRule("1110 1110 1101 1---", MaxwellOpcode::STG),
    MakeRule("1110 1111 0101 0---", MaxwellOpcode::STL),
    MakeRule("1110 1111 0101 1---", MaxwellOpcode::STS),
    MakeRule("1110 1011 000- ----", MaxwellOpcode::SULD),
    MakeRule("1110 1011 001- ----", MaxwellOpcode::SUST),
    MakeRule("1111 0000 1111 1---", MaxwellOpcode::SYNC),
    MakeRule("1100 0--- ---- ----", MaxwellOpcode::TEX),
    MakeRule("1101 1110 10-- ----", MaxwellOpcode::TEX_b),
    MakeRule("1101 -00- ---- ----", MaxwellOpcode::TEXS),
    MakeRule("1101 1100 ---- ----", MaxwellOpcode::TLD),
    MakeRule("1101 1101 ---- ----", MaxwellOpcode::TLD_b),
    MakeRule("1100 10-- ---- ----", MaxwellOpcode::TLD4),
    MakeRule("1101 1110 11-- ----", MaxwellOpcode::TLD4_b),
    MakeRule("1101 1111 -0-- ----", MaxwellOpcode::TLD4S),
    MakeRule("1101 -01- ---- ----", MaxwellOpcode::TLDS),
    MakeRule("1101 1111 0101 1---", MaxwellOpcode::TMML),
    MakeRule("1101 1111 0110 0---", MaxwellOpcode::TMML_b),
    MakeRule("1101 1110 00-- ----", MaxwellOpcode::TXD),
    MakeRule("1101 1110 01-- ----", MaxwellOpcode::TXD_b),
    MakeRule("1101 1111 0100 1---", MaxwellOpcode::TXQ),
    MakeRule("1101 1111 0101 0---", MaxwellOpcode::TXQ_b),
    MakeRule("0101 0000 1101 1---", MaxwellOpcode::VOTE),
    MakeRule("0101 1011 00-- ----", MaxwellOpcode::XMAD_reg),
    MakeRule("0101 0001 0--- ----", MaxwellOpcode::XMAD_rc),
    MakeRule("0100 111- ---- ----", MaxwellOpcode::XMAD_cr),
    MakeRule("0011 011- 00-- ----", MaxwellOpcode::XMAD_imm),
};

// Build a direct 8192-entry lookup table indexed by bits [63:51] (13 bits — all masks only use top 13 bits!)
// Wait: check if any rule uses bits 50..48 (bits 2..0 of the 16-bit top word). All rules above end in at least `---`,
// so only top 13 bits [63:51] are ever constrained! Let's assert that at compile time!
constexpr bool AllMasksFitTop13() {
    for (const auto& r : kRawRules) {
        if ((r.mask & 0x0007u) != 0) return false;
    }
    return true;
}
static_assert(AllMasksFitTop13(), "Encoding rule constrains bits below bit 51");

std::array<MaxwellOpcode, 8192> BuildDecodeTable() {
    auto rules = kRawRules;
    // Sort most-specific (highest popcount) first so overlapping patterns like IMAD32I vs LD,
    // or LDG/STG vs ATOMS_cas, resolve deterministically to the most specific rule!
    for (size_t i = 0; i < rules.size(); ++i) {
        for (size_t j = i + 1; j < rules.size(); ++j) {
            if (std::popcount(rules[j].mask) > std::popcount(rules[i].mask)) {
                auto tmp = rules[i];
                rules[i] = rules[j];
                rules[j] = tmp;
            }
        }
    }

    std::array<MaxwellOpcode, 8192> table{};
    for (u32 idx = 0; idx < 8192; ++idx) {
        const u16 top16 = static_cast<u16>(idx << 3);
        MaxwellOpcode found = MaxwellOpcode::Unknown;
        for (const auto& r : rules) {
            if ((top16 & r.mask) == r.value) {
                found = r.opcode;
                break;
            }
        }
        table[idx] = found;
    }
    return table;
}

const auto& GetDecodeTable() {
    static const auto kTable = BuildDecodeTable();
    return kTable;
}

}  // namespace

MaxwellOpcode DecodeMaxwellOpcode(u64 insn) {
    const u32 idx = static_cast<u32>(insn >> 51);
    return GetDecodeTable()[idx];
}

std::string_view MaxwellOpcodeName(MaxwellOpcode op) {
    switch (op) {
        case MaxwellOpcode::BRA: return "BRA";
        case MaxwellOpcode::EXIT: return "EXIT";
        case MaxwellOpcode::KIL: return "KIL";
        case MaxwellOpcode::SSY: return "SSY";
        case MaxwellOpcode::SYNC: return "SYNC";
        case MaxwellOpcode::NOP: return "NOP";
        case MaxwellOpcode::BAR: return "BAR";
        case MaxwellOpcode::MOV_reg:
        case MaxwellOpcode::MOV_cbuf:
        case MaxwellOpcode::MOV_imm: return "MOV";
        case MaxwellOpcode::MOV32I: return "MOV32I";
        case MaxwellOpcode::SEL_reg:
        case MaxwellOpcode::SEL_cbuf:
        case MaxwellOpcode::SEL_imm: return "SEL";
        case MaxwellOpcode::PSETP: return "PSETP";
        case MaxwellOpcode::PSET: return "PSET";
        case MaxwellOpcode::P2R_reg:
        case MaxwellOpcode::P2R_cbuf:
        case MaxwellOpcode::P2R_imm: return "P2R";
        case MaxwellOpcode::R2P_reg:
        case MaxwellOpcode::R2P_cbuf:
        case MaxwellOpcode::R2P_imm: return "R2P";
        case MaxwellOpcode::PRMT_reg:
        case MaxwellOpcode::PRMT_rc:
        case MaxwellOpcode::PRMT_cr:
        case MaxwellOpcode::PRMT_imm: return "PRMT";
        case MaxwellOpcode::S2R: return "S2R";
        case MaxwellOpcode::LDC: return "LDC";
        case MaxwellOpcode::ALD: return "ALD";
        case MaxwellOpcode::AST: return "AST";
        case MaxwellOpcode::IPA: return "IPA";
        case MaxwellOpcode::FADD_reg:
        case MaxwellOpcode::FADD_cbuf:
        case MaxwellOpcode::FADD_imm: return "FADD";
        case MaxwellOpcode::FADD32I: return "FADD32I";
        case MaxwellOpcode::FMUL_reg:
        case MaxwellOpcode::FMUL_cbuf:
        case MaxwellOpcode::FMUL_imm: return "FMUL";
        case MaxwellOpcode::FMUL32I: return "FMUL32I";
        case MaxwellOpcode::FFMA_reg:
        case MaxwellOpcode::FFMA_rc:
        case MaxwellOpcode::FFMA_cr:
        case MaxwellOpcode::FFMA_imm: return "FFMA";
        case MaxwellOpcode::FFMA32I: return "FFMA32I";
        case MaxwellOpcode::FMNMX_reg:
        case MaxwellOpcode::FMNMX_cbuf:
        case MaxwellOpcode::FMNMX_imm: return "FMNMX";
        case MaxwellOpcode::FSETP_reg:
        case MaxwellOpcode::FSETP_cbuf:
        case MaxwellOpcode::FSETP_imm: return "FSETP";
        case MaxwellOpcode::FSET_reg:
        case MaxwellOpcode::FSET_cbuf:
        case MaxwellOpcode::FSET_imm: return "FSET";
        case MaxwellOpcode::MUFU: return "MUFU";
        case MaxwellOpcode::RRO_reg:
        case MaxwellOpcode::RRO_cbuf:
        case MaxwellOpcode::RRO_imm: return "RRO";
        case MaxwellOpcode::F2I_reg:
        case MaxwellOpcode::F2I_cbuf:
        case MaxwellOpcode::F2I_imm: return "F2I";
        case MaxwellOpcode::I2F_reg:
        case MaxwellOpcode::I2F_cbuf:
        case MaxwellOpcode::I2F_imm: return "I2F";
        case MaxwellOpcode::F2F_reg:
        case MaxwellOpcode::F2F_cbuf:
        case MaxwellOpcode::F2F_imm: return "F2F";
        case MaxwellOpcode::IADD_reg:
        case MaxwellOpcode::IADD_cbuf:
        case MaxwellOpcode::IADD_imm: return "IADD";
        case MaxwellOpcode::IADD32I: return "IADD32I";
        case MaxwellOpcode::IADD3_reg:
        case MaxwellOpcode::IADD3_cbuf:
        case MaxwellOpcode::IADD3_imm: return "IADD3";
        case MaxwellOpcode::ISCADD_reg:
        case MaxwellOpcode::ISCADD_cbuf:
        case MaxwellOpcode::ISCADD_imm: return "ISCADD";
        case MaxwellOpcode::ISCADD32I: return "ISCADD32I";
        case MaxwellOpcode::IMUL_reg:
        case MaxwellOpcode::IMUL_cbuf:
        case MaxwellOpcode::IMUL_imm: return "IMUL";
        case MaxwellOpcode::IMUL32I: return "IMUL32I";
        case MaxwellOpcode::IMAD_reg:
        case MaxwellOpcode::IMAD_rc:
        case MaxwellOpcode::IMAD_cr:
        case MaxwellOpcode::IMAD_imm: return "IMAD";
        case MaxwellOpcode::IMAD32I: return "IMAD32I";
        case MaxwellOpcode::XMAD_reg:
        case MaxwellOpcode::XMAD_rc:
        case MaxwellOpcode::XMAD_cr:
        case MaxwellOpcode::XMAD_imm: return "XMAD";
        case MaxwellOpcode::IMNMX_reg:
        case MaxwellOpcode::IMNMX_cbuf:
        case MaxwellOpcode::IMNMX_imm: return "IMNMX";
        case MaxwellOpcode::ISETP_reg:
        case MaxwellOpcode::ISETP_cbuf:
        case MaxwellOpcode::ISETP_imm: return "ISETP";
        case MaxwellOpcode::ISET_reg:
        case MaxwellOpcode::ISET_cbuf:
        case MaxwellOpcode::ISET_imm: return "ISET";
        case MaxwellOpcode::LOP_reg:
        case MaxwellOpcode::LOP_cbuf:
        case MaxwellOpcode::LOP_imm: return "LOP";
        case MaxwellOpcode::LOP32I: return "LOP32I";
        case MaxwellOpcode::LOP3_reg:
        case MaxwellOpcode::LOP3_cbuf:
        case MaxwellOpcode::LOP3_imm: return "LOP3";
        case MaxwellOpcode::SHL_reg:
        case MaxwellOpcode::SHL_cbuf:
        case MaxwellOpcode::SHL_imm: return "SHL";
        case MaxwellOpcode::SHR_reg:
        case MaxwellOpcode::SHR_cbuf:
        case MaxwellOpcode::SHR_imm: return "SHR";
        case MaxwellOpcode::SHF_l_reg:
        case MaxwellOpcode::SHF_l_imm:
        case MaxwellOpcode::SHF_r_reg:
        case MaxwellOpcode::SHF_r_imm: return "SHF";
        case MaxwellOpcode::BFE_reg:
        case MaxwellOpcode::BFE_cbuf:
        case MaxwellOpcode::BFE_imm: return "BFE";
        case MaxwellOpcode::BFI_reg:
        case MaxwellOpcode::BFI_rc:
        case MaxwellOpcode::BFI_cr:
        case MaxwellOpcode::BFI_imm: return "BFI";
        case MaxwellOpcode::POPC_reg:
        case MaxwellOpcode::POPC_cbuf:
        case MaxwellOpcode::POPC_imm: return "POPC";
        case MaxwellOpcode::FLO_reg:
        case MaxwellOpcode::FLO_cbuf:
        case MaxwellOpcode::FLO_imm: return "FLO";
        case MaxwellOpcode::LEA_lo_reg:
        case MaxwellOpcode::LEA_lo_cbuf:
        case MaxwellOpcode::LEA_lo_imm:
        case MaxwellOpcode::LEA_hi_reg:
        case MaxwellOpcode::LEA_hi_cbuf: return "LEA";
        case MaxwellOpcode::I2I_reg:
        case MaxwellOpcode::I2I_cbuf:
        case MaxwellOpcode::I2I_imm: return "I2I";
        case MaxwellOpcode::TEX:
        case MaxwellOpcode::TEX_b: return "TEX";
        case MaxwellOpcode::TEXS: return "TEXS";
        case MaxwellOpcode::TLD:
        case MaxwellOpcode::TLD_b: return "TLD";
        case MaxwellOpcode::TLDS: return "TLDS";
        case MaxwellOpcode::TLD4:
        case MaxwellOpcode::TLD4_b:
        case MaxwellOpcode::TLD4S: return "TLD4";
        case MaxwellOpcode::TXQ:
        case MaxwellOpcode::TXQ_b: return "TXQ";
        case MaxwellOpcode::LDG: return "LDG";
        case MaxwellOpcode::STG: return "STG";
        case MaxwellOpcode::LDL: return "LDL";
        case MaxwellOpcode::STL: return "STL";
        case MaxwellOpcode::LDS: return "LDS";
        case MaxwellOpcode::STS: return "STS";
        default: return "UNKNOWN";
    }
}

}  // namespace wasmnx::gpu
