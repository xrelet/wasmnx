#include "gpu/shader/wgsl_compiler.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

#include "gpu/shader/maxwell_decoder.hpp"

namespace wasmnx::gpu {

namespace {

constexpr u32 kRegZero = 255;
constexpr u32 kPredTrue = 7;

struct DecodedInsn {
    u32 pc = 0;            // Byte offset from start of SASS code section
    u64 raw = 0;
    MaxwellOpcode op = MaxwellOpcode::Unknown;
    MaxwellPredicate pred{};
};

struct BasicBlock {
    u32 start_pc = 0;
    std::vector<DecodedInsn> insns;
    u32 fallthrough_pc = 0xFFFFFFFFu;
    bool ends_with_terminator = false;
};

std::string HexU32(u32 v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::nouppercase << v << "u";
    return oss.str();
}

// WGSL rejects constant expressions that evaluate to infinity or NaN, so those go through a private
// variable that is always zero.
constexpr const char* kRuntimeZero = "runtime_zero";

std::string FloatConst(u32 bits) {
    const bool finite = (bits & 0x7F800000u) != 0x7F800000u;
    return "bitcast<f32>(" + HexU32(bits) + (finite ? "" : std::string(" | ") + kRuntimeZero) + ")";
}

u64 ReadU64LE(std::span<const u8> buf, size_t off) {
    u64 v = 0;
    std::memcpy(&v, buf.data() + off, sizeof(u64));
    return v;
}

// Decodes Maxwell 20-bit signed integer immediate (bits [20:38], sign bit 56)
u32 DecodeImm20U32(u64 insn) {
    const u32 val = static_cast<u32>(ExtractBits<20, 19>(insn));
    const bool neg = ExtractBits<56, 1>(insn) != 0;
    if (neg) {
        return static_cast<u32>(static_cast<i32>(-(1LL << 19) + static_cast<i64>(val)));
    }
    return val;
}

// Decodes Maxwell 20-bit float immediate (bits [20:38] shifted << 12, sign bit 56 -> bit 31)
u32 DecodeFloatImm20Bits(u64 insn) {
    const u32 val = static_cast<u32>(ExtractBits<20, 19>(insn)) << 12;
    const u32 sign = ExtractBits<56, 1>(insn) != 0 ? (1u << 31) : 0u;
    return val | sign;
}

u32 DecodeImm32U32(u64 insn) {
    return static_cast<u32>(ExtractBits<20, 32>(insn));
}

std::pair<u32, u32> DecodeCbufOperand(u64 insn) {
    const u32 offset_words = static_cast<u32>(ExtractBits<20, 14>(insn));
    const u32 bank = static_cast<u32>(ExtractBits<34, 5>(insn));
    return {bank & 0xFu, offset_words * 4u};
}

bool HasCbufOperand(MaxwellOpcode op) {
    switch (op) {
        case MaxwellOpcode::MOV_cbuf:
        case MaxwellOpcode::SEL_cbuf:
        case MaxwellOpcode::FADD_cbuf:
        case MaxwellOpcode::FMUL_cbuf:
        case MaxwellOpcode::FFMA_rc:
        case MaxwellOpcode::FFMA_cr:
        case MaxwellOpcode::FMNMX_cbuf:
        case MaxwellOpcode::FSETP_cbuf:
        case MaxwellOpcode::FSET_cbuf:
        case MaxwellOpcode::FCMP_rc:
        case MaxwellOpcode::FCMP_cr:
        case MaxwellOpcode::RRO_cbuf:
        case MaxwellOpcode::F2I_cbuf:
        case MaxwellOpcode::I2F_cbuf:
        case MaxwellOpcode::F2F_cbuf:
        case MaxwellOpcode::IADD_cbuf:
        case MaxwellOpcode::IADD3_cbuf:
        case MaxwellOpcode::ISCADD_cbuf:
        case MaxwellOpcode::IMUL_cbuf:
        case MaxwellOpcode::IMAD_rc:
        case MaxwellOpcode::IMAD_cr:
        case MaxwellOpcode::XMAD_rc:
        case MaxwellOpcode::XMAD_cr:
        case MaxwellOpcode::IMNMX_cbuf:
        case MaxwellOpcode::ISETP_cbuf:
        case MaxwellOpcode::ISET_cbuf:
        case MaxwellOpcode::ICMP_rc:
        case MaxwellOpcode::ICMP_cr:
        case MaxwellOpcode::LOP_cbuf:
        case MaxwellOpcode::LOP3_cbuf:
        case MaxwellOpcode::SHL_cbuf:
        case MaxwellOpcode::SHR_cbuf:
        case MaxwellOpcode::BFE_cbuf:
        case MaxwellOpcode::BFI_rc:
        case MaxwellOpcode::BFI_cr:
        case MaxwellOpcode::POPC_cbuf:
        case MaxwellOpcode::FLO_cbuf:
        case MaxwellOpcode::LEA_lo_cbuf:
        case MaxwellOpcode::LEA_hi_cbuf:
        case MaxwellOpcode::I2I_cbuf:
        case MaxwellOpcode::PRMT_rc:
        case MaxwellOpcode::PRMT_cr:
        case MaxwellOpcode::P2R_cbuf:
        case MaxwellOpcode::R2P_cbuf:
            return true;
        default:
            return false;
    }
}

WgslTextureDim MapMaxwellTexType(u32 t) {
    switch (t & 7u) {
        case 0: return WgslTextureDim::Tex1D;
        case 1: return WgslTextureDim::Tex1DArray;
        case 2: return WgslTextureDim::Tex2D;
        case 3: return WgslTextureDim::Tex2DArray;
        case 4: return WgslTextureDim::Tex3D;
        case 6: return WgslTextureDim::TexCube;
        case 7: return WgslTextureDim::TexCubeArray;
        default: return WgslTextureDim::Tex2D;
    }
}

std::string WgslTextureTypeName(WgslTextureDim dim, bool is_depth) {
    if (is_depth) {
        switch (dim) {
            case WgslTextureDim::Tex2DArray: return "texture_depth_2d_array";
            case WgslTextureDim::TexCube: return "texture_depth_cube";
            case WgslTextureDim::TexCubeArray: return "texture_depth_cube_array";
            default: return "texture_depth_2d";
        }
    }
    switch (dim) {
        case WgslTextureDim::Tex1D: return "texture_1d<f32>";
        case WgslTextureDim::Tex1DArray:
        case WgslTextureDim::Tex2DArray: return "texture_2d_array<f32>";
        case WgslTextureDim::Tex3D: return "texture_3d<f32>";
        case WgslTextureDim::TexCube: return "texture_cube<f32>";
        case WgslTextureDim::TexCubeArray: return "texture_cube_array<f32>";
        default: return "texture_2d<f32>";
    }
}

WgslTextureDim TldsDim(u32 encoding) {
    switch (encoding) {
        case 0:
        case 1: return WgslTextureDim::Tex1D;
        case 7: return WgslTextureDim::Tex3D;
        case 8: return WgslTextureDim::Tex2DArray;
        default: return WgslTextureDim::Tex2D;
    }
}

std::string CompChar(u32 c) {
    static constexpr const char* kComps[4] = {"x", "y", "z", "w"};
    return kComps[c & 3u];
}

class WgslTranslator {
public:
    WgslTranslator(std::span<const u8> code, const ShaderHeader& hdr, const ShaderCompileOptions& opts)
        : code_(code), header_(hdr), opts_(opts) {}

    CompiledWgslShader Compile() {
        CompiledWgslShader out;
        out.header = header_;
        out.stage = opts_.stage;

        if (opts_.stage != GpuShaderStage::Vertex &&
            opts_.stage != GpuShaderStage::Fragment &&
            opts_.stage != GpuShaderStage::Compute) {
            // WebGPU does not support Geometry / Tessellation stages; return a valid minimal stub
            out.success = true;
            out.wgsl = EmitMinimalFallback();
            return out;
        }

        if (code_.size() < 16) {
            // Emit a minimal valid fallback shader if code section is empty/tiny
            out.success = true;
            out.wgsl = EmitMinimalFallback();
            return out;
        }

        // 1. Decode reachable instructions and build basic blocks
        if (!BuildCfg()) {
            out.success = false;
            out.error = "Failed to decode Maxwell shader control flow";
            return out;
        }

        // 2. Analyze resources, registers, predicates, I/O attributes
        Analyze();

        // 3. Emit complete WGSL source
        out.wgsl = EmitWgsl();
        out.success = true;
        out.used_cbuf_mask = used_cbuf_mask_;
        out.used_ssbo_mask = used_ssbo_mask_;
        out.input_attr_mask = input_attr_mask_;
        out.output_attr_mask = output_attr_mask_;
        out.color_output_mask = color_output_mask_;
        out.textures = textures_;
        out.instruction_count = total_insns_;
        return out;
    }

private:
    std::span<const u8> code_;
    const ShaderHeader& header_;
    ShaderCompileOptions opts_;

    std::map<u32, BasicBlock> blocks_;
    u32 entry_pc_ = 8;
    u32 total_insns_ = 0;
    bool uses_control_flow_loop_ = false;
    bool uses_ssy_stack_ = false;
    bool uses_cc_flags_ = false;
    bool uses_local_mem_ = false;
    bool uses_shared_mem_ = false;
    bool uses_bfe_u32_ = false;
    bool uses_bfe_i32_ = false;
    bool uses_bfi_u32_ = false;
    bool uses_prmt_ = false;
    bool uses_lop3_ = false;

    std::set<u32> used_regs_;
    std::set<u32> used_preds_;
    u32 used_cbuf_mask_ = 0;
    std::array<u32, 16> cbuf_max_byte_offset_{};
    std::array<bool, 16> cbuf_dynamic_indexed_{};
    u32 used_ssbo_mask_ = 0;
    u32 input_attr_mask_ = 0;
    u32 output_attr_mask_ = 0;
    u32 color_output_mask_ = 0;
    bool uses_vertex_id_ = false;
    bool uses_instance_id_ = false;
    bool uses_frag_coord_ = false;
    bool uses_tid_ = false;
    bool uses_ctaid_ = false;
    bool uses_lane_id_ = false;

    std::vector<TextureBindingInfo> textures_;
    std::unordered_map<u64, u32> tex_key_to_idx_;

    // Coordinates and mip level of a TLDS, which its encoding spreads over both source registers
    std::string TldsCoords(u32 enc, u32 ra, u32 rb) const {
        const auto reg = [&](u32 r) { return "i32(" + RegU32(r) + ")"; };
        const auto offset = [&](u32 r, u32 shift) {
            return "extractBits(" + reg(r) + ", " + std::to_string(shift) + "u, 4u)";
        };
        const auto vec2 = [](const std::string& x, const std::string& y) {
            return "vec2<i32>(" + x + ", " + y + ")";
        };
        switch (enc) {
            case 0: return reg(ra) + ", 0i";
            case 1: return reg(ra) + ", " + reg(rb);
            case 4: return vec2(reg(ra) + " + " + offset(rb, 0), reg(ra + 1) + " + " + offset(rb, 4)) + ", 0i";
            case 5: return vec2(reg(ra), reg(ra + 1)) + ", " + reg(rb);
            case 6: return vec2(reg(ra), reg(ra + 1)) + ", 0i";
            case 7: return "vec3<i32>(" + reg(ra) + ", " + reg(ra + 1) + ", " + reg(rb) + "), 0i";
            case 8: return vec2(reg(rb), reg(rb + 1)) + ", i32(" + RegU32(ra) + " & 0xFFFFu), 0i";
            case 12: return vec2(reg(ra) + " + " + offset(rb + 1, 0), reg(ra + 1) + " + " + offset(rb + 1, 4)) + ", " + reg(rb);
            default: return vec2(reg(ra), reg(rb)) + ", 0i";
        }
    }

    u32 RegisterTexture(u32 cbuf_offset, WgslTextureDim dim, bool is_depth, bool is_bindless) {
        const u64 key = (static_cast<u64>(cbuf_offset) << 16) |
                        (static_cast<u64>(dim) << 2) |
                        (is_depth ? 2ULL : 0ULL) |
                        (is_bindless ? 1ULL : 0ULL);
        auto it = tex_key_to_idx_.find(key);
        if (it != tex_key_to_idx_.end()) {
            return it->second;
        }
        const u32 idx = static_cast<u32>(textures_.size());
        tex_key_to_idx_[key] = idx;
        textures_.push_back(TextureBindingInfo{
            .binding_index = idx,
            .cbuf_offset = cbuf_offset,
            .dim = dim,
            .is_depth = is_depth,
            .is_bindless = is_bindless,
        });
        return idx;
    }

    void MarkCbuf(u32 bank, u32 byte_offset, bool dynamic = false) {
        bank &= 0xFu;
        used_cbuf_mask_ |= (1u << bank);
        if (dynamic) {
            cbuf_dynamic_indexed_[bank] = true;
        } else {
            cbuf_max_byte_offset_[bank] = std::max(cbuf_max_byte_offset_[bank], byte_offset + 4u);
        }
    }

    void MarkReg(u32 r) {
        if (r < kRegZero) {
            used_regs_.insert(r);
        }
    }

    void MarkPred(u32 p) {
        if (p < kPredTrue) {
            used_preds_.insert(p);
        }
    }

    bool IsValidPc(u32 pc) const {
        return pc + 8u <= code_.size() && !IsMaxwellSchedWord(pc);
    }

    u32 ComputeBranchTarget(u32 pc, u64 insn) const {
        const i32 rel = static_cast<i32>(ExtractSignedBits<20, 24>(insn));
        const i64 target = static_cast<i64>(pc) + static_cast<i64>(rel) + 8;
        if (target < 0) return 0xFFFFFFFFu;
        return AlignMaxwellPc(static_cast<u32>(target));
    }

    bool BuildCfg() {
        entry_pc_ = AlignMaxwellPc(0);
        if (!IsValidPc(entry_pc_)) return false;

        std::set<u32> block_starts;
        std::vector<u32> worklist;
        auto enqueue = [&](u32 pc) {
            if (!IsValidPc(pc)) return;
            if (block_starts.insert(pc).second) {
                worklist.push_back(pc);
            }
        };
        enqueue(entry_pc_);

        // First pass: discover all reachable PCs and block boundaries
        std::map<u32, DecodedInsn> decoded_by_pc;
        std::set<u32> visited;
        while (!worklist.empty()) {
            u32 pc = worklist.back();
            worklist.pop_back();

            while (IsValidPc(pc) && decoded_by_pc.size() < opts_.max_instructions) {
                if (!visited.insert(pc).second) break;
                const u64 raw = ReadU64LE(code_, pc);
                const MaxwellOpcode op = DecodeMaxwellOpcode(raw);
                const MaxwellPredicate pred = MaxwellPredicate::Decode(raw);
                decoded_by_pc[pc] = DecodedInsn{pc, raw, op, pred};

                const u32 next_pc = StepMaxwellPc(pc);

                if (op == MaxwellOpcode::BRA) {
                    const u32 target = ComputeBranchTarget(pc, raw);
                    enqueue(target);
                    if (!pred.IsAlwaysTrue()) {
                        enqueue(next_pc);
                    }
                    break;
                } else if (op == MaxwellOpcode::SSY || op == MaxwellOpcode::PBK ||
                           op == MaxwellOpcode::PCNT || op == MaxwellOpcode::PEXIT) {
                    const u32 target = ComputeBranchTarget(pc, raw);
                    enqueue(target);
                    uses_ssy_stack_ = true;
                    pc = next_pc;
                } else if (op == MaxwellOpcode::EXIT || op == MaxwellOpcode::RET ||
                           op == MaxwellOpcode::SYNC || op == MaxwellOpcode::BRK ||
                           op == MaxwellOpcode::CONT) {
                    if (!pred.IsAlwaysTrue()) {
                        enqueue(next_pc);
                    }
                    break;
                } else if (op == MaxwellOpcode::JMP) {
                    const u32 target = AlignMaxwellPc(static_cast<u32>(ExtractBits<20, 32>(raw)));
                    enqueue(target);
                    if (!pred.IsAlwaysTrue()) {
                        enqueue(next_pc);
                    }
                    break;
                } else {
                    pc = next_pc;
                }
            }
        }

        // Second pass: slice decoded instructions into BasicBlocks at every block_start
        for (u32 start : block_starts) {
            BasicBlock bb;
            bb.start_pc = start;
            u32 pc = start;
            while (IsValidPc(pc)) {
                auto it = decoded_by_pc.find(pc);
                if (it == decoded_by_pc.end()) break;
                if (pc != start && block_starts.count(pc) > 0) {
                    bb.fallthrough_pc = pc;
                    break;
                }
                const DecodedInsn& insn = it->second;
                bb.insns.push_back(insn);
                ++total_insns_;
                const u32 next_pc = StepMaxwellPc(pc);

                if (insn.op == MaxwellOpcode::BRA || insn.op == MaxwellOpcode::JMP ||
                    insn.op == MaxwellOpcode::EXIT || insn.op == MaxwellOpcode::RET ||
                    insn.op == MaxwellOpcode::SYNC || insn.op == MaxwellOpcode::BRK ||
                    insn.op == MaxwellOpcode::CONT) {
                    bb.ends_with_terminator = insn.pred.IsAlwaysTrue();
                    if (!bb.ends_with_terminator && IsValidPc(next_pc)) {
                        bb.fallthrough_pc = next_pc;
                    }
                    break;
                }
                pc = next_pc;
            }
            if (!bb.insns.empty()) {
                blocks_[start] = std::move(bb);
            }
        }

        // Determine if we need a structured control-flow loop/switch
        uses_control_flow_loop_ = (blocks_.size() > 1) || uses_ssy_stack_;
        if (!uses_control_flow_loop_ && !blocks_.empty()) {
            for (const auto& insn : blocks_.begin()->second.insns) {
                if (insn.op == MaxwellOpcode::BRA || insn.op == MaxwellOpcode::JMP ||
                    insn.op == MaxwellOpcode::SYNC || insn.op == MaxwellOpcode::BRK ||
                    insn.op == MaxwellOpcode::CONT) {
                    uses_control_flow_loop_ = true;
                    break;
                }
            }
        }
        return !blocks_.empty();
    }

    void Analyze() {
        // Seed attributes and color outputs from SPH header when valid
        if (header_.valid) {
            if (opts_.stage == GpuShaderStage::Vertex) {
                for (u32 i = 0; i < 32; ++i) {
                    auto in_m = header_.VtgInputGeneric(i);
                    if (in_m[0] || in_m[1] || in_m[2] || in_m[3]) input_attr_mask_ |= (1u << i);
                    auto out_m = header_.VtgOutputGeneric(i);
                    if (out_m[0] || out_m[1] || out_m[2] || out_m[3]) output_attr_mask_ |= (1u << i);
                }
                if (header_.VtgReadsVertexId()) uses_vertex_id_ = true;
                if (header_.VtgReadsInstanceId()) uses_instance_id_ = true;
            } else if (opts_.stage == GpuShaderStage::Fragment) {
                for (u32 i = 0; i < 32; ++i) {
                    if (header_.PsIsGenericActive(i)) input_attr_mask_ |= (1u << i);
                }
                for (u32 rt = 0; rt < 8; ++rt) {
                    if (header_.PsHasOutputTarget(rt)) {
                        color_output_mask_ |= (1u << rt);
                        for (u32 c = 0; c < 4; ++c) MarkReg(rt * 4u + c);
                    }
                }
            }
        }

        if (opts_.stage == GpuShaderStage::Fragment && color_output_mask_ == 0) {
            color_output_mask_ = 1u;  // Default RT0 (r0..r3)
            MarkReg(0); MarkReg(1); MarkReg(2); MarkReg(3);
        }

        // Scan every instruction for used registers, predicates, cbufs, attributes, textures, memory
        for (const auto& [pc, bb] : blocks_) {
            for (const auto& d : bb.insns) {
                const u64 raw = d.raw;
                MarkPred(d.pred.index);

                if (HasCbufOperand(d.op)) {
                    auto [bank, off] = DecodeCbufOperand(raw);
                    MarkCbuf(bank, off, false);
                }

                const u32 rd = static_cast<u32>(ExtractBits<0, 8>(raw));
                const u32 ra = static_cast<u32>(ExtractBits<8, 8>(raw));
                const u32 rb = static_cast<u32>(ExtractBits<20, 8>(raw));
                const u32 rc = static_cast<u32>(ExtractBits<39, 8>(raw));

                switch (d.op) {
                    case MaxwellOpcode::LDC: {
                        MarkReg(rd);
                        MarkReg(ra);
                        const u32 bank = static_cast<u32>(ExtractBits<36, 5>(raw));
                        const i32 off = static_cast<i32>(ExtractSignedBits<20, 16>(raw));
                        const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                        const bool dynamic = (ra != kRegZero);
                        MarkCbuf(bank, off >= 0 ? static_cast<u32>(off) + (sz == 5 ? 4u : 0u) : 0u, dynamic);
                        if (sz == 5) MarkReg(rd + 1);
                        break;
                    }
                    case MaxwellOpcode::ALD: {
                        const u32 off = static_cast<u32>(ExtractBits<20, 10>(raw));
                        const u32 sz = static_cast<u32>(ExtractBits<47, 2>(raw));
                        const u32 count = sz + 1u;
                        for (u32 e = 0; e < count; ++e) {
                            MarkReg(rd + e);
                            const u32 attr = off / 4u + e;
                            if (attr >= 32 && attr < 160 &&
                                (opts_.stage == GpuShaderStage::Vertex || opts_.stage == GpuShaderStage::Fragment)) {
                                input_attr_mask_ |= (1u << ((attr - 32u) / 4u));
                            } else if (attr == 191 && opts_.stage == GpuShaderStage::Vertex) {
                                uses_vertex_id_ = true;
                            } else if (attr == 190 && opts_.stage == GpuShaderStage::Vertex) {
                                uses_instance_id_ = true;
                            } else if (attr >= 28 && attr <= 31 && opts_.stage == GpuShaderStage::Fragment) {
                                uses_frag_coord_ = true;
                            }
                        }
                        break;
                    }
                    case MaxwellOpcode::AST: {
                        const u32 off = static_cast<u32>(ExtractBits<20, 10>(raw));
                        const u32 sz = static_cast<u32>(ExtractBits<47, 2>(raw));
                        const u32 count = sz + 1u;
                        for (u32 e = 0; e < count; ++e) {
                            MarkReg(rd + e);
                            const u32 attr = off / 4u + e;
                            if (attr >= 32 && attr < 160 && opts_.stage == GpuShaderStage::Vertex) {
                                output_attr_mask_ |= (1u << ((attr - 32u) / 4u));
                            }
                        }
                        break;
                    }
                    case MaxwellOpcode::IPA: {
                        MarkReg(rd);
                        const u32 attr = static_cast<u32>(ExtractBits<30, 8>(raw));
                        const u32 mode = static_cast<u32>(ExtractBits<54, 2>(raw));
                        if (mode == 1) MarkReg(rb);
                        if (opts_.stage == GpuShaderStage::Fragment) {
                            if (attr >= 32 && attr < 160) {
                                input_attr_mask_ |= (1u << ((attr - 32u) / 4u));
                                if (mode == 1) uses_frag_coord_ = true;
                            } else if (attr >= 28 && attr <= 31) {
                                uses_frag_coord_ = true;
                            }
                        }
                        break;
                    }
                    case MaxwellOpcode::S2R: {
                        MarkReg(rd);
                        const u32 sr = static_cast<u32>(ExtractBits<20, 8>(raw));
                        if (sr >= 32 && sr <= 35) uses_tid_ = true;
                        if (sr >= 37 && sr <= 39) uses_ctaid_ = true;
                        if (sr == 0) uses_lane_id_ = true;
                        break;
                    }
                    case MaxwellOpcode::MOV_reg:
                    case MaxwellOpcode::RRO_reg:
                    case MaxwellOpcode::F2I_reg:
                    case MaxwellOpcode::I2F_reg:
                    case MaxwellOpcode::F2F_reg:
                    case MaxwellOpcode::I2I_reg:
                    case MaxwellOpcode::POPC_reg:
                    case MaxwellOpcode::FLO_reg:
                        MarkReg(rd); MarkReg(rb);
                        break;
                    case MaxwellOpcode::MOV_cbuf:
                    case MaxwellOpcode::MOV_imm:
                    case MaxwellOpcode::MOV32I:
                    case MaxwellOpcode::RRO_cbuf:
                    case MaxwellOpcode::RRO_imm:
                    case MaxwellOpcode::F2I_cbuf:
                    case MaxwellOpcode::F2I_imm:
                    case MaxwellOpcode::I2F_cbuf:
                    case MaxwellOpcode::I2F_imm:
                    case MaxwellOpcode::F2F_cbuf:
                    case MaxwellOpcode::F2F_imm:
                    case MaxwellOpcode::I2I_cbuf:
                    case MaxwellOpcode::I2I_imm:
                    case MaxwellOpcode::POPC_cbuf:
                    case MaxwellOpcode::POPC_imm:
                    case MaxwellOpcode::FLO_cbuf:
                    case MaxwellOpcode::FLO_imm:
                        MarkReg(rd);
                        break;
                    case MaxwellOpcode::FADD_reg:
                    case MaxwellOpcode::FMUL_reg:
                    case MaxwellOpcode::IADD_reg:
                    case MaxwellOpcode::ISCADD_reg:
                    case MaxwellOpcode::IMUL_reg:
                    case MaxwellOpcode::LOP_reg:
                    case MaxwellOpcode::SHL_reg:
                    case MaxwellOpcode::SHR_reg:
                    case MaxwellOpcode::LEA_lo_reg:
                        MarkReg(rd); MarkReg(ra); MarkReg(rb);
                        if (d.op == MaxwellOpcode::LOP_reg) MarkPred(static_cast<u32>(ExtractBits<48, 3>(raw)));
                        break;
                    case MaxwellOpcode::BFE_reg:
                    case MaxwellOpcode::BFE_cbuf:
                    case MaxwellOpcode::BFE_imm:
                        MarkReg(rd); MarkReg(ra);
                        if (d.op == MaxwellOpcode::BFE_reg) MarkReg(rb);
                        if (ExtractBits<48, 1>(raw) != 0) uses_bfe_i32_ = true;
                        else uses_bfe_u32_ = true;
                        break;
                    case MaxwellOpcode::BFI_reg:
                    case MaxwellOpcode::BFI_rc:
                    case MaxwellOpcode::BFI_cr:
                    case MaxwellOpcode::BFI_imm:
                        MarkReg(rd); MarkReg(ra); MarkReg(rc);
                        if (d.op == MaxwellOpcode::BFI_reg) MarkReg(rb);
                        uses_bfi_u32_ = true;
                        break;
                    case MaxwellOpcode::PRMT_reg:
                    case MaxwellOpcode::PRMT_rc:
                    case MaxwellOpcode::PRMT_cr:
                    case MaxwellOpcode::PRMT_imm:
                        MarkReg(rd); MarkReg(ra); MarkReg(rc);
                        if (d.op == MaxwellOpcode::PRMT_reg) MarkReg(rb);
                        uses_prmt_ = true;
                        break;
                    case MaxwellOpcode::LOP3_reg:
                    case MaxwellOpcode::LOP3_cbuf:
                    case MaxwellOpcode::LOP3_imm:
                        MarkReg(rd); MarkReg(ra); MarkReg(rc);
                        if (d.op == MaxwellOpcode::LOP3_reg) {
                            MarkReg(rb);
                            MarkPred(static_cast<u32>(ExtractBits<48, 3>(raw)));
                        }
                        uses_lop3_ = true;
                        break;
                    case MaxwellOpcode::SEL_reg:
                    case MaxwellOpcode::SEL_cbuf:
                    case MaxwellOpcode::SEL_imm:
                    case MaxwellOpcode::FMNMX_reg:
                    case MaxwellOpcode::FMNMX_cbuf:
                    case MaxwellOpcode::FMNMX_imm:
                    case MaxwellOpcode::IMNMX_reg:
                    case MaxwellOpcode::IMNMX_cbuf:
                    case MaxwellOpcode::IMNMX_imm:
                    case MaxwellOpcode::FSET_reg:
                    case MaxwellOpcode::FSET_cbuf:
                    case MaxwellOpcode::FSET_imm:
                    case MaxwellOpcode::ISET_reg:
                    case MaxwellOpcode::ISET_cbuf:
                    case MaxwellOpcode::ISET_imm:
                        MarkReg(rd); MarkReg(ra);
                        if (d.op == MaxwellOpcode::SEL_reg || d.op == MaxwellOpcode::FMNMX_reg ||
                            d.op == MaxwellOpcode::IMNMX_reg || d.op == MaxwellOpcode::FSET_reg ||
                            d.op == MaxwellOpcode::ISET_reg) {
                            MarkReg(rb);
                        }
                        MarkPred(static_cast<u32>(ExtractBits<39, 3>(raw)));
                        break;
                    case MaxwellOpcode::FSETP_reg:
                    case MaxwellOpcode::FSETP_cbuf:
                    case MaxwellOpcode::FSETP_imm:
                    case MaxwellOpcode::ISETP_reg:
                    case MaxwellOpcode::ISETP_cbuf:
                    case MaxwellOpcode::ISETP_imm:
                        MarkPred(static_cast<u32>(ExtractBits<0, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<3, 3>(raw)));
                        MarkReg(ra);
                        if (d.op == MaxwellOpcode::FSETP_reg || d.op == MaxwellOpcode::ISETP_reg) MarkReg(rb);
                        MarkPred(static_cast<u32>(ExtractBits<39, 3>(raw)));
                        break;
                    case MaxwellOpcode::PSETP:
                        MarkPred(static_cast<u32>(ExtractBits<0, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<3, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<12, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<29, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<39, 3>(raw)));
                        break;
                    case MaxwellOpcode::PSET:
                        MarkReg(rd);
                        MarkPred(static_cast<u32>(ExtractBits<12, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<29, 3>(raw)));
                        MarkPred(static_cast<u32>(ExtractBits<39, 3>(raw)));
                        break;
                    case MaxwellOpcode::P2R_reg:
                    case MaxwellOpcode::P2R_cbuf:
                    case MaxwellOpcode::P2R_imm:
                        MarkReg(rd); MarkReg(ra);
                        if (d.op == MaxwellOpcode::P2R_reg) MarkReg(rb);
                        for (u32 p = 0; p < 7; ++p) MarkPred(p);
                        if (ExtractBits<40, 1>(raw) != 0) uses_cc_flags_ = true;
                        break;
                    case MaxwellOpcode::R2P_reg:
                    case MaxwellOpcode::R2P_cbuf:
                    case MaxwellOpcode::R2P_imm:
                        MarkReg(ra);
                        if (d.op == MaxwellOpcode::R2P_reg) MarkReg(rb);
                        for (u32 p = 0; p < 7; ++p) MarkPred(p);
                        if (ExtractBits<40, 1>(raw) != 0) uses_cc_flags_ = true;
                        break;
                    case MaxwellOpcode::FFMA_reg:
                    case MaxwellOpcode::FFMA_rc:
                    case MaxwellOpcode::FFMA_cr:
                    case MaxwellOpcode::FFMA_imm:
                    case MaxwellOpcode::IADD3_reg:
                    case MaxwellOpcode::IADD3_cbuf:
                    case MaxwellOpcode::IADD3_imm:
                    case MaxwellOpcode::IMAD_reg:
                    case MaxwellOpcode::IMAD_rc:
                    case MaxwellOpcode::IMAD_cr:
                    case MaxwellOpcode::IMAD_imm:
                    case MaxwellOpcode::XMAD_reg:
                    case MaxwellOpcode::XMAD_rc:
                    case MaxwellOpcode::XMAD_cr:
                    case MaxwellOpcode::XMAD_imm:
                    case MaxwellOpcode::SHF_l_reg:
                    case MaxwellOpcode::SHF_l_imm:
                    case MaxwellOpcode::SHF_r_reg:
                    case MaxwellOpcode::SHF_r_imm:
                    case MaxwellOpcode::LEA_hi_reg:
                    case MaxwellOpcode::LEA_hi_cbuf:
                        MarkReg(rd); MarkReg(ra); MarkReg(rc);
                        if (d.op == MaxwellOpcode::FFMA_reg || d.op == MaxwellOpcode::IADD3_reg ||
                            d.op == MaxwellOpcode::IMAD_reg || d.op == MaxwellOpcode::XMAD_reg ||
                            d.op == MaxwellOpcode::SHF_l_reg || d.op == MaxwellOpcode::SHF_r_reg ||
                            d.op == MaxwellOpcode::LEA_hi_reg) {
                            MarkReg(rb);
                        }
                        break;
                    case MaxwellOpcode::TEX:
                    case MaxwellOpcode::TEX_b:
                    case MaxwellOpcode::TLD:
                    case MaxwellOpcode::TLD_b:
                    case MaxwellOpcode::TLD4:
                    case MaxwellOpcode::TLD4_b: {
                        const bool is_b = (d.op == MaxwellOpcode::TEX_b || d.op == MaxwellOpcode::TLD_b || d.op == MaxwellOpcode::TLD4_b);
                        const u32 cbuf_off = is_b ? 0u : static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                        const WgslTextureDim dim = MapMaxwellTexType(static_cast<u32>(ExtractBits<28, 3>(raw)));
                        const bool is_dc = (d.op != MaxwellOpcode::TLD && d.op != MaxwellOpcode::TLD_b) &&
                                           (ExtractBits<50, 1>(raw) != 0);
                        RegisterTexture(cbuf_off, dim, is_dc, is_b);
                        const u32 mask = static_cast<u32>(ExtractBits<31, 4>(raw));
                        u32 out_r = rd;
                        for (u32 c = 0; c < 4; ++c) {
                            if ((mask >> c) & 1u) MarkReg(out_r++);
                        }
                        for (u32 c = 0; c < 4; ++c) MarkReg(ra + c);
                        for (u32 c = 0; c < 2; ++c) MarkReg(rb + c);
                        break;
                    }
                    case MaxwellOpcode::TEXS:
                    case MaxwellOpcode::TLDS:
                    case MaxwellOpcode::TLD4S: {
                        const u32 cbuf_off = static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                        const u32 enc = static_cast<u32>(ExtractBits<53, 4>(raw));
                        WgslTextureDim dim = WgslTextureDim::Tex2D;
                        bool is_dc = false;
                        if (d.op == MaxwellOpcode::TEXS) {
                            if (enc == 0) dim = WgslTextureDim::Tex1D;
                            else if (enc >= 4 && enc <= 6) is_dc = true;
                            else if (enc == 7 || enc == 8 || enc == 9) dim = WgslTextureDim::Tex2DArray;
                            else if (enc == 10 || enc == 11) dim = WgslTextureDim::Tex3D;
                            else if (enc >= 12) dim = WgslTextureDim::TexCube;
                        } else if (d.op == MaxwellOpcode::TLDS) {
                            dim = TldsDim(enc);
                        }
                        RegisterTexture(cbuf_off, dim, is_dc, false);
                        const u32 rd_b = static_cast<u32>(ExtractBits<28, 8>(raw));
                        MarkReg(rd); MarkReg(rd + 1);
                        MarkReg(rd_b); MarkReg(rd_b + 1);
                        MarkReg(ra); MarkReg(ra + 1);
                        MarkReg(rb); MarkReg(rb + 1);
                        break;
                    }
                    case MaxwellOpcode::TXQ:
                    case MaxwellOpcode::TXQ_b: {
                        const bool is_b = (d.op == MaxwellOpcode::TXQ_b);
                        const u32 cbuf_off = is_b ? 0u : static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                        RegisterTexture(cbuf_off, WgslTextureDim::Tex2D, false, is_b);
                        const u32 mask = static_cast<u32>(ExtractBits<31, 4>(raw));
                        u32 out_r = rd;
                        for (u32 c = 0; c < 4; ++c) {
                            if ((mask >> c) & 1u) MarkReg(out_r++);
                        }
                        MarkReg(ra); MarkReg(ra + 1);
                        break;
                    }
                    case MaxwellOpcode::LDG:
                    case MaxwellOpcode::STG: {
                        used_ssbo_mask_ |= 1u;
                        MarkReg(ra); MarkReg(ra + 1);
                        const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                        const u32 words = (sz == 6 || sz == 7) ? 4u : (sz == 5 ? 2u : 1u);
                        for (u32 w = 0; w < words; ++w) MarkReg(rd + w);
                        break;
                    }
                    case MaxwellOpcode::LDL:
                    case MaxwellOpcode::STL: {
                        uses_local_mem_ = true;
                        MarkReg(ra);
                        const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                        const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                        for (u32 w = 0; w < words; ++w) MarkReg(rd + w);
                        break;
                    }
                    case MaxwellOpcode::LDS:
                    case MaxwellOpcode::STS: {
                        uses_shared_mem_ = true;
                        MarkReg(ra);
                        const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                        const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                        for (u32 w = 0; w < words; ++w) MarkReg(rd + w);
                        break;
                    }
                    case MaxwellOpcode::NOP:
                    case MaxwellOpcode::DEPBAR:
                    case MaxwellOpcode::MEMBAR:
                    case MaxwellOpcode::BAR:
                    case MaxwellOpcode::BRA:
                    case MaxwellOpcode::JMP:
                    case MaxwellOpcode::EXIT:
                    case MaxwellOpcode::RET:
                    case MaxwellOpcode::KIL:
                    case MaxwellOpcode::SSY:
                    case MaxwellOpcode::PBK:
                    case MaxwellOpcode::PCNT:
                    case MaxwellOpcode::PEXIT:
                    case MaxwellOpcode::SYNC:
                    case MaxwellOpcode::BRK:
                    case MaxwellOpcode::CONT:
                        break;
                    default: {
                        MarkReg(rd);
                        MarkReg(ra);
                        break;
                    }
                }

                // Check for .CC / .X on integer ops
                if (d.op == MaxwellOpcode::IADD_reg || d.op == MaxwellOpcode::IADD_cbuf ||
                    d.op == MaxwellOpcode::IADD_imm || d.op == MaxwellOpcode::IADD32I ||
                    d.op == MaxwellOpcode::IADD3_reg || d.op == MaxwellOpcode::IADD3_cbuf ||
                    d.op == MaxwellOpcode::IADD3_imm || d.op == MaxwellOpcode::ISCADD_reg ||
                    d.op == MaxwellOpcode::ISCADD_cbuf || d.op == MaxwellOpcode::ISCADD_imm ||
                    d.op == MaxwellOpcode::ISCADD32I) {
                    const bool cc = (d.op == MaxwellOpcode::IADD32I || d.op == MaxwellOpcode::ISCADD32I)
                                        ? (ExtractBits<52, 1>(raw) != 0)
                                        : (ExtractBits<47, 1>(raw) != 0);
                    if (cc) uses_cc_flags_ = true;
                }
            }
        }
    }

    std::string RegU32(u32 r) const {
        if (r >= kRegZero) return "0u";
        return "r" + std::to_string(r);
    }

    std::string RegF32(u32 r) const {
        if (r >= kRegZero) return "0.0";
        return "bitcast<f32>(r" + std::to_string(r) + ")";
    }

    std::string PredExpr(u32 p, bool neg = false) const {
        if (p >= kPredTrue) return neg ? "false" : "true";
        return (neg ? "!p" : "p") + std::to_string(p);
    }

    std::string CbufU32Expr(u32 bank, u32 byte_off) const {
        bank &= 0xFu;
        const u32 vec_idx = byte_off / 16u;
        const u32 comp = (byte_off / 4u) & 3u;
        return "cbuf" + std::to_string(bank) + "[" + std::to_string(vec_idx) + "u][" + std::to_string(comp) + "u]";
    }

    std::string CbufF32Expr(u32 bank, u32 byte_off) const {
        return "bitcast<f32>(" + CbufU32Expr(bank, byte_off) + ")";
    }

    std::string ApplyFloatMods(const std::string& expr, bool is_abs, bool is_neg) const {
        std::string r = expr;
        if (is_abs) r = "abs(" + r + ")";
        if (is_neg) r = "(-(" + r + "))";
        return r;
    }

    std::string ApplySat(const std::string& expr, bool sat) const {
        return sat ? ("clamp(" + expr + ", 0.0, 1.0)") : expr;
    }

    std::string EmitPredCombine(const std::string& a, const std::string& b, u32 bop) const {
        switch (bop & 3u) {
            case 0: return "(" + a + " && " + b + ")";
            case 1: return "(" + a + " || " + b + ")";
            case 2: return "(" + a + " != " + b + ")";
            default: return a;
        }
    }

    std::string EmitFpCompare(const std::string& a, const std::string& b, u32 cmp_op) const {
        // Maxwell FPCompareOp:
        // 0=F, 1=LT, 2=EQ, 3=LE, 4=GT, 5=NE, 6=GE, 7=NUM, 8=NAN,
        // 9=LTU, 10=EQU, 11=LEU, 12=GTU, 13=NEU, 14=GEU, 15=T
        switch (cmp_op & 15u) {
            case 0: return "false";
            case 1: return "(" + a + " < " + b + ")";
            case 2: return "(" + a + " == " + b + ")";
            case 3: return "(" + a + " <= " + b + ")";
            case 4: return "(" + a + " > " + b + ")";
            case 5: return "(" + a + " != " + b + ")";
            case 6: return "(" + a + " >= " + b + ")";
            case 7: return "((" + a + " == " + a + ") && (" + b + " == " + b + "))";
            case 8: return "((" + a + " != " + a + ") || (" + b + " != " + b + "))";
            case 9: return "!(" + a + " >= " + b + ")";
            case 10: return "((" + a + " == " + b + ") || (" + a + " != " + a + ") || (" + b + " != " + b + "))";
            case 11: return "!(" + a + " > " + b + ")";
            case 12: return "!(" + a + " <= " + b + ")";
            case 13: return "(" + a + " != " + b + ")";
            case 14: return "!(" + a + " < " + b + ")";
            case 15: return "true";
            default: return "false";
        }
    }

    std::string EmitIntCompare(const std::string& a, const std::string& b, u32 cmp_op, bool is_signed) const {
        const std::string lhs = is_signed ? ("bitcast<i32>(" + a + ")") : a;
        const std::string rhs = is_signed ? ("bitcast<i32>(" + b + ")") : b;
        switch (cmp_op & 7u) {
            case 0: return "false";
            case 1: return "(" + lhs + " < " + rhs + ")";
            case 2: return "(" + lhs + " == " + rhs + ")";
            case 3: return "(" + lhs + " <= " + rhs + ")";
            case 4: return "(" + lhs + " > " + rhs + ")";
            case 5: return "(" + lhs + " != " + rhs + ")";
            case 6: return "(" + lhs + " >= " + rhs + ")";
            case 7: return "true";
            default: return "false";
        }
    }

    void EmitRegWriteU32(std::ostringstream& os, const std::string& ind, u32 rd, const std::string& expr) const {
        if (rd < kRegZero) {
            os << ind << "r" << rd << " = " << expr << ";\n";
        }
    }

    void EmitRegWriteF32(std::ostringstream& os, const std::string& ind, u32 rd, const std::string& expr) const {
        if (rd < kRegZero) {
            os << ind << "r" << rd << " = bitcast<u32>(f32(" << expr << "));\n";
        }
    }

    void EmitPredWrite(std::ostringstream& os, const std::string& ind, u32 pd, const std::string& expr) const {
        if (pd < kPredTrue) {
            os << ind << "p" << pd << " = " << expr << ";\n";
        }
    }

    void EmitEpilogue(std::ostringstream& os, const std::string& ind) const {
        if (opts_.stage == GpuShaderStage::Vertex) {
            if (opts_.flip_y) {
                os << ind << "out.position.y = -out.position.y;\n";
            }
            if (opts_.depth_minus_one_to_one) {
                os << ind << "out.position.z = out.position.z * 0.5 + out.position.w * 0.5;\n";
            }
            os << ind << "return out;\n";
        } else if (opts_.stage == GpuShaderStage::Fragment) {
            os << ind << "var out: FragmentOut;\n";
            for (u32 rt = 0; rt < 8; ++rt) {
                if ((color_output_mask_ >> rt) & 1u) {
                    const u32 base = rt * 4u;
                    os << ind << "out.color" << rt << " = vec4<f32>("
                       << RegF32(base) << ", " << RegF32(base + 1) << ", "
                       << RegF32(base + 2) << ", " << RegF32(base + 3) << ");\n";
                }
            }
            os << ind << "return out;\n";
        } else {
            os << ind << "return;\n";
        }
    }

    void EmitInstruction(std::ostringstream& os, const DecodedInsn& d, const std::string& base_ind) {
        if (d.pred.IsAlwaysFalse()) {
            return;
        }
        const bool predicated = !d.pred.IsAlwaysTrue();
        std::string ind = base_ind;
        if (predicated) {
            os << base_ind << "if (" << PredExpr(d.pred.index, d.pred.negated) << ") {\n";
            ind += "    ";
        }

        const u64 raw = d.raw;
        const u32 rd = static_cast<u32>(ExtractBits<0, 8>(raw));
        const u32 ra = static_cast<u32>(ExtractBits<8, 8>(raw));
        const u32 rb = static_cast<u32>(ExtractBits<20, 8>(raw));
        const u32 rc = static_cast<u32>(ExtractBits<39, 8>(raw));

        auto src_b_u32 = [&](MaxwellOpcode op) -> std::string {
            if (HasCbufOperand(op)) {
                auto [bank, off] = DecodeCbufOperand(raw);
                return CbufU32Expr(bank, off);
            }
            switch (op) {
                case MaxwellOpcode::MOV_imm:
                case MaxwellOpcode::SEL_imm:
                case MaxwellOpcode::IADD_imm:
                case MaxwellOpcode::IADD3_imm:
                case MaxwellOpcode::ISCADD_imm:
                case MaxwellOpcode::IMUL_imm:
                case MaxwellOpcode::IMAD_imm:
                case MaxwellOpcode::XMAD_imm:
                case MaxwellOpcode::IMNMX_imm:
                case MaxwellOpcode::ISETP_imm:
                case MaxwellOpcode::ISET_imm:
                case MaxwellOpcode::LOP_imm:
                case MaxwellOpcode::LOP3_imm:
                case MaxwellOpcode::SHL_imm:
                case MaxwellOpcode::SHR_imm:
                case MaxwellOpcode::SHF_l_imm:
                case MaxwellOpcode::SHF_r_imm:
                case MaxwellOpcode::BFE_imm:
                case MaxwellOpcode::BFI_imm:
                case MaxwellOpcode::POPC_imm:
                case MaxwellOpcode::FLO_imm:
                case MaxwellOpcode::LEA_lo_imm:
                case MaxwellOpcode::I2I_imm:
                case MaxwellOpcode::I2F_imm:
                case MaxwellOpcode::PRMT_imm:
                case MaxwellOpcode::P2R_imm:
                case MaxwellOpcode::R2P_imm:
                    return HexU32(DecodeImm20U32(raw));
                case MaxwellOpcode::MOV32I:
                case MaxwellOpcode::IADD32I:
                case MaxwellOpcode::ISCADD32I:
                case MaxwellOpcode::IMUL32I:
                case MaxwellOpcode::IMAD32I:
                case MaxwellOpcode::LOP32I:
                    return HexU32(DecodeImm32U32(raw));
                default:
                    return RegU32(rb);
            }
        };

        auto src_b_f32 = [&](MaxwellOpcode op) -> std::string {
            if (HasCbufOperand(op)) {
                auto [bank, off] = DecodeCbufOperand(raw);
                return CbufF32Expr(bank, off);
            }
            switch (op) {
                case MaxwellOpcode::FADD_imm:
                case MaxwellOpcode::FMUL_imm:
                case MaxwellOpcode::FFMA_imm:
                case MaxwellOpcode::FMNMX_imm:
                case MaxwellOpcode::FSETP_imm:
                case MaxwellOpcode::FSET_imm:
                case MaxwellOpcode::RRO_imm:
                case MaxwellOpcode::F2I_imm:
                case MaxwellOpcode::F2F_imm:
                    return FloatConst(DecodeFloatImm20Bits(raw));
                case MaxwellOpcode::FADD32I:
                case MaxwellOpcode::FMUL32I:
                case MaxwellOpcode::FFMA32I:
                    return FloatConst(DecodeImm32U32(raw));
                default:
                    return RegF32(rb);
            }
        };

        switch (d.op) {
            case MaxwellOpcode::NOP:
            case MaxwellOpcode::DEPBAR:
            case MaxwellOpcode::MEMBAR:
                break;

            case MaxwellOpcode::BAR:
                if (opts_.stage == GpuShaderStage::Compute) {
                    os << ind << "workgroupBarrier();\n";
                }
                break;

            case MaxwellOpcode::EXIT:
            case MaxwellOpcode::RET:
                EmitEpilogue(os, ind);
                break;

            case MaxwellOpcode::KIL:
                if (opts_.stage == GpuShaderStage::Fragment) {
                    os << ind << "discard;\n";
                }
                break;

            case MaxwellOpcode::BRA: {
                const u32 target = ComputeBranchTarget(d.pc, raw);
                os << ind << "pc = " << target << "u;\n";
                os << ind << "continue;\n";
                break;
            }
            case MaxwellOpcode::JMP: {
                const u32 target = AlignMaxwellPc(static_cast<u32>(ExtractBits<20, 32>(raw)));
                os << ind << "pc = " << target << "u;\n";
                os << ind << "continue;\n";
                break;
            }
            case MaxwellOpcode::SSY:
            case MaxwellOpcode::PBK:
            case MaxwellOpcode::PCNT: {
                const u32 target = ComputeBranchTarget(d.pc, raw);
                os << ind << "ssy_stack[ssy_sp & 7u] = " << target << "u; ssy_sp = ssy_sp + 1u;\n";
                break;
            }
            case MaxwellOpcode::SYNC:
            case MaxwellOpcode::BRK:
            case MaxwellOpcode::CONT: {
                os << ind << "if (ssy_sp > 0u) { ssy_sp = ssy_sp - 1u; pc = ssy_stack[ssy_sp & 7u]; continue; }\n";
                break;
            }

            // ---- Moves & Special Regs ----
            case MaxwellOpcode::MOV_reg:
            case MaxwellOpcode::MOV_cbuf:
            case MaxwellOpcode::MOV_imm:
            case MaxwellOpcode::MOV32I: {
                EmitRegWriteU32(os, ind, rd, src_b_u32(d.op));
                break;
            }

            case MaxwellOpcode::SEL_reg:
            case MaxwellOpcode::SEL_cbuf:
            case MaxwellOpcode::SEL_imm: {
                const u32 pred_idx = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_pred = ExtractBits<42, 1>(raw) != 0;
                const std::string a = RegU32(ra);
                const std::string b = src_b_u32(d.op);
                const std::string cond = PredExpr(pred_idx, neg_pred);
                // WGSL select(false_val, true_val, cond)
                EmitRegWriteU32(os, ind, rd, "select(" + b + ", " + a + ", " + cond + ")");
                break;
            }

            case MaxwellOpcode::S2R: {
                const u32 sr = static_cast<u32>(ExtractBits<20, 8>(raw));
                std::string expr = "0u";
                switch (sr) {
                    case 0: expr = uses_lane_id_ ? "0u" : "0u"; break;  // SR_LANEID
                    case 18: expr = "bitcast<u32>(1.0)"; break;          // SR_Y_DIRECTION
                    case 30:
                    case 31: expr = "bitcast<u32>(1.0)"; break;          // WSCALEFACTOR
                    case 32: // SR_TID packed
                        expr = opts_.stage == GpuShaderStage::Compute
                                   ? "(tid.x | (tid.y << 16u) | (tid.z << 26u))"
                                   : "0u";
                        break;
                    case 33: expr = opts_.stage == GpuShaderStage::Compute ? "tid.x" : "0u"; break;
                    case 34: expr = opts_.stage == GpuShaderStage::Compute ? "tid.y" : "0u"; break;
                    case 35: expr = opts_.stage == GpuShaderStage::Compute ? "tid.z" : "0u"; break;
                    case 37: expr = opts_.stage == GpuShaderStage::Compute ? "ctaid.x" : "0u"; break;
                    case 38: expr = opts_.stage == GpuShaderStage::Compute ? "ctaid.y" : "0u"; break;
                    case 39: expr = opts_.stage == GpuShaderStage::Compute ? "ctaid.z" : "0u"; break;
                    default: expr = "0u"; break;
                }
                EmitRegWriteU32(os, ind, rd, expr);
                break;
            }

            case MaxwellOpcode::PRMT_reg:
            case MaxwellOpcode::PRMT_rc:
            case MaxwellOpcode::PRMT_cr:
            case MaxwellOpcode::PRMT_imm: {
                const u32 pmode = static_cast<u32>(ExtractBits<48, 3>(raw));
                std::string sel_expr;
                std::string src_c;
                if (d.op == MaxwellOpcode::PRMT_rc) {
                    sel_expr = RegU32(rc);
                    auto [bank, off] = DecodeCbufOperand(raw);
                    src_c = CbufU32Expr(bank, off);
                } else {
                    sel_expr = src_b_u32(d.op);
                    src_c = RegU32(rc);
                }
                EmitRegWriteU32(os, ind, rd,
                                "prmt_u32(" + RegU32(ra) + ", " + src_c + ", " + sel_expr + ", " + std::to_string(pmode) + "u)");
                break;
            }

            // ---- Predicate ops ----
            case MaxwellOpcode::PSETP: {
                const u32 dst_b = static_cast<u32>(ExtractBits<0, 3>(raw));
                const u32 dst_a = static_cast<u32>(ExtractBits<3, 3>(raw));
                const u32 pa = static_cast<u32>(ExtractBits<12, 3>(raw));
                const bool neg_pa = ExtractBits<15, 1>(raw) != 0;
                const u32 bop1 = static_cast<u32>(ExtractBits<24, 2>(raw));
                const u32 pb = static_cast<u32>(ExtractBits<29, 3>(raw));
                const bool neg_pb = ExtractBits<32, 1>(raw) != 0;
                const u32 pc_p = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_pc = ExtractBits<42, 1>(raw) != 0;
                const u32 bop2 = static_cast<u32>(ExtractBits<45, 2>(raw));

                const std::string va = PredExpr(pa, neg_pa);
                const std::string vb = PredExpr(pb, neg_pb);
                const std::string vc = PredExpr(pc_p, neg_pc);
                const std::string res_a = EmitPredCombine(EmitPredCombine(va, vb, bop1), vc, bop2);
                const std::string res_b = EmitPredCombine(EmitPredCombine("!(" + va + ")", vb, bop1), vc, bop2);
                os << ind << "{ let psetp_a: bool = " << res_a << "; let psetp_b: bool = " << res_b << ";\n";
                EmitPredWrite(os, ind + "  ", dst_a, "psetp_a");
                EmitPredWrite(os, ind + "  ", dst_b, "psetp_b");
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::PSET: {
                const u32 pa = static_cast<u32>(ExtractBits<12, 3>(raw));
                const bool neg_pa = ExtractBits<15, 1>(raw) != 0;
                const u32 bop1 = static_cast<u32>(ExtractBits<24, 2>(raw));
                const u32 pb = static_cast<u32>(ExtractBits<29, 3>(raw));
                const bool neg_pb = ExtractBits<32, 1>(raw) != 0;
                const u32 pc_p = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_pc = ExtractBits<42, 1>(raw) != 0;
                const u32 bop2 = static_cast<u32>(ExtractBits<45, 2>(raw));
                const bool bf = ExtractBits<44, 1>(raw) != 0;
                const std::string cond = EmitPredCombine(
                    EmitPredCombine(PredExpr(pa, neg_pa), PredExpr(pb, neg_pb), bop1),
                    PredExpr(pc_p, neg_pc), bop2);
                EmitRegWriteU32(os, ind, rd, std::string("select(0u, ") + (bf ? "0x3f800000u" : "0xffffffffu") + ", " + cond + ")");
                break;
            }
            case MaxwellOpcode::P2R_reg:
            case MaxwellOpcode::P2R_cbuf:
            case MaxwellOpcode::P2R_imm: {
                const u32 mode = static_cast<u32>(ExtractBits<40, 1>(raw));
                const u32 byte_sel = static_cast<u32>(ExtractBits<41, 2>(raw));
                const u32 off = byte_sel * 8u;
                const std::string mask = src_b_u32(d.op);
                os << ind << "{ var p2r_v: u32 = " << RegU32(ra) << " & ~((" << mask << ") << " << off << "u);\n";
                if (mode == 0) {
                    for (u32 p = 0; p < 7; ++p) {
                        os << ind << "  if (p" << p << " && (((" << mask << ") >> " << p << "u) & 1u) != 0u) { p2r_v = p2r_v | " << (1u << (p + off)) << "u; }\n";
                    }
                } else {
                    const char* cc_names[4] = {"cc_z", "cc_s", "cc_c", "cc_o"};
                    for (u32 c = 0; c < 4; ++c) {
                        os << ind << "  if (" << cc_names[c] << " && (((" << mask << ") >> " << c << "u) & 1u) != 0u) { p2r_v = p2r_v | " << (1u << (c + off)) << "u; }\n";
                    }
                }
                if (rd < kRegZero) {
                    os << ind << "  r" << rd << " = p2r_v;\n";
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::R2P_reg:
            case MaxwellOpcode::R2P_cbuf:
            case MaxwellOpcode::R2P_imm: {
                const u32 mode = static_cast<u32>(ExtractBits<40, 1>(raw));
                const u32 byte_sel = static_cast<u32>(ExtractBits<41, 2>(raw));
                const u32 off = byte_sel * 8u;
                const std::string mask = src_b_u32(d.op);
                os << ind << "{ let r2p_src: u32 = " << RegU32(ra) << "; let r2p_m: u32 = " << mask << ";\n";
                if (mode == 0) {
                    for (u32 p = 0; p < 7; ++p) {
                        os << ind << "  if (((r2p_m >> " << p << "u) & 1u) != 0u) { p" << p
                           << " = (((r2p_src >> " << (off + p) << "u) & 1u) != 0u); }\n";
                    }
                } else {
                    const char* cc_names[4] = {"cc_z", "cc_s", "cc_c", "cc_o"};
                    for (u32 c = 0; c < 4; ++c) {
                        os << ind << "  if (((r2p_m >> " << c << "u) & 1u) != 0u) { " << cc_names[c]
                           << " = (((r2p_src >> " << (off + c) << "u) & 1u) != 0u); }\n";
                    }
                }
                os << ind << "}\n";
                break;
            }

            // ---- Constant & Attribute I/O ----
            case MaxwellOpcode::LDC: {
                const u32 bank = static_cast<u32>(ExtractBits<36, 5>(raw)) & 0xFu;
                const i32 imm_off = static_cast<i32>(ExtractSignedBits<20, 16>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const u32 max_vecs = cbuf_dynamic_indexed_[bank] ? 4096u
                                                                 : std::max(1u, (cbuf_max_byte_offset_[bank] + 15u) / 16u);
                auto emit_ldc_word = [&](u32 extra_bytes) -> std::string {
                    if (ra == kRegZero) {
                        const u32 byte_off = static_cast<u32>(std::max(0, imm_off)) + extra_bytes;
                        return CbufU32Expr(bank, byte_off);
                    }
                    const std::string addr = "(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(imm_off) + extra_bytes) + ")";
                    return "cbuf" + std::to_string(bank) + "[min(" + addr + " >> 4u, " + std::to_string(max_vecs - 1u) + "u)][(" + addr + " >> 2u) & 3u]";
                };

                if (sz == 5) {  // B64
                    EmitRegWriteU32(os, ind, rd, emit_ldc_word(0));
                    EmitRegWriteU32(os, ind, rd + 1, emit_ldc_word(4));
                } else if (sz == 0) {  // U8
                    EmitRegWriteU32(os, ind, rd, "(" + emit_ldc_word(0) + " & 0xFFu)");
                } else if (sz == 1) {  // S8
                    EmitRegWriteU32(os, ind, rd, "bitcast<u32>((bitcast<i32>(" + emit_ldc_word(0) + ") << 24u) >> 24u)");
                } else if (sz == 2) {  // U16
                    EmitRegWriteU32(os, ind, rd, "(" + emit_ldc_word(0) + " & 0xFFFFu)");
                } else if (sz == 3) {  // S16
                    EmitRegWriteU32(os, ind, rd, "bitcast<u32>((bitcast<i32>(" + emit_ldc_word(0) + ") << 16u) >> 16u)");
                } else {  // B32
                    EmitRegWriteU32(os, ind, rd, emit_ldc_word(0));
                }
                break;
            }

            case MaxwellOpcode::ALD: {
                const u32 off = static_cast<u32>(ExtractBits<20, 10>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<47, 2>(raw));
                const u32 count = sz + 1u;
                for (u32 e = 0; e < count; ++e) {
                    const u32 attr = off / 4u + e;
                    if (attr >= 32 && attr < 160 && opts_.stage == GpuShaderStage::Vertex) {
                        const u32 loc = (attr - 32u) / 4u;
                        const u32 comp = (attr - 32u) % 4u;
                        EmitRegWriteF32(os, ind, rd + e, "in.attr" + std::to_string(loc) + "." + CompChar(comp));
                    } else if (attr >= 32 && attr < 160 && opts_.stage == GpuShaderStage::Fragment) {
                        const u32 loc = (attr - 32u) / 4u;
                        const u32 comp = (attr - 32u) % 4u;
                        EmitRegWriteF32(os, ind, rd + e, "in.v" + std::to_string(loc) + "." + CompChar(comp));
                    } else if (attr == 191 && opts_.stage == GpuShaderStage::Vertex) {
                        EmitRegWriteU32(os, ind, rd + e, "in.vertex_id");
                    } else if (attr == 190 && opts_.stage == GpuShaderStage::Vertex) {
                        EmitRegWriteU32(os, ind, rd + e, "in.instance_id");
                    } else if (attr >= 28 && attr <= 31 && opts_.stage == GpuShaderStage::Fragment) {
                        EmitRegWriteF32(os, ind, rd + e, "in.frag_coord." + CompChar(attr - 28u));
                    } else {
                        EmitRegWriteU32(os, ind, rd + e, "0u");
                    }
                }
                break;
            }

            case MaxwellOpcode::AST: {
                const u32 off = static_cast<u32>(ExtractBits<20, 10>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<47, 2>(raw));
                const u32 count = sz + 1u;
                for (u32 e = 0; e < count; ++e) {
                    const u32 attr = off / 4u + e;
                    if (opts_.stage == GpuShaderStage::Vertex) {
                        if (attr >= 28 && attr <= 31) {
                            os << ind << "out.position." << CompChar(attr - 28u) << " = " << RegF32(rd + e) << ";\n";
                        } else if (attr >= 32 && attr < 160) {
                            const u32 loc = (attr - 32u) / 4u;
                            const u32 comp = (attr - 32u) % 4u;
                            os << ind << "out.v" << loc << "." << CompChar(comp) << " = " << RegF32(rd + e) << ";\n";
                        }
                    }
                }
                break;
            }

            case MaxwellOpcode::IPA: {
                const u32 attr = static_cast<u32>(ExtractBits<30, 8>(raw));
                const bool sat = ExtractBits<51, 1>(raw) != 0;
                const u32 interp_mode = static_cast<u32>(ExtractBits<54, 2>(raw));
                std::string val = "0.0";
                if (opts_.stage == GpuShaderStage::Fragment) {
                    if (attr >= 28 && attr <= 31) {
                        val = "in.frag_coord." + CompChar(attr - 28u);
                    } else if (attr >= 32 && attr < 160) {
                        const u32 loc = (attr - 32u) / 4u;
                        const u32 comp = (attr - 32u) % 4u;
                        val = "in.v" + std::to_string(loc) + "." + CompChar(comp);
                        if (header_.valid) {
                            const auto imap = header_.PsGenericInputMap(loc);
                            if (imap[comp] == PixelImap::Perspective && interp_mode == 1) {
                                val = "(" + val + " * in.frag_coord.w)";
                            }
                        } else if (interp_mode == 1) {
                            val = "(" + val + " * in.frag_coord.w)";
                        }
                    }
                    if (interp_mode == 1) {
                        val = "(" + val + " * " + RegF32(rb) + ")";
                    }
                }
                EmitRegWriteF32(os, ind, rd, ApplySat(val, sat));
                break;
            }

            // ---- Float ALU ----
            case MaxwellOpcode::FADD_reg:
            case MaxwellOpcode::FADD_cbuf:
            case MaxwellOpcode::FADD_imm: {
                const bool neg_b = ExtractBits<45, 1>(raw) != 0;
                const bool abs_a = ExtractBits<46, 1>(raw) != 0;
                const bool neg_a = ExtractBits<48, 1>(raw) != 0;
                const bool abs_b = ExtractBits<49, 1>(raw) != 0;
                const bool sat = ExtractBits<50, 1>(raw) != 0;
                const std::string a = ApplyFloatMods(RegF32(ra), abs_a, neg_a);
                const std::string b = ApplyFloatMods(src_b_f32(d.op), abs_b, neg_b);
                EmitRegWriteF32(os, ind, rd, ApplySat("(" + a + " + " + b + ")", sat));
                break;
            }
            case MaxwellOpcode::FADD32I: {
                const bool neg_b = ExtractBits<53, 1>(raw) != 0;
                const bool abs_a = ExtractBits<54, 1>(raw) != 0;
                const bool neg_a = ExtractBits<56, 1>(raw) != 0;
                const bool abs_b = ExtractBits<57, 1>(raw) != 0;
                const std::string a = ApplyFloatMods(RegF32(ra), abs_a, neg_a);
                const std::string b = ApplyFloatMods(src_b_f32(d.op), abs_b, neg_b);
                EmitRegWriteF32(os, ind, rd, "(" + a + " + " + b + ")");
                break;
            }
            case MaxwellOpcode::FMUL_reg:
            case MaxwellOpcode::FMUL_cbuf:
            case MaxwellOpcode::FMUL_imm: {
                const bool neg_b = ExtractBits<48, 1>(raw) != 0;
                const bool sat = ExtractBits<50, 1>(raw) != 0;
                const u32 scale = static_cast<u32>(ExtractBits<41, 3>(raw));
                static constexpr const char* kScaleStr[8] = {"", " * 0.5", " * 0.25", " * 0.125", " * 8.0", " * 4.0", " * 2.0", ""};
                const std::string a = "(" + RegF32(ra) + kScaleStr[scale] + ")";
                const std::string b = ApplyFloatMods(src_b_f32(d.op), false, neg_b);
                EmitRegWriteF32(os, ind, rd, ApplySat("(" + a + " * " + b + ")", sat));
                break;
            }
            case MaxwellOpcode::FMUL32I: {
                const bool sat = ExtractBits<55, 1>(raw) != 0;
                EmitRegWriteF32(os, ind, rd, ApplySat("(" + RegF32(ra) + " * " + src_b_f32(d.op) + ")", sat));
                break;
            }
            case MaxwellOpcode::FFMA_reg:
            case MaxwellOpcode::FFMA_rc:
            case MaxwellOpcode::FFMA_cr:
            case MaxwellOpcode::FFMA_imm: {
                const bool neg_b = ExtractBits<48, 1>(raw) != 0;
                const bool neg_c = ExtractBits<49, 1>(raw) != 0;
                const bool sat = ExtractBits<50, 1>(raw) != 0;
                std::string sb;
                std::string sc;
                if (d.op == MaxwellOpcode::FFMA_rc) {
                    sb = RegF32(rc);
                    auto [bank, off] = DecodeCbufOperand(raw);
                    sc = CbufF32Expr(bank, off);
                } else {
                    sb = src_b_f32(d.op);
                    sc = RegF32(rc);
                }
                const std::string a = RegF32(ra);
                const std::string b = ApplyFloatMods(sb, false, neg_b);
                const std::string c = ApplyFloatMods(sc, false, neg_c);
                EmitRegWriteF32(os, ind, rd, ApplySat("fma(" + a + ", " + b + ", " + c + ")", sat));
                break;
            }
            case MaxwellOpcode::FFMA32I: {
                const bool sat = ExtractBits<55, 1>(raw) != 0;
                const bool neg_a = ExtractBits<56, 1>(raw) != 0;
                const bool neg_c = ExtractBits<57, 1>(raw) != 0;
                const std::string a = ApplyFloatMods(RegF32(ra), false, neg_a);
                const std::string b = src_b_f32(d.op);
                const std::string c = ApplyFloatMods(RegF32(rd), false, neg_c);
                EmitRegWriteF32(os, ind, rd, ApplySat("fma(" + a + ", " + b + ", " + c + ")", sat));
                break;
            }
            case MaxwellOpcode::FMNMX_reg:
            case MaxwellOpcode::FMNMX_cbuf:
            case MaxwellOpcode::FMNMX_imm: {
                const u32 p_idx = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_p = ExtractBits<42, 1>(raw) != 0;
                const bool neg_b = ExtractBits<45, 1>(raw) != 0;
                const bool abs_a = ExtractBits<46, 1>(raw) != 0;
                const bool neg_a = ExtractBits<48, 1>(raw) != 0;
                const bool abs_b = ExtractBits<49, 1>(raw) != 0;
                const std::string a = ApplyFloatMods(RegF32(ra), abs_a, neg_a);
                const std::string b = ApplyFloatMods(src_b_f32(d.op), abs_b, neg_b);
                const std::string mn = "min(" + a + ", " + b + ")";
                const std::string mx = "max(" + a + ", " + b + ")";
                if (p_idx == kPredTrue) {
                    EmitRegWriteF32(os, ind, rd, neg_p ? mx : mn);
                } else {
                    const std::string cond = PredExpr(p_idx, neg_p);
                    EmitRegWriteF32(os, ind, rd, "select(" + mx + ", " + mn + ", " + cond + ")");
                }
                break;
            }
            case MaxwellOpcode::FSETP_reg:
            case MaxwellOpcode::FSETP_cbuf:
            case MaxwellOpcode::FSETP_imm: {
                const u32 dst_b = static_cast<u32>(ExtractBits<0, 3>(raw));
                const u32 dst_a = static_cast<u32>(ExtractBits<3, 3>(raw));
                const bool neg_b = ExtractBits<6, 1>(raw) != 0;
                const bool abs_a = ExtractBits<7, 1>(raw) != 0;
                const u32 bop_p = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_bop_p = ExtractBits<42, 1>(raw) != 0;
                const bool neg_a = ExtractBits<43, 1>(raw) != 0;
                const bool abs_b = ExtractBits<44, 1>(raw) != 0;
                const u32 bop = static_cast<u32>(ExtractBits<45, 2>(raw));
                const u32 cmp_op = static_cast<u32>(ExtractBits<48, 4>(raw));

                const std::string a = ApplyFloatMods(RegF32(ra), abs_a, neg_a);
                const std::string b = ApplyFloatMods(src_b_f32(d.op), abs_b, neg_b);
                const std::string cmp = EmitFpCompare(a, b, cmp_op);
                const std::string bp = PredExpr(bop_p, neg_bop_p);
                os << ind << "{ let fsetp_cmp: bool = " << cmp << ";\n";
                EmitPredWrite(os, ind + "  ", dst_a, EmitPredCombine("fsetp_cmp", bp, bop));
                EmitPredWrite(os, ind + "  ", dst_b, EmitPredCombine("!fsetp_cmp", bp, bop));
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::FSET_reg:
            case MaxwellOpcode::FSET_cbuf:
            case MaxwellOpcode::FSET_imm: {
                const u32 bop_p = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_bop_p = ExtractBits<42, 1>(raw) != 0;
                const bool neg_a = ExtractBits<43, 1>(raw) != 0;
                const bool abs_b = ExtractBits<44, 1>(raw) != 0;
                const u32 bop = static_cast<u32>(ExtractBits<45, 2>(raw));
                const u32 cmp_op = static_cast<u32>(ExtractBits<48, 4>(raw));
                const bool bf = ExtractBits<52, 1>(raw) != 0;
                const bool neg_b = ExtractBits<53, 1>(raw) != 0;
                const bool abs_a = ExtractBits<54, 1>(raw) != 0;
                const std::string a = ApplyFloatMods(RegF32(ra), abs_a, neg_a);
                const std::string b = ApplyFloatMods(src_b_f32(d.op), abs_b, neg_b);
                const std::string cond = EmitPredCombine(EmitFpCompare(a, b, cmp_op), PredExpr(bop_p, neg_bop_p), bop);
                EmitRegWriteU32(os, ind, rd, std::string("select(0u, ") + (bf ? "0x3f800000u" : "0xffffffffu") + ", " + cond + ")");
                break;
            }
            case MaxwellOpcode::MUFU: {
                const u32 mufu_op = static_cast<u32>(ExtractBits<20, 4>(raw));
                const bool abs_a = ExtractBits<46, 1>(raw) != 0;
                const bool neg_a = ExtractBits<48, 1>(raw) != 0;
                const bool sat = ExtractBits<50, 1>(raw) != 0;
                const std::string a = ApplyFloatMods(RegF32(ra), abs_a, neg_a);
                std::string res = a;
                switch (mufu_op) {
                    case 0: res = "cos(" + a + ")"; break;
                    case 1: res = "sin(" + a + ")"; break;
                    case 2: res = "exp2(" + a + ")"; break;
                    case 3: res = "log2(" + a + ")"; break;
                    case 4: res = "(1.0 / " + a + ")"; break;
                    case 5: res = "inverseSqrt(" + a + ")"; break;
                    case 8: res = "sqrt(" + a + ")"; break;
                    default: res = a; break;
                }
                EmitRegWriteF32(os, ind, rd, ApplySat(res, sat));
                break;
            }
            case MaxwellOpcode::RRO_reg:
            case MaxwellOpcode::RRO_cbuf:
            case MaxwellOpcode::RRO_imm: {
                const bool neg = ExtractBits<45, 1>(raw) != 0;
                const bool abs_v = ExtractBits<49, 1>(raw) != 0;
                EmitRegWriteF32(os, ind, rd, ApplyFloatMods(src_b_f32(d.op), abs_v, neg));
                break;
            }
            case MaxwellOpcode::F2I_reg:
            case MaxwellOpcode::F2I_cbuf:
            case MaxwellOpcode::F2I_imm: {
                const bool is_signed = ExtractBits<12, 1>(raw) != 0;
                const u32 rounding = static_cast<u32>(ExtractBits<39, 2>(raw));
                const bool abs_v = ExtractBits<45, 1>(raw) != 0;
                const bool neg = ExtractBits<49, 1>(raw) != 0;
                std::string v = ApplyFloatMods(src_b_f32(d.op), abs_v, neg);
                switch (rounding) {
                    case 0: v = "round(" + v + ")"; break;
                    case 1: v = "floor(" + v + ")"; break;
                    case 2: v = "ceil(" + v + ")"; break;
                    case 3: v = "trunc(" + v + ")"; break;
                }
                if (is_signed) {
                    EmitRegWriteU32(os, ind, rd, "bitcast<u32>(i32(" + v + "))");
                } else {
                    EmitRegWriteU32(os, ind, rd, "u32(max(" + v + ", 0.0))");
                }
                break;
            }
            case MaxwellOpcode::I2F_reg:
            case MaxwellOpcode::I2F_cbuf:
            case MaxwellOpcode::I2F_imm: {
                const u32 int_fmt = static_cast<u32>(ExtractBits<10, 2>(raw));
                const bool is_signed = ExtractBits<13, 1>(raw) != 0;
                const u32 sel = static_cast<u32>(ExtractBits<41, 2>(raw));
                const bool neg = ExtractBits<45, 1>(raw) != 0;
                const bool abs_v = ExtractBits<49, 1>(raw) != 0;
                std::string raw_i = src_b_u32(d.op);
                if (int_fmt == 0) {  // 8-bit
                    const u32 sh = sel * 8u;
                    raw_i = is_signed
                                ? ("bitcast<u32>((bitcast<i32>(" + raw_i + ") << " + std::to_string(24u - sh) + "u) >> 24u)")
                                : ("((" + raw_i + " >> " + std::to_string(sh) + "u) & 0xFFu)");
                } else if (int_fmt == 1) {  // 16-bit
                    const u32 sh = sel * 8u;
                    raw_i = is_signed
                                ? ("bitcast<u32>((bitcast<i32>(" + raw_i + ") << " + std::to_string(16u - sh) + "u) >> 16u)")
                                : ("((" + raw_i + " >> " + std::to_string(sh) + "u) & 0xFFFFu)");
                }
                std::string fv = is_signed ? ("f32(bitcast<i32>(" + raw_i + "))") : ("f32(" + raw_i + ")");
                EmitRegWriteF32(os, ind, rd, ApplyFloatMods(fv, abs_v, neg));
                break;
            }
            case MaxwellOpcode::F2F_reg:
            case MaxwellOpcode::F2F_cbuf:
            case MaxwellOpcode::F2F_imm: {
                const u32 round_op = static_cast<u32>(ExtractBits<39, 4>(raw)) & 0xBu;
                const bool neg = ExtractBits<45, 1>(raw) != 0;
                const bool sat = ExtractBits<50, 1>(raw) != 0;
                const bool abs_v = ExtractBits<49, 1>(raw) != 0;
                std::string v = ApplyFloatMods(src_b_f32(d.op), abs_v, neg);
                switch (round_op) {
                    case 8: v = "round(" + v + ")"; break;
                    case 9: v = "floor(" + v + ")"; break;
                    case 10: v = "ceil(" + v + ")"; break;
                    case 11: v = "trunc(" + v + ")"; break;
                    default: break;
                }
                EmitRegWriteF32(os, ind, rd, ApplySat(v, sat));
                break;
            }

            // ---- Integer & Bit ALU ----
            case MaxwellOpcode::IADD_reg:
            case MaxwellOpcode::IADD_cbuf:
            case MaxwellOpcode::IADD_imm:
            case MaxwellOpcode::IADD32I: {
                const bool is32i = (d.op == MaxwellOpcode::IADD32I);
                const bool x = is32i ? (ExtractBits<53, 1>(raw) != 0) : (ExtractBits<43, 1>(raw) != 0);
                const bool cc = is32i ? (ExtractBits<52, 1>(raw) != 0) : (ExtractBits<47, 1>(raw) != 0);
                const u32 po_bits = is32i ? static_cast<u32>(ExtractBits<55, 2>(raw)) : static_cast<u32>(ExtractBits<48, 2>(raw));
                const bool po = (po_bits == 3);
                const bool neg_b = !is32i && !po && (ExtractBits<48, 1>(raw) != 0);
                const bool neg_a = !po && (is32i ? (ExtractBits<56, 1>(raw) != 0) : (ExtractBits<49, 1>(raw) != 0));
                std::string a = RegU32(ra);
                std::string b = src_b_u32(d.op);
                if (neg_a) a = "(0u - " + a + ")";
                if (neg_b) b = "(0u - " + b + ")";
                std::string sum = "(" + a + " + " + b + ")";
                if (x && uses_cc_flags_) sum = "(" + sum + " + select(0u, 1u, cc_c))";
                if (po) sum = "(" + sum + " + 1u)";
                if (cc && uses_cc_flags_) {
                    os << ind << "{ let ia_a: u32 = " << a << "; let ia_b: u32 = " << b
                       << "; let ia_r: u32 = " << sum << "; cc_z = (ia_r == 0u); cc_s = ((ia_r & 0x80000000u) != 0u); cc_c = (ia_r < ia_a);\n";
                    if (rd < kRegZero) os << ind << "  r" << rd << " = ia_r;\n";
                    os << ind << "}\n";
                } else {
                    EmitRegWriteU32(os, ind, rd, sum);
                }
                break;
            }
            case MaxwellOpcode::IADD3_reg:
            case MaxwellOpcode::IADD3_cbuf:
            case MaxwellOpcode::IADD3_imm: {
                const bool neg_c = ExtractBits<49, 1>(raw) != 0;
                const bool neg_b = ExtractBits<50, 1>(raw) != 0;
                const bool neg_a = ExtractBits<51, 1>(raw) != 0;
                std::string a = RegU32(ra);
                std::string b = src_b_u32(d.op);
                std::string c = RegU32(rc);
                if (neg_a) a = "(0u - " + a + ")";
                if (neg_b) b = "(0u - " + b + ")";
                if (neg_c) c = "(0u - " + c + ")";
                EmitRegWriteU32(os, ind, rd, "((" + a + " + " + b + ") + " + c + ")");
                break;
            }
            case MaxwellOpcode::ISCADD_reg:
            case MaxwellOpcode::ISCADD_cbuf:
            case MaxwellOpcode::ISCADD_imm:
            case MaxwellOpcode::ISCADD32I: {
                const bool is32i = (d.op == MaxwellOpcode::ISCADD32I);
                const u32 scale = static_cast<u32>(is32i ? ExtractBits<53, 5>(raw) : ExtractBits<39, 5>(raw));
                const bool neg_b = !is32i && ExtractBits<48, 1>(raw) != 0;
                const bool neg_a = !is32i && ExtractBits<49, 1>(raw) != 0;
                const bool po = neg_a && neg_b;
                std::string a = RegU32(ra);
                std::string b = src_b_u32(d.op);
                if (po) {
                    b = "(" + b + " + 1u)";
                } else {
                    if (neg_a) a = "(0u - " + a + ")";
                    if (neg_b) b = "(0u - " + b + ")";
                }
                EmitRegWriteU32(os, ind, rd, "((" + a + " << " + std::to_string(scale & 31u) + "u) + " + b + ")");
                break;
            }
            case MaxwellOpcode::IMUL_reg:
            case MaxwellOpcode::IMUL_cbuf:
            case MaxwellOpcode::IMUL_imm:
            case MaxwellOpcode::IMUL32I: {
                EmitRegWriteU32(os, ind, rd, "(" + RegU32(ra) + " * " + src_b_u32(d.op) + ")");
                break;
            }
            case MaxwellOpcode::IMAD_reg:
            case MaxwellOpcode::IMAD_rc:
            case MaxwellOpcode::IMAD_cr:
            case MaxwellOpcode::IMAD_imm:
            case MaxwellOpcode::IMAD32I: {
                std::string sb, sc;
                if (d.op == MaxwellOpcode::IMAD_rc) {
                    sb = RegU32(rc);
                    auto [bank, off] = DecodeCbufOperand(raw);
                    sc = CbufU32Expr(bank, off);
                } else if (d.op == MaxwellOpcode::IMAD32I) {
                    sb = src_b_u32(d.op);
                    sc = RegU32(rd);
                } else {
                    sb = src_b_u32(d.op);
                    sc = RegU32(rc);
                }
                EmitRegWriteU32(os, ind, rd, "((" + RegU32(ra) + " * " + sb + ") + " + sc + ")");
                break;
            }
            case MaxwellOpcode::XMAD_reg:
            case MaxwellOpcode::XMAD_rc:
            case MaxwellOpcode::XMAD_cr:
            case MaxwellOpcode::XMAD_imm: {
                const bool s_a = ExtractBits<48, 1>(raw) != 0;
                const bool s_b = ExtractBits<49, 1>(raw) != 0;
                const bool hi_a = ExtractBits<53, 1>(raw) != 0;
                bool hi_b = false;
                bool psl = false;
                bool mrg = false;
                u32 sel_mode = 0;
                std::string sb_raw, sc_raw;
                if (d.op == MaxwellOpcode::XMAD_reg) {
                    hi_b = ExtractBits<35, 1>(raw) != 0;
                    psl = ExtractBits<36, 1>(raw) != 0;
                    mrg = ExtractBits<37, 1>(raw) != 0;
                    sel_mode = static_cast<u32>(ExtractBits<50, 3>(raw));
                    sb_raw = RegU32(rb);
                    sc_raw = RegU32(rc);
                } else if (d.op == MaxwellOpcode::XMAD_rc) {
                    sel_mode = static_cast<u32>(ExtractBits<50, 2>(raw));
                    hi_b = ExtractBits<52, 1>(raw) != 0;
                    sb_raw = RegU32(rc);
                    auto [bank, off] = DecodeCbufOperand(raw);
                    sc_raw = CbufU32Expr(bank, off);
                } else if (d.op == MaxwellOpcode::XMAD_cr) {
                    sel_mode = static_cast<u32>(ExtractBits<50, 2>(raw));
                    hi_b = ExtractBits<52, 1>(raw) != 0;
                    psl = ExtractBits<55, 1>(raw) != 0;
                    mrg = ExtractBits<56, 1>(raw) != 0;
                    auto [bank, off] = DecodeCbufOperand(raw);
                    sb_raw = CbufU32Expr(bank, off);
                    sc_raw = RegU32(rc);
                } else {
                    sel_mode = static_cast<u32>(ExtractBits<50, 3>(raw));
                    psl = ExtractBits<36, 1>(raw) != 0;
                    mrg = ExtractBits<37, 1>(raw) != 0;
                    sb_raw = HexU32(static_cast<u32>(ExtractBits<20, 16>(raw)));
                    sc_raw = RegU32(rc);
                }

                auto ext16 = [](const std::string& v, bool hi, bool is_s) -> std::string {
                    if (is_s) {
                        return hi ? ("bitcast<u32>(bitcast<i32>(" + v + ") >> 16u)")
                                  : ("bitcast<u32>((bitcast<i32>(" + v + ") << 16u) >> 16u)");
                    }
                    return hi ? ("(" + v + " >> 16u)") : ("(" + v + " & 0xFFFFu)");
                };

                const std::string oa = ext16(RegU32(ra), hi_a, s_a);
                const std::string ob = ext16(sb_raw, hi_b, s_b);
                std::string prod = "(" + oa + " * " + ob + ")";
                if (psl) prod = "(" + prod + " << 16u)";
                std::string oc = sc_raw;
                if (sel_mode == 1) oc = "(" + sc_raw + " & 0xFFFFu)";
                else if (sel_mode == 2) oc = "(" + sc_raw + " >> 16u)";
                else if (sel_mode == 4) oc = "((" + sb_raw + " << 16u) + " + sc_raw + ")";
                std::string res = "(" + prod + " + " + oc + ")";
                if (mrg) res = "((" + res + " & 0xFFFFu) | ((" + sb_raw + " & 0xFFFFu) << 16u))";
                EmitRegWriteU32(os, ind, rd, res);
                break;
            }
            case MaxwellOpcode::IMNMX_reg:
            case MaxwellOpcode::IMNMX_cbuf:
            case MaxwellOpcode::IMNMX_imm: {
                const u32 p_idx = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_p = ExtractBits<42, 1>(raw) != 0;
                const bool is_signed = ExtractBits<48, 1>(raw) != 0;
                const std::string a = RegU32(ra);
                const std::string b = src_b_u32(d.op);
                const std::string mn = is_signed ? ("bitcast<u32>(min(bitcast<i32>(" + a + "), bitcast<i32>(" + b + ")))")
                                                 : ("min(" + a + ", " + b + ")");
                const std::string mx = is_signed ? ("bitcast<u32>(max(bitcast<i32>(" + a + "), bitcast<i32>(" + b + ")))")
                                                 : ("max(" + a + ", " + b + ")");
                if (p_idx == kPredTrue) {
                    EmitRegWriteU32(os, ind, rd, neg_p ? mx : mn);
                } else {
                    EmitRegWriteU32(os, ind, rd, "select(" + mx + ", " + mn + ", " + PredExpr(p_idx, neg_p) + ")");
                }
                break;
            }
            case MaxwellOpcode::ISETP_reg:
            case MaxwellOpcode::ISETP_cbuf:
            case MaxwellOpcode::ISETP_imm: {
                const u32 dst_b = static_cast<u32>(ExtractBits<0, 3>(raw));
                const u32 dst_a = static_cast<u32>(ExtractBits<3, 3>(raw));
                const u32 bop_p = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_bop_p = ExtractBits<42, 1>(raw) != 0;
                const u32 bop = static_cast<u32>(ExtractBits<45, 2>(raw));
                const bool is_signed = ExtractBits<48, 1>(raw) != 0;
                const u32 cmp_op = static_cast<u32>(ExtractBits<49, 3>(raw));
                const std::string cmp = EmitIntCompare(RegU32(ra), src_b_u32(d.op), cmp_op, is_signed);
                const std::string bp = PredExpr(bop_p, neg_bop_p);
                os << ind << "{ let isetp_cmp: bool = " << cmp << ";\n";
                EmitPredWrite(os, ind + "  ", dst_a, EmitPredCombine("isetp_cmp", bp, bop));
                EmitPredWrite(os, ind + "  ", dst_b, EmitPredCombine("!isetp_cmp", bp, bop));
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::ISET_reg:
            case MaxwellOpcode::ISET_cbuf:
            case MaxwellOpcode::ISET_imm: {
                const u32 bop_p = static_cast<u32>(ExtractBits<39, 3>(raw));
                const bool neg_bop_p = ExtractBits<42, 1>(raw) != 0;
                const bool bf = ExtractBits<44, 1>(raw) != 0;
                const u32 bop = static_cast<u32>(ExtractBits<45, 2>(raw));
                const bool is_signed = ExtractBits<48, 1>(raw) != 0;
                const u32 cmp_op = static_cast<u32>(ExtractBits<49, 3>(raw));
                const std::string cond = EmitPredCombine(
                    EmitIntCompare(RegU32(ra), src_b_u32(d.op), cmp_op, is_signed),
                    PredExpr(bop_p, neg_bop_p), bop);
                EmitRegWriteU32(os, ind, rd, std::string("select(0u, ") + (bf ? "0x3f800000u" : "0xffffffffu") + ", " + cond + ")");
                break;
            }
            case MaxwellOpcode::LOP_reg:
            case MaxwellOpcode::LOP_cbuf:
            case MaxwellOpcode::LOP_imm:
            case MaxwellOpcode::LOP32I: {
                const bool is32i = (d.op == MaxwellOpcode::LOP32I);
                const bool inv_a = is32i ? (ExtractBits<55, 1>(raw) != 0) : (ExtractBits<39, 1>(raw) != 0);
                const bool inv_b = is32i ? (ExtractBits<56, 1>(raw) != 0) : (ExtractBits<40, 1>(raw) != 0);
                const u32 lop_op = static_cast<u32>(is32i ? ExtractBits<53, 2>(raw) : ExtractBits<41, 2>(raw));
                std::string a = RegU32(ra);
                std::string b = src_b_u32(d.op);
                if (inv_a) a = "(~" + a + ")";
                if (inv_b) b = "(~" + b + ")";
                std::string res = b;
                switch (lop_op) {
                    case 0: res = "(" + a + " & " + b + ")"; break;
                    case 1: res = "(" + a + " | " + b + ")"; break;
                    case 2: res = "(" + a + " ^ " + b + ")"; break;
                    default: res = b; break;
                }
                if (!is32i) {
                    const u32 pred_op = static_cast<u32>(ExtractBits<44, 2>(raw));
                    const u32 dst_p = static_cast<u32>(ExtractBits<48, 3>(raw));
                    if (dst_p < kPredTrue) {
                        os << ind << "{ let lop_r: u32 = " << res << ";\n";
                        EmitRegWriteU32(os, ind + "  ", rd, "lop_r");
                        std::string pe = "false";
                        if (pred_op == 1) pe = "true";
                        else if (pred_op == 2) pe = "(lop_r == 0u)";
                        else if (pred_op == 3) pe = "(lop_r != 0u)";
                        EmitPredWrite(os, ind + "  ", dst_p, pe);
                        os << ind << "}\n";
                        break;
                    }
                }
                EmitRegWriteU32(os, ind, rd, res);
                break;
            }
            case MaxwellOpcode::LOP3_reg:
            case MaxwellOpcode::LOP3_cbuf:
            case MaxwellOpcode::LOP3_imm: {
                const u32 lut = (d.op == MaxwellOpcode::LOP3_reg)
                                    ? static_cast<u32>(ExtractBits<28, 8>(raw))
                                    : static_cast<u32>(ExtractBits<48, 8>(raw));
                const std::string res = "lop3_u32(" + RegU32(ra) + ", " + src_b_u32(d.op) + ", " + RegU32(rc) + ", " + std::to_string(lut) + "u)";
                EmitRegWriteU32(os, ind, rd, res);
                if (d.op == MaxwellOpcode::LOP3_reg) {
                    const u32 dst_p = static_cast<u32>(ExtractBits<48, 3>(raw));
                    const u32 pred_op = static_cast<u32>(ExtractBits<36, 2>(raw));
                    if (dst_p < kPredTrue && rd < kRegZero) {
                        std::string pe = "false";
                        if (pred_op == 1) pe = "true";
                        else if (pred_op == 2) pe = "(r" + std::to_string(rd) + " == 0u)";
                        else if (pred_op == 3) pe = "(r" + std::to_string(rd) + " != 0u)";
                        EmitPredWrite(os, ind, dst_p, pe);
                    }
                }
                break;
            }
            case MaxwellOpcode::SHL_reg:
            case MaxwellOpcode::SHL_cbuf:
            case MaxwellOpcode::SHL_imm: {
                const bool wrapped = ExtractBits<39, 1>(raw) != 0;
                const std::string sh = src_b_u32(d.op);
                if (wrapped) {
                    EmitRegWriteU32(os, ind, rd, "(" + RegU32(ra) + " << (" + sh + " & 31u))");
                } else {
                    os << ind << "{ let sh_v: u32 = " << sh << "; ";
                    if (rd < kRegZero) {
                        os << "r" << rd << " = select(0u, " << RegU32(ra) << " << (sh_v & 31u), sh_v < 32u); ";
                    }
                    os << "}\n";
                }
                break;
            }
            case MaxwellOpcode::SHR_reg:
            case MaxwellOpcode::SHR_cbuf:
            case MaxwellOpcode::SHR_imm: {
                const bool wrapped = ExtractBits<39, 1>(raw) != 0;
                const bool brev = ExtractBits<40, 1>(raw) != 0;
                const bool is_signed = ExtractBits<48, 1>(raw) != 0;
                const std::string base = brev ? ("reverseBits(" + RegU32(ra) + ")") : RegU32(ra);
                const std::string sh = src_b_u32(d.op);
                os << ind << "{ let sr_b: u32 = " << base << "; let sr_s: u32 = " << sh << "; ";
                if (rd < kRegZero) {
                    if (is_signed) {
                        const std::string shifted = "bitcast<u32>(bitcast<i32>(sr_b) >> (sr_s & 31u))";
                        if (wrapped) {
                            os << "r" << rd << " = " << shifted << "; ";
                        } else {
                            os << "r" << rd << " = select(select(0u, 0xffffffffu, bitcast<i32>(sr_b) < 0i), " << shifted << ", sr_s < 32u); ";
                        }
                    } else {
                        const std::string shifted = "(sr_b >> (sr_s & 31u))";
                        if (wrapped) {
                            os << "r" << rd << " = " << shifted << "; ";
                        } else {
                            os << "r" << rd << " = select(0u, " << shifted << ", sr_s < 32u); ";
                        }
                    }
                }
                os << "}\n";
                break;
            }
            case MaxwellOpcode::SHF_l_reg:
            case MaxwellOpcode::SHF_l_imm:
            case MaxwellOpcode::SHF_r_reg:
            case MaxwellOpcode::SHF_r_imm: {
                const bool is_right = (d.op == MaxwellOpcode::SHF_r_reg || d.op == MaxwellOpcode::SHF_r_imm);
                const bool wrap = ExtractBits<50, 1>(raw) != 0;
                const std::string lo = RegU32(ra);
                const std::string hi = RegU32(rc);
                const std::string sh = src_b_u32(d.op);
                os << ind << "{ let sf_lo: u32 = " << lo << "; let sf_hi: u32 = " << hi
                   << "; let sf_s: u32 = " << (wrap ? ("(" + sh + " & 31u)") : ("min(" + sh + ", 32u)")) << "; ";
                if (rd < kRegZero) {
                    if (is_right) {
                        os << "r" << rd << " = select(sf_hi, select((sf_lo >> (sf_s & 31u)) | (sf_hi << ((32u - sf_s) & 31u)), sf_lo, sf_s == 0u), sf_s >= 32u); ";
                    } else {
                        os << "r" << rd << " = select(sf_lo, select((sf_hi << (sf_s & 31u)) | (sf_lo >> ((32u - sf_s) & 31u)), sf_hi, sf_s == 0u), sf_s >= 32u); ";
                    }
                }
                os << "}\n";
                break;
            }
            case MaxwellOpcode::BFE_reg:
            case MaxwellOpcode::BFE_cbuf:
            case MaxwellOpcode::BFE_imm: {
                const bool brev = ExtractBits<40, 1>(raw) != 0;
                const bool is_signed = ExtractBits<48, 1>(raw) != 0;
                const std::string base = brev ? ("reverseBits(" + RegU32(ra) + ")") : RegU32(ra);
                const std::string pack = src_b_u32(d.op);
                EmitRegWriteU32(os, ind, rd,
                                std::string(is_signed ? "bfe_i32(" : "bfe_u32(") + base + ", " + pack + ")");
                break;
            }
            case MaxwellOpcode::BFI_reg:
            case MaxwellOpcode::BFI_rc:
            case MaxwellOpcode::BFI_cr:
            case MaxwellOpcode::BFI_imm: {
                std::string pack, base;
                if (d.op == MaxwellOpcode::BFI_rc) {
                    pack = RegU32(rc);
                    auto [bank, off] = DecodeCbufOperand(raw);
                    base = CbufU32Expr(bank, off);
                } else {
                    pack = src_b_u32(d.op);
                    base = RegU32(rc);
                }
                EmitRegWriteU32(os, ind, rd, "bfi_u32(" + base + ", " + RegU32(ra) + ", " + pack + ")");
                break;
            }
            case MaxwellOpcode::POPC_reg:
            case MaxwellOpcode::POPC_cbuf:
            case MaxwellOpcode::POPC_imm: {
                const bool tilde = ExtractBits<40, 1>(raw) != 0;
                std::string op = src_b_u32(d.op);
                if (tilde) op = "(~" + op + ")";
                EmitRegWriteU32(os, ind, rd, "countOneBits(" + op + ")");
                break;
            }
            case MaxwellOpcode::FLO_reg:
            case MaxwellOpcode::FLO_cbuf:
            case MaxwellOpcode::FLO_imm: {
                const bool tilde = ExtractBits<40, 1>(raw) != 0;
                const bool shift = ExtractBits<41, 1>(raw) != 0;
                const bool is_signed = ExtractBits<48, 1>(raw) != 0;
                std::string op = src_b_u32(d.op);
                if (tilde) op = "(~" + op + ")";
                std::string res = is_signed ? ("bitcast<u32>(firstLeadingBit(bitcast<i32>(" + op + ")))")
                                            : ("firstLeadingBit(" + op + ")");
                if (shift) {
                    os << ind << "{ let fl_r: u32 = " << res << "; ";
                    if (rd < kRegZero) os << "r" << rd << " = select(fl_r ^ 31u, 0xffffffffu, fl_r == 0xffffffffu); ";
                    os << "}\n";
                } else {
                    EmitRegWriteU32(os, ind, rd, res);
                }
                break;
            }
            case MaxwellOpcode::LEA_lo_reg:
            case MaxwellOpcode::LEA_lo_cbuf:
            case MaxwellOpcode::LEA_lo_imm: {
                const u32 scale = static_cast<u32>(ExtractBits<39, 5>(raw));
                const bool neg = ExtractBits<45, 1>(raw) != 0;
                std::string off = RegU32(ra);
                if (neg) off = "(0u - " + off + ")";
                EmitRegWriteU32(os, ind, rd, "(" + src_b_u32(d.op) + " + (" + off + " << " + std::to_string(scale & 31u) + "u))");
                break;
            }
            case MaxwellOpcode::LEA_hi_reg:
            case MaxwellOpcode::LEA_hi_cbuf: {
                const u32 scale = static_cast<u32>(d.op == MaxwellOpcode::LEA_hi_reg ? ExtractBits<28, 5>(raw)
                                                                                     : ExtractBits<51, 5>(raw));
                const std::string base = src_b_u32(d.op);
                const std::string lo = RegU32(ra);
                const std::string hi = RegU32(rc);
                const u32 s = scale & 31u;
                if (s == 0) {
                    EmitRegWriteU32(os, ind, rd, "(" + base + " + " + hi + ")");
                } else {
                    EmitRegWriteU32(os, ind, rd, "(" + base + " + ((" + hi + " << " + std::to_string(s) + "u) | (" + lo + " >> " + std::to_string(32u - s) + "u)))");
                }
                break;
            }
            case MaxwellOpcode::I2I_reg:
            case MaxwellOpcode::I2I_cbuf:
            case MaxwellOpcode::I2I_imm: {
                const u32 src_fmt = static_cast<u32>(ExtractBits<10, 2>(raw));
                const bool src_signed = ExtractBits<13, 1>(raw) != 0;
                const u32 sel = static_cast<u32>(ExtractBits<41, 3>(raw));
                const bool neg = ExtractBits<45, 1>(raw) != 0;
                const bool abs_v = ExtractBits<49, 1>(raw) != 0;
                std::string v = src_b_u32(d.op);
                if (src_fmt == 0) {
                    const u32 sh = (sel & 3u) * 8u;
                    v = src_signed ? ("bitcast<u32>((bitcast<i32>(" + v + ") << " + std::to_string(24u - sh) + "u) >> 24u)")
                                   : ("((" + v + " >> " + std::to_string(sh) + "u) & 0xFFu)");
                } else if (src_fmt == 1) {
                    const u32 sh = (sel & 2u) * 8u;
                    v = src_signed ? ("bitcast<u32>((bitcast<i32>(" + v + ") << " + std::to_string(16u - sh) + "u) >> 16u)")
                                   : ("((" + v + " >> " + std::to_string(sh) + "u) & 0xFFFFu)");
                }
                if (abs_v) v = "bitcast<u32>(abs(bitcast<i32>(" + v + ")))";
                if (neg) v = "(0u - " + v + ")";
                EmitRegWriteU32(os, ind, rd, v);
                break;
            }

            // ---- Texture Sampling & Queries ----
            case MaxwellOpcode::TEX:
            case MaxwellOpcode::TEX_b: {
                const bool is_b = (d.op == MaxwellOpcode::TEX_b);
                const u32 cbuf_off = is_b ? 0u : static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                const WgslTextureDim dim = MapMaxwellTexType(static_cast<u32>(ExtractBits<28, 3>(raw)));
                const u32 mask = static_cast<u32>(ExtractBits<31, 4>(raw));
                const bool is_dc = ExtractBits<50, 1>(raw) != 0;
                const u32 blod = static_cast<u32>(is_b ? ExtractBits<37, 3>(raw) : ExtractBits<55, 3>(raw));
                const u32 tidx = RegisterTexture(cbuf_off, dim, is_dc, is_b);
                const std::string tex = "tex" + std::to_string(tidx);
                const std::string samp = "samp" + std::to_string(tidx);

                const bool force_explicit = (opts_.stage != GpuShaderStage::Fragment) || (blod == 1 || blod == 3 || blod == 7);
                std::string lod_arg = (blod == 3 || blod == 7) ? RegF32(rb + (is_b ? 1u : 0u)) : "0.0";

                std::string sample_call;
                const std::string dref = RegF32(rb + (is_b ? 1u : 0u));
                if (dim == WgslTextureDim::Tex2D) {
                    const std::string uv = "vec2<f32>(" + RegF32(ra) + ", " + RegF32(ra + 1) + ")";
                    if (is_dc) {
                        sample_call = force_explicit
                                          ? ("vec4<f32>(textureSampleCompareLevel(" + tex + ", " + samp + ", " + uv + ", " + dref + "), 0.0, 0.0, 1.0)")
                                          : ("vec4<f32>(textureSampleCompare(" + tex + ", " + samp + ", " + uv + ", " + dref + "), 0.0, 0.0, 1.0)");
                    } else if (force_explicit) {
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uv + ", " + lod_arg + ")";
                    } else if (blod == 2 || blod == 6) {
                        sample_call = "textureSampleBias(" + tex + ", " + samp + ", " + uv + ", " + dref + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uv + ")";
                    }
                } else if (dim == WgslTextureDim::Tex1DArray || dim == WgslTextureDim::Tex2DArray) {
                    const std::string uv = (dim == WgslTextureDim::Tex1DArray)
                                               ? ("vec2<f32>(" + RegF32(ra + 1) + ", 0.5)")
                                               : ("vec2<f32>(" + RegF32(ra + 1) + ", " + RegF32(ra + 2) + ")");
                    const std::string layer = "i32(" + RegU32(ra) + " & 0xFFFFu)";
                    if (is_dc) {
                        sample_call = force_explicit
                                          ? ("vec4<f32>(textureSampleCompareLevel(" + tex + ", " + samp + ", " + uv + ", " + layer + ", " + dref + "), 0.0, 0.0, 1.0)")
                                          : ("vec4<f32>(textureSampleCompare(" + tex + ", " + samp + ", " + uv + ", " + layer + ", " + dref + "), 0.0, 0.0, 1.0)");
                    } else if (force_explicit) {
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uv + ", " + layer + ", " + lod_arg + ")";
                    } else if (blod == 2 || blod == 6) {
                        sample_call = "textureSampleBias(" + tex + ", " + samp + ", " + uv + ", " + layer + ", " + dref + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uv + ", " + layer + ")";
                    }
                } else if (dim == WgslTextureDim::Tex3D || dim == WgslTextureDim::TexCube) {
                    const std::string uvw = "vec3<f32>(" + RegF32(ra) + ", " + RegF32(ra + 1) + ", " + RegF32(ra + 2) + ")";
                    if (is_dc && dim == WgslTextureDim::TexCube) {
                        sample_call = force_explicit
                                          ? ("vec4<f32>(textureSampleCompareLevel(" + tex + ", " + samp + ", " + uvw + ", " + dref + "), 0.0, 0.0, 1.0)")
                                          : ("vec4<f32>(textureSampleCompare(" + tex + ", " + samp + ", " + uvw + ", " + dref + "), 0.0, 0.0, 1.0)");
                    } else if (force_explicit) {
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uvw + ", " + lod_arg + ")";
                    } else if (blod == 2 || blod == 6) {
                        sample_call = "textureSampleBias(" + tex + ", " + samp + ", " + uvw + ", " + dref + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uvw + ")";
                    }
                } else if (dim == WgslTextureDim::TexCubeArray) {
                    const std::string layer = "i32(" + RegU32(ra) + " & 0xFFFFu)";
                    const std::string uvw = "vec3<f32>(" + RegF32(ra + 1) + ", " + RegF32(ra + 2) + ", " + RegF32(ra + 3) + ")";
                    if (is_dc) {
                        sample_call = force_explicit
                                          ? ("vec4<f32>(textureSampleCompareLevel(" + tex + ", " + samp + ", " + uvw + ", " + layer + ", " + dref + "), 0.0, 0.0, 1.0)")
                                          : ("vec4<f32>(textureSampleCompare(" + tex + ", " + samp + ", " + uvw + ", " + layer + ", " + dref + "), 0.0, 0.0, 1.0)");
                    } else if (force_explicit) {
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uvw + ", " + layer + ", " + lod_arg + ")";
                    } else if (blod == 2 || blod == 6) {
                        sample_call = "textureSampleBias(" + tex + ", " + samp + ", " + uvw + ", " + layer + ", " + dref + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uvw + ", " + layer + ")";
                    }
                } else {
                    const std::string u = RegF32(ra);
                    sample_call = force_explicit
                                      ? ("textureSampleLevel(" + tex + ", " + samp + ", " + u + ", 0.0)")
                                      : ("textureSample(" + tex + ", " + samp + ", " + u + ")");
                }

                os << ind << "{ let tx_r: vec4<f32> = " << sample_call << ";\n";
                u32 out_r = rd;
                for (u32 c = 0; c < 4; ++c) {
                    if ((mask >> c) & 1u) {
                        EmitRegWriteF32(os, ind + "  ", out_r++, "tx_r." + CompChar(c));
                    }
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::TEXS: {
                const u32 cbuf_off = static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                const u32 enc = static_cast<u32>(ExtractBits<53, 4>(raw));
                const u32 swizzle = static_cast<u32>(ExtractBits<50, 3>(raw));
                const u32 rd_b = static_cast<u32>(ExtractBits<28, 8>(raw));
                WgslTextureDim dim = WgslTextureDim::Tex2D;
                bool is_dc = false;
                if (enc == 0) dim = WgslTextureDim::Tex1D;
                else if (enc >= 4 && enc <= 6) is_dc = true;
                else if (enc >= 7 && enc <= 9) dim = WgslTextureDim::Tex2DArray;
                else if (enc == 10 || enc == 11) dim = WgslTextureDim::Tex3D;
                else if (enc >= 12) dim = WgslTextureDim::TexCube;

                const u32 tidx = RegisterTexture(cbuf_off, dim, is_dc, false);
                const std::string tex = "tex" + std::to_string(tidx);
                const std::string samp = "samp" + std::to_string(tidx);
                const bool force_explicit = (opts_.stage != GpuShaderStage::Fragment) || (enc == 0 || enc == 2 || enc == 3 || enc == 5 || enc == 6 || enc == 8 || enc == 11);

                std::string sample_call;
                if (dim == WgslTextureDim::Tex2D) {
                    const std::string uv = (enc == 3 || enc == 4 || enc == 5 || enc == 6)
                                               ? ("vec2<f32>(" + RegF32(ra) + ", " + RegF32(ra + 1) + ")")
                                               : ("vec2<f32>(" + RegF32(ra) + ", " + RegF32(rb) + ")");
                    if (is_dc) {
                        sample_call = "vec4<f32>(textureSampleCompareLevel(" + tex + ", " + samp + ", " + uv + ", " + RegF32(rb) + "), 0.0, 0.0, 1.0)";
                    } else if (force_explicit) {
                        const std::string lod = (enc == 3) ? RegF32(rb) : "0.0";
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uv + ", " + lod + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uv + ")";
                    }
                } else if (dim == WgslTextureDim::Tex3D) {
                    const std::string uvw = "vec3<f32>(" + RegF32(ra) + ", " + RegF32(ra + 1) + ", " + RegF32(rb) + ")";
                    if (force_explicit) {
                        const std::string lod = (enc == 11) ? RegF32(rb + 1) : "0.0";
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uvw + ", " + lod + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uvw + ")";
                    }
                } else if (dim == WgslTextureDim::TexCube) {
                    const std::string uvw = "vec3<f32>(" + RegF32(ra) + ", " + RegF32(ra + 1) + ", " + RegF32(rb) + ")";
                    if (force_explicit) {
                        const std::string lod = (enc == 13 || enc == 14) ? RegF32(rb + 1) : "0.0";
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uvw + ", " + lod + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uvw + ")";
                    }
                } else if (dim == WgslTextureDim::Tex2DArray) {
                    const std::string layer = "i32(" + RegU32(ra) + " & 0xFFFFu)";
                    const std::string uv = "vec2<f32>(" + RegF32(ra + 1) + ", " + RegF32(rb) + ")";
                    if (force_explicit) {
                        const std::string lod = (enc == 8) ? RegF32(rb + 1) : "0.0";
                        sample_call = "textureSampleLevel(" + tex + ", " + samp + ", " + uv + ", " + layer + ", " + lod + ")";
                    } else {
                        sample_call = "textureSample(" + tex + ", " + samp + ", " + uv + ", " + layer + ")";
                    }
                } else {
                    const std::string u = RegF32(ra);
                    sample_call = force_explicit
                                      ? ("textureSampleLevel(" + tex + ", " + samp + ", " + u + ", 0.0)")
                                      : ("textureSample(" + tex + ", " + samp + ", " + u + ")");
                }

                // Maxwell TEXS swizzle tables: RG_LUT (when rd_b == RZ) vs RGBA_LUT
                static constexpr u32 kRgLut[8] = {1, 2, 4, 8, 3, 9, 10, 12};
                static constexpr u32 kRgbaLut[8] = {7, 11, 13, 14, 15, 15, 15, 15};
                const u32 mask = (rd_b == kRegZero) ? kRgLut[swizzle & 7u] : kRgbaLut[swizzle & 7u];

                os << ind << "{ let txs_r: vec4<f32> = " << sample_call << ";\n";
                u32 written = 0;
                for (u32 c = 0; c < 4; ++c) {
                    if ((mask >> c) & 1u) {
                        const u32 target_r = (written < 2) ? (rd + written) : (rd_b + (written - 2));
                        EmitRegWriteF32(os, ind + "  ", target_r, "txs_r." + CompChar(c));
                        ++written;
                    }
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::TLD:
            case MaxwellOpcode::TLD_b: {
                const bool is_b = (d.op == MaxwellOpcode::TLD_b);
                const u32 cbuf_off = is_b ? 0u : static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                const WgslTextureDim dim = MapMaxwellTexType(static_cast<u32>(ExtractBits<28, 3>(raw)));
                const u32 mask = static_cast<u32>(ExtractBits<31, 4>(raw));
                const bool has_lod = ExtractBits<55, 1>(raw) != 0;
                const u32 tidx = RegisterTexture(cbuf_off, dim, false, is_b);
                const std::string tex = "tex" + std::to_string(tidx);
                const std::string lod = has_lod ? ("i32(" + RegU32(rb + (is_b ? 1u : 0u)) + ")") : "0i";
                std::string load_call = "textureLoad(" + tex + ", vec2<i32>(i32(" + RegU32(ra) + "), i32(" + RegU32(ra + 1) + ")), " + lod + ")";
                if (dim == WgslTextureDim::Tex1D) {
                    load_call = "textureLoad(" + tex + ", i32(" + RegU32(ra) + "), " + lod + ")";
                } else if (dim == WgslTextureDim::Tex3D) {
                    load_call = "textureLoad(" + tex + ", vec3<i32>(i32(" + RegU32(ra) + "), i32(" + RegU32(ra + 1) + "), i32(" + RegU32(ra + 2) + ")), " + lod + ")";
                } else if (dim == WgslTextureDim::Tex2DArray) {
                    load_call = "textureLoad(" + tex + ", vec2<i32>(i32(" + RegU32(ra + 1) + "), i32(" + RegU32(ra + 2) + ")), i32(" + RegU32(ra) + " & 0xFFFFu), " + lod + ")";
                }
                os << ind << "{ let tld_r: vec4<f32> = " << load_call << ";\n";
                u32 out_r = rd;
                for (u32 c = 0; c < 4; ++c) {
                    if ((mask >> c) & 1u) {
                        EmitRegWriteF32(os, ind + "  ", out_r++, "tld_r." + CompChar(c));
                    }
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::TLDS: {
                const u32 cbuf_off = static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                const u32 swizzle = static_cast<u32>(ExtractBits<50, 3>(raw));
                const u32 rd_b = static_cast<u32>(ExtractBits<28, 8>(raw));
                const u32 enc = static_cast<u32>(ExtractBits<53, 4>(raw));
                const u32 tidx = RegisterTexture(cbuf_off, TldsDim(enc), false, false);
                const std::string tex = "tex" + std::to_string(tidx);
                static constexpr u32 kRgLut[8] = {1, 2, 4, 8, 3, 9, 10, 12};
                static constexpr u32 kRgbaLut[8] = {7, 11, 13, 14, 15, 15, 15, 15};
                const u32 mask = (rd_b == kRegZero) ? kRgLut[swizzle & 7u] : kRgbaLut[swizzle & 7u];
                os << ind << "{ let tlds_r: vec4<f32> = textureLoad(" << tex << ", " << TldsCoords(enc, ra, rb) << ");\n";
                u32 written = 0;
                for (u32 c = 0; c < 4; ++c) {
                    if ((mask >> c) & 1u) {
                        const u32 target_r = (written < 2) ? (rd + written) : (rd_b + (written - 2));
                        EmitRegWriteF32(os, ind + "  ", target_r, "tlds_r." + CompChar(c));
                        ++written;
                    }
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::TLD4:
            case MaxwellOpcode::TLD4_b:
            case MaxwellOpcode::TLD4S: {
                const bool is_b = (d.op == MaxwellOpcode::TLD4_b);
                const u32 cbuf_off = is_b ? 0u : static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                const u32 comp = static_cast<u32>(is_b ? ExtractBits<38, 2>(raw) : ExtractBits<56, 2>(raw));
                const u32 mask = (d.op == MaxwellOpcode::TLD4S) ? 0xFu : static_cast<u32>(ExtractBits<31, 4>(raw));
                const u32 tidx = RegisterTexture(cbuf_off, WgslTextureDim::Tex2D, false, is_b);
                const std::string tex = "tex" + std::to_string(tidx);
                const std::string samp = "samp" + std::to_string(tidx);
                os << ind << "{ let tg_r: vec4<f32> = textureGather(" << comp << "i, " << tex << ", " << samp
                   << ", vec2<f32>(" << RegF32(ra) << ", " << RegF32(ra + 1) << "));\n";
                u32 out_r = rd;
                for (u32 c = 0; c < 4; ++c) {
                    if ((mask >> c) & 1u) {
                        EmitRegWriteF32(os, ind + "  ", out_r++, "tg_r." + CompChar(c));
                    }
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::TXQ:
            case MaxwellOpcode::TXQ_b: {
                const bool is_b = (d.op == MaxwellOpcode::TXQ_b);
                const u32 cbuf_off = is_b ? 0u : static_cast<u32>(ExtractBits<36, 13>(raw)) * 4u;
                const u32 mask = static_cast<u32>(ExtractBits<31, 4>(raw));
                const u32 tidx = RegisterTexture(cbuf_off, WgslTextureDim::Tex2D, false, is_b);
                const std::string tex = "tex" + std::to_string(tidx);
                os << ind << "{ let tq_dim: vec2<u32> = textureDimensions(" << tex << ", i32(" << RegU32(ra) << "));\n";
                u32 out_r = rd;
                if (mask & 1u) EmitRegWriteU32(os, ind + "  ", out_r++, "tq_dim.x");
                if (mask & 2u) EmitRegWriteU32(os, ind + "  ", out_r++, "tq_dim.y");
                if (mask & 4u) EmitRegWriteU32(os, ind + "  ", out_r++, "1u");
                if (mask & 8u) EmitRegWriteU32(os, ind + "  ", out_r++, "textureNumLevels(" + tex + ")");
                os << ind << "}\n";
                break;
            }

            // ---- Global / Local / Shared Memory ----
            case MaxwellOpcode::LDG: {
                const i32 off = static_cast<i32>(ExtractSignedBits<20, 24>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const std::string base_addr = "(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(off)) + ")";
                os << ind << "{ let ldg_addr: u32 = " << base_addr << "; let ldg_base: u32 = (ldg_addr >> 2u);\n";
                if (sz <= 3u) {
                    const u32 bits = (sz <= 1u) ? 8u : 16u;
                    const u32 mask = (sz <= 1u) ? 3u : 2u;
                    const std::string shift = "((ldg_addr & " + std::to_string(mask) + "u) * 8u)";
                    const std::string expr = (sz == 1u || sz == 3u)
                        ? ("bitcast<u32>(extractBits(bitcast<i32>(ssbo0[ldg_base]), " + shift + ", " + std::to_string(bits) + "u))")
                        : ("extractBits(ssbo0[ldg_base], " + shift + ", " + std::to_string(bits) + "u)");
                    EmitRegWriteU32(os, ind + "  ", rd, expr);
                } else {
                    const u32 words = (sz == 6 || sz == 7) ? 4u : (sz == 5 ? 2u : 1u);
                    for (u32 w = 0; w < words; ++w) {
                        EmitRegWriteU32(os, ind + "  ", rd + w, "ssbo0[(ldg_base + " + std::to_string(w) + "u)]");
                    }
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::STG: {
                const i32 off = static_cast<i32>(ExtractSignedBits<20, 24>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                const std::string base_addr = "(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(off)) + ")";
                os << ind << "{ let stg_base: u32 = (" << base_addr << " >> 2u);\n";
                for (u32 w = 0; w < words; ++w) {
                    os << ind << "  ssbo0[(stg_base + " << w << "u)] = " << RegU32(rd + w) << ";\n";
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::LDL: {
                const i32 off = static_cast<i32>(ExtractSignedBits<20, 24>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                const std::string addr = (ra == kRegZero) ? HexU32(static_cast<u32>(ExtractBits<20, 24>(raw)))
                                                          : ("(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(off)) + ")");
                os << ind << "{ let ldl_base: u32 = (" << addr << " >> 2u);\n";
                for (u32 w = 0; w < words; ++w) {
                    EmitRegWriteU32(os, ind + "  ", rd + w, "lmem[((ldl_base + " + std::to_string(w) + "u) & 255u)]");
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::STL: {
                const i32 off = static_cast<i32>(ExtractSignedBits<20, 24>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                const std::string addr = (ra == kRegZero) ? HexU32(static_cast<u32>(ExtractBits<20, 24>(raw)))
                                                          : ("(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(off)) + ")");
                os << ind << "{ let stl_base: u32 = (" << addr << " >> 2u);\n";
                for (u32 w = 0; w < words; ++w) {
                    os << ind << "  lmem[((stl_base + " << w << "u) & 255u)] = " << RegU32(rd + w) << ";\n";
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::LDS: {
                const i32 off = static_cast<i32>(ExtractSignedBits<20, 24>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                const std::string addr = (ra == kRegZero) ? HexU32(static_cast<u32>(ExtractBits<20, 24>(raw)))
                                                          : ("(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(off)) + ")");
                os << ind << "{ let lds_base: u32 = (" << addr << " >> 2u);\n";
                for (u32 w = 0; w < words; ++w) {
                    EmitRegWriteU32(os, ind + "  ", rd + w, "smem[((lds_base + " + std::to_string(w) + "u) & 1023u)]");
                }
                os << ind << "}\n";
                break;
            }
            case MaxwellOpcode::STS: {
                const i32 off = static_cast<i32>(ExtractSignedBits<20, 24>(raw));
                const u32 sz = static_cast<u32>(ExtractBits<48, 3>(raw));
                const u32 words = (sz == 6) ? 4u : (sz == 5 ? 2u : 1u);
                const std::string addr = (ra == kRegZero) ? HexU32(static_cast<u32>(ExtractBits<20, 24>(raw)))
                                                          : ("(" + RegU32(ra) + " + " + HexU32(static_cast<u32>(off)) + ")");
                os << ind << "{ let sts_base: u32 = (" << addr << " >> 2u);\n";
                for (u32 w = 0; w < words; ++w) {
                    os << ind << "  smem[((sts_base + " << w << "u) & 1023u)] = " << RegU32(rd + w) << ";\n";
                }
                os << ind << "}\n";
                break;
            }

            default:
                os << ind << "// Unhandled Maxwell op " << MaxwellOpcodeName(d.op) << "\n";
                break;
        }

        if (predicated) {
            os << base_ind << "}\n";
        }
    }

    std::string EmitWgsl() {
        std::ostringstream os;

        if (opts_.stage == GpuShaderStage::Fragment) {
            // Maxwell permits implicit derivatives (textureSample) in non-uniform fragment control flow.
            os << "diagnostic(off, derivative_uniformity);\n";
        }

        // 1. Bind Group 0: Uniform/Constant Buffers (@binding(0..15)) & Storage Buffers (@binding(16..23))
        for (u32 b = 0; b < 16; ++b) {
            if ((used_cbuf_mask_ >> b) & 1u) {
                const u32 vecs = cbuf_dynamic_indexed_[b]
                                     ? 4096u
                                     : std::max(1u, (cbuf_max_byte_offset_[b] + 15u) / 16u);
                os << "@group(0) @binding(" << b << ") var<uniform> cbuf" << b << ": array<vec4<u32>, " << vecs << ">;\n";
            }
        }
        for (u32 s = 0; s < 8; ++s) {
            if ((used_ssbo_mask_ >> s) & 1u) {
                const char* access = (opts_.stage == GpuShaderStage::Vertex) ? "read" : "read_write";
                os << "@group(0) @binding(" << (16u + s) << ") var<storage, " << access << "> ssbo" << s << ": array<u32>;\n";
            }
        }

        // 2. Bind Group 1: Sampled Textures (@binding(2*i)) & Samplers (@binding(2*i + 1))
        for (const auto& t : textures_) {
            os << "@group(1) @binding(" << (t.binding_index * 2u) << ") var tex" << t.binding_index
               << ": " << WgslTextureTypeName(t.dim, t.is_depth) << ";\n";
            os << "@group(1) @binding(" << (t.binding_index * 2u + 1u) << ") var samp" << t.binding_index
               << ": " << (t.is_depth ? "sampler_comparison" : "sampler") << ";\n";
        }

        if (uses_shared_mem_ && opts_.stage == GpuShaderStage::Compute) {
            const u32 words = std::max(1024u, (opts_.compute.shared_memory_size + 3u) / 4u);
            os << "var<workgroup> smem: array<u32, " << words << ">;\n";
        }

        // 3. Emit helper functions only if referenced
        if (uses_bfe_u32_) {
            os << "\nfn bfe_u32(val: u32, pack: u32) -> u32 {\n"
               << "    let off: u32 = pack & 0xFFu;\n"
               << "    let cnt: u32 = (pack >> 8u) & 0xFFu;\n"
               << "    if (cnt == 0u || off >= 32u) { return 0u; }\n"
               << "    let safe_cnt: u32 = min(cnt, 32u - off);\n"
               << "    return extractBits(val, off, safe_cnt);\n"
               << "}\n";
        }
        if (uses_bfe_i32_) {
            os << "\nfn bfe_i32(val: u32, pack: u32) -> u32 {\n"
               << "    let off: u32 = pack & 0xFFu;\n"
               << "    let cnt: u32 = (pack >> 8u) & 0xFFu;\n"
               << "    if (cnt == 0u) { return 0u; }\n"
               << "    if (off >= 32u) { return select(0u, 0xFFFFFFFFu, bitcast<i32>(val) < 0i); }\n"
               << "    let safe_cnt: u32 = min(cnt, 32u - off);\n"
               << "    return bitcast<u32>(extractBits(bitcast<i32>(val), off, safe_cnt));\n"
               << "}\n";
        }
        if (uses_bfi_u32_) {
            os << "\nfn bfi_u32(base: u32, ins: u32, pack: u32) -> u32 {\n"
               << "    let off: u32 = pack & 0xFFu;\n"
               << "    let cnt: u32 = (pack >> 8u) & 0xFFu;\n"
               << "    if (cnt == 0u || off >= 32u) { return base; }\n"
               << "    let safe_cnt: u32 = min(cnt, 32u - off);\n"
               << "    return insertBits(base, ins, off, safe_cnt);\n"
               << "}\n";
        }
        if (uses_prmt_) {
            os << "\nfn prmt_u32(a: u32, b: u32, sel: u32, mode: u32) -> u32 {\n"
               << "    var ctrl: u32 = sel;\n"
               << "    if (mode != 0u) {\n"
               << "        let idx: u32 = sel & 3u;\n"
               << "        if (mode == 1u) { ctrl = (0x3210u + idx * 0x1111u); }\n"
               << "    }\n"
               << "    var res: u32 = 0u;\n"
               << "    for (var i: u32 = 0u; i < 4u; i = i + 1u) {\n"
               << "        let s: u32 = (ctrl >> (i * 4u)) & 15u;\n"
               << "        let bsel: u32 = s & 7u;\n"
               << "        let src: u32 = select(a, b, (bsel & 4u) != 0u);\n"
               << "        var bv: u32 = (src >> ((bsel & 3u) * 8u)) & 0xFFu;\n"
               << "        if ((s & 8u) != 0u) { bv = select(0u, 0xFFu, (bv & 0x80u) != 0u); }\n"
               << "        res = res | (bv << (i * 8u));\n"
               << "    }\n"
               << "    return res;\n"
               << "}\n";
        }
        if (uses_lop3_) {
            os << "\nfn lop3_u32(a: u32, b: u32, c: u32, lut: u32) -> u32 {\n"
               << "    var res: u32 = 0u;\n"
               << "    if ((lut & 0x01u) != 0u) { res = res | (~a & ~b & ~c); }\n"
               << "    if ((lut & 0x02u) != 0u) { res = res | (~a & ~b &  c); }\n"
               << "    if ((lut & 0x04u) != 0u) { res = res | (~a &  b & ~c); }\n"
               << "    if ((lut & 0x08u) != 0u) { res = res | (~a &  b &  c); }\n"
               << "    if ((lut & 0x10u) != 0u) { res = res | ( a & ~b & ~c); }\n"
               << "    if ((lut & 0x20u) != 0u) { res = res | ( a & ~b &  c); }\n"
               << "    if ((lut & 0x40u) != 0u) { res = res | ( a &  b & ~c); }\n"
               << "    if ((lut & 0x80u) != 0u) { res = res | ( a &  b &  c); }\n"
               << "    return res;\n"
               << "}\n";
        }

        // 4. Stage I/O structs & entry signature
        if (opts_.stage == GpuShaderStage::Vertex) {
            const bool has_vin = (input_attr_mask_ != 0 || uses_vertex_id_ || uses_instance_id_);
            if (has_vin) {
                os << "\nstruct VertexIn {\n";
                for (u32 loc = 0; loc < 32; ++loc) {
                    if ((input_attr_mask_ >> loc) & 1u) {
                        os << "    @location(" << loc << ") attr" << loc << ": vec4<f32>,\n";
                    }
                }
                if (uses_vertex_id_) os << "    @builtin(vertex_index) vertex_id: u32,\n";
                if (uses_instance_id_) os << "    @builtin(instance_index) instance_id: u32,\n";
                os << "};\n";
            }
            os << "\nstruct VertexOut {\n"
               << "    @builtin(position) position: vec4<f32>,\n";
            for (u32 loc = 0; loc < 32; ++loc) {
                if ((output_attr_mask_ >> loc) & 1u) {
                    os << "    @location(" << loc << ") v" << loc << ": vec4<f32>,\n";
                }
            }
            os << "};\n\n@vertex\nfn main(" << (has_vin ? "in: VertexIn" : "") << ") -> VertexOut {\n";
            os << "    var out: VertexOut;\n";
            os << "    out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n";
            for (u32 loc = 0; loc < 32; ++loc) {
                if ((output_attr_mask_ >> loc) & 1u) {
                    os << "    out.v" << loc << " = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n";
                }
            }
        } else if (opts_.stage == GpuShaderStage::Fragment) {
            const bool has_fin = (input_attr_mask_ != 0 || uses_frag_coord_);
            if (has_fin) {
                os << "\nstruct FragmentIn {\n";
                if (uses_frag_coord_) os << "    @builtin(position) frag_coord: vec4<f32>,\n";
                for (u32 loc = 0; loc < 32; ++loc) {
                    if ((input_attr_mask_ >> loc) & 1u) {
                        os << "    @location(" << loc << ") v" << loc << ": vec4<f32>,\n";
                    }
                }
                os << "};\n";
            }
            os << "\nstruct FragmentOut {\n";
            for (u32 rt = 0; rt < 8; ++rt) {
                if ((color_output_mask_ >> rt) & 1u) {
                    os << "    @location(" << rt << ") color" << rt << ": vec4<f32>,\n";
                }
            }
            os << "};\n\n@fragment\nfn main(" << (has_fin ? "in: FragmentIn" : "") << ") -> FragmentOut {\n";
        } else {
            const u32 wx = std::max(1u, opts_.compute.workgroup_x);
            const u32 wy = std::max(1u, opts_.compute.workgroup_y);
            const u32 wz = std::max(1u, opts_.compute.workgroup_z);
            os << "\n@compute @workgroup_size(" << wx << ", " << wy << ", " << wz << ")\n"
               << "fn main(@builtin(local_invocation_id) tid: vec3<u32>, @builtin(workgroup_id) ctaid: vec3<u32>) {\n";
        }

        // 5. Declare local registers, predicates, CC flags, local memory
        for (u32 r : used_regs_) {
            os << "    var r" << r << ": u32 = 0u;\n";
        }
        for (u32 p : used_preds_) {
            os << "    var p" << p << ": bool = false;\n";
        }
        if (uses_cc_flags_) {
            os << "    var cc_z: bool = false;\n"
               << "    var cc_s: bool = false;\n"
               << "    var cc_c: bool = false;\n"
               << "    var cc_o: bool = false;\n";
        }
        if (uses_local_mem_) {
            os << "    var lmem: array<u32, 256>;\n";
        }

        // 6. Emit instructions (straight-line vs structured loop/switch CFG)
        if (!uses_control_flow_loop_) {
            const BasicBlock& bb = blocks_.at(entry_pc_);
            bool terminated = false;
            for (const auto& insn : bb.insns) {
                EmitInstruction(os, insn, "    ");
                if ((insn.op == MaxwellOpcode::EXIT || insn.op == MaxwellOpcode::RET) && insn.pred.IsAlwaysTrue()) {
                    terminated = true;
                    break;
                }
            }
            if (!terminated) {
                EmitEpilogue(os, "    ");
            }
        } else {
            if (uses_ssy_stack_) {
                os << "    var ssy_stack: array<u32, 8>;\n"
                   << "    var ssy_sp: u32 = 0u;\n";
            }
            os << "    var pc: u32 = " << entry_pc_ << "u;\n";
            os << "    loop {\n";
            os << "        switch (pc) {\n";
            for (const auto& [pc, bb] : blocks_) {
                os << "            case " << pc << "u: {\n";
                for (const auto& insn : bb.insns) {
                    EmitInstruction(os, insn, "                ");
                }
                if (!bb.ends_with_terminator) {
                    if (bb.fallthrough_pc != 0xFFFFFFFFu && blocks_.count(bb.fallthrough_pc) > 0) {
                        os << "                pc = " << bb.fallthrough_pc << "u;\n";
                        os << "                continue;\n";
                    } else {
                        os << "                break;\n";
                    }
                }
                os << "            }\n";
            }
            os << "            default: {\n"
               << "                break;\n"
               << "            }\n"
               << "        }\n"
               << "        break;\n"
               << "    }\n";
            EmitEpilogue(os, "    ");
        }

        os << "}\n";
        std::string wgsl = os.str();
        if (wgsl.find(kRuntimeZero) != std::string::npos) {
            wgsl += std::string("var<private> ") + kRuntimeZero + ": u32 = 0u;\n";
        }
        return wgsl;
    }

    std::string EmitMinimalFallback() const {
        if (opts_.stage == GpuShaderStage::Vertex) {
            return "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }\n";
        }
        if (opts_.stage == GpuShaderStage::Fragment) {
            return "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 1.0, 1.0); }\n";
        }
        return "@compute @workgroup_size(1, 1, 1) fn main() {}\n";
    }
};

}  // namespace

CompiledWgslShader CompileMaxwellToWgsl(
    std::span<const u8> shader_bytes,
    const ShaderCompileOptions& options) {
    ShaderHeader header{};
    std::span<const u8> code_span = shader_bytes;

    if (options.has_sph && options.stage != GpuShaderStage::Compute && shader_bytes.size() >= kMaxwellSphSize) {
        header = ShaderHeader::Parse(shader_bytes.subspan(0, kMaxwellSphSize));
        code_span = shader_bytes.subspan(kMaxwellSphSize);
    }

    WgslTranslator translator(code_span, header, options);
    return translator.Compile();
}

}  // namespace wasmnx::gpu
