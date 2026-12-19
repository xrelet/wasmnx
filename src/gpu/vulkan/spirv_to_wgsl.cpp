#include "gpu/vulkan/spirv_to_wgsl.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace wasmnx::gpu {

namespace {

inline constexpr u32 kSpirvMagic = 0x07230203u;

enum SpvOp : u16 {
    OpName = 5,
    OpMemberName = 6,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeMatrix = 24,
    OpTypeImage = 25,
    OpTypeSampler = 26,
    OpTypeSampledImage = 27,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstantTrue = 41,
    OpConstantFalse = 42,
    OpConstant = 43,
    OpConstantComposite = 44,
    OpFunction = 54,
    OpFunctionEnd = 56,
    OpVariable = 59,
    OpLoad = 61,
    OpStore = 62,
    OpAccessChain = 65,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpSampledImage = 86,
    OpImageSampleImplicitLod = 87,
    OpImageSampleExplicitLod = 88,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpBitcast = 124,
    OpFNegate = 127,
    OpIAdd = 128,
    OpFAdd = 129,
    OpISub = 130,
    OpFSub = 131,
    OpIMul = 132,
    OpFMul = 133,
    OpFDiv = 136,
    OpVectorTimesScalar = 142,
    OpMatrixTimesScalar = 143,
    OpVectorTimesMatrix = 144,
    OpMatrixTimesVector = 145,
    OpMatrixTimesMatrix = 146,
    OpDot = 148,
    OpSelect = 169,
    OpFOrdEqual = 180,
    OpFOrdNotEqual = 182,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
    OpFOrdLessThanEqual = 188,
    OpFOrdGreaterThanEqual = 190,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpKill = 252,
    OpReturn = 253,
};

struct SpvType {
    u16 op = 0;
    u32 width = 32;
    u32 signedness = 0;
    u32 elem_type = 0;
    u32 count = 0;
    u32 storage_class = 0;
    u32 dim = 1;  // Image dim: 1=2D, 2=3D, 3=Cube
    std::vector<u32> members;
};

struct SpvDecorations {
    bool has_location = false;
    u32 location = 0;
    bool has_builtin = false;
    u32 builtin = 0;
    bool has_binding = false;
    u32 binding = 0;
    bool has_set = false;
    u32 set = 0;
    bool is_block = false;
};

struct SpvVar {
    u32 id = 0;
    u32 ptr_type = 0;
    u32 storage_class = 0;
    u32 pointee_type = 0;
    std::string name;
};

struct SpvInst {
    u16 op = 0;
    std::vector<u32> ops;
};

std::string ReadSpvString(std::span<const u32> words, size_t start_idx, size_t* out_next = nullptr) {
    std::string s;
    for (size_t i = start_idx; i < words.size(); ++i) {
        u32 w = words[i];
        for (int b = 0; b < 4; ++b) {
            char c = static_cast<char>((w >> (b * 8)) & 0xFFu);
            if (c == '\0') {
                if (out_next) *out_next = i + 1;
                return s;
            }
            s.push_back(c);
        }
    }
    if (out_next) *out_next = words.size();
    return s;
}

std::string FormatFloat(f32 v) {
    if (!std::isfinite(v)) return "0.0";
    std::ostringstream os;
    os << v;
    std::string s = os.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

class SpirvTranslator {
public:
    explicit SpirvTranslator(std::span<const u32> words) : words_(words) {}

    SpirvCompileResult Run() {
        SpirvCompileResult res;
        if (words_.size() < 5 || words_[0] != kSpirvMagic) {
            res.error = "Invalid SPIR-V header or magic";
            return res;
        }

        // Parse all instructions
        bool in_func = false;
        size_t i = 5;
        while (i < words_.size()) {
            const u32 header = words_[i];
            const u16 op = static_cast<u16>(header & 0xFFFFu);
            const u16 count = static_cast<u16>(header >> 16);
            if (count == 0 || i + count > words_.size()) {
                res.error = "Truncated SPIR-V instruction";
                return res;
            }
            auto ops = words_.subspan(i + 1, count - 1);
            i += count;

            if (op == OpFunction) {
                in_func = true;
                continue;
            }
            if (op == OpFunctionEnd) {
                in_func = false;
                continue;
            }
            if (in_func) {
                body_insts_.push_back({op, std::vector<u32>(ops.begin(), ops.end())});
                continue;
            }

            switch (op) {
                case OpEntryPoint:
                    if (ops.size() >= 3) {
                        u32 em = ops[0];
                        stage_ = (em == 4) ? SpirvStage::Fragment
                               : (em == 5 ? SpirvStage::Compute : SpirvStage::Vertex);
                        entry_name_ = ReadSpvString(ops, 2);
                    }
                    break;
                case OpExecutionMode:
                    if (ops.size() >= 5 && ops[1] == 17) {  // LocalSize
                        local_x_ = std::max(1u, ops[2]);
                        local_y_ = std::max(1u, ops[3]);
                        local_z_ = std::max(1u, ops[4]);
                    }
                    break;
                case OpName:
                    if (ops.size() >= 2) names_[ops[0]] = ReadSpvString(ops, 1);
                    break;
                case OpMemberName:
                    if (ops.size() >= 3) member_names_[(static_cast<u64>(ops[0]) << 32) | ops[1]] = ReadSpvString(ops, 2);
                    break;
                case OpExtInstImport:
                    if (ops.size() >= 2 && ReadSpvString(ops, 1) == "GLSL.std.450") {
                        glsl_ext_id_ = ops[0];
                    }
                    break;
                case OpDecorate:
                    if (ops.size() >= 2) {
                        auto& d = decos_[ops[0]];
                        if (ops[1] == 2) d.is_block = true;
                        else if (ops[1] == 11 && ops.size() >= 3) { d.has_builtin = true; d.builtin = ops[2]; }
                        else if (ops[1] == 30 && ops.size() >= 3) { d.has_location = true; d.location = ops[2]; }
                        else if (ops[1] == 33 && ops.size() >= 3) { d.has_binding = true; d.binding = ops[2]; }
                        else if (ops[1] == 34 && ops.size() >= 3) { d.has_set = true; d.set = ops[2]; }
                    }
                    break;
                case OpMemberDecorate:
                    if (ops.size() >= 4 && ops[2] == 11) {
                        member_builtins_[(static_cast<u64>(ops[0]) << 32) | ops[1]] = ops[3];
                    }
                    break;
                case OpTypeVoid:
                case OpTypeBool:
                case OpTypeSampler:
                    if (!ops.empty()) types_[ops[0]] = SpvType{op, 32, 0, 0, 0, 0, 1, {}};
                    break;
                case OpTypeInt:
                    if (ops.size() >= 3) types_[ops[0]] = SpvType{op, ops[1], ops[2], 0, 0, 0, 1, {}};
                    break;
                case OpTypeFloat:
                    if (ops.size() >= 2) types_[ops[0]] = SpvType{op, ops[1], 0, 0, 0, 0, 1, {}};
                    break;
                case OpTypeVector:
                case OpTypeMatrix:
                    if (ops.size() >= 3) types_[ops[0]] = SpvType{op, 32, 0, ops[1], ops[2], 0, 1, {}};
                    break;
                case OpTypeImage:
                    if (ops.size() >= 3) types_[ops[0]] = SpvType{op, 32, 0, ops[1], 0, 0, ops[2], {}};
                    break;
                case OpTypeSampledImage:
                    if (ops.size() >= 2) types_[ops[0]] = SpvType{op, 32, 0, ops[1], 0, 0, 1, {}};
                    break;
                case OpTypeArray:
                    if (ops.size() >= 3) {
                        u32 len = const_u32_.count(ops[2]) ? const_u32_[ops[2]] : 1u;
                        types_[ops[0]] = SpvType{op, 32, 0, ops[1], len, 0, 1, {}};
                    }
                    break;
                case OpTypeRuntimeArray:
                    if (ops.size() >= 2) types_[ops[0]] = SpvType{op, 32, 0, ops[1], 0, 0, 1, {}};
                    break;
                case OpTypeStruct:
                    if (!ops.empty()) {
                        SpvType t;
                        t.op = op;
                        for (size_t m = 1; m < ops.size(); ++m) t.members.push_back(ops[m]);
                        types_[ops[0]] = std::move(t);
                        struct_ids_.push_back(ops[0]);
                    }
                    break;
                case OpTypePointer:
                    if (ops.size() >= 3) types_[ops[0]] = SpvType{op, 32, 0, ops[2], 0, ops[1], 1, {}};
                    break;
                case OpConstantTrue:
                    if (ops.size() >= 2) const_expr_[ops[1]] = "true";
                    break;
                case OpConstantFalse:
                    if (ops.size() >= 2) const_expr_[ops[1]] = "false";
                    break;
                case OpConstant:
                    if (ops.size() >= 3) {
                        u32 tid = ops[0], cid = ops[1], val = ops[2];
                        const auto& ty = types_[tid];
                        if (ty.op == OpTypeFloat) {
                            f32 f = 0.0f;
                            std::memcpy(&f, &val, sizeof(f32));
                            const_expr_[cid] = FormatFloat(f);
                        } else if (ty.op == OpTypeInt && ty.signedness == 1) {
                            const_expr_[cid] = std::to_string(static_cast<i32>(val));
                            const_u32_[cid] = val;
                        } else {
                            const_expr_[cid] = std::to_string(val) + "u";
                            const_u32_[cid] = val;
                        }
                    }
                    break;
                case OpConstantComposite:
                    if (ops.size() >= 3) {
                        std::string s = WgslType(ops[0]) + "(";
                        for (size_t k = 2; k < ops.size(); ++k) {
                            if (k > 2) s += ", ";
                            s += const_expr_.count(ops[k]) ? const_expr_[ops[k]] : "0.0";
                        }
                        s += ")";
                        const_expr_[ops[1]] = std::move(s);
                    }
                    break;
                case OpVariable:
                    if (ops.size() >= 3) {
                        SpvVar v;
                        v.ptr_type = ops[0];
                        v.id = ops[1];
                        v.storage_class = ops[2];
                        v.pointee_type = types_[v.ptr_type].elem_type;
                        v.name = names_.count(v.id) && !names_[v.id].empty()
                            ? names_[v.id]
                            : ("v_" + std::to_string(v.id));
                        vars_[v.id] = v;
                        var_order_.push_back(v.id);
                    }
                    break;
                default:
                    break;
            }
        }

        res.stage = stage_;
        res.entry_point = "main";
        res.wgsl = EmitWgsl();
        res.success = true;
        return res;
    }

private:
    std::string StructName(u32 tid) const {
        if (auto it = names_.find(tid); it != names_.end() && !it->second.empty()) return it->second;
        return "SpvStruct_" + std::to_string(tid);
    }

    std::string MemberName(u32 st_id, u32 idx) const {
        auto it = member_names_.find((static_cast<u64>(st_id) << 32) | idx);
        if (it != member_names_.end() && !it->second.empty()) return it->second;
        return "m" + std::to_string(idx);
    }

    std::string WgslType(u32 tid) const {
        auto it = types_.find(tid);
        if (it == types_.end()) return "f32";
        const auto& t = it->second;
        switch (t.op) {
            case OpTypeVoid:  return "void";
            case OpTypeBool:  return "bool";
            case OpTypeInt:   return t.signedness ? "i32" : "u32";
            case OpTypeFloat: return "f32";
            case OpTypeVector:
                return "vec" + std::to_string(t.count) + "<" + WgslType(t.elem_type) + ">";
            case OpTypeMatrix: {
                u32 rows = types_.count(t.elem_type) ? types_.at(t.elem_type).count : 4u;
                return "mat" + std::to_string(t.count) + "x" + std::to_string(rows) + "<f32>";
            }
            case OpTypeArray:
                return "array<" + WgslType(t.elem_type) + ", " + std::to_string(std::max(1u, t.count)) + ">";
            case OpTypeRuntimeArray:
                return "array<" + WgslType(t.elem_type) + ">";
            case OpTypeStruct:
                return StructName(tid);
            case OpTypeImage:
                return (t.dim == 3) ? "texture_cube<f32>" : "texture_2d<f32>";
            case OpTypeSampledImage:
                return WgslType(t.elem_type);
            case OpTypeSampler:
                return "sampler";
            default:
                return "f32";
        }
    }

    bool IsBuiltinPerVertexStruct(u32 tid) const {
        auto it = types_.find(tid);
        if (it == types_.end() || it->second.op != OpTypeStruct) return false;
        for (size_t m = 0; m < it->second.members.size(); ++m) {
            if (member_builtins_.count((static_cast<u64>(tid) << 32) | m)) return true;
        }
        return false;
    }

    std::string EmitWgsl() {
        std::ostringstream os;
        os << "// WasmNX SPIR-V -> WGSL\n";

        // Emit non-builtin structs (UBOs, SSBOs, user structs)
        for (u32 sid : struct_ids_) {
            if (IsBuiltinPerVertexStruct(sid)) continue;
            const auto& st = types_[sid];
            os << "struct " << StructName(sid) << " {\n";
            for (size_t m = 0; m < st.members.size(); ++m) {
                os << "    " << MemberName(sid, static_cast<u32>(m)) << ": " << WgslType(st.members[m]) << ",\n";
            }
            os << "};\n\n";
        }

        // Categorize global variables
        std::vector<u32> in_vars, out_vars;
        std::unordered_map<u32, std::string> var_expr;
        std::unordered_map<u32, std::string> sampler_tex_name;
        std::unordered_map<u32, std::string> sampler_samp_name;
        u32 next_tex_slot = 0;

        for (u32 vid : var_order_) {
            const auto& v = vars_[vid];
            const auto& d = decos_[vid];
            if (v.storage_class == 1) {  // Input
                in_vars.push_back(vid);
            } else if (v.storage_class == 3) {  // Output
                if (!IsBuiltinPerVertexStruct(v.pointee_type)) {
                    out_vars.push_back(vid);
                } else {
                    var_expr[vid] = "_out";
                }
            } else if (v.storage_class == 2 || v.storage_class == 9) {  // Uniform / PushConstant
                u32 b = d.has_binding ? d.binding : 0u;
                os << "@group(0) @binding(" << b << ") var<uniform> " << v.name << ": "
                   << WgslType(v.pointee_type) << ";\n";
                var_expr[vid] = v.name;
            } else if (v.storage_class == 12) {  // StorageBuffer
                u32 b = d.has_binding ? d.binding : 0u;
                os << "@group(0) @binding(" << (16u + b) << ") var<storage, read_write> " << v.name
                   << ": " << WgslType(v.pointee_type) << ";\n";
                var_expr[vid] = v.name;
            } else if (v.storage_class == 0) {  // UniformConstant (SampledImage / Image / Sampler)
                u32 slot = d.has_binding ? d.binding : next_tex_slot++;
                const auto& pty = types_[v.pointee_type];
                if (pty.op == OpTypeSampledImage || pty.op == OpTypeImage) {
                    std::string tname = "_tex_" + v.name;
                    std::string sname = "_samp_" + v.name;
                    os << "@group(1) @binding(" << (slot * 2u) << ") var " << tname << ": "
                       << WgslType(v.pointee_type) << ";\n";
                    os << "@group(1) @binding(" << (slot * 2u + 1u) << ") var " << sname << ": sampler;\n";
                    sampler_tex_name[vid] = tname;
                    sampler_samp_name[vid] = sname;
                    var_expr[vid] = tname;
                }
            }
        }
        os << "\n";

        // Emit IO structs
        const bool is_vs = (stage_ == SpirvStage::Vertex);
        const bool is_fs = (stage_ == SpirvStage::Fragment);
        if (is_vs || is_fs) {
            if (!in_vars.empty()) {
                os << "struct StageIn {\n";
                for (u32 vid : in_vars) {
                    const auto& v = vars_[vid];
                    const auto& d = decos_[vid];
                    if (d.has_builtin && d.builtin == 42) {
                        os << "    @builtin(vertex_index) " << v.name << ": u32,\n";
                    } else if (d.has_builtin && d.builtin == 43) {
                        os << "    @builtin(instance_index) " << v.name << ": u32,\n";
                    } else if (d.has_builtin && d.builtin == 15) {
                        os << "    @builtin(position) " << v.name << ": vec4<f32>,\n";
                    } else {
                        os << "    @location(" << d.location << ") " << v.name << ": " << WgslType(v.pointee_type) << ",\n";
                    }
                    var_expr[vid] = "_in." + v.name;
                }
                os << "};\n\n";
            }

            os << "struct StageOut {\n";
            if (is_vs) {
                os << "    @builtin(position) gl_Position: vec4<f32>,\n";
            }
            for (u32 vid : out_vars) {
                const auto& v = vars_[vid];
                const auto& d = decos_[vid];
                if (d.has_builtin && d.builtin == 0) {
                    var_expr[vid] = "_out.gl_Position";
                } else {
                    os << "    @location(" << d.location << ") " << v.name << ": " << WgslType(v.pointee_type) << ",\n";
                    var_expr[vid] = "_out." + v.name;
                }
            }
            os << "};\n\n";
        }

        // Entry point header
        if (is_vs) {
            os << "@vertex\nfn main(" << (!in_vars.empty() ? "_in: StageIn" : "") << ") -> StageOut {\n";
            os << "    var _out: StageOut;\n";
            os << "    _out.gl_Position = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n";
        } else if (is_fs) {
            os << "@fragment\nfn main(" << (!in_vars.empty() ? "_in: StageIn" : "") << ") -> StageOut {\n";
            os << "    var _out: StageOut;\n";
        } else {
            os << "@compute @workgroup_size(" << local_x_ << ", " << local_y_ << ", " << local_z_ << ")\n";
            os << "fn main(@builtin(global_invocation_id) _gid: vec3<u32>) {\n";
        }

        // SSA translation of function body
        std::unordered_map<u32, std::string> ssa = const_expr_;
        for (const auto& [vid, expr] : var_expr) ssa[vid] = expr;
        std::unordered_map<u32, u32> ptr_to_var;
        for (u32 vid : var_order_) ptr_to_var[vid] = vid;
        std::unordered_map<u32, u32> sampled_img_var;

        auto val = [&](u32 id) -> std::string {
            auto it = ssa.find(id);
            return it != ssa.end() ? it->second : ("_v" + std::to_string(id));
        };

        for (const auto& inst : body_insts_) {
            const auto& o = inst.ops;
            switch (inst.op) {
                case OpVariable:
                    if (o.size() >= 3) {
                        u32 pt = types_[o[0]].elem_type;
                        std::string vname = "_l" + std::to_string(o[1]);
                        os << "    var " << vname << ": " << WgslType(pt) << ";\n";
                        ssa[o[1]] = vname;
                    }
                    break;
                case OpAccessChain:
                    if (o.size() >= 4) {
                        u32 res_id = o[1];
                        u32 base_id = o[2];
                        std::string expr = val(base_id);
                        u32 cur_tid = 0;
                        if (vars_.count(base_id)) cur_tid = vars_[base_id].pointee_type;
                        for (size_t k = 3; k < o.size(); ++k) {
                            u32 idx_id = o[k];
                            u32 idx_val = const_u32_.count(idx_id) ? const_u32_[idx_id] : 0u;
                            if (types_.count(cur_tid) && types_[cur_tid].op == OpTypeStruct) {
                                auto mb = member_builtins_.find((static_cast<u64>(cur_tid) << 32) | idx_val);
                                if (mb != member_builtins_.end() && mb->second == 0) {
                                    expr = "_out.gl_Position";
                                } else {
                                    expr += "." + MemberName(cur_tid, idx_val);
                                }
                                if (idx_val < types_[cur_tid].members.size()) cur_tid = types_[cur_tid].members[idx_val];
                            } else {
                                expr += "[" + val(idx_id) + "]";
                                if (types_.count(cur_tid)) cur_tid = types_[cur_tid].elem_type;
                            }
                        }
                        ssa[res_id] = expr;
                    }
                    break;
                case OpLoad:
                    if (o.size() >= 3) {
                        if (sampler_tex_name.count(o[2])) {
                            sampled_img_var[o[1]] = o[2];
                            ssa[o[1]] = sampler_tex_name[o[2]];
                        } else {
                            ssa[o[1]] = val(o[2]);
                        }
                    }
                    break;
                case OpStore:
                    if (o.size() >= 2) {
                        os << "    " << val(o[0]) << " = " << val(o[1]) << ";\n";
                    }
                    break;
                case OpCompositeConstruct:
                    if (o.size() >= 3) {
                        std::string e = WgslType(o[0]) + "(";
                        for (size_t k = 2; k < o.size(); ++k) {
                            if (k > 2) e += ", ";
                            e += val(o[k]);
                        }
                        e += ")";
                        ssa[o[1]] = std::move(e);
                    }
                    break;
                case OpCompositeExtract:
                    if (o.size() >= 4) {
                        constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
                        u32 idx = o[3];
                        ssa[o[1]] = (idx < 4) ? ("(" + val(o[2]) + ")." + std::string(1, kSwiz[idx]))
                                              : ("(" + val(o[2]) + ")[" + std::to_string(idx) + "]");
                    }
                    break;
                case OpVectorShuffle:
                    if (o.size() >= 5) {
                        std::string e = WgslType(o[0]) + "(";
                        u32 v1_cnt = 4;
                        constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
                        for (size_t k = 4; k < o.size(); ++k) {
                            if (k > 4) e += ", ";
                            u32 c = o[k];
                            if (c < v1_cnt) e += "(" + val(o[2]) + ")." + std::string(1, kSwiz[c & 3]);
                            else e += "(" + val(o[3]) + ")." + std::string(1, kSwiz[(c - v1_cnt) & 3]);
                        }
                        e += ")";
                        ssa[o[1]] = std::move(e);
                    }
                    break;
                case OpSampledImage:
                    if (o.size() >= 4 && sampled_img_var.count(o[2])) {
                        sampled_img_var[o[1]] = sampled_img_var[o[2]];
                    }
                    break;
                case OpImageSampleImplicitLod:
                    if (o.size() >= 4) {
                        u32 vid = sampled_img_var.count(o[2]) ? sampled_img_var[o[2]] : 0;
                        std::string tn = sampler_tex_name.count(vid) ? sampler_tex_name[vid] : val(o[2]);
                        std::string sn = sampler_samp_name.count(vid) ? sampler_samp_name[vid] : "_samp";
                        ssa[o[1]] = is_vs
                            ? ("textureSampleLevel(" + tn + ", " + sn + ", " + val(o[3]) + ", 0.0)")
                            : ("textureSample(" + tn + ", " + sn + ", " + val(o[3]) + ")");
                    }
                    break;
                case OpImageSampleExplicitLod:
                    if (o.size() >= 6) {
                        u32 vid = sampled_img_var.count(o[2]) ? sampled_img_var[o[2]] : 0;
                        std::string tn = sampler_tex_name.count(vid) ? sampler_tex_name[vid] : val(o[2]);
                        std::string sn = sampler_samp_name.count(vid) ? sampler_samp_name[vid] : "_samp";
                        ssa[o[1]] = "textureSampleLevel(" + tn + ", " + sn + ", " + val(o[3]) + ", " + val(o[5]) + ")";
                    }
                    break;
                case OpFNegate:
                    if (o.size() >= 3) ssa[o[1]] = "(-" + val(o[2]) + ")";
                    break;
                case OpFAdd: case OpIAdd:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " + " + val(o[3]) + ")";
                    break;
                case OpFSub: case OpISub:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " - " + val(o[3]) + ")";
                    break;
                case OpFMul: case OpIMul: case OpVectorTimesScalar: case OpMatrixTimesScalar:
                case OpVectorTimesMatrix: case OpMatrixTimesVector: case OpMatrixTimesMatrix:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " * " + val(o[3]) + ")";
                    break;
                case OpFDiv:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " / " + val(o[3]) + ")";
                    break;
                case OpDot:
                    if (o.size() >= 4) ssa[o[1]] = "dot(" + val(o[2]) + ", " + val(o[3]) + ")";
                    break;
                case OpConvertSToF: case OpConvertUToF:
                    if (o.size() >= 3) ssa[o[1]] = WgslType(o[0]) + "(" + val(o[2]) + ")";
                    break;
                case OpConvertFToS: case OpConvertFToU:
                    if (o.size() >= 3) ssa[o[1]] = WgslType(o[0]) + "(" + val(o[2]) + ")";
                    break;
                case OpBitcast:
                    if (o.size() >= 3) ssa[o[1]] = "bitcast<" + WgslType(o[0]) + ">(" + val(o[2]) + ")";
                    break;
                case OpSelect:
                    if (o.size() >= 5) ssa[o[1]] = "select(" + val(o[4]) + ", " + val(o[3]) + ", " + val(o[2]) + ")";
                    break;
                case OpFOrdEqual:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " == " + val(o[3]) + ")";
                    break;
                case OpFOrdNotEqual:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " != " + val(o[3]) + ")";
                    break;
                case OpFOrdLessThan:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " < " + val(o[3]) + ")";
                    break;
                case OpFOrdGreaterThan:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " > " + val(o[3]) + ")";
                    break;
                case OpFOrdLessThanEqual:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " <= " + val(o[3]) + ")";
                    break;
                case OpFOrdGreaterThanEqual:
                    if (o.size() >= 4) ssa[o[1]] = "(" + val(o[2]) + " >= " + val(o[3]) + ")";
                    break;
                case OpExtInst:
                    if (o.size() >= 5 && o[2] == glsl_ext_id_) {
                        u32 fn = o[3];
                        auto a = [&](size_t idx) { return (4 + idx < o.size()) ? val(o[4 + idx]) : "0.0"; };
                        switch (fn) {
                            case 4:  ssa[o[1]] = "abs(" + a(0) + ")"; break;
                            case 8:  ssa[o[1]] = "floor(" + a(0) + ")"; break;
                            case 10: ssa[o[1]] = "fract(" + a(0) + ")"; break;
                            case 13: ssa[o[1]] = "sin(" + a(0) + ")"; break;
                            case 14: ssa[o[1]] = "cos(" + a(0) + ")"; break;
                            case 26: ssa[o[1]] = "pow(" + a(0) + ", " + a(1) + ")"; break;
                            case 31: ssa[o[1]] = "sqrt(" + a(0) + ")"; break;
                            case 32: ssa[o[1]] = "inverseSqrt(" + a(0) + ")"; break;
                            case 37: ssa[o[1]] = "min(" + a(0) + ", " + a(1) + ")"; break;
                            case 40: ssa[o[1]] = "max(" + a(0) + ", " + a(1) + ")"; break;
                            case 43: ssa[o[1]] = "clamp(" + a(0) + ", " + a(1) + ", " + a(2) + ")"; break;
                            case 46: ssa[o[1]] = "mix(" + a(0) + ", " + a(1) + ", " + a(2) + ")"; break;
                            case 50: ssa[o[1]] = "fma(" + a(0) + ", " + a(1) + ", " + a(2) + ")"; break;
                            case 66: ssa[o[1]] = "length(" + a(0) + ")"; break;
                            case 69: ssa[o[1]] = "normalize(" + a(0) + ")"; break;
                            default: ssa[o[1]] = a(0); break;
                        }
                    }
                    break;
                case OpKill:
                    os << "    discard;\n";
                    break;
                default:
                    break;
            }
        }

        if (is_vs || is_fs) {
            os << "    return _out;\n";
        }
        os << "}\n";
        return os.str();
    }

    std::span<const u32> words_;
    SpirvStage stage_ = SpirvStage::Vertex;
    std::string entry_name_ = "main";
    u32 glsl_ext_id_ = 0;
    u32 local_x_ = 1, local_y_ = 1, local_z_ = 1;

    std::unordered_map<u32, std::string> names_;
    std::unordered_map<u64, std::string> member_names_;
    std::unordered_map<u64, u32> member_builtins_;
    std::unordered_map<u32, SpvDecorations> decos_;
    std::unordered_map<u32, SpvType> types_;
    std::vector<u32> struct_ids_;
    std::unordered_map<u32, std::string> const_expr_;
    std::unordered_map<u32, u32> const_u32_;
    std::unordered_map<u32, SpvVar> vars_;
    std::vector<u32> var_order_;
    std::vector<SpvInst> body_insts_;
};

}  // namespace

SpirvCompileResult CompileSpirvToWgsl(std::span<const u32> spirv_words) {
    SpirvTranslator tr(spirv_words);
    return tr.Run();
}

SpirvCompileResult CompileSpirvToWgsl(std::span<const u8> spirv_bytes) {
    if (spirv_bytes.size() < 20 || (spirv_bytes.size() % 4) != 0) {
        SpirvCompileResult r;
        r.error = "Invalid SPIR-V byte length";
        return r;
    }
    std::vector<u32> words(spirv_bytes.size() / 4);
    std::memcpy(words.data(), spirv_bytes.data(), spirv_bytes.size());
    return CompileSpirvToWgsl(words);
}

}  // namespace wasmnx::gpu
