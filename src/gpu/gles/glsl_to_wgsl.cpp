#include "gpu/gles/glsl_to_wgsl.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <unordered_set>

namespace wasmnx::gpu {

namespace {

// ============================================================================
// Type helpers & std140 / WGSL uniform layout rules
// ============================================================================

GlslDataType ParseBuiltinType(std::string_view name) {
    if (name == "void") return GlslDataType::Void;
    if (name == "bool") return GlslDataType::Bool;
    if (name == "int") return GlslDataType::Int;
    if (name == "uint") return GlslDataType::Uint;
    if (name == "float" || name == "double") return GlslDataType::Float;
    if (name == "vec2" || name == "dvec2") return GlslDataType::Vec2;
    if (name == "vec3" || name == "dvec3") return GlslDataType::Vec3;
    if (name == "vec4" || name == "dvec4") return GlslDataType::Vec4;
    if (name == "ivec2") return GlslDataType::IVec2;
    if (name == "ivec3") return GlslDataType::IVec3;
    if (name == "ivec4") return GlslDataType::IVec4;
    if (name == "uvec2") return GlslDataType::UVec2;
    if (name == "uvec3") return GlslDataType::UVec3;
    if (name == "uvec4") return GlslDataType::UVec4;
    if (name == "bvec2") return GlslDataType::BVec2;
    if (name == "bvec3") return GlslDataType::BVec3;
    if (name == "bvec4") return GlslDataType::BVec4;
    if (name == "mat2" || name == "mat2x2") return GlslDataType::Mat2;
    if (name == "mat3" || name == "mat3x3") return GlslDataType::Mat3;
    if (name == "mat4" || name == "mat4x4") return GlslDataType::Mat4;
    if (name == "sampler2D" || name == "samplerExternalOES") return GlslDataType::Sampler2D;
    if (name == "samplerCube") return GlslDataType::SamplerCube;
    if (name == "sampler2DArray") return GlslDataType::Sampler2DArray;
    if (name == "sampler3D") return GlslDataType::Sampler3D;
    if (name == "sampler2DShadow") return GlslDataType::Sampler2DShadow;
    if (name == "isampler2D") return GlslDataType::ISampler2D;
    if (name == "usampler2D") return GlslDataType::USampler2D;
    return GlslDataType::Unknown;
}

bool IsSamplerType(GlslDataType t) {
    switch (t) {
        case GlslDataType::Sampler2D:
        case GlslDataType::SamplerCube:
        case GlslDataType::Sampler2DArray:
        case GlslDataType::Sampler3D:
        case GlslDataType::Sampler2DShadow:
        case GlslDataType::ISampler2D:
        case GlslDataType::USampler2D:
            return true;
        default:
            return false;
    }
}

bool IsIntegerType(GlslDataType t) {
    switch (t) {
        case GlslDataType::Int:
        case GlslDataType::Uint:
        case GlslDataType::IVec2:
        case GlslDataType::IVec3:
        case GlslDataType::IVec4:
        case GlslDataType::UVec2:
        case GlslDataType::UVec3:
        case GlslDataType::UVec4:
            return true;
        default:
            return false;
    }
}

std::string WgslTypeName(GlslDataType t, std::string_view struct_name = {}) {
    switch (t) {
        case GlslDataType::Void:            return "void";
        case GlslDataType::Bool:            return "bool";
        case GlslDataType::Int:             return "i32";
        case GlslDataType::Uint:            return "u32";
        case GlslDataType::Float:           return "f32";
        case GlslDataType::Vec2:            return "vec2<f32>";
        case GlslDataType::Vec3:            return "vec3<f32>";
        case GlslDataType::Vec4:            return "vec4<f32>";
        case GlslDataType::IVec2:           return "vec2<i32>";
        case GlslDataType::IVec3:           return "vec3<i32>";
        case GlslDataType::IVec4:           return "vec4<i32>";
        case GlslDataType::UVec2:           return "vec2<u32>";
        case GlslDataType::UVec3:           return "vec3<u32>";
        case GlslDataType::UVec4:           return "vec4<u32>";
        case GlslDataType::BVec2:           return "vec2<bool>";
        case GlslDataType::BVec3:           return "vec3<bool>";
        case GlslDataType::BVec4:           return "vec4<bool>";
        case GlslDataType::Mat2:            return "mat2x2<f32>";
        case GlslDataType::Mat3:            return "mat3x3<f32>";
        case GlslDataType::Mat4:            return "mat4x4<f32>";
        case GlslDataType::Sampler2D:       return "texture_2d<f32>";
        case GlslDataType::SamplerCube:     return "texture_cube<f32>";
        case GlslDataType::Sampler2DArray:  return "texture_2d_array<f32>";
        case GlslDataType::Sampler3D:       return "texture_3d<f32>";
        case GlslDataType::Sampler2DShadow: return "texture_depth_2d";
        case GlslDataType::ISampler2D:      return "texture_2d<i32>";
        case GlslDataType::USampler2D:      return "texture_2d<u32>";
        case GlslDataType::Struct:          return std::string(struct_name);
        case GlslDataType::Unknown:         return "f32";
    }
    return "f32";
}

// Host-shareable WGSL type used inside var<uniform> structs
std::string WgslUniformTypeName(GlslDataType t, std::string_view struct_name = {}) {
    switch (t) {
        case GlslDataType::Bool:  return "u32";
        case GlslDataType::BVec2: return "vec2<u32>";
        case GlslDataType::BVec3: return "vec3<u32>";
        case GlslDataType::BVec4: return "vec4<u32>";
        default:                  return WgslTypeName(t, struct_name);
    }
}

// For uniform arrays, WGSL requires 16-byte element stride.
// Scalar/vec2/vec3 arrays are packed into vec4<T> elements and swizzled on read.
std::string WgslUniformArrayElemType(GlslDataType t, std::string_view struct_name, std::string& out_swizzle) {
    out_swizzle.clear();
    switch (t) {
        case GlslDataType::Float: out_swizzle = ".x";   return "vec4<f32>";
        case GlslDataType::Vec2:  out_swizzle = ".xy";  return "vec4<f32>";
        case GlslDataType::Vec3:  out_swizzle = ".xyz"; return "vec4<f32>";
        case GlslDataType::Vec4:  return "vec4<f32>";
        case GlslDataType::Int:   out_swizzle = ".x";   return "vec4<i32>";
        case GlslDataType::IVec2: out_swizzle = ".xy";  return "vec4<i32>";
        case GlslDataType::IVec3: out_swizzle = ".xyz"; return "vec4<i32>";
        case GlslDataType::IVec4: return "vec4<i32>";
        case GlslDataType::Uint:
        case GlslDataType::Bool:  out_swizzle = ".x";   return "vec4<u32>";
        case GlslDataType::UVec2:
        case GlslDataType::BVec2: out_swizzle = ".xy";  return "vec4<u32>";
        case GlslDataType::UVec3:
        case GlslDataType::BVec3: out_swizzle = ".xyz"; return "vec4<u32>";
        case GlslDataType::UVec4:
        case GlslDataType::BVec4: return "vec4<u32>";
        case GlslDataType::Mat2:  return "mat2x4<f32>";
        case GlslDataType::Mat3:  return "mat3x3<f32>";
        case GlslDataType::Mat4:  return "mat4x4<f32>";
        case GlslDataType::Struct: return std::string(struct_name);
        default:                  return "vec4<f32>";
    }
}

struct TypeLayout {
    u32 align = 4;
    u32 size = 4;
    u32 components = 1;
};

TypeLayout GetUniformTypeLayout(GlslDataType t) {
    switch (t) {
        case GlslDataType::Bool:
        case GlslDataType::Int:
        case GlslDataType::Uint:
        case GlslDataType::Float: return {4, 4, 1};
        case GlslDataType::Vec2:
        case GlslDataType::IVec2:
        case GlslDataType::UVec2:
        case GlslDataType::BVec2: return {8, 8, 2};
        case GlslDataType::Vec3:
        case GlslDataType::IVec3:
        case GlslDataType::UVec3:
        case GlslDataType::BVec3: return {16, 12, 3};
        case GlslDataType::Vec4:
        case GlslDataType::IVec4:
        case GlslDataType::UVec4:
        case GlslDataType::BVec4: return {16, 16, 4};
        case GlslDataType::Mat2:  return {8, 16, 4};
        case GlslDataType::Mat3:  return {16, 48, 9};
        case GlslDataType::Mat4:  return {16, 64, 16};
        default:                  return {16, 16, 4};
    }
}

u32 AlignUp(u32 v, u32 a) {
    return a == 0 ? v : ((v + a - 1u) / a) * a;
}

bool IsWgslReservedWord(std::string_view s) {
    static const std::unordered_set<std::string_view> kReserved = {
        "var", "let", "fn", "alias", "override", "ptr", "ref", "type", "module",
        "private", "workgroup", "storage", "function", "read", "write", "read_write",
        "target", "diagnostic", "enable", "requires", "loop", "continuing", "fallthrough",
        "f32", "i32", "u32", "f16", "array", "atomic", "sampler",
    };
    return kReserved.count(s) > 0;
}

std::string SanitizeIdent(std::string_view s) {
    if (IsWgslReservedWord(s)) {
        return std::string("_gl_") + std::string(s);
    }
    return std::string(s);
}

// ============================================================================
// Minimal GLSL Preprocessor (#version, #define, #ifdef/#if/#elif/#else/#endif)
// ============================================================================

struct MacroDef {
    bool is_func = false;
    std::vector<std::string> params;
    std::string body;
};

std::string StripCommentsAndJoinLines(std::string_view src) {
    std::string joined;
    joined.reserve(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i] == '\\' && i + 1 < src.size()) {
            if (src[i + 1] == '\n') {
                ++i;
                continue;
            }
            if (src[i + 1] == '\r' && i + 2 < src.size() && src[i + 2] == '\n') {
                i += 2;
                continue;
            }
        }
        joined.push_back(src[i]);
    }

    std::string out;
    out.reserve(joined.size());
    bool in_block = false;
    for (size_t i = 0; i < joined.size(); ++i) {
        if (in_block) {
            if (joined[i] == '*' && i + 1 < joined.size() && joined[i + 1] == '/') {
                in_block = false;
                ++i;
                out.push_back(' ');
            } else if (joined[i] == '\n') {
                out.push_back('\n');
            }
            continue;
        }
        if (joined[i] == '/' && i + 1 < joined.size() && joined[i + 1] == '/') {
            while (i < joined.size() && joined[i] != '\n') ++i;
            if (i < joined.size()) out.push_back('\n');
            continue;
        }
        if (joined[i] == '/' && i + 1 < joined.size() && joined[i + 1] == '*') {
            in_block = true;
            ++i;
            continue;
        }
        out.push_back(joined[i]);
    }
    return out;
}

std::string Trim(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string ExpandMacros(std::string_view line,
                         const std::unordered_map<std::string, MacroDef>& macros,
                         int depth = 0) {
    if (macros.empty() || depth > 12) return std::string(line);
    std::string out;
    out.reserve(line.size());
    size_t i = 0;
    while (i < line.size()) {
        if (std::isalpha(static_cast<unsigned char>(line[i])) || line[i] == '_') {
            size_t start = i;
            while (i < line.size() && (std::isalnum(static_cast<unsigned char>(line[i])) || line[i] == '_')) {
                ++i;
            }
            std::string ident(line.substr(start, i - start));
            auto it = macros.find(ident);
            if (it == macros.end()) {
                out += ident;
                continue;
            }
            if (!it->second.is_func) {
                out += ExpandMacros(it->second.body, macros, depth + 1);
                continue;
            }
            // Function-like macro: expect '('
            size_t j = i;
            while (j < line.size() && std::isspace(static_cast<unsigned char>(line[j]))) ++j;
            if (j >= line.size() || line[j] != '(') {
                out += ident;
                continue;
            }
            ++j;
            std::vector<std::string> args;
            std::string cur;
            int paren = 0;
            while (j < line.size()) {
                char c = line[j++];
                if (c == '(') {
                    ++paren;
                    cur.push_back(c);
                } else if (c == ')') {
                    if (paren == 0) {
                        if (!cur.empty() || !args.empty()) args.push_back(Trim(cur));
                        break;
                    }
                    --paren;
                    cur.push_back(c);
                } else if (c == ',' && paren == 0) {
                    args.push_back(Trim(cur));
                    cur.clear();
                } else {
                    cur.push_back(c);
                }
            }
            i = j;
            std::unordered_map<std::string, std::string> param_map;
            for (size_t p = 0; p < it->second.params.size() && p < args.size(); ++p) {
                param_map[it->second.params[p]] = ExpandMacros(args[p], macros, depth + 1);
            }
            std::string substituted;
            const std::string& body = it->second.body;
            for (size_t k = 0; k < body.size();) {
                if (std::isalpha(static_cast<unsigned char>(body[k])) || body[k] == '_') {
                    size_t s = k;
                    while (k < body.size() && (std::isalnum(static_cast<unsigned char>(body[k])) || body[k] == '_')) {
                        ++k;
                    }
                    std::string tok = body.substr(s, k - s);
                    auto pit = param_map.find(tok);
                    substituted += (pit != param_map.end()) ? pit->second : tok;
                } else {
                    substituted.push_back(body[k++]);
                }
            }
            out += ExpandMacros(substituted, macros, depth + 1);
        } else {
            out.push_back(line[i++]);
        }
    }
    return out;
}

class PpExprEval {
public:
    PpExprEval(std::string_view expr, const std::unordered_map<std::string, MacroDef>& macros)
        : s_(expr), macros_(macros) {}

    i64 Eval() { return ParseOr(); }

private:
    void SkipWs() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool Match(std::string_view tok) {
        SkipWs();
        if (s_.substr(pos_, tok.size()) == tok) {
            pos_ += tok.size();
            return true;
        }
        return false;
    }

    i64 ParseOr() {
        i64 v = ParseAnd();
        while (Match("||")) v = (ParseAnd() != 0 || v != 0) ? 1 : 0;
        return v;
    }

    i64 ParseAnd() {
        i64 v = ParseEq();
        while (Match("&&")) v = (ParseEq() != 0 && v != 0) ? 1 : 0;
        return v;
    }

    i64 ParseEq() {
        i64 v = ParseRel();
        for (;;) {
            if (Match("==")) v = (v == ParseRel()) ? 1 : 0;
            else if (Match("!=")) v = (v != ParseRel()) ? 1 : 0;
            else break;
        }
        return v;
    }

    i64 ParseRel() {
        i64 v = ParseAdd();
        for (;;) {
            if (Match("<=")) v = (v <= ParseAdd()) ? 1 : 0;
            else if (Match(">=")) v = (v >= ParseAdd()) ? 1 : 0;
            else if (Match("<")) v = (v < ParseAdd()) ? 1 : 0;
            else if (Match(">")) v = (v > ParseAdd()) ? 1 : 0;
            else break;
        }
        return v;
    }

    i64 ParseAdd() {
        i64 v = ParseMul();
        for (;;) {
            if (Match("+")) v += ParseMul();
            else if (Match("-")) v -= ParseMul();
            else break;
        }
        return v;
    }

    i64 ParseMul() {
        i64 v = ParseUnary();
        for (;;) {
            if (Match("*")) v *= ParseUnary();
            else if (Match("/")) {
                i64 d = ParseUnary();
                v = d != 0 ? (v / d) : 0;
            } else break;
        }
        return v;
    }

    i64 ParseUnary() {
        SkipWs();
        if (Match("!")) return ParseUnary() == 0 ? 1 : 0;
        if (Match("-")) return -ParseUnary();
        if (Match("+")) return ParseUnary();
        if (Match("(")) {
            i64 v = ParseOr();
            Match(")");
            return v;
        }
        SkipWs();
        if (pos_ < s_.size() && (std::isalpha(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_')) {
            size_t st = pos_;
            while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_')) ++pos_;
            std::string ident(s_.substr(st, pos_ - st));
            if (ident == "defined") {
                bool paren = Match("(");
                SkipWs();
                size_t ms = pos_;
                while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_')) ++pos_;
                std::string mname(s_.substr(ms, pos_ - ms));
                if (paren) Match(")");
                return macros_.count(mname) ? 1 : 0;
            }
            auto it = macros_.find(ident);
            if (it != macros_.end() && !it->second.is_func) {
                PpExprEval sub(it->second.body, macros_);
                return sub.Eval();
            }
            return 0;
        }
        if (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            size_t st = pos_;
            while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])))) ++pos_;
            std::string num(s_.substr(st, pos_ - st));
            return std::strtoll(num.c_str(), nullptr, 0);
        }
        return 0;
    }

    std::string_view s_;
    const std::unordered_map<std::string, MacroDef>& macros_;
    size_t pos_ = 0;
};

struct PreprocessedGlsl {
    std::string code;
    int version = 300;
    bool is_es = true;
};

PreprocessedGlsl PreprocessGlsl(std::string_view raw_src) {
    PreprocessedGlsl res;
    std::string clean = StripCommentsAndJoinLines(raw_src);
    std::unordered_map<std::string, MacroDef> macros;
    macros["__VERSION__"] = MacroDef{false, {}, "300"};
    macros["GL_ES"] = MacroDef{false, {}, "1"};

    struct CondState {
        bool parent_active = true;
        bool active = true;
        bool matched_any = false;
    };
    std::vector<CondState> cond_stack;
    auto is_active = [&]() { return cond_stack.empty() || cond_stack.back().active; };

    std::istringstream iss(clean);
    std::string line;
    std::ostringstream out;

    while (std::getline(iss, line)) {
        std::string trimmed = Trim(line);
        if (!trimmed.empty() && trimmed[0] == '#') {
            std::string rest = Trim(trimmed.substr(1));
            size_t sp = 0;
            while (sp < rest.size() && !std::isspace(static_cast<unsigned char>(rest[sp]))) ++sp;
            std::string dir = rest.substr(0, sp);
            std::string arg = Trim(rest.substr(sp));

            if (dir == "ifdef" || dir == "ifndef") {
                bool parent = is_active();
                size_t e = 0;
                while (e < arg.size() && (std::isalnum(static_cast<unsigned char>(arg[e])) || arg[e] == '_')) ++e;
                std::string name = arg.substr(0, e);
                bool defined = macros.count(name) > 0;
                bool cond = (dir == "ifdef") ? defined : !defined;
                cond_stack.push_back({parent, parent && cond, cond});
            } else if (dir == "if") {
                bool parent = is_active();
                bool cond = parent && (PpExprEval(arg, macros).Eval() != 0);
                cond_stack.push_back({parent, parent && cond, cond});
            } else if (dir == "elif") {
                if (!cond_stack.empty()) {
                    auto& top = cond_stack.back();
                    if (top.parent_active && !top.matched_any) {
                        bool cond = PpExprEval(arg, macros).Eval() != 0;
                        top.active = cond;
                        if (cond) top.matched_any = true;
                    } else {
                        top.active = false;
                    }
                }
            } else if (dir == "else") {
                if (!cond_stack.empty()) {
                    auto& top = cond_stack.back();
                    top.active = top.parent_active && !top.matched_any;
                    top.matched_any = true;
                }
            } else if (dir == "endif") {
                if (!cond_stack.empty()) cond_stack.pop_back();
            } else if (is_active()) {
                if (dir == "version") {
                    std::istringstream vs(arg);
                    int ver = 300;
                    std::string profile;
                    vs >> ver >> profile;
                    res.version = ver;
                    res.is_es = (profile == "es") || (ver == 100);
                    macros["__VERSION__"] = MacroDef{false, {}, std::to_string(ver)};
                    if (res.is_es) {
                        macros["GL_ES"] = MacroDef{false, {}, "1"};
                    } else {
                        macros.erase("GL_ES");
                    }
                } else if (dir == "define") {
                    size_t i = 0;
                    while (i < arg.size() && (std::isalnum(static_cast<unsigned char>(arg[i])) || arg[i] == '_')) ++i;
                    std::string name = arg.substr(0, i);
                    if (!name.empty()) {
                        MacroDef def;
                        if (i < arg.size() && arg[i] == '(') {
                            def.is_func = true;
                            ++i;
                            std::string cur;
                            while (i < arg.size() && arg[i] != ')') {
                                if (arg[i] == ',') {
                                    std::string p = Trim(cur);
                                    if (!p.empty()) def.params.push_back(p);
                                    cur.clear();
                                } else {
                                    cur.push_back(arg[i]);
                                }
                                ++i;
                            }
                            std::string p = Trim(cur);
                            if (!p.empty()) def.params.push_back(p);
                            if (i < arg.size() && arg[i] == ')') ++i;
                        }
                        def.body = Trim(arg.substr(i));
                        macros[name] = std::move(def);
                    }
                } else if (dir == "undef") {
                    size_t i = 0;
                    while (i < arg.size() && (std::isalnum(static_cast<unsigned char>(arg[i])) || arg[i] == '_')) ++i;
                    macros.erase(arg.substr(0, i));
                }
                // #extension, #pragma, #line are intentionally stripped
            }
            out << '\n';
            continue;
        }

        if (is_active()) {
            out << ExpandMacros(line, macros) << '\n';
        } else {
            out << '\n';
        }
    }
    res.code = out.str();
    return res;
}

// ============================================================================
// Lexer
// ============================================================================

enum class TokKind : u8 {
    Eof = 0,
    Ident,
    Number,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    Colon,
    Question,
    Op,
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string text;
};

std::string NormalizeNumberLiteral(std::string_view raw) {
    if (raw.empty()) return "0";
    // Hex integer
    if (raw.size() > 2 && raw[0] == '0' && (raw[1] == 'x' || raw[1] == 'X')) {
        std::string s(raw);
        if (s.back() == 'U') s.back() = 'u';
        return s;
    }
    bool has_dot = raw.find('.') != std::string_view::npos;
    bool has_exp = raw.find('e') != std::string_view::npos || raw.find('E') != std::string_view::npos;
    bool is_float_suffix = (!raw.empty() && (raw.back() == 'f' || raw.back() == 'F'));
    bool is_uint_suffix = (!raw.empty() && (raw.back() == 'u' || raw.back() == 'U'));

    if (has_dot || has_exp || is_float_suffix) {
        std::string s(raw);
        if (s.back() == 'f' || s.back() == 'F') s.pop_back();
        if (!s.empty() && s.front() == '.') s = "0" + s;
        if (!s.empty() && s.back() == '.') s += "0";
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
            s += ".0";
        }
        return s;
    }
    if (is_uint_suffix) {
        std::string s(raw);
        s.back() = 'u';
        return s;
    }
    return std::string(raw);
}

std::vector<Token> Tokenize(std::string_view src) {
    std::vector<Token> toks;
    size_t i = 0;
    const size_t n = src.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (std::isspace(c)) {
            ++i;
            continue;
        }
        if (std::isalpha(c) || c == '_') {
            size_t st = i++;
            while (i < n && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            toks.push_back({TokKind::Ident, std::string(src.substr(st, i - st))});
            continue;
        }
        if (std::isdigit(c) || (c == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(src[i + 1])))) {
            size_t st = i;
            if (c == '0' && i + 1 < n && (src[i + 1] == 'x' || src[i + 1] == 'X')) {
                i += 2;
                while (i < n && std::isxdigit(static_cast<unsigned char>(src[i]))) ++i;
                if (i < n && (src[i] == 'u' || src[i] == 'U')) ++i;
            } else {
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
                if (i < n && src[i] == '.') {
                    ++i;
                    while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
                }
                if (i < n && (src[i] == 'e' || src[i] == 'E')) {
                    ++i;
                    if (i < n && (src[i] == '+' || src[i] == '-')) ++i;
                    while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
                }
                if (i < n && (src[i] == 'f' || src[i] == 'F' || src[i] == 'u' || src[i] == 'U')) ++i;
            }
            toks.push_back({TokKind::Number, NormalizeNumberLiteral(src.substr(st, i - st))});
            continue;
        }
        switch (src[i]) {
            case '(': toks.push_back({TokKind::LParen, "("}); ++i; continue;
            case ')': toks.push_back({TokKind::RParen, ")"}); ++i; continue;
            case '{': toks.push_back({TokKind::LBrace, "{"}); ++i; continue;
            case '}': toks.push_back({TokKind::RBrace, "}"}); ++i; continue;
            case '[': toks.push_back({TokKind::LBracket, "["}); ++i; continue;
            case ']': toks.push_back({TokKind::RBracket, "]"}); ++i; continue;
            case ',': toks.push_back({TokKind::Comma, ","}); ++i; continue;
            case ';': toks.push_back({TokKind::Semi, ";"}); ++i; continue;
            case '.': toks.push_back({TokKind::Dot, "."}); ++i; continue;
            case ':': toks.push_back({TokKind::Colon, ":"}); ++i; continue;
            case '?': toks.push_back({TokKind::Question, "?"}); ++i; continue;
            default: break;
        }
        // Multi-character operators
        if (i + 2 < n) {
            std::string_view t3 = src.substr(i, 3);
            if (t3 == "<<=" || t3 == ">>=") {
                toks.push_back({TokKind::Op, std::string(t3)});
                i += 3;
                continue;
            }
        }
        if (i + 1 < n) {
            std::string_view t2 = src.substr(i, 2);
            if (t2 == "==" || t2 == "!=" || t2 == "<=" || t2 == ">=" ||
                t2 == "&&" || t2 == "||" || t2 == "^^" || t2 == "<<" || t2 == ">>" ||
                t2 == "++" || t2 == "--" || t2 == "+=" || t2 == "-=" || t2 == "*=" ||
                t2 == "/=" || t2 == "%=" || t2 == "&=" || t2 == "|=" || t2 == "^=") {
                toks.push_back({TokKind::Op, std::string(t2)});
                i += 2;
                continue;
            }
        }
        toks.push_back({TokKind::Op, std::string(1, src[i++])});
    }
    toks.push_back({TokKind::Eof, ""});
    return toks;
}

// ============================================================================
// GLSL Parser & WGSL Translator
// ============================================================================

struct StructFieldDecl {
    std::string name;
    GlslDataType type = GlslDataType::Unknown;
    std::string struct_name;
    u32 array_len = 1;
};

struct StructDecl {
    std::string name;
    std::vector<StructFieldDecl> fields;
};

struct UboMemberInfo {
    std::string block_var;
    std::string field_name;
    GlslDataType type = GlslDataType::Unknown;
    u32 array_len = 1;
    std::string array_swizzle;
};

struct FuncParamDecl {
    std::string name;
    std::string wgsl_name;
    GlslDataType type = GlslDataType::Unknown;
    std::string struct_name;
    bool is_out = false;
    bool is_inout = false;
};

struct FuncInfo {
    std::string name;
    GlslDataType ret_type = GlslDataType::Void;
    std::string ret_struct;
    std::vector<FuncParamDecl> params;
    size_t body_lbrace = 0;
    size_t body_rbrace = 0;
};

struct PrivateGlobalDecl {
    std::string name;
    GlslDataType type = GlslDataType::Unknown;
    std::string struct_name;
    u32 array_len = 1;
    bool is_const = false;
    std::string init_expr;
};

struct DefaultUniformEntry {
    std::string name;
    GlslDataType type = GlslDataType::Unknown;
    std::string struct_name;
    u32 array_len = 1;
    std::string array_swizzle;
    UniformField field;
};

struct ParsedBlockDecl {
    std::string block_name;
    std::string instance_name;
    std::string wgsl_var_name;
    bool is_storage = false;
    bool has_explicit_binding = false;
    u32 gl_binding = 0;
    u32 wgsl_binding = 0;
    std::vector<StructFieldDecl> fields;
};

struct LayoutQualifiers {
    bool has_location = false;
    u32 location = 0;
    bool has_binding = false;
    u32 binding = 0;
    bool std140 = false;
    bool std430 = false;
    u32 local_size_x = 1;
    u32 local_size_y = 1;
    u32 local_size_z = 1;
};

class GlslTranslator {
public:
    GlslTranslator(GlslStage stage, const std::vector<Token>& toks, const GlslCompileOptions& opts)
        : stage_(stage), toks_(toks), opts_(opts) {}

    GlslCompileResult Run() {
        GlslCompileResult res;

        // Pass 1: Parse all top-level declarations & function headers/bodies
        while (!IsEof()) {
            if (Peek().kind == TokKind::Semi) {
                Advance();
                continue;
            }
            if (!ParseTopLevel()) {
                res.error = error_.empty() ? "GLSL parse error" : error_;
                return res;
            }
        }

        // Resolve default uniforms (merge opts_.shared_uniforms if linking)
        BuildDefaultUniformLayout();
        // Resolve explicit UBO/SSBO bindings
        AssignBlockBindings();
        // Assign locations to inputs and outputs
        AssignIoLocations();

        // Scan main & helper bodies to see which GLSL built-ins are used
        ScanBuiltins();

        // Emit WGSL module
        std::ostringstream wgsl;
        EmitHeader(wgsl);
        EmitStructs(wgsl);
        EmitDefaultUbo(wgsl);
        EmitExplicitBlocks(wgsl);
        EmitSamplers(wgsl);
        EmitPrivateGlobals(wgsl);
        EmitIoStructs(wgsl);

        // Emit helper functions first
        const FuncInfo* main_fn = nullptr;
        for (const auto& fn : functions_) {
            if (fn.name == "main") {
                main_fn = &fn;
                continue;
            }
            EmitHelperFunction(wgsl, fn);
        }

        if (!main_fn) {
            res.error = "Shader does not define main()";
            return res;
        }
        EmitMainFunction(wgsl, *main_fn);

        res.success = true;
        res.wgsl = wgsl.str();
        res.ubo_size = default_ubo_size_;
        for (const auto& u : default_uniforms_) {
            res.uniforms[u.name] = u.field;
        }
        for (const auto& [name, slot] : sampler_slots_) {
            res.samplers[name] = slot;
            UniformField sf;
            sf.name = name;
            sf.type = sampler_types_[name];
            sf.is_sampler = true;
            sf.sampler_slot = slot;
            res.uniforms[name] = sf;
        }
        for (const auto& blk : blocks_) {
            if (!blk.is_storage) {
                UniformBlockInfo info;
                info.block_name = blk.block_name;
                info.instance_name = blk.instance_name;
                info.gl_binding = blk.gl_binding;
                info.wgsl_binding = blk.wgsl_binding;
                info.byte_size = ComputeStructSize(blk.fields);
                res.uniform_blocks[blk.block_name] = info;
            }
        }
        res.inputs = inputs_;
        res.outputs = outputs_;
        return res;
    }

    const std::vector<DefaultUniformEntry>& ParsedUniforms() const { return default_uniforms_; }
    const std::unordered_map<std::string, u32>& ParsedSamplers() const { return sampler_slots_; }
    const std::vector<GlslIoVar>& ParsedInputs() const { return inputs_; }
    const std::vector<GlslIoVar>& ParsedOutputs() const { return outputs_; }

private:
    const Token& Peek(size_t offset = 0) const {
        const size_t idx = pos_ + offset;
        return idx < toks_.size() ? toks_[idx] : toks_.back();
    }

    const Token& Advance() {
        const Token& t = Peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }

    bool IsEof() const { return Peek().kind == TokKind::Eof; }

    bool MatchKind(TokKind k) {
        if (Peek().kind == k) {
            Advance();
            return true;
        }
        return false;
    }

    bool MatchIdent(std::string_view s) {
        if (Peek().kind == TokKind::Ident && Peek().text == s) {
            Advance();
            return true;
        }
        return false;
    }

    bool MatchOp(std::string_view s) {
        if (Peek().kind == TokKind::Op && Peek().text == s) {
            Advance();
            return true;
        }
        return false;
    }

    bool IsPrecisionQualifier(std::string_view s) const {
        return s == "highp" || s == "mediump" || s == "lowp" || s == "precision";
    }

    bool IsTypeName(std::string_view s) const {
        if (ParseBuiltinType(s) != GlslDataType::Unknown) return true;
        return structs_.count(std::string(s)) > 0;
    }

    bool IsStorageOrInterpQualifier(std::string_view s) const {
        return s == "in" || s == "out" || s == "inout" || s == "uniform" || s == "buffer" ||
               s == "attribute" || s == "varying" || s == "const" || s == "flat" ||
               s == "smooth" || s == "noperspective" || s == "centroid" || s == "invariant" ||
               s == "readonly" || s == "writeonly" || s == "coherent" || s == "restrict" ||
               s == "volatile" || s == "shared" || s == "highp" || s == "mediump" || s == "lowp";
    }

    u32 EvalConstUintExpr() {
        // Parse a simple constant integer expression inside [ ... ]
        std::vector<Token> expr_toks;
        int depth = 0;
        while (!IsEof()) {
            if (Peek().kind == TokKind::RBracket && depth == 0) break;
            if (Peek().kind == TokKind::LBracket) ++depth;
            if (Peek().kind == TokKind::RBracket) --depth;
            expr_toks.push_back(Advance());
        }
        if (expr_toks.empty()) return 1;
        if (expr_toks.size() == 1) {
            if (expr_toks[0].kind == TokKind::Number) {
                return static_cast<u32>(std::strtoul(expr_toks[0].text.c_str(), nullptr, 0));
            }
            auto it = const_ints_.find(expr_toks[0].text);
            if (it != const_ints_.end() && it->second > 0) return static_cast<u32>(it->second);
        }
        // Basic binary expression a * b or a + b
        if (expr_toks.size() == 3 && expr_toks[1].kind == TokKind::Op) {
            auto val_of = [&](const Token& t) -> i64 {
                if (t.kind == TokKind::Number) return std::strtoll(t.text.c_str(), nullptr, 0);
                auto it = const_ints_.find(t.text);
                return it != const_ints_.end() ? it->second : 1;
            };
            i64 a = val_of(expr_toks[0]);
            i64 b = val_of(expr_toks[2]);
            if (expr_toks[1].text == "+") return static_cast<u32>(std::max<i64>(1, a + b));
            if (expr_toks[1].text == "-") return static_cast<u32>(std::max<i64>(1, a - b));
            if (expr_toks[1].text == "*") return static_cast<u32>(std::max<i64>(1, a * b));
            if (expr_toks[1].text == "/" && b != 0) return static_cast<u32>(std::max<i64>(1, a / b));
        }
        return 1;
    }

    LayoutQualifiers ParseLayout() {
        LayoutQualifiers q;
        if (!MatchKind(TokKind::LParen)) return q;
        while (!IsEof() && Peek().kind != TokKind::RParen) {
            if (Peek().kind == TokKind::Ident) {
                std::string k = Advance().text;
                if (k == "std140") {
                    q.std140 = true;
                } else if (k == "std430") {
                    q.std430 = true;
                } else if (MatchOp("=")) {
                    u32 val = 0;
                    if (Peek().kind == TokKind::Number) {
                        val = static_cast<u32>(std::strtoul(Advance().text.c_str(), nullptr, 0));
                    } else if (Peek().kind == TokKind::Ident) {
                        Advance();
                    }
                    if (k == "location") { q.has_location = true; q.location = val; }
                    else if (k == "binding") { q.has_binding = true; q.binding = val; }
                    else if (k == "local_size_x") { q.local_size_x = std::max(1u, val); }
                    else if (k == "local_size_y") { q.local_size_y = std::max(1u, val); }
                    else if (k == "local_size_z") { q.local_size_z = std::max(1u, val); }
                }
            } else {
                Advance();
            }
            MatchKind(TokKind::Comma);
        }
        MatchKind(TokKind::RParen);
        return q;
    }

    std::vector<StructFieldDecl> ParseFieldList() {
        std::vector<StructFieldDecl> fields;
        while (!IsEof() && Peek().kind != TokKind::RBrace) {
            // Skip qualifiers inside struct/block
            while (Peek().kind == TokKind::Ident &&
                   (IsPrecisionQualifier(Peek().text) || IsStorageOrInterpQualifier(Peek().text))) {
                Advance();
            }
            if (Peek().kind != TokKind::Ident) {
                Advance();
                continue;
            }
            std::string type_tok = Advance().text;
            GlslDataType dt = ParseBuiltinType(type_tok);
            std::string st_name;
            if (dt == GlslDataType::Unknown) {
                dt = GlslDataType::Struct;
                st_name = type_tok;
            }
            // Handle comma-separated declarators
            for (;;) {
                if (Peek().kind != TokKind::Ident) break;
                StructFieldDecl f;
                f.name = Advance().text;
                f.type = dt;
                f.struct_name = st_name;
                if (MatchKind(TokKind::LBracket)) {
                    f.array_len = EvalConstUintExpr();
                    MatchKind(TokKind::RBracket);
                }
                fields.push_back(std::move(f));
                if (!MatchKind(TokKind::Comma)) break;
            }
            MatchKind(TokKind::Semi);
        }
        return fields;
    }

    bool ParseTopLevel() {
        // precision highp float;
        if (MatchIdent("precision")) {
            while (!IsEof() && !MatchKind(TokKind::Semi)) Advance();
            return true;
        }

        // invariant gl_Position;
        if (Peek().kind == TokKind::Ident && Peek().text == "invariant" &&
            Peek(1).kind == TokKind::Ident && Peek(2).kind == TokKind::Semi) {
            Advance(); Advance(); Advance();
            return true;
        }

        LayoutQualifiers layout;
        bool has_layout = false;
        std::string storage;
        bool is_const = false;
        bool is_flat = false;

        for (;;) {
            if (MatchIdent("layout")) {
                layout = ParseLayout();
                has_layout = true;
                if (layout.local_size_x > 1 || layout.local_size_y > 1 || layout.local_size_z > 1) {
                    compute_local_x_ = layout.local_size_x;
                    compute_local_y_ = layout.local_size_y;
                    compute_local_z_ = layout.local_size_z;
                }
                continue;
            }
            if (Peek().kind == TokKind::Ident && IsStorageOrInterpQualifier(Peek().text)) {
                std::string q = Advance().text;
                if (q == "in" || q == "out" || q == "uniform" || q == "buffer" ||
                    q == "attribute" || q == "varying") {
                    storage = q;
                } else if (q == "const") {
                    is_const = true;
                } else if (q == "flat") {
                    is_flat = true;
                }
                continue;
            }
            break;
        }

        // Standalone layout(local_size_x = ...) in;
        if (has_layout && MatchKind(TokKind::Semi)) {
            return true;
        }

        // struct Name { ... } [var];
        if (MatchIdent("struct")) {
            if (Peek().kind != TokKind::Ident) {
                error_ = "Expected struct name";
                return false;
            }
            std::string sname = Advance().text;
            if (!MatchKind(TokKind::LBrace)) {
                error_ = "Expected '{' after struct " + sname;
                return false;
            }
            StructDecl sd;
            sd.name = sname;
            sd.fields = ParseFieldList();
            MatchKind(TokKind::RBrace);
            structs_[sname] = sd;
            struct_order_.push_back(sname);
            MatchKind(TokKind::Semi);
            return true;
        }

        if (Peek().kind != TokKind::Ident) {
            Advance();
            return true;
        }

        // Interface block: uniform BlockName { ... } [inst]; or buffer BlockName { ... } [inst];
        if ((storage == "uniform" || storage == "buffer") &&
            Peek().kind == TokKind::Ident && Peek(1).kind == TokKind::LBrace) {
            ParsedBlockDecl blk;
            blk.block_name = Advance().text;
            blk.is_storage = (storage == "buffer");
            blk.has_explicit_binding = layout.has_binding;
            blk.gl_binding = layout.binding;
            Advance();  // '{'
            blk.fields = ParseFieldList();
            MatchKind(TokKind::RBrace);
            if (Peek().kind == TokKind::Ident) {
                blk.instance_name = Advance().text;
                if (MatchKind(TokKind::LBracket)) {
                    EvalConstUintExpr();
                    MatchKind(TokKind::RBracket);
                }
            }
            MatchKind(TokKind::Semi);
            blocks_.push_back(std::move(blk));
            return true;
        }

        // Interface block for in/out (e.g. out VS_OUT { vec2 uv; } vs_out;) - flatten to varyings
        if ((storage == "in" || storage == "out") &&
            Peek().kind == TokKind::Ident && Peek(1).kind == TokKind::LBrace) {
            Advance();  // block name
            Advance();  // '{'
            auto fields = ParseFieldList();
            MatchKind(TokKind::RBrace);
            std::string inst;
            if (Peek().kind == TokKind::Ident) inst = Advance().text;
            MatchKind(TokKind::Semi);
            for (const auto& f : fields) {
                std::string flat_name = inst.empty() ? f.name : (inst + "_" + f.name);
                if (!inst.empty()) {
                    io_block_aliases_[inst + "." + f.name] = flat_name;
                }
                RegisterIoVar(storage, f.type, f.struct_name, flat_name, false, 0, is_flat);
            }
            return true;
        }

        // Type name followed by identifier
        std::string type_tok = Advance().text;
        GlslDataType dt = ParseBuiltinType(type_tok);
        std::string st_name;
        if (dt == GlslDataType::Unknown) {
            if (structs_.count(type_tok)) {
                dt = GlslDataType::Struct;
                st_name = type_tok;
            } else {
                // Unknown top-level token, skip to ';'
                while (!IsEof() && !MatchKind(TokKind::Semi)) Advance();
                return true;
            }
        }

        // Optional array on type: float[4] foo
        u32 type_array_len = 1;
        if (MatchKind(TokKind::LBracket)) {
            type_array_len = EvalConstUintExpr();
            MatchKind(TokKind::RBracket);
        }

        if (Peek().kind != TokKind::Ident) {
            while (!IsEof() && !MatchKind(TokKind::Semi)) Advance();
            return true;
        }
        std::string name = Advance().text;

        // Function definition or prototype: Type name ( ... )
        if (Peek().kind == TokKind::LParen) {
            return ParseFunctionDecl(dt, st_name, name);
        }

        // Variable declaration(s): handle comma-separated names
        for (;;) {
            u32 arr_len = type_array_len;
            if (MatchKind(TokKind::LBracket)) {
                arr_len = EvalConstUintExpr();
                MatchKind(TokKind::RBracket);
            }

            std::string init_expr;
            if (MatchOp("=")) {
                size_t start_tok = pos_;
                int paren = 0, brack = 0;
                while (!IsEof()) {
                    TokKind k = Peek().kind;
                    if (paren == 0 && brack == 0 && (k == TokKind::Comma || k == TokKind::Semi)) break;
                    if (k == TokKind::LParen) ++paren;
                    else if (k == TokKind::RParen) --paren;
                    else if (k == TokKind::LBracket) ++brack;
                    else if (k == TokKind::RBracket) --brack;
                    Advance();
                }
                init_expr = TranslateExprSlice(start_tok, pos_, {});
                if (is_const && (dt == GlslDataType::Int || dt == GlslDataType::Uint) && start_tok + 1 == pos_) {
                    const_ints_[name] = std::strtoll(toks_[start_tok].text.c_str(), nullptr, 0);
                }
            }

            if (storage == "uniform") {
                if (IsSamplerType(dt)) {
                    RegisterSampler(name, dt, layout.has_binding, layout.binding);
                } else {
                    RegisterLooseUniform(name, dt, st_name, arr_len);
                }
            } else if (storage == "in" || storage == "out" || storage == "attribute" || storage == "varying") {
                RegisterIoVar(storage, dt, st_name, name, layout.has_location, layout.location, is_flat);
            } else {
                PrivateGlobalDecl g;
                g.name = name;
                g.type = dt;
                g.struct_name = st_name;
                g.array_len = arr_len;
                g.is_const = is_const;
                g.init_expr = init_expr;
                private_globals_.push_back(std::move(g));
            }

            if (!MatchKind(TokKind::Comma)) break;
            if (Peek().kind != TokKind::Ident) break;
            name = Advance().text;
        }
        MatchKind(TokKind::Semi);
        return true;
    }

    bool ParseFunctionDecl(GlslDataType ret_type, const std::string& ret_struct, const std::string& name) {
        FuncInfo fn;
        fn.name = name;
        fn.ret_type = ret_type;
        fn.ret_struct = ret_struct;

        MatchKind(TokKind::LParen);
        while (!IsEof() && Peek().kind != TokKind::RParen) {
            if (Peek().kind == TokKind::Ident && Peek().text == "void" && Peek(1).kind == TokKind::RParen) {
                Advance();
                break;
            }
            bool p_out = false;
            bool p_inout = false;
            while (Peek().kind == TokKind::Ident && IsStorageOrInterpQualifier(Peek().text)) {
                std::string q = Advance().text;
                if (q == "out") p_out = true;
                else if (q == "inout") p_inout = true;
            }
            if (Peek().kind != TokKind::Ident) {
                Advance();
                continue;
            }
            std::string pt = Advance().text;
            FuncParamDecl p;
            p.type = ParseBuiltinType(pt);
            if (p.type == GlslDataType::Unknown) {
                p.type = GlslDataType::Struct;
                p.struct_name = pt;
            }
            p.is_out = p_out;
            p.is_inout = p_inout;
            if (Peek().kind == TokKind::Ident) {
                p.name = Advance().text;
            } else {
                p.name = "_arg" + std::to_string(fn.params.size());
            }
            p.wgsl_name = SanitizeIdent(p.name);
            if (MatchKind(TokKind::LBracket)) {
                EvalConstUintExpr();
                MatchKind(TokKind::RBracket);
            }
            fn.params.push_back(std::move(p));
            MatchKind(TokKind::Comma);
        }
        MatchKind(TokKind::RParen);

        if (MatchKind(TokKind::Semi)) {
            // Forward prototype; ignore
            return true;
        }
        if (Peek().kind != TokKind::LBrace) {
            error_ = "Expected '{' for function " + name;
            return false;
        }
        fn.body_lbrace = pos_;
        int depth = 0;
        while (!IsEof()) {
            if (Peek().kind == TokKind::LBrace) ++depth;
            else if (Peek().kind == TokKind::RBrace) {
                --depth;
                if (depth == 0) {
                    fn.body_rbrace = pos_;
                    Advance();
                    break;
                }
            }
            Advance();
        }
        func_by_name_[fn.name] = functions_.size();
        functions_.push_back(std::move(fn));
        return true;
    }

    void RegisterSampler(const std::string& name, GlslDataType dt, bool has_binding, u32 binding) {
        if (sampler_types_.count(name)) return;
        sampler_types_[name] = dt;
        sampler_order_.push_back(name);
        if (auto it = opts_.sampler_slots.find(name); it != opts_.sampler_slots.end()) {
            sampler_slots_[name] = it->second;
            next_sampler_slot_ = std::max(next_sampler_slot_, it->second + 1u);
        } else if (has_binding) {
            sampler_slots_[name] = binding;
            next_sampler_slot_ = std::max(next_sampler_slot_, binding + 1u);
        } else {
            // Find next unused slot
            while (IsSamplerSlotUsed(next_sampler_slot_)) ++next_sampler_slot_;
            sampler_slots_[name] = next_sampler_slot_++;
        }
    }

    bool IsSamplerSlotUsed(u32 slot) const {
        for (const auto& [_, s] : sampler_slots_) {
            if (s == slot) return true;
        }
        return false;
    }

    void RegisterLooseUniform(const std::string& name, GlslDataType dt,
                              const std::string& struct_name, u32 array_len) {
        if (parsed_uniform_names_.count(name)) return;
        parsed_uniform_names_.insert(name);
        SharedUniformDecl d;
        d.name = name;
        d.type = dt;
        d.struct_name = struct_name;
        d.array_length = std::max(1u, array_len);
        local_uniform_decls_.push_back(std::move(d));
    }

    void RegisterIoVar(const std::string& storage, GlslDataType dt, const std::string& struct_name,
                       const std::string& name, bool has_loc, u32 loc, bool is_flat) {
        bool is_input = false;
        if (storage == "in" || storage == "attribute") {
            is_input = true;
        } else if (storage == "out") {
            is_input = false;
        } else if (storage == "varying") {
            is_input = (stage_ == GlslStage::Fragment);
        }

        GlslIoVar v;
        v.name = name;
        v.type = dt;
        v.location = loc;
        v.has_explicit_location = has_loc;
        v.flat = is_flat || IsIntegerType(dt);
        v.wgsl_type = WgslTypeName(dt, struct_name);

        if (is_input) {
            if (!input_names_.count(name)) {
                input_names_.insert(name);
                inputs_.push_back(std::move(v));
            }
        } else {
            if (!output_names_.count(name)) {
                output_names_.insert(name);
                outputs_.push_back(std::move(v));
            }
        }
    }

    u32 ComputeStructSize(const std::vector<StructFieldDecl>& fields) const {
        u32 off = 0;
        for (const auto& f : fields) {
            TypeLayout tl = GetUniformTypeLayout(f.type);
            if (f.array_len > 1) {
                u32 stride = AlignUp(tl.size, 16);
                off = AlignUp(off, 16);
                off += stride * f.array_len;
            } else {
                off = AlignUp(off, tl.align);
                off += tl.size;
            }
        }
        return AlignUp(off, 16);
    }

    void BuildDefaultUniformLayout() {
        std::vector<SharedUniformDecl> decls;
        if (!opts_.shared_uniforms.empty()) {
            decls = opts_.shared_uniforms;
        } else {
            decls = local_uniform_decls_;
        }

        u32 offset = 0;
        for (const auto& d : decls) {
            DefaultUniformEntry entry;
            entry.name = d.name;
            entry.type = d.type;
            entry.struct_name = d.struct_name;
            entry.array_len = std::max(1u, d.array_length);

            TypeLayout tl = (d.type == GlslDataType::Struct && structs_.count(d.struct_name))
                ? TypeLayout{16, ComputeStructSize(structs_.at(d.struct_name).fields), 4}
                : GetUniformTypeLayout(d.type);

            UniformField uf;
            uf.name = d.name;
            uf.type = d.type;
            uf.array_length = entry.array_len;
            uf.components = tl.components;

            if (entry.array_len > 1) {
                WgslUniformArrayElemType(d.type, d.struct_name, entry.array_swizzle);
                const u32 stride = AlignUp(tl.size, 16);
                offset = AlignUp(offset, 16);
                uf.byte_offset = offset;
                uf.element_stride = stride;
                uf.byte_size = stride * entry.array_len;
                offset += uf.byte_size;
            } else {
                offset = AlignUp(offset, tl.align);
                uf.byte_offset = offset;
                uf.element_stride = tl.size;
                uf.byte_size = tl.size;
                offset += tl.size;
            }
            entry.field = uf;
            default_uniform_index_[entry.name] = default_uniforms_.size();
            default_uniforms_.push_back(std::move(entry));
        }
        default_ubo_size_ = default_uniforms_.empty() ? 0u : AlignUp(offset, 16);
    }

    void AssignBlockBindings() {
        std::unordered_set<u32> used_ubo_bindings;
        if (!default_uniforms_.empty()) {
            used_ubo_bindings.insert(0u);
        }
        u32 next_ubo = default_uniforms_.empty() ? 0u : 1u;
        u32 next_ssbo = 0;

        for (auto& blk : blocks_) {
            blk.wgsl_var_name = blk.instance_name.empty()
                ? ("_ubo_" + blk.block_name)
                : SanitizeIdent(blk.instance_name);
            if (blk.is_storage) {
                u32 b = blk.has_explicit_binding ? blk.gl_binding : next_ssbo++;
                blk.gl_binding = b;
                blk.wgsl_binding = 16u + b;  // Matches WebGpuExecutor storage slot + 16
            } else {
                u32 gl_b = blk.has_explicit_binding ? blk.gl_binding : next_ubo;
                if (auto it = opts_.ubo_bindings.find(blk.block_name); it != opts_.ubo_bindings.end()) {
                    gl_b = it->second;
                }
                blk.gl_binding = gl_b;
                u32 wb = gl_b;
                while (used_ubo_bindings.count(wb)) {
                    ++wb;
                }
                blk.wgsl_binding = wb;
                used_ubo_bindings.insert(wb);
                next_ubo = std::max(next_ubo, wb + 1u);
            }
            if (blk.instance_name.empty()) {
                for (const auto& f : blk.fields) {
                    UboMemberInfo mi;
                    mi.block_var = blk.wgsl_var_name;
                    mi.field_name = SanitizeIdent(f.name);
                    mi.type = f.type;
                    mi.array_len = f.array_len;
                    if (f.array_len > 1 && !blk.is_storage) {
                        WgslUniformArrayElemType(f.type, f.struct_name, mi.array_swizzle);
                    }
                    anon_ubo_members_[f.name] = mi;
                }
            }
        }
    }

    void AssignIoLocations() {
        // Inputs
        std::unordered_set<u32> used_in;
        for (auto& v : inputs_) {
            if (stage_ == GlslStage::Vertex) {
                if (auto it = opts_.attrib_locations.find(v.name); it != opts_.attrib_locations.end()) {
                    v.location = it->second;
                    v.has_explicit_location = true;
                }
            } else if (stage_ == GlslStage::Fragment) {
                if (auto it = opts_.varying_locations.find(v.name); it != opts_.varying_locations.end()) {
                    v.location = it->second;
                    v.has_explicit_location = true;
                }
            }
            if (v.has_explicit_location) used_in.insert(v.location);
        }
        u32 next_in = 0;
        for (auto& v : inputs_) {
            if (!v.has_explicit_location) {
                while (used_in.count(next_in)) ++next_in;
                v.location = next_in++;
                used_in.insert(v.location);
            }
        }

        // Outputs
        std::unordered_set<u32> used_out;
        for (auto& v : outputs_) {
            if (stage_ == GlslStage::Vertex) {
                if (auto it = opts_.varying_locations.find(v.name); it != opts_.varying_locations.end()) {
                    v.location = it->second;
                    v.has_explicit_location = true;
                }
            }
            if (v.has_explicit_location) used_out.insert(v.location);
        }
        u32 next_out = 0;
        for (auto& v : outputs_) {
            if (!v.has_explicit_location) {
                while (used_out.count(next_out)) ++next_out;
                v.location = next_out++;
                used_out.insert(v.location);
            }
        }
    }

    void ScanBuiltins() {
        for (const auto& t : toks_) {
            if (t.kind != TokKind::Ident) continue;
            if (t.text == "gl_VertexID") uses_vertex_id_ = true;
            else if (t.text == "gl_InstanceID") uses_instance_id_ = true;
            else if (t.text == "gl_FragColor") uses_frag_color_ = true;
            else if (t.text == "gl_FragCoord") uses_frag_coord_ = true;
            else if (t.text == "gl_FrontFacing") uses_front_facing_ = true;
            else if (t.text == "gl_FragDepth") uses_frag_depth_ = true;
            else if (t.text == "gl_PointCoord") uses_point_coord_ = true;
            else if (t.text == "gl_GlobalInvocationID") uses_global_invoc_id_ = true;
            else if (t.text == "gl_LocalInvocationID") uses_local_invoc_id_ = true;
            else if (t.text == "gl_WorkGroupID") uses_workgroup_id_ = true;
        }
        if (stage_ == GlslStage::Fragment && outputs_.empty()) {
            // Ensure legacy GLSL ES 1.00 gl_FragColor works even if no explicit out declared
            uses_frag_color_ = true;
        }
    }

    void EmitHeader(std::ostringstream& os) {
        os << "// WasmNX GLSL-to-WGSL ("
           << (stage_ == GlslStage::Vertex ? "vertex" : (stage_ == GlslStage::Fragment ? "fragment" : "compute"))
           << ")\n";
    }

    void EmitStructs(std::ostringstream& os) {
        for (const auto& sname : struct_order_) {
            const auto& sd = structs_.at(sname);
            os << "struct " << SanitizeIdent(sd.name) << " {\n";
            for (const auto& f : sd.fields) {
                std::string wt = WgslUniformTypeName(f.type, f.struct_name);
                if (f.array_len > 1) {
                    std::string sw;
                    wt = "array<" + WgslUniformArrayElemType(f.type, f.struct_name, sw) + ", " +
                         std::to_string(f.array_len) + ">";
                }
                os << "    " << SanitizeIdent(f.name) << ": " << wt << ",\n";
            }
            os << "};\n\n";
        }
    }

    void EmitDefaultUbo(std::ostringstream& os) {
        if (default_uniforms_.empty()) return;
        os << "struct GlDefaultUniforms {\n";
        for (const auto& u : default_uniforms_) {
            std::string wt;
            if (u.array_len > 1) {
                std::string sw;
                std::string elem = WgslUniformArrayElemType(u.type, u.struct_name, sw);
                wt = "array<" + elem + ", " + std::to_string(u.array_len) + ">";
            } else {
                wt = WgslUniformTypeName(u.type, u.struct_name);
            }
            os << "    " << SanitizeIdent(u.name) << ": " << wt << ",\n";
        }
        os << "};\n";
        os << "@group(0) @binding(0) var<uniform> u_gl: GlDefaultUniforms;\n\n";
    }

    void EmitExplicitBlocks(std::ostringstream& os) {
        for (const auto& blk : blocks_) {
            os << "struct " << SanitizeIdent(blk.block_name) << " {\n";
            for (const auto& f : blk.fields) {
                std::string wt;
                if (f.array_len > 1) {
                    if (blk.is_storage) {
                        wt = "array<" + WgslUniformTypeName(f.type, f.struct_name) + ", " +
                             std::to_string(f.array_len) + ">";
                    } else {
                        std::string sw;
                        wt = "array<" + WgslUniformArrayElemType(f.type, f.struct_name, sw) + ", " +
                             std::to_string(f.array_len) + ">";
                    }
                } else {
                    wt = WgslUniformTypeName(f.type, f.struct_name);
                }
                os << "    " << SanitizeIdent(f.name) << ": " << wt << ",\n";
            }
            os << "};\n";
            if (blk.is_storage) {
                os << "@group(0) @binding(" << blk.wgsl_binding << ") var<storage, read_write> "
                   << blk.wgsl_var_name << ": " << SanitizeIdent(blk.block_name) << ";\n\n";
            } else {
                os << "@group(0) @binding(" << blk.wgsl_binding << ") var<uniform> "
                   << blk.wgsl_var_name << ": " << SanitizeIdent(blk.block_name) << ";\n\n";
            }
        }
    }

    void EmitSamplers(std::ostringstream& os) {
        for (const auto& name : sampler_order_) {
            const u32 slot = sampler_slots_.at(name);
            const GlslDataType dt = sampler_types_.at(name);
            const std::string tex_type = WgslTypeName(dt);
            const std::string samp_type = (dt == GlslDataType::Sampler2DShadow) ? "sampler_comparison" : "sampler";
            os << "@group(1) @binding(" << (slot * 2u) << ") var _tex_" << name << ": " << tex_type << ";\n";
            os << "@group(1) @binding(" << (slot * 2u + 1u) << ") var _samp_" << name << ": " << samp_type << ";\n";
        }
        if (!sampler_order_.empty()) os << "\n";
    }

    void EmitPrivateGlobals(std::ostringstream& os) {
        for (const auto& g : private_globals_) {
            std::string wt = WgslTypeName(g.type, g.struct_name);
            if (g.array_len > 1) {
                wt = "array<" + wt + ", " + std::to_string(g.array_len) + ">";
            }
            if (g.is_const) {
                os << "const " << SanitizeIdent(g.name) << ": " << wt;
                if (!g.init_expr.empty()) os << " = " << g.init_expr;
                os << ";\n";
            } else {
                os << "var<private> " << SanitizeIdent(g.name) << ": " << wt;
                if (!g.init_expr.empty()) os << " = " << g.init_expr;
                os << ";\n";
            }
        }
        if (!private_globals_.empty()) os << "\n";
    }

    void EmitIoStructs(std::ostringstream& os) {
        if (stage_ == GlslStage::Vertex) {
            if (!inputs_.empty() || uses_vertex_id_ || uses_instance_id_) {
                os << "struct VsIn {\n";
                for (const auto& v : inputs_) {
                    os << "    @location(" << v.location << ") " << SanitizeIdent(v.name) << ": " << v.wgsl_type << ",\n";
                }
                if (uses_vertex_id_) os << "    @builtin(vertex_index) _vertex_index: u32,\n";
                if (uses_instance_id_) os << "    @builtin(instance_index) _instance_index: u32,\n";
                os << "};\n\n";
            }
            os << "struct VsOut {\n";
            os << "    @builtin(position) gl_Position: vec4<f32>,\n";
            for (const auto& v : outputs_) {
                os << "    @location(" << v.location << ")";
                if (v.flat) os << " @interpolate(flat)";
                os << " " << SanitizeIdent(v.name) << ": " << v.wgsl_type << ",\n";
            }
            os << "};\n\n";
        } else if (stage_ == GlslStage::Fragment) {
            if (!inputs_.empty() || uses_frag_coord_ || uses_front_facing_) {
                os << "struct FsIn {\n";
                if (uses_frag_coord_) os << "    @builtin(position) _frag_coord: vec4<f32>,\n";
                if (uses_front_facing_) os << "    @builtin(front_facing) _front_facing: bool,\n";
                for (const auto& v : inputs_) {
                    os << "    @location(" << v.location << ")";
                    if (v.flat) os << " @interpolate(flat)";
                    os << " " << SanitizeIdent(v.name) << ": " << v.wgsl_type << ",\n";
                }
                os << "};\n\n";
            }
            os << "struct FsOut {\n";
            if (!outputs_.empty()) {
                for (const auto& v : outputs_) {
                    os << "    @location(" << v.location << ") " << SanitizeIdent(v.name) << ": " << v.wgsl_type << ",\n";
                }
            } else if (uses_frag_color_) {
                os << "    @location(0) color0: vec4<f32>,\n";
            }
            if (uses_frag_depth_) {
                os << "    @builtin(frag_depth) _frag_depth: f32,\n";
            }
            os << "};\n\n";
        }
    }

    // ---- Scope & Expression/Statement Translator ----
    struct LocalScope {
        std::unordered_map<std::string, std::string> var_rename;  // GLSL name -> WGSL expression
        std::unordered_map<std::string, GlslDataType> var_types;
        std::unordered_set<std::string> ptr_params;               // out/inout pointer params
        bool in_main = false;
    };

    void EmitHelperFunction(std::ostringstream& os, const FuncInfo& fn) {
        LocalScope scope;
        os << "fn " << SanitizeIdent(fn.name) << "(";
        std::vector<std::string> mutable_copies;
        for (size_t i = 0; i < fn.params.size(); ++i) {
            if (i > 0) os << ", ";
            const auto& p = fn.params[i];
            std::string wt = WgslTypeName(p.type, p.struct_name);
            if (p.is_out || p.is_inout) {
                os << p.wgsl_name << ": ptr<function, " << wt << ">";
                scope.ptr_params.insert(p.name);
                scope.var_rename[p.name] = "(*" + p.wgsl_name + ")";
            } else {
                // Allow GLSL mutable value parameters by copying into a mutable local
                std::string raw_param = "_p_" + p.wgsl_name;
                os << raw_param << ": " << wt;
                scope.var_rename[p.name] = p.wgsl_name;
                mutable_copies.push_back("    var " + p.wgsl_name + ": " + wt + " = " + raw_param + ";\n");
            }
            scope.var_types[p.name] = p.type;
        }
        os << ")";
        if (fn.ret_type != GlslDataType::Void) {
            os << " -> " << WgslTypeName(fn.ret_type, fn.ret_struct);
        }
        os << " {\n";
        for (const auto& mc : mutable_copies) os << mc;

        size_t saved = pos_;
        pos_ = fn.body_lbrace + 1;
        EmitStatementsUntil(os, fn.body_rbrace, 1, scope);
        pos_ = saved;

        os << "}\n\n";
    }

    void EmitMainFunction(std::ostringstream& os, const FuncInfo& fn) {
        LocalScope scope;
        scope.in_main = true;

        if (stage_ == GlslStage::Vertex) {
            bool has_in = !inputs_.empty() || uses_vertex_id_ || uses_instance_id_;
            os << "@vertex\nfn main(";
            if (has_in) os << "_in: VsIn";
            os << ") -> VsOut {\n";
            os << "    var _out: VsOut;\n";
            os << "    _out.gl_Position = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n";
            for (const auto& v : inputs_) {
                scope.var_rename[v.name] = "_in." + SanitizeIdent(v.name);
                scope.var_types[v.name] = v.type;
            }
            for (const auto& v : outputs_) {
                scope.var_rename[v.name] = "_out." + SanitizeIdent(v.name);
                scope.var_types[v.name] = v.type;
            }
            scope.var_rename["gl_Position"] = "_out.gl_Position";
            scope.var_types["gl_Position"] = GlslDataType::Vec4;
            if (uses_vertex_id_) {
                os << "    let _gl_VertexID: i32 = i32(_in._vertex_index);\n";
                scope.var_rename["gl_VertexID"] = "_gl_VertexID";
                scope.var_types["gl_VertexID"] = GlslDataType::Int;
            }
            if (uses_instance_id_) {
                os << "    let _gl_InstanceID: i32 = i32(_in._instance_index);\n";
                scope.var_rename["gl_InstanceID"] = "_gl_InstanceID";
                scope.var_types["gl_InstanceID"] = GlslDataType::Int;
            }
        } else if (stage_ == GlslStage::Fragment) {
            bool has_in = !inputs_.empty() || uses_frag_coord_ || uses_front_facing_;
            os << "@fragment\nfn main(";
            if (has_in) os << "_in: FsIn";
            os << ") -> FsOut {\n";
            os << "    var _out: FsOut;\n";
            for (const auto& v : inputs_) {
                scope.var_rename[v.name] = "_in." + SanitizeIdent(v.name);
                scope.var_types[v.name] = v.type;
            }
            for (const auto& v : outputs_) {
                scope.var_rename[v.name] = "_out." + SanitizeIdent(v.name);
                scope.var_types[v.name] = v.type;
            }
            if (outputs_.empty() && uses_frag_color_) {
                scope.var_rename["gl_FragColor"] = "_out.color0";
                scope.var_types["gl_FragColor"] = GlslDataType::Vec4;
            } else if (!outputs_.empty()) {
                scope.var_rename["gl_FragColor"] = "_out." + SanitizeIdent(outputs_[0].name);
                scope.var_types["gl_FragColor"] = GlslDataType::Vec4;
            }
            if (uses_frag_coord_) {
                scope.var_rename["gl_FragCoord"] = "_in._frag_coord";
                scope.var_types["gl_FragCoord"] = GlslDataType::Vec4;
            }
            if (uses_front_facing_) {
                scope.var_rename["gl_FrontFacing"] = "_in._front_facing";
                scope.var_types["gl_FrontFacing"] = GlslDataType::Bool;
            }
            if (uses_frag_depth_) {
                scope.var_rename["gl_FragDepth"] = "_out._frag_depth";
                scope.var_types["gl_FragDepth"] = GlslDataType::Float;
            }
            if (uses_point_coord_) {
                os << "    let _gl_PointCoord: vec2<f32> = vec2<f32>(0.5, 0.5);\n";
                scope.var_rename["gl_PointCoord"] = "_gl_PointCoord";
                scope.var_types["gl_PointCoord"] = GlslDataType::Vec2;
            }
        } else {
            os << "@compute @workgroup_size(" << compute_local_x_ << ", "
               << compute_local_y_ << ", " << compute_local_z_ << ")\n";
            os << "fn main(";
            bool first_p = true;
            if (uses_global_invoc_id_) {
                os << "@builtin(global_invocation_id) _global_id: vec3<u32>";
                scope.var_rename["gl_GlobalInvocationID"] = "_global_id";
                scope.var_types["gl_GlobalInvocationID"] = GlslDataType::UVec3;
                first_p = false;
            }
            if (uses_local_invoc_id_) {
                if (!first_p) os << ", ";
                os << "@builtin(local_invocation_id) _local_id: vec3<u32>";
                scope.var_rename["gl_LocalInvocationID"] = "_local_id";
                scope.var_types["gl_LocalInvocationID"] = GlslDataType::UVec3;
                first_p = false;
            }
            if (uses_workgroup_id_) {
                if (!first_p) os << ", ";
                os << "@builtin(workgroup_id) _wg_id: vec3<u32>";
                scope.var_rename["gl_WorkGroupID"] = "_wg_id";
                scope.var_types["gl_WorkGroupID"] = GlslDataType::UVec3;
            }
            os << ") {\n";
        }

        size_t saved = pos_;
        pos_ = fn.body_lbrace + 1;
        EmitStatementsUntil(os, fn.body_rbrace, 1, scope);
        pos_ = saved;

        if (stage_ == GlslStage::Vertex) {
            if (opts_.flip_y) {
                os << "    _out.gl_Position.y = -_out.gl_Position.y;\n";
            }
            os << "    return _out;\n";
        } else if (stage_ == GlslStage::Fragment) {
            os << "    return _out;\n";
        }
        os << "}\n";
    }

    static std::string Indent(int level) {
        return std::string(static_cast<size_t>(level) * 4u, ' ');
    }

    void EmitStatementsUntil(std::ostringstream& os, size_t end_pos, int indent, LocalScope& scope) {
        while (pos_ < end_pos && !IsEof()) {
            EmitStatement(os, end_pos, indent, scope);
        }
    }

    bool LooksLikeVarDecl() const {
        size_t p = pos_;
        while (p < toks_.size() && toks_[p].kind == TokKind::Ident &&
               (IsPrecisionQualifier(toks_[p].text) || toks_[p].text == "const")) {
            ++p;
        }
        if (p >= toks_.size() || toks_[p].kind != TokKind::Ident) return false;
        if (!IsTypeName(toks_[p].text)) return false;
        ++p;
        // Handle Type[N] name
        if (p < toks_.size() && toks_[p].kind == TokKind::LBracket) {
            int depth = 1;
            ++p;
            while (p < toks_.size() && depth > 0) {
                if (toks_[p].kind == TokKind::LBracket) ++depth;
                else if (toks_[p].kind == TokKind::RBracket) --depth;
                ++p;
            }
        }
        // If next token is an identifier, it's a declaration (not a constructor call `vec4(...)`)
        return p < toks_.size() && toks_[p].kind == TokKind::Ident;
    }

    void EmitStatement(std::ostringstream& os, size_t end_pos, int indent, LocalScope& scope) {
        if (pos_ >= end_pos || IsEof()) return;

        if (MatchKind(TokKind::Semi)) return;

        // Compound block
        if (Peek().kind == TokKind::LBrace) {
            Advance();
            os << Indent(indent) << "{\n";
            LocalScope inner = scope;
            while (pos_ < end_pos && !IsEof() && Peek().kind != TokKind::RBrace) {
                EmitStatement(os, end_pos, indent + 1, inner);
            }
            MatchKind(TokKind::RBrace);
            os << Indent(indent) << "}\n";
            return;
        }

        // discard;
        if (MatchIdent("discard")) {
            MatchKind(TokKind::Semi);
            os << Indent(indent) << "discard;\n";
            return;
        }

        // break; / continue;
        if (MatchIdent("break")) {
            MatchKind(TokKind::Semi);
            os << Indent(indent) << "break;\n";
            return;
        }
        if (MatchIdent("continue")) {
            MatchKind(TokKind::Semi);
            os << Indent(indent) << "continue;\n";
            return;
        }

        // return [expr];
        if (MatchIdent("return")) {
            if (MatchKind(TokKind::Semi)) {
                if (scope.in_main && (stage_ == GlslStage::Vertex || stage_ == GlslStage::Fragment)) {
                    if (stage_ == GlslStage::Vertex && opts_.flip_y) {
                        os << Indent(indent) << "_out.gl_Position.y = -_out.gl_Position.y;\n";
                    }
                    os << Indent(indent) << "return _out;\n";
                } else {
                    os << Indent(indent) << "return;\n";
                }
                return;
            }
            std::string expr = ParseExpression(scope);
            MatchKind(TokKind::Semi);
            os << Indent(indent) << "return " << expr << ";\n";
            return;
        }

        // if (cond) stmt [else stmt]
        if (MatchIdent("if")) {
            MatchKind(TokKind::LParen);
            std::string cond = ParseExpression(scope);
            MatchKind(TokKind::RParen);
            os << Indent(indent) << "if (" << cond << ") ";
            EmitBodyBlock(os, end_pos, indent, scope);
            while (MatchIdent("else")) {
                if (MatchIdent("if")) {
                    MatchKind(TokKind::LParen);
                    std::string econd = ParseExpression(scope);
                    MatchKind(TokKind::RParen);
                    os << Indent(indent) << "else if (" << econd << ") ";
                    EmitBodyBlock(os, end_pos, indent, scope);
                } else {
                    os << Indent(indent) << "else ";
                    EmitBodyBlock(os, end_pos, indent, scope);
                    break;
                }
            }
            return;
        }

        // for (init; cond; step) stmt
        if (MatchIdent("for")) {
            MatchKind(TokKind::LParen);
            LocalScope loop_scope = scope;
            std::string init_str;
            if (Peek().kind != TokKind::Semi) {
                if (LooksLikeVarDecl()) {
                    init_str = ParseForInitDecl(loop_scope);
                } else {
                    init_str = ParseStepOrExprStmt(loop_scope);
                }
            }
            MatchKind(TokKind::Semi);

            std::string cond_str;
            if (Peek().kind != TokKind::Semi) {
                cond_str = ParseExpression(loop_scope);
            }
            MatchKind(TokKind::Semi);

            std::string step_str;
            if (Peek().kind != TokKind::RParen) {
                step_str = ParseStepOrExprStmt(loop_scope);
            }
            MatchKind(TokKind::RParen);

            os << Indent(indent) << "for (" << init_str << "; " << cond_str << "; " << step_str << ") ";
            EmitBodyBlock(os, end_pos, indent, loop_scope);
            return;
        }

        // while (cond) stmt
        if (MatchIdent("while")) {
            MatchKind(TokKind::LParen);
            std::string cond = ParseExpression(scope);
            MatchKind(TokKind::RParen);
            os << Indent(indent) << "while (" << cond << ") ";
            EmitBodyBlock(os, end_pos, indent, scope);
            return;
        }

        // do { ... } while (cond);
        if (MatchIdent("do")) {
            os << Indent(indent) << "loop {\n";
            LocalScope inner = scope;
            if (MatchKind(TokKind::LBrace)) {
                while (pos_ < end_pos && !IsEof() && Peek().kind != TokKind::RBrace) {
                    EmitStatement(os, end_pos, indent + 1, inner);
                }
                MatchKind(TokKind::RBrace);
            } else {
                EmitStatement(os, end_pos, indent + 1, inner);
            }
            MatchIdent("while");
            MatchKind(TokKind::LParen);
            std::string cond = ParseExpression(scope);
            MatchKind(TokKind::RParen);
            MatchKind(TokKind::Semi);
            os << Indent(indent + 1) << "if (!(" << cond << ")) { break; }\n";
            os << Indent(indent) << "}\n";
            return;
        }

        // switch (expr) { case X: ... default: ... }
        if (MatchIdent("switch")) {
            MatchKind(TokKind::LParen);
            std::string expr = ParseExpression(scope);
            MatchKind(TokKind::RParen);
            os << Indent(indent) << "switch (" << expr << ") {\n";
            if (MatchKind(TokKind::LBrace)) {
                while (pos_ < end_pos && !IsEof() && Peek().kind != TokKind::RBrace) {
                    if (MatchIdent("case")) {
                        std::string cv = ParseExpression(scope);
                        MatchKind(TokKind::Colon);
                        os << Indent(indent + 1) << "case " << cv << ": {\n";
                        LocalScope inner = scope;
                        while (pos_ < end_pos && Peek().kind != TokKind::RBrace &&
                               !(Peek().kind == TokKind::Ident && (Peek().text == "case" || Peek().text == "default"))) {
                            if (MatchIdent("break")) { MatchKind(TokKind::Semi); continue; }
                            EmitStatement(os, end_pos, indent + 2, inner);
                        }
                        os << Indent(indent + 1) << "}\n";
                    } else if (MatchIdent("default")) {
                        MatchKind(TokKind::Colon);
                        os << Indent(indent + 1) << "default: {\n";
                        LocalScope inner = scope;
                        while (pos_ < end_pos && Peek().kind != TokKind::RBrace &&
                               !(Peek().kind == TokKind::Ident && (Peek().text == "case" || Peek().text == "default"))) {
                            if (MatchIdent("break")) { MatchKind(TokKind::Semi); continue; }
                            EmitStatement(os, end_pos, indent + 2, inner);
                        }
                        os << Indent(indent + 1) << "}\n";
                    } else {
                        Advance();
                    }
                }
                MatchKind(TokKind::RBrace);
            }
            os << Indent(indent) << "}\n";
            return;
        }

        // Local variable declaration
        if (LooksLikeVarDecl()) {
            EmitLocalVarDecl(os, indent, scope);
            return;
        }

        // Ignore gl_PointSize assignments cleanly
        if (Peek().kind == TokKind::Ident && Peek().text == "gl_PointSize") {
            while (pos_ < end_pos && !IsEof() && !MatchKind(TokKind::Semi)) Advance();
            return;
        }

        // Expression statement (including ++x / --x normalized to x++ / x--)
        std::string stmt = ParseStepOrExprStmt(scope);
        MatchKind(TokKind::Semi);
        if (!stmt.empty()) {
            os << Indent(indent) << stmt << ";\n";
        }
    }

    void EmitBodyBlock(std::ostringstream& os, size_t end_pos, int indent, LocalScope& scope) {
        os << "{\n";
        LocalScope inner = scope;
        if (MatchKind(TokKind::LBrace)) {
            while (pos_ < end_pos && !IsEof() && Peek().kind != TokKind::RBrace) {
                EmitStatement(os, end_pos, indent + 1, inner);
            }
            MatchKind(TokKind::RBrace);
        } else {
            EmitStatement(os, end_pos, indent + 1, inner);
        }
        os << Indent(indent) << "}\n";
    }

    std::string ParseForInitDecl(LocalScope& scope) {
        bool is_const = false;
        while (Peek().kind == TokKind::Ident && (IsPrecisionQualifier(Peek().text) || Peek().text == "const")) {
            if (Advance().text == "const") is_const = true;
        }
        std::string type_tok = Advance().text;
        GlslDataType dt = ParseBuiltinType(type_tok);
        std::string st_name;
        if (dt == GlslDataType::Unknown) {
            dt = GlslDataType::Struct;
            st_name = type_tok;
        }
        std::string vname = Advance().text;
        std::string wname = SanitizeIdent(vname);
        scope.var_rename[vname] = wname;
        scope.var_types[vname] = dt;
        std::string out = (is_const ? "let " : "var ") + wname + ": " + WgslTypeName(dt, st_name);
        if (MatchOp("=")) {
            out += " = " + ParseExpression(scope);
        }
        return out;
    }

    void EmitLocalVarDecl(std::ostringstream& os, int indent, LocalScope& scope) {
        bool is_const = false;
        while (Peek().kind == TokKind::Ident && (IsPrecisionQualifier(Peek().text) || Peek().text == "const")) {
            if (Advance().text == "const") is_const = true;
        }
        std::string type_tok = Advance().text;
        GlslDataType dt = ParseBuiltinType(type_tok);
        std::string st_name;
        if (dt == GlslDataType::Unknown) {
            dt = GlslDataType::Struct;
            st_name = type_tok;
        }
        u32 type_arr_len = 1;
        if (MatchKind(TokKind::LBracket)) {
            type_arr_len = EvalConstUintExpr();
            MatchKind(TokKind::RBracket);
        }

        for (;;) {
            if (Peek().kind != TokKind::Ident) break;
            std::string vname = Advance().text;
            std::string wname = SanitizeIdent(vname);
            u32 arr_len = type_arr_len;
            if (MatchKind(TokKind::LBracket)) {
                arr_len = EvalConstUintExpr();
                MatchKind(TokKind::RBracket);
            }
            std::string wt = WgslTypeName(dt, st_name);
            if (arr_len > 1) {
                wt = "array<" + wt + ", " + std::to_string(arr_len) + ">";
            }
            std::string init;
            if (MatchOp("=")) {
                init = ParseAssignment(scope);
            }
            scope.var_rename[vname] = wname;
            scope.var_types[vname] = dt;
            os << Indent(indent) << (is_const ? "let " : "var ") << wname << ": " << wt;
            if (!init.empty()) os << " = " << init;
            os << ";\n";

            if (!MatchKind(TokKind::Comma)) break;
        }
        MatchKind(TokKind::Semi);
    }

    std::string ParseStepOrExprStmt(LocalScope& scope) {
        // Rewrite standalone prefix `++x` / `--x` into WGSL `x++` / `x--`
        if (Peek().kind == TokKind::Op && (Peek().text == "++" || Peek().text == "--")) {
            std::string op = Advance().text;
            std::string target = ParsePostfix(scope);
            return target + op;
        }
        return ParseExpression(scope);
    }

    std::string TranslateExprSlice(size_t start, size_t end, const LocalScope& scope) {
        size_t saved = pos_;
        pos_ = start;
        LocalScope copy = scope;
        std::string e = (pos_ < end) ? ParseExpression(copy) : "";
        pos_ = saved;
        return e;
    }

    std::string ParseExpression(LocalScope& scope) {
        return ParseAssignment(scope);
    }

    std::string ParseAssignment(LocalScope& scope) {
        std::string lhs = ParseTernary(scope);
        if (Peek().kind == TokKind::Op) {
            const std::string& op = Peek().text;
            if (op == "=" || op == "+=" || op == "-=" || op == "*=" || op == "/=" ||
                op == "%=" || op == "&=" || op == "|=" || op == "^=" || op == "<<=" || op == ">>=") {
                Advance();
                std::string rhs = ParseAssignment(scope);
                return lhs + " " + op + " " + rhs;
            }
        }
        return lhs;
    }

    std::string ParseTernary(LocalScope& scope) {
        std::string cond = ParseLogicalOr(scope);
        if (MatchKind(TokKind::Question)) {
            std::string t_val = ParseExpression(scope);
            MatchKind(TokKind::Colon);
            std::string f_val = ParseTernary(scope);
            // WGSL select(falseVal, trueVal, cond)
            return "select(" + f_val + ", " + t_val + ", " + cond + ")";
        }
        return cond;
    }

    std::string ParseLogicalOr(LocalScope& scope) {
        std::string v = ParseLogicalXor(scope);
        while (MatchOp("||")) v = "(" + v + " || " + ParseLogicalXor(scope) + ")";
        return v;
    }

    std::string ParseLogicalXor(LocalScope& scope) {
        std::string v = ParseLogicalAnd(scope);
        while (MatchOp("^^")) v = "(" + v + " != " + ParseLogicalAnd(scope) + ")";
        return v;
    }

    std::string ParseLogicalAnd(LocalScope& scope) {
        std::string v = ParseBitOr(scope);
        while (MatchOp("&&")) v = "(" + v + " && " + ParseBitOr(scope) + ")";
        return v;
    }

    std::string ParseBitOr(LocalScope& scope) {
        std::string v = ParseBitXor(scope);
        while (MatchOp("|")) v = "(" + v + " | " + ParseBitXor(scope) + ")";
        return v;
    }

    std::string ParseBitXor(LocalScope& scope) {
        std::string v = ParseBitAnd(scope);
        while (MatchOp("^")) v = "(" + v + " ^ " + ParseBitAnd(scope) + ")";
        return v;
    }

    std::string ParseBitAnd(LocalScope& scope) {
        std::string v = ParseEquality(scope);
        while (MatchOp("&")) v = "(" + v + " & " + ParseEquality(scope) + ")";
        return v;
    }

    std::string ParseEquality(LocalScope& scope) {
        std::string v = ParseRelational(scope);
        for (;;) {
            if (MatchOp("==")) v = "(" + v + " == " + ParseRelational(scope) + ")";
            else if (MatchOp("!=")) v = "(" + v + " != " + ParseRelational(scope) + ")";
            else break;
        }
        return v;
    }

    std::string ParseRelational(LocalScope& scope) {
        std::string v = ParseShift(scope);
        for (;;) {
            if (MatchOp("<=")) v = "(" + v + " <= " + ParseShift(scope) + ")";
            else if (MatchOp(">=")) v = "(" + v + " >= " + ParseShift(scope) + ")";
            else if (MatchOp("<")) v = "(" + v + " < " + ParseShift(scope) + ")";
            else if (MatchOp(">")) v = "(" + v + " > " + ParseShift(scope) + ")";
            else break;
        }
        return v;
    }

    std::string ParseShift(LocalScope& scope) {
        std::string v = ParseAdditive(scope);
        for (;;) {
            if (MatchOp("<<")) v = "(" + v + " << " + ParseAdditive(scope) + ")";
            else if (MatchOp(">>")) v = "(" + v + " >> " + ParseAdditive(scope) + ")";
            else break;
        }
        return v;
    }

    std::string ParseAdditive(LocalScope& scope) {
        std::string v = ParseMultiplicative(scope);
        for (;;) {
            if (MatchOp("+")) v = "(" + v + " + " + ParseMultiplicative(scope) + ")";
            else if (MatchOp("-")) v = "(" + v + " - " + ParseMultiplicative(scope) + ")";
            else break;
        }
        return v;
    }

    std::string ParseMultiplicative(LocalScope& scope) {
        std::string v = ParseUnary(scope);
        for (;;) {
            if (MatchOp("*")) v = "(" + v + " * " + ParseUnary(scope) + ")";
            else if (MatchOp("/")) v = "(" + v + " / " + ParseUnary(scope) + ")";
            else if (MatchOp("%")) v = "(" + v + " % " + ParseUnary(scope) + ")";
            else break;
        }
        return v;
    }

    std::string ParseUnary(LocalScope& scope) {
        if (MatchOp("-")) return "(-" + ParseUnary(scope) + ")";
        if (MatchOp("+")) return ParseUnary(scope);
        if (MatchOp("!")) return "(!" + ParseUnary(scope) + ")";
        if (MatchOp("~")) return "(~" + ParseUnary(scope) + ")";
        if (MatchOp("++")) return "(" + ParseUnary(scope) + " + 1)";
        if (MatchOp("--")) return "(" + ParseUnary(scope) + " - 1)";
        return ParsePostfix(scope);
    }

    static std::string NormalizeSwizzle(std::string_view sw) {
        if (sw.empty() || sw.size() > 4) return std::string(sw);
        bool all_stpq = true;
        for (char c : sw) {
            if (c != 's' && c != 't' && c != 'p' && c != 'q') {
                all_stpq = false;
                break;
            }
        }
        if (!all_stpq) return std::string(sw);
        std::string out;
        out.reserve(sw.size());
        for (char c : sw) {
            switch (c) {
                case 's': out.push_back('x'); break;
                case 't': out.push_back('y'); break;
                case 'p': out.push_back('z'); break;
                case 'q': out.push_back('w'); break;
                default: out.push_back(c); break;
            }
        }
        return out;
    }

    std::string ParsePostfix(LocalScope& scope) {
        std::string base = ParsePrimary(scope);
        for (;;) {
            if (MatchKind(TokKind::LBracket)) {
                std::string idx = ParseExpression(scope);
                MatchKind(TokKind::RBracket);
                // If base is a packed uniform array (`u_gl.arr`), append `.x`/`.xy`/`.xyz` swizzle!
                std::string sw;
                if (base.starts_with("u_gl.")) {
                    std::string uname = base.substr(5);
                    if (auto it = default_uniform_index_.find(uname); it != default_uniform_index_.end()) {
                        sw = default_uniforms_[it->second].array_swizzle;
                    }
                }
                base = base + "[" + idx + "]" + sw;
                continue;
            }
            if (MatchKind(TokKind::Dot)) {
                if (Peek().kind == TokKind::Ident) {
                    std::string field = Advance().text;
                    // Handle .length() -> arrayLength or constant
                    if (field == "length" && Peek().kind == TokKind::LParen && Peek(1).kind == TokKind::RParen) {
                        Advance(); Advance();
                        base = "arrayLength(&" + base + ")";
                        continue;
                    }
                    // Handle flattened interface block alias (e.g. vs_out.uv -> _out.vs_out_uv)
                    if (auto it = io_block_aliases_.find(base + "." + field); it != io_block_aliases_.end()) {
                        auto rit = scope.var_rename.find(it->second);
                        base = (rit != scope.var_rename.end()) ? rit->second : it->second;
                        continue;
                    }
                    base = base + "." + NormalizeSwizzle(field);
                }
                continue;
            }
            if (MatchOp("++")) {
                base += "++";
                continue;
            }
            if (MatchOp("--")) {
                base += "--";
                continue;
            }
            break;
        }
        return base;
    }

    std::vector<std::string> ParseCallArgs(LocalScope& scope, std::vector<std::string>* raw_first_idents = nullptr) {
        std::vector<std::string> args;
        MatchKind(TokKind::LParen);
        while (!IsEof() && Peek().kind != TokKind::RParen) {
            if (raw_first_idents) {
                raw_first_idents->push_back(Peek().kind == TokKind::Ident ? Peek().text : "");
            }
            args.push_back(ParseAssignment(scope));
            if (!MatchKind(TokKind::Comma)) break;
        }
        MatchKind(TokKind::RParen);
        return args;
    }

    std::string ResolveSamplerName(const std::string& arg_expr, const std::string& raw_ident) const {
        if (!raw_ident.empty() && sampler_types_.count(raw_ident)) return raw_ident;
        if (sampler_types_.count(arg_expr)) return arg_expr;
        return !raw_ident.empty() ? raw_ident : arg_expr;
    }

    std::string RewriteCall(const std::string& fname, const std::vector<std::string>& args,
                            const std::vector<std::string>& raw_idents) {
        auto join_args = [&]() {
            std::string s;
            for (size_t i = 0; i < args.size(); ++i) {
                if (i > 0) s += ", ";
                s += args[i];
            }
            return s;
        };

        // ---- Type constructors & casts ----
        if (fname == "float") return "f32(" + join_args() + ")";
        if (fname == "int")   return "i32(" + join_args() + ")";
        if (fname == "uint")  return "u32(" + join_args() + ")";
        if (fname == "bool")  return "bool(" + join_args() + ")";
        if (fname == "vec2")  return "vec2<f32>(" + join_args() + ")";
        if (fname == "vec3")  return "vec3<f32>(" + join_args() + ")";
        if (fname == "vec4")  return "vec4<f32>(" + join_args() + ")";
        if (fname == "ivec2") return "vec2<i32>(" + join_args() + ")";
        if (fname == "ivec3") return "vec3<i32>(" + join_args() + ")";
        if (fname == "ivec4") return "vec4<i32>(" + join_args() + ")";
        if (fname == "uvec2") return "vec2<u32>(" + join_args() + ")";
        if (fname == "uvec3") return "vec3<u32>(" + join_args() + ")";
        if (fname == "uvec4") return "vec4<u32>(" + join_args() + ")";
        if (fname == "bvec2") return "vec2<bool>(" + join_args() + ")";
        if (fname == "bvec3") return "vec3<bool>(" + join_args() + ")";
        if (fname == "bvec4") return "vec4<bool>(" + join_args() + ")";

        if (fname == "mat2" || fname == "mat2x2") {
            if (args.size() == 1) {
                const std::string& a = args[0];
                return "mat2x2<f32>(vec2<f32>(" + a + ", 0.0), vec2<f32>(0.0, " + a + "))";
            }
            return "mat2x2<f32>(" + join_args() + ")";
        }
        if (fname == "mat3" || fname == "mat3x3") {
            if (args.size() == 1) {
                const std::string& a = args[0];
                // Distinguish mat3(mat4) vs mat3(scalar): check if arg is a mat4 identifier/expr
                bool looks_mat4 = false;
                if (!raw_idents.empty()) {
                    const std::string& r = raw_idents[0];
                    if (auto it = default_uniform_index_.find(r);
                        it != default_uniform_index_.end() && default_uniforms_[it->second].type == GlslDataType::Mat4) {
                        looks_mat4 = true;
                    }
                    if (auto it = anon_ubo_members_.find(r);
                        it != anon_ubo_members_.end() && it->second.type == GlslDataType::Mat4) {
                        looks_mat4 = true;
                    }
                }
                if (looks_mat4) {
                    return "mat3x3<f32>((" + a + ")[0].xyz, (" + a + ")[1].xyz, (" + a + ")[2].xyz)";
                }
                return "mat3x3<f32>(vec3<f32>(" + a + ", 0.0, 0.0), vec3<f32>(0.0, " + a +
                       ", 0.0), vec3<f32>(0.0, 0.0, " + a + "))";
            }
            return "mat3x3<f32>(" + join_args() + ")";
        }
        if (fname == "mat4" || fname == "mat4x4") {
            if (args.size() == 1) {
                const std::string& a = args[0];
                return "mat4x4<f32>(vec4<f32>(" + a + ", 0.0, 0.0, 0.0), vec4<f32>(0.0, " + a +
                       ", 0.0, 0.0), vec4<f32>(0.0, 0.0, " + a + ", 0.0), vec4<f32>(0.0, 0.0, 0.0, " + a + "))";
            }
            return "mat4x4<f32>(" + join_args() + ")";
        }

        // ---- Texture sampling ----
        if ((fname == "texture" || fname == "texture2D" || fname == "textureCube" || fname == "texture3D") &&
            args.size() >= 2) {
            std::string sname = ResolveSamplerName(args[0], raw_idents.empty() ? "" : raw_idents[0]);
            auto sit = sampler_types_.find(sname);
            GlslDataType st = (sit != sampler_types_.end()) ? sit->second : GlslDataType::Sampler2D;
            if (st == GlslDataType::Sampler2DShadow) {
                return "textureSampleCompare(_tex_" + sname + ", _samp_" + sname + ", (" + args[1] + ").xy, (" + args[1] + ").z)";
            }
            if (st == GlslDataType::Sampler2DArray) {
                return "textureSample(_tex_" + sname + ", _samp_" + sname + ", (" + args[1] + ").xy, i32((" + args[1] + ").z))";
            }
            if (args.size() == 3) {
                return "textureSampleBias(_tex_" + sname + ", _samp_" + sname + ", " + args[1] + ", " + args[2] + ")";
            }
            if (stage_ == GlslStage::Vertex) {
                return "textureSampleLevel(_tex_" + sname + ", _samp_" + sname + ", " + args[1] + ", 0.0)";
            }
            return "textureSample(_tex_" + sname + ", _samp_" + sname + ", " + args[1] + ")";
        }
        if ((fname == "textureLod" || fname == "texture2DLod" || fname == "textureCubeLod") && args.size() >= 3) {
            std::string sname = ResolveSamplerName(args[0], raw_idents.empty() ? "" : raw_idents[0]);
            return "textureSampleLevel(_tex_" + sname + ", _samp_" + sname + ", " + args[1] + ", " + args[2] + ")";
        }
        if ((fname == "textureGrad" || fname == "texture2DGrad") && args.size() >= 4) {
            std::string sname = ResolveSamplerName(args[0], raw_idents.empty() ? "" : raw_idents[0]);
            return "textureSampleGrad(_tex_" + sname + ", _samp_" + sname + ", " + args[1] + ", " + args[2] + ", " + args[3] + ")";
        }
        if ((fname == "textureProj" || fname == "texture2DProj") && args.size() >= 2) {
            std::string sname = ResolveSamplerName(args[0], raw_idents.empty() ? "" : raw_idents[0]);
            return "textureSample(_tex_" + sname + ", _samp_" + sname + ", ((" + args[1] + ").xy / (" + args[1] + ").z))";
        }
        if (fname == "texelFetch" && args.size() >= 3) {
            std::string sname = ResolveSamplerName(args[0], raw_idents.empty() ? "" : raw_idents[0]);
            return "textureLoad(_tex_" + sname + ", " + args[1] + ", " + args[2] + ")";
        }
        if (fname == "textureSize" && args.size() >= 2) {
            std::string sname = ResolveSamplerName(args[0], raw_idents.empty() ? "" : raw_idents[0]);
            return "vec2<i32>(textureDimensions(_tex_" + sname + ", " + args[1] + "))";
        }

        // ---- Built-in math rewrites ----
        if (fname == "atan" && args.size() == 2) return "atan2(" + args[0] + ", " + args[1] + ")";
        if (fname == "inversesqrt") return "inverseSqrt(" + join_args() + ")";
        if (fname == "dFdx") return "dpdx(" + join_args() + ")";
        if (fname == "dFdy") return "dpdy(" + join_args() + ")";
        if (fname == "mod" && args.size() == 2) {
            return "((" + args[0] + ") - (" + args[1] + ") * floor((" + args[0] + ") / (" + args[1] + ")))";
        }
        if (fname == "lessThan" && args.size() == 2) return "((" + args[0] + ") < (" + args[1] + "))";
        if (fname == "lessThanEqual" && args.size() == 2) return "((" + args[0] + ") <= (" + args[1] + "))";
        if (fname == "greaterThan" && args.size() == 2) return "((" + args[0] + ") > (" + args[1] + "))";
        if (fname == "greaterThanEqual" && args.size() == 2) return "((" + args[0] + ") >= (" + args[1] + "))";
        if (fname == "equal" && args.size() == 2) return "((" + args[0] + ") == (" + args[1] + "))";
        if (fname == "notEqual" && args.size() == 2) return "((" + args[0] + ") != (" + args[1] + "))";
        if (fname == "not" && args.size() == 1) return "(!(" + args[0] + "))";
        if (fname == "floatBitsToInt") return "bitcast<i32>(" + join_args() + ")";
        if (fname == "floatBitsToUint") return "bitcast<u32>(" + join_args() + ")";
        if (fname == "intBitsToFloat" || fname == "uintBitsToFloat") return "bitcast<f32>(" + join_args() + ")";
        if (fname == "clamp" && args.size() == 3) {
            auto is_num = [](const std::string& s, const char* a, const char* b, const char* c) {
                return s == a || s == b || s == c;
            };
            if (is_num(args[1], "0.0", "0.0f", "0") && is_num(args[2], "1.0", "1.0f", "1")) {
                return "saturate(" + args[0] + ")";
            }
        }
        if (fname == "packHalf2x16") return "pack2x16float(" + join_args() + ")";
        if (fname == "unpackHalf2x16") return "unpack2x16float(" + join_args() + ")";

        // User-defined helper function with out/inout parameters
        if (auto fit = func_by_name_.find(fname); fit != func_by_name_.end()) {
            const auto& f = functions_[fit->second];
            std::string s = SanitizeIdent(fname) + "(";
            for (size_t i = 0; i < args.size(); ++i) {
                if (i > 0) s += ", ";
                if (i < f.params.size() && (f.params[i].is_out || f.params[i].is_inout)) {
                    s += "&" + args[i];
                } else {
                    s += args[i];
                }
            }
            s += ")";
            return s;
        }

        // Default: pass through standard WGSL builtins (`mix`, `clamp`, `fract`, `dot`, `normalize`, etc.)
        return SanitizeIdent(fname) + "(" + join_args() + ")";
    }

    std::string ParsePrimary(LocalScope& scope) {
        if (MatchKind(TokKind::LParen)) {
            std::string e = ParseExpression(scope);
            MatchKind(TokKind::RParen);
            return "(" + e + ")";
        }
        if (Peek().kind == TokKind::Number) {
            return Advance().text;
        }
        if (Peek().kind == TokKind::Ident) {
            std::string name = Advance().text;
            if (name == "true" || name == "false") return name;

            // Array constructor: float[4](a, b, c, d) or vec3[2](...)
            if (IsTypeName(name) && Peek().kind == TokKind::LBracket) {
                Advance();  // '['
                u32 arr_len = EvalConstUintExpr();
                MatchKind(TokKind::RBracket);
                if (Peek().kind == TokKind::LParen) {
                    auto args = ParseCallArgs(scope);
                    GlslDataType dt = ParseBuiltinType(name);
                    std::string wt = (dt != GlslDataType::Unknown) ? WgslTypeName(dt) : SanitizeIdent(name);
                    std::string s = "array<" + wt + ", " + std::to_string(arr_len) + ">(";
                    for (size_t i = 0; i < args.size(); ++i) {
                        if (i > 0) s += ", ";
                        s += args[i];
                    }
                    s += ")";
                    return s;
                }
            }

            // Function / constructor call
            if (Peek().kind == TokKind::LParen) {
                std::vector<std::string> raw_idents;
                auto args = ParseCallArgs(scope, &raw_idents);
                return RewriteCall(name, args, raw_idents);
            }

            // Local variable / parameter / IO variable
            if (auto it = scope.var_rename.find(name); it != scope.var_rename.end()) {
                return it->second;
            }
            // Loose uniform in GlDefaultUniforms
            if (auto it = default_uniform_index_.find(name); it != default_uniform_index_.end()) {
                const auto& u = default_uniforms_[it->second];
                std::string expr = "u_gl." + SanitizeIdent(u.name);
                if (u.type == GlslDataType::Bool && u.array_len == 1) {
                    return "(" + expr + " != 0u)";
                }
                return expr;
            }
            // Anonymous UBO block member
            if (auto it = anon_ubo_members_.find(name); it != anon_ubo_members_.end()) {
                return it->second.block_var + "." + it->second.field_name;
            }
            return SanitizeIdent(name);
        }
        // Fallback: consume unexpected token to guarantee forward progress
        if (!IsEof()) Advance();
        return "0";
    }

    GlslStage stage_;
    const std::vector<Token>& toks_;
    const GlslCompileOptions& opts_;
    size_t pos_ = 0;
    std::string error_;

    std::unordered_map<std::string, StructDecl> structs_;
    std::vector<std::string> struct_order_;
    std::unordered_map<std::string, i64> const_ints_;

    std::vector<SharedUniformDecl> local_uniform_decls_;
    std::unordered_set<std::string> parsed_uniform_names_;
    std::vector<DefaultUniformEntry> default_uniforms_;
    std::unordered_map<std::string, size_t> default_uniform_index_;
    u32 default_ubo_size_ = 0;

    std::vector<ParsedBlockDecl> blocks_;
    std::unordered_map<std::string, UboMemberInfo> anon_ubo_members_;

    std::vector<std::string> sampler_order_;
    std::unordered_map<std::string, GlslDataType> sampler_types_;
    std::unordered_map<std::string, u32> sampler_slots_;
    u32 next_sampler_slot_ = 0;

    std::vector<GlslIoVar> inputs_;
    std::vector<GlslIoVar> outputs_;
    std::unordered_set<std::string> input_names_;
    std::unordered_set<std::string> output_names_;
    std::unordered_map<std::string, std::string> io_block_aliases_;

    std::vector<PrivateGlobalDecl> private_globals_;
    std::vector<FuncInfo> functions_;
    std::unordered_map<std::string, size_t> func_by_name_;

    u32 compute_local_x_ = 1, compute_local_y_ = 1, compute_local_z_ = 1;
    bool uses_vertex_id_ = false;
    bool uses_instance_id_ = false;
    bool uses_frag_color_ = false;
    bool uses_frag_coord_ = false;
    bool uses_front_facing_ = false;
    bool uses_frag_depth_ = false;
    bool uses_point_coord_ = false;
    bool uses_global_invoc_id_ = false;
    bool uses_local_invoc_id_ = false;
    bool uses_workgroup_id_ = false;
};

}  // namespace

GlslCompileResult CompileGlslToWgsl(GlslStage stage,
                                    std::string_view glsl_source,
                                    const GlslCompileOptions& options) {
    if (glsl_source.empty()) {
        GlslCompileResult r;
        r.error = "Empty GLSL source";
        return r;
    }
    auto pp = PreprocessGlsl(glsl_source);
    auto toks = Tokenize(pp.code);
    GlslTranslator tr(stage, toks, options);
    return tr.Run();
}

GlslLinkResult LinkGlslProgramToWgsl(std::string_view vs_source,
                                     std::string_view fs_source,
                                     const GlslCompileOptions& options) {
    GlslLinkResult out;

    // Pre-pass: compile both stages individually to inspect varyings, loose uniforms, and samplers
    auto vs_pre = CompileGlslToWgsl(GlslStage::Vertex, vs_source, options);
    if (!vs_pre.success) {
        out.error = "Vertex shader error: " + vs_pre.error;
        return out;
    }
    auto fs_pre = CompileGlslToWgsl(GlslStage::Fragment, fs_source, options);
    if (!fs_pre.success) {
        out.error = "Fragment shader error: " + fs_pre.error;
        return out;
    }

    // Build shared linking options
    GlslCompileOptions linked_opts = options;

    // 1. Match VS outputs -> FS inputs by name
    std::unordered_set<u32> used_locs;
    for (const auto& v : vs_pre.outputs) {
        if (v.has_explicit_location) {
            linked_opts.varying_locations[v.name] = v.location;
            used_locs.insert(v.location);
        }
    }
    for (const auto& v : fs_pre.inputs) {
        if (v.has_explicit_location && !linked_opts.varying_locations.count(v.name)) {
            linked_opts.varying_locations[v.name] = v.location;
            used_locs.insert(v.location);
        }
    }
    u32 next_loc = 0;
    for (const auto& v : vs_pre.outputs) {
        if (!linked_opts.varying_locations.count(v.name)) {
            while (used_locs.count(next_loc)) ++next_loc;
            linked_opts.varying_locations[v.name] = next_loc++;
            used_locs.insert(linked_opts.varying_locations[v.name]);
        }
    }
    for (const auto& v : fs_pre.inputs) {
        if (!linked_opts.varying_locations.count(v.name)) {
            while (used_locs.count(next_loc)) ++next_loc;
            linked_opts.varying_locations[v.name] = next_loc++;
            used_locs.insert(linked_opts.varying_locations[v.name]);
        }
    }

    // 2. Merge loose uniforms from VS + FS into one deterministic shared default UBO
    // Collect in deterministic sorted-by-offset order per stage
    auto collect_stage_uniforms = [&](const GlslCompileResult& stage_res,
                                      std::unordered_set<std::string>& seen) {
        std::vector<UniformField> list;
        for (const auto& [_, uf] : stage_res.uniforms) {
            if (!uf.is_sampler) list.push_back(uf);
        }
        std::sort(list.begin(), list.end(),
                  [](const UniformField& a, const UniformField& b) { return a.byte_offset < b.byte_offset; });
        for (const auto& uf : list) {
            if (seen.insert(uf.name).second) {
                SharedUniformDecl d;
                d.name = uf.name;
                d.type = uf.type;
                d.array_length = uf.array_length;
                linked_opts.shared_uniforms.push_back(std::move(d));
            }
        }
    };
    std::unordered_set<std::string> seen_uniforms;
    collect_stage_uniforms(vs_pre, seen_uniforms);
    collect_stage_uniforms(fs_pre, seen_uniforms);

    // 3. Assign non-overlapping sampler slots across VS + FS
    u32 next_samp_slot = 0;
    for (const auto& [name, slot] : linked_opts.sampler_slots) {
        next_samp_slot = std::max(next_samp_slot, slot + 1u);
    }
    auto assign_samplers = [&](const GlslCompileResult& stage_res) {
        std::vector<std::pair<u32, std::string>> sorted;
        for (const auto& [name, slot] : stage_res.samplers) sorted.emplace_back(slot, name);
        std::sort(sorted.begin(), sorted.end());
        for (const auto& [_, name] : sorted) {
            if (!linked_opts.sampler_slots.count(name)) {
                linked_opts.sampler_slots[name] = next_samp_slot++;
            }
        }
    };
    assign_samplers(vs_pre);
    assign_samplers(fs_pre);

    // Recompile both stages with the unified link options
    out.vertex = CompileGlslToWgsl(GlslStage::Vertex, vs_source, linked_opts);
    if (!out.vertex.success) {
        out.error = "Linked vertex shader error: " + out.vertex.error;
        return out;
    }
    out.fragment = CompileGlslToWgsl(GlslStage::Fragment, fs_source, linked_opts);
    if (!out.fragment.success) {
        out.error = "Linked fragment shader error: " + out.fragment.error;
        return out;
    }

    out.success = true;
    out.ubo_size = std::max(out.vertex.ubo_size, out.fragment.ubo_size);
    out.uniforms = out.vertex.uniforms;
    for (const auto& [k, v] : out.fragment.uniforms) {
        out.uniforms.try_emplace(k, v);
    }
    out.samplers = linked_opts.sampler_slots;
    out.uniform_blocks = out.vertex.uniform_blocks;
    for (const auto& [k, v] : out.fragment.uniform_blocks) {
        out.uniform_blocks.try_emplace(k, v);
    }
    for (const auto& v : out.vertex.inputs) {
        out.attribs[v.name] = v.location;
    }
    return out;
}

}  // namespace wasmnx::gpu
