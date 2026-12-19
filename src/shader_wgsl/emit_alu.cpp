#include "emit_alu.hpp"

#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "emit_wgsl.hpp"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace wasmnx::gpu::wgsl {
namespace {

using Shader::IR::Inst;
using enum Shader::IR::Opcode;
using fmt::format;

std::string Insert(const Inst& inst, unsigned width) {
    // The Maxwell frontend supplies the component as an immediate.
    const auto index = inst.Arg(2).Resolve();
    if (!index.IsImmediate() || index.U32() >= width) {
        throw std::invalid_argument(format("Invalid component in {}", inst.GetOpcode()));
    }
    const auto vector = Value(inst.Arg(0));
    std::string expr = format("vec{}(", width);
    for (unsigned i = 0; i < width; ++i) {
        if (i != 0) {
            expr += ", ";
        }
        expr += i == index.U32() ? Value(inst.Arg(1)) : format("{}[{}]", vector, i);
    }
    return expr + ")";
}

std::string AddFlag(const Inst& inst) {
    const auto* add = inst.Arg(0).TryInstRecursive();
    if (!add || add->GetOpcode() != IAdd32) {
        throw std::invalid_argument(format("{} requires IAdd32", inst.GetOpcode()));
    }
    const auto sum = Value(inst.Arg(0));
    const auto a = Value(add->Arg(0));
    if (inst.GetOpcode() == GetCarryFromOp) {
        return format("({} < {})", sum, a);
    }
    // Both operands have a different sign from the sum on signed overflow.
    return format("((({0} ^ {1}) & ({0} ^ {2})) >= 0x80000000u)", sum, a, Value(add->Arg(1)));
}

std::string IsNan(const std::string& value) {
    return format("((bitcast<u32>({}) & 0x7fffffffu) > 0x7f800000u)", value);
}

std::string Multiply(const Inst& inst) {
    const bool fused = inst.GetOpcode() == FPFma32;
    const auto a = Value(inst.Arg(0));
    const auto b = Value(inst.Arg(1));
    const auto c = fused ? Value(inst.Arg(2)) : "0.0f";
    const auto result = fused ? format("fma({}, {}, {})", a, b, c) : format("({} * {})", a, b);
    if (inst.Flags<Shader::IR::FpControl>().fmz_mode == Shader::IR::FmzMode::FMZ) {
        return format("select({}, {}, ({} == 0.0f) || ({} == 0.0f))", result, c, a, b);
    }
    return result;
}

// Yuzu lowers 64-bit integer operations to (low, high) words. Conversions
// can survive the pass, so keep both words when crossing the float boundary.
std::string FloatToWords(const std::string& x, bool is_signed) {
    if (!is_signed) {
        return format("select(vec2<u32>(u32({0} % 4294967296.0f), u32({0} / 4294967296.0f)), "
                      "vec2<u32>(0xffffffffu), {0} >= 18446744073709551616.0f)", x);
    }
    const auto lo = format("u32(abs({}) % 4294967296.0f)", x);
    return format("select(vec2<u32>(select({1}, 0u - {1}, {0} < 0.0f), "
                  "bitcast<u32>(i32(floor(trunc({0}) / 4294967296.0f)))), "
                  "vec2<u32>(0xffffffffu, 0x7fffffffu), {0} >= 9223372036854775808.0f)", x, lo);
}

std::string WordsToFloat(const std::string& words, bool is_signed) {
    const auto positive = format("(f32({0}.y) * 4294967296.0f + f32({0}.x))", words);
    if (!is_signed) {
        return positive;
    }
    // Complement both words before converting negative numbers to avoid cancellation.
    return format("select({1}, -(f32(~{0}.y) * 4294967296.0f + f32(~{0}.x) + 1.0f), "
                  "{0}.y >= 0x80000000u)", words, positive);
}

} // namespace

std::string EmitAlu(const Inst& inst) {
    const auto arg = [&](size_t i) { return Value(inst.Arg(i)); };
    const auto unary = [&](std::string_view fn) { return format("{}({})", fn, arg(0)); };
    const auto binary = [&](std::string_view op) {
        return format("({} {} {})", arg(0), op, arg(1));
    };
    const auto compare_signed = [&](std::string_view op) {
        return format("(bitcast<i32>({}) {} bitcast<i32>({}))", arg(0), op, arg(1));
    };
    switch (inst.GetOpcode()) {
    case CompositeConstructU32x2:
    case CompositeConstructF32x2:
        return format("vec2({}, {})", arg(0), arg(1));
    case CompositeConstructU32x3:
    case CompositeConstructF32x3:
        return format("vec3({}, {}, {})", arg(0), arg(1), arg(2));
    case CompositeConstructU32x4:
    case CompositeConstructF32x4:
        return format("vec4({}, {}, {}, {})", arg(0), arg(1), arg(2), arg(3));
    case CompositeExtractU32x2:
    case CompositeExtractU32x3:
    case CompositeExtractU32x4:
    case CompositeExtractF32x2:
    case CompositeExtractF32x3:
    case CompositeExtractF32x4:
        return format("{}[{}]", arg(0), arg(1));
    case CompositeInsertU32x2:
    case CompositeInsertF32x2:
        return Insert(inst, 2);
    case CompositeInsertU32x3:
    case CompositeInsertF32x3:
        return Insert(inst, 3);
    case CompositeInsertU32x4:
    case CompositeInsertF32x4:
        return Insert(inst, 4);
    case SelectU1:
    case SelectU8:
    case SelectU16:
    case SelectU32:
    case SelectU64:
    case SelectF16:
    case SelectF32:
    case SelectF64:
        return format("select({}, {}, {})", arg(2), arg(1), arg(0));
    case BitCastU32F32: return unary("bitcast<u32>");
    case BitCastF32U32: return unary("bitcast<f32>");
    case BitCastU16F16: return format("pack2x16float(vec2({}, 0.0f))", arg(0));
    case BitCastF16U16: return format("unpack2x16float({}).x", arg(0));
    case PackUint2x32:
    case UnpackUint2x32: return arg(0);
    case PackHalf2x16: return unary("pack2x16float");
    case UnpackHalf2x16: return unary("unpack2x16float");

    case GetZeroFromOp: return format("({} == 0u)", arg(0));
    case GetSignFromOp: return format("({} >= 0x80000000u)", arg(0));
    case GetCarryFromOp:
    case GetOverflowFromOp: return AddFlag(inst);

    case FPAbs32: return unary("abs");
    case FPAdd32:
    case IAdd32: return binary("+");
    case FPFma32:
    case FPMul32: return Multiply(inst);
    case FPNeg32: return format("(-({}))", arg(0));
    case FPRecip32:
    case FPRecip64: return format("(1.0f / {})", arg(0));
    case FPRecipSqrt32:
    case FPRecipSqrt64: return unary("inverseSqrt");
    case FPSqrt: return unary("sqrt");
    case FPSin: return unary("sin");
    case FPExp2: return unary("exp2");
    case FPCos: return unary("cos");
    case FPLog2: return unary("log2");
    case FPSaturate32: return format("clamp({}, 0.0f, 1.0f)", arg(0));
    case FPRoundEven32: return unary("round");
    case FPFloor32: return unary("floor");
    case FPCeil32: return unary("ceil");
    case FPTrunc32: return unary("trunc");
    case FPIsNan32: return IsNan(arg(0));

    case FPOrdEqual32:
    case IEqual: return binary("==");
    case FPOrdNotEqual32:
        return format("({} && !{} && !{})", binary("!="), IsNan(arg(0)), IsNan(arg(1)));
    case FPOrdLessThan32:
    case ULessThan: return binary("<");
    case FPOrdLessThanEqual32:
    case ULessThanEqual: return binary("<=");
    case FPOrdGreaterThan32:
    case UGreaterThan: return binary(">");
    case FPOrdGreaterThanEqual32:
    case UGreaterThanEqual: return binary(">=");
    case FPUnordEqual32:
        return format("({} || {} || {})", binary("=="), IsNan(arg(0)), IsNan(arg(1)));
    case FPUnordNotEqual32:
    case INotEqual:
    case LogicalXor: return binary("!=");
    // Unordered comparisons include NaNs, so negate the complementary ordered test.
    case FPUnordLessThan32: return "!" + binary(">=");
    case FPUnordLessThanEqual32: return "!" + binary(">");
    case FPUnordGreaterThan32: return "!" + binary("<=");
    case FPUnordGreaterThanEqual32: return "!" + binary("<");

    case ISub32: return binary("-");
    case IMul32: return binary("*");
    case SDiv32:
        return format("bitcast<u32>(bitcast<i32>({}) / bitcast<i32>({}))", arg(0), arg(1));
    case UDiv32: return binary("/");
    case INeg32: return format("(0u - {})", arg(0));
    case IAbs32: return format("bitcast<u32>(abs(bitcast<i32>({})))", arg(0));
    case ShiftLeftLogical32: return format("({} << ({} & 31u))", arg(0), arg(1));
    case ShiftRightLogical32: return format("({} >> ({} & 31u))", arg(0), arg(1));
    case ShiftRightArithmetic32:
        return format("bitcast<u32>(bitcast<i32>({}) >> ({} & 31u))", arg(0), arg(1));
    case BitwiseAnd32: return binary("&");
    case BitwiseOr32: return binary("|");
    case BitwiseXor32: return binary("^");
    case BitFieldInsert:
        return format("insertBits({}, {}, {}, {})", arg(0), arg(1), arg(2), arg(3));
    case BitFieldSExtract:
        return format("bitcast<u32>(extractBits(bitcast<i32>({}), {}, {}))",
                      arg(0), arg(1), arg(2));
    case BitFieldUExtract: return format("extractBits({}, {}, {})", arg(0), arg(1), arg(2));
    case BitReverse32: return unary("reverseBits");
    case BitCount32: return unary("countOneBits");
    case BitwiseNot32: return format("(~{})", arg(0));
    case FindSMsb32: return format("bitcast<u32>(firstLeadingBit(bitcast<i32>({})))", arg(0));
    case FindUMsb32: return unary("firstLeadingBit");
    case SMin32:
        return format("bitcast<u32>(min(bitcast<i32>({}), bitcast<i32>({})))", arg(0), arg(1));
    case SMax32:
        return format("bitcast<u32>(max(bitcast<i32>({}), bitcast<i32>({})))", arg(0), arg(1));
    case SClamp32:
        return format("bitcast<u32>(clamp(bitcast<i32>({}), bitcast<i32>({}), bitcast<i32>({})))",
                      arg(0), arg(1), arg(2));
    case SLessThan: return compare_signed("<");
    case SLessThanEqual: return compare_signed("<=");
    case SGreaterThan: return compare_signed(">");
    case SGreaterThanEqual: return compare_signed(">=");
    case FPMin32:
    case FPMin64:
    case UMin32: return format("min({}, {})", arg(0), arg(1));
    case FPMax32:
    case FPMax64:
    case UMax32: return format("max({}, {})", arg(0), arg(1));
    case FPClamp32:
    case UClamp32: return format("clamp({}, {}, {})", arg(0), arg(1), arg(2));
    case LogicalOr: return binary("||");
    case LogicalAnd: return binary("&&");
    case LogicalNot: return format("(!{})", arg(0));

    case ConvertS16F32: return format("bitcast<u32>(extractBits(i32({}), 0u, 16u))", arg(0));
    case ConvertU16F32: return format("(u32({}) & 0xffffu)", arg(0));
    // The F2I clamp's positive upper bounds round up to powers of two in f32.
    case ConvertS32F32:
        return format("select(bitcast<u32>(i32({0})), 0x7fffffffu, {0} >= 2147483648.0f)", arg(0));
    case ConvertU32F32:
        return format("select(u32({0}), 0xffffffffu, {0} >= 4294967296.0f)", arg(0));
    case ConvertS64F32: return FloatToWords(arg(0), true);
    case ConvertU64F32: return FloatToWords(arg(0), false);
    case ConvertU64U32: return format("vec2({}, 0u)", arg(0));
    case ConvertU32U64: return format("{}.x", arg(0));
    case ConvertF32S8: return format("f32(extractBits(bitcast<i32>({}), 0u, 8u))", arg(0));
    case ConvertF32S16: return format("f32(extractBits(bitcast<i32>({}), 0u, 16u))", arg(0));
    case ConvertF32S32: return format("f32(bitcast<i32>({}))", arg(0));
    case ConvertF32S64: return WordsToFloat(arg(0), true);
    case ConvertF32U8: return format("f32({} & 0xffu)", arg(0));
    case ConvertF32U16: return format("f32({} & 0xffffu)", arg(0));
    case ConvertF32U32: return unary("f32");
    case ConvertF32U64: return WordsToFloat(arg(0), false);
    case DPdxFine: return unary("dpdxFine");
    case DPdyFine: return unary("dpdyFine");
    case DPdxCoarse: return unary("dpdxCoarse");
    case DPdyCoarse: return unary("dpdyCoarse");
    default:
        throw std::invalid_argument(format("Unsupported WGSL opcode {}", inst.GetOpcode()));
    }
}

} // namespace wasmnx::gpu::wgsl
