#include "specialize_branches.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <deque>
#include <map>
#include <set>

#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/opcodes.h"

namespace wasmnx::gpu {
namespace {
using Shader::Maxwell::Opcode;

constexpr u32 kProgramHeaderSize = 80;
constexpr u32 kZeroReg = 255;
constexpr u32 kTruePred = 7;
constexpr u32 kFlowTestTrue = 15;
constexpr u32 kUnknown = ~0u;
constexpr u64 kNop = 0x50B0'0000'0007'0F00ULL;
constexpr size_t kMaxSteps = 4'000'000;

constexpr u32 Bits(u64 insn, u32 first, u32 count) {
    return static_cast<u32>((insn >> first) & ((1ULL << count) - 1));
}
constexpr bool Bit(u64 insn, u32 index) { return ((insn >> index) & 1) != 0; }
constexpr s32 Signed(u32 value, u32 bits) { return static_cast<s32>(value << (32 - bits)) >> (32 - bits); }

// Every fourth word schedules the next three instructions.
constexpr u32 Align(u32 pc) { return pc % 32 == 0 ? pc + 8 : pc; }
constexpr u32 Next(u32 pc) { return Align(pc + 8); }

// Sets of uniform words, shared by every value that depends on the same ones.
class Dependencies {
public:
    u32 Add(u32 bank, u32 offset) { return Intern({(bank << 16) | offset}); }
    u32 Union(u32 a, u32 b) {
        if (a == b || b == 0) return a;
        if (a == 0) return b;
        const auto [it, inserted] = unions_.try_emplace({std::min(a, b), std::max(a, b)}, 0u);
        if (inserted) {
            std::vector<u32> merged;
            std::set_union(sets_[a].begin(), sets_[a].end(), sets_[b].begin(), sets_[b].end(),
                           std::back_inserter(merged));
            it->second = Intern(std::move(merged));
        }
        return it->second;
    }
    const std::vector<u32>& Words(u32 id) const { return sets_[id]; }

private:
    u32 Intern(std::vector<u32> words) {
        const auto [it, inserted] = ids_.try_emplace(words, static_cast<u32>(sets_.size()));
        if (inserted) sets_.push_back(std::move(words));
        return it->second;
    }

    std::vector<std::vector<u32>> sets_{{}};
    std::map<std::vector<u32>, u32> ids_{{{}, 0}};
    std::map<std::pair<u32, u32>, u32> unions_;
};

struct Value {
    u32 bits = 0;
    u32 deps = kUnknown;

    bool Known() const { return deps != kUnknown; }
    bool operator==(const Value&) const = default;
};

struct StackEntry {
    Opcode kind;
    u32 target;
};

struct State {
    std::array<Value, 256> regs{};
    std::array<Value, 8> preds{};
    std::map<u32, Value> local;
    std::vector<StackEntry> stack;
};

enum class Operand { Reg, Cbuf, Imm };

struct Decision {
    bool runs = false;
    std::optional<u32> jump;  // The only target of an indirect branch
};

struct Unsupported {};

class Analyzer {
public:
    Analyzer(std::span<const u8> code, std::span<const u8> cb1, const UniformReader& read)
        : code_{code}, cb1_{cb1}, read_{read} {}

    std::optional<SpecializedShader> Run(std::span<const u8> bytes) {
        FindStaticLabels();
        // An indirect branch can lead into code that was already walked as one piece
        while (!Solve()) {
        }
        SpecializedShader out;
        out.code.assign(bytes.begin(), bytes.end());
        u8* const patched = out.code.data() + (bytes.size() - code_.size());
        used_ = 0;
        recording_ = true;
        for (auto& [pc, state] : states_) {
            State copy = state;
            Walk(pc, copy);
        }
        for (const auto& [pc, decision] : decisions_) {
            u64 insn = Read(pc);
            if (decision.jump) {
                constexpr u64 kBra = 0xE240ULL << 48;
                const u64 offset = static_cast<u64>(*decision.jump - pc - 8) & 0xFFFFFFu;
                insn = kBra | (offset << 20) | (insn & (0xFULL << 16)) | kFlowTestTrue;
            }
            if (predicates_.contains(pc)) {
                insn = decision.runs ? (insn & ~(0xFULL << 16)) | (static_cast<u64>(kTruePred) << 16) : kNop;
            }
            std::memcpy(patched + pc, &insn, sizeof(insn));
        }
        for (const u32 word : deps_.Words(used_)) {
            const u32 bank = word >> 16, offset = word & 0xFFFFu;
            out.uniforms.push_back({bank, offset, *read_(bank, offset)});
        }
        out.live_instructions = live_;
        return out;
    }

private:
    u64 Read(u32 pc) const {
        if (pc % 8 != 0 || pc + 8 > code_.size()) throw Unsupported{};
        u64 insn;
        std::memcpy(&insn, code_.data() + pc, sizeof(insn));
        return insn;
    }

    static u32 BranchTarget(u32 pc, u64 insn) {
        return Align(pc + 8 + static_cast<u32>(Signed(Bits(insn, 20, 24), 24)));
    }

    void FindStaticLabels() {
        for (u32 pc = Align(0); pc + 8 <= code_.size(); pc = Next(pc)) {
            const u64 insn = Read(pc);
            switch (static_cast<u32>(insn >> 52)) {
            case 0xE24:  // BRA
            case 0xE29:  // SSY
            case 0xE2A:  // PBK
            case 0xE2B:  // PCNT
                labels_.insert(BranchTarget(pc, insn));
                break;
            default:
                break;
            }
        }
    }

    bool Solve() {
        states_.clear();
        pending_.clear();
        restart_ = false;
        const u32 entry = Align(0);
        labels_.insert(entry);
        states_[entry] = State{};
        pending_.insert(entry);
        while (!pending_.empty()) {
            const u32 pc = *pending_.begin();
            pending_.erase(pending_.begin());
            State state = states_[pc];
            Walk(pc, state);
            if (restart_) return false;
        }
        return true;
    }

    Value Join(const Value& a, const Value& b) {
        if (!a.Known() || !b.Known() || a.bits != b.bits) return {};
        return {a.bits, deps_.Union(a.deps, b.deps)};
    }

    void JoinInto(State& into, const State& from) {
        for (size_t i = 0; i < into.regs.size(); ++i) into.regs[i] = Join(into.regs[i], from.regs[i]);
        for (size_t i = 0; i < into.preds.size(); ++i) into.preds[i] = Join(into.preds[i], from.preds[i]);
        for (auto it = into.local.begin(); it != into.local.end();) {
            const auto other = from.local.find(it->first);
            it->second = other == from.local.end() ? Value{} : Join(it->second, other->second);
            it = it->second.Known() ? std::next(it) : into.local.erase(it);
        }
    }

    void Flow(u32 target, const State& state) {
        if (recording_) return;
        if (!labels_.contains(target)) {
            labels_.insert(target);
            restart_ = true;
            return;
        }
        const auto [it, inserted] = states_.try_emplace(target, state);
        if (inserted) {
            pending_.insert(target);
            return;
        }
        // Like the translator, trust the first path here to have the right stack
        State joined = it->second;
        JoinInto(joined, state);
        if (joined.regs != it->second.regs || joined.preds != it->second.preds || joined.local != it->second.local) {
            it->second = std::move(joined);
            pending_.insert(target);
        }
    }

    void Decide(u32 pc, u32 deps, bool runs, std::optional<u32> jump = {}) {
        if (!recording_) return;
        used_ = deps_.Union(used_, deps);
        Decision& decision = decisions_[pc];
        decision.runs = runs;
        if (jump) {
            decision.jump = jump;
        } else {
            predicates_.insert(pc);
        }
    }

    void Walk(u32 pc, State& state) {
        for (bool first = true;; first = false) {
            if (!first && labels_.contains(pc)) {
                Flow(pc, state);
                return;
            }
            if (++steps_ > kMaxSteps) throw Unsupported{};
            if (recording_) ++live_;
            const u64 insn = Read(pc);
            const Opcode opcode = Shader::Maxwell::Decode(insn);
            if (opcode == Opcode::SSY || opcode == Opcode::PBK || opcode == Opcode::PCNT) {
                state.stack.push_back({opcode, BranchTarget(pc, insn)});  // These have no predicate
                pc = Next(pc);
                continue;
            }
            const Value pred = Pred(state, Bits(insn, 16, 3), Bit(insn, 19));
            const bool always = Bits(insn, 16, 4) == kTruePred;
            if (pred.Known() && !always) Decide(pc, pred.deps, pred.bits != 0);
            if (pred.Known() && pred.bits == 0) {
                pc = Next(pc);
                continue;
            }
            switch (opcode) {
            case Opcode::BRA:
            case Opcode::SYNC:
            case Opcode::BRK:
            case Opcode::CONT:
            case Opcode::EXIT: {
                if (opcode == Opcode::BRA && Bit(insn, 5)) throw Unsupported{};
                if (opcode != Opcode::EXIT) {
                    State taken = state;
                    const u32 target = opcode == Opcode::BRA ? BranchTarget(pc, insn) : Pop(taken, opcode);
                    Flow(target, taken);
                }
                if (pred.Known() && Bits(insn, 0, 5) == kFlowTestTrue) return;
                break;
            }
            case Opcode::BRX: {
                const Value index = state.regs[Bits(insn, 8, 8)];
                if (!index.Known()) throw Unsupported{};
                const u32 target = pc + 8 + static_cast<u32>(Signed(Bits(insn, 20, 24), 24)) + index.bits;
                Decide(pc, index.deps, true, target);
                Flow(Align(target), state);
                if (pred.Known()) return;
                break;
            }
            case Opcode::KIL:
                break;
            case Opcode::CAL:
            case Opcode::JCAL:
            case Opcode::JMP:
            case Opcode::JMX:
            case Opcode::RET:
            case Opcode::PRET:
            case Opcode::PEXIT:
            case Opcode::LONGJMP:
            case Opcode::PLONGJMP:
                throw Unsupported{};
            default:
                if (pred.Known()) {
                    Execute(state, opcode, insn);
                } else {
                    State skipped = state;
                    Execute(state, opcode, insn);
                    JoinInto(state, skipped);
                }
                break;
            }
            pc = Next(pc);
        }
    }

    static u32 Pop(State& state, Opcode opcode) {
        Opcode wanted = Opcode::PCNT;
        if (opcode == Opcode::SYNC) wanted = Opcode::SSY;
        if (opcode == Opcode::BRK) wanted = Opcode::PBK;
        for (size_t i = state.stack.size(); i-- > 0;) {
            if (state.stack[i].kind != wanted) continue;
            const u32 target = state.stack[i].target;
            state.stack.resize(i);
            return target;
        }
        throw Unsupported{};
    }

    Value Uniform(u32 bank, u32 offset) {
        if (offset % 4 != 0 || offset > 0xFFFFu) return {};
        if (bank == 1) {
            if (offset + 4 > cb1_.size()) return {};
            u32 bits;
            std::memcpy(&bits, cb1_.data() + offset, sizeof(bits));
            return {bits, 0};
        }
        const std::optional<u32> bits = read_(bank, offset);
        return bits ? Value{*bits, deps_.Add(bank, offset)} : Value{};
    }

    static Value Reg(const State& state, u32 index) {
        return index == kZeroReg ? Value{0, 0} : state.regs[index];
    }
    static Value Pred(const State& state, u32 index, bool negated) {
        Value value = index == kTruePred ? Value{1, 0} : state.preds[index];
        value.bits ^= negated ? 1u : 0u;
        return value;
    }
    static void SetReg(State& state, u32 index, const Value& value) {
        if (index != kZeroReg) state.regs[index] = value;
    }
    static void SetPred(State& state, u32 index, const Value& value) {
        if (index != kTruePred) state.preds[index] = value;
    }

    Value OperandB(const State& state, u64 insn, Operand kind) {
        switch (kind) {
        case Operand::Reg:
            return Reg(state, Bits(insn, 20, 8));
        case Operand::Cbuf:
            return Uniform(Bits(insn, 34, 5), Bits(insn, 20, 14) * 4);
        case Operand::Imm:
            return {Bits(insn, 20, 19) | (Bit(insn, 56) ? 0xFFF80000u : 0u), 0};
        }
        return {};
    }

    template <typename Func>
    Value Combine(const Value& a, const Value& b, Func&& func) {
        if (!a.Known() || !b.Known()) return {};
        return {static_cast<u32>(func(a.bits, b.bits)), deps_.Union(a.deps, b.deps)};
    }

    static Value Not(Value value) {
        value.bits ^= 1u;
        return value;
    }

    // One known side can settle AND and OR on its own.
    Value Logic(const Value& a, const Value& b, u32 op) {
        if (op > 1) return Combine(a, b, [](u32 x, u32 y) { return x ^ y; });
        const u32 settles = op;  // AND is settled by 0, OR by 1
        if (a.Known() && a.bits == settles) return a;
        if (b.Known() && b.bits == settles) return b;
        return Combine(a, b, [op](u32 x, u32 y) { return op == 0 ? (x & y) : (x | y); });
    }

    static bool Compare(u32 a, u32 b, u32 op, bool is_signed) {
        const bool less = is_signed ? static_cast<s32>(a) < static_cast<s32>(b) : a < b;
        return ((op & 1) != 0 && less) || ((op & 2) != 0 && a == b) || ((op & 4) != 0 && !less && a != b);
    }

    void SetPredPair(State& state, u64 insn, const Value& a, const Value& b) {
        SetPred(state, Bits(insn, 3, 3), a);
        SetPred(state, Bits(insn, 0, 3), b);
    }

    void Isetp(State& state, u64 insn, Operand kind) {
        const u32 op = Bits(insn, 49, 3);
        const bool is_signed = Bit(insn, 48);
        Value result;
        if (!Bit(insn, 43)) {
            result = Combine(Reg(state, Bits(insn, 8, 8)), OperandB(state, insn, kind),
                             [&](u32 a, u32 b) { return Compare(a, b, op, is_signed); });
        }
        const Value other = Pred(state, Bits(insn, 39, 3), Bit(insn, 42));
        const u32 bop = Bits(insn, 45, 2);
        SetPredPair(state, insn, Logic(result, other, bop), Logic(Not(result), other, bop));
    }

    void Psetp(State& state, u64 insn) {
        const Value a = Pred(state, Bits(insn, 12, 3), Bit(insn, 15));
        const Value b = Pred(state, Bits(insn, 29, 3), Bit(insn, 32));
        const Value c = Pred(state, Bits(insn, 39, 3), Bit(insn, 42));
        const u32 bop_1 = Bits(insn, 24, 2), bop_2 = Bits(insn, 45, 2);
        SetPredPair(state, insn, Logic(Logic(a, b, bop_1), c, bop_2), Logic(Logic(Not(a), b, bop_1), c, bop_2));
    }

    Value Iadd(const State& state, u64 insn, Operand kind) {
        if (Bit(insn, 43) || Bit(insn, 50)) return {};
        const bool neg_a = Bit(insn, 49), neg_b = Bit(insn, 48);
        return Combine(Reg(state, Bits(insn, 8, 8)), OperandB(state, insn, kind), [&](u32 a, u32 b) {
            if (neg_a && neg_b) return a + b + 1;
            return (neg_a ? 0u - a : a) + (neg_b ? 0u - b : b);
        });
    }

    Value Iscadd(const State& state, u64 insn, Operand kind) {
        const bool neg_a = Bit(insn, 49), neg_b = Bit(insn, 48);
        if (neg_a && neg_b) return {};
        const u32 scale = Bits(insn, 39, 5);
        return Combine(Reg(state, Bits(insn, 8, 8)), OperandB(state, insn, kind),
                       [&](u32 a, u32 b) { return ((neg_a ? 0u - a : a) << scale) + (neg_b ? 0u - b : b); });
    }

    Value Shift(const State& state, u64 insn, Operand kind, bool left) {
        if (Bit(insn, 43) || (!left && Bit(insn, 40))) return {};
        const bool wrap = Bit(insn, 39), is_signed = !left && Bit(insn, 48);
        return Combine(Reg(state, Bits(insn, 8, 8)), OperandB(state, insn, kind), [&](u32 a, u32 b) -> u32 {
            const u32 shift = wrap ? b & 31 : std::min(b, 32u);
            if (is_signed) return static_cast<u32>(static_cast<s32>(a) >> std::min(shift, 31u));
            if (shift == 32) return 0;
            return left ? a << shift : a >> shift;
        });
    }

    Value BitwiseOp(Value a, Value b, u32 op, bool invert_a, bool invert_b) {
        if (invert_a) a.bits = ~a.bits;
        if (invert_b) b.bits = ~b.bits;
        if (op == 3) return b;
        return Combine(a, b, [op](u32 x, u32 y) {
            if (op == 0) return x & y;
            return op == 1 ? (x | y) : (x ^ y);
        });
    }

    Value Imnmx(const State& state, u64 insn, Operand kind) {
        const Value pick_min = Pred(state, Bits(insn, 39, 3), Bit(insn, 42));
        if (Bits(insn, 43, 2) != 0 || !pick_min.Known()) return {};
        const bool is_signed = Bit(insn, 48);
        Value result = Combine(Reg(state, Bits(insn, 8, 8)), OperandB(state, insn, kind), [&](u32 a, u32 b) {
            const bool less = is_signed ? static_cast<s32>(a) < static_cast<s32>(b) : a < b;
            return less == (pick_min.bits != 0) ? a : b;
        });
        if (result.Known()) result.deps = deps_.Union(result.deps, pick_min.deps);
        return result;
    }

    Value Pick(const Value& condition, Value chosen) {
        if (!condition.Known() || !chosen.Known()) return {};
        chosen.deps = deps_.Union(chosen.deps, condition.deps);
        return chosen;
    }

    Value Icmp(const State& state, u64 insn, const Value& otherwise, const Value& tested) {
        const Value holds = Combine(tested, Value{0, 0}, [&](u32 a, u32 b) {
            return Compare(a, b, Bits(insn, 49, 3), Bit(insn, 48));
        });
        return Pick(holds, holds.bits != 0 ? Reg(state, Bits(insn, 8, 8)) : otherwise);
    }

    Value Sel(const State& state, u64 insn, Operand kind) {
        const Value pred = Pred(state, Bits(insn, 39, 3), Bit(insn, 42));
        return Pick(pred, pred.bits != 0 ? Reg(state, Bits(insn, 8, 8)) : OperandB(state, insn, kind));
    }

    void Ldc(State& state, u64 insn) {
        const u32 dest = Bits(insn, 0, 8), size = Bits(insn, 48, 3);
        const Value base = Reg(state, Bits(insn, 8, 8));
        const u32 words = size == 5 ? 2 : 1;
        for (u32 i = 0; i < words; ++i) {
            Value value;
            if (size >= 4 && Bits(insn, 44, 2) == 0 && base.Known()) {
                const u32 offset = base.bits + static_cast<u32>(Signed(Bits(insn, 20, 16), 16)) + i * 4;
                value = Pick(base, Uniform(Bits(insn, 36, 5), offset));
            }
            SetReg(state, std::min(dest + i, kZeroReg), value);
        }
    }

    static u32 LocalWords(u32 size) {
        if (size == 6) return 4;
        return size == 5 ? 2 : 1;
    }

    void Ldl(State& state, u64 insn) {
        const u32 dest = Bits(insn, 0, 8), size = Bits(insn, 48, 3), offset = Bits(insn, 20, 24);
        const bool direct = Bits(insn, 8, 8) == kZeroReg && size >= 4 && offset % 4 == 0;
        for (u32 i = 0; i < LocalWords(size); ++i) {
            const auto it = direct ? state.local.find(offset / 4 + i) : state.local.end();
            SetReg(state, std::min(dest + i, kZeroReg), it != state.local.end() ? it->second : Value{});
        }
    }

    void Stl(State& state, u64 insn) {
        const u32 src = Bits(insn, 0, 8), size = Bits(insn, 48, 3), offset = Bits(insn, 20, 24);
        if (Bits(insn, 8, 8) != kZeroReg) {
            state.local.clear();
            return;
        }
        for (u32 i = 0; i < LocalWords(size); ++i) {
            const Value value = size >= 4 && offset % 4 == 0 ? Reg(state, std::min(src + i, kZeroReg)) : Value{};
            if (value.Known()) {
                state.local[offset / 4 + i] = value;
            } else {
                state.local.erase(offset / 4 + i);
            }
        }
    }

    // Anything not followed exactly loses what it may write.
    static void Forget(State& state, u64 insn, u32 registers) {
        const u32 dest = Bits(insn, 0, 8);
        for (u32 i = 0; i < registers && dest + i < kZeroReg; ++i) state.regs[dest + i] = {};
    }

    void Execute(State& state, Opcode opcode, u64 insn) {
        const auto set = [&](const Value& value) { SetReg(state, Bits(insn, 0, 8), value); };
        switch (opcode) {
        case Opcode::NOP:
        case Opcode::DEPBAR:
        case Opcode::MEMBAR:
        case Opcode::BAR:
        case Opcode::AST:
        case Opcode::ST:
        case Opcode::STG:
        case Opcode::STS:
        case Opcode::STP:
        case Opcode::SUST:
            return;
        case Opcode::MOV_reg:
            return set(OperandB(state, insn, Operand::Reg));
        case Opcode::MOV_cbuf:
            return set(OperandB(state, insn, Operand::Cbuf));
        case Opcode::MOV_imm:
            return set(OperandB(state, insn, Operand::Imm));
        case Opcode::MOV32I:
            return set({Bits(insn, 20, 32), 0});
        case Opcode::ISETP_reg:
            return Isetp(state, insn, Operand::Reg);
        case Opcode::ISETP_cbuf:
            return Isetp(state, insn, Operand::Cbuf);
        case Opcode::ISETP_imm:
            return Isetp(state, insn, Operand::Imm);
        case Opcode::PSETP:
            return Psetp(state, insn);
        case Opcode::IADD_reg:
            return set(Iadd(state, insn, Operand::Reg));
        case Opcode::IADD_cbuf:
            return set(Iadd(state, insn, Operand::Cbuf));
        case Opcode::IADD_imm:
            return set(Iadd(state, insn, Operand::Imm));
        case Opcode::IADD32I:
            if (Bits(insn, 53, 4) != 0) return set({});
            return set(Combine(Reg(state, Bits(insn, 8, 8)), Value{Bits(insn, 20, 32), 0},
                               [](u32 a, u32 b) { return a + b; }));
        case Opcode::ISCADD_reg:
            return set(Iscadd(state, insn, Operand::Reg));
        case Opcode::ISCADD_cbuf:
            return set(Iscadd(state, insn, Operand::Cbuf));
        case Opcode::ISCADD_imm:
            return set(Iscadd(state, insn, Operand::Imm));
        case Opcode::SHL_reg:
            return set(Shift(state, insn, Operand::Reg, true));
        case Opcode::SHL_cbuf:
            return set(Shift(state, insn, Operand::Cbuf, true));
        case Opcode::SHL_imm:
            return set(Shift(state, insn, Operand::Imm, true));
        case Opcode::SHR_reg:
            return set(Shift(state, insn, Operand::Reg, false));
        case Opcode::SHR_cbuf:
            return set(Shift(state, insn, Operand::Cbuf, false));
        case Opcode::SHR_imm:
            return set(Shift(state, insn, Operand::Imm, false));
        case Opcode::LOP_reg:
        case Opcode::LOP_cbuf:
        case Opcode::LOP_imm: {
            Operand kind = Operand::Imm;
            if (opcode == Opcode::LOP_reg) kind = Operand::Reg;
            if (opcode == Opcode::LOP_cbuf) kind = Operand::Cbuf;
            const Value result = Bit(insn, 43) ? Value{}
                                               : BitwiseOp(Reg(state, Bits(insn, 8, 8)), OperandB(state, insn, kind),
                                                           Bits(insn, 41, 2), Bit(insn, 39), Bit(insn, 40));
            SetPred(state, Bits(insn, 48, 3), {});
            return set(result);
        }
        case Opcode::LOP32I:
            if (Bit(insn, 57)) return set({});
            return set(BitwiseOp(Reg(state, Bits(insn, 8, 8)), Value{Bits(insn, 20, 32), 0}, Bits(insn, 53, 2),
                                 Bit(insn, 55), Bit(insn, 56)));
        case Opcode::IMNMX_reg:
            return set(Imnmx(state, insn, Operand::Reg));
        case Opcode::IMNMX_cbuf:
            return set(Imnmx(state, insn, Operand::Cbuf));
        case Opcode::IMNMX_imm:
            return set(Imnmx(state, insn, Operand::Imm));
        case Opcode::SEL_reg:
            return set(Sel(state, insn, Operand::Reg));
        case Opcode::SEL_cbuf:
            return set(Sel(state, insn, Operand::Cbuf));
        case Opcode::SEL_imm:
            return set(Sel(state, insn, Operand::Imm));
        case Opcode::ICMP_reg:
            return set(Icmp(state, insn, OperandB(state, insn, Operand::Reg), Reg(state, Bits(insn, 39, 8))));
        case Opcode::ICMP_rc:
            return set(Icmp(state, insn, Reg(state, Bits(insn, 39, 8)), OperandB(state, insn, Operand::Cbuf)));
        case Opcode::ICMP_cr:
            return set(Icmp(state, insn, OperandB(state, insn, Operand::Cbuf), Reg(state, Bits(insn, 39, 8))));
        case Opcode::ICMP_imm:
            return set(Icmp(state, insn, OperandB(state, insn, Operand::Imm), Reg(state, Bits(insn, 39, 8))));
        case Opcode::LDC:
            return Ldc(state, insn);
        case Opcode::LDL:
            return Ldl(state, insn);
        case Opcode::STL:
            return Stl(state, insn);
        case Opcode::FSETP_reg:
        case Opcode::FSETP_cbuf:
        case Opcode::FSETP_imm:
        case Opcode::DSETP_reg:
        case Opcode::DSETP_cbuf:
        case Opcode::DSETP_imm:
        case Opcode::HSETP2_reg:
        case Opcode::HSETP2_cbuf:
        case Opcode::HSETP2_imm:
        case Opcode::CSETP: {
            const Value other = Pred(state, Bits(insn, 39, 3), Bit(insn, 42));
            const Value result = opcode == Opcode::CSETP || opcode == Opcode::FSETP_reg ||
                                         opcode == Opcode::FSETP_cbuf || opcode == Opcode::FSETP_imm
                                     ? Logic({}, other, Bits(insn, 45, 2))
                                     : Value{};
            return SetPredPair(state, insn, result, result);
        }
        case Opcode::TEXS:
        case Opcode::TLDS:
        case Opcode::TLD4S: {
            const u32 second = Bits(insn, 28, 8);
            const bool one_channel = opcode != Opcode::TLD4S && second == kZeroReg && Bits(insn, 50, 3) < 4;
            Forget(state, insn, one_channel ? 1 : 2);
            for (u32 i = 0; i < 2 && second + i < kZeroReg; ++i) state.regs[second + i] = {};
            return;
        }
        case Opcode::TEX:
        case Opcode::TEX_b:
        case Opcode::TLD:
        case Opcode::TLD_b:
        case Opcode::TLD4:
        case Opcode::TLD4_b:
        case Opcode::TXD:
        case Opcode::TXD_b:
            SetPred(state, Bits(insn, 51, 3), {});
            return Forget(state, insn, static_cast<u32>(std::popcount(Bits(insn, 31, 4))));
        case Opcode::TXQ:
        case Opcode::TXQ_b:
        case Opcode::TMML:
        case Opcode::TMML_b:
        case Opcode::ALD:
        case Opcode::LDG:
        case Opcode::LDS:
        case Opcode::LD:
            return Forget(state, insn, 4);
        case Opcode::FADD_reg:
        case Opcode::FADD_cbuf:
        case Opcode::FADD_imm:
        case Opcode::FADD32I:
        case Opcode::FMUL_reg:
        case Opcode::FMUL_cbuf:
        case Opcode::FMUL_imm:
        case Opcode::FMUL32I:
        case Opcode::FFMA_reg:
        case Opcode::FFMA_rc:
        case Opcode::FFMA_cr:
        case Opcode::FFMA_imm:
        case Opcode::FFMA32I:
        case Opcode::FMNMX_reg:
        case Opcode::FMNMX_cbuf:
        case Opcode::FMNMX_imm:
        case Opcode::FCMP_reg:
        case Opcode::FCMP_rc:
        case Opcode::FCMP_cr:
        case Opcode::FCMP_imm:
        case Opcode::FSET_reg:
        case Opcode::FSET_cbuf:
        case Opcode::FSET_imm:
        case Opcode::FSWZADD:
        case Opcode::ISET_reg:
        case Opcode::ISET_cbuf:
        case Opcode::ISET_imm:
        case Opcode::PSET:
        case Opcode::MUFU:
        case Opcode::RRO_reg:
        case Opcode::RRO_cbuf:
        case Opcode::RRO_imm:
        case Opcode::IPA:
        case Opcode::S2R:
        case Opcode::XMAD_reg:
        case Opcode::XMAD_rc:
        case Opcode::XMAD_cr:
        case Opcode::XMAD_imm:
        case Opcode::BFE_reg:
        case Opcode::BFE_cbuf:
        case Opcode::BFE_imm:
        case Opcode::BFI_reg:
        case Opcode::BFI_rc:
        case Opcode::BFI_cr:
        case Opcode::BFI_imm:
        case Opcode::IADD3_reg:
        case Opcode::IADD3_cbuf:
        case Opcode::IADD3_imm:
            return Forget(state, insn, 1);
        case Opcode::F2F_reg:
        case Opcode::F2F_cbuf:
        case Opcode::F2F_imm:
        case Opcode::F2I_reg:
        case Opcode::F2I_cbuf:
        case Opcode::F2I_imm:
        case Opcode::I2F_reg:
        case Opcode::I2F_cbuf:
        case Opcode::I2F_imm:
        case Opcode::I2I_reg:
        case Opcode::I2I_cbuf:
        case Opcode::I2I_imm:
            return Forget(state, insn, 2);
        default:
            state.preds.fill({});
            return Forget(state, insn, 4);
        }
    }

    std::span<const u8> code_;
    std::span<const u8> cb1_;
    const UniformReader& read_;
    Dependencies deps_;
    std::set<u32> labels_;
    std::map<u32, State> states_;
    std::set<u32> pending_;
    std::map<u32, Decision> decisions_;
    std::set<u32> predicates_;
    u32 used_ = 0;
    size_t steps_ = 0;
    size_t live_ = 0;
    bool restart_ = false;
    bool recording_ = false;
};

}  // namespace

std::optional<SpecializedShader> SpecializeBranches(std::span<const u8> bytes, u32 stage,
                                                    std::span<const u8> cb1, const UniformReader& read) {
    const size_t header = stage == 2 ? 0 : kProgramHeaderSize;
    if (bytes.size() < header + 16) return std::nullopt;
    try {
        return Analyzer{bytes.subspan(header), cb1, read}.Run(bytes);
    } catch (const Unsupported&) {
        return std::nullopt;
    } catch (const std::exception&) {
        return std::nullopt;  // Bytes that aren't an instruction
    }
}

}  // namespace wasmnx::gpu
