#!/usr/bin/env node
// Differential test of the code generator. Random AArch64 snippets run three ways: recompiled with all
// optimizations, recompiled with --no-opt, and (with QEMU_AARCH64 set to a qemu-aarch64 command) on an
// independent CPU model. Registers, flags, vector registers and memory must agree, and so must the CPU
// context the host sees at every SVC and yield check.
//
// Usage: node differential.mjs [--seed N] [--snippets N] [--large] [--keep DIR]
// --large adds enough functions for page lookups to move out of the code, as in the biggest games.
// CLI_OPT / CLI_REF select other builds of the native recompiler for either side.

import assert from "node:assert/strict";
import { execFileSync, execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(DIR, "../..");
const CLI = path.join(ROOT, "build-native", "wasmnx_recomp");
const LLD = process.env.LLD || (process.env.EMSDK ? process.env.EMSDK + "/upstream/bin/lld" : "lld");
const argOf = (name, fallback) => {
    const i = process.argv.indexOf(name);
    return i < 0 ? fallback : process.argv[i + 1];
};
const SEED = Number(argOf("--seed", 1));
const SNIPPETS = Number(argOf("--snippets", 300));
const KEEP = argOf("--keep", "");
const INPUTS = 6;
const PADDING = process.argv.includes("--large") ? 60000 : 0;

// ---------------------------------------------------------------------------
// Snippet generator
// ---------------------------------------------------------------------------
let rng = (SEED * 0x9E3779B1) >>> 0 || 1;
const rnd = (n) => {
    rng ^= rng << 13; rng >>>= 0;
    rng ^= rng >>> 17;
    rng ^= rng << 5; rng >>>= 0;
    return rng % n;
};
const pick = (list) => list[rnd(list.length)];
const CONDS = ["eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"];
const LEAF_KINDS = ["int", "int", "f32", "f32", "f64", "f64"];
const REGS = Array.from({ length: 24 }, (_, i) => i).filter((r) => r !== 16 && r !== 17);

// x24..x26 count loops, x27 points at the data buffer, x28 holds addresses, x16/x17/x29/x30 are scratch
class Snippet {
    constructor(id, kind) {
        this.id = id;
        this.kind = kind;
        this.out = [];
        this.labels = 0;
        this.loopDepth = 0;
        // A few registers per snippet, so that values really flow from one instruction to the next
        this.regs = Array.from({ length: 4 + rnd(8) }, () => pick(REGS));
        this.vregs = Array.from({ length: 3 + rnd(5) }, () => rnd(32));
    }
    label() { return ".L" + this.id + "_" + this.labels++; }
    emit(...lines) { this.out.push(...lines); }
    reg() { return pick(this.regs); }
    src(w) { return rnd(12) === 0 ? w + "zr" : w + this.reg(); }
    v() { return pick(this.vregs); }

    bitmask(bits) {
        const len = 1 + rnd(bits - 1);
        const rot = BigInt(rnd(bits));
        const all = (1n << BigInt(bits)) - 1n;
        const ones = (1n << BigInt(len)) - 1n;
        return "#0x" + (((ones << rot) | (ones >> (BigInt(bits) - rot))) & all).toString(16);
    }

    alu() {
        const w = pick(["w", "x"]);
        const bits = w === "w" ? 32 : 64;
        const d = w + this.reg(), n = this.src(w), m = this.src(w), a = this.src(w);
        const sh = pick(["lsl", "lsr", "asr"]) + " #" + rnd(bits);
        const imm = pick([0, 1, 2, 7, 255, 4095, rnd(4096)]);
        const reg = () => w + this.reg();
        switch (rnd(24)) {
        case 0: return pick(["add", "sub", "adds", "subs"]) + " " + d + ", " + n + ", " + m;
        case 1: return pick(["add", "sub", "adds", "subs"]) + " " + d + ", " + n + ", " + m + ", " + sh;
        case 2: return pick(["add", "sub", "adds", "subs"]) + " " + d + ", " + reg() + ", #" + imm + pick(["", ", lsl #12"]);
        case 3: return pick(["and", "orr", "eor", "bic", "orn", "eon", "ands", "bics"]) + " " + d + ", " + n + ", " + m + pick(["", ", " + sh, ", ror #" + rnd(bits)]);
        case 4: return pick(["and", "orr", "eor", "ands"]) + " " + pick([d, d]) + ", " + n + ", " + this.bitmask(bits);
        case 5: return pick(["adc", "sbc", "adcs", "sbcs"]) + " " + d + ", " + n + ", " + m;
        case 6: return pick(["csel", "csinc", "csinv", "csneg"]) + " " + d + ", " + n + ", " + m + ", " + pick(CONDS);
        case 7: return pick(["ccmp", "ccmn"]) + " " + n + ", " + pick([m, "#" + rnd(32)]) + ", #" + rnd(16) + ", " + pick(CONDS);
        case 8: return pick(["lsl", "lsr", "asr", "ror"]) + " " + d + ", " + n + ", " + pick([m, "#" + rnd(bits)]);
        case 9: {
            const lsb = rnd(bits), width = 1 + rnd(bits - lsb);
            return pick(["ubfx", "sbfx", "ubfiz", "sbfiz", "bfi", "bfxil"]) + " " + d + ", " + n + ", #" + lsb + ", #" + width;
        }
        case 10: return pick(["madd", "msub"]) + " " + d + ", " + n + ", " + m + ", " + a;
        case 11: return pick(["udiv", "sdiv"]) + " " + d + ", " + n + ", " + m;
        case 12: return pick(["clz", "rbit", "rev", "rev16", "cls"]) + " " + d + ", " + n;
        case 13: return pick(["smull", "umull", "smnegl", "umnegl"]) + " x" + this.reg() + ", " + this.src("w") + ", " + this.src("w");
        case 14: return pick(["umulh", "smulh"]) + " x" + this.reg() + ", " + this.src("x") + ", " + this.src("x");
        case 15: return "extr " + d + ", " + n + ", " + m + ", #" + rnd(bits);
        case 16: return pick(["add", "sub", "adds", "subs"]) + " x" + this.reg() + ", x" + this.reg() + ", w" + this.reg() + ", " + pick(["uxtb", "uxth", "uxtw", "sxtb", "sxth", "sxtw"]) + " #" + rnd(5);
        case 17: return pick(["cmp", "cmn"]) + " " + n + ", " + m;
        case 18: return pick(["cmp", "cmn"]) + " " + reg() + ", #" + imm;
        case 19: return "tst " + n + ", " + pick([m, this.bitmask(bits)]);
        case 20: return pick(["cset", "csetm"]) + " " + d + ", " + pick(CONDS);
        case 21: return pick(["movz", "movn", "movk"]) + " " + d + ", #" + rnd(65536) + ", lsl #" + pick(w === "w" ? [0, 16] : [0, 16, 32, 48]);
        case 22: return pick(["sxtb", "sxth"]) + " " + d + ", w" + this.reg();
        default: return pick(["sxtw x" + this.reg() + ", w" + this.reg(), "mov " + d + ", " + n]);
        }
    }

    vecInt() {
        const d = this.v(), n = this.v(), m = this.v();
        const t = pick(["8b", "16b", "4h", "8h", "2s", "4s", "2d"]);
        const small = pick(["8b", "16b", "4h", "8h", "2s", "4s"]);
        const three = (op, ty) => op + " v" + d + "." + ty + ", v" + n + "." + ty + ", v" + m + "." + ty;
        switch (rnd(16)) {
        case 0: return three(pick(["add", "sub", "cmeq", "cmgt", "cmge", "cmhi", "cmhs", "cmtst"]), t);
        case 1: return three(pick(["and", "orr", "eor", "bic", "orn", "bsl", "bit", "bif"]), pick(["8b", "16b"]));
        case 2: return three(pick(["mul", "smax", "smin", "umax", "umin", "addp"]), small);
        case 3: return three(pick(["zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2"]), t);
        case 4: return "ext v" + d + ".16b, v" + n + ".16b, v" + m + ".16b, #" + rnd(16);
        case 5: return pick(["shl", "sshr", "ushr"]) + " v" + d + ".4s, v" + n + ".4s, #" + (1 + rnd(31));
        case 6: return "fmov " + pick(["d" + d + ", x" + this.reg(), "s" + d + ", w" + this.reg()]);
        case 7: return "fmov " + pick(["x" + this.reg() + ", d" + n, "w" + this.reg() + ", s" + n]);
        case 8: return "mov v" + d + ".s[" + rnd(4) + "], " + pick(["w" + this.reg(), "v" + n + ".s[" + rnd(4) + "]"]);
        case 9: return "umov w" + this.reg() + ", v" + n + pick([".b[" + rnd(16) + "]", ".h[" + rnd(8) + "]", ".s[" + rnd(4) + "]"]);
        case 10: return "dup v" + d + pick([".4s, w" + this.reg(), ".16b, w" + this.reg(), ".2d, x" + this.reg(), ".4s, v" + n + ".s[" + rnd(4) + "]", ".2s, v" + n + ".s[" + rnd(4) + "]"]);
        case 11: return "movi v" + d + pick([".4s, #" + rnd(256), ".2d, #0", ".16b, #" + rnd(256)]);
        case 12: return pick(["xtn v" + d + ".2s, v" + n + ".2d", "uxtl v" + d + ".4s, v" + n + ".4h", "sxtl v" + d + ".2d, v" + n + ".2s"]);
        case 13: return pick(["addv s" + d + ", v" + n + ".4s", "umaxv b" + d + ", v" + n + ".16b", "rev64 v" + d + ".4s, v" + n + ".4s"]);
        case 14: return "mov v" + d + ".16b, v" + n + ".16b";
        default: return pick(["neg", "abs"]) + " v" + d + "." + t + ", v" + n + "." + t;
        }
    }

    fp() {
        const f = this.kind === "f32" ? "s" : "d";
        const t = this.kind === "f32" ? pick(["2s", "4s"]) : "2d";
        const d = this.v(), n = this.v(), m = this.v(), a = this.v();
        const w = pick(["w", "x"]);
        switch (rnd(13)) {
        case 0: case 1: return pick(["fadd", "fsub", "fmul", "fdiv", "fnmul", "frecps"]) + " " + f + d + ", " + f + n + ", " + f + m;
        case 2: return pick(["fmadd", "fmsub", "fnmadd", "fnmsub"]) + " " + f + d + ", " + f + n + ", " + f + m + ", " + f + a;
        case 3: return pick(["fmax", "fmin", "fmaxnm", "fminnm"]) + " " + f + d + ", " + f + n + ", " + f + m;
        case 4: return pick(["fabs", "fneg", "fsqrt", "fmov", "frintn", "frintp", "frintm", "frintz", "frinta"]) + " " + f + d + ", " + f + n;
        case 5: return pick(["fcmp", "fcmpe"]) + " " + f + n + ", " + pick([f + m, "#0.0"]);
        case 6: return "fccmp " + f + n + ", " + f + m + ", #" + rnd(16) + ", " + pick(CONDS);
        case 7: return "fcsel " + f + d + ", " + f + n + ", " + f + m + ", " + pick(CONDS);
        case 8: return pick(["scvtf", "ucvtf"]) + " " + f + d + ", " + w + this.reg();
        case 9: return pick(["fcvtzs", "fcvtzu", "fcvtns", "fcvtps", "fcvtms", "fcvtas"]) + " " + w + this.reg() + ", " + f + n;
        case 10: return pick(["fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fcmeq", "fcmgt", "fcmge", "fmla", "fmls", "faddp", "frecps"]) + " v" + d + "." + t + ", v" + n + "." + t + ", v" + m + "." + t;
        case 11: return pick(["fabs", "fneg", "fsqrt", "frintn", "frintz"]) + " v" + d + "." + t + ", v" + n + "." + t;
        default: return "cset " + w + this.reg() + ", " + pick(CONDS);
        }
    }

    memory() {
        let base = "x27";
        const integer = this.kind === "int";
        if (integer && rnd(3) === 0) {
            this.emit("and x28, x" + this.reg() + ", #0x" + pick(["78", "7c", "7f"]), "add x28, x27, x28");
            base = "x28";
        }
        const at = (size) => {
            const off = rnd(6) === 0 ? rnd(100) : rnd(96 / size | 0) * size;
            return "[" + base + ", #" + off + "]";
        };
        const r = this.reg(), r2 = pick(REGS.filter((other) => other !== r));
        const v = this.v(), v2 = (v + 1 + rnd(30)) % 32;
        // FP snippets keep vector data in its own area with whole elements, so that the sign and payload
        // of a NaN, which Wasm leaves open, never turn into an integer
        const area = integer ? 0 : 128;
        const vtype = pick(this.kind === "f64" ? ["q", "d"] : ["q", "d", "s"]);
        switch (rnd(12)) {
        case 0: this.emit(pick(["ldr", "str"]) + " x" + r + ", " + at(8)); break;
        case 1: this.emit(pick(["ldr", "str"]) + " w" + r + ", " + at(4)); break;
        case 2: this.emit(pick(["ldrb", "strb", "ldrsb", "ldrh", "strh", "ldrsh"]) + " w" + r + ", " + at(2)); break;
        case 3: this.emit(pick(["ldrsb", "ldrsh", "ldrsw"]) + " x" + r + ", " + at(4)); break;
        case 4: this.emit(pick(["ldp", "stp"]) + " x" + r + ", x" + r2 + ", [" + base + ", #" + rnd(12) * 8 + "]"); break;
        case 5: this.emit(pick(["ldp", "stp"]) + " w" + r + ", w" + r2 + ", [" + base + ", #" + rnd(24) * 4 + "]"); break;
        case 6: this.emit(pick(["ldr", "str"]) + " " + vtype + v + ", " + (integer ? at(16) : "[x27, #" + (area + rnd(6) * 16) + "]")); break;
        case 7: this.emit(pick(["ldp", "stp"]) + " " + vtype + v + ", " + vtype + v2 + ", [" + base + ", #" + (area + rnd(5) * 16) + "]"); break;
        case 8:
            // A run of accesses off one base, as in structure copies
            for (let i = 0, off = rnd(8) * 8; i < 2 + rnd(5); i++) {
                const step = pick([4, 8, 8]);
                const op = pick(["ldr", "str", "str"]);
                if (step === 4) off = Math.ceil(off / 4) * 4; else off = Math.ceil(off / 8) * 8;
                this.emit(op + (step === 4 ? " w" : " x") + this.reg() + ", [" + base + ", #" + off + "]");
                off += step;
            }
            break;
        case 9:
            this.emit("stp x" + r + ", x" + r2 + ", [sp, #-32]!", "str q" + v + ", [sp, #16]");
            for (let i = rnd(4); i > 0; i--) this.emit(this.alu());
            this.emit("ldr q" + v2 + ", [sp, #16]", "ldp x" + r2 + ", x" + r + ", [sp], #32");
            break;
        case 10: {
            const [ld, st] = pick([["ldxr", "stxr"], ["ldaxr", "stlxr"]]);
            this.emit("add x28, x27, #" + rnd(12) * 8, ld + " x" + r + ", [x28]", "add x" + r + ", x" + r + ", #1", st + " w16, x" + r + ", [x28]");
            break;
        }
        default:
            this.emit("add x28, x27, #" + rnd(12) * 8, pick(["ldar", "stlr"]) + " " + pick(["x", "w"]) + r + ", [x28]");
            break;
        }
    }

    branch(label) {
        const w = pick(["w", "x"]), bits = w === "w" ? 32 : 64;
        switch (rnd(4)) {
        case 0: this.emit(pick(["cbz", "cbnz"]) + " " + w + this.reg() + ", " + label); break;
        case 1: this.emit(pick(["tbz", "tbnz"]) + " " + w + this.reg() + ", #" + rnd(bits) + ", " + label); break;
        default:
            if (this.kind !== "int" && rnd(2)) this.emit("fcmp " + (this.kind === "f32" ? "s" : "d") + this.v() + ", " + (this.kind === "f32" ? "s" : "d") + this.v());
            else if (rnd(4)) this.emit(pick(["cmp", "cmn", "tst"]) + " " + w + this.reg() + ", " + w + this.reg());
            this.emit("b." + pick(CONDS) + " " + label);
        }
    }

    call(name) {
        if (rnd(2)) this.emit("bl " + name);
        else this.emit("adr x17, " + name, "blr x17");
    }

    straight(count) {
        for (let i = 0; i < count; i++) {
            const k = rnd(10);
            if (k < 2) this.memory();
            else if (this.kind !== "int" && k < 7) this.emit(this.fp());
            else if (this.kind === "int" && k < 4) this.emit(this.vecInt());
            else this.emit(this.alu());
        }
    }

    body(budget) {
        this.straight(1 + rnd(5));
        while (budget > 0) {
            budget--;
            switch (rnd(9)) {
            case 0: case 1: { // if / else
                const other = this.label(), end = this.label();
                this.branch(other);
                this.body(budget >> 1);
                if (rnd(2)) {
                    this.emit("b " + end, other + ":");
                    this.body(budget >> 1);
                    this.emit(end + ":");
                } else {
                    this.emit(other + ":");
                }
                budget >>= 1;
                break;
            }
            case 2: case 3: { // counted loop, sometimes with an early exit or a second entry
                if (this.loopDepth >= 3) break;
                const counter = "x" + (24 + this.loopDepth);
                const top = this.label(), mid = this.label(), end = this.label();
                this.loopDepth++;
                this.emit("mov " + counter + ", #" + (1 + rnd(4)));
                if (rnd(4) === 0) this.branch(mid);
                this.emit(top + ":");
                this.body(budget >> 1);
                if (rnd(3) === 0) this.branch(end);
                this.emit(mid + ":");
                this.straight(1 + rnd(3));
                if (rnd(2)) this.emit("subs " + counter + ", " + counter + ", #1", "b.ne " + top);
                else this.emit("sub " + counter + ", " + counter + ", #1", "cbnz " + counter + ", " + top);
                this.emit(end + ":");
                this.loopDepth--;
                budget >>= 1;
                break;
            }
            case 4: { // switch
                const table = this.label(), end = this.label();
                const cases = Array.from({ length: 4 }, () => this.label());
                this.emit("and w16, w" + this.reg() + ", #7", "cmp w16, #3", "b.hi " + end, "adr x17, " + table,
                    "ldrsw x16, [x17, x16, lsl #2]", "add x17, x17, x16", "br x17",
                    table + ":", ...cases.map((c) => ".word " + c + " - " + table));
                for (const c of cases) {
                    this.emit(c + ":");
                    this.straight(1 + rnd(3));
                    if (rnd(3)) this.emit("b " + end);
                }
                this.emit(end + ":");
                break;
            }
            case 5:
                this.call("leaf_" + (LEAF_KINDS.indexOf(this.kind) + rnd(2)));
                break;
            case 6: this.emit("HOOK " + rnd(100)); break;
            default: this.straight(1 + rnd(6));
            }
        }
    }

    source() {
        const lines = [".globl snip_" + this.id, ".type snip_" + this.id + ", %function", "snip_" + this.id + ":",
            "stp x0, x1, [sp, #-32]!", "str x30, [sp, #16]", "mov x29, x0"];
        for (let r = 0; r < 32; r += 2) lines.push("ldp q" + r + ", q" + (r + 1) + ", [x29, #" + (256 + r * 16) + "]");
        lines.push("ldr x2, [x29, #232]", "msr nzcv, x2");
        for (let r = 0; r < 28; r += 2) lines.push("ldp x" + r + ", x" + (r + 1) + ", [x29, #" + r * 8 + "]");
        lines.push("ldr x27, [sp, #8]");
        lines.push(...this.out);
        lines.push("mov x27, #0", "mov x28, #0", "ldr x29, [sp]", "mov x16, #0", "mov x17, #0");
        for (let r = 0; r < 28; r += 2) lines.push("stp x" + r + ", x" + (r + 1) + ", [x29, #" + r * 8 + "]");
        lines.push("mrs x2, nzcv", "str x2, [x29, #232]");
        for (let r = 0; r < 32; r += 2) lines.push("stp q" + r + ", q" + (r + 1) + ", [x29, #" + (256 + r * 16) + "]");
        lines.push("ldr x30, [sp, #16]", "add sp, sp, #32", "ret", ".size snip_" + this.id + ", . - snip_" + this.id);
        return lines.join("\n");
    }
}

const CASE_SIZE = 1040; // not a divisor of the page size, so some data buffers span two pages
const EDGE64 = [0n, 1n, 2n, 0x7FFFFFFFn, 0x80000000n, 0xFFFFFFFFn, 0x100000000n, 0x7FFFFFFFFFFFFFFFn,
    0x8000000000000000n, 0xFFFFFFFFFFFFFFFFn, 0xFFFFFFFF80000000n, 63n, 32n, 31n];
const EDGE_F32 = [0, -0, 1, -1, 0.5, 1.5, 2.5, -2.5, 1e-45, 3.4e38, Infinity, -Infinity, NaN, 2147483648, 4294967296, 1e19];
const EDGE_F64 = [...EDGE_F32.slice(0, 8), 5e-324, 1.7e308, Infinity, -Infinity, NaN, 2147483647.5, 9223372036854775808, 1e19];

function makeInput(kind) {
    const buf = Buffer.alloc(CASE_SIZE);
    const random64 = () => (BigInt(rnd(0xFFFFFFFF)) << 32n) | BigInt(rnd(0xFFFFFFFF));
    for (let r = 0; r < 29; r++) buf.writeBigUInt64LE(rnd(2) ? pick(EDGE64) : random64(), r * 8);
    buf.writeBigUInt64LE(BigInt(rnd(16)) << 28n, 232);
    for (let i = 256; i < CASE_SIZE; i += 8) {
        if (kind === "f32") {
            for (const o of [0, 4]) buf.writeFloatLE(rnd(2) ? pick(EDGE_F32) : (rnd(2000001) - 1000000) / 64, i + o);
        } else if (kind === "f64") {
            buf.writeDoubleLE(rnd(2) ? pick(EDGE_F64) : (rnd(2000001) - 1000000) / 64, i);
        } else {
            buf.writeBigUInt64LE(rnd(3) ? random64() : pick(EDGE64), i);
        }
    }
    return buf;
}

// ---------------------------------------------------------------------------
// Running the recompiled code
// ---------------------------------------------------------------------------
const BASE = 0x8000000n;
const CTX = 0x10000;
const IMAGE_PA = 0x100000;
const STACK_VA = 0x600000000n;
const RETURN_PC = 0xDEAD0000n;
const OFF = { sp: 0xF8, pc: 0x100, fuel: 0x380, v: 0x150 };

class Vm {
    constructor(wasm, image, meta) {
        const pages = BigInt(Math.ceil(image.length / 65536) + 64);
        this.ram = new WebAssembly.Memory({ initial: pages, maximum: 262144n, shared: true, address: "i64" });
        this.pt = new WebAssembly.Memory({ initial: 1024n, maximum: 1024n, shared: true, address: "i64" });
        this.table = new WebAssembly.Table({ initial: meta.functions.length + 1, element: "anyfunc" });
        this.u8 = Buffer.from(this.ram.buffer);
        this.pte = new BigUint64Array(this.pt.buffer);
        this.map(BASE, IMAGE_PA, image.length + 0x2000);
        for (let o = 0; o < image.length; o += 4096) this.u8.set(image.subarray(o, o + 4096), this.pa(BASE + BigInt(o)));
        this.map(STACK_VA, 0x40000, 0x10000);
        this.seen = [];
        this.slots = new Map(meta.functions.map((f, i) => [BigInt(f.vaddr), i + 1]));
        const unexpected = (name) => (...a) => { throw new Error("unexpected " + name + " " + a.join(" ")); };
        const read = (_ctx, va, size) => {
            let v = 0n;
            for (let i = 0; i < size; i++) v |= BigInt(this.u8[this.pa(va + BigInt(i))]) << BigInt(8 * i);
            return v;
        };
        const store = (_ctx, va, v, size) => {
            for (let i = 0; i < size; i++) this.u8[this.pa(va + BigInt(i))] = Number((v >> BigInt(8 * i)) & 0xFFn);
        };
        const env = {
            ram: this.ram, pt: this.pt, dispatch: this.table,
            svc: (_ctx, imm) => this.snapshot("svc" + imm),
            resolve_pc: (pc) => this.slots.get(pc) ?? unexpected("pc")(pc.toString(16)),
            interpose: (_ctx, id) => {
                assert.equal(id, 0xFFFF);
                this.snapshot("yield");
                this.u8.writeInt32LE(1, CTX + OFF.fuel);
            },
            mem_read_slow: read, mem_write_slow: store,
            excl_read: read,
            excl_write: (ctx, va, v, size) => { store(ctx, va, v, size); return 0; },
            excl_clear() {}, data_cache_op() {},
        };
        for (const name of ["excl_read_128", "excl_write_128", "get_cntpct", "exception", "fallback_block", "fp_helper", "vec_helper"]) {
            env[name] = unexpected(name);
        }
        const module = new WebAssembly.Module(wasm);
        // JavaScript cannot pass v128, so the 128-bit slow path is a small module of its own
        const wide = new WebAssembly.Instance(new WebAssembly.Module(WIDE_MODULE), { env: { r: read, w: store } });
        env.mem_read_128 = wide.exports.r128;
        env.mem_write_128 = wide.exports.w128;
        this.exports = new WebAssembly.Instance(module, { env }).exports;
        meta.functions.forEach((f, i) => this.table.set(i + 1, this.exports[f.dispatch_export]));
    }
    // Swaps every two pages, so that an access across a page boundary needs both translations
    map(va, pa, size) {
        for (let o = 0; o < size; o += 4096) this.pte[Number((va + BigInt(o)) >> 12n)] = BigInt(pa + (o ^ 4096)) | 0xFn;
    }
    pa(va) {
        const pte = this.pte[Number(va >> 12n)];
        assert.ok(pte & 8n, "unmapped " + va.toString(16));
        return Number((pte & ~0xFFFn) | (va & 0xFFFn));
    }
    // What svcGetThreadContext3 and the crash report would see: x0..x30, sp and the vector registers
    snapshot(what) {
        const sp = this.u8.readBigUInt64LE(CTX + OFF.sp);
        assert.ok(sp > STACK_VA && sp <= STACK_VA + 0xFF00n, "SP is " + sp.toString(16) + " at a " + what);
        this.seen.push(what + ":" + this.u8.toString("hex", CTX, CTX + OFF.pc) + ":" + this.u8.toString("hex", CTX + OFF.v, CTX + OFF.v + 512));
    }
    call(name, x0, x1) {
        this.seen = [];
        this.u8.fill(0, CTX, CTX + 0x400);
        this.u8.writeBigUInt64LE(x0, CTX);
        this.u8.writeBigUInt64LE(x1, CTX + 8);
        this.u8.writeBigUInt64LE(RETURN_PC, CTX + 30 * 8);
        this.u8.writeBigUInt64LE(STACK_VA + 0xFF00n, CTX + OFF.sp);
        this.exports[name](BigInt(CTX));
        assert.equal(this.u8.readBigUInt64LE(CTX + OFF.pc), RETURN_PC, name + " did not return");
        assert.equal(this.u8.readBigUInt64LE(CTX + OFF.sp), STACK_VA + 0xFF00n, name + " moved SP");
    }
    read(va, size) {
        const out = Buffer.alloc(size);
        for (let i = 0; i < size; i += 8) this.u8.copy(out, i, this.pa(va + BigInt(i)), this.pa(va + BigInt(i)) + 8);
        return out;
    }
}

// (module (import "env" "r" (func (param i64 i64 i32) (result i64))) (import "env" "w" (func (param i64 i64 i64 i32)))
//   r128(ctx, va) -> v128 and w128(ctx, va, v128) as two 64-bit accesses)
const WIDE_MODULE = new Uint8Array([
    0, 0x61, 0x73, 0x6D, 1, 0, 0, 0,
    1, 27, 4, 0x60, 3, 0x7E, 0x7E, 0x7F, 1, 0x7E, 0x60, 4, 0x7E, 0x7E, 0x7E, 0x7F, 0, 0x60, 2, 0x7E, 0x7E, 1, 0x7B, 0x60, 3, 0x7E, 0x7E, 0x7B, 0,
    2, 17, 2, 3, 0x65, 0x6E, 0x76, 1, 0x72, 0, 0, 3, 0x65, 0x6E, 0x76, 1, 0x77, 0, 1,
    3, 3, 2, 2, 3,
    7, 15, 2, 4, 0x72, 0x31, 0x32, 0x38, 0, 2, 4, 0x77, 0x31, 0x32, 0x38, 0, 3,
    10, 60, 2,
    26, 0, 0x20, 0, 0x20, 1, 0x41, 8, 0x10, 0, 0xFD, 18, 0x20, 0, 0x20, 1, 0x42, 8, 0x7C, 0x41, 8, 0x10, 0, 0xFD, 30, 1, 0x0B,
    31, 0, 0x20, 0, 0x20, 1, 0x20, 2, 0xFD, 29, 0, 0x41, 8, 0x10, 1, 0x20, 0, 0x20, 1, 0x42, 8, 0x7C, 0x20, 2, 0xFD, 29, 1, 0x41, 8, 0x10, 1, 0x0B,
]);

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------
const isNan32 = (u) => (u & 0x7FFFFFFF) > 0x7F800000;
const isNan64 = (u) => (u & 0x7FFFFFFFFFFFFFFFn) > 0x7FF0000000000000n;

// Wasm leaves the payload and sign of a computed NaN open, so two NaNs count as equal in FP snippets
function firstDifference(a, b, kind) {
    if (a.equals(b)) return -1;
    for (let i = 0; i < a.length; i += 8) {
        const x = a.readBigUInt64LE(i), y = b.readBigUInt64LE(i);
        if (x === y) continue;
        if (i >= 256 && kind === "f64" && isNan64(x) && isNan64(y)) continue;
        if (i >= 256 && kind === "f32" && [0, 4].every((o) => {
            const p = a.readUInt32LE(i + o), q = b.readUInt32LE(i + o);
            return p === q || (isNan32(p) && isNan32(q));
        })) continue;
        return i;
    }
    return -1;
}

function describe(offset) {
    if (offset < 232) return "x" + offset / 8;
    if (offset < 256) return "nzcv";
    if (offset < 768) return "v" + ((offset - 256) >> 4) + ".d[" + ((offset >> 3) & 1) + "]";
    return "memory+" + (offset - 768);
}

function main() {
    const dir = KEEP || fs.mkdtempSync(path.join(os.tmpdir(), "wasmnx-diff-"));
    fs.mkdirSync(dir, { recursive: true });
    const file = (name) => path.join(dir, name);

    const snippets = Array.from({ length: SNIPPETS }, (_, i) => {
        const s = new Snippet(i, pick(["int", "int", "int", "f32", "f64"]));
        s.body(2 + rnd(7));
        return s;
    });
    const leaves = LEAF_KINDS.map((kind, i) => {
        const s = new Snippet("leaf" + i, kind);
        s.straight(3 + rnd(6));
        return [".globl leaf_" + i, ".type leaf_" + i + ", %function", "leaf_" + i + ":", ...s.out, "ret"].join("\n");
    });
    const cases = snippets.flatMap((s) => Array.from({ length: INPUTS }, () => ({ s, input: makeInput(s.kind) })));
    fs.writeFileSync(file("cases.bin"), Buffer.concat(cases.map((c) => c.input)));

    const start = [".globl _start", "_start:", "adrp x19, cases", "add x19, x19, :lo12:cases"];
    for (const c of cases) start.push("mov x0, x19", "add x1, x19, #768", "str x19, [sp, #-16]!", "bl snip_" + c.s.id, "ldr x19, [sp], #16", "add x19, x19, #" + (CASE_SIZE & 4095));
    start.push("adrp x20, cases", "add x20, x20, :lo12:cases", "1: sub x2, x19, x20", "cbz x2, 2f", "mov x0, #1", "mov x1, x20", "mov x8, #64", "svc #0", "add x20, x20, x0", "b 1b", "2: mov x0, #0", "mov x8, #93", "svc #0");
    fs.writeFileSync(file("code.S"), [
        "#ifdef ON_QEMU", ".macro HOOK imm", "nop", ".endm", "#else", ".macro HOOK imm", "svc #\\imm", ".endm", "#endif",
        ".text", ".balign 16", ...leaves, ...snippets.map((s) => s.source()),
        ...Array.from({ length: PADDING }, (_, i) => ".globl pad_" + i + "\n.type pad_" + i + ", %function\npad_" + i + ": ret"),
        "#ifdef ON_QEMU", ...start, "#endif",
        ".data", ".balign 4096", ".globl cases", "cases:", '.incbin "' + file("cases.bin") + '"',
    ].join("\n") + "\n");

    const cc = (extra, out) => execFileSync("clang", ["--target=aarch64-none-elf", "-march=armv8-a", "-c", ...extra, file("code.S"), "-o", file(out)], { stdio: "inherit" });
    cc([], "code.o");
    execFileSync(LLD, ["-flavor", "gnu", "-T", path.join(DIR, "guest.ld"), file("code.o"), "-o", file("code.elf")], { stdio: "inherit" });

    const build = (name, cli, flags) => {
        execFileSync(cli, ["--elf", file("code.elf"), "-o", file(name + ".wasm"), "--meta-out", file(name + ".json"), "--image-out", file("code.img"), "--base", "0x" + BASE.toString(16), ...flags], { stdio: "ignore" });
        return new Vm(fs.readFileSync(file(name + ".wasm")), fs.readFileSync(file("code.img")), JSON.parse(fs.readFileSync(file(name + ".json"), "utf8")));
    };
    const opt = build("opt", process.env.CLI_OPT || CLI, []);
    const ref = build("ref", process.env.CLI_REF || CLI, process.env.CLI_REF ? [] : ["--no-opt"]);

    const casesVa = BASE + BigInt(fs.readFileSync(file("code.img")).indexOf(cases[0].input));

    let real = null;
    if (process.env.QEMU_AARCH64) {
        cc(["-DON_QEMU"], "qemu.o");
        execFileSync(LLD, ["-flavor", "gnu", "-static", "--image-base=0x400000", "-e", "_start", file("qemu.o"), "-o", file("qemu.elf")], { stdio: "inherit" });
        real = execSync(process.env.QEMU_AARCH64 + " " + file("qemu.elf"), { maxBuffer: 1 << 30 });
        assert.equal(real.length, cases.length * CASE_SIZE, "qemu run is incomplete");
    }

    let failures = 0, snapshots = 0;
    const failed = new Set();
    const fail = (i, text) => {
        failures++;
        const id = cases[i].s.id;
        if (failed.has(id) || failed.size >= 5) return;
        failed.add(id);
        console.log("MISMATCH snip_" + id + " (" + cases[i].s.kind + ") input " + (i % INPUTS) + ": " + text);
        if (KEEP) fs.writeFileSync(file("fail_" + id + ".s"), cases[i].s.source());
    };
    cases.forEach((c, i) => {
        const va = casesVa + BigInt(i * CASE_SIZE);
        const result = (vm) => {
            vm.call("snip_" + c.s.id, va, va + 768n);
            return vm.read(va, CASE_SIZE);
        };
        const a = result(opt), b = result(ref);
        const report = (name, other) => {
            const at = firstDifference(a, other, c.s.kind);
            if (at >= 0) fail(i, describe(at) + " is " + a.readBigUInt64LE(at).toString(16) + ", " + name + " has " + other.readBigUInt64LE(at).toString(16));
        };
        report("reference", b);
        if (real) report("qemu", real.subarray(i * CASE_SIZE, (i + 1) * CASE_SIZE));
        snapshots += opt.seen.length;
        if (opt.seen.length !== ref.seen.length) fail(i, "host calls " + opt.seen.length + " vs " + ref.seen.length);
        else if (c.s.kind === "int") {
            const k = opt.seen.findIndex((s, j) => s !== ref.seen[j]);
            if (k >= 0) fail(i, "context differs at host call " + k + " (" + opt.seen[k].split(":")[0] + ")");
        }
    });
    if (!KEEP) fs.rmSync(dir, { recursive: true, force: true });
    if (failures) {
        console.log(failures + " of " + cases.length + " cases failed (seed " + SEED + ")");
        process.exit(1);
    }
    console.log("PASS seed " + SEED + ": " + cases.length + " cases, " + snapshots + " context snapshots" + (real ? ", checked against qemu" : ""));
}

main();
