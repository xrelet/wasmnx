#!/usr/bin/env node
// End-to-end AArch64 -> WASM64 recompiler verification suite for Node 24 V8.
// Compiles real AArch64 C code with clang, packs to LZ4-compressed NSO0,
// recompiles with BOTH native wasmnx_recomp AND Emscripten WASM64 wasmnx_recomp_wasm.mjs,
// and executes & verifies bit-exact results in V8 with shared memory64 (ram + pt).

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");
const NATIVE_CLI = path.join(REPO_ROOT, "build-native", "wasmnx_recomp");
const WASM_RECOMP_MJS = path.join(REPO_ROOT, "build-wasm", "wasmnx_recomp_wasm.mjs");
const LLD = process.env.LLD || (process.env.EMSDK ? `${process.env.EMSDK}/upstream/bin/lld` : "lld");

// CpuContext offsets from src/common/abi.hpp
const OFF_X           = 0x000;
const OFF_SP          = 0x0F8;
const OFF_PC          = 0x100;
const OFF_NZCV        = 0x108;
const OFF_FPCR        = 0x10C;
const OFF_FPSR        = 0x110;
const OFF_HALT_REASON = 0x114;
const OFF_TPIDR       = 0x118;
const OFF_TPIDRRO     = 0x120;
const OFF_DCZID       = 0x148;
const OFF_V           = 0x150;
const OFF_YIELD_FUEL  = 0x380;

const PTE_READ  = 1n << 0n;
const PTE_WRITE = 1n << 1n;
const PTE_EXEC  = 1n << 2n;
const PTE_VALID = 1n << 3n;
const PTE_DEMAND_ZERO = 1n << 4n;
const PTE_RW    = PTE_VALID | PTE_READ | PTE_WRITE;
const PTE_RX    = PTE_VALID | PTE_READ | PTE_EXEC;
const PTE_R     = PTE_VALID | PTE_READ;

const MASK64 = 0xFFFFFFFFFFFFFFFFn;
const MASK32 = 0xFFFFFFFFn;

function u64(v) { return BigInt.asUintN(64, BigInt(v)); }
function s64(v) { return BigInt.asIntN(64, BigInt(v)); }
function u32(v) { return Number(BigInt.asUintN(32, BigInt(v))); }
function s32(v) { return (v | 0); }

function ctz64(x) {
    if (x === 0n) return 64n;
    let n = 0n;
    while ((x & 1n) === 0n) { x >>= 1n; n++; }
    return n;
}
function clz64(x) {
    if (x === 0n) return 64n;
    let n = 0n;
    for (let bit = 63n; bit >= 0n; bit--) {
        if ((x >> bit) & 1n) break;
        n++;
    }
    return n;
}
function bswap64(x) {
    let r = 0n;
    for (let i = 0n; i < 8n; i++) {
        r = (r << 8n) | ((x >> (i * 8n)) & 0xFFn);
    }
    return r;
}
function bswap32(x) {
    return (((x & 0xFF) << 24) | ((x & 0xFF00) << 8) | ((x >>> 8) & 0xFF00) | ((x >>> 24) & 0xFF)) >>> 0;
}

// Harness hosting shared memory64 ("ram" + "pt"), dispatch table, and HostImports
class WasmNxTestVM {
    constructor(wasmBytes, flatImage, { baseVaddr = 0x8000000n, memoryMode = "pagetable" } = {}) {
        this.baseVaddr = BigInt(baseVaddr);
        this.memoryMode = memoryMode;

        // Memory 0: 8 MiB shared memory64 ("ram")
        this.ram = new WebAssembly.Memory({ initial: 128n, maximum: 1024n, shared: true, address: "i64" });
        // Memory 1: 64 MiB shared memory64 ("pt") covering 32 GiB VA / 4 KiB pages
        this.pt  = new WebAssembly.Memory({ initial: 1024n, maximum: 1024n, shared: true, address: "i64" });
        this.dispatch = new WebAssembly.Table({ initial: 512, element: "anyfunc" });

        this.ramU8 = new Uint8Array(this.ram.buffer);
        this.ramDV = new DataView(this.ram.buffer);
        this.ptU64 = new BigUint64Array(this.pt.buffer);

        this.ctxAddr = 0x10000n; // CpuContext in Memory 0 at 64 KiB
        this.nextPhys = 0x100000n; // Guest physical allocator starts at 1 MiB
        this.pcToSlot = new Map();
        this.svcLog = [];
        this.interposeLog = [];
        this.slowMemReads = 0;
        this.slowMemWrites = 0;

        this.module = new WebAssembly.Module(wasmBytes);
        const metaSections = WebAssembly.Module.customSections(this.module, "wasmnx.meta");
        assert.ok(metaSections.length === 1, "Expected wasmnx.meta custom section");
        this.meta = JSON.parse(new TextDecoder().decode(new Uint8Array(metaSections[0])));

        const env = {
            ram: this.ram,
            pt: this.pt,
            dispatch: this.dispatch,
            svc: (ctx, imm) => this.handleSvc(ctx, imm),
            resolve_pc: (pc) => this.handleResolvePc(pc),
            interpose: (ctx, hookId) => this.handleInterpose(ctx, hookId),
            mem_read_slow: (ctx, va, size) => this.handleMemReadSlow(ctx, va, size),
            mem_write_slow: (ctx, va, val, size) => this.handleMemWriteSlow(ctx, va, val, size),
            mem_read_128: () => { throw new Error("Unexpected mem_read_128"); },
            mem_write_128: () => { throw new Error("Unexpected mem_write_128"); },
            excl_read: (ctx, va, size) => this.handleMemReadSlow(ctx, va, size),
            excl_write: (ctx, va, val, size) => { this.handleMemWriteSlow(ctx, va, val, size); return 0; },
            excl_read_128: () => { throw new Error("Unexpected excl_read_128"); },
            excl_write_128: () => 0,
            excl_clear: () => {},
            get_cntpct: () => 123456789n,
            data_cache_op: () => {},
            exception: (ctx, pc, exc) => { throw new Error(`Guest exception ${exc} at 0x${pc.toString(16)}`); },
            fallback_block: (ctx, pc) => { throw new Error(`Unexpected fallback_block at 0x${pc.toString(16)}`); },
            fp_helper: (ctx, op) => { throw new Error(`Unexpected fp_helper op ${op}`); },
            vec_helper: (ctx, op) => { throw new Error(`Unexpected vec_helper op ${op}`); },
        };

        this.env = env;
        this.instance = new WebAssembly.Instance(this.module, { env });
        this.exports = this.instance.exports;

        // Populate dispatch table from wasmnx.meta!
        // Note: if module exports direct multi-value table entries (d_<hex>) use them, else f_<hex>
        for (let i = 0; i < this.meta.functions.length; i++) {
            const fn = this.meta.functions[i];
            const slot = i + 1;
            const tableExport = fn.dispatch_export || fn.export;
            const wasmFn = this.exports[tableExport];
            assert.ok(wasmFn, `Missing export ${tableExport}`);
            this.dispatch.set(slot, wasmFn);
            this.pcToSlot.set(BigInt(fn.vaddr), slot);
        }

        // Map guest flat image into RAM (and page table if in PageTable mode)
        if (flatImage && flatImage.byteLength > 0) {
            if (this.memoryMode === "direct") {
                const base = Number(this.baseVaddr);
                this.ramU8.set(flatImage, base);
            } else {
                const imagePhys = this.allocPhys(flatImage.byteLength);
                this.ramU8.set(flatImage, Number(imagePhys));
                this.mapRange(this.baseVaddr, imagePhys, BigInt(flatImage.byteLength), PTE_RW | PTE_EXEC);
            }
        }

        // Map a 64 KiB guest stack
        if (this.memoryMode === "direct") {
            this.stackBase = 0x200000n;
            this.stackTop  = 0x20FF00n;
        } else {
            this.stackBase = 0x600000000n;
            const stackPhys = this.allocPhys(0x10000);
            this.mapRange(this.stackBase, stackPhys, 0x10000n, PTE_RW);
            this.stackTop = this.stackBase + 0xFF00n;
        }
    }

    allocPhys(byteSize) {
        const aligned = (BigInt(byteSize) + 0xFFFn) & ~0xFFFn;
        const p = this.nextPhys;
        this.nextPhys += aligned;
        return p;
    }

    mapPage(va, pa, perms = PTE_RW) {
        assert.equal(va & 0xFFFn, 0n);
        assert.equal(pa & 0xFFFn, 0n);
        this.ptU64[Number(va >> 12n)] = pa | perms;
    }

    mapRange(va, pa, size, perms = PTE_RW) {
        for (let off = 0n; off < size; off += 0x1000n) {
            this.mapPage(va + off, pa + off, perms);
        }
    }

    translateVa(va) {
        if (this.memoryMode === "direct") return va;
        const pte = this.ptU64[Number(va >> 12n)];
        if ((pte & PTE_VALID) === 0n) {
            throw new Error(`Unmapped guest VA 0x${va.toString(16)}`);
        }
        return (pte & ~0xFFFn) | (va & 0xFFFn);
    }

    handleMemReadSlow(ctx, va, size) {
        this.slowMemReads++;
        let val = 0n;
        for (let i = 0; i < size; i++) {
            const pa = this.translateVa(va + BigInt(i));
            val |= BigInt(this.ramU8[Number(pa)]) << BigInt(i * 8);
        }
        return val;
    }

    handleMemWriteSlow(ctx, va, val, size) {
        this.slowMemWrites++;
        const page = Number(va >> 12n);
        if (this.ptU64[page] & PTE_DEMAND_ZERO) {
            this.mapPage(va & ~0xFFFn, this.allocPhys(0x1000), PTE_RW);
        }
        for (let i = 0; i < size; i++) {
            const pa = this.translateVa(va + BigInt(i));
            this.ramU8[Number(pa)] = Number((val >> BigInt(i * 8)) & 0xFFn);
        }
    }

    handleResolvePc(pc) {
        const slot = this.pcToSlot.get(pc);
        if (slot === undefined) {
            throw new Error(`resolve_pc failed for unknown PC 0x${pc.toString(16)}`);
        }
        return slot;
    }

    handleSvc(ctx, imm) {
        const x0 = this.getX(0);
        const x1 = this.getX(1);
        this.svcLog.push({ imm, x0, x1 });
        // Simulate SVC #0x26 returning (x0 * 2 + imm, x1 + 0x1000)
        this.setX(0, u64(x0 * 2n + BigInt(imm)));
        this.setX(1, u64(x1 + 0x1000n));
    }

    handleInterpose(ctx, hookId) {
        const namePtr = this.getX(0);
        // Read C-string from guest memory
        let str = "";
        for (let i = 0n; i < 64n; i++) {
            const pa = this.translateVa(namePtr + i);
            const ch = this.ramU8[Number(pa)];
            if (ch === 0) break;
            str += String.fromCharCode(ch);
        }
        this.interposeLog.push({ hookId, arg0Str: str });
        // Return synthetic NVN proc address
        this.setX(0, 0x7FF001000n);
    }

    resetCpu() {
        this.ramU8.fill(0, Number(this.ctxAddr), Number(this.ctxAddr) + 0x400);
        this.setSp(this.stackTop);
        this.setX(30, 0xDEAD0000n); // Sentinel return LR
        this.ramDV.setUint32(Number(this.ctxAddr) + OFF_DCZID, 4, true);
        this.ramDV.setUint32(Number(this.ctxAddr) + OFF_YIELD_FUEL, 0x4000, true);
    }

    getX(r) { return this.ramDV.getBigUint64(Number(this.ctxAddr) + OFF_X + r * 8, true); }
    setX(r, v) { this.ramDV.setBigUint64(Number(this.ctxAddr) + OFF_X + r * 8, u64(v), true); }
    getSp() { return this.ramDV.getBigUint64(Number(this.ctxAddr) + OFF_SP, true); }
    setSp(v) { this.ramDV.setBigUint64(Number(this.ctxAddr) + OFF_SP, u64(v), true); }
    getPc() { return this.ramDV.getBigUint64(Number(this.ctxAddr) + OFF_PC, true); }
    setTpidrro(v) { this.ramDV.setBigUint64(Number(this.ctxAddr) + OFF_TPIDRRO, u64(v), true); }
    setF32(vreg, val) {
        const base = Number(this.ctxAddr) + OFF_V + vreg * 16;
        this.ramDV.setBigUint64(base, 0n, true);
        this.ramDV.setBigUint64(base + 8, 0n, true);
        this.ramDV.setFloat32(base, val, true);
    }
    setF64(vreg, val) {
        const base = Number(this.ctxAddr) + OFF_V + vreg * 16;
        this.ramDV.setBigUint64(base, 0n, true);
        this.ramDV.setBigUint64(base + 8, 0n, true);
        this.ramDV.setFloat64(base, val, true);
    }

    findFuncVaddr(symbolName) {
        const f = this.meta.functions.find(x => x.symbol === symbolName);
        assert.ok(f, `Symbol not found in metadata: ${symbolName}`);
        return BigInt(f.vaddr);
    }

    call(symbolOrExport, args = [], { f32Args = [], f64Args = [], tpidrro = 0n } = {}) {
        this.resetCpu();
        for (let i = 0; i < args.length; i++) this.setX(i, args[i]);
        for (let i = 0; i < f32Args.length; i++) this.setF32(i, f32Args[i]);
        for (let i = 0; i < f64Args.length; i++) this.setF64(f32Args.length + i, f64Args[i]);
        if (tpidrro !== 0n) this.setTpidrro(tpidrro);

        const fn = this.exports[symbolOrExport];
        assert.ok(fn, `Export not found: ${symbolOrExport}`);
        fn(this.ctxAddr);
        assert.equal(this.getPc(), 0xDEAD0000n, `Function ${symbolOrExport} did not return cleanly to sentinel LR`);
        assert.equal(this.getSp(), this.stackTop, `Function ${symbolOrExport} unbalanced SP`);
        return this.getX(0);
    }
}

function runSuiteOnVM(vm, label) {
    let passed = 0;
    const check = (name, fn) => {
        fn();
        passed++;
        console.log(`  [PASS] (${label}) ${name}`);
    };

    // 1. 64-bit & 32-bit arithmetic (incl. mulhi, div-by-0, INT_MIN/-1, clz, bswap, ror)
    check("arith64 (mulhi_u/s, div, ror, clz, bswap)", () => {
        const a = 0xF123456789ABCDEFn;
        const b = 0x0123456789ABCDE7n;
        const c = -0x123456789n;
        const got = vm.call("test_arith64", [a, b, c]);

        const sum = u64(a + b);
        const diff = u64(a - b);
        const prod = u64(a * b);
        const mulhi_u = u64((a * b) >> 64n);
        const mulhi_s = u64((s64(a) * c) >> 64n);
        const q_u = u64(a / b);
        const q_s = u64(s64(a) / c);
        const shift = b & 63n;
        const rot = shift === 0n ? a : u64((a >> shift) | (a << (64n - shift)));
        const clz = clz64(a);
        const bsw = bswap64(a);
        const expected = u64((sum ^ diff) + prod + mulhi_u + mulhi_s + q_u + q_s + rot + clz + bsw);
        assert.equal(got, expected);
    });

    check("arith32 (UDIV/SDIV trap-free div-by-0 & INT_MIN/-1)", () => {
        // Test 1: normal values
        {
            const a = 0x87654321, b = 17, c = -13;
            const got = Number(vm.call("test_arith32", [a >>> 0, b, c]) & MASK32);
            const q_u = Math.floor((a >>> 0) / b) >>> 0;
            const q_s = Math.trunc((a | 0) / c) >>> 0;
            const clz = Math.clz32((a | 1) >>> 0);
            const bsw = bswap32(a >>> 0);
            const sh = b & 31;
            const ror = sh === 0 ? (a >>> 0) : (((a >>> sh) | (a << (32 - sh))) >>> 0);
            assert.equal(got, (q_u + q_s + clz + bsw + ror) >>> 0);
        }
        // Test 2: a = INT_MIN (0x80000000), b = 0 (div-by-0 -> 0!), c = -1 (INT_MIN / -1 -> INT_MIN!)
        {
            const a = 0x80000000, b = 0, c = -1;
            const got = Number(vm.call("test_arith32", [a >>> 0, b, c]) & MASK32);
            const q_u = 0;
            const q_s = 0x80000000;
            const clz = Math.clz32((a | 1) >>> 0);
            const bsw = bswap32(a >>> 0);
            const ror = a >>> 0;
            assert.equal(got, (q_u + q_s + clz + bsw + ror) >>> 0);
        }
    });

    // 2. Signed/Unsigned comparisons, overflow V flag, 128-bit ADDS+ADC
    check("flags_csel (all conds + signed overflow + 128-bit ADDS/ADC)", () => {
        const pairs = [
            [10n, 20n],
            [-5n, 5n],
            [0x7FFFFFFFFFFFFFFFn, 1n],      // signed overflow V=1, carry C=0
            [0xFFFFFFFFFFFFFFFFn, 1n],      // carry C=1, signed overflow V=0
            [-0x8000000000000000n, -1n],    // signed overflow V=1, carry C=1
            [42n, 42n],
        ];
        for (const [ra, rb] of pairs) {
            const a = s64(ra), b = s64(rb);
            const ua = u64(ra), ub = u64(rb);
            let mask = 0n;
            if (a === b) mask |= 1n << 0n;
            if (a !== b) mask |= 1n << 1n;
            if (a < b)   mask |= 1n << 2n;
            if (a <= b)  mask |= 1n << 3n;
            if (a > b)   mask |= 1n << 4n;
            if (a >= b)  mask |= 1n << 5n;
            if (ua < ub) mask |= 1n << 6n;
            if (ua <= ub) mask |= 1n << 7n;
            if (ua > ub) mask |= 1n << 8n;
            if (ua >= ub) mask |= 1n << 9n;
            const sumS = a + b;
            if (sumS > 0x7FFFFFFFFFFFFFFFn || sumS < -0x8000000000000000n) mask |= 1n << 10n;
            const sumU = ua + ub;
            const carry = sumU >> 64n;
            const lo16 = sumU & 0xFFFFn;
            const expected = mask | (carry << 16n) | (lo16 << 32n);
            const got = vm.call("test_flags_csel", [ua, ub]);
            assert.equal(got, expected, `flags mismatch for (${a}, ${b})`);
        }
    });

    // 3. Loops, Recursion, Sorting
    check("loops & recursion (fib_iter(45), fib_rec(15), sort_i32)", () => {
        assert.equal(vm.call("test_fib_iter", [45n]), 1134903170n);
        assert.equal(vm.call("test_fib_rec", [15n]), 610n);

        // Allocate scratch page for sorting
        const scratchVa = vm.memoryMode === "direct" ? 0x220000n : 0x400000000n;
        const scratchPa = vm.memoryMode === "direct" ? scratchVa : vm.allocPhys(0x4000);
        if (vm.memoryMode !== "direct") vm.mapRange(scratchVa, scratchPa, 0x4000n, PTE_RW);

        const input = [42, -7, 1000, 0, -999, 13, 13, 2147483647, -2147483648, 5];
        for (let i = 0; i < input.length; i++) {
            vm.ramDV.setInt32(Number(scratchPa) + i * 4, input[i], true);
        }
        vm.call("test_sort_i32", [scratchVa, BigInt(input.length)]);
        const got = [];
        for (let i = 0; i < input.length; i++) {
            got.push(vm.ramDV.getInt32(Number(scratchPa) + i * 4, true));
        }
        const expected = [...input].sort((a, b) => a - b);
        assert.deepEqual(got, expected);
    });

    // 4. Indirect BLR, Tail Call B, and 12-case Switch Jump Table BR
    check("indirect BLR + tail call B + 12-case switch jump table BR", () => {
        assert.equal(vm.call("test_indirect_blr", [vm.findFuncVaddr("op_add"), 12n, 30n]), 142n);
        assert.equal(vm.call("test_indirect_blr", [vm.findFuncVaddr("op_mul"), 6n, 7n]), 142n);
        assert.equal(vm.call("test_indirect_blr", [vm.findFuncVaddr("op_xor"), 0xF0n, 0x0Fn]), 355n);
        assert.equal(s64(vm.call("test_tail_call", [4n, 6n])), 77n); // (4+3)*(6+5) = 77

        const refSwitch = (x, a, b) => {
            let r = a;
            switch (x) {
                case 0:  r = (a + b + 1) | 0; break;
                case 1:  r = (a - b + 2) | 0; break;
                case 2:  r = (Math.imul(a, b) + 3) | 0; break;
                case 3:  r = ((a ^ b) + 4) | 0; break;
                case 4:  r = ((a | b) + 5) | 0; break;
                case 5:  r = ((a & b) + 6) | 0; break;
                case 6:  r = ((a << 2) + b + 7) | 0; break;
                case 7:  r = ((a >> 1) - b + 8) | 0; break;
                case 8:  r = (Math.imul(a, 3) + Math.imul(b, 5)) | 0; break;
                case 9:  r = (Math.imul(a, 7) - Math.imul(b, 3)) | 0; break;
                case 10: r = ((a + 11) ^ (b + 13)) | 0; break;
                case 11: r = Math.imul(a - 17, b + 19) | 0; break;
                default: r = -1; break;
            }
            return (Math.imul(r, 2) + 1) | 0;
        };
        for (let x = -1; x <= 13; x++) {
            const got = s32(Number(vm.call("test_switch_jt", [u32(x), 29n, 13n]) & MASK32));
            assert.equal(got, refSwitch(x, 29, 13), `switch case ${x}`);
        }
    });

    check("setjmp + longjmp out of nested calls", () => {
        assert.equal(vm.call("test_longjmp", [0n]), 5n);
        assert.equal(vm.call("test_longjmp", [3n]), 6005n); // 10 + 20 + 30
        assert.equal(vm.call("test_nested_longjmp", [3n]), 60057n);
    });

    // 5. NEON SIMD128 (f32x4 FMLA, i32x4, TBL+CNT)
    check("NEON SIMD128 (f32x4 FMLA, i32x4 mul/add/xor, u8x16 TBL+CNT)", () => {
        const va = vm.memoryMode === "direct" ? 0x230000n : 0x410000000n;
        const pa = vm.memoryMode === "direct" ? va : vm.allocPhys(0x2000);
        if (vm.memoryMode !== "direct") vm.mapRange(va, pa, 0x2000n, PTE_RW);

        // f32x4 FMLA: out = (c + a * b) + (a - b)
        const fa = [1.5, -2.25, 3.0, 4.5];
        const fb = [2.0,  4.0, -1.5, 0.5];
        const fc = [10.0, 20.0, 30.0, 40.0];
        for (let i = 0; i < 4; i++) {
            vm.ramDV.setFloat32(Number(pa) + 0x00 + i * 4, fa[i], true);
            vm.ramDV.setFloat32(Number(pa) + 0x10 + i * 4, fb[i], true);
            vm.ramDV.setFloat32(Number(pa) + 0x20 + i * 4, fc[i], true);
        }
        vm.call("test_neon_f32x4", [va, va + 0x10n, va + 0x20n, va + 0x30n]);
        for (let i = 0; i < 4; i++) {
            const got = vm.ramDV.getFloat32(Number(pa) + 0x30 + i * 4, true);
            const exp = Math.fround(Math.fround(fc[i] + fa[i] * fb[i]) + Math.fround(fa[i] - fb[i]));
            assert.equal(got, exp, `neon f32x4 lane ${i}`);
        }

        // i32x4: (a + b) ^ (a * b)
        const ia = [7, -12, 1000, 0x12345];
        const ib = [3,   5,  -20, 0x54321];
        for (let i = 0; i < 4; i++) {
            vm.ramDV.setInt32(Number(pa) + 0x40 + i * 4, ia[i], true);
            vm.ramDV.setInt32(Number(pa) + 0x50 + i * 4, ib[i], true);
        }
        vm.call("test_neon_i32x4", [va + 0x40n, va + 0x50n, va + 0x60n]);
        for (let i = 0; i < 4; i++) {
            const got = vm.ramDV.getInt32(Number(pa) + 0x60 + i * 4, true);
            const exp = ((ia[i] + ib[i]) ^ Math.imul(ia[i], ib[i])) | 0;
            assert.equal(got, exp, `neon i32x4 lane ${i}`);
        }

        // SMAXP, SMINP and UMAXP combine neighbours of both inputs. SHSUB rounds down.
        const pairs = [5, -9, 100, 40];
        for (let i = 0; i < 4; i++) vm.ramDV.setInt32(Number(pa) + 0x40 + i * 4, pairs[i], true);
        vm.call("test_neon_paired", [va + 0x40n, va + 0x48n, va + 0x60n]);
        const paired = Array.from({ length: 8 }, (_, i) => vm.ramDV.getInt32(Number(pa) + 0x60 + i * 4, true));
        assert.deepEqual(paired, [5, 100, -9, 40, -9, 100, -48, -25], "neon paired min/max");

        // u8x16 TBL + CNT + ADD (including out-of-range index >= 16 -> 0!)
        const src = [0x01,0x03,0x07,0x0F,0x1F,0x3F,0x7F,0xFF, 0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80];
        const idx = [7, 0, 15, 3, 20, 255, 8, 1, 2, 4, 5, 6, 9, 10, 11, 12];
        const pop8 = (x) => { let c = 0; for (let b = 0; b < 8; b++) c += (x >> b) & 1; return c; };
        for (let i = 0; i < 16; i++) {
            vm.ramU8[Number(pa) + 0x80 + i] = src[i];
            vm.ramU8[Number(pa) + 0x90 + i] = idx[i];
        }
        vm.call("test_neon_bytes", [va + 0x80n, va + 0x90n, va + 0xA0n]);
        for (let i = 0; i < 16; i++) {
            const picked = idx[i] < 16 ? src[idx[i]] : 0;
            const exp = (picked + pop8(picked)) & 0xFF;
            assert.equal(vm.ramU8[Number(pa) + 0xA0 + i], exp, `neon TBL+CNT lane ${i}`);
        }
    });

    // 6. Scalar FP math (FMADD, FSQRT, FCMP incl. NaN, FCVTZS)
    check("scalar FP math (FMADD, FSQRT, FCMP incl. NaN, FCVTZS)", () => {
        const va = vm.memoryMode === "direct" ? 0x240000n : 0x420000000n;
        const pa = vm.memoryMode === "direct" ? va : vm.allocPhys(0x1000);
        if (vm.memoryMode !== "direct") vm.mapRange(va, pa, 0x1000n, PTE_RW);

        const r1 = vm.call("test_fp_math", [va], { f32Args: [9.0, 2.5], f64Args: [4.0, 3.5] });
        // f_fma = 9*2.5 + 1.5 = 24.0; f_sq = sqrt(9) = 3.0; d_res = 4*3.5 + 24 - 3 = 35.0
        assert.equal(vm.ramDV.getFloat64(Number(pa), true), 35.0);
        assert.equal(r1 & 0xFFn, 4n); // 9.0 > 2.5
        assert.equal(r1 >> 32n, 35n);

        // NaN unordered test!
        const r2 = vm.call("test_fp_math", [va], { f32Args: [2.0, 2.0], f64Args: [NaN, 1.0] });
        assert.equal(r2 & 0xFFn, 2n | 8n); // fa == fb AND da != da (NaN)
    });

    // 7. Memory aliasing & cross-page boundary (PageTable mode!)
    check("memory ops + PageTable virtual aliasing & cross-page slow path", () => {
        if (vm.memoryMode === "pagetable") {
            const sharedPhys = vm.allocPhys(0x2000);
            const vaA = 0x100000000n;
            const vaB = 0x200000000n;
            // Map TWO completely different 35-bit guest VAs to the EXACT same physical pages!
            vm.mapRange(vaA, sharedPhys, 0x2000n, PTE_RW);
            vm.mapRange(vaB, sharedPhys, 0x2000n, PTE_RW);

            const got = vm.call("test_mem_alias", [vaA, vaB]);
            const exp = u64(0x5An + 0xBEEFn + 0x12345678n + 0xCAFEBABEDEADBEEFn - 42n - 1234n);
            assert.equal(got, exp);

            // Cross-page 8-byte store/load spanning two NON-CONTIGUOUS physical pages!
            const physPage0 = vm.allocPhys(0x1000);
            const _gap      = vm.allocPhys(0x1000);
            const physPage1 = vm.allocPhys(0x1000);
            const crossVa   = 0x210000000n;
            vm.mapPage(crossVa, physPage0, PTE_RW);
            vm.mapPage(crossVa + 0x1000n, physPage1, PTE_RW);

            const prevSlowR = vm.slowMemReads;
            const prevSlowW = vm.slowMemWrites;
            const magic = 0x1122334455667788n;
            const gotCross = vm.call("test_mem_cross_page", [crossVa + 0xFFCn, magic]);
            assert.equal(gotCross, magic);
            assert.equal(vm.ramDV.getUint32(Number(physPage0) + 0xFFC, true), 0x55667788);
            assert.equal(vm.ramDV.getUint32(Number(physPage1) + 0x000, true), 0x11223344);
            assert.ok(vm.slowMemReads > prevSlowR && vm.slowMemWrites > prevSlowW,
                      "Expected cross-page 8-byte access to invoke slow-path helpers");
        } else {
            const ptr = 0x250000n;
            const got = vm.call("test_mem_alias", [ptr, ptr]);
            const exp = u64(0x5An + 0xBEEFn + 0x12345678n + 0xCAFEBABEDEADBEEFn - 42n - 1234n);
            assert.equal(got, exp);
        }
    });

    // 8. SVC #0x26 + MRS TPIDRRO_EL0
    check("SVC #0x26 supervisor call + continuation + MRS TPIDRRO_EL0", () => {
        vm.svcLog = [];
        const tls = 0x700001000n;
        const got = vm.call("test_svc_and_tls", [100n, 50n], { tpidrro: tls });
        assert.equal(vm.svcLog.length, 1);
        assert.equal(vm.svcLog[0].imm, 0x26);
        assert.equal(vm.svcLog[0].x0, 100n);
        assert.equal(vm.svcLog[0].x1, 50n);
        // Host SVC sets x0 = 100*2 + 0x26 = 238, x1 = 50 + 0x1000 = 4146
        assert.equal(got, u64(238n + 4146n + tls));
    });

    if (vm.memoryMode !== "direct") {
        check("demand-zero page moves between two loads", () => {
            const va = 0x440000000n;
            vm.mapPage(va, vm.allocPhys(0x1000), PTE_R | PTE_DEMAND_ZERO);
            assert.equal(vm.call("test_demand_zero", [va, va, 21n]), 42n);
        });
    }

    // 9. Symbol Interposition (nvnBootstrapLoader)
    check("nvnBootstrapLoader symbol interposition (hook_id=1)", () => {
        assert.ok(vm.meta.nvnBootstrapLoader, "Expected nvnBootstrapLoader in metadata");
        const strVa = vm.memoryMode === "direct" ? 0x260000n : 0x430000000n;
        const strPa = vm.memoryMode === "direct" ? strVa : vm.allocPhys(0x1000);
        if (vm.memoryMode !== "direct") vm.mapRange(strVa, strPa, 0x1000n, PTE_RW);

        const symStr = "nvnDeviceInitialize";
        for (let i = 0; i < symStr.length; i++) vm.ramU8[Number(strPa) + i] = symStr.charCodeAt(i);
        vm.ramU8[Number(strPa) + symStr.length] = 0;

        vm.interposeLog = [];
        const got = vm.call("test_call_nvn", [strVa]);
        assert.equal(vm.interposeLog.length, 1);
        assert.equal(vm.interposeLog[0].hookId, 1);
        assert.equal(vm.interposeLog[0].arg0Str, symStr);
        assert.equal(got, 0x7FF001010n); // host returned 0x7FF001000, guest added 0x10!
    });

    // 10. Multi-value register chain (X0..X3, SP across BL, tail B, indirect BLR, indirect tail BR, run/call_fn)
    check("multi-value register promotion (BL, tail B, indirect tail BR, run/call_fn, zero ctx spill)", () => {
        assert.equal(vm.meta.calling_convention, "multivalue_x0_x3_sp");

        // 10a. Thin wrapper call
        const got = vm.call("test_multivalue_chain", [10n, 20n, 30n, 40n]);
        // leaf(10,20,30,40) = 30+100+210+440 = 780
        // tail(10,20,30,40) = leaf(11,22,33,44) = 33+110+231+484 = 858
        assert.equal(got, 1638n);

        // 10b. Indirect tail call (BR x4 -> WASM multi-value return_call_indirect!)
        // 2.0 and 1.5, never NaN
        assert.equal(vm.call("test_reciprocal_steps", [0x7f800000n]), 0x40000000_3fc00000n);

        const mvLeafVa = vm.findFuncVaddr("mv_leaf");
        const gotBrTail = vm.call("test_indirect_tail_br", [10n, 20n, 30n, 40n, mvLeafVa]);
        // mv_leaf(12, 24, 36, 48) = 36 + 120 + 252 + 528 = 936
        assert.equal(gotBrTail, 936n);

        // 10c. Universal thin trampolines: exports.run(ctx) & exports.call_fn(ctx, slot)
        vm.resetCpu();
        vm.setX(0, 10n); vm.setX(1, 20n); vm.setX(2, 30n); vm.setX(3, 40n);
        const chainVa = vm.findFuncVaddr("test_multivalue_chain");
        vm.ramDV.setBigUint64(Number(vm.ctxAddr) + OFF_PC, chainVa, true);
        vm.exports.run(vm.ctxAddr);
        assert.equal(vm.getX(0), 1638n);
        assert.equal(vm.getSp(), vm.stackTop);

        vm.resetCpu();
        vm.setX(0, 10n); vm.setX(1, 20n); vm.setX(2, 30n); vm.setX(3, 40n);
        vm.exports.call_fn(vm.ctxAddr, vm.handleResolvePc(chainVa));
        assert.equal(vm.getX(0), 1638n);
        assert.equal(vm.getSp(), vm.stackTop);

        // 10d. Proof of ZERO CpuContext memory traffic for X0..X3 & SP during direct multi-value call/tail-call!
        const chainMeta = vm.meta.functions.find(f => f.symbol === "test_multivalue_chain");
        const mvFn = vm.exports[chainMeta.dispatch_export];
        assert.ok(mvFn, "Missing direct multi-value export");
        vm.resetCpu();
        const POISON = 0xAAAAAAAAAAAAAAAAAn & MASK64;
        for (let r = 0; r < 4; r++) vm.setX(r, POISON);
        vm.setSp(POISON);
        const [rx0, rx1, rx2, rx3, rsp] = mvFn(vm.ctxAddr, 10n, 20n, 30n, 40n, vm.stackTop);
        assert.equal(rx0, 1638n);
        assert.equal(rsp, vm.stackTop);
        // Verify ctx->x[0..3] and ctx->sp in RAM were NEVER read or written!
        for (let r = 0; r < 4; r++) {
            assert.equal(vm.getX(r), POISON, `ctx->x[${r}] was touched during register-promoted multi-value call!`);
        }
        assert.equal(vm.getSp(), POISON, "ctx->sp was touched during register-promoted multi-value call!");
    });

    return passed;
}

// A tail call into another module that pauses on an async SVC there, as a thread does when it waits
async function checkSuspendAcrossModules(wasmBytes, flatImage, label) {
    const vm = new WasmNxTestVM(wasmBytes, flatImage, { baseVaddr: 0x8000000n, memoryMode: "pagetable" });
    const svc = new WebAssembly.Suspending(async (ctx, imm) => {
        await new Promise((resolve) => setTimeout(resolve, 1));
        vm.handleSvc(ctx, imm);
    });
    const other = new WebAssembly.Instance(vm.module, { env: { ...vm.env, svc } });
    const target = vm.meta.functions.find((f) => f.symbol === "test_svc_and_tls");
    vm.dispatch.set(vm.pcToSlot.get(BigInt(target.vaddr)), other.exports[target.dispatch_export]);

    vm.resetCpu();
    [10n, 20n, 30n, 40n, BigInt(target.vaddr)].forEach((value, i) => vm.setX(i, value));
    await WebAssembly.promising(vm.exports.test_indirect_tail_br)(vm.ctxAddr);
    // x0 = 12 * 2 + 0x26, x1 = 24 + 0x1000
    assert.equal(vm.getX(0), 62n + 4120n);
    assert.equal(vm.getSp(), vm.stackTop);
    console.log(`  [PASS] (${label}) pause after a tail call into another module`);
}

async function main() {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "wasmnx-test-"));
    try {
        console.log("=== Step 1: Compile real AArch64 guest suite with host clang 21 ===");
        const objPath = path.join(tmpDir, "guest_suite.o");
        const elfPath = path.join(tmpDir, "guest_suite.elf");
        const nsoPath = path.join(tmpDir, "guest_suite.nso");

        execFileSync("clang", [
            "--target=aarch64-none-elf", "-O2", "-fPIC", "-ffreestanding",
            "-fno-builtin", "-funwind-tables",
            "-c", path.join(__dirname, "guest_suite.c"),
            "-o", objPath,
        ], { stdio: "inherit" });

        execFileSync(LLD, [
            "-flavor", "gnu",
            "-T", path.join(__dirname, "guest.ld"),
            objPath, "-o", elfPath,
        ], { stdio: "inherit" });

        console.log("=== Step 2: Pack ELF64 -> LZ4-compressed NSO0 via native CLI ===");
        execFileSync(NATIVE_CLI, [elfPath, "--pack-nso", nsoPath], { stdio: "inherit" });
        const nsoBytes = fs.readFileSync(nsoPath);
        assert.equal(new TextDecoder().decode(nsoBytes.subarray(0, 4)), "NSO0");
        console.log(`  Packed NSO0: ${nsoBytes.byteLength} bytes (LZ4 flags=0x${nsoBytes.readUInt32LE(0xC).toString(16)})`);

        console.log("=== Step 3: Recompile NSO0 via native CLI (PageTable + Direct) ===");
        const wasmPtPath = path.join(tmpDir, "guest_pt.wasm");
        const imgPath    = path.join(tmpDir, "guest.img");
        execFileSync(NATIVE_CLI, [
            nsoPath, "-o", wasmPtPath, "--image-out", imgPath,
            "--mode", "pagetable", "--base", "0x8000000", "--stats",
        ], { stdio: "inherit" });

        const wasmDirectPath = path.join(tmpDir, "guest_direct.wasm");
        execFileSync(NATIVE_CLI, [
            nsoPath, "-o", wasmDirectPath,
            "--mode", "direct", "--base", "0x100000",
        ], { stdio: "inherit" });

        const flatImage = fs.readFileSync(imgPath);

        console.log("=== Step 4: Execute native-CLI PageTable WASM64 in Node 24 V8 ===");
        const vmPt = new WasmNxTestVM(fs.readFileSync(wasmPtPath), flatImage, {
            baseVaddr: 0x8000000n, memoryMode: "pagetable",
        });
        const p1 = runSuiteOnVM(vmPt, "native/pagetable");

        console.log("=== Step 5: Execute native-CLI Direct WASM64 in Node 24 V8 ===");
        const vmDirect = new WasmNxTestVM(fs.readFileSync(wasmDirectPath), flatImage, {
            baseVaddr: 0x100000n, memoryMode: "direct",
        });
        const p2 = runSuiteOnVM(vmDirect, "native/direct");

        console.log("=== Step 5b: Execute PageTable WASM64 without tail calls between modules ===");
        const wasmPlainPath = path.join(tmpDir, "guest_plain.wasm");
        execFileSync(NATIVE_CLI, [
            nsoPath, "-o", wasmPlainPath,
            "--mode", "pagetable", "--base", "0x8000000", "--no-cross-module-tail-calls",
        ], { stdio: "inherit" });
        const p4 = runSuiteOnVM(new WasmNxTestVM(fs.readFileSync(wasmPlainPath), flatImage, {
            baseVaddr: 0x8000000n, memoryMode: "pagetable",
        }), "native/plain-calls");
        if (typeof WebAssembly.Suspending === "function") {
            await checkSuspendAcrossModules(fs.readFileSync(wasmPlainPath), flatImage, "native/plain-calls");
            // JavaScriptCore without the fix for webkit.org/b/329633 is why the option exists
            if (!process.versions.bun) {
                await checkSuspendAcrossModules(fs.readFileSync(wasmPtPath), flatImage, "native/pagetable");
            }
        }

        console.log("=== Step 6: Recompile NSO0 + Raw AArch64 via Emscripten WASM64 module ===");
        const { default: createWasmNxRecompiler } = await import(pathToFileURL(WASM_RECOMP_MJS).href);
        const recomp = await createWasmNxRecompiler();

        const wasmRes = recomp.recompile_nso(new Uint8Array(nsoBytes), {
            baseVaddr: 0x8000000n,
            memoryMode: "pagetable",
        });
        assert.equal(wasmRes.ok, true, `Emscripten recompile_nso failed: ${wasmRes.error}`);
        console.log(`  Emscripten WASM64 recompile_nso emitted ${wasmRes.wasm.byteLength} bytes`);

        const vmEm = new WasmNxTestVM(wasmRes.wasm, wasmRes.image, {
            baseVaddr: 0x8000000n, memoryMode: "pagetable",
        });
        const p3 = runSuiteOnVM(vmEm, "emscripten-wasm64/pagetable");

        // Verify recompile_raw with hand-assembled AArch64 instructions:
        //   add x0, x0, x1       -> 0x8B010000
        //   mul x0, x0, x2       -> 0x9B027C00
        //   eor x0, x0, x3       -> 0xCA030000
        //   ret                  -> 0xD65F03C0
        const rawCode = new Uint8Array(16);
        const rawDV = new DataView(rawCode.buffer);
        rawDV.setUint32(0,  0x8B010000, true);
        rawDV.setUint32(4,  0x9B027C00, true);
        rawDV.setUint32(8,  0xCA030000, true);
        rawDV.setUint32(12, 0xD65F03C0, true);

        const rawRes = recomp.recompile_raw(rawCode, {
            baseVaddr: 0x0n,
            memoryMode: "direct",
        });
        assert.equal(rawRes.ok, true, `Emscripten recompile_raw failed: ${rawRes.error}`);
        const vmRaw = new WasmNxTestVM(rawRes.wasm, rawRes.image, {
            baseVaddr: 0x0n, memoryMode: "direct",
        });
        const rawGot = vmRaw.call("f_0", [13n, 29n, 7n, 0x55n]);
        assert.equal(rawGot, ((13n + 29n) * 7n) ^ 0x55n);
        console.log("  [PASS] (emscripten-wasm64/raw) recompile_raw AArch64 execution");

        // Verify full Switch MOD0 + .dynamic + .dynsym + .dynstr + .eh_frame_hdr + nvnPrivate0 NSO0 parsing!
        {
            // Layout:
            //   .text @ 0x0000 (size 0x40):
            //     0x00: b +0x20 (0x14000008)
            //     0x04: u32 mod0_offset = 0x1000
            //     0x20: fn_entry: mov x0, #0x42 (0xD2800840); ret (0xD65F03C0)
            //     0x28: nvnBootstrapLoader: mov x0, #0xBAD (0xD28175A0); ret (0xD65F03C0)
            //     0x30: nvnPrivate0: add x0, x0, #7 (0x91001C00); ret (0xD65F03C0)
            //     0x38: eh_only_fn (only referenced by .eh_frame_hdr FDE!): add x0, x0, #99 (0x91018C00); ret
            //   .rodata @ 0x1000 (size 0x400):
            //     0x1000: MOD0 header (dynamic=+0x20, bss=+0x200..+0x200, eh_frame_hdr=+0x180..+0x194)
            //     0x1020: .dynamic (DT_STRTAB=0x1100, DT_STRSZ=0x40, DT_SYMTAB=0x1140, DT_HASH=0x11C0, DT_NULL)
            //     0x1100: .dynstr ("\0nvnBootstrapLoader\0nvnPrivate0\0")
            //     0x1140: .dynsym (3 Elf64Sym entries: undef, nvnBootstrapLoader @ 0x28, nvnPrivate0 @ 0x30)
            //     0x11C0: .hash (nbucket=1, nchain=3)
            //     0x1180: .eh_frame_hdr (version=1, eh_frame_ptr=omit, fde_count=udata4(1), table=datarel|sdata4: init_loc=0x38-0x1180)
            const text = new Uint8Array(0x40);
            const tDV = new DataView(text.buffer);
            tDV.setUint32(0x00, 0x14000008, true); // b +0x20
            tDV.setUint32(0x04, 0x00001000, true); // MOD0 offset
            tDV.setUint32(0x20, 0xD2800840, true); // mov x0, #0x42
            tDV.setUint32(0x24, 0xD65F03C0, true); // ret
            tDV.setUint32(0x28, 0xD28175A0, true); // mov x0, #0xBAD
            tDV.setUint32(0x2C, 0xD65F03C0, true); // ret
            tDV.setUint32(0x30, 0x91001C00, true); // add x0, x0, #7
            tDV.setUint32(0x34, 0xD65F03C0, true); // ret
            tDV.setUint32(0x38, 0x91018C00, true); // add x0, x0, #99
            tDV.setUint32(0x3C, 0xD65F03C0, true); // ret

            const ro = new Uint8Array(0x400);
            const rDV = new DataView(ro.buffer);
            // MOD0 @ 0x1000 (ro+0x00)
            rDV.setUint32(0x00, 0x30444F4D, true); // "MOD0"
            rDV.setInt32(0x04, 0x20, true);        // dynamic_offset
            rDV.setInt32(0x08, 0x200, true);       // bss_start
            rDV.setInt32(0x0C, 0x200, true);       // bss_end
            rDV.setInt32(0x10, 0x180, true);       // eh_frame_hdr_start (0x1180)
            rDV.setInt32(0x14, 0x194, true);       // eh_frame_hdr_end
            rDV.setInt32(0x18, 0, true);           // runtime_module

            // .dynamic @ 0x1020 (ro+0x20)
            const dynEntries = [
                [5n, 0x1100n],  // DT_STRTAB
                [10n, 0x40n],   // DT_STRSZ
                [6n, 0x1140n],  // DT_SYMTAB
                [11n, 24n],     // DT_SYMENT
                [4n, 0x11C0n],  // DT_HASH
                [0n, 0n],       // DT_NULL
            ];
            for (let i = 0; i < dynEntries.length; i++) {
                rDV.setBigInt64(0x20 + i * 16, dynEntries[i][0], true);
                rDV.setBigUint64(0x20 + i * 16 + 8, dynEntries[i][1], true);
            }

            // .dynstr @ 0x1100 (ro+0x100)
            const dynstr = "\0nvnBootstrapLoader\0nvnPrivate0\0";
            for (let i = 0; i < dynstr.length; i++) ro[0x100 + i] = dynstr.charCodeAt(i);

            // .dynsym @ 0x1140 (ro+0x140): entry 0 = undef, entry 1 = nvnBootstrapLoader @ 0x28, entry 2 = nvnPrivate0 @ 0x30
            const writeSym = (idx, nameOff, val, sz) => {
                const o = 0x140 + idx * 24;
                rDV.setUint32(o + 0, nameOff, true);
                ro[o + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
                rDV.setUint16(o + 6, 1, true); // shndx = 1 (defined)
                rDV.setBigUint64(o + 8, val, true);
                rDV.setBigUint64(o + 16, sz, true);
            };
            writeSym(1, 1, 0x28n, 8n);
            writeSym(2, 20, 0x30n, 8n);

            // .eh_frame_hdr @ 0x1180 (ro+0x180)
            ro[0x180] = 1;    // version
            ro[0x181] = 0xFF; // eh_frame_ptr_enc = DW_EH_PE_omit
            ro[0x182] = 0x03; // fde_count_enc = DW_EH_PE_udata4
            ro[0x183] = 0x3B; // table_enc = DW_EH_PE_datarel | DW_EH_PE_sdata4
            rDV.setUint32(0x184, 1, true);           // fde_count = 1
            rDV.setInt32(0x188, 0x38 - 0x1180, true); // initial_location = 0x38 (relative to 0x1180!)
            rDV.setInt32(0x18C, 0, true);             // fde_ptr

            // .hash @ 0x11C0 (ro+0x1C0)
            rDV.setUint32(0x1C0, 1, true); // nbucket
            rDV.setUint32(0x1C4, 3, true); // nchain

            // Assemble uncompressed NSO0 (header 0x100 + text + ro)
            const mod0Nso = new Uint8Array(0x100 + text.length + ro.length);
            const hDV = new DataView(mod0Nso.buffer);
            hDV.setUint32(0x00, 0x304F534E, true); // "NSO0"
            hDV.setUint32(0x0C, 0, true);          // flags (uncompressed)
            // text
            hDV.setUint32(0x10, 0x100, true);
            hDV.setUint32(0x14, 0x0000, true);
            hDV.setUint32(0x18, text.length, true);
            // ro
            hDV.setUint32(0x20, 0x100 + text.length, true);
            hDV.setUint32(0x24, 0x1000, true);
            hDV.setUint32(0x28, ro.length, true);
            hDV.setUint32(0x60, text.length, true);
            hDV.setUint32(0x64, ro.length, true);
            mod0Nso.set(text, 0x100);
            mod0Nso.set(ro, 0x100 + text.length);

            const mod0Res = recomp.recompile_nso(mod0Nso, {
                baseVaddr: 0x8000000n,
                memoryMode: "pagetable",
            });
            assert.equal(mod0Res.ok, true, `MOD0 NSO recompile failed: ${mod0Res.error}`);
            const mMeta = JSON.parse(mod0Res.metadataJson);
            assert.equal(mMeta.nvnBootstrapLoader, "0x8000028");
            assert.equal(mMeta.nvnPrivate0, "0x8000030");
            const ehFn = mMeta.functions.find(f => f.offset === 0x38);
            assert.ok(ehFn, "Expected .eh_frame_hdr FDE function at offset 0x38 to be recovered!");

            const vmMod0 = new WasmNxTestVM(mod0Res.wasm, mod0Res.image, {
                baseVaddr: 0x8000000n, memoryMode: "pagetable",
            });
            assert.equal(vmMod0.call("nvnPrivate0", [100n]), 107n);
            assert.equal(vmMod0.call("f_38", [1n]), 100n);
            console.log("  [PASS] (emscripten-wasm64/MOD0) MOD0 + .dynamic + .eh_frame_hdr + nvnPrivate0 + nvnBootstrapLoader");

            // Also verify compact browser worker options (no thin f_ wrappers, no embedded wasmnx.meta,
            // compact metadata JSON, consuming pipeline with includeImage=false).
            const compactRes = recomp.recompile_nso(mod0Nso, {
                baseVaddr: 0x8000000n,
                memoryMode: "pagetable",
                includeImage: false,
                exportSymbolNames: false,
                emitThinEntryWrappers: false,
                embedMetadataSection: false,
                compactMetadata: true,
            });
            assert.equal(compactRes.ok, true, `Compact NSO recompile failed: ${compactRes.error}`);
            assert.ok(compactRes.wasm.byteLength < mod0Res.wasm.byteLength, "Compact WASM should be smaller without f_ wrappers/meta");
            const compactMod = new WebAssembly.Module(compactRes.wasm);
            assert.equal(WebAssembly.Module.customSections(compactMod, "wasmnx.meta").length, 0);
            const cExports = WebAssembly.Module.exports(compactMod).map(e => e.name);
            assert.ok(cExports.includes("run") && cExports.includes("call_fn"));
            assert.ok(cExports.some(n => n.startsWith("mv_")));
            assert.ok(!cExports.some(n => n.startsWith("f_")), "Thin f_ wrappers must not be emitted");
            const cMeta = JSON.parse(compactRes.metadataJson);
            assert.equal(cMeta.functions.length, mMeta.functions.length);
            assert.ok(cMeta.functions.length >= 3);
            assert.ok(cMeta.functions.every(f => typeof f.vaddr === "string" && f.dispatch_export.startsWith("mv_") && f.name === undefined && f.export === undefined));
            console.log("  [PASS] (emscripten-wasm64/compact) wrapper-free consuming pipeline + compact metadata");
        }

        console.log(`\nALL ${p1 + p2 + p3 + p4 + 3} TESTS PASSED IN NODE 24 V8!`);
    } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }
}

main().catch((err) => {
    console.error("TEST FAILURE:", err);
    process.exit(1);
});
