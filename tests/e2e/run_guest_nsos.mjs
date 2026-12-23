import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "../..");
const EMU_MOD_PATH = path.join(PROJECT_ROOT, "build-wasm/wasmnx_emulator.mjs");
const ELF2NSO = path.join(PROJECT_ROOT, "tools/nso_pack/elf2nso.py");
const GUEST_DIR = path.join(PROJECT_ROOT, "tests/guest_nso");

// Match src/common/abi.hpp offsets
const kOffX0 = 0x000;
const kOffPc = 0x100;
const kOffHaltReason = 0x114;

// Match src/common/gpu_cmd.hpp
const kGpuCmdStreamMagic = 0x574E5847;
const GpuCmdOp = {
  CreateBufferPool: 1,
  CreateTexture: 4,
  CreateShaderModule: 9,
  SetRenderTargets: 10,
  SetPipelineState: 13,
  ClearColor: 20,
  DrawArrays: 22,
  Present: 28,
};

function buildGuestNso(tmpDir, srcName) {
  const stem = srcName.replace(/\.c$/, "");
  const outNso = path.join(tmpDir, `${stem}.nso`);
  execFileSync(
    "python3",
    [
      ELF2NSO,
      "build",
      path.join(GUEST_DIR, "include/crt0.S"),
      path.join(GUEST_DIR, srcName),
      "-I",
      path.join(GUEST_DIR, "include"),
      "-o",
      outNso,
    ],
    { stdio: "pipe" }
  );
  return fs.readFileSync(outNso);
}

function getRamMem(emu) {
  return emu.wasmMemory || emu.wasmExports.memory;
}

function readU64(emu, ptr) {
  const dv = new DataView(getRamMem(emu).buffer, Number(ptr), 8);
  return dv.getBigUint64(0, true);
}

function readU32(emu, ptr) {
  const dv = new DataView(getRamMem(emu).buffer, Number(ptr), 4);
  return dv.getUint32(0, true);
}

function writeU64(emu, ptr, val) {
  const dv = new DataView(getRamMem(emu).buffer, Number(ptr), 8);
  dv.setBigUint64(0, BigInt(val), true);
}

function decodeGpuCmdStream(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert(bytes.byteLength >= 16, "GpuCmdStream too short");
  const magic = dv.getUint32(0, true);
  assert.equal(magic, kGpuCmdStreamMagic, `bad GpuCmdStream magic 0x${magic.toString(16)}`);
  const version = dv.getUint32(4, true);
  assert.equal(version, 1);
  const packetCount = dv.getUint32(8, true);
  const totalBytes = dv.getUint32(12, true);
  assert.equal(totalBytes, bytes.byteLength, `totalBytes header mismatch`);

  let off = 16;
  const ops = [];
  const wgslShaders = [];
  while (off + 8 <= bytes.byteLength) {
    const op = dv.getUint16(off, true);
    const sz = dv.getUint32(off + 4, true);
    assert(sz >= 8 && (sz & 7) === 0 && off + sz <= bytes.byteLength, `bad packet size ${sz} at ${off}`);
    ops.push(op);
    if (op === GpuCmdOp.CreateShaderModule && sz >= 24) {
      const shaderId = dv.getUint32(off + 8, true);
      const stage = dv.getUint32(off + 12, true);
      const wgslLen = dv.getUint32(off + 16, true);
      const wgslBytes = bytes.subarray(off + 24, off + 24 + wgslLen);
      wgslShaders.push({ shaderId, stage, wgsl: new TextDecoder().decode(wgslBytes) });
    }
    off += sz;
  }
  assert.equal(ops.length, packetCount, "packetCount mismatch");
  return { ops, wgslShaders };
}

async function runGuestNso(emuFactory, name, nsoBytes) {
  const ptMem = new WebAssembly.Memory({
    initial: 1024n,
    maximum: 1024n,
    shared: true,
    address: "i64",
  });
  const ptView = new BigUint64Array(ptMem.buffer);

  const emu = await emuFactory();
  emu._ptView = ptView;

  const okCreate = emu._wasmnx_emu_create(64n * 1024n * 1024n, 0);
  assert.equal(okCreate, 1, "wasmnx_emu_create failed");

  // Copy NSO bytes into emu memory & load
  const nsoPtr = emu._malloc(nsoBytes.length);
  new Uint8Array(getRamMem(emu).buffer, nsoPtr, nsoBytes.length).set(nsoBytes);
  const nameLen = emu.lengthBytesUTF8(name) + 1;
  const namePtr = emu._malloc(nameLen);
  emu.stringToUTF8(name, namePtr, nameLen);

  const okLoad = emu._wasmnx_emu_load_nso(BigInt(namePtr), BigInt(nsoPtr), BigInt(nsoBytes.length), 0x100000n);
  emu._free(namePtr);
  emu._free(nsoPtr);
  assert.equal(okLoad, 1, `load_nso failed for ${name}: ${emu.UTF8ToString(Number(emu._wasmnx_emu_last_error()))}`);

  // Build NVN + libc multi-value trampoline WASM module
  assert.equal(emu._wasmnx_emu_build_trampolines(), 1);
  const trampPtr = Number(emu._wasmnx_emu_trampolines_ptr());
  const trampSz = emu._wasmnx_emu_trampolines_size();
  const trampBytes = new Uint8Array(getRamMem(emu).buffer, trampPtr, trampSz).slice();
  const trampMeta = JSON.parse(emu.UTF8ToString(Number(emu._wasmnx_emu_trampolines_json())));

  // Recompile NSO inside WASM64!
  const t0 = performance.now();
  const okRecomp = emu._wasmnx_emu_recompile_module(0, 0);
  assert.equal(okRecomp, 1, `recompile failed for ${name}: ${emu.UTF8ToString(Number(emu._wasmnx_emu_last_error()))}`);
  const recompMs = performance.now() - t0;

  const wasmPtr = Number(emu._wasmnx_emu_module_wasm_ptr(0));
  const wasmSz = emu._wasmnx_emu_module_wasm_size(0);
  const guestWasmBytes = new Uint8Array(getRamMem(emu).buffer, wasmPtr, wasmSz).slice();
  const guestMeta = JSON.parse(emu.UTF8ToString(Number(emu._wasmnx_emu_module_meta_json(0))));

  // Create shared dispatch table large enough for trampolines + all guest functions
  const totalSlots = trampMeta.next_free_slot + guestMeta.functions.length + 16;
  const dispatchTable = new WebAssembly.Table({ initial: totalSlots, element: "anyfunc" });

  const hasJspi = typeof WebAssembly.Suspending === "function" && typeof WebAssembly.promising === "function";
  const useJspi = hasJspi && name === "04_threads_mutex";

  const ramMem = getRamMem(emu);
  const dv = new DataView(ramMem.buffer);

  // Direct WASM-to-WASM HostImport wiring (ZERO JS crossings on fast path!)
  const envImports = {
    ram: ramMem,
    pt: ptMem,
    dispatch: dispatchTable,
    svc: emu._wasmnx_host_svc,
    resolve_pc: emu._wasmnx_host_resolve_pc,
    interpose: emu._wasmnx_host_interpose,
    interpose_direct: emu._wasmnx_host_interpose_direct,
    interpose_after: () => {},
    mem_read_slow: emu._wasmnx_host_mem_read_slow,
    mem_write_slow: emu._wasmnx_host_mem_write_slow,
    mem_read_128: emu._wasmnx_host_mem_read_128,
    mem_write_128: emu._wasmnx_host_mem_write_128,
    excl_read: emu._wasmnx_host_excl_read,
    excl_write: emu._wasmnx_host_excl_write,
    excl_read_128: emu._wasmnx_host_excl_read_128,
    excl_write_128: emu._wasmnx_host_excl_write_128,
    excl_clear: emu._wasmnx_host_excl_clear,
    get_cntpct: emu._wasmnx_host_get_cntpct,
    data_cache_op: emu._wasmnx_host_data_cache_op,
    exception: emu._wasmnx_host_exception_raised,
    fallback_block: emu._wasmnx_host_fallback_block,
    fp_helper: emu._wasmnx_host_fp_helper,
    vec_helper: emu._wasmnx_host_vec_helper,
  };

  const startedThreads = new Set();
  const parkedResolvers = new Map();
  let stopAll = false;
  let pumpScheduled = false;
  let promisingRun = null;

  function findThreadIdx(ctxBig) {
    const n = emu._wasmnx_emu_thread_count();
    for (let i = 0; i < n; ++i) {
      if (emu._wasmnx_emu_thread_ctx_ptr(i) === ctxBig) return i;
    }
    return -1;
  }

  function schedulePump() {
    if (pumpScheduled) return;
    pumpScheduled = true;
    queueMicrotask(pumpScheduler);
  }

  function launchNewThreads() {
    const n = emu._wasmnx_emu_thread_count();
    for (let i = 0; i < n; ++i) {
      if (startedThreads.has(i)) continue;
      if (emu._wasmnx_emu_thread_state(i) === 1) {
        startedThreads.add(i);
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(i);
        promisingRun(tCtx).then(() => {
          if (i === 0) {
            stopAll = true;
            for (const [k, r] of parkedResolvers) {
              dv.setUint32(Number(emu._wasmnx_emu_thread_ctx_ptr(k)) + kOffHaltReason, 1, true);
              r();
            }
            parkedResolvers.clear();
          }
          schedulePump();
        });
      }
    }
  }

  function pumpScheduler() {
    pumpScheduled = false;
    if (stopAll) return;
    launchNewThreads();
    emu._wasmnx_emu_poll_scheduler(0);
    let wokeAny = false;
    for (const [tIdx, resolve] of Array.from(parkedResolvers.entries())) {
      if (emu._wasmnx_emu_thread_state(tIdx) === 1) {
        parkedResolvers.delete(tIdx);
        dv.setUint32(Number(emu._wasmnx_emu_thread_ctx_ptr(tIdx)) + kOffHaltReason, 0, true);
        resolve();
        wokeAny = true;
      }
    }
    if (!wokeAny && parkedResolvers.size > 0) {
      let anyActive = false;
      const n = emu._wasmnx_emu_thread_count();
      for (let i = 0; i < n; ++i) {
        if (emu._wasmnx_emu_thread_state(i) === 1 && !parkedResolvers.has(i)) anyActive = true;
      }
      if (!anyActive) {
        emu._wasmnx_emu_poll_scheduler(1);
        for (const [tIdx, resolve] of Array.from(parkedResolvers.entries())) {
          if (emu._wasmnx_emu_thread_state(tIdx) === 1) {
            parkedResolvers.delete(tIdx);
            dv.setUint32(Number(emu._wasmnx_emu_thread_ctx_ptr(tIdx)) + kOffHaltReason, 0, true);
            resolve();
          }
        }
      }
    }
  }

  if (useJspi) {
    envImports.svc = new WebAssembly.Suspending((ctxBig, imm) => {
      emu._wasmnx_host_svc(ctxBig, imm);
      if (imm === 0x09 || imm === 0x0a || imm === 0x1b || imm === 0x1d || imm === 0x11) {
        schedulePump();
      }
      const hr = dv.getUint32(Number(ctxBig) + kOffHaltReason, true);
      if (hr === 3 && !stopAll) {
        const tIdx = findThreadIdx(ctxBig);
        return new Promise((resolve) => {
          parkedResolvers.set(tIdx, resolve);
          schedulePump();
        });
      }
    });
  }

  // Instantiate trampolines & populate slots 0..next_free_slot-1
  const trampInst = (await WebAssembly.instantiate(trampBytes, { env: envImports })).instance;
  for (const e of trampMeta.entries) {
    dispatchTable.set(e.slot, trampInst.exports[e.export]);
  }

  // Instantiate recompiled AArch64 guest NSO WASM64 module!
  const guestInst = (await WebAssembly.instantiate(guestWasmBytes, { env: envImports })).instance;
  let nextSlot = trampMeta.next_free_slot;
  for (const fn of guestMeta.functions) {
    const mvFn = guestInst.exports[fn.dispatch_export];
    assert(mvFn, `missing dispatch export ${fn.dispatch_export}`);
    dispatchTable.set(nextSlot, mvFn);
    emu._wasmnx_emu_register_dispatch(BigInt(fn.vaddr), nextSlot);
    nextSlot++;
  }

  const ctxPtr = emu._wasmnx_emu_main_ctx_ptr();
  const entryPc = emu._wasmnx_emu_entry_pc();
  writeU64(emu, ctxPtr + BigInt(kOffPc), entryPc);

  const runT0 = performance.now();
  if (useJspi) {
    promisingRun = WebAssembly.promising(guestInst.exports.run);
    startedThreads.add(0);
    await promisingRun(ctxPtr);
  } else {
    // Run until halt (svcExitProcess sets halt_reason = 1)
    let steps = 0;
    while (steps < 100000) {
      const hr = readU32(emu, ctxPtr + BigInt(kOffHaltReason));
      if (hr !== 0) break;
      guestInst.exports.run(ctxPtr);
      steps++;
    }
  }
  const runMs = performance.now() - runT0;

  const haltReason = readU32(emu, ctxPtr + BigInt(kOffHaltReason));
  const x0 = readU64(emu, ctxPtr + BigInt(kOffX0));
  const svcCount = Number(emu._wasmnx_emu_svc_count());
  const interposeCount = Number(emu._wasmnx_emu_interpose_count());

  const logCount = emu._wasmnx_emu_log_count();
  const logs = [];
  for (let i = 0; i < logCount; ++i) {
    logs.push(emu.UTF8ToString(Number(emu._wasmnx_emu_get_log(i))));
  }

  const gpuSz = emu._wasmnx_emu_drain_gpu_cmds();
  const gpuBytes =
    gpuSz > 0
      ? new Uint8Array(getRamMem(emu).buffer, Number(emu._wasmnx_emu_gpu_cmds_ptr()), gpuSz).slice()
      : new Uint8Array(0);

  emu._wasmnx_emu_destroy();
  return {
    haltReason,
    x0,
    svcCount,
    interposeCount,
    logs,
    gpuBytes,
    recompMs,
    runMs,
    wasmSz,
    funcs: guestMeta.functions.length,
  };
}

async function main() {
  const { default: emuFactory } = await import(EMU_MOD_PATH);
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "wasmnx-e2e-"));
  try {
    console.log("=== WasmNX End-to-End Real AArch64 Guest NSO -> WASM64 -> V8 Suite ===");

    // 1. 01_alu_neon.nso
    {
      const nso = buildGuestNso(tmpDir, "01_alu_neon.c");
      const r = await runGuestNso(emuFactory, "01_alu_neon", nso);
      console.log(
        `[01_alu_neon] halt=${r.haltReason} x0=0x${r.x0.toString(16)} svcs=${r.svcCount} recomp=${r.recompMs.toFixed(1)}ms run=${r.runMs.toFixed(2)}ms wasm=${r.wasmSz}B logs=${JSON.stringify(r.logs)}`
      );
      assert.equal(r.haltReason, 1, "expected HaltReason::Exit");
      assert.equal(r.x0, 0xf30f75c2d4072315n, "golden ALU/NEON checksum mismatch");
      assert(r.logs.some((l) => l.includes("f30f75c2d4072315")), "expected svcOutputDebugString checksum log");
    }

    // 2. 02_memory_alias.nso
    {
      const nso = buildGuestNso(tmpDir, "02_memory_alias.c");
      const r = await runGuestNso(emuFactory, "02_memory_alias", nso);
      console.log(
        `[02_memory_alias] halt=${r.haltReason} x0=0x${r.x0.toString(16)} svcs=${r.svcCount} recomp=${r.recompMs.toFixed(1)}ms run=${r.runMs.toFixed(2)}ms logs=${JSON.stringify(r.logs)}`
      );
      assert.equal(r.haltReason, 1, "expected HaltReason::Exit");
      assert.equal(r.x0, 0n, "02_memory_alias returned non-zero");
      assert(r.svcCount >= 6, "expected multiple memory SVCs");
    }

    // 3. 03_ipc_services.nso
    {
      const nso = buildGuestNso(tmpDir, "03_ipc_services.c");
      const r = await runGuestNso(emuFactory, "03_ipc_services", nso);
      console.log(
        `[03_ipc_services] halt=${r.haltReason} x0=0x${r.x0.toString(16)} svcs=${r.svcCount} recomp=${r.recompMs.toFixed(1)}ms run=${r.runMs.toFixed(2)}ms logs=${JSON.stringify(r.logs)}`
      );
      assert.equal(r.haltReason, 1, "expected HaltReason::Exit");
      assert.equal(r.x0, 0n, "03_ipc_services returned non-zero");
      assert(r.svcCount >= 10, "expected full sm/set/time/hid/fsp-srv IPC sequence");
    }

    // 4. 04_threads_mutex.nso (multi-threaded Horizon mutex + LDAXR/STLXR + condvar via WASM JSPI)
    if (typeof WebAssembly.Suspending === "function" && typeof WebAssembly.promising === "function") {
      const nso = buildGuestNso(tmpDir, "04_threads_mutex.c");
      const r = await runGuestNso(emuFactory, "04_threads_mutex", nso);
      console.log(
        `[04_threads_mutex] halt=${r.haltReason} x0=0x${r.x0.toString(16)} svcs=${r.svcCount} recomp=${r.recompMs.toFixed(1)}ms run=${r.runMs.toFixed(2)}ms logs=${JSON.stringify(r.logs)}`
      );
      assert.equal(r.haltReason, 1, "expected HaltReason::Exit");
      assert.equal(r.x0, 0n, "04_threads_mutex returned non-zero");
      assert(r.logs.some((l) => l.includes("PASS")), "expected 04_threads_mutex PASS log");
    } else {
      console.log("[04_threads_mutex] skipped (run node with --experimental-wasm-jspi to execute multi-thread fiber test)");
    }

    // 5. 05_nvn_triangle.nso
    {
      const nso = buildGuestNso(tmpDir, "05_nvn_triangle.c");
      const r = await runGuestNso(emuFactory, "05_nvn_triangle", nso);
      console.log(
        `[05_nvn_triangle] halt=${r.haltReason} x0=0x${r.x0.toString(16)} svcs=${r.svcCount} nvn_calls=${r.interposeCount} gpu_stream=${r.gpuBytes.length}B recomp=${r.recompMs.toFixed(1)}ms run=${r.runMs.toFixed(2)}ms logs=${JSON.stringify(r.logs)}`
      );
      assert.equal(r.haltReason, 1, "expected HaltReason::Exit");
      assert.equal(r.x0, 0n, "05_nvn_triangle returned non-zero");
      assert(r.interposeCount >= 20, "expected real NVN API calls through interpose trampolines");
      assert(r.gpuBytes.length > 0, "expected non-empty GpuCmdStream from NVN submit/present");

      const decoded = decodeGpuCmdStream(r.gpuBytes);
      console.log(
        `  Decoded GpuCmdStream: ${decoded.ops.length} packets, ${decoded.wgslShaders.length} WGSL shaders (VS=${decoded.wgslShaders[0]?.wgsl.length ?? 0}B, FS=${decoded.wgslShaders[1]?.wgsl.length ?? 0}B)`
      );
      assert(decoded.ops.includes(GpuCmdOp.CreateShaderModule), "missing CreateShaderModule");
      assert(decoded.ops.includes(GpuCmdOp.SetRenderTargets), "missing SetRenderTargets");
      assert(decoded.ops.includes(GpuCmdOp.ClearColor), "missing ClearColor");
      assert(decoded.ops.includes(GpuCmdOp.DrawArrays), "missing DrawArrays");
      assert(decoded.ops.includes(GpuCmdOp.Present), "missing Present");
      assert(decoded.wgslShaders.some((s) => s.wgsl.includes("@vertex")), "missing @vertex WGSL");
      assert(decoded.wgslShaders.some((s) => s.wgsl.includes("@fragment")), "missing @fragment WGSL");
    }

    const totalPassed = typeof WebAssembly.Suspending === "function" ? 5 : 4;
    console.log(`\nALL ${totalPassed} END-TO-END REAL AARCH64 SWITCH GUEST NSO TESTS PASSED IN WASM64 V8!`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error("E2E FAILURE:", err);
  process.exit(1);
});
