import {
  CPU_CTX_OFFSETS,
  FpHelperOp,
  GPU_CMD_RING_OFFSET,
  HaltReason,
  HOOK_IDS,
  WASM_IMPORTS,
} from './memory_layout';

export interface StartThreadMessage {
  type: 'start-thread';
  threadId: number;
  ctxOffset: bigint;
  ramMemory: WebAssembly.Memory;
  ptMemory: WebAssembly.Memory;
  wasmModule: WebAssembly.Module;
  entryExport?: string;
}

export interface ControlThreadMessage {
  type: 'pause' | 'resume' | 'stop';
}

export type ThreadWorkerInMessage = StartThreadMessage | ControlThreadMessage;

export interface ThreadWorkerOutMessage {
  type: 'thread-started' | 'thread-log' | 'thread-gpu-submit' | 'thread-halted' | 'thread-error';
  threadId: number;
  level?: 'info' | 'warn' | 'error';
  message?: string;
  haltReason?: HaltReason;
  gpuStreamOffset?: number;
  gpuStreamLength?: number;
}

const CNTFRQ_HZ = 19_200_000n;
const WORKER_START_MS = performance.now();

let activeThreadId = -1;
let paused = false;
let stopRequested = false;

function readGuestString(ramBytes: Uint8Array, physOffset: number, byteLen: number): string {
  const safeLen = Math.min(Math.max(0, byteLen), 1024);
  if (physOffset < 0 || physOffset + safeLen > ramBytes.byteLength) {
    return '';
  }
  const copy = new Uint8Array(safeLen);
  copy.set(ramBytes.subarray(physOffset, physOffset + safeLen));
  return new TextDecoder('utf-8').decode(copy);
}

function postOut(msg: ThreadWorkerOutMessage): void {
  self.postMessage(msg);
}

function createHostImports(
  threadId: number,
  ramMemory: WebAssembly.Memory,
  ptMemory: WebAssembly.Memory,
): WebAssembly.Imports {
  const ramBytes = new Uint8Array(ramMemory.buffer);
  const ramView = new DataView(ramMemory.buffer);
  const dispatchTable = new WebAssembly.Table({ initial: 256, element: 'anyfunc' });

  const setHalt = (ctx: bigint, reason: HaltReason): void => {
    ramView.setUint32(Number(ctx) + CPU_CTX_OFFSETS.HALT_REASON, reason, true);
  };

  const getReg = (ctx: bigint, index: number): bigint =>
    ramView.getBigUint64(Number(ctx) + CPU_CTX_OFFSETS.X + index * 8, true);

  const setReg = (ctx: bigint, index: number, value: bigint): void => {
    ramView.setBigUint64(Number(ctx) + CPU_CTX_OFFSETS.X + index * 8, value, true);
  };

  const env: WebAssembly.ModuleImports = {
    [WASM_IMPORTS.RAM]: ramMemory,
    [WASM_IMPORTS.PT]: ptMemory,
    [WASM_IMPORTS.TABLE]: dispatchTable,

    svc(ctx: bigint, imm: number): void {
      switch (imm) {
        case 0x07: // svcExitThread
          setHalt(ctx, HaltReason.Exit);
          postOut({
            type: 'thread-log',
            threadId,
            level: 'info',
            message: 'SVC 0x07 ExitThread',
          });
          return;
        case 0x0b: // svcSleepThread
          if (paused || stopRequested) {
            setHalt(ctx, HaltReason.Yield);
          }
          return;
        case 0x27: { // svcOutputDebugString
          const ptr = Number(getReg(ctx, 0));
          const len = Number(getReg(ctx, 1));
          const text = readGuestString(ramBytes, ptr, len);
          postOut({
            type: 'thread-log',
            threadId,
            level: 'info',
            message: `SVC OutputDebugString: ${text}`,
          });
          setReg(ctx, 0, 0n);
          return;
        }
        default:
          postOut({
            type: 'thread-log',
            threadId,
            level: 'info',
            message: `SVC 0x${imm.toString(16).padStart(2, '0')} x0=0x${getReg(ctx, 0).toString(16)}`,
          });
          setReg(ctx, 0, 0n);
      }
    },

    resolve_pc(_pc: bigint): number {
      return 0;
    },

    interpose(ctx: bigint, hookId: number): void {
      if (hookId >= HOOK_IDS.NVN_BASE && hookId < HOOK_IDS.LIBC_BASE) {
        const streamLen = Number(getReg(ctx, 1));
        if (streamLen > 0) {
          postOut({
            type: 'thread-gpu-submit',
            threadId,
            gpuStreamOffset: GPU_CMD_RING_OFFSET,
            gpuStreamLength: streamLen,
          });
        }
        return;
      }
      postOut({
        type: 'thread-log',
        threadId,
        level: 'info',
        message: `Interpose hook 0x${hookId.toString(16)}`,
      });
    },

    mem_read_slow(_ctx: bigint, va: bigint, size: number): bigint {
      const addr = Number(va);
      if (addr < 0 || addr + size > ramBytes.byteLength) {
        return 0n;
      }
      if (size === 1) return BigInt(ramView.getUint8(addr));
      if (size === 2) return BigInt(ramView.getUint16(addr, true));
      if (size === 4) return BigInt(ramView.getUint32(addr, true));
      return ramView.getBigUint64(addr, true);
    },

    mem_write_slow(_ctx: bigint, va: bigint, val: bigint, size: number): void {
      const addr = Number(va);
      if (addr < 0 || addr + size > ramBytes.byteLength) {
        return;
      }
      if (size === 1) ramView.setUint8(addr, Number(val & 0xffn));
      else if (size === 2) ramView.setUint16(addr, Number(val & 0xffffn), true);
      else if (size === 4) ramView.setUint32(addr, Number(val & 0xffffffffn), true);
      else ramView.setBigUint64(addr, val, true);
    },

    mem_read_128(_ctx: bigint, _va: bigint): void {
      // Handled by native WASM v128 helper module when present.
    },

    mem_write_128(_ctx: bigint, _va: bigint): void {
      // Handled by native WASM v128 helper module when present.
    },

    excl_read(ctx: bigint, va: bigint, size: number): bigint {
      const base = Number(ctx);
      const val = (env.mem_read_slow as (c: bigint, v: bigint, s: number) => bigint)(ctx, va, size);
      ramView.setBigUint64(base + CPU_CTX_OFFSETS.EXCL_ADDR, va, true);
      ramView.setBigUint64(base + CPU_CTX_OFFSETS.EXCL_VAL_LO, val, true);
      ramView.setUint32(base + CPU_CTX_OFFSETS.EXCL_STATE, 1, true);
      return val;
    },

    excl_write(ctx: bigint, va: bigint, val: bigint, size: number): number {
      const base = Number(ctx);
      const active = ramView.getUint32(base + CPU_CTX_OFFSETS.EXCL_STATE, true);
      const tracked = ramView.getBigUint64(base + CPU_CTX_OFFSETS.EXCL_ADDR, true);
      ramView.setUint32(base + CPU_CTX_OFFSETS.EXCL_STATE, 0, true);
      if (active === 0 || tracked !== va) {
        return 1;
      }
      (env.mem_write_slow as (c: bigint, v: bigint, x: bigint, s: number) => void)(ctx, va, val, size);
      return 0;
    },

    excl_read_128(_ctx: bigint, _va: bigint): void {
      // Reserved for v128 exclusive monitor bridge.
    },

    excl_write_128(ctx: bigint, va: bigint, lo: bigint, hi: bigint): number {
      const base = Number(ctx);
      const active = ramView.getUint32(base + CPU_CTX_OFFSETS.EXCL_STATE, true);
      const tracked = ramView.getBigUint64(base + CPU_CTX_OFFSETS.EXCL_ADDR, true);
      ramView.setUint32(base + CPU_CTX_OFFSETS.EXCL_STATE, 0, true);
      if (active === 0 || tracked !== va) {
        return 1;
      }
      const addr = Number(va);
      if (addr + 16 <= ramBytes.byteLength) {
        ramView.setBigUint64(addr, lo, true);
        ramView.setBigUint64(addr + 8, hi, true);
      }
      return 0;
    },

    excl_clear(ctx: bigint): void {
      ramView.setUint32(Number(ctx) + CPU_CTX_OFFSETS.EXCL_STATE, 0, true);
    },

    get_cntpct(_ctx: bigint): bigint {
      const elapsedUs = BigInt(Math.floor((performance.now() - WORKER_START_MS) * 1000));
      return (elapsedUs * CNTFRQ_HZ) / 1_000_000n;
    },

    data_cache_op(_ctx: bigint, _va: bigint, _op: number): void {
      // Cache maintenance is coherent in WASM shared memory.
    },

    exception(ctx: bigint, pc: bigint, exc: number): void {
      setHalt(ctx, HaltReason.Break);
      postOut({
        type: 'thread-log',
        threadId,
        level: 'error',
        message: `Guest exception ${exc} at PC 0x${pc.toString(16)}`,
      });
    },

    fallback_block(ctx: bigint, pc: bigint): void {
      setHalt(ctx, HaltReason.Unimpl);
      postOut({
        type: 'thread-log',
        threadId,
        level: 'warn',
        message: `Uncompiled fallback block at PC 0x${pc.toString(16)}`,
      });
    },

    fp_helper(_ctx: bigint, op: number, a: bigint, b: bigint, c: bigint): bigint {
      if (op === FpHelperOp.F32MulAdd || op === FpHelperOp.F64MulAdd) {
        return a + b * c;
      }
      return 0n;
    },

    vec_helper(_ctx: bigint, _op: number, _rd: number, _rn: number, _rm: number, _imm: number): void {
      // Scalar fallback hook for rare NEON helpers.
    },
  };

  return { [WASM_IMPORTS.MODULE]: env };
}

async function startThread(msg: StartThreadMessage): Promise<void> {
  activeThreadId = msg.threadId;
  paused = false;
  stopRequested = false;

  try {
    const imports = createHostImports(msg.threadId, msg.ramMemory, msg.ptMemory);
    const instance = await WebAssembly.instantiate(msg.wasmModule, imports);
    postOut({ type: 'thread-started', threadId: msg.threadId });

    const entryName = msg.entryExport ?? 'entry';
    const fn =
      (instance.exports[entryName] as ((ctx: bigint) => void) | undefined) ??
      (instance.exports.main as ((ctx: bigint) => void) | undefined) ??
      (instance.exports._start as ((ctx: bigint) => void) | undefined);

    if (typeof fn !== 'function') {
      throw new Error(`Module has no callable entry export (${entryName} / main / _start).`);
    }

    fn(msg.ctxOffset);

    const ramView = new DataView(msg.ramMemory.buffer);
    const haltReason = ramView.getUint32(
      Number(msg.ctxOffset) + CPU_CTX_OFFSETS.HALT_REASON,
      true,
    ) as HaltReason;

    postOut({
      type: 'thread-halted',
      threadId: msg.threadId,
      haltReason,
    });
  } catch (err) {
    postOut({
      type: 'thread-error',
      threadId: msg.threadId,
      level: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

self.addEventListener('message', (event: MessageEvent<ThreadWorkerInMessage>) => {
  const msg = event.data;
  if (!msg) {
    return;
  }
  if (msg.type === 'start-thread') {
    void startThread(msg);
  } else if (msg.type === 'pause') {
    paused = true;
  } else if (msg.type === 'resume') {
    paused = false;
  } else if (msg.type === 'stop') {
    stopRequested = true;
    if (activeThreadId >= 0) {
      postOut({
        type: 'thread-halted',
        threadId: activeThreadId,
        haltReason: HaltReason.Exit,
      });
    }
  }
});
