import assert from 'node:assert/strict';
import { detectBrowserFamily } from '../src/runtime/platform_probes.ts';
import test from 'node:test';

import {
  WASM64_SHARED_PROBE_BYTES,
  WASM_BIGINT_PROBE_BYTES,
  WASM_FEATURE_SPECS,
  WASM_JSPI_PROBE_BYTES,
  WASM_JSPI_TAIL_CALL_PROBE_BYTES,
  WASM_SIMD_PROBE_BYTES,
  WASM_VALIDATE_PROBES,
  canSuspendAcrossTailCalls,
  missingRequiredWasmFeatures,
  probeWasmFeatures,
} from '../src/runtime/wasm_feature_probes.ts';

const ALL_MODULES = {
  ...WASM_VALIDATE_PROBES,
  wasm64Shared: WASM64_SHARED_PROBE_BYTES,
  simd128: WASM_SIMD_PROBE_BYTES,
  bigInt: WASM_BIGINT_PROBE_BYTES,
  jspi: WASM_JSPI_PROBE_BYTES,
  jspiTailCall: WASM_JSPI_TAIL_CALL_PROBE_BYTES,
};

test('V8 can suspend after a tail call to another module', async () => {
  assert.equal(await canSuspendAcrossTailCalls(), true);
});

test('every probe module is a small, valid WebAssembly binary in Node 24', () => {
  for (const [id, bytes] of Object.entries(ALL_MODULES)) {
    assert.ok(bytes.length < 96, `${id} probe is ${bytes.length} bytes`);
    let detail = '';
    try {
      new WebAssembly.Module(bytes);
    } catch (err) {
      detail = err.message;
    }
    assert.equal(WebAssembly.validate(bytes), true, `${id} failed to validate: ${detail}`);
  }
});

test('truncated probe modules are rejected, so section sizes are exact', () => {
  for (const [id, bytes] of Object.entries(ALL_MODULES)) {
    assert.equal(WebAssembly.validate(bytes.subarray(0, bytes.length - 1)), false, id);
  }
});

test('feature-specific encodings are load-bearing', () => {
  // memory64: same module with a 32-bit memory and table no longer type-checks
  // because the load address and call_indirect index are i64.
  // Layout: header (8), type (6), function (4), table [4,4,1,0x70,flags,1], memory [5,3,1,flags,1].
  const m64 = new Uint8Array(WASM_VALIDATE_PROBES.memory64);
  const TABLE_FLAGS = 22;
  const MEMORY_FLAGS = 27;
  assert.equal(m64[TABLE_FLAGS], 0x04);
  assert.equal(m64[MEMORY_FLAGS], 0x04);
  m64[TABLE_FLAGS] = 0x00;
  m64[MEMORY_FLAGS] = 0x00;
  assert.equal(WebAssembly.validate(m64), false);

  // multiMemory: the load targets memory 1; with a single memory it is invalid.
  const mm = new Uint8Array(WASM_VALIDATE_PROBES.multiMemory);
  const memSection = 18;
  assert.deepEqual([...mm.subarray(memSection, memSection + 3)], [0x05, 0x05, 0x02]);
  const single = new Uint8Array([
    ...mm.subarray(0, memSection),
    0x05, 0x03, 0x01, 0x00, 0x01,
    ...mm.subarray(memSection + 7),
  ]);
  assert.equal(WebAssembly.validate(single), false);
});

test('probeWasmFeatures reports every required feature as supported on Node 24', () => {
  const results = probeWasmFeatures();
  assert.deepEqual(
    results.map((r) => r.id),
    WASM_FEATURE_SPECS.map((s) => s.id),
  );
  assert.deepEqual(missingRequiredWasmFeatures(results), []);
  const jspi = results.find((r) => r.id === 'jspi');
  assert.equal(jspi.required, false);
  assert.equal(jspi.supported, typeof WebAssembly.Suspending === 'function');
});

test('required features name which binaries use them', () => {
  for (const spec of WASM_FEATURE_SPECS) {
    assert.ok(spec.usedBy.length > 0, spec.id);
    assert.ok(spec.usedBy.every((u) => u === 'core' || u === 'aot'), spec.id);
  }
  const aotOnly = WASM_FEATURE_SPECS.filter((s) => s.usedBy.length === 1 && s.usedBy[0] === 'aot');
  assert.deepEqual(aotOnly.map((s) => s.id).sort(), ['multiMemory', 'tailCall']);
});

test('browser family detection separates iOS, macOS Safari and Firefox', () => {
  const cases = [
    ['ios-webkit', 'Mozilla/5.0 (iPhone; CPU iPhone OS 27_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.3 Mobile/15E148 Safari/604.1', 'iPhone', 5],
    ['ios-webkit', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.3 Safari/605.1.15', 'MacIntel', 5],
    ['ios-webkit', 'Mozilla/5.0 (iPhone; CPU iPhone OS 27_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/143.0 Mobile/15E148 Safari/604.1', 'iPhone', 5],
    ['ios-webkit', 'Mozilla/5.0 (iPhone; CPU iPhone OS 27_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/146.0 Mobile/15E148 Safari/605.1.15', 'iPhone', 5],
    ['mac-safari', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.3 Safari/605.1.15', 'MacIntel', 0],
    ['other', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36', 'MacIntel', 0],
    ['other', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0', 'MacIntel', 0],
    ['firefox', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:146.0) Gecko/20100101 Firefox/146.0', 'MacIntel', 0],
    ['firefox', 'Mozilla/5.0 (X11; Linux x86_64; rv:146.0) Gecko/20100101 Firefox/146.0', 'Linux x86_64', 0],
    ['firefox', 'Mozilla/5.0 (Android 15; Mobile; rv:146.0) Gecko/146.0 Firefox/146.0', 'Linux armv8l', 5],
    ['other', 'Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36', 'Linux armv8l', 5],
  ];
  for (const [expected, userAgent, platform, maxTouchPoints] of cases) {
    assert.equal(detectBrowserFamily({ userAgent, platform, maxTouchPoints }), expected, userAgent);
  }
});
