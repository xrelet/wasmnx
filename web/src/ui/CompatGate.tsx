import { useEffect, useState } from 'preact/hooks';
import { formatGpuAdapterLabel } from '../gpu/adapter_label';
import type {
  GpuBackendKind,
  PlatformCapabilities,
} from '../runtime/emulator_host';

export interface CompatGateProps {
  capabilities: PlatformCapabilities;
  activeBackend: GpuBackendKind;
  gpuReady: boolean;
  gpuAdapter: string;
  isFirstLoad: boolean;
  lowEndMode: boolean;
  onToggleLowEndMode: (enabled: boolean) => void;
  switching: boolean;
  switchError: string | null;
  onSelectBackend: (backend: GpuBackendKind) => void;
  onContinueDiagnosticsOnly: () => void;
  onCancel?: () => void;
}

interface CapabilityRow {
  id: string;
  label: string;
  requirement: string;
  statusLabel: 'Supported' | 'Unavailable' | 'Optional';
  tone: 'ok' | 'warn' | 'err';
  detail: string;
}

function buildCapabilityRows(cap: PlatformCapabilities): CapabilityRow[] {
  const sabReady = cap.sharedArrayBuffer && cap.crossOriginIsolated;
  let storageAudioDetail: string;
  if (cap.opfs && cap.audioWorklet) {
    storageAudioDetail =
      'Local OPFS storage for AOT/firmware caches and AudioWorklet output are available.';
  } else if (cap.opfs) {
    storageAudioDetail =
      'Local OPFS storage is available. AudioWorklet is unavailable in this browser.';
  } else if (cap.audioWorklet) {
    storageAudioDetail =
      'AudioWorklet is available. Using IndexedDB fallback for local storage.';
  } else {
    storageAudioDetail =
      'Using IndexedDB fallback for local storage. AudioWorklet is unavailable.';
  }

  return [
    {
      id: 'wasm64',
      label: 'WebAssembly 64-bit (Memory64)',
      requirement: 'Required',
      statusLabel: cap.wasm64 ? 'Supported' : 'Unavailable',
      tone: cap.wasm64 ? 'ok' : 'err',
      detail: 'Required for the 64-bit Switch virtual address space.',
    },
    {
      id: 'sab',
      label: 'SharedArrayBuffer and Cross-Origin Isolation',
      requirement: 'Required',
      statusLabel: sabReady ? 'Supported' : 'Unavailable',
      tone: sabReady ? 'ok' : 'err',
      detail: 'Required for shared guest RAM and the software page table.',
    },
    {
      id: 'simd',
      label: 'WebAssembly SIMD128',
      requirement: 'Required',
      statusLabel: cap.wasmSimd ? 'Supported' : 'Unavailable',
      tone: cap.wasmSimd ? 'ok' : 'err',
      detail: 'Required for AArch64 NEON vector execution.',
    },
    {
      id: 'jspi',
      label: 'WebAssembly JSPI',
      requirement: 'Recommended',
      statusLabel: cap.jspi ? 'Supported' : 'Optional',
      tone: cap.jspi ? 'ok' : 'warn',
      detail: cap.jspi
        ? 'Async guest fibers enabled for multi-threaded Switch titles.'
        : 'Unavailable. Single-thread synchronous fallback will be used.',
    },
    {
      id: 'webgpu',
      label: 'WebGPU',
      requirement: 'Recommended',
      statusLabel: cap.webgpu ? 'Supported' : 'Unavailable',
      tone: cap.webgpu ? 'ok' : cap.webgl2 ? 'warn' : 'err',
      detail: 'Recommended graphics backend for full 2D, 3D, and compute support.',
    },
    {
      id: 'webgl2',
      label: 'WebGL2',
      requirement: 'Fallback',
      statusLabel: cap.webgl2 ? 'Supported' : 'Unavailable',
      tone: cap.webgl2 ? 'ok' : 'warn',
      detail: 'Fallback graphics backend for simpler 2D titles only.',
    },
    {
      id: 'opfs-audio',
      label: 'OPFS and AudioWorklet',
      requirement: 'Optional',
      statusLabel: cap.opfs && cap.audioWorklet ? 'Supported' : 'Optional',
      tone: cap.opfs && cap.audioWorklet ? 'ok' : 'warn',
      detail: storageAudioDetail,
    },
  ];
}

export function CompatGate({
  capabilities,
  activeBackend,
  gpuReady,
  gpuAdapter,
  isFirstLoad,
  lowEndMode,
  onToggleLowEndMode,
  switching,
  switchError,
  onSelectBackend,
  onContinueDiagnosticsOnly,
  onCancel,
}: CompatGateProps) {
  const [showWebGl2OptIn, setShowWebGl2OptIn] = useState<boolean>(
    () => activeBackend === 'webgl2' || Boolean(switchError && capabilities.webgl2),
  );
  const [webgl2Confirmed, setWebgl2Confirmed] = useState<boolean>(
    () => !isFirstLoad && activeBackend === 'webgl2',
  );

  useEffect(() => {
    if (switchError && capabilities.webgl2) {
      setShowWebGl2OptIn(true);
    }
  }, [switchError, capabilities.webgl2]);

  useEffect(() => {
    if (!onCancel) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape' && !switching) {
        onCancel();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onCancel, switching]);

  const rows = buildCapabilityRows(capabilities);
  const sabReady = capabilities.sharedArrayBuffer && capabilities.crossOriginIsolated;
  const missingCore: string[] = [];
  if (!capabilities.wasm64) {
    missingCore.push('WebAssembly 64-bit (Memory64)');
  }
  if (!sabReady) {
    missingCore.push('SharedArrayBuffer with Cross-Origin Isolation');
  }
  if (!capabilities.wasmSimd) {
    missingCore.push('WebAssembly SIMD128');
  }

  const hasWebGpu = capabilities.webgpu;
  const hasWebGl2 = capabilities.webgl2;
  const hasAnyGpu = hasWebGpu || hasWebGl2;

  return (
    <div
      class="compat-backdrop"
      id="compat-gate"
      role={isFirstLoad ? 'region' : 'dialog'}
      aria-modal={isFirstLoad ? undefined : true}
      aria-labelledby="compat-gate-title"
    >
      <div class="compat-card">
        <div class="compat-header">
          <div class="compat-header-copy">
            <h1 class="compat-title" id="compat-gate-title">
              Compatibility Check and Graphics Backend
            </h1>
            <p class="compat-subtitle">
              Check browser support and pick a graphics backend.
            </p>
          </div>
          {!isFirstLoad && onCancel && (
            <button
              type="button"
              class="btn"
              id="btn-compat-close"
              disabled={switching}
              onClick={onCancel}
            >
              Close
            </button>
          )}
        </div>

        {!isFirstLoad && gpuReady && (
          <div class="compat-current-bar">
            <span class="compat-current-label">Active backend</span>
            <span class="compat-current-value" title={gpuAdapter}>
              {activeBackend === 'webgl2' ? 'WebGL2 (Limited 2D)' : 'WebGPU'}
              {formatGpuAdapterLabel(gpuAdapter) ? ` · ${formatGpuAdapterLabel(gpuAdapter)}` : ''}
            </span>
          </div>
        )}

        <ul class="compat-list" aria-label="Browser capability checks">
          {rows.map((row) => (
            <li class="compat-row" key={row.id}>
              <div class="compat-row-main">
                <div class="compat-row-head">
                  <span class="compat-row-name">{row.label}</span>
                  <span class="compat-row-req">{row.requirement}</span>
                </div>
                <p class="compat-row-desc">{row.detail}</p>
              </div>
              <span class={`compat-status is-${row.tone}`}>{row.statusLabel}</span>
            </li>
          ))}
        </ul>

        {missingCore.length > 0 && (
          <div class="compat-callout is-err" role="alert">
            <strong class="compat-callout-title">
              Missing required runtime feature{missingCore.length === 1 ? '' : 's'}
            </strong>
            <p class="compat-callout-body">
              {missingCore.join(', ')}. Use Chrome or Edge 137+ for WebAssembly Memory64 and SIMD128, and serve WasmNX over HTTPS or localhost with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp headers.
            </p>
          </div>
        )}

        {switchError && (
          <div class="compat-callout is-err" role="alert">
            <strong class="compat-callout-title">Graphics backend initialization failed</strong>
            <p class="compat-callout-body">{switchError}</p>
          </div>
        )}

        <section class="compat-decision" aria-label="Graphics backend selection">
          <label class="compat-checkbox-row compat-lowend-row" htmlFor="chk-compat-lowend">
            <input
              type="checkbox"
              id="chk-compat-lowend"
              class="compat-checkbox"
              checked={lowEndMode}
              onChange={(event) => {
                onToggleLowEndMode((event.currentTarget as HTMLInputElement).checked);
              }}
            />
            <span>
              Low-End Device Mode (disables Home Menu and Quick Settings to save RAM)
            </span>
          </label>

          {hasWebGpu ? (
            <div class="compat-branch">
              <div class="compat-primary-row">
                <button
                  type="button"
                  class="btn btn-primary compat-cta"
                  id="btn-compat-webgpu"
                  disabled={switching}
                  onClick={() => onSelectBackend('webgpu')}
                >
                  {switching ? 'Initializing graphics...' : 'Continue with WebGPU'}
                </button>
                <span class="compat-primary-note">
                  Recommended. Full 2D, 3D, and compute shader support.
                </span>
              </div>

              {hasWebGl2 && (
                <div class="compat-optin-block">
                  <button
                    type="button"
                    class="compat-optin-toggle"
                    id="btn-compat-toggle-webgl2"
                    aria-expanded={showWebGl2OptIn}
                    aria-controls="compat-webgl2-panel"
                    onClick={() => setShowWebGl2OptIn((prev) => !prev)}
                  >
                    <span>Use WebGL2 fallback instead</span>
                    <span class="compat-toggle-state">
                      {showWebGl2OptIn ? 'Hide options' : 'Show options'}
                    </span>
                  </button>

                  {showWebGl2OptIn && (
                    <div class="compat-optin-panel" id="compat-webgl2-panel">
                      <p class="compat-warning-text">
                        WebGL2 compatibility is limited to simpler 2D games. Compute shaders, 3D storage-buffer pipelines, and advanced NVN effects require WebGPU.
                      </p>
                      <div class="compat-optin-actions">
                        <button
                          type="button"
                          class="btn"
                          id="btn-compat-webgl2"
                          disabled={switching}
                          onClick={() => onSelectBackend('webgl2')}
                        >
                          {switching ? 'Initializing WebGL2...' : 'Continue with WebGL2 fallback'}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {(switchError || missingCore.length > 0) && (
                <div class="compat-secondary-row">
                  <button
                    type="button"
                    class="btn btn-quiet"
                    id="btn-compat-diagnostics"
                    disabled={switching}
                    onClick={onContinueDiagnosticsOnly}
                  >
                    Continue anyway (diagnostics only)
                  </button>
                </div>
              )}
            </div>
          ) : hasWebGl2 ? (
            <div class="compat-branch">
              <div class="compat-callout is-warn" role="status">
                <strong class="compat-callout-title">
                  WebGPU is unavailable in this browser or driver
                </strong>
                <p class="compat-callout-body">
                  WebGL2 compatibility is limited to simpler 2D games. Compute shaders, 3D storage-buffer pipelines, and advanced NVN effects require WebGPU in Chrome or Edge 137+ with hardware acceleration enabled.
                </p>
              </div>

              <label class="compat-checkbox-row" htmlFor="chk-webgl2-optin">
                <input
                  type="checkbox"
                  id="chk-webgl2-optin"
                  class="compat-checkbox"
                  checked={webgl2Confirmed}
                  onChange={(event) => {
                    setWebgl2Confirmed((event.currentTarget as HTMLInputElement).checked);
                  }}
                />
                <span>
                  I understand WebGL2 compatibility is limited to simpler 2D games
                </span>
              </label>

              <div class="compat-actions-row">
                <button
                  type="button"
                  class="btn btn-primary compat-cta"
                  id="btn-compat-webgl2"
                  disabled={!webgl2Confirmed || switching}
                  onClick={() => onSelectBackend('webgl2')}
                >
                  {switching ? 'Initializing WebGL2...' : 'Continue with WebGL2 fallback'}
                </button>
                {(switchError || missingCore.length > 0) && (
                  <button
                    type="button"
                    class="btn btn-quiet"
                    id="btn-compat-diagnostics"
                    disabled={switching}
                    onClick={onContinueDiagnosticsOnly}
                  >
                    Continue anyway (diagnostics only)
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div class="compat-branch">
              <div class="compat-callout is-err" role="alert">
                <strong class="compat-callout-title">
                  No supported graphics backend detected
                </strong>
                <p class="compat-callout-body">
                  Neither WebGPU nor WebGL2 is available in this browser or GPU driver. Enable hardware acceleration in browser settings, update GPU drivers, or switch to Chrome or Edge 137+.
                </p>
              </div>
              {!hasAnyGpu && (
                <div class="compat-actions-row">
                  <button
                    type="button"
                    class="btn"
                    id="btn-compat-diagnostics"
                    disabled={switching}
                    onClick={onContinueDiagnosticsOnly}
                  >
                    Continue anyway (diagnostics only)
                  </button>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
