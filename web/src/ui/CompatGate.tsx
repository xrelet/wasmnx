import { useEffect, useState } from 'preact/hooks';
import { formatGpuAdapterLabel } from '../gpu/adapter_label';
import type {
  GpuBackendKind,
  PlatformCapabilities,
} from '../runtime/emulator_host';
import {
  probeWebGpuAdapter,
  WEBGPU_FEATURES_OF_INTEREST,
  type BrowserFamily,
  type WebGpuAdapterReport,
} from '../runtime/platform_probes';
import type { WasmFeatureResult } from '../runtime/wasm_feature_probes';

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

type Tone = 'ok' | 'warn' | 'err' | 'muted';

interface CapabilityRow {
  id: string;
  label: string;
  requirement: string;
  statusLabel: string;
  tone: Tone;
  detail: string;
}

interface CapabilityGroup {
  id: string;
  title: string;
  rows: CapabilityRow[];
}

const FEATURE_LABELS: Record<string, string> = {
  'texture-compression-bc': 'BC textures',
  'texture-compression-astc': 'ASTC textures',
  'texture-compression-etc2': 'ETC2 textures',
  'float32-filterable': 'float32 filtering',
  'float32-blendable': 'float32 blending',
  'depth32float-stencil8': 'depth32 stencil8',
  'rg11b10ufloat-renderable': 'RG11B10 render targets',
  'depth-clip-control': 'depth clip control',
  'shader-f16': 'f16 shaders',
};

function usageLabel(feature: WasmFeatureResult): string {
  const core = feature.usedBy.includes('core');
  const aot = feature.usedBy.includes('aot');
  const where = core && aot ? 'core and recompiled code' : aot ? 'recompiled code' : 'emulator core';
  return `${feature.required ? 'Required' : 'Recommended'} · ${where}`;
}

// Safari setup paths. Memory64 and relaxed SIMD shipped in Safari 27.3 (iOS 27.3
// and macOS); JSPI shipped in Safari 27.0. Flag names are not spelled out
// because they change between releases.
const IOS_FLAGS_PATH = 'Settings > Apps > Safari > Advanced > Feature Flags';
const MAC_FLAGS_STEPS =
  'turn on Show features for web developers in Safari > Settings > Advanced, then the WebAssembly flags in Develop > Feature Flags';

function safariMemory64Advice(browser: BrowserFamily): string | null {
  if (browser === 'ios-webkit') {
    return `Safari adds Memory64 in iOS 27.3. Update iOS. If it is still missing, turn on the WebAssembly flags in ${IOS_FLAGS_PATH}.`;
  }
  if (browser === 'mac-safari') {
    return `Safari adds Memory64 in Safari 27.3. Update Safari. If it is still missing, ${MAC_FLAGS_STEPS}.`;
  }
  return null;
}

function wasmRow(feature: WasmFeatureResult, browser: BrowserFamily): CapabilityRow {
  let statusLabel = 'Available';
  let tone: Tone = 'ok';
  if (!feature.supported) {
    statusLabel = feature.required ? 'Missing' : 'Not available';
    tone = feature.required ? 'err' : 'warn';
  }
  let detail = feature.purpose;
  if (feature.id === 'memory64' && !feature.supported) {
    detail = safariMemory64Advice(browser) ?? detail;
  }
  if (feature.id === 'jspi' && !feature.supported) {
    const release =
      browser === 'ios-webkit' ? 'iOS 27' : browser === 'mac-safari' ? 'Safari 27' : null;
    detail = release
      ? `Safari adds JSPI in ${release}. Until then guest threads run in synchronous fallback mode.`
      : 'Not available, so guest threads run in synchronous fallback mode.';
  }
  return { id: `wasm-${feature.id}`, label: feature.label, requirement: usageLabel(feature), statusLabel, tone, detail };
}

function availability(ok: boolean, missingTone: Tone = 'muted'): Pick<CapabilityRow, 'statusLabel' | 'tone'> {
  return ok ? { statusLabel: 'Available', tone: 'ok' } : { statusLabel: 'Not available', tone: missingTone };
}

function describeAdapter(report: WebGpuAdapterReport): CapabilityRow[] {
  const present = WEBGPU_FEATURES_OF_INTEREST.filter((f) => report.features[f]);
  const absent = WEBGPU_FEATURES_OF_INTEREST.filter((f) => !report.features[f]);
  const limits = report.limits;
  const limitParts = [
    limits.maxStorageBuffersPerShaderStage !== undefined
      ? `${limits.maxStorageBuffersPerShaderStage} storage buffers per stage`
      : null,
    limits.maxBindGroups !== undefined ? `${limits.maxBindGroups} bind groups` : null,
    limits.maxColorAttachments !== undefined ? `${limits.maxColorAttachments} color attachments` : null,
    limits.maxVertexBuffers !== undefined ? `${limits.maxVertexBuffers} vertex buffers` : null,
    limits.maxTextureDimension2D !== undefined ? `${limits.maxTextureDimension2D} px textures` : null,
  ].filter((p): p is string => p !== null);
  const label = (f: string): string => FEATURE_LABELS[f] ?? f;
  const rows: CapabilityRow[] = [
    {
      id: 'webgpu-features',
      label: 'Adapter features',
      requirement: 'Optional',
      statusLabel: `${present.length} of ${WEBGPU_FEATURES_OF_INTEREST.length}`,
      tone: absent.length === 0 ? 'ok' : 'muted',
      detail:
        (present.length > 0 ? `Has ${present.map(label).join(', ')}.` : 'None of the optional features.') +
        (absent.length > 0 ? ` Missing ${absent.map(label).join(', ')}, emulated in shaders where possible.` : ''),
    },
    {
      id: 'webgpu-limits',
      label: 'Adapter limits',
      requirement: 'Informational',
      statusLabel: report.isFallbackAdapter ? 'Software' : 'Hardware',
      tone: report.isFallbackAdapter ? 'warn' : 'ok',
      detail: report.isFallbackAdapter
        ? `Software fallback adapter. Enable hardware acceleration for playable speed. ${limitParts.join(', ')}.`
        : `${limitParts.join(', ')}.`,
    },
  ];
  return rows;
}

function buildCapabilityGroups(
  cap: PlatformCapabilities,
  adapter: WebGpuAdapterReport | null,
): CapabilityGroup[] {
  const sabReady = cap.sharedArrayBuffer && cap.crossOriginIsolated;
  const p = cap.platform;
  const lowMemory = p.deviceMemoryGiB !== null && p.deviceMemoryGiB <= 4;

  const graphics: CapabilityRow[] = [
    {
      id: 'webgpu',
      label: 'WebGPU',
      requirement: 'Recommended',
      ...availability(cap.webgpu, cap.webgl2 ? 'warn' : 'err'),
      detail: 'Graphics backend with full 2D, 3D and compute support.',
    },
    ...(adapter ? describeAdapter(adapter) : []),
    {
      id: 'webgl2',
      label: 'WebGL2',
      requirement: 'Fallback',
      ...availability(cap.webgl2, 'warn'),
      detail: 'Fallback graphics backend for simpler 2D titles.',
    },
  ];

  const device: CapabilityRow[] = [
    {
      id: 'opfs',
      label: 'Origin private file system',
      requirement: 'Optional',
      ...(cap.opfs
        ? availability(true)
        : { statusLabel: 'IndexedDB', tone: 'muted' as Tone }),
      detail: 'Local storage for firmware, saves and the AOT cache.',
    },
    {
      id: 'audio-worklet',
      label: 'AudioWorklet',
      requirement: 'Optional',
      ...availability(cap.audioWorklet, 'warn'),
      detail: 'Low-latency audio output.',
    },
    {
      id: 'webcodecs',
      label: 'WebCodecs',
      requirement: 'Optional',
      ...availability(p.webCodecs, 'warn'),
      detail: 'Hardware video decoding for in-game movies.',
    },
    {
      id: 'gamepad',
      label: 'Gamepad API',
      requirement: 'Optional',
      ...availability(p.gamepad),
      detail: 'Physical controllers. Keyboard and touch controls work without it.',
    },
    {
      id: 'fullscreen',
      label: 'Fullscreen',
      requirement: 'Optional',
      statusLabel: p.fullscreen === 'none' ? 'Not available' : p.fullscreen === 'webkit' ? 'Prefixed' : 'Available',
      tone: p.fullscreen === 'none' ? 'muted' : 'ok',
      detail:
        p.fullscreen === 'none'
          ? 'Play mode fills the browser window instead. Add WasmNX to the home screen to hide the browser bars.'
          : 'Play mode can take over the whole screen.',
    },
    {
      id: 'orientation',
      label: 'Orientation lock',
      requirement: 'Optional',
      ...availability(p.orientationLock),
      detail: 'Keeps phones in landscape while playing fullscreen.',
    },
    {
      id: 'wake-lock',
      label: 'Screen Wake Lock',
      requirement: 'Optional',
      ...availability(p.wakeLock),
      detail: 'Keeps the display on while a game runs.',
    },
    {
      id: 'webrtc',
      label: 'WebRTC',
      requirement: 'Optional',
      ...availability(p.webRtc),
      detail: 'Peer-to-peer data channels between browsers.',
    },
    {
      id: 'cpu',
      label: 'CPU threads',
      requirement: 'Informational',
      statusLabel: p.hardwareConcurrency !== null ? String(p.hardwareConcurrency) : 'Unknown',
      tone: p.hardwareConcurrency !== null && p.hardwareConcurrency < 4 ? 'warn' : 'ok',
      detail: 'Guest CPU cores and the recompiler run on worker threads.',
    },
    {
      id: 'memory',
      label: 'Device memory',
      requirement: 'Informational',
      statusLabel:
        p.deviceMemoryGiB === null ? 'Not reported' : `${p.deviceMemoryGiB >= 8 ? '8+ ' : `${p.deviceMemoryGiB} `}GiB`,
      tone: p.deviceMemoryGiB === null ? 'muted' : lowMemory ? 'warn' : 'ok',
      detail: lowMemory
        ? 'Low-End Device Mode below frees memory by skipping the Home Menu.'
        : 'Large titles need several GiB of RAM.',
    },
  ];

  return [
    {
      id: 'wasm',
      title: 'WebAssembly engine',
      rows: [
        ...cap.wasmFeatures.map((feature) => wasmRow(feature, p.browser)),
        {
          id: 'sab',
          label: 'Cross-origin isolation',
          requirement: 'Required · page setup',
          ...(sabReady
            ? availability(true)
            : { statusLabel: 'Missing', tone: 'err' as Tone }),
          detail: 'SharedArrayBuffer for shared guest RAM and the page table.',
        },
      ],
    },
    { id: 'graphics', title: 'Graphics', rows: graphics },
    { id: 'device', title: 'Device and browser', rows: device },
  ];
}

function groupSummary(group: CapabilityGroup): { text: string; tone: Tone } {
  const errors = group.rows.filter((r) => r.tone === 'err').length;
  const warnings = group.rows.filter((r) => r.tone === 'warn').length;
  if (errors > 0) {
    return { text: `${errors} missing`, tone: 'err' };
  }
  if (warnings > 0) {
    return { text: `${warnings} to check`, tone: 'warn' };
  }
  return { text: 'All good', tone: 'ok' };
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
  const [adapterReport, setAdapterReport] = useState<WebGpuAdapterReport | null>(null);

  useEffect(() => {
    if (switchError && capabilities.webgl2) {
      setShowWebGl2OptIn(true);
    }
  }, [switchError, capabilities.webgl2]);

  useEffect(() => {
    if (!capabilities.webgpu) {
      return;
    }
    let cancelled = false;
    void probeWebGpuAdapter().then((report) => {
      if (!cancelled) {
        setAdapterReport(report);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [capabilities.webgpu]);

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

  const groups = buildCapabilityGroups(capabilities, adapterReport);
  const sabReady = capabilities.sharedArrayBuffer && capabilities.crossOriginIsolated;
  const missingCore: string[] = capabilities.wasmFeatures
    .filter((f) => f.required && !f.supported)
    .map((f) => f.label);
  if (!sabReady) {
    missingCore.push('cross-origin isolation (SharedArrayBuffer)');
  }
  const requiredTotal = capabilities.wasmFeatures.filter((f) => f.required).length + 1;
  const browser = capabilities.platform.browser;
  const memory64Missing = capabilities.wasmFeatures.some((f) => f.id === 'memory64' && !f.supported);
  const wasmMissing = missingCore.length > (sabReady ? 0 : 1);
  let browserAdvice = 'Chrome or Edge 137 or later supports every required feature.';
  if (browser === 'ios-webkit') {
    browserAdvice = memory64Missing
      ? `On iPhone and iPad, update to iOS 27.3 or later. If Memory64 is still missing, turn on the WebAssembly flags in ${IOS_FLAGS_PATH}.`
      : 'On iPhone and iPad, update to the latest iOS.';
  } else if (browser === 'mac-safari') {
    browserAdvice = memory64Missing
      ? `Update to Safari 27.3 or later. If Memory64 is still missing, ${MAC_FLAGS_STEPS}.`
      : 'Update Safari to the latest release, or use Chrome or Edge 137 or later.';
  }
  const isolationAdvice = sabReady
    ? ''
    : ' Serve WasmNX over HTTPS or localhost with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp headers.';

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
              {missingCore.length === 0
                ? `All ${requiredTotal} required runtime features are available. Pick a graphics backend.`
                : 'This browser is missing runtime features the emulator needs.'}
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

        {missingCore.length > 0 && (
          <div class="compat-callout is-err" role="alert">
            <strong class="compat-callout-title">
              Missing required runtime feature{missingCore.length === 1 ? '' : 's'}
            </strong>
            <p class="compat-callout-body">
              {missingCore.join(', ')}.{wasmMissing ? ` ${browserAdvice}` : ''}
              {isolationAdvice}
            </p>
          </div>
        )}

        {missingCore.length === 0 && browser === 'firefox' && (
          <div class="compat-callout is-warn" role="note">
            <strong class="compat-callout-title">Firefox runs WasmNX with limits</strong>
            <p class="compat-callout-body">
              Performance and compatibility are lower than in Chromium-based browsers. Chrome or Edge
              gives the best experience.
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

        <div class="compat-groups">
          {groups.map((group) => {
            const summary = groupSummary(group);
            return (
              <details
                class="compat-group"
                key={group.id}
                open={summary.tone === 'err' || summary.tone === 'warn'}
              >
                <summary class="compat-group-head">
                  <span class="compat-group-title">{group.title}</span>
                  <span class={`compat-group-count is-${summary.tone}`}>{summary.text}</span>
                </summary>
                <ul class="compat-list" aria-label={`${group.title} checks`}>
                  {group.rows.map((row) => (
                    <li class="compat-row" key={row.id}>
                      <div class="compat-row-main">
                        <span class="compat-row-name">{row.label}</span>
                        <span class="compat-row-req">{row.requirement}</span>
                        <p class="compat-row-desc">{row.detail}</p>
                      </div>
                      <span class={`compat-status is-${row.tone}`}>{row.statusLabel}</span>
                    </li>
                  ))}
                </ul>
              </details>
            );
          })}
        </div>
      </div>
    </div>
  );
}
