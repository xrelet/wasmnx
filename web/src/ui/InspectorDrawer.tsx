import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { LoadedModuleInfo, LogEntry, TelemetrySnapshot } from '../runtime/emulator_host';
import { formatByteSize } from './BootOverlay';

export type InspectorTab = 'console' | 'gpu' | 'modules';
type LogFilter = 'ALL' | LogEntry['source'];

const TAB_LIST: readonly { id: InspectorTab; label: string }[] = [
  { id: 'console', label: 'Console' },
  { id: 'gpu', label: 'GPU' },
  { id: 'modules', label: 'Modules' },
];

const LOG_FILTERS: readonly { id: LogFilter; label: string }[] = [
  { id: 'ALL', label: 'All' },
  { id: 'SYS', label: 'SYS' },
  { id: 'SVC', label: 'SVC' },
  { id: 'GPU', label: 'GPU' },
  { id: 'AOT', label: 'AOT' },
  { id: 'HID', label: 'HID' },
  { id: 'DEV', label: 'DEV' },
];

export interface InspectorDrawerProps {
  activeTab: InspectorTab;
  onSelectTab: (tab: InspectorTab) => void;
  telemetry: TelemetrySnapshot;
  logs: readonly LogEntry[];
  modules: readonly LoadedModuleInfo[];
  onToggleDevMode: () => void;
  onToggleDevAutoSendNso: (enabled: boolean) => void;
  onSendDevNsos: () => void;
  onExportDiagnostics: () => string;
  onClearLogs: () => void;
  onOpenCompatGate: () => void;
}

export function InspectorDrawer({
  activeTab,
  onSelectTab,
  telemetry,
  logs,
  modules,
  onToggleDevMode,
  onToggleDevAutoSendNso,
  onSendDevNsos,
  onExportDiagnostics,
  onClearLogs,
  onOpenCompatGate,
}: InspectorDrawerProps) {
  const [logFilter, setLogFilter] = useState<LogFilter>('ALL');
  const [copyStatus, setCopyStatus] = useState<'idle' | 'copied' | 'logged'>('idle');
  const logStreamRef = useRef<HTMLDivElement | null>(null);
  const tabButtonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const copyTimerRef = useRef<number>(0);

  const filteredLogs = useMemo(
    () => (logFilter === 'ALL' ? logs : logs.filter((entry) => entry.source === logFilter)),
    [logs, logFilter],
  );

  useEffect(() => {
    if (activeTab === 'console' && logStreamRef.current) {
      logStreamRef.current.scrollTop = logStreamRef.current.scrollHeight;
    }
  }, [activeTab, filteredLogs]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== 0) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyDiagnostics = async (): Promise<void> => {
    const json = onExportDiagnostics();
    if (copyTimerRef.current !== 0) {
      window.clearTimeout(copyTimerRef.current);
    }
    try {
      await navigator.clipboard.writeText(json);
      setCopyStatus('copied');
    } catch {
      console.info('[WasmNX Diagnostics]\n', json);
      setCopyStatus('logged');
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopyStatus('idle');
      copyTimerRef.current = 0;
    }, 1500);
  };

  const handleTabKeyDown = (event: KeyboardEvent, idx: number): void => {
    if (
      event.key !== 'ArrowLeft' &&
      event.key !== 'ArrowRight' &&
      event.key !== 'Home' &&
      event.key !== 'End'
    ) {
      return;
    }
    event.preventDefault();
    let nextIdx = idx;
    if (event.key === 'ArrowRight') nextIdx = (idx + 1) % TAB_LIST.length;
    else if (event.key === 'ArrowLeft') nextIdx = (idx + TAB_LIST.length - 1) % TAB_LIST.length;
    else if (event.key === 'Home') nextIdx = 0;
    else if (event.key === 'End') nextIdx = TAB_LIST.length - 1;
    const nextTab = TAB_LIST[nextIdx];
    if (nextTab) {
      onSelectTab(nextTab.id);
      tabButtonRefs.current[nextIdx]?.focus();
    }
  };

  const { gpu, gpuBackend, dev } = telemetry;
  const timingEntries = Object.entries(dev.phaseTimingsMs);
  const backendDisplayName = gpuBackend === 'webgl2' ? 'WebGL2 (Limited 2D)' : 'WebGPU';

  return (
    <aside class="inspector" id="inspector-drawer" aria-label="Runtime inspector">
      <div class="tab-bar" role="tablist" aria-label="Inspector panels">
        {TAB_LIST.map((tab, idx) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabButtonRefs.current[idx] = el;
              }}
              type="button"
              role="tab"
              class={`tab ${isActive ? 'is-active' : ''}`.trim()}
              id={`tab-btn-${tab.id}`}
              aria-selected={isActive}
              aria-controls={`panel-${tab.id}`}
              tabIndex={isActive ? 0 : -1}
              onClick={() => onSelectTab(tab.id)}
              onKeyDown={(event) => handleTabKeyDown(event, idx)}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === 'console' && (
        <section
          id="panel-console"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-console"
        >
          <div class="panel-header">
            <div class="filter-group" role="group" aria-label="Log source filter">
              {LOG_FILTERS.map((filter) => (
                <button
                  key={filter.id}
                  type="button"
                  class={`filter-btn ${logFilter === filter.id ? 'is-active' : ''}`.trim()}
                  aria-pressed={logFilter === filter.id}
                  onClick={() => setLogFilter(filter.id)}
                >
                  {filter.label}
                </button>
              ))}
            </div>
            <div class="panel-actions">
              <button
                type="button"
                class="btn-inline"
                id="btn-dev-mode"
                aria-pressed={dev.enabled}
                onClick={onToggleDevMode}
              >
                {dev.enabled ? 'Dev Mode: On' : 'Dev Mode'}
              </button>
              <button
                type="button"
                class="btn-inline"
                id="btn-copy-diag"
                onClick={() => {
                  void handleCopyDiagnostics();
                }}
              >
                {copyStatus === 'copied'
                  ? 'Copied'
                  : copyStatus === 'logged'
                    ? 'Logged'
                    : 'Copy JSON'}
              </button>
              <button
                type="button"
                class="btn-inline"
                id="btn-clear-logs"
                onClick={onClearLogs}
              >
                Clear
              </button>
            </div>
          </div>

          {dev.enabled && (
            <div class="dev-telemetry-bar" id="dev-telemetry-bar">
              <dl class="dev-telemetry-grid">
                <div class="dev-stat">
                  <dt>SVCs</dt>
                  <dd>{dev.svcCount}</dd>
                </div>
                <div class="dev-stat">
                  <dt>NVN</dt>
                  <dd>{dev.interposeCount}</dd>
                </div>
                <div class="dev-stat">
                  <dt>Heap</dt>
                  <dd>{(dev.wasmHeapBytes / (1024 * 1024)).toFixed(0)} MiB</dd>
                </div>
                <div class="dev-stat">
                  <dt>VideoQ</dt>
                  <dd>{dev.videoPending}</dd>
                </div>
              </dl>
              <div class="dev-timings">
                {timingEntries.length > 0
                  ? `Timings: ${timingEntries.map(([k, v]) => `${k}=${v}ms`).join(' · ')}`
                  : 'Timings: waiting for boot'}
              </div>
              <div class="dev-capture-row">
                <button
                  type="button"
                  class="btn-inline"
                  id="btn-dev-send-nso"
                  disabled={dev.nsoUploadBusy}
                  onClick={onSendDevNsos}
                >
                  {dev.nsoUploadBusy
                    ? 'Sending .nso...'
                    : dev.capturedNsoCount > 0
                      ? `Send .nso (${dev.capturedNsoCount})`
                      : 'Send .nso'}
                </button>
                <label class="dev-capture-toggle" htmlFor="chk-dev-autosend-nso">
                  <input
                    type="checkbox"
                    id="chk-dev-autosend-nso"
                    checked={dev.autoSendNsoOnCrash}
                    onChange={(event) => {
                      onToggleDevAutoSendNso((event.currentTarget as HTMLInputElement).checked);
                    }}
                  />
                  <span>Auto-send .nso on crash (local dev)</span>
                </label>
              </div>
              {dev.lastNsoUpload && (
                <div class="dev-timings" id="dev-nso-upload-status">
                  {dev.lastNsoUpload}
                </div>
              )}
            </div>
          )}

          <div class="log-stream" id="log-stream" ref={logStreamRef} aria-live="polite">
            {filteredLogs.length === 0 ? (
              <div class="empty-state">
                {logFilter === 'ALL'
                  ? 'No runtime events yet. Open a game file or launch Home Menu.'
                  : `No ${logFilter} log entries recorded.`}
              </div>
            ) : (
              filteredLogs.map((entry) => (
                <div key={entry.id} class={`log-line level-${entry.level}`}>
                  <span class="log-time">{entry.timestamp}</span>
                  <span class="log-src">{entry.source}</span>
                  <span class="log-msg">{entry.message}</span>
                </div>
              ))
            )}
          </div>
        </section>
      )}

      {activeTab === 'gpu' && (
        <section
          id="panel-gpu"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-gpu"
        >
          <div class="panel-header">
            <span class="panel-summary">
              {gpuBackend === 'webgl2' ? 'NVN to WebGL2 Executor' : 'NVN to WebGPU Executor'}
            </span>
          </div>

          <div class="gpu-backend-bar">
            <div class="gpu-backend-info">
              <span class="gpu-backend-label">Active Backend</span>
              <span
                class={`gpu-backend-value ${
                  gpuBackend === 'webgl2' ? 'is-warn' : gpu.initialized ? 'is-ok' : ''
                }`.trim()}
              >
                {backendDisplayName}
              </span>
              {gpuBackend === 'webgl2' && (
                <p class="gpu-backend-note">
                  Limited to simpler 2D games. Switch to WebGPU for 3D and compute shaders.
                </p>
              )}
            </div>
            <button
              type="button"
              class="btn-inline"
              id="btn-gpu-switch-backend"
              onClick={onOpenCompatGate}
            >
              Switch Backend / Compatibility Check
            </button>
          </div>

          <dl class="kv-grid" id="gpu-stats-grid">
            <div class="kv-row">
              <dt>Backend</dt>
              <dd>{backendDisplayName}</dd>
            </div>
            <div class="kv-row">
              <dt>Adapter</dt>
              <dd>{gpu.adapterDescription}</dd>
            </div>
            <div class="kv-row">
              <dt>Surface Format</dt>
              <dd>{gpu.canvasFormat}</dd>
            </div>
            <div class="kv-row">
              <dt>Compression</dt>
              <dd>
                BC={gpu.supportsBc ? 'HW' : 'SW'}, ASTC={gpu.supportsAstc ? 'HW' : 'SW'}
              </dd>
            </div>
            <div class="kv-row">
              <dt>Frames Presented</dt>
              <dd>{gpu.frameCount}</dd>
            </div>
            <div class="kv-row">
              <dt>Last Stream Packets</dt>
              <dd>{gpu.packetsLastStream}</dd>
            </div>
            <div class="kv-row">
              <dt>Draws (Last Frame)</dt>
              <dd>{gpu.drawsLastFrame}</dd>
            </div>
            <div class="kv-row">
              <dt>Total Draws</dt>
              <dd>{gpu.totalDraws}</dd>
            </div>
            <div class="kv-row">
              <dt>Buffer Pools</dt>
              <dd>{gpu.bufferPools}</dd>
            </div>
            <div class="kv-row">
              <dt>Textures</dt>
              <dd>{gpu.textures}</dd>
            </div>
            <div class="kv-row">
              <dt>Samplers</dt>
              <dd>{gpu.samplers}</dd>
            </div>
            <div class="kv-row">
              <dt>Shader Modules</dt>
              <dd>{gpu.shaders}</dd>
            </div>
            <div class="kv-row">
              <dt>Render Pipelines</dt>
              <dd>{gpu.renderPipelines}</dd>
            </div>
            <div class="kv-row">
              <dt>Compute Pipelines</dt>
              <dd>{gpu.computePipelines}</dd>
            </div>
          </dl>
        </section>
      )}

      {activeTab === 'modules' && (
        <section
          id="panel-modules"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-modules"
        >
          <div class="storage-scroll">
            <div class="module-list">
              {modules.length === 0 ? (
                <div class="empty-state">
                  No NSO or NSP modules loaded yet. Use Open File or drop files on the viewport.
                </div>
              ) : (
                modules.map((mod) => (
                  <article key={`${mod.fileName}-${mod.buildIdHex}`} class="module-card">
                    <div class="module-card-head">
                      <span class="module-name">
                        {mod.fileName} ({mod.format})
                      </span>
                      <span class={`module-status status-${mod.status}`}>
                        {mod.compileMs !== null
                          ? `${mod.status.toUpperCase()} (${mod.compileMs} ms)`
                          : mod.status.toUpperCase()}
                      </span>
                    </div>
                    <div class="module-meta">
                      {mod.buildIdHex} · {formatByteSize(mod.sizeBytes)}
                    </div>
                    <div class="module-detail">{mod.detail}</div>
                  </article>
                ))
              )}
            </div>
          </div>
        </section>
      )}
    </aside>
  );
}
