import { DEFAULT_KEY_BINDINGS, formatPressedButtons } from './input/hid_driver';
import {
  EmulatorHost,
  type LoadedModuleInfo,
  type LogEntry,
  type TelemetrySnapshot,
} from './runtime/emulator_host';

type InspectorTab = 'console' | 'modules' | 'gpu' | 'controls';
type LogFilter = 'ALL' | LogEntry['source'];

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required DOM element: #${id}`);
  }
  return el as T;
}

class WasmNxShell {
  #host: EmulatorHost;
  #activeTab: InspectorTab = 'console';
  #logFilter: LogFilter = 'ALL';
  #drawerOpen = true;
  #lastLogs: readonly LogEntry[] = [];
  #lastModules: readonly LoadedModuleInfo[] = [];

  #workspaceEl = requireEl<HTMLDivElement>('workspace');
  #canvasEl = requireEl<HTMLCanvasElement>('gpu-canvas');
  #dropZoneEl = requireEl<HTMLElement>('drop-zone');
  #emptyOverlayEl = requireEl<HTMLDivElement>('empty-overlay');
  #errorBannerEl = requireEl<HTMLDivElement>('error-banner');
  #errorTextEl = requireEl<HTMLSpanElement>('error-text');
  #loadingBannerEl = requireEl<HTMLDivElement>('loading-banner');
  #loadingTextEl = requireEl<HTMLSpanElement>('loading-text');

  #inputProgramEl = requireEl<HTMLInputElement>('input-program');
  #inputKeysEl = requireEl<HTMLInputElement>('input-keys');
  #btnLoadProgram = requireEl<HTMLButtonElement>('btn-load-program');
  #btnLoadKeys = requireEl<HTMLButtonElement>('btn-load-keys');
  #btnSelfTest = requireEl<HTMLButtonElement>('btn-selftest');
  #btnOverlaySelfTest = requireEl<HTMLButtonElement>('btn-overlay-selftest');
  #btnOverlayAnimated = requireEl<HTMLButtonElement>('btn-overlay-animated');
  #btnPause = requireEl<HTMLButtonElement>('btn-pause');
  #btnReset = requireEl<HTMLButtonElement>('btn-reset');
  #btnToggleDrawer = requireEl<HTMLButtonElement>('btn-toggle-drawer');
  #btnDismissError = requireEl<HTMLButtonElement>('btn-dismiss-error');
  #btnClearLogs = requireEl<HTMLButtonElement>('btn-clear-logs');
  #btnClearCache = requireEl<HTMLButtonElement>('btn-clear-cache');
  #btnGpuStep = requireEl<HTMLButtonElement>('btn-gpu-step');
  #btnGpuLoop = requireEl<HTMLButtonElement>('btn-gpu-loop');

  #capWebGpu = requireEl<HTMLSpanElement>('cap-webgpu');
  #capWasm64 = requireEl<HTMLSpanElement>('cap-wasm64');
  #capSab = requireEl<HTMLSpanElement>('cap-sab');
  #capSimd = requireEl<HTMLSpanElement>('cap-simd');
  #metricMode = requireEl<HTMLElement>('metric-mode');
  #metricFps = requireEl<HTMLElement>('metric-fps');
  #metricDraws = requireEl<HTMLElement>('metric-draws');
  #metricThreads = requireEl<HTMLElement>('metric-threads');
  #metricKeys = requireEl<HTMLElement>('metric-keys');

  #logStreamEl = requireEl<HTMLDivElement>('log-stream');
  #moduleListEl = requireEl<HTMLDivElement>('module-list');
  #aotSummaryEl = requireEl<HTMLSpanElement>('aot-cache-summary');
  #gamepadStatusEl = requireEl<HTMLSpanElement>('gamepad-status');
  #hidLiveEl = requireEl<HTMLDivElement>('hid-live-readout');
  #controlsTbodyEl = requireEl<HTMLTableSectionElement>('controls-tbody');

  #gpuAdapterEl = requireEl<HTMLElement>('gpu-adapter');
  #gpuFormatEl = requireEl<HTMLElement>('gpu-format');
  #gpuCompressionEl = requireEl<HTMLElement>('gpu-compression');
  #gpuFramesEl = requireEl<HTMLElement>('gpu-frames');
  #gpuPacketsEl = requireEl<HTMLElement>('gpu-packets');
  #gpuTotalDrawsEl = requireEl<HTMLElement>('gpu-total-draws');
  #gpuPoolsEl = requireEl<HTMLElement>('gpu-pools');
  #gpuTexturesEl = requireEl<HTMLElement>('gpu-textures');
  #gpuSamplersEl = requireEl<HTMLElement>('gpu-samplers');
  #gpuShadersEl = requireEl<HTMLElement>('gpu-shaders');
  #gpuPipelinesEl = requireEl<HTMLElement>('gpu-pipelines');

  constructor() {
    this.#host = new EmulatorHost(this.#canvasEl);
    this.#renderControlsTable();
    this.#bindEvents();
  }

  async start(): Promise<void> {
    this.#host.subscribeTelemetry((snap) => this.#renderTelemetry(snap));
    this.#host.subscribeLogs((entries) => {
      this.#lastLogs = entries;
      this.#renderLogs();
    });
    this.#host.subscribeModules((modules) => {
      this.#lastModules = modules;
      this.#renderModules();
    });

    await this.#host.initialize();
    this.#renderModules();
  }

  #bindEvents(): void {
    this.#btnLoadProgram.addEventListener('click', () => this.#inputProgramEl.click());
    this.#btnLoadKeys.addEventListener('click', () => this.#inputKeysEl.click());

    this.#inputProgramEl.addEventListener('change', () => {
      const file = this.#inputProgramEl.files?.[0];
      if (file) {
        void this.#host.loadProgramFile(file);
        this.#inputProgramEl.value = '';
      }
    });

    this.#inputKeysEl.addEventListener('change', () => {
      const file = this.#inputKeysEl.files?.[0];
      if (file) {
        void this.#host.loadProdKeys(file);
        this.#inputKeysEl.value = '';
      }
    });

    this.#btnSelfTest.addEventListener('click', () => this.#host.runGpuSelfTest(true));
    this.#btnOverlaySelfTest.addEventListener('click', () => this.#host.runGpuSelfTest(false));
    this.#btnOverlayAnimated.addEventListener('click', () => this.#host.runGpuSelfTest(true));
    this.#btnGpuStep.addEventListener('click', () => this.#host.runGpuSelfTest(false));
    this.#btnGpuLoop.addEventListener('click', () => this.#host.runGpuSelfTest(true));

    this.#btnPause.addEventListener('click', () => this.#host.togglePause());
    this.#btnReset.addEventListener('click', () => this.#host.reset());
    this.#btnToggleDrawer.addEventListener('click', () => this.#setDrawerOpen(!this.#drawerOpen));
    this.#btnDismissError.addEventListener('click', () => {
      this.#errorBannerEl.hidden = true;
    });
    this.#btnClearLogs.addEventListener('click', () => this.#host.clearLogs());
    this.#btnClearCache.addEventListener('click', () => {
      void this.#host.clearAotCache();
    });

    const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('.tab'));
    for (const tabBtn of tabs) {
      tabBtn.addEventListener('click', () => {
        const target = tabBtn.dataset.tab as InspectorTab | undefined;
        if (target) {
          this.#setActiveTab(target);
        }
      });
      tabBtn.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') {
          return;
        }
        event.preventDefault();
        const idx = tabs.indexOf(tabBtn);
        const nextIdx = (idx + (event.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length;
        const nextTab = tabs[nextIdx];
        if (nextTab?.dataset.tab) {
          this.#setActiveTab(nextTab.dataset.tab as InspectorTab);
          nextTab.focus();
        }
      });
    }

    const filters = Array.from(document.querySelectorAll<HTMLButtonElement>('.filter-btn'));
    for (const btn of filters) {
      btn.addEventListener('click', () => {
        const filter = btn.dataset.filter as LogFilter | undefined;
        if (!filter) {
          return;
        }
        this.#logFilter = filter;
        for (const item of filters) {
          item.classList.toggle('is-active', item === btn);
        }
        this.#renderLogs();
      });
    }

    this.#dropZoneEl.addEventListener('dragover', (event) => {
      event.preventDefault();
      this.#dropZoneEl.classList.add('is-dragover');
    });
    this.#dropZoneEl.addEventListener('dragleave', () => {
      this.#dropZoneEl.classList.remove('is-dragover');
    });
    this.#dropZoneEl.addEventListener('drop', (event) => {
      event.preventDefault();
      this.#dropZoneEl.classList.remove('is-dragover');
      const file = event.dataTransfer?.files?.[0];
      if (!file) {
        return;
      }
      if (file.name.toLowerCase().endsWith('.keys')) {
        void this.#host.loadProdKeys(file);
      } else {
        void this.#host.loadProgramFile(file);
      }
    });

    window.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && this.#drawerOpen && window.innerWidth < 1120) {
        this.#setDrawerOpen(false);
      }
    });
  }

  #setDrawerOpen(open: boolean): void {
    this.#drawerOpen = open;
    this.#workspaceEl.classList.toggle('drawer-collapsed', !open);
    this.#btnToggleDrawer.setAttribute('aria-expanded', String(open));
    this.#btnToggleDrawer.textContent = open ? 'Hide Inspector' : 'Show Inspector';
  }

  #setActiveTab(tab: InspectorTab): void {
    this.#activeTab = tab;
    const allTabs: InspectorTab[] = ['console', 'modules', 'gpu', 'controls'];
    for (const id of allTabs) {
      const btn = document.getElementById(`tab-btn-${id}`);
      const panel = document.getElementById(`panel-${id}`);
      const active = id === tab;
      if (btn) {
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', String(active));
      }
      if (panel) {
        panel.hidden = !active;
        panel.classList.toggle('is-active', active);
      }
    }
  }

  #setCapabilityBadge(el: HTMLSpanElement, label: string, status: 'ok' | 'warn' | 'err', text: string): void {
    el.textContent = `${label}: ${text}`;
    el.className = `cap-item is-${status}`;
  }

  #renderTelemetry(snap: TelemetrySnapshot): void {
    const cap = snap.capabilities;
    this.#setCapabilityBadge(
      this.#capWebGpu,
      'WebGPU',
      snap.gpu.initialized ? 'ok' : cap.webgpu ? 'warn' : 'err',
      snap.gpu.initialized ? 'Ready' : cap.webgpu ? 'Init failed' : 'Unavailable',
    );
    this.#setCapabilityBadge(
      this.#capWasm64,
      'WASM64',
      cap.wasm64 ? 'ok' : 'warn',
      cap.wasm64 ? 'i64 Shared' : '32-bit Fallback',
    );
    this.#setCapabilityBadge(
      this.#capSab,
      'SAB',
      cap.sharedArrayBuffer && cap.crossOriginIsolated ? 'ok' : 'err',
      cap.sharedArrayBuffer && cap.crossOriginIsolated ? 'Isolated' : 'Missing COOP/COEP',
    );
    this.#setCapabilityBadge(
      this.#capSimd,
      'SIMD',
      cap.wasmSimd ? 'ok' : 'warn',
      cap.wasmSimd ? 'v128' : 'Unavailable',
    );

    const modeLabels: Record<TelemetrySnapshot['runMode'], string> = {
      idle: 'Idle',
      'self-test-static': 'Self-Test (1 frame)',
      'self-test-loop': 'Self-Test (Loop)',
      guest: 'Running Guest',
    };
    this.#metricMode.textContent = snap.paused ? `${modeLabels[snap.runMode]} (Paused)` : modeLabels[snap.runMode];
    this.#metricFps.textContent = String(snap.fps);
    this.#metricDraws.textContent = String(snap.gpu.drawsLastFrame);
    this.#metricThreads.textContent = String(snap.activeThreads);
    this.#metricKeys.textContent =
      snap.keysLoadedCount > 0 ? `${snap.keysLoadedCount} keys` : 'Not loaded';

    const active = snap.runMode !== 'idle';
    this.#emptyOverlayEl.hidden = active || snap.gpu.frameCount > 0;
    this.#btnPause.disabled = !active;
    this.#btnReset.disabled = !active && snap.gpu.frameCount === 0;
    this.#btnPause.textContent = snap.paused ? 'Resume' : 'Pause';

    if (snap.loadingMessage) {
      this.#loadingTextEl.textContent = snap.loadingMessage;
      this.#loadingBannerEl.hidden = false;
    } else {
      this.#loadingBannerEl.hidden = true;
    }

    if (snap.errorMessage) {
      this.#errorTextEl.textContent = snap.errorMessage;
      this.#errorBannerEl.hidden = false;
    } else {
      this.#errorBannerEl.hidden = true;
    }

    this.#aotSummaryEl.textContent = `AOT Cache (${snap.aotBackend.toUpperCase()}): ${snap.aotCachedCount} stored`;

    this.#gpuAdapterEl.textContent = snap.gpu.adapterDescription;
    this.#gpuFormatEl.textContent = snap.gpu.canvasFormat;
    this.#gpuCompressionEl.textContent = `BC=${snap.gpu.supportsBc ? 'HW' : 'SW'}, ASTC=${
      snap.gpu.supportsAstc ? 'HW' : 'SW'
    }`;
    this.#gpuFramesEl.textContent = String(snap.gpu.frameCount);
    this.#gpuPacketsEl.textContent = String(snap.gpu.packetsLastStream);
    this.#gpuTotalDrawsEl.textContent = String(snap.gpu.totalDraws);
    this.#gpuPoolsEl.textContent = String(snap.gpu.bufferPools);
    this.#gpuTexturesEl.textContent = String(snap.gpu.textures);
    this.#gpuSamplersEl.textContent = String(snap.gpu.samplers);
    this.#gpuShadersEl.textContent = String(snap.gpu.shaders);
    this.#gpuPipelinesEl.textContent = String(snap.gpu.renderPipelines);

    this.#gamepadStatusEl.textContent = snap.hid.gamepadConnected
      ? `Gamepad: ${snap.hid.gamepadName}`
      : 'Gamepad: None detected';
    const pressed = formatPressedButtons(snap.hid.buttons);
    this.#hidLiveEl.textContent = `Active buttons: ${
      pressed.length > 0 ? pressed.join(', ') : 'None'
    } | L=(${snap.hid.stickLX}, ${snap.hid.stickLY})`;

    void this.#activeTab;
  }

  #renderLogs(): void {
    const filtered =
      this.#logFilter === 'ALL'
        ? this.#lastLogs
        : this.#lastLogs.filter((entry) => entry.source === this.#logFilter);

    this.#logStreamEl.replaceChildren();
    if (filtered.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent =
        this.#logFilter === 'ALL'
          ? 'No runtime events yet. Load an NSO or run the WebGPU self-test.'
          : `No ${this.#logFilter} log entries recorded.`;
      this.#logStreamEl.appendChild(empty);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const entry of filtered) {
      const row = document.createElement('div');
      row.className = `log-line level-${entry.level}`;

      const ts = document.createElement('span');
      ts.className = 'log-time';
      ts.textContent = entry.timestamp;

      const src = document.createElement('span');
      src.className = 'log-src';
      src.textContent = entry.source;

      const msg = document.createElement('span');
      msg.className = 'log-msg';
      msg.textContent = entry.message;

      row.append(ts, src, msg);
      fragment.appendChild(row);
    }
    this.#logStreamEl.appendChild(fragment);
    this.#logStreamEl.scrollTop = this.#logStreamEl.scrollHeight;
  }

  #renderModules(): void {
    this.#moduleListEl.replaceChildren();
    if (this.#lastModules.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent =
        'No NSO or NSP modules loaded yet. Use Load NSO / NSP or drop a file on the viewport.';
      this.#moduleListEl.appendChild(empty);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const mod of this.#lastModules) {
      const card = document.createElement('article');
      card.className = 'module-card';

      const head = document.createElement('div');
      head.className = 'module-card-head';

      const name = document.createElement('span');
      name.className = 'module-name';
      name.textContent = `${mod.fileName} (${mod.format})`;

      const status = document.createElement('span');
      status.className = `module-status status-${mod.status}`;
      status.textContent =
        mod.compileMs !== null ? `${mod.status.toUpperCase()} (${mod.compileMs} ms)` : mod.status.toUpperCase();

      head.append(name, status);

      const meta = document.createElement('div');
      meta.className = 'module-meta';
      meta.textContent = `Build-ID: ${mod.buildIdHex} | ${(mod.sizeBytes / 1024).toFixed(1)} KiB`;

      const detail = document.createElement('div');
      detail.className = 'module-detail';
      detail.textContent = mod.detail;

      card.append(head, meta, detail);
      fragment.appendChild(card);
    }
    this.#moduleListEl.appendChild(fragment);
  }

  #renderControlsTable(): void {
    const seen = new Set<string>();
    const fragment = document.createDocumentFragment();
    for (const binding of DEFAULT_KEY_BINDINGS) {
      if (seen.has(binding.action)) {
        continue;
      }
      seen.add(binding.action);
      const tr = document.createElement('tr');
      const keyCell = document.createElement('td');
      keyCell.textContent = binding.label;
      const actionCell = document.createElement('td');
      actionCell.textContent = binding.action;
      tr.append(keyCell, actionCell);
      fragment.appendChild(tr);
    }
    this.#controlsTbodyEl.replaceChildren(fragment);
  }
}

const shell = new WasmNxShell();
void shell.start();
