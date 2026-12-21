import type { GpuBackendKind, TelemetrySnapshot } from '../runtime/emulator_host';
import type { WorkspaceSection } from './ConsoleWorkspace';
import { IconDocked, IconHandheld } from './Icons';

function formatGpuVendorSummary(
  backend: GpuBackendKind,
  adapter: string,
  initialized: boolean,
): string {
  const prefix = backend === 'webgl2' ? 'WebGL2' : 'WebGPU';
  if (!initialized) {
    return `${prefix} (not ready)`;
  }
  const clean = adapter.trim();
  if (!clean || clean === 'uninitialized' || clean === 'Not initialized') {
    return prefix;
  }
  const parts = clean
    .split('/')
    .map((p) => p.trim())
    .filter(Boolean)
    .map((part) => {
      const upper = part.toUpperCase();
      if (
        upper === 'AMD' ||
        upper === 'NVIDIA' ||
        upper === 'INTEL' ||
        upper === 'APPLE' ||
        upper === 'ARM'
      ) {
        return upper;
      }
      if (/^rdna/i.test(part)) return part.toUpperCase();
      return part.charAt(0).toUpperCase() + part.slice(1);
    });
  return `${prefix} · ${parts.join(' ')}`;
}

export interface StatusBarProps {
  telemetry: TelemetrySnapshot;
  diagnosticsOnly: boolean;
  onOpenCompatGate: () => void;
  onToggleOperationMode: () => void;
  onOpenSection: (section: WorkspaceSection) => void;
  onCancelBoot: () => void;
}

export function StatusBar({
  telemetry,
  diagnosticsOnly,
  onOpenCompatGate,
  onToggleOperationMode,
  onOpenSection,
  onCancelBoot,
}: StatusBarProps) {
  const isDocked = telemetry.settings.resolved.operationMode === 'docked';
  const lowEndMode = telemetry.settings.resolved.lowEndMode;
  const showImmersiveCompilePill =
    telemetry.bootProgress.active && telemetry.bootProgress.immersive;

  const gpuStatusText = diagnosticsOnly
    ? 'Diagnostics Only'
    : formatGpuVendorSummary(
        telemetry.gpuBackend,
        telemetry.gpu.adapterDescription,
        telemetry.gpu.initialized,
      );
  const fwStatusText = telemetry.vault.firmwareDisplayVersion
    ? `FW ${telemetry.vault.firmwareDisplayVersion}`
    : telemetry.vault.firmwarePersisted
      ? 'FW Ready'
      : 'No FW';
  const audioStatusText = telemetry.muted
    ? 'Muted'
    : telemetry.audio.running
      ? `${Math.round(telemetry.audio.sampleRate / 1000)} kHz`
      : 'Idle';

  return (
    <footer class="status-strip" aria-label="Emulator status bar">
      <div class="status-left" id="ryu-status-bar">
        <button
          type="button"
          class={`status-seg ${telemetry.gpuBackend === 'webgl2' ? 'is-warn' : ''}`.trim()}
          id="status-backend"
          title="Click to switch graphics backend or run compatibility check"
          onClick={onOpenCompatGate}
        >
          {gpuStatusText}
        </button>
        <span class="status-div" aria-hidden="true" />
        <button
          type="button"
          class="status-seg"
          id="status-opmode"
          title="Click to toggle Docked / Handheld mode"
          onClick={onToggleOperationMode}
        >
          {isDocked ? <IconDocked size={14} /> : <IconHandheld size={14} />}
          <span>{isDocked ? 'Docked' : 'Handheld'}</span>
        </button>
        <span class="status-div" aria-hidden="true" />
        <button
          type="button"
          class={`status-seg ${telemetry.vault.firmwarePersisted ? '' : 'is-muted'}`.trim()}
          id="status-firmware"
          title={
            telemetry.vault.firmwareDisplayTitle
              ? `${telemetry.vault.firmwareDisplayTitle} (click to manage)`
              : 'Firmware 23.6.0 recommended (click to add)'
          }
          onClick={() => onOpenSection('keys')}
        >
          {fwStatusText}
        </button>
        {lowEndMode && (
          <>
            <span class="status-div" aria-hidden="true" />
            <button
              type="button"
              class="status-seg is-accent"
              id="status-lowend"
              title="Low-End Device Mode active (Home Menu & Quick Settings disabled)"
              onClick={() => onOpenSection('settings')}
            >
              Low-End
            </button>
          </>
        )}
        {showImmersiveCompilePill && (
          <>
            <span class="status-div" aria-hidden="true" />
            <div
              class="status-compile-pill"
              id="status-compile-pill"
              role="status"
              aria-live="polite"
              title={telemetry.bootProgress.detail}
            >
              <span class="status-compile-dot" aria-hidden="true" />
              <span class="status-compile-text">
                {`${telemetry.bootProgress.title || 'Launching'} ${Math.max(0, Math.min(100, Math.round(telemetry.bootProgress.percent)))}%`}
              </span>
              <button
                type="button"
                class="status-compile-cancel"
                id="btn-status-cancel-boot"
                aria-label="Cancel launch"
                title="Cancel launch"
                onClick={onCancelBoot}
              >
                ×
              </button>
            </div>
          </>
        )}
      </div>

      <dl class="metric-strip">
        <div class="metric">
          <dt>FPS</dt>
          <dd id="metric-fps">{telemetry.fps}</dd>
        </div>
        <div class="metric">
          <dt>Draws</dt>
          <dd id="metric-draws">{telemetry.gpu.drawsLastFrame}</dd>
        </div>
        <div class="metric">
          <dt>Threads</dt>
          <dd id="metric-threads">{telemetry.activeThreads}</dd>
        </div>
        <div class="metric metric-hide-sm">
          <dt>Audio</dt>
          <dd id="metric-audio">{audioStatusText}</dd>
        </div>
        <div class="metric">
          <dt>Input</dt>
          <dd id="metric-gamepad">
            {telemetry.hid.gamepadConnected ? 'Gamepad' : 'Keyboard'}
          </dd>
        </div>
      </dl>
    </footer>
  );
}
