import type { ComponentChildren } from 'preact';
import type { EmulatorHost, TelemetrySnapshot } from '../runtime/emulator_host';
import { formatGpuStatusSummary } from '../gpu/adapter_label';
import type { WorkspaceSection } from './ConsoleWorkspace';
import { IconDocked, IconGamepad, IconHandheld, IconKeyboard, IconTouch } from './Icons';
import { useTelemetryValue } from './telemetry_view';

const selectFps = (t: TelemetrySnapshot): number => t.fps;
const selectDraws = (t: TelemetrySnapshot): number => t.gpu.drawsLastFrame;

function describeInput(gamepadConnected: boolean, touchCapable: boolean) {
  if (gamepadConnected) return { label: 'Gamepad', Icon: IconGamepad };
  if (touchCapable) return { label: 'Touch', Icon: IconTouch };
  return { label: 'Keyboard', Icon: IconKeyboard };
}

/** A counter that changes several times a second, kept apart so the rest need not rerender. */
function LiveMetric({
  host,
  label,
  id,
  select,
}: {
  host: EmulatorHost;
  label: string;
  id: string;
  select: (telemetry: TelemetrySnapshot) => number;
}) {
  const value = useTelemetryValue(host, select);
  return (
    <div class="metric">
      <dt>{label}</dt>
      <dd id={id}>{value}</dd>
    </div>
  );
}

export interface StatusBarProps {
  host: EmulatorHost;
  telemetry: TelemetrySnapshot;
  diagnosticsOnly: boolean;
  onOpenCompatGate: () => void;
  onToggleOperationMode: () => void;
  onOpenSection: (section: WorkspaceSection) => void;
  touchCapable: boolean;
  localPlay?: ComponentChildren;
}

export function StatusBar({
  host,
  telemetry,
  diagnosticsOnly,
  onOpenCompatGate,
  onToggleOperationMode,
  onOpenSection,
  touchCapable,
  localPlay,
}: StatusBarProps) {
  const isDocked = telemetry.settings.resolved.operationMode === 'docked';
  const lowEndMode = telemetry.settings.resolved.lowEndMode;
  const showImmersiveCompilePill =
    telemetry.bootProgress.active && telemetry.bootProgress.immersive;

  const gpuStatusText = diagnosticsOnly
    ? 'Diagnostics Only'
    : formatGpuStatusSummary(
        telemetry.gpuBackend,
        telemetry.gpu.adapterDescription,
        telemetry.gpu.initialized,
      );
  const gpuStatusTitle =
    !diagnosticsOnly &&
    telemetry.gpu.initialized &&
    telemetry.gpu.adapterDescription &&
    telemetry.gpu.adapterDescription !== 'uninitialized'
      ? `${telemetry.gpu.adapterDescription} (click to switch graphics backend)`
      : 'Click to switch graphics backend or run compatibility check';
  const { firmwareDisplayVersion, firmwarePersisted } = telemetry.vault;
  let fwStatusText = firmwarePersisted ? 'FW Ready' : 'No FW';
  if (firmwareDisplayVersion) fwStatusText = `FW ${firmwareDisplayVersion}`;
  const input = describeInput(telemetry.hid.gamepadConnected, touchCapable);

  return (
    <footer class="status-strip" aria-label="Emulator status bar">
      <div class="status-left" id="ryu-status-bar">
        <button
          type="button"
          class={`status-seg ${telemetry.gpuBackend === 'webgl2' ? 'is-warn' : ''}`.trim()}
          id="status-backend"
          title={gpuStatusTitle}
          onClick={onOpenCompatGate}
        >
          <span class="status-seg-text">{gpuStatusText}</span>
        </button>
        <span class="status-div" aria-hidden="true" />
        <button
          type="button"
          class="status-seg"
          id="status-opmode"
          title="Click to toggle Docked / Handheld mode"
          aria-label={isDocked ? 'Docked' : 'Handheld'}
          onClick={onToggleOperationMode}
        >
          {isDocked ? <IconDocked size={14} /> : <IconHandheld size={14} />}
          <span class="status-wide">{isDocked ? 'Docked' : 'Handheld'}</span>
        </button>
        <span class="status-div" aria-hidden="true" />
        <button
          type="button"
          class={`status-seg ${telemetry.vault.firmwarePersisted ? '' : 'is-muted'}`.trim()}
          id="status-firmware"
          title={
            telemetry.vault.firmwareDisplayTitle
              ? `Firmware ${telemetry.vault.firmwareDisplayVersion ?? ''} (click to manage)`
              : 'No firmware installed (click to add)'
          }
          onClick={() => onOpenSection('keys')}
        >
          {fwStatusText}
        </button>
        {localPlay && (
          <>
            <span class="status-div" aria-hidden="true" />
            {localPlay}
          </>
        )}
        {lowEndMode && (
          <>
            <span class="status-div" aria-hidden="true" />
            <button
              type="button"
              class="status-seg is-accent"
              id="status-lowend"
              title="Low-End Device Mode is on"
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
              <span class="status-compile-spinner" aria-hidden="true" />
              <span class="status-compile-text">
                {`${telemetry.bootProgress.title || 'Launching'} ${Math.max(0, Math.min(100, Math.round(telemetry.bootProgress.percent)))}%`}
              </span>
            </div>
          </>
        )}
      </div>

      <dl class="metric-strip">
        <LiveMetric host={host} label="FPS" id="metric-fps" select={selectFps} />
        <LiveMetric host={host} label="Draws" id="metric-draws" select={selectDraws} />
        <div class="metric metric-input" title={`Input: ${input.label}`}>
          <dt>Input</dt>
          <dd id="metric-gamepad">
            <input.Icon size={16} />
            <span>{input.label}</span>
          </dd>
        </div>
      </dl>
    </footer>
  );
}
