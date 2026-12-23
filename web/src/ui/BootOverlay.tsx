import { useEffect, useState } from 'preact/hooks';
import type {
  BootModuleStage,
  BootPhase,
  BootProgressState,
} from '../runtime/emulator_host';

const PHASE_LABELS: Record<BootPhase, string> = {
  reading: 'Reading',
  decrypting: 'Loading',
  compiling: 'Compiling',
  instantiating: 'Preparing',
  starting: 'Starting',
};

const STAGE_LABELS: Record<BootModuleStage, string> = {
  queued: 'Queued',
  'cache-check': 'Cache check',
  'loading-compiler': 'Compiler',
  compiling: 'Compiling',
  caching: 'Caching',
  cached: 'Cached',
  instantiating: 'Instantiating',
  ready: 'Ready',
  error: 'Error',
};

export function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${bytes} B`;
}

export interface BootOverlayProps {
  progress: BootProgressState;
  /** Lists every module, for people who use the Inspector. */
  showModules: boolean;
  onCancel: () => void;
}

export function BootOverlay({ progress, showModules, onCancel }: BootOverlayProps) {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!progress.active) {
      setElapsedSec(0);
      return;
    }
    let rafId = 0;
    const startedAt = progress.startedAtMs || performance.now();
    const tick = (): void => {
      const next = Math.max(0, (performance.now() - startedAt) / 1000);
      setElapsedSec(next);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => {
      if (rafId !== 0) {
        cancelAnimationFrame(rafId);
      }
    };
  }, [progress.active, progress.startedAtMs]);

  if (!progress.active) {
    return null;
  }

  const clampedPercent = Math.max(0, Math.min(100, Math.round(progress.percent)));

  return (
    <div class="viewport-overlay" id="boot-overlay" role="status" aria-live="polite">
      <div class="boot-card">
        <div class="boot-head">
          <div class="boot-title-group">
            {progress.iconUrl && (
              <img class="boot-icon" src={progress.iconUrl} alt="" />
            )}
            <div class="boot-title-stack">
              <h2 class="boot-title">{progress.title || 'Booting'}</h2>
              {progress.subtitle && (
                <span class="boot-subtitle">{progress.subtitle}</span>
              )}
            </div>
          </div>
          <span class="boot-elapsed">{elapsedSec.toFixed(1)}s</span>
        </div>

        <div class="boot-phase-row">
          <span class="boot-phase-label">{PHASE_LABELS[progress.phase]}</span>
          <span class="boot-detail">{progress.detail}</span>
          <span class="boot-percent">{clampedPercent}%</span>
        </div>

        <div
          class="progress-track"
          role="progressbar"
          aria-label="Boot progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={clampedPercent}
        >
          <div class="progress-fill" style={{ width: `${clampedPercent}%` }} />
        </div>

        {showModules && progress.modules.length > 0 && (
          <div class="boot-modules-wrap">
            <table class="boot-modules-table">
              <thead>
                <tr>
                  <th scope="col">Module</th>
                  <th scope="col">Size</th>
                  <th scope="col">Stage</th>
                  <th scope="col">Output</th>
                </tr>
              </thead>
              <tbody>
                {progress.modules.map((mod) => {
                  const stageClass =
                    mod.stage === 'cached' || mod.stage === 'ready'
                      ? 'is-done'
                      : mod.stage === 'error'
                        ? 'is-error'
                        : mod.stage === 'queued'
                          ? ''
                          : 'is-active';
                  const outputText =
                    mod.funcCount !== null && mod.elapsedMs !== null
                      ? `${mod.funcCount} funcs · ${mod.elapsedMs} ms`
                      : mod.wasmBytes !== null
                        ? formatByteSize(mod.wasmBytes)
                        : mod.baseVa;
                  return (
                    <tr key={`${mod.name}-${mod.baseVa}`}>
                      <td class="boot-mod-name">{mod.name}</td>
                      <td class="boot-mod-size">{formatByteSize(mod.sizeBytes)}</td>
                      <td class={`boot-mod-stage ${stageClass}`.trim()}>
                        {STAGE_LABELS[mod.stage]}
                      </td>
                      <td class="boot-mod-output">{outputText}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <div class="boot-footer">
          <button type="button" class="btn" id="btn-boot-cancel" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}
