import type { ComponentChildren, JSX, RefObject } from 'preact';
import type { BootProgressState, FatalErrorState } from '../runtime/emulator_host';
import { BootOverlay } from './BootOverlay';
import type { PlayMode } from './useViewportControls';

export interface ViewportStageProps {
  dropZoneRef: RefObject<HTMLDivElement>;
  viewportFrameRef: RefObject<HTMLElement>;
  canvasRef: RefObject<HTMLCanvasElement>;
  canvasKey: string;
  gpuCapLabel: string;
  dragOver: boolean;
  showInit: boolean;
  initDetail: string;
  initPercent: number;
  bootProgress: BootProgressState;
  fatalError: FatalErrorState | null;
  errorText: string | null;
  onDragOver: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  onDragLeave: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  onDrop: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  onCanvasPointer: (
    event: JSX.TargetedPointerEvent<HTMLCanvasElement>,
    active: boolean,
  ) => void;
  onCancelBoot: () => void;
  showBootModules: boolean;
  onDismissFatal: () => void;
  onViewErrorLogs: () => void;
  onDismissError: () => void;
  playMode: PlayMode;
  touchControls: boolean;
  /** Rendered inside the viewport frame so it stays visible in fullscreen. */
  frameOverlay?: ComponentChildren;
  children?: ComponentChildren;
}

export function ViewportStage({
  dropZoneRef,
  viewportFrameRef,
  canvasRef,
  canvasKey,
  gpuCapLabel,
  dragOver,
  showInit,
  initDetail,
  initPercent,
  bootProgress,
  fatalError,
  errorText,
  onDragOver,
  onDragLeave,
  onDrop,
  onCanvasPointer,
  onCancelBoot,
  showBootModules,
  onDismissFatal,
  onViewErrorLogs,
  onDismissError,
  playMode,
  touchControls,
  frameOverlay,
  children,
}: ViewportStageProps) {
  const showBlockingBootOverlay = bootProgress.active && !bootProgress.immersive;
  const hasOverlay = showBlockingBootOverlay || showInit || Boolean(fatalError);
  const playing = playMode !== 'off';
  const frameClass = [
    'viewport-frame',
    hasOverlay ? 'has-overlay' : '',
    playing ? 'is-playing' : '',
    playing && touchControls ? 'has-touch-controls' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      ref={dropZoneRef}
      class={`stage-body ${dragOver ? 'is-dragover' : ''}`.trim()}
      id="drop-zone"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <div class="viewport-stage">
        <div class={`viewport-measure ${playing ? 'is-playing' : ''}`.trim()}>
          <section
            ref={viewportFrameRef}
            class={frameClass}
            aria-label={`Nintendo Switch ${gpuCapLabel} viewport`}
          >
            <canvas
              key={canvasKey}
              ref={canvasRef}
              id="gpu-canvas"
              width={1280}
              height={720}
              style={{ touchAction: 'none' }}
              onPointerDown={(event) => {
                if (event.button !== 0 && event.pointerType === 'mouse') return;
                // A mouse that already belongs to the game has no pointer to capture.
                if (!document.pointerLockElement) {
                  event.currentTarget.setPointerCapture?.(event.pointerId);
                }
                onCanvasPointer(event, true);
              }}
              onPointerMove={(event) => {
                if (event.buttons === 0 && event.pointerType === 'mouse') return;
                onCanvasPointer(event, true);
              }}
              onPointerUp={(event) => {
                onCanvasPointer(event, false);
              }}
              onPointerCancel={(event) => {
                onCanvasPointer(event, false);
              }}
              onLostPointerCapture={(event) => {
                onCanvasPointer(event, false);
              }}
            />

            {frameOverlay}

            {showInit && (
              <div class="viewport-overlay" id="init-overlay" role="status" aria-live="polite">
                <div class="init-card">
                  <div class="init-head">
                    <span class="init-spinner" aria-hidden="true" />
                    <div class="init-copy">
                      <h2 class="init-title">Initializing WasmNX</h2>
                      <p class="init-detail">{initDetail}</p>
                    </div>
                    <span class="boot-percent">{initPercent}%</span>
                  </div>
                  <div
                    class="progress-track"
                    role="progressbar"
                    aria-label="Initialization progress"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={initPercent}
                  >
                    <div class="progress-fill" style={{ width: `${initPercent}%` }} />
                  </div>
                </div>
              </div>
            )}

            {showBlockingBootOverlay && (
              <BootOverlay
                progress={bootProgress}
                showModules={showBootModules}
                onCancel={onCancelBoot}
              />
            )}

            {fatalError && (
              <div
                class="fatal-screen"
                id="fatal-error-screen"
                role="alertdialog"
                aria-labelledby="fatal-error-heading"
              >
                <div class="fatal-screen-inner">
                  <div class="fatal-header">
                    <h2 class="fatal-title" id="fatal-error-heading">
                      The console stopped because of an error.
                    </h2>
                    <div class="fatal-code mono-val" id="fatal-error-code">
                      Error Code: {fatalError.codeText} ({fatalError.rawHex})
                    </div>
                  </div>
                  <dl class="fatal-meta mono-val">
                    <div>
                      <dt>Program</dt>
                      <dd>
                        {fatalError.programId} ({fatalError.processName})
                      </dd>
                    </div>
                    <div>
                      <dt>Firmware</dt>
                      <dd>
                        {fatalError.firmwareVersion
                          ? `${fatalError.firmwareVersion} (WasmNX)`
                          : 'WasmNX'}
                      </dd>
                    </div>
                    <div>
                      <dt>Result</dt>
                      <dd>
                        Module {fatalError.module}, Description {fatalError.description}
                      </dd>
                    </div>
                    {(fatalError.pc || fatalError.lr || fatalError.sp) && (
                      <div>
                        <dt>Registers</dt>
                        <dd>
                          {[
                            fatalError.pc ? `PC=${fatalError.pc}` : null,
                            fatalError.lr ? `LR=${fatalError.lr}` : null,
                            fatalError.sp ? `SP=${fatalError.sp}` : null,
                          ]
                            .filter(Boolean)
                            .join('  ')}
                        </dd>
                      </div>
                    )}
                    {fatalError.backtrace.length > 0 && (
                      <div>
                        <dt>Backtrace</dt>
                        <dd class="fatal-bt">{fatalError.backtrace.slice(0, 8).join('  ')}</dd>
                      </div>
                    )}
                  </dl>
                  <div class="fatal-actions">
                    <button
                      type="button"
                      class="btn btn-primary"
                      id="btn-fatal-library"
                      onClick={onDismissFatal}
                    >
                      Return to Library
                    </button>
                    <button
                      type="button"
                      class="btn"
                      id="btn-fatal-logs"
                      onClick={onViewErrorLogs}
                    >
                      View Logs
                    </button>
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>

      {children}

      {errorText && (
        <div class="error-toast" id="error-banner" role="alert">
          <span class="error-toast-label">Error</span>
          <span class="error-toast-text" id="error-text">
            {errorText}
          </span>
          <button
            type="button"
            class="btn-inline"
            id="btn-error-logs"
            onClick={onViewErrorLogs}
          >
            View Logs
          </button>
          <button
            type="button"
            class="btn-inline"
            id="btn-dismiss-error"
            onClick={onDismissError}
          >
            Dismiss
          </button>
        </div>
      )}

      <div class="drop-scrim" id="drop-scrim" aria-hidden="true">
        <span class="drop-scrim-label">Drop Switch files to load</span>
      </div>
    </div>
  );
}
