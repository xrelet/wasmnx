import type { ComponentChildren, JSX, RefObject } from 'preact';
import type { BootProgressState } from '../runtime/emulator_host';
import { BootOverlay } from './BootOverlay';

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
  errorText: string | null;
  onDragOver: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  onDragLeave: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  onDrop: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  onCanvasPointer: (
    event: JSX.TargetedPointerEvent<HTMLCanvasElement>,
    active: boolean,
  ) => void;
  onCancelBoot: () => void;
  onViewErrorLogs: () => void;
  onDismissError: () => void;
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
  errorText,
  onDragOver,
  onDragLeave,
  onDrop,
  onCanvasPointer,
  onCancelBoot,
  onViewErrorLogs,
  onDismissError,
  children,
}: ViewportStageProps) {
  const showBlockingBootOverlay = bootProgress.active && !bootProgress.immersive;
  const hasOverlay = showBlockingBootOverlay || showInit;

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
        <div class="viewport-measure">
          <section
            ref={viewportFrameRef}
            class={`viewport-frame ${hasOverlay ? 'has-overlay' : ''}`.trim()}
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
                event.currentTarget.setPointerCapture?.(event.pointerId);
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
              <BootOverlay progress={bootProgress} onCancel={onCancelBoot} />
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
