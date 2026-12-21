import type { TabLockState } from '../runtime/tab_lock';

export interface TabLockModalProps {
  state: TabLockState;
  onRetry: () => void;
  onTakeover: () => void;
}

export function TabLockModal({ state, onRetry, onTakeover }: TabLockModalProps) {
  if (state !== 'conflict' && state !== 'taken-over') {
    return null;
  }

  return (
    <div
      class="sysmodal-backdrop"
      id="tab-lock-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="tab-lock-title"
    >
      <div class="sysmodal-shell tab-lock-dialog">
        <header class="sysmodal-header">
          <div class="sysmodal-title" id="tab-lock-title">
            {state === 'taken-over'
              ? 'Control Moved to Another Tab'
              : 'Another WasmNX Tab Is Open'}
          </div>
        </header>
        <div class="tab-lock-body">
          <p class="sys-meta tab-lock-desc">
            {state === 'taken-over'
              ? 'Another browser tab took over the active WasmNX session and this tab was stopped to prevent conflicting save data or cache writes. This dialog closes automatically once the other tab is closed.'
              : 'Another browser tab is already running WasmNX. Running two instances simultaneously can corrupt save data, settings, or cached modules. This dialog closes automatically once the other tab is closed.'}
          </p>
          <div class="sys-actions" style={{ justifyContent: 'flex-end' }}>
            <button type="button" class="btn" id="btn-tab-lock-retry" onClick={onRetry}>
              Check Again
            </button>
            <button
              type="button"
              class="btn btn-primary"
              id="btn-tab-lock-takeover"
              onClick={onTakeover}
            >
              Use This Tab
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
