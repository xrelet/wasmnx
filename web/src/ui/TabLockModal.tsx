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
      <div class="sysmodal" style={{ maxWidth: '460px', height: 'auto' }}>
        <header class="sysmodal-header">
          <div class="sysmodal-title" id="tab-lock-title">
            {state === 'taken-over'
              ? 'Control Moved to Another Tab'
              : 'Another WasmNX Tab Is Open'}
          </div>
        </header>
        <div
          class="sysmodal-body"
          style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}
        >
          <p class="sys-meta" style={{ fontSize: '13.5px', lineHeight: 1.5, margin: 0 }}>
            {state === 'taken-over'
              ? 'Another browser tab took over the active WasmNX session and this tab was stopped to prevent conflicting save data or cache writes.'
              : 'Another browser tab is already running WasmNX. Running two instances simultaneously can corrupt save data, settings, or cached modules.'}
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
