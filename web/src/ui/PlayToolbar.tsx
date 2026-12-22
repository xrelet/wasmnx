import { IconExitFullscreen, IconFullscreen, IconGamepad, IconSettings } from './Icons';

export interface PlayToolbarProps {
  isFullscreen: boolean;
  fullscreenSupported: boolean;
  touchCapable: boolean;
  touchControlsOn: boolean;
  onOpenControls: () => void;
  onExit: () => void;
  onRequestFullscreen: () => void;
  onToggleTouchControls: () => void;
}

export function PlayToolbar({
  isFullscreen,
  fullscreenSupported,
  touchCapable,
  touchControlsOn,
  onOpenControls,
  onExit,
  onRequestFullscreen,
  onToggleTouchControls,
}: PlayToolbarProps) {
  return (
    <div class="play-toolbar" role="toolbar" aria-label="Play mode">
      {fullscreenSupported && !isFullscreen && (
        <button
          type="button"
          class="play-toolbar-btn"
          id="btn-play-fullscreen"
          aria-label="Enter fullscreen"
          title="Enter fullscreen"
          onClick={onRequestFullscreen}
        >
          <IconFullscreen size={18} />
        </button>
      )}
      {touchCapable && (
        <button
          type="button"
          class={`play-toolbar-btn ${touchControlsOn ? 'is-active' : ''}`.trim()}
          id="btn-play-touch"
          aria-pressed={touchControlsOn}
          aria-label={touchControlsOn ? 'Hide touch controls' : 'Show touch controls'}
          title={touchControlsOn ? 'Hide touch controls' : 'Show touch controls'}
          onClick={onToggleTouchControls}
        >
          <IconGamepad size={18} />
        </button>
      )}
      <button
        type="button"
        class="play-toolbar-btn"
        id="btn-play-controls"
        aria-label="Controller settings"
        title="Controller settings"
        onClick={onOpenControls}
      >
        <IconSettings size={18} />
      </button>
      <button
        type="button"
        class="play-toolbar-btn"
        id="btn-play-exit"
        aria-label="Exit play mode"
        title="Exit play mode"
        onClick={onExit}
      >
        <IconExitFullscreen size={18} />
      </button>
    </div>
  );
}
