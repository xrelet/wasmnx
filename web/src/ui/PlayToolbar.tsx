import { IconExitFullscreen, IconFullscreen, IconGamepad, IconMove, IconSettings, IconShrinkPicture } from './Icons';

export interface PlayToolbarProps {
  isFullscreen: boolean;
  fullscreenSupported: boolean;
  touchCapable: boolean;
  touchControlsOn: boolean;
  /** The picture is shrunk to fit between the on-screen controls. */
  pictureShrunk: boolean;
  /** The on-screen controls are being moved. */
  movingControls: boolean;
  onOpenControls: () => void;
  onExit: () => void;
  onRequestFullscreen: () => void;
  onToggleTouchControls: () => void;
  onToggleShrinkPicture: () => void;
  onMoveControls: () => void;
  onMoveControlsDone: () => void;
  onResetControls: () => void;
}

export function PlayToolbar({
  isFullscreen,
  fullscreenSupported,
  touchCapable,
  touchControlsOn,
  pictureShrunk,
  movingControls,
  onOpenControls,
  onExit,
  onRequestFullscreen,
  onToggleTouchControls,
  onToggleShrinkPicture,
  onMoveControls,
  onMoveControlsDone,
  onResetControls,
}: PlayToolbarProps) {
  if (movingControls) {
    return (
      <div class="play-toolbar" role="toolbar" aria-label="Move controls">
        <span class="play-toolbar-hint">Drag to move</span>
        <button type="button" class="play-toolbar-btn is-text" id="btn-play-move-reset" onClick={onResetControls}>
          Reset
        </button>
        <button
          type="button"
          class="play-toolbar-btn is-text is-active"
          id="btn-play-move-done"
          onClick={onMoveControlsDone}
        >
          Done
        </button>
      </div>
    );
  }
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
      {touchCapable && touchControlsOn && (
        <button
          type="button"
          class={`play-toolbar-btn is-landscape-only ${pictureShrunk ? 'is-active' : ''}`.trim()}
          id="btn-play-shrink"
          aria-pressed={pictureShrunk}
          aria-label="Keep controls off the picture"
          title="Keep controls off the picture"
          onClick={onToggleShrinkPicture}
        >
          <IconShrinkPicture size={18} />
        </button>
      )}
      {touchCapable && touchControlsOn && (
        <button
          type="button"
          class="play-toolbar-btn"
          id="btn-play-move"
          aria-label="Move controls"
          title="Move controls"
          onClick={onMoveControls}
        >
          <IconMove size={18} />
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
