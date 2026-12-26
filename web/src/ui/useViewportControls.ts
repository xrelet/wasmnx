import type { JSX, RefObject } from 'preact';
import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { EmulatorHost } from '../runtime/emulator_host';
import {
  clientToGuestPoint,
  currentFullscreenElement,
  elementFullscreenAvailable,
  exitElementFullscreen,
  FULLSCREEN_CHANGE_EVENTS,
  lockLandscape,
  prefersTouchControls,
  preventTouchSelection,
  requestElementFullscreen,
  unlockOrientation,
} from './immersive';

/** off: workspace layout. fullscreen: element fullscreen. window: fills the browser window. */
export type PlayMode = 'off' | 'fullscreen' | 'window';

export interface ViewportControlsOptions {
  host: EmulatorHost;
  canvasRef: RefObject<HTMLCanvasElement>;
  drawerOpen: boolean;
  shortcutsDisabled: boolean;
  onCloseDrawer: () => void;
}

export interface ViewportControls {
  viewportFrameRef: RefObject<HTMLElement>;
  playMode: PlayMode;
  /** True while play mode is on, in either fullscreen or window form. */
  isFullscreen: boolean;
  /** Play mode is always available; it falls back to filling the window. */
  fullscreenSupported: boolean;
  /** The Fullscreen API (standard or WebKit) can take the frame fullscreen. */
  elementFullscreen: boolean;
  toggleFullscreen: () => Promise<void>;
  exitPlayMode: () => Promise<void>;
  requestElementFullscreen: () => Promise<void>;
  handleCanvasPointer: (
    event: JSX.TargetedPointerEvent<HTMLCanvasElement>,
    active: boolean,
  ) => void;
}

export function useViewportControls({
  host,
  canvasRef,
  drawerOpen,
  shortcutsDisabled,
  onCloseDrawer,
}: ViewportControlsOptions): ViewportControls {
  const viewportFrameRef = useRef<HTMLElement | null>(null);
  const [playMode, setPlayMode] = useState<PlayMode>('off');
  const playModeRef = useRef<PlayMode>('off');
  playModeRef.current = playMode;
  const touchActiveRef = useRef(false);

  useEffect(() => {
    const onFullscreenChange = (): void => {
      if (currentFullscreenElement() === document.documentElement) {
        setPlayMode('fullscreen');
      } else if (playModeRef.current === 'fullscreen') {
        // Esc or the back gesture left fullscreen: leave play mode with it.
        setPlayMode('off');
      }
    };
    for (const name of FULLSCREEN_CHANGE_EVENTS) {
      document.addEventListener(name, onFullscreenChange);
    }
    return () => {
      for (const name of FULLSCREEN_CHANGE_EVENTS) {
        document.removeEventListener(name, onFullscreenChange);
      }
    };
  }, []);

  useEffect(() => {
    const playing = playMode !== 'off';
    document.documentElement.classList.toggle('is-playing', playing);
    if (!playing) {
      unlockOrientation();
      return;
    }
    document.addEventListener('touchstart', preventTouchSelection, { passive: false });
    return () => document.removeEventListener('touchstart', preventTouchSelection);
  }, [playMode]);

  useEffect(
    () => () => {
      document.documentElement.classList.remove('is-playing');
    },
    [],
  );

  // The whole page goes fullscreen (not just the frame) so system dialogs such as
  // the software keyboard stay visible above the game.
  const enterElementFullscreen = useCallback(async (): Promise<boolean> => {
    if (!elementFullscreenAvailable()) {
      return false;
    }
    const ok = await requestElementFullscreen(document.documentElement);
    if (ok) {
      setPlayMode('fullscreen');
      if (prefersTouchControls()) {
        void lockLandscape();
      }
    }
    return ok;
  }, []);

  const exitPlayMode = useCallback(async (): Promise<void> => {
    setPlayMode('off');
    if (currentFullscreenElement()) {
      await exitElementFullscreen();
    }
  }, []);

  const toggleFullscreen = useCallback(async (): Promise<void> => {
    if (playModeRef.current !== 'off') {
      await exitPlayMode();
      return;
    }
    // Fill the window first so the layout switches at once, then try for real fullscreen.
    setPlayMode('window');
    await enterElementFullscreen();
  }, [enterElementFullscreen, exitPlayMode]);

  const requestFullscreenFromWindow = useCallback(async (): Promise<void> => {
    await enterElementFullscreen();
  }, [enterElementFullscreen]);

  useEffect(() => {
    if (shortcutsDisabled) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent): void => {
      const target = event.target as HTMLElement | null;
      const isTextInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);
      if (event.key === 'Escape' && playModeRef.current === 'window') {
        event.preventDefault();
        void exitPlayMode();
        return;
      }
      if (event.key === 'Escape' && drawerOpen && window.innerWidth < 1120) {
        onCloseDrawer();
        return;
      }
      if (isTextInput || host.getSystemSettings().resolved.lowEndMode) {
        return;
      }
      if (event.key === 'Home') {
        event.preventDefault();
        if (event.shiftKey) {
          host.pressHomeLong();
        } else {
          host.pressHomeShort();
        }
      } else if (event.key === 'F9') {
        event.preventDefault();
        host.pressHomeLong();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [host, drawerOpen, shortcutsDisabled, onCloseDrawer, exitPlayMode]);

  const handleCanvasPointer = useCallback(
    (event: JSX.TargetedPointerEvent<HTMLCanvasElement>, active: boolean): void => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      if (event.pointerType === 'mouse' && active && !touchActiveRef.current) {
        if (host.hidDriver.captureMouse(canvas)) return;
      }
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const point = clientToGuestPoint(rect, event.clientX, event.clientY);
      if (active && !touchActiveRef.current && !point.inside) {
        // A touch that starts on the letterbox bars is not a guest touch.
        return;
      }
      if (!active && !touchActiveRef.current) {
        return;
      }
      touchActiveRef.current = active;
      host.setTouchInput(active, point.x, point.y);
    },
    [host, canvasRef],
  );

  return {
    viewportFrameRef,
    playMode,
    isFullscreen: playMode !== 'off',
    fullscreenSupported: true,
    elementFullscreen: elementFullscreenAvailable(),
    toggleFullscreen,
    exitPlayMode,
    requestElementFullscreen: requestFullscreenFromWindow,
    handleCanvasPointer,
  };
}
