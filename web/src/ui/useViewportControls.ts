import type { JSX, RefObject } from 'preact';
import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { EmulatorHost } from '../runtime/emulator_host';

export interface ViewportControlsOptions {
  host: EmulatorHost;
  canvasRef: RefObject<HTMLCanvasElement>;
  drawerOpen: boolean;
  shortcutsDisabled: boolean;
  onCloseDrawer: () => void;
}

export interface ViewportControls {
  viewportFrameRef: RefObject<HTMLElement>;
  isFullscreen: boolean;
  fullscreenSupported: boolean;
  toggleFullscreen: () => Promise<void>;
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
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  useEffect(() => {
    const onFullscreenChange = (): void => {
      setIsFullscreen(
        Boolean(viewportFrameRef.current && document.fullscreenElement === viewportFrameRef.current),
      );
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', onFullscreenChange);
  }, []);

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
  }, [host, drawerOpen, shortcutsDisabled, onCloseDrawer]);

  const handleCanvasPointer = useCallback(
    (event: JSX.TargetedPointerEvent<HTMLCanvasElement>, active: boolean): void => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const x = ((event.clientX - rect.left) / rect.width) * 1280;
      const y = ((event.clientY - rect.top) / rect.height) * 720;
      host.setTouchInput(active, x, y);
    },
    [host, canvasRef],
  );

  const toggleFullscreen = useCallback(async () => {
    if (!document.fullscreenEnabled || !viewportFrameRef.current) {
      return;
    }
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await viewportFrameRef.current.requestFullscreen();
      }
    } catch {
      // Ignore fullscreen request rejections.
    }
  }, []);

  const fullscreenSupported =
    typeof document !== 'undefined' && Boolean(document.fullscreenEnabled);

  return {
    viewportFrameRef,
    isFullscreen,
    fullscreenSupported,
    toggleFullscreen,
    handleCanvasPointer,
  };
}
