import type { RefObject } from 'preact';
import { useCallback, useEffect, useState } from 'preact/hooks';
import {
  COMPAT_ACCEPTED_STORAGE_KEY,
  GPU_BACKEND_STORAGE_KEY,
  type EmulatorHost,
  type GpuBackendKind,
  type PlatformCapabilities,
} from '../runtime/emulator_host';

function readCompatAccepted(): boolean {
  try {
    return (
      typeof window !== 'undefined' &&
      window.localStorage.getItem(COMPAT_ACCEPTED_STORAGE_KEY) === '1'
    );
  } catch {
    return false;
  }
}

function readExplicitSavedBackend(capabilities: PlatformCapabilities): GpuBackendKind | null {
  try {
    if (typeof window === 'undefined') {
      return null;
    }
    const saved = window.localStorage.getItem(GPU_BACKEND_STORAGE_KEY);
    if (saved === 'webgpu' && capabilities.webgpu) {
      return 'webgpu';
    }
    if (saved === 'webgl2' && capabilities.webgl2) {
      return 'webgl2';
    }
  } catch {
    // Ignore storage access restrictions.
  }
  return null;
}

function saveCompatAccepted(): void {
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(COMPAT_ACCEPTED_STORAGE_KEY, '1');
    }
  } catch {
    // Ignore storage access restrictions.
  }
}

interface GpuInitRequest {
  backend: GpuBackendKind;
  seq: number;
  fromCompatGate: boolean;
}

export interface GpuBackendState {
  compatAccepted: boolean;
  compatGateOpen: boolean;
  diagnosticsOnly: boolean;
  switchingBackend: boolean;
  compatError: string | null;
  canvasKey: string;
  openCompatGate: () => void;
  closeCompatGate: () => void;
  selectBackend: (backend: GpuBackendKind) => void;
  continueDiagnosticsOnly: () => void;
}

export function useGpuBackend(
  host: EmulatorHost,
  canvasRef: RefObject<HTMLCanvasElement>,
): GpuBackendState {
  const initialCaps = host.getTelemetry().capabilities;
  const initialSavedBackend = readCompatAccepted() ? readExplicitSavedBackend(initialCaps) : null;
  const initialAutoAccepted = Boolean(initialSavedBackend);

  const [compatAccepted, setCompatAccepted] = useState<boolean>(initialAutoAccepted);
  const [compatGateOpen, setCompatGateOpen] = useState<boolean>(!initialAutoAccepted);
  const [diagnosticsOnly, setDiagnosticsOnly] = useState<boolean>(false);
  const [switchingBackend, setSwitchingBackend] = useState<boolean>(false);
  const [compatError, setCompatError] = useState<string | null>(null);
  const [canvasBackendKey, setCanvasBackendKey] = useState<GpuBackendKind>(
    initialSavedBackend ?? host.getGpuBackend(),
  );
  const [canvasGen, setCanvasGen] = useState<number>(1);
  const [gpuInitRequest, setGpuInitRequest] = useState<GpuInitRequest | null>(
    initialSavedBackend
      ? { backend: initialSavedBackend, seq: 1, fromCompatGate: false }
      : null,
  );

  useEffect(() => {
    if (!gpuInitRequest) {
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    let cancelled = false;
    setSwitchingBackend(true);
    setCompatError(null);

    void host
      .switchGpuBackend(canvas, gpuInitRequest.backend)
      .then((stats) => {
        if (cancelled) {
          return;
        }
        setSwitchingBackend(false);
        if (stats.initialized) {
          saveCompatAccepted();
          setCompatAccepted(true);
          setCompatGateOpen(false);
          setCompatError(null);
          setDiagnosticsOnly(false);
        } else {
          const fallbackErr =
            stats.lastError?.trim() ||
            host.getTelemetry().errorMessage?.trim() ||
            `Failed to initialize ${
              gpuInitRequest.backend === 'webgl2' ? 'WebGL2 fallback' : 'WebGPU'
            } graphics backend.`;
          if (gpuInitRequest.fromCompatGate) {
            setCompatError(fallbackErr);
          }
        }
      })
      .catch((err) => {
        if (cancelled) {
          return;
        }
        setSwitchingBackend(false);
        const message =
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : 'Graphics backend initialization failed.';
        if (gpuInitRequest.fromCompatGate) {
          setCompatError(message);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [host, canvasRef, gpuInitRequest]);

  const openCompatGate = useCallback(() => {
    host.probeCapabilities();
    setCompatError(null);
    setCompatGateOpen(true);
  }, [host]);

  const closeCompatGate = useCallback(() => {
    setCompatGateOpen(false);
  }, []);

  const selectBackend = useCallback((backend: GpuBackendKind) => {
    setDiagnosticsOnly(false);
    setCompatError(null);
    setCanvasBackendKey(backend);
    setCanvasGen((prev) => prev + 1);
    setGpuInitRequest((prev) => ({
      backend,
      seq: (prev?.seq ?? 0) + 1,
      fromCompatGate: true,
    }));
  }, []);

  const continueDiagnosticsOnly = useCallback(() => {
    saveCompatAccepted();
    setCompatAccepted(true);
    setDiagnosticsOnly(true);
    setCompatError(null);
    setCompatGateOpen(false);
  }, []);

  return {
    compatAccepted,
    compatGateOpen,
    diagnosticsOnly,
    switchingBackend,
    compatError,
    canvasKey: `${canvasBackendKey}-${canvasGen}`,
    openCompatGate,
    closeCompatGate,
    selectBackend,
    continueDiagnosticsOnly,
  };
}
