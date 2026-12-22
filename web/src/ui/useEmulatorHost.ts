import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import {
  EmulatorHost,
  type LoadedModuleInfo,
  type LogEntry,
  type TelemetrySnapshot,
} from '../runtime/emulator_host';
import { sameVisibleTelemetry } from './telemetry_view';
import { TabInstanceLock, type TabLockState } from '../runtime/tab_lock';

export interface EmulatorHostSession {
  host: EmulatorHost;
  telemetry: TelemetrySnapshot;
  logs: readonly LogEntry[];
  modules: readonly LoadedModuleInfo[];
  uiTheme: 'dark' | 'light';
  tabLockState: TabLockState;
  retryTabLock: () => void;
  takeoverTabLock: () => void;
}

export function useEmulatorHost(drawerOpen: boolean): EmulatorHostSession {
  const hostRef = useRef<EmulatorHost | null>(null);
  if (!hostRef.current) {
    hostRef.current = new EmulatorHost(null);
  }
  const host = hostRef.current;

  const tabLockRef = useRef<TabInstanceLock | null>(null);
  const [tabLockState, setTabLockState] = useState<TabLockState>('acquiring');
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(() => host.getTelemetry());
  const drawerOpenRef = useRef(drawerOpen);
  drawerOpenRef.current = drawerOpen;
  const [logs, setLogs] = useState<readonly LogEntry[]>([]);
  const [modules, setModules] = useState<readonly LoadedModuleInfo[]>([]);

  useEffect(() => {
    const lock = new TabInstanceLock(() => {
      host.stopGuestThreads();
    });
    tabLockRef.current = lock;
    const unsub = lock.subscribe((next) => setTabLockState(next));
    lock.start();
    return () => {
      unsub();
      lock.dispose();
      tabLockRef.current = null;
    };
  }, [host]);

  const uiTheme: 'dark' | 'light' =
    telemetry.settings.resolved.colorSetId === 1 ? 'dark' : 'light';

  useEffect(() => {
    document.documentElement.dataset.theme = uiTheme;
    const themeMeta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (themeMeta) {
      themeMeta.content = uiTheme === 'dark' ? '#1c1c1c' : '#e2e2e2';
    }
  }, [uiTheme]);

  useEffect(() => {
    // The inspector shows live counters; everything else only needs visible changes.
    const unsubTelemetry = host.subscribeTelemetry((snap, periodic) => {
      setTelemetry((prev) =>
        periodic && !drawerOpenRef.current && sameVisibleTelemetry(prev, snap) ? prev : snap,
      );
    });
    const unsubModules = host.subscribeModules((mods) => {
      setModules(mods);
    });

    void host.initialize({ initGpu: false });

    return () => {
      unsubTelemetry();
      unsubModules();
      host.destroy();
    };
  }, [host]);

  useEffect(() => {
    host.setInspectorVisible(drawerOpen);
    if (!drawerOpen) {
      return;
    }
    setTelemetry(host.getTelemetry());
    const unsubLogs = host.subscribeLogs((entries) => {
      setLogs(entries);
    });
    return () => {
      unsubLogs();
    };
  }, [host, drawerOpen]);

  const retryTabLock = useCallback(() => {
    void tabLockRef.current?.tryAcquire();
  }, []);

  const takeoverTabLock = useCallback(() => {
    tabLockRef.current?.requestTakeover();
  }, []);

  return {
    host,
    telemetry,
    logs,
    modules,
    uiTheme,
    tabLockState,
    retryTabLock,
    takeoverTabLock,
  };
}
