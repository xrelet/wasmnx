import { useCallback, useEffect, useState } from 'preact/hooks';
import {
  isRunningStandalonePwa,
  readStoragePersistence,
  requestStoragePersistence,
  type BeforeInstallPromptEvent,
  type StoragePersistenceInfo,
} from '../runtime/storage_persistence';

export interface StorageAndPwaState {
  storagePersistence: StoragePersistenceInfo;
  pwaCanInstall: boolean;
  pwaInstalled: boolean;
  requestPersistentStorage: () => void;
  installPwa: () => void;
}

export function useStorageAndPwa(
  keysPersisted: boolean,
  firmwarePersisted: boolean,
  saveCount: number,
  aotCachedCount: number,
): StorageAndPwaState {
  const [storagePersistence, setStoragePersistence] = useState<StoragePersistenceInfo>({
    supported: false,
    persisted: false,
    usageBytes: null,
    quotaBytes: null,
  });
  const [deferredInstallPrompt, setDeferredInstallPrompt] =
    useState<BeforeInstallPromptEvent | null>(null);
  const [pwaInstalled, setPwaInstalled] = useState<boolean>(() => isRunningStandalonePwa());

  useEffect(() => {
    let active = true;
    const refreshStorage = () => {
      void readStoragePersistence().then((info) => {
        if (active) setStoragePersistence(info);
      });
    };
    refreshStorage();

    const onBeforeInstallPrompt = (event: Event) => {
      event.preventDefault();
      if (active) setDeferredInstallPrompt(event as BeforeInstallPromptEvent);
    };
    const onAppInstalled = () => {
      if (active) {
        setDeferredInstallPrompt(null);
        setPwaInstalled(true);
        void requestStoragePersistence().then((info) => {
          if (active) setStoragePersistence(info);
        });
      }
    };
    window.addEventListener('beforeinstallprompt', onBeforeInstallPrompt);
    window.addEventListener('appinstalled', onAppInstalled);
    return () => {
      active = false;
      window.removeEventListener('beforeinstallprompt', onBeforeInstallPrompt);
      window.removeEventListener('appinstalled', onAppInstalled);
    };
  }, []);

  useEffect(() => {
    void readStoragePersistence().then(setStoragePersistence);
  }, [keysPersisted, firmwarePersisted, saveCount, aotCachedCount]);

  const handleRequestPersistentStorage = useCallback(() => {
    void requestStoragePersistence().then((info) => {
      setStoragePersistence(info);
    });
  }, []);

  const handleInstallPwa = useCallback(() => {
    const promptEvent = deferredInstallPrompt;
    if (!promptEvent) return;
    void promptEvent.prompt().then(async () => {
      try {
        const choice = await promptEvent.userChoice;
        if (choice.outcome === 'accepted') {
          setDeferredInstallPrompt(null);
        }
      } catch {
        // Ignore dismissed prompt errors.
      }
    });
  }, [deferredInstallPrompt]);

  return {
    storagePersistence,
    pwaCanInstall: deferredInstallPrompt !== null,
    pwaInstalled,
    requestPersistentStorage: handleRequestPersistentStorage,
    installPwa: handleInstallPwa,
  };
}
