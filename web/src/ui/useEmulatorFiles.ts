import type { JSX, RefObject } from 'preact';
import { useCallback, useMemo, useRef, useState } from 'preact/hooks';
import type { EmulatorHost, PreparedSaveImport } from '../runtime/emulator_host';
import type { SaveFeedbackNotice } from './ConsoleWorkspace';

function triggerZipDownload(bytes: Uint8Array, fileName: string): void {
  const blobBytes = new Uint8Array(bytes.byteLength);
  blobBytes.set(bytes);
  const blob = new Blob([blobBytes], { type: 'application/zip' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export interface EmulatorFileInputs {
  filesRef: RefObject<HTMLInputElement>;
  keysRef: RefObject<HTMLInputElement>;
  firmwareRef: RefObject<HTMLInputElement>;
  folderRef: RefObject<HTMLInputElement>;
  saveZipRef: RefObject<HTMLInputElement>;
  saveFolderRef: RefObject<HTMLInputElement>;
  onFilesChange: (input: HTMLInputElement | null) => void;
  onKeysChange: (input: HTMLInputElement | null) => void;
  onFirmwareChange: (input: HTMLInputElement | null) => void;
  onFolderChange: (input: HTMLInputElement | null) => void;
  onSaveZipChange: (input: HTMLInputElement | null) => void;
  onSaveFolderChange: (input: HTMLInputElement | null) => void;
}

export interface EmulatorFilesController {
  dropZoneRef: RefObject<HTMLDivElement>;
  dragOver: boolean;
  saveNotice: SaveFeedbackNotice | null;
  pendingSaveImport: PreparedSaveImport | null;
  saveImportBusy: boolean;
  saveImportError: string | null;
  fileInputs: EmulatorFileInputs;
  openFiles: () => void;
  openKeys: () => void;
  openFirmware: () => void;
  openGameFolderPicker: () => void;
  exportSave: (storageKeyOrTitleId: string) => Promise<void>;
  exportAllSaves: () => Promise<void>;
  requestImportSaveZip: (targetTitleId?: string) => void;
  requestImportSaveFolder: (targetTitleId?: string) => void;
  confirmSaveImport: (targetTitleId: string, targetAccountUid: string | null) => Promise<void>;
  cancelSaveImport: () => void;
  clearSaveNotice: () => void;
  handleDragOver: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  handleDragLeave: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
  handleDrop: (event: JSX.TargetedDragEvent<HTMLElement>) => void;
}

export function useEmulatorFiles(host: EmulatorHost): EmulatorFilesController {
  const [saveNotice, setSaveNotice] = useState<SaveFeedbackNotice | null>(null);
  const [pendingSaveImport, setPendingSaveImport] = useState<PreparedSaveImport | null>(null);
  const [saveImportBusy, setSaveImportBusy] = useState<boolean>(false);
  const [saveImportError, setSaveImportError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState<boolean>(false);

  const dropZoneRef = useRef<HTMLDivElement | null>(null);
  const inputFilesRef = useRef<HTMLInputElement | null>(null);
  const inputKeysRef = useRef<HTMLInputElement | null>(null);
  const inputFirmwareRef = useRef<HTMLInputElement | null>(null);
  const inputFolderRef = useRef<HTMLInputElement | null>(null);
  const inputSaveZipRef = useRef<HTMLInputElement | null>(null);
  const inputSaveFolderRef = useRef<HTMLInputElement | null>(null);
  const pendingSaveTargetRef = useRef<string | undefined>(undefined);

  const openFiles = useCallback(() => {
    inputFilesRef.current?.click();
  }, []);

  const openKeys = useCallback(() => {
    inputKeysRef.current?.click();
  }, []);

  const openFirmware = useCallback(() => {
    inputFirmwareRef.current?.click();
  }, []);

  const openGameFolderPicker = useCallback(() => {
    if (host.supportsDirectoryPicker()) {
      void host.selectNspFolder();
    } else {
      inputFolderRef.current?.click();
    }
  }, [host]);

  const handleFileInputChange = useCallback(
    (input: HTMLInputElement | null): void => {
      if (!input) return;
      const files = input.files;
      if (files && files.length > 0) {
        void host.loadFiles(Array.from(files));
        input.value = '';
      }
    },
    [host],
  );

  const handleKeysInputChange = useCallback(
    (input: HTMLInputElement | null): void => {
      if (!input) return;
      const files = input.files;
      if (files && files.length > 0) {
        const list = Array.from(files);
        input.value = '';
        void (async () => {
          for (const f of list) {
            await host.loadProdKeys(f);
          }
        })();
      }
    },
    [host],
  );

  const handleFolderInputChange = useCallback(
    (input: HTMLInputElement | null): void => {
      if (!input) return;
      const files = input.files;
      if (files && files.length > 0) {
        void host.mountNspFolderFiles(Array.from(files));
        input.value = '';
      }
    },
    [host],
  );

  const exportSave = useCallback(
    async (storageKeyOrTitleId: string): Promise<void> => {
      try {
        const res = await host.exportSaveDataZip(storageKeyOrTitleId);
        triggerZipDownload(res.bytes, res.fileName);
        setSaveNotice({
          tone: 'ok',
          text: `Exported ${res.fileName} (${res.fileCount} file${res.fileCount === 1 ? '' : 's'}).`,
        });
      } catch (err) {
        setSaveNotice({
          tone: 'err',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    },
    [host],
  );

  const exportAllSaves = useCallback(async (): Promise<void> => {
    try {
      const res = await host.exportAllSaveDataZip();
      triggerZipDownload(res.bytes, res.fileName);
      setSaveNotice({
        tone: 'ok',
        text: `Exported ${res.saveCount} save${res.saveCount === 1 ? '' : 's'} (${res.fileCount} file${res.fileCount === 1 ? '' : 's'}) to ${res.fileName}.`,
      });
    } catch (err) {
      setSaveNotice({
        tone: 'err',
        text: err instanceof Error ? err.message : String(err),
      });
    }
  }, [host]);

  const requestImportSaveZip = useCallback((targetTitleId?: string): void => {
    pendingSaveTargetRef.current = targetTitleId;
    inputSaveZipRef.current?.click();
  }, []);

  const requestImportSaveFolder = useCallback((targetTitleId?: string): void => {
    pendingSaveTargetRef.current = targetTitleId;
    inputSaveFolderRef.current?.click();
  }, []);

  const prepareSaveImportFiles = useCallback(
    async (fileList: File[], targetStorageKey?: string): Promise<void> => {
      setSaveNotice(null);
      setSaveImportError(null);
      try {
        const prepared = await host.prepareSaveImport(fileList, targetStorageKey);
        setPendingSaveImport(prepared);
      } catch (err) {
        setSaveNotice({
          tone: 'err',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    },
    [host],
  );

  const confirmSaveImport = useCallback(
    async (targetTitleId: string, targetAccountUid: string | null): Promise<void> => {
      if (!pendingSaveImport || saveImportBusy) return;
      setSaveImportBusy(true);
      setSaveImportError(null);
      try {
        const res = await host.commitPreparedSaveImport(
          pendingSaveImport,
          targetTitleId,
          targetAccountUid,
        );
        setPendingSaveImport(null);
        setSaveNotice({
          tone: res.warning ? 'warn' : 'ok',
          text: `Imported ${res.fileCount} file${res.fileCount === 1 ? '' : 's'} for ${res.titleId}.${res.warning ? ` ${res.warning}` : ''}`,
        });
      } catch (err) {
        setSaveImportError(err instanceof Error ? err.message : String(err));
      } finally {
        setSaveImportBusy(false);
      }
    },
    [host, pendingSaveImport, saveImportBusy],
  );

  const cancelSaveImport = useCallback((): void => {
    if (saveImportBusy) return;
    setPendingSaveImport(null);
    setSaveImportError(null);
  }, [saveImportBusy]);

  const clearSaveNotice = useCallback((): void => {
    setSaveNotice(null);
  }, []);

  const handleSaveInputChange = useCallback(
    (input: HTMLInputElement | null): void => {
      if (!input) return;
      const files = input.files;
      if (!files || files.length === 0) return;
      const target = pendingSaveTargetRef.current;
      pendingSaveTargetRef.current = undefined;
      const fileList = Array.from(files);
      input.value = '';
      void prepareSaveImportFiles(fileList, target);
    },
    [prepareSaveImportFiles],
  );

  const handleDragOver = useCallback((event: JSX.TargetedDragEvent<HTMLElement>): void => {
    event.preventDefault();
    setDragOver((prev) => (prev ? prev : true));
  }, []);

  const handleDragLeave = useCallback((event: JSX.TargetedDragEvent<HTMLElement>): void => {
    if (!dropZoneRef.current?.contains(event.relatedTarget as Node | null)) {
      setDragOver(false);
    }
  }, []);

  const handleDrop = useCallback(
    (event: JSX.TargetedDragEvent<HTMLElement>): void => {
      event.preventDefault();
      setDragOver(false);
      const files = event.dataTransfer?.files;
      if (!files || files.length === 0) {
        return;
      }
      void host.loadFiles(Array.from(files));
    },
    [host],
  );

  const fileInputs = useMemo<EmulatorFileInputs>(
    () => ({
      filesRef: inputFilesRef,
      keysRef: inputKeysRef,
      firmwareRef: inputFirmwareRef,
      folderRef: inputFolderRef,
      saveZipRef: inputSaveZipRef,
      saveFolderRef: inputSaveFolderRef,
      onFilesChange: handleFileInputChange,
      onKeysChange: handleKeysInputChange,
      onFirmwareChange: handleFileInputChange,
      onFolderChange: handleFolderInputChange,
      onSaveZipChange: handleSaveInputChange,
      onSaveFolderChange: handleSaveInputChange,
    }),
    [
      handleFileInputChange,
      handleKeysInputChange,
      handleFolderInputChange,
      handleSaveInputChange,
    ],
  );

  return {
    dropZoneRef,
    dragOver,
    saveNotice,
    pendingSaveImport,
    saveImportBusy,
    saveImportError,
    fileInputs,
    openFiles,
    openKeys,
    openFirmware,
    openGameFolderPicker,
    exportSave,
    exportAllSaves,
    requestImportSaveZip,
    requestImportSaveFolder,
    confirmSaveImport,
    cancelSaveImport,
    clearSaveNotice,
    handleDragOver,
    handleDragLeave,
    handleDrop,
  };
}
