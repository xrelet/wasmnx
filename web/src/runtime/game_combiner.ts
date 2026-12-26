// Saves a game and its update as one smaller file. Only one file is made at a time.

import type { CombineReply, CombineRequest } from './combine_worker.ts';

export interface CombineSource {
  readonly titleId: string;
  readonly name: string;
  readonly version: number;
  readonly base: File;
  readonly update: File | null;
}

export type CombineStatus = 'running' | 'done' | 'failed';

export interface CombineState {
  readonly titleId: string;
  readonly name: string;
  readonly status: CombineStatus;
  /** 0 to 1. */
  readonly progress: number;
  readonly inputBytes: number;
  readonly outputBytes: number;
  readonly fileName: string;
  readonly error: string | null;
}

type SavePicker = (options: {
  suggestedName: string;
  startIn?: unknown;
  types: ReadonlyArray<{ description: string; accept: Record<string, string[]> }>;
}) => Promise<FileSystemFileHandle>;

const PRIVATE_FILE = 'combined-game.nsp';

export function combinedFileName(name: string, titleId: string, version: number): string {
  const safeName = name.replace(/[\\/:*?"<>|\x00-\x1f]/g, ' ').replace(/\s+/g, ' ').trim();
  return `${safeName || 'Game'} [${titleId}][v${version}][Combined].nsp`;
}

function downloadFile(file: File, fileName: string): void {
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = fileName;
  link.click();
  // The browser keeps reading from the address while the download runs
  setTimeout(() => URL.revokeObjectURL(url), 10 * 60_000);
}

function keepPageOpen(event: BeforeUnloadEvent): void {
  event.preventDefault();
}

export class GameCombiner {
  #state: CombineState | null = null;
  #worker: Worker | null = null;
  #listeners = new Set<(state: CombineState | null) => void>();

  get state(): CombineState | null {
    return this.#state;
  }

  subscribe(listener: (state: CombineState | null) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  /**
   * Asks where to save, then starts. Call it from a click. Resolves to true once the file is
   * saved, and to false if that failed or was cancelled.
   */
  async combine(
    source: CombineSource,
    keys: { readonly prodKeys: string; readonly titleKeys: string },
    folder: unknown,
  ): Promise<boolean> {
    if (this.#state?.status === 'running') return false;
    const { base, update } = source;
    const fileName = combinedFileName(source.name, source.titleId, source.version);
    const target = await this.#pickTarget(fileName, folder);
    if (target === 'cancelled') return false;

    const start: CombineState = {
      titleId: source.titleId,
      name: source.name,
      status: 'running',
      progress: 0,
      inputBytes: base.size + (update?.size ?? 0),
      outputBytes: 0,
      fileName: target?.name ?? fileName,
      error: null,
    };
    if (target && (target.name === base.name || target.name === update?.name)) {
      this.#publish({ ...start, status: 'failed', error: 'Pick a new file name, so that the original files stay as they are.' });
      return false;
    }
    this.#publish(start);
    window.addEventListener('beforeunload', keepPageOpen);
    try {
      return await this.#run({ base, update, ...keys, target, fallbackName: PRIVATE_FILE }, start);
    } finally {
      window.removeEventListener('beforeunload', keepPageOpen);
      this.#worker?.terminate();
      this.#worker = null;
    }
  }

  cancel(): void {
    this.#worker?.postMessage('cancel');
  }

  /** Forgets the last result. */
  dismiss(): void {
    if (this.#state && this.#state.status !== 'running') this.#publish(null);
  }

  async #pickTarget(suggestedName: string, folder: unknown): Promise<FileSystemFileHandle | 'cancelled' | null> {
    const picker = (window as unknown as { showSaveFilePicker?: SavePicker }).showSaveFilePicker;
    if (!picker) return null;
    try {
      return await picker.call(window, {
        suggestedName,
        ...(folder ? { startIn: folder } : {}),
        types: [{ description: 'Switch game', accept: { 'application/octet-stream': ['.nsp'] } }],
      });
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return 'cancelled';
      throw error;
    }
  }

  #run(request: CombineRequest, start: CombineState): Promise<boolean> {
    const worker = new Worker(new URL('./combine_worker.ts', import.meta.url), { type: 'module' });
    this.#worker = worker;
    return new Promise((resolve) => {
      const fail = (error: string): void => {
        this.#publish({ ...start, status: 'failed', error });
        resolve(false);
      };
      worker.onerror = () => fail('The tool could not be loaded. Reload the page and try again.');
      worker.onmessage = ({ data }: MessageEvent<CombineReply>) => {
        switch (data.type) {
          case 'progress': {
            const progress = data.total > 0 ? Math.floor((data.done / data.total) * 100) / 100 : 0;
            if (progress !== this.#state?.progress) this.#publish({ ...start, progress });
            return;
          }
          case 'cancelled':
            this.#publish(null);
            resolve(false);
            return;
          case 'error':
            fail(data.outOfSpace ? 'There is not enough free space for the new file.' : data.message);
            return;
          case 'done':
            if (data.file) downloadFile(data.file, start.fileName);
            this.#publish({ ...start, status: 'done', progress: 1, outputBytes: data.size });
            resolve(true);
        }
      };
      worker.postMessage(request);
    });
  }

  #publish(state: CombineState | null): void {
    this.#state = state;
    for (const listener of this.#listeners) listener(state);
  }
}

export const gameCombiner = new GameCombiner();
