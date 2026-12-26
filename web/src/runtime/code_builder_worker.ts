import { buildMainModule, type TableSlots } from './code_parts.ts';
import type { StoredCode } from './stored_code';

export interface BuildCodeRequest {
  id: number;
  code: Pick<StoredCode, 'file' | 'layout' | 'addresses' | 'tailCall'>;
  used: Uint8Array;
  slots: TableSlots;
}

export interface BuildCodeResponse {
  id: number;
  module?: WebAssembly.Module;
  byteLength?: number;
  error?: string;
}

async function build(request: BuildCodeRequest): Promise<BuildCodeResponse> {
  const { id, code, used, slots } = request;
  const reader = new FileReaderSync();
  const read = (start: number, end: number): Uint8Array =>
    new Uint8Array(reader.readAsArrayBuffer(code.file.slice(start, end)));
  const bytes = buildMainModule(read, code.layout, used, code.addresses, slots, code.tailCall);
  const byteLength = bytes.length;
  return { id, module: await WebAssembly.compile(bytes), byteLength };
}

self.onmessage = (event: MessageEvent<BuildCodeRequest>): void => {
  const { id } = event.data;
  build(event.data).then(
    (response) => self.postMessage(response),
    (error: unknown) => self.postMessage({ id, error: String(error) } satisfies BuildCodeResponse),
  );
};
