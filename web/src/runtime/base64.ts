export function bytesToBase64(bytes: Uint8Array | null | undefined): string {
  if (!bytes) return '';
  // In chunks, because a call only takes so many arguments.
  const chunk = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function base64ToBytes(b64: string | null | undefined): Uint8Array<ArrayBuffer> {
  const binary = atob(b64 ?? '');
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) out[i] = binary.charCodeAt(i);
  return out;
}
