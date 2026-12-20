/**
 * Nintendo Switch WebKit LibraryApplet (web, offlineWeb, shop, loginShare, wifiWebAuth)
 * TLV argument parser and WebCommonReturnValue encoder.
 */

export interface WebAppletSession {
  id: number;
  programIdHex: string;
  label: string;
  shimKind: number;
  shimName: string;
  initialUrl: string;
  callbackUrl: string;
  documentPath: string;
  documentKind: number;
  whitelist: string;
  footerEnabled: boolean;
  callerSlotId: 'qlaunch' | 'game' | 'applet' | 'subapplet' | 'overlay' | null;
}

const SHIM_NAMES: Readonly<Record<number, string>> = {
  1: 'Nintendo eShop',
  2: 'Login',
  3: 'Offline Manual',
  4: 'Share',
  5: 'Web Browser',
  6: 'Wi-Fi Web Auth',
  7: 'Lobby',
  8: 'LHub',
};

const TEXT_DECODER = new TextDecoder('utf-8');
const TEXT_ENCODER = new TextEncoder();

function decodeNullTerminatedUtf8(bytes: Uint8Array): string {
  let end = bytes.indexOf(0);
  if (end < 0) end = bytes.byteLength;
  return TEXT_DECODER.decode(bytes.subarray(0, end)).trim();
}

export function parseWebAppletInData(
  id: number,
  programId: bigint,
  label: string,
  callerSlotId: WebAppletSession['callerSlotId'],
  inData: readonly Uint8Array[],
): WebAppletSession {
  const programIdHex = programId.toString(16).toUpperCase().padStart(16, '0');
  let shimKind = 5;
  let initialUrl = '';
  let callbackUrl = '';
  let documentPath = '';
  let documentKind = 0;
  let whitelist = '';
  let footerEnabled = true;

  // InData[1] holds WebArgHeader (8B) + WebArgInputTLV[]
  const tlvBuf = inData.length >= 2 ? inData[1]! : null;
  if (tlvBuf && tlvBuf.byteLength >= 8) {
    const dv = new DataView(tlvBuf.buffer, tlvBuf.byteOffset, tlvBuf.byteLength);
    const totalEntries = dv.getUint16(0, true);
    shimKind = dv.getUint32(4, true) || 5;

    let off = 8;
    for (let i = 0; i < totalEntries && off + 8 <= tlvBuf.byteLength; i += 1) {
      const tlvType = dv.getUint16(off, true);
      const tlvSize = dv.getUint16(off + 2, true);
      off += 8;
      if (off + tlvSize > tlvBuf.byteLength) break;
      const slice = tlvBuf.subarray(off, off + tlvSize);
      off += tlvSize;

      switch (tlvType) {
        case 0x01: // InitialURL
          initialUrl = decodeNullTerminatedUtf8(slice);
          break;
        case 0x03: // CallbackURL
          callbackUrl = decodeNullTerminatedUtf8(slice);
          break;
        case 0x06: // DocumentPath
          documentPath = decodeNullTerminatedUtf8(slice);
          break;
        case 0x07: // DocumentKind (u32)
          if (slice.byteLength >= 4) {
            documentKind = new DataView(slice.buffer, slice.byteOffset, slice.byteLength).getUint32(
              0,
              true,
            );
          }
          break;
        case 0x0a: // Whitelist
          whitelist = decodeNullTerminatedUtf8(slice);
          break;
        case 0x19: // FooterEnabled (bool)
          if (slice.byteLength >= 1) {
            footerEnabled = slice[0] !== 0;
          }
          break;
        default:
          break;
      }
    }
  }

  return {
    id,
    programIdHex,
    label,
    shimKind,
    shimName: SHIM_NAMES[shimKind] ?? label,
    initialUrl,
    callbackUrl,
    documentPath,
    documentKind,
    whitelist,
    footerEnabled,
    callerSlotId,
  };
}

/**
 * Encodes Switch WebCommonReturnValue (0x1010 bytes):
 *   u32 exit_reason (0=End, 1=Back, 2=ExitRequested, 3=CallbackURL, 4=WindowClosed)
 *   u32 reserved
 *   char last_url[0x1000]
 *   u64 last_url_size
 */
export function buildWebCommonReturnValue(exitReason: number, lastUrl: string): Uint8Array {
  const out = new Uint8Array(0x1010);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, exitReason >>> 0, true);
  dv.setUint32(4, 0, true);
  const urlBytes = TEXT_ENCODER.encode(lastUrl);
  const n = Math.min(urlBytes.byteLength, 0xfff);
  if (n > 0) {
    out.set(urlBytes.subarray(0, n), 8);
  }
  dv.setBigUint64(0x1008, BigInt(n), true);
  return out;
}
