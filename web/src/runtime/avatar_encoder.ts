/**
 * Encodes user-selected images into Nintendo Switch profile icons:
 * 256x256 center-cropped baseline JPEG strictly within the Horizon OS
 * acc::IProfile / IProfileEditor 128 KiB (0x20000 bytes) IPC limit.
 */

export const AVATAR_DIMENSION_PX = 256;
export const MAX_AVATAR_JPEG_BYTES = 0x20000; // 131,072 bytes (128 KiB)

export interface EncodedProfileAvatar {
  base64: string;
  byteLength: number;
  quality: number;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function loadImageElement(blob: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode image file.'));
    };
    img.src = url;
  });
}

function canvasToJpegBytes(canvas: HTMLCanvasElement, quality: number): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      async (blob) => {
        if (!blob) {
          reject(new Error('Browser failed to encode JPEG avatar.'));
          return;
        }
        try {
          const buf = await blob.arrayBuffer();
          resolve(new Uint8Array(buf));
        } catch (err) {
          reject(err);
        }
      },
      'image/jpeg',
      quality,
    );
  });
}

export async function encodeProfileAvatarJpeg(file: Blob): Promise<EncodedProfileAvatar> {
  let srcWidth = 0;
  let srcHeight = 0;
  let drawSource: CanvasImageSource;
  let bitmapToClose: ImageBitmap | null = null;

  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(file);
      bitmapToClose = bmp;
      drawSource = bmp;
      srcWidth = bmp.width;
      srcHeight = bmp.height;
    } catch {
      const img = await loadImageElement(file);
      drawSource = img;
      srcWidth = img.naturalWidth || img.width;
      srcHeight = img.naturalHeight || img.height;
    }
  } else {
    const img = await loadImageElement(file);
    drawSource = img;
    srcWidth = img.naturalWidth || img.width;
    srcHeight = img.naturalHeight || img.height;
  }

  try {
    if (srcWidth <= 0 || srcHeight <= 0) {
      throw new Error('Selected image has invalid dimensions.');
    }

    const canvas = document.createElement('canvas');
    canvas.width = AVATAR_DIMENSION_PX;
    canvas.height = AVATAR_DIMENSION_PX;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Canvas 2D context is unavailable.');
    }

    // Fill solid white behind transparent PNG/WebP icons so JPEG never renders black edges
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, AVATAR_DIMENSION_PX, AVATAR_DIMENSION_PX);

    // Center-crop to square and scale cleanly to 256x256
    const side = Math.min(srcWidth, srcHeight);
    const sx = Math.floor((srcWidth - side) / 2);
    const sy = Math.floor((srcHeight - side) / 2);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(drawSource, sx, sy, side, side, 0, 0, AVATAR_DIMENSION_PX, AVATAR_DIMENSION_PX);

    const qualities = [0.9, 0.82, 0.72, 0.6, 0.48, 0.35, 0.25];
    for (const quality of qualities) {
      const bytes = await canvasToJpegBytes(canvas, quality);
      if (
        bytes.byteLength >= 4 &&
        bytes[0] === 0xff &&
        bytes[1] === 0xd8 &&
        bytes.byteLength <= MAX_AVATAR_JPEG_BYTES
      ) {
        return {
          base64: bytesToBase64(bytes),
          byteLength: bytes.byteLength,
          quality,
        };
      }
    }

    throw new Error('Encoded 256x256 JPEG exceeds the 128 KiB Switch profile icon limit.');
  } finally {
    bitmapToClose?.close();
  }
}
