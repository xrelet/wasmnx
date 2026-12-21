import type { GpuBackendKind } from './gpu_executor.ts';

const MAX_ADAPTER_LABEL_LENGTH = 26;

function truncateLabel(text: string, maxLen = MAX_ADAPTER_LABEL_LENGTH): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxLen) {
    return clean;
  }
  return `${clean.slice(0, maxLen - 1).trimEnd()}…`;
}

function normalizeVendorToken(token: string): string {
  const lower = token.trim().toLowerCase();
  if (!lower) return '';
  if (lower.includes('nvidia')) return 'NVIDIA';
  if (lower === 'amd' || lower === 'ati' || lower.includes('advanced micro devices')) return 'AMD';
  if (lower.includes('intel')) return 'Intel';
  if (lower.includes('apple')) return 'Apple';
  if (lower.includes('qualcomm')) return 'Qualcomm';
  if (lower === 'arm' || lower.startsWith('arm ')) return 'ARM';
  if (lower.includes('microsoft')) return 'Microsoft';
  if (lower.includes('google')) return 'Google';
  if (lower.includes('samsung')) return 'Samsung';
  if (lower.includes('broadcom')) return 'Broadcom';
  return token.trim().charAt(0).toUpperCase() + token.trim().slice(1);
}

function cleanRendererDevice(raw: string): string {
  let s = raw.trim();
  if (!s) return '';

  // Strip ANGLE Metal / Vulkan renderer prefixes.
  s = s.replace(/^ANGLE\s+(?:Metal|Vulkan|OpenGL|D3D\d*)\s+Renderer:\s*/i, '');
  s = s.replace(/^Vulkan\s+[\d.]+\s*\((.+)\)$/i, '$1');

  if (/\bswiftshader\b/i.test(s)) return 'SwiftShader';
  if (/\bllvmpipe\b/i.test(s)) return 'llvmpipe';
  if (/\bnvidia\b|\bgeforce\b|\bquadro\b|\btesla\b|\b(?:rtx|gtx)\s*\d/i.test(s)) {
    return 'NVIDIA';
  }

  // Remove trademark symbols and driver/PCI/backend parenthetical noise.
  s = s.replace(/(?:\(tm\)|\(r\)|™|®)/gi, '');
  let prev = '';
  while (prev !== s) {
    prev = s;
    s = s.replace(
      /\s*\([^()]*?(?:radeonsi|llvm|drm|mesa|aco|0x[0-9a-f]+|direct3d|d3d\d*|opengl|vulkan|metal|subzero|compat|driver|gallium|zink|swrast)[^()]*?\)/gi,
      '',
    );
    s = s.replace(/\(\s*\)/g, '');
  }

  // Strip noisy bus/shader-model/corporate suffixes.
  s = s.replace(
    /\b(?:direct3d\d*|d3d\d*|vs_\d+_\d+|ps_\d+_\d+|opengl(?:\s+es)?(?:\s*[\d.]+)?|pcie|sse\d*|mmx|3dnow!|graphics|gpu|corporation|corp\.?|inc\.?|technologies|technology|mobile|laptop|series)\b/gi,
    '',
  );

  s = s.replace(/[,;/]+$/g, '').replace(/\s+/g, ' ').trim();

  // Normalize leading vendor casing and collapse duplicate vendor prefixes (e.g. "AMD AMD Radeon ...").
  s = s.replace(/^(amd|ati)\b/i, 'AMD');
  s = s.replace(/^intel\b/i, 'Intel');
  s = s.replace(/^apple\b/i, 'Apple');
  s = s.replace(/^qualcomm\b/i, 'Qualcomm');
  s = s.replace(/^arm\b/i, 'ARM');
  s = s.replace(/^(AMD|Intel|Apple|Qualcomm|ARM)\s+\1\b/i, '$1');

  return s.trim();
}

function extractAngleDevice(raw: string): string | null {
  const angleIdx = raw.indexOf('ANGLE (');
  if (angleIdx < 0) return null;
  let start = angleIdx + 'ANGLE ('.length;
  let depth = 1;
  let end = start;
  while (end < raw.length && depth > 0) {
    const ch = raw[end];
    if (ch === '(') depth += 1;
    else if (ch === ')') depth -= 1;
    if (depth > 0) end += 1;
  }
  const inner = raw.slice(start, end);
  // Split top-level commas (outside nested parentheses).
  const fields: string[] = [];
  let cur = '';
  let nest = 0;
  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i]!;
    if (ch === '(') nest += 1;
    else if (ch === ')' && nest > 0) nest -= 1;
    if (ch === ',' && nest === 0) {
      fields.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) fields.push(cur.trim());

  if (fields.length >= 2) {
    const vendor = normalizeVendorToken(fields[0]!);
    const device = cleanRendererDevice(fields[1]!);
    if (vendor === 'NVIDIA' || device === 'NVIDIA') return 'NVIDIA';
    if (device === 'SwiftShader' || device === 'llvmpipe') return device;
    if (!device) return vendor;
    if (vendor && vendor !== 'Google' && !device.toLowerCase().startsWith(vendor.toLowerCase())) {
      return `${vendor} ${device}`;
    }
    return device;
  }
  return cleanRendererDevice(inner);
}

/**
 * Formats a raw WebGPU or WebGL2 adapter/renderer description into a concise
 * label suitable for status bars and summary rows.
 */
export function formatGpuAdapterLabel(raw: string | null | undefined): string {
  const clean = (raw ?? '').trim();
  if (
    !clean ||
    clean.toLowerCase() === 'uninitialized' ||
    clean.toLowerCase() === 'not initialized'
  ) {
    return '';
  }

  // Handle WebGL2 ANGLE strings first.
  const fromAngle = extractAngleDevice(clean);
  if (fromAngle !== null) {
    return truncateLabel(fromAngle);
  }

  // Handle slash-separated WebGPU ("vendor / arch / description") or WebGL2 ("vendor / renderer") strings.
  const parts = clean
    .split('/')
    .map((p) => p.trim())
    .filter(Boolean);

  if (parts.length === 0) {
    return '';
  }

  const vendor = normalizeVendorToken(parts[0]!);
  if (vendor === 'NVIDIA' || /\bnvidia\b/i.test(clean)) {
    return 'NVIDIA';
  }
  if (/\bswiftshader\b/i.test(clean)) {
    return 'SwiftShader';
  }
  if (/\bllvmpipe\b/i.test(clean)) {
    return 'llvmpipe';
  }

  if (vendor === 'AMD') {
    const second = parts[1] ?? '';
    const third = parts[2] ?? '';
    if (/^(?:rdna|gcn|cdna)[-_\s]*[\d.]+/i.test(second)) {
      return truncateLabel(`AMD ${second.toUpperCase()}`);
    }
    const cleanedSecond = cleanRendererDevice(second);
    if (cleanedSecond && !/^common[-_\s]*\d*$/i.test(cleanedSecond)) {
      const prefixed = cleanedSecond.toLowerCase().startsWith('amd')
        ? cleanedSecond
        : `AMD ${cleanedSecond}`;
      return truncateLabel(prefixed);
    }
    const cleanedThird = cleanRendererDevice(third);
    if (cleanedThird) {
      const prefixed = cleanedThird.toLowerCase().startsWith('amd')
        ? cleanedThird
        : `AMD ${cleanedThird}`;
      return truncateLabel(prefixed);
    }
    return 'AMD';
  }

  // Other vendors (Intel, Apple, ARM, Qualcomm, etc.)
  const detailRaw = parts[1] ?? '';
  const detail = detailRaw
    ? /^(?:gen|xe|metal|valhall|mali|adreno|common)/i.test(detailRaw)
      ? detailRaw.replace(/^[a-z]/, (c) => c.toUpperCase()).replace(/lp$/i, 'LP')
      : cleanRendererDevice(detailRaw)
    : '';

  if (detail && !/^common[-_\s]*\d*$/i.test(detail)) {
    if (vendor === 'Google' || detail.toLowerCase().startsWith(vendor.toLowerCase())) {
      return truncateLabel(detail);
    }
    return truncateLabel(`${vendor} ${detail}`);
  }

  return truncateLabel(vendor || cleanRendererDevice(clean));
}

export function formatGpuStatusSummary(
  backend: GpuBackendKind,
  adapter: string,
  initialized: boolean,
): string {
  const prefix = backend === 'webgl2' ? 'WebGL2' : 'WebGPU';
  if (!initialized) {
    return `${prefix} (not ready)`;
  }
  const label = formatGpuAdapterLabel(adapter);
  return label ? `${prefix} · ${label}` : prefix;
}
