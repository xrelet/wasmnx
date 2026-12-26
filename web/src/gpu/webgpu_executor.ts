import {
  GPU_CMD_OFFSETS,
  GPU_CMD_SIZES,
  GPU_PIPELINE_FLAG_DEPTH_CLAMP,
  GPU_PIPELINE_FLAG_PER_RT_WRITE_MASK,
  GPU_COPY_FLAG_APPLY_DST_SWIZZLE,
  GPU_COPY_FLAG_LINEAR_FILTER,
  GPU_PRESENT_FLAG_FLIP_Y,
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuCmdStreamReader,
  GpuFormat,
  GpuIndexType,
  GpuShaderStage,
  uniformBank,
  GpuTextureTarget,
  GpuTopology,
  getGpuFormatInfo,
  gpuFormatRawVertexBytes,
  gpuFormatToVertexFormat,
  gpuFormatVertexComponents,
  gpuTopologyToWebGpu,
  isGpuFormatScaledToFloat,
  type StreamPacketCursor,
} from './gpu_cmd_types.ts';
import { coversWholeSubresource, DepthBlitter } from './depth_blit.ts';
import { countsSamplesExactly, SampleCounter, type SampleReportCallback } from './sample_counter.ts';
import { TargetReader, type TargetPixelsCallback } from './target_reader.ts';
import { IntegerTextureResolver, ScaledBlitter } from './texture_blit.ts';
import {
  type AstcRecompressMode,
  type BcnEncodeFn,
  type BcStorage,
  type BcTranscodeFn,
  type GpuBackendKind,
  type GpuErrorCallback,
  type GpuExecutor,
  type GpuExecutorStats,
  type GpuSyncCallback,
  type VideoCropRect,
} from './gpu_executor.ts';
import { decodeAstcToRgba8 } from './astc_decode.ts';
import { BcBlockDecoder } from './bc_block_decoder.ts';
import { bcStorageFor, bcStorageTextureFormat, packSwizzle } from './bc_storage.ts';
import {
  convert16BitToRgba8,
  convertRg11b10FloatToRgba16Float,
  convertFloat32ToFloat16,
  convertSnorm8ToFloat16,
  decodeBc4ToRgba8,
  decodeBc5ToRgba8,
  deswizzleTegraBlockLinear,
  expandFloatToSwizzledRgba16f,
  expandUnormToSwizzledRgba8,
  type FloatSwizzleSourceKind,
  type NvnSwizzleQuad,
  unpackNvnSwizzle,
} from './tegra_swizzle.ts';
import type { PipelineCache } from './pipeline_cache.ts';
import { BindGroupCache, BindGroupDraft, BindKind } from './bind_group_cache.ts';
import { filterInShader, isFloat32Format, type ManualFilter } from './manual_filter.ts';
import { FrameTrace, type FrameTraceResult } from './frame_trace.ts';
import { TargetHistory } from './target_history.ts';
import { VertexRepackCache, type VertexRepackSource } from './vertex_repack_cache.ts';

export type {
  GpuBackendKind,
  GpuErrorCallback,
  GpuExecutor,
  GpuExecutorStats,
  GpuSyncCallback,
  VideoCropRect,
};

export type WgslBindingKind =
  | 'uniform'
  | 'storage'
  | 'texture'
  | 'sampler'
  | 'sampler-comparison';

export type WgslTextureDimension =
  | '1d'
  | '2d'
  | '2d-array'
  | '3d'
  | 'cube'
  | 'cube-array';

export interface WgslBindingInfo {
  group: number;
  binding: number;
  kind: WgslBindingKind;
  minBytes: number;
  writable?: boolean;
  textureDimension?: WgslTextureDimension;
  isDepthTexture?: boolean;
  /** The shader filters this texture itself, so formats the GPU can't filter fit too. */
  filtersInShader?: boolean;
  isIntegerTexture?: boolean;
  isMultisampled?: boolean;
}

export interface WgslVertexInputInfo {
  location: number;
  wgslType: string;
  vertexFormat: GPUVertexFormat;
}

interface WgslStageLocationInfo {
  location: number;
  wgslType: string;
  interpolateAttr: string;
}

function stripWgslComments(wgsl: string): string {
  return wgsl
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/[^\n]*/g, '');
}

function extractBalancedParens(
  src: string,
  openParenIdx: number,
): { content: string; closeIdx: number } | null {
  if (src[openParenIdx] !== '(') {
    return null;
  }
  let depth = 0;
  for (let i = openParenIdx; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === '(') {
      depth += 1;
    } else if (ch === ')') {
      depth -= 1;
      if (depth === 0) {
        return { content: src.slice(openParenIdx + 1, i), closeIdx: i };
      }
    }
  }
  return null;
}

function splitTopLevelComma(src: string): string[] {
  const parts: string[] = [];
  let parenDepth = 0;
  let angleDepth = 0;
  let start = 0;
  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === '(') {
      parenDepth += 1;
    } else if (ch === ')') {
      parenDepth = Math.max(0, parenDepth - 1);
    } else if (ch === '<') {
      angleDepth += 1;
    } else if (ch === '>') {
      angleDepth = Math.max(0, angleDepth - 1);
    } else if (ch === ',' && parenDepth === 0 && angleDepth === 0) {
      const part = src.slice(start, i).trim();
      if (part.length > 0) {
        parts.push(part);
      }
      start = i + 1;
    }
  }
  const tail = src.slice(start).trim();
  if (tail.length > 0) {
    parts.push(tail);
  }
  return parts;
}

function wgslTypeToVertexFormat(wgslType: string, narrowScalar = false): GPUVertexFormat {
  const compact = wgslType.replace(/\s+/g, '');
  if (compact === 'u32' || /^vec[234](?:<u32>|u)$/.test(compact)) {
    return narrowScalar ? 'uint32' : 'uint32x4';
  }
  if (compact === 'i32' || /^vec[234](?:<i32>|i)$/.test(compact)) {
    return narrowScalar ? 'sint32' : 'sint32x4';
  }
  return narrowScalar ? 'float32' : 'float32x4';
}

function isWgslIntegerType(wgslType: string): boolean {
  const compact = wgslType.replace(/\s+/g, '');
  return (
    compact === 'u32' ||
    compact === 'i32' ||
    /^vec[234](?:<[ui]32>|[ui])$/.test(compact)
  );
}

function vertexFormatByteSize(format: GPUVertexFormat): number {
  switch (format) {
    case 'uint8x2':
    case 'sint8x2':
    case 'unorm8x2':
    case 'snorm8x2':
      return 2;
    case 'uint8x4':
    case 'sint8x4':
    case 'unorm8x4':
    case 'snorm8x4':
    case 'uint16x2':
    case 'sint16x2':
    case 'unorm16x2':
    case 'snorm16x2':
    case 'float16x2':
    case 'float32':
    case 'uint32':
    case 'sint32':
    case 'unorm10-10-10-2':
      return 4;
    case 'uint16x4':
    case 'sint16x4':
    case 'unorm16x4':
    case 'snorm16x4':
    case 'float16x4':
    case 'float32x2':
    case 'uint32x2':
    case 'sint32x2':
      return 8;
    case 'float32x3':
    case 'uint32x3':
    case 'sint32x3':
      return 12;
    case 'float32x4':
    case 'uint32x4':
    case 'sint32x4':
      return 16;
    default:
      return 16;
  }
}

function parseWgslStructLocations(
  stripped: string,
  structName: string,
): WgslStageLocationInfo[] {
  const structRe = new RegExp(`\\bstruct\\s+${structName}\\s*\\{`);
  const match = structRe.exec(stripped);
  if (!match) {
    return [];
  }
  const openBrace = match.index + match[0].length - 1;
  let depth = 0;
  let closeBrace = -1;
  for (let i = openBrace; i < stripped.length; i += 1) {
    const ch = stripped[i];
    if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        closeBrace = i;
        break;
      }
    }
  }
  if (closeBrace < 0) {
    return [];
  }

  const body = stripped.slice(openBrace + 1, closeBrace);
  const fields = splitTopLevelComma(body);
  const out: WgslStageLocationInfo[] = [];
  for (const field of fields) {
    const locMatch = field.match(/@location\(\s*(\d+)\s*\)/);
    if (!locMatch) {
      continue;
    }
    const colonIdx = field.indexOf(':');
    if (colonIdx < 0) {
      continue;
    }
    const wgslType = field.slice(colonIdx + 1).trim();
    if (!wgslType) {
      continue;
    }
    const interpMatch = field.match(/@interpolate\([^)]*\)/);
    out.push({
      location: Number(locMatch[1]),
      wgslType,
      interpolateAttr: interpMatch ? interpMatch[0] : '',
    });
  }
  return out;
}

function parseWgslEntryInputs(
  wgsl: string,
  stageAttr: '@vertex' | '@fragment',
): WgslStageLocationInfo[] {
  const stripped = stripWgslComments(wgsl);
  const entryRe = new RegExp(
    `${stageAttr}(?:\\s+@[A-Za-z_][A-Za-z0-9_]*(?:\\([^)]*\\))?)*\\s+fn\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\(`,
  );
  const entryMatch = entryRe.exec(stripped);
  if (!entryMatch) {
    return [];
  }
  const openParenIdx = entryMatch.index + entryMatch[0].length - 1;
  const parens = extractBalancedParens(stripped, openParenIdx);
  if (!parens) {
    return [];
  }

  const byLocation = new Map<number, WgslStageLocationInfo>();
  const params = splitTopLevelComma(parens.content);
  for (const param of params) {
    const locMatch = param.match(/@location\(\s*(\d+)\s*\)/);
    if (locMatch) {
      const colonIdx = param.indexOf(':');
      if (colonIdx < 0) {
        continue;
      }
      const wgslType = param.slice(colonIdx + 1).trim();
      if (!wgslType) {
        continue;
      }
      const location = Number(locMatch[1]);
      const interpMatch = param.match(/@interpolate\([^)]*\)/);
      if (!byLocation.has(location)) {
        byLocation.set(location, {
          location,
          wgslType,
          interpolateAttr: interpMatch ? interpMatch[0] : '',
        });
      }
      continue;
    }

    if (/@builtin\s*\(/.test(param)) {
      continue;
    }

    const colonIdx = param.indexOf(':');
    if (colonIdx < 0) {
      continue;
    }
    const typeName = param.slice(colonIdx + 1).trim();
    if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(typeName)) {
      for (const field of parseWgslStructLocations(stripped, typeName)) {
        if (!byLocation.has(field.location)) {
          byLocation.set(field.location, field);
        }
      }
    }
  }

  return Array.from(byLocation.values()).sort((a, b) => a.location - b.location);
}

export function parseWgslVertexInputs(wgsl: string): WgslVertexInputInfo[] {
  return parseWgslEntryInputs(wgsl, '@vertex').map((entry) => ({
    location: entry.location,
    wgslType: entry.wgslType,
    vertexFormat: wgslTypeToVertexFormat(entry.wgslType),
  }));
}

function parseWgslStageOutputs(
  wgsl: string,
  stageAttr: '@vertex' | '@fragment',
): {
  returnStructName: string | null;
  outputs: WgslStageLocationInfo[];
  authoritative: boolean;
} {
  const stripped = stripWgslComments(wgsl);
  const escapedAttr = stageAttr.replace('@', '\\@');
  const entryRe = new RegExp(
    `${escapedAttr}(?:\\s+@[A-Za-z_][A-Za-z0-9_]*(?:\\([^)]*\\))?)*\\s+fn\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\(`,
  );
  const entryMatch = entryRe.exec(stripped);
  if (!entryMatch) {
    return { returnStructName: null, outputs: [], authoritative: false };
  }
  const openParenIdx = entryMatch.index + entryMatch[0].length - 1;
  const parens = extractBalancedParens(stripped, openParenIdx);
  if (!parens) {
    return { returnStructName: null, outputs: [], authoritative: false };
  }

  const afterParams = stripped.slice(parens.closeIdx + 1);
  if (/^\s*\{/.test(afterParams)) {
    return { returnStructName: null, outputs: [], authoritative: true };
  }
  const retMatch = afterParams.match(/^\s*->\s*([^\{]+)/);
  if (!retMatch) {
    return { returnStructName: null, outputs: [], authoritative: false };
  }
  const retClause = retMatch[1]!.trim();
  const locMatch = retClause.match(/@location\(\s*(\d+)\s*\)/);
  if (locMatch) {
    const cleanedType = retClause.replace(/@[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?/g, '').trim();
    const interpMatch = retClause.match(/@interpolate\([^)]*\)/);
    return {
      returnStructName: null,
      outputs: cleanedType
        ? [
            {
              location: Number(locMatch[1]),
              wgslType: cleanedType,
              interpolateAttr: interpMatch ? interpMatch[0] : '',
            },
          ]
        : [],
      authoritative: Boolean(cleanedType),
    };
  }
  if (/@builtin\s*\(/.test(retClause)) {
    return { returnStructName: null, outputs: [], authoritative: true };
  }
  if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(retClause)) {
    const structDefined = new RegExp(`\\bstruct\\s+${retClause}\\s*\\{`).test(stripped);
    return {
      returnStructName: retClause,
      outputs: parseWgslStructLocations(stripped, retClause),
      authoritative: structDefined,
    };
  }
  return { returnStructName: null, outputs: [], authoritative: false };
}

function normalizeWgslInterpolateAttr(attr: string): string {
  const trimmed = attr.replace(/\s+/g, '');
  if (!trimmed || trimmed === '@interpolate(perspective)' || trimmed === '@interpolate(perspective,center)') {
    return '';
  }
  return trimmed;
}

/**
 * Maxwell colour outputs are untyped registers, so translated fragment shaders always declare
 * vec4<f32> outputs. Integer render targets need integer outputs: give the entry point an
 * integer-typed copy of its output struct and bitcast the raw register bits into it.
 */
export function patchFragmentShaderForIntegerTargets(
  wgsl: string,
  returnStructName: string,
  intLocations: ReadonlyMap<number, 'u32' | 'i32'>,
): string | null {
  if (intLocations.size === 0) return null;
  const structRe = new RegExp(`\\bstruct\\s+${returnStructName}\\s*\\{`);
  const match = structRe.exec(wgsl);
  if (!match) return null;
  const openBrace = match.index + match[0].length - 1;
  const closeBrace = wgsl.indexOf('}', openBrace);
  if (closeBrace < 0) return null;
  const members = wgsl
    .slice(openBrace + 1, closeBrace)
    .split(',')
    .map((m) => m.trim())
    .filter((m) => m.length > 0);
  const plainMembers: string[] = [];
  const intMembers: string[] = [];
  const converts: string[] = [];
  let changed = false;
  for (const member of members) {
    const m = /^((?:@\w+(?:\([^)]*\))?\s*)*)([A-Za-z_]\w*)\s*:\s*(.+)$/.exec(member);
    if (!m) return null;
    const attrs = m[1].trim();
    const name = m[2];
    const type = m[3].trim();
    plainMembers.push(`  ${name}: ${type},`);
    const loc = /@location\(\s*(\d+)\s*\)/.exec(attrs);
    const scalar = loc ? intLocations.get(Number(loc[1])) : undefined;
    if (scalar && /^(?:vec[234]<f32>|f32)$/.test(type)) {
      const intType = type.replace('f32', scalar);
      intMembers.push(`  ${attrs} ${name}: ${intType},`);
      converts.push(`  o.${name} = bitcast<${intType}>(r.${name});`);
      changed = true;
    } else {
      intMembers.push(`  ${attrs} ${name}: ${type},`);
      converts.push(`  o.${name} = r.${name};`);
    }
  }
  if (!changed) return null;
  const intName = `${returnStructName}WasmnxInt`;
  const sigRe = new RegExp(`(fn\\s+main\\s*\\([\\s\\S]*?\\)\\s*->\\s*)${returnStructName}\\b(\\s*\\{)`);
  const sig = sigRe.exec(wgsl);
  if (!sig) return null;
  const bodyStart = sig.index + sig[0].length - 1;
  let depth = 0;
  let bodyEnd = -1;
  for (let i = bodyStart; i < wgsl.length; i += 1) {
    if (wgsl[i] === '{') depth += 1;
    else if (wgsl[i] === '}') {
      depth -= 1;
      if (depth === 0) {
        bodyEnd = i;
        break;
      }
    }
  }
  if (bodyEnd < 0) return null;
  const body = wgsl
    .slice(bodyStart, bodyEnd + 1)
    .replace(/\breturn\s+([A-Za-z_]\w*)\s*;/g, 'return wasmnx_int_outputs($1);');
  const header =
    `struct ${returnStructName} {\n${plainMembers.join('\n')}\n}\n` +
    `struct ${intName} {\n${intMembers.join('\n')}\n}\n` +
    `fn wasmnx_int_outputs(r: ${returnStructName}) -> ${intName} {\n  var o: ${intName};\n${converts.join('\n')}\n  return o;\n}\n`;
  return (
    wgsl.slice(0, match.index) +
    header +
    wgsl.slice(closeBrace + 1, sig.index) +
    sig[1] +
    intName +
    ' ' +
    body +
    wgsl.slice(bodyEnd + 1)
  );
}

export function patchVertexShaderForFragmentInputs(
  wgsl: string,
  returnStructName: string,
  missing: readonly WgslStageLocationInfo[],
  interpUpdates: readonly { location: number; interpolateAttr: string }[],
): string | null {
  if (missing.length === 0 && interpUpdates.length === 0) {
    return null;
  }
  const stripped = stripWgslComments(wgsl);
  if (missing.length > 0 && new RegExp(`\\b${returnStructName}\\s*\\(`).test(stripped)) {
    return null;
  }
  const structRe = new RegExp(`\\bstruct\\s+${returnStructName}\\s*\\{`);
  const match = structRe.exec(wgsl);
  if (!match) {
    return null;
  }
  const openBrace = match.index + match[0].length - 1;
  let depth = 0;
  let closeBrace = -1;
  for (let i = openBrace; i < wgsl.length; i += 1) {
    const ch = wgsl[i];
    if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        closeBrace = i;
        break;
      }
    }
  }
  if (closeBrace < 0) {
    return null;
  }

  let structBody = wgsl.slice(openBrace + 1, closeBrace);
  for (const upd of interpUpdates) {
    // Match the field declaration containing @location(N) and normalize @interpolate(...)
    // whether it appeared before or after @location(N).
    const fieldRe = new RegExp(
      `([^,;}]*@location\\(\\s*${upd.location}\\s*\\)[^,;}]*)`,
    );
    structBody = structBody.replace(fieldRe, (fieldDecl: string) => {
      const withoutInterp = fieldDecl.replace(/@interpolate\([^)]*\)\s*/g, '');
      const interpPrefix = upd.interpolateAttr ? ` ${upd.interpolateAttr}` : '';
      return withoutInterp.replace(
        new RegExp(`(@location\\(\\s*${upd.location}\\s*\\))`),
        `$1${interpPrefix}`,
      );
    });
  }

  if (missing.length > 0) {
    const bodyBeforeClose = stripWgslComments(structBody).trimEnd();
    const needsLeadingComma = bodyBeforeClose.length > 0 && !bodyBeforeClose.endsWith(',');
    const extraLines = missing.map((item) => {
      const interp =
        item.interpolateAttr ||
        (isWgslIntegerType(item.wgslType) ? '@interpolate(flat)' : '');
      const interpPrefix = interp ? `${interp} ` : '';
      return `  @location(${item.location}) ${interpPrefix}wasmnx_pad_out_${item.location}: ${item.wgslType},`;
    });
    structBody = `${structBody}${needsLeadingComma ? ',' : ''}\n${extraLines.join('\n')}\n`;
  }

  return `${wgsl.slice(0, openBrace + 1)}${structBody}${wgsl.slice(closeBrace)}`;
}

type WgslScalarKind = 'f32' | 'u32' | 'i32';

function vertexFormatScalarKind(format: GPUVertexFormat): WgslScalarKind {
  if (format.startsWith('uint')) return 'u32';
  if (format.startsWith('sint')) return 'i32';
  return 'f32';
}

function wgslTypeScalarKind(wgslType: string): WgslScalarKind {
  const t = wgslType.replace(/\s+/g, '');
  if (t === 'u32' || t.includes('<u32>') || t.endsWith('u')) return 'u32';
  if (t === 'i32' || t.includes('<i32>') || t.endsWith('i')) return 'i32';
  return 'f32';
}

function replaceWgslTypeScalar(wgslType: string, target: WgslScalarKind): string {
  const t = wgslType.replace(/\s+/g, '');
  const vecMatch = t.match(/^(vec[234])<(?:f32|f16|i32|u32)>$/);
  if (vecMatch) {
    return `${vecMatch[1]}<${target}>`;
  }
  const shortVecMatch = t.match(/^(vec[234])[fhiu]$/);
  if (shortVecMatch) {
    return `${shortVecMatch[1]}<${target}>`;
  }
  if (t === 'f32' || t === 'f16' || t === 'i32' || t === 'u32') {
    return target;
  }
  return wgslType;
}

export interface VertexFormatPatch {
  location: number;
  targetScalar: WgslScalarKind;
  mode?: 'bitcast' | 'float';
  unpack?: 'snorm10x3a2' | 'uint10x3a2' | 'sint10x3a2' | 'uscaled10x3a2' | 'sscaled10x3a2';
  componentCount?: number;
}

function wgslTypeComponentCount(wgslType: string): 1 | 2 | 3 | 4 {
  const n = wgslType.replace(/\s+/g, '');
  if (n.startsWith('vec4')) return 4;
  if (n.startsWith('vec3')) return 3;
  if (n.startsWith('vec2')) return 2;
  return 1;
}

function wgslFloatVecType(comps: 1 | 2 | 3 | 4): string {
  return comps === 1 ? 'f32' : `vec${comps}<f32>`;
}

function wgslMaskVecLanes(
  expr: string,
  scalar: WgslScalarKind,
  origComps: 1 | 2 | 3 | 4,
  rawComps: number | undefined,
): string {
  if (rawComps !== 1 && rawComps !== 3) {
    return expr;
  }
  const zero = scalar === 'f32' ? '0.0f' : scalar === 'u32' ? '0u' : '0i';
  const one = scalar === 'f32' ? '1.0f' : scalar === 'u32' ? '1u' : '1i';
  if (rawComps === 1) {
    if (origComps === 4) return `vec4<${scalar}>(${expr}.x, ${zero}, ${zero}, ${one})`;
    if (origComps === 3) return `vec3<${scalar}>(${expr}.x, ${zero}, ${zero})`;
    if (origComps === 2) return `vec2<${scalar}>(${expr}.x, ${zero})`;
    return expr;
  }
  if (origComps === 4) return `vec4<${scalar}>(${expr}.xyz, ${one})`;
  return expr;
}

export function patchVertexShaderForVertexFormats(
  wgsl: string,
  mismatches: ReadonlyArray<VertexFormatPatch>,
): string | null {
  if (mismatches.length === 0) {
    return null;
  }
  const byLoc = new Map<number, VertexFormatPatch>();
  for (const m of mismatches) {
    byLoc.set(m.location, m);
  }
  const entryRe =
    /@vertex(?:\s+@[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)*\s+fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(/;
  const entryMatch = entryRe.exec(wgsl);
  if (!entryMatch) {
    return null;
  }
  const openParenIdx = entryMatch.index + entryMatch[0].length - 1;
  const parens = extractBalancedParens(wgsl, openParenIdx);
  if (!parens) {
    return null;
  }
  const openBraceIdx = wgsl.indexOf('{', parens.closeIdx + 1);
  if (openBraceIdx < 0) {
    return null;
  }

  const params = splitTopLevelComma(parens.content);
  const preamble: string[] = [];
  let changed = false;

  const patchedParams = params.map((rawParam) => {
    const locMatch = rawParam.match(/@location\(\s*(\d+)\s*\)/);
    if (!locMatch) {
      return rawParam;
    }
    const loc = Number(locMatch[1]);
    const patch = byLoc.get(loc);
    if (!patch) {
      return rawParam;
    }
    const declMatch = rawParam.match(
      /^([\s\S]*?)([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<> \t]+?)\s*$/,
    );
    if (!declMatch) {
      return rawParam;
    }
    const attrsPrefix = declMatch[1]!;
    const paramName = declMatch[2]!;
    const origType = declMatch[3]!.trim();
    const origScalar = wgslTypeScalarKind(origType);
    const origComps = wgslTypeComponentCount(origType);
    const syntheticName = `wasmnx_vi_${loc}`;
    const swiz = origComps === 4 ? '' : origComps === 3 ? '.xyz' : origComps === 2 ? '.xy' : '.x';

    if (patch.unpack) {
      changed = true;
      const uvar = `wasmnx_vi_u_${loc}`;
      let unpackedScalar: WgslScalarKind = 'f32';
      if (patch.unpack === 'snorm10x3a2') {
        preamble.push(
          `  let wasmnx_vi_s_${loc}: i32 = bitcast<i32>(${syntheticName});`,
          `  let ${uvar}: vec4<f32> = vec4<f32>(`,
          `    clamp(f32(extractBits(wasmnx_vi_s_${loc}, 0u, 10u)) / 511.0f, -1.0f, 1.0f),`,
          `    clamp(f32(extractBits(wasmnx_vi_s_${loc}, 10u, 10u)) / 511.0f, -1.0f, 1.0f),`,
          `    clamp(f32(extractBits(wasmnx_vi_s_${loc}, 20u, 10u)) / 511.0f, -1.0f, 1.0f),`,
          `    clamp(f32(extractBits(wasmnx_vi_s_${loc}, 30u, 2u)), -1.0f, 1.0f),`,
          `  );`,
        );
      } else if (patch.unpack === 'uscaled10x3a2') {
        preamble.push(
          `  let ${uvar}: vec4<f32> = vec4<f32>(`,
          `    f32(extractBits(${syntheticName}, 0u, 10u)),`,
          `    f32(extractBits(${syntheticName}, 10u, 10u)),`,
          `    f32(extractBits(${syntheticName}, 20u, 10u)),`,
          `    f32(extractBits(${syntheticName}, 30u, 2u)),`,
          `  );`,
        );
      } else if (patch.unpack === 'sscaled10x3a2') {
        preamble.push(
          `  let wasmnx_vi_s_${loc}: i32 = bitcast<i32>(${syntheticName});`,
          `  let ${uvar}: vec4<f32> = vec4<f32>(`,
          `    f32(extractBits(wasmnx_vi_s_${loc}, 0u, 10u)),`,
          `    f32(extractBits(wasmnx_vi_s_${loc}, 10u, 10u)),`,
          `    f32(extractBits(wasmnx_vi_s_${loc}, 20u, 10u)),`,
          `    f32(extractBits(wasmnx_vi_s_${loc}, 30u, 2u)),`,
          `  );`,
        );
      } else if (patch.unpack === 'uint10x3a2') {
        unpackedScalar = 'u32';
        preamble.push(
          `  let ${uvar}: vec4<u32> = vec4<u32>(`,
          `    extractBits(${syntheticName}, 0u, 10u),`,
          `    extractBits(${syntheticName}, 10u, 10u),`,
          `    extractBits(${syntheticName}, 20u, 10u),`,
          `    extractBits(${syntheticName}, 30u, 2u),`,
          `  );`,
        );
      } else {
        unpackedScalar = 'i32';
        preamble.push(
          `  let wasmnx_vi_s_${loc}: i32 = bitcast<i32>(${syntheticName});`,
          `  let ${uvar}: vec4<i32> = vec4<i32>(`,
          `    extractBits(wasmnx_vi_s_${loc}, 0u, 10u),`,
          `    extractBits(wasmnx_vi_s_${loc}, 10u, 10u),`,
          `    extractBits(wasmnx_vi_s_${loc}, 20u, 10u),`,
          `    extractBits(wasmnx_vi_s_${loc}, 30u, 2u),`,
          `  );`,
        );
      }
      const sliced = `${uvar}${swiz}`;
      const expr = origScalar === unpackedScalar ? sliced : `bitcast<${origType}>(${sliced})`;
      preamble.push(`  let ${paramName}: ${origType} = ${expr};`);
      return `${attrsPrefix}${syntheticName}: u32`;
    }

    const patchedType = replaceWgslTypeScalar(origType, patch.targetScalar);
    if (patch.mode === 'float') {
      changed = true;
      const floatType = wgslFloatVecType(origComps);
      const converted = `${floatType}(${syntheticName})`;
      const masked = wgslMaskVecLanes(converted, 'f32', origComps, patch.componentCount);
      const finalExpr = origScalar === 'f32' ? masked : `bitcast<${origType}>(${masked})`;
      preamble.push(`  let ${paramName}: ${origType} = ${finalExpr};`);
      return `${attrsPrefix}${syntheticName}: ${patchedType}`;
    }

    const needsLaneMask =
      (patch.componentCount === 1 && origComps > 1) ||
      (patch.componentCount === 3 && origComps === 4);
    if (patchedType === origType && !needsLaneMask) {
      return rawParam;
    }
    changed = true;
    const masked = wgslMaskVecLanes(
      syntheticName,
      patch.targetScalar,
      origComps,
      patch.componentCount,
    );
    const expr =
      patchedType === origType ? masked : `bitcast<${origType}>(${masked})`;
    preamble.push(`  let ${paramName}: ${origType} = ${expr};`);
    return `${attrsPrefix}${syntheticName}: ${patchedType}`;
  });

  if (!changed) {
    return null;
  }

  return (
    wgsl.slice(0, openParenIdx + 1) +
    patchedParams.join(', ') +
    wgsl.slice(parens.closeIdx, openBraceIdx + 1) +
    `\n${preamble.join('\n')}` +
    wgsl.slice(openBraceIdx + 1)
  );
}

export function parseWgslBindings(wgsl: string): WgslBindingInfo[] {
  const stripped = stripWgslComments(wgsl);
  const hasFunction = /\bfn\s+/.test(stripped);

  const declRe =
    /(?:@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\)|@binding\(\s*(\d+)\s*\)\s*@group\(\s*(\d+)\s*\))\s*var(?:\s*<\s*([^>]+)\s*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^;]+);/g;

  const byKey = new Map<string, WgslBindingInfo>();
  let match: RegExpExecArray | null;

  while ((match = declRe.exec(stripped)) !== null) {
    const group = Number(match[1] ?? match[4]);
    const binding = Number(match[2] ?? match[3]);
    const addrSpace = (match[5] ?? '').trim();
    const varName = (match[6] ?? '').trim();
    const typeStr = (match[7] ?? '').trim();

    if (hasFunction && varName.length > 0) {
      const rest = `${stripped.slice(0, match.index)} ${stripped.slice(match.index + match[0].length)}`;
      const refRe = new RegExp(`\\b${varName}\\b`);
      if (!refRe.test(rest)) {
        continue;
      }
    }

    let info: WgslBindingInfo | null = null;

    if (addrSpace.startsWith('uniform')) {
      let minBytes = 16;
      const arrMatch = typeStr.match(
        /array\s*<\s*(vec4|vec3|vec2|u32|i32|f32)(?:\s*<[^>]+>)?\s*,\s*(\d+)u?\s*>/,
      );
      if (arrMatch) {
        const elem = arrMatch[1]!;
        const count = Math.max(1, Number(arrMatch[2]));
        const stride = elem === 'vec4' || elem === 'vec3' ? 16 : elem === 'vec2' ? 8 : 4;
        minBytes = Math.max(16, count * stride);
      }
      info = { group, binding, kind: 'uniform', minBytes };
    } else if (addrSpace.startsWith('storage')) {
      info = {
        group,
        binding,
        kind: 'storage',
        minBytes: 16,
        writable: /\bread_write\b/.test(addrSpace),
      };
    } else if (typeStr.startsWith('texture_')) {
      const isDepthTexture = typeStr.startsWith('texture_depth_');
      const isMultisampled = typeStr.includes('multisampled');
      let textureDimension: WgslTextureDimension = '2d';
      if (typeStr.includes('cube_array')) {
        textureDimension = 'cube-array';
      } else if (typeStr.includes('2d_array')) {
        textureDimension = '2d-array';
      } else if (typeStr.includes('cube')) {
        textureDimension = 'cube';
      } else if (typeStr.includes('3d')) {
        textureDimension = '3d';
      } else if (typeStr.includes('1d')) {
        textureDimension = '1d';
      }
      info = {
        group,
        binding,
        kind: 'texture',
        minBytes: 0,
        textureDimension,
        isDepthTexture,
        isMultisampled,
        ...(/<\s*[ui]32\s*>/.test(typeStr) ? { isIntegerTexture: true } : {}),
      };
    } else if (typeStr === 'sampler_comparison') {
      info = { group, binding, kind: 'sampler-comparison', minBytes: 0 };
    } else if (typeStr === 'sampler') {
      info = { group, binding, kind: 'sampler', minBytes: 0 };
    }

    if (!info) {
      continue;
    }

    const key = `${group}:${binding}`;
    const existing = byKey.get(key);
    if (!existing) {
      byKey.set(key, info);
    } else if (info.minBytes > existing.minBytes) {
      existing.minBytes = info.minBytes;
    }
  }

  return Array.from(byKey.values()).sort((a, b) => a.group - b.group || a.binding - b.binding);
}

interface PoolEntry {
  id: number;
  /** Unique across recreated pool ids and guest processes. */
  uid: number;
  buffer: GPUBuffer | null;
  guestRamOffset: number;
  rawSize: number;
  size: number;
  allocatedSize: number;
  /** Zeroed bytes past allocatedSize, there so a large uniform block still fits near the end. */
  uniformTail: number;
  flags: number;
  needsInitialUpload: boolean;
  lastUploadOffset: number;
  lastUploadSize: number;
  lastUploadRamOffset: number;
  lastUploadStreamId: number;
}

interface DepthProxyEntry {
  texture: GPUTexture;
  attachmentView: GPUTextureView;
  width: number;
  height: number;
  syncedDepthClearGen: number;
  syncedStencilClearGen: number;
}

interface IntegerCopy {
  texture: GPUTexture;
  gen: number;
  views: Map<WgslTextureDimension, GPUTextureView>;
}

interface TextureEntry {
  id: number;
  texture: GPUTexture;
  view: GPUTextureView;
  view2dArray: GPUTextureView | null;
  viewCubeArray: GPUTextureView | null;
  attachmentView: GPUTextureView | null;
  altSrgbFormat: GPUTextureFormat | null;
  altSrgbAttachmentView: GPUTextureView | null;
  subAttachmentViews: Map<string, GPUTextureView> | null;
  presentView: GPUTextureView | null;
  feedbackCopy: GPUTexture | null;
  feedbackCopyView: GPUTextureView | null;
  feedbackCopyView2dArray: GPUTextureView | null;
  depthColorResolveTex: GPUTexture | null;
  depthColorResolveView: GPUTextureView | null;
  depthColorResolveView2dArray: GPUTextureView | null;
  depthWriteGen: number;
  depthColorResolvedGen: number;
  /** Counts writes, so the float copy of an integer texture is only refreshed after one. */
  colorWriteGen: number;
  integerCopy: IntegerCopy | null;
  width: number;
  height: number;
  depth: number;
  levels: number;
  /** Guest levels before the first one kept here. */
  skippedLevels: number;
  highestUploadedMip: number;
  layers: number;
  guestFormat: GpuFormat;
  webgpuFormat: GPUTextureFormat;
  target: GpuTextureTarget;
  isDepth: boolean;
  isStencil: boolean;
  isFallbackCompressed: boolean;
  swizzle: NvnSwizzleQuad | null;
  swizzleToRgba8: boolean;
  swizzleToRgba16f: FloatSwizzleSourceKind | null;
  decodeAstcToRgba8: boolean;
  recompressAstcToBcn: 'bc3' | 'bc7' | null;
  bcStorage: BcStorage | null;
  /** 1 for each `mip * layers + layer` without data in an ASTC texture, null once all have some. */
  emptyAstcParts: Uint8Array | null;
  promoteRg11b10ToRgba16f: boolean;
  promoteSnormToFloat16: 0 | 1 | 2 | 4;
  /** Channel count if 32-bit floats are stored as 16-bit ones, else 0. */
  halfFloatChannels: 0 | 1 | 2 | 4;
  depthClearGen: number;
  stencilClearGen: number;
  syncedDepthClearGen: number;
  syncedStencilClearGen: number;
  lastDepthClearValue: number;
  lastStencilClearValue: number;
  depthProxies: Map<string, DepthProxyEntry> | null;
}

interface SamplerEntry {
  /** Shared by every guest sampler with the same state. */
  uid: number;
  sampler: GPUSampler;
  isComparison: boolean;
  filter: ManualFilter;
}

interface ShaderSource {
  readonly wgsl: string;
  /** Compiled on first use. */
  readonly module: GPUShaderModule;
}

function lazyShader(device: GPUDevice, label: string, wgsl: string): ShaderSource {
  let module: GPUShaderModule | null = null;
  return {
    wgsl,
    get module(): GPUShaderModule {
      module ??= device.createShaderModule({ label, code: wgsl });
      return module;
    },
  };
}

interface ShaderEntry {
  id: number;
  stage: GpuShaderStage;
  module: GPUShaderModule;
  wgsl: string;
  unfilteredWgsl: string;
  bindings: WgslBindingInfo[];
  vertexInputs: WgslVertexInputInfo[];
  stageOutputs: WgslStageLocationInfo[];
  stageOutputsAuthoritative: boolean;
  returnStructName: string | null;
  stageInputs: WgslStageLocationInfo[];
  failed: boolean;
  reportedCompileError: boolean;
  patchedVariants: Map<string, ShaderSource>;
  shaderFilters: Map<number, ManualFilter>;
}

interface ByteRepackAttrib {
  srcOffset: number;
  dstOffset: number;
  copyBytes: number;
}

interface PackedVertexSource {
  guestStream: number;
  srcStride: number;
  copyBytes: number;
  dstOffset: number;
  repackAttribs?: ByteRepackAttrib[];
}

interface BoundVertexSlotLayout {
  guestStream: number;
  gpuSlot: number;
  arrayStride: number;
  rawStride: number;
  stepMode: GPUVertexStepMode;
  divisor: number;
  minElementBytes: number;
  needsByteRepack: boolean;
  packedSources?: PackedVertexSource[];
  /** Identifies the conversion this slot needs; equal layouts of different pipelines share it. */
  repackLayoutKey: string;
}

/** What binding resources needs to know about a pipeline, computed once per pipeline. */
interface PipelineBindInfo {
  uid: number;
  /** undefined until asked for, null when the auto layout has no such group. */
  layout0: GPUBindGroupLayout | null | undefined;
  layout1: GPUBindGroupLayout | null | undefined;
  group0: readonly MergedBinding[];
  group1: readonly MergedBinding[];
  hasWritableStorage: boolean;
}

interface ComputePipelineEntry {
  pipeline: GPUComputePipeline;
  bind: PipelineBindInfo;
}

interface RenderPipelineEntry {
  pipeline: GPURenderPipeline;
  bind: PipelineBindInfo;
  key: string;
  streamToSlot: Map<number, number>;
  slotLayouts: BoundVertexSlotLayout[];
  dummyVertexSlot: number;
}

interface ResolvedAttachments {
  colorTextures: Array<TextureEntry | null>;
  colorMips: number[];
  colorLayers: number[];
  depthTexture: TextureEntry | null;
  depthMip: number;
  depthLayer: number;
  width: number;
  height: number;
  hasAny: boolean;
  /** Per color slot, the format it is rendered as; null for an unused slot. */
  colorFormats: Array<GPUTextureFormat | null>;
  /** Stands for the color and depth formats in a pipeline lookup. */
  formatsId: number;
}

interface MergedBinding extends WgslBindingInfo {
  guestBinding: number;
  stages: GpuShaderStage[];
}

interface RwStorageWriteback {
  scratch: GPUBuffer;
  dstBuf: GPUBuffer;
  dstOffset: number;
  size: number;
}

interface VertexAttribDesc {
  location: number;
  stream: number;
  offset: number;
  format: GpuFormat;
}

interface VertexStreamDesc {
  stride: number;
  divisor: number;
}

interface BufferBinding {
  poolId: number;
  offset: number;
  size: number;
}

interface TextureSamplerBinding {
  texId: number;
  samplerId: number;
}

interface PipelineStateSnapshot {
  vsId: number;
  fsId: number;
  topology: GpuTopology;
  cullMode: number;
  frontFace: number;
  depthTest: number;
  depthWrite: number;
  depthFunc: number;
  blendEnable: number;
  blendSrcRgb: number;
  blendDstRgb: number;
  blendOpRgb: number;
  blendSrcA: number;
  blendDstA: number;
  blendOpA: number;
  colorWriteMask: number;
  perRtWriteMask: boolean;
  depthClamp: boolean;
  depthBias: number;
  depthBiasSlope: number;
  depthBiasClamp: number;
  /** Packed as in GpuCmdSetPipelineState, 0 when the test is off. */
  stencil: number;
  stencilMasks: number;
  stencilRef: number;
}

interface RenderTargetState {
  colorCount: number;
  colorTexIds: number[];
  colorViewFormats: number[];
  colorViewMips: number[];
  colorViewLayers: number[];
  depthTexId: number;
  depthViewMip: number;
  depthViewLayer: number;
  width: number;
  height: number;
}

interface PendingClearColor {
  r: number;
  g: number;
  b: number;
  a: number;
}

interface PendingClearDepth {
  depth: number;
  stencil: number;
  mask: number;
}

/** Longest time to wait for pipelines before showing a frame without some of its draws. */
const MAX_FRAME_HOLD_MS = 300;

interface ProcessGpuSlot {
  id: string;
  pools: Map<number, PoolEntry>;
  textures: Map<number, TextureEntry>;
  samplers: Map<number, SamplerEntry>;
  shaders: Map<number, ShaderEntry>;
  bindGroupCache: BindGroupCache;
  vertexAttribs: VertexAttribDesc[];
  vertexStreams: VertexStreamDesc[];
  vertexBuffers: Map<number, BufferBinding>;
  indexBuffer: (BufferBinding & { indexType: GpuIndexType }) | null;
  uniformBuffers: Map<number, BufferBinding>;
  storageBuffers: Map<number, BufferBinding>;
  textureSamplers: Map<number, TextureSamplerBinding>;
  rtState: RenderTargetState;
  viewport: { x: number; y: number; w: number; h: number; zNear: number; zFar: number };
  scissor: { x: number; y: number; w: number; h: number; active: boolean };
  pipelineState: PipelineStateSnapshot;
  pendingColorClears: Map<number, PendingClearColor>;
  pendingDepthClear: PendingClearDepth | null;
  lastPresentedTexId: number;
  lastPresentedFlipY: boolean;
  lastPresentedCropX: number;
  lastPresentedCropY: number;
  lastPresentedCropW: number;
  lastPresentedCropH: number;
}

const BLIT_WGSL = /* wgsl */ `
struct BlitParams {
  uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: BlitParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VsOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv = params.uv_rect.xy + uvs[vid] * params.uv_rect.zw;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSample(src_tex, src_sampler, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)));
}

@fragment
fn fs_main_opaque(in: VsOut) -> @location(0) vec4<f32> {
  let c = textureSample(src_tex, src_sampler, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)));
  return vec4<f32>(c.rgb, 1.0);
}
`;

// Fullscreen copy that applies an NVN component swizzle (0=zero, 1=one, 2..5=r,g,b,a).
const SWIZZLE_BLIT_WGSL = /* wgsl */ `
override SR: u32 = 2u;
override SG: u32 = 3u;
override SB: u32 = 4u;
override SA: u32 = 5u;
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

fn pick(code: u32, v: vec4f) -> f32 {
  switch code {
    case 0u: { return 0.0; }
    case 1u: { return 1.0; }
    case 2u: { return v.r; }
    case 3u: { return v.g; }
    case 4u: { return v.b; }
    default: { return v.a; }
  }
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let v = textureLoad(src, vec2i(pos.xy), 0);
  return vec4f(pick(SR, v), pick(SG, v), pick(SB, v), pick(SA, v));
}
`;

const EXTERNAL_VIDEO_BLIT_WGSL = /* wgsl */ `
struct VideoBlitParams {
  uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: VideoBlitParams;
@group(0) @binding(1) var src_video: texture_external;
@group(0) @binding(2) var src_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VsOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv = params.uv_rect.xy + uvs[vid] * params.uv_rect.zw;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSampleBaseClampToEdge(src_video, src_sampler, in.uv);
}
`;

const SELF_TEST_VS_WGSL = /* wgsl */ `
struct VsIn {
  @location(0) pos: vec2<f32>,
  @location(1) color: vec3<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec3<f32>,
};

@vertex
fn main(input: VsIn) -> VsOut {
  var out: VsOut;
  out.pos = vec4<f32>(input.pos, 0.0, 1.0);
  out.color = input.color;
  return out;
}
`;

const SELF_TEST_FS_WGSL = /* wgsl */ `
@fragment
fn main(@location(0) color: vec3<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(color, 1.0);
}
`;

const COMPARE_FUNCS: readonly GPUCompareFunction[] = [
  'never',
  'less',
  'equal',
  'less-equal',
  'greater',
  'not-equal',
  'greater-equal',
  'always',
];

const BLEND_FACTORS: readonly GPUBlendFactor[] = [
  'zero',
  'one',
  'src',
  'one-minus-src',
  'src-alpha',
  'one-minus-src-alpha',
  'dst-alpha',
  'one-minus-dst-alpha',
  'dst',
  'one-minus-dst',
  'src-alpha-saturated',
  'constant',
  'one-minus-constant',
];

const BLEND_OPS: readonly GPUBlendOperation[] = [
  'add',
  'subtract',
  'reverse-subtract',
  'min',
  'max',
];

const STENCIL_OPS: readonly GPUStencilOperation[] = [
  'keep',
  'zero',
  'replace',
  'increment-clamp',
  'decrement-clamp',
  'invert',
  'increment-wrap',
  'decrement-wrap',
];

const ADDRESS_MODES: readonly GPUAddressMode[] = [
  'repeat',
  'mirror-repeat',
  'clamp-to-edge',
];

function mapCompareFunc(code: number): GPUCompareFunction {
  return COMPARE_FUNCS[code] ?? 'less';
}

/** One face of the packed stencil state in GpuCmdSetPipelineState. */
function mapStencilFace(stencil: number, funcShift: number, opShift: number): GPUStencilFaceState {
  const op = (index: number) => STENCIL_OPS[(stencil >>> (opShift + index * 3)) & 7]!;
  return {
    compare: mapCompareFunc((stencil >>> funcShift) & 7),
    failOp: op(0),
    depthFailOp: op(1),
    passOp: op(2),
  };
}

function mapBlendFactor(code: number): GPUBlendFactor {
  return BLEND_FACTORS[code] ?? 'one';
}

function mapBlendOp(code: number): GPUBlendOperation {
  return BLEND_OPS[code] ?? 'add';
}

function mapAddressMode(code: number): GPUAddressMode {
  return ADDRESS_MODES[code] ?? 'clamp-to-edge';
}

/** Little-endian u64 as a number, without allocating a BigInt. */
function readU64(view: DataView, offset: number): number {
  return view.getUint32(offset, true) + view.getUint32(offset + 4, true) * 0x100000000;
}

function alignUp4(value: number): number {
  return (value + 3) & ~3;
}

function alignUp16(value: number): number {
  return (value + 15) & ~15;
}

function alignUp256(value: number): number {
  return (value + 255) & ~255;
}

const MAX_FALLBACK_SHADERS = 64;
/**
 * Larger output of the basic translator can take a driver minutes to compile. The browser ends its
 * GPU process long before that, and the game with it.
 */
const MAX_FALLBACK_WGSL_LENGTH = 512 * 1024;

/** A Maxwell program that needed the basic translator, as hex. */
export interface FallbackShader {
  id: number;
  stage: number;
  reason: string;
  code: string;
  constants: string;
}

const FS_GROUP0_COLLISION_OFFSET = 64;
const FS_GROUP1_COLLISION_OFFSET = 128;

function computeStageBindingCollisions(
  vs: ShaderEntry | undefined,
  fs: ShaderEntry | undefined,
): { group0: Set<number>; group1: Set<number> } {
  const group0 = new Set<number>();
  const group1 = new Set<number>();
  if (!vs || !fs) {
    return { group0, group1 };
  }
  const vsG0 = new Set<number>();
  const vsG1 = new Set<number>();
  for (const b of vs.bindings) {
    if (b.group === 0) vsG0.add(b.binding);
    else if (b.group === 1) vsG1.add(b.binding);
  }
  for (const b of fs.bindings) {
    if (b.group === 0 && vsG0.has(b.binding)) {
      group0.add(b.binding);
    } else if (b.group === 1 && vsG1.has(b.binding)) {
      group1.add(b.binding);
    }
  }
  return { group0, group1 };
}

function remapFragmentShaderCollisions(
  wgsl: string,
  group0Collisions: ReadonlySet<number>,
  group1Collisions: ReadonlySet<number>,
): string {
  if (group0Collisions.size === 0 && group1Collisions.size === 0) {
    return wgsl;
  }
  return wgsl.replace(
    /(@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\))|(@binding\(\s*(\d+)\s*\)\s*@group\(\s*(\d+)\s*\))/g,
    (full, _gb, g1, b1, _bg, b2, g2) => {
      const group = Number(g1 ?? g2);
      const binding = Number(b1 ?? b2);
      if (group === 0 && group0Collisions.has(binding)) {
        return `@group(0) @binding(${binding + FS_GROUP0_COLLISION_OFFSET})`;
      }
      if (group === 1 && group1Collisions.has(binding)) {
        return `@group(1) @binding(${binding + FS_GROUP1_COLLISION_OFFSET})`;
      }
      return full;
    },
  );
}

const DUMMY_UNIFORM_BYTES = 65536;
const INITIAL_UNIFORM_STAGING_BYTES = 262144;
const MAX_UNIFORM_BINDING_BYTES = 65536;
const MAX_BUFFER_ALLOC_BYTES = 256 * 1024 * 1024;
const MAX_STAGING_SLICE_BYTES = 16 * 1024 * 1024;
const MAX_UNIFORM_STAGING_BYTES = 32 * 1024 * 1024;
const MAX_SINGLE_TEXTURE_BYTES = 128 * 1024 * 1024;
const NVN_POOL_FLAG_PHYSICAL = 0x100;
const NVN_POOL_FLAG_VIRTUAL = 0x200;
const NON_RENDERABLE_FORMATS = new Set<GPUTextureFormat>([
  'r8snorm',
  'rg8snorm',
  'rgba8snorm',
  'rgb9e5ufloat',
]);

function textureTargetToViewDimension(target: GpuTextureTarget): WgslTextureDimension {
  switch (target) {
    case GpuTextureTarget.Tex1D:
      return '1d';
    case GpuTextureTarget.Tex3D:
      return '3d';
    case GpuTextureTarget.TexCube:
      return 'cube';
    case GpuTextureTarget.Tex2DArray:
      return '2d-array';
    case GpuTextureTarget.TexCubeArray:
      return 'cube-array';
    case GpuTextureTarget.Tex2D:
    default:
      return '2d';
  }
}

function resolveBlend(ps: PipelineStateSnapshot) {
  const colorOp = mapBlendOp(ps.blendOpRgb);
  const alphaOp = mapBlendOp(ps.blendOpA);
  const colorIsMinMax = colorOp === 'min' || colorOp === 'max';
  const alphaIsMinMax = alphaOp === 'min' || alphaOp === 'max';
  // WebGPU requires srcFactor and dstFactor to be 'one' whenever operation is 'min' or 'max'.
  return {
    colorOp,
    alphaOp,
    blendSrcRgb: colorIsMinMax ? 'one' : mapBlendFactor(ps.blendSrcRgb),
    blendDstRgb: colorIsMinMax ? 'one' : mapBlendFactor(ps.blendDstRgb),
    blendSrcA: alphaIsMinMax ? 'one' : mapBlendFactor(ps.blendSrcA),
    blendDstA: alphaIsMinMax ? 'one' : mapBlendFactor(ps.blendDstA),
  } as const;
}

/** Fixed-function part of a pipeline key. Uses resolved values so equivalent states share one. */
function pipelineStateKey(ps: PipelineStateSnapshot): string {
  const blend = resolveBlend(ps);
  return [
    ps.cullMode,
    ps.frontFace,
    ps.depthTest,
    ps.depthWrite,
    ps.depthFunc,
    ps.depthBias,
    ps.depthBiasSlope,
    ps.depthBiasClamp,
    ps.stencil,
    ps.stencil !== 0 ? ps.stencilMasks : 0,
    ps.blendEnable,
    blend.blendSrcRgb,
    blend.blendDstRgb,
    blend.colorOp,
    blend.blendSrcA,
    blend.blendDstA,
    blend.alphaOp,
    ps.colorWriteMask,
    ps.perRtWriteMask ? 1 : 0,
    ps.depthClamp ? 1 : 0,
  ].join('|');
}

function isAttached(attachments: ReadonlyArray<TextureEntry | null>, texId: number): boolean {
  for (let i = 0; i < attachments.length; i += 1) {
    if (attachments[i]?.id === texId) return true;
  }
  return false;
}

const VIEW_DIMENSIONS: readonly WgslTextureDimension[] = [
  '1d', '2d', '2d-array', 'cube', 'cube-array', '3d',
];

function blockSizeOf(format: GPUTextureFormat): [number, number] {
  const astc = /^astc-(\d+)x(\d+)/.exec(format);
  if (astc) return [Number(astc[1]), Number(astc[2])];
  return /^(bc|etc2|eac)/.test(format) ? [4, 4] : [1, 1];
}

/** The formats a texture copy can move bits between: equal except for sRGB. */
function sameTexelLayout(a: GPUTextureFormat, b: GPUTextureFormat): boolean {
  return a.replace('-srgb', '') === b.replace('-srgb', '');
}

/** One copy outside its texture would invalidate everything else in the command buffer. */
function copyFits(
  tex: TextureEntry,
  region: { mip: number; layer: number; x: number; y: number },
  width: number,
  height: number,
  layers: number,
): boolean {
  const { mip, layer, x, y } = region;
  const [blockWidth, blockHeight] = blockSizeOf(tex.webgpuFormat);
  const roundUp = (size: number, block: number): number =>
    Math.ceil(Math.max(1, size >> mip) / block) * block;
  const depth = tex.target === GpuTextureTarget.Tex3D ? Math.max(1, tex.depth >> mip) : tex.layers;
  return (
    mip < tex.levels &&
    x + width <= roundUp(tex.width, blockWidth) &&
    y + height <= roundUp(tex.height, blockHeight) &&
    layer + layers <= depth
  );
}

function dummyTextureId(dimension: WgslTextureDimension, isDepth: boolean): number {
  return VIEW_DIMENSIONS.indexOf(dimension) * 2 + (isDepth ? 1 : 0);
}

function decodePipelineState(view: DataView, pkt: StreamPacketCursor): PipelineStateSnapshot {
  const base = pkt.offset;
  const o = GPU_CMD_OFFSETS.SetPipelineState;
  return {
    vsId: view.getUint32(base + o.vsId, true),
    fsId: view.getUint32(base + o.fsId, true),
    topology: view.getUint32(base + o.topology, true) as GpuTopology,
    cullMode: view.getUint32(base + o.cullMode, true),
    frontFace: view.getUint32(base + o.frontFace, true),
    depthTest: view.getUint32(base + o.depthTest, true),
    depthWrite: view.getUint32(base + o.depthWrite, true),
    depthFunc: view.getUint32(base + o.depthFunc, true),
    blendEnable: view.getUint32(base + o.blendEnable, true),
    blendSrcRgb: view.getUint32(base + o.blendSrcRgb, true),
    blendDstRgb: view.getUint32(base + o.blendDstRgb, true),
    blendOpRgb: view.getUint32(base + o.blendOpRgb, true),
    blendSrcA: view.getUint32(base + o.blendSrcA, true),
    blendDstA: view.getUint32(base + o.blendDstA, true),
    blendOpA: view.getUint32(base + o.blendOpA, true),
    colorWriteMask: view.getUint32(base + o.colorWriteMask, true),
    perRtWriteMask: (pkt.flags & GPU_PIPELINE_FLAG_PER_RT_WRITE_MASK) !== 0,
    depthClamp: (pkt.flags & GPU_PIPELINE_FLAG_DEPTH_CLAMP) !== 0,
    depthBias: view.getFloat32(base + o.depthBias, true),
    depthBiasSlope: view.getFloat32(base + o.depthBiasSlope, true),
    depthBiasClamp: view.getFloat32(base + o.depthBiasClamp, true),
    stencil: view.getUint32(base + o.stencil, true),
    stencilMasks: view.getUint32(base + o.stencilMasks, true),
    stencilRef: view.getUint32(base + o.stencilRef, true),
  };
}

function decodeVertexFormat(
  view: DataView,
  pkt: StreamPacketCursor,
): { attribs: VertexAttribDesc[]; streams: VertexStreamDesc[] } {
  const base = pkt.offset;
  const o = GPU_CMD_OFFSETS.SetVertexFormat;
  const attribCount = view.getUint32(base + o.attribCount, true);
  const streamCount = view.getUint32(base + o.streamCount, true);
  const attribs: VertexAttribDesc[] = [];
  const streams: VertexStreamDesc[] = [];

  let off = base + o.data;
  for (let i = 0; i < attribCount; i += 1) {
    attribs.push({
      location: view.getUint32(off, true),
      stream: view.getUint32(off + 4, true),
      offset: view.getUint32(off + 8, true),
      format: view.getUint32(off + 12, true) as GpuFormat,
    });
    off += GPU_CMD_SIZES.VertexAttrib;
  }
  for (let i = 0; i < streamCount; i += 1) {
    streams.push({
      stride: view.getUint32(off, true),
      divisor: view.getUint32(off + 4, true),
    });
    off += GPU_CMD_SIZES.VertexStream;
  }
  return { attribs, streams };
}

interface Interned<T> {
  /** Never reused, so it can stand for the value in a key. */
  id: number;
  words: Uint32Array;
  value: T;
}

/** Decodes each distinct packet of one kind once. Titles cycle through a small set of states. */
class PacketInterner<T> {
  #buckets = new Map<number, Array<Interned<T>>>();
  #size = 0;
  #nextId = 1;
  #decode: (view: DataView, pkt: StreamPacketCursor) => T;

  constructor(decode: (view: DataView, pkt: StreamPacketCursor) => T) {
    this.#decode = decode;
  }

  intern(view: DataView, pkt: StreamPacketCursor): Interned<T> {
    const count = pkt.byteSize >>> 2;
    const base = pkt.offset;
    let hash = count;
    for (let i = 0; i < count; i += 1) {
      hash = Math.imul(hash ^ view.getInt32(base + i * 4, true), 0x9e3779b1);
      hash ^= hash >>> 15;
    }
    hash &= 0x3fffffff;
    const bucket = this.#buckets.get(hash);
    if (bucket) {
      for (let b = 0; b < bucket.length; b += 1) {
        const words = bucket[b]!.words;
        let i = words.length === count ? 0 : -1;
        while (i >= 0 && i < count && words[i] === view.getUint32(base + i * 4, true)) i += 1;
        if (i === count) return bucket[b]!;
      }
    }
    if (this.#size >= 4096) {
      this.#buckets.clear();
      this.#size = 0;
    }
    const words = new Uint32Array(count);
    for (let i = 0; i < count; i += 1) words[i] = view.getUint32(base + i * 4, true);
    const entry = { id: this.#nextId++, words, value: this.#decode(view, pkt) };
    const target = this.#buckets.get(hash);
    if (target) target.push(entry);
    else this.#buckets.set(hash, [entry]);
    this.#size += 1;
    return entry;
  }
}

const STAGE_ONLY: Partial<Record<GpuShaderStage, readonly GpuShaderStage[]>> = {
  [GpuShaderStage.Vertex]: [GpuShaderStage.Vertex],
  [GpuShaderStage.Fragment]: [GpuShaderStage.Fragment],
  [GpuShaderStage.Compute]: [GpuShaderStage.Compute],
};

const MAX_UNSUBMITTED_UPLOAD_BYTES = 16 << 20;

const MIN_REDUCED_TEXTURE_SIZE = 512;
const MIN_REDUCED_TEXTURE_LEVELS = 4;

/** Only block-compressed textures qualify: games can't render to them, so their size stays unseen. */
function canSkipLargestLevel(
  format: GpuFormat,
  target: GpuTextureTarget,
  width: number,
  height: number,
  levels: number,
): boolean {
  if (target !== GpuTextureTarget.Tex2D && target !== GpuTextureTarget.Tex2DArray) return false;
  if (levels < MIN_REDUCED_TEXTURE_LEVELS || Math.max(width, height) < MIN_REDUCED_TEXTURE_SIZE) return false;
  const { blockWidth, blockHeight } = getGpuFormatInfo(format);
  const halvesToWholeBlocks = width % (blockWidth * 2) === 0 && height % (blockHeight * 2) === 0;
  return blockWidth > 1 && halvesToWholeBlocks;
}

/** Games rebuild positions from depth, which takes more than 16 bits. */
const DEPTH_COPY_FORMAT = 'r32float';

const DEFAULT_FILTER: ManualFilter = { linear: true, wrapU: 'clamp-to-edge', wrapV: 'clamp-to-edge' };

const HALF_FLOAT_FORMATS: Partial<
  Record<GPUTextureFormat, { format: GPUTextureFormat; channels: 1 | 2 | 4 }>
> = {
  r32float: { format: 'r16float', channels: 1 },
  rg32float: { format: 'rg16float', channels: 2 },
  rgba32float: { format: 'rgba16float', channels: 4 },
};

function readbackBytesPerPixel(format: GPUTextureFormat): number {
  switch (format) {
    case 'r8unorm':
    case 'r8snorm':
    case 'r8uint':
    case 'r8sint':
      return 1;
    case 'rg8unorm':
    case 'rg8snorm':
    case 'rg8uint':
    case 'rg8sint':
    case 'r16float':
    case 'r16uint':
    case 'r16sint':
      return 2;
    case 'rgba16float':
    case 'rgba16uint':
    case 'rgba16sint':
    case 'rg32float':
    case 'rg32uint':
    case 'rg32sint':
      return 8;
    case 'rgba32float':
    case 'rgba32uint':
    case 'rgba32sint':
      return 16;
    default:
      return 4;
  }
}

export class WebGpuExecutor implements GpuExecutor {
  readonly backend: GpuBackendKind = 'webgpu';
  #canvas: HTMLCanvasElement;
  #context: GPUCanvasContext | null = null;
  #device: GPUDevice | null = null;
  #canvasFormat: GPUTextureFormat = 'bgra8unorm';
  #adapterDescription = 'Uninitialized';
  #supportsBc = false;
  #supportsAstc = false;
  #supportsFloat32Filterable = false;
  #supportsFloat32Blendable = false;
  #supportsDepth32FloatStencil8 = false;
  #supportsRg11b10ufloatRenderable = false;
  #maxVertexBuffers = 8;
  #maxVertexAttributes = 16;
  #maxVertexBufferArrayStride = 2048;
  #maxBufferSize = MAX_BUFFER_ALLOC_BYTES;
  #maxStorageBufferBindingSize = 128 * 1024 * 1024;
  #maxTextureDim1D = 8192;
  #maxTextureDim2D = 8192;
  #maxTextureDim3D = 2048;
  #maxTextureArrayLayers = 256;
  #maxColorAttachments = 8;
  #maxColorAttachmentBytesPerSample = 32;
  #deviceLost = false;
  #ownsDevice = false;
  #errorListenerDevice: GPUDevice | null = null;
  #uncapturedErrorHandler: ((event: Event) => void) | null = null;
  #currentGuestRam: Uint8Array | null = null;
  #streamSeq = 0;
  #lastError: string | null = null;

  #slots = new Map<string, ProcessGpuSlot>();
  #activeSlotId = 'default';
  #foregroundSlotId = 'default';
  #partialSlotId: string | null = null;
  #partialVisible = false;
  #overlaySlotId: string | null = null;
  #overlayVisible = false;
  #astcRecompressMode: AstcRecompressMode = 'bc7';
  #bcnEncoder: BcnEncodeFn | null = null;
  #bcTranscoder: BcTranscodeFn | null = null;
  #reducedTextures = false;
  #deswizzleScratch = new Uint8Array(0);
  #unsubmittedUploadBytes = 0;

  #pools = new Map<number, PoolEntry>();
  #textures = new Map<number, TextureEntry>();
  #samplers = new Map<number, SamplerEntry>();
  #samplerCache = new Map<string, SamplerEntry>();
  #nextSamplerUid = 1;
  #shaders = new Map<number, ShaderEntry>();
  #renderPipelines = new Map<string, RenderPipelineEntry>();
  // Pipelines compiling off-thread (key -> request token) and keys whose compile failed.
  #pendingPipelines = new Map<string, number>();
  #pipelineCaches = new Map<string, PipelineCache>();
  #pipelineToken = 0;
  #failedPipelineKeys = new Set<string>();
  #presentFrame = 0;
  // Slots whose current frame lacks draws that still wait for a pipeline, and since when each has
  // been showing its last complete frame instead.
  #incompleteSlots = new Set<string>();
  #trace: FrameTrace | null = null;
  #heldSince = new Map<string, number>();
  readonly #targetHistory = new TargetHistory<TextureEntry>();
  // Uncompressed per-mip stand-ins for block-compressed textures that the guest renders into
  // through a block-sized view (e.g. BC3 viewed as RGBA32UI for real-time compression), and the
  // subresources rendered in the active pass that still have to be copied back.
  #blockShadows = new WeakMap<TextureEntry, Map<number, GPUTexture>>();
  #activePassBlockWrites: Array<{ tex: TextureEntry; mip: number; layer: number }> = [];
  #blockCopyBuffer: GPUBuffer | null = null;
  #computePipelines = new Map<string, ComputePipelineEntry>();
  #bindGroupCache = new BindGroupCache();
  #nextPipelineUid = 1;
  #group0 = new BindGroupDraft();
  #group1 = new BindGroupDraft();
  #noWritebacks: readonly RwStorageWriteback[] = [];
  /** poolId, start, end triplets read or written by the draw being prepared. */
  #touchedRanges: number[] = [];
  // Derived from the current guest state; null when the state they depend on has changed.
  #resolvedAttachments: ResolvedAttachments | null = null;
  #pipelineStates = new PacketInterner(decodePipelineState);
  #vertexFormats = new PacketInterner(decodeVertexFormat);
  /** Interned ids of the current state; 0 when it did not come from a packet of this slot. */
  #pipelineStateId = 0;
  #vertexFormatId = 0;
  #attachmentFormatIds = new Map<string, number>();
  /** Per slot, pipelines by the ids of the state they were made for. */
  #pipelineLookups = new Map<string, Map<number, RenderPipelineEntry>>();

  #defaultSampler: GPUSampler | null = null;
  #dummyComparisonSampler: GPUSampler | null = null;
  #dummyUniformBuffer: GPUBuffer | null = null;
  #uniformStagingBuffer: GPUBuffer | null = null;
  #uniformStagingCapacity = 0;
  #uniformStagingCursor = 0;
  #bufferUploadStaging: GPUBuffer | null = null;
  #bufferUploadStagingCpu: Uint8Array<ArrayBuffer> | null = null;
  #bufferUploadStagingCapacity = 0;
  #bufferUploadStagingCursor = 0;
  #deferredUploadCopies: Array<{ stageOff: number; dstBuf: GPUBuffer; dstOff: number; len: number }> = [];
  #activeEncoderUsesStaging = false;
  #encoderTouchedPools = new Map<number, Array<{ start: number; end: number }>>();
  #supportsDepthClipControl = false;
  #copyBufferScratch: GPUBuffer | null = null;
  #copyBufferScratchCapacity = 0;
  #rwStorageScratch = new Map<number, { buffer: GPUBuffer; capacity: number }>();
  #vertexScratchBuffers = new Map<number, { buffer: GPUBuffer; capacity: number }>();
  #repackCache = new VertexRepackCache((buffer) => this.#deferredDestroyBuffers.push(buffer));
  #nextPoolUid = 1;
  #strideScatterPipeline: GPUComputePipeline | null = null;
  #strideScatterParamsScratch = new Uint32Array(8);
  #byteRepackPipeline: GPUComputePipeline | null = null;
  #byteRepackParamsScratch = new Uint32Array(8);
  #u8IndexExpandPipeline: GPUComputePipeline | null = null;
  #u8IndexExpandParamsScratch = new Uint32Array(4);
  #indexScratchBuffer: GPUBuffer | null = null;
  #indexScratchCapacity = 0;
  #clearColorModules = new Map<number, GPUShaderModule>();
  #clearColorPipelines = new Map<string, GPURenderPipeline>();
  #clearDepthModule: GPUShaderModule | null = null;
  #clearColorParamsScratch = new Float32Array(4);
  #noopFragment: ShaderSource | null = null;
  #dummyTexture2D: GPUTexture | null = null;
  #dummyTexture2DView: GPUTextureView | null = null;
  #dummyExtraTextures: GPUTexture[] = [];
  #dummyTextureViews = new Map<string, GPUTextureView>();
  #blitModule: GPUShaderModule | null = null;
  #blitPipeline: GPURenderPipeline | null = null;
  #blitAlphaPipeline: GPURenderPipeline | null = null;
  #captureBlitPipeline: GPURenderPipeline | null = null;
  #captureTargetTex: GPUTexture | null = null;
  #captureTargetWidth = 0;
  #captureTargetHeight = 0;
  #blitUniformBuffer: GPUBuffer | null = null;
  #partialBlitUniformBuffer: GPUBuffer | null = null;
  #overlayBlitUniformBuffer: GPUBuffer | null = null;
  #captureBlitUniformBuffer: GPUBuffer | null = null;
  #blitSampler: GPUSampler | null = null;
  #blitParamsScratch = new Float32Array(4);
  #partialBlitParamsScratch = new Float32Array(4);
  #overlayBlitParamsScratch = new Float32Array(4);
  #captureBlitParamsScratch = new Float32Array(4);
  #videoBlitModule: GPUShaderModule | null = null;
  #videoBlitUniformBuffer: GPUBuffer | null = null;
  #videoBlitPipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
  #videoBlitParamsScratch = new Float32Array(4);
  #depthResolveModule: GPUShaderModule | null = null;
  #depthResolvePipeline: GPURenderPipeline | null = null;
  #uploadScratch = new Uint8Array(0);
  #texUploadScratch = new Uint8Array(0);
  #deferredDestroyTextures: GPUTexture[] = [];
  #deferredDestroyBuffers: GPUBuffer[] = [];
  #inFlightSubmits = 0;
  #textDecoder = new TextDecoder('utf-8');

  #rtState: RenderTargetState = {
    colorCount: 0,
    colorTexIds: [0, 0, 0, 0, 0, 0, 0, 0],
    colorViewFormats: [0, 0, 0, 0, 0, 0, 0, 0],
    colorViewMips: [0, 0, 0, 0, 0, 0, 0, 0],
    colorViewLayers: [0, 0, 0, 0, 0, 0, 0, 0],
    depthTexId: 0,
    depthViewMip: 0,
    depthViewLayer: 0,
    width: 1280,
    height: 720,
  };
  #viewport = { x: 0, y: 0, w: 1280, h: 720, zNear: 0, zFar: 1 };
  #scissor = { x: 0, y: 0, w: 1280, h: 720, active: false };
  #blendConstant: GPUColorDict = { r: 0, g: 0, b: 0, a: 0 };
  #depthBlitter: DepthBlitter | null = null;
  #scaledBlitter: ScaledBlitter | null = null;
  #integerResolver: IntegerTextureResolver | null = null;
  #blockDecoder: BcBlockDecoder | null = null;
  #reportedFallbacks = new Set<string>();
  #fallbackShaders: FallbackShader[] = [];
  #swizzleBlitModule: GPUShaderModule | null = null;
  #swizzleBlitPipelines = new Map<string, GPURenderPipeline>();
  #pipelineState: PipelineStateSnapshot = {
    vsId: 0,
    fsId: 0,
    topology: GpuTopology.TriangleList,
    cullMode: 0,
    frontFace: 0,
    depthTest: 0,
    depthWrite: 0,
    depthFunc: 1,
    blendEnable: 0,
    blendSrcRgb: 1,
    blendDstRgb: 0,
    blendOpRgb: 0,
    blendSrcA: 1,
    blendDstA: 0,
    blendOpA: 0,
    colorWriteMask: 0xf,
    perRtWriteMask: false,
    depthClamp: false,
    depthBias: 0,
    depthBiasSlope: 0,
    depthBiasClamp: 0,
    stencil: 0,
    stencilMasks: 0xffff,
    stencilRef: 0,
  };

  #vertexAttribs: VertexAttribDesc[] = [];
  #vertexStreams: VertexStreamDesc[] = [];
  #vertexBuffers = new Map<number, BufferBinding>();
  #indexBuffer: (BufferBinding & { indexType: GpuIndexType }) | null = null;
  #uniformBuffers = new Map<number, BufferBinding>();
  #storageBuffers = new Map<number, BufferBinding>();
  #textureSamplers = new Map<number, TextureSamplerBinding>();

  #pendingColorClears = new Map<number, PendingClearColor>();
  #pendingDepthClear: PendingClearDepth | null = null;
  #activeEncoder: GPUCommandEncoder | null = null;
  #streamAborted = false;
  #sampleCounters = new Map<string, SampleCounter>();
  #samples: SampleCounter | null = null;  // Of the active slot, once it has asked for a count
  #countsExactly: { device: GPUDevice; result: Promise<boolean> } | null = null;
  #sampleReportCallback: SampleReportCallback | null = null;
  #targetReaders = new Map<string, TargetReader>();
  #targetPixelsCallback: TargetPixelsCallback | null = null;
  #activePass: GPURenderPassEncoder | null = null;
  #activePassTargetKey = '';
  #activePassWidth = 1280;
  #activePassHeight = 720;
  // State already set on the active pass, to skip setting it again.
  #boundPipeline: RenderPipelineEntry | null = null;
  #boundGroup0: GPUBindGroup | null = null;
  #boundGroup1: GPUBindGroup | null = null;
  #boundStencilRef = -1;
  #boundVertexBuffers: Array<GPUBuffer | null> = [];
  #boundVertexOffsets: number[] = [];
  #boundVertexSizes: number[] = [];
  #boundIndexBuffer: GPUBuffer | null = null;
  #boundIndexFormat: GPUIndexFormat = 'uint16';
  #boundIndexOffset = 0;
  #boundIndexSize = 0;
  #encoderHasCommands = false;
  #blitWrittenInEncoder = false;

  #frameCount = 0;
  #drawsCurrentFrame = 0;
  #drawsLastFrame = 0;
  #totalDraws = 0;
  #packetsLastStream = 0;
  #syncCallback: GpuSyncCallback | null = null;
  #errorCallback: GpuErrorCallback | null = null;

  #selfTestInitialized = false;
  #selfTestRam = new Uint8Array(64 * 1024);

  constructor(canvas: HTMLCanvasElement, onSync?: GpuSyncCallback, onError?: GpuErrorCallback) {
    this.#canvas = canvas;
    this.#syncCallback = onSync ?? null;
    this.#errorCallback = onError ?? null;
    const defaultSlot = this.#createEmptySlot('default');
    this.#slots.set('default', defaultSlot);
    this.#loadSlot(defaultSlot);
  }

  setErrorCallback(onError: GpuErrorCallback | null): void {
    this.#errorCallback = onError;
  }

  setSampleReportCallback(onReports: SampleReportCallback | null): void {
    this.#sampleReportCallback = onReports;
  }

  setTargetPixelsCallback(onPixels: TargetPixelsCallback | null): void {
    this.#targetPixelsCallback = onPixels;
  }

  async finishReports(slotId: string): Promise<void> {
    await Promise.all([
      this.#sampleCounters.get(slotId)?.settled(),
      this.#targetReaders.get(slotId)?.settled(),
    ]);
  }

  #ensureTargetReader(device: GPUDevice): TargetReader {
    const slotId = this.#activeSlotId;
    let reader = this.#targetReaders.get(slotId);
    if (!reader) {
      reader = new TargetReader(device, (target) => this.#targetPixelsCallback?.(slotId, target));
      this.#targetReaders.set(slotId, reader);
    }
    return reader;
  }

  #readTarget(device: GPUDevice, texId: number, width: number, height: number, seq: number): void {
    const reader = this.#ensureTargetReader(device);
    const tex = this.#textures.get(texId);
    const readable = tex && !tex.isDepth && !tex.isStencil && tex.width === width && tex.height === height;
    if (!readable || !this.#activeEncoder) {
      reader.skip(seq);
      return;
    }
    this.#flushPendingClears(device);
    this.#endActiveRenderPass();
    const bytesPerPixel = readbackBytesPerPixel(tex.webgpuFormat);
    reader.read(this.#activeEncoder, { texture: tex.texture, width, height, bytesPerPixel }, seq);
    this.#encoderHasCommands = true;
  }

  #ensureSampleCounter(device: GPUDevice): SampleCounter {
    if (this.#samples) return this.#samples;
    if (this.#countsExactly?.device !== device) {
      this.#countsExactly = { device, result: countsSamplesExactly(device) };
    }
    const slotId = this.#activeSlotId;
    const counter = new SampleCounter(device, this.#countsExactly.result, (reports) =>
      this.#sampleReportCallback?.(slotId, reports),
    );
    this.#sampleCounters.set(slotId, counter);
    // Only passes that start from here on can hold its queries
    this.#endActiveRenderPass();
    this.#samples = counter;
    return counter;
  }

  #reportError(message: string): void {
    this.#lastError = message;
    if (this.#errorCallback) {
      this.#errorCallback(message);
    }
  }

  async initialize(): Promise<GpuExecutorStats> {
    if (!('gpu' in navigator) || !navigator.gpu) {
      this.#lastError = 'WebGPU is not available in this browser.';
      throw new Error(this.#lastError);
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      this.#lastError = 'No WebGPU graphics adapter was returned by the browser.';
      throw new Error(this.#lastError);
    }

    this.#supportsBc = adapter.features.has('texture-compression-bc');
    this.#supportsAstc = adapter.features.has('texture-compression-astc');
    this.#supportsFloat32Filterable = adapter.features.has('float32-filterable');
    this.#supportsFloat32Blendable = adapter.features.has('float32-blendable' as GPUFeatureName);
    this.#supportsDepth32FloatStencil8 = adapter.features.has('depth32float-stencil8');
    this.#supportsRg11b10ufloatRenderable = adapter.features.has(
      'rg11b10ufloat-renderable' as GPUFeatureName,
    );
    this.#supportsDepthClipControl = adapter.features.has('depth-clip-control');

    const requiredFeatures: GPUFeatureName[] = [];
    if (this.#supportsBc) {
      requiredFeatures.push('texture-compression-bc');
    }
    if (this.#supportsAstc) {
      requiredFeatures.push('texture-compression-astc');
    }
    if (this.#supportsFloat32Filterable) {
      requiredFeatures.push('float32-filterable');
    }
    if (this.#supportsFloat32Blendable) {
      requiredFeatures.push('float32-blendable' as GPUFeatureName);
    }
    if (this.#supportsDepth32FloatStencil8) {
      requiredFeatures.push('depth32float-stencil8');
    }
    if (this.#supportsRg11b10ufloatRenderable) {
      requiredFeatures.push('rg11b10ufloat-renderable' as GPUFeatureName);
    }
    if (this.#supportsDepthClipControl) {
      requiredFeatures.push('depth-clip-control');
    }

    const requiredLimits: Record<string, number> | undefined = adapter.limits
      ? {
          maxVertexBuffers: Math.min(16, adapter.limits.maxVertexBuffers),
          maxSampledTexturesPerShaderStage: Math.min(32, adapter.limits.maxSampledTexturesPerShaderStage),
          maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
          ...(typeof adapter.limits.maxUniformBuffersPerShaderStage === 'number'
            ? { maxUniformBuffersPerShaderStage: Math.min(18, adapter.limits.maxUniformBuffersPerShaderStage) }
            : {}),
          // Maxwell passes up to 32 vectors between stages. Built-ins count towards the limit too.
          ...(typeof adapter.limits.maxInterStageShaderVariables === 'number'
            ? { maxInterStageShaderVariables: Math.min(32, adapter.limits.maxInterStageShaderVariables) }
            : {}),
          ...(typeof adapter.limits.maxColorAttachments === 'number'
            ? { maxColorAttachments: Math.min(8, adapter.limits.maxColorAttachments) }
            : {}),
          ...(typeof adapter.limits.maxColorAttachmentBytesPerSample === 'number'
            ? {
                maxColorAttachmentBytesPerSample: Math.min(
                  128,
                  adapter.limits.maxColorAttachmentBytesPerSample,
                ),
              }
            : {}),
        }
      : undefined;

    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits,
    });

    const ctx = this.#canvas.getContext('webgpu');
    if (!ctx) {
      if (typeof device.destroy === 'function') {
        try {
          device.destroy();
        } catch {
          // Ignore cleanup errors on failed canvas context acquisition.
        }
      }
      this.#lastError = 'Failed to acquire WebGPU canvas context.';
      throw new Error(this.#lastError);
    }

    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({
      device,
      format: canvasFormat,
      alphaMode: 'opaque',
    });

    const adapterInfo = adapter.info;
    const parts = [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.description].filter(
      (part) => typeof part === 'string' && part.length > 0,
    );
    const desc = parts.length > 0 ? parts.join(' / ') : 'WebGPU Adapter';

    const stats = this.initializeWithDevice(device, ctx, canvasFormat, desc);
    this.#ownsDevice = true;
    return stats;
  }

  #detachErrorListener(): void {
    if (
      this.#errorListenerDevice &&
      this.#uncapturedErrorHandler &&
      typeof this.#errorListenerDevice.removeEventListener === 'function'
    ) {
      this.#errorListenerDevice.removeEventListener(
        'uncapturederror',
        this.#uncapturedErrorHandler,
      );
    }
    this.#errorListenerDevice = null;
    this.#uncapturedErrorHandler = null;
  }

  initializeWithDevice(
    device: GPUDevice,
    context: GPUCanvasContext,
    canvasFormat: GPUTextureFormat = 'bgra8unorm',
    adapterDescription = 'WebGPU Device',
  ): GpuExecutorStats {
    this.#detachErrorListener();
    this.#ownsDevice = false;
    if (device.lost && typeof device.lost.then === 'function') {
      device.lost.then((info) => {
        if (this.#device !== device || info.reason === 'destroyed') {
          return;
        }
        this.#deviceLost = true;
        this.#device = null;
        this.#ownsDevice = false;
        this.#reportError(`WebGPU device lost: ${info.message || info.reason}`);
      });
    }
    if (typeof device.addEventListener === 'function') {
      const handler = (event: Event): void => {
        const errEvent = event as GPUUncapturedErrorEvent;
        const msg = errEvent.error?.message ?? String(errEvent.error ?? 'Unknown WebGPU error');
        // The failed command buffer may have held vertex conversions that are marked as done.
        this.#repackCache.clear();
        this.#reportError(msg);
      };
      this.#errorListenerDevice = device;
      this.#uncapturedErrorHandler = handler;
      device.addEventListener('uncapturederror', handler);
    }

    this.#repackCache.clear();
    this.#samplerCache.clear();
    this.#device = device;
    this.#deviceLost = false;
    this.#context = context;
    this.#canvasFormat = canvasFormat;
    this.#adapterDescription = adapterDescription;
    this.#maxVertexBuffers = Math.max(1, device.limits?.maxVertexBuffers ?? 8);
    this.#maxVertexAttributes = Math.max(1, device.limits?.maxVertexAttributes ?? 16);
    this.#maxVertexBufferArrayStride = Math.max(
      256,
      device.limits?.maxVertexBufferArrayStride ?? 2048,
    );
    this.#maxBufferSize = Math.max(
      1024 * 1024,
      Math.min(MAX_BUFFER_ALLOC_BYTES, device.limits?.maxBufferSize ?? MAX_BUFFER_ALLOC_BYTES),
    );
    this.#maxStorageBufferBindingSize = Math.max(
      65536,
      Math.min(
        128 * 1024 * 1024,
        device.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
      ),
    );
    this.#maxTextureDim1D = Math.max(256, device.limits?.maxTextureDimension1D ?? 8192);
    this.#maxTextureDim2D = Math.max(256, device.limits?.maxTextureDimension2D ?? 8192);
    this.#maxTextureDim3D = Math.max(64, device.limits?.maxTextureDimension3D ?? 2048);
    this.#maxTextureArrayLayers = Math.max(16, device.limits?.maxTextureArrayLayers ?? 256);
    this.#maxColorAttachments = Math.max(1, Math.min(8, device.limits?.maxColorAttachments ?? 8));
    this.#maxColorAttachmentBytesPerSample = Math.max(
      16,
      device.limits?.maxColorAttachmentBytesPerSample ?? 32,
    );
    if (device.features && typeof device.features.has === 'function') {
      this.#supportsBc = this.#supportsBc || device.features.has('texture-compression-bc');
      this.#supportsAstc = this.#supportsAstc || device.features.has('texture-compression-astc');
      this.#supportsFloat32Filterable =
        this.#supportsFloat32Filterable || device.features.has('float32-filterable');
      this.#supportsFloat32Blendable =
        this.#supportsFloat32Blendable ||
        device.features.has('float32-blendable' as GPUFeatureName);
      this.#supportsDepth32FloatStencil8 =
        this.#supportsDepth32FloatStencil8 || device.features.has('depth32float-stencil8');
      this.#supportsRg11b10ufloatRenderable =
        this.#supportsRg11b10ufloatRenderable ||
        device.features.has('rg11b10ufloat-renderable' as GPUFeatureName);
    }
    this.#lastError = null;
    this.#initInternalResources(device);
    return this.getStats();
  }

  #initInternalResources(device: GPUDevice): void {
    this.#defaultSampler = device.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this.#dummyComparisonSampler = device.createSampler({
      label: 'wasmnx-dummy-comparison-sampler',
      minFilter: 'linear',
      magFilter: 'linear',
      compare: 'less',
    });

    this.#dummyUniformBuffer = device.createBuffer({
      label: 'wasmnx-dummy-uniform',
      size: DUMMY_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    this.#uniformStagingCapacity = INITIAL_UNIFORM_STAGING_BYTES;
    this.#uniformStagingCursor = 0;
    this.#uniformStagingBuffer = device.createBuffer({
      label: 'wasmnx-uniform-staging',
      size: this.#uniformStagingCapacity,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.#bufferUploadStagingCapacity = 16 * 1024 * 1024;
    this.#bufferUploadStagingCursor = 0;
    this.#bufferUploadStagingCpu = new Uint8Array(this.#bufferUploadStagingCapacity);
    this.#deferredUploadCopies = [];
    this.#activeEncoderUsesStaging = false;
    this.#encoderTouchedPools.clear();
    this.#bufferUploadStaging = device.createBuffer({
      label: 'wasmnx-buffer-upload-staging',
      size: this.#bufferUploadStagingCapacity,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.#dummyTexture2D = device.createTexture({
      label: 'wasmnx-dummy-tex2d',
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.#dummyTexture2D },
      new Uint8Array([0, 0, 0, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    this.#dummyTexture2DView = this.#dummyTexture2D.createView({ dimension: '2d' });
    this.#dummyTextureViews.set('2d:c', this.#dummyTexture2DView);

    this.#blitSampler = device.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.#blitUniformBuffer = device.createBuffer({
      label: 'wasmnx-blit-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.#overlayBlitUniformBuffer = device.createBuffer({
      label: 'wasmnx-overlay-blit-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.#videoBlitUniformBuffer = device.createBuffer({
      label: 'wasmnx-video-blit-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.#videoBlitModule = device.createShaderModule({
      label: 'wasmnx-external-video-blit',
      code: EXTERNAL_VIDEO_BLIT_WGSL,
    });

    const blitModule = device.createShaderModule({
      label: 'wasmnx-present-blit',
      code: BLIT_WGSL,
    });
    this.#blitModule = blitModule;
    this.#partialBlitUniformBuffer = device.createBuffer({
      label: 'wasmnx-partial-blit-uniform',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.#captureBlitUniformBuffer = device.createBuffer({
      label: 'wasmnx-capture-blit-uniform',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.#blitPipeline = device.createRenderPipeline({
      label: 'wasmnx-present-blit-pipeline',
      layout: 'auto',
      vertex: {
        module: blitModule,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: blitModule,
        entryPoint: 'fs_main_opaque',
        targets: [{ format: this.#canvasFormat }],
      },
      primitive: {
        topology: 'triangle-list',
      },
    });

    this.#blitAlphaPipeline = device.createRenderPipeline({
      label: 'wasmnx-present-blit-alpha-pipeline',
      layout: 'auto',
      vertex: {
        module: blitModule,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: blitModule,
        entryPoint: 'fs_main',
        targets: [
          {
            format: this.#canvasFormat,
            blend: {
              // Horizon's vi display controller composites layers as premultiplied alpha.
              color: {
                srcFactor: 'one',
                dstFactor: 'one-minus-src-alpha',
                operation: 'add',
              },
              alpha: {
                srcFactor: 'one',
                dstFactor: 'one-minus-src-alpha',
                operation: 'add',
              },
            },
          },
        ],
      },
      primitive: {
        topology: 'triangle-list',
      },
    });
  }

  get isReady(): boolean {
    return this.#device !== null && !this.#deviceLost && this.#context !== null;
  }

  async ensureDeviceReady(): Promise<boolean> {
    if (this.isReady) {
      return true;
    }
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      return false;
    }
    try {
      this.destroy();
      await this.initialize();
      return this.isReady;
    } catch {
      return false;
    }
  }

  #slotLabel(base: string): string {
    return this.#activeSlotId === 'default' ? base : `${this.#activeSlotId}:${base}`;
  }

  #createEmptySlot(id: string): ProcessGpuSlot {
    return {
      id,
      pools: new Map(),
      textures: new Map(),
      samplers: new Map(),
      shaders: new Map(),
      bindGroupCache: new BindGroupCache(),
      vertexAttribs: [],
      vertexStreams: [],
      vertexBuffers: new Map(),
      indexBuffer: null,
      uniformBuffers: new Map(),
      storageBuffers: new Map(),
      textureSamplers: new Map(),
      rtState: {
        colorCount: 0,
        colorTexIds: [0, 0, 0, 0, 0, 0, 0, 0],
        colorViewFormats: [0, 0, 0, 0, 0, 0, 0, 0],
        colorViewMips: [0, 0, 0, 0, 0, 0, 0, 0],
        colorViewLayers: [0, 0, 0, 0, 0, 0, 0, 0],
        depthTexId: 0,
        depthViewMip: 0,
        depthViewLayer: 0,
        width: 1280,
        height: 720,
      },
      viewport: { x: 0, y: 0, w: 1280, h: 720, zNear: 0, zFar: 1 },
      scissor: { x: 0, y: 0, w: 1280, h: 720, active: false },
      pipelineState: {
        vsId: 0,
        fsId: 0,
        topology: GpuTopology.TriangleList,
        cullMode: 0,
        frontFace: 0,
        depthTest: 0,
        depthWrite: 0,
        depthFunc: 1,
        blendEnable: 0,
        blendSrcRgb: 1,
        blendDstRgb: 0,
        blendOpRgb: 0,
        blendSrcA: 1,
        blendDstA: 0,
        blendOpA: 0,
        colorWriteMask: 0xf,
        perRtWriteMask: false,
        depthClamp: false,
        depthBias: 0,
        depthBiasSlope: 0,
        depthBiasClamp: 0,
        stencil: 0,
        stencilMasks: 0xffff,
        stencilRef: 0,
      },
      pendingColorClears: new Map(),
      pendingDepthClear: null,
      lastPresentedTexId: 0,
      lastPresentedFlipY: false,
      lastPresentedCropX: 0,
      lastPresentedCropY: 0,
      lastPresentedCropW: 0,
      lastPresentedCropH: 0,
    };
  }

  #saveActiveSlot(): void {
    const slot = this.#slots.get(this.#activeSlotId);
    if (!slot) {
      return;
    }
    slot.pools = this.#pools;
    slot.textures = this.#textures;
    slot.samplers = this.#samplers;
    slot.shaders = this.#shaders;
    slot.bindGroupCache = this.#bindGroupCache;
    slot.vertexAttribs = this.#vertexAttribs;
    slot.vertexStreams = this.#vertexStreams;
    slot.vertexBuffers = this.#vertexBuffers;
    slot.indexBuffer = this.#indexBuffer;
    slot.uniformBuffers = this.#uniformBuffers;
    slot.storageBuffers = this.#storageBuffers;
    slot.textureSamplers = this.#textureSamplers;
    slot.rtState = this.#rtState;
    slot.viewport = this.#viewport;
    slot.scissor = this.#scissor;
    slot.pipelineState = this.#pipelineState;
    slot.pendingColorClears = this.#pendingColorClears;
    slot.pendingDepthClear = this.#pendingDepthClear;
  }

  #loadSlot(slot: ProcessGpuSlot): void {
    this.#activeSlotId = slot.id;
    this.#pools = slot.pools;
    this.#textures = slot.textures;
    this.#samplers = slot.samplers;
    this.#shaders = slot.shaders;
    this.#bindGroupCache = slot.bindGroupCache;
    this.#vertexAttribs = slot.vertexAttribs;
    this.#vertexStreams = slot.vertexStreams;
    this.#vertexBuffers = slot.vertexBuffers;
    this.#indexBuffer = slot.indexBuffer;
    this.#uniformBuffers = slot.uniformBuffers;
    this.#storageBuffers = slot.storageBuffers;
    this.#textureSamplers = slot.textureSamplers;
    this.#rtState = slot.rtState;
    this.#viewport = slot.viewport;
    this.#scissor = slot.scissor;
    this.#pipelineState = slot.pipelineState;
    this.#pendingColorClears = slot.pendingColorClears;
    this.#pendingDepthClear = slot.pendingDepthClear;
    this.#forgetResolvedState();
  }

  #getOrCreateSlot(slotId: string): ProcessGpuSlot {
    let slot = this.#slots.get(slotId);
    if (!slot) {
      slot = this.#createEmptySlot(slotId);
      this.#slots.set(slotId, slot);
    }
    return slot;
  }

  #ensureActiveSlotRegistered(): ProcessGpuSlot {
    let slot = this.#slots.get(this.#activeSlotId);
    if (!slot) {
      slot = this.#createEmptySlot(this.#activeSlotId);
      this.#slots.set(this.#activeSlotId, slot);
      this.#saveActiveSlot();
    }
    return slot;
  }

  #destroySlotGpuResources(slot: ProcessGpuSlot): void {
    const counter = this.#sampleCounters.get(slot.id);
    this.#sampleCounters.delete(slot.id);
    if (counter && counter === this.#samples) this.#samples = null;
    counter?.destroy();
    this.#targetReaders.get(slot.id)?.destroy();
    this.#targetReaders.delete(slot.id);
    for (const pool of slot.pools.values()) {
      pool.buffer?.destroy();
      this.#repackCache.dropPool(pool.uid);
    }
    for (const tex of slot.textures.values()) {
      tex.texture.destroy();
      tex.feedbackCopy?.destroy();
      tex.depthColorResolveTex?.destroy();
      tex.integerCopy?.texture.destroy();
      if (tex.depthProxies) {
        for (const proxy of tex.depthProxies.values()) {
          proxy.texture.destroy();
        }
        tex.depthProxies.clear();
      }
    }
    this.#forgetResolvedState();
    slot.pools.clear();
    slot.textures.clear();
    slot.samplers.clear();
    slot.shaders.clear();
    slot.bindGroupCache.clear();
    slot.vertexAttribs = [];
    slot.vertexStreams = [];
    slot.vertexBuffers.clear();
    slot.indexBuffer = null;
    slot.uniformBuffers.clear();
    slot.storageBuffers.clear();
    slot.textureSamplers.clear();
    slot.pendingColorClears.clear();
    slot.pendingDepthClear = null;
    slot.lastPresentedTexId = 0;
    slot.lastPresentedFlipY = false;
    slot.lastPresentedCropX = 0;
    slot.lastPresentedCropY = 0;
    slot.lastPresentedCropW = 0;
    slot.lastPresentedCropH = 0;
  }

  setActiveSlot(slotId: string): void {
    if (slotId === this.#activeSlotId && this.#slots.has(slotId)) {
      return;
    }
    this.#endActiveRenderPass();
    this.#saveActiveSlot();
    const next = this.#getOrCreateSlot(slotId);
    this.#loadSlot(next);
    this.#forgetPassBindings();
  }

  setForegroundSlot(slotId: string): void {
    this.#foregroundSlotId = slotId;
  }

  setPartialSlot(slotId: string | null, visible: boolean): void {
    this.#partialSlotId = slotId;
    this.#partialVisible = visible && slotId !== null;
  }

  setOverlaySlot(slotId: string | null, visible: boolean): void {
    this.#overlaySlotId = slotId;
    this.#overlayVisible = visible && slotId !== null;
  }

  setReducedTextures(reduced: boolean): void {
    this.#reducedTextures = reduced;
  }

  setBcTranscoder(transcode: BcTranscodeFn | null): void {
    this.#bcTranscoder = transcode;
  }

  #convertBc(
    tex: TextureEntry,
    data: Uint8Array,
    rowBytes: number,
    blocksX: number,
    blocksY: number,
  ): { data: Uint8Array; bytesPerRow: number; bytesPerUnit: number } | null {
    const storage = tex.bcStorage;
    if (!storage || !this.#bcTranscoder) return null;
    const swizzle = tex.swizzle && tex.guestFormat === GpuFormat.BC4RUnorm ? packSwizzle(tex.swizzle) : 0;
    const target = storage.kind === 'rgba8' ? { kind: 'astc' as const, format: storage.format } : storage;
    const converted = this.#bcTranscoder(target, data, rowBytes, blocksX, blocksY, swizzle);
    if (!converted) return null;
    if (storage.kind === 'rgba8') {
      const srgb = tex.webgpuFormat.endsWith('-srgb');
      const texels = decodeAstcToRgba8(converted, blocksX * 4, blocksY * 4, 4, 4, srgb);
      return { data: texels, bytesPerRow: blocksX * 16, bytesPerUnit: 4 };
    }
    if (storage.kind === 'astc') return { data: converted, bytesPerRow: blocksX * 16, bytesPerUnit: 16 };
    return { data: converted, bytesPerRow: blocksX * 4 * storage.channels, bytesPerUnit: storage.channels };
  }

  /** Marks a write to an ASTC texture. A partial one leaves the rest black instead of invalid. */
  #markAstcWrite(device: GPUDevice, tex: TextureEntry, mip: number, layer: number, whole: boolean): void {
    const part = mip * tex.layers + layer;
    if (!tex.emptyAstcParts?.[part]) return;
    if (!whole) this.#writeEmptyBlocks(device, tex, mip, layer);
    tex.emptyAstcParts[part] = 0;
  }

  /**
   * Games sample textures they never filled. Zeroed BC blocks are black, but zeroed ASTC blocks are
   * invalid, which GPUs show as magenta.
   */
  #fillEmptyAstcParts(device: GPUDevice, tex: TextureEntry): void {
    const parts = tex.emptyAstcParts;
    if (!parts) return;
    tex.emptyAstcParts = null;
    for (let part = 0; part < parts.length; part += 1) {
      if (parts[part]) {
        this.#writeEmptyBlocks(device, tex, Math.floor(part / tex.layers), part % tex.layers);
      }
    }
  }

  #writeEmptyBlocks(device: GPUDevice, tex: TextureEntry, mip: number, layer: number): void {
    const sourceBytes = getGpuFormatInfo(tex.guestFormat).bytesPerBlock;
    const block = this.#convertBc(tex, new Uint8Array(sourceBytes), sourceBytes, 1, 1)?.data.slice(0, 16);
    if (!block) return;
    const blocksX = Math.ceil(Math.max(1, tex.width >> mip) / 4);
    const blocksY = Math.ceil(Math.max(1, tex.height >> mip) / 4);
    const data = new Uint8Array(blocksX * blocksY * 16);
    for (let at = 0; at < data.length; at += 16) data.set(block, at);
    device.queue.writeTexture(
      { texture: tex.texture, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
      data,
      { bytesPerRow: blocksX * 16, rowsPerImage: blocksY },
      { width: blocksX * 4, height: blocksY * 4, depthOrArrayLayers: 1 },
    );
  }

  setAstcRecompression(mode: AstcRecompressMode, encoder: BcnEncodeFn | null): void {
    this.#astcRecompressMode = mode;
    this.#bcnEncoder = encoder;
  }

  /** Compiles the pipelines `cache` knows in the background and records new ones into it. */
  attachPipelineCache(slotId: string, cache: PipelineCache): Promise<number> {
    this.#pipelineCaches.get(slotId)?.close();
    this.#pipelineCaches.set(slotId, cache);
    return this.#device ? cache.warm(this.#device) : Promise.resolve(0);
  }

  resetSlot(slotId: string): void {
    this.#pipelineCaches.get(slotId)?.close();
    this.#pipelineCaches.delete(slotId);
    if (slotId === this.#activeSlotId) {
      this.#endActiveRenderPass();
      this.#flushDeferredDestroys();
      this.#saveActiveSlot();
      this.#deferredUploadCopies.length = 0;
      this.#activeEncoderUsesStaging = false;
      this.#bufferUploadStagingCursor = 0;
      this.#encoderTouchedPools.clear();
    }
    const slot = this.#slots.get(slotId);
    if (slot) {
      this.#destroySlotGpuResources(slot);
    }
    const rpPrefix = `${slotId}|`;
    this.#evictRenderPipelines((key) => key.startsWith(rpPrefix));
    const cpPrefix = `${slotId}:`;
    for (const key of this.#computePipelines.keys()) {
      if (key.startsWith(cpPrefix)) {
        this.#computePipelines.delete(key);
      }
    }
    if (slotId === 'default') {
      const fresh = this.#createEmptySlot('default');
      this.#slots.set('default', fresh);
      if (this.#activeSlotId === 'default') {
        this.#loadSlot(fresh);
        this.#forgetPassBindings();
        this.#selfTestInitialized = false;
      }
    } else {
      this.#slots.delete(slotId);
      if (slotId === this.#activeSlotId) {
        const fresh = this.#createEmptySlot(slotId);
        this.#loadSlot(fresh);
        this.#forgetPassBindings();
      }
    }
  }

  compositeNow(): void {
    const device = this.#device;
    if (!device || this.#deviceLost || !this.#context) {
      return;
    }
    if (this.#activeEncoder) {
      this.#endActiveRenderPass();
      this.#compositeToCanvas(device);
      return;
    }
    this.#activeEncoder = device.createCommandEncoder({ label: 'wasmnx-composite' });
    this.#encoderHasCommands = false;
    this.#blitWrittenInEncoder = false;
    try {
      this.#compositeToCanvas(device);
      if (this.#encoderHasCommands) {
        this.#submitCommandBuffer(device, this.#activeEncoder.finish());
      } else {
        this.#activeEncoder.finish();
      }
    } finally {
      this.#activeEncoder = null;
      this.#encoderHasCommands = false;
      this.#blitWrittenInEncoder = false;
    }
  }

  resetGuestResources(): void {
    this.#streamAborted = true;
    this.#endActiveRenderPass();
    if (this.#activeEncoder) {
      // Discard any in-progress command encoder without submitting (e.g., mid-stream fatal error).
      this.#activeEncoder = null;
      this.#activePass = null;
      this.#activePassTargetKey = '';
      this.#encoderHasCommands = false;
      this.#blitWrittenInEncoder = false;
    }
    this.#flushDeferredDestroys();
    this.#saveActiveSlot();
    for (const slot of this.#slots.values()) {
      this.#destroySlotGpuResources(slot);
    }
    this.#slots.clear();
    this.#clearRenderPipelines();
    this.#computePipelines.clear();
    this.#clearColorPipelines.clear();
    this.#uniformStagingBuffer?.destroy();
    this.#uniformStagingBuffer = null;
    this.#blockCopyBuffer?.destroy();
    this.#blockCopyBuffer = null;
    this.#activePassBlockWrites = [];
    this.#uniformStagingCapacity = 0;
    this.#uniformStagingCursor = 0;
    this.#bufferUploadStaging?.destroy();
    this.#bufferUploadStaging = null;
    this.#bufferUploadStagingCpu = null;
    this.#bufferUploadStagingCapacity = 0;
    this.#bufferUploadStagingCursor = 0;
    this.#copyBufferScratch?.destroy();
    this.#copyBufferScratch = null;
    this.#copyBufferScratchCapacity = 0;
    for (const entry of this.#rwStorageScratch.values()) {
      entry.buffer.destroy();
    }
    this.#rwStorageScratch.clear();
    for (const entry of this.#vertexScratchBuffers.values()) {
      entry.buffer.destroy();
    }
    this.#vertexScratchBuffers.clear();
    this.#repackCache.clear();
    this.#indexScratchBuffer?.destroy();
    this.#indexScratchBuffer = null;
    this.#indexScratchCapacity = 0;
    this.#captureTargetTex?.destroy();
    this.#captureTargetTex = null;
    this.#captureTargetWidth = 0;
    this.#captureTargetHeight = 0;
    this.#uploadScratch = new Uint8Array(0);
    this.#texUploadScratch = new Uint8Array(0);
    this.#deferredUploadCopies.length = 0;
    this.#activeEncoderUsesStaging = false;
    this.#encoderTouchedPools.clear();
    this.#currentGuestRam = null;
    this.#flushDeferredDestroys();
    const defaultSlot = this.#createEmptySlot('default');
    this.#slots.set('default', defaultSlot);
    this.#loadSlot(defaultSlot);
    this.#foregroundSlotId = 'default';
    this.#partialSlotId = null;
    this.#partialVisible = false;
    this.#overlaySlotId = null;
    this.#overlayVisible = false;
    this.#forgetPassBindings();
    this.#selfTestInitialized = false;
    this.#clearSwapchain();
  }

  #clearSwapchain(): void {
    const device = this.#device;
    const ctx = this.#context;
    if (!device || this.#deviceLost || !ctx || this.#activeEncoder) {
      return;
    }
    try {
      const enc = device.createCommandEncoder({ label: 'wasmnx-clear-reset' });
      const swapView = ctx.getCurrentTexture().createView();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: swapView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0.04, g: 0.05, b: 0.06, a: 1.0 },
          },
        ],
      });
      pass.end();
      this.#submitCommandBuffer(device, enc.finish());
    } catch {
      // Ignore if canvas is detached or context unconfigured.
    }
  }

  #ensurePoolBuffer(device: GPUDevice, pool: PoolEntry, guestRam?: Uint8Array | null): GPUBuffer | null {
    if (pool.buffer) {
      return pool.buffer;
    }
    if ((pool.flags & (NVN_POOL_FLAG_VIRTUAL | NVN_POOL_FLAG_PHYSICAL)) !== 0) {
      return null;
    }
    const allocSize = Math.max(256, Math.min(pool.size, this.#maxBufferSize)) & ~3;
    // Shaders often declare a full 64 KiB block for a small guest binding. Without the tail such a
    // binding near the end of a pool has to be copied elsewhere first, which ends the render pass.
    const uniformTail =
      allocSize + MAX_UNIFORM_BINDING_BYTES <= this.#maxBufferSize ? MAX_UNIFORM_BINDING_BYTES : 0;
    const buffer = device.createBuffer({
      label: this.#slotLabel(`pool-${pool.id}`),
      size: allocSize + uniformTail,
      usage:
        GPUBufferUsage.VERTEX |
        GPUBufferUsage.INDEX |
        GPUBufferUsage.UNIFORM |
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    pool.buffer = buffer;
    pool.allocatedSize = allocSize;
    pool.uniformTail = uniformTail;
    const ram = guestRam ?? this.#currentGuestRam;
    if (pool.needsInitialUpload && ram && pool.rawSize > 0 && pool.guestRamOffset < ram.byteLength) {
      const availRam = ram.byteLength - pool.guestRamOffset;
      const uploadBytes = Math.min(pool.rawSize, allocSize, availRam) & ~3;
      if (uploadBytes > 0) {
        this.#writeBufferFromGuestRam(device, buffer, 0, ram, pool.guestRamOffset, uploadBytes);
      }
    }
    pool.needsInitialUpload = false;
    return buffer;
  }

  /** Records the next whole frame of the slot in the foreground. */
  traceFrame(): Promise<FrameTraceResult> {
    return new Promise((resolve) => {
      this.#trace = new FrameTrace(resolve);
    });
  }

  getFallbackShaders(): readonly FallbackShader[] {
    return this.#fallbackShaders;
  }

  getStats(): GpuExecutorStats {
    let bufferPools = 0;
    let textures = 0;
    let samplers = 0;
    let shaders = 0;
    for (const slot of this.#slots.values()) {
      bufferPools += slot.pools.size;
      textures += slot.textures.size;
      samplers += slot.samplers.size;
      shaders += slot.shaders.size;
    }
    return {
      backend: 'webgpu',
      initialized: this.isReady,
      adapterDescription: this.#adapterDescription,
      canvasFormat: this.#canvasFormat,
      supportsBc: this.#supportsBc,
      supportsAstc: this.#supportsAstc,
      frameCount: this.#frameCount,
      drawsLastFrame: this.#drawsLastFrame,
      totalDraws: this.#totalDraws,
      packetsLastStream: this.#packetsLastStream,
      bufferPools,
      textures,
      samplers,
      shaders,
      renderPipelines: this.#renderPipelines.size,
      computePipelines: this.#computePipelines.size,
      lastError: this.#lastError,
    };
  }

  executeStream(
    streamBuffer: ArrayBufferLike,
    guestRam: Uint8Array,
    byteOffset = 0,
    byteLength = streamBuffer.byteLength - byteOffset,
  ): number {
    const device = this.#device;
    if (!device) {
      throw new Error('WebGpuExecutor is not initialized.');
    }

    this.#ensureActiveSlotRegistered();
    const reader = new GpuCmdStreamReader(streamBuffer, byteOffset, byteLength);
    const view = reader.view;
    const cursor: StreamPacketCursor = { op: GpuCmdOp.Nop, flags: 0, byteSize: 0, offset: 0 };

    this.#streamAborted = false;
    this.#samples = this.#sampleCounters.get(this.#activeSlotId) ?? null;
    this.#activeEncoder = device.createCommandEncoder({ label: 'wasmnx-stream' });
    this.#activePass = null;
    this.#activePassTargetKey = '';
    this.#forgetPassBindings();
    this.#encoderHasCommands = false;
    this.#blitWrittenInEncoder = false;
    this.#uniformStagingCursor = 0;
    this.#bufferUploadStagingCursor = 0;
    this.#deferredUploadCopies.length = 0;
    this.#activeEncoderUsesStaging = false;
    this.#encoderTouchedPools.clear();
    this.#currentGuestRam = guestRam;
    this.#streamSeq += 1;

    try {
      while (reader.next(cursor)) {
        if (this.#streamAborted || this.#deviceLost) {
          break;
        }
        if (this.#trace) this.#tracePacket(device, view, guestRam, cursor, this.#trace);
        else this.#dispatchPacket(device, view, guestRam, cursor);
      }
      if (!this.#streamAborted && !this.#deviceLost) {
        this.#flushPendingClears(device);
        this.#endActiveRenderPass();
        this.#submitPendingWork(device);
        if (this.#trace?.finished) {
          void this.#trace.collect(device);
          this.#trace = null;
        }
      } else {
        this.#repackCache.clear();
      }
    } catch (err) {
      // Recorded conversions never reached the queue, so their buffers hold nothing.
      this.#repackCache.clear();
      throw err;
    } finally {
      this.#samples?.submitted();
      this.#targetReaders.get(this.#activeSlotId)?.dropped();
      this.#activePass = null;
      this.#activeEncoder = null;
      this.#encoderHasCommands = false;
      this.#deferredUploadCopies.length = 0;
      this.#activeEncoderUsesStaging = false;
      this.#bufferUploadStagingCursor = 0;
      this.#encoderTouchedPools.clear();
      this.#currentGuestRam = null;
      this.#flushDeferredDestroys();
    }

    this.#packetsLastStream = reader.packetCount;
    return reader.packetCount;
  }

  #tracePacket(
    device: GPUDevice,
    view: DataView,
    guestRam: Uint8Array,
    pkt: StreamPacketCursor,
    trace: FrameTrace,
  ): void {
    const mine = this.#activeSlotId === this.#foregroundSlotId && !trace.finished;
    const before = this.#totalDraws;
    this.#dispatchPacket(device, view, guestRam, pkt);
    if (!mine) return;
    if (pkt.op === GpuCmdOp.Present) {
      const texId = view.getUint32(pkt.offset + GPU_CMD_OFFSETS.Present.texId, true);
      if (trace.recording) {
        trace.event(`present ${texId}`);
        this.#traceTexture(trace, texId);
        trace.finished = true;
      }
      trace.recording = true;
      return;
    }
    if (!trace.recording) return;
    this.#traceCommand(view, pkt, trace, this.#totalDraws !== before);
  }

  #traceTexture(trace: FrameTrace, id: number): void {
    const tex = this.#textures.get(id);
    if (!tex) return;
    const info = `${tex.width}x${tex.height}x${tex.layers} mips ${tex.levels} ${tex.webgpuFormat} guest format ${tex.guestFormat}`;
    trace.touch({ id, texture: tex.texture, info });
  }

  #traceCommand(view: DataView, pkt: StreamPacketCursor, trace: FrameTrace, drawn: boolean): void {
    const base = pkt.offset;
    const ps = this.#pipelineState;
    switch (pkt.op) {
      case GpuCmdOp.SetRenderTargets: {
        const rt = this.#rtState;
        const colors = rt.colorTexIds.slice(0, rt.colorCount);
        for (const id of [...colors, rt.depthTexId]) this.#traceTexture(trace, id);
        const views = colors.map((id, i) => `${id}.${rt.colorViewMips[i]}.${rt.colorViewLayers[i]}`);
        trace.event(`targets ${views.join(',')} depth ${rt.depthTexId}`);
        return;
      }
      case GpuCmdOp.DrawArrays:
      case GpuCmdOp.DrawElements: {
        const o = pkt.op === GpuCmdOp.DrawArrays ? GPU_CMD_OFFSETS.DrawArrays : GPU_CMD_OFFSETS.DrawElements;
        const count = view.getUint32(base + o.count, true);
        const instances = view.getUint32(base + o.instanceCount, true);
        const fs = this.#shaders.get(ps.fsId);
        const sampled = new Set<number>();
        for (const info of fs?.bindings ?? []) {
          if (info.kind !== 'texture') continue;
          const bound = this.#textureSamplers.get((GpuShaderStage.Fragment << 8) | (info.binding >> 1));
          if (bound) sampled.add(bound.texId);
        }
        for (const id of sampled) this.#traceTexture(trace, id);
        const outcome = drawn ? 'draw' : `skip(${this.#skipReason()})`;
        const { x, y, w, h, active } = this.#scissor;
        trace.event(
          `${outcome} v${ps.vsId} f${ps.fsId} n${count}x${instances} blend ${ps.blendEnable} depth ${ps.depthTest}/${ps.depthFunc}/${ps.depthWrite} scissor ${active ? [x, y, w, h].join(',') : 'off'} tex ${[...sampled].join(',')}`,
        );
        return;
      }
      case GpuCmdOp.DispatchCompute: {
        const o = GPU_CMD_OFFSETS.DispatchCompute;
        const csId = view.getUint32(base + o.csId, true);
        const groups = [o.groupsX, o.groupsY, o.groupsZ].map((at) => view.getUint32(base + at, true));
        const failed = this.#shaders.get(csId)?.failed ?? true;
        trace.event(`${failed ? 'skip(shader) ' : ''}compute c${csId} ${groups.join('x')}`);
        return;
      }
      case GpuCmdOp.ClearColor: {
        const o = GPU_CMD_OFFSETS.ClearColor;
        const color = [o.r, o.g, o.b, o.a].map((at) => view.getFloat32(base + at, true).toFixed(3));
        trace.event(`clear ${view.getUint32(base + o.rtIndex, true)} ${color.join(',')}`);
        return;
      }
      case GpuCmdOp.CopyTextureToTexture: {
        const o = GPU_CMD_OFFSETS.CopyTextureToTexture;
        const src = view.getUint32(base + o.srcTex, true);
        const dst = view.getUint32(base + o.dstTex, true);
        this.#traceTexture(trace, src);
        this.#traceTexture(trace, dst);
        trace.event(`copy ${src} to ${dst}`);
        return;
      }
      case GpuCmdOp.ClearDepthStencil:
        trace.event(`clear depth ${this.#traceDepthClear(view, base)}`);
        return;
      case GpuCmdOp.CopyBufferToTexture:
        trace.event('copy buffer to texture');
    }
  }

  #traceDepthClear(view: DataView, base: number): string {
    const o = GPU_CMD_OFFSETS.ClearDepthStencil;
    const { active, x, y, w, h } = this.#scissor;
    const depth = view.getFloat32(base + o.depth, true);
    const mask = view.getUint32(base + o.mask, true);
    return `${depth} mask ${mask} area ${active ? [x, y, w, h].join(',') : 'all'}`;
  }

  #skipReason(): string {
    const { vsId, fsId } = this.#pipelineState;
    const vs = this.#shaders.get(vsId);
    if (!vs || vs.failed) return 'vertex shader';
    if (this.#shaders.get(fsId)?.failed) return 'fragment shader';
    if (!this.#resolveActiveAttachments().hasAny) return 'no target';
    for (const key of this.#pendingPipelines.keys()) {
      if (key.startsWith(`${this.#activeSlotId}|${vsId}|${fsId}|`)) return 'compiling';
    }
    return 'pipeline';
  }

  /** Packets that repeat per draw. The rest live in a separate method because their rare and
   *  varied types would otherwise keep deoptimizing this one. */
  #dispatchPacket(
    device: GPUDevice,
    view: DataView,
    guestRam: Uint8Array,
    pkt: StreamPacketCursor,
  ): void {
    const base = pkt.offset;

    switch (pkt.op) {
      case GpuCmdOp.UploadBufferData:
        this.#uploadBufferData(device, view, guestRam, base);
        return;

      case GpuCmdOp.SetRenderTargets: {
        const o = GPU_CMD_OFFSETS.SetRenderTargets;
        const colorCount = Math.min(8, view.getUint32(base + o.colorCount, true));
        const depthTexId = view.getUint32(base + o.depthTexId, true);
        let width = view.getUint32(base + o.width, true);
        let height = view.getUint32(base + o.height, true);
        const colorTexIds = [0, 0, 0, 0, 0, 0, 0, 0];
        const colorViewFormats = [0, 0, 0, 0, 0, 0, 0, 0];
        const colorViewMips = [0, 0, 0, 0, 0, 0, 0, 0];
        const colorViewLayers = [0, 0, 0, 0, 0, 0, 0, 0];
        const hasViewFormats = pkt.byteSize >= o.colorViewFormats + 8;
        const hasViewSubresources = pkt.byteSize >= GPU_CMD_SIZES.SetRenderTargets;
        const depthViewMip = hasViewSubresources ? view.getUint8(base + o.depthViewMip) : 0;
        const depthViewLayer = hasViewSubresources
          ? view.getUint16(base + o.depthViewLayer, true)
          : 0;
        for (let i = 0; i < colorCount; i += 1) {
          colorTexIds[i] = view.getUint32(base + o.colorTexIds + i * 4, true);
          if (hasViewFormats) {
            colorViewFormats[i] = view.getUint8(base + o.colorViewFormats + i);
          }
          if (hasViewSubresources) {
            colorViewMips[i] = view.getUint8(base + o.colorViewMips + i);
            colorViewLayers[i] = view.getUint16(base + o.colorViewLayers + i * 2, true);
          }
          if ((width === 0 || height === 0) && colorTexIds[i] !== 0) {
            const t = this.#textures.get(colorTexIds[i]!);
            if (t) {
              const m = Math.min(colorViewMips[i]!, Math.max(0, t.levels - 1));
              width = Math.max(1, t.width >> m);
              height = Math.max(1, t.height >> m);
            }
          }
        }
        if ((width === 0 || height === 0) && depthTexId !== 0) {
          const dt = this.#textures.get(depthTexId);
          if (dt) {
            const m = Math.min(depthViewMip, Math.max(0, dt.levels - 1));
            width = Math.max(1, dt.width >> m);
            height = Math.max(1, dt.height >> m);
          }
        }

        const nextKey = this.#buildRenderTargetKey(
          colorCount,
          colorTexIds,
          colorViewFormats,
          colorViewMips,
          colorViewLayers,
          depthTexId,
          depthViewMip,
          depthViewLayer,
        );
        const curKey = this.#buildRenderTargetKey(
          this.#rtState.colorCount,
          this.#rtState.colorTexIds,
          this.#rtState.colorViewFormats,
          this.#rtState.colorViewMips,
          this.#rtState.colorViewLayers,
          this.#rtState.depthTexId,
          this.#rtState.depthViewMip,
          this.#rtState.depthViewLayer,
        );
        if (nextKey !== curKey) {
          this.#flushPendingClears(device);
        }
        if (nextKey !== this.#activePassTargetKey) {
          this.#endActiveRenderPass();
        }

        this.#resolvedAttachments = null;
        this.#rtState = {
          colorCount,
          colorTexIds,
          colorViewFormats,
          colorViewMips,
          colorViewLayers,
          depthTexId,
          depthViewMip,
          depthViewLayer,
          width,
          height,
        };
        return;
      }

      case GpuCmdOp.SetViewport: {
        const o = GPU_CMD_OFFSETS.SetViewport;
        this.#viewport = {
          x: view.getFloat32(base + o.x, true),
          y: view.getFloat32(base + o.y, true),
          w: view.getFloat32(base + o.w, true),
          h: view.getFloat32(base + o.h, true),
          zNear: view.getFloat32(base + o.zNear, true),
          zFar: view.getFloat32(base + o.zFar, true),
        };
        if (this.#activePass) {
          this.#applyViewport(this.#activePass);
        }
        return;
      }

      case GpuCmdOp.SetScissor: {
        const o = GPU_CMD_OFFSETS.SetScissor;
        this.#scissor = {
          x: view.getInt32(base + o.x, true),
          y: view.getInt32(base + o.y, true),
          w: view.getInt32(base + o.w, true),
          h: view.getInt32(base + o.h, true),
          active: true,
        };
        if (this.#activePass) {
          this.#applyScissor(this.#activePass);
        }
        return;
      }

      case GpuCmdOp.SetPipelineState: {
        const state = this.#pipelineStates.intern(view, pkt);
        this.#pipelineState = state.value;
        this.#pipelineStateId = state.id;
        return;
      }

      case GpuCmdOp.SetVertexFormat: {
        const format = this.#vertexFormats.intern(view, pkt);
        this.#vertexAttribs = format.value.attribs;
        this.#vertexStreams = format.value.streams;
        this.#vertexFormatId = format.id;
        return;
      }

      case GpuCmdOp.BindVertexBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        const slot = view.getUint32(base + o.slot, true);
        this.#vertexBuffers.set(slot, {
          poolId: view.getUint32(base + o.poolId, true),
          offset: readU64(view, base + o.offset),
          size: readU64(view, base + o.size),
        });
        return;
      }

      case GpuCmdOp.BindIndexBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        this.#indexBuffer = {
          poolId: view.getUint32(base + o.poolId, true),
          indexType: view.getUint32(base + o.extra, true) as GpuIndexType,
          offset: readU64(view, base + o.offset),
          size: readU64(view, base + o.size),
        };
        return;
      }

      case GpuCmdOp.BindUniformBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        const stage = view.getUint32(base + o.stage, true);
        const slot = view.getUint32(base + o.slot, true);
        this.#uniformBuffers.set((stage << 8) | slot, {
          poolId: view.getUint32(base + o.poolId, true),
          offset: readU64(view, base + o.offset),
          size: readU64(view, base + o.size),
        });
        return;
      }

      case GpuCmdOp.BindStorageBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        const stage = view.getUint32(base + o.stage, true);
        const slot = view.getUint32(base + o.slot, true);
        this.#storageBuffers.set((stage << 8) | slot, {
          poolId: view.getUint32(base + o.poolId, true),
          offset: readU64(view, base + o.offset),
          size: readU64(view, base + o.size),
        });
        return;
      }

      case GpuCmdOp.BindTextureSampler: {
        const o = GPU_CMD_OFFSETS.BindTextureSampler;
        const stage = view.getUint32(base + o.stage, true);
        const slot = view.getUint32(base + o.slot, true);
        this.#textureSamplers.set((stage << 8) | slot, {
          texId: view.getUint32(base + o.texId, true),
          samplerId: view.getUint32(base + o.samplerId, true),
        });
        return;
      }

      case GpuCmdOp.SetBlendConstant: {
        const o = GPU_CMD_OFFSETS.SetBlendConstant;
        this.#blendConstant = {
          r: view.getFloat32(base + o.r, true),
          g: view.getFloat32(base + o.g, true),
          b: view.getFloat32(base + o.b, true),
          a: view.getFloat32(base + o.a, true),
        };
        this.#activePass?.setBlendConstant(this.#blendConstant);
        return;
      }

      case GpuCmdOp.ResetSamples:
        this.#ensureSampleCounter(device).reset(this.#activePass);
        if (this.#samples?.nearlyFull) this.#flushEncoderBeforeQueueWrite(device);
        return;

      case GpuCmdOp.ReportSamples: {
        const o = GPU_CMD_OFFSETS.ReportSamples;
        this.#ensureSampleCounter(device).report(
          this.#activePass,
          view.getBigUint64(base + o.address, true),
          view.getBigUint64(base + o.estimate, true),
          view.getUint32(base + o.seq, true),
        );
        return;
      }

      case GpuCmdOp.ReadTexture: {
        const o = GPU_CMD_OFFSETS.ReadTexture;
        this.#readTarget(
          device,
          view.getUint32(base + o.texId, true),
          view.getUint32(base + o.width, true),
          view.getUint32(base + o.height, true),
          view.getUint32(base + o.seq, true),
        );
        return;
      }

      case GpuCmdOp.DrawArrays: {
        const o = GPU_CMD_OFFSETS.DrawArrays;
        const topology = view.getUint32(base + o.topology, true) as GpuTopology;
        const first = view.getUint32(base + o.first, true);
        const count = view.getUint32(base + o.count, true);
        const baseInstance = view.getUint32(base + o.baseInstance, true);
        const instanceCount = Math.max(1, view.getUint32(base + o.instanceCount, true));
        const drawsBefore = this.#totalDraws;
        this.#executeDrawArrays(device, topology, first, count, baseInstance, instanceCount);
        if (this.#totalDraws === drawsBefore) this.#samples?.skipDraw();
        return;
      }

      case GpuCmdOp.DrawElements: {
        const o = GPU_CMD_OFFSETS.DrawElements;
        const topology = view.getUint32(base + o.topology, true) as GpuTopology;
        const indexType = view.getUint32(base + o.indexType, true) as GpuIndexType;
        const count = view.getUint32(base + o.count, true);
        const baseVertex = view.getInt32(base + o.baseVertex, true);
        const baseInstance = view.getUint32(base + o.baseInstance, true);
        const instanceCount = Math.max(1, view.getUint32(base + o.instanceCount, true));
        const indexOffset = readU64(view, base + o.indexOffset);
        const drawsBefore = this.#totalDraws;
        this.#executeDrawElements(
          device,
          topology,
          indexType,
          count,
          baseVertex,
          baseInstance,
          instanceCount,
          indexOffset,
        );
        if (this.#totalDraws === drawsBefore) this.#samples?.skipDraw();
        return;
      }

      default:
        this.#dispatchResourcePacket(device, view, guestRam, pkt);
    }
  }

  #uploadBufferData(device: GPUDevice, view: DataView, guestRam: Uint8Array, base: number): void {
    const o = GPU_CMD_OFFSETS.UploadBufferData;
    const poolId = view.getUint32(base + o.poolId, true);
    const poolOffset = readU64(view, base + o.offset);
    const size = readU64(view, base + o.size);
    const ramOffset = readU64(view, base + o.guestRamOffset);
    const pool = this.#pools.get(poolId);
    if (!pool || size <= 0 || ramOffset + size > guestRam.byteLength) {
      return;
    }
    const buffer = this.#ensurePoolBuffer(device, pool, guestRam);
    if (!buffer || poolOffset >= pool.allocatedSize) {
      return;
    }
    pool.lastUploadOffset = poolOffset;
    pool.lastUploadSize = size;
    pool.lastUploadRamOffset = ramOffset;
    pool.lastUploadStreamId = this.#streamSeq;
    const delta = poolOffset & 3;
    const alignedPoolOff = poolOffset - delta;
    const maxPoolLen = pool.allocatedSize - alignedPoolOff;
    this.#repackCache.invalidateRange(pool.uid, alignedPoolOff, poolOffset + size + 3);

    if (delta === 0) {
      const roundedLen = Math.min(alignUp4(size), maxPoolLen) & ~3;
      if (roundedLen <= 0) {
        return;
      }
      if (ramOffset + roundedLen <= guestRam.byteLength) {
        this.#writePoolUpload(device, poolId, buffer, alignedPoolOff, guestRam, ramOffset, roundedLen);
      } else {
        this.#writePoolUpload(device, poolId, buffer, alignedPoolOff, guestRam, ramOffset, roundedLen, Math.min(size, roundedLen));
      }
    } else if (ramOffset >= delta) {
      const alignedRamOff = ramOffset - delta;
      const roundedLen = Math.min(alignUp4(size + delta), maxPoolLen) & ~3;
      if (roundedLen > 0 && alignedRamOff + roundedLen <= guestRam.byteLength) {
        this.#writePoolUpload(device, poolId, buffer, alignedPoolOff, guestRam, alignedRamOff, roundedLen);
      }
    }
  }

  /** `paddedCopyBytes` >= 0 means only that much is guest data and the rest is zero. */
  #writePoolUpload(
    device: GPUDevice,
    poolId: number,
    buffer: GPUBuffer,
    alignedPoolOff: number,
    guestRam: Uint8Array,
    srcOff: number,
    roundedLen: number,
    paddedCopyBytes = -1,
  ): void {
    const enc = this.#activeEncoder;
    if (!this.#bufferUploadStaging && enc && typeof enc.copyBufferToBuffer === 'function') {
      this.#bufferUploadStagingCapacity = 16 * 1024 * 1024;
      this.#bufferUploadStagingCursor = 0;
      this.#bufferUploadStagingCpu = new Uint8Array(this.#bufferUploadStagingCapacity);
      this.#bufferUploadStaging = device.createBuffer({
        label: 'wasmnx-buffer-upload-staging',
        size: this.#bufferUploadStagingCapacity,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    }
    const staging = this.#bufferUploadStaging;
    const stagingCpu = this.#bufferUploadStagingCpu;
    // Batch uploads into #bufferUploadStagingCpu (flushed in one queue.writeBuffer on submit).
    // Disjoint uploads record into #deferredUploadCopies (submitted BEFORE #activeEncoder)
    // so active render passes are NOT split on every draw; overlapping WAR/WAW uploads
    // split the active render pass and copy in-order on #activeEncoder.
    if (
      enc &&
      typeof enc.copyBufferToBuffer === 'function' &&
      staging &&
      stagingCpu &&
      roundedLen <= this.#bufferUploadStagingCapacity
    ) {
      if (this.#bufferUploadStagingCursor + roundedLen > this.#bufferUploadStagingCapacity) {
        this.#flushEncoderBeforeQueueWrite(device);
      }
      const curEnc = this.#activeEncoder;
      if (curEnc) {
        const stageOff = this.#bufferUploadStagingCursor;
        const alignedLen = alignUp4(roundedLen);
        this.#bufferUploadStagingCursor += alignedLen;
        if (paddedCopyBytes >= 0) {
          stagingCpu.set(guestRam.subarray(srcOff, srcOff + paddedCopyBytes), stageOff);
          if (roundedLen > paddedCopyBytes) {
            stagingCpu.fill(0, stageOff + paddedCopyBytes, stageOff + roundedLen);
          }
        } else {
          stagingCpu.set(guestRam.subarray(srcOff, srcOff + roundedLen), stageOff);
        }
        const hasHazard =
          this.#encoderHasCommands &&
          this.#overlapsPoolRangeTouched(poolId, alignedPoolOff, alignedPoolOff + roundedLen);
        if (!hasHazard) {
          this.#deferredUploadCopies.push({
            stageOff,
            dstBuf: buffer,
            dstOff: alignedPoolOff,
            len: roundedLen,
          });
          return;
        }
        this.#endActiveRenderPass();
        curEnc.copyBufferToBuffer(staging, stageOff, buffer, alignedPoolOff, roundedLen);
        this.#encoderHasCommands = true;
        this.#activeEncoderUsesStaging = true;
        this.#markPoolRangeTouched(poolId, alignedPoolOff, alignedPoolOff + roundedLen);
        return;
      }
    }
    this.#flushEncoderBeforeQueueWrite(device);
    if (paddedCopyBytes >= 0) {
      const padded = new Uint8Array(roundedLen);
      padded.set(guestRam.subarray(srcOff, srcOff + paddedCopyBytes), 0);
      device.queue.writeBuffer(buffer, alignedPoolOff, padded, 0, roundedLen);
    } else {
      this.#writeBufferFromGuestRam(device, buffer, alignedPoolOff, guestRam, srcOff, roundedLen);
    }
  }

  #dispatchResourcePacket(
    device: GPUDevice,
    view: DataView,
    guestRam: Uint8Array,
    pkt: StreamPacketCursor,
  ): void {
    const base = pkt.offset;

    switch (pkt.op) {
      case GpuCmdOp.Nop:
        return;

      case GpuCmdOp.CreateBufferPool: {
        const o = GPU_CMD_OFFSETS.CreateBufferPool;
        const poolId = view.getUint32(base + o.poolId, true);
        const flags = view.getUint32(base + o.flags, true);
        const guestRamOffset = readU64(view, base + o.guestRamOffset);
        const rawSize = readU64(view, base + o.size);
        const alignedSize = Math.max(256, Math.ceil(Math.max(0, rawSize) / 4) * 4);

        const existing = this.#pools.get(poolId);
        if (existing) {
          if (existing.buffer) {
            this.#deferredDestroyBuffers.push(existing.buffer);
          }
          this.#repackCache.dropPool(existing.uid);
          this.#bindGroupCache.clear();
        }

        const isVirtualOrPhysical =
          (flags & (NVN_POOL_FLAG_VIRTUAL | NVN_POOL_FLAG_PHYSICAL)) !== 0;

        // Defer GPUBuffer creation until actual buffer usage so large NVN virtual,
        // physical, shader-code, and texture-only pools never consume GPUBuffer VRAM.
        this.#pools.set(poolId, {
          id: poolId,
          uid: this.#nextPoolUid++,
          buffer: null,
          guestRamOffset,
          rawSize,
          size: alignedSize,
          allocatedSize: 0,
          uniformTail: 0,
          flags,
          needsInitialUpload: !isVirtualOrPhysical && rawSize > 0,
          lastUploadOffset: 0,
          lastUploadSize: 0,
          lastUploadRamOffset: 0,
          lastUploadStreamId: 0,
        });
        return;
      }

      case GpuCmdOp.DestroyBufferPool: {
        const poolId = view.getUint32(base + GPU_CMD_OFFSETS.DestroyBufferPool.poolId, true);
        const entry = this.#pools.get(poolId);
        if (entry) {
          if (entry.buffer) {
            this.#deferredDestroyBuffers.push(entry.buffer);
          }
          this.#repackCache.dropPool(entry.uid);
          this.#pools.delete(poolId);
          this.#encoderTouchedPools.delete(poolId);
          this.#bindGroupCache.clear();
        }
        return;
      }

      case GpuCmdOp.CreateTexture: {
        const o = GPU_CMD_OFFSETS.CreateTexture;
        const texId = view.getUint32(base + o.texId, true);
        const guestWidth = Math.max(1, view.getUint32(base + o.width, true));
        const guestHeight = Math.max(1, view.getUint32(base + o.height, true));
        const depth = Math.max(1, view.getUint32(base + o.depth, true));
        const guestLevels = Math.max(1, view.getUint32(base + o.levels, true));
        const layers = Math.max(1, view.getUint32(base + o.layers, true));
        const guestFormat = view.getUint32(base + o.format, true) as GpuFormat;
        const target = view.getUint32(base + o.target, true) as GpuTextureTarget;
        const skippedLevels =
          this.#reducedTextures && canSkipLargestLevel(guestFormat, target, guestWidth, guestHeight, guestLevels) ? 1 : 0;
        const width = guestWidth >> skippedLevels;
        const height = guestHeight >> skippedLevels;
        const levels = guestLevels - skippedLevels;
        const texFlags = view.getUint32(base + o.flags, true);
        const swizzle = unpackNvnSwizzle(texFlags);

        const existing = this.#textures.get(texId);
        if (existing) {
          this.#deferredDestroyTextures.push(existing.texture);
          if (existing.feedbackCopy) {
            this.#deferredDestroyTextures.push(existing.feedbackCopy);
          }
          if (existing.depthColorResolveTex) {
            this.#deferredDestroyTextures.push(existing.depthColorResolveTex);
          }
          if (existing.depthProxies) {
            for (const proxy of existing.depthProxies.values()) {
              this.#deferredDestroyTextures.push(proxy.texture);
            }
            existing.depthProxies.clear();
          }
          this.#bindGroupCache.clear();
        }

        const fmtInfo = getGpuFormatInfo(guestFormat);
        const bcStorage =
          this.#supportsBc || !this.#bcTranscoder || target === GpuTextureTarget.Tex1D || target === GpuTextureTarget.Tex3D
            ? null
            : bcStorageFor(guestFormat, swizzle, this.#supportsAstc);
        const swizzleToRgba8 =
          bcStorage === null &&
          ((swizzle !== null &&
            (guestFormat === GpuFormat.BC4RUnorm ||
              guestFormat === GpuFormat.BC5RGUnorm ||
              guestFormat === GpuFormat.R8Unorm ||
              guestFormat === GpuFormat.RG8Unorm ||
              guestFormat === GpuFormat.RGBA8Unorm ||
              guestFormat === GpuFormat.RGBA8UnormSrgb ||
              guestFormat === GpuFormat.BGRA8Unorm ||
              guestFormat === GpuFormat.BGRA8UnormSrgb)) ||
            (!this.#supportsBc &&
              (guestFormat === GpuFormat.BC4RUnorm || guestFormat === GpuFormat.BC5RGUnorm)));
        const swizzleToRgba16f: FloatSwizzleSourceKind | null =
          !swizzleToRgba8 && swizzle !== null
            ? guestFormat === GpuFormat.R16Float
              ? 'r16f'
              : guestFormat === GpuFormat.RG16Float
                ? 'rg16f'
                : guestFormat === GpuFormat.RGBA16Float
                  ? 'rgba16f'
                  : guestFormat === GpuFormat.R16Unorm
                    ? 'r16unorm'
                    : guestFormat === GpuFormat.RG16Unorm
                      ? 'rg16unorm'
                      : guestFormat === GpuFormat.R32Float
                        ? 'r32f'
                        : guestFormat === GpuFormat.RG32Float
                          ? 'rg32f'
                          : null
            : null;
        const decodeAstc =
          fmtInfo.astc !== undefined && (!this.#supportsAstc || swizzle !== null);
        const recompressAstcToBcn: 'bc3' | 'bc7' | null =
          decodeAstc &&
          fmtInfo.astc !== undefined &&
          this.#supportsBc &&
          this.#astcRecompressMode !== 'off' &&
          this.#bcnEncoder !== null &&
          target !== GpuTextureTarget.Tex1D &&
          target !== GpuTextureTarget.Tex3D &&
          width >= 4 &&
          height >= 4 &&
          (width & 3) === 0 &&
          (height & 3) === 0
            ? this.#astcRecompressMode
            : null;
        const unsupportedCompressed =
          bcStorage === null &&
          !swizzleToRgba8 &&
          !swizzleToRgba16f &&
          !decodeAstc &&
          ((fmtInfo.requiresFeature === 'texture-compression-bc' && !this.#supportsBc) ||
            (fmtInfo.requiresFeature === 'texture-compression-astc' && !this.#supportsAstc));
        let webgpuFormat: GPUTextureFormat = swizzleToRgba8
          ? guestFormat === GpuFormat.RGBA8UnormSrgb || guestFormat === GpuFormat.BGRA8UnormSrgb
            ? 'rgba8unorm-srgb'
            : 'rgba8unorm'
          : recompressAstcToBcn && fmtInfo.astc
            ? recompressAstcToBcn === 'bc7'
              ? fmtInfo.astc.srgb
                ? 'bc7-rgba-unorm-srgb'
                : 'bc7-rgba-unorm'
              : fmtInfo.astc.srgb
                ? 'bc3-rgba-unorm-srgb'
                : 'bc3-rgba-unorm'
            : decodeAstc && fmtInfo.astc
              ? fmtInfo.astc.srgb
                ? 'rgba8unorm-srgb'
                : 'rgba8unorm'
              : swizzleToRgba16f
                ? 'rgba16float'
                : unsupportedCompressed
                  ? 'rgba8unorm'
                  : fmtInfo.webgpuFormat;
        if (bcStorage) {
          webgpuFormat = bcStorageTextureFormat(bcStorage, fmtInfo.webgpuFormat.endsWith('-srgb'));
        }
        if (webgpuFormat === 'depth32float-stencil8' && !this.#supportsDepth32FloatStencil8) {
          webgpuFormat = 'depth24plus-stencil8';
        }
        let promoteRg11b10ToRgba16f = false;
        if (webgpuFormat === 'rg11b10ufloat' && !this.#supportsRg11b10ufloatRenderable) {
          // Core WebGPU disallows RENDER_ATTACHMENT on rg11b10ufloat without the optional
          // rg11b10ufloat-renderable feature; promote to rgba16float so HDR passes render.
          webgpuFormat = 'rgba16float';
          promoteRg11b10ToRgba16f = true;
        }

        const dimension: GPUTextureDimension =
          target === GpuTextureTarget.Tex1D
            ? '1d'
            : target === GpuTextureTarget.Tex3D
              ? '3d'
              : '2d';
        let promoteSnormToFloat16: 0 | 1 | 2 | 4 = 0;
        if (dimension !== '1d' && !bcStorage && NON_RENDERABLE_FORMATS.has(webgpuFormat)) {
          // Core WebGPU disallows RENDER_ATTACHMENT on snorm8 formats; promote 2D/3D snorm8
          // textures to filterable, blendable, renderable float16 formats so G-buffer passes work.
          if (webgpuFormat === 'r8snorm') {
            promoteSnormToFloat16 = 1;
            webgpuFormat = swizzle ? 'rgba16float' : 'r16float';
          } else if (webgpuFormat === 'rg8snorm') {
            promoteSnormToFloat16 = 2;
            webgpuFormat = swizzle ? 'rgba16float' : 'rg16float';
          } else if (webgpuFormat === 'rgba8snorm') {
            promoteSnormToFloat16 = 4;
            webgpuFormat = 'rgba16float';
          }
        }
        // Shaders filter plain 32-bit textures themselves where the GPU can't. Exponential shadow
        // maps hold values far beyond the 16-bit range. The rest makes do with half floats.
        const filteredInShader =
          target === GpuTextureTarget.Tex2D && levels === 1 && (webgpuFormat === 'r32float' || webgpuFormat === 'rg32float');
        const halfFloat =
          this.#supportsFloat32Filterable || dimension === '1d' || filteredInShader
            ? undefined
            : HALF_FLOAT_FORMATS[webgpuFormat];
        const halfFloatChannels = halfFloat?.channels ?? 0;
        if (halfFloat) webgpuFormat = halfFloat.format;
        const rawDepthOrLayers =
          dimension === '1d'
            ? 1
            : target === GpuTextureTarget.Tex3D
              ? Math.min(depth, this.#maxTextureDim3D)
              : target === GpuTextureTarget.TexCube
                ? Math.max(6, Math.min(layers, this.#maxTextureArrayLayers))
                : target === GpuTextureTarget.TexCubeArray
                  ? Math.max(
                      6,
                      Math.min(
                        Math.ceil(layers / 6) * 6,
                        Math.floor(this.#maxTextureArrayLayers / 6) * 6,
                      ),
                    )
                  : Math.min(layers, this.#maxTextureArrayLayers);

        const isCompressed =
          recompressAstcToBcn !== null ||
          bcStorage?.kind === 'astc' ||
          (!bcStorage && !swizzleToRgba8 && !decodeAstc && !unsupportedCompressed && fmtInfo.requiresFeature !== undefined);
        const allocBlockW = recompressAstcToBcn !== null ? 4 : fmtInfo.blockWidth;
        const allocBlockH = recompressAstcToBcn !== null ? 4 : fmtInfo.blockHeight;
        const allocBytesPerBlock = recompressAstcToBcn !== null || bcStorage ? 16 : fmtInfo.bytesPerBlock;
        const maxDimX =
          dimension === '1d'
            ? this.#maxTextureDim1D
            : dimension === '3d'
              ? this.#maxTextureDim3D
              : this.#maxTextureDim2D;
        const maxDimY = dimension === '3d' ? this.#maxTextureDim3D : this.#maxTextureDim2D;
        let texWidth = Math.min(
          maxDimX,
          isCompressed ? Math.ceil(width / allocBlockW) * allocBlockW : width,
        );
        let texHeight =
          dimension === '1d'
            ? 1
            : Math.min(
                maxDimY,
                isCompressed
                  ? Math.ceil(height / allocBlockH) * allocBlockH
                  : height,
              );
        let depthOrArrayLayers = Math.max(1, rawDepthOrLayers);
        const estBytesPerTexel = isCompressed
          ? allocBytesPerBlock / (allocBlockW * allocBlockH)
          : promoteRg11b10ToRgba16f || swizzleToRgba16f !== null
            ? 8
            : promoteSnormToFloat16 > 0
              ? (swizzle ? 4 : promoteSnormToFloat16) * 2
              : Math.max(4, fmtInfo.bytesPerBlock);
        while (
          texWidth * texHeight * depthOrArrayLayers * estBytesPerTexel > MAX_SINGLE_TEXTURE_BYTES &&
          (texWidth > 64 || texHeight > 64 || depthOrArrayLayers > 1)
        ) {
          if (depthOrArrayLayers > 1 && target !== GpuTextureTarget.TexCube) {
            depthOrArrayLayers = Math.max(1, depthOrArrayLayers >> 1);
          } else {
            texWidth = Math.max(allocBlockW, (texWidth >> 1) - ((texWidth >> 1) % allocBlockW));
            if (dimension !== '1d') {
              texHeight = Math.max(
                allocBlockH,
                (texHeight >> 1) - ((texHeight >> 1) % allocBlockH),
              );
            }
          }
        }
        if (isCompressed) {
          texWidth = Math.max(allocBlockW, Math.floor(texWidth / allocBlockW) * allocBlockW);
          if (dimension !== '1d') {
            texHeight = Math.max(allocBlockH, Math.floor(texHeight / allocBlockH) * allocBlockH);
          }
        }
        const maxMipLevels =
          dimension === '1d'
            ? 1
            : Math.floor(
                Math.log2(Math.max(texWidth, texHeight, dimension === '3d' ? depth : 1)),
              ) + 1;
        const clampedLevels = Math.max(1, Math.min(levels, maxMipLevels));
        const canBeRenderAttachment =
          !isCompressed &&
          !unsupportedCompressed &&
          (dimension === '2d' || (dimension === '3d' && !fmtInfo.isDepth)) &&
          !NON_RENDERABLE_FORMATS.has(webgpuFormat);
        let usage =
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.COPY_SRC;
        if (canBeRenderAttachment) {
          usage |= GPUTextureUsage.RENDER_ATTACHMENT;
        }

        const altSrgbFormat: GPUTextureFormat | null =
          canBeRenderAttachment && webgpuFormat === 'rgba8unorm-srgb'
            ? 'rgba8unorm'
            : canBeRenderAttachment && webgpuFormat === 'rgba8unorm'
              ? 'rgba8unorm-srgb'
              : canBeRenderAttachment && webgpuFormat === 'bgra8unorm-srgb'
                ? 'bgra8unorm'
                : canBeRenderAttachment && webgpuFormat === 'bgra8unorm'
                  ? 'bgra8unorm-srgb'
                  : null;

        const texDesc: GPUTextureDescriptor = {
          label: this.#slotLabel(`tex-${texId}`),
          size: { width: texWidth, height: texHeight, depthOrArrayLayers },
          mipLevelCount: clampedLevels,
          dimension,
          format: webgpuFormat,
          usage,
        };
        if (altSrgbFormat) {
          texDesc.viewFormats = [altSrgbFormat];
        }
        const texture = device.createTexture(texDesc);
        if (this.#streamAborted || this.#deviceLost) {
          texture.destroy();
          return;
        }

        const attachViewDesc: GPUTextureViewDescriptor =
          dimension === '3d'
            ? {
                dimension: '3d',
                baseMipLevel: 0,
                mipLevelCount: 1,
              }
            : {
                dimension: '2d',
                baseMipLevel: 0,
                mipLevelCount: 1,
                baseArrayLayer: 0,
                arrayLayerCount: 1,
              };
        const attachmentView = canBeRenderAttachment ? texture.createView(attachViewDesc) : null;
        const altSrgbAttachmentView = altSrgbFormat
          ? texture.createView({
              ...attachViewDesc,
              format: altSrgbFormat,
            })
          : null;
        const presentView =
          dimension === '2d' &&
          (webgpuFormat === 'rgba8unorm-srgb' || webgpuFormat === 'bgra8unorm-srgb')
            ? altSrgbAttachmentView
            : null;

        this.#resolvedAttachments = null;
        this.#textures.set(texId, {
          id: texId,
          texture,
          view: this.#createSamplingView({
            texture,
            target,
            isDepth: fmtInfo.isDepth,
            isStencil: fmtInfo.isStencil,
            levels: clampedLevels,
            highestUploadedMip: 0,
          }),
          view2dArray: null,
          viewCubeArray: null,
          attachmentView,
          altSrgbFormat,
          altSrgbAttachmentView,
          subAttachmentViews: null,
          presentView,
          feedbackCopy: null,
          feedbackCopyView: null,
          feedbackCopyView2dArray: null,
          depthColorResolveTex: null,
          depthColorResolveView: null,
          depthColorResolveView2dArray: null,
          depthWriteGen: 1,
          depthColorResolvedGen: 0,
          colorWriteGen: 1,
          integerCopy: null,
          width: texWidth,
          height: texHeight,
          depth: target === GpuTextureTarget.Tex3D ? depthOrArrayLayers : depth,
          levels: clampedLevels,
          skippedLevels,
          highestUploadedMip: 0,
          layers: depthOrArrayLayers,
          guestFormat,
          webgpuFormat,
          target,
          isDepth: fmtInfo.isDepth,
          isStencil: fmtInfo.isStencil,
          isFallbackCompressed: unsupportedCompressed,
          swizzle,
          swizzleToRgba8,
          swizzleToRgba16f,
          decodeAstcToRgba8: decodeAstc,
          recompressAstcToBcn,
          bcStorage,
          emptyAstcParts:
            bcStorage?.kind === 'astc'
              ? new Uint8Array(clampedLevels * depthOrArrayLayers).fill(1)
              : null,
          promoteRg11b10ToRgba16f,
          promoteSnormToFloat16,
          halfFloatChannels,
          depthClearGen: 0,
          stencilClearGen: 0,
          syncedDepthClearGen: 0,
          syncedStencilClearGen: 0,
          lastDepthClearValue: 1.0,
          lastStencilClearValue: 0,
          depthProxies: null,
        });
        return;
      }

      case GpuCmdOp.DestroyTexture: {
        const texId = view.getUint32(base + GPU_CMD_OFFSETS.DestroyTexture.texId, true);
        const entry = this.#textures.get(texId);
        if (entry) {
          this.#deferredDestroyTextures.push(entry.texture);
          const shadows = this.#blockShadows.get(entry);
          if (shadows) {
            for (const shadow of shadows.values()) this.#deferredDestroyTextures.push(shadow);
            this.#blockShadows.delete(entry);
          }
          if (entry.feedbackCopy) {
            this.#deferredDestroyTextures.push(entry.feedbackCopy);
          }
          if (entry.depthColorResolveTex) {
            this.#deferredDestroyTextures.push(entry.depthColorResolveTex);
          }
          if (entry.depthProxies) {
            for (const proxy of entry.depthProxies.values()) {
              this.#deferredDestroyTextures.push(proxy.texture);
            }
            entry.depthProxies.clear();
          }
          this.#resolvedAttachments = null;
          this.#textures.delete(texId);
          this.#bindGroupCache.clear();
          const activeSlot = this.#slots.get(this.#activeSlotId);
          if (activeSlot && activeSlot.lastPresentedTexId === texId) {
            activeSlot.lastPresentedTexId = 0;
          }
        }
        return;
      }

      case GpuCmdOp.UploadTexture: {
        this.#flushEncoderBeforeQueueWrite(device);
        const o = GPU_CMD_OFFSETS.UploadTexture;
        const texId = view.getUint32(base + o.texId, true);
        const guestMip = view.getUint32(base + o.mipLevel, true);
        const arrayLayer = view.getUint32(base + o.arrayLayer, true);
        const isBlockLinear = view.getUint32(base + o.isBlockLinear, true) !== 0;
        const gobHeightLog2 = view.getUint32(base + o.gobHeightLog2, true);
        const rowStride = view.getUint32(base + o.rowStride, true);
        const ramOffset = readU64(view, base + o.guestRamOffset);
        const byteSize = readU64(view, base + o.byteSize);

        const tex = this.#textures.get(texId);
        const mipLevel = guestMip - (tex?.skippedLevels ?? 0);
        if (
          !tex ||
          tex.isDepth ||
          tex.isStencil ||
          tex.isFallbackCompressed ||
          mipLevel < 0 ||
          mipLevel >= tex.levels ||
          arrayLayer >= tex.layers ||
          byteSize <= 0 ||
          ramOffset + byteSize > guestRam.byteLength
        ) {
          return;
        }

        const mipW = Math.max(1, tex.width >> mipLevel);
        const mipH = tex.target === GpuTextureTarget.Tex1D ? 1 : Math.max(1, tex.height >> mipLevel);
        const fmtInfo = getGpuFormatInfo(tex.guestFormat);
        const isCompressed =
          !tex.bcStorage &&
          !tex.swizzleToRgba8 &&
          !tex.decodeAstcToRgba8 &&
          !tex.isFallbackCompressed &&
          fmtInfo.requiresFeature !== undefined;
        const blocksX = Math.ceil(mipW / fmtInfo.blockWidth);
        const blocksY = Math.ceil(mipH / fmtInfo.blockHeight);

        let data: Uint8Array = guestRam.subarray(ramOffset, ramOffset + byteSize);
        let bytesPerRow = rowStride > 0 ? rowStride : blocksX * fmtInfo.bytesPerBlock;

        if (isBlockLinear) {
          const linearBytes = blocksX * blocksY * fmtInfo.bytesPerBlock;
          if (this.#deswizzleScratch.byteLength < linearBytes) {
            this.#deswizzleScratch = new Uint8Array(linearBytes);
          }
          data = deswizzleTegraBlockLinear(
            data,
            blocksX,
            blocksY,
            fmtInfo.bytesPerBlock,
            gobHeightLog2,
            this.#deswizzleScratch,
          );
          bytesPerRow = blocksX * fmtInfo.bytesPerBlock;
        }

        let outBlockW = isCompressed ? fmtInfo.blockWidth : 1;
        let outBlockH = isCompressed ? fmtInfo.blockHeight : 1;
        let outBpb = fmtInfo.bytesPerBlock;
        let outBlocksX = blocksX;
        let outBlocksY = blocksY;
        if (tex.bcStorage) {
          const converted = this.#convertBc(tex, data, bytesPerRow, blocksX, blocksY);
          if (!converted) return;
          data = converted.data;
          bytesPerRow = converted.bytesPerRow;
          outBpb = converted.bytesPerUnit;
          if (tex.bcStorage.kind === 'astc') {
            outBlockW = 4;
            outBlockH = 4;
          } else {
            outBlocksX = mipW;
            outBlocksY = mipH;
          }
        } else if (tex.swizzleToRgba8) {
          if (tex.guestFormat === GpuFormat.BC4RUnorm) {
            data = decodeBc4ToRgba8(data, mipW, mipH, tex.swizzle);
          } else if (tex.guestFormat === GpuFormat.BC5RGUnorm) {
            data = decodeBc5ToRgba8(data, mipW, mipH, tex.swizzle);
          } else if (tex.swizzle) {
            const ch: 1 | 2 | 4 =
              tex.guestFormat === GpuFormat.R8Unorm
                ? 1
                : tex.guestFormat === GpuFormat.RG8Unorm
                  ? 2
                  : 4;
            const isBgra =
              tex.guestFormat === GpuFormat.BGRA8Unorm ||
              tex.guestFormat === GpuFormat.BGRA8UnormSrgb;
            data = expandUnormToSwizzledRgba8(data, mipW, mipH, bytesPerRow, ch, isBgra, tex.swizzle);
          }
          bytesPerRow = mipW * 4;
          outBpb = 4;
          outBlocksX = mipW;
          outBlocksY = mipH;
          outBlockW = 1;
          outBlockH = 1;
        } else if (tex.decodeAstcToRgba8 && fmtInfo.astc) {
          data = decodeAstcToRgba8(
            data,
            mipW,
            mipH,
            fmtInfo.astc.blockWidth,
            fmtInfo.astc.blockHeight,
            fmtInfo.astc.srgb,
            tex.swizzle,
            bytesPerRow,
          );
          if (tex.recompressAstcToBcn && this.#bcnEncoder) {
            const encoded = this.#bcnEncoder(tex.recompressAstcToBcn, data, mipW, mipH);
            if (!encoded) {
              return;
            }
            data = encoded;
            outBlocksX = Math.ceil(mipW / 4);
            outBlocksY = Math.ceil(mipH / 4);
            outBpb = 16;
            bytesPerRow = outBlocksX * 16;
            outBlockW = 4;
            outBlockH = 4;
          } else {
            bytesPerRow = mipW * 4;
            outBpb = 4;
            outBlocksX = mipW;
            outBlocksY = mipH;
            outBlockW = 1;
            outBlockH = 1;
          }
        } else if (tex.swizzleToRgba16f && tex.swizzle) {
          data = expandFloatToSwizzledRgba16f(
            data,
            mipW,
            mipH,
            bytesPerRow,
            tex.swizzleToRgba16f,
            tex.swizzle,
          );
          bytesPerRow = mipW * 8;
          outBpb = 8;
          outBlocksX = mipW;
          outBlocksY = mipH;
        } else if (tex.promoteRg11b10ToRgba16f) {
          const tightRow = mipW * 4;
          if (!isBlockLinear && bytesPerRow > tightRow) {
            const repacked = new Uint8Array(tightRow * mipH);
            for (let row = 0; row < mipH; row += 1) {
              const srcOff = row * bytesPerRow;
              if (srcOff + tightRow <= data.byteLength) {
                repacked.set(data.subarray(srcOff, srcOff + tightRow), row * tightRow);
              }
            }
            data = repacked;
          }
          data = convertRg11b10FloatToRgba16Float(data, mipW * mipH);
          bytesPerRow = mipW * 8;
          outBpb = 8;
          outBlocksX = mipW;
          outBlocksY = mipH;
        } else if (tex.halfFloatChannels !== 0) {
          data = convertFloat32ToFloat16(data, mipW, mipH, bytesPerRow, tex.halfFloatChannels);
          outBpb = tex.halfFloatChannels * 2;
          bytesPerRow = mipW * outBpb;
          outBlocksX = mipW;
          outBlocksY = mipH;
        } else if (tex.promoteSnormToFloat16 !== 0) {
          data = convertSnorm8ToFloat16(
            data,
            mipW,
            mipH,
            bytesPerRow,
            tex.promoteSnormToFloat16,
            tex.swizzle,
          );
          outBpb = (tex.swizzle ? 4 : tex.promoteSnormToFloat16) * 2;
          bytesPerRow = mipW * outBpb;
          outBlocksX = mipW;
          outBlocksY = mipH;
        } else if (fmtInfo.softwareConvert) {
          const tightRow = mipW * fmtInfo.bytesPerBlock;
          if (!isBlockLinear && bytesPerRow > tightRow) {
            const repacked = new Uint8Array(tightRow * mipH);
            for (let row = 0; row < mipH; row += 1) {
              const srcOff = row * bytesPerRow;
              if (srcOff + tightRow <= data.byteLength) {
                repacked.set(data.subarray(srcOff, srcOff + tightRow), row * tightRow);
              }
            }
            data = repacked;
          }
          data = convert16BitToRgba8(data, mipW * mipH, fmtInfo.softwareConvert);
          if (tex.swizzle) {
            data = expandUnormToSwizzledRgba8(data, mipW, mipH, mipW * 4, 4, false, tex.swizzle);
          }
          bytesPerRow = mipW * 4;
          outBpb = 4;
          outBlocksX = mipW;
          outBlocksY = mipH;
        }

        const minRowBytes = outBlocksX * outBpb;
        if (bytesPerRow < minRowBytes) {
          bytesPerRow = minRowBytes;
        }
        const minUploadBytes = outBlocksY > 1 ? bytesPerRow * (outBlocksY - 1) + minRowBytes : minRowBytes;
        const needBytes = Math.max(data.byteLength, minUploadBytes);
        if (this.#texUploadScratch.byteLength < needBytes) {
          this.#texUploadScratch = new Uint8Array(needBytes);
        }
        const uploadView = this.#texUploadScratch.subarray(0, needBytes);
        uploadView.set(data);
        if (needBytes > data.byteLength) {
          uploadView.fill(0, data.byteLength, needBytes);
        }
        const copyW = outBlockW > 1 ? outBlocksX * outBlockW : mipW;
        const copyH =
          tex.target === GpuTextureTarget.Tex1D
            ? 1
            : outBlockH > 1
              ? outBlocksY * outBlockH
              : mipH;
        this.#markAstcWrite(device, tex, mipLevel, arrayLayer, true);
        device.queue.writeTexture(
          { texture: tex.texture, mipLevel, origin: { x: 0, y: 0, z: arrayLayer } },
          uploadView,
          { bytesPerRow, rowsPerImage: outBlocksY },
          { width: copyW, height: copyH, depthOrArrayLayers: 1 },
        );
        this.#recordMipPopulated(tex, mipLevel);
        // Browsers keep a copy of every upload until the next submit, and a level loads hundreds.
        this.#unsubmittedUploadBytes += needBytes;
        if (this.#unsubmittedUploadBytes >= MAX_UNSUBMITTED_UPLOAD_BYTES) {
          this.#unsubmittedUploadBytes = 0;
          device.queue.submit([]);
        }
        return;
      }

      case GpuCmdOp.CreateSampler: {
        const o = GPU_CMD_OFFSETS.CreateSampler;
        const samplerId = view.getUint32(base + o.samplerId, true);
        const minFilter = view.getUint32(base + o.minFilter, true) === 0 ? 'nearest' : 'linear';
        const magFilter = view.getUint32(base + o.magFilter, true) === 0 ? 'nearest' : 'linear';
        const wrapS = mapAddressMode(view.getUint32(base + o.wrapS, true));
        const wrapT = mapAddressMode(view.getUint32(base + o.wrapT, true));
        const wrapR = mapAddressMode(view.getUint32(base + o.wrapR, true));
        const rawLodMin = view.getFloat32(base + o.lodMin, true);
        const lodMin = Number.isFinite(rawLodMin) ? Math.max(0, rawLodMin) : 0;
        const rawLodMax = view.getFloat32(base + o.lodMax, true);
        const lodMax = Number.isFinite(rawLodMax) ? Math.max(lodMin, rawLodMax) : Math.max(lodMin, 32);
        const rawAniso = view.getFloat32(base + o.maxAniso, true);
        const maxAniso = Number.isFinite(rawAniso)
          ? Math.min(16, Math.max(1, Math.round(rawAniso)))
          : 1;
        const compareMode = view.getUint32(base + o.compareMode, true);
        const compareFunc = view.getUint32(base + o.compareFunc, true);
        const mipFilter =
          pkt.byteSize >= GPU_CMD_SIZES.CreateSampler && view.getUint32(base + o.mipFilter, true) === 0
            ? 'nearest'
            : 'linear';

        const desc: GPUSamplerDescriptor = {
          minFilter,
          magFilter,
          mipmapFilter: mipFilter,
          addressModeU: wrapS,
          addressModeV: wrapT,
          addressModeW: wrapR,
          lodMinClamp: lodMin,
          lodMaxClamp: lodMax,
          maxAnisotropy:
            minFilter === 'linear' && magFilter === 'linear' && mipFilter === 'linear'
              ? maxAniso
              : 1,
        };
        if (compareMode !== 0) {
          desc.compare = mapCompareFunc(compareFunc);
        }

        // Titles rebuild their samplers every frame. Sharing by state keeps bind groups that
        // reference them valid.
        const key = `${minFilter}|${magFilter}|${mipFilter}|${wrapS}|${wrapT}|${wrapR}|${lodMin}|${lodMax}|${desc.maxAnisotropy}|${desc.compare ?? ''}`;
        let entry = this.#samplerCache.get(key);
        if (!entry) {
          if (this.#samplerCache.size >= 1024) this.#samplerCache.clear();
          entry = {
            uid: this.#nextSamplerUid++,
            sampler: device.createSampler(desc),
            isComparison: compareMode !== 0,
            filter: { linear: minFilter === 'linear' || magFilter === 'linear', wrapU: wrapS, wrapV: wrapT },
          };
          this.#samplerCache.set(key, entry);
        }
        this.#samplers.set(samplerId, entry);
        return;
      }

      case GpuCmdOp.DestroySampler: {
        const samplerId = view.getUint32(base + GPU_CMD_OFFSETS.DestroySampler.samplerId, true);
        this.#samplers.delete(samplerId);
        return;
      }

      case GpuCmdOp.CreateShaderModule: {
        const o = GPU_CMD_OFFSETS.CreateShaderModule;
        const shaderId = view.getUint32(base + o.shaderId, true);
        const stage = view.getUint32(base + o.stage, true) as GpuShaderStage;
        if (
          stage !== GpuShaderStage.Vertex &&
          stage !== GpuShaderStage.Fragment &&
          stage !== GpuShaderStage.Compute
        ) {
          return;
        }
        const wgslByteLen = view.getUint32(base + o.wgslByteLen, true);
        const maybeReserved = view.getUint32(base + o.reserved, true);
        const wgslStart =
          base +
          (o.wgslData + wgslByteLen <= pkt.byteSize && maybeReserved === 0
            ? o.wgslData
            : o.reserved);

        const rawSlice = new Uint8Array(view.buffer, wgslStart, wgslByteLen);
        const wgslCopy = new Uint8Array(wgslByteLen);
        wgslCopy.set(rawSlice);
        const source = this.#textDecoder.decode(wgslCopy);
        const maxwell = /^\/\/ maxwell: (\w*) (\w*)$/m.exec(source);
        const rawWgsl = maxwell ? source.slice(0, maxwell.index) : source;
        const wgsl =
          stage === GpuShaderStage.Fragment &&
          !/\bderivative_uniformity\b/.test(rawWgsl) &&
          /\b(?:textureSample|textureSampleBias|textureSampleCompare|dpdx|dpdy|fwidth)\b/.test(
            rawWgsl,
          )
            ? `diagnostic(off, derivative_uniformity);\n${rawWgsl}`
            : rawWgsl;

        const fallback = /\/\/ yuzu_fallback: (.*)/.exec(rawWgsl)?.[1];
        const oversized = fallback !== undefined && rawWgsl.length > MAX_FALLBACK_WGSL_LENGTH;
        if (fallback && !this.#reportedFallbacks.has(fallback)) {
          this.#reportedFallbacks.add(fallback);
          const outcome = oversized ? 'is left out' : 'uses the basic translator';
          this.#reportError(`Shader #${shaderId} (stage ${stage}) ${outcome}: ${fallback}`);
        }
        if (fallback && maxwell && this.#fallbackShaders.length < MAX_FALLBACK_SHADERS) {
          this.#fallbackShaders.push({ id: shaderId, stage, reason: fallback, code: maxwell[1]!, constants: maxwell[2]! });
        }

        const label = this.#slotLabel(`shader-${shaderId}-s${stage}`);
        const bindings = parseWgslBindings(wgsl);
        const vertexInputs =
          stage === GpuShaderStage.Vertex ? parseWgslVertexInputs(wgsl) : [];
        const stageOut =
          stage === GpuShaderStage.Vertex
            ? parseWgslStageOutputs(wgsl, '@vertex')
            : stage === GpuShaderStage.Fragment
              ? parseWgslStageOutputs(wgsl, '@fragment')
              : { returnStructName: null, outputs: [], authoritative: false };
        const stageInputs =
          stage === GpuShaderStage.Fragment ? parseWgslEntryInputs(wgsl, '@fragment') : [];

        let module: GPUShaderModule | null = null;
        const watchCompile = (mod: GPUShaderModule): void => {
          if (typeof mod.getCompilationInfo !== 'function') return;
          void mod
            .getCompilationInfo()
            .then((info) => {
              for (const msg of info.messages) {
                if (msg.type === 'error') {
                  entry.failed = true;
                  if (!entry.reportedCompileError) {
                    entry.reportedCompileError = true;
                    this.#reportError(
                      `WGSL compile error in shader #${shaderId} (stage ${stage}, line ${msg.lineNum}:${msg.linePos}): ${msg.message}`,
                    );
                  }
                }
              }
            })
            .catch(() => {
              // Ignore compilation info errors on teardown.
            });
        };
        const entry: ShaderEntry = {
          id: shaderId,
          stage,
          // Compiled on first use: titles upload far more shaders than they draw with, and each
          // createShaderModule costs milliseconds on this thread.
          get module(): GPUShaderModule {
            if (!module) {
              module = device.createShaderModule({ label, code: wgsl });
              watchCompile(module);
            }
            return module;
          },
          wgsl,
          unfilteredWgsl: wgsl,
          bindings,
          vertexInputs,
          stageOutputs: stageOut.outputs,
          stageOutputsAuthoritative: stageOut.authoritative,
          returnStructName: stageOut.returnStructName,
          stageInputs,
          failed: oversized,
          reportedCompileError: false,
          patchedVariants: new Map(),
          shaderFilters: new Map(),
        };

        // Only a redefined shader id can invalidate cached pipelines; evicting everything on each
        // new shader forced every live pipeline to recompile while a level streams in shaders.
        const replaced = this.#shaders.has(shaderId);
        this.#shaders.set(shaderId, entry);
        if (replaced) this.#dropPipelinesOf(shaderId);
        return;
      }

      case GpuCmdOp.ClearColor: {
        const o = GPU_CMD_OFFSETS.ClearColor;
        const rtIndex = view.getUint32(base + o.rtIndex, true);
        const rawMask = view.getUint32(base + o.mask, true);
        const mask = rawMask === 0 ? 0xf : rawMask & 0xf;
        const r = view.getFloat32(base + o.r, true);
        const g = view.getFloat32(base + o.g, true);
        const b = view.getFloat32(base + o.b, true);
        const a = view.getFloat32(base + o.a, true);
        const resolved = this.#resolveActiveAttachments();
        if (mask === 0xf && this.#scissorCovers(resolved.width, resolved.height)) {
          this.#endActiveRenderPass();
          this.#pendingColorClears.set(rtIndex, { r, g, b, a });
        } else {
          this.#executePartialColorClear(device, rtIndex, mask, r, g, b, a);
        }
        return;
      }

      case GpuCmdOp.ClearDepthStencil: {
        const o = GPU_CMD_OFFSETS.ClearDepthStencil;
        const clear: PendingClearDepth = {
          depth: view.getFloat32(base + o.depth, true),
          stencil: view.getUint32(base + o.stencil, true),
          mask: view.getUint32(base + o.mask, true),
        };
        const resolved = this.#resolveActiveAttachments();
        if (this.#scissorCovers(resolved.width, resolved.height)) {
          this.#endActiveRenderPass();
          this.#pendingDepthClear = clear;
        } else {
          this.#executePartialDepthClear(device, clear);
        }
        return;
      }

      case GpuCmdOp.DispatchCompute: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.DispatchCompute;
        const csId = view.getUint32(base + o.csId, true);
        const groupsX = view.getUint32(base + o.groupsX, true);
        const groupsY = view.getUint32(base + o.groupsY, true);
        const groupsZ = view.getUint32(base + o.groupsZ, true);
        this.#executeDispatchCompute(device, csId, groupsX, groupsY, groupsZ);
        return;
      }

      case GpuCmdOp.CopyBufferToBuffer: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.CopyBufferToBuffer;
        const srcPool = this.#pools.get(view.getUint32(base + o.srcPool, true));
        const dstPool = this.#pools.get(view.getUint32(base + o.dstPool, true));
        const srcOff = readU64(view, base + o.srcOff);
        const dstOff = readU64(view, base + o.dstOff);
        const size = readU64(view, base + o.size) & ~3;
        if (srcPool && dstPool && size > 0 && this.#activeEncoder) {
          const srcBuf = this.#ensurePoolBuffer(device, srcPool, guestRam);
          const dstBuf = this.#ensurePoolBuffer(device, dstPool, guestRam);
          if (
            srcBuf &&
            dstBuf &&
            (srcOff & 3) === 0 &&
            (dstOff & 3) === 0 &&
            srcOff + size <= srcPool.allocatedSize &&
            dstOff + size <= dstPool.allocatedSize
          ) {
            this.#repackCache.invalidateRange(dstPool.uid, dstOff, dstOff + size);
            if (srcBuf === dstBuf) {
              if (srcOff !== dstOff) {
                const scratch = this.#ensureCopyBufferScratch(device, size);
                if (scratch) {
                  this.#activeEncoder.copyBufferToBuffer(srcBuf, srcOff, scratch, 0, size);
                  this.#activeEncoder.copyBufferToBuffer(scratch, 0, dstBuf, dstOff, size);
                  this.#encoderHasCommands = true;
                  this.#markPoolRangeTouched(srcPool.id, srcOff, srcOff + size);
                  this.#markPoolRangeTouched(dstPool.id, dstOff, dstOff + size);
                }
              }
            } else {
              this.#activeEncoder.copyBufferToBuffer(srcBuf, srcOff, dstBuf, dstOff, size);
              this.#encoderHasCommands = true;
              this.#markPoolRangeTouched(srcPool.id, srcOff, srcOff + size);
              this.#markPoolRangeTouched(dstPool.id, dstOff, dstOff + size);
            }
          }
        }
        return;
      }

      case GpuCmdOp.CopyBufferToTexture: {
        this.#flushPendingClears(device);
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.CopyBufferToTexture;
        const srcPool = this.#pools.get(view.getUint32(base + o.srcPool, true));
        const dstTex = this.#textures.get(view.getUint32(base + o.dstTex, true));
        if (!srcPool || !dstTex || !this.#activeEncoder || dstTex.isFallbackCompressed) {
          return;
        }
        const srcOff = readU64(view, base + o.srcOff);
        const x = view.getUint32(base + o.x, true);
        const y = view.getUint32(base + o.y, true);
        const z = view.getUint32(base + o.z, true);
        const w = view.getUint32(base + o.w, true);
        const h = view.getUint32(base + o.h, true);
        const d = Math.max(1, view.getUint32(base + o.d, true));
        const mip = view.getUint32(base + o.mip, true) - dstTex.skippedLevels;
        const layer = view.getUint32(base + o.layer, true);
        if (w === 0 || h === 0 || mip < 0 || mip >= dstTex.levels || z + layer >= dstTex.layers) {
          return;
        }

        const fmtInfo = getGpuFormatInfo(dstTex.guestFormat);
        const blocksX = Math.ceil(w / fmtInfo.blockWidth);
        const blocksY = Math.ceil(h / fmtInfo.blockHeight);
        const minBytesPerRow = blocksX * fmtInfo.bytesPerBlock;
        const rawBpr = pkt.byteSize >= 64 ? view.getUint32(base + o.bytesPerRow, true) : 0;
        const rowsPerImage =
          pkt.byteSize >= 64 && view.getUint32(base + o.rowsPerImage, true) > 0
            ? view.getUint32(base + o.rowsPerImage, true)
            : blocksY;
        const srcRowBytes = rawBpr > 0 ? Math.max(minBytesPerRow, rawBpr) : minBytesPerRow;
        const tightSliceBytes = srcRowBytes * rowsPerImage;
        const tightTotalBytes = tightSliceBytes * d;

        const isTightlyPackedNvnUpload =
          srcPool.lastUploadStreamId === this.#streamSeq &&
          srcPool.lastUploadOffset === srcOff &&
          srcPool.lastUploadSize === tightTotalBytes &&
          srcRowBytes !== alignUp256(srcRowBytes);

        if (
          dstTex.bcStorage ||
          dstTex.swizzleToRgba8 ||
          dstTex.decodeAstcToRgba8 ||
          dstTex.swizzleToRgba16f !== null ||
          fmtInfo.softwareConvert ||
          dstTex.promoteRg11b10ToRgba16f ||
          dstTex.promoteSnormToFloat16 > 0 ||
          dstTex.halfFloatChannels > 0 ||
          isTightlyPackedNvnUpload
        ) {
          let srcRamOff = -1;
          if (
            srcPool.lastUploadStreamId === this.#streamSeq &&
            srcOff >= srcPool.lastUploadOffset &&
            srcOff + tightTotalBytes <= srcPool.lastUploadOffset + srcPool.lastUploadSize
          ) {
            srcRamOff = srcPool.lastUploadRamOffset + (srcOff - srcPool.lastUploadOffset);
          } else if (srcPool.guestRamOffset + srcOff + tightTotalBytes <= guestRam.byteLength) {
            srcRamOff = srcPool.guestRamOffset + srcOff;
          }

          if (srcRamOff >= 0 && srcRamOff + tightTotalBytes <= guestRam.byteLength) {
            this.#flushEncoderBeforeQueueWrite(device);
            const isCompressed =
              dstTex.recompressAstcToBcn !== null ||
              dstTex.bcStorage?.kind === 'astc' ||
              (!dstTex.bcStorage &&
                !dstTex.swizzleToRgba8 &&
                !dstTex.decodeAstcToRgba8 &&
                !dstTex.isFallbackCompressed &&
                fmtInfo.requiresFeature !== undefined);
            const copyW =
              dstTex.recompressAstcToBcn !== null
                ? Math.ceil(w / 4) * 4
                : isCompressed
                  ? blocksX * fmtInfo.blockWidth
                  : w;
            const copyH =
              dstTex.target === GpuTextureTarget.Tex1D
                ? 1
                : dstTex.recompressAstcToBcn !== null
                  ? Math.ceil(h / 4) * 4
                  : isCompressed
                    ? blocksY * fmtInfo.blockHeight
                    : h;

            for (let slice = 0; slice < d; slice += 1) {
              const sliceStart = srcRamOff + slice * tightSliceBytes;
              let data: Uint8Array = guestRam.subarray(sliceStart, sliceStart + tightSliceBytes);
              let outBpr = srcRowBytes;
              let outRows = rowsPerImage;

              if (dstTex.bcStorage) {
                const converted = this.#convertBc(dstTex, data, srcRowBytes, blocksX, blocksY);
                if (!converted) continue;
                data = converted.data;
                outBpr = converted.bytesPerRow;
                outRows = dstTex.bcStorage.kind === 'astc' ? blocksY : blocksY * 4;
              } else if (dstTex.swizzleToRgba8) {
                if (dstTex.guestFormat === GpuFormat.BC4RUnorm) {
                  data = decodeBc4ToRgba8(data, w, h, dstTex.swizzle);
                } else if (dstTex.guestFormat === GpuFormat.BC5RGUnorm) {
                  data = decodeBc5ToRgba8(data, w, h, dstTex.swizzle);
                } else if (dstTex.swizzle) {
                  const ch: 1 | 2 | 4 =
                    dstTex.guestFormat === GpuFormat.R8Unorm
                      ? 1
                      : dstTex.guestFormat === GpuFormat.RG8Unorm
                        ? 2
                        : 4;
                  const isBgra =
                    dstTex.guestFormat === GpuFormat.BGRA8Unorm ||
                    dstTex.guestFormat === GpuFormat.BGRA8UnormSrgb;
                  data = expandUnormToSwizzledRgba8(data, w, h, srcRowBytes, ch, isBgra, dstTex.swizzle);
                }
                outBpr = w * 4;
                outRows = h;
              } else if (dstTex.promoteRg11b10ToRgba16f) {
                const tightRow = w * 4;
                if (srcRowBytes > tightRow) {
                  const repacked = new Uint8Array(tightRow * h);
                  for (let row = 0; row < h; row += 1) {
                    const rowOff = row * srcRowBytes;
                    if (rowOff + tightRow <= data.byteLength) {
                      repacked.set(data.subarray(rowOff, rowOff + tightRow), row * tightRow);
                    }
                  }
                  data = repacked;
                }
                data = convertRg11b10FloatToRgba16Float(data, w * h);
                outBpr = w * 8;
                outRows = h;
              } else if (dstTex.decodeAstcToRgba8 && fmtInfo.astc) {
                data = decodeAstcToRgba8(
                  data,
                  w,
                  h,
                  fmtInfo.astc.blockWidth,
                  fmtInfo.astc.blockHeight,
                  fmtInfo.astc.srgb,
                  dstTex.swizzle,
                  srcRowBytes,
                );
                if (dstTex.recompressAstcToBcn && this.#bcnEncoder) {
                  const encoded = this.#bcnEncoder(dstTex.recompressAstcToBcn, data, w, h);
                  if (!encoded) {
                    continue;
                  }
                  data = encoded;
                  outBpr = Math.ceil(w / 4) * 16;
                  outRows = Math.ceil(h / 4);
                } else {
                  outBpr = w * 4;
                  outRows = h;
                }
              } else if (dstTex.swizzleToRgba16f && dstTex.swizzle) {
                data = expandFloatToSwizzledRgba16f(
                  data,
                  w,
                  h,
                  srcRowBytes,
                  dstTex.swizzleToRgba16f,
                  dstTex.swizzle,
                );
                outBpr = w * 8;
                outRows = h;
              } else if (fmtInfo.softwareConvert) {
                const tightRow = w * fmtInfo.bytesPerBlock;
                if (srcRowBytes > tightRow) {
                  const repacked = new Uint8Array(tightRow * h);
                  for (let row = 0; row < h; row += 1) {
                    const rowOff = row * srcRowBytes;
                    if (rowOff + tightRow <= data.byteLength) {
                      repacked.set(data.subarray(rowOff, rowOff + tightRow), row * tightRow);
                    }
                  }
                  data = repacked;
                }
                data = convert16BitToRgba8(data, w * h, fmtInfo.softwareConvert);
                if (dstTex.swizzle) {
                  data = expandUnormToSwizzledRgba8(data, w, h, w * 4, 4, false, dstTex.swizzle);
                }
                outBpr = w * 4;
                outRows = h;
              } else if (dstTex.halfFloatChannels !== 0) {
                data = convertFloat32ToFloat16(data, w, h, srcRowBytes, dstTex.halfFloatChannels);
                outBpr = w * dstTex.halfFloatChannels * 2;
                outRows = h;
              } else if (dstTex.promoteSnormToFloat16 !== 0) {
                data = convertSnorm8ToFloat16(
                  data,
                  w,
                  h,
                  srcRowBytes,
                  dstTex.promoteSnormToFloat16,
                  dstTex.swizzle,
                );
                outBpr = w * (dstTex.swizzle ? 4 : dstTex.promoteSnormToFloat16) * 2;
                outRows = h;
              }

              const needBytes = Math.max(data.byteLength, outBpr * outRows);
              if (this.#texUploadScratch.byteLength < needBytes) {
                this.#texUploadScratch = new Uint8Array(needBytes);
              }
              const uploadView = this.#texUploadScratch.subarray(0, needBytes);
              uploadView.set(data);
              if (needBytes > data.byteLength) {
                uploadView.fill(0, data.byteLength, needBytes);
              }
              const coversMip = w >= dstTex.width >> mip && h >= dstTex.height >> mip;
              this.#markAstcWrite(device, dstTex, mip, z + layer + slice, coversMip);
              device.queue.writeTexture(
                { texture: dstTex.texture, mipLevel: mip, origin: { x, y, z: z + layer + slice } },
                uploadView,
                { bytesPerRow: outBpr, rowsPerImage: outRows },
                { width: copyW, height: copyH, depthOrArrayLayers: 1 },
              );
            }
            this.#recordMipPopulated(dstTex, mip);
            return;
          }
          if (
            dstTex.bcStorage ||
            dstTex.swizzleToRgba8 ||
            dstTex.decodeAstcToRgba8 ||
            dstTex.swizzleToRgba16f !== null ||
            fmtInfo.softwareConvert ||
            dstTex.promoteRg11b10ToRgba16f ||
            dstTex.promoteSnormToFloat16 > 0 ||
            dstTex.halfFloatChannels > 0
          ) {
            return;
          }
        }

        const srcBuf = this.#ensurePoolBuffer(device, srcPool, guestRam);
        if (!srcBuf || srcOff >= srcPool.allocatedSize) {
          return;
        }
        const bytesPerRow = alignUp256(Math.max(minBytesPerRow, rawBpr));
        this.#activeEncoder.copyBufferToTexture(
          { buffer: srcBuf, offset: srcOff, bytesPerRow, rowsPerImage },
          { texture: dstTex.texture, mipLevel: mip, origin: { x, y, z: z + layer } },
          { width: w, height: h, depthOrArrayLayers: d },
        );
        this.#encoderHasCommands = true;
        this.#markPoolRangeTouched(srcPool.id, srcOff, srcPool.allocatedSize);
        this.#recordMipPopulated(dstTex, mip);
        return;
      }

      case GpuCmdOp.CopyTextureToTexture: {
        this.#flushPendingClears(device);
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.CopyTextureToTexture;
        const srcTex = this.#textures.get(view.getUint32(base + o.srcTex, true));
        const dstTex = this.#textures.get(view.getUint32(base + o.dstTex, true));
        if (!srcTex || !dstTex || !this.#activeEncoder) {
          return;
        }
        const srcMip = view.getUint32(base + o.srcMip, true) - srcTex.skippedLevels;
        const dstMip = view.getUint32(base + o.dstMip, true) - dstTex.skippedLevels;
        if (srcMip < 0 || dstMip < 0) return;
        if (
          (pkt.flags & GPU_COPY_FLAG_APPLY_DST_SWIZZLE) !== 0 &&
          dstTex.swizzle !== null &&
          this.#blitSwizzled(
            device,
            srcTex,
            dstTex,
            srcMip,
            view.getUint32(base + o.srcLayer, true),
            dstMip,
            view.getUint32(base + o.dstLayer, true),
          )
        ) {
          this.#recordMipPopulated(dstTex, dstMip);
          return;
        }
        const src = {
          texture: srcTex.texture,
          mip: srcMip,
          layer: view.getUint32(base + o.srcZ, true) + view.getUint32(base + o.srcLayer, true),
          x: view.getUint32(base + o.srcX, true),
          y: view.getUint32(base + o.srcY, true),
        };
        const dst = {
          texture: dstTex.texture,
          mip: dstMip,
          layer: view.getUint32(base + o.dstZ, true) + view.getUint32(base + o.dstLayer, true),
          x: view.getUint32(base + o.dstX, true),
          y: view.getUint32(base + o.dstY, true),
        };
        const width = view.getUint32(base + o.w, true);
        const height = view.getUint32(base + o.h, true);
        const layers = Math.max(1, view.getUint32(base + o.d, true));
        const dstWidth = view.getUint16(base + o.dstW, true);
        const dstHeight = view.getUint16(base + o.dstH, true);
        const scaled = dstWidth !== 0 && dstHeight !== 0;
        const sameFormat = sameTexelLayout(srcTex.texture.format, dstTex.texture.format);
        if ((scaled || !sameFormat) && ScaledBlitter.supports(srcTex.texture, dstTex.texture)) {
          this.#scaledBlitter ??= new ScaledBlitter(device);
          const linear = scaled && (pkt.flags & GPU_COPY_FLAG_LINEAR_FILTER) !== 0;
          const dstSize = scaled ? { width: dstWidth, height: dstHeight } : { width, height };
          // A converted copy still has to end up in the channel order its views expect
          const swizzle = sameFormat ? undefined : (dstTex.swizzle ?? undefined);
          for (let i = 0; i < layers; i += 1) {
            this.#scaledBlitter.blit(
              this.#activeEncoder,
              { ...src, layer: src.layer + i, width, height },
              { ...dst, layer: dst.layer + i, ...dstSize },
              linear,
              swizzle,
            );
          }
          this.#encoderHasCommands = true;
          this.#recordMipPopulated(dstTex, dstMip);
          return;
        }
        const wholeCopy =
          coversWholeSubresource(src, width, height) && coversWholeSubresource(dst, width, height);
        if (srcTex.isDepth && dstTex.isDepth && !(sameFormat && wholeCopy)) {
          if (!dstTex.attachmentView) {
            return;
          }
          this.#depthBlitter ??= new DepthBlitter(device);
          for (let i = 0; i < layers; i += 1) {
            this.#depthBlitter.copy(
              this.#activeEncoder,
              { ...src, layer: src.layer + i },
              { ...dst, layer: dst.layer + i },
              width,
              height,
            );
          }
        } else {
          if (!sameFormat) {
            return;
          }
          if (
            !copyFits(srcTex, src, width, height, layers) ||
            !copyFits(dstTex, dst, width, height, layers)
          ) {
            return;
          }
          for (let i = 0; i < layers; i += 1) {
            this.#markAstcWrite(device, dstTex, dst.mip, dst.layer + i, coversWholeSubresource(dst, width, height));
          }
          this.#activeEncoder.copyTextureToTexture(
            {
              texture: src.texture,
              mipLevel: src.mip,
              origin: { x: src.x, y: src.y, z: src.layer },
            },
            {
              texture: dst.texture,
              mipLevel: dst.mip,
              origin: { x: dst.x, y: dst.y, z: dst.layer },
            },
            { width, height, depthOrArrayLayers: layers },
          );
        }
        this.#encoderHasCommands = true;
        if (dstTex.isDepth) {
          dstTex.depthWriteGen += 1;
        }
        this.#recordMipPopulated(dstTex, dstMip);
        return;
      }

      case GpuCmdOp.Present: {
        this.#flushPendingClears(device);
        this.#endActiveRenderPass();
        this.#presentFrame++;
        const o = GPU_CMD_OFFSETS.Present;
        const texId = view.getUint32(base + o.texId, true);
        const cropX = view.getInt32(base + o.cropX, true);
        const cropY = view.getInt32(base + o.cropY, true);
        const cropW = view.getInt32(base + o.cropW, true);
        const cropH = view.getInt32(base + o.cropH, true);
        const flipY = (pkt.flags & GPU_PRESENT_FLAG_FLIP_Y) !== 0;
        this.#presentTexture(device, texId, cropX, cropY, cropW, cropH, flipY);
        return;
      }

      case GpuCmdOp.SignalSync: {
        const o = GPU_CMD_OFFSETS.SignalSync;
        const syncId = view.getUint32(base + o.syncId, true);
        const value = view.getBigUint64(base + o.value, true);
        if (this.#syncCallback) {
          this.#syncCallback(syncId, value);
        }
        return;
      }
    }
  }

  /** Copies one subresource while applying the destination view's NVN swizzle (baked into host data). */
  #blitSwizzled(
    device: GPUDevice,
    srcTex: TextureEntry,
    dstTex: TextureEntry,
    srcMip: number,
    srcLayer: number,
    dstMip: number,
    dstLayer: number,
  ): boolean {
    const encoder = this.#activeEncoder;
    const swizzle = dstTex.swizzle;
    if (!encoder || !swizzle || srcTex.isDepth || dstTex.isDepth) {
      return false;
    }
    const srcFmt = srcTex.texture.format;
    const dstFmt = dstTex.texture.format;
    if (
      srcTex.texture.sampleCount !== 1 ||
      dstTex.texture.sampleCount !== 1 ||
      /int$/.test(srcFmt) ||
      /int$/.test(dstFmt) ||
      srcFmt.startsWith('bc') ||
      srcFmt.startsWith('astc') ||
      srcFmt.startsWith('etc2')
    ) {
      return false;
    }
    const key = `${dstFmt}:${swizzle.join('')}`;
    let pipeline = this.#swizzleBlitPipelines.get(key);
    if (!pipeline) {
      this.#swizzleBlitModule ??= device.createShaderModule({
        label: 'swizzle-blit',
        code: SWIZZLE_BLIT_WGSL,
      });
      pipeline = device.createRenderPipeline({
        label: `swizzle-blit-${key}`,
        layout: 'auto',
        vertex: { module: this.#swizzleBlitModule, entryPoint: 'vs' },
        fragment: {
          module: this.#swizzleBlitModule,
          entryPoint: 'fs',
          targets: [{ format: dstFmt }],
          constants: { SR: swizzle[0], SG: swizzle[1], SB: swizzle[2], SA: swizzle[3] },
        },
        primitive: { topology: 'triangle-list' },
      });
      this.#swizzleBlitPipelines.set(key, pipeline);
    }
    const srcView = srcTex.texture.createView({
      dimension: '2d',
      baseMipLevel: srcMip,
      mipLevelCount: 1,
      baseArrayLayer: srcLayer,
      arrayLayerCount: 1,
    });
    const dstView = dstTex.texture.createView({
      dimension: '2d',
      baseMipLevel: dstMip,
      mipLevelCount: 1,
      baseArrayLayer: dstLayer,
      arrayLayerCount: 1,
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: srcView }],
    });
    const pass = encoder.beginRenderPass({
      label: 'swizzle-blit',
      colorAttachments: [{ view: dstView, loadOp: 'load', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3, 1, 0, 0);
    pass.end();
    this.#encoderHasCommands = true;
    return true;
  }

  #buildRenderTargetKey(
    colorCount: number,
    colorTexIds: readonly number[],
    colorViewFormats: readonly number[],
    colorViewMips: readonly number[],
    colorViewLayers: readonly number[],
    depthTexId: number,
    depthViewMip: number,
    depthViewLayer: number,
  ): string {
    const ids: string[] = [];
    for (let i = 0; i < colorCount; i += 1) {
      const tid = colorTexIds[i] ?? 0;
      const vfmt = colorViewFormats[i] ?? 0;
      const mip = colorViewMips[i] ?? 0;
      const layer = colorViewLayers[i] ?? 0;
      let part = String(tid);
      if (vfmt !== 0) part += `@${vfmt}`;
      if (mip !== 0 || layer !== 0) part += `:${mip}/${layer}`;
      ids.push(part);
    }
    const depthSuffix =
      depthViewMip !== 0 || depthViewLayer !== 0 ? `:${depthViewMip}/${depthViewLayer}` : '';
    return `${ids.join(',')}|d:${depthTexId}${depthSuffix}`;
  }

  #resolveColorAttachment(
    tex: TextureEntry,
    viewFormatOverride: number,
    mip = 0,
    layer = 0,
  ): { view: GPUTextureView; format: GPUTextureFormat; depthSlice?: number } | null {
    if (!tex.attachmentView || this.#blockViewInfo(tex, viewFormatOverride)) {
      return this.#resolveBlockShadowAttachment(tex, viewFormatOverride, mip, layer);
    }
    const clampedMip = Math.max(0, Math.min(mip, tex.levels - 1));
    const is3d = tex.target === GpuTextureTarget.Tex3D;
    const maxLayer = is3d
      ? Math.max(0, (tex.depth >> clampedMip) - 1)
      : Math.max(0, tex.layers - 1);
    const clampedLayer = Math.max(0, Math.min(layer, maxLayer));
    let format = tex.webgpuFormat;
    let useAltSrgb = false;
    if (viewFormatOverride !== 0 && tex.altSrgbFormat && tex.altSrgbAttachmentView) {
      const overrideWebGpu = getGpuFormatInfo(viewFormatOverride as GpuFormat).webgpuFormat;
      if (overrideWebGpu === tex.altSrgbFormat) {
        format = tex.altSrgbFormat;
        useAltSrgb = true;
      }
    }
    if (clampedMip === 0 && (is3d || clampedLayer === 0)) {
      const view = useAltSrgb ? tex.altSrgbAttachmentView! : tex.attachmentView;
      return is3d ? { view, format, depthSlice: clampedLayer } : { view, format };
    }
    if (!tex.subAttachmentViews) {
      tex.subAttachmentViews = new Map();
    }
    const viewKey = `${clampedMip}:${is3d ? 0 : clampedLayer}:${format}`;
    let view = tex.subAttachmentViews.get(viewKey);
    if (!view) {
      const desc: GPUTextureViewDescriptor = is3d
        ? {
            dimension: '3d',
            baseMipLevel: clampedMip,
            mipLevelCount: 1,
          }
        : {
            dimension: '2d',
            baseMipLevel: clampedMip,
            mipLevelCount: 1,
            baseArrayLayer: clampedLayer,
            arrayLayerCount: 1,
          };
      if (useAltSrgb) {
        desc.format = format;
      }
      view = tex.texture.createView(desc);
      tex.subAttachmentViews.set(viewKey, view);
    }
    return is3d ? { view, format, depthSlice: clampedLayer } : { view, format };
  }

  /**
   * A block-compressed texture viewed through an uncompressed format whose texel is one block
   * wide (BC1/BC4 as 8-byte, BC2/BC3/BC5/BC6H/BC7 as 16-byte texels) renders whole blocks.
   */
  #blockViewInfo(
    tex: TextureEntry,
    viewFormatOverride: number,
  ): { format: GPUTextureFormat; blockWidth: number; blockHeight: number; bytesPerBlock: number } | null {
    if (viewFormatOverride === 0 || tex.isFallbackCompressed || tex.decodeAstcToRgba8) {
      return null;
    }
    const storedDecoded = tex.swizzleToRgba8 || tex.bcStorage !== null;
    if (storedDecoded && !this.#supportsBc && !this.#canDecodeBlocksOnGpu(tex)) {
      return null;
    }
    // Everything else that can be a target isn't in blocks
    if (tex.attachmentView && !storedDecoded) {
      return null;
    }
    const texInfo = getGpuFormatInfo(tex.guestFormat);
    if (texInfo.blockWidth <= 1 || texInfo.requiresFeature !== 'texture-compression-bc') {
      return null;
    }
    const viewInfo = getGpuFormatInfo(viewFormatOverride as GpuFormat);
    if (viewInfo.blockWidth !== 1 || viewInfo.isDepth || viewInfo.bytesPerBlock !== texInfo.bytesPerBlock) {
      return null;
    }
    return {
      format: viewInfo.webgpuFormat,
      blockWidth: texInfo.blockWidth,
      blockHeight: texInfo.blockHeight,
      bytesPerBlock: texInfo.bytesPerBlock,
    };
  }

  #resolveBlockShadowAttachment(
    tex: TextureEntry,
    viewFormatOverride: number,
    mip: number,
    layer: number,
  ): { view: GPUTextureView; format: GPUTextureFormat } | null {
    const info = this.#blockViewInfo(tex, viewFormatOverride);
    const device = this.#device;
    if (!info || !device || tex.target === GpuTextureTarget.Tex3D) {
      return null;
    }
    const clampedMip = Math.max(0, Math.min(mip, tex.levels - 1));
    const clampedLayer = Math.max(0, Math.min(layer, Math.max(0, tex.layers - 1)));
    let perMip = this.#blockShadows.get(tex);
    if (!perMip) {
      perMip = new Map();
      this.#blockShadows.set(tex, perMip);
    }
    let shadow = perMip.get(clampedMip);
    if (shadow && shadow.format !== info.format) {
      shadow.destroy();
      shadow = undefined;
    }
    if (!shadow) {
      shadow = device.createTexture({
        label: this.#slotLabel(`tex-${tex.id}-blocks-m${clampedMip}`),
        size: {
          width: Math.ceil(Math.max(1, tex.width >> clampedMip) / info.blockWidth),
          height: Math.ceil(Math.max(1, tex.height >> clampedMip) / info.blockHeight),
          depthOrArrayLayers: Math.max(1, tex.layers),
        },
        format: info.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      perMip.set(clampedMip, shadow);
    }
    if (!tex.subAttachmentViews) {
      tex.subAttachmentViews = new Map();
    }
    const viewKey = `blocks:${clampedMip}:${clampedLayer}:${info.format}`;
    let view = tex.subAttachmentViews.get(viewKey);
    if (!view) {
      view = shadow.createView({
        dimension: '2d',
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: clampedLayer,
        arrayLayerCount: 1,
      });
      tex.subAttachmentViews.set(viewKey, view);
    }
    return { view, format: info.format };
  }

  #canDecodeBlocksOnGpu(tex: TextureEntry): boolean {
    return BcBlockDecoder.supports(tex.guestFormat) && (tex.attachmentView !== null || tex.bcStorage?.kind !== 'unpacked');
  }

  /** ASTC can't be rendered to, so a texture that turns out to be a target becomes uncompressed. */
  #makeBlockTarget(device: GPUDevice, encoder: GPUCommandEncoder, tex: TextureEntry): void {
    const storage = tex.bcStorage;
    if (storage?.kind !== 'astc') return;
    const hadData = tex.emptyAstcParts === null || tex.emptyAstcParts.includes(0);
    this.#fillEmptyAstcParts(device, tex);
    const old = tex.texture;
    const srgb = tex.webgpuFormat.endsWith('-srgb');
    tex.bcStorage = { kind: 'rgba8', format: storage.format };
    tex.webgpuFormat = bcStorageTextureFormat(tex.bcStorage, srgb);
    tex.texture = device.createTexture({
      label: old.label,
      size: { width: old.width, height: old.height, depthOrArrayLayers: old.depthOrArrayLayers },
      mipLevelCount: old.mipLevelCount,
      format: tex.webgpuFormat,
      usage: old.usage | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (hadData) {
      this.#scaledBlitter ??= new ScaledBlitter(device);
      for (let mip = 0; mip < tex.levels; mip += 1) {
        const size = { width: Math.max(1, tex.width >> mip), height: Math.max(1, tex.height >> mip) };
        for (let layer = 0; layer < tex.layers; layer += 1) {
          const rect = { mip, layer, x: 0, y: 0, ...size };
          this.#scaledBlitter.blit(encoder, { texture: old, ...rect }, { texture: tex.texture, ...rect }, false);
        }
      }
    }
    this.#deferredDestroyTextures.push(old);
    if (tex.feedbackCopy) this.#deferredDestroyTextures.push(tex.feedbackCopy);
    tex.feedbackCopy = null;
    tex.feedbackCopyView = null;
    tex.feedbackCopyView2dArray = null;
    tex.view = this.#createSamplingView(tex);
    tex.view2dArray = null;
    tex.viewCubeArray = null;
    this.#bindGroupCache.clear();
  }

  /** Holds rendered blocks while they are decoded. Released once the current commands have run. */
  #createBlockTexture(
    device: GPUDevice,
    format: GPUTextureFormat,
    size: GPUExtent3DDict,
  ): GPUTexture {
    const texture = device.createTexture({
      label: this.#slotLabel('blocks-decode'),
      size,
      format,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.#deferredDestroyTextures.push(texture);
    return texture;
  }

  /** Copies blocks rendered in the pass that just ended into their compressed textures. */
  #flushBlockShadowWrites(): void {
    const writes = this.#activePassBlockWrites;
    const encoder = this.#activeEncoder;
    const device = this.#device;
    if (writes.length === 0) return;
    this.#activePassBlockWrites = [];
    if (!encoder || !device) return;
    for (const { tex, mip, layer } of writes) {
      const shadow = this.#blockShadows.get(tex)?.get(mip);
      if (!shadow) continue;
      const info = getGpuFormatInfo(tex.guestFormat);
      const blocksX = shadow.width;
      const blocksY = shadow.height;
      const bytesPerRow = alignUp256(blocksX * info.bytesPerBlock);
      const size = bytesPerRow * blocksY;
      if (!this.#blockCopyBuffer || this.#blockCopyBuffer.size < size) {
        if (this.#blockCopyBuffer) this.#deferredDestroyBuffers.push(this.#blockCopyBuffer);
        this.#blockCopyBuffer = device.createBuffer({
          label: 'wasmnx-block-copy',
          size: Math.max(size, 64 * 1024),
          usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
        });
      }
      const buffer = this.#blockCopyBuffer;
      encoder.copyTextureToBuffer(
        { texture: shadow, mipLevel: 0, origin: { x: 0, y: 0, z: layer } },
        { buffer, offset: 0, bytesPerRow, rowsPerImage: blocksY },
        { width: blocksX, height: blocksY, depthOrArrayLayers: 1 },
      );
      if (!this.#supportsBc) {
        this.#makeBlockTarget(device, encoder, tex);
        this.#blockDecoder ??= new BcBlockDecoder(device);
        const swizzle = info.webgpuFormat.startsWith('bc4') || info.webgpuFormat.startsWith('bc5') ? tex.swizzle : null;
        const target = { texture: tex.texture, mip, layer };
        this.#blockDecoder.decode(encoder, buffer, bytesPerRow, tex.guestFormat, target, swizzle);
        this.#encoderHasCommands = true;
        this.#recordMipPopulated(tex, mip);
        continue;
      }
      const blockSize = {
        width: blocksX * info.blockWidth,
        height: blocksY * info.blockHeight,
        depthOrArrayLayers: 1,
      };
      const decoded = tex.swizzleToRgba8;
      const target = decoded
        ? this.#createBlockTexture(device, info.webgpuFormat, blockSize)
        : tex.texture;
      encoder.copyBufferToTexture(
        { buffer, offset: 0, bytesPerRow, rowsPerImage: blocksY },
        decoded
          ? { texture: target }
          : { texture: target, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
        blockSize,
      );
      if (decoded) {
        const size = { width: Math.max(1, tex.width >> mip), height: Math.max(1, tex.height >> mip) };
        this.#scaledBlitter ??= new ScaledBlitter(device);
        this.#scaledBlitter.blit(
          encoder,
          { texture: target, mip: 0, layer: 0, x: 0, y: 0, ...size },
          { texture: tex.texture, mip, layer, x: 0, y: 0, ...size },
          false,
          tex.swizzle ?? undefined,
        );
      }
      this.#encoderHasCommands = true;
      this.#recordMipPopulated(tex, mip);
    }
  }

  #resolveDepthAttachment(tex: TextureEntry, mip = 0, layer = 0): GPUTextureView | null {
    if (!tex.attachmentView) {
      return null;
    }
    const clampedMip = Math.max(0, Math.min(mip, tex.levels - 1));
    const clampedLayer = Math.max(0, Math.min(layer, Math.max(0, tex.layers - 1)));
    if (clampedMip === 0 && clampedLayer === 0) {
      return tex.attachmentView;
    }
    if (!tex.subAttachmentViews) {
      tex.subAttachmentViews = new Map();
    }
    const viewKey = `d:${clampedMip}:${clampedLayer}`;
    let view = tex.subAttachmentViews.get(viewKey);
    if (!view) {
      view = tex.texture.createView({
        dimension: '2d',
        baseMipLevel: clampedMip,
        mipLevelCount: 1,
        baseArrayLayer: clampedLayer,
        arrayLayerCount: 1,
      });
      tex.subAttachmentViews.set(viewKey, view);
    }
    return view;
  }

  #colorAttachmentByteCost(format: GPUTextureFormat): { bytes: number; align: number } {
    switch (format) {
      case 'r8unorm':
      case 'r8uint':
      case 'r8sint':
        return { bytes: 1, align: 1 };
      case 'rg8unorm':
      case 'rg8uint':
      case 'rg8sint':
      case 'r16uint':
      case 'r16sint':
      case 'r16float':
        return { bytes: 2, align: 2 };
      case 'rgba32float':
      case 'rgba32uint':
      case 'rgba32sint':
        return { bytes: 16, align: 4 };
      case 'rg11b10ufloat':
      case 'rgba16float':
      case 'rgba16uint':
      case 'rgba16sint':
      case 'rg32float':
      case 'rg32uint':
      case 'rg32sint':
        return { bytes: 8, align: 4 };
      default:
        return { bytes: 4, align: 4 };
    }
  }

  #resolveActiveAttachments(): ResolvedAttachments {
    return (this.#resolvedAttachments ??= this.#computeActiveAttachments());
  }

  #computeActiveAttachments(): ResolvedAttachments {
    const colorTextures: Array<TextureEntry | null> = [];
    const colorMips: number[] = [];
    const colorLayers: number[] = [];
    let passW = 0;
    let passH = 0;
    let hasAny = false;
    let bytesPerSampleUsed = 0;
    const maxColors = Math.min(this.#rtState.colorCount, this.#maxColorAttachments);
    const usedColorSubresources = new Set<string>();

    for (let i = 0; i < maxColors; i += 1) {
      const tex = this.#textures.get(this.#rtState.colorTexIds[i] ?? 0);
      const blockView = tex
        ? this.#blockViewInfo(tex, this.#rtState.colorViewFormats[i] ?? 0)
        : null;
      if (!tex || (!tex.attachmentView && !blockView) || tex.isDepth) {
        colorTextures.push(null);
        colorMips.push(0);
        colorLayers.push(0);
        continue;
      }
      const mip = Math.max(0, Math.min(this.#rtState.colorViewMips[i] ?? 0, tex.levels - 1));
      const is3d = tex.target === GpuTextureTarget.Tex3D;
      const maxLayer = is3d
        ? Math.max(0, (tex.depth >> mip) - 1)
        : Math.max(0, tex.layers - 1);
      const layer = Math.max(0, Math.min(this.#rtState.colorViewLayers[i] ?? 0, maxLayer));
      const subKey = `${tex.id}:${mip}:${layer}`;
      // WebGPU forbids binding the same texture subresource in multiple color attachment slots.
      if (usedColorSubresources.has(subKey)) {
        colorTextures.push(null);
        colorMips.push(0);
        colorLayers.push(0);
        continue;
      }
      let attW = Math.max(1, tex.width >> mip);
      let attH = Math.max(1, tex.height >> mip);
      if (blockView) {
        attW = Math.ceil(attW / blockView.blockWidth);
        attH = Math.ceil(attH / blockView.blockHeight);
      }
      if (passW === 0) {
        passW = attW;
        passH = attH;
      } else if (attW !== passW || attH !== passH) {
        colorTextures.push(null);
        colorMips.push(0);
        colorLayers.push(0);
        continue;
      }
      const resolvedFmt =
        this.#resolveColorAttachment(tex, this.#rtState.colorViewFormats[i] ?? 0, mip, layer)
          ?.format ?? tex.webgpuFormat;
      const cost = this.#colorAttachmentByteCost(resolvedFmt);
      const aligned = (bytesPerSampleUsed + cost.align - 1) & ~(cost.align - 1);
      if (aligned + cost.bytes > this.#maxColorAttachmentBytesPerSample) {
        colorTextures.push(null);
        colorMips.push(0);
        colorLayers.push(0);
        continue;
      }
      bytesPerSampleUsed = aligned + cost.bytes;
      usedColorSubresources.add(subKey);
      colorTextures.push(tex);
      colorMips.push(mip);
      colorLayers.push(layer);
      hasAny = true;
    }

    while (colorTextures.length > 0 && colorTextures[colorTextures.length - 1] === null) {
      colorTextures.pop();
      colorMips.pop();
      colorLayers.pop();
    }

    let depthTexture: TextureEntry | null = null;
    let depthMip = 0;
    let depthLayer = 0;
    if (this.#rtState.depthTexId !== 0) {
      const depthTex = this.#textures.get(this.#rtState.depthTexId);
      if (depthTex && depthTex.isDepth && depthTex.attachmentView) {
        depthMip = Math.max(0, Math.min(this.#rtState.depthViewMip, depthTex.levels - 1));
        depthLayer = Math.max(
          0,
          Math.min(this.#rtState.depthViewLayer, Math.max(0, depthTex.layers - 1)),
        );
        if (passW === 0) {
          passW = Math.max(1, depthTex.width >> depthMip);
          passH = Math.max(1, depthTex.height >> depthMip);
        }
        depthTexture = depthTex;
        hasAny = true;
      }
    }

    if (passW === 0 || passH === 0) {
      passW = Math.max(1, this.#rtState.width);
      passH = Math.max(1, this.#rtState.height);
    }

    const colorFormats = colorTextures.map((tex, i) =>
      tex
        ? (this.#resolveColorAttachment(
            tex,
            this.#rtState.colorViewFormats[i] ?? 0,
            colorMips[i] ?? 0,
            colorLayers[i] ?? 0,
          )?.format ?? null)
        : null,
    );

    const formats = `${colorFormats.join(',')}|${depthTexture?.webgpuFormat ?? ''}`;
    let formatsId = this.#attachmentFormatIds.get(formats);
    if (formatsId === undefined) {
      formatsId = this.#attachmentFormatIds.size;
      this.#attachmentFormatIds.set(formats, formatsId);
    }

    return {
      colorTextures,
      colorMips,
      colorLayers,
      colorFormats,
      formatsId,
      depthTexture,
      depthMip,
      depthLayer,
      width: passW,
      height: passH,
      hasAny,
    };
  }

  #getOrCreateDepthProxy(
    device: GPUDevice,
    depthTex: TextureEntry,
    width: number,
    height: number,
  ): DepthProxyEntry {
    if (!depthTex.depthProxies) {
      depthTex.depthProxies = new Map();
    }
    const key = `${width}x${height}`;
    let proxy = depthTex.depthProxies.get(key);
    if (proxy) {
      return proxy;
    }
    if (depthTex.depthProxies.size >= 4) {
      const oldestKey = depthTex.depthProxies.keys().next().value;
      if (oldestKey !== undefined) {
        const oldest = depthTex.depthProxies.get(oldestKey);
        if (oldest) {
          this.#deferredDestroyTextures.push(oldest.texture);
        }
        depthTex.depthProxies.delete(oldestKey);
      }
    }
    const texture = device.createTexture({
      label: this.#slotLabel(`depth-proxy-${depthTex.id}-${width}x${height}`),
      size: { width, height, depthOrArrayLayers: 1 },
      format: depthTex.webgpuFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const attachmentView = texture.createView({
      dimension: '2d',
      baseMipLevel: 0,
      mipLevelCount: 1,
      baseArrayLayer: 0,
      arrayLayerCount: 1,
    });
    proxy = {
      texture,
      attachmentView,
      width,
      height,
      syncedDepthClearGen: depthTex.depthClearGen > 0 ? -1 : 0,
      syncedStencilClearGen: depthTex.stencilClearGen > 0 ? -1 : 0,
    };
    depthTex.depthProxies.set(key, proxy);
    return proxy;
  }

  #ensureRenderPass(): GPURenderPassEncoder | null {
    if (this.#activePass) {
      return this.#activePass;
    }
    const encoder = this.#activeEncoder;
    if (!encoder) {
      return null;
    }

    const resolved = this.#resolveActiveAttachments();
    if (!resolved.hasAny) {
      return null;
    }
    resolved.colorTextures.forEach((tex, i) => {
      if (!tex) return;
      this.#targetHistory.mark(tex, this.#presentFrame);
      if (
        !tex.attachmentView ||
        this.#blockViewInfo(tex, this.#rtState.colorViewFormats[i] ?? 0)
      ) {
        this.#activePassBlockWrites.push({
          tex,
          mip: Math.max(0, Math.min(resolved.colorMips[i] ?? 0, tex.levels - 1)),
          layer: Math.max(0, Math.min(resolved.colorLayers[i] ?? 0, tex.layers - 1)),
        });
      }
    });
    if (resolved.depthTexture) this.#targetHistory.mark(resolved.depthTexture, this.#presentFrame);

    const colorAttachments: Array<GPURenderPassColorAttachment | null> =
      resolved.colorTextures.map((tex, i) => {
        if (!tex) {
          return null;
        }
        const mip = resolved.colorMips[i] ?? 0;
        const layer = resolved.colorLayers[i] ?? 0;
        const resolvedColor = this.#resolveColorAttachment(
          tex,
          this.#rtState.colorViewFormats[i] ?? 0,
          mip,
          layer,
        );
        if (!resolvedColor) {
          return null;
        }
        this.#recordMipPopulated(tex, mip);
        const clear = this.#pendingColorClears.get(i);
        const att: GPURenderPassColorAttachment & { depthSlice?: number } = {
          view: resolvedColor.view,
          loadOp: clear ? 'clear' : 'load',
          storeOp: 'store',
          clearValue: clear ? { r: clear.r, g: clear.g, b: clear.b, a: clear.a } : undefined,
        };
        if (resolvedColor.depthSlice !== undefined) {
          att.depthSlice = resolvedColor.depthSlice;
        }
        return att;
      });

    let depthStencilAttachment: GPURenderPassDepthStencilAttachment | undefined;
    const depthTex = resolved.depthTexture;
    if (depthTex && depthTex.attachmentView) {
      const clear = this.#pendingDepthClear;
      if (clear) {
        if ((clear.mask & 1) !== 0) {
          depthTex.depthClearGen += 1;
          depthTex.lastDepthClearValue = Number.isFinite(clear.depth)
            ? Math.max(0.0, Math.min(1.0, clear.depth))
            : 1.0;
        }
        if (depthTex.isStencil && (clear.mask & 2) !== 0) {
          depthTex.stencilClearGen += 1;
          depthTex.lastStencilClearValue = clear.stencil >>> 0;
        }
      }

      const depthAttW = Math.max(1, depthTex.width >> resolved.depthMip);
      const depthAttH = Math.max(1, depthTex.height >> resolved.depthMip);
      const useProxy =
        this.#device !== null && (depthAttW !== resolved.width || depthAttH !== resolved.height);
      const proxy = useProxy
        ? this.#getOrCreateDepthProxy(this.#device!, depthTex, resolved.width, resolved.height)
        : null;
      const syncTarget = proxy ?? depthTex;
      const doClearDepth =
        (clear !== null && (clear.mask & 1) !== 0) ||
        syncTarget.syncedDepthClearGen !== depthTex.depthClearGen;
      const doClearStencil =
        depthTex.isStencil &&
        ((clear !== null && (clear.mask & 2) !== 0) ||
          syncTarget.syncedStencilClearGen !== depthTex.stencilClearGen);
      if (doClearDepth) {
        syncTarget.syncedDepthClearGen = depthTex.depthClearGen;
        if (!proxy) {
          depthTex.depthWriteGen += 1;
        }
      }
      if (doClearStencil) {
        syncTarget.syncedStencilClearGen = depthTex.stencilClearGen;
      }
      if (!proxy && resolved.depthMip > depthTex.highestUploadedMip) {
        this.#recordMipPopulated(depthTex, resolved.depthMip);
      }
      const depthView = proxy
        ? proxy.attachmentView
        : (this.#resolveDepthAttachment(depthTex, resolved.depthMip, resolved.depthLayer) ??
          depthTex.attachmentView);

      depthStencilAttachment = {
        view: depthView,
        depthLoadOp: doClearDepth ? 'clear' : 'load',
        depthStoreOp: 'store',
        depthClearValue: depthTex.lastDepthClearValue,
        stencilLoadOp: depthTex.isStencil ? (doClearStencil ? 'clear' : 'load') : undefined,
        stencilStoreOp: depthTex.isStencil ? 'store' : undefined,
        stencilClearValue: depthTex.isStencil ? depthTex.lastStencilClearValue : undefined,
      };
    }

    this.#pendingColorClears.clear();
    this.#pendingDepthClear = null;

    const pass = encoder.beginRenderPass({
      colorAttachments,
      depthStencilAttachment,
      occlusionQuerySet: this.#samples?.querySet,
    });
    this.#encoderHasCommands = true;
    this.#activePass = pass;
    this.#activePassWidth = resolved.width;
    this.#activePassHeight = resolved.height;
    this.#activePassTargetKey = this.#buildRenderTargetKey(
      this.#rtState.colorCount,
      this.#rtState.colorTexIds,
      this.#rtState.colorViewFormats,
      this.#rtState.colorViewMips,
      this.#rtState.colorViewLayers,
      this.#rtState.depthTexId,
      this.#rtState.depthViewMip,
      this.#rtState.depthViewLayer,
    );
    this.#forgetPassBindings();
    this.#applyViewport(pass);
    if (this.#scissor.active) {
      this.#applyScissor(pass);
    }
    const bc = this.#blendConstant;
    if (bc.r !== 0 || bc.g !== 0 || bc.b !== 0 || bc.a !== 0) {
      pass.setBlendConstant(bc);
    }
    return pass;
  }

  /** The part of the bound targets the scissor covers, or null when that is nothing. */
  #scissorWithin(width: number, height: number): { x: number; y: number; w: number; h: number } | null {
    if (!this.#scissor.active) return { x: 0, y: 0, w: width, h: height };
    const x = Math.max(0, Math.min(width, Math.floor(this.#scissor.x)));
    const y = Math.max(0, Math.min(height, Math.floor(this.#scissor.y)));
    const w = Math.min(width, Math.floor(this.#scissor.x + this.#scissor.w)) - x;
    const h = Math.min(height, Math.floor(this.#scissor.y + this.#scissor.h)) - y;
    return w > 0 && h > 0 ? { x, y, w, h } : null;
  }

  #scissorCovers(width: number, height: number): boolean {
    const area = this.#scissorWithin(width, height);
    return area !== null && area.w === width && area.h === height;
  }

  #getOrCreateClearDepthPipeline(
    device: GPUDevice,
    clearsDepth: boolean,
    clearsStencil: boolean,
    colorFormats: ReadonlyArray<GPUTextureFormat | null>,
    depthFormat: GPUTextureFormat,
  ): GPURenderPipeline {
    const key = `depth|${clearsDepth}|${clearsStencil}|${colorFormats.map((f) => f ?? 'null').join(',')}|${depthFormat}`;
    const cached = this.#clearColorPipelines.get(key);
    if (cached) return cached;
    this.#clearDepthModule ??= device.createShaderModule({
      label: 'wasmnx-clear-depth',
      code: /* wgsl */ `
@group(0) @binding(0) var<uniform> params: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(positions[vid], params.x, 1.0);
}

@fragment
fn fs_main() {}
`,
    });
    const module = this.#clearDepthModule;
    const stencilFace: GPUStencilFaceState = {
      compare: 'always',
      failOp: 'keep',
      depthFailOp: 'keep',
      passOp: clearsStencil ? 'replace' : 'keep',
    };
    const pipeline = device.createRenderPipeline({
      label: 'wasmnx-clear-depth-pipe',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: colorFormats.map((format) => (format ? { format, writeMask: 0 } : null)),
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: depthFormat,
        depthWriteEnabled: clearsDepth,
        depthCompare: 'always',
        stencilFront: stencilFace,
        stencilBack: stencilFace,
      },
    });
    if (this.#clearColorPipelines.size >= 256) this.#clearColorPipelines.clear();
    this.#clearColorPipelines.set(key, pipeline);
    return pipeline;
  }

  /** A load op always clears the whole target, so clearing only the scissor area takes a draw. */
  #executePartialDepthClear(device: GPUDevice, clear: PendingClearDepth): void {
    const resolved = this.#resolveActiveAttachments();
    const depthTex = resolved.depthTexture;
    const area = this.#scissorWithin(resolved.width, resolved.height);
    if (!resolved.hasAny || !depthTex || !area) return;
    const clearsDepth = (clear.mask & 1) !== 0;
    const clearsStencil = depthTex.isStencil && (clear.mask & 2) !== 0;
    if (!clearsDepth && !clearsStencil) return;

    const params = this.#clearColorParamsScratch;
    params.fill(0);
    params[0] = Number.isFinite(clear.depth) ? Math.max(0, Math.min(1, clear.depth)) : 1;
    const staged = this.#stageComputeUniform(device, new Uint8Array(params.buffer, 0, 16));
    if (!staged) return;
    const pipeline = this.#getOrCreateClearDepthPipeline(
      device,
      clearsDepth,
      clearsStencil,
      resolved.colorFormats,
      depthTex.webgpuFormat,
    );
    const pass = this.#ensureRenderPass();
    if (!pass) return;
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: staged.buffer, offset: staged.offset, size: 16 } },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    if (clearsStencil) pass.setStencilReference(clear.stencil & 0xff);
    this.#drawClear(pass, area);
    if (clearsDepth) depthTex.depthWriteGen += 1;
  }

  /** Draws over `area` with the bound clear pipeline, then puts the guest's own state back. */
  #drawClear(
    pass: GPURenderPassEncoder,
    area: { x: number; y: number; w: number; h: number },
  ): void {
    this.#samples?.pause(pass);
    pass.setViewport(0, 0, this.#activePassWidth, this.#activePassHeight, 0, 1);
    pass.setScissorRect(area.x, area.y, area.w, area.h);
    pass.draw(3, 1, 0, 0);
    this.#forgetPassBindings();
    this.#applyViewport(pass);
    if (this.#scissor.active) {
      this.#applyScissor(pass);
    } else {
      pass.setScissorRect(0, 0, this.#activePassWidth, this.#activePassHeight);
    }
  }

  #getOrCreateClearColorPipeline(
    device: GPUDevice,
    rtIndex: number,
    mask: number,
    colorFormats: ReadonlyArray<GPUTextureFormat | null>,
    depthFormat: GPUTextureFormat | '',
  ): GPURenderPipeline | null {
    const key = `${rtIndex}|${mask}|${colorFormats.map((f) => f ?? 'null').join(',')}|${depthFormat}`;
    const cached = this.#clearColorPipelines.get(key);
    if (cached) {
      return cached;
    }
    let mod = this.#clearColorModules.get(rtIndex);
    if (!mod) {
      mod = device.createShaderModule({
        label: `wasmnx-clear-color-rt${rtIndex}`,
        code: /* wgsl */ `
struct ClearParams {
  color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: ClearParams;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(positions[vid], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(${rtIndex}) vec4<f32> {
  return params.color;
}
`,
      });
      this.#clearColorModules.set(rtIndex, mod);
    }
    const targets: Array<GPUColorTargetState | null> = colorFormats.map((format, idx) => {
      if (!format) {
        return null;
      }
      return {
        format,
        writeMask: idx === rtIndex ? mask & 0xf : 0,
      };
    });
    const desc: GPURenderPipelineDescriptor = {
      label: `wasmnx-clear-pipe-${rtIndex}-m${mask}`,
      layout: 'auto',
      vertex: {
        module: mod,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: mod,
        entryPoint: 'fs_main',
        targets,
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none',
      },
    };
    if (depthFormat) {
      desc.depthStencil = {
        format: depthFormat,
        depthWriteEnabled: false,
        depthCompare: 'always',
      };
    }
    const pipeline = device.createRenderPipeline(desc);
    if (this.#clearColorPipelines.size >= 256) {
      this.#clearColorPipelines.clear();
    }
    this.#clearColorPipelines.set(key, pipeline);
    return pipeline;
  }

  #executePartialColorClear(
    device: GPUDevice,
    rtIndex: number,
    mask: number,
    r: number,
    g: number,
    b: number,
    a: number,
  ): void {
    const resolved = this.#resolveActiveAttachments();
    if (!resolved.hasAny || rtIndex < 0 || rtIndex >= resolved.colorTextures.length) {
      return;
    }
    const targetTex = resolved.colorTextures[rtIndex];
    if (!targetTex) {
      return;
    }
    const colorFormats = resolved.colorFormats;
    const targetFmt = colorFormats[rtIndex];
    if (!targetFmt || targetFmt.endsWith('uint') || targetFmt.endsWith('sint')) {
      return;
    }
    const depthFormat: GPUTextureFormat | '' = resolved.depthTexture
      ? resolved.depthTexture.webgpuFormat
      : '';

    const area = this.#scissorWithin(resolved.width, resolved.height);
    if (!area) {
      return;
    }

    this.#clearColorParamsScratch[0] = r;
    this.#clearColorParamsScratch[1] = g;
    this.#clearColorParamsScratch[2] = b;
    this.#clearColorParamsScratch[3] = a;
    const staged = this.#stageComputeUniform(
      device,
      new Uint8Array(this.#clearColorParamsScratch.buffer, 0, 16),
    );
    if (!staged) {
      return;
    }

    const pipeline = this.#getOrCreateClearColorPipeline(
      device,
      rtIndex,
      mask,
      colorFormats,
      depthFormat,
    );
    if (!pipeline) {
      return;
    }
    const pass = this.#ensureRenderPass();
    if (!pass) {
      return;
    }
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: { buffer: staged.buffer, offset: staged.offset, size: 16 },
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    this.#drawClear(pass, area);
  }

  #flushPendingClears(_device: GPUDevice): void {
    if (this.#pendingColorClears.size > 0 || this.#pendingDepthClear !== null) {
      this.#ensureRenderPass();
      this.#pendingColorClears.clear();
      this.#pendingDepthClear = null;
    }
  }

  #forgetPassBindings(): void {
    this.#boundPipeline = null;
    this.#boundGroup0 = null;
    this.#boundGroup1 = null;
    this.#boundStencilRef = -1;
    this.#boundVertexBuffers.fill(null);
    this.#boundIndexBuffer = null;
  }

  /** For when the textures, shaders or slot these were derived from are swapped out. */
  #forgetResolvedState(): void {
    this.#resolvedAttachments = null;
    this.#pipelineStateId = 0;
    this.#vertexFormatId = 0;
  }

  #endActiveRenderPass(): void {
    if (this.#activePass) {
      this.#samples?.pause(this.#activePass);
      this.#activePass.end();
      this.#activePass = null;
      this.#activePassTargetKey = '';
      this.#forgetPassBindings();
      this.#flushBlockShadowWrites();
    }
  }

  #flushDeferredDestroys(): void {
    if (this.#deferredDestroyTextures.length > 0) {
      for (const tex of this.#deferredDestroyTextures) {
        tex.destroy();
      }
      this.#deferredDestroyTextures.length = 0;
    }
    if (this.#deferredDestroyBuffers.length > 0) {
      for (const buf of this.#deferredDestroyBuffers) {
        buf.destroy();
      }
      this.#deferredDestroyBuffers.length = 0;
    }
  }

  #markPoolRangeTouched(poolId: number, start: number, end: number): void {
    if (end <= start) return;
    let list = this.#encoderTouchedPools.get(poolId);
    if (!list) {
      this.#encoderTouchedPools.set(poolId, [{ start, end }]);
      return;
    }
    for (let i = 0; i < list.length; i += 1) {
      const r = list[i];
      if (start <= r.end && r.start <= end) {
        if (start < r.start) r.start = start;
        if (end > r.end) r.end = end;
        return;
      }
    }
    if (list.length < 64) {
      list.push({ start, end });
    } else {
      let lo = start;
      let hi = end;
      for (let i = 0; i < list.length; i += 1) {
        if (list[i].start < lo) lo = list[i].start;
        if (list[i].end > hi) hi = list[i].end;
      }
      list.length = 1;
      list[0].start = lo;
      list[0].end = hi;
    }
  }

  #overlapsPoolRangeTouched(poolId: number, start: number, end: number): boolean {
    const list = this.#encoderTouchedPools.get(poolId);
    if (!list) return false;
    for (let i = 0; i < list.length; i += 1) {
      const r = list[i];
      if (start < r.end && r.start < end) {
        return true;
      }
    }
    return false;
  }

  #submitCommandBuffers(device: GPUDevice, cmdBufs: GPUCommandBuffer[]): void {
    device.queue.submit(cmdBufs);
    this.#flushDeferredDestroys();
    if (typeof device.queue.onSubmittedWorkDone === 'function') {
      this.#inFlightSubmits += 1;
      void device.queue.onSubmittedWorkDone().then(
        () => {
          this.#inFlightSubmits = Math.max(0, this.#inFlightSubmits - 1);
        },
        () => {
          this.#inFlightSubmits = Math.max(0, this.#inFlightSubmits - 1);
        },
      );
    }
  }

  #submitCommandBuffer(device: GPUDevice, cmdBuf: GPUCommandBuffer): void {
    this.#submitCommandBuffers(device, [cmdBuf]);
  }

  #submitPendingWork(device: GPUDevice): void {
    const hasDeferred = this.#deferredUploadCopies.length > 0;
    const hasStagingBytes =
      this.#bufferUploadStagingCursor > 0 && (hasDeferred || this.#activeEncoderUsesStaging);
    if (hasStagingBytes && this.#bufferUploadStaging && this.#bufferUploadStagingCpu) {
      const len = this.#bufferUploadStagingCursor;
      device.queue.writeBuffer(
        this.#bufferUploadStaging,
        0,
        this.#bufferUploadStagingCpu.subarray(0, len),
        0,
        len,
      );
    }
    const cmdBufs: GPUCommandBuffer[] = [];
    if (hasDeferred && this.#bufferUploadStaging) {
      const uploadEnc = device.createCommandEncoder({ label: 'wasmnx-upload' });
      for (let i = 0; i < this.#deferredUploadCopies.length; i += 1) {
        const c = this.#deferredUploadCopies[i];
        uploadEnc.copyBufferToBuffer(this.#bufferUploadStaging, c.stageOff, c.dstBuf, c.dstOff, c.len);
      }
      cmdBufs.push(uploadEnc.finish());
    }
    if (this.#activeEncoder) {
      if (this.#samples?.resolve(this.#activeEncoder)) this.#encoderHasCommands = true;
      const finished = this.#activeEncoder.finish();
      if (this.#encoderHasCommands) {
        cmdBufs.push(finished);
      }
    }
    this.#deferredUploadCopies.length = 0;
    this.#activeEncoderUsesStaging = false;
    this.#bufferUploadStagingCursor = 0;
    this.#encoderTouchedPools.clear();
    if (cmdBufs.length > 0) {
      this.#submitCommandBuffers(device, cmdBufs);
    } else {
      this.#flushDeferredDestroys();
    }
    this.#samples?.submitted();
    this.#targetReaders.get(this.#activeSlotId)?.submitted();
  }

  #flushEncoderBeforeQueueWrite(device: GPUDevice): void {
    this.#endActiveRenderPass();
    if (
      this.#activeEncoder &&
      (this.#encoderHasCommands || this.#deferredUploadCopies.length > 0)
    ) {
      this.#submitPendingWork(device);
      this.#activeEncoder = device.createCommandEncoder({ label: 'wasmnx-stream' });
      this.#encoderHasCommands = false;
      this.#blitWrittenInEncoder = false;
    }
  }

  #applyViewport(pass: GPURenderPassEncoder): void {
    const rtW = Math.max(1, this.#activePassWidth);
    const rtH = Math.max(1, this.#activePassHeight);
    const rawW = Number.isFinite(this.#viewport.w) && this.#viewport.w > 0 ? this.#viewport.w : rtW;
    const rawH = Number.isFinite(this.#viewport.h) && this.#viewport.h > 0 ? this.#viewport.h : rtH;
    const w = Math.max(1, Math.min(rawW, rtW));
    const h = Math.max(1, Math.min(rawH, rtH));
    const rawX = Number.isFinite(this.#viewport.x) ? this.#viewport.x : 0;
    const rawY = Number.isFinite(this.#viewport.y) ? this.#viewport.y : 0;
    const x = Math.max(0, Math.min(rawX, Math.max(0, rtW - w)));
    const y = Math.max(0, Math.min(rawY, Math.max(0, rtH - h)));
    const rawZ0 = Number.isFinite(this.#viewport.zNear) ? this.#viewport.zNear : 0;
    const rawZ1 = Number.isFinite(this.#viewport.zFar) ? this.#viewport.zFar : 1;
    const z0 = Math.max(0, Math.min(1, rawZ0));
    const z1 = Math.max(0, Math.min(1, rawZ1));
    pass.setViewport(x, y, w, h, Math.min(z0, z1), Math.max(z0, z1));
  }

  #applyScissor(pass: GPURenderPassEncoder): void {
    const rtW = Math.max(1, this.#activePassWidth);
    const rtH = Math.max(1, this.#activePassHeight);
    // A scissor outside the target draws nothing. WebGPU rejects the pass unless it is clamped.
    const x = Math.min(rtW, Math.max(0, Math.floor(this.#scissor.x)));
    const y = Math.min(rtH, Math.max(0, Math.floor(this.#scissor.y)));
    const maxW = Math.max(0, rtW - x);
    const maxH = Math.max(0, rtH - y);
    const w = Math.max(0, Math.min(Math.floor(this.#scissor.w), maxW));
    const h = Math.max(0, Math.min(Math.floor(this.#scissor.h), maxH));
    pass.setScissorRect(x, y, w, h);
  }

  #resolveCompatibleVertexModule(
    device: GPUDevice,
    vs: ShaderEntry,
    fs: ShaderEntry | undefined,
    vertexFormatMismatches: ReadonlyArray<VertexFormatPatch>,
  ): ShaderSource {
    const missing: WgslStageLocationInfo[] = [];
    const interpUpdates: Array<{ location: number; interpolateAttr: string }> = [];
    if (fs && vs.returnStructName && fs.stageInputs.length > 0) {
      const vsOutByLoc = new Map(vs.stageOutputs.map((o) => [o.location, o]));
      for (const inp of fs.stageInputs) {
        const existing = vsOutByLoc.get(inp.location);
        if (!existing) {
          missing.push(inp);
          continue;
        }
        const fsInterp = normalizeWgslInterpolateAttr(inp.interpolateAttr);
        const vsInterp = normalizeWgslInterpolateAttr(existing.interpolateAttr);
        if (fsInterp !== vsInterp) {
          interpUpdates.push({ location: inp.location, interpolateAttr: fsInterp });
        }
      }
    }
    if (missing.length === 0 && interpUpdates.length === 0 && vertexFormatMismatches.length === 0) {
      return vs;
    }
    const patchKey = [
      ...missing.map((m) => `+${m.location}:${m.wgslType}:${m.interpolateAttr}`),
      ...interpUpdates.map((u) => `~${u.location}:${u.interpolateAttr}`),
      ...vertexFormatMismatches.map((v) =>
        v.unpack
          ? `u${v.location}:${v.unpack}`
          : `v${v.location}:${v.targetScalar}:${v.mode ?? 'bitcast'}:${v.componentCount ?? 0}`,
      ),
    ].join(',');
    const cached = vs.patchedVariants.get(patchKey);
    if (cached) {
      return cached;
    }
    let patchedWgsl: string = vs.wgsl;
    let didPatch = false;
    if ((missing.length > 0 || interpUpdates.length > 0) && vs.returnStructName) {
      const fragPatched = patchVertexShaderForFragmentInputs(
        patchedWgsl,
        vs.returnStructName,
        missing,
        interpUpdates,
      );
      if (fragPatched) {
        patchedWgsl = fragPatched;
        didPatch = true;
      }
    }
    if (vertexFormatMismatches.length > 0) {
      const viPatched = patchVertexShaderForVertexFormats(patchedWgsl, vertexFormatMismatches);
      if (viPatched) {
        patchedWgsl = viPatched;
        didPatch = true;
      }
    }
    if (!didPatch) {
      return vs;
    }
    const patched = lazyShader(
      device,
      this.#slotLabel(`shader-${vs.id}-s0-compat-${patchKey}`),
      patchedWgsl,
    );
    vs.patchedVariants.set(patchKey, patched);
    return patched;
  }

  /**
   * The pipeline for the current state, or null when there is nothing to draw with (yet).
   * `vs` and `fs` are the current shaders, already checked by the caller.
   */
  #getOrCreateRenderPipeline(
    device: GPUDevice,
    vs: ShaderEntry,
    fs: ShaderEntry | undefined,
    topology: GpuTopology,
    stripIndexFormat?: GPUIndexFormat,
  ): RenderPipelineEntry | null {
    const resolved = this.#resolveActiveAttachments();
    if (!resolved.hasAny) {
      return null;
    }
    const lookupKey = this.#pipelineLookupKey(resolved.formatsId, topology, stripIndexFormat);
    let lookup = this.#pipelineLookups.get(this.#activeSlotId);
    const known = lookupKey >= 0 ? lookup?.get(lookupKey) : undefined;
    if (known) return known;

    const entry = this.#resolveRenderPipeline(device, vs, fs, resolved, topology, stripIndexFormat);
    if (entry && lookupKey >= 0) {
      // Resolving may have evicted a pipeline and with it the lookups.
      lookup = this.#pipelineLookups.get(this.#activeSlotId);
      if (!lookup) {
        lookup = new Map();
        this.#pipelineLookups.set(this.#activeSlotId, lookup);
      }
      lookup.set(lookupKey, entry);
    }
    return entry;
  }

  /** Packs the ids into one exact number, or returns -1 when they do not fit. */
  #pipelineLookupKey(
    formatsId: number,
    topology: GpuTopology,
    stripIndexFormat: GPUIndexFormat | undefined,
  ): number {
    const stateId = this.#pipelineStateId;
    const vertexId = this.#vertexFormatId;
    if (stateId === 0 || vertexId === 0) return -1;
    if (stateId >= 0x200000 || vertexId >= 0x4000 || formatsId >= 0x400 || topology >= 0x20) return -1;
    const strip = stripIndexFormat === undefined ? 0 : stripIndexFormat === 'uint16' ? 1 : 2;
    return ((stateId * 0x4000 + vertexId) * 0x400 + formatsId) * 0x80 + topology * 4 + strip;
  }

  #resolveRenderPipeline(
    device: GPUDevice,
    vs: ShaderEntry,
    fs: ShaderEntry | undefined,
    resolved: ResolvedAttachments,
    topology: GpuTopology,
    stripIndexFormat: GPUIndexFormat | undefined,
  ): RenderPipelineEntry | null {
    const ps = this.#pipelineState;
    const webgpuTopo = gpuTopologyToWebGpu(topology);
    const effectiveStripIndexFormat =
      webgpuTopo === 'line-strip' || webgpuTopo === 'triangle-strip'
        ? stripIndexFormat
        : undefined;
    const colorFormats = resolved.colorFormats;
    const depthFormat = resolved.depthTexture ? resolved.depthTexture.webgpuFormat : '';
    if (!depthFormat && !colorFormats.some((f) => f !== null)) {
      return null;
    }

    const vertexFormatKey = `${this.#vertexAttribs
      .map((a) => `${a.location}:${a.stream}:${a.offset}:${a.format}`)
      .join(';')}|${this.#vertexStreams.map((s) => `${s.stride}:${s.divisor}`).join(';')}`;
    // Eviction matches on the leading slot, vertex shader and fragment shader ids.
    const key = `${this.#activeSlotId}|${ps.vsId}|${ps.fsId}|${webgpuTopo}|${effectiveStripIndexFormat ?? ''}|${colorFormats.join(',')}|${depthFormat}|${pipelineStateKey(ps)}|${vertexFormatKey}`;

    const cached = this.#renderPipelines.get(key);
    if (cached) {
      return cached;
    }
    const canMissDraws = this.#canMissDraws(resolved);
    if (canMissDraws && this.#pendingPipelines.has(key)) {
      this.#incompleteSlots.add(this.#activeSlotId);
      return null;
    }
    if (this.#failedPipelineKeys.has(key)) {
      return null;
    }

    const { colorOp, alphaOp, blendSrcRgb, blendDstRgb, blendSrcA, blendDstA } = resolveBlend(ps);

    const maxVB = this.#maxVertexBuffers;
    const maxVA = this.#maxVertexAttributes;
    const maxStride = this.#maxVertexBufferArrayStride;

    interface GuestVertexAttribEntry {
      shaderLocation: number;
      rawOffset: number;
      rawBytes: number;
      guestFormat: GpuFormat;
      gpuFormat: GPUVertexFormat;
      gpuBytes: number;
      fmtAlign: number;
    }

    const attribsByStream = new Map<number, GuestVertexAttribEntry[]>();
    const guestFormatByLocation = new Map<number, GpuFormat>();
    const usedLocations = new Set<number>();
    for (const attrib of this.#vertexAttribs) {
      if (attrib.location < 0 || attrib.location >= maxVA) {
        continue;
      }
      if (usedLocations.has(attrib.location)) {
        continue;
      }
      const gpuFormat = gpuFormatToVertexFormat(attrib.format);
      const gpuBytes = vertexFormatByteSize(gpuFormat);
      const rawBytes = gpuFormatRawVertexBytes(attrib.format) || gpuBytes;
      const fmtAlign = Math.min(4, gpuBytes);
      usedLocations.add(attrib.location);
      guestFormatByLocation.set(attrib.location, attrib.format);
      let list = attribsByStream.get(attrib.stream);
      if (!list) {
        list = [];
        attribsByStream.set(attrib.stream, list);
      }
      list.push({
        shaderLocation: attrib.location,
        rawOffset: Math.max(0, attrib.offset),
        rawBytes,
        guestFormat: attrib.format,
        gpuFormat,
        gpuBytes,
        fmtAlign,
      });
    }

    const sortedStreams = Array.from(attribsByStream.keys()).sort((a, b) => a - b);
    const allocatedLocations = new Set<number>();

    interface CandidateVertexSlot {
      stepMode: GPUVertexStepMode;
      divisor: number;
      arrayStride: number;
      rawStride: number;
      minElementBytes: number;
      needsByteRepack: boolean;
      attributes: GPUVertexAttribute[];
      sources: PackedVertexSource[];
    }

    const candidateSlots: CandidateVertexSlot[] = [];
    for (const streamIdx of sortedStreams) {
      const entries = attribsByStream.get(streamIdx)!;
      const streamDesc = this.#vertexStreams[streamIdx] ?? { stride: 0, divisor: 0 };
      const rawStride = Math.max(0, streamDesc.stride);
      const needsByteRepack =
        (rawStride > 0 && (rawStride & 3) !== 0) ||
        entries.some((e) => (e.rawOffset % e.fmtAlign) !== 0 || e.rawBytes < e.gpuBytes);

      const validAttribs: GPUVertexAttribute[] = [];
      let arrayStride = 0;
      let minElementBytes = 0;
      let repackAttribs: ByteRepackAttrib[] | undefined;

      if (needsByteRepack) {
        repackAttribs = [];
        let dstCursor = 0;
        for (const e of entries) {
          const dstOff = alignUp4(dstCursor);
          const nextCursor = alignUp4(dstOff + e.gpuBytes);
          if (nextCursor > maxStride) {
            continue;
          }
          dstCursor = nextCursor;
          validAttribs.push({
            shaderLocation: e.shaderLocation,
            offset: dstOff,
            format: e.gpuFormat,
          });
          repackAttribs.push({
            srcOffset: e.rawOffset,
            dstOffset: dstOff,
            copyBytes: e.rawBytes,
          });
          allocatedLocations.add(e.shaderLocation);
        }
        arrayStride = rawStride > 0 ? alignUp4(Math.max(4, dstCursor)) : 0;
        minElementBytes = alignUp4(Math.max(4, dstCursor));
      } else {
        arrayStride = rawStride > 0 ? alignUp4(rawStride) : 0;
        for (const e of entries) {
          const endByte = e.rawOffset + e.gpuBytes;
          if (arrayStride > 0 && endByte > arrayStride) {
            arrayStride = alignUp4(endByte);
          }
          if (arrayStride > maxStride || (arrayStride === 0 && endByte > maxStride)) {
            continue;
          }
          if (endByte > minElementBytes) {
            minElementBytes = endByte;
          }
          validAttribs.push({
            shaderLocation: e.shaderLocation,
            offset: e.rawOffset,
            format: e.gpuFormat,
          });
          allocatedLocations.add(e.shaderLocation);
        }
        minElementBytes = alignUp4(Math.max(4, minElementBytes));
      }

      if (validAttribs.length === 0) {
        continue;
      }
      const stepMode: GPUVertexStepMode = streamDesc.divisor > 0 ? 'instance' : 'vertex';
      candidateSlots.push({
        stepMode,
        divisor: streamDesc.divisor >>> 0,
        arrayStride,
        rawStride,
        minElementBytes,
        needsByteRepack,
        attributes: validAttribs,
        sources: [
          {
            guestStream: streamIdx,
            srcStride: needsByteRepack ? rawStride : arrayStride,
            copyBytes: needsByteRepack
              ? rawStride > 0
                ? rawStride
                : minElementBytes
              : arrayStride > 0
                ? arrayStride
                : minElementBytes,
            dstOffset: 0,
            repackAttribs,
          },
        ],
      });
    }

    const missingVsInputs: WgslVertexInputInfo[] = [];
    for (const inp of vs.vertexInputs) {
      if (inp.location < 0 || inp.location >= maxVA) {
        continue;
      }
      if (allocatedLocations.has(inp.location)) {
        continue;
      }
      allocatedLocations.add(inp.location);
      missingVsInputs.push(inp);
    }

    // Reserve one slot for dummyVertexSlot when the shader declares inputs absent from SetVertexFormat
    // so missing inputs never alias onto a live guest vertex buffer.
    const slotBudget = missingVsInputs.length > 0 && maxVB >= 2 ? maxVB - 1 : maxVB;
    while (candidateSlots.length > slotBudget) {
      let mergeDst = -1;
      let mergeSrc = -1;
      for (const preferInstance of [true, false]) {
        for (let j = candidateSlots.length - 1; j >= 1; j -= 1) {
          const b = candidateSlots[j]!;
          if ((b.stepMode === 'instance') !== preferInstance) {
            continue;
          }
          const bStride = b.arrayStride > 0 ? b.arrayStride : b.minElementBytes;
          for (let i = j - 1; i >= 0; i -= 1) {
            const a = candidateSlots[i]!;
            if (a.stepMode !== b.stepMode || a.divisor !== b.divisor) {
              continue;
            }
            const aStride = a.arrayStride > 0 ? a.arrayStride : a.minElementBytes;
            if (aStride + bStride <= maxStride) {
              mergeDst = i;
              mergeSrc = j;
              break;
            }
          }
          if (mergeDst >= 0) {
            break;
          }
        }
        if (mergeDst >= 0) {
          break;
        }
      }
      if (mergeDst < 0 || mergeSrc < 0) {
        break;
      }
      const dstSlot = candidateSlots[mergeDst]!;
      const srcSlot = candidateSlots[mergeSrc]!;
      const dstBaseStride = dstSlot.arrayStride > 0 ? dstSlot.arrayStride : dstSlot.minElementBytes;
      const srcBaseStride = srcSlot.arrayStride > 0 ? srcSlot.arrayStride : srcSlot.minElementBytes;
      dstSlot.arrayStride = dstBaseStride + srcBaseStride;
      dstSlot.minElementBytes = dstSlot.arrayStride;
      if (srcSlot.needsByteRepack) {
        dstSlot.needsByteRepack = true;
      }
      for (const src of srcSlot.sources) {
        dstSlot.sources.push({
          guestStream: src.guestStream,
          srcStride: src.srcStride,
          copyBytes: src.copyBytes,
          dstOffset: src.dstOffset + dstBaseStride,
          repackAttribs: src.repackAttribs?.map((ra) => ({
            srcOffset: ra.srcOffset,
            dstOffset: ra.dstOffset + dstBaseStride,
            copyBytes: ra.copyBytes,
          })),
        });
      }
      for (const attr of srcSlot.attributes) {
        dstSlot.attributes.push({
          shaderLocation: attr.shaderLocation,
          offset: attr.offset + dstBaseStride,
          format: attr.format,
        });
      }
      candidateSlots.splice(mergeSrc, 1);
    }

    const vertexBuffers: GPUVertexBufferLayout[] = [];
    const streamToSlot = new Map<number, number>();
    const slotLayouts: BoundVertexSlotLayout[] = [];
    for (const slot of candidateSlots) {
      if (vertexBuffers.length >= maxVB) {
        break;
      }
      const compactedSlot = vertexBuffers.length;
      const isPacked = slot.sources.length > 1 || slot.needsByteRepack;
      if (!isPacked) {
        streamToSlot.set(slot.sources[0]!.guestStream, compactedSlot);
      }
      slotLayouts.push({
        guestStream: slot.sources.length > 1 ? -1 : slot.sources[0]!.guestStream,
        gpuSlot: compactedSlot,
        arrayStride: slot.arrayStride,
        rawStride: slot.rawStride,
        stepMode: slot.stepMode,
        divisor: slot.divisor,
        minElementBytes: slot.minElementBytes,
        needsByteRepack: slot.needsByteRepack,
        packedSources: isPacked ? slot.sources : undefined,
        repackLayoutKey: JSON.stringify([
          slot.arrayStride,
          slot.rawStride,
          slot.minElementBytes,
          slot.divisor,
          isPacked ? slot.sources : slot.needsByteRepack,
        ]),
      });
      vertexBuffers.push({
        arrayStride: slot.arrayStride,
        stepMode: slot.stepMode,
        attributes: slot.attributes,
      });
    }

    let dummyVertexSlot = -1;
    if (missingVsInputs.length > 0) {
      if (vertexBuffers.length < maxVB) {
        dummyVertexSlot = vertexBuffers.length;
        vertexBuffers.push({
          arrayStride: 0,
          stepMode: 'vertex',
          attributes: missingVsInputs.map((inp) => ({
            shaderLocation: inp.location,
            offset: 0,
            format: inp.vertexFormat,
          })),
        });
      } else {
        const zeroStrideSlot = vertexBuffers.find((vb) => vb.arrayStride === 0);
        if (zeroStrideSlot) {
          zeroStrideSlot.attributes = [
            ...zeroStrideSlot.attributes,
            ...missingVsInputs.map((inp) => ({
              shaderLocation: inp.location,
              offset: 0,
              format: inp.vertexFormat,
            })),
          ];
        }
      }
    }

    const fsOutputLocs =
      fs && fs.stageOutputsAuthoritative
        ? new Set(fs.stageOutputs.map((o) => o.location))
        : null;
    const targets: Array<GPUColorTargetState | null> = colorFormats.map((format, idx) => {
      if (!format) {
        return null;
      }
      const hasFsOutput = fsOutputLocs === null || fsOutputLocs.has(idx);
      const rtWriteMask = ps.perRtWriteMask
        ? (ps.colorWriteMask >>> (idx * 4)) & 0xf
        : ps.colorWriteMask & 0xf;
      const target: GPUColorTargetState = {
        format,
        writeMask: hasFsOutput ? rtWriteMask : 0,
      };
      const isIntFormat = format.endsWith('uint') || format.endsWith('sint');
      const isUnblendableFloat32 =
        !this.#supportsFloat32Blendable &&
        (format === 'r32float' || format === 'rg32float' || format === 'rgba32float');
      if (
        hasFsOutput &&
        !isIntFormat &&
        !isUnblendableFloat32 &&
        (ps.blendEnable & (1 << idx)) !== 0
      ) {
        target.blend = {
          color: {
            srcFactor: blendSrcRgb,
            dstFactor: blendDstRgb,
            operation: colorOp,
          },
          alpha: {
            srcFactor: blendSrcA,
            dstFactor: blendDstA,
            operation: alphaOp,
          },
        };
      }
      return target;
    });

    const cullMode: GPUCullMode =
      ps.cullMode === 1 ? 'front' : ps.cullMode === 2 ? 'back' : 'none';
    const frontFace: GPUFrontFace = ps.frontFace === 1 ? 'cw' : 'ccw';

    // Reconcile WebGPU vertex attribute scalar base types (uint*/sint* vs WGSL vec4<f32>),
    // scaled int-to-float formats (*_UI2F/*_I2F), packed 10-10-10-2 formats, and 1/3-comp lane masks.
    const vsInputByLoc = new Map(vs.vertexInputs.map((inp) => [inp.location, inp]));
    const vertexFormatMismatches: VertexFormatPatch[] = [];
    for (const vb of vertexBuffers) {
      for (const attr of vb.attributes) {
        const inp = vsInputByLoc.get(attr.shaderLocation);
        if (!inp) continue;
        const guestFmt = guestFormatByLocation.get(attr.shaderLocation);
        if (guestFmt === GpuFormat.RGB10A2Snorm) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: 'u32',
            unpack: 'snorm10x3a2',
          });
          continue;
        }
        if (guestFmt === GpuFormat.RGB10A2Uscaled) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: 'u32',
            unpack: 'uscaled10x3a2',
          });
          continue;
        }
        if (guestFmt === GpuFormat.RGB10A2Sscaled) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: 'u32',
            unpack: 'sscaled10x3a2',
          });
          continue;
        }
        if (guestFmt === GpuFormat.RGB10A2Uint) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: 'u32',
            unpack: 'uint10x3a2',
          });
          continue;
        }
        if (guestFmt === GpuFormat.RGB10A2Sint) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: 'u32',
            unpack: 'sint10x3a2',
          });
          continue;
        }
        const expectedScalar = vertexFormatScalarKind(attr.format);
        const shaderScalar = wgslTypeScalarKind(inp.wgslType);
        const rawBytes = guestFmt !== undefined ? gpuFormatRawVertexBytes(guestFmt) : 0;
        const rawComps = guestFmt !== undefined ? gpuFormatVertexComponents(guestFmt) : 0;
        const needsLaneMask =
          rawBytes > 0 &&
          rawBytes < vertexFormatByteSize(attr.format) &&
          (rawComps === 1 || rawComps === 3)
            ? rawComps
            : undefined;
        if (guestFmt !== undefined && isGpuFormatScaledToFloat(guestFmt)) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: expectedScalar,
            mode: 'float',
            componentCount: needsLaneMask,
          });
        } else if (expectedScalar !== shaderScalar || needsLaneMask !== undefined) {
          vertexFormatMismatches.push({
            location: attr.shaderLocation,
            targetScalar: expectedScalar,
            mode: 'bitcast',
            componentCount: needsLaneMask,
          });
        }
      }
    }
    vertexFormatMismatches.sort((a, b) => a.location - b.location);

    const vsSource = this.#resolveCompatibleVertexModule(
      device,
      vs,
      fs,
      vertexFormatMismatches,
    );
    const fsSource = fs
      ? this.#resolveCompatibleFragmentModule(device, vs, fs, colorFormats)
      : undefined;

    const primitive: GPUPrimitiveState = {
      topology: webgpuTopo,
      cullMode,
      frontFace,
    };
    if (effectiveStripIndexFormat) {
      primitive.stripIndexFormat = effectiveStripIndexFormat;
    }
    if (ps.depthClamp && this.#supportsDepthClipControl) primitive.unclippedDepth = true;

    const hasColorTargets = targets.some((t) => t !== null);
    let fragmentSource: ShaderSource | null = null;
    let fragmentTargets = targets;
    if (fsSource) {
      fragmentSource = fsSource;
    } else if (hasColorTargets) {
      this.#noopFragment ??= lazyShader(device, 'wasmnx-noop-fs', '@fragment fn main() {}');
      fragmentSource = this.#noopFragment;
      fragmentTargets = targets.map((t) => (t ? { format: t.format, writeMask: 0 } : null));
    }

    let depthStencil: GPUDepthStencilState | undefined;
    if (depthFormat) {
      depthStencil = {
        format: depthFormat,
        depthWriteEnabled: ps.depthTest !== 0 && ps.depthWrite !== 0,
        depthCompare: ps.depthTest !== 0 ? mapCompareFunc(ps.depthFunc) : 'always',
      };
      // WebGPU only accepts a depth bias on triangle topologies.
      if (webgpuTopo === 'triangle-list' || webgpuTopo === 'triangle-strip') {
        depthStencil.depthBias = Math.round(ps.depthBias);
        depthStencil.depthBiasSlopeScale = ps.depthBiasSlope;
        depthStencil.depthBiasClamp = ps.depthBiasClamp;
      }
      if (ps.stencil !== 0 && depthFormat.includes('stencil')) {
        depthStencil.stencilFront = mapStencilFace(ps.stencil, 1, 7);
        depthStencil.stencilBack = mapStencilFace(ps.stencil, 4, 16);
        depthStencil.stencilReadMask = ps.stencilMasks & 0xff;
        depthStencil.stencilWriteMask = (ps.stencilMasks >>> 8) & 0xff;
      }
    }

    // A synchronous compile stalls the GPU process for every draw queued behind it, which is
    // the hitch seen when a scene streams in hundreds of new pipelines. Targets that are redrawn
    // every frame can afford to skip a draw for a frame or two, so those compile off-thread.
    // Anything else (a first-time or one-off render) keeps the synchronous path so its output
    // is never lost.
    const bind = this.#createBindInfo(fs ? [vs, fs] : [vs]);
    const store = (pipeline: GPURenderPipeline): RenderPipelineEntry =>
      this.#storeRenderPipeline({ pipeline, bind, key, streamToSlot, slotLayouts, dummyVertexSlot });
    const cache = this.#pipelineCaches.get(this.#activeSlotId);
    const cacheKey = cache?.key({
      vertexWgsl: vsSource.wgsl,
      fragmentWgsl: fragmentSource?.wgsl ?? null,
      buffers: vertexBuffers,
      targets: fragmentTargets,
      primitive,
      depthStencil,
    });
    const ahead = cache && cacheKey !== undefined ? cache.take(cacheKey) : null;
    if (ahead && !(ahead instanceof Promise)) return store(ahead);

    const describe = (): GPURenderPipelineDescriptor => {
      const desc: GPURenderPipelineDescriptor = {
        label: this.#slotLabel(`rp-v${ps.vsId}-f${ps.fsId}`),
        layout: 'auto',
        vertex: { module: vsSource.module, entryPoint: 'main', buffers: vertexBuffers },
        primitive,
      };
      if (fragmentSource) {
        desc.fragment = { module: fragmentSource.module, entryPoint: 'main', targets: fragmentTargets };
      }
      if (depthStencil) desc.depthStencil = depthStencil;
      return desc;
    };
    if (canMissDraws && typeof device.createRenderPipelineAsync === 'function') {
      const token = ++this.#pipelineToken;
      this.#pendingPipelines.set(key, token);
      this.#incompleteSlots.add(this.#activeSlotId);
      const compile = async (): Promise<GPURenderPipeline> =>
        (await ahead) ?? device.createRenderPipelineAsync(describe());
      compile().then(
        (pipeline) => {
          if (cacheKey !== undefined) cache?.record(cacheKey);
          if (this.#pendingPipelines.get(key) !== token) return;
          this.#pendingPipelines.delete(key);
          store(pipeline);
        },
        (err: unknown) => {
          if (this.#pendingPipelines.get(key) !== token) return;
          this.#pendingPipelines.delete(key);
          this.#failedPipelineKeys.add(key);
          this.#reportError(
            `Render pipeline v${ps.vsId}/f${ps.fsId} failed to compile: ${err instanceof Error ? err.message : String(err)}`,
          );
        },
      );
      return null;
    }

    this.#pendingPipelines.delete(key);
    const entry = store(
      this.#createChecked(
        device,
        () => device.createRenderPipeline(describe()),
        (message) => {
          if (message === null) {
            if (cacheKey !== undefined) cache?.record(cacheKey);
            return;
          }
          if (this.#renderPipelines.get(key) !== entry) return;
          this.#renderPipelines.delete(key);
          this.#pipelineLookups.clear();
          this.#failedPipelineKeys.add(key);
          this.#reportError(`Render pipeline v${ps.vsId}/f${ps.fsId} failed to compile: ${message}`);
        },
      ),
    );
    return entry;
  }

  /**
   * An invalid pipeline voids every command buffer it is used in, so it has to be found out and left
   * out of later frames. `done` gets the error, or null for a valid one.
   */
  #createChecked<T>(device: GPUDevice, create: () => T, done: (error: string | null) => void): T {
    if (typeof device.pushErrorScope !== 'function') {
      const created = create();
      done(null);
      return created;
    }
    device.pushErrorScope('validation');
    try {
      return create();
    } finally {
      device.popErrorScope().then(
        (error) => done(error ? error.message : null),
        () => {
          // The device is gone, and its pipelines with it.
        },
      );
    }
  }

  #storeRenderPipeline(entry: RenderPipelineEntry): RenderPipelineEntry {
    if (this.#renderPipelines.size >= 4096) {
      const oldestKey = this.#renderPipelines.keys().next().value;
      if (oldestKey !== undefined) {
        this.#pipelineLookups.clear();
        this.#renderPipelines.delete(oldestKey);
      }
    }
    this.#renderPipelines.set(entry.key, entry);
    return entry;
  }

  #dropPipelinesOf(shaderId: number): void {
    const rpPrefix = `${this.#activeSlotId}|`;
    const sid = String(shaderId);
    this.#evictRenderPipelines((key) => {
      if (!key.startsWith(rpPrefix)) return false;
      const parts = key.split('|', 3);
      return parts[1] === sid || parts[2] === sid;
    });
    this.#computePipelines.delete(`${this.#activeSlotId}:${shaderId}`);
    this.#bindGroupCache.clear();
  }

  /**
   * Most phone GPUs can't filter 32-bit floats, and games rely on it for shadow maps. A shader
   * that gets such a texture is replaced for good by one that filters it itself.
   */
  #withShaderFilters(device: GPUDevice, shader: ShaderEntry): ShaderEntry {
    if (this.#supportsFloat32Filterable) return shader;
    const stages = STAGE_ONLY[shader.stage];
    if (!stages) return shader;
    let filters: Map<number, ManualFilter> | null = null;
    for (const info of shader.bindings) {
      if (info.kind !== 'texture' || info.group !== 1 || info.isDepthTexture || info.isIntegerTexture) continue;
      if (info.textureDimension !== '2d' && info.textureDimension !== '2d-array') continue;
      if (shader.shaderFilters.has(info.binding)) continue;
      const bound = this.#lookupTextureSamplerBinding(stages, info.binding >> 1);
      const tex = bound && this.#textures.get(bound.texId);
      if (!bound || !tex || tex.target !== GpuTextureTarget.Tex2D) continue;
      if (!tex.isDepth && !isFloat32Format(tex.webgpuFormat)) continue;
      filters ??= new Map(shader.shaderFilters);
      filters.set(info.binding, this.#samplers.get(bound.samplerId)?.filter ?? DEFAULT_FILTER);
    }
    if (!filters) return shader;

    const wgsl = filterInShader(shader.unfilteredWgsl, filters);
    if (wgsl === null) {
      for (const [binding, filter] of filters) shader.shaderFilters.set(binding, filter);
      return shader;
    }
    const source = lazyShader(device, this.#slotLabel(`shader-${shader.id}-s${shader.stage}-filter`), wgsl);
    const bindings = parseWgslBindings(wgsl);
    for (const info of bindings) {
      if (info.group === 1 && filters.has(info.binding)) info.filtersInShader = true;
    }
    const entry: ShaderEntry = {
      id: shader.id,
      stage: shader.stage,
      get module(): GPUShaderModule {
        return source.module;
      },
      wgsl,
      unfilteredWgsl: shader.unfilteredWgsl,
      bindings,
      vertexInputs: shader.vertexInputs,
      stageOutputs: shader.stageOutputs,
      stageOutputsAuthoritative: shader.stageOutputsAuthoritative,
      returnStructName: shader.returnStructName,
      stageInputs: shader.stageInputs,
      failed: shader.failed,
      reportedCompileError: shader.reportedCompileError,
      patchedVariants: new Map(),
      shaderFilters: filters,
    };
    this.#shaders.set(shader.id, entry);
    this.#dropPipelinesOf(shader.id);
    return entry;
  }

  #evictRenderPipelines(match: (key: string) => boolean): void {
    this.#pipelineLookups.clear();
    for (const key of this.#renderPipelines.keys()) {
      if (match(key)) this.#renderPipelines.delete(key);
    }
    for (const key of this.#pendingPipelines.keys()) {
      if (match(key)) this.#pendingPipelines.delete(key);
    }
    for (const key of this.#failedPipelineKeys) {
      if (match(key)) this.#failedPipelineKeys.delete(key);
    }
  }

  #clearRenderPipelines(): void {
    this.#pipelineLookups.clear();
    this.#renderPipelines.clear();
    this.#pendingPipelines.clear();
    this.#failedPipelineKeys.clear();
  }

  /**
   * Whether to keep showing the slot's previous frame because this one has draws missing. Frames
   * with holes flicker, a slightly longer look at a complete one does not.
   */
  #holdsIncompleteFrame(slot: ProcessGpuSlot): boolean {
    if (!this.#incompleteSlots.delete(slot.id)) {
      this.#heldSince.delete(slot.id);
      return false;
    }
    if (slot.lastPresentedTexId === 0) return false;
    const now = performance.now();
    const since = this.#heldSince.get(slot.id) ?? now;
    this.#heldSince.set(slot.id, since);
    return now - since < MAX_FRAME_HOLD_MS;
  }

  /** Whether a draw may be left out while its pipeline compiles, as the next frames repeat it. */
  #canMissDraws(resolved: ResolvedAttachments): boolean {
    if (this.#samples?.counting) return false;
    const steady = (tex: TextureEntry | null | undefined): boolean =>
      !tex || this.#targetHistory.isSteady(tex, this.#presentFrame);
    return resolved.colorTextures.every(steady) && steady(resolved.depthTexture);
  }

  #getDummyTextureView(
    device: GPUDevice,
    dimension: WgslTextureDimension,
    isDepth: boolean,
  ): GPUTextureView {
    const key = `${dimension}:${isDepth ? 'd' : 'c'}`;
    const cached = this.#dummyTextureViews.get(key);
    if (cached) {
      return cached;
    }

    const texDim: GPUTextureDimension =
      dimension === '1d' ? '1d' : dimension === '3d' ? '3d' : '2d';
    const depthOrArrayLayers = dimension === 'cube' || dimension === 'cube-array' ? 6 : 1;
    const format: GPUTextureFormat = isDepth ? 'depth32float' : 'rgba8unorm';
    const texture = device.createTexture({
      label: `wasmnx-dummy-tex-${key}`,
      size: { width: 1, height: 1, depthOrArrayLayers },
      dimension: texDim,
      format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const view = texture.createView({ dimension });
    this.#dummyExtraTextures.push(texture);
    this.#dummyTextureViews.set(key, view);
    return view;
  }

  #resolveCompatibleFragmentModule(
    device: GPUDevice,
    vs: ShaderEntry,
    fs: ShaderEntry,
    colorFormats: ReadonlyArray<GPUTextureFormat | null>,
  ): ShaderSource {
    const collisions = computeStageBindingCollisions(vs, fs);
    const hasCollisions = collisions.group0.size > 0 || collisions.group1.size > 0;
    const intLocations = new Map<number, 'u32' | 'i32'>();
    for (const out of fs.stageOutputs) {
      const format = colorFormats[out.location];
      if (!format || !/\bf32\b/.test(out.wgslType)) continue;
      if (format.endsWith('uint')) intLocations.set(out.location, 'u32');
      else if (format.endsWith('sint')) intLocations.set(out.location, 'i32');
    }
    if (!hasCollisions && intLocations.size === 0) {
      return fs;
    }
    const g0Key = Array.from(collisions.group0).sort((a, b) => a - b).join(',');
    const g1Key = Array.from(collisions.group1).sort((a, b) => a - b).join(',');
    const intKey = Array.from(intLocations, ([loc, t]) => `${loc}${t}`).join(',');
    const patchKey = `fs-col:${g0Key}|${g1Key}|int:${intKey}`;
    const cached = fs.patchedVariants.get(patchKey);
    if (cached) {
      return cached;
    }
    let patchedWgsl = hasCollisions
      ? remapFragmentShaderCollisions(fs.wgsl, collisions.group0, collisions.group1)
      : fs.wgsl;
    if (intLocations.size > 0) {
      patchedWgsl =
        patchFragmentShaderForIntegerTargets(
          patchedWgsl,
          fs.returnStructName ?? 'ShaderOutput',
          intLocations,
        ) ?? patchedWgsl;
    }
    const patched = lazyShader(
      device,
      this.#slotLabel(
        `shader-${fs.id}-s1${hasCollisions ? `-remap-${g0Key}-${g1Key}` : ''}${intKey ? `-int-${intKey}` : ''}`,
      ),
      patchedWgsl,
    );
    fs.patchedVariants.set(patchKey, patched);
    return patched;
  }

  #createBindInfo(shaders: readonly ShaderEntry[]): PipelineBindInfo {
    const { group0, group1 } = this.#collectPipelineBindings(shaders);
    return {
      uid: this.#nextPipelineUid++,
      layout0: undefined,
      layout1: undefined,
      group0,
      group1,
      hasWritableStorage: group0.some((req) => req.kind === 'storage' && req.writable),
    };
  }

  #collectPipelineBindings(shaders: readonly ShaderEntry[]): {
    group0: MergedBinding[];
    group1: MergedBinding[];
  } {
    const vs = shaders.find((s) => s.stage === GpuShaderStage.Vertex);
    const fs = shaders.find((s) => s.stage === GpuShaderStage.Fragment);
    const collisions = computeStageBindingCollisions(vs, fs);

    const merged = new Map<string, MergedBinding>();
    for (const shader of shaders) {
      const isFs = shader.stage === GpuShaderStage.Fragment;
      for (const b of shader.bindings) {
        const gpuBinding =
          isFs && b.group === 0 && collisions.group0.has(b.binding)
            ? b.binding + FS_GROUP0_COLLISION_OFFSET
            : isFs && b.group === 1 && collisions.group1.has(b.binding)
              ? b.binding + FS_GROUP1_COLLISION_OFFSET
              : b.binding;
        const key = `${b.group}:${gpuBinding}`;
        const existing = merged.get(key);
        if (!existing) {
          merged.set(key, {
            ...b,
            binding: gpuBinding,
            guestBinding: b.binding,
            stages: [shader.stage],
          });
        } else {
          if (b.minBytes > existing.minBytes) {
            existing.minBytes = b.minBytes;
          }
          if (b.writable) {
            existing.writable = true;
          }
          if (!existing.stages.includes(shader.stage)) {
            existing.stages.push(shader.stage);
          }
        }
      }
    }

    const group0: MergedBinding[] = [];
    const group1: MergedBinding[] = [];
    for (const item of merged.values()) {
      if (item.group === 0) {
        group0.push(item);
      } else if (item.group === 1) {
        group1.push(item);
      }
    }
    group0.sort((a, b) => a.binding - b.binding);
    group1.sort((a, b) => a.binding - b.binding);
    return { group0, group1 };
  }

  #lookupBufferBinding(
    map: Map<number, BufferBinding>,
    stages: readonly GpuShaderStage[],
    slot: number,
    allowLegacyOffset3Fallback: boolean,
  ): BufferBinding | undefined {
    for (const stage of stages) {
      const b = map.get((stage << 8) | slot);
      if (b && this.#pools.has(b.poolId)) {
        return b;
      }
    }
    for (const [k, b] of map) {
      if ((k & 0xff) === slot && this.#pools.has(b.poolId)) {
        return b;
      }
    }
    if (allowLegacyOffset3Fallback && slot >= 3) {
      const legacySlot = slot - 3;
      for (const stage of stages) {
        const b = map.get((stage << 8) | legacySlot);
        if (b && this.#pools.has(b.poolId)) {
          return b;
        }
      }
      for (const [k, b] of map) {
        if ((k & 0xff) === legacySlot && this.#pools.has(b.poolId)) {
          return b;
        }
      }
    }
    return undefined;
  }

  #lookupTextureSamplerBinding(
    stages: readonly GpuShaderStage[],
    slot: number,
  ): TextureSamplerBinding | undefined {
    for (const stage of stages) {
      const b = this.#textureSamplers.get((stage << 8) | slot);
      if (b) {
        return b;
      }
    }
    for (const [k, b] of this.#textureSamplers) {
      if ((k & 0xff) === slot) {
        return b;
      }
    }
    return undefined;
  }

  #stageBufferSlice(
    device: GPUDevice,
    srcBuffer: GPUBuffer,
    srcPoolSize: number,
    srcOffset: number,
    copyRawBytes: number,
    requiredBytes: number,
  ): number {
    this.#endActiveRenderPass();
    const slotSize = Math.min(
      MAX_STAGING_SLICE_BYTES,
      alignUp256(Math.max(256, requiredBytes)),
    );

    if (!this.#uniformStagingBuffer || slotSize > this.#uniformStagingCapacity) {
      this.#flushEncoderBeforeQueueWrite(device);
      this.#uniformStagingBuffer?.destroy();
      this.#uniformStagingCapacity = Math.min(
        MAX_UNIFORM_STAGING_BYTES,
        Math.max(INITIAL_UNIFORM_STAGING_BYTES, slotSize * 2),
      );
      this.#uniformStagingCursor = 0;
      this.#uniformStagingBuffer = device.createBuffer({
        label: 'wasmnx-uniform-staging',
        size: this.#uniformStagingCapacity,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    } else if (this.#uniformStagingCursor + slotSize > this.#uniformStagingCapacity) {
      this.#flushEncoderBeforeQueueWrite(device);
      this.#uniformStagingCursor = 0;
    }

    const dstOffset = this.#uniformStagingCursor;
    this.#uniformStagingCursor += slotSize;

    const encoder = this.#activeEncoder;
    if (encoder) {
      if (typeof encoder.clearBuffer === 'function') {
        encoder.clearBuffer(this.#uniformStagingBuffer, dstOffset, slotSize);
      }
      const alignedSrc = srcOffset & ~3;
      const maxAvail = Math.max(0, srcPoolSize - alignedSrc);
      const copyLen = Math.min(alignUp4(copyRawBytes), maxAvail, slotSize) & ~3;
      if (copyLen > 0) {
        encoder.copyBufferToBuffer(
          srcBuffer,
          alignedSrc,
          this.#uniformStagingBuffer,
          dstOffset,
          copyLen,
        );
      }
      this.#encoderHasCommands = true;
    }

    return dstOffset;
  }

  #ensureCopyBufferScratch(device: GPUDevice, requiredBytes: number): GPUBuffer | null {
    const needed = alignUp4(Math.max(256, requiredBytes));
    if (this.#copyBufferScratch && this.#copyBufferScratchCapacity >= needed) {
      return this.#copyBufferScratch;
    }
    if (this.#copyBufferScratch) {
      this.#deferredDestroyBuffers.push(this.#copyBufferScratch);
    }
    const nextCap = Math.max(needed, this.#copyBufferScratchCapacity * 2, 65536);
    this.#copyBufferScratch = device.createBuffer({
      label: 'wasmnx-copy-buffer-scratch',
      size: nextCap,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.#copyBufferScratchCapacity = nextCap;
    return this.#copyBufferScratch;
  }

  #ensureRwStorageScratch(device: GPUDevice, slotKey: number, requiredBytes: number): GPUBuffer {
    const needed = alignUp256(Math.max(256, requiredBytes));
    const existing = this.#rwStorageScratch.get(slotKey);
    if (existing && existing.capacity >= needed) {
      return existing.buffer;
    }
    if (existing) {
      this.#deferredDestroyBuffers.push(existing.buffer);
    }
    const nextCap = Math.min(
      MAX_STAGING_SLICE_BYTES,
      Math.max(needed, existing ? existing.capacity * 2 : 65536),
    );
    const buffer = device.createBuffer({
      label: `wasmnx-rw-storage-scratch-${slotKey}`,
      size: nextCap,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.#rwStorageScratch.set(slotKey, { buffer, capacity: nextCap });
    return buffer;
  }

  #flushRwWritebacks(writebacks: readonly RwStorageWriteback[]): void {
    if (writebacks.length === 0) {
      return;
    }
    this.#endActiveRenderPass();
    const enc = this.#activeEncoder;
    if (!enc) {
      return;
    }
    for (const wb of writebacks) {
      enc.copyBufferToBuffer(wb.scratch, 0, wb.dstBuf, wb.dstOffset, wb.size);
      this.#encoderHasCommands = true;
    }
  }

  #createSamplingView(tex: {
    texture: GPUTexture;
    target: GpuTextureTarget;
    isDepth: boolean;
    isStencil: boolean;
    levels: number;
    highestUploadedMip: number;
  }): GPUTextureView {
    const viewDimension: GPUTextureViewDimension = textureTargetToViewDimension(tex.target);
    const desc: GPUTextureViewDescriptor = {
      dimension: viewDimension,
      baseMipLevel: 0,
      mipLevelCount: Math.max(1, Math.min(tex.highestUploadedMip + 1, tex.levels)),
    };
    if (viewDimension === 'cube') {
      desc.arrayLayerCount = 6;
    }
    if (tex.isDepth && tex.isStencil) {
      desc.aspect = 'depth-only';
    }
    return tex.texture.createView(desc);
  }

  #recordMipPopulated(tex: TextureEntry, mipLevel: number): void {
    tex.colorWriteGen += 1;
    if (mipLevel > tex.highestUploadedMip && mipLevel < tex.levels) {
      tex.highestUploadedMip = mipLevel;
      tex.view = this.#createSamplingView(tex);
      tex.view2dArray = null;
      tex.viewCubeArray = null;
      tex.feedbackCopyView = null;
      tex.feedbackCopyView2dArray = null;
      this.#bindGroupCache.clear();
    }
  }

  #prepareFeedbackTextureView(
    device: GPUDevice,
    tex: TextureEntry,
    as2dArray: boolean,
    copiedThisDraw: Set<number>,
  ): GPUTextureView | null {
    if (!copiedThisDraw.has(tex.id)) {
      this.#flushPendingClears(device);
      this.#endActiveRenderPass();
      const encoder = this.#activeEncoder;
      if (!encoder || typeof encoder.copyTextureToTexture !== 'function') {
        return null;
      }
      if (!tex.feedbackCopy) {
        tex.feedbackCopy = device.createTexture({
          label: this.#slotLabel(`tex-${tex.id}-feedback`),
          size: { width: tex.width, height: tex.height, depthOrArrayLayers: tex.layers },
          mipLevelCount: tex.levels,
          dimension: '2d',
          format: tex.webgpuFormat,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        tex.feedbackCopyView = null;
        tex.feedbackCopyView2dArray = null;
      }
      const maxMip = Math.min(tex.highestUploadedMip, tex.levels - 1);
      for (let mip = 0; mip <= maxMip; mip += 1) {
        const mipW = Math.max(1, tex.width >> mip);
        const mipH = Math.max(1, tex.height >> mip);
        encoder.copyTextureToTexture(
          { texture: tex.texture, mipLevel: mip, origin: { x: 0, y: 0, z: 0 } },
          { texture: tex.feedbackCopy, mipLevel: mip, origin: { x: 0, y: 0, z: 0 } },
          { width: mipW, height: mipH, depthOrArrayLayers: tex.layers },
        );
      }
      this.#encoderHasCommands = true;
      copiedThisDraw.add(tex.id);
    }

    if (!tex.feedbackCopy) {
      return null;
    }

    if (as2dArray) {
      if (!tex.feedbackCopyView2dArray) {
        tex.feedbackCopyView2dArray = tex.feedbackCopy.createView({
          dimension: '2d-array',
          baseMipLevel: 0,
          mipLevelCount: Math.max(1, Math.min(tex.highestUploadedMip + 1, tex.levels)),
          arrayLayerCount: Math.max(1, tex.layers),
          aspect: tex.isDepth && tex.isStencil ? 'depth-only' : undefined,
        });
      }
      return tex.feedbackCopyView2dArray;
    }

    if (!tex.feedbackCopyView) {
      tex.feedbackCopyView = this.#createSamplingView({
        texture: tex.feedbackCopy,
        target: tex.target,
        isDepth: tex.isDepth,
        isStencil: tex.isStencil,
        levels: tex.levels,
        highestUploadedMip: tex.highestUploadedMip,
      });
    }
    return tex.feedbackCopyView;
  }

  #ensureDepthResolvePipeline(device: GPUDevice): GPURenderPipeline | null {
    if (this.#depthResolvePipeline) {
      return this.#depthResolvePipeline;
    }
    if (!this.#depthResolveModule) {
      this.#depthResolveModule = device.createShaderModule({
        label: 'wasmnx-depth-to-color-resolve',
        code: `
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(pos[vid], 0.0, 1.0);
}

@group(0) @binding(0) var src_depth: texture_depth_2d;

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(src_depth, 0));
  let coord = clamp(vec2<i32>(frag_pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  let d = textureLoad(src_depth, coord, 0);
  return vec4<f32>(d, d, d, 1.0);
}
`,
      });
    }
    this.#depthResolvePipeline = device.createRenderPipeline({
      label: `wasmnx-depth-to-color-${DEPTH_COPY_FORMAT}`,
      layout: 'auto',
      vertex: {
        module: this.#depthResolveModule,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: this.#depthResolveModule,
        entryPoint: 'fs_main',
        targets: [{ format: DEPTH_COPY_FORMAT }],
      },
      primitive: { topology: 'triangle-list' },
    });
    return this.#depthResolvePipeline;
  }

  #prepareDepthAsColorView(
    device: GPUDevice,
    tex: TextureEntry,
    as2dArray: boolean,
    resolvedThisDraw: Set<number>,
  ): GPUTextureView | null {
    const needsResolve =
      !resolvedThisDraw.has(tex.id) &&
      (!tex.depthColorResolveTex || tex.depthColorResolvedGen !== tex.depthWriteGen);

    if (needsResolve) {
      this.#flushPendingClears(device);
      this.#endActiveRenderPass();
      const encoder = this.#activeEncoder;
      const pipeline = this.#ensureDepthResolvePipeline(device);
      if (!encoder || !pipeline) {
        return null;
      }

      if (!tex.depthColorResolveTex) {
        tex.depthColorResolveTex = device.createTexture({
          label: this.#slotLabel(`tex-${tex.id}-depth-color`),
          size: { width: tex.width, height: tex.height, depthOrArrayLayers: 1 },
          mipLevelCount: 1,
          dimension: '2d',
          format: DEPTH_COPY_FORMAT,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        tex.depthColorResolveView = tex.depthColorResolveTex.createView({
          dimension: '2d',
          baseMipLevel: 0,
          mipLevelCount: 1,
        });
        tex.depthColorResolveView2dArray = null;
      }

      const srcDepthView = tex.texture.createView({
        dimension: '2d',
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
        aspect: tex.isStencil ? 'depth-only' : undefined,
      });
      const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: srcDepthView }],
      });
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: tex.depthColorResolveView!,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 1, a: 1 },
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
      this.#encoderHasCommands = true;
      tex.depthColorResolvedGen = tex.depthWriteGen;
      resolvedThisDraw.add(tex.id);
    }

    if (!tex.depthColorResolveTex) {
      return null;
    }
    if (as2dArray) {
      if (!tex.depthColorResolveView2dArray) {
        tex.depthColorResolveView2dArray = tex.depthColorResolveTex.createView({
          dimension: '2d-array',
          baseMipLevel: 0,
          mipLevelCount: 1,
          arrayLayerCount: 1,
        });
      }
      return tex.depthColorResolveView2dArray;
    }
    return tex.depthColorResolveView;
  }

  /** A float texture holding the integer bits of `tex`, or null when it cannot have that dimension. */
  #prepareIntegerAsFloatView(
    device: GPUDevice,
    tex: TextureEntry,
    dimension: WgslTextureDimension,
  ): GPUTextureView | null {
    const layers = tex.texture.depthOrArrayLayers;
    if (dimension === '1d' || dimension === '3d') return null;
    if (dimension.startsWith('cube') && layers < 6) return null;
    this.#integerResolver ??= new IntegerTextureResolver(device);
    const copy = (tex.integerCopy ??= {
      texture: this.#integerResolver.createTarget(tex.texture),
      gen: 0,
      views: new Map(),
    });
    if (copy.gen !== tex.colorWriteGen) {
      this.#flushPendingClears(device);
      this.#endActiveRenderPass();
      if (!this.#activeEncoder) return null;
      this.#integerResolver.resolve(this.#activeEncoder, tex.texture, copy.texture);
      copy.gen = tex.colorWriteGen;
      this.#encoderHasCommands = true;
    }
    const { texture, views } = copy;
    let view = views.get(dimension);
    if (!view) {
      const layerCounts: Partial<Record<WgslTextureDimension, number>> = {
        '2d': 1,
        cube: 6,
        'cube-array': Math.floor(layers / 6) * 6,
      };
      view = texture.createView({ dimension, arrayLayerCount: layerCounts[dimension] ?? layers });
      views.set(dimension, view);
    }
    return view;
  }

  /** Fills #group0 and #group1 for the next draw or dispatch, and returns the copies owed after it. */
  #preparePipelineResources(
    device: GPUDevice,
    bind: PipelineBindInfo,
    isGraphicsDraw: boolean,
  ): readonly RwStorageWriteback[] {
    const draft0 = this.#group0;
    draft0.reset(bind.uid, 0);
    const touched = this.#touchedRanges;
    let touchedCount = 0;

    // Uniform and read-only storage buffers first. Writable storage has to know about them.
    const group0 = bind.group0;
    for (let i = 0; i < group0.length; i += 1) {
      const req = group0[i]!;
      if (req.kind === 'uniform') {
        const minBytes = alignUp16(Math.max(16, req.minBytes));
        const binding = this.#lookupBufferBinding(this.#uniformBuffers, req.stages, uniformBank(req.guestBinding), true);
        const pool = binding ? this.#pools.get(binding.poolId) : undefined;
        const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
        if (!binding || !pool || !poolBuf || binding.offset >= pool.allocatedSize) {
          if (this.#dummyUniformBuffer) {
            const size = Math.min(DUMMY_UNIFORM_BYTES, minBytes);
            draft0.addBuffer(BindKind.DummyUniform, req.binding, 0, this.#dummyUniformBuffer, 0, size);
          }
          continue;
        }

        const avail = pool.allocatedSize - binding.offset;
        const rawSize = binding.size > 0 ? Math.min(binding.size, avail) : avail;
        const desiredSize = Math.min(
          MAX_UNIFORM_BINDING_BYTES,
          Math.max(alignUp16(rawSize), minBytes),
        );
        touched[touchedCount] = binding.poolId;
        touched[touchedCount + 1] = binding.offset;
        touched[touchedCount + 2] = binding.offset + Math.max(rawSize, desiredSize);
        touchedCount += 3;

        if ((binding.offset & 255) === 0 && desiredSize <= avail + pool.uniformTail) {
          draft0.addBuffer(BindKind.Uniform, req.binding, pool.uid, poolBuf, binding.offset, desiredSize);
        } else {
          const stagedOff = this.#stageBufferSlice(
            device,
            poolBuf,
            pool.allocatedSize,
            binding.offset,
            rawSize,
            desiredSize,
          );
          draft0.addBuffer(
            BindKind.StagedUniform, req.binding, 0, this.#uniformStagingBuffer!, stagedOff, desiredSize,
          );
          draft0.cacheable = false;
        }
      } else if (req.kind === 'storage') {
        if (req.writable) continue;
        const minBytes = alignUp4(Math.max(16, req.minBytes));
        const slot = req.guestBinding >= 16 ? req.guestBinding - 16 : req.guestBinding;
        const binding = this.#lookupBufferBinding(this.#storageBuffers, req.stages, slot, false);
        const pool = binding ? this.#pools.get(binding.poolId) : undefined;
        const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
        if (!binding || !pool || !poolBuf || binding.offset >= pool.allocatedSize) {
          if (this.#dummyUniformBuffer) {
            const size = Math.min(DUMMY_UNIFORM_BYTES, minBytes);
            draft0.addBuffer(BindKind.DummyStorage, req.binding, 0, this.#dummyUniformBuffer, 0, size);
          }
          continue;
        }

        const avail = pool.allocatedSize - binding.offset;
        const rawSize = binding.size > 0 ? Math.min(binding.size, avail) : avail;
        const desiredSize = Math.min(
          this.#maxStorageBufferBindingSize,
          Math.max(alignUp4(rawSize), minBytes),
        );
        touched[touchedCount] = binding.poolId;
        touched[touchedCount + 1] = binding.offset;
        touched[touchedCount + 2] = binding.offset + Math.max(rawSize, desiredSize);
        touchedCount += 3;

        if ((binding.offset & 255) === 0 && desiredSize <= avail) {
          draft0.addBuffer(BindKind.Storage, req.binding, pool.uid, poolBuf, binding.offset, desiredSize);
        } else {
          const clampedStageSize = Math.min(desiredSize, MAX_STAGING_SLICE_BYTES);
          const stagedOff = this.#stageBufferSlice(
            device,
            poolBuf,
            pool.allocatedSize,
            binding.offset,
            rawSize,
            clampedStageSize,
          );
          draft0.addBuffer(
            BindKind.StagedStorage, req.binding, 0, this.#uniformStagingBuffer!, stagedOff, clampedStageSize,
          );
          draft0.cacheable = false;
        }
      }
    }

    const writebacks = bind.hasWritableStorage
      ? this.#prepareWritableStorage(device, group0, isGraphicsDraw)
      : this.#noWritebacks;
    for (let i = 0; i < touchedCount; i += 3) {
      this.#markPoolRangeTouched(touched[i]!, touched[i + 1]!, touched[i + 2]!);
    }
    this.#prepareTextureBindings(device, bind, isGraphicsDraw);
    return writebacks;
  }

  /**
   * Binds writable storage, bouncing through dedicated per-slot RW scratch buffers whenever it is
   * unaligned, oversized, unbound, or aliases a buffer this draw also binds read-only.
   */
  #prepareWritableStorage(
    device: GPUDevice,
    group0: readonly MergedBinding[],
    isGraphicsDraw: boolean,
  ): RwStorageWriteback[] {
    const draft0 = this.#group0;
    const readOnlyBuffers = new Set<unknown>(draft0.resources.slice(0, draft0.count));
    if (isGraphicsDraw) {
      for (const vb of this.#vertexBuffers.values()) {
        readOnlyBuffers.add(this.#pools.get(vb.poolId)?.buffer);
      }
      if (this.#indexBuffer) {
        readOnlyBuffers.add(this.#pools.get(this.#indexBuffer.poolId)?.buffer);
      }
    }
    const rwWritebacks: RwStorageWriteback[] = [];
    const touchedPoolRanges: Array<{ poolId: number; start: number; end: number }> = [];

    for (const req of group0) {
      if (req.kind !== 'storage' || !req.writable) continue;
      const minBytes = alignUp4(Math.max(16, req.minBytes));
      const slot = req.guestBinding >= 16 ? req.guestBinding - 16 : req.guestBinding;
      const binding = this.#lookupBufferBinding(this.#storageBuffers, req.stages, slot, false);
      const pool = binding ? this.#pools.get(binding.poolId) : undefined;
      const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
      if (!binding || !pool || !poolBuf || binding.offset >= pool.allocatedSize) {
        const size = Math.min(DUMMY_UNIFORM_BYTES, alignUp4(Math.max(256, minBytes)));
        const dummyRw = this.#ensureRwStorageScratch(device, req.binding, size);
        draft0.addBuffer(BindKind.DummyRwStorage, req.binding, 0, dummyRw, 0, size);
        draft0.cacheable = false;
        continue;
      }

      const avail = pool.allocatedSize - binding.offset;
      const rawSize = binding.size > 0 ? Math.min(binding.size, avail) : avail;
      const desiredSize = Math.min(
        this.#maxStorageBufferBindingSize,
        Math.max(alignUp4(rawSize), minBytes),
      );
      touchedPoolRanges.push({
        poolId: binding.poolId,
        start: binding.offset,
        end: binding.offset + Math.max(rawSize, desiredSize),
      });
      this.#repackCache.invalidateRange(
        pool.uid,
        binding.offset & ~3,
        binding.offset + Math.max(rawSize, desiredSize),
      );
      const canBindDirect =
        (binding.offset & 255) === 0 && desiredSize <= avail && !readOnlyBuffers.has(poolBuf);

      if (canBindDirect) {
        draft0.addBuffer(BindKind.RwStorage, req.binding, pool.uid, poolBuf, binding.offset, desiredSize);
      } else {
        const clampedSize = Math.min(desiredSize, MAX_STAGING_SLICE_BYTES);
        const scratch = this.#ensureRwStorageScratch(device, req.binding, clampedSize);
        this.#endActiveRenderPass();
        const encoder = this.#activeEncoder;
        const alignedOff = binding.offset & ~3;
        const copyLen = Math.min(alignUp4(rawSize), pool.allocatedSize - alignedOff, clampedSize) & ~3;
        if (encoder) {
          if (copyLen < clampedSize && typeof encoder.clearBuffer === 'function') {
            encoder.clearBuffer(scratch, 0, clampedSize);
          }
          if (copyLen > 0) {
            encoder.copyBufferToBuffer(poolBuf, alignedOff, scratch, 0, copyLen);
          }
          this.#encoderHasCommands = true;
        }
        if (copyLen > 0) {
          rwWritebacks.push({
            scratch,
            dstBuf: poolBuf,
            dstOffset: alignedOff,
            size: copyLen,
          });
        }
        draft0.addBuffer(BindKind.ScratchRwStorage, req.binding, 0, scratch, 0, clampedSize);
        draft0.cacheable = false;
      }
    }

    for (const r of touchedPoolRanges) {
      this.#markPoolRangeTouched(r.poolId, r.start, r.end);
    }
    return rwWritebacks;
  }

  #prepareTextureBindings(device: GPUDevice, bind: PipelineBindInfo, isGraphicsDraw: boolean): void {
    const draft1 = this.#group1;
    draft1.reset(bind.uid, 1);
    const group1 = bind.group1;
    if (group1.length === 0) return;

    let colorAttachments: ReadonlyArray<TextureEntry | null> | null = null;
    let activeDepthAttachmentId = 0;
    let copiedFeedbackTexIds: Set<number> | null = null;
    let resolvedDepthTexIds: Set<number> | null = null;

    if (isGraphicsDraw) {
      const resolved = this.#resolveActiveAttachments();
      colorAttachments = resolved.colorTextures;
      if (
        resolved.depthTexture &&
        resolved.depthTexture.width === resolved.width &&
        resolved.depthTexture.height === resolved.height
      ) {
        activeDepthAttachmentId = resolved.depthTexture.id;
      }
    }

    for (let i = 0; i < group1.length; i += 1) {
      const req = group1[i]!;
      const slot = req.guestBinding >> 1;
      const binding = this.#lookupTextureSamplerBinding(req.stages, slot);

      if (req.kind === 'texture') {
        const reqDim = req.textureDimension ?? '2d';
        const reqDepth = Boolean(req.isDepthTexture);
        const tex = binding ? this.#textures.get(binding.texId) : undefined;
        const isUnfilterableFloat32 =
          tex !== undefined &&
          !this.#supportsFloat32Filterable &&
          !req.filtersInShader &&
          isFloat32Format(tex.webgpuFormat);
        const texDim = tex ? textureTargetToViewDimension(tex.target) : null;
        const canReinterpretAs2dArray =
          tex !== undefined && reqDim === '2d-array' && texDim === '2d';
        const canReinterpretAsCubeArray =
          tex !== undefined && reqDim === 'cube-array' && texDim === 'cube';
        const isDepthSampledAsColor =
          tex !== undefined &&
          tex.isDepth &&
          !reqDepth &&
          tex.target === GpuTextureTarget.Tex2D &&
          (reqDim === '2d' || reqDim === '2d-array');
        // A shader that only loads texels can read the depth texture without a colour copy of it
        const readsDepthDirectly =
          isDepthSampledAsColor && req.filtersInShader === true && activeDepthAttachmentId !== tex?.id;
        const texCompatible =
          tex !== undefined &&
          (tex.isDepth === reqDepth || readsDepthDirectly) &&
          !isUnfilterableFloat32 &&
          (texDim === reqDim || canReinterpretAs2dArray || canReinterpretAsCubeArray);

        if (tex && !req.isIntegerTexture && !reqDepth && IntegerTextureResolver.handles(tex.texture)) {
          const floatView = this.#supportsFloat32Filterable
            ? this.#prepareIntegerAsFloatView(device, tex, reqDim)
            : null;
          if (floatView) {
            draft1.addResource(BindKind.IntegerAsFloat, req.binding, tex.id, floatView);
          } else {
            const dummyView = this.#getDummyTextureView(device, reqDim, false);
            draft1.addResource(BindKind.DummyTexture, req.binding, dummyTextureId(reqDim, false), dummyView);
          }
        } else if (isDepthSampledAsColor && !readsDepthDirectly && tex) {
          const canReadCopy = this.#supportsFloat32Filterable || req.filtersInShader === true;
          const resolvedView = canReadCopy
            ? this.#prepareDepthAsColorView(
                device,
                tex,
                canReinterpretAs2dArray,
                resolvedDepthTexIds ?? (resolvedDepthTexIds = new Set()),
              )
            : null;
          if (resolvedView) {
            const kind = canReinterpretAs2dArray ? BindKind.DepthAsColor2dArray : BindKind.DepthAsColor;
            draft1.addResource(kind, req.binding, tex.id, resolvedView);
          } else {
            const dummyView = this.#getDummyTextureView(device, reqDim, false);
            draft1.addResource(BindKind.DummyTexture, req.binding, dummyTextureId(reqDim, false), dummyView);
            draft1.cacheable = false;
          }
        } else if (texCompatible && tex) {
          const isColorFeedback =
            colorAttachments !== null && isAttached(colorAttachments, tex.id);
          const isDepthFeedback =
            activeDepthAttachmentId !== 0 && activeDepthAttachmentId === tex.id;

          if (isColorFeedback) {
            const fbView = this.#prepareFeedbackTextureView(
              device,
              tex,
              canReinterpretAs2dArray,
              copiedFeedbackTexIds ?? (copiedFeedbackTexIds = new Set()),
            );
            if (fbView) {
              const kind = canReinterpretAs2dArray ? BindKind.Feedback2dArray : BindKind.Feedback;
              draft1.addResource(kind, req.binding, tex.id, fbView);
            } else {
              const dummyView = this.#getDummyTextureView(device, reqDim, reqDepth);
              draft1.addResource(BindKind.DummyTexture, req.binding, dummyTextureId(reqDim, reqDepth), dummyView);
              draft1.cacheable = false;
            }
          } else if (isDepthFeedback) {
            if (!tex.isStencil) {
              const fbView = this.#prepareFeedbackTextureView(
                device,
                tex,
                canReinterpretAs2dArray,
                copiedFeedbackTexIds ?? (copiedFeedbackTexIds = new Set()),
              );
              if (fbView) {
                const kind = canReinterpretAs2dArray ? BindKind.Feedback2dArray : BindKind.Feedback;
                draft1.addResource(kind, req.binding, tex.id, fbView);
              } else {
                const dummyView = this.#getDummyTextureView(device, reqDim, true);
                draft1.addResource(BindKind.DummyTexture, req.binding, dummyTextureId(reqDim, true), dummyView);
                draft1.cacheable = false;
              }
            } else {
              const dummyView = this.#getDummyTextureView(device, reqDim, true);
              draft1.addResource(BindKind.DummyTexture, req.binding, dummyTextureId(reqDim, true), dummyView);
            }
          } else {
            this.#fillEmptyAstcParts(device, tex);
            let view = tex.view;
            let kind: BindKind = BindKind.Texture;
            if (canReinterpretAs2dArray) {
              if (!tex.view2dArray) {
                tex.view2dArray = tex.texture.createView({
                  dimension: '2d-array',
                  baseMipLevel: 0,
                  mipLevelCount: Math.max(1, Math.min(tex.highestUploadedMip + 1, tex.levels)),
                  arrayLayerCount: Math.max(1, tex.layers),
                  aspect: tex.isDepth && tex.isStencil ? 'depth-only' : undefined,
                });
              }
              view = tex.view2dArray;
              kind = BindKind.Texture2dArray;
            } else if (canReinterpretAsCubeArray) {
              if (!tex.viewCubeArray) {
                tex.viewCubeArray = tex.texture.createView({
                  dimension: 'cube-array',
                  baseMipLevel: 0,
                  mipLevelCount: Math.max(1, Math.min(tex.highestUploadedMip + 1, tex.levels)),
                  arrayLayerCount: Math.max(6, Math.floor(tex.layers / 6) * 6),
                });
              }
              view = tex.viewCubeArray;
              kind = BindKind.TextureCubeArray;
            }
            draft1.addResource(kind, req.binding, tex.id, view);
          }
        } else {
          const dummyView = this.#getDummyTextureView(device, reqDim, reqDepth);
          draft1.addResource(BindKind.DummyTexture, req.binding, dummyTextureId(reqDim, reqDepth), dummyView);
        }
      } else if (req.kind === 'sampler-comparison') {
        const sampEntry = binding ? this.#samplers.get(binding.samplerId) : undefined;
        if (sampEntry && sampEntry.isComparison) {
          draft1.addResource(BindKind.ComparisonSampler, req.binding, sampEntry.uid, sampEntry.sampler);
        } else if (this.#dummyComparisonSampler) {
          draft1.addResource(BindKind.DummyComparisonSampler, req.binding, 0, this.#dummyComparisonSampler);
        }
      } else if (req.kind === 'sampler') {
        const sampEntry = binding ? this.#samplers.get(binding.samplerId) : undefined;
        if (sampEntry && !sampEntry.isComparison) {
          draft1.addResource(BindKind.Sampler, req.binding, sampEntry.uid, sampEntry.sampler);
        } else if (this.#defaultSampler) {
          draft1.addResource(BindKind.DummySampler, req.binding, 0, this.#defaultSampler);
        }
      }
    }
  }

  /** Bind group for the draft, or null when the pipeline's auto layout has no such group. */
  #resolveBindGroup(
    device: GPUDevice,
    pipeline: GPURenderPipeline | GPUComputePipeline,
    bind: PipelineBindInfo,
    index: 0 | 1,
  ): GPUBindGroup | null {
    const draft = index === 0 ? this.#group0 : this.#group1;
    if (draft.count === 0) return null;
    if (draft.cacheable) {
      const cached = this.#bindGroupCache.get(draft);
      if (cached) return cached;
    }
    let layout = index === 0 ? bind.layout0 : bind.layout1;
    try {
      if (layout === undefined) {
        layout = pipeline.getBindGroupLayout(index);
        if (index === 0) bind.layout0 = layout;
        else bind.layout1 = layout;
      }
      if (layout === null) return null;
      const group = device.createBindGroup({ layout, entries: draft.createEntries() });
      if (draft.cacheable) this.#bindGroupCache.set(draft, group);
      return group;
    } catch {
      if (layout === undefined) {
        if (index === 0) bind.layout0 = null;
        else bind.layout1 = null;
      }
      return null;
    }
  }

  #bindDrawResources(device: GPUDevice, pass: GPURenderPassEncoder, rp: RenderPipelineEntry): void {
    if (this.#boundPipeline !== rp) {
      pass.setPipeline(rp.pipeline);
      this.#boundPipeline = rp;
    }
    const { stencil, stencilRef } = this.#pipelineState;
    if (stencil !== 0 && stencilRef !== this.#boundStencilRef) {
      pass.setStencilReference(stencilRef);
      this.#boundStencilRef = stencilRef;
    }
    const group0 = this.#resolveBindGroup(device, rp.pipeline, rp.bind, 0);
    if (group0 && group0 !== this.#boundGroup0) {
      pass.setBindGroup(0, group0);
      this.#boundGroup0 = group0;
    }
    const group1 = this.#resolveBindGroup(device, rp.pipeline, rp.bind, 1);
    if (group1 && group1 !== this.#boundGroup1) {
      pass.setBindGroup(1, group1);
      this.#boundGroup1 = group1;
    }
  }

  #ensureVertexScratchBuffer(device: GPUDevice, gpuSlot: number, requiredBytes: number): GPUBuffer {
    const need = Math.min(
      this.#maxBufferSize,
      Math.max(256, alignUp4(requiredBytes)),
    );
    const existing = this.#vertexScratchBuffers.get(gpuSlot);
    if (existing && existing.capacity >= need) {
      return existing.buffer;
    }
    if (existing) {
      this.#deferredDestroyBuffers.push(existing.buffer);
    }
    let cap = 1024;
    while (cap < need && cap < this.#maxBufferSize) {
      cap = Math.min(this.#maxBufferSize, cap * 2);
    }
    const buffer = device.createBuffer({
      label: `wasmnx-vb-scratch-${gpuSlot}`,
      size: cap,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.#vertexScratchBuffers.set(gpuSlot, { buffer, capacity: cap });
    return buffer;
  }

  #stageComputeUniform(
    device: GPUDevice,
    bytes: Uint8Array<ArrayBuffer>,
    reserveSlots = 1,
  ): { buffer: GPUBuffer; offset: number } | null {
    const slotSize = Math.max(256, alignUp256(bytes.byteLength));
    const reserveBytes = slotSize * Math.max(1, reserveSlots);
    if (!this.#uniformStagingBuffer || this.#uniformStagingCapacity < reserveBytes) {
      if (this.#uniformStagingBuffer) {
        this.#deferredDestroyBuffers.push(this.#uniformStagingBuffer);
      }
      this.#uniformStagingCapacity = Math.max(INITIAL_UNIFORM_STAGING_BYTES, reserveBytes);
      this.#uniformStagingCursor = 0;
      this.#uniformStagingBuffer = device.createBuffer({
        label: 'wasmnx-uniform-staging',
        size: this.#uniformStagingCapacity,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    } else if (this.#uniformStagingCursor + reserveBytes > this.#uniformStagingCapacity) {
      this.#flushEncoderBeforeQueueWrite(device);
      this.#uniformStagingCursor = 0;
    }
    const offset = this.#uniformStagingCursor;
    this.#uniformStagingCursor += slotSize;
    device.queue.writeBuffer(this.#uniformStagingBuffer, offset, bytes);
    return { buffer: this.#uniformStagingBuffer, offset };
  }

  #ensureIndexScratchBuffer(device: GPUDevice, requiredBytes: number): GPUBuffer {
    const need = Math.min(this.#maxBufferSize, Math.max(256, alignUp4(requiredBytes)));
    if (this.#indexScratchBuffer && this.#indexScratchCapacity >= need) {
      return this.#indexScratchBuffer;
    }
    if (this.#indexScratchBuffer) {
      this.#deferredDestroyBuffers.push(this.#indexScratchBuffer);
    }
    let cap = 1024;
    while (cap < need && cap < this.#maxBufferSize) {
      cap = Math.min(this.#maxBufferSize, cap * 2);
    }
    this.#indexScratchBuffer = device.createBuffer({
      label: 'wasmnx-index-u8-scratch',
      size: cap,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.#indexScratchCapacity = cap;
    return this.#indexScratchBuffer;
  }

  #ensureU8IndexExpandPipeline(device: GPUDevice): GPUComputePipeline | null {
    if (this.#u8IndexExpandPipeline) {
      return this.#u8IndexExpandPipeline;
    }
    if (typeof device.createComputePipeline !== 'function') {
      return null;
    }
    const mod = device.createShaderModule({
      label: 'wasmnx-index-u8-expand',
      code: /* wgsl */ `
struct U8IndexParams {
  src_byte_offset: u32,
  count: u32,
  is_strip: u32,
  src_avail_bytes: u32,
};
@group(0) @binding(0) var<uniform> params: U8IndexParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn load_u8(index_pos: u32) -> u32 {
  if (index_pos >= params.count) {
    return 0u;
  }
  let byte_idx = params.src_byte_offset + index_pos;
  if (byte_idx >= params.src_avail_bytes) {
    return 0u;
  }
  let word = src_buf[byte_idx >> 2u];
  let shift = (byte_idx & 3u) * 8u;
  let v = (word >> shift) & 0xFFu;
  if (params.is_strip != 0u && v == 0xFFu) {
    return 0xFFFFu;
  }
  return v;
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = gid.x;
  let i0 = pair_idx * 2u;
  if (i0 >= params.count) {
    return;
  }
  let lo = load_u8(i0);
  let hi = load_u8(i0 + 1u);
  dst_buf[pair_idx] = lo | (hi << 16u);
}
`,
    });
    this.#u8IndexExpandPipeline = device.createComputePipeline({
      label: 'wasmnx-index-u8-expand-pipe',
      layout: 'auto',
      compute: { module: mod, entryPoint: 'cs_main' },
    });
    return this.#u8IndexExpandPipeline;
  }

  #expandUint8IndexBuffer(
    device: GPUDevice,
    pool: PoolEntry,
    poolBuf: GPUBuffer,
    rawTotalOffset: number,
    count: number,
    webgpuTopo: GPUPrimitiveTopology,
  ): { buffer: GPUBuffer; offset: number; size: number } | null {
    const pipe = this.#ensureU8IndexExpandPipeline(device);
    if (!pipe) {
      return null;
    }
    this.#endActiveRenderPass();
    const dstWords = Math.ceil(count / 2);
    const dstBytes = Math.min(this.#maxBufferSize, alignUp4(Math.max(4, dstWords * 4)));
    const scratch = this.#ensureIndexScratchBuffer(device, dstBytes);
    const storageBase = rawTotalOffset & ~255;
    const srcRelBytes = rawTotalOffset - storageBase;
    const availFromBase = Math.max(0, pool.allocatedSize - storageBase);
    const srcSpan = alignUp4(
      Math.min(
        availFromBase,
        this.#maxStorageBufferBindingSize,
        Math.max(4, srcRelBytes + count),
      ),
    );
    if (srcSpan < 4) {
      return null;
    }
    const isStrip = webgpuTopo === 'line-strip' || webgpuTopo === 'triangle-strip' ? 1 : 0;
    this.#u8IndexExpandParamsScratch[0] = srcRelBytes >>> 0;
    this.#u8IndexExpandParamsScratch[1] = count >>> 0;
    this.#u8IndexExpandParamsScratch[2] = isStrip >>> 0;
    this.#u8IndexExpandParamsScratch[3] = Math.min(srcSpan, availFromBase) >>> 0;
    const staged = this.#stageComputeUniform(
      device,
      new Uint8Array(this.#u8IndexExpandParamsScratch.buffer, 0, 16),
    );
    const encoder = this.#activeEncoder;
    if (!staged || !encoder || typeof encoder.beginComputePass !== 'function') {
      return null;
    }
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: staged.buffer, offset: staged.offset, size: 16 } },
        { binding: 1, resource: { buffer: poolBuf, offset: storageBase, size: srcSpan } },
        { binding: 2, resource: { buffer: scratch, offset: 0, size: dstBytes } },
      ],
    });
    const cpass = encoder.beginComputePass();
    cpass.setPipeline(pipe);
    cpass.setBindGroup(0, bg);
    cpass.dispatchWorkgroups(Math.ceil(dstWords / 64), 1, 1);
    cpass.end();
    this.#encoderHasCommands = true;
    this.#markPoolRangeTouched(
      pool.id,
      rawTotalOffset,
      Math.min(pool.allocatedSize, rawTotalOffset + count),
    );
    return { buffer: scratch, offset: 0, size: dstBytes };
  }

  #ensureStrideScatterPipeline(device: GPUDevice): GPUComputePipeline | null {
    if (this.#strideScatterPipeline) {
      return this.#strideScatterPipeline;
    }
    if (typeof device.createComputePipeline !== 'function') {
      return null;
    }
    const mod = device.createShaderModule({
      label: 'wasmnx-vb-stride-scatter',
      code: /* wgsl */ `
struct StrideScatterParams {
  src_word_offset: u32,
  src_elem_count: u32,
  src_stride_words: u32,
  dst_elem_count: u32,
  dst_stride_words: u32,
  dst_word_offset: u32,
  copy_words: u32,
  divisor: u32,
};
@group(0) @binding(0) var<uniform> params: StrideScatterParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;
@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total_words = params.dst_elem_count * params.copy_words;
  let idx = gid.x;
  if (idx >= total_words) {
    return;
  }
  let elem = idx / params.copy_words;
  let comp = idx - elem * params.copy_words;
  let dst_idx = elem * params.dst_stride_words + params.dst_word_offset + comp;
  if (params.src_stride_words == 0u) {
    if (comp < params.src_elem_count) {
      dst_buf[dst_idx] = src_buf[params.src_word_offset + comp];
    } else {
      dst_buf[dst_idx] = 0u;
    }
  } else {
    let src_elem = elem / params.divisor;
    if (src_elem < params.src_elem_count) {
      dst_buf[dst_idx] = src_buf[params.src_word_offset + src_elem * params.src_stride_words + comp];
    } else {
      dst_buf[dst_idx] = 0u;
    }
  }
}
`,
    });
    this.#strideScatterPipeline = device.createComputePipeline({
      label: 'wasmnx-vb-stride-scatter-pipe',
      layout: 'auto',
      compute: { module: mod, entryPoint: 'cs_main' },
    });
    return this.#strideScatterPipeline;
  }

  #ensureByteRepackPipeline(device: GPUDevice): GPUComputePipeline | null {
    if (this.#byteRepackPipeline) {
      return this.#byteRepackPipeline;
    }
    if (typeof device.createComputePipeline !== 'function') {
      return null;
    }
    const mod = device.createShaderModule({
      label: 'wasmnx-vb-byte-repack',
      code: /* wgsl */ `
struct ByteRepackParams {
  src_byte_base: u32,
  src_total_bytes: u32,
  src_stride_bytes: u32,
  dst_elem_count: u32,
  dst_stride_words: u32,
  dst_word_offset: u32,
  copy_bytes: u32,
  divisor: u32,
};
@group(0) @binding(0) var<uniform> params: ByteRepackParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;
@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let copy_words = (params.copy_bytes + 3u) >> 2u;
  let total_words = params.dst_elem_count * copy_words;
  let idx = gid.x;
  if (idx >= total_words) {
    return;
  }
  let elem = idx / copy_words;
  let word_in_attr = idx - elem * copy_words;
  let src_elem = select(elem / params.divisor, 0u, params.src_stride_bytes == 0u);
  let byte_in_attr = word_in_attr * 4u;
  let base_byte = params.src_byte_base + src_elem * params.src_stride_bytes + byte_in_attr;
  var out_word = 0u;
  for (var b = 0u; b < 4u; b = b + 1u) {
    if (byte_in_attr + b < params.copy_bytes) {
      let src_b = base_byte + b;
      if (src_b < params.src_total_bytes) {
        let raw_w = src_buf[src_b >> 2u];
        let byte_val = (raw_w >> ((src_b & 3u) * 8u)) & 0xFFu;
        out_word = out_word | (byte_val << (b * 8u));
      }
    }
  }
  let dst_idx = elem * params.dst_stride_words + params.dst_word_offset + word_in_attr;
  dst_buf[dst_idx] = out_word;
}
`,
    });
    this.#byteRepackPipeline = device.createComputePipeline({
      label: 'wasmnx-vb-byte-repack-pipe',
      layout: 'auto',
      compute: { module: mod, entryPoint: 'cs_main' },
    });
    return this.#byteRepackPipeline;
  }

  /**
   * Everything the converted bytes depend on apart from the source contents, or '' when a source
   * is unbound and the result must not be kept.
   */
  #buildRepackKey(
    device: GPUDevice,
    slot: BoundVertexSlotLayout,
    sources: readonly PackedVertexSource[],
    dstElemCount: number,
  ): string {
    let key = `${dstElemCount}|`;
    for (let i = 0; i < sources.length; i += 1) {
      const binding = this.#vertexBuffers.get(sources[i]!.guestStream);
      const pool = binding ? this.#pools.get(binding.poolId) : undefined;
      if (!binding || !pool || !this.#ensurePoolBuffer(device, pool)) return '';
      if (binding.offset >= pool.allocatedSize) return '';
      key += `${pool.uid}@${binding.offset}+${binding.size}|`;
    }
    return key + slot.repackLayoutKey;
  }

  #repackSourceRanges(sources: readonly PackedVertexSource[]): VertexRepackSource[] {
    return sources.map((src) => {
      const binding = this.#vertexBuffers.get(src.guestStream)!;
      const pool = this.#pools.get(binding.poolId)!;
      return {
        poolUid: pool.uid,
        start: binding.offset & ~3,
        end:
          binding.size > 0
            ? binding.offset + Math.max(binding.size, src.copyBytes) + 3
            : pool.allocatedSize,
      };
    });
  }

  #prepareVertexBuffers(
    device: GPUDevice,
    rp: RenderPipelineEntry,
    vertexCount: number,
    instanceCount: number,
    firstVertex: number,
    firstInstance: number,
    isIndexed: boolean,
  ): Map<number, { buffer: GPUBuffer; offset: number; size: number }> | null {
    let overrides: Map<number, { buffer: GPUBuffer; offset: number; size: number }> | null = null;
    for (const slot of rp.slotLayouts) {
      const directBinding = slot.guestStream >= 0 ? this.#vertexBuffers.get(slot.guestStream) : undefined;
      const runtimeUnaligned = Boolean(
        !slot.packedSources && directBinding && (directBinding.offset & 3) !== 0,
      );
      const effectiveSources: PackedVertexSource[] | null =
        slot.packedSources && slot.packedSources.length > 0
          ? slot.packedSources
          : runtimeUnaligned && slot.guestStream >= 0
            ? [
                {
                  guestStream: slot.guestStream,
                  srcStride: slot.rawStride,
                  copyBytes: slot.rawStride > 0 ? slot.rawStride : slot.minElementBytes,
                  dstOffset: 0,
                },
              ]
            : null;
      const useByteRepack =
        slot.needsByteRepack ||
        runtimeUnaligned ||
        Boolean(
          effectiveSources?.some((s) => {
            const b = this.#vertexBuffers.get(s.guestStream);
            return Boolean(s.repackAttribs || (b && (b.offset & 3) !== 0) || (s.srcStride & 3) !== 0);
          }),
        );

      if (effectiveSources && effectiveSources.length > 0) {
        const dstStride = Math.max(4, slot.arrayStride > 0 ? slot.arrayStride : slot.minElementBytes);
        let dstElemCount = 1;
        if (slot.arrayStride === 0) {
          dstElemCount = 1;
        } else if (slot.stepMode === 'instance') {
          dstElemCount = Math.max(1, firstInstance + instanceCount);
        } else if (!isIndexed) {
          dstElemCount = Math.max(1, firstVertex + vertexCount);
        } else {
          let maxSrcElems = Math.max(1, vertexCount);
          for (const src of effectiveSources) {
            if (src.srcStride <= 0) {
              continue;
            }
            const b = this.#vertexBuffers.get(src.guestStream);
            const p = b ? this.#pools.get(b.poolId) : undefined;
            if (b && p && b.offset < p.allocatedSize) {
              const avail = p.allocatedSize - b.offset;
              const rawSz = b.size > 0 ? Math.min(b.size, avail) : avail;
              const elems = Math.floor(rawSz / src.srcStride);
              if (elems > maxSrcElems) {
                maxSrcElems = elems;
              }
            }
          }
          const maxCapElems = Math.max(
            1,
            Math.floor(Math.min(this.#maxBufferSize, 16 * 1024 * 1024) / dstStride),
          );
          dstElemCount = Math.min(maxSrcElems, maxCapElems);
        }

        const paddedBytes = Math.min(
          this.#maxBufferSize,
          alignUp4(Math.max(16, dstElemCount * dstStride)),
        );
        const clampedDstElems = Math.floor(paddedBytes / dstStride);
        const repackKey = this.#buildRepackKey(device, slot, effectiveSources, dstElemCount);
        const cached = repackKey === '' ? null : this.#repackCache.lookup(repackKey);
        if (cached) {
          if (!overrides) {
            overrides = new Map();
          }
          overrides.set(slot.gpuSlot, { buffer: cached, offset: 0, size: paddedBytes });
          continue;
        }
        this.#endActiveRenderPass();
        const scratch =
          (repackKey === ''
            ? null
            : this.#repackCache.prepare(
                repackKey,
                paddedBytes,
                this.#repackSourceRanges(effectiveSources),
                (bytes) =>
                  device.createBuffer({
                    label: 'wasmnx-vb-repack',
                    size: bytes,
                    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                  }),
              )) ?? this.#ensureVertexScratchBuffer(device, slot.gpuSlot, paddedBytes);
        const computePipe = useByteRepack
          ? this.#ensureByteRepackPipeline(device)
          : this.#ensureStrideScatterPipeline(device);

        const dispatches: Array<{
          bg: GPUBindGroup;
          groups: number;
          poolId: number;
          start: number;
          end: number;
        }> = [];
        const jobCount = useByteRepack
          ? effectiveSources.reduce((acc, s) => acc + (s.repackAttribs?.length ?? 1), 0)
          : effectiveSources.length;
        if (computePipe && clampedDstElems > 0) {
          const needUniformBytes = jobCount * 256;
          if (
            this.#uniformStagingBuffer &&
            this.#uniformStagingCursor + needUniformBytes > this.#uniformStagingCapacity
          ) {
            this.#flushEncoderBeforeQueueWrite(device);
            this.#uniformStagingCursor = 0;
          }
          const effectiveDivisor = Math.max(1, slot.divisor);
          const dstStrideWords = dstStride >>> 2;
          for (const src of effectiveSources) {
            const binding = this.#vertexBuffers.get(src.guestStream);
            const pool = binding ? this.#pools.get(binding.poolId) : undefined;
            const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
            if (!binding || !pool || !poolBuf || binding.offset >= pool.allocatedSize) {
              continue;
            }
            if (useByteRepack) {
              const rawOffset = binding.offset;
              const avail = pool.allocatedSize - rawOffset;
              const rawSize = binding.size > 0 ? Math.min(binding.size, avail) : avail;
              if (rawSize <= 0) {
                continue;
              }
              const storageBase = rawOffset & ~255;
              const srcRelBytes = rawOffset - storageBase;
              const srcTotalBytes = Math.min(
                pool.allocatedSize - storageBase,
                this.#maxStorageBufferBindingSize,
                srcRelBytes + Math.max(rawSize, src.copyBytes),
              );
              const srcSpan = alignUp4(
                Math.min(pool.allocatedSize - storageBase, this.#maxStorageBufferBindingSize, srcTotalBytes),
              );
              if (srcSpan < 4 || srcTotalBytes <= srcRelBytes) {
                continue;
              }
              const jobs: ByteRepackAttrib[] =
                src.repackAttribs && src.repackAttribs.length > 0
                  ? src.repackAttribs
                  : [
                      {
                        srcOffset: 0,
                        dstOffset: src.dstOffset,
                        copyBytes: src.copyBytes,
                      },
                    ];
              for (const job of jobs) {
                if (job.copyBytes <= 0) continue;
                const copyWords = (job.copyBytes + 3) >>> 2;
                this.#byteRepackParamsScratch[0] = (srcRelBytes + job.srcOffset) >>> 0;
                this.#byteRepackParamsScratch[1] = srcTotalBytes >>> 0;
                this.#byteRepackParamsScratch[2] = src.srcStride >>> 0;
                this.#byteRepackParamsScratch[3] = clampedDstElems >>> 0;
                this.#byteRepackParamsScratch[4] = dstStrideWords >>> 0;
                this.#byteRepackParamsScratch[5] = job.dstOffset >>> 2;
                this.#byteRepackParamsScratch[6] = job.copyBytes >>> 0;
                this.#byteRepackParamsScratch[7] = effectiveDivisor >>> 0;
                const staged = this.#stageComputeUniform(
                  device,
                  new Uint8Array(this.#byteRepackParamsScratch.buffer, 0, 32),
                );
                if (!staged) continue;
                const bg = device.createBindGroup({
                  layout: computePipe.getBindGroupLayout(0),
                  entries: [
                    {
                      binding: 0,
                      resource: { buffer: staged.buffer, offset: staged.offset, size: 32 },
                    },
                    {
                      binding: 1,
                      resource: { buffer: poolBuf, offset: storageBase, size: srcSpan },
                    },
                    {
                      binding: 2,
                      resource: { buffer: scratch, offset: 0, size: paddedBytes },
                    },
                  ],
                });
                dispatches.push({
                  bg,
                  groups: Math.ceil((clampedDstElems * copyWords) / 64),
                  poolId: binding.poolId,
                  start: rawOffset & ~3,
                  end: alignUp4(rawOffset + rawSize),
                });
              }
              continue;
            }
            const alignedOffset = binding.offset & ~3;
            const avail = pool.allocatedSize - alignedOffset;
            const rawSize = binding.size > 0 ? Math.min(binding.size, avail) : avail;
            if (rawSize < 4) {
              continue;
            }
            const srcStrideWords = src.srcStride >>> 2;
            const copyWords = src.copyBytes >>> 2;
            const srcElemCount =
              srcStrideWords === 0 ? Math.floor(rawSize / 4) : Math.floor(rawSize / src.srcStride);
            if (srcElemCount === 0 || copyWords === 0) {
              continue;
            }
            const storageBase = alignedOffset & ~255;
            const srcRelBytes = alignedOffset - storageBase;
            const srcSpan = alignUp4(
              Math.min(
                pool.allocatedSize - storageBase,
                this.#maxStorageBufferBindingSize,
                srcRelBytes + Math.max(rawSize, src.copyBytes),
              ),
            );
            if (srcSpan < srcRelBytes + 4) {
              continue;
            }
            this.#strideScatterParamsScratch[0] = srcRelBytes >>> 2;
            this.#strideScatterParamsScratch[1] = srcElemCount >>> 0;
            this.#strideScatterParamsScratch[2] = srcStrideWords >>> 0;
            this.#strideScatterParamsScratch[3] = clampedDstElems >>> 0;
            this.#strideScatterParamsScratch[4] = dstStrideWords >>> 0;
            this.#strideScatterParamsScratch[5] = src.dstOffset >>> 2;
            this.#strideScatterParamsScratch[6] = copyWords >>> 0;
            this.#strideScatterParamsScratch[7] = effectiveDivisor >>> 0;
            const staged = this.#stageComputeUniform(
              device,
              new Uint8Array(this.#strideScatterParamsScratch.buffer, 0, 32),
            );
            if (!staged) {
              continue;
            }
            const bg = device.createBindGroup({
              layout: computePipe.getBindGroupLayout(0),
              entries: [
                {
                  binding: 0,
                  resource: { buffer: staged.buffer, offset: staged.offset, size: 32 },
                },
                {
                  binding: 1,
                  resource: { buffer: poolBuf, offset: storageBase, size: srcSpan },
                },
                {
                  binding: 2,
                  resource: { buffer: scratch, offset: 0, size: paddedBytes },
                },
              ],
            });
            dispatches.push({
              bg,
              groups: Math.ceil((clampedDstElems * copyWords) / 64),
              poolId: binding.poolId,
              start: alignedOffset,
              end: alignedOffset + rawSize,
            });
          }
        }

        // A conversion that could not be recorded in full must be retried by the next draw.
        if (repackKey !== '' && dispatches.length !== jobCount) this.#repackCache.markStale(repackKey);

        const encoder = this.#activeEncoder;
        if (encoder) {
          if (typeof encoder.clearBuffer === 'function') {
            encoder.clearBuffer(scratch, 0, paddedBytes);
          }
          if (computePipe && dispatches.length > 0 && typeof encoder.beginComputePass === 'function') {
            const cpass = encoder.beginComputePass();
            cpass.setPipeline(computePipe);
            for (const d of dispatches) {
              cpass.setBindGroup(0, d.bg);
              cpass.dispatchWorkgroups(d.groups, 1, 1);
              this.#markPoolRangeTouched(d.poolId, d.start, d.end);
            }
            cpass.end();
            this.#encoderHasCommands = true;
          }
        }
        if (!overrides) {
          overrides = new Map();
        }
        overrides.set(slot.gpuSlot, { buffer: scratch, offset: 0, size: paddedBytes });
        continue;
      }

      let requiredBytes = 0;
      if (slot.arrayStride === 0) {
        requiredBytes = slot.minElementBytes;
      } else if (slot.stepMode === 'instance') {
        if (instanceCount > 0) {
          const endInst = firstInstance + instanceCount;
          requiredBytes = alignUp4(
            Math.max(
              endInst * slot.arrayStride,
              (endInst - 1) * slot.arrayStride + slot.minElementBytes,
            ),
          );
        }
      } else if (!isIndexed && vertexCount > 0) {
        const endVtx = firstVertex + vertexCount;
        requiredBytes = alignUp4(
          Math.max(
            endVtx * slot.arrayStride,
            (endVtx - 1) * slot.arrayStride + slot.minElementBytes,
          ),
        );
      } else {
        requiredBytes = alignUp4(Math.max(slot.arrayStride, slot.minElementBytes));
      }

      const binding = this.#vertexBuffers.get(slot.guestStream);
      const pool = binding ? this.#pools.get(binding.poolId) : undefined;
      const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
      const hasValidBinding = Boolean(
        binding && pool && poolBuf && binding.offset < pool.allocatedSize,
      );
      const alignedOffset = hasValidBinding ? binding!.offset & ~3 : 0;
      const avail = hasValidBinding ? pool!.allocatedSize - alignedOffset : 0;
      const rawSize = hasValidBinding
        ? binding!.size > 0
          ? Math.min(binding!.size, avail)
          : avail
        : 0;
      const needsDivisorExpand =
        slot.stepMode === 'instance' &&
        slot.divisor > 1 &&
        slot.arrayStride >= 4 &&
        instanceCount > 1 &&
        hasValidBinding;
      const needsPad = hasValidBinding
        ? rawSize < requiredBytes
        : requiredBytes > DUMMY_UNIFORM_BYTES;

      if (!needsDivisorExpand && !needsPad) {
        continue;
      }

      const paddedBytes = Math.min(this.#maxBufferSize, alignUp4(Math.max(requiredBytes, 16)));
      this.#endActiveRenderPass();
      const scratch = this.#ensureVertexScratchBuffer(device, slot.gpuSlot, paddedBytes);

      let expandedViaCompute = false;
      if (needsDivisorExpand && poolBuf && rawSize >= slot.arrayStride) {
        const scatterPipe = this.#ensureStrideScatterPipeline(device);
        if (scatterPipe) {
          const storageBase = alignedOffset & ~255;
          const srcRelBytes = alignedOffset - storageBase;
          const srcSpan = alignUp4(
            Math.min(
              pool!.allocatedSize - storageBase,
              this.#maxStorageBufferBindingSize,
              srcRelBytes + Math.max(rawSize, slot.arrayStride),
            ),
          );
          const strideWords = slot.arrayStride >>> 2;
          const srcElemCount = Math.floor(rawSize / slot.arrayStride);
          const dstElemCount = Math.min(
            firstInstance + instanceCount,
            Math.floor(paddedBytes / slot.arrayStride),
          );
          const totalWords = dstElemCount * strideWords;
          if (srcSpan >= srcRelBytes + slot.arrayStride && totalWords > 0) {
            this.#strideScatterParamsScratch[0] = srcRelBytes >>> 2;
            this.#strideScatterParamsScratch[1] = srcElemCount >>> 0;
            this.#strideScatterParamsScratch[2] = strideWords >>> 0;
            this.#strideScatterParamsScratch[3] = dstElemCount >>> 0;
            this.#strideScatterParamsScratch[4] = strideWords >>> 0;
            this.#strideScatterParamsScratch[5] = 0;
            this.#strideScatterParamsScratch[6] = strideWords >>> 0;
            this.#strideScatterParamsScratch[7] = slot.divisor >>> 0;
            const staged = this.#stageComputeUniform(
              device,
              new Uint8Array(this.#strideScatterParamsScratch.buffer, 0, 32),
            );
            const curEncoder = this.#activeEncoder;
            if (staged && curEncoder && typeof curEncoder.beginComputePass === 'function') {
              if (typeof curEncoder.clearBuffer === 'function') {
                curEncoder.clearBuffer(scratch, 0, paddedBytes);
              }
              const bg = device.createBindGroup({
                layout: scatterPipe.getBindGroupLayout(0),
                entries: [
                  {
                    binding: 0,
                    resource: { buffer: staged.buffer, offset: staged.offset, size: 32 },
                  },
                  {
                    binding: 1,
                    resource: { buffer: poolBuf, offset: storageBase, size: srcSpan },
                  },
                  {
                    binding: 2,
                    resource: { buffer: scratch, offset: 0, size: paddedBytes },
                  },
                ],
              });
              const cpass = curEncoder.beginComputePass();
              cpass.setPipeline(scatterPipe);
              cpass.setBindGroup(0, bg);
              cpass.dispatchWorkgroups(Math.ceil(totalWords / 64), 1, 1);
              cpass.end();
              this.#encoderHasCommands = true;
              this.#markPoolRangeTouched(binding!.poolId, alignedOffset, alignedOffset + rawSize);
              expandedViaCompute = true;
            }
          }
        }
      }

      if (!expandedViaCompute) {
        const curEncoder = this.#activeEncoder;
        if (curEncoder) {
          if (typeof curEncoder.clearBuffer === 'function') {
            curEncoder.clearBuffer(scratch, 0, paddedBytes);
          }
          if (hasValidBinding && poolBuf && rawSize >= 4) {
            const copyBytes = Math.min(rawSize & ~3, paddedBytes);
            if (copyBytes > 0) {
              curEncoder.copyBufferToBuffer(poolBuf, alignedOffset, scratch, 0, copyBytes);
              this.#encoderHasCommands = true;
              this.#markPoolRangeTouched(binding!.poolId, alignedOffset, alignedOffset + copyBytes);
            }
          }
        }
      }

      if (!overrides) {
        overrides = new Map();
      }
      overrides.set(slot.gpuSlot, { buffer: scratch, offset: 0, size: paddedBytes });
    }
    return overrides;
  }

  /** Returns false when the pass already has exactly this binding. */
  #setVertexBuffer(
    pass: GPURenderPassEncoder,
    slot: number,
    buffer: GPUBuffer,
    offset: number,
    size: number,
  ): boolean {
    if (
      this.#boundVertexBuffers[slot] === buffer &&
      this.#boundVertexOffsets[slot] === offset &&
      this.#boundVertexSizes[slot] === size
    ) {
      return false;
    }
    pass.setVertexBuffer(slot, buffer, offset, size);
    this.#boundVertexBuffers[slot] = buffer;
    this.#boundVertexOffsets[slot] = offset;
    this.#boundVertexSizes[slot] = size;
    return true;
  }

  #setIndexBuffer(
    pass: GPURenderPassEncoder,
    buffer: GPUBuffer,
    format: GPUIndexFormat,
    offset: number,
    size: number,
  ): void {
    if (
      this.#boundIndexBuffer === buffer &&
      this.#boundIndexFormat === format &&
      this.#boundIndexOffset === offset &&
      this.#boundIndexSize === size
    ) {
      return;
    }
    pass.setIndexBuffer(buffer, format, offset, size);
    this.#boundIndexBuffer = buffer;
    this.#boundIndexFormat = format;
    this.#boundIndexOffset = offset;
    this.#boundIndexSize = size;
  }

  #bindVertexBuffers(
    device: GPUDevice,
    pass: GPURenderPassEncoder,
    rp: RenderPipelineEntry,
    overrides: Map<number, { buffer: GPUBuffer; offset: number; size: number }> | null,
  ): void {
    for (const slot of rp.slotLayouts) {
      const ov = overrides?.get(slot.gpuSlot);
      if (ov) {
        this.#setVertexBuffer(pass, slot.gpuSlot, ov.buffer, ov.offset, ov.size);
        continue;
      }
      if (slot.guestStream >= 0) {
        const binding = this.#vertexBuffers.get(slot.guestStream);
        const pool = binding ? this.#pools.get(binding.poolId) : undefined;
        const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
        if (binding && pool && poolBuf && binding.offset < pool.allocatedSize) {
          const alignedOffset = binding.offset & ~3;
          const avail = pool.allocatedSize - alignedOffset;
          const size = binding.size > 0 ? Math.min(binding.size, avail) : avail;
          // Touched ranges live at least as long as the pass, so a repeat is already recorded.
          if (this.#setVertexBuffer(pass, slot.gpuSlot, poolBuf, alignedOffset, size)) {
            this.#markPoolRangeTouched(binding.poolId, alignedOffset, alignedOffset + size);
          }
          continue;
        }
      }
      if (this.#dummyUniformBuffer) {
        this.#setVertexBuffer(pass, slot.gpuSlot, this.#dummyUniformBuffer, 0, DUMMY_UNIFORM_BYTES);
      }
    }
    if (rp.dummyVertexSlot >= 0 && this.#dummyUniformBuffer) {
      this.#setVertexBuffer(pass, rp.dummyVertexSlot, this.#dummyUniformBuffer, 0, DUMMY_UNIFORM_BYTES);
    }
  }

  #executeDrawArrays(
    device: GPUDevice,
    topology: GpuTopology,
    first: number,
    count: number,
    baseInstance: number,
    instanceCount: number,
  ): void {
    if (count === 0) {
      return;
    }
    let vs = this.#shaders.get(this.#pipelineState.vsId);
    if (!vs || vs.failed) {
      return;
    }
    let fs = this.#shaders.get(this.#pipelineState.fsId);
    if (fs?.failed) {
      return;
    }
    vs = this.#withShaderFilters(device, vs);
    if (fs) fs = this.#withShaderFilters(device, fs);
    const rp = this.#getOrCreateRenderPipeline(device, vs, fs, topology);
    if (!rp) {
      return;
    }
    const vbOverrides = this.#prepareVertexBuffers(
      device,
      rp,
      count,
      instanceCount,
      first,
      baseInstance,
      false,
    );
    const writebacks = this.#preparePipelineResources(device, rp.bind, true);

    const pass = this.#ensureRenderPass();
    if (!pass) {
      return;
    }
    this.#bindVertexBuffers(device, pass, rp, vbOverrides);
    this.#bindDrawResources(device, pass, rp);
    this.#samples?.countDraw(pass);
    pass.draw(count, instanceCount, first, baseInstance);
    if (this.#pipelineState.depthWrite !== 0 && this.#rtState.depthTexId !== 0) {
      const depthTex = this.#textures.get(this.#rtState.depthTexId);
      if (depthTex && depthTex.isDepth) {
        depthTex.depthWriteGen += 1;
      }
    }
    this.#drawsCurrentFrame += 1;
    this.#totalDraws += 1;
    if (writebacks.length > 0) {
      this.#flushRwWritebacks(writebacks);
    }
  }

  #executeDrawElements(
    device: GPUDevice,
    topology: GpuTopology,
    indexType: GpuIndexType,
    count: number,
    baseVertex: number,
    baseInstance: number,
    instanceCount: number,
    indexOffset: number,
  ): void {
    if (count === 0 || !this.#indexBuffer) {
      return;
    }
    const pool = this.#pools.get(this.#indexBuffer.poolId);
    const poolBuf = pool ? this.#ensurePoolBuffer(device, pool) : null;
    if (!pool || !poolBuf) {
      return;
    }
    let vs = this.#shaders.get(this.#pipelineState.vsId);
    if (!vs || vs.failed) {
      return;
    }
    let fs = this.#shaders.get(this.#pipelineState.fsId);
    if (fs?.failed) {
      return;
    }
    vs = this.#withShaderFilters(device, vs);
    if (fs) fs = this.#withShaderFilters(device, fs);
    const effectiveType: GPUIndexFormat =
      indexType === GpuIndexType.Uint32 ? 'uint32' : 'uint16';
    const indexAlign = effectiveType === 'uint32' ? 4 : 2;
    const rawTotalOffset = this.#indexBuffer.offset + indexOffset;
    if (rawTotalOffset < 0 || rawTotalOffset >= pool.allocatedSize) {
      return;
    }

    const rp = this.#getOrCreateRenderPipeline(device, vs, fs, topology, effectiveType);
    if (!rp) {
      return;
    }
    const vbOverrides = this.#prepareVertexBuffers(
      device,
      rp,
      count,
      instanceCount,
      0,
      baseInstance,
      true,
    );
    const expandedU8 =
      indexType === GpuIndexType.Uint8
        ? this.#expandUint8IndexBuffer(
            device,
            pool,
            poolBuf,
            rawTotalOffset,
            count,
            gpuTopologyToWebGpu(topology),
          )
        : null;
    const writebacks = this.#preparePipelineResources(device, rp.bind, true);

    const pass = this.#ensureRenderPass();
    if (!pass) {
      return;
    }
    this.#bindVertexBuffers(device, pass, rp, vbOverrides);
    this.#bindDrawResources(device, pass, rp);

    if (expandedU8) {
      this.#setIndexBuffer(pass, expandedU8.buffer, 'uint16', expandedU8.offset, expandedU8.size);
    } else {
      const totalOffset = rawTotalOffset - (rawTotalOffset % indexAlign);
      this.#setIndexBuffer(pass, poolBuf, effectiveType, totalOffset, pool.allocatedSize - totalOffset);
      const idxTouchBytes = Math.min(
        pool.allocatedSize - totalOffset,
        Math.max(this.#indexBuffer.size, count * indexAlign),
      );
      this.#markPoolRangeTouched(this.#indexBuffer.poolId, totalOffset, totalOffset + idxTouchBytes);
    }
    this.#samples?.countDraw(pass);
    pass.drawIndexed(
      count,
      instanceCount,
      0,
      baseVertex,
      baseInstance,
    );
    if (this.#pipelineState.depthWrite !== 0 && this.#rtState.depthTexId !== 0) {
      const depthTex = this.#textures.get(this.#rtState.depthTexId);
      if (depthTex && depthTex.isDepth) {
        depthTex.depthWriteGen += 1;
      }
    }
    this.#drawsCurrentFrame += 1;
    this.#totalDraws += 1;
    if (writebacks.length > 0) {
      this.#flushRwWritebacks(writebacks);
    }
  }

  #executeDispatchCompute(
    device: GPUDevice,
    csId: number,
    groupsX: number,
    groupsY: number,
    groupsZ: number,
  ): void {
    const guestCs = this.#shaders.get(csId);
    if (!this.#activeEncoder || !guestCs || guestCs.failed || groupsX === 0 || groupsY === 0 || groupsZ === 0) {
      return;
    }
    const cs = this.#withShaderFilters(device, guestCs);
    const cpKey = `${this.#activeSlotId}:${csId}`;
    let entry = this.#computePipelines.get(cpKey);
    if (!entry) {
      entry = {
        pipeline: this.#createChecked(
          device,
          () =>
            device.createComputePipeline({
              label: this.#slotLabel(`cp-${csId}`),
              layout: 'auto',
              compute: { module: cs.module, entryPoint: 'main' },
            }),
          (message) => {
            if (message === null) return;
            cs.failed = true;
            this.#reportError(`Compute pipeline ${csId} failed to compile: ${message}`);
          },
        ),
        bind: this.#createBindInfo([cs]),
      };
      if (this.#computePipelines.size >= 1024) {
        const oldestKey = this.#computePipelines.keys().next().value;
        if (oldestKey !== undefined) {
          this.#computePipelines.delete(oldestKey);
        }
      }
      this.#computePipelines.set(cpKey, entry);
    }

    const { pipeline, bind } = entry;
    const writebacks = this.#preparePipelineResources(device, bind, false);
    const encoder = this.#activeEncoder;
    if (!encoder) {
      return;
    }
    const pass = encoder.beginComputePass();
    this.#encoderHasCommands = true;
    pass.setPipeline(pipeline);
    const group0 = this.#resolveBindGroup(device, pipeline, bind, 0);
    if (group0) pass.setBindGroup(0, group0);
    const group1 = this.#resolveBindGroup(device, pipeline, bind, 1);
    if (group1) pass.setBindGroup(1, group1);
    pass.dispatchWorkgroups(groupsX, groupsY, groupsZ);
    pass.end();
    this.#flushRwWritebacks(writebacks);
  }

  #resolveSlotPresentTexture(
    slotId: string | null,
  ): { slot: ProcessGpuSlot; src: TextureEntry; view: GPUTextureView } | null {
    if (!slotId) {
      return null;
    }
    const slot = this.#slots.get(slotId);
    if (!slot || slot.lastPresentedTexId === 0) {
      return null;
    }
    const src = slot.textures.get(slot.lastPresentedTexId);
    if (!src || src.isDepth) {
      return null;
    }
    const useRawSrgbView = !this.#canvasFormat.endsWith('-srgb');
    const view =
      (useRawSrgbView ? src.presentView : null) ??
      src.attachmentView ??
      (src.target === GpuTextureTarget.Tex2D ? src.view : null);
    if (!view) {
      return null;
    }
    return { slot, src, view };
  }

  #writeBlitUvParams(
    device: GPUDevice,
    uniformBuffer: GPUBuffer,
    scratch: Float32Array<ArrayBuffer>,
    slot: ProcessGpuSlot,
    src: TextureEntry,
  ): void {
    const cropX = slot.lastPresentedCropX;
    const cropY = slot.lastPresentedCropY;
    const cropW = slot.lastPresentedCropW;
    const cropH = slot.lastPresentedCropH;
    const flipY = slot.lastPresentedFlipY;
    const u0 = cropW > 0 ? cropX / src.width : 0;
    const v0 = cropH > 0 ? cropY / src.height : 0;
    const uw = cropW > 0 ? cropW / src.width : 1;
    const vh = cropH > 0 ? cropH / src.height : 1;
    scratch[0] = u0;
    scratch[1] = flipY ? v0 + vh : v0;
    scratch[2] = uw;
    scratch[3] = flipY ? -vh : vh;
    device.queue.writeBuffer(uniformBuffer, 0, scratch);
  }

  #compositeToCanvas(device: GPUDevice): boolean {
    const ctx = this.#context;
    const blitPipeline = this.#blitPipeline;
    const blitAlphaPipeline = this.#blitAlphaPipeline;
    const blitUniformBuffer = this.#blitUniformBuffer;
    const overlayBlitUniformBuffer = this.#overlayBlitUniformBuffer;
    const blitSampler = this.#blitSampler;
    if (!ctx || !this.#activeEncoder || !blitPipeline || !blitUniformBuffer || !blitSampler) {
      return false;
    }

    const fg = this.#resolveSlotPresentTexture(this.#foregroundSlotId);
    const partial =
      this.#partialVisible &&
      this.#partialSlotId !== null &&
      this.#partialSlotId !== this.#foregroundSlotId
        ? this.#resolveSlotPresentTexture(this.#partialSlotId)
        : null;
    const ov =
      this.#overlayVisible &&
      this.#overlaySlotId !== null &&
      this.#overlaySlotId !== this.#foregroundSlotId &&
      this.#overlaySlotId !== this.#partialSlotId
        ? this.#resolveSlotPresentTexture(this.#overlaySlotId)
        : null;
    if (!fg && !partial && !ov) {
      return false;
    }

    if (this.#blitWrittenInEncoder) {
      this.#flushEncoderBeforeQueueWrite(device);
    }
    const activeEnc = this.#activeEncoder;
    if (!activeEnc) {
      return false;
    }

    let fgBindGroup: GPUBindGroup | null = null;
    if (fg) {
      this.#writeBlitUvParams(device, blitUniformBuffer, this.#blitParamsScratch, fg.slot, fg.src);
      fgBindGroup = device.createBindGroup({
        layout: blitPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blitUniformBuffer } },
          { binding: 1, resource: fg.view },
          { binding: 2, resource: blitSampler },
        ],
      });
    }

    let partialBindGroup: GPUBindGroup | null = null;
    if (partial && blitAlphaPipeline && this.#partialBlitUniformBuffer) {
      this.#writeBlitUvParams(
        device,
        this.#partialBlitUniformBuffer,
        this.#partialBlitParamsScratch,
        partial.slot,
        partial.src,
      );
      partialBindGroup = device.createBindGroup({
        layout: blitAlphaPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.#partialBlitUniformBuffer } },
          { binding: 1, resource: partial.view },
          { binding: 2, resource: blitSampler },
        ],
      });
    }

    let ovBindGroup: GPUBindGroup | null = null;
    if (ov && blitAlphaPipeline && overlayBlitUniformBuffer) {
      this.#writeBlitUvParams(
        device,
        overlayBlitUniformBuffer,
        this.#overlayBlitParamsScratch,
        ov.slot,
        ov.src,
      );
      ovBindGroup = device.createBindGroup({
        layout: blitAlphaPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: overlayBlitUniformBuffer } },
          { binding: 1, resource: ov.view },
          { binding: 2, resource: blitSampler },
        ],
      });
    }
    this.#blitWrittenInEncoder = true;

    const swapView = ctx.getCurrentTexture().createView();
    const pass = activeEnc.beginRenderPass({
      colorAttachments: [
        {
          view: swapView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.04, g: 0.05, b: 0.06, a: 1.0 },
        },
      ],
    });
    this.#encoderHasCommands = true;
    if (fgBindGroup) {
      pass.setPipeline(blitPipeline);
      pass.setBindGroup(0, fgBindGroup);
      pass.draw(3, 1, 0, 0);
    }
    if (partialBindGroup && blitAlphaPipeline) {
      pass.setPipeline(blitAlphaPipeline);
      pass.setBindGroup(0, partialBindGroup);
      pass.draw(3, 1, 0, 0);
    }
    if (ovBindGroup && blitAlphaPipeline) {
      pass.setPipeline(blitAlphaPipeline);
      pass.setBindGroup(0, ovBindGroup);
      pass.draw(3, 1, 0, 0);
    }
    pass.end();
    return true;
  }

  #presentTexture(
    device: GPUDevice,
    texId: number,
    cropX: number,
    cropY: number,
    cropW: number,
    cropH: number,
    flipY: boolean,
  ): void {
    const src = this.#textures.get(texId);
    if (!src || src.isDepth) {
      return;
    }
    const useRawSrgbView = !this.#canvasFormat.endsWith('-srgb');
    const srcView =
      (useRawSrgbView ? src.presentView : null) ??
      src.attachmentView ??
      (src.target === GpuTextureTarget.Tex2D ? src.view : null);
    if (!srcView) {
      return;
    }

    const activeSlot = this.#ensureActiveSlotRegistered();
    if (this.#holdsIncompleteFrame(activeSlot)) return;
    activeSlot.lastPresentedTexId = texId;
    activeSlot.lastPresentedFlipY = flipY;
    activeSlot.lastPresentedCropX = cropX;
    activeSlot.lastPresentedCropY = cropY;
    activeSlot.lastPresentedCropW = cropW;
    activeSlot.lastPresentedCropH = cropH;

    const isForeground = this.#activeSlotId === this.#foregroundSlotId;
    const isVisiblePartial =
      this.#partialVisible &&
      this.#partialSlotId !== null &&
      this.#activeSlotId === this.#partialSlotId;
    const isVisibleOverlay =
      this.#overlayVisible &&
      this.#overlaySlotId !== null &&
      this.#activeSlotId === this.#overlaySlotId;
    if (!isForeground && !isVisiblePartial && !isVisibleOverlay) {
      return;
    }

    if (!this.#compositeToCanvas(device)) {
      return;
    }

    this.#frameCount += 1;
    this.#drawsLastFrame = this.#drawsCurrentFrame;
    this.#drawsCurrentFrame = 0;
  }

  runSelfTest(phaseRadians = 0): GpuExecutorStats {
    const ram = this.#selfTestRam;
    const verts = new Float32Array(ram.buffer, 0, 15);
    const radius = 0.62;
    const aspect = 720 / 1280;
    const colors: ReadonlyArray<[number, number, number]> = [
      [0.95, 0.39, 0.31],
      [0.24, 0.84, 0.55],
      [0.95, 0.72, 0.29],
    ];

    for (let i = 0; i < 3; i += 1) {
      const angle = phaseRadians + (Math.PI * 2 * i) / 3 + Math.PI / 2;
      const base = i * 5;
      verts[base] = Math.cos(angle) * radius * aspect;
      verts[base + 1] = Math.sin(angle) * radius;
      verts[base + 2] = colors[i]![0];
      verts[base + 3] = colors[i]![1];
      verts[base + 4] = colors[i]![2];
    }

    const builder = new GpuCmdStreamBuilder(4096, true);
    if (!this.#selfTestInitialized) {
      builder
        .createBufferPool(1, 0n, 1024n, 0)
        .createTexture({
          texId: 1,
          poolId: 1,
          poolOffset: 0n,
          width: 1280,
          height: 720,
          format: GpuFormat.RGBA8Unorm,
          target: GpuTextureTarget.Tex2D,
        })
        .createShaderModule(1, GpuShaderStage.Vertex, SELF_TEST_VS_WGSL)
        .createShaderModule(2, GpuShaderStage.Fragment, SELF_TEST_FS_WGSL);
      this.#selfTestInitialized = true;
    } else {
      builder.uploadBufferData(1, 0n, 64n, 0n);
    }

    builder
      .setRenderTargets([1], 0, 1280, 720)
      .setViewport(0, 0, 1280, 720, 0, 1)
      .setScissor(0, 0, 1280, 720)
      .setVertexFormat(
        [
          { location: 0, stream: 0, offset: 0, format: GpuFormat.RG32Float },
          { location: 1, stream: 0, offset: 8, format: GpuFormat.Unknown },
        ],
        [{ stride: 20, divisor: 0 }],
      )
      .setPipelineState({
        vsId: 1,
        fsId: 2,
        topology: GpuTopology.TriangleList,
        cullMode: 0,
        frontFace: 0,
        colorWriteMask: 0xf,
      })
      .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 60n)
      .clearColor(0, 0.055, 0.063, 0.075, 1.0)
      .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
      .present(1, 0, 0, 1280, 720, 1)
      .signalSync(1, BigInt(this.#frameCount + 1));

    const stream = builder.finish();
    this.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);
    return this.getStats();
  }

  #writeBufferFromGuestRam(
    device: GPUDevice,
    dstBuffer: GPUBuffer,
    dstOffset: number,
    guestRam: Uint8Array,
    srcOffset: number,
    byteLength: number,
  ): void {
    if (typeof SharedArrayBuffer !== 'undefined' && guestRam.buffer instanceof SharedArrayBuffer) {
      if (this.#uploadScratch.byteLength < byteLength) {
        this.#uploadScratch = new Uint8Array(Math.max(byteLength, 65536));
      }
      this.#uploadScratch.set(guestRam.subarray(srcOffset, srcOffset + byteLength), 0);
      device.queue.writeBuffer(dstBuffer, dstOffset, this.#uploadScratch, 0, byteLength);
    } else {
      device.queue.writeBuffer(
        dstBuffer,
        dstOffset,
        guestRam.buffer,
        guestRam.byteOffset + srcOffset,
        byteLength,
      );
    }
  }

  blitExternalVideoFrame(
    dstTexId: number,
    frame: VideoFrame,
    crop: VideoCropRect,
    dstWidth: number,
    dstHeight: number,
  ): boolean {
    const device = this.#device;
    const dstTex = this.#textures.get(dstTexId);
    if (!device || !dstTex || dstTex.isDepth || dstTex.isStencil) {
      return false;
    }

    const srcW = Math.max(1, frame.displayWidth || frame.codedWidth || 1);
    const srcH = Math.max(1, frame.displayHeight || frame.codedHeight || 1);
    const cropX = Math.max(0, Math.min(crop.x, srcW));
    const cropY = Math.max(0, Math.min(crop.y, srcH));
    const cropW = crop.width > 0 ? Math.min(crop.width, srcW - cropX) : srcW;
    const cropH = crop.height > 0 ? Math.min(crop.height, srcH - cropY) : srcH;

    // Zero-copy external texture render pass (supports arbitrary crop + GPU YUV->RGB + scaling)
    if (
      typeof device.importExternalTexture === 'function' &&
      dstTex.attachmentView &&
      this.#videoBlitModule &&
      this.#videoBlitUniformBuffer &&
      this.#blitSampler
    ) {
      try {
        let pipeline = this.#videoBlitPipelines.get(dstTex.webgpuFormat);
        if (!pipeline) {
          pipeline = device.createRenderPipeline({
            label: `wasmnx-vic-blit-${dstTex.webgpuFormat}`,
            layout: 'auto',
            vertex: {
              module: this.#videoBlitModule,
              entryPoint: 'vs_main',
            },
            fragment: {
              module: this.#videoBlitModule,
              entryPoint: 'fs_main',
              targets: [{ format: dstTex.webgpuFormat }],
            },
            primitive: {
              topology: 'triangle-list',
            },
          });
          this.#videoBlitPipelines.set(dstTex.webgpuFormat, pipeline);
        }

        const externalTex = device.importExternalTexture({ source: frame });
        this.#videoBlitParamsScratch[0] = cropX / srcW;
        this.#videoBlitParamsScratch[1] = cropY / srcH;
        this.#videoBlitParamsScratch[2] = cropW / srcW;
        this.#videoBlitParamsScratch[3] = cropH / srcH;
        device.queue.writeBuffer(this.#videoBlitUniformBuffer, 0, this.#videoBlitParamsScratch);

        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.#videoBlitUniformBuffer } },
            { binding: 1, resource: externalTex },
            { binding: 2, resource: this.#blitSampler },
          ],
        });

        const encoder = device.createCommandEncoder({ label: 'wasmnx-vic-blit' });
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: dstTex.attachmentView,
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        const vpW = Math.max(1, Math.min(dstWidth || dstTex.width, dstTex.width));
        const vpH = Math.max(1, Math.min(dstHeight || dstTex.height, dstTex.height));
        pass.setViewport(0, 0, vpW, vpH, 0, 1);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3, 1, 0, 0);
        pass.end();
        device.queue.submit([encoder.finish()]);
        return true;
      } catch {
        // Fall through to copyExternalImageToTexture fallback
      }
    }

    if (typeof device.queue.copyExternalImageToTexture === 'function') {
      try {
        const copyW = Math.max(1, Math.min(cropW, dstWidth || dstTex.width, dstTex.width));
        const copyH = Math.max(1, Math.min(cropH, dstHeight || dstTex.height, dstTex.height));
        device.queue.copyExternalImageToTexture(
          { source: frame, origin: { x: cropX, y: cropY } },
          { texture: dstTex.texture, origin: { x: 0, y: 0, z: 0 } },
          { width: copyW, height: copyH },
        );
        return true;
      } catch {
        return false;
      }
    }

    return false;
  }

  async readbackTexture(
    slotId: string,
    texId: number,
    x: number,
    y: number,
    width: number,
    height: number,
    mipLevel: number,
    arrayLayer: number,
  ): Promise<Uint8Array | null> {
    const device = this.#device;
    if (!device || width <= 0 || height <= 0) {
      return null;
    }
    const texMap =
      slotId === this.#activeSlotId ? this.#textures : this.#slots.get(slotId)?.textures;
    const tex = texMap?.get(texId);
    if (!tex || tex.isDepth || tex.isStencil) {
      return null;
    }

    const clampedMip = Math.max(0, Math.min(mipLevel | 0, tex.levels - 1));
    const clampedLayer = Math.max(0, Math.min(arrayLayer | 0, Math.max(1, tex.layers) - 1));
    const mipW = Math.max(1, tex.width >> clampedMip);
    const mipH = Math.max(1, tex.height >> clampedMip);
    const rx = Math.max(0, Math.min(x | 0, mipW - 1));
    const ry = Math.max(0, Math.min(y | 0, mipH - 1));
    const rw = Math.max(1, Math.min(width | 0, mipW - rx));
    const rh = Math.max(1, Math.min(height | 0, mipH - ry));

    const bpp = readbackBytesPerPixel(tex.webgpuFormat);
    const tightBytesPerRow = rw * bpp;
    const alignedBytesPerRow = (tightBytesPerRow + 255) & ~255;
    const stagingSize = alignedBytesPerRow * rh;
    const mapReadUsage = (GPUBufferUsage.MAP_READ ?? 0x0001) | GPUBufferUsage.COPY_DST;
    const mapModeRead = globalThis.GPUMapMode?.READ ?? 0x0001;

    let staging: GPUBuffer | null = null;
    let mapped = false;
    try {
      this.#endActiveRenderPass();
      staging = device.createBuffer({
        label: this.#slotLabel(`readback-tex-${texId}`),
        size: stagingSize,
        usage: mapReadUsage,
      });

      const encoder = device.createCommandEncoder({
        label: this.#slotLabel(`readback-enc-${texId}`),
      });
      encoder.copyTextureToBuffer(
        {
          texture: tex.texture,
          mipLevel: clampedMip,
          origin: { x: rx, y: ry, z: clampedLayer },
        },
        {
          buffer: staging,
          offset: 0,
          bytesPerRow: alignedBytesPerRow,
          rowsPerImage: rh,
        },
        {
          width: rw,
          height: rh,
          depthOrArrayLayers: 1,
        },
      );
      device.queue.submit([encoder.finish()]);

      await staging.mapAsync(mapModeRead);
      mapped = true;

      const src = new Uint8Array(staging.getMappedRange(0, stagingSize));
      const out = new Uint8Array(tightBytesPerRow * rh);
      if (alignedBytesPerRow === tightBytesPerRow) {
        out.set(src.subarray(0, out.byteLength));
      } else {
        for (let row = 0; row < rh; row += 1) {
          const srcOff = row * alignedBytesPerRow;
          out.set(src.subarray(srcOff, srcOff + tightBytesPerRow), row * tightBytesPerRow);
        }
      }

      const webgpuIsBgra =
        tex.webgpuFormat === 'bgra8unorm' || tex.webgpuFormat === 'bgra8unorm-srgb';
      const guestIsBgra =
        tex.guestFormat === GpuFormat.BGRA8Unorm ||
        tex.guestFormat === GpuFormat.BGRA8UnormSrgb;
      if (bpp === 4 && webgpuIsBgra !== guestIsBgra) {
        for (let i = 0; i + 3 < out.byteLength; i += 4) {
          const tmp = out[i]!;
          out[i] = out[i + 2]!;
          out[i + 2] = tmp;
        }
      }

      return out;
    } catch {
      return null;
    } finally {
      if (staging) {
        if (mapped) {
          try {
            staging.unmap();
          } catch {
            // Ignore unmap errors on device loss.
          }
        }
        staging.destroy();
      }
    }
  }

  async capturePresentedFrameRgba(
    slotId: string,
    width = 1280,
    height = 720,
  ): Promise<Uint8Array | null> {
    const device = this.#device;
    if (
      !device ||
      this.#deviceLost ||
      !this.#blitModule ||
      !this.#blitSampler ||
      !this.#captureBlitUniformBuffer ||
      width <= 0 ||
      height <= 0
    ) {
      return null;
    }
    if (slotId === this.#activeSlotId) {
      this.#saveActiveSlot();
    }
    const resolved = this.#resolveSlotPresentTexture(slotId);
    if (!resolved) {
      return null;
    }
    if (!this.#captureBlitPipeline) {
      this.#captureBlitPipeline = device.createRenderPipeline({
        label: 'wasmnx-capture-blit-rgba8',
        layout: 'auto',
        vertex: { module: this.#blitModule, entryPoint: 'vs_main' },
        fragment: {
          module: this.#blitModule,
          entryPoint: 'fs_main_opaque',
          targets: [{ format: 'rgba8unorm' }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }
    if (
      !this.#captureTargetTex ||
      this.#captureTargetWidth !== width ||
      this.#captureTargetHeight !== height
    ) {
      this.#captureTargetTex?.destroy();
      this.#captureTargetTex = device.createTexture({
        label: 'wasmnx-capture-target',
        size: { width, height, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this.#captureTargetWidth = width;
      this.#captureTargetHeight = height;
    }

    const tightBpr = width * 4;
    const alignedBpr = (tightBpr + 255) & ~255;
    const stagingSize = alignedBpr * height;
    const mapReadUsage = (GPUBufferUsage.MAP_READ ?? 0x0001) | GPUBufferUsage.COPY_DST;
    const mapModeRead = globalThis.GPUMapMode?.READ ?? 0x0001;
    let staging: GPUBuffer | null = null;
    let mapped = false;
    try {
      this.#endActiveRenderPass();
      this.#writeBlitUvParams(
        device,
        this.#captureBlitUniformBuffer,
        this.#captureBlitParamsScratch,
        resolved.slot,
        resolved.src,
      );
      const bindGroup = device.createBindGroup({
        layout: this.#captureBlitPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.#captureBlitUniformBuffer } },
          { binding: 1, resource: resolved.view },
          { binding: 2, resource: this.#blitSampler },
        ],
      });
      staging = device.createBuffer({
        label: 'wasmnx-capture-staging',
        size: stagingSize,
        usage: mapReadUsage,
      });
      const enc = device.createCommandEncoder({ label: 'wasmnx-capture-enc' });
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: this.#captureTargetTex.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
          },
        ],
      });
      pass.setPipeline(this.#captureBlitPipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3, 1, 0, 0);
      pass.end();
      enc.copyTextureToBuffer(
        { texture: this.#captureTargetTex, mipLevel: 0, origin: { x: 0, y: 0, z: 0 } },
        { buffer: staging, offset: 0, bytesPerRow: alignedBpr, rowsPerImage: height },
        { width, height, depthOrArrayLayers: 1 },
      );
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(mapModeRead);
      mapped = true;
      const src = new Uint8Array(staging.getMappedRange(0, stagingSize));
      const out = new Uint8Array(tightBpr * height);
      if (alignedBpr === tightBpr) {
        out.set(src.subarray(0, out.byteLength));
      } else {
        for (let row = 0; row < height; row += 1) {
          const srcOff = row * alignedBpr;
          out.set(src.subarray(srcOff, srcOff + tightBpr), row * tightBpr);
        }
      }
      return out;
    } catch {
      return null;
    } finally {
      if (staging) {
        if (mapped) {
          try {
            staging.unmap();
          } catch {
            // Ignore unmap errors on device loss.
          }
        }
        staging.destroy();
      }
    }
  }

  destroy(): void {
    this.#detachErrorListener();
    this.#endActiveRenderPass();
    this.#flushDeferredDestroys();
    this.#saveActiveSlot();
    for (const slot of this.#slots.values()) {
      this.#destroySlotGpuResources(slot);
    }
    this.#slots.clear();
    const defaultSlot = this.#createEmptySlot('default');
    this.#slots.set('default', defaultSlot);
    this.#loadSlot(defaultSlot);
    this.#foregroundSlotId = 'default';
    this.#partialSlotId = null;
    this.#partialVisible = false;
    this.#overlaySlotId = null;
    this.#overlayVisible = false;
    for (const tex of this.#dummyExtraTextures) {
      tex.destroy();
    }
    this.#dummyTexture2D?.destroy();
    this.#dummyUniformBuffer?.destroy();
    this.#uniformStagingBuffer?.destroy();
    this.#bufferUploadStaging?.destroy();
    this.#copyBufferScratch?.destroy();
    for (const entry of this.#rwStorageScratch.values()) {
      entry.buffer.destroy();
    }
    this.#rwStorageScratch.clear();
    for (const entry of this.#vertexScratchBuffers.values()) {
      entry.buffer.destroy();
    }
    this.#vertexScratchBuffers.clear();
    this.#repackCache.clear();
    this.#flushDeferredDestroys();
    this.#indexScratchBuffer?.destroy();
    this.#indexScratchBuffer = null;
    this.#indexScratchCapacity = 0;
    this.#strideScatterPipeline = null;
    this.#byteRepackPipeline = null;
    this.#u8IndexExpandPipeline = null;
    this.#blitUniformBuffer?.destroy();
    this.#partialBlitUniformBuffer?.destroy();
    this.#overlayBlitUniformBuffer?.destroy();
    this.#captureBlitUniformBuffer?.destroy();
    this.#captureTargetTex?.destroy();
    this.#videoBlitUniformBuffer?.destroy();
    this.#dummyExtraTextures = [];
    this.#dummyTextureViews.clear();
    this.#dummyTexture2D = null;
    this.#dummyTexture2DView = null;
    this.#dummyUniformBuffer = null;
    this.#uniformStagingBuffer = null;
    this.#uniformStagingCapacity = 0;
    this.#uniformStagingCursor = 0;
    this.#bufferUploadStaging = null;
    this.#bufferUploadStagingCpu = null;
    this.#bufferUploadStagingCapacity = 0;
    this.#bufferUploadStagingCursor = 0;
    this.#deferredUploadCopies.length = 0;
    this.#activeEncoderUsesStaging = false;
    this.#encoderTouchedPools.clear();
    this.#copyBufferScratch = null;
    this.#copyBufferScratchCapacity = 0;
    this.#blitUniformBuffer = null;
    this.#partialBlitUniformBuffer = null;
    this.#overlayBlitUniformBuffer = null;
    this.#captureBlitUniformBuffer = null;
    this.#captureTargetTex = null;
    this.#captureTargetWidth = 0;
    this.#captureTargetHeight = 0;
    this.#videoBlitUniformBuffer = null;
    this.#blitModule = null;
    this.#depthBlitter = null;
    this.#scaledBlitter = null;
    this.#integerResolver = null;
    this.#blockDecoder = null;
    this.#blitPipeline = null;
    this.#blitAlphaPipeline = null;
    this.#captureBlitPipeline = null;
    this.#blitSampler = null;
    this.#defaultSampler = null;
    this.#dummyComparisonSampler = null;
    this.#videoBlitModule = null;
    this.#noopFragment = null;
    this.#depthResolveModule = null;
    this.#depthResolvePipeline = null;
    this.#clearRenderPipelines();
    this.#computePipelines.clear();
    this.#clearColorPipelines.clear();
    this.#clearColorModules.clear();
    this.#clearDepthModule = null;
    this.#videoBlitPipelines.clear();
    this.#uploadScratch = new Uint8Array(0);
    this.#texUploadScratch = new Uint8Array(0);
    this.#currentGuestRam = null;
    this.#bcnEncoder = null;
    this.#bcTranscoder = null;
    this.#selfTestInitialized = false;
    if (this.#context && typeof this.#context.unconfigure === 'function') {
      try {
        this.#context.unconfigure();
      } catch {
        // Ignore unconfigure errors on detached canvases.
      }
    }
    if (this.#ownsDevice && this.#device && typeof this.#device.destroy === 'function') {
      try {
        this.#device.destroy();
      } catch {
        // Ignore device destroy errors if already lost.
      }
    }
    this.#device = null;
    this.#context = null;
    this.#ownsDevice = false;
  }
}
