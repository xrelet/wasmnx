import { GpuShaderStage } from './gpu_cmd_types.ts';

export interface GlslUniformBinding {
  binding: number;
  name: string;
  blockName: string;
  minBytes: number;
}

export interface GlslTextureBinding {
  binding: number;
  slot: number;
  name: string;
  samplerType: string;
  isDepth: boolean;
}

export interface GlslReadStorageBinding {
  binding: number;
  slot: number;
  name: string;
  wgslName: string;
}

export interface GlslStageVarInfo {
  location: number;
  glslType: string;
  flat: boolean;
}

export interface GlslTranslationResult {
  ok: boolean;
  glsl: string;
  error?: string;
  uniformBindings: GlslUniformBinding[];
  textureBindings: GlslTextureBinding[];
  readStorageBindings: GlslReadStorageBinding[];
  hasStorageBuffers: boolean;
  hasUnsupportedFeatures: boolean;
  warnings: string[];
  vertexInputs: GlslStageVarInfo[];
  stageOutputs: GlslStageVarInfo[];
  stageInputs: GlslStageVarInfo[];
}

export interface WgslToGlslOptions {
  flipY?: boolean;
}

type ScalarKind = 'f32' | 'i32' | 'u32' | 'bool';

type WgslType =
  | { kind: 'scalar'; name: ScalarKind }
  | { kind: 'vec'; len: 2 | 3 | 4; elem: ScalarKind }
  | { kind: 'mat'; cols: 2 | 3 | 4; rows: 2 | 3 | 4 }
  | { kind: 'array'; elem: WgslType; count: number | null }
  | { kind: 'texture'; texKind: string; sampledType?: ScalarKind }
  | { kind: 'sampler'; comparison: boolean }
  | { kind: 'ptr'; space: string; inner: WgslType }
  | { kind: 'struct'; name: string }
  | { kind: 'void' }
  | { kind: 'unknown' };

interface ParsedAttr {
  name: string;
  args: string[];
}

interface StructFieldInfo {
  wgslName: string;
  glslName: string;
  type: WgslType;
  location: number | null;
  builtin: string | null;
  flat: boolean;
}

interface StructDeclInfo {
  wgslName: string;
  glslName: string;
  fields: StructFieldInfo[];
  hasIoAttrs: boolean;
}

interface FuncParamInfo {
  wgslName: string;
  glslName: string;
  type: WgslType;
  location: number | null;
  builtin: string | null;
  flat: boolean;
  isPtr: boolean;
}

interface HelperFuncSig {
  glslName: string;
  retType: WgslType;
  params: FuncParamInfo[];
}

interface TypedExpr {
  code: string;
  type: WgslType;
  isAbstractInt?: boolean;
  rawInt?: string;
  readStorageVar?: string;
}

interface ReadStorageVarInfo {
  wgslName: string;
  samplerName: string;
  helperName: string;
  elemType: WgslType;
}

type TokKind = 'eof' | 'ident' | 'number' | 'punct';

interface Token {
  kind: TokKind;
  text: string;
}

const GLSL_RESERVED = new Set<string>([
  'attribute',
  'const',
  'uniform',
  'varying',
  'buffer',
  'shared',
  'coherent',
  'volatile',
  'restrict',
  'readonly',
  'writeonly',
  'layout',
  'centroid',
  'flat',
  'smooth',
  'noperspective',
  'patch',
  'sample',
  'in',
  'out',
  'inout',
  'invariant',
  'precise',
  'lowp',
  'mediump',
  'highp',
  'precision',
  'input',
  'output',
  'active',
  'asm',
  'class',
  'union',
  'enum',
  'typedef',
  'template',
  'this',
  'resource',
  'goto',
  'inline',
  'noinline',
  'public',
  'static',
  'extern',
  'external',
  'interface',
  'long',
  'short',
  'double',
  'half',
  'fixed',
  'unsigned',
  'superp',
  'hvec2',
  'hvec3',
  'hvec4',
  'dvec2',
  'dvec3',
  'dvec4',
  'fvec2',
  'fvec3',
  'fvec4',
  'filter',
  'sizeof',
  'cast',
  'namespace',
  'using',
  'common',
  'partition',
  'subroutine',
  'texture',
  'sampler2D',
  'sampler3D',
  'samplerCube',
  'sampler2DArray',
  'sampler2DShadow',
  'samplerCubeShadow',
  'isampler2D',
  'usampler2D',
  'float',
  'int',
  'uint',
  'vec2',
  'vec3',
  'vec4',
  'ivec2',
  'ivec3',
  'ivec4',
  'uvec2',
  'uvec3',
  'uvec4',
  'bvec2',
  'bvec3',
  'bvec4',
  'mat2',
  'mat3',
  'mat4',
]);

const SHORT_VEC_TYPES: Readonly<Record<string, WgslType>> = {
  vec2f: { kind: 'vec', len: 2, elem: 'f32' },
  vec3f: { kind: 'vec', len: 3, elem: 'f32' },
  vec4f: { kind: 'vec', len: 4, elem: 'f32' },
  vec2i: { kind: 'vec', len: 2, elem: 'i32' },
  vec3i: { kind: 'vec', len: 3, elem: 'i32' },
  vec4i: { kind: 'vec', len: 4, elem: 'i32' },
  vec2u: { kind: 'vec', len: 2, elem: 'u32' },
  vec3u: { kind: 'vec', len: 3, elem: 'u32' },
  vec4u: { kind: 'vec', len: 4, elem: 'u32' },
  vec2b: { kind: 'vec', len: 2, elem: 'bool' },
  vec3b: { kind: 'vec', len: 3, elem: 'bool' },
  vec4b: { kind: 'vec', len: 4, elem: 'bool' },
  vec2h: { kind: 'vec', len: 2, elem: 'f32' },
  vec3h: { kind: 'vec', len: 3, elem: 'f32' },
  vec4h: { kind: 'vec', len: 4, elem: 'f32' },
  mat2x2f: { kind: 'mat', cols: 2, rows: 2 },
  mat2x3f: { kind: 'mat', cols: 2, rows: 3 },
  mat2x4f: { kind: 'mat', cols: 2, rows: 4 },
  mat3x2f: { kind: 'mat', cols: 3, rows: 2 },
  mat3x3f: { kind: 'mat', cols: 3, rows: 3 },
  mat3x4f: { kind: 'mat', cols: 3, rows: 4 },
  mat4x2f: { kind: 'mat', cols: 4, rows: 2 },
  mat4x3f: { kind: 'mat', cols: 4, rows: 3 },
  mat4x4f: { kind: 'mat', cols: 4, rows: 4 },
};

const GENERIC_TYPE_HEADS = new Set<string>([
  'vec2',
  'vec3',
  'vec4',
  'mat2x2',
  'mat2x3',
  'mat2x4',
  'mat3x2',
  'mat3x3',
  'mat3x4',
  'mat4x2',
  'mat4x3',
  'mat4x4',
  'array',
]);

function sanitizeIdent(name: string): string {
  if (GLSL_RESERVED.has(name)) {
    return `_w_${name}`;
  }
  if (name.startsWith('gl_') || name.startsWith('__')) {
    return `_w_${name}`;
  }
  return name;
}

function isIntegerWgslType(t: WgslType): boolean {
  if (t.kind === 'scalar') {
    return t.name === 'i32' || t.name === 'u32';
  }
  if (t.kind === 'vec') {
    return t.elem === 'i32' || t.elem === 'u32';
  }
  return false;
}

function isFloatWgslType(t: WgslType): boolean {
  if (t.kind === 'scalar') {
    return t.name === 'f32';
  }
  if (t.kind === 'vec') {
    return t.elem === 'f32';
  }
  return t.kind === 'mat';
}

function scalarToGlsl(s: ScalarKind): string {
  switch (s) {
    case 'f32':
      return 'float';
    case 'i32':
      return 'int';
    case 'u32':
      return 'uint';
    case 'bool':
      return 'bool';
  }
}

function vecToGlsl(len: 2 | 3 | 4, elem: ScalarKind): string {
  switch (elem) {
    case 'f32':
      return `vec${len}`;
    case 'i32':
      return `ivec${len}`;
    case 'u32':
      return `uvec${len}`;
    case 'bool':
      return `bvec${len}`;
  }
}

function typeToGlsl(t: WgslType, structMap: Map<string, StructDeclInfo>): string {
  switch (t.kind) {
    case 'scalar':
      return scalarToGlsl(t.name);
    case 'vec':
      return vecToGlsl(t.len, t.elem);
    case 'mat':
      return t.cols === t.rows ? `mat${t.cols}` : `mat${t.cols}x${t.rows}`;
    case 'array': {
      const elem = typeToGlsl(t.elem, structMap);
      return t.count !== null ? `${elem}[${t.count}]` : elem;
    }
    case 'struct':
      return structMap.get(t.name)?.glslName ?? sanitizeIdent(t.name);
    case 'void':
      return 'void';
    case 'ptr':
      return typeToGlsl(t.inner, structMap);
    default:
      return 'float';
  }
}

function formatGlslDecl(
  t: WgslType,
  varName: string,
  structMap: Map<string, StructDeclInfo>,
): string {
  const dims: string[] = [];
  let cur: WgslType = t;
  while (cur.kind === 'array') {
    dims.push(cur.count !== null ? `[${cur.count}]` : '[]');
    cur = cur.elem;
  }
  return `${typeToGlsl(cur, structMap)} ${varName}${dims.join('')}`;
}

function estimateUniformTypeBytes(t: WgslType, structMap: Map<string, StructDeclInfo>): number {
  switch (t.kind) {
    case 'scalar':
      return 4;
    case 'vec':
      return t.len === 2 ? 8 : 16;
    case 'mat':
      return t.cols * 16;
    case 'array': {
      const elemBytes = Math.max(16, estimateUniformTypeBytes(t.elem, structMap));
      return elemBytes * Math.max(1, t.count ?? 1);
    }
    case 'struct': {
      const s = structMap.get(t.name);
      if (!s) return 16;
      let total = 0;
      for (const f of s.fields) {
        const fb = estimateUniformTypeBytes(f.type, structMap);
        const align = fb >= 16 ? 16 : fb >= 8 ? 8 : 4;
        total = Math.ceil(total / align) * align + fb;
      }
      return Math.max(16, Math.ceil(total / 16) * 16);
    }
    default:
      return 16;
  }
}

function tokenizeWgsl(src: string): Token[] {
  const tokens: Token[] = [];
  const n = src.length;
  let i = 0;

  while (i < n) {
    const ch = src[i]!;

    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      i += 1;
      continue;
    }

    if (ch === '/' && i + 1 < n && src[i + 1] === '/') {
      i += 2;
      while (i < n && src[i] !== '\n') i += 1;
      continue;
    }

    if (ch === '/' && i + 1 < n && src[i + 1] === '*') {
      i += 2;
      let depth = 1;
      while (i < n && depth > 0) {
        if (src[i] === '/' && i + 1 < n && src[i + 1] === '*') {
          depth += 1;
          i += 2;
        } else if (src[i] === '*' && i + 1 < n && src[i + 1] === '/') {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      continue;
    }

    if (
      (ch >= 'a' && ch <= 'z') ||
      (ch >= 'A' && ch <= 'Z') ||
      ch === '_'
    ) {
      const start = i;
      i += 1;
      while (i < n) {
        const c = src[i]!;
        if (
          (c >= 'a' && c <= 'z') ||
          (c >= 'A' && c <= 'Z') ||
          (c >= '0' && c <= '9') ||
          c === '_'
        ) {
          i += 1;
        } else {
          break;
        }
      }
      tokens.push({ kind: 'ident', text: src.slice(start, i) });
      continue;
    }

    const nextCh = i + 1 < n ? src[i + 1]! : '';
    if (
      (ch >= '0' && ch <= '9') ||
      (ch === '.' && nextCh >= '0' && nextCh <= '9')
    ) {
      const start = i;
      if (ch === '0' && (nextCh === 'x' || nextCh === 'X')) {
        i += 2;
        while (i < n && /[0-9a-fA-F]/.test(src[i]!)) i += 1;
        if (i < n && (src[i] === 'u' || src[i] === 'i')) i += 1;
      } else {
        while (i < n && src[i]! >= '0' && src[i]! <= '9') i += 1;
        if (i < n && src[i] === '.') {
          i += 1;
          while (i < n && src[i]! >= '0' && src[i]! <= '9') i += 1;
        }
        if (i < n && (src[i] === 'e' || src[i] === 'E')) {
          i += 1;
          if (i < n && (src[i] === '+' || src[i] === '-')) i += 1;
          while (i < n && src[i]! >= '0' && src[i]! <= '9') i += 1;
        }
        if (
          i < n &&
          (src[i] === 'f' || src[i] === 'h' || src[i] === 'u' || src[i] === 'i')
        ) {
          i += 1;
        }
      }
      tokens.push({ kind: 'number', text: src.slice(start, i) });
      continue;
    }

    const tri = src.slice(i, i + 3);
    if (tri === '<<=' || tri === '>>=') {
      tokens.push({ kind: 'punct', text: tri });
      i += 3;
      continue;
    }

    const bi = src.slice(i, i + 2);
    if (
      bi === '->' ||
      bi === '==' ||
      bi === '!=' ||
      bi === '<=' ||
      bi === '>=' ||
      bi === '&&' ||
      bi === '||' ||
      bi === '<<' ||
      bi === '>>' ||
      bi === '++' ||
      bi === '--' ||
      bi === '+=' ||
      bi === '-=' ||
      bi === '*=' ||
      bi === '/=' ||
      bi === '%=' ||
      bi === '&=' ||
      bi === '|=' ||
      bi === '^='
    ) {
      tokens.push({ kind: 'punct', text: bi });
      i += 2;
      continue;
    }

    tokens.push({ kind: 'punct', text: ch });
    i += 1;
  }

  tokens.push({ kind: 'eof', text: '' });
  return tokens;
}

class WgslToGlslTranslator {
  #tokens: Token[];
  #pos = 0;
  #stage: GpuShaderStage;
  #flipY: boolean;

  #warnings: string[] = [];
  #hasStorageBuffers = false;
  #hasUnsupportedFeatures = false;
  #unsupportedReason: string | null = null;

  #typeAliases = new Map<string, WgslType>();
  #structs = new Map<string, StructDeclInfo>();
  #structOrder: string[] = [];
  #uboStructNames = new Set<string>();
  #uniformBindings: GlslUniformBinding[] = [];
  #textureBindings: GlslTextureBinding[] = [];
  #readStorageBindings: GlslReadStorageBinding[] = [];
  #readStorageVars = new Map<string, ReadStorageVarInfo>();
  #readStorageHelperLines: string[] = [];
  #textureTypes = new Map<string, { texKind: string; sampledType?: ScalarKind }>();
  #samplerNames = new Set<string>();
  #globalVarTypes = new Map<string, WgslType>();
  #globalVarRewrites = new Map<string, string>();
  #helperFuncs = new Map<string, HelperFuncSig>();

  #vertexInputs: GlslStageVarInfo[] = [];
  #stageOutputs: GlslStageVarInfo[] = [];
  #stageInputs: GlslStageVarInfo[] = [];

  #uniformDeclLines: string[] = [];
  #textureDeclLines: string[] = [];
  #privateGlobalLines: string[] = [];
  #helperFuncBlocks: string[] = [];
  #stageIoLines: string[] = [];
  #entryMainBody: string | null = null;

  #needExtractU32 = false;
  #needExtractI32 = false;
  #needInsertU32 = false;
  #needReverseU32 = false;
  #needCountBitsU32 = false;
  #needFirstLeadU32 = false;
  #needFirstLeadI32 = false;

  #currentEntryMode: 'none' | 'vertex' | 'fragment' = 'none';
  #currentEntryRetType: WgslType = { kind: 'void' };
  #currentEntryRetLocation: number | null = null;
  #currentEntryRetBuiltin: string | null = null;
  #currentEntryRetStruct: StructDeclInfo | null = null;
  #scopes: Array<Map<string, WgslType>> = [];
  #localRewrites: Array<Map<string, string>> = [];
  #ptrParams = new Set<string>();

  constructor(wgsl: string, stage: GpuShaderStage, options?: WgslToGlslOptions) {
    this.#tokens = tokenizeWgsl(wgsl);
    this.#stage = stage;
    this.#flipY = Boolean(options?.flipY);
  }

  #flagUnsupported(reason: string): void {
    this.#hasUnsupportedFeatures = true;
    this.#warnings.push(reason);
    if (!this.#unsupportedReason) {
      this.#unsupportedReason = reason;
    }
  }

  #peek(offset = 0): Token {
    const idx = this.#pos + offset;
    return idx < this.#tokens.length ? this.#tokens[idx]! : this.#tokens[this.#tokens.length - 1]!;
  }

  #advance(): Token {
    const tok = this.#peek();
    if (this.#pos < this.#tokens.length - 1) {
      this.#pos += 1;
    }
    return tok;
  }

  #match(text: string): boolean {
    if (this.#peek().text === text) {
      this.#advance();
      return true;
    }
    return false;
  }

  #expect(text: string): void {
    const tok = this.#peek();
    if (tok.text !== text) {
      throw new Error(`Expected '${text}', got '${tok.text || 'EOF'}'`);
    }
    this.#advance();
  }

  #consumeCloseAngle(): void {
    const tok = this.#peek();
    if (tok.text === '>') {
      this.#advance();
      return;
    }
    if (tok.text === '>>') {
      this.#tokens[this.#pos] = { kind: 'punct', text: '>' };
      return;
    }
    if (tok.text === '>=') {
      this.#tokens[this.#pos] = { kind: 'punct', text: '=' };
      return;
    }
    if (tok.text === '>>=') {
      this.#tokens[this.#pos] = { kind: 'punct', text: '>=' };
      return;
    }
    throw new Error(`Expected '>', got '${tok.text || 'EOF'}'`);
  }

  #pushScope(): void {
    this.#scopes.push(new Map());
    this.#localRewrites.push(new Map());
  }

  #popScope(): void {
    this.#scopes.pop();
    this.#localRewrites.pop();
  }

  #declareLocal(wgslName: string, type: WgslType, rewrite?: string): void {
    const top = this.#scopes[this.#scopes.length - 1];
    if (top) {
      top.set(wgslName, type);
    }
    if (rewrite !== undefined) {
      const rw = this.#localRewrites[this.#localRewrites.length - 1];
      if (rw) {
        rw.set(wgslName, rewrite);
      }
    }
  }

  #lookupVarType(wgslName: string): WgslType {
    for (let i = this.#scopes.length - 1; i >= 0; i -= 1) {
      const t = this.#scopes[i]!.get(wgslName);
      if (t) return t;
    }
    return this.#globalVarTypes.get(wgslName) ?? { kind: 'unknown' };
  }

  #lookupVarCode(wgslName: string): string {
    for (let i = this.#localRewrites.length - 1; i >= 0; i -= 1) {
      const r = this.#localRewrites[i]!.get(wgslName);
      if (r !== undefined) return r;
    }
    const gr = this.#globalVarRewrites.get(wgslName);
    if (gr !== undefined) return gr;
    return sanitizeIdent(wgslName);
  }

  #parseAttributes(): ParsedAttr[] {
    const attrs: ParsedAttr[] = [];
    while (this.#match('@')) {
      const nameTok = this.#advance();
      const args: string[] = [];
      if (this.#match('(')) {
        let cur = '';
        let depth = 0;
        while (this.#peek().kind !== 'eof') {
          const t = this.#advance();
          if (t.text === '(') {
            depth += 1;
            cur += t.text;
          } else if (t.text === ')') {
            if (depth === 0) {
              if (cur.trim().length > 0) args.push(cur.trim());
              break;
            }
            depth -= 1;
            cur += t.text;
          } else if (t.text === ',' && depth === 0) {
            if (cur.trim().length > 0) args.push(cur.trim());
            cur = '';
          } else {
            cur += cur.length > 0 ? ` ${t.text}` : t.text;
          }
        }
      }
      attrs.push({ name: nameTok.text, args });
    }
    return attrs;
  }

  #parseType(): WgslType {
    const head = this.#advance().text;

    if (head === 'f32' || head === 'f16') return { kind: 'scalar', name: 'f32' };
    if (head === 'i32') return { kind: 'scalar', name: 'i32' };
    if (head === 'u32') return { kind: 'scalar', name: 'u32' };
    if (head === 'bool') return { kind: 'scalar', name: 'bool' };

    const shortAlias = SHORT_VEC_TYPES[head];
    if (shortAlias) return shortAlias;

    if (head === 'vec2' || head === 'vec3' || head === 'vec4') {
      const len = Number(head[3]) as 2 | 3 | 4;
      let elem: ScalarKind = 'f32';
      if (this.#match('<')) {
        const inner = this.#parseType();
        this.#consumeCloseAngle();
        if (inner.kind === 'scalar') elem = inner.name;
      }
      return { kind: 'vec', len, elem };
    }

    const matMatch = /^mat([234])x([234])$/.exec(head);
    if (matMatch) {
      const cols = Number(matMatch[1]) as 2 | 3 | 4;
      const rows = Number(matMatch[2]) as 2 | 3 | 4;
      if (this.#match('<')) {
        this.#parseType();
        this.#consumeCloseAngle();
      }
      return { kind: 'mat', cols, rows };
    }

    if (head === 'array') {
      this.#expect('<');
      const elem = this.#parseType();
      let count: number | null = null;
      if (this.#match(',')) {
        const countTok = this.#advance().text;
        count = parseInt(countTok.replace(/[ui]$/i, ''), 0);
        if (!Number.isFinite(count) || count < 1) {
          count = 1;
        }
      }
      this.#consumeCloseAngle();
      return { kind: 'array', elem, count };
    }

    if (head === 'atomic') {
      this.#flagUnsupported('Atomic types (atomic<T>) are not supported by WebGL2');
      if (this.#match('<')) {
        const inner = this.#parseType();
        this.#consumeCloseAngle();
        return inner;
      }
      return { kind: 'scalar', name: 'u32' };
    }

    if (head === 'ptr') {
      this.#expect('<');
      const space = this.#advance().text;
      this.#expect(',');
      const inner = this.#parseType();
      if (this.#match(',')) {
        this.#advance(); // optional access mode
      }
      this.#consumeCloseAngle();
      return { kind: 'ptr', space, inner };
    }

    if (head === 'sampler') {
      return { kind: 'sampler', comparison: false };
    }
    if (head === 'sampler_comparison') {
      return { kind: 'sampler', comparison: true };
    }

    if (head.startsWith('texture_')) {
      let sampledType: ScalarKind | undefined;
      if (this.#match('<')) {
        const first = this.#parseType();
        if (first.kind === 'scalar') sampledType = first.name;
        while (this.#match(',')) {
          this.#advance();
        }
        this.#consumeCloseAngle();
      }
      return { kind: 'texture', texKind: head, sampledType };
    }

    const aliased = this.#typeAliases.get(head);
    if (aliased) return aliased;

    if (this.#structs.has(head)) {
      return { kind: 'struct', name: head };
    }

    return { kind: 'struct', name: head };
  }

  #skipBalancedBraces(): void {
    this.#expect('{');
    let depth = 1;
    while (this.#peek().kind !== 'eof' && depth > 0) {
      const t = this.#advance();
      if (t.text === '{') depth += 1;
      else if (t.text === '}') depth -= 1;
    }
  }

  #parseStructDecl(): void {
    this.#expect('struct');
    const wgslName = this.#advance().text;
    const glslName = sanitizeIdent(wgslName);
    this.#expect('{');

    const fields: StructFieldInfo[] = [];
    let hasIoAttrs = false;

    while (this.#peek().kind !== 'eof' && this.#peek().text !== '}') {
      const attrs = this.#parseAttributes();
      const fieldName = this.#advance().text;
      this.#expect(':');
      const fieldType = this.#parseType();
      this.#match(',');

      let location: number | null = null;
      let builtin: string | null = null;
      let flat = isIntegerWgslType(fieldType);

      for (const a of attrs) {
        if (a.name === 'location' && a.args[0] !== undefined) {
          location = Number(a.args[0]);
          hasIoAttrs = true;
        } else if (a.name === 'builtin' && a.args[0] !== undefined) {
          builtin = a.args[0];
          hasIoAttrs = true;
        } else if (a.name === 'interpolate' && a.args[0] === 'flat') {
          flat = true;
        }
      }

      fields.push({
        wgslName: fieldName,
        glslName: sanitizeIdent(fieldName),
        type: fieldType,
        location,
        builtin,
        flat,
      });
    }

    this.#expect('}');
    this.#match(';');

    this.#structs.set(wgslName, { wgslName, glslName, fields, hasIoAttrs });
    this.#structOrder.push(wgslName);
  }

  #parseModuleVar(attrs: ParsedAttr[]): void {
    this.#expect('var');
    let addrSpace = '';
    let accessMode = '';
    if (this.#match('<')) {
      addrSpace = this.#advance().text;
      if (this.#match(',')) {
        accessMode = this.#advance().text;
      }
      while (this.#match(',')) {
        this.#advance();
      }
      this.#consumeCloseAngle();
    }

    const varName = this.#advance().text;
    let varType: WgslType = { kind: 'unknown' };
    if (this.#match(':')) {
      varType = this.#parseType();
    }

    let initExpr: TypedExpr | null = null;
    if (this.#match('=')) {
      initExpr = this.#parseExpression();
      if (varType.kind === 'unknown') {
        varType = initExpr.type;
      }
    }
    this.#match(';');

    let binding = 0;
    for (const a of attrs) {
      if (a.name === 'binding' && a.args[0] !== undefined) {
        binding = Number(a.args[0]);
      }
    }

    if (addrSpace === 'storage') {
      this.#hasStorageBuffers = true;
      if (accessMode === 'read_write') {
        this.#flagUnsupported(
          `Writable storage buffer var<storage, read_write> '${varName}' is not supported by WebGL2`,
        );
        return;
      }
      if (
        varType.kind !== 'array' ||
        !(
          (varType.elem.kind === 'scalar' &&
            (varType.elem.name === 'u32' ||
              varType.elem.name === 'i32' ||
              varType.elem.name === 'f32')) ||
          (varType.elem.kind === 'vec' &&
            varType.elem.len === 4 &&
            (varType.elem.elem === 'u32' ||
              varType.elem.elem === 'i32' ||
              varType.elem.elem === 'f32'))
        )
      ) {
        this.#flagUnsupported(
          `Storage buffer var<storage> '${varName}' element type is not supported by WebGL2`,
        );
        return;
      }
      const stageTag = this.#stage === GpuShaderStage.Vertex ? 'vs' : 'fs';
      const slot = binding >= 16 ? binding - 16 : binding;
      const samplerName = `_ssbo_${stageTag}_s${slot}`;
      const helperName = `_read_ssbo_${stageTag}_s${slot}`;
      this.#readStorageBindings.push({
        binding,
        slot,
        name: samplerName,
        wgslName: varName,
      });
      this.#readStorageVars.set(varName, {
        wgslName: varName,
        samplerName,
        helperName,
        elemType: varType.elem,
      });
      this.#globalVarTypes.set(varName, varType);
      this.#textureDeclLines.push(`uniform highp usampler2D ${samplerName};`);
      if (varType.elem.kind === 'scalar') {
        const retGlsl = scalarToGlsl(varType.elem.name);
        const convert =
          varType.elem.name === 'f32'
            ? 'uintBitsToFloat(w)'
            : varType.elem.name === 'i32'
              ? 'int(w)'
              : 'w';
        this.#readStorageHelperLines.push(
          `${retGlsl} ${helperName}(uint idx) {\n` +
            `  uint w = texelFetch(${samplerName}, ivec2(int(idx & 1023u), int(idx >> 10u)), 0).r;\n` +
            `  return ${convert};\n` +
            `}`,
        );
      } else {
        const vecElem = varType.elem.elem;
        const retGlsl = vecToGlsl(4, vecElem);
        const convert =
          vecElem === 'f32'
            ? 'uintBitsToFloat(v)'
            : vecElem === 'i32'
              ? 'ivec4(v)'
              : 'v';
        this.#readStorageHelperLines.push(
          `${retGlsl} ${helperName}(uint idx) {\n` +
            `  uint b = idx << 2u;\n` +
            `  uint w0 = texelFetch(${samplerName}, ivec2(int(b & 1023u), int(b >> 10u)), 0).r;\n` +
            `  uint w1 = texelFetch(${samplerName}, ivec2(int((b + 1u) & 1023u), int((b + 1u) >> 10u)), 0).r;\n` +
            `  uint w2 = texelFetch(${samplerName}, ivec2(int((b + 2u) & 1023u), int((b + 2u) >> 10u)), 0).r;\n` +
            `  uint w3 = texelFetch(${samplerName}, ivec2(int((b + 3u) & 1023u), int((b + 3u) >> 10u)), 0).r;\n` +
            `  uvec4 v = uvec4(w0, w1, w2, w3);\n` +
            `  return ${convert};\n` +
            `}`,
        );
      }
      return;
    }

    if (addrSpace === 'workgroup') {
      this.#flagUnsupported(`Workgroup shared memory var<workgroup> '${varName}' is not supported by WebGL2`);
      return;
    }

    if (addrSpace === 'uniform') {
      const stageTag = this.#stage === GpuShaderStage.Vertex ? 'vs' : 'fs';
      const blockName = `ubo_${stageTag}_b${binding}`;
      const glslVar = sanitizeIdent(varName);
      const minBytes = estimateUniformTypeBytes(varType, this.#structs);
      this.#uniformBindings.push({
        binding,
        name: varName,
        blockName,
        minBytes,
      });
      this.#globalVarTypes.set(varName, varType);

      if (varType.kind === 'struct') {
        const s = this.#structs.get(varType.name);
        if (s) {
          this.#uboStructNames.add(s.wgslName);
          const fieldLines = s.fields.map(
            (f) => `  ${formatGlslDecl(f.type, f.glslName, this.#structs)};`,
          );
          this.#uniformDeclLines.push(
            `layout(std140) uniform ${blockName} {\n${fieldLines.join('\n')}\n} ${glslVar};`,
          );
        } else {
          this.#uniformDeclLines.push(
            `layout(std140) uniform ${blockName} {\n  vec4 data[1];\n} ${glslVar};`,
          );
        }
      } else if (varType.kind === 'array') {
        const instName = `_ubo_${glslVar}`;
        this.#globalVarRewrites.set(varName, `${instName}.data`);
        const fieldDecl = formatGlslDecl(varType, 'data', this.#structs);
        this.#uniformDeclLines.push(
          `layout(std140) uniform ${blockName} {\n  ${fieldDecl};\n} ${instName};`,
        );
      } else {
        const instName = `_ubo_${glslVar}`;
        this.#globalVarRewrites.set(varName, `${instName}._val`);
        const fieldDecl = formatGlslDecl(varType, '_val', this.#structs);
        this.#uniformDeclLines.push(
          `layout(std140) uniform ${blockName} {\n  ${fieldDecl};\n} ${instName};`,
        );
      }
      return;
    }

    if (varType.kind === 'texture') {
      const tk = varType.texKind;
      if (
        tk.startsWith('texture_storage_') ||
        tk.startsWith('texture_multisampled_') ||
        tk === 'texture_external'
      ) {
        this.#flagUnsupported(`Texture type '${tk}' for '${varName}' is not supported by WebGL2`);
        return;
      }

      let samplerType = 'sampler2D';
      let isDepth = false;
      if (tk === 'texture_depth_2d') {
        samplerType = 'sampler2DShadow';
        isDepth = true;
      } else if (tk === 'texture_depth_cube' || tk === 'texture_depth_cube_array') {
        samplerType = 'samplerCubeShadow';
        isDepth = true;
        if (tk === 'texture_depth_cube_array') {
          this.#warnings.push(`Downgraded ${tk} '${varName}' to samplerCubeShadow in WebGL2`);
        }
      } else if (tk === 'texture_depth_2d_array') {
        samplerType = 'sampler2DArrayShadow';
        isDepth = true;
      } else if (tk === 'texture_cube' || tk === 'texture_cube_array') {
        samplerType = 'samplerCube';
        if (tk === 'texture_cube_array') {
          this.#warnings.push(`Downgraded ${tk} '${varName}' to samplerCube in WebGL2`);
        }
      } else if (tk === 'texture_3d') {
        if (varType.sampledType === 'i32') samplerType = 'isampler3D';
        else if (varType.sampledType === 'u32') samplerType = 'usampler3D';
        else samplerType = 'sampler3D';
      } else if (tk === 'texture_2d_array') {
        if (varType.sampledType === 'i32') samplerType = 'isampler2DArray';
        else if (varType.sampledType === 'u32') samplerType = 'usampler2DArray';
        else samplerType = 'sampler2DArray';
      } else if (tk === 'texture_2d' || tk === 'texture_1d') {
        if (varType.sampledType === 'i32') samplerType = 'isampler2D';
        else if (varType.sampledType === 'u32') samplerType = 'usampler2D';
        else samplerType = 'sampler2D';
      }

      const baseGlslName = sanitizeIdent(varName);
      // Separate vertex and fragment sampler uniform names so both stages can bind distinct
      // textures to the same NVN texture slot (e.g. slot 0) without colliding in GLSL's
      // program-global uniform namespace.
      const glslName =
        this.#stage === GpuShaderStage.Vertex ? `_vs_${baseGlslName}` : baseGlslName;
      this.#textureTypes.set(varName, { texKind: tk, sampledType: varType.sampledType });
      this.#textureTypes.set(glslName, { texKind: tk, sampledType: varType.sampledType });
      if (glslName !== varName) {
        this.#globalVarRewrites.set(varName, glslName);
      }
      this.#globalVarTypes.set(varName, varType);
      this.#textureBindings.push({
        binding,
        slot: binding >> 1,
        name: glslName,
        samplerType,
        isDepth,
      });
      this.#textureDeclLines.push(`uniform highp ${samplerType} ${glslName};`);
      return;
    }

    if (varType.kind === 'sampler') {
      this.#samplerNames.add(varName);
      this.#globalVarTypes.set(varName, varType);
      return;
    }

    // var<private> or module-level var
    const glslVar = sanitizeIdent(varName);
    this.#globalVarTypes.set(varName, varType);
    const decl = formatGlslDecl(varType, glslVar, this.#structs);
    this.#privateGlobalLines.push(initExpr ? `${decl} = ${initExpr.code};` : `${decl};`);
  }

  #parseModuleConst(): void {
    this.#advance(); // const / override
    const varName = this.#advance().text;
    let varType: WgslType = { kind: 'unknown' };
    if (this.#match(':')) {
      varType = this.#parseType();
    }
    let initExpr: TypedExpr | null = null;
    if (this.#match('=')) {
      initExpr = this.#parseExpression();
      if (varType.kind === 'unknown') {
        varType = initExpr.type;
      }
    }
    this.#match(';');

    const glslVar = sanitizeIdent(varName);
    this.#globalVarTypes.set(varName, varType);
    const decl = formatGlslDecl(varType, glslVar, this.#structs);
    const rhs = initExpr ? this.#coerceExpr(initExpr, varType) : null;
    this.#privateGlobalLines.push(rhs ? `const ${decl} = ${rhs};` : `${decl};`);
  }

  #parseFunction(attrs: ParsedAttr[]): void {
    this.#expect('fn');
    const fnName = this.#advance().text;

    let stageKind: 'none' | 'vertex' | 'fragment' | 'compute' = 'none';
    for (const a of attrs) {
      if (a.name === 'vertex') stageKind = 'vertex';
      else if (a.name === 'fragment') stageKind = 'fragment';
      else if (a.name === 'compute') stageKind = 'compute';
    }

    if (stageKind === 'compute') {
      if (this.#stage === GpuShaderStage.Compute) {
        this.#flagUnsupported('Compute shaders (@compute) are not supported by WebGL2');
      }
      this.#skipFunctionSignatureAndBody();
      return;
    }

    this.#expect('(');
    const params: FuncParamInfo[] = [];
    while (this.#peek().kind !== 'eof' && this.#peek().text !== ')') {
      const pAttrs = this.#parseAttributes();
      const pName = this.#advance().text;
      this.#expect(':');
      const rawType = this.#parseType();
      this.#match(',');

      const isPtr = rawType.kind === 'ptr';
      const pType = isPtr ? rawType.inner : rawType;
      let location: number | null = null;
      let builtin: string | null = null;
      let flat = isIntegerWgslType(pType);

      for (const a of pAttrs) {
        if (a.name === 'location' && a.args[0] !== undefined) location = Number(a.args[0]);
        else if (a.name === 'builtin' && a.args[0] !== undefined) builtin = a.args[0];
        else if (a.name === 'interpolate' && a.args[0] === 'flat') flat = true;
      }

      params.push({
        wgslName: pName,
        glslName: sanitizeIdent(pName),
        type: pType,
        location,
        builtin,
        flat,
        isPtr,
      });
    }
    this.#expect(')');

    let retType: WgslType = { kind: 'void' };
    let retLocation: number | null = null;
    let retBuiltin: string | null = null;
    let retFlat = false;

    if (this.#match('->')) {
      const rAttrs = this.#parseAttributes();
      retType = this.#parseType();
      retFlat = isIntegerWgslType(retType);
      for (const a of rAttrs) {
        if (a.name === 'location' && a.args[0] !== undefined) retLocation = Number(a.args[0]);
        else if (a.name === 'builtin' && a.args[0] !== undefined) retBuiltin = a.args[0];
        else if (a.name === 'interpolate' && a.args[0] === 'flat') retFlat = true;
      }
    }

    // Skip entry points belonging to the other stage in combined modules
    if (
      (stageKind === 'vertex' && this.#stage !== GpuShaderStage.Vertex) ||
      (stageKind === 'fragment' && this.#stage !== GpuShaderStage.Fragment)
    ) {
      this.#skipBalancedBraces();
      return;
    }

    if (stageKind === 'none') {
      const glslFnName = sanitizeIdent(fnName);
      this.#helperFuncs.set(fnName, { glslName: glslFnName, retType, params });

      this.#currentEntryMode = 'none';
      this.#ptrParams.clear();
      this.#pushScope();

      const paramDecls: string[] = [];
      for (const p of params) {
        this.#declareLocal(p.wgslName, p.type);
        if (p.isPtr) {
          this.#ptrParams.add(p.wgslName);
          paramDecls.push(`inout ${formatGlslDecl(p.type, p.glslName, this.#structs)}`);
        } else {
          paramDecls.push(formatGlslDecl(p.type, p.glslName, this.#structs));
        }
      }

      const bodyLines = this.#parseBlockStatements(1);
      this.#popScope();
      this.#ptrParams.clear();

      const retGlsl = typeToGlsl(retType, this.#structs);
      this.#helperFuncBlocks.push(
        `${retGlsl} ${glslFnName}(${paramDecls.join(', ')}) {\n${bodyLines.join('\n')}\n}`,
      );
      return;
    }

    // Entry point matching this.#stage
    this.#currentEntryMode = stageKind;
    this.#currentEntryRetType = retType;
    this.#currentEntryRetLocation = retLocation;
    this.#currentEntryRetBuiltin = retBuiltin;
    this.#currentEntryRetStruct =
      retType.kind === 'struct' ? (this.#structs.get(retType.name) ?? null) : null;

    this.#ptrParams.clear();
    this.#pushScope();

    const prologueLines: string[] = [];
    const seenInputLocs = new Set<number>();
    const seenOutputLocs = new Set<number>();

    const emitStageInput = (loc: number, type: WgslType, flat: boolean): string => {
      const glslType = typeToGlsl(type, this.#structs);
      if (stageKind === 'vertex') {
        const varName = `_in_loc${loc}`;
        if (!seenInputLocs.has(loc)) {
          seenInputLocs.add(loc);
          this.#vertexInputs.push({ location: loc, glslType, flat });
          this.#stageIoLines.push(`layout(location = ${loc}) in ${glslType} ${varName};`);
        }
        return varName;
      }
      const varName = `_v_loc${loc}`;
      if (!seenInputLocs.has(loc)) {
        seenInputLocs.add(loc);
        this.#stageInputs.push({ location: loc, glslType, flat });
        this.#stageIoLines.push(`${flat ? 'flat ' : ''}in ${glslType} ${varName};`);
      }
      return varName;
    };

    const emitStageOutput = (loc: number, type: WgslType, flat: boolean): void => {
      const glslType = typeToGlsl(type, this.#structs);
      if (seenOutputLocs.has(loc)) return;
      seenOutputLocs.add(loc);
      this.#stageOutputs.push({ location: loc, glslType, flat });
      if (stageKind === 'vertex') {
        this.#stageIoLines.push(`${flat ? 'flat ' : ''}out ${glslType} _v_loc${loc};`);
      } else {
        this.#stageIoLines.push(`layout(location = ${loc}) out ${glslType} _frag_out${loc};`);
      }
    };

    const builtinInputExpr = (builtin: string): string => {
      if (builtin === 'vertex_index') return 'uint(gl_VertexID)';
      if (builtin === 'instance_index') return 'uint(gl_InstanceID)';
      if (builtin === 'position') return 'gl_FragCoord';
      if (builtin === 'front_facing') return 'gl_FrontFacing';
      if (builtin === 'sample_index') return '0u';
      return '0u';
    };

    // Process entry parameters
    for (const p of params) {
      if (p.location !== null) {
        const ioName = emitStageInput(p.location, p.type, p.flat);
        this.#declareLocal(p.wgslName, p.type, ioName);
      } else if (p.builtin !== null) {
        this.#declareLocal(p.wgslName, p.type, builtinInputExpr(p.builtin));
      } else if (p.type.kind === 'struct') {
        const s = this.#structs.get(p.type.name);
        this.#declareLocal(p.wgslName, p.type);
        if (s) {
          prologueLines.push(`  ${s.glslName} ${p.glslName};`);
          for (const f of s.fields) {
            if (f.location !== null) {
              const ioName = emitStageInput(f.location, f.type, f.flat);
              prologueLines.push(`  ${p.glslName}.${f.glslName} = ${ioName};`);
            } else if (f.builtin !== null) {
              prologueLines.push(
                `  ${p.glslName}.${f.glslName} = ${builtinInputExpr(f.builtin)};`,
              );
            }
          }
        }
      } else {
        this.#declareLocal(p.wgslName, p.type);
      }
    }

    // Declare stage outputs
    if (this.#currentEntryRetStruct) {
      for (const f of this.#currentEntryRetStruct.fields) {
        if (f.location !== null) {
          emitStageOutput(f.location, f.type, f.flat);
        }
      }
    } else if (retLocation !== null) {
      emitStageOutput(retLocation, retType, retFlat);
    }

    const bodyLines = this.#parseBlockStatements(1);
    this.#popScope();
    this.#currentEntryMode = 'none';

    const allLines = [...prologueLines, ...bodyLines];
    this.#entryMainBody = `void main() {\n${allLines.join('\n')}\n}`;
  }

  #skipFunctionSignatureAndBody(): void {
    if (this.#match('(')) {
      let depth = 1;
      while (this.#peek().kind !== 'eof' && depth > 0) {
        const t = this.#advance();
        if (t.text === '(') depth += 1;
        else if (t.text === ')') depth -= 1;
      }
    }
    while (this.#peek().kind !== 'eof' && this.#peek().text !== '{') {
      this.#advance();
    }
    if (this.#peek().text === '{') {
      this.#skipBalancedBraces();
    }
  }

  #parseBlockStatements(indent: number): string[] {
    this.#expect('{');
    this.#pushScope();
    const lines: string[] = [];
    while (this.#peek().kind !== 'eof' && this.#peek().text !== '}') {
      const stmtLines = this.#parseStatement(indent);
      for (const l of stmtLines) {
        lines.push(l);
      }
    }
    this.#expect('}');
    this.#popScope();
    return lines;
  }

  #parseStatement(indent: number): string[] {
    const pad = '  '.repeat(indent);
    const tok = this.#peek();

    if (tok.text === ';') {
      this.#advance();
      return [];
    }

    if (tok.text === '{') {
      const inner = this.#parseBlockStatements(indent + 1);
      return [`${pad}{`, ...inner, `${pad}}`];
    }

    if (tok.text === 'var' || tok.text === 'let' || tok.text === 'const') {
      return [this.#parseLocalVarDecl(pad)];
    }

    if (tok.text === 'if') {
      return this.#parseIfStmt(indent);
    }

    if (tok.text === 'loop') {
      this.#advance();
      const body = this.#parseBlockStatements(indent + 1);
      return [`${pad}while (true) {`, ...body, `${pad}}`];
    }

    if (tok.text === 'while') {
      this.#advance();
      const cond = this.#parseCondExpr();
      const body = this.#parseBlockStatements(indent + 1);
      return [`${pad}while (${cond}) {`, ...body, `${pad}}`];
    }

    if (tok.text === 'for') {
      return this.#parseForStmt(indent);
    }

    if (tok.text === 'switch') {
      return this.#parseSwitchStmt(indent);
    }

    if (tok.text === 'return') {
      return this.#parseReturnStmt(pad);
    }

    if (tok.text === 'break') {
      this.#advance();
      this.#match(';');
      return [`${pad}break;`];
    }

    if (tok.text === 'continue') {
      this.#advance();
      this.#match(';');
      return [`${pad}continue;`];
    }

    if (tok.text === 'discard') {
      this.#advance();
      this.#match(';');
      return [`${pad}discard;`];
    }

    // Phony assignment `_ = expr;`
    if (tok.text === '_' && this.#peek(1).text === '=') {
      this.#advance(); // _
      this.#advance(); // =
      this.#parseExpression();
      this.#match(';');
      return [];
    }

    const expr = this.#parseExpression();
    this.#match(';');
    if (expr.code.length === 0) {
      return [];
    }
    return [`${pad}${expr.code};`];
  }

  #parseLocalVarDecl(pad: string): string {
    const kw = this.#advance().text; // var | let | const
    if (this.#match('<')) {
      // Optional `var<function>`
      while (this.#peek().kind !== 'eof' && this.#peek().text !== '>') {
        this.#advance();
      }
      this.#consumeCloseAngle();
    }
    const wgslName = this.#advance().text;
    let varType: WgslType = { kind: 'unknown' };
    if (this.#match(':')) {
      varType = this.#parseType();
    }
    let init: TypedExpr | null = null;
    if (this.#match('=')) {
      init = this.#parseExpression();
      if (varType.kind === 'unknown') {
        varType = init.type;
      }
    }
    this.#match(';');

    const glslName = sanitizeIdent(wgslName);
    this.#declareLocal(wgslName, varType);
    const decl = formatGlslDecl(varType, glslName, this.#structs);
    const prefix = kw === 'const' ? 'const ' : '';
    if (init) {
      const rhs = this.#coerceExpr(init, varType);
      return `${pad}${prefix}${decl} = ${rhs};`;
    }
    return `${pad}${prefix}${decl};`;
  }

  #parseCondExpr(): string {
    if (this.#match('(')) {
      const e = this.#parseExpression();
      this.#expect(')');
      return e.code;
    }
    const e = this.#parseExpression();
    return e.code;
  }

  #parseIfStmt(indent: number): string[] {
    const pad = '  '.repeat(indent);
    this.#expect('if');
    const cond = this.#parseCondExpr();
    const thenBody = this.#parseBlockStatements(indent + 1);
    const lines = [`${pad}if (${cond}) {`, ...thenBody, `${pad}}`];

    while (this.#match('else')) {
      if (this.#peek().text === 'if') {
        this.#advance();
        const elifCond = this.#parseCondExpr();
        const elifBody = this.#parseBlockStatements(indent + 1);
        lines[lines.length - 1] = `${pad}} else if (${elifCond}) {`;
        lines.push(...elifBody, `${pad}}`);
      } else {
        const elseBody = this.#parseBlockStatements(indent + 1);
        lines[lines.length - 1] = `${pad}} else {`;
        lines.push(...elseBody, `${pad}}`);
        break;
      }
    }
    return lines;
  }

  #parseForStmt(indent: number): string[] {
    const pad = '  '.repeat(indent);
    this.#expect('for');
    this.#expect('(');
    this.#pushScope();

    let initPart = '';
    if (this.#peek().text !== ';') {
      if (this.#peek().text === 'var' || this.#peek().text === 'let') {
        initPart = this.#parseLocalVarDecl('').replace(/;$/, '');
      } else {
        initPart = this.#parseExpression().code;
        this.#match(';');
      }
    } else {
      this.#advance();
    }

    let condPart = '';
    if (this.#peek().text !== ';') {
      condPart = this.#parseExpression().code;
    }
    this.#expect(';');

    let stepPart = '';
    if (this.#peek().text !== ')') {
      stepPart = this.#parseExpression().code;
    }
    this.#expect(')');

    const body = this.#parseBlockStatements(indent + 1);
    this.#popScope();
    return [`${pad}for (${initPart}; ${condPart}; ${stepPart}) {`, ...body, `${pad}}`];
  }

  #parseSwitchStmt(indent: number): string[] {
    const pad = '  '.repeat(indent);
    const cpad = '  '.repeat(indent + 1);
    this.#expect('switch');
    let selectorExpr: TypedExpr;
    if (this.#match('(')) {
      selectorExpr = this.#parseExpression();
      this.#expect(')');
    } else {
      selectorExpr = this.#parseExpression();
    }
    this.#expect('{');

    const lines = [`${pad}switch (${selectorExpr.code}) {`];
    while (this.#peek().kind !== 'eof' && this.#peek().text !== '}') {
      if (this.#match('case')) {
        const labels: string[] = [];
        let hasDefault = false;
        while (this.#peek().kind !== 'eof') {
          if (this.#match('default')) {
            hasDefault = true;
          } else {
            const val = this.#parseExpression();
            labels.push(this.#coerceExpr(val, selectorExpr.type));
          }
          if (!this.#match(',')) break;
        }
        this.#match(':');
        const labelPrefix = [
          ...labels.map((v) => `${cpad}case ${v}:`),
          ...(hasDefault ? [`${cpad}default:`] : []),
        ];
        const body =
          this.#peek().text === '{'
            ? this.#parseBlockStatements(indent + 2)
            : this.#parseStatement(indent + 2);
        const lastTrimmed = body.length > 0 ? body[body.length - 1]!.trim() : '';
        const needsBreak =
          !lastTrimmed.startsWith('break;') &&
          !lastTrimmed.startsWith('continue;') &&
          !lastTrimmed.startsWith('return');
        lines.push(...labelPrefix, `${cpad}{`, ...body, `${cpad}}`);
        if (needsBreak) {
          lines.push(`${cpad}break;`);
        }
      } else if (this.#match('default')) {
        this.#match(':');
        const body =
          this.#peek().text === '{'
            ? this.#parseBlockStatements(indent + 2)
            : this.#parseStatement(indent + 2);
        const lastTrimmed = body.length > 0 ? body[body.length - 1]!.trim() : '';
        const needsBreak =
          !lastTrimmed.startsWith('break;') &&
          !lastTrimmed.startsWith('continue;') &&
          !lastTrimmed.startsWith('return');
        lines.push(`${cpad}default:`, `${cpad}{`, ...body, `${cpad}}`);
        if (needsBreak) {
          lines.push(`${cpad}break;`);
        }
      } else {
        this.#advance();
      }
    }
    this.#expect('}');
    lines.push(`${pad}}`);
    return lines;
  }

  #parseReturnStmt(pad: string): string[] {
    this.#expect('return');
    const hasExpr = this.#peek().text !== ';' && this.#peek().text !== '}';
    const retExpr = hasExpr ? this.#parseExpression() : null;
    this.#match(';');

    if (this.#currentEntryMode === 'none') {
      return [retExpr ? `${pad}return ${retExpr.code};` : `${pad}return;`];
    }

    const lines: string[] = [];
    if (this.#currentEntryRetStruct && retExpr) {
      const simpleIdent = /^[A-Za-z_][A-Za-z0-9_]*$/.test(retExpr.code);
      const targetVar = simpleIdent ? retExpr.code : '_wgsl_ret';
      if (!simpleIdent) {
        lines.push(`${pad}${this.#currentEntryRetStruct.glslName} ${targetVar} = ${retExpr.code};`);
      }
      for (const f of this.#currentEntryRetStruct.fields) {
        if (f.builtin === 'position' && this.#currentEntryMode === 'vertex') {
          lines.push(`${pad}gl_Position = ${targetVar}.${f.glslName};`);
          if (this.#flipY) {
            lines.push(`${pad}gl_Position.y = -gl_Position.y;`);
          }
        } else if (f.builtin === 'frag_depth' && this.#currentEntryMode === 'fragment') {
          lines.push(`${pad}gl_FragDepth = ${targetVar}.${f.glslName};`);
        } else if (f.location !== null) {
          if (this.#currentEntryMode === 'vertex') {
            lines.push(`${pad}_v_loc${f.location} = ${targetVar}.${f.glslName};`);
          } else {
            lines.push(`${pad}_frag_out${f.location} = ${targetVar}.${f.glslName};`);
          }
        }
      }
      lines.push(`${pad}return;`);
      return lines;
    }

    if (retExpr) {
      if (this.#currentEntryRetBuiltin === 'position' && this.#currentEntryMode === 'vertex') {
        lines.push(`${pad}gl_Position = ${retExpr.code};`);
        if (this.#flipY) {
          lines.push(`${pad}gl_Position.y = -gl_Position.y;`);
        }
      } else if (
        this.#currentEntryRetBuiltin === 'frag_depth' &&
        this.#currentEntryMode === 'fragment'
      ) {
        lines.push(`${pad}gl_FragDepth = ${retExpr.code};`);
      } else if (this.#currentEntryRetLocation !== null) {
        const coerced = this.#coerceExpr(retExpr, this.#currentEntryRetType);
        if (this.#currentEntryMode === 'vertex') {
          lines.push(`${pad}_v_loc${this.#currentEntryRetLocation} = ${coerced};`);
        } else {
          lines.push(`${pad}_frag_out${this.#currentEntryRetLocation} = ${coerced};`);
        }
      }
    }
    lines.push(`${pad}return;`);
    return lines;
  }

  #coerceExpr(expr: TypedExpr, target: WgslType): string {
    if (!expr.isAbstractInt || expr.rawInt === undefined) {
      return expr.code;
    }
    if (target.kind === 'scalar') {
      if (target.name === 'u32') return `${expr.rawInt}u`;
      if (target.name === 'f32') return `${expr.rawInt}.0`;
    }
    return expr.code;
  }

  #coerceBinaryPair(lhs: TypedExpr, rhs: TypedExpr): [string, string, WgslType] {
    let lCode = lhs.code;
    let rCode = rhs.code;
    let resType = lhs.type.kind !== 'unknown' ? lhs.type : rhs.type;

    if (lhs.isAbstractInt && lhs.rawInt !== undefined && rhs.type.kind !== 'unknown') {
      const rElem =
        rhs.type.kind === 'scalar'
          ? rhs.type.name
          : rhs.type.kind === 'vec'
            ? rhs.type.elem
            : null;
      if (rElem === 'u32') lCode = `${lhs.rawInt}u`;
      else if (rElem === 'f32') lCode = `${lhs.rawInt}.0`;
      resType = rhs.type;
    } else if (rhs.isAbstractInt && rhs.rawInt !== undefined && lhs.type.kind !== 'unknown') {
      const lElem =
        lhs.type.kind === 'scalar'
          ? lhs.type.name
          : lhs.type.kind === 'vec'
            ? lhs.type.elem
            : null;
      if (lElem === 'u32') rCode = `${rhs.rawInt}u`;
      else if (lElem === 'f32') rCode = `${rhs.rawInt}.0`;
      resType = lhs.type;
    } else if (lhs.type.kind === 'scalar' && rhs.type.kind === 'vec') {
      resType = rhs.type;
    } else if (lhs.type.kind === 'mat' && rhs.type.kind === 'vec') {
      resType = { kind: 'vec', len: lhs.type.rows, elem: 'f32' };
    } else if (lhs.type.kind === 'vec' && rhs.type.kind === 'mat') {
      resType = { kind: 'vec', len: rhs.type.cols, elem: 'f32' };
    }

    return [lCode, rCode, resType];
  }

  #parseExpression(): TypedExpr {
    return this.#parseAssignment();
  }

  #parseAssignment(): TypedExpr {
    const lhs = this.#parseLogicalOr();
    const op = this.#peek().text;
    if (
      op === '=' ||
      op === '+=' ||
      op === '-=' ||
      op === '*=' ||
      op === '/=' ||
      op === '%=' ||
      op === '&=' ||
      op === '|=' ||
      op === '^=' ||
      op === '<<=' ||
      op === '>>='
    ) {
      this.#advance();
      const rhs = this.#parseAssignment();
      const rCode = this.#coerceExpr(rhs, lhs.type);
      return { code: `${lhs.code} ${op} ${rCode}`, type: lhs.type };
    }
    return lhs;
  }

  #parseLogicalOr(): TypedExpr {
    let left = this.#parseLogicalAnd();
    while (this.#match('||')) {
      const right = this.#parseLogicalAnd();
      left = { code: `(${left.code} || ${right.code})`, type: { kind: 'scalar', name: 'bool' } };
    }
    return left;
  }

  #parseLogicalAnd(): TypedExpr {
    let left = this.#parseBitOr();
    while (this.#match('&&')) {
      const right = this.#parseBitOr();
      left = { code: `(${left.code} && ${right.code})`, type: { kind: 'scalar', name: 'bool' } };
    }
    return left;
  }

  #parseBitOr(): TypedExpr {
    let left = this.#parseBitXor();
    while (this.#match('|')) {
      const right = this.#parseBitXor();
      const [l, r, t] = this.#coerceBinaryPair(left, right);
      left = { code: `(${l} | ${r})`, type: t };
    }
    return left;
  }

  #parseBitXor(): TypedExpr {
    let left = this.#parseBitAnd();
    while (this.#match('^')) {
      const right = this.#parseBitAnd();
      const [l, r, t] = this.#coerceBinaryPair(left, right);
      left = { code: `(${l} ^ ${r})`, type: t };
    }
    return left;
  }

  #parseBitAnd(): TypedExpr {
    let left = this.#parseEquality();
    while (this.#match('&')) {
      const right = this.#parseEquality();
      const [l, r, t] = this.#coerceBinaryPair(left, right);
      left = { code: `(${l} & ${r})`, type: t };
    }
    return left;
  }

  #parseEquality(): TypedExpr {
    let left = this.#parseRelational();
    while (this.#peek().text === '==' || this.#peek().text === '!=') {
      const op = this.#advance().text;
      const right = this.#parseRelational();
      const [l, r] = this.#coerceBinaryPair(left, right);
      const isVec = left.type.kind === 'vec' || right.type.kind === 'vec';
      if (isVec) {
        const len = left.type.kind === 'vec' ? left.type.len : (right.type as { len: 2 | 3 | 4 }).len;
        const fn = op === '==' ? 'equal' : 'notEqual';
        left = { code: `${fn}(${l}, ${r})`, type: { kind: 'vec', len, elem: 'bool' } };
      } else {
        left = { code: `(${l} ${op} ${r})`, type: { kind: 'scalar', name: 'bool' } };
      }
    }
    return left;
  }

  #parseRelational(): TypedExpr {
    let left = this.#parseShift();
    while (
      this.#peek().text === '<' ||
      this.#peek().text === '>' ||
      this.#peek().text === '<=' ||
      this.#peek().text === '>='
    ) {
      const op = this.#advance().text;
      const right = this.#parseShift();
      const [l, r] = this.#coerceBinaryPair(left, right);
      const isVec = left.type.kind === 'vec' || right.type.kind === 'vec';
      if (isVec) {
        const len = left.type.kind === 'vec' ? left.type.len : (right.type as { len: 2 | 3 | 4 }).len;
        const fn =
          op === '<'
            ? 'lessThan'
            : op === '<='
              ? 'lessThanEqual'
              : op === '>'
                ? 'greaterThan'
                : 'greaterThanEqual';
        left = { code: `${fn}(${l}, ${r})`, type: { kind: 'vec', len, elem: 'bool' } };
      } else {
        left = { code: `(${l} ${op} ${r})`, type: { kind: 'scalar', name: 'bool' } };
      }
    }
    return left;
  }

  #parseShift(): TypedExpr {
    let left = this.#parseAdditive();
    while (this.#peek().text === '<<' || this.#peek().text === '>>') {
      const op = this.#advance().text;
      const right = this.#parseAdditive();
      const rCode =
        right.isAbstractInt && right.rawInt !== undefined ? `${right.rawInt}u` : right.code;
      left = { code: `(${left.code} ${op} ${rCode})`, type: left.type };
    }
    return left;
  }

  #parseAdditive(): TypedExpr {
    let left = this.#parseMultiplicative();
    while (this.#peek().text === '+' || this.#peek().text === '-') {
      const op = this.#advance().text;
      const right = this.#parseMultiplicative();
      const [l, r, t] = this.#coerceBinaryPair(left, right);
      left = { code: `(${l} ${op} ${r})`, type: t };
    }
    return left;
  }

  #parseMultiplicative(): TypedExpr {
    let left = this.#parseUnary();
    while (
      this.#peek().text === '*' ||
      this.#peek().text === '/' ||
      this.#peek().text === '%'
    ) {
      const op = this.#advance().text;
      const right = this.#parseUnary();
      const [l, r, t] = this.#coerceBinaryPair(left, right);
      if (op === '%' && isFloatWgslType(t)) {
        left = { code: `((${l}) - (${r}) * trunc((${l}) / (${r})))`, type: t };
      } else {
        left = { code: `(${l} ${op} ${r})`, type: t };
      }
    }
    return left;
  }

  #parseUnary(): TypedExpr {
    const t = this.#peek().text;
    if (t === '-') {
      this.#advance();
      const inner = this.#parseUnary();
      if (inner.isAbstractInt && inner.rawInt !== undefined) {
        return {
          code: `-${inner.rawInt}`,
          type: { kind: 'scalar', name: 'i32' },
          isAbstractInt: true,
          rawInt: `-${inner.rawInt}`,
        };
      }
      return { code: `(-${inner.code})`, type: inner.type };
    }
    if (t === '+') {
      this.#advance();
      return this.#parseUnary();
    }
    if (t === '!') {
      this.#advance();
      const inner = this.#parseUnary();
      if (inner.type.kind === 'vec') {
        return { code: `not(${inner.code})`, type: inner.type };
      }
      return { code: `(!${inner.code})`, type: { kind: 'scalar', name: 'bool' } };
    }
    if (t === '~') {
      this.#advance();
      const inner = this.#parseUnary();
      return { code: `(~${inner.code})`, type: inner.type };
    }
    if (t === '&') {
      // Address-of for ptr<function, T> helper parameters -> pass directly to GLSL inout param
      this.#advance();
      return this.#parseUnary();
    }
    if (t === '*') {
      // Pointer dereference for ptr<function, T> -> direct identifier in GLSL
      this.#advance();
      return this.#parseUnary();
    }
    return this.#parsePostfix();
  }

  #parsePostfix(): TypedExpr {
    let cur = this.#parsePrimary();
    while (this.#peek().kind !== 'eof') {
      if (this.#match('[')) {
        const idx = this.#parseExpression();
        this.#expect(']');
        if (cur.readStorageVar) {
          const rs = this.#readStorageVars.get(cur.readStorageVar);
          if (rs) {
            const idxU32 =
              idx.type.kind === 'scalar' && idx.type.name === 'u32' && !idx.isAbstractInt
                ? idx.code
                : `uint(${idx.code})`;
            cur = { code: `${rs.helperName}(${idxU32})`, type: rs.elemType };
            continue;
          }
        }
        let elemType: WgslType = { kind: 'unknown' };
        if (cur.type.kind === 'array') elemType = cur.type.elem;
        else if (cur.type.kind === 'vec') elemType = { kind: 'scalar', name: cur.type.elem };
        else if (cur.type.kind === 'mat')
          elemType = { kind: 'vec', len: cur.type.rows, elem: 'f32' };
        cur = { code: `${cur.code}[${idx.code}]`, type: elemType };
        continue;
      }
      if (this.#match('.')) {
        const field = this.#advance().text;
        let fieldType: WgslType = { kind: 'unknown' };
        let fieldCode = field;
        if (cur.type.kind === 'struct') {
          const s = this.#structs.get(cur.type.name);
          const f = s?.fields.find((item) => item.wgslName === field);
          if (f) {
            fieldType = f.type;
            fieldCode = f.glslName;
          } else {
            fieldCode = sanitizeIdent(field);
          }
        } else if (cur.type.kind === 'vec') {
          if (field.length === 1) {
            fieldType = { kind: 'scalar', name: cur.type.elem };
          } else if (field.length >= 2 && field.length <= 4) {
            fieldType = {
              kind: 'vec',
              len: field.length as 2 | 3 | 4,
              elem: cur.type.elem,
            };
          }
        }
        cur = { code: `${cur.code}.${fieldCode}`, type: fieldType };
        continue;
      }
      if (this.#match('++')) {
        cur = { code: `${cur.code}++`, type: cur.type };
        continue;
      }
      if (this.#match('--')) {
        cur = { code: `${cur.code}--`, type: cur.type };
        continue;
      }
      break;
    }
    return cur;
  }

  #parseCallArgs(): TypedExpr[] {
    const args: TypedExpr[] = [];
    this.#expect('(');
    while (this.#peek().kind !== 'eof' && this.#peek().text !== ')') {
      args.push(this.#parseExpression());
      if (!this.#match(',')) break;
    }
    this.#expect(')');
    return args;
  }

  #parsePrimary(): TypedExpr {
    const tok = this.#peek();

    if (tok.text === '(') {
      this.#advance();
      const inner = this.#parseExpression();
      this.#expect(')');
      return {
        code: `(${inner.code})`,
        type: inner.type,
        isAbstractInt: inner.isAbstractInt,
        rawInt: inner.rawInt,
      };
    }

    if (tok.kind === 'number') {
      this.#advance();
      return this.#translateNumberLiteral(tok.text);
    }

    if (tok.kind === 'ident') {
      const name = this.#advance().text;

      if (name === 'true' || name === 'false') {
        return { code: name, type: { kind: 'scalar', name: 'bool' } };
      }

      // bitcast<T>(expr)
      if (name === 'bitcast' && this.#peek().text === '<') {
        this.#advance(); // <
        const targetType = this.#parseType();
        this.#consumeCloseAngle();
        const args = this.#parseCallArgs();
        const arg = args[0] ?? { code: '0u', type: { kind: 'scalar', name: 'u32' } };
        return this.#emitBitcast(targetType, arg);
      }

      // Generic type constructor: vec4<f32>(...), mat4x4<f32>(...), array<vec2<f32>, 3>(...)
      if (GENERIC_TYPE_HEADS.has(name) && this.#peek().text === '<') {
        this.#pos -= 1; // step back so #parseType parses the full generic type
        const ctorType = this.#parseType();
        const args = this.#parseCallArgs();
        return this.#emitTypeCtor(ctorType, args);
      }

      // Short vector/matrix alias constructors: vec4f(...), vec2u(...), mat4x4f(...)
      const shortAlias = SHORT_VEC_TYPES[name];
      if (shortAlias && this.#peek().text === '(') {
        const args = this.#parseCallArgs();
        return this.#emitTypeCtor(shortAlias, args);
      }

      // Function or constructor call
      if (this.#peek().text === '(') {
        const args = this.#parseCallArgs();
        return this.#emitCall(name, args);
      }

      // Variable / identifier
      if (this.#ptrParams.has(name)) {
        return { code: sanitizeIdent(name), type: this.#lookupVarType(name) };
      }
      if (this.#readStorageVars.has(name)) {
        return {
          code: this.#readStorageVars.get(name)!.samplerName,
          type: this.#lookupVarType(name),
          readStorageVar: name,
        };
      }
      return {
        code: this.#lookupVarCode(name),
        type: this.#lookupVarType(name),
      };
    }

    // Fallback: avoid infinite loop on unexpected token
    this.#advance();
    return { code: '0', type: { kind: 'unknown' } };
  }

  #translateNumberLiteral(raw: string): TypedExpr {
    if (raw.startsWith('0x') || raw.startsWith('0X')) {
      if (raw.endsWith('u')) {
        return { code: raw, type: { kind: 'scalar', name: 'u32' } };
      }
      if (raw.endsWith('i')) {
        return { code: raw.slice(0, -1), type: { kind: 'scalar', name: 'i32' } };
      }
      return {
        code: raw,
        type: { kind: 'scalar', name: 'i32' },
        isAbstractInt: true,
        rawInt: raw,
      };
    }

    if (raw.endsWith('u')) {
      return { code: raw, type: { kind: 'scalar', name: 'u32' } };
    }
    if (raw.endsWith('i')) {
      return { code: raw.slice(0, -1), type: { kind: 'scalar', name: 'i32' } };
    }
    if (raw.endsWith('f') || raw.endsWith('h')) {
      let body = raw.slice(0, -1);
      if (!body.includes('.') && !body.includes('e') && !body.includes('E')) {
        body += '.0';
      }
      return { code: body, type: { kind: 'scalar', name: 'f32' } };
    }
    if (raw.includes('.') || raw.includes('e') || raw.includes('E')) {
      let body = raw;
      if (body.startsWith('.')) body = `0${body}`;
      if (body.endsWith('.')) body = `${body}0`;
      return { code: body, type: { kind: 'scalar', name: 'f32' } };
    }
    return {
      code: raw,
      type: { kind: 'scalar', name: 'i32' },
      isAbstractInt: true,
      rawInt: raw,
    };
  }

  #emitBitcast(target: WgslType, arg: TypedExpr): TypedExpr {
    const targetElem: ScalarKind =
      target.kind === 'scalar'
        ? target.name
        : target.kind === 'vec'
          ? target.elem
          : 'f32';
    const srcElem: ScalarKind | null =
      arg.type.kind === 'scalar'
        ? arg.type.name
        : arg.type.kind === 'vec'
          ? arg.type.elem
          : null;

    if (targetElem === 'f32') {
      if (srcElem === 'f32') return { code: `(${arg.code})`, type: target };
      if (srcElem === 'i32') return { code: `intBitsToFloat(${arg.code})`, type: target };
      return { code: `uintBitsToFloat(${arg.code})`, type: target };
    }
    if (targetElem === 'u32') {
      if (srcElem === 'u32') return { code: `(${arg.code})`, type: target };
      if (srcElem === 'i32') {
        const castName = target.kind === 'vec' ? `uvec${target.len}` : 'uint';
        return { code: `${castName}(${arg.code})`, type: target };
      }
      return { code: `floatBitsToUint(${arg.code})`, type: target };
    }
    if (targetElem === 'i32') {
      if (srcElem === 'i32') return { code: `(${arg.code})`, type: target };
      if (srcElem === 'u32') {
        const castName = target.kind === 'vec' ? `ivec${target.len}` : 'int';
        return { code: `${castName}(${arg.code})`, type: target };
      }
      return { code: `floatBitsToInt(${arg.code})`, type: target };
    }
    return { code: `(${arg.code})`, type: target };
  }

  #emitTypeCtor(ctorType: WgslType, args: TypedExpr[]): TypedExpr {
    const glslType = typeToGlsl(ctorType, this.#structs);
    if (ctorType.kind === 'array') {
      const coerced = args.map((a) => this.#coerceExpr(a, ctorType.elem));
      return { code: `${glslType}(${coerced.join(', ')})`, type: ctorType };
    }
    const elemTarget: WgslType =
      ctorType.kind === 'vec'
        ? { kind: 'scalar', name: ctorType.elem }
        : ctorType.kind === 'mat'
          ? { kind: 'scalar', name: 'f32' }
          : ctorType;
    const coerced = args.map((a) => this.#coerceExpr(a, elemTarget));
    return { code: `${glslType}(${coerced.join(', ')})`, type: ctorType };
  }

  #emitCall(name: string, args: TypedExpr[]): TypedExpr {
    // Scalar casts
    if (name === 'f32' || name === 'f16') {
      return {
        code: `float(${args.map((a) => a.code).join(', ')})`,
        type: { kind: 'scalar', name: 'f32' },
      };
    }
    if (name === 'i32') {
      return {
        code: `int(${args.map((a) => a.code).join(', ')})`,
        type: { kind: 'scalar', name: 'i32' },
      };
    }
    if (name === 'u32') {
      return {
        code: `uint(${args.map((a) => a.code).join(', ')})`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }
    if (name === 'bool') {
      return {
        code: `bool(${args.map((a) => a.code).join(', ')})`,
        type: { kind: 'scalar', name: 'bool' },
      };
    }

    // Untyped vec2/vec3/vec4 constructors (infer element type from arguments!)
    if (name === 'vec2' || name === 'vec3' || name === 'vec4') {
      const len = Number(name[3]) as 2 | 3 | 4;
      let elem: ScalarKind = 'f32';
      for (const a of args) {
        if (a.type.kind === 'scalar' && !a.isAbstractInt) {
          elem = a.type.name;
          break;
        }
        if (a.type.kind === 'vec') {
          elem = a.type.elem;
          break;
        }
      }
      const vecType: WgslType = { kind: 'vec', len, elem };
      return this.#emitTypeCtor(vecType, args);
    }

    // Struct constructor
    const structDecl = this.#structs.get(name);
    if (structDecl) {
      const coerced = args.map((a, idx) =>
        idx < structDecl.fields.length ? this.#coerceExpr(a, structDecl.fields[idx]!.type) : a.code,
      );
      return {
        code: `${structDecl.glslName}(${coerced.join(', ')})`,
        type: { kind: 'struct', name },
      };
    }

    // WGSL select(falseVal, trueVal, cond) -> ((cond) ? (trueVal) : (falseVal))
    if (name === 'select' && args.length === 3) {
      const fVal = args[0]!;
      const tVal = args[1]!;
      const cond = args[2]!;
      const [fc, tc, resType] = this.#coerceBinaryPair(fVal, tVal);
      if (cond.type.kind === 'vec') {
        return { code: `mix(${fc}, ${tc}, ${cond.code})`, type: resType };
      }
      return { code: `((${cond.code}) ? (${tc}) : (${fc}))`, type: resType };
    }

    // WGSL fma(a, b, c) -> ((a) * (b) + (c))
    if (name === 'fma' && args.length === 3) {
      const a = args[0]!;
      const b = args[1]!;
      const c = args[2]!;
      return {
        code: `((${a.code}) * (${b.code}) + (${c.code}))`,
        type: a.type.kind !== 'unknown' ? a.type : { kind: 'scalar', name: 'f32' },
      };
    }

    // WGSL saturate(x) -> clamp(x, 0.0, 1.0)
    if (name === 'saturate' && args.length === 1) {
      const x = args[0]!;
      return {
        code: `clamp(${x.code}, 0.0, 1.0)`,
        type: x.type.kind !== 'unknown' ? x.type : { kind: 'scalar', name: 'f32' },
      };
    }

    // Renamed builtins
    if (name === 'inverseSqrt' && args.length === 1) {
      return { code: `inversesqrt(${args[0]!.code})`, type: args[0]!.type };
    }
    if (name === 'atan2' && args.length === 2) {
      return { code: `atan(${args[0]!.code}, ${args[1]!.code})`, type: args[0]!.type };
    }
    if (name === 'dpdx' || name === 'dpdxFine' || name === 'dpdxCoarse') {
      return { code: `dFdx(${args[0]?.code ?? '0.0'})`, type: args[0]?.type ?? { kind: 'scalar', name: 'f32' } };
    }
    if (name === 'dpdy' || name === 'dpdyFine' || name === 'dpdyCoarse') {
      return { code: `dFdy(${args[0]?.code ?? '0.0'})`, type: args[0]?.type ?? { kind: 'scalar', name: 'f32' } };
    }
    if (name === 'fwidth' || name === 'fwidthFine' || name === 'fwidthCoarse') {
      return { code: `fwidth(${args[0]?.code ?? '0.0'})`, type: args[0]?.type ?? { kind: 'scalar', name: 'f32' } };
    }
    if (name === 'pack2x16float' && args.length === 1) {
      return { code: `packHalf2x16(${args[0]!.code})`, type: { kind: 'scalar', name: 'u32' } };
    }
    if (name === 'unpack2x16float' && args.length === 1) {
      return {
        code: `unpackHalf2x16(${args[0]!.code})`,
        type: { kind: 'vec', len: 2, elem: 'f32' },
      };
    }

    // Bitfield helpers (not available in GLSL ES 3.00)
    if (name === 'extractBits' && args.length === 3) {
      const isSigned = args[0]!.type.kind === 'scalar' && args[0]!.type.name === 'i32';
      const off = this.#coerceExpr(args[1]!, { kind: 'scalar', name: 'u32' });
      const cnt = this.#coerceExpr(args[2]!, { kind: 'scalar', name: 'u32' });
      if (isSigned) {
        this.#needExtractI32 = true;
        return {
          code: `_wgsl_extractBits_i32(${args[0]!.code}, ${off}, ${cnt})`,
          type: { kind: 'scalar', name: 'i32' },
        };
      }
      this.#needExtractU32 = true;
      return {
        code: `_wgsl_extractBits_u32(${args[0]!.code}, ${off}, ${cnt})`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }
    if (name === 'insertBits' && args.length === 4) {
      this.#needInsertU32 = true;
      const off = this.#coerceExpr(args[2]!, { kind: 'scalar', name: 'u32' });
      const cnt = this.#coerceExpr(args[3]!, { kind: 'scalar', name: 'u32' });
      return {
        code: `_wgsl_insertBits_u32(${args[0]!.code}, ${args[1]!.code}, ${off}, ${cnt})`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }
    if (name === 'reverseBits' && args.length === 1) {
      this.#needReverseU32 = true;
      return {
        code: `_wgsl_reverseBits_u32(${args[0]!.code})`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }
    if (name === 'countOneBits' && args.length === 1) {
      this.#needCountBitsU32 = true;
      return {
        code: `_wgsl_countOneBits_u32(${args[0]!.code})`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }
    if (name === 'firstLeadingBit' && args.length === 1) {
      const isSigned = args[0]!.type.kind === 'scalar' && args[0]!.type.name === 'i32';
      if (isSigned) {
        this.#needFirstLeadI32 = true;
        return {
          code: `_wgsl_firstLeadingBit_i32(${args[0]!.code})`,
          type: { kind: 'scalar', name: 'i32' },
        };
      }
      this.#needFirstLeadU32 = true;
      return {
        code: `_wgsl_firstLeadingBit_u32(${args[0]!.code})`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }

    if (name === 'arrayLength' && args.length === 1 && args[0]!.readStorageVar) {
      const rs = this.#readStorageVars.get(args[0]!.readStorageVar);
      if (rs) {
        const wordsPerElem = rs.elemType.kind === 'vec' ? 4 : 1;
        const sizeExpr = `uint(textureSize(${rs.samplerName}, 0).x * textureSize(${rs.samplerName}, 0).y)`;
        return {
          code: wordsPerElem === 1 ? sizeExpr : `(${sizeExpr} >> 2u)`,
          type: { kind: 'scalar', name: 'u32' },
        };
      }
    }

    // Barriers / atomics -> unsupported in WebGL2
    if (
      name === 'workgroupBarrier' ||
      name === 'storageBarrier' ||
      name.startsWith('atomic')
    ) {
      this.#flagUnsupported(`Builtin '${name}' is not supported by WebGL2`);
      return { code: '0u', type: { kind: 'scalar', name: 'u32' } };
    }

    // Texture operations
    if (name.startsWith('texture')) {
      return this.#emitTextureCall(name, args);
    }

    // Scalar-returning vector math builtins
    if (name === 'dot' || name === 'length' || name === 'distance' || name === 'determinant') {
      return {
        code: `${name}(${args.map((a) => a.code).join(', ')})`,
        type: { kind: 'scalar', name: 'f32' },
      };
    }
    if (name === 'any' || name === 'all') {
      return {
        code: `${name}(${args.map((a) => a.code).join(', ')})`,
        type: { kind: 'scalar', name: 'bool' },
      };
    }

    // User-defined helper function
    const helper = this.#helperFuncs.get(name);
    if (helper) {
      const coerced = args.map((a, idx) =>
        idx < helper.params.length ? this.#coerceExpr(a, helper.params[idx]!.type) : a.code,
      );
      return {
        code: `${helper.glslName}(${coerced.join(', ')})`,
        type: helper.retType,
      };
    }

    // Standard pass-through builtins (`min`, `max`, `clamp`, `mix`, `abs`, `floor`, `ceil`, `round`, `trunc`, `sin`, `cos`, `pow`, `exp2`, `log2`, `sqrt`, `normalize`, `cross`, `fract`, `step`, `smoothstep`, ...)
    const arg0Type = args[0]?.type ?? { kind: 'scalar', name: 'f32' };
    const coerced = args.map((a) => this.#coerceExpr(a, arg0Type));
    return {
      code: `${sanitizeIdent(name)}(${coerced.join(', ')})`,
      type: arg0Type,
    };
  }

  #emitTextureCall(name: string, args: TypedExpr[]): TypedExpr {
    const texArg = args[0];
    const texName = texArg?.code ?? 'tex0';
    const texMeta =
      texArg?.type.kind === 'texture'
        ? { texKind: texArg.type.texKind, sampledType: texArg.type.sampledType }
        : this.#textureTypes.get(texName) ?? { texKind: 'texture_2d', sampledType: 'f32' as ScalarKind };
    const sampledElem: ScalarKind = texMeta.sampledType ?? 'f32';
    const vec4Type: WgslType = { kind: 'vec', len: 4, elem: sampledElem };
    const is1D = texMeta.texKind === 'texture_1d';
    const is3D = texMeta.texKind === 'texture_3d';
    const isCube = texMeta.texKind === 'texture_cube' || texMeta.texKind === 'texture_depth_cube';
    const isCubeArray =
      texMeta.texKind === 'texture_cube_array' || texMeta.texKind === 'texture_depth_cube_array';
    const is2DArray =
      texMeta.texKind === 'texture_2d_array' || texMeta.texKind === 'texture_depth_2d_array';

    if (name === 'textureSample' && args.length >= 3) {
      const uv = args[2]!.code;
      if (is1D) {
        return { code: `texture(${texName}, vec2(${uv}, 0.5))`, type: vec4Type };
      }
      if (isCubeArray) {
        return { code: `texture(${texName}, ${uv})`, type: vec4Type };
      }
      if (is2DArray && args.length >= 4) {
        const layer = args[3]!.code;
        if (args.length >= 5) {
          return {
            code: `textureOffset(${texName}, vec3(${uv}, float(${layer})), ${args[4]!.code})`,
            type: vec4Type,
          };
        }
        return { code: `texture(${texName}, vec3(${uv}, float(${layer})))`, type: vec4Type };
      }
      if (args.length >= 4) {
        return { code: `textureOffset(${texName}, ${uv}, ${args[3]!.code})`, type: vec4Type };
      }
      return { code: `texture(${texName}, ${uv})`, type: vec4Type };
    }

    if (name === 'textureSampleLevel' && args.length >= 4) {
      const uv = args[2]!.code;
      if (is1D) {
        return {
          code: `textureLod(${texName}, vec2(${uv}, 0.5), float(${args[3]!.code}))`,
          type: vec4Type,
        };
      }
      if (isCubeArray && args.length >= 5) {
        return {
          code: `textureLod(${texName}, ${uv}, float(${args[4]!.code}))`,
          type: vec4Type,
        };
      }
      if (is2DArray && args.length >= 5) {
        const layer = args[3]!.code;
        const lod = args[4]!.code;
        if (args.length >= 6) {
          return {
            code: `textureLodOffset(${texName}, vec3(${uv}, float(${layer})), float(${lod}), ${args[5]!.code})`,
            type: vec4Type,
          };
        }
        return {
          code: `textureLod(${texName}, vec3(${uv}, float(${layer})), float(${lod}))`,
          type: vec4Type,
        };
      }
      const lod = args[3]!.code;
      if (args.length >= 5) {
        return {
          code: `textureLodOffset(${texName}, ${uv}, float(${lod}), ${args[4]!.code})`,
          type: vec4Type,
        };
      }
      return { code: `textureLod(${texName}, ${uv}, float(${lod}))`, type: vec4Type };
    }

    if (name === 'textureSampleBias' && args.length >= 4) {
      const uv = args[2]!.code;
      if (isCubeArray && args.length >= 5) {
        return {
          code: `texture(${texName}, ${uv}, float(${args[4]!.code}))`,
          type: vec4Type,
        };
      }
      if (is2DArray && args.length >= 5) {
        const layer = args[3]!.code;
        const bias = args[4]!.code;
        if (args.length >= 6) {
          return {
            code: `textureOffset(${texName}, vec3(${uv}, float(${layer})), ${args[5]!.code}, float(${bias}))`,
            type: vec4Type,
          };
        }
        return {
          code: `texture(${texName}, vec3(${uv}, float(${layer})), float(${bias}))`,
          type: vec4Type,
        };
      }
      const bias = args[3]!.code;
      if (args.length >= 5) {
        return {
          code: `textureOffset(${texName}, ${uv}, ${args[4]!.code}, float(${bias}))`,
          type: vec4Type,
        };
      }
      return { code: `texture(${texName}, ${uv}, float(${bias}))`, type: vec4Type };
    }

    if (name === 'textureSampleGrad' && args.length >= 5) {
      const uv = args[2]!.code;
      if (isCubeArray && args.length >= 6) {
        return {
          code: `textureGrad(${texName}, ${uv}, ${args[4]!.code}, ${args[5]!.code})`,
          type: vec4Type,
        };
      }
      if (is2DArray && args.length >= 6) {
        const layer = args[3]!.code;
        const ddx = args[4]!.code;
        const ddy = args[5]!.code;
        if (args.length >= 7) {
          return {
            code: `textureGradOffset(${texName}, vec3(${uv}, float(${layer})), ${ddx}, ${ddy}, ${args[6]!.code})`,
            type: vec4Type,
          };
        }
        return {
          code: `textureGrad(${texName}, vec3(${uv}, float(${layer})), ${ddx}, ${ddy})`,
          type: vec4Type,
        };
      }
      const ddx = args[3]!.code;
      const ddy = args[4]!.code;
      if (args.length >= 6) {
        return {
          code: `textureGradOffset(${texName}, ${uv}, ${ddx}, ${ddy}, ${args[5]!.code})`,
          type: vec4Type,
        };
      }
      return { code: `textureGrad(${texName}, ${uv}, ${ddx}, ${ddy})`, type: vec4Type };
    }

    if (
      (name === 'textureSampleCompare' || name === 'textureSampleCompareLevel') &&
      args.length >= 4
    ) {
      const uv = args[2]!.code;
      if (isCubeArray && args.length >= 5) {
        return {
          code: `texture(${texName}, vec4(${uv}, float(${args[4]!.code})))`,
          type: { kind: 'scalar', name: 'f32' },
        };
      }
      if (isCube) {
        return {
          code: `texture(${texName}, vec4(${uv}, float(${args[3]!.code})))`,
          type: { kind: 'scalar', name: 'f32' },
        };
      }
      if (is2DArray && args.length >= 5) {
        const layer = args[3]!.code;
        const ref = args[4]!.code;
        return {
          code: `texture(${texName}, vec4(${uv}, float(${layer}), float(${ref})))`,
          type: { kind: 'scalar', name: 'f32' },
        };
      }
      const ref = args[3]!.code;
      return {
        code: `texture(${texName}, vec3(${uv}, float(${ref})))`,
        type: { kind: 'scalar', name: 'f32' },
      };
    }

    if (name === 'textureLoad' && args.length >= 3) {
      if (is1D) {
        return {
          code: `texelFetch(${texName}, ivec2(int(${args[1]!.code}), 0), int(${args[2]!.code}))`,
          type: vec4Type,
        };
      }
      if (is3D) {
        return {
          code: `texelFetch(${texName}, ivec3(${args[1]!.code}), int(${args[2]!.code}))`,
          type: vec4Type,
        };
      }
      if (is2DArray && args.length >= 4) {
        return {
          code: `texelFetch(${texName}, ivec3(ivec2(${args[1]!.code}), int(${args[2]!.code})), int(${args[3]!.code}))`,
          type: vec4Type,
        };
      }
      return {
        code: `texelFetch(${texName}, ivec2(${args[1]!.code}), int(${args[2]!.code}))`,
        type: vec4Type,
      };
    }

    if (name === 'textureDimensions' && args.length >= 1) {
      const lod = args.length >= 2 ? `int(${args[1]!.code})` : '0';
      if (is1D) {
        return {
          code: `uint(textureSize(${texName}, ${lod}).x)`,
          type: { kind: 'scalar', name: 'u32' },
        };
      }
      if (is3D) {
        return {
          code: `uvec3(textureSize(${texName}, ${lod}))`,
          type: { kind: 'vec', len: 3, elem: 'u32' },
        };
      }
      if (is2DArray) {
        return {
          code: `uvec2(textureSize(${texName}, ${lod}).xy)`,
          type: { kind: 'vec', len: 2, elem: 'u32' },
        };
      }
      return {
        code: `uvec2(textureSize(${texName}, ${lod}))`,
        type: { kind: 'vec', len: 2, elem: 'u32' },
      };
    }

    if (name === 'textureNumLevels') {
      return { code: '1u', type: { kind: 'scalar', name: 'u32' } };
    }

    if (name === 'textureNumLayers' && args.length >= 1) {
      if (isCubeArray) {
        return { code: '1u', type: { kind: 'scalar', name: 'u32' } };
      }
      return {
        code: `uint(textureSize(${texName}, 0).z)`,
        type: { kind: 'scalar', name: 'u32' },
      };
    }

    if (name === 'textureGather' && args.length >= 3) {
      // GLSL ES 3.00 lacks textureGather; approximate using center sample component.
      // WGSL has two overloads:
      //   1. Depth: textureGather(tex, samp, coords [, array_index] [, offset])
      //   2. Color: textureGather(component, tex, samp, coords [, array_index] [, offset])
      this.#warnings.push('Approximated textureGather using texture() in WebGL2');
      if (args[0]!.type.kind === 'texture') {
        const gTex = args[0]!.code;
        const gKind = args[0]!.type.texKind;
        const uv = args[2]!.code;
        if (gKind === 'texture_depth_2d_array' && args.length >= 4) {
          return {
            code: `vec4(texture(${gTex}, vec4(${uv}, float(${args[3]!.code}), 0.5)))`,
            type: { kind: 'vec', len: 4, elem: 'f32' },
          };
        }
        if (gKind === 'texture_depth_cube' || gKind === 'texture_depth_cube_array') {
          return {
            code: `vec4(texture(${gTex}, vec4(${uv}, 0.5)))`,
            type: { kind: 'vec', len: 4, elem: 'f32' },
          };
        }
        return {
          code: `vec4(texture(${gTex}, vec3(${uv}, 0.5)))`,
          type: { kind: 'vec', len: 4, elem: 'f32' },
        };
      }
      if (args.length >= 4) {
        const comp = args[0]!.code;
        const gTexArg = args[1]!;
        const gTex = gTexArg.code;
        const gMeta =
          gTexArg.type.kind === 'texture'
            ? { texKind: gTexArg.type.texKind, sampledType: gTexArg.type.sampledType }
            : this.#textureTypes.get(gTex) ?? { texKind: 'texture_2d', sampledType: 'f32' as ScalarKind };
        const gElem: ScalarKind = gMeta.sampledType ?? 'f32';
        const gVec4 = vecToGlsl(4, gElem);
        const uv = args[3]!.code;
        if (gMeta.texKind === 'texture_2d_array' && args.length >= 5) {
          return {
            code: `${gVec4}(texture(${gTex}, vec3(${uv}, float(${args[4]!.code})))[int(${comp})])`,
            type: { kind: 'vec', len: 4, elem: gElem },
          };
        }
        return {
          code: `${gVec4}(texture(${gTex}, ${uv})[int(${comp})])`,
          type: { kind: 'vec', len: 4, elem: gElem },
        };
      }
    }

    if (name === 'textureGatherCompare' && args.length >= 4) {
      this.#warnings.push('Approximated textureGatherCompare using texture() in WebGL2');
      const uv = args[2]!.code;
      if (isCubeArray && args.length >= 5) {
        return {
          code: `vec4(texture(${texName}, vec4(${uv}, float(${args[4]!.code}))))`,
          type: { kind: 'vec', len: 4, elem: 'f32' },
        };
      }
      if (isCube) {
        return {
          code: `vec4(texture(${texName}, vec4(${uv}, float(${args[3]!.code}))))`,
          type: { kind: 'vec', len: 4, elem: 'f32' },
        };
      }
      if (is2DArray && args.length >= 5) {
        return {
          code: `vec4(texture(${texName}, vec4(${uv}, float(${args[3]!.code}), float(${args[4]!.code}))))`,
          type: { kind: 'vec', len: 4, elem: 'f32' },
        };
      }
      const ref = args[3]!.code;
      return {
        code: `vec4(texture(${texName}, vec3(${uv}, float(${ref}))))`,
        type: { kind: 'vec', len: 4, elem: 'f32' },
      };
    }

    this.#flagUnsupported(`Texture builtin '${name}' is not supported by WebGL2`);
    return { code: 'vec4(0.0)', type: vec4Type };
  }

  #buildBitHelperCode(): string[] {
    const out: string[] = [];
    if (this.#needExtractU32) {
      out.push(
        `uint _wgsl_extractBits_u32(uint v, uint off, uint cnt) {\n` +
          `  if (cnt == 0u || off >= 32u) return 0u;\n` +
          `  uint c = min(cnt, 32u - off);\n` +
          `  uint mask = (c >= 32u) ? 0xffffffffu : ((1u << c) - 1u);\n` +
          `  return (v >> off) & mask;\n` +
          `}`,
      );
    }
    if (this.#needExtractI32) {
      out.push(
        `int _wgsl_extractBits_i32(int v, uint off, uint cnt) {\n` +
          `  if (cnt == 0u) return 0;\n` +
          `  if (off >= 32u) return (v < 0) ? -1 : 0;\n` +
          `  uint c = min(cnt, 32u - off);\n` +
          `  if (c >= 32u) return v;\n` +
          `  uint sh = 32u - c;\n` +
          `  return (v << (sh - off)) >> sh;\n` +
          `}`,
      );
    }
    if (this.#needInsertU32) {
      out.push(
        `uint _wgsl_insertBits_u32(uint base, uint ins, uint off, uint cnt) {\n` +
          `  if (cnt == 0u || off >= 32u) return base;\n` +
          `  uint c = min(cnt, 32u - off);\n` +
          `  uint mask = (c >= 32u) ? 0xffffffffu : (((1u << c) - 1u) << off);\n` +
          `  return (base & ~mask) | ((ins << off) & mask);\n` +
          `}`,
      );
    }
    if (this.#needReverseU32) {
      out.push(
        `uint _wgsl_reverseBits_u32(uint x) {\n` +
          `  x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);\n` +
          `  x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);\n` +
          `  x = ((x & 0x0f0f0f0fu) << 4u) | ((x >> 4u) & 0x0f0f0f0fu);\n` +
          `  x = ((x & 0x00ff00ffu) << 8u) | ((x >> 8u) & 0x00ff00ffu);\n` +
          `  return (x << 16u) | (x >> 16u);\n` +
          `}`,
      );
    }
    if (this.#needCountBitsU32) {
      out.push(
        `uint _wgsl_countOneBits_u32(uint x) {\n` +
          `  x = x - ((x >> 1u) & 0x55555555u);\n` +
          `  x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);\n` +
          `  x = (x + (x >> 4u)) & 0x0f0f0f0fu;\n` +
          `  return (x * 0x01010101u) >> 24u;\n` +
          `}`,
      );
    }
    if (this.#needFirstLeadU32 || this.#needFirstLeadI32) {
      out.push(
        `uint _wgsl_firstLeadingBit_u32(uint x) {\n` +
          `  if (x == 0u) return 0xffffffffu;\n` +
          `  uint r = 0u;\n` +
          `  if ((x & 0xffff0000u) != 0u) { x >>= 16u; r += 16u; }\n` +
          `  if ((x & 0x0000ff00u) != 0u) { x >>= 8u; r += 8u; }\n` +
          `  if ((x & 0x000000f0u) != 0u) { x >>= 4u; r += 4u; }\n` +
          `  if ((x & 0x0000000cu) != 0u) { x >>= 2u; r += 2u; }\n` +
          `  if ((x & 0x00000002u) != 0u) { r += 1u; }\n` +
          `  return r;\n` +
          `}`,
      );
    }
    if (this.#needFirstLeadI32) {
      out.push(
        `int _wgsl_firstLeadingBit_i32(int v) {\n` +
          `  if (v == 0 || v == -1) return -1;\n` +
          `  uint x = (v < 0) ? ~uint(v) : uint(v);\n` +
          `  return int(_wgsl_firstLeadingBit_u32(x));\n` +
          `}`,
      );
    }
    return out;
  }

  translate(): GlslTranslationResult {
    if (this.#stage === GpuShaderStage.Compute) {
      this.#flagUnsupported('Compute shaders (@compute) are not supported by WebGL2');
      return this.#buildResult(false, '', this.#unsupportedReason ?? 'Compute shaders unsupported');
    }

    if (this.#stage !== GpuShaderStage.Vertex && this.#stage !== GpuShaderStage.Fragment) {
      this.#flagUnsupported(`Shader stage ${this.#stage} is not supported by WebGL2`);
      return this.#buildResult(false, '', this.#unsupportedReason ?? 'Unsupported shader stage');
    }

    try {
      while (this.#peek().kind !== 'eof') {
        const tok = this.#peek();
        if (tok.text === ';') {
          this.#advance();
          continue;
        }
        if (tok.text === 'diagnostic' || tok.text === 'enable' || tok.text === 'requires') {
          while (this.#peek().kind !== 'eof' && this.#peek().text !== ';') {
            this.#advance();
          }
          this.#match(';');
          continue;
        }
        if (tok.text === 'alias') {
          this.#advance();
          const aliasName = this.#advance().text;
          this.#expect('=');
          const target = this.#parseType();
          this.#match(';');
          this.#typeAliases.set(aliasName, target);
          continue;
        }
        if (tok.text === 'struct') {
          this.#parseStructDecl();
          continue;
        }

        const attrs = this.#parseAttributes();
        const next = this.#peek().text;
        if (next === 'var') {
          this.#parseModuleVar(attrs);
        } else if (next === 'const' || next === 'override') {
          this.#parseModuleConst();
        } else if (next === 'fn') {
          this.#parseFunction(attrs);
        } else if (next === 'struct') {
          this.#parseStructDecl();
        } else {
          this.#advance();
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return this.#buildResult(false, '', `WGSL-to-GLSL parse error: ${msg}`);
    }

    if (this.#hasUnsupportedFeatures) {
      return this.#buildResult(
        false,
        '',
        this.#unsupportedReason ?? 'Shader uses features unsupported by WebGL2',
      );
    }

    if (!this.#entryMainBody) {
      const stageName = this.#stage === GpuShaderStage.Vertex ? '@vertex' : '@fragment';
      return this.#buildResult(false, '', `No ${stageName} entry point found in WGSL module`);
    }

    const sections: string[] = [
      '#version 300 es',
      'precision highp float;\nprecision highp int;',
    ];

    // Emit structs that are NOT solely UBO containers
    const structDefs: string[] = [];
    for (const sName of this.#structOrder) {
      if (this.#uboStructNames.has(sName)) continue;
      const s = this.#structs.get(sName);
      if (!s || s.fields.length === 0) continue;
      const fieldLines = s.fields.map(
        (f) => `  ${formatGlslDecl(f.type, f.glslName, this.#structs)};`,
      );
      structDefs.push(`struct ${s.glslName} {\n${fieldLines.join('\n')}\n};`);
    }
    if (structDefs.length > 0) sections.push(structDefs.join('\n\n'));
    if (this.#uniformDeclLines.length > 0) sections.push(this.#uniformDeclLines.join('\n\n'));
    if (this.#textureDeclLines.length > 0) sections.push(this.#textureDeclLines.join('\n'));
    if (this.#stageIoLines.length > 0) sections.push(this.#stageIoLines.join('\n'));
    if (this.#privateGlobalLines.length > 0) sections.push(this.#privateGlobalLines.join('\n'));

    const bitHelpers = this.#buildBitHelperCode();
    if (bitHelpers.length > 0) sections.push(bitHelpers.join('\n\n'));
    if (this.#readStorageHelperLines.length > 0) {
      sections.push(this.#readStorageHelperLines.join('\n\n'));
    }
    if (this.#helperFuncBlocks.length > 0) sections.push(this.#helperFuncBlocks.join('\n\n'));
    sections.push(this.#entryMainBody);

    return this.#buildResult(true, `${sections.join('\n\n')}\n`);
  }

  #buildResult(ok: boolean, glsl: string, error?: string): GlslTranslationResult {
    return {
      ok,
      glsl,
      error,
      uniformBindings: this.#uniformBindings.sort((a, b) => a.binding - b.binding),
      textureBindings: this.#textureBindings.sort((a, b) => a.binding - b.binding),
      readStorageBindings: this.#readStorageBindings.sort((a, b) => a.binding - b.binding),
      hasStorageBuffers: this.#hasStorageBuffers,
      hasUnsupportedFeatures: this.#hasUnsupportedFeatures,
      warnings: this.#warnings,
      vertexInputs: this.#vertexInputs.sort((a, b) => a.location - b.location),
      stageOutputs: this.#stageOutputs.sort((a, b) => a.location - b.location),
      stageInputs: this.#stageInputs.sort((a, b) => a.location - b.location),
    };
  }
}

export function translateWgslToGlsl300(
  wgsl: string,
  stage: GpuShaderStage,
  options?: WgslToGlslOptions,
): GlslTranslationResult {
  const translator = new WgslToGlslTranslator(wgsl, stage, options);
  return translator.translate();
}
