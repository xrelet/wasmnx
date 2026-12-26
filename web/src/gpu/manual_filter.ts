/** How a shader samples one texture binding that the GPU cannot filter. */
export interface ManualFilter {
  linear: boolean;
  wrapU: GPUAddressMode;
  wrapV: GPUAddressMode;
}

const UNFILTERABLE = /^(?:r|rg|rgba)32float$/;

export const isFloat32Format = (format: string): boolean => UNFILTERABLE.test(format);

const SAMPLE_CALL = /\b(textureSample|textureSampleLevel|textureSampleBias|textureSampleGrad|textureGather)\s*\(/g;

function parseArguments(source: string, start: number): { args: string[]; end: number } | null {
  const args: string[] = [];
  let depth = 0;
  let from = start;
  for (let i = start; i < source.length; i += 1) {
    const c = source[i];
    if (c === '(' || c === '[') depth += 1;
    else if (c === ']') depth -= 1;
    else if (c === ')') {
      if (depth === 0) {
        args.push(source.slice(from, i).trim());
        return { args, end: i + 1 };
      }
      depth -= 1;
    } else if (c === ',' && depth === 0 && !insideTemplate(source, from, i)) {
      args.push(source.slice(from, i).trim());
      from = i + 1;
    }
  }
  return null;
}

/** Whether the comma at `at` separates template parameters, as in `array<f32, 4>`. */
function insideTemplate(source: string, from: number, at: number): boolean {
  const open = /\b(?:array|vec[234]|mat[234]x[234])\s*<[^<>()]*$/.exec(source.slice(from, at));
  return open !== null;
}

function wrapExpression(mode: GPUAddressMode, value: string, size: string): string {
  switch (mode) {
    case 'repeat':
      return `((${value} % ${size}) + ${size}) % ${size}`;
    case 'mirror-repeat':
      return `wasmnx_mirror(${value}, ${size})`;
    default:
      return `clamp(${value}, 0, ${size} - 1)`;
  }
}

function helperSource(name: string, arrayed: boolean, filter: ManualFilter): string {
  const layerParam = arrayed ? ', layer: i32' : '';
  const layerArg = arrayed ? ', layer' : '';
  const load = arrayed
    ? `textureLoad(${name}, q, clamp(layer, 0, i32(textureNumLayers(${name})) - 1), 0)`
    : `textureLoad(${name}, q, 0)`;
  const linear = `
  let p = uv * vec2<f32>(textureDimensions(${name}, 0)) - 0.5;
  let base = vec2<i32>(floor(p)) + offset;
  let f = fract(p);
  let top = mix(wasmnx_texel_${name}(base${layerArg}), wasmnx_texel_${name}(base + vec2<i32>(1, 0)${layerArg}), f.x);
  let bottom = mix(wasmnx_texel_${name}(base + vec2<i32>(0, 1)${layerArg}), wasmnx_texel_${name}(base + vec2<i32>(1, 1)${layerArg}), f.x);
  return mix(top, bottom, f.y);`;
  const nearest = `
  let p = uv * vec2<f32>(textureDimensions(${name}, 0));
  return wasmnx_texel_${name}(vec2<i32>(floor(p)) + offset${layerArg});`;
  return `
fn wasmnx_texel_${name}(p: vec2<i32>${layerParam}) -> vec4<f32> {
  let size = vec2<i32>(textureDimensions(${name}, 0));
  let q = vec2<i32>(${wrapExpression(filter.wrapU, 'p.x', 'size.x')}, ${wrapExpression(filter.wrapV, 'p.y', 'size.y')});
  return ${load};
}
fn wasmnx_sample_${name}(uv: vec2<f32>${layerParam}, offset: vec2<i32>) -> vec4<f32> {${filter.linear ? linear : nearest}
}
fn wasmnx_gather_${name}(component: i32, uv: vec2<f32>${layerParam}, offset: vec2<i32>) -> vec4<f32> {
  let base = vec2<i32>(floor(uv * vec2<f32>(textureDimensions(${name}, 0)) - 0.5)) + offset;
  return vec4<f32>(
    wasmnx_texel_${name}(base + vec2<i32>(0, 1)${layerArg})[component],
    wasmnx_texel_${name}(base + vec2<i32>(1, 1)${layerArg})[component],
    wasmnx_texel_${name}(base + vec2<i32>(1, 0)${layerArg})[component],
    wasmnx_texel_${name}(base${layerArg})[component],
  );
}
`;
}

const MIRROR_WGSL = `
fn wasmnx_mirror(value: i32, size: i32) -> i32 {
  let period = 2 * size;
  let p = ((value % period) + period) % period;
  return min(p, period - 1 - p);
}
`;

/** Arguments between the coordinates and the optional offset. */
const EXTRA_ARGUMENTS: Record<string, number> = {
  textureSample: 0,
  textureGather: 0,
  textureSampleLevel: 1,
  textureSampleBias: 1,
  textureSampleGrad: 2,
};

/**
 * Rewrites every sampling call on the given group 1 bindings to load and blend the four texels
 * itself. A binding that is only loaded from accepts formats the GPU cannot filter.
 * Only the first level is read. Returns null if a binding cannot be converted.
 */
export function filterInShader(wgsl: string, filters: ReadonlyMap<number, ManualFilter>): string | null {
  let source = wgsl;
  const helpers: string[] = [];
  for (const [binding, filter] of filters) {
    const declaration = new RegExp(
      `@group\\(1\\)\\s*@binding\\(${binding}\\)\\s*var\\s+(\\w+)\\s*:\\s*texture_2d(_array)?<\\s*f32\\s*>`,
    ).exec(source);
    if (!declaration) return null;
    const name = declaration[1]!;
    const arrayed = declaration[2] !== undefined;
    const calls = [...source.matchAll(SAMPLE_CALL)];
    // Last to first, so calls nested in another call's arguments are done when it is reached
    for (const call of calls.reverse()) {
      const builtin = call[1]!;
      const parsed = parseArguments(source, call.index + call[0].length);
      if (!parsed) return null;
      const { args, end } = parsed;
      const gather = builtin === 'textureGather';
      if (args[gather ? 1 : 0] !== name) continue;
      const coordinates = args.slice(gather ? 3 : 2, (gather ? 3 : 2) + (arrayed ? 2 : 1));
      const offset = args[(gather ? 3 : 2) + coordinates.length + EXTRA_ARGUMENTS[builtin]!] || 'vec2<i32>(0, 0)';
      const converted = gather
        ? `wasmnx_gather_${name}(${[args[0], ...coordinates, offset].join(', ')})`
        : `wasmnx_sample_${name}(${[...coordinates, offset].join(', ')})`;
      source = source.slice(0, call.index) + converted + source.slice(end);
    }
    helpers.push(helperSource(name, arrayed, filter));
  }
  const mirrors = [...filters.values()].some((f) => f.wrapU === 'mirror-repeat' || f.wrapV === 'mirror-repeat');
  return source + (mirrors ? MIRROR_WGSL : '') + helpers.join('');
}
