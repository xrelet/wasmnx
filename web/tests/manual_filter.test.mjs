import assert from 'node:assert/strict';
import test from 'node:test';

import { filterInShader, isFloat32Format } from '../src/gpu/manual_filter.ts';

const filter = (over = {}) => ({ linear: true, wrapU: 'clamp-to-edge', wrapV: 'clamp-to-edge', ...over });
const DECLS = `
@group(1) @binding(0) var tex0: texture_2d<f32>;
@group(1) @binding(1) var samp0: sampler;
@group(1) @binding(2) var tex1: texture_2d_array<f32>;
@group(1) @binding(3) var samp1: sampler;
`;

test('sampling calls become loads and the sampler is no longer used', () => {
  const out = filterInShader(`${DECLS}let a = textureSampleLevel(tex0, samp0, vec2<f32>(u, v), 0.0);`, new Map([[0, filter()]]));
  assert.match(out, /let a = wasmnx_sample_tex0\(vec2<f32>\(u, v\), vec2<i32>\(0, 0\)\);/);
  assert.equal(out.match(/\bsamp0\b/g).length, 1);
  assert.match(out, /textureLoad\(tex0/);
});

test('offsets, layers and gathered components are kept', () => {
  const out = filterInShader(
    `${DECLS}a = textureSample(tex1, samp1, v.xy, i32(v.z), vec2<i32>(1, 2)); b = textureGather(2, tex1, samp1, v.xy, i32(v.z)); c = textureSampleGrad(tex1, samp1, v.xy, i32(v.z), g.xz, g.yw, vec2<i32>(3, 4));`,
    new Map([[2, filter()]]),
  );
  assert.match(out, /a = wasmnx_sample_tex1\(v\.xy, i32\(v\.z\), vec2<i32>\(1, 2\)\)/);
  assert.match(out, /b = wasmnx_gather_tex1\(2, v\.xy, i32\(v\.z\), vec2<i32>\(0, 0\)\)/);
  assert.match(out, /c = wasmnx_sample_tex1\(v\.xy, i32\(v\.z\), vec2<i32>\(3, 4\)\)/);
});

test('other textures and nested calls are handled', () => {
  const out = filterInShader(
    `${DECLS}a = textureSample(tex0, samp0, textureSample(tex0, samp0, uv).xy); b = textureSample(tex1, samp1, uv, 0);`,
    new Map([[0, filter()]]),
  );
  assert.match(out, /a = wasmnx_sample_tex0\(wasmnx_sample_tex0\(uv, vec2<i32>\(0, 0\)\)\.xy, vec2<i32>\(0, 0\)\)/);
  assert.match(out, /b = textureSample\(tex1, samp1, uv, 0\)/);
});

test('the filter and wrap modes of the sampler are used', () => {
  const source = `${DECLS}a = textureSample(tex0, samp0, uv);`;
  const nearest = filterInShader(source, new Map([[0, filter({ linear: false })]]));
  assert.doesNotMatch(nearest.split('fn wasmnx_gather_tex0')[0], /\bmix\(/);
  const mirrored = filterInShader(source, new Map([[0, filter({ wrapU: 'mirror-repeat' })]]));
  assert.match(mirrored, /fn wasmnx_mirror/);
  assert.match(mirrored, /wasmnx_mirror\(p\.x, size\.x\), clamp\(p\.y/);
});

test('a missing texture is reported', () => {
  assert.equal(filterInShader(DECLS, new Map([[8, filter()]])), null);
});

test('only 32-bit float formats need it', () => {
  assert.equal(isFloat32Format('rg32float'), true);
  assert.equal(isFloat32Format('depth32float'), false);
  assert.equal(isFloat32Format('r16float'), false);
});
