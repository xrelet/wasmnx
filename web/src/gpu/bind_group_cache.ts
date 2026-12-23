// Bind groups looked up by the numbers that identify their contents. A draw heavy scene resolves
// thousands of groups per frame, where building and hashing string keys costs more than the lookup.

export const BindKind = {
  DummyUniform: 1,
  Uniform: 2,
  StagedUniform: 3,
  DummyStorage: 4,
  Storage: 5,
  StagedStorage: 6,
  DummyRwStorage: 7,
  RwStorage: 8,
  ScratchRwStorage: 9,
  Texture: 10,
  Texture2dArray: 11,
  TextureCubeArray: 12,
  DepthAsColor: 13,
  DepthAsColor2dArray: 14,
  Feedback: 15,
  Feedback2dArray: 16,
  DummyTexture: 17,
  Sampler: 18,
  ComparisonSampler: 19,
  DummySampler: 20,
  DummyComparisonSampler: 21,
  IntegerAsFloat: 22,
} as const;
export type BindKind = (typeof BindKind)[keyof typeof BindKind];

type Resource = GPUBuffer | GPUTextureView | GPUSampler;

/** One group's bindings, collected into arrays that are reused from draw to draw. */
export class BindGroupDraft {
  /** False when the group refers to per-draw scratch space, so nothing may be kept. */
  cacheable = true;
  /** Number of bindings. */
  count = 0;
  readonly key: number[] = [];
  keyLength = 0;
  #bindings: number[] = [];
  /** Only the first `count` belong to the current draft. */
  readonly resources: Resource[] = [];
  #offsets: number[] = [];
  /** -1 marks a texture view or sampler. */
  #sizes: number[] = [];

  /** Starts over for group `group` of the pipeline identified by `ownerUid`. */
  reset(ownerUid: number, group: number): void {
    this.cacheable = true;
    this.count = 0;
    this.key[0] = ownerUid;
    this.key[1] = group;
    this.keyLength = 2;
  }

  /** `id` tells apart buffers that share a kind. */
  addBuffer(kind: BindKind, binding: number, id: number, buffer: GPUBuffer, offset: number, size: number): void {
    this.#push(kind, binding, id, buffer, offset, size);
    const key = this.key;
    const n = this.keyLength;
    key[n] = offset;
    key[n + 1] = size;
    this.keyLength = n + 2;
  }

  addResource(kind: BindKind, binding: number, id: number, resource: GPUTextureView | GPUSampler): void {
    this.#push(kind, binding, id, resource, 0, -1);
  }

  createEntries(): GPUBindGroupEntry[] {
    const entries: GPUBindGroupEntry[] = [];
    for (let i = 0; i < this.count; i += 1) {
      const size = this.#sizes[i]!;
      const resource = this.resources[i]!;
      entries.push({
        binding: this.#bindings[i]!,
        resource:
          size < 0
            ? (resource as GPUTextureView | GPUSampler)
            : { buffer: resource as GPUBuffer, offset: this.#offsets[i]!, size },
      });
    }
    return entries;
  }

  #push(kind: BindKind, binding: number, id: number, resource: Resource, offset: number, size: number): void {
    const i = this.count;
    this.#bindings[i] = binding;
    this.resources[i] = resource;
    this.#offsets[i] = offset;
    this.#sizes[i] = size;
    this.count = i + 1;
    const key = this.key;
    const n = this.keyLength;
    key[n] = kind;
    key[n + 1] = binding;
    key[n + 2] = id;
    this.keyLength = n + 3;
  }
}

interface CachedGroup {
  key: number[];
  group: GPUBindGroup;
}

export class BindGroupCache {
  #buckets = new Map<number, CachedGroup[]>();
  #size = 0;
  #maxEntries: number;

  constructor(maxEntries = 4096) {
    this.#maxEntries = maxEntries;
  }

  get size(): number {
    return this.#size;
  }

  get(draft: BindGroupDraft): GPUBindGroup | null {
    const bucket = this.#buckets.get(hashKey(draft.key, draft.keyLength));
    if (bucket === undefined) return null;
    for (let i = 0; i < bucket.length; i += 1) {
      const cached = bucket[i]!;
      if (sameKey(cached.key, draft.key, draft.keyLength)) return cached.group;
    }
    return null;
  }

  set(draft: BindGroupDraft, group: GPUBindGroup): void {
    if (this.#size >= this.#maxEntries) this.clear();
    const hash = hashKey(draft.key, draft.keyLength);
    const cached = { key: draft.key.slice(0, draft.keyLength), group };
    const bucket = this.#buckets.get(hash);
    if (bucket) bucket.push(cached);
    else this.#buckets.set(hash, [cached]);
    this.#size += 1;
  }

  clear(): void {
    this.#buckets.clear();
    this.#size = 0;
  }
}

function hashKey(key: readonly number[], length: number): number {
  let h = length;
  for (let i = 0; i < length; i += 1) {
    h = Math.imul(h ^ (key[i]! | 0), 0x9e3779b1);
    h ^= h >>> 15;
  }
  // Kept in small integer range, so using it as a map key does not allocate.
  return h & 0x3fffffff;
}

function sameKey(a: readonly number[], b: readonly number[], length: number): boolean {
  if (a.length !== length) return false;
  for (let i = 0; i < length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}
