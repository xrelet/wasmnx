// Remembers the render pipelines a game used, so the next run can compile them in the background
// before the game asks for them.

const MAX_PIPELINES = 4000;
const WARM_CONCURRENCY = 6;

export interface PipelineRecipe {
  vertexWgsl: string;
  /** Null for a depth-only pipeline. */
  fragmentWgsl: string | null;
  buffers: GPUVertexBufferLayout[];
  targets: Array<GPUColorTargetState | null>;
  primitive: GPUPrimitiveState;
  depthStencil: GPUDepthStencilState | undefined;
}

type RecipeState = Pick<PipelineRecipe, 'buffers' | 'targets' | 'primitive' | 'depthStencil'>;

interface KnownPipeline {
  vertex: number;
  fragment: number;
  state: string;
  /** Set once background compilation has started. */
  compiling: Promise<GPURenderPipeline | null> | null;
  pipeline: GPURenderPipeline | null;
  /** The game has asked for it, so there is no point in compiling it ahead. */
  used: boolean;
}

export class PipelineCache {
  #shaderIds = new Map<string, number>();
  #shaders: string[] = [];
  #known = new Map<string, KnownPipeline>();
  #pending: string[] = [];
  #closed = false;

  get size(): number {
    return this.#known.size;
  }

  /** Reads lines written by `takePending`: "s" adds a shader, "p" a pipeline that uses them. */
  load(text: string): void {
    for (const line of text.split('\n')) {
      const body = line.slice(1);
      if (line.startsWith('s')) {
        this.#addShader(JSON.parse(body) as string);
      } else if (line.startsWith('p')) {
        this.#addPipeline(body);
      }
    }
  }

  takePending(): string {
    if (this.#pending.length === 0) return '';
    const text = this.#pending.join('\n') + '\n';
    this.#pending = [];
    return text;
  }

  key(recipe: PipelineRecipe): string {
    const vertex = this.#shaderId(recipe.vertexWgsl);
    const fragment = recipe.fragmentWgsl === null ? -1 : this.#shaderId(recipe.fragmentWgsl);
    const state: RecipeState = {
      buffers: recipe.buffers,
      targets: recipe.targets,
      primitive: recipe.primitive,
      depthStencil: recipe.depthStencil,
    };
    return `${vertex}|${fragment}|${JSON.stringify(state)}`;
  }

  /** What was compiled ahead for this key: the pipeline, a promise while it compiles, or null. */
  take(key: string): GPURenderPipeline | Promise<GPURenderPipeline | null> | null {
    const known = this.#known.get(key);
    if (!known) return null;
    known.used = true;
    const ready = known.pipeline ?? known.compiling;
    known.pipeline = null;
    known.compiling = null;
    return ready;
  }

  record(key: string): void {
    if (this.#known.has(key) || this.#known.size >= MAX_PIPELINES) return;
    const known = this.#addPipeline(key);
    if (!known) return;
    known.used = true;
    this.#pending.push(`p${key}`);
  }

  async warm(device: GPUDevice): Promise<number> {
    const queue = Array.from(this.#known.values());
    const modules = new Map<number, GPUShaderModule>();
    let compiled = 0;
    const worker = async (): Promise<void> => {
      for (let next = queue.shift(); next && !this.#closed; next = queue.shift()) {
        if (next.used) continue;
        const known = next;
        known.compiling = this.#compile(device, known, modules);
        const pipeline = await known.compiling;
        if (pipeline) compiled += 1;
        if (known.used) continue;
        known.pipeline = pipeline;
        known.compiling = null;
      }
    };
    await Promise.all(Array.from({ length: WARM_CONCURRENCY }, worker));
    return compiled;
  }

  /** Stops background compilation and lets go of what it made. */
  close(): void {
    this.#closed = true;
    this.#known.clear();
    this.#shaderIds.clear();
    this.#shaders = [];
  }

  #shaderId(wgsl: string): number {
    const id = this.#shaderIds.get(wgsl);
    if (id !== undefined) return id;
    if (this.#known.size < MAX_PIPELINES) this.#pending.push(`s${JSON.stringify(wgsl)}`);
    return this.#addShader(wgsl);
  }

  #addShader(wgsl: string): number {
    const id = this.#shaders.length;
    this.#shaders.push(wgsl);
    this.#shaderIds.set(wgsl, id);
    return id;
  }

  #addPipeline(key: string): KnownPipeline | null {
    const [vertexText, fragmentText] = key.split('|', 2);
    if (vertexText === undefined || fragmentText === undefined) return null;
    const known: KnownPipeline = {
      vertex: Number(vertexText),
      fragment: Number(fragmentText),
      state: key.slice(vertexText.length + fragmentText.length + 2),
      compiling: null,
      pipeline: null,
      used: false,
    };
    this.#known.set(key, known);
    return known;
  }

  async #compile(
    device: GPUDevice,
    known: KnownPipeline,
    modules: Map<number, GPUShaderModule>,
  ): Promise<GPURenderPipeline | null> {
    const moduleFor = (id: number): GPUShaderModule => {
      let module = modules.get(id);
      if (!module) {
        const code = this.#shaders[id];
        if (code === undefined) throw new Error(`Unknown shader ${id}`);
        module = device.createShaderModule({ label: 'wasmnx-warm', code });
        modules.set(id, module);
      }
      return module;
    };
    try {
      const state = JSON.parse(known.state) as RecipeState;
      const desc: GPURenderPipelineDescriptor = {
        label: 'wasmnx-warm',
        layout: 'auto',
        vertex: { module: moduleFor(known.vertex), entryPoint: 'main', buffers: state.buffers },
        primitive: state.primitive,
      };
      if (known.fragment >= 0) {
        desc.fragment = {
          module: moduleFor(known.fragment),
          entryPoint: 'main',
          targets: state.targets,
        };
      }
      if (state.depthStencil) desc.depthStencil = state.depthStencil;
      return await device.createRenderPipelineAsync(desc);
    } catch {
      // Another GPU may not support it. The game then compiles its own.
      return null;
    }
  }
}
