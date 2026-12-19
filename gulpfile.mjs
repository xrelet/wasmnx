import { spawn } from 'node:child_process';
import { cp, mkdir, readdir, rm, stat } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import gulp from 'gulp';

const ROOT_DIR = dirname(fileURLToPath(import.meta.url));
const BUILD_NATIVE_DIR = resolve(ROOT_DIR, 'build-native');
const BUILD_WASM_DIR = resolve(ROOT_DIR, 'build-wasm');
const WEB_DIR = resolve(ROOT_DIR, 'web');
const WEB_DIST_DIR = resolve(WEB_DIR, 'dist');
const WEB_WASM_PUBLIC_DIR = resolve(WEB_DIR, 'public', 'wasm');
const EMSDK_ENV_SCRIPT = process.env.EMSDK_ENV || '/opt/emsdk/emsdk_env.sh';

function runProcess(command, args, options = {}) {
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(command, args, {
      cwd: options.cwd || ROOT_DIR,
      env: { ...process.env, ...(options.env || {}) },
      stdio: 'inherit',
      shell: Boolean(options.shell),
    });

    child.on('error', rejectPromise);
    child.on('close', (code) => {
      if (code === 0) {
        resolvePromise();
      } else {
        rejectPromise(new Error(`Command failed (${code}): ${command} ${args.join(' ')}`));
      }
    });
  });
}

async function exists(targetPath) {
  try {
    await stat(targetPath);
    return true;
  } catch {
    return false;
  }
}

async function collectArtifacts(dir, extensions, out = []) {
  if (!(await exists(dir))) {
    return out;
  }
  const entries = await readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'CMakeFiles' || entry.name === '_deps') {
        continue;
      }
      await collectArtifacts(fullPath, extensions, out);
    } else if (entry.isFile()) {
      if (extensions.some((ext) => entry.name.endsWith(ext))) {
        out.push(fullPath);
      }
    }
  }
  return out;
}

export async function buildNative() {
  const jobs = String(process.env.BUILD_JOBS || '4');
  await runProcess('cmake', [
    '-S',
    ROOT_DIR,
    '-B',
    BUILD_NATIVE_DIR,
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo',
  ]);
  await runProcess('cmake', [
    '--build',
    BUILD_NATIVE_DIR,
    '--parallel',
    jobs,
  ]);
}

export async function buildWasm() {
  if (!(await exists(EMSDK_ENV_SCRIPT))) {
    throw new Error(`Emscripten environment script not found at ${EMSDK_ENV_SCRIPT}`);
  }

  const jobs = String(process.env.BUILD_JOBS || '4');
  const emCache = process.env.EM_CACHE || join(process.env.HOME || '/tmp', '.cache', 'emscripten');
  const script = [
    'set -euo pipefail',
    `source "${EMSDK_ENV_SCRIPT}"`,
    `export EM_CACHE="${emCache}"`,
    `emcmake cmake -S "${ROOT_DIR}" -B "${BUILD_WASM_DIR}" -DCMAKE_BUILD_TYPE=Release`,
    `cmake --build "${BUILD_WASM_DIR}" --target wasmnx_emulator wasmnx_recomp_wasm --parallel ${jobs}`,
  ].join('\n');

  await runProcess('bash', ['-lc', script]);

  await mkdir(WEB_WASM_PUBLIC_DIR, { recursive: true });
  const browserArtifacts = [
    'wasmnx_emulator.mjs',
    'wasmnx_emulator.wasm',
    'wasmnx_recomp_wasm.mjs',
    'wasmnx_recomp_wasm.wasm',
  ];
  for (const fileName of browserArtifacts) {
    const srcPath = join(BUILD_WASM_DIR, fileName);
    if (await exists(srcPath)) {
      await cp(srcPath, join(WEB_WASM_PUBLIC_DIR, fileName), { force: true });
    }
  }
}

export async function buildWeb() {
  await runProcess('pnpm', ['--filter', '@wasmnx/web', 'run', 'build']);
}

export async function test() {
  if (await exists(join(BUILD_NATIVE_DIR, 'CTestTestfile.cmake'))) {
    await runProcess('ctest', ['--test-dir', BUILD_NATIVE_DIR, '--output-on-failure']);
  }

  await runProcess('pnpm', ['--filter', '@wasmnx/web', 'run', 'typecheck']);
  await runProcess(process.execPath, ['--test', resolve(WEB_DIR, 'tests', 'gpu_cmd.test.mjs')]);

  const wasmTestsDir = join(BUILD_WASM_DIR, 'tests');
  if (await exists(wasmTestsDir)) {
    const wasmMjsTests = await collectArtifacts(wasmTestsDir, ['.mjs']);
    for (const testRunner of wasmMjsTests) {
      await runProcess(process.execPath, [testRunner]);
    }
  }
}

export async function clean() {
  await Promise.all([
    rm(BUILD_NATIVE_DIR, { recursive: true, force: true }),
    rm(BUILD_WASM_DIR, { recursive: true, force: true }),
    rm(WEB_DIST_DIR, { recursive: true, force: true }),
    rm(WEB_WASM_PUBLIC_DIR, { recursive: true, force: true }),
  ]);
}

export const build = gulp.series(buildWasm, buildWeb);
export default build;
