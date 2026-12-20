<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/icons/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="web/public/icons/banner-light.svg">
  <img alt="WasmNX" src="web/public/icons/banner-light.svg" width="320">
</picture>

An experimental, high-performance Nintendo Switch emulator for the web platform.

[wasmnx.pages.dev](https://wasmnx.pages.dev)

## Requirements

- Chromium-based browser with WebAssembly 64-bit (`memory64`), JSPI, SIMD128, WebGPU (or WebGL2), and WebCodecs
- Secure Context (HTTPS or `localhost`) with COOP/COEP headers for `SharedArrayBuffer`

## Building

Requires CMake 3.16+, a C++20 compiler, [Emscripten](https://emscripten.org/), and Node.js 22+ with `pnpm` (or Docker Compose).

### WebAssembly core

```bash
source "$EMSDK/emsdk_env.sh"
emcmake cmake -S . -B build-wasm -DCMAKE_BUILD_TYPE=Release
cmake --build build-wasm --target wasmnx_emulator wasmnx_recomp_wasm -j

mkdir -p web/public/wasm
cp build-wasm/wasmnx_emulator.{mjs,wasm} build-wasm/wasmnx_recomp_wasm.{mjs,wasm} web/public/wasm/
```

### Web frontend

```bash
pnpm install --frozen-lockfile
pnpm run dev
```

Or via Docker Compose (`127.0.0.1:5173` over self-signed HTTPS):

```bash
docker compose up -d --build
```

Production build (`web/dist/`, set `WASMNX_SITE_URL` to override the canonical and OpenGraph base URL):

```bash
WASMNX_SITE_URL=https://wasmnx.pages.dev pnpm run build:web
```

### Tests

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j
ctest --test-dir build-native --output-on-failure
pnpm run typecheck && pnpm --filter @wasmnx/web run test
```

## License

Licensed under `GPL-3.0-or-later`. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for vendored component licenses and credits.
