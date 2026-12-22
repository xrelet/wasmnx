<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/icons/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="web/public/icons/banner-light.svg">
  <img alt="WasmNX" src="web/public/icons/banner-light.svg" width="320">
</picture>

An experimental, high-performance Nintendo Switch emulator for the web platform.

[wasmnx.pages.dev](https://wasmnx.pages.dev) · [Community on Fluxer](https://fluxer.gg/SXQp5Yzz)

## Requirements

- Chromium-based browser with WebAssembly 64-bit (`memory64`), JSPI, SIMD128, WebGPU (or WebGL2), and WebCodecs
- Secure Context (HTTPS or `localhost`) with COOP/COEP headers for `SharedArrayBuffer`

## Building

Requires CMake 3.16+, a C++20 compiler, [Emscripten](https://emscripten.org/), and Node.js 22+ with `pnpm` (or Docker Compose).

```bash
pnpm install --frozen-lockfile
pnpm run build            # builds WASM64 modules + web/dist (uses EMSDK / EMSDK_ENV or PATH)
```

Other tasks:

```bash
pnpm run build:wasm       # build WASM64 targets and copy into web/public/wasm/
pnpm run dev              # local HTTPS dev server
WASMNX_SITE_URL=https://wasmnx.pages.dev pnpm run build:web
pnpm run build:native     # native C++ libraries and tests
pnpm run test:all         # native ctest + web typecheck and unit tests
```

Or run the frontend via Docker Compose (`127.0.0.1:5173` over self-signed HTTPS):

```bash
docker compose up -d --build
```

## Local play rooms

Local wireless play connects browsers directly. A small room server introduces them; [ldn-server](ldn-server/README.md) has one you can host on Cloudflare Workers, Docker, or Node.js.

## License

Licensed under `GPL-2.0-or-later`. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for vendored component licenses and credits.
