FROM node:24-slim

ENV PNPM_HOME="/pnpm"
ENV PATH="$PNPM_HOME:$PATH"

RUN corepack enable

WORKDIR /workspace

COPY pnpm-workspace.yaml package.json pnpm-lock.yaml ./
COPY web/package.json ./web/package.json

RUN pnpm install --frozen-lockfile

COPY gulpfile.mjs ./
COPY web ./web

EXPOSE 5173

CMD ["pnpm", "--filter", "@wasmnx/web", "exec", "vite", "--host", "0.0.0.0", "--port", "5173", "--strictPort"]
