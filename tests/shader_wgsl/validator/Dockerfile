# WGSL validator used by tests/shader_wgsl (naga = wgpu's shader front end).
# Build: docker build -t wasmnx-naga tests/shader_wgsl/validator
# Use:   docker run --rm -v "$PWD/out:/w:ro" wasmnx-naga naga /w/shader.wgsl
FROM rust:1-slim AS build
ARG NAGA_VERSION=31.0.1
RUN cargo install naga-cli --locked ${NAGA_VERSION:+--version $NAGA_VERSION}

FROM debian:stable-slim
COPY --from=build /usr/local/cargo/bin/naga /usr/local/bin/naga
WORKDIR /w
