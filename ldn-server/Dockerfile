FROM node:22-alpine
WORKDIR /app
COPY web/ldn_signal_core.mjs web/
COPY ldn-server/handler.mjs ldn-server/server.mjs ldn-server/
ENV HOST=0.0.0.0 PORT=8787
USER node
EXPOSE 8787
CMD ["node", "ldn-server/server.mjs"]
