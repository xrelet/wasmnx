# Room server

Local wireless rooms need a small server so browsers can find each other. It only introduces the
players: game traffic and chat go directly between browsers over WebRTC. It has no dependencies and
keeps nothing on disk.

Add your server's address in **Experimental > Room servers** and select it. Invite links include
the server, so friends don't need to add it themselves.

## Cloudflare Workers

Runs on the free plan. From this folder:

```bash
npx wrangler login
npx wrangler deploy
```

Wrangler prints the address, for example `https://wasmnx-ldn.<your-subdomain>.workers.dev`.

## Docker

```bash
docker compose up -d --build
```

The server listens on `127.0.0.1:8787`. Set `LDN_PORT` or `LDN_BIND` to change that.

## Node.js 22+

```bash
PORT=8787 node server.mjs
```

## HTTPS

Browsers only let an HTTPS page talk to an HTTPS server (`http://localhost` is the exception), so put
the Docker or Node.js server behind a reverse proxy with a certificate. With Caddy:

```
ldn.example.com {
  reverse_proxy 127.0.0.1:8787
}
```

## Settings

| Variable | Purpose |
| --- | --- |
| `ALLOWED_ORIGINS` | Comma separated sites that may use the server. Any site when empty. |
| `TURN_KEY_ID`, `TURN_KEY_API_TOKEN` | Cloudflare Realtime TURN key, for players whose networks block direct connections. |

On Workers, set the TURN values with `npx wrangler secret put`. The site's own rooms read the same two
names from the Pages project: `npx wrangler pages secret put TURN_KEY_ID --project-name <project>`.
Without a TURN key, players on mobile data or behind strict firewalls often cannot connect.
