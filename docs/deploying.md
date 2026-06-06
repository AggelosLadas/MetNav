# Exposing MetNav at `http://&lt;your-server-ip&gt;:17326`

This is a dev-server deployment, not production. Read the security
caveats at the bottom before sharing the URL.

## Topology

```
public Internet
    │
    ▼  router forwards 17326 → host
host: &lt;your-server-ip&gt;:17326  ──────►  Vite dev server (0.0.0.0:17326)
                                         │
                                         │  /api/* proxied locally
                                         ▼
                                     FastAPI (127.0.0.1:8000)
                                         │
                                         ▼
                                     SQLite + ChromaDB
```

Only port 17326 is exposed. The backend stays bound to localhost.

## Run

Backend:

```
cd D:\&lt;your-project&gt;\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Frontend (public-facing):

```
cd D:\&lt;your-project&gt;\frontend
set METNAV_HOST=0.0.0.0
set METNAV_PORT=17326
set METNAV_PUBLIC_HOST=&lt;your-server-ip&gt;
npm run dev
```

…or, when using the Claude Code preview integration, start the
`metnav-public` entry from `.claude/launch.json`.

## LLM provider — currently Azure OpenAI

`backend/.env` is wired to the Azure resource at
`https://<your-resource>.cognitiveservices.azure.com` using the
deployment-style URL (`/openai/deployments/<deployment>/chat/completions`).
All 7 LLM roles (clinical reasoning, RAG synthesis, planning, DDI,
patient explanation, research, vision extraction) route to the same
`gpt-4.1` deployment — the only chat deployment present on that
resource. Switch a role to a different deployment by editing the
`MODEL_*` env var; switch resources by changing `OPENAI_BASE_URL` +
`OPENAI_API_KEY`.

Embeddings stay on the stub (hashing-based) because no embedding
deployment is available on this resource. RAG retrieval still works —
it's just keyword-overlap rather than dense semantic. Add a
`text-embedding-3-small` deployment to upgrade with no code change
beyond flipping `EMBEDDING_PROVIDER=azure`.

The provider auto-detects the URL style: bases ending in `/openai/v1`
use the v1 path; everything else uses
`/openai/deployments/<deployment>/...`. Per-role routing works in
both styles.

## How the public origin is wired

- **Vite** binds to `0.0.0.0:17326` so the forwarded port reaches it.
- The Vite config proxies `/api/*` to `http://127.0.0.1:8000`, so the
  browser only ever sees one origin — no CORS preflight, no backend port
  to expose.
- `METNAV_PUBLIC_HOST=&lt;your-server-ip&gt;` tells Vite to point the HMR
  websocket at the public host instead of `0.0.0.0`, so live reload
  works through the forwarder.
- `FRONTEND_ORIGIN` + `EXTRA_CORS_ORIGINS` in `backend/.env` add the
  public origin to FastAPI's CORS allowlist as a belt-and-braces measure
  (only relevant if the browser ever hits the backend directly).

## Security caveats — read before sharing the URL

1. **HTTP only.** Credentials, JWTs, uploaded documents all travel in
   clear over the public port. Put a TLS terminator (Caddy, nginx,
   Cloudflare Tunnel) in front before sharing with anyone who matters.
2. **Demo passwords.** The seed creates `clinician@metnav.dev` and
   `patient@metnav.dev`, both with password `metnav-demo`. Anyone who
   reads `Login.tsx` or this repo can log in. Rotate them or delete the
   demo accounts before exposure:

   ```python
   # PowerShell in backend/
   python - <<'PY'
   from app.db import SessionLocal
   from app.models.user import User
   db = SessionLocal()
   for email in ("clinician@metnav.dev", "patient@metnav.dev"):
       u = db.query(User).filter(User.email == email).first()
       if u: db.delete(u)
   db.commit()
   PY
   ```

3. **Dev servers, not production servers.** Vite and `uvicorn --reload`
   are not hardened for the public Internet. Move to a production
   build (`npm run build`) served by nginx/Caddy and `uvicorn` without
   `--reload` (or `gunicorn -k uvicorn.workers.UvicornWorker`) before
   any real traffic.
4. **No rate limiting / brute-force protection.** Anyone can hammer the
   login endpoint. Add a reverse proxy with rate limits.
5. **`JWT_SECRET` must be a real secret.** Generated one is in
   `backend/.env`; keep that file out of version control (already
   ignored).
6. **Uploaded documents are written to `backend/data/uploads/`** with
   no virus scan and no quota. Consider gating uploads to authenticated
   users only (already enforced) and capping size at the proxy level.
7. **No audit log, no HIPAA/GDPR posture.** Do not feed real patient
   data through this until those are in place.

## Reverting to local-only

```
# Frontend: omit the env vars
cd D:\&lt;your-project&gt;\frontend
npm run dev          # binds 127.0.0.1:5173, accessible only on this host
```

Or stop the `metnav-public` launch entry and use `metnav-frontend`.
