# Lästerschwestern

A synthetic focus group & live AI debate arena powered by FastAPI, Server-Sent Events (SSE), SQLite, Chart.js, and any OpenAI-compatible LLM (such as Hetzner Inference API).

## Features
- **6 Built-in Personas** (`Bernd` Staff Engineer, `Kevin` VC Hype-Bro, `Sabine` Datenschutz/Risiko, `Tante Erna` Alltags-Nutzerin, `Lena` Product/UX, `Dr. Marcus` Ökonom) + create/delete custom personas in `/personas`.
- **Live SSE Streaming Debate:** Personas debate across 1–3 rounds, reacting to each other by name, in **Deutsch** or **English**, in **Läster-Modus (Roast)**, **Constructive**, or **Boardroom** tone.
- **Verdict Dashboard:** 5-axis **Radar Chart**, per-persona zinger scores, Top Objections, Actionable Fixes, token usage tracking, and permanent shareable `/debate/{id}` links.

## Secrets Setup (`sops` + PQ `age`)

Code reads strictly from environment variables (see `.env.example`). Never commit plaintext `.env` files.

```bash
# On your MacBook inside the cloned repo:
cp ../slop-news/.sops.yaml .sops.yaml
cp .env.example secrets.enc.env
sops --encrypt --in-place secrets.enc.env
sops secrets.enc.env   # Fill in LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
git add .sops.yaml secrets.enc.env && git commit -m "Add SOPS config and encrypted secrets" && git push
```

## Running with Docker (on `nbg1`)

With SOPS secrets:
```bash
./scripts/deploy.sh
```

Or in demo preview mode without secrets:
```bash
docker compose up -d --build
```

Access privately from your MacBook via SSH port forwarding:
```bash
ssh -N -L 8002:127.0.0.1:8002 nbg1
# Open http://localhost:8002
```
