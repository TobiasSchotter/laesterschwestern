# laesterschwestern (Lästerschwestern) — Project Memory & Conventions

## Architecture
- **Stack:** Python 3.12, FastAPI, `uv`, SQLite (`aiosqlite`, WAL mode), Server-Sent Events (SSE), Jinja2 + Tailwind + Chart.js Radar visualization.
- **Personas (`personas.yaml` + SQLite `personas` table):** 6 built-in German/bilingual personas seeded on startup, plus user-created custom personas via `/personas`.
- **Orchestrator (`src/laesterschwestern/orchestrator.py`):** OpenAI-compatible `AsyncOpenAI` client (Hetzner Inference API). Streams multi-round debates via SSE without restrictive `max_tokens` caps (reasoning-model friendly, strips `<think>` tags), tracks prompt/completion/total tokens per debate, and synthesizes a Pydantic-validated JSON verdict.
- **Deployment:** Single Docker container bound to `127.0.0.1:8002:8000` (`docker-compose.yml`), non-root user, `mem_limit: 512m`, persistent Docker volume (`laesterschwestern_data:/app/data`). Secrets injected at runtime via `scripts/deploy.sh` (`sops exec-env secrets.enc.env`).

## Security & Secrets
- Never read, edit, or commit `.env`, `secrets.enc.env`, or `.sops.yaml`. Keep `.env.example` up to date whenever new environment variables are introduced.
