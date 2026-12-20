from __future__ import annotations

import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from laesterschwestern.config import Settings, load_persona_seeds
from laesterschwestern.db import Database
from laesterschwestern.orchestrator import DebateOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    db = Database(cfg.database_path)
    orchestrator = DebateOrchestrator(settings=cfg, db=db)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.init()
        seeds = load_persona_seeds(cfg.personas_file)
        seeded = await db.seed_personas(seeds)
        logger.info("Database ready at %s (seeded %d personas)", cfg.database_path, seeded)
        yield

    app = FastAPI(title="Lästerschwestern", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.db = db
    app.state.orchestrator = orchestrator

    # ---------------- Web UI ----------------

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        personas = await db.list_personas()
        recent = await db.list_debates(limit=6)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "active_nav": "arena",
                "personas": personas,
                "recent_debates": recent,
                "default_language": cfg.default_language,
                "default_rounds": cfg.default_rounds,
                "default_tone": cfg.default_tone,
                "llm_configured": cfg.llm_configured,
                "llm_model": cfg.llm_model,
            },
        )

    @app.post("/debates/start")
    async def start_debate_web(
        topic: str = Form(...),
        context: str = Form(""),
        tone: str = Form("roast"),
        language: str = Form("de"),
        rounds: int = Form(2),
        personas: Annotated[list[str] | None, Form()] = None,
    ) -> RedirectResponse:
        topic_clean = topic.strip()
        if not topic_clean:
            raise HTTPException(status_code=400, detail="Topic is required")

        all_personas = await db.list_personas()
        selected = personas or [p.slug for p in all_personas if p.default_selected]
        if len(selected) < 2:
            selected = [p.slug for p in all_personas[:4]]
        selected = selected[:6]

        safe_rounds = max(1, min(int(rounds), 3))
        safe_tone = tone if tone in {"roast", "constructive", "boardroom"} else "roast"
        safe_lang = "de" if language.lower().startswith("de") else "en"
        model_used = cfg.llm_model if cfg.llm_configured else "demo-no-llm"

        debate_id = await db.create_debate(
            topic=topic_clean,
            context=context,
            tone=safe_tone,
            language=safe_lang,
            rounds=safe_rounds,
            persona_slugs=selected,
            model_used=model_used,
        )
        return RedirectResponse(url=f"/debate/{debate_id}", status_code=303)

    @app.get("/debate/{debate_id}", response_class=HTMLResponse)
    async def debate_page(request: Request, debate_id: int) -> HTMLResponse:
        debate = await db.get_debate(debate_id)
        if not debate:
            raise HTTPException(status_code=404, detail="Debate not found")
        personas = await db.get_personas_by_slugs(debate["persona_slugs"])
        return templates.TemplateResponse(
            request=request,
            name="debate.html",
            context={
                "active_nav": "arena",
                "debate": debate,
                "personas": personas,
                "llm_configured": cfg.llm_configured,
            },
        )

    @app.get("/archive", response_class=HTMLResponse)
    async def archive_page(request: Request) -> HTMLResponse:
        debates = await db.list_debates(limit=50)
        return templates.TemplateResponse(
            request=request,
            name="archive.html",
            context={
                "active_nav": "archive",
                "debates": debates,
            },
        )

    @app.get("/personas", response_class=HTMLResponse)
    async def personas_page(request: Request) -> HTMLResponse:
        personas = await db.list_personas()
        return templates.TemplateResponse(
            request=request,
            name="personas.html",
            context={
                "active_nav": "personas",
                "personas": personas,
            },
        )

    @app.post("/personas/add")
    async def add_persona_web(
        name: str = Form(...),
        role: str = Form(...),
        avatar: str = Form("🧠"),
        color: str = Form("indigo"),
        tagline: str = Form(""),
        system_prompt: str = Form(...),
    ) -> RedirectResponse:
        slug = SLUG_CLEAN_RE.sub("-", name.strip().lower()).strip("-") or "custom"
        try:
            await db.add_custom_persona(
                slug=slug,
                name=name,
                role=role,
                avatar=avatar,
                color=color,
                tagline=tagline,
                system_prompt=system_prompt,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not create persona: {exc}") from exc
        return RedirectResponse(url="/personas", status_code=303)

    @app.post("/personas/{slug}/delete")
    async def delete_persona_web(slug: str) -> RedirectResponse:
        deleted = await db.delete_custom_persona(slug)
        if not deleted:
            raise HTTPException(status_code=404, detail="Custom persona not found")
        return RedirectResponse(url="/personas", status_code=303)

    # ---------------- JSON & SSE API ----------------

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        personas = await db.list_personas()
        return {
            "status": "ok",
            "llm_configured": cfg.llm_configured,
            "model": cfg.llm_model,
            "personas_count": len(personas),
        }

    @app.get("/api/personas")
    async def api_personas() -> list[dict[str, Any]]:
        return [p.__dict__ for p in await db.list_personas()]

    @app.get("/api/debates")
    async def api_debates() -> list[dict[str, Any]]:
        return await db.list_debates(limit=30)

    @app.get("/api/debates/{debate_id}")
    async def api_get_debate(debate_id: int) -> dict[str, Any]:
        debate = await db.get_debate(debate_id)
        if not debate:
            raise HTTPException(status_code=404, detail="Debate not found")
        return debate

    @app.get("/api/debates/{debate_id}/stream")
    async def api_stream_debate(debate_id: int) -> StreamingResponse:
        debate = await db.get_debate(debate_id)
        if not debate:
            raise HTTPException(status_code=404, detail="Debate not found")

        async def event_generator():
            async for payload in orchestrator.stream_debate(debate_id):
                event_name = payload.get("event", "message")
                data_json = json.dumps(payload, ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data_json}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()


def run() -> None:
    cfg = Settings()
    uvicorn.run(
        "laesterschwestern.main:app",
        host=cfg.app_host,
        port=cfg.app_port,
        reload=False,
    )


if __name__ == "__main__":
    run()
