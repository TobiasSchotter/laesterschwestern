from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from laesterschwestern.config import PersonaSeed, Settings
from laesterschwestern.db import Database
from laesterschwestern.main import create_app
from laesterschwestern.orchestrator import (
    DebateOrchestrator,
    extract_json_payload,
    strip_think_tags,
)


def test_strip_think_tags_and_extract_json() -> None:
    raw = '<think>internal reasoning</think>\n```json\n{"stance": "skeptical", "message": "No way."}\n```'
    assert "internal reasoning" not in strip_think_tags(raw)
    parsed = extract_json_payload(raw)
    assert parsed == {"stance": "skeptical", "message": "No way."}


@pytest.mark.asyncio
async def test_orchestrator_streams_turns_and_verdict_with_mock_llm(tmp_path: Path) -> None:
    db = Database(tmp_path / "arena.db")
    await db.init()
    await db.seed_personas(
        [
            PersonaSeed(
                slug="bernd",
                name="Bernd",
                role="Staff Engineer",
                default_selected=True,
                system_prompt="You are Bernd.",
            ),
            PersonaSeed(
                slug="kevin",
                name="Kevin",
                role="VC",
                default_selected=True,
                system_prompt="You are Kevin.",
            ),
        ]
    )

    debate_id = await db.create_debate(
        topic="AI toaster with subscription",
        context="9.99 EUR/month",
        tone="roast",
        language="en",
        rounds=1,
        persona_slugs=["bernd", "kevin"],
        model_used="mock-model",
    )

    responses = [
        json.dumps({"stance": "hard_pass", "message": "Why does a toaster need Wi-Fi?"}),
        json.dumps({"stance": "bullish", "message": "Bernd misses the recurring toast-as-a-service TAM!"}),
        json.dumps(
            {
                "headline": "Hardware subscription meets skepticism",
                "consensus": "Fun pitch, weak retention.",
                "overall_score": 4,
                "scores": {
                    "feasibility": 6,
                    "originality": 5,
                    "market_fit": 2,
                    "risk_resilience": 4,
                    "excitement": 3,
                },
                "persona_verdicts": [
                    {"persona_name": "Bernd", "stance": "hard_pass", "score": 2, "zinger": "Just buy a toaster."},
                    {"persona_name": "Kevin", "stance": "bullish", "score": 6, "zinger": "Huge kitchen TAM."},
                ],
                "top_objections": ["Subscription fatigue"],
                "actionable_fixes": ["Sell hardware outright"],
            }
        ),
    ]

    async def fake_create(**kwargs):
        text = responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=fake_create)))
    )
    settings = Settings(
        LLM_BASE_URL="https://mock.local/v1",
        LLM_API_KEY="test-key",
        LLM_MODEL="mock-model",
        DATABASE_PATH=tmp_path / "arena.db",
    )
    orch = DebateOrchestrator(settings=settings, db=db, client=fake_client)  # type: ignore[arg-type]

    events = [ev async for ev in orch.stream_debate(debate_id)]
    event_names = [e["event"] for e in events]
    assert "round_start" in event_names
    assert event_names.count("turn_complete") == 2
    assert "verdict_complete" in event_names
    assert event_names[-1] == "done"

    stored = await db.get_debate(debate_id)
    assert stored is not None
    assert stored["status"] == "done"
    assert stored["total_tokens"] == 450
    assert stored["verdict"]["overall_score"] == 4
    assert len(stored["turns"]) == 2


def test_fastapi_routes_personas_and_demo_sse_stream(tmp_path: Path) -> None:
    personas_yaml = tmp_path / "personas.yaml"
    personas_yaml.write_text(
        """
personas:
  - slug: "bernd"
    name: "Bernd"
    role: "Staff Engineer"
    default_selected: true
    system_prompt: "Skeptical engineer"
  - slug: "erna"
    name: "Tante Erna"
    role: "Everyday User"
    default_selected: true
    system_prompt: "Pragmatic user"
""",
        encoding="utf-8",
    )
    settings = Settings(
        DATABASE_PATH=tmp_path / "app.db",
        PERSONAS_FILE=personas_yaml,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["personas_count"] == 2

        home = client.get("/")
        assert home.status_code == 200
        assert "Lästerschwestern" in home.text

        # Add custom persona
        add_p = client.post(
            "/personas/add",
            data={
                "name": "Dieter",
                "role": "Bike Mechanic",
                "avatar": "🚲",
                "tagline": "Hates internal cable routing",
                "system_prompt": "You are a bike mechanic.",
            },
            follow_redirects=False,
        )
        assert add_p.status_code == 303
        assert len(client.get("/api/personas").json()) == 3

        # Start a demo debate and consume its SSE stream
        start = client.post(
            "/debates/start",
            data={
                "topic": "Carbon gravel bike with built-in espresso maker",
                "context": "5000 EUR",
                "tone": "roast",
                "language": "de",
                "rounds": "1",
                "personas": ["bernd", "erna"],
            },
            follow_redirects=False,
        )
        assert start.status_code == 303
        debate_url = start.headers["location"]
        debate_id = int(debate_url.rsplit("/", 1)[-1])

        page = client.get(debate_url)
        assert page.status_code == 200

        stream = client.get(f"/api/debates/{debate_id}/stream")
        assert stream.status_code == 200
        assert "event: turn_complete" in stream.text
        assert "event: verdict_complete" in stream.text
        assert "event: done" in stream.text

        saved = client.get(f"/api/debates/{debate_id}").json()
        assert saved["status"] == "done"
        assert len(saved["turns"]) == 2
