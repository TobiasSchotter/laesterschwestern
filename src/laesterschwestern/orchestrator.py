from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any, Literal

from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from laesterschwestern.config import Settings
from laesterschwestern.db import Database, PersonaRecord

logger = logging.getLogger(__name__)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

TONE_INSTRUCTIONS = {
    "roast": "Sharp, witty, entertainingly blunt ('Läster-Modus'). Roast weak assumptions ruthlessly, clash directly with other panelists, and don't sugarcoat anything—while still making smart points.",
    "constructive": "Direct, honest, and constructive critique. Point out real flaws and trade-offs clearly without being needlessly mean, and highlight what could make the idea win.",
    "boardroom": "Executive boardroom review: concise, strategic, metrics-driven, and focused on risk, ROI, execution speed, and competitive moats.",
}


class TurnOutput(BaseModel):
    stance: Literal["bullish", "skeptical", "mixed", "hard_pass"] = "mixed"
    message: str


class ScoreBreakdown(BaseModel):
    feasibility: int = Field(default=6, ge=1, le=10)
    originality: int = Field(default=6, ge=1, le=10)
    market_fit: int = Field(default=6, ge=1, le=10)
    risk_resilience: int = Field(default=6, ge=1, le=10)
    excitement: int = Field(default=6, ge=1, le=10)


class PersonaVerdict(BaseModel):
    persona_name: str
    stance: Literal["bullish", "skeptical", "mixed", "hard_pass"] = "mixed"
    score: int = Field(default=6, ge=1, le=10)
    zinger: str


class DebateVerdict(BaseModel):
    headline: str
    consensus: str
    overall_score: int = Field(default=6, ge=1, le=10)
    scores: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    persona_verdicts: list[PersonaVerdict] = Field(default_factory=list)
    top_objections: list[str] = Field(default_factory=list)
    actionable_fixes: list[str] = Field(default_factory=list)


def strip_think_tags(text: str) -> str:
    return THINK_TAG_RE.sub("", text or "").strip()


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    text = strip_think_tags(raw_text)
    if not text:
        return {}
    match = JSON_FENCE_RE.search(text)
    if match:
        text = match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


class DebateOrchestrator:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self._client = client

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self.settings.llm_base_url,
                api_key=self.settings.llm_api_key,
                timeout=90.0,
            )
        return self._client

    @property
    def _has_llm(self) -> bool:
        return self.settings.llm_configured or self._client is not None

    async def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        usage: dict[str, int],
    ) -> dict[str, Any]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": 0.7,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = await client.chat.completions.create(
                **kwargs,
                response_format={"type": "json_object"},
            )
        except APIError:
            resp = await client.chat.completions.create(**kwargs)

        u = getattr(resp, "usage", None)
        if u is not None:
            usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
            usage["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
            usage["total_tokens"] += int(getattr(u, "total_tokens", 0) or 0)

        content = (resp.choices[0].message.content or "").strip()
        if not content:
            raise ValueError(f"Empty LLM response (finish_reason={resp.choices[0].finish_reason})")
        return extract_json_payload(content)

    async def _generate_turn(
        self,
        *,
        persona: PersonaRecord,
        topic: str,
        context: str,
        tone: str,
        language: str,
        round_num: int,
        total_rounds: int,
        transcript: list[dict[str, Any]],
        usage: dict[str, int],
    ) -> TurnOutput:
        if not self._has_llm:
            await asyncio.sleep(0.15)
            return self._demo_turn(persona, topic, round_num, language)

        lang_label = "German" if language.lower().startswith("de") else "English"
        tone_desc = TONE_INSTRUCTIONS.get(tone, TONE_INSTRUCTIONS["roast"])

        system_prompt = (
            f"{persona.system_prompt}\n\n"
            f"Tone: {tone_desc}\n"
            f"Language: Respond strictly in natural, idiomatic {lang_label}.\n"
            "Keep your reply punchy: 2 to 4 crisp sentences max. Stay deeply in character. "
            "If other panelists already spoke, explicitly react to or push back on at least one of them by name.\n"
            'Return ONLY valid JSON: {"stance": "bullish|skeptical|mixed|hard_pass", "message": "..."}'
        )

        recent_lines = [
            f"[Round {t['round_num']} — {t['persona_name']} ({t['persona_role']}, {t['stance']})]: {t['content']}"
            for t in transcript[-10:]
        ]
        transcript_block = "\n".join(recent_lines) if recent_lines else "(You are opening the debate!)"

        user_prompt = (
            f"Pitch / Topic:\n{topic}\n\n"
            f"Extra context:\n{context or '(none)'}\n\n"
            f"Current Round: {round_num} of {total_rounds}\n"
            f"Transcript so far:\n{transcript_block}\n\n"
            f"Now give {persona.name}'s take in JSON."
        )

        try:
            payload = await self._chat_json(system_prompt, user_prompt, usage)
            return TurnOutput.model_validate(payload)
        except (APIError, ValidationError, ValueError, KeyError) as exc:
            logger.warning("Turn generation failed for %s: %s", persona.slug, exc)
            return self._demo_turn(persona, topic, round_num, language)

    async def _generate_verdict(
        self,
        *,
        topic: str,
        context: str,
        language: str,
        personas: list[PersonaRecord],
        transcript: list[dict[str, Any]],
        usage: dict[str, int],
    ) -> DebateVerdict:
        if not self._has_llm:
            return self._demo_verdict(topic, personas, language)

        lang_label = "German" if language.lower().startswith("de") else "English"
        system_prompt = (
            "You are the neutral moderator of 'Lästerschwestern', a synthetic focus group debate.\n"
            "Synthesize the debate into a sharp, structured JSON verdict.\n"
            f"Write all prose fields in {lang_label}.\n"
            "Return ONLY valid JSON matching:\n"
            "{\n"
            '  "headline": "Short punchy verdict headline",\n'
            '  "consensus": "2-3 sentence balanced synthesis of where the group landed",\n'
            '  "overall_score": 7,\n'
            '  "scores": {"feasibility": 7, "originality": 6, "market_fit": 6, "risk_resilience": 5, "excitement": 8},\n'
            '  "persona_verdicts": [{"persona_name": "Bernd", "stance": "skeptical", "score": 5, "zinger": "One-line quote"}],\n'
            '  "top_objections": ["...", "...", "..."],\n'
            '  "actionable_fixes": ["...", "...", "..."]\n'
            "}\n"
            "All scores must be integers from 1 to 10."
        )

        transcript_text = "\n".join(
            f"[R{t['round_num']} {t['persona_name']} ({t['stance']})]: {t['content']}"
            for t in transcript
        )
        user_prompt = (
            f"Topic: {topic}\nContext: {context or '(none)'}\n"
            f"Panelists: {', '.join(p.name for p in personas)}\n\n"
            f"Full transcript:\n{transcript_text}"
        )

        try:
            payload = await self._chat_json(system_prompt, user_prompt, usage)
            return DebateVerdict.model_validate(payload)
        except (APIError, ValidationError, ValueError, KeyError) as exc:
            logger.warning("Verdict generation failed: %s", exc)
            return self._demo_verdict(topic, personas, language)

    async def stream_debate(self, debate_id: int) -> AsyncIterator[dict[str, Any]]:
        debate = await self.db.get_debate(debate_id)
        if not debate:
            yield {"event": "error", "message": "Debate not found"}
            return

        # If already completed, replay stored turns & verdict cleanly
        if debate["status"] == "done":
            for turn in debate["turns"]:
                yield {"event": "turn_complete", "turn": turn}
            if debate["verdict"]:
                yield {
                    "event": "verdict_complete",
                    "verdict": debate["verdict"],
                    "tokens": {
                        "prompt_tokens": debate["prompt_tokens"],
                        "completion_tokens": debate["completion_tokens"],
                        "total_tokens": debate["total_tokens"],
                    },
                }
            yield {"event": "done", "debate_id": debate_id}
            return

        personas = await self.db.get_personas_by_slugs(debate["persona_slugs"])
        if not personas:
            await self.db.finish_debate(debate_id, status="error", error="No valid personas selected")
            yield {"event": "error", "message": "No valid personas selected"}
            return

        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        transcript: list[dict[str, Any]] = []
        total_rounds = int(debate["rounds"])

        try:
            for round_num in range(1, total_rounds + 1):
                yield {"event": "round_start", "round": round_num, "total_rounds": total_rounds}
                for order_idx, persona in enumerate(personas, start=1):
                    yield {
                        "event": "turn_start",
                        "round": round_num,
                        "persona": {
                            "slug": persona.slug,
                            "name": persona.name,
                            "role": persona.role,
                            "avatar": persona.avatar,
                            "color": persona.color,
                        },
                    }
                    result = await self._generate_turn(
                        persona=persona,
                        topic=debate["topic"],
                        context=debate["context"],
                        tone=debate["tone"],
                        language=debate["language"],
                        round_num=round_num,
                        total_rounds=total_rounds,
                        transcript=transcript,
                        usage=usage,
                    )
                    turn_id = await self.db.add_turn(
                        debate_id=debate_id,
                        round_num=round_num,
                        turn_order=order_idx,
                        persona=persona,
                        stance=result.stance,
                        content=result.message,
                    )
                    turn_dict = {
                        "id": turn_id,
                        "debate_id": debate_id,
                        "round_num": round_num,
                        "turn_order": order_idx,
                        "persona_slug": persona.slug,
                        "persona_name": persona.name,
                        "persona_role": persona.role,
                        "persona_avatar": persona.avatar,
                        "persona_color": persona.color,
                        "stance": result.stance,
                        "content": result.message,
                    }
                    transcript.append(turn_dict)
                    yield {"event": "turn_complete", "turn": turn_dict}

            yield {"event": "verdict_start"}
            verdict = await self._generate_verdict(
                topic=debate["topic"],
                context=debate["context"],
                language=debate["language"],
                personas=personas,
                transcript=transcript,
                usage=usage,
            )
            verdict_dict = verdict.model_dump()
            await self.db.finish_debate(
                debate_id,
                status="done",
                verdict=verdict_dict,
                usage=usage,
            )
            yield {"event": "verdict_complete", "verdict": verdict_dict, "tokens": usage}
            yield {"event": "done", "debate_id": debate_id}
        except Exception as exc:
            logger.exception("Debate %s failed", debate_id)
            await self.db.finish_debate(debate_id, status="error", usage=usage, error=str(exc))
            yield {"event": "error", "message": f"{type(exc).__name__}: {exc}"}

    def _demo_turn(
        self,
        persona: PersonaRecord,
        topic: str,
        round_num: int,
        language: str,
    ) -> TurnOutput:
        short = topic[:70]
        if language.lower().startswith("de"):
            return TurnOutput(
                stance="skeptical" if persona.slug in {"bernd", "sabine"} else "mixed",
                message=(
                    f"[Demo-Modus — Runde {round_num}] Als {persona.role} sehe ich bei „{short}“ "
                    "sowohl Potenzial als auch klare offene Fragen. Verbinde deinen Hetzner-Inference-Key via SOPS für echte Live-Debatten!"
                ),
            )
        return TurnOutput(
            stance="skeptical" if persona.slug in {"bernd", "sabine"} else "mixed",
            message=(
                f"[Demo mode — Round {round_num}] Speaking as {persona.role}, '{short}' has an interesting hook "
                "but needs sharper validation. Add your Hetzner Inference key via SOPS to run live AI debates!"
            ),
        )

    def _demo_verdict(
        self,
        topic: str,
        personas: list[PersonaRecord],
        language: str,
    ) -> DebateVerdict:
        is_de = language.lower().startswith("de")
        return DebateVerdict(
            headline="Demo-Auswertung (LLM nicht konfiguriert)" if is_de else "Demo Verdict (LLM not configured)",
            consensus=(
                f"Vorschau-Modus für „{topic[:80]}“. Hinterlege LLM_BASE_URL und LLM_API_KEY via SOPS für echte Bewertungen."
                if is_de
                else f"Preview mode for '{topic[:80]}'. Configure LLM_BASE_URL and LLM_API_KEY via SOPS for live critiques."
            ),
            overall_score=6,
            scores=ScoreBreakdown(feasibility=7, originality=6, market_fit=5, risk_resilience=6, excitement=7),
            persona_verdicts=[
                PersonaVerdict(
                    persona_name=p.name,
                    stance="skeptical" if p.slug in {"bernd", "sabine"} else "mixed",
                    score=6,
                    zinger=f"{p.name}: Demo preview ready.",
                )
                for p in personas
            ],
            top_objections=["Configure SOPS secrets to enable live Hetzner Inference critiques."],
            actionable_fixes=["Copy .sops.yaml and create secrets.enc.env, then run ./scripts/deploy.sh."],
        )
