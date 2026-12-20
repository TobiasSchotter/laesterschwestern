from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from laesterschwestern.config import PersonaSeed

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS personas (
    slug TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    avatar TEXT NOT NULL DEFAULT '💬',
    color TEXT NOT NULL DEFAULT 'slate',
    default_selected INTEGER NOT NULL DEFAULT 0,
    tagline TEXT NOT NULL DEFAULT '',
    system_prompt TEXT NOT NULL,
    is_custom INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS debates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    tone TEXT NOT NULL DEFAULT 'roast',
    language TEXT NOT NULL DEFAULT 'de',
    rounds INTEGER NOT NULL DEFAULT 2,
    persona_slugs_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending',
    model_used TEXT NOT NULL DEFAULT '',
    verdict_json TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    debate_id INTEGER NOT NULL REFERENCES debates(id) ON DELETE CASCADE,
    round_num INTEGER NOT NULL,
    turn_order INTEGER NOT NULL,
    persona_slug TEXT NOT NULL,
    persona_name TEXT NOT NULL,
    persona_role TEXT NOT NULL,
    persona_avatar TEXT NOT NULL,
    persona_color TEXT NOT NULL,
    stance TEXT NOT NULL DEFAULT 'mixed',
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_debate ON turns(debate_id, round_num, turn_order);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class PersonaRecord:
    slug: str
    name: str
    role: str
    avatar: str
    color: str
    default_selected: bool
    tagline: str
    system_prompt: str
    is_custom: bool


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path

    async def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.path) as db:
            await db.executescript(SCHEMA_SQL)
            await db.commit()

    async def seed_personas(self, seeds: list[PersonaSeed]) -> int:
        inserted = 0
        now = utc_now_iso()
        async with aiosqlite.connect(self.path) as db:
            for p in seeds:
                cur = await db.execute(
                    """
                    INSERT OR IGNORE INTO personas
                        (slug, name, role, avatar, color, default_selected, tagline, system_prompt, is_custom, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        p.slug,
                        p.name,
                        p.role,
                        p.avatar,
                        p.color,
                        int(p.default_selected),
                        p.tagline,
                        p.system_prompt.strip(),
                        now,
                    ),
                )
                if cur.rowcount:
                    inserted += 1
            await db.commit()
        return inserted

    async def list_personas(self) -> list[PersonaRecord]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                "SELECT * FROM personas ORDER BY is_custom ASC, default_selected DESC, name ASC"
            )
        return [
            PersonaRecord(
                slug=r["slug"],
                name=r["name"],
                role=r["role"],
                avatar=r["avatar"],
                color=r["color"],
                default_selected=bool(r["default_selected"]),
                tagline=r["tagline"],
                system_prompt=r["system_prompt"],
                is_custom=bool(r["is_custom"]),
            )
            for r in rows
        ]

    async def get_personas_by_slugs(self, slugs: list[str]) -> list[PersonaRecord]:
        all_p = {p.slug: p for p in await self.list_personas()}
        return [all_p[s] for s in slugs if s in all_p]

    async def add_custom_persona(
        self,
        *,
        slug: str,
        name: str,
        role: str,
        avatar: str,
        color: str,
        tagline: str,
        system_prompt: str,
    ) -> None:
        async with aiosqlite.connect(self.path) as db:
            await db.execute(
                """
                INSERT INTO personas
                    (slug, name, role, avatar, color, default_selected, tagline, system_prompt, is_custom, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?, 1, ?)
                """,
                (
                    slug.strip().lower(),
                    name.strip(),
                    role.strip(),
                    avatar.strip() or "💬",
                    color.strip() or "slate",
                    tagline.strip(),
                    system_prompt.strip(),
                    utc_now_iso(),
                ),
            )
            await db.commit()

    async def delete_custom_persona(self, slug: str) -> bool:
        async with aiosqlite.connect(self.path) as db:
            cur = await db.execute(
                "DELETE FROM personas WHERE slug = ? AND is_custom = 1",
                (slug,),
            )
            await db.commit()
            return cur.rowcount > 0

    async def create_debate(
        self,
        *,
        topic: str,
        context: str,
        tone: str,
        language: str,
        rounds: int,
        persona_slugs: list[str],
        model_used: str,
    ) -> int:
        async with aiosqlite.connect(self.path) as db:
            cur = await db.execute(
                """
                INSERT INTO debates
                    (topic, context, tone, language, rounds, persona_slugs_json,
                     status, model_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (
                    topic.strip(),
                    context.strip(),
                    tone,
                    language,
                    rounds,
                    json.dumps(persona_slugs),
                    model_used,
                    utc_now_iso(),
                ),
            )
            await db.commit()
            assert cur.lastrowid is not None
            return cur.lastrowid

    async def add_turn(
        self,
        *,
        debate_id: int,
        round_num: int,
        turn_order: int,
        persona: PersonaRecord,
        stance: str,
        content: str,
    ) -> int:
        async with aiosqlite.connect(self.path) as db:
            cur = await db.execute(
                """
                INSERT INTO turns
                    (debate_id, round_num, turn_order, persona_slug, persona_name,
                     persona_role, persona_avatar, persona_color, stance, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    debate_id,
                    round_num,
                    turn_order,
                    persona.slug,
                    persona.name,
                    persona.role,
                    persona.avatar,
                    persona.color,
                    stance,
                    content.strip(),
                    utc_now_iso(),
                ),
            )
            await db.commit()
            assert cur.lastrowid is not None
            return cur.lastrowid

    async def finish_debate(
        self,
        debate_id: int,
        *,
        status: str,
        verdict: dict[str, Any] | None = None,
        usage: dict[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        u = usage or {}
        async with aiosqlite.connect(self.path) as db:
            await db.execute(
                """
                UPDATE debates
                SET status = ?, verdict_json = ?, prompt_tokens = ?, completion_tokens = ?,
                    total_tokens = ?, error = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    json.dumps(verdict, ensure_ascii=False) if verdict is not None else None,
                    int(u.get("prompt_tokens", 0)),
                    int(u.get("completion_tokens", 0)),
                    int(u.get("total_tokens", 0)),
                    error,
                    utc_now_iso(),
                    debate_id,
                ),
            )
            await db.commit()

    async def list_debates(self, limit: int = 30) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            rows = await db.execute_fetchall(
                """
                SELECT id, topic, tone, language, rounds, persona_slugs_json, status,
                       model_used, verdict_json, total_tokens, created_at, finished_at
                FROM debates
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["persona_slugs"] = json.loads(d.pop("persona_slugs_json") or "[]")
            v_raw = d.pop("verdict_json")
            d["verdict"] = json.loads(v_raw) if v_raw else None
            out.append(d)
        return out

    async def get_debate(self, debate_id: int) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            row = await (await db.execute("SELECT * FROM debates WHERE id = ?", (debate_id,))).fetchone()
            if not row:
                return None
            debate = dict(row)
            debate["persona_slugs"] = json.loads(debate.pop("persona_slugs_json") or "[]")
            v_raw = debate.pop("verdict_json")
            debate["verdict"] = json.loads(v_raw) if v_raw else None
            turn_rows = await db.execute_fetchall(
                "SELECT * FROM turns WHERE debate_id = ? ORDER BY round_num ASC, turn_order ASC, id ASC",
                (debate_id,),
            )
            debate["turns"] = [dict(t) for t in turn_rows]
            return debate
