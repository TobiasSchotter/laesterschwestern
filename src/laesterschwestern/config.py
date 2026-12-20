from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    llm_base_url: str = Field(default="", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="Qwen/Qwen4-35B-A3B", alias="LLM_MODEL")

    default_language: str = Field(default="de", alias="DEFAULT_LANGUAGE")
    default_rounds: int = Field(default=2, alias="DEFAULT_ROUNDS")
    default_tone: str = Field(default="roast", alias="DEFAULT_TONE")

    database_path: Path = Field(default=Path("data/laesterschwestern.db"), alias="DATABASE_PATH")
    personas_file: Path = Field(default=Path("personas.yaml"), alias="PERSONAS_FILE")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url.strip() and self.llm_api_key.strip())


class PersonaSeed(BaseModel):
    slug: str
    name: str
    role: str
    avatar: str = "💬"
    color: str = "slate"
    default_selected: bool = False
    tagline: str = ""
    system_prompt: str


def load_persona_seeds(path: Path) -> list[PersonaSeed]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [PersonaSeed(**item) for item in (raw.get("personas") or [])]
