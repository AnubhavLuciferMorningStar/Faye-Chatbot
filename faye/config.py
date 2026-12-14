"""All settings come from environment variables (.env). Nothing about your
schema, model names, ports or branding is decided in code.

Required variables describe your database and security. Everything else has a
neutral default that you can override in .env (see .env.example).
"""
from __future__ import annotations

import json
import re
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent


def _drop_empty_aws_vars() -> None:
    """An empty line such as `AWS_PROFILE=` in .env becomes an empty environment variable,
    and the AWS library then looks for a profile with an empty name. Treat empty as unset."""
    for name in [n for n, v in os.environ.items() if n.startswith("AWS_") and not v.strip()]:
        del os.environ[name]


_drop_empty_aws_vars()
PROVIDERS = ("bedrock", "ollama")


def _text(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _text(name)
    return int(raw) if raw else default


def _float(name: str, default: float) -> float:
    raw = _text(name)
    return float(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = _text(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _list(name: str, separator: str = ",") -> list[str]:
    return [part.strip() for part in _text(name).split(separator) if part.strip()]


def _json_map(name: str) -> dict[str, str]:
    raw = _text(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{name} must be valid JSON, e.g. {{\"table\": \"column\"}}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{name} must be a JSON object")
    return {str(k): str(v) for k, v in value.items()}


def _link_map(name: str) -> dict[str, tuple[str, str, str]]:
    """OWNER_LINK_MAP: {"child_table": "child_column=parent_table.parent_column"}."""
    links: dict[str, tuple[str, str, str]] = {}
    for table, spec in _json_map(name).items():
        match = re.fullmatch(r"\s*(\w+)\s*=\s*(\w+)\.(\w+)\s*", spec)
        if not match:
            raise RuntimeError(
                f"{name} entry for '{table}' must look like \"column=parent_table.parent_column\", got '{spec}'"
            )
        links[table] = (match.group(1), match.group(2), match.group(3))
    return links


def _path(name: str, default: str) -> Path:
    raw = Path(_text(name, default)).expanduser()
    return raw if raw.is_absolute() else ROOT_DIR / raw


@dataclass(frozen=True)
class Settings:
    # Branding and UI copy
    bot_name: str
    bot_context: str
    bot_tagline: str
    greeting_template: str
    suggested_prompts: list[str]
    accent_color: str
    id_label: str
    verify_label: str

    # Language models
    llm_provider: str
    llm_model: str
    llm_temperature: float | None
    llm_reasoning: bool
    embedding_provider: str
    embedding_model: str
    aws_region: str
    aws_profile: str
    ollama_base_url: str
    agent_max_steps: int
    history_turns: int

    # Relational database (MySQL)
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    user_table: str
    user_id_column: str
    user_name_columns: list[str]
    auth_verify_column: str
    owner_column_map: dict[str, str]
    owner_link_map: dict[str, tuple[str, str, str]]
    shared_tables: list[str]
    hidden_tables: list[str]
    sensitive_column_patterns: list[str]
    max_rows: int
    db_pool_recycle: int

    # MongoDB (conversation storage)
    mongo_uri: str
    mongo_db: str
    mongo_collection: str
    mongo_timeout_ms: int

    # RAG (ChromaDB)
    chroma_dir: Path
    chroma_collection: str
    pdf_dir: Path
    chunk_size: int
    chunk_overlap: int
    rag_top_k: int
    rag_max_distance: float
    rag_max_field_chars: int
    rag_max_rows_per_table: int
    embed_batch_size: int

    # Optional web search
    web_search_enabled: bool
    web_search_results: int

    # Web server and security
    host: str
    port: int
    app_secret: str
    token_ttl_hours: int
    login_max_attempts: int
    login_window_seconds: int
    max_message_chars: int

    @property
    def web_search_available(self) -> bool:
        return self.web_search_enabled and bool(_text("TAVILY_API_KEY"))

    def greeting_for(self, name: str) -> str:
        return self.greeting_template.replace("{name}", name).replace("{bot}", self.bot_name)


REQUIRED = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_MODEL",
    "DB_HOST",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
    "USER_TABLE",
    "USER_ID_COLUMN",
    "MONGO_URI",
    "APP_SECRET",
)


def load_settings() -> Settings:
    _drop_empty_aws_vars()
    missing = [name for name in REQUIRED if not _text(name)]
    if missing:
        raise RuntimeError("Missing required settings in .env: " + ", ".join(missing))

    llm_provider = _text("LLM_PROVIDER").lower()
    embedding_provider = _text("EMBEDDING_PROVIDER").lower()
    for name, value in (("LLM_PROVIDER", llm_provider), ("EMBEDDING_PROVIDER", embedding_provider)):
        if value not in PROVIDERS:
            raise RuntimeError(f"{name} must be one of: {', '.join(PROVIDERS)}")
    aws_region = _text("AWS_REGION") or _text("AWS_DEFAULT_REGION")
    if "bedrock" in (llm_provider, embedding_provider) and not aws_region:
        raise RuntimeError("AWS_REGION is required when a provider is bedrock")

    return Settings(
        bot_name=_text("BOT_NAME", "Faye"),
        bot_context=_text("BOT_CONTEXT", "a customer support assistant for this platform"),
        bot_tagline=_text("BOT_TAGLINE", "Your personal assistant"),
        greeting_template=_text(
            "GREETING_TEMPLATE",
            "Hi {name}, I'm {bot}. Ask me about your own records or about our documents.",
        ),
        suggested_prompts=_list("SUGGESTED_PROMPTS", "|"),
        accent_color=_text("UI_ACCENT_COLOR", "#0e7c7b"),
        id_label=_text("LOGIN_ID_LABEL", "User ID"),
        verify_label=_text("LOGIN_VERIFY_LABEL", "Verification"),
        llm_provider=llm_provider,
        llm_model=_text("LLM_MODEL"),
        llm_temperature=_float("LLM_TEMPERATURE", 0.0) if _text("LLM_TEMPERATURE") else None,
        llm_reasoning=_bool("LLM_REASONING", False),
        embedding_provider=embedding_provider,
        embedding_model=_text("EMBEDDING_MODEL"),
        aws_region=aws_region,
        aws_profile=_text("AWS_PROFILE"),
        ollama_base_url=_text("OLLAMA_BASE_URL"),
        agent_max_steps=_int("AGENT_MAX_STEPS", 8),
        history_turns=_int("HISTORY_TURNS", 10),
        db_host=_text("DB_HOST"),
        db_port=_int("DB_PORT", 3306),
        db_name=_text("DB_NAME"),
        db_user=_text("DB_USER"),
        db_password=os.getenv("DB_PASSWORD", ""),
        user_table=_text("USER_TABLE"),
        user_id_column=_text("USER_ID_COLUMN"),
        user_name_columns=_list("USER_NAME_COLUMNS"),
        auth_verify_column=_text("AUTH_VERIFY_COLUMN"),
        owner_column_map=_json_map("OWNER_COLUMN_MAP"),
        owner_link_map=_link_map("OWNER_LINK_MAP"),
        shared_tables=_list("SHARED_TABLES"),
        hidden_tables=_list("HIDDEN_TABLES"),
        sensitive_column_patterns=[
            p.lower() for p in _list("SENSITIVE_COLUMN_PATTERNS")
        ]
        or ["password", "passwd", "pwd", "secret", "token", "otp", "hash", "cvv", "pin"],
        max_rows=_int("MAX_ROWS", 20),
        db_pool_recycle=_int("DB_POOL_RECYCLE_SECONDS", 280),
        mongo_uri=_text("MONGO_URI"),
        mongo_db=_text("MONGO_DB", "faye"),
        mongo_collection=_text("MONGO_COLLECTION", "conversations"),
        mongo_timeout_ms=_int("MONGO_TIMEOUT_MS", 5000),
        chroma_dir=_path("CHROMA_DIR", "storage/chroma"),
        chroma_collection=_text("CHROMA_COLLECTION", "faye_knowledge"),
        pdf_dir=_path("PDF_DIR", "data/pdfs"),
        chunk_size=_int("RAG_CHUNK_SIZE", 900),
        chunk_overlap=_int("RAG_CHUNK_OVERLAP", 120),
        rag_top_k=_int("RAG_TOP_K", 5),
        rag_max_distance=_float("RAG_MAX_DISTANCE", 0.0),
        rag_max_field_chars=_int("RAG_MAX_FIELD_CHARS", 1000),
        rag_max_rows_per_table=_int("RAG_MAX_ROWS_PER_TABLE", 50000),
        embed_batch_size=_int("EMBED_BATCH_SIZE", 64),
        web_search_enabled=_bool("ENABLE_WEB_SEARCH", True),
        web_search_results=_int("WEB_SEARCH_RESULTS", 4),
        host=_text("HOST", "127.0.0.1"),
        port=_int("PORT", 8000),
        app_secret=_text("APP_SECRET"),
        token_ttl_hours=_int("TOKEN_TTL_HOURS", 12),
        login_max_attempts=_int("LOGIN_MAX_ATTEMPTS", 8),
        login_window_seconds=_int("LOGIN_WINDOW_SECONDS", 300),
        max_message_chars=_int("MAX_MESSAGE_CHARS", 2000),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()