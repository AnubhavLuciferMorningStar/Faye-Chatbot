"""Checks every connection Faye needs and says plainly what works.

    python -m faye.check

Run it after filling in .env and before starting the app. It never changes data.
"""
from __future__ import annotations

import sys
from typing import Callable

from langchain_core.tools import tool

from .agent import message_text
from .config import get_settings
from .db import Database
from .models import build_embeddings, build_llm
from .store import ConversationStore


def main() -> int:
    results: list[tuple[str, bool, str]] = []

    def step(name: str, action: Callable[[], str]) -> None:
        try:
            results.append((name, True, action()))
        except Exception as exc:  # noqa: BLE001 - the whole point is to report any failure
            results.append((name, False, f"{type(exc).__name__}: {exc}"))
        label = "ok  " if results[-1][1] else "FAIL"
        print(f"[{label}] {name}: {results[-1][2]}")

    holder: dict = {}

    def load_settings() -> str:
        holder["settings"] = get_settings()
        s = holder["settings"]
        return f"chat model {s.llm_model} ({s.llm_provider}), embeddings {s.embedding_model} ({s.embedding_provider})"

    step("Settings", load_settings)
    if "settings" not in holder:
        return 1
    settings = holder["settings"]

    def mongo() -> str:
        ConversationStore(settings).ping()
        return "connected"

    def mysql() -> str:
        db = Database(settings)
        holder["db"] = db
        lines = [f"connected, {len(db.tables)} tables exposed: {', '.join(db.tables)}"]
        if db.no_owner_tables:
            lines.append(
                f"        hidden, no '{settings.user_id_column}' column (see OWNER_COLUMN_MAP): {', '.join(db.no_owner_tables)}"
            )
        if db.unreadable_tables:
            lines.append(f"        hidden, the database user cannot read them: {', '.join(db.unreadable_tables)}")
        if db.hidden_by_setting:
            lines.append(f"        hidden by HIDDEN_TABLES: {', '.join(db.hidden_by_setting)}")
        return "\n".join(lines)

    def embeddings() -> str:
        vector = build_embeddings(settings).embed_query("hello")
        return f"works, {len(vector)} dimensions"

    def chat_model() -> str:
        reply = build_llm(settings).invoke("Reply with the single word OK.")
        text = message_text(reply)
        if not text:
            raise RuntimeError("the model returned no readable text")
        return f"replied: {text[:60]!r}"

    def tool_calling() -> str:
        @tool
        def get_number() -> int:
            """Returns the secret number."""
            return 7

        model = build_llm(settings).bind_tools([get_number])
        reply = model.invoke("What is the secret number? Use the tool to find out.")
        if not reply.tool_calls:
            raise RuntimeError(
                "the model answered without calling the tool. Faye needs a model that supports tool calling"
            )
        return f"works, the model called {reply.tool_calls[0]['name']}"

    step("MongoDB", mongo)
    step("MySQL", mysql)
    step("Embeddings", embeddings)
    step("Chat model", chat_model)
    step("Tool calling", tool_calling)

    failed = [name for name, ok, _ in results if not ok]
    print("\nAll checks passed." if not failed else f"\nNeeds attention: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())