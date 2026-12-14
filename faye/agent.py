"""The chat agent: builds a per-user tool set, runs the model, and turns the
run into a stream of small events for the UI (status updates, then the answer)."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from string import Template
from typing import Any, Iterator

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError

from .config import Settings
from .db import Database, UserIdentity
from .models import build_llm
from .rag import KnowledgeStore
from .store import ConversationStore
from .tools import build_tools

log = logging.getLogger("faye.agent")

PROMPT_FILE = Path(__file__).parent / "prompts" / "system_prompt.txt"
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
NODES_PER_STEP = 2  # one model node and one tool node per agent step


def message_text(message: AIMessage) -> str:
    """The visible text of a reply. Reasoning blocks and <think> sections are dropped."""
    content = message.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return THINK_BLOCK.sub("", str(content)).strip()


class FayeAgent:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        knowledge: KnowledgeStore,
        store: ConversationStore,
        llm: BaseChatModel | None = None,
    ):
        self.settings = settings
        self.db = db
        self.knowledge = knowledge
        self.store = store
        self.llm = llm or build_llm(settings)
        self._prompt_template = Template(PROMPT_FILE.read_text(encoding="utf-8"))

    def _system_prompt(self, user: UserIdentity, has_web_search: bool) -> str:
        web_rule = (
            "- web_search: general public information that is not in the documents or database. "
            "Never put personal or account details in the query."
            if has_web_search
            else "Web search is not available."
        )
        return self._prompt_template.safe_substitute(
            bot_name=self.settings.bot_name,
            bot_context=self.settings.bot_context,
            user_name=user.name,
            schema=self.db.schema_summary(),
            web_search_rule=web_rule,
            max_rows=self.settings.max_rows,
        )

    def stream_reply(self, user: UserIdentity, session_id: str, message: str) -> Iterator[dict[str, Any]]:
        """Yield {"type": "status" | "answer" | "error", "text": ...} events."""
        try:
            tools = build_tools(self.settings, self.db, self.knowledge, user)
            labels = {t.name: (t.metadata or {}).get("status", t.name) for t in tools}
            graph = create_agent(self.llm, tools, system_prompt=self._system_prompt(user, "web_search" in labels))

            history = self.store.history(user.user_id, session_id, self.settings.history_turns)
            messages = [*history, {"role": "user", "content": message}]

            final_text = ""
            tools_used: list[str] = []
            for update in graph.stream(
                {"messages": messages},
                config={"recursion_limit": self.settings.agent_max_steps * NODES_PER_STEP + 1},
                stream_mode="updates",
            ):
                for payload in update.values():
                    if not isinstance(payload, dict):
                        continue
                    new_messages = payload.get("messages") or []
                    if not isinstance(new_messages, list):
                        new_messages = [new_messages]
                    for msg in new_messages:
                        if not isinstance(msg, AIMessage):
                            continue
                        if msg.tool_calls:
                            for call in msg.tool_calls:
                                tools_used.append(call["name"])
                                yield {"type": "status", "text": labels.get(call["name"], "Working on it")}
                        else:
                            final_text = message_text(msg)

            if not final_text:
                final_text = "I could not put an answer together for that. Could you try asking it another way?"
        except GraphRecursionError:
            log.warning("Agent hit the step limit for user %s", user.user_id)
            yield {"type": "error", "text": "That took too many steps. Could you ask a narrower question?"}
            return
        except Exception:  # noqa: BLE001
            log.exception("Agent run failed")
            yield {"type": "error", "text": "Something went wrong on my side. Please try again."}
            return

        try:
            self.store.append_exchange(user, session_id, message, final_text, sorted(set(tools_used)))
        except Exception:  # noqa: BLE001 - never lose the answer because logging failed
            log.exception("Could not save the conversation to MongoDB")
        yield {"type": "answer", "text": final_text}