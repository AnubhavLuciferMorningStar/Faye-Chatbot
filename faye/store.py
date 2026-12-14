"""Conversation storage in MongoDB.

One document per (user, chat session). Each document carries the person's
name and id plus the messages in order, so you can find a person's whole chat
history by name or by id:

    {user_id, user_name, session_id, title, created_at, updated_at,
     messages: [{role, content, at, tools_used?}]}
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient

from .config import Settings
from .db import UserIdentity

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
TITLE_LENGTH = 60


def valid_session_id(value: str) -> bool:
    return bool(SESSION_ID_PATTERN.match(value or ""))


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ConversationStore:
    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        self.client = client or MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=settings.mongo_timeout_ms)
        self.collection = self.client[settings.mongo_db][settings.mongo_collection]
        self.collection.create_index([("user_id", ASCENDING), ("session_id", ASCENDING)], unique=True)
        self.collection.create_index([("user_id", ASCENDING), ("updated_at", DESCENDING)])
        self.collection.create_index([("user_name", ASCENDING)])

    def ping(self) -> None:
        self.client.admin.command("ping")

    def append_exchange(
        self,
        user: UserIdentity,
        session_id: str,
        user_text: str,
        assistant_text: str,
        tools_used: list[str] | None = None,
    ) -> None:
        now = _now()
        assistant_message: dict[str, Any] = {"role": "assistant", "content": assistant_text, "at": now}
        if tools_used:
            assistant_message["tools_used"] = tools_used
        self.collection.update_one(
            {"user_id": user.user_id, "session_id": session_id},
            {
                "$setOnInsert": {"created_at": now, "title": user_text.strip()[:TITLE_LENGTH]},
                "$set": {"user_name": user.name, "updated_at": now},
                "$push": {
                    "messages": {
                        "$each": [{"role": "user", "content": user_text, "at": now}, assistant_message]
                    }
                },
            },
            upsert=True,
        )

    def history(self, user_id: str, session_id: str, turns: int) -> list[dict[str, str]]:
        """The last `turns` exchanges of one session, oldest first, for model context."""
        doc = self.collection.find_one(
            {"user_id": user_id, "session_id": session_id},
            {"messages": {"$slice": -max(1, turns) * 2}},
        )
        if not doc:
            return []
        return [{"role": m["role"], "content": m["content"]} for m in doc.get("messages", [])]

    def list_sessions(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        cursor = (
            self.collection.find({"user_id": user_id}, {"session_id": 1, "title": 1, "updated_at": 1})
            .sort("updated_at", DESCENDING)
            .limit(limit)
        )
        return [
            {
                "session_id": d["session_id"],
                "title": d.get("title") or "New chat",
                "updated_at": d["updated_at"].isoformat(),
            }
            for d in cursor
        ]

    def get_messages(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        doc = self.collection.find_one({"user_id": user_id, "session_id": session_id})
        if not doc:
            return []
        return [
            {"role": m["role"], "content": m["content"], "at": m["at"].isoformat()}
            for m in doc.get("messages", [])
        ]
