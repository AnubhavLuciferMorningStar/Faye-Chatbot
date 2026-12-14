"""Web server: JSON API, streamed chat replies, and the static chat UI."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import FayeAgent
from .auth import LoginLimiter, TokenSigner
from .config import Settings, get_settings
from .db import Database, UserIdentity
from .rag import KnowledgeStore
from .store import ConversationStore, valid_session_id

STATIC_DIR = Path(__file__).parent / "static"
MAX_LOGIN_FIELD = 128

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
}

log = logging.getLogger("faye.server")


@dataclass
class Services:
    settings: Settings
    db: Database
    store: ConversationStore
    agent: FayeAgent
    signer: TokenSigner
    limiter: LoginLimiter


def build_services(settings: Settings) -> Services:
    db = Database(settings)
    store = ConversationStore(settings)
    store.ping()
    knowledge = KnowledgeStore(settings)
    if knowledge.count() == 0:
        log.warning("The ChromaDB index is empty. Run `python -m faye.ingest` to enable document search.")
    return Services(
        settings=settings,
        db=db,
        store=store,
        agent=FayeAgent(settings, db, knowledge, store),
        signer=TokenSigner(settings),
        limiter=LoginLimiter(settings),
    )


class LoginRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=MAX_LOGIN_FIELD)
    verify: str | None = Field(default=None, max_length=MAX_LOGIN_FIELD)


class ChatRequest(BaseModel):
    session_id: str
    message: str


def create_app(services: Services | None = None) -> FastAPI:
    svc = services or build_services(get_settings())
    s = svc.settings
    app = FastAPI(title=f"{s.bot_name} chatbot", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        for header, value in SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        return response

    def current_user(authorization: str = Header(default="")) -> UserIdentity:
        scheme, _, token = authorization.partition(" ")
        user = svc.signer.verify(token) if scheme.lower() == "bearer" and token else None
        if user is None:
            raise HTTPException(status_code=401, detail="Please sign in again.")
        return user

    @app.get("/api/config")
    def public_config():
        return {
            "bot_name": s.bot_name,
            "tagline": s.bot_tagline,
            "accent": s.accent_color,
            "suggested_prompts": s.suggested_prompts,
            "id_label": s.id_label,
            "verify_label": s.verify_label if s.auth_verify_column else None,
        }

    @app.post("/api/login")
    def login(body: LoginRequest, request: Request):
        client = request.client.host if request.client else "unknown"
        if svc.limiter.blocked(client):
            raise HTTPException(status_code=429, detail="Too many attempts. Please wait a few minutes.")
        user = svc.db.authenticate(body.user_id.strip(), body.verify)
        if user is None:
            svc.limiter.record_failure(client)
            raise HTTPException(status_code=401, detail="Those details do not match our records.")
        svc.limiter.clear(client)
        return {
            "token": svc.signer.issue(user),
            "user": {"id": user.user_id, "name": user.name},
            "greeting": s.greeting_for(user.name),
        }

    @app.get("/api/me")
    def me(user: UserIdentity = Depends(current_user)):
        return {"user": {"id": user.user_id, "name": user.name}, "greeting": s.greeting_for(user.name)}

    @app.get("/api/sessions")
    def sessions(user: UserIdentity = Depends(current_user)):
        return {"sessions": svc.store.list_sessions(user.user_id)}

    @app.get("/api/sessions/{session_id}")
    def session_messages(session_id: str, user: UserIdentity = Depends(current_user)):
        if not valid_session_id(session_id):
            raise HTTPException(status_code=400, detail="Invalid session id.")
        return {"messages": svc.store.get_messages(user.user_id, session_id)}

    @app.post("/api/chat")
    def chat(body: ChatRequest, user: UserIdentity = Depends(current_user)):
        message = body.message.strip()
        if not valid_session_id(body.session_id):
            raise HTTPException(status_code=400, detail="Invalid session id.")
        if not message:
            raise HTTPException(status_code=400, detail="Please type a message.")
        if len(message) > s.max_message_chars:
            raise HTTPException(
                status_code=400, detail=f"Messages can be at most {s.max_message_chars} characters."
            )

        def event_stream():
            for event in svc.agent.stream_reply(user, body.session_id, message):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield 'data: {"type": "done"}\n\n'

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = get_settings()
    uvicorn.run("faye.server:create_app", factory=True, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
