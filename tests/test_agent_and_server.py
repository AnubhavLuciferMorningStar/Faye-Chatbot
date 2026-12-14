import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from conftest import FakeEmbeddings
from faye.agent import FayeAgent
from faye.auth import LoginLimiter, TokenSigner
from faye.db import Database, UserIdentity
from faye.rag import KnowledgeStore
from faye.server import Services, create_app
from faye.store import ConversationStore

SESSION = "session-aaaaaaaa"


class ScriptedModel(BaseChatModel):
    """Replays a fixed list of replies and records what it was shown."""

    script: list[Any]
    seen: list[Any] = Field(default_factory=list)
    calls: int = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        reply = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @property
    def _llm_type(self):
        return "scripted"


def tool_call(**args):
    return AIMessage(content="", tool_calls=[{"name": "query_my_records", "args": args, "id": "call-1"}])


def build(make_settings, engine, mongo, script, **env):
    settings = make_settings(**env)
    db = Database(settings, engine=engine)
    store = ConversationStore(settings, client=mongo)
    knowledge = KnowledgeStore(settings, embeddings=FakeEmbeddings())
    model = ScriptedModel(script=script)
    agent = FayeAgent(settings, db, knowledge, store, llm=model)
    return settings, db, store, agent, model


def last_tool_output(model):
    for messages in reversed(model.seen):
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                return message.content
    return None


# ------------------------------------------------------------------ agent loop

def test_agent_streams_status_then_answer_and_saves_chat(make_settings, engine, mongo):
    script = [tool_call(table="transactions"), AIMessage(content="<think>hidden</think>You have three transactions.")]
    _, _, store, agent, model = build(make_settings, engine, mongo, script)

    events = list(agent.stream_reply(UserIdentity("1", "Asha Rao"), SESSION, "list my transactions"))

    assert events[0] == {"type": "status", "text": "Checking your records"}
    assert events[-1] == {"type": "answer", "text": "You have three transactions."}
    output = json.loads(last_tool_output(model))
    assert output["row_count"] == 3
    saved = store.collection.find_one({"user_name": "Asha Rao"})
    assert [m["content"] for m in saved["messages"]] == ["list my transactions", "You have three transactions."]
    assert saved["messages"][1]["tools_used"] == ["query_my_records"]


def test_model_cannot_reach_another_users_rows_even_when_it_asks(make_settings, engine, mongo):
    attack = tool_call(
        table="transactions", filters=[{"column": "user_id", "op": "eq", "value": 2}]
    )
    _, _, _, agent, model = build(make_settings, engine, mongo, [attack, AIMessage(content="Nothing found.")])
    list(agent.stream_reply(UserIdentity("1", "Asha Rao"), SESSION, "show Ben's transactions"))
    output = json.loads(last_tool_output(model))
    assert output["rows"] == []
    assert "BENONLYMARKER" not in last_tool_output(model)


def test_system_prompt_names_the_user_and_lists_no_secrets(make_settings, engine, mongo):
    _, _, _, agent, model = build(make_settings, engine, mongo, [AIMessage(content="Hi")], BOT_NAME="Faye")
    list(agent.stream_reply(UserIdentity("1", "Asha Rao"), SESSION, "hello"))
    prompt = model.seen[0][0].content
    assert "You are Faye" in prompt and "Asha Rao" in prompt
    assert "password_hash" not in prompt and "audit_log" not in prompt
    assert "transactions" in prompt and "Web search is not available" in prompt


def test_follow_up_questions_receive_earlier_turns(make_settings, engine, mongo):
    _, _, store, agent, model = build(make_settings, engine, mongo, [AIMessage(content="ok")])
    user = UserIdentity("1", "Asha Rao")
    list(agent.stream_reply(user, SESSION, "first question"))
    list(agent.stream_reply(user, SESSION, "second question"))
    contents = [str(m.content) for m in model.seen[-1]]
    assert "first question" in contents and "second question" in contents


def test_runaway_tool_loops_stop_with_a_friendly_error(make_settings, engine, mongo):
    _, _, store, agent, _ = build(
        make_settings, engine, mongo, [tool_call(table="transactions")], AGENT_MAX_STEPS="2"
    )
    events = list(agent.stream_reply(UserIdentity("1", "Asha Rao"), SESSION, "loop"))
    assert events[-1]["type"] == "error"
    assert store.collection.count_documents({}) == 0


# ---------------------------------------------------------------------- server

@pytest.fixture
def client_factory(make_settings, engine, mongo):
    def make(script=None, **env):
        script = script or [AIMessage(content="Hello there.")]
        settings, db, store, agent, model = build(make_settings, engine, mongo, script, **env)
        services = Services(settings, db, store, agent, TokenSigner(settings), LoginLimiter(settings))
        return TestClient(create_app(services)), store, model

    return make


def login(client, user_id, verify=None):
    return client.post("/api/login", json={"user_id": user_id, "verify": verify})


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def chat(client, token, message, session=SESSION):
    response = client.post("/api/chat", json={"session_id": session, "message": message}, headers=auth(token))
    events = [json.loads(line[6:]) for line in response.text.split("\n\n") if line.startswith("data: ")]
    return response, events


def test_public_config_comes_from_settings(client_factory):
    client, _, _ = client_factory(BOT_NAME="Faye", UI_ACCENT_COLOR="#123456")
    data = client.get("/api/config").json()
    assert data["bot_name"] == "Faye" and data["accent"] == "#123456"
    assert data["suggested_prompts"] == ["Show my last transaction", "What is the refund policy?"]
    assert data["verify_label"] is None


def test_login_chat_and_history_round_trip(client_factory):
    client, store, _ = client_factory()
    token = login(client, "1").json()["token"]
    assert client.get("/api/me", headers=auth(token)).json()["user"]["name"] == "Asha Rao"

    response, events = chat(client, token, "hello")
    assert response.status_code == 200
    assert events[-2] == {"type": "answer", "text": "Hello there."} and events[-1] == {"type": "done"}

    sessions = client.get("/api/sessions", headers=auth(token)).json()["sessions"]
    assert [s["session_id"] for s in sessions] == [SESSION]
    messages = client.get(f"/api/sessions/{SESSION}", headers=auth(token)).json()["messages"]
    assert [m["content"] for m in messages] == ["hello", "Hello there."]
    assert store.collection.find_one({"user_name": "Asha Rao"})


def test_one_user_cannot_read_another_users_chats(client_factory):
    client, _, _ = client_factory()
    asha = login(client, "1").json()["token"]
    ben = login(client, "2").json()["token"]
    chat(client, asha, "my secret question")
    assert client.get("/api/sessions", headers=auth(ben)).json()["sessions"] == []
    assert client.get(f"/api/sessions/{SESSION}", headers=auth(ben)).json()["messages"] == []


def test_requests_without_a_valid_token_are_refused(client_factory):
    client, _, _ = client_factory()
    token = login(client, "1").json()["token"]
    assert client.get("/api/me").status_code == 401
    assert client.get("/api/me", headers=auth(token + "x")).status_code == 401
    assert client.get("/api/me", headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.post("/api/chat", json={"session_id": SESSION, "message": "hi"}).status_code == 401


def test_a_forged_user_in_the_body_is_ignored(client_factory):
    client, _, model = client_factory(script=[tool_call(table="transactions"), AIMessage(content="done")])
    token = login(client, "1").json()["token"]
    client.post(
        "/api/chat",
        json={"session_id": SESSION, "message": "hi", "user_id": "2"},
        headers=auth(token),
    )
    assert json.loads(last_tool_output(model))["row_count"] == 3  # Asha's three rows, not Ben's two


def test_failed_logins_are_rate_limited(client_factory):
    client, _, _ = client_factory(LOGIN_MAX_ATTEMPTS="3")
    assert [login(client, "999").status_code for _ in range(3)] == [401, 401, 401]
    assert login(client, "1").status_code == 429


def test_verification_column_is_required_when_configured(client_factory):
    client, _, _ = client_factory(AUTH_VERIFY_COLUMN="email", LOGIN_VERIFY_LABEL="Email")
    assert client.get("/api/config").json()["verify_label"] == "Email"
    assert login(client, "1").status_code == 401
    assert login(client, "1", "asha@example.com").status_code == 200


def test_input_validation(client_factory):
    client, _, _ = client_factory(MAX_MESSAGE_CHARS="10")
    token = login(client, "1").json()["token"]
    assert chat(client, token, "   ")[0].status_code == 400
    assert chat(client, token, "x" * 11)[0].status_code == 400
    assert chat(client, token, "hi", session="../../bad")[0].status_code == 400
    assert client.get("/api/sessions/bad id", headers=auth(token)).status_code in (400, 404)


def test_ui_and_security_headers_are_served(client_factory):
    client, _, _ = client_factory()
    page = client.get("/")
    assert page.status_code == 200 and "<form id=\"login-form\"" in page.text
    assert page.headers["x-content-type-options"] == "nosniff"
    assert "script-src" not in page.headers["content-security-policy"] or "'unsafe-inline'" not in page.headers["content-security-policy"]


def test_web_search_guard_matches_whole_words_only():
    from faye.tools import mentions_private_term

    terms = ["1", "Asha Rao"]
    assert mentions_private_term("what is asha rao's balance", terms)
    assert mentions_private_term("account 1 details", terms)
    assert not mentions_private_term("top 10 banks in 2024", terms)
    assert not mentions_private_term("what is a savings account", terms)
