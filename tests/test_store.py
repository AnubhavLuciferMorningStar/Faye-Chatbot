import time

import pytest

from faye.db import UserIdentity
from faye.store import ConversationStore, valid_session_id

ASHA = UserIdentity("1", "Asha Rao")
BEN = UserIdentity("2", "Ben Cole")
SESSION_A = "session-aaaaaaaa"
SESSION_B = "session-bbbbbbbb"


@pytest.fixture
def store(make_settings, mongo):
    return ConversationStore(make_settings(), client=mongo)


def test_conversation_is_saved_under_the_persons_name(store):
    store.append_exchange(ASHA, SESSION_A, "What is my balance?", "It is 120.", ["query_my_records"])
    doc = store.collection.find_one({"user_name": "Asha Rao"})
    assert doc["user_id"] == "1" and doc["session_id"] == SESSION_A
    assert [m["role"] for m in doc["messages"]] == ["user", "assistant"]
    assert doc["messages"][1]["tools_used"] == ["query_my_records"]
    assert doc["title"] == "What is my balance?"


def test_follow_up_turns_append_to_the_same_document(store):
    store.append_exchange(ASHA, SESSION_A, "one", "reply one")
    store.append_exchange(ASHA, SESSION_A, "two", "reply two")
    assert store.collection.count_documents({"user_id": "1"}) == 1
    assert [m["content"] for m in store.get_messages("1", SESSION_A)] == ["one", "reply one", "two", "reply two"]


def test_history_returns_only_the_last_turns_in_order(store):
    for i in range(5):
        store.append_exchange(ASHA, SESSION_A, f"q{i}", f"a{i}")
    history = store.history("1", SESSION_A, turns=2)
    assert [m["content"] for m in history] == ["q3", "a3", "q4", "a4"]
    assert history[0]["role"] == "user"


def test_users_cannot_read_each_others_sessions(store):
    store.append_exchange(ASHA, SESSION_A, "private question", "private answer")
    assert store.get_messages("2", SESSION_A) == []
    assert store.history("2", SESSION_A, 5) == []
    assert store.list_sessions("2") == []


def test_same_session_id_for_two_users_stays_separate(store):
    store.append_exchange(ASHA, SESSION_A, "asha says", "ok")
    store.append_exchange(BEN, SESSION_A, "ben says", "ok")
    assert [m["content"] for m in store.get_messages("1", SESSION_A)][0] == "asha says"
    assert [m["content"] for m in store.get_messages("2", SESSION_A)][0] == "ben says"


def test_sessions_list_newest_first(store):
    store.append_exchange(ASHA, SESSION_A, "older", "x")
    time.sleep(0.02)  # MongoDB stores times to the millisecond
    store.append_exchange(ASHA, SESSION_B, "newer", "x")
    assert [s["title"] for s in store.list_sessions("1")] == ["newer", "older"]


def test_session_id_validation():
    assert valid_session_id("1f0e6c2a-6b1a-4a0e-9a53-2f3c3b1d9a10")
    assert not valid_session_id("short")
    assert not valid_session_id("has spaces in it!")
    assert not valid_session_id("../../etc/passwd")
    assert not valid_session_id("")
