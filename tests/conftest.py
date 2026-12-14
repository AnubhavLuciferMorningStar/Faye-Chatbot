import hashlib
import re
import sys
from pathlib import Path

import mongomock
import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faye.config import load_settings  # noqa: E402

ASHA_MARKER = "ASHAONLYMARKER"


class FakeEmbeddings(Embeddings):
    """Deterministic bag-of-words vectors so tests need no Ollama."""

    size = 128

    def _vec(self, value: str) -> list[float]:
        vec = [0.0] * self.size
        for word in re.findall(r"\w+", value.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, query):
        return self._vec(query)


@pytest.fixture
def make_settings(monkeypatch, tmp_path):
    def build(**overrides):
        env = {
            "LLM_PROVIDER": "bedrock",
            "LLM_MODEL": "test-model-id",
            "EMBEDDING_PROVIDER": "bedrock",
            "EMBEDDING_MODEL": "test-embed-id",
            "AWS_REGION": "us-east-1",
            "DB_HOST": "unused",
            "DB_NAME": "unused",
            "DB_USER": "unused",
            "DB_PASSWORD": "unused",
            "USER_TABLE": "user_management",
            "USER_ID_COLUMN": "user_id",
            "USER_NAME_COLUMNS": "first_name,last_name",
            "SHARED_TABLES": "fee_schedule",
            "MONGO_URI": "mongodb://unused",
            "APP_SECRET": "test-secret-value",
            "CHROMA_DIR": str(tmp_path / "chroma"),
            "PDF_DIR": str(tmp_path / "pdfs"),
            "ENABLE_WEB_SEARCH": "false",
            "MAX_ROWS": "20",
            "SUGGESTED_PROMPTS": "Show my last transaction|What is the refund policy?",
        }
        env.update(overrides)
        for key in ("AUTH_VERIFY_COLUMN", "OWNER_COLUMN_MAP", "TAVILY_API_KEY", "AWS_DEFAULT_REGION", "AWS_PROFILE", "LLM_TEMPERATURE", "OLLAMA_BASE_URL"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, str(value))
        return load_settings()

    return build


@pytest.fixture
def engine():
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    statements = [
        """CREATE TABLE user_management (
            user_id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT, email TEXT,
            shipping_address TEXT, password_hash TEXT, pin TEXT)""",
        """CREATE TABLE transactions (
            txn_id INTEGER PRIMARY KEY, user_id INTEGER, amount NUMERIC, status VARCHAR(20), note VARCHAR(100))""",
        "CREATE TABLE complaints (complaint_id INTEGER PRIMARY KEY, user_id INTEGER, subject TEXT)",
        "CREATE TABLE fee_schedule (plan TEXT, fee NUMERIC)",
        "CREATE TABLE audit_log (id INTEGER PRIMARY KEY, event TEXT)",
        "INSERT INTO user_management VALUES (1,'Asha','Rao','asha@example.com','12 Lake Road','HASH-ASHA','1111')",
        "INSERT INTO user_management VALUES (2,'Ben','Cole','ben@example.com','9 Hill Street','HASH-BEN','2222')",
        f"INSERT INTO transactions VALUES (10,1,150.50,'completed','{ASHA_MARKER} rent')",
        "INSERT INTO transactions VALUES (11,1,20,'pending','coffee')",
        "INSERT INTO transactions VALUES (12,1,99.99,'completed','books')",
        "INSERT INTO transactions VALUES (20,2,500,'completed','BENONLYMARKER laptop')",
        "INSERT INTO transactions VALUES (21,2,5,'failed','snack')",
        "INSERT INTO complaints VALUES (1,2,'Card was declined twice')",
        "INSERT INTO fee_schedule VALUES ('basic',1.5)",
        "INSERT INTO audit_log VALUES (1,'internal event')",
    ]
    with eng.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    return eng


@pytest.fixture
def mongo():
    return mongomock.MongoClient()
