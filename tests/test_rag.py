import pytest
from reportlab.pdfgen import canvas
from sqlalchemy import text

from conftest import ASHA_MARKER, FakeEmbeddings
from faye.db import Database
from faye.rag import KnowledgeStore


def make_pdf(path, lines):
    c = canvas.Canvas(str(path))
    y = 800
    for line in lines:
        c.drawString(72, y, line)
        y -= 20
    c.save()


@pytest.fixture
def setup(make_settings, engine, tmp_path):
    settings = make_settings()
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    make_pdf(settings.pdf_dir / "refunds.pdf", ["Refund policy.", "Refunds are processed within seven business days."])
    db = Database(settings, engine=engine)
    store = KnowledgeStore(settings, embeddings=FakeEmbeddings())
    store.ingest_pdfs(progress=lambda _: None)
    store.ingest_database(db, progress=lambda _: None)
    return settings, db, store


def test_pdf_answers_are_available_to_everyone(setup):
    _, _, store = setup
    for user in ("1", "2"):
        hits = store.search("refund policy business days", user)
        assert any(h.source_type == "pdf" and "seven business days" in h.text for h in hits)


def test_private_rows_never_cross_users(setup):
    _, _, store = setup
    asha_hits = store.search(f"{ASHA_MARKER} rent", "1", k=20)
    ben_hits = store.search(f"{ASHA_MARKER} rent", "2", k=20)
    assert any(ASHA_MARKER in h.text for h in asha_hits)
    assert not any(ASHA_MARKER in h.text for h in ben_hits)
    everything_ben_can_see = " ".join(h.text for h in store.search("record", "2", k=50))
    assert "Asha" not in everything_ben_can_see and "asha@example.com" not in everything_ben_can_see


def test_unknown_user_sees_only_shared_material(setup):
    _, _, store = setup
    hits = store.search("transactions amount status note", "999", k=50)
    assert hits and all(h.source_type == "pdf" or h.source == "fee_schedule" for h in hits)


def test_sensitive_columns_are_never_indexed(setup):
    _, _, store = setup
    stored = " ".join(store.collection.get()["documents"])
    for secret in ("HASH-ASHA", "HASH-BEN", "1111", "2222"):
        assert secret not in stored


def test_hidden_tables_are_not_indexed(setup):
    _, _, store = setup
    assert "internal event" not in " ".join(store.collection.get()["documents"])


def test_reingest_removes_deleted_rows_and_files(setup, engine):
    settings, db, store = setup
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM transactions WHERE txn_id = 10"))
    (settings.pdf_dir / "refunds.pdf").unlink()
    store.ingest_pdfs(progress=lambda _: None)
    result = store.ingest_database(db, progress=lambda _: None)
    assert result["removed"] >= 1
    stored = " ".join(store.collection.get()["documents"])
    assert ASHA_MARKER not in stored and "seven business days" not in stored


def test_reingest_is_idempotent(setup):
    settings, db, store = setup
    before = store.count()
    store.ingest_pdfs(progress=lambda _: None)
    store.ingest_database(db, progress=lambda _: None)
    assert store.count() == before


def test_distance_cutoff_drops_weak_matches(make_settings, engine):
    settings = make_settings(RAG_MAX_DISTANCE="0.05")
    store = KnowledgeStore(settings, embeddings=FakeEmbeddings())
    store.ingest_database(Database(settings, engine=engine), progress=lambda _: None)
    assert store.search("completely unrelated words zebra", "1") == []
