"""RAG pipeline on ChromaDB.

Two sources go into one collection:
  * PDFs from PDF_DIR, tagged scope=shared (company documents anyone may read).
  * Database rows, tagged scope=private with the owner's id. Rows from tables
    listed in SHARED_TABLES are tagged scope=shared.

Isolation is enforced here at query time: every search carries a metadata
filter, so a user's private rows can never be returned for someone else, no
matter what the model asks for.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import chromadb
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import Settings
from .db import Database, Record
from .models import build_embeddings

log = logging.getLogger("faye.rag")

SCOPE_SHARED = "shared"
SCOPE_PRIVATE = "private"
SOURCE_PDF = "pdf"
SOURCE_DATABASE = "database"
DELETE_BATCH_SIZE = 500


@dataclass
class Hit:
    text: str
    source_type: str
    source: str
    page: int | None
    distance: float

    @property
    def label(self) -> str:
        if self.source_type == SOURCE_PDF:
            return f"document {self.source}" + (f", page {self.page}" if self.page else "")
        return f"your record in {self.source}"


def _batches(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class KnowledgeStore:
    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
        client: Any | None = None,
    ):
        self.settings = settings
        self.embeddings = embeddings or build_embeddings(settings)
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = client or chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            settings.chroma_collection, metadata={"hnsw:space": "cosine"}
        )

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def scope_filter(user_id: str) -> dict[str, Any]:
        """Shared material, or private material owned by this exact user."""
        return {
            "$or": [
                {"scope": SCOPE_SHARED},
                {"$and": [{"scope": SCOPE_PRIVATE}, {"owner_id": str(user_id)}]},
            ]
        }

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        name = self.settings.chroma_collection
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def _upsert(self, entries: dict[str, tuple[str, dict[str, Any]]]) -> None:
        ids = list(entries)
        for batch in _batches(ids, self.settings.embed_batch_size):
            documents = [entries[i][0] for i in batch]
            self.collection.upsert(
                ids=batch,
                documents=documents,
                metadatas=[entries[i][1] for i in batch],
                embeddings=self.embeddings.embed_documents(documents),
            )

    def _remove_stale(self, source_type: str, keep_ids: set[str]) -> int:
        existing = self.collection.get(where={"source_type": source_type}, include=[])["ids"]
        stale = [i for i in existing if i not in keep_ids]
        for batch in _batches(stale, DELETE_BATCH_SIZE):
            self.collection.delete(ids=batch)
        return len(stale)

    # -------------------------------------------------------------------- PDFs
    def ingest_pdfs(self, progress: Callable[[str], None] = log.info) -> dict[str, int]:
        pdf_dir = self.settings.pdf_dir
        pdf_dir.mkdir(parents=True, exist_ok=True)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size, chunk_overlap=self.settings.chunk_overlap
        )

        entries: dict[str, tuple[str, dict[str, Any]]] = {}
        files = sorted(pdf_dir.rglob("*.pdf"))
        for path in files:
            relative = path.relative_to(pdf_dir).as_posix()
            try:
                reader = PdfReader(str(path))
                if reader.is_encrypted:
                    progress(f"Skipped {relative}: the PDF is password protected")
                    continue
                pages = [(n, page.extract_text() or "") for n, page in enumerate(reader.pages, 1)]
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest
                progress(f"Skipped {relative}: could not read it ({exc})")
                continue

            added = 0
            for page_number, page_text in pages:
                for index, chunk in enumerate(splitter.split_text(page_text)):
                    digest = hashlib.sha1(f"{relative}|{page_number}|{index}|{chunk}".encode()).hexdigest()
                    entries[f"pdf|{digest}"] = (
                        chunk,
                        {
                            "source_type": SOURCE_PDF,
                            "source": relative,
                            "page": page_number,
                            "scope": SCOPE_SHARED,
                            "owner_id": "",
                        },
                    )
                    added += 1
            if added == 0:
                progress(f"{relative}: no text found (scanned PDF? it needs OCR first)")
            else:
                progress(f"{relative}: {added} chunks")

        self._upsert(entries)
        removed = self._remove_stale(SOURCE_PDF, set(entries))
        return {"files": len(files), "chunks": len(entries), "removed": removed}

    # ---------------------------------------------------------------- database
    def _row_text(self, record: Record) -> str:
        limit = self.settings.rag_max_field_chars
        parts = []
        for column, value in record.values.items():
            if value is None or str(value).strip() == "":
                continue
            parts.append(f"{column}: {str(value)[:limit]}")
        return f"{record.table} record. " + "; ".join(parts)

    def ingest_database(self, db: Database, progress: Callable[[str], None] = log.info) -> dict[str, int]:
        entries: dict[str, tuple[str, dict[str, Any]]] = {}
        for scope in db.tables.values():
            count = 0
            for record in db.iter_records(scope, self.settings.rag_max_rows_per_table):
                text = self._row_text(record)
                entries[f"db|{record.table}|{record.row_id}"] = (
                    text,
                    {
                        "source_type": SOURCE_DATABASE,
                        "source": record.table,
                        "scope": SCOPE_SHARED if scope.shared else SCOPE_PRIVATE,
                        "owner_id": record.owner_id,
                    },
                )
                count += 1
            progress(f"{scope.name}: {count} rows")
            if count >= self.settings.rag_max_rows_per_table:
                progress(f"{scope.name}: stopped at RAG_MAX_ROWS_PER_TABLE, later rows are not indexed")

        self._upsert(entries)
        removed = self._remove_stale(SOURCE_DATABASE, set(entries))
        return {"tables": len(db.tables), "rows": len(entries), "removed": removed}

    # ------------------------------------------------------------------ search
    def search(self, query: str, user_id: str, k: int | None = None) -> list[Hit]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[self.embeddings.embed_query(query)],
            n_results=k or self.settings.rag_top_k,
            where=self.scope_filter(user_id),
            include=["documents", "metadatas", "distances"],
        )
        cutoff = self.settings.rag_max_distance
        hits = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            if cutoff and distance > cutoff:
                continue
            hits.append(
                Hit(
                    text=text,
                    source_type=meta.get("source_type", ""),
                    source=meta.get("source", ""),
                    page=meta.get("page"),
                    distance=distance,
                )
            )
        return hits
