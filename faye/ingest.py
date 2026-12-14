"""Build or refresh the ChromaDB index.

    python -m faye.ingest                 # PDFs and database
    python -m faye.ingest --source pdf    # only PDFs
    python -m faye.ingest --reset         # wipe the index first

Run it after adding PDFs or when the database has changed a lot. Exact
lookups through the SQL tool are always live, the index is for semantic search.
"""
from __future__ import annotations

import argparse
import logging

from .config import get_settings
from .db import Database
from .rag import KnowledgeStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs and database rows into ChromaDB.")
    parser.add_argument("--source", choices=["all", "pdf", "database"], default="all")
    parser.add_argument("--reset", action="store_true", help="delete the existing index first")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    store = KnowledgeStore(settings)
    if args.reset:
        store.reset()
        print("Index cleared.")

    if args.source in ("all", "pdf"):
        print(f"PDFs from {settings.pdf_dir}")
        print("PDF result:", store.ingest_pdfs(progress=print))
    if args.source in ("all", "database"):
        print("Database rows")
        print("Database result:", store.ingest_database(Database(settings), progress=print))
    print(f"Index now holds {store.count()} chunks.")


if __name__ == "__main__":
    main()
