"""The tools the model can call, built fresh for each signed-in user.

The user is captured in a closure. It is not a tool argument, so the model has
no way to ask for somebody else's data.
"""
from __future__ import annotations

import json
import re
from typing import Any, Union

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .config import Settings
from .db import AGGREGATES, OPERATORS, Database, QueryError, UserIdentity
from .rag import KnowledgeStore

Scalar = Union[str, int, float, bool]


class Filter(BaseModel):
    column: str = Field(description="Column name from the table schema.")
    op: str = Field(default="eq", description=f"One of: {', '.join(OPERATORS)}.")
    value: Scalar = Field(description="Value to compare with.")


class QueryRecordsInput(BaseModel):
    table: str = Field(description="Table name from the schema.")
    columns: list[str] | None = Field(default=None, description="Columns to return. Omit for all columns.")
    filters: list[Filter] | None = Field(default=None, description="Conditions, combined with AND.")
    order_by: str | None = Field(default=None, description="Column to sort by.")
    descending: bool = Field(default=True, description="Sort newest or largest first.")
    limit: int | None = Field(default=None, description="Maximum rows to return.")
    aggregate: str | None = Field(
        default=None, description=f"Optional summary instead of rows. One of: {', '.join(AGGREGATES)}."
    )
    aggregate_column: str | None = Field(
        default=None, description="Column to summarise. Not needed for a plain count."
    )


class SearchInput(BaseModel):
    query: str = Field(description="What to look for, in plain words.")


class WebSearchInput(BaseModel):
    query: str = Field(description="A general question that contains no personal or account details.")


def mentions_private_term(query: str, terms: list[str]) -> bool:
    """True if the query contains one of the user's identifiers as a whole word,
    so an id such as "1" does not block unrelated numbers like "10"."""
    return any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", query, re.IGNORECASE) for t in terms if t)


def _dump(payload: Any) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False)


def build_tools(
    settings: Settings,
    db: Database,
    knowledge: KnowledgeStore,
    user: UserIdentity,
) -> list[StructuredTool]:
    def query_my_records(**kwargs: Any) -> str:
        filters = [f.model_dump() if isinstance(f, BaseModel) else f for f in kwargs.pop("filters", None) or []]
        try:
            return _dump(db.query_records(user, filters=filters, **kwargs))
        except QueryError as exc:
            return f"Error: {exc}"

    def search_documents(query: str) -> str:
        hits = knowledge.search(query, user.user_id)
        if not hits:
            return "Nothing relevant was found in the documents or in this user's records."
        return "\n\n".join(f"[{hit.label}]\n{hit.text}" for hit in hits)

    tools = [
        StructuredTool.from_function(
            func=query_my_records,
            name="query_my_records",
            description=(
                "Read the signed-in user's own records from one database table. "
                "Results are already limited to this user, so never filter by user id. "
                "Use it for exact lookups of this user's data: field values, lists of records, counts and totals."
            ),
            args_schema=QueryRecordsInput,
            metadata={"status": "Checking your records"},
        ),
        StructuredTool.from_function(
            func=search_documents,
            name="search_documents",
            description=(
                "Semantic search over company PDF documents and this user's own records. "
                "Use it for policies, procedures, FAQs and fuzzy questions where you do not know the exact table or column."
            ),
            args_schema=SearchInput,
            metadata={"status": "Searching documents"},
        ),
    ]

    if settings.web_search_available:
        from langchain_tavily import TavilySearch

        engine = TavilySearch(max_results=settings.web_search_results, topic="general")
        private_terms = [t for t in (user.user_id, user.name) if t]

        def web_search(query: str) -> str:
            if mentions_private_term(query, private_terms):
                return "Error: web search cannot include personal details. Ask it as a general question."
            result = engine.invoke({"query": query})
            items = result.get("results", []) if isinstance(result, dict) else []
            if not items:
                return "No web results found."
            return "\n\n".join(f"{i['title']} ({i['url']})\n{i['content']}" for i in items)

        tools.append(
            StructuredTool.from_function(
                func=web_search,
                name="web_search",
                description=(
                    "Search the live web for general, public information that is not in the "
                    "documents or the database. Never put personal or account details in the query."
                ),
                args_schema=WebSearchInput,
                metadata={"status": "Searching the web"},
            )
        )
    return tools
