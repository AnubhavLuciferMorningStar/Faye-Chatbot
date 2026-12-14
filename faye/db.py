"""Relational database access with the signed-in user baked into every query.

The model never writes SQL. It asks for "table + columns + filters" and this
module builds a parameterised SELECT, always adding `owner_column = <user>`.
The user id comes from the verified login, not from the model, so a person
can only ever read their own rows.

Tables are discovered from the live schema. A table is exposed only if it has
an owner column (USER_ID_COLUMN or an OWNER_COLUMN_MAP override) or you list
it in SHARED_TABLES. Everything else is invisible to the chatbot.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterator

import sqlalchemy as sa
from sqlalchemy import event, inspect
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from .config import Settings

log = logging.getLogger("faye.db")

OPERATORS = {
    "eq": lambda col, val: col == val,
    "ne": lambda col, val: col != val,
    "gt": lambda col, val: col > val,
    "gte": lambda col, val: col >= val,
    "lt": lambda col, val: col < val,
    "lte": lambda col, val: col <= val,
    "contains": lambda col, val: col.contains(str(val), autoescape=True),
}

AGGREGATES = {
    "count": sa.func.count,
    "sum": sa.func.sum,
    "avg": sa.func.avg,
    "min": sa.func.min,
    "max": sa.func.max,
}

# Column names are split into words. Short patterns (pin, otp, hash) must match
# a whole word so "shipping" is not hidden; long patterns also match inside
# camelCase names such as "passwordHash".
_WORD_SPLIT = re.compile(r"[^a-z0-9]+")
_SHORT_PATTERN_LIMIT = 5


class QueryError(Exception):
    """A problem the model can fix by changing its request. The text is shown to it."""


@dataclass(frozen=True)
class UserIdentity:
    user_id: str
    name: str


@dataclass
class TableScope:
    name: str
    visible: dict[str, Any]  # column name -> SQLAlchemy type (sensitive columns removed)
    all_columns: dict[str, Any]  # every readable column, used only for login checks
    owner_column: str | None  # None means shared reference data
    primary_key: list[str]
    clause: sa.TableClause
    # (column here, parent table, column in parent). Rows belong to whoever owns the parent row.
    link: tuple[str, str, str] | None = None

    @property
    def shared(self) -> bool:
        return self.owner_column is None and self.link is None


@dataclass
class Record:
    table: str
    row_id: str
    owner_id: str  # empty string for shared tables
    values: dict[str, Any]


def _coerce(value: Any, sql_type: Any) -> Any:
    """Convert a model-supplied value to the column's Python type when that is
    unambiguous (numbers). Everything else is passed through as given."""
    try:
        py_type = sql_type.python_type
    except (NotImplementedError, AttributeError):
        return value
    text = str(value).strip()
    try:
        if py_type is int:
            return int(text)
        if py_type is float:
            return float(text)
        if py_type is Decimal:
            return Decimal(text)
    except (ValueError, InvalidOperation) as exc:
        raise QueryError(f"'{value}' is not a valid number for this column.") from exc
    return value


class Database:
    def __init__(self, settings: Settings, engine: Engine | None = None):
        self.settings = settings
        self.engine = engine or self._create_engine()
        self.tables: dict[str, TableScope] = {}
        self._by_lower: dict[str, TableScope] = {}
        self.user_scope: TableScope
        self.name_columns: list[str] = []
        self.unreadable_tables: list[str] = []
        self.no_owner_tables: list[str] = []
        self.hidden_by_setting: list[str] = []
        self._discover()

    # ------------------------------------------------------------------ setup
    def _create_engine(self) -> Engine:
        s = self.settings
        url = URL.create(
            "mysql+pymysql",
            username=s.db_user,
            password=s.db_password,
            host=s.db_host,
            port=s.db_port,
            database=s.db_name,
        )
        # pool_pre_ping reconnects stale connections instead of failing with
        # "server has gone away"; pool_recycle retires them before that happens.
        engine = sa.create_engine(url, pool_pre_ping=True, pool_recycle=s.db_pool_recycle)

        @event.listens_for(engine, "connect")
        def _read_only(dbapi_connection, _record):  # defence in depth on top of a read-only DB user
            try:
                cursor = dbapi_connection.cursor()
                cursor.execute("SET SESSION TRANSACTION READ ONLY")
                cursor.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not set the session read-only: %s", exc)

        return engine

    def _is_sensitive(self, column_name: str) -> bool:
        lowered = column_name.lower()
        words = set(_WORD_SPLIT.split(lowered))
        for pattern in self.settings.sensitive_column_patterns:
            if pattern in words:
                return True
            if len(pattern) >= _SHORT_PATTERN_LIMIT and pattern in lowered:
                return True
        return False

    def _discover(self) -> None:
        s = self.settings
        inspector = inspect(self.engine)
        overrides = {k.lower(): v for k, v in s.owner_column_map.items()}
        shared = {t.lower() for t in s.shared_tables}
        hidden = {t.lower() for t in s.hidden_tables}

        links = {k.lower(): v for k, v in s.owner_link_map.items()}
        pending_links: list[tuple[str, list]] = []
        unreadable = self.unreadable_tables
        no_owner = self.no_owner_tables

        for name in inspector.get_table_names():
            if name.lower() in hidden:
                self.hidden_by_setting.append(name)
                continue
            try:
                columns = inspector.get_columns(name)
            except DBAPIError:
                unreadable.append(name)
                continue

            by_lower = {c["name"].lower(): c for c in columns}
            wanted = overrides.get(name.lower(), s.user_id_column)
            owner = by_lower.get(wanted.lower())
            if name.lower() in overrides and owner is None:
                raise RuntimeError(
                    f"OWNER_COLUMN_MAP says table '{name}' is owned by column "
                    f"'{wanted}', but that column does not exist."
                )

            is_shared = name.lower() in shared
            owner_name = None if is_shared or owner is None else owner["name"]
            if owner_name is None and not is_shared:
                if name.lower() in links:
                    pending_links.append((name, columns))
                else:
                    no_owner.append(name)
                continue

            visible = {c["name"]: c["type"] for c in columns if not self._is_sensitive(c["name"])}
            all_columns = {c["name"]: c["type"] for c in columns}
            try:
                pk = inspector.get_pk_constraint(name).get("constrained_columns") or []
            except DBAPIError:
                pk = []

            clause_columns = dict(visible)
            if owner_name and owner_name not in clause_columns:
                clause_columns[owner_name] = all_columns[owner_name]
            scope = TableScope(
                name=name,
                visible=visible,
                all_columns=all_columns,
                owner_column=owner_name,
                primary_key=list(pk),
                clause=sa.table(name, *[sa.column(c, t) for c, t in clause_columns.items()]),
            )
            self.tables[name] = scope
            self._by_lower[name.lower()] = scope

        for name, columns in pending_links:
            self._add_linked_table(name, columns, links[name.lower()], inspector)

        if unreadable:
            log.info("Skipped tables without read access: %s", ", ".join(unreadable))
        if no_owner:
            log.info(
                "Hidden from the chatbot (no '%s' column and not in SHARED_TABLES): %s",
                s.user_id_column,
                ", ".join(no_owner),
            )
        if not self.tables:
            raise RuntimeError(
                "No tables are exposed. Check the DB user's SELECT grants, USER_ID_COLUMN, "
                "OWNER_COLUMN_MAP and SHARED_TABLES."
            )

        user_scope = self._by_lower.get(s.user_table.lower())
        if user_scope is None or user_scope.owner_column is None:
            raise RuntimeError(
                f"USER_TABLE '{s.user_table}' is not readable or has no '{s.user_id_column}' column."
            )
        self.user_scope = user_scope
        self.name_columns = self._resolve_name_columns(user_scope)

        if s.auth_verify_column and s.auth_verify_column.lower() not in {
            c.lower() for c in user_scope.all_columns
        }:
            raise RuntimeError(
                f"AUTH_VERIFY_COLUMN '{s.auth_verify_column}' does not exist in '{user_scope.name}'."
            )
        log.info("Exposed tables: %s", ", ".join(self.tables))

    def _add_linked_table(self, name: str, columns: list, link: tuple[str, str, str], inspector) -> None:
        """A table with no customer column of its own, owned through a parent table
        (for example a commission row belongs to the customer who owns its transaction)."""
        child_col, parent_name, parent_col = link
        parent = self._by_lower.get(parent_name.lower())
        if parent is None or parent.owner_column is None:
            raise RuntimeError(
                f"OWNER_LINK_MAP: table '{name}' links to '{parent_name}', which is not exposed "
                f"or has no customer column of its own."
            )
        by_lower = {c["name"].lower(): c for c in columns}
        own = by_lower.get(child_col.lower())
        parent_actual = next((c for c in parent.all_columns if c.lower() == parent_col.lower()), None)
        if own is None or parent_actual is None:
            raise RuntimeError(
                f"OWNER_LINK_MAP: column '{child_col}' (in '{name}') or '{parent_col}' (in '{parent_name}') does not exist."
            )
        visible = {c["name"]: c["type"] for c in columns if not self._is_sensitive(c["name"])}
        all_columns = {c["name"]: c["type"] for c in columns}
        try:
            pk = inspector.get_pk_constraint(name).get("constrained_columns") or []
        except DBAPIError:
            pk = []
        clause_columns = dict(visible)
        clause_columns.setdefault(own["name"], own["type"])
        scope = TableScope(
            name=name,
            visible=visible,
            all_columns=all_columns,
            owner_column=None,
            primary_key=list(pk),
            clause=sa.table(name, *[sa.column(c, t) for c, t in clause_columns.items()]),
            link=(own["name"], parent.name, parent_actual),
        )
        self.tables[name] = scope
        self._by_lower[name.lower()] = scope

    def _owner_condition(self, scope: TableScope, user: "UserIdentity"):
        """The condition that limits a table to the logged-in person's own rows."""
        if scope.owner_column:
            owner_type = scope.all_columns[scope.owner_column]
            return sa.column(scope.owner_column) == _coerce(user.user_id, owner_type)
        if scope.link:
            child_col, parent_name, parent_col = scope.link
            parent = self._by_lower[parent_name.lower()]
            owner_type = parent.all_columns[parent.owner_column]
            owned_keys = (
                sa.select(sa.column(parent_col))
                .select_from(parent.clause)
                .where(sa.column(parent.owner_column) == _coerce(user.user_id, owner_type))
            )
            return sa.column(child_col).in_(owned_keys)
        return None

    def _resolve_name_columns(self, scope: TableScope) -> list[str]:
        configured = self.settings.user_name_columns
        if configured:
            lookup = {c.lower(): c for c in scope.all_columns}
            missing = [c for c in configured if c.lower() not in lookup]
            if missing:
                raise RuntimeError(
                    f"USER_NAME_COLUMNS refers to unknown columns in '{scope.name}': {', '.join(missing)}"
                )
            return [lookup[c.lower()] for c in configured]
        guess = next((c for c in scope.visible if "name" in c.lower()), None)
        return [guess] if guess else []

    # --------------------------------------------------------------- identity
    def authenticate(self, user_id: str, verify_value: str | None = None) -> UserIdentity | None:
        scope = self.user_scope
        owner = scope.owner_column
        verify_col = self._match_column(scope.all_columns, self.settings.auth_verify_column)
        wanted = [owner, *self.name_columns] + ([verify_col] if verify_col else [])
        select_cols = [sa.column(c) for c in dict.fromkeys(wanted)]

        try:
            uid = _coerce(user_id, scope.all_columns[owner])
        except QueryError:
            return None

        stmt = sa.select(*select_cols).select_from(sa.table(scope.name)).where(sa.column(owner) == uid).limit(1)
        try:
            with self.engine.connect() as conn:
                row = conn.execute(stmt).mappings().first()
        except SQLAlchemyError as exc:
            log.error("Login lookup failed: %s", exc)
            return None
        if row is None:
            return None

        if verify_col:
            supplied = (verify_value or "").strip().lower().encode()
            stored = str(row[verify_col] or "").strip().lower().encode()
            if not supplied or not hmac.compare_digest(supplied, stored):
                return None

        canonical_id = str(row[owner])
        parts = [str(row[c]).strip() for c in self.name_columns if row[c]]
        return UserIdentity(user_id=canonical_id, name=" ".join(parts) or canonical_id)

    @staticmethod
    def _match_column(columns: dict[str, Any], wanted: str) -> str | None:
        if not wanted:
            return None
        return next((c for c in columns if c.lower() == wanted.lower()), None)

    # ------------------------------------------------------------ model-facing
    def schema_summary(self) -> str:
        lines = []
        for scope in self.tables.values():
            cols = ", ".join(f"{c} ({type(t).__name__})" for c, t in scope.visible.items())
            kind = "shared reference data" if scope.shared else "this user's own rows only"
            lines.append(f"- {scope.name} [{kind}]: {cols}")
        return "\n".join(lines)

    def _table(self, name: str) -> TableScope:
        scope = self._by_lower.get(str(name).strip().lower())
        if scope is None:
            raise QueryError(f"Unknown table '{name}'. Available tables: {', '.join(self.tables)}.")
        return scope

    @staticmethod
    def _column(scope: TableScope, name: str) -> str:
        found = next((c for c in scope.visible if c.lower() == str(name).strip().lower()), None)
        if found is None:
            raise QueryError(
                f"Unknown column '{name}' in table '{scope.name}'. Columns: {', '.join(scope.visible)}."
            )
        return found

    def query_records(
        self,
        user: UserIdentity,
        table: str,
        *,
        columns: list[str] | None = None,
        filters: list[dict[str, Any]] | None = None,
        order_by: str | None = None,
        descending: bool = True,
        limit: int | None = None,
        aggregate: str | None = None,
        aggregate_column: str | None = None,
    ) -> dict[str, Any]:
        scope = self._table(table)
        conditions = []
        owner_condition = self._owner_condition(scope, user)
        if owner_condition is not None:
            conditions.append(owner_condition)

        for item in filters or []:
            col_name = self._column(scope, item.get("column", ""))
            op_name = str(item.get("op") or "eq").lower()
            operator = OPERATORS.get(op_name)
            if operator is None:
                raise QueryError(f"Unknown operator '{op_name}'. Use one of: {', '.join(OPERATORS)}.")
            value = item.get("value")
            if op_name != "contains":
                value = _coerce(value, scope.visible[col_name])
            conditions.append(operator(sa.column(col_name), value))

        row_cap = max(1, min(limit or self.settings.max_rows, self.settings.max_rows))

        if aggregate:
            func = AGGREGATES.get(str(aggregate).lower())
            if func is None:
                raise QueryError(f"Unknown aggregate '{aggregate}'. Use one of: {', '.join(AGGREGATES)}.")
            if aggregate_column:
                target = sa.column(self._column(scope, aggregate_column))
            elif str(aggregate).lower() == "count":
                target = None
            else:
                raise QueryError(f"'{aggregate}' needs aggregate_column.")
            expression = func(target) if target is not None else func()
            stmt = sa.select(expression.label("value")).select_from(scope.clause).where(*conditions)
            value = self._run(stmt, first_scalar=True)
            return {"table": scope.name, "aggregate": aggregate, "column": aggregate_column, "value": value}

        wanted = [self._column(scope, c) for c in columns] if columns else list(scope.visible)
        stmt = sa.select(*[sa.column(c) for c in wanted]).select_from(scope.clause).where(*conditions)
        if order_by:
            order_col = sa.column(self._column(scope, order_by))
            stmt = stmt.order_by(order_col.desc() if descending else order_col.asc())
        stmt = stmt.limit(row_cap + 1)

        rows = self._run(stmt)
        truncated = len(rows) > row_cap
        return {
            "table": scope.name,
            "rows": [dict(r) for r in rows[:row_cap]],
            "row_count": min(len(rows), row_cap),
            "more_rows_exist": truncated,
        }

    def _run(self, stmt, first_scalar: bool = False):
        try:
            with self.engine.connect() as conn:
                result = conn.execute(stmt)
                return result.scalar() if first_scalar else result.mappings().all()
        except SQLAlchemyError as exc:
            log.error("Query failed: %s", exc)
            raise QueryError(
                "The database could not run that query. Check the column names and filter values."
            ) from exc

    # --------------------------------------------------------------- ingestion
    def iter_records(self, scope: TableScope, limit: int) -> Iterator[Record]:
        """Yield rows (visible columns only) with their owner, for the RAG index."""
        if scope.link:
            child_col, parent_name, parent_col = scope.link
            parent = self._by_lower[parent_name.lower()]
            owner_expr = parent.clause.c[parent.owner_column].label("__owner")
            source = scope.clause.join(parent.clause, scope.clause.c[child_col] == parent.clause.c[parent_col])
            stmt = sa.select(*[scope.clause.c[c] for c in scope.visible], owner_expr).select_from(source).limit(limit)
        else:
            select_cols = dict.fromkeys([*scope.visible, *([scope.owner_column] if scope.owner_column else [])])
            stmt = sa.select(*[sa.column(c) for c in select_cols]).select_from(scope.clause).limit(limit)
        pk_visible = scope.primary_key and all(c in scope.visible for c in scope.primary_key)

        with self.engine.connect() as conn:
            result = conn.execution_options(stream_results=True).execute(stmt)
            for row in result.mappings():
                data = dict(row)
                if scope.link:
                    owner_id = str(data["__owner"])
                else:
                    owner_id = str(data[scope.owner_column]) if scope.owner_column else ""
                values = {c: data[c] for c in scope.visible}
                if pk_visible:
                    row_id = "|".join(str(values[c]) for c in scope.primary_key)
                else:
                    digest_source = repr(sorted((k, str(v)) for k, v in values.items()))
                    row_id = hashlib.sha1(digest_source.encode()).hexdigest()
                yield Record(table=scope.name, row_id=row_id, owner_id=owner_id, values=values)