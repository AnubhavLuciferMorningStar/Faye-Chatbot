"""Helps you link tables to customers. Prints column names, types and match counts only,
never row data.

    python -m faye.columns                  # columns of the tables Faye cannot read yet
    python -m faye.columns --match          # which columns hold customer ids
    python -m faye.columns --match --against mobile_no    # compare with another user column
"""
from __future__ import annotations

import argparse

import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError

from .config import get_settings
from .db import Database


def describe_hidden(db: Database) -> str:
    inspector = inspect(db.engine)
    owner_column = db.settings.user_id_column
    lines: list[str] = []
    for name in db.no_owner_tables:
        lines.append(f"{name}")
        for col in inspector.get_columns(name):
            lines.append(f"    {col['name']} ({type(col['type']).__name__})")
        try:
            keys = inspector.get_foreign_keys(name)
        except Exception:  # noqa: BLE001 - some databases cannot report keys
            keys = []
        for key in keys:
            lines.append(
                f"    link: {', '.join(key['constrained_columns'])} -> "
                f"{key['referred_table']}({', '.join(key['referred_columns'])})"
            )
        lines.append("")
    if not lines:
        return f"Every readable table already has a '{owner_column}' column or is listed in SHARED_TABLES."
    return "\n".join(lines).rstrip()


COMPARABLE_TYPES = ("CHAR", "VARCHAR", "INT", "BIGINT", "SMALLINT", "MEDIUMINT", "DECIMAL", "NUMERIC")


def match_report(db: Database, against: str | None = None, sample_rows: int = 20000) -> str:
    """For each hidden table, count how many sampled rows have a column value that exists in the
    user table. A column that matches most rows is very likely the customer link."""
    user = db.user_scope
    wanted = against or user.owner_column
    target = next((c for c in user.all_columns if c.lower() == wanted.lower()), None)
    if target is None:
        return f"The user table '{user.name}' has no column '{wanted}'."
    inspector = inspect(db.engine)
    lines: list[str] = [f"Comparing against {user.name}.{target}. Sample: up to {sample_rows} rows per table.\n"]
    known = sa.select(sa.column(target)).select_from(sa.table(user.name))

    for table in db.no_owner_tables:
        sample = sa.select(sa.text("*")).select_from(sa.table(table)).limit(sample_rows).subquery()
        total = db.engine.connect().execute(sa.select(sa.func.count()).select_from(sample)).scalar()
        lines.append(f"{table} ({total} rows sampled)")
        results = []
        for col in inspector.get_columns(table):
            type_name = type(col["type"]).__name__.upper()
            if type_name not in COMPARABLE_TYPES or db._is_sensitive(col["name"]):
                continue
            column = sa.column(col["name"])
            part = sa.select(column).select_from(sa.table(table)).limit(sample_rows).subquery()
            stmt = sa.select(sa.func.count()).select_from(part).where(part.c[col["name"]].in_(known))
            try:
                with db.engine.connect() as conn:
                    results.append((conn.execute(stmt).scalar() or 0, col["name"]))
            except SQLAlchemyError as exc:
                lines.append(f"    {col['name']}: could not compare ({type(exc.__cause__ or exc).__name__})")
        for count, name in sorted(results, reverse=True):
            if count:
                lines.append(f"    {name}: {count} of {total} rows match ({100 * count // max(total, 1)}%)")
        if not any(count for count, _ in results):
            lines.append("    no column matches")
        lines.append("")
    return "\n".join(lines).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Help link tables to customers.")
    parser.add_argument("--match", action="store_true", help="find columns that hold customer ids")
    parser.add_argument("--against", help="compare with this user-table column instead of the id column")
    parser.add_argument("--rows", type=int, default=20000, help="rows to sample per table")
    args = parser.parse_args()

    db = Database(get_settings())
    print(f"Exposed tables: {', '.join(db.tables)}\n")
    if not db.no_owner_tables:
        print("Every table is linked to a customer. Nothing left to match.\n")
        for name, scope in db.tables.items():
            if scope.link:
                link = f"through {scope.link[1]}.{scope.link[2]} (via {scope.link[0]})"
            else:
                link = scope.owner_column or "shared, same for everyone"
            print(f"  {name}: {link}")
    elif args.match:
        print(match_report(db, args.against, args.rows))
    else:
        print("Tables without a customer column:\n")
        print(describe_hidden(db))


if __name__ == "__main__":
    main()