import pytest

from faye.db import Database, QueryError, UserIdentity

ASHA = UserIdentity("1", "Asha Rao")
BEN = UserIdentity("2", "Ben Cole")


@pytest.fixture
def db(make_settings, engine):
    return Database(make_settings(), engine=engine)


def test_only_owned_or_shared_tables_are_exposed(db):
    assert set(db.tables) == {"user_management", "transactions", "complaints", "fee_schedule"}
    assert "audit_log" not in db.tables


def test_sensitive_columns_are_hidden_but_ordinary_ones_stay(db):
    visible = set(db.tables["user_management"].visible)
    assert "password_hash" not in visible
    assert "pin" not in visible
    assert "shipping_address" in visible  # "pin" must not match inside "shipping"
    assert "HASH-ASHA" not in db.schema_summary()


def test_each_user_sees_only_their_own_rows(db):
    asha = db.query_records(ASHA, "transactions")
    ben = db.query_records(BEN, "transactions")
    assert {r["txn_id"] for r in asha["rows"]} == {10, 11, 12}
    assert {r["txn_id"] for r in ben["rows"]} == {20, 21}


def test_user_table_returns_only_own_profile(db):
    rows = db.query_records(ASHA, "user_management")["rows"]
    assert len(rows) == 1 and rows[0]["first_name"] == "Asha"
    assert "password_hash" not in rows[0]


def test_filtering_for_someone_elses_id_returns_nothing(db):
    result = db.query_records(
        ASHA, "transactions", filters=[{"column": "user_id", "op": "eq", "value": 2}]
    )
    assert result["rows"] == []


def test_filter_by_other_name_returns_nothing(db):
    result = db.query_records(
        ASHA, "user_management", filters=[{"column": "first_name", "op": "eq", "value": "Ben"}]
    )
    assert result["rows"] == []


def test_aggregates_are_scoped_to_the_user(db):
    total = db.query_records(ASHA, "transactions", aggregate="sum", aggregate_column="amount")
    assert float(total["value"]) == pytest.approx(270.49)
    assert db.query_records(BEN, "transactions", aggregate="count")["value"] == 2


def test_hidden_or_unknown_columns_and_tables_are_rejected(db):
    with pytest.raises(QueryError):
        db.query_records(ASHA, "user_management", columns=["password_hash"])
    with pytest.raises(QueryError):
        db.query_records(ASHA, "user_management", filters=[{"column": "pin", "value": "1111"}])
    with pytest.raises(QueryError):
        db.query_records(ASHA, "audit_log")


def test_sql_injection_text_is_just_a_value(db):
    result = db.query_records(
        ASHA, "transactions", filters=[{"column": "note", "op": "eq", "value": "x' OR '1'='1"}]
    )
    assert result["rows"] == []
    with pytest.raises(QueryError):
        db.query_records(ASHA, "transactions", filters=[{"column": "txn_id", "value": "1 OR 1=1"}])


def test_contains_treats_wildcards_literally(db):
    result = db.query_records(ASHA, "transactions", filters=[{"column": "note", "op": "contains", "value": "%"}])
    assert result["rows"] == []


def test_row_limit_is_capped_by_settings(make_settings, engine):
    db = Database(make_settings(MAX_ROWS="2"), engine=engine)
    result = db.query_records(ASHA, "transactions", limit=100)
    assert result["row_count"] == 2 and result["more_rows_exist"] is True


def test_shared_tables_are_readable_by_everyone(db):
    assert db.query_records(ASHA, "fee_schedule")["rows"] == db.query_records(BEN, "fee_schedule")["rows"]


def test_ordering(db):
    rows = db.query_records(ASHA, "transactions", order_by="amount", descending=True)["rows"]
    assert [r["txn_id"] for r in rows] == [10, 12, 11]


def test_login_by_id_and_canonical_name(db):
    user = db.authenticate("1")
    assert user == ASHA
    assert db.authenticate("999") is None
    assert db.authenticate("not-a-number") is None


def test_login_needs_the_verification_value_when_configured(make_settings, engine):
    db = Database(make_settings(AUTH_VERIFY_COLUMN="email"), engine=engine)
    assert db.authenticate("1") is None
    assert db.authenticate("1", "wrong@example.com") is None
    assert db.authenticate("1", "ASHA@example.com") == ASHA
    assert db.authenticate("2", "asha@example.com") is None


def test_owner_column_map_overrides_default(make_settings, engine):
    from sqlalchemy import text

    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder INTEGER, balance NUMERIC)"))
        conn.execute(text("INSERT INTO wallets VALUES (1, 1, 40), (2, 2, 900)"))
    db = Database(make_settings(OWNER_COLUMN_MAP='{"wallets": "holder"}'), engine=engine)
    rows = db.query_records(ASHA, "wallets")["rows"]
    assert [r["wallet_id"] for r in rows] == [1]


def test_bad_config_fails_loudly(make_settings, engine):
    with pytest.raises(RuntimeError):
        Database(make_settings(OWNER_COLUMN_MAP='{"transactions": "no_such_column"}'), engine=engine)
    with pytest.raises(RuntimeError):
        Database(make_settings(AUTH_VERIFY_COLUMN="no_such_column"), engine=engine)
    with pytest.raises(RuntimeError):
        Database(make_settings(USER_NAME_COLUMNS="nope"), engine=engine)
