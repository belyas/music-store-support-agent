import sqlite3

import psycopg

from music_support.config import get_settings
from music_support.db.seed import SQLITE_PATH, pg_type, snake
from tests.conftest import needs_postgres


def test_snake_case_names():
    assert snake("InvoiceLine") == "invoice_line"
    assert snake("BillingPostalCode") == "billing_postal_code"
    assert snake("MediaTypeId") == "media_type_id"


def test_type_mapping():
    assert pg_type("NVARCHAR(40)") == "varchar(40)"
    assert pg_type("NUMERIC(10,2)") == "numeric(10,2)"
    assert pg_type("DATETIME") == "timestamp"


@needs_postgres
def test_seeded_data_matches_sqlite_source():
    src = sqlite3.connect(SQLITE_PATH)
    with psycopg.connect(get_settings().database_url) as conn:
        for table in ("Customer", "Invoice", "InvoiceLine", "Track"):
            expected = src.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
            assert conn.execute(f"SELECT count(*) FROM {snake(table)}").fetchone()[0] == expected


@needs_postgres
def test_identity_sequences_continue_after_seed():
    with psycopg.connect(get_settings().database_url) as conn:
        max_id = conn.execute("SELECT max(invoice_id) FROM invoice").fetchone()[0]
        assert conn.execute("SELECT last_value FROM invoice_invoice_id_seq").fetchone()[0] == max_id
