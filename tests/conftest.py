"""Shared test setup.

Environment variables are pinned *before* any ``app`` import: settings and
module-level constants (secrets, quotas, LLM providers) are read at import time,
and ``load_dotenv`` never overrides a variable that is already set — so a local
``.env`` with real credentials can never leak into the tests.
"""
import os

_TEST_ENV = {
    "SESSION_SECRET": "test-secret",
    "TURNSTILE_SECRET": "",
    "TURSO_DATABASE_URL": "libsql://test.invalid",
    "TURSO_AUTH_TOKEN": "test-token",
    "NCBI_TOOL": "plant-med-tests",
    "NCBI_EMAIL": "tests@example.com",
    "NCBI_API_KEY": "",
    "LLM_API_KEY": "",
    "LLM_BASE_URL": "",
    "LLM_MODEL": "",
    "LLM_FALLBACK_API_KEY": "",
    "LLM_FALLBACK_BASE_URL": "",
    "LLM_FALLBACK_MODEL": "",
    "HF_TOKEN": "",
    "RESEND_API_KEY": "",
    "ALERT_EMAIL": "",
    "DAILY_HF_TOKEN_LIMIT": "1000",
    "DAILY_TURSO_OP_LIMIT": "100",
    "DAILY_EXPLORE_LIMIT": "3",
    "DAILY_GLOBAL_HF_TOKEN_LIMIT": "5000",
    "DAILY_GLOBAL_EXPLORE_LIMIT": "10",
}
os.environ.update(_TEST_ENV)

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
SEED_CSV = Path(__file__).resolve().parent.parent / "app" / "data" / "seed_plants.csv"


@pytest.fixture
def fixture_bytes():
    def _read(name: str) -> bytes:
        return (FIXTURES / name).read_bytes()

    return _read


@pytest.fixture(scope="session")
def plant_db():
    from app.services.plants_v2 import load_plants

    return load_plants(SEED_CSV)


@pytest.fixture
def no_sleep(monkeypatch):
    """Make retry back-off and NCBI politeness delays instant."""
    import asyncio

    async def _instant(*_args, **_kwargs):
        return None

    monkeypatch.setattr(asyncio, "sleep", _instant)


class _ResultSet:
    def __init__(self, rows):
        self.rows = rows


class _SQLiteClient:
    """Minimal async stand-in for ``libsql_client`` backed by in-memory SQLite.

    libSQL is SQLite-compatible, so the app's real DDL and UPSERT statements run
    unchanged — the tests exercise the SQL itself, not a mock of it.
    """

    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self._conn.commit()

    async def execute(self, sql, params=()):
        cur = self._conn.execute(sql, tuple(params))
        return _ResultSet([tuple(r) for r in cur.fetchall()])


@pytest.fixture
async def sqlite_db(monkeypatch):
    """Point every Turso helper at a fresh in-memory SQLite database with the app schema."""
    import sqlite3

    from app.services import turso_db

    # TestClient serves the app from a worker thread: allow cross-thread use.
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    monkeypatch.setattr(turso_db, "create_client", lambda *a, **k: _SQLiteClient(conn))
    await turso_db.init_db()
    yield conn
    conn.close()
