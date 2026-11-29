"""
app/services/turso_db.py
------------------------
Turso (LibSQL) database client and helpers.

Schema overview
~~~~~~~~~~~~~~~
- ``pub_resume``             : LLM-generated article summaries (cache).
- ``condition``              : Search counter per corrected condition name.
- ``condition_misspellings`` : Cache mapping raw user input -> corrected condition.
- ``condition_synonyms``     : Cache mapping corrected condition -> PubMed search synonyms.
- ``usage_daily``            : Per-identity daily quota counters.
                               ``user_id`` is either a hashed client IP or the
                               reserved key ``_global`` for the service-wide ceiling.
"""
from __future__ import annotations
import datetime
import json
import os
from typing import Optional, Sequence, Any
from libsql_client import create_client
from app.core.config import settings

TURSO_DATABASE_URL = getattr(settings, "TURSO_DATABASE_URL", None) or os.getenv("TURSO_DATABASE_URL", None)
TURSO_AUTH_TOKEN = getattr(settings, "TURSO_AUTH_TOKEN", None) or os.getenv("TURSO_AUTH_TOKEN", None)


def _check_cfg():
    """Raise RuntimeError if required Turso credentials are missing."""
    if not TURSO_DATABASE_URL:
        raise RuntimeError("TURSO_DATABASE_URL missing")
    if not TURSO_AUTH_TOKEN:
        raise RuntimeError("TURSO_AUTH_TOKEN missing")


# ---------------------------------------------------------------------
# Generic helpers (reusable across the app)
# ---------------------------------------------------------------------
async def db_execute(sql: str, params: Sequence[Any] = ()) -> None:
    """Execute a statement (INSERT/UPDATE/DDL)."""
    _check_cfg()
    async with create_client(TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN) as db:
        await db.execute(sql, tuple(params))


async def db_fetchone(sql: str, params: Sequence[Any] = ()) -> Optional[tuple]:
    """Execute a SELECT and return first row, or None."""
    _check_cfg()
    async with create_client(TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN) as db:
        rs = await db.execute(sql, tuple(params))
        rows = rs.rows or []
        return rows[0] if rows else None


# ---------------------------------------------------------------------
# Schema init (safe to call multiple times)
# ---------------------------------------------------------------------
async def init_db() -> None:
    """
    Create all required tables and indexes if they do not already exist.

    Safe to call multiple times (idempotent ``CREATE … IF NOT EXISTS``).
    Tables created: ``pub_resume``, ``condition``, ``condition_misspellings``,
    ``condition_synonyms``,
    ``usage_daily``.
    """
    # --- pub_resume (cache summaries) ---
    await db_execute(
        """
        CREATE TABLE IF NOT EXISTS pub_resume (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pub_id TEXT NOT NULL,
            resume TEXT,
            insertion_date TEXT DEFAULT CURRENT_TIMESTAMP,
            searched INTEGER DEFAULT 0,
            verdict INTEGER DEFAULT NULL
        );
        """
    )

    await db_execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS pub_id_uq_idx
        ON pub_resume(pub_id);
        """
    )

    # Add verdict column to existing databases (ignored if already present)
    try:
        await db_execute("ALTER TABLE pub_resume ADD COLUMN verdict INTEGER DEFAULT NULL;")
    except Exception:
        pass

    # --- condition (search counter per corrected condition) ---
    await db_execute(
        """
        CREATE TABLE IF NOT EXISTS condition (
          condition TEXT PRIMARY KEY,
          searched INTEGER NOT NULL DEFAULT 0,
          inserted_date TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );
        """
    )

    # --- condition_misspellings (cache misspelling -> corrected) ---
    await db_execute(
        """
        CREATE TABLE IF NOT EXISTS condition_misspellings (
          misspelling TEXT PRIMARY KEY,
          condition TEXT NOT NULL,
          misspelled_searched INTEGER NOT NULL DEFAULT 0,
          inserted_date TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );
        """
    )

    await db_execute(
        """
        CREATE INDEX IF NOT EXISTS idx_condition_misspellings_condition
          ON condition_misspellings(condition);
        """
    )

    # --- condition_synonyms (corrected condition -> search synonyms, JSON list) ---
    await db_execute(
        """
        CREATE TABLE IF NOT EXISTS condition_synonyms (
          condition TEXT PRIMARY KEY,
          synonyms TEXT NOT NULL,          -- JSON array of lowercase terms
          source TEXT NOT NULL,            -- 'mesh' or 'llm'
          inserted_date TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );
        """
    )

    # --- usage_daily ---
    await db_execute("""
        CREATE TABLE IF NOT EXISTS usage_daily (
            user_id TEXT NOT NULL,
            day TEXT NOT NULL, -- 'YYYY-MM-DD' UTC
            hf_tokens INTEGER NOT NULL DEFAULT 0,
            turso_ops INTEGER NOT NULL DEFAULT 0,
            explore_calls INTEGER NOT NULL DEFAULT 0,
            invalid_queries INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day)
        );
    """)
    # Add column to existing databases (ignored if already present)
    try:
        await db_execute("ALTER TABLE usage_daily ADD COLUMN invalid_queries INTEGER NOT NULL DEFAULT 0;")
    except Exception:
        pass
    await db_execute("""CREATE INDEX IF NOT EXISTS idx_usage_daily_user ON usage_daily(user_id);""")

    # --- user_sessions (one row per hashed IP) ---
    await db_execute("""
        CREATE TABLE IF NOT EXISTS user_sessions (
            user_id     TEXT PRIMARY KEY,
            first_seen  TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            last_seen   TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            visit_count INTEGER NOT NULL DEFAULT 1
        );
    """)

    # --- user_searches (one row per condition query) ---
    await db_execute("""
        CREATE TABLE IF NOT EXISTS user_searches (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     TEXT NOT NULL,
            condition   TEXT NOT NULL,
            searched_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        );
    """)
    await db_execute("""CREATE INDEX IF NOT EXISTS idx_user_searches_user ON user_searches(user_id);""")

    # --- plant_condition_verdict (persisted per-plant relevance for a condition) ---
    # Lets us remember, across searches, that a given plant showed no meaningful or
    # a negative effect on a given condition — so it can be dropped from future
    # results for that same condition instead of being re-surfaced every time.
    await db_execute("""
        CREATE TABLE IF NOT EXISTS plant_condition_verdict (
            condition  TEXT NOT NULL,
            plant      TEXT NOT NULL,
            verdict    INTEGER NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            PRIMARY KEY (condition, plant)
        );
    """)

    # --- plant_article_verdict (one LLM verdict per article, plant and condition) ---
    # plant_condition_verdict is derived from these rows (see aggregate_plant_verdict)
    # so a single article no longer overwrites what earlier articles showed.
    await db_execute("""
        CREATE TABLE IF NOT EXISTS plant_article_verdict (
            condition  TEXT NOT NULL,
            plant      TEXT NOT NULL,
            pmid       TEXT NOT NULL,   -- 'legacy' for verdicts migrated without an article
            verdict    INTEGER NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            PRIMARY KEY (condition, plant, pmid)
        );
    """)


# ---------------------------------------------------------------------
# pub_resume functions
# ---------------------------------------------------------------------
async def get_resume_by_pub_id(pub_id: str) -> Optional[tuple]:
    """
    Return ``(resume_text, verdict)`` for a cached article, or ``None`` if not cached.

    ``verdict`` is ``1`` (negative), ``0`` (positive/neutral), or ``None`` (unknown).
    """
    row = await db_fetchone(
        "SELECT resume, verdict FROM pub_resume WHERE pub_id = ? LIMIT 1;",
        (pub_id,),
    )
    return (row[0], row[1]) if row else None


async def increment_searched(pub_id: str) -> None:
    """Increment the ``searched`` hit counter for a cached article summary."""
    await db_execute(
        "UPDATE pub_resume SET searched = COALESCE(searched, 0) + 1 WHERE pub_id = ?;",
        (pub_id,),
    )


async def get_condition_synonyms(condition: str) -> Optional[list[str]]:
    """Return the cached search synonyms for ``condition``, or None on cache miss."""
    row = await db_fetchone(
        "SELECT synonyms FROM condition_synonyms WHERE condition = ?;", (condition,)
    )
    if not row:
        return None
    try:
        value = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    return [str(s) for s in value] if isinstance(value, list) else None


async def upsert_condition_synonyms(condition: str, synonyms: list[str], source: str) -> None:
    """Cache the search synonyms resolved for ``condition`` (``source``: 'mesh' or 'llm')."""
    await db_execute(
        """
        INSERT INTO condition_synonyms(condition, synonyms, source)
        VALUES (?, ?, ?)
        ON CONFLICT(condition) DO UPDATE
        SET synonyms = excluded.synonyms, source = excluded.source,
            inserted_date = CURRENT_TIMESTAMP;
        """,
        (condition, json.dumps(synonyms), source),
    )


async def get_negative_pub_ids(pub_ids: list[str]) -> set[str]:
    """Return the subset of ``pub_ids`` that have ``verdict = 1`` in ``pub_resume``."""
    if not pub_ids:
        return set()
    placeholders = ",".join("?" * len(pub_ids))
    _check_cfg()
    async with create_client(TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN) as db:
        rs = await db.execute(
            f"SELECT pub_id FROM pub_resume WHERE verdict = 1 AND pub_id IN ({placeholders});",
            tuple(pub_ids),
        )
        return {row[0] for row in (rs.rows or [])}


async def get_plant_verdicts_for_condition(condition: str) -> dict[str, int]:
    """Return ``{plant_name: verdict}`` for every plant previously verified against
    ``condition``, where ``verdict`` is ``0`` (positive), ``1`` (negative/adverse) or
    ``2`` (no meaningful effect shown).

    Used to flag those plants — in red, with a "Negative"/"Not proven" tag — the
    next time they surface in a search for the same condition.
    """
    condition_key = (condition or "").strip().lower()
    if not condition_key:
        return {}
    _check_cfg()
    async with create_client(TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN) as db:
        rs = await db.execute(
            "SELECT plant, verdict FROM plant_condition_verdict WHERE condition = ?;",
            (condition_key,),
        )
        return {row[0]: row[1] for row in (rs.rows or [])}


async def get_article_verdicts_for_condition(condition: str, pmids: list[str]) -> dict[str, dict[str, int]]:
    """Return ``{pmid: {plant_name: verdict}}``: each article's own verdict per plant on
    ``condition`` (codes as in ``plant_article_verdict``), for the given ``pmids``.

    Lets the UI tint every article with its own result, while the card keeps the
    aggregate from ``plant_condition_verdict``.
    """
    condition_key = (condition or "").strip().lower()
    pmid_keys = sorted({(p or "").strip() for p in pmids if (p or "").strip()})
    if not condition_key or not pmid_keys:
        return {}
    placeholders = ",".join("?" for _ in pmid_keys)
    _check_cfg()
    async with create_client(TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN) as db:
        rs = await db.execute(
            f"SELECT pmid, plant, verdict FROM plant_article_verdict "
            f"WHERE condition = ? AND pmid IN ({placeholders});",
            (condition_key, *pmid_keys),
        )
    out: dict[str, dict[str, int]] = {}
    for pmid, plant, verdict in rs.rows or []:
        out.setdefault(pmid, {})[plant] = verdict
    return out


async def upsert_plant_verdict(condition: str, plant: str, verdict: int) -> None:
    """Persist the aggregated verdict of ``plant`` on ``condition``: positive (0),
    negative/adverse (1), no meaningful effect (2) or irrelevant (3).

    Called by ``upsert_plant_article_verdict`` with the aggregate of all the plant's
    article verdicts — not meant to be called with a single article's verdict.
    """
    condition_key = (condition or "").strip().lower()
    plant_key = (plant or "").strip().lower()
    if not condition_key or not plant_key:
        return
    await db_execute(
        """
        INSERT INTO plant_condition_verdict (condition, plant, verdict, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(condition, plant) DO UPDATE SET
            verdict = excluded.verdict,
            updated_at = CURRENT_TIMESTAMP;
        """,
        (condition_key, plant_key, verdict),
    )


# Verdict codes shared by plant_article_verdict and plant_condition_verdict.
VERDICT_POSITIVE, VERDICT_NEGATIVE, VERDICT_NONE, VERDICT_IRRELEVANT = 0, 1, 2, 3


def aggregate_plant_verdict(article_verdicts: list[int]) -> Optional[int]:
    """Combine a plant's per-article verdicts for one condition into one verdict.

    - NEGATIVE if any article shows an adverse effect (safety first);
    - else POSITIVE if any article shows a positive effect;
    - else NONE if any article shows no meaningful effect;
    - else IRRELEVANT — only when *every* article misdetected the plant's name.
    """
    for code in (VERDICT_NEGATIVE, VERDICT_POSITIVE, VERDICT_NONE, VERDICT_IRRELEVANT):
        if code in article_verdicts:
            return code
    return None


async def upsert_plant_article_verdict(condition: str, plant: str, pmid: str, verdict: int) -> None:
    """Persist one article's verdict for ``plant`` on ``condition`` and refresh the
    plant's aggregated verdict in ``plant_condition_verdict``."""
    condition_key = (condition or "").strip().lower()
    plant_key = (plant or "").strip().lower()
    pmid_key = (pmid or "").strip()
    if not condition_key or not plant_key or not pmid_key:
        return
    _check_cfg()
    async with create_client(TURSO_DATABASE_URL, auth_token=TURSO_AUTH_TOKEN) as db:
        await db.execute(
            """
            INSERT INTO plant_article_verdict (condition, plant, pmid, verdict, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(condition, plant, pmid) DO UPDATE SET
                verdict = excluded.verdict,
                updated_at = CURRENT_TIMESTAMP;
            """,
            (condition_key, plant_key, pmid_key, verdict),
        )
        rs = await db.execute(
            "SELECT verdict FROM plant_article_verdict WHERE condition = ? AND plant = ?;",
            (condition_key, plant_key),
        )
    aggregated = aggregate_plant_verdict([row[0] for row in (rs.rows or [])])
    if aggregated is not None:
        await upsert_plant_verdict(condition_key, plant_key, aggregated)


async def insert_resume(pub_id: str, resume: str, verdict: Optional[int] = None) -> None:
    """Insert a new LLM-generated summary into the cache (``searched`` initialised to 1).

    ``verdict``: ``1`` = negative context, ``0`` = positive/neutral, ``None`` = unknown.
    """
    await db_execute(
        """
        INSERT INTO pub_resume (pub_id, resume, searched, verdict)
        VALUES (?, ?, 1, ?);
        """,
        (pub_id, resume, verdict),
    )




# ---------------------------
# Session tracking
# ---------------------------
async def upsert_user_session(user_id: str) -> None:
    """
    Record a visit for ``user_id`` (hashed IP).

    Creates a row on first visit; on subsequent visits increments
    ``visit_count`` and updates ``last_seen``.
    """
    await db_execute(
        """
        INSERT INTO user_sessions(user_id, first_seen, last_seen, visit_count)
        VALUES(?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, 1)
        ON CONFLICT(user_id) DO UPDATE SET
            last_seen   = CURRENT_TIMESTAMP,
            visit_count = visit_count + 1;
        """,
        (user_id,),
    )


async def insert_user_search(user_id: str, condition: str) -> None:
    """Record a condition search for ``user_id``."""
    await db_execute(
        "INSERT INTO user_searches(user_id, condition) VALUES(?, ?);",
        (user_id, condition),
    )


def _utc_day_str() -> str:
    """Return today's date in ``YYYY-MM-DD`` UTC format for quota bucketing."""
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")


# ---------------------------
# Usage / quota helpers
# ---------------------------
async def usage_get(user_id: str) -> tuple[int, int, int]:
    """
    Return today's quota counters for ``user_id`` as ``(hf_tokens, turso_ops, explore_calls)``.

    Creates a zeroed row for today if none exists yet.
    ``user_id`` is either a hashed client IP or ``_global`` for the service-wide counter.
    """
    day = _utc_day_str()
    row = await db_fetchone(
        "SELECT hf_tokens, turso_ops, explore_calls FROM usage_daily WHERE user_id=? AND day=? LIMIT 1;",
        (user_id, day),
    )
    if not row:
        await db_execute(
            "INSERT INTO usage_daily(user_id, day, hf_tokens, turso_ops, explore_calls, invalid_queries) VALUES(?, ?, 0, 0, 0, 0);",
            (user_id, day),
        )
        return (0, 0, 0)
    return (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0))


async def increment_invalid_query(user_id: str) -> int:
    """
    Increment the invalid-query counter for ``user_id`` today and return the new total.

    Used to detect and block IPs that repeatedly submit non-medical inputs.
    """
    day = _utc_day_str()
    await db_execute(
        """
        INSERT INTO usage_daily(user_id, day, hf_tokens, turso_ops, explore_calls, invalid_queries)
        VALUES(?, ?, 0, 0, 0, 1)
        ON CONFLICT(user_id, day) DO UPDATE SET
            invalid_queries = invalid_queries + 1;
        """,
        (user_id, day),
    )
    row = await db_fetchone(
        "SELECT invalid_queries FROM usage_daily WHERE user_id=? AND day=? LIMIT 1;",
        (user_id, day),
    )
    return int(row[0] or 0) if row else 1


async def usage_add(user_id: str, add_hf_tokens: int = 0, add_turso_ops: int = 0, add_explore: int = 0) -> None:
    """Atomically increment today's quota counters for ``user_id`` using an UPSERT."""
    day = _utc_day_str()
    await db_execute(
        """
        INSERT INTO usage_daily(user_id, day, hf_tokens, turso_ops, explore_calls)
        VALUES(?, ?, ?, ?, ?)
        ON CONFLICT(user_id, day) DO UPDATE SET
          hf_tokens = hf_tokens + excluded.hf_tokens,
          turso_ops = turso_ops + excluded.turso_ops,
          explore_calls = explore_calls + excluded.explore_calls;
        """,
        (user_id, day, add_hf_tokens, add_turso_ops, add_explore),
    )