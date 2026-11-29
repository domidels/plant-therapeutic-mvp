"""Turso persistence layer, run against SQLite with the production schema."""
import pytest

from app.services import turso_db as db
from app.services.turso_db import (
    VERDICT_IRRELEVANT,
    VERDICT_NEGATIVE,
    VERDICT_NONE,
    VERDICT_POSITIVE,
    aggregate_plant_verdict,
)


@pytest.mark.parametrize(
    "verdicts, expected",
    [
        ([VERDICT_POSITIVE, VERDICT_NEGATIVE, VERDICT_NONE], VERDICT_NEGATIVE),  # safety first
        ([VERDICT_NONE, VERDICT_POSITIVE, VERDICT_IRRELEVANT], VERDICT_POSITIVE),
        ([VERDICT_IRRELEVANT, VERDICT_NONE], VERDICT_NONE),
        ([VERDICT_IRRELEVANT, VERDICT_IRRELEVANT], VERDICT_IRRELEVANT),
        ([], None),
    ],
)
def test_aggregate_plant_verdict(verdicts, expected):
    assert aggregate_plant_verdict(verdicts) == expected


async def test_init_db_is_idempotent(sqlite_db):
    await db.init_db()  # second run must not fail (CREATE … IF NOT EXISTS, guarded ALTER)
    tables = {r[0] for r in sqlite_db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"pub_resume", "usage_daily", "plant_article_verdict", "plant_condition_verdict", "condition_synonyms"} <= tables


async def test_usage_counters_accumulate(sqlite_db):
    assert await db.usage_get("ip1") == (0, 0, 0)
    await db.usage_add("ip1", add_hf_tokens=100, add_turso_ops=2)
    await db.usage_add("ip1", add_hf_tokens=50, add_explore=1)
    assert await db.usage_get("ip1") == (150, 2, 1)
    assert await db.usage_get("ip2") == (0, 0, 0)  # isolated per user


async def test_invalid_query_counter(sqlite_db):
    assert await db.increment_invalid_query("ip1") == 1
    assert await db.increment_invalid_query("ip1") == 2


async def test_article_verdicts_roll_up_to_plant_verdict(sqlite_db):
    await db.upsert_plant_article_verdict("Migraine ", "Ginger", "1", VERDICT_POSITIVE)
    assert await db.get_plant_verdicts_for_condition("migraine") == {"ginger": VERDICT_POSITIVE}

    await db.upsert_plant_article_verdict("migraine", "ginger", "2", VERDICT_NEGATIVE)
    assert await db.get_plant_verdicts_for_condition("migraine") == {"ginger": VERDICT_NEGATIVE}

    # re-verifying article 2 as positive lifts the negative aggregate
    await db.upsert_plant_article_verdict("migraine", "ginger", "2", VERDICT_POSITIVE)
    assert await db.get_plant_verdicts_for_condition("migraine") == {"ginger": VERDICT_POSITIVE}

    assert await db.get_article_verdicts_for_condition("migraine", ["1", "2", "3"]) == {
        "1": {"ginger": VERDICT_POSITIVE},
        "2": {"ginger": VERDICT_POSITIVE},
    }


async def test_blank_keys_are_ignored(sqlite_db):
    await db.upsert_plant_article_verdict("", "ginger", "1", VERDICT_POSITIVE)
    assert sqlite_db.execute("SELECT COUNT(*) FROM plant_article_verdict").fetchone()[0] == 0
    assert await db.get_article_verdicts_for_condition("migraine", []) == {}


async def test_condition_synonyms_cache(sqlite_db):
    assert await db.get_condition_synonyms("eczema") is None
    await db.upsert_condition_synonyms("eczema", ["atopic dermatitis"], "mesh")
    await db.upsert_condition_synonyms("eczema", ["atopic dermatitis", "atopic eczema"], "llm")
    assert await db.get_condition_synonyms("eczema") == ["atopic dermatitis", "atopic eczema"]


async def test_resume_cache_and_negative_lookup(sqlite_db):
    await db.insert_resume("pub_1", "summary", verdict=1)
    await db.insert_resume("pub_2", "summary", verdict=0)
    assert await db.get_negative_pub_ids(["pub_1", "pub_2", "pub_3"]) == {"pub_1"}
    assert await db.get_negative_pub_ids([]) == set()


async def test_user_sessions_count_visits(sqlite_db):
    await db.upsert_user_session("ip1")
    await db.upsert_user_session("ip1")
    assert sqlite_db.execute("SELECT visit_count FROM user_sessions WHERE user_id='ip1'").fetchone()[0] == 2


def test_missing_config_raises(monkeypatch):
    monkeypatch.setattr(db, "TURSO_DATABASE_URL", None)
    with pytest.raises(RuntimeError):
        db._check_cfg()
