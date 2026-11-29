"""End-to-end ``/api/recommendations``: PubMed mocked, Turso on SQLite.

Covers the pipeline PubMed articles → plant extraction → grouping → ranking →
filtering and coloring from the verdicts persisted by earlier explorations.
"""
import time

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services import turso_db as db


def art(pmid, title, year="2025", abstract="", pubtype="Randomized Controlled Trial"):
    return {"pmid": pmid, "title": title, "abstract": abstract, "journal": "J", "year": year, "pubtype": pubtype}


ARTICLES = [
    art("1", "Ginger for migraine: a meta-analysis", pubtype="Meta-Analysis"),
    art("2", "Ginger extract in migraine prophylaxis"),
    art("3", "Lavender oil inhalation for migraine"),
    art("4", "Chamomile tea in migraine"),
    art("5", "Turmeric for migraine", abstract="Hepatotoxicity was reported in two patients."),
    art("6", "Peppermint oil for migraine", year="2019"),  # outside the requested range
    art("7", "Acupuncture for migraine"),  # no plant
]


@pytest.fixture
def client(sqlite_db, monkeypatch):
    calls = []

    async def fake_search(query, from_year, to_year):
        calls.append((query, from_year, to_year))
        return ARTICLES

    monkeypatch.setattr(routes, "search_and_fetch", fake_search)
    c = TestClient(app)
    c.cookies.set(routes.HUMAN_COOKIE_NAME, routes._sign_payload(str(int(time.time()) + 60)))
    c.search_calls = calls
    return c


def get(client, **params):
    r = client.get("/api/recommendations", params={"condition": "migraine", "from_year": 2024, "to_year": 2025, **params})
    assert r.status_code == 200
    return r.json()


def by_plant(body):
    return {r["plant"]: r for r in body["results"]}


def test_groups_ranks_and_filters_years(client):
    body = get(client)
    cards = by_plant(body)

    assert set(cards) == {"ginger", "lavender", "chamomile", "turmeric"}
    assert body["results"][0]["plant"] == "ginger"  # 2 studies incl. a meta-analysis
    assert [s["pmid"] for s in cards["ginger"]["top_studies"]] == ["1", "2"]
    assert client.search_calls == [("migraine", "2024", "2025")]


def test_toxicity_keyword_turns_card_red(client):
    turmeric = by_plant(get(client))["turmeric"]
    assert turmeric["status_color"] == "red"
    assert turmeric["negative_kind"] == "negative"


async def test_persisted_verdicts_color_and_hide_cards(client):
    await db.upsert_plant_article_verdict("migraine", "ginger", "1", db.VERDICT_POSITIVE)
    await db.upsert_plant_article_verdict("migraine", "lavender", "3", db.VERDICT_NEGATIVE)
    await db.upsert_plant_article_verdict("migraine", "chamomile", "4", db.VERDICT_IRRELEVANT)

    cards = by_plant(get(client))

    assert "lavender" not in cards  # all plants negative → hidden
    assert "chamomile" not in cards  # misdetected name → dropped
    ginger = cards["ginger"]
    assert ginger["status_color"] == "green"
    assert ginger["plant_flags"] == {"ginger": "POSITIVE"}
    studies = {s["pmid"]: s["plant_verdicts"] for s in ginger["top_studies"]}
    assert studies == {"1": {"ginger": "POSITIVE"}, "2": {}}  # each article tinted with its own verdict


def test_reversed_years_are_swapped(client):
    get(client, from_year=2025, to_year=2024)
    assert client.search_calls == [("migraine", "2024", "2025")]


def test_pubmed_failure_returns_empty_results(client, monkeypatch):
    async def boom(*_a):
        raise RuntimeError("NCBI down")

    monkeypatch.setattr(routes, "search_and_fetch", boom)
    body = get(client)
    assert body["results"] == [] and body["error"] == "PubMed upstream error"


def test_each_call_is_counted_against_the_quota(client, sqlite_db):
    get(client)
    get(client)
    (turso_ops,) = sqlite_db.execute("SELECT SUM(turso_ops) FROM usage_daily").fetchone()
    assert turso_ops == 2
