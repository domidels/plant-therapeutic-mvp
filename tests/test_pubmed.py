"""PubMed E-utilities client: query building, XML parsing and retry policy."""
import httpx
import pytest
import respx

from app.services import pubmed
from app.services.pubmed import BASE, _get_with_retry, build_query, efetch


class TestBuildQuery:
    def test_single_condition(self):
        q = build_query("migraine", "2020", "2024")
        assert '"migraine"[Title] OR "migraine"[MeSH Major Topic:noexp]' in q
        assert q.endswith('("2020"[PDAT] : "2024"[PDAT])')

    def test_synonyms_are_or_ed(self):
        q = build_query("urticaria OR hives", "2000", "2001")
        assert '"urticaria"[Title]' in q and '"hives"[Title]' in q

    def test_requires_plant_and_study_design_filters(self):
        q = build_query("asthma", "2000", "2001")
        assert "(herb OR herbal OR plant" in q
        assert "(randomized OR randomised OR trial" in q


@respx.mock
async def test_efetch_parses_articles(fixture_bytes):
    respx.post(f"{BASE}/efetch.fcgi").respond(200, content=fixture_bytes("efetch_sample.xml"))
    async with httpx.AsyncClient() as client:
        arts = await efetch(client, ["111", "222", "333"])

    assert [a["pmid"] for a in arts] == ["111", "222", "333"]
    first = arts[0]
    assert first["title"] == "Peppermint oil for irritable bowel syndrome: a meta-analysis"  # inline markup kept as text
    assert first["abstract"] == "Background text. Results text."
    assert first["journal"] == "Phytomedicine"
    assert first["year"] == "2021"
    assert "Meta-Analysis" in first["pubtype"]


@respx.mock
async def test_efetch_year_fallbacks(fixture_bytes):
    respx.post(f"{BASE}/efetch.fcgi").respond(200, content=fixture_bytes("efetch_sample.xml"))
    async with httpx.AsyncClient() as client:
        arts = await efetch(client, ["222", "333"])
    years = {a["pmid"]: a["year"] for a in arts}
    assert years["222"] == "2019"  # from MedlineDate "2019 Nov-Dec"
    assert years["333"] == "2017"  # from PubMedPubDate history


async def test_efetch_with_no_ids_makes_no_request():
    async with httpx.AsyncClient() as client:
        assert await efetch(client, []) == []


@respx.mock
async def test_retry_on_transient_errors(no_sleep):
    route = respx.get("https://ncbi.test/x").mock(
        side_effect=[httpx.Response(503), httpx.ConnectError("boom"), httpx.Response(200, json={"ok": 1})]
    )
    async with httpx.AsyncClient() as client:
        r = await _get_with_retry(client, "https://ncbi.test/x", params={}, headers={})
    assert r.json() == {"ok": 1}
    assert route.call_count == 3


@respx.mock
async def test_retry_budget_exhausted_raises(no_sleep):
    respx.get("https://ncbi.test/x").mock(side_effect=httpx.ConnectError("down"))
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ConnectError):
            await _get_with_retry(client, "https://ncbi.test/x", params={}, headers={}, max_tries=2)


def test_common_params_identify_the_tool(monkeypatch):
    monkeypatch.setattr(pubmed, "API_KEY", "k")
    params = pubmed._common_params()
    assert params == {"tool": "plant-med-tests", "email": "tests@example.com", "api_key": "k"}
