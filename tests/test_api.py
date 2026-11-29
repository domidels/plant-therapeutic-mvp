"""HTTP layer: page rendering, human gate and quota enforcement."""
import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app


@pytest.fixture
def client():
    # No context manager: the startup hook (Turso schema init) is not triggered.
    return TestClient(app)


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "cf-turnstile" in r.text
    assert r.text.count("static.cloudflareinsights.com/beacon.min.js") == 1


@pytest.mark.parametrize("path", ["/api/auth/me", "/api/condition_query?condition=asthma",
                                  "/api/recommendations?condition=asthma", "/api/explore_stream?pmid=1"])
def test_api_requires_human_cookie(client, path):
    assert client.get(path).status_code == 401


def test_forged_cookie_is_rejected(client):
    client.cookies.set(routes.HUMAN_COOKIE_NAME, f"{int(time.time()) + 60}.deadbeef")
    assert client.get("/api/auth/me").status_code == 401


def test_usage_endpoint_with_valid_cookie(client, monkeypatch):
    async def fake_usage(_user_id):
        return (10, 2, 1)

    monkeypatch.setattr(routes, "usage_get", fake_usage)
    client.cookies.set(routes.HUMAN_COOKIE_NAME, routes._sign_payload(str(int(time.time()) + 60)))
    body = client.get("/api/auth/me").json()
    assert body["usage"]["hf_tokens_used"] == 10
    assert body["usage"]["explore_limit"] == routes.DAILY_EXPLORE_LIMIT


def test_verify_human_without_secret(client):
    assert client.post("/api/verify_human", json={"token": "x"}).status_code == 500


class TestQuotas:
    @pytest.fixture
    def usage(self, monkeypatch):
        state = {"used": (0, 0, 0), "added": []}

        async def fake_get(_user_id):
            return state["used"]

        async def fake_add(user_id, **kw):
            state["added"].append((user_id, kw))

        monkeypatch.setattr(routes, "usage_get", fake_get)
        monkeypatch.setattr(routes, "usage_add", fake_add)
        return state

    async def test_within_quota_is_recorded(self, usage):
        await routes.enforce_quota("ip", add_hf_tokens=100, add_turso_ops=1)
        assert usage["added"] == [("ip", {"add_hf_tokens": 100, "add_turso_ops": 1, "add_explore": 0})]

    @pytest.mark.parametrize(
        "used, kwargs",
        [
            ((routes.DAILY_HF_TOKEN_LIMIT, 0, 0), {"add_hf_tokens": 1}),
            ((0, routes.DAILY_TURSO_OP_LIMIT, 0), {"add_turso_ops": 1}),
            ((0, 0, routes.DAILY_EXPLORE_LIMIT), {"add_explore": 1}),
        ],
    )
    async def test_over_quota_is_rejected_without_consuming(self, usage, used, kwargs):
        usage["used"] = used
        with pytest.raises(HTTPException) as exc:
            await routes.enforce_quota("ip", **kwargs)
        assert exc.value.status_code == 429
        assert usage["added"] == []

    async def test_global_ceiling(self, usage):
        usage["used"] = (routes.DAILY_GLOBAL_HF_TOKEN_LIMIT, 0, 0)
        with pytest.raises(HTTPException) as exc:
            await routes.enforce_global_quota(add_hf_tokens=1)
        assert exc.value.status_code == 429
