"""LLM provider configuration, request shaping, fallback and stream helpers."""
import httpx
import pytest
import respx

from app.api import routes
from app.api.routes import _LLMProvider

MAIN = _LLMProvider(base_url="https://main.test/v1", api_key="k1", model="small")
FALLBACK = _LLMProvider(base_url="https://fallback.test/v1", api_key="k2", model="openai/gpt-oss-20b")


class TestProviderConfig:
    def test_main_and_fallback_in_order(self, monkeypatch):
        for prefix, p in (("LLM", MAIN), ("LLM_FALLBACK", FALLBACK)):
            monkeypatch.setenv(f"{prefix}_API_KEY", p.api_key)
            monkeypatch.setenv(f"{prefix}_BASE_URL", p.base_url + "/")
            monkeypatch.setenv(f"{prefix}_MODEL", p.model)
        assert routes._load_llm_providers() == [MAIN, FALLBACK]

    def test_incomplete_provider_is_skipped(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "k1")
        monkeypatch.setenv("LLM_MODEL", "small")  # no base URL
        assert routes._load_llm_providers() == []

    def test_legacy_hugging_face_fallback(self, monkeypatch):
        monkeypatch.setattr(routes.settings, "HF_TOKEN", "hf_x")
        monkeypatch.setenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
        (p,) = routes._load_llm_providers()
        assert p.base_url == "https://router.huggingface.co/v1" and p.api_key == "hf_x"

    def test_provider_name(self):
        assert MAIN.name == "main.test/small"


def test_reasoning_models_get_extra_budget():
    _, payload = routes._llm_request(FALLBACK, [], max_tokens=100, temperature=0, stream=False)
    assert payload["max_tokens"] == 100 + routes._REASONING_TOKEN_BUDGET
    assert payload["reasoning_effort"] == "low"
    headers, payload = routes._llm_request(MAIN, [], max_tokens=100, temperature=0, stream=True)
    assert payload["max_tokens"] == 100 and "reasoning_effort" not in payload
    assert headers["Authorization"] == "Bearer k1"


@pytest.mark.parametrize(
    "error, expected",
    [
        (429, True), (402, True), (503, True), (401, True), (400, False), (404, False),
        (httpx.ConnectError("x"), True),
        (ValueError("x"), False),
    ],
)
def test_should_fall_back(error, expected):
    if isinstance(error, int):
        req = httpx.Request("POST", "https://x")
        error = httpx.HTTPStatusError("e", request=req, response=httpx.Response(error, request=req))
    assert routes._should_fall_back(error) is expected


@pytest.fixture
def providers(monkeypatch):
    alerts = []

    async def fake_alert(provider, status):
        alerts.append((provider.name, status))

    monkeypatch.setattr(routes, "LLM_PROVIDERS", [MAIN, FALLBACK])
    monkeypatch.setattr(routes, "_send_llm_quota_alert", fake_alert)
    return alerts


def completion(text):
    return {"choices": [{"message": {"content": text}}]}


@respx.mock
async def test_chat_uses_main_provider(providers):
    respx.post("https://main.test/v1/chat/completions").respond(json=completion("  hello\x07 "))
    assert await routes._llm_chat([{"role": "user", "content": "hi"}]) == "hello"


@respx.mock
async def test_chat_falls_back_on_rate_limit_and_alerts(providers):
    respx.post("https://main.test/v1/chat/completions").respond(429)
    fb = respx.post("https://fallback.test/v1/chat/completions").respond(json=completion("from fallback"))
    assert await routes._llm_chat([]) == "from fallback"
    assert fb.called
    import asyncio

    await asyncio.sleep(0)  # let the fire-and-forget alert task run
    assert providers == [("main.test/small", 429)]


@respx.mock
async def test_chat_does_not_fall_back_on_client_error(providers):
    respx.post("https://main.test/v1/chat/completions").respond(400)
    fb = respx.post("https://fallback.test/v1/chat/completions").respond(json=completion("x"))
    with pytest.raises(httpx.HTTPStatusError):
        await routes._llm_chat([])
    assert not fb.called


async def test_no_provider_configured(monkeypatch):
    monkeypatch.setattr(routes, "LLM_PROVIDERS", [])
    with pytest.raises(RuntimeError, match="No LLM provider"):
        await routes._llm_chat([])


class TestStreamMarkers:
    @pytest.mark.parametrize("line", ["VERDICT: POSITIVE", "  plant_verdict: ginger=NONE"])
    def test_marker_lines(self, line):
        assert routes._is_marker_line(line)

    def test_plain_text_is_not_a_marker(self):
        assert not routes._is_marker_line("The verdict of this study is unclear.")

    @pytest.mark.parametrize("pending, safe", [("VER", False), ("PLANT_V", False), ("VERDICT: POS", False), ("The study", True)])
    def test_pending_flush(self, pending, safe):
        assert routes._pending_is_safe_to_flush(pending) is safe


class TestTextHelpers:
    def test_chunks_never_split_sentences(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(50))
        chunks = routes._chunk_text_sentence_safe(text, max_len=120)
        assert all(len(c) <= 120 for c in chunks)
        assert all(c.endswith(".") for c in chunks)
        assert " ".join(chunks) == text

    def test_corpus_labels(self):
        corpus = routes._make_corpus({"title": "T", "abstract": "A. B."})
        assert [c["id"] for c in corpus] == ["title", "abs_0"]

    def test_cache_key_is_normalised(self):
        assert routes._pub_cache_id("1", " Ginger  Root", "MIGRAINE") == "pub_1::ginger root::migraine"

    def test_estimate_tokens(self):
        assert routes._estimate_tokens("") == 1
        assert routes._estimate_tokens("a" * 400) == 100

    def test_normalize_condition(self):
        assert routes.normalize_condition("  Type   2 Diabetes ") == "type 2 diabetes"
