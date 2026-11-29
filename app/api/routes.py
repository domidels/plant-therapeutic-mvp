"""
app/api/routes.py
-----------------
All HTTP endpoints for the Plant Therapeutic MVP.

Rate limiting strategy
~~~~~~~~~~~~~~~~~~~~~~
- Cloudflare Turnstile verifies each visitor is human (cookie valid 6 h).
- Requests are then rate-limited by hashed client IP — no account required.
- Two quota levels are enforced per UTC day:
    * Per-IP   : limits individual abuse.
    * Global   : hard ceiling on total LLM cost regardless of IP count.
- Quotas are stored in the ``usage_daily`` Turso table keyed by ``user_id``
  (either a hashed IP or the reserved key ``_global``).
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.core.config import settings
from app.services.medline import get_medlineplus_fullsummary
from app.services.mesh import MeshCandidate, mesh_candidates
from app.services.plants_v2 import find_plants_in_text, load_plants
from app.services.pubmed import efetch, search_and_fetch
from app.services.ranking import score_article, summarize_for_patients
from app.services.turso_db import (
    # existing cache
    get_resume_by_pub_id,
    increment_searched,
    insert_resume,
    get_article_verdicts_for_condition,
    get_plant_verdicts_for_condition,
    upsert_plant_article_verdict,
    get_condition_synonyms,
    upsert_condition_synonyms,
    # generic db helpers
    db_fetchone,
    db_execute,
    # usage
    usage_get,
    usage_add,
    # tracking
    upsert_user_session,
    insert_user_search,
    increment_invalid_query,
)

router = APIRouter()

# ---------------------------------------------------------------------
# Turnstile (human gate)
# ---------------------------------------------------------------------
TURNSTILE_SECRET = (
    getattr(settings, "TURNSTILE_SECRET", None)
    or os.getenv("TURNSTILE_SECRET", "")
).strip()

_session_secret_raw = getattr(settings, "SESSION_SECRET", None) or os.getenv("SESSION_SECRET", "")
SESSION_SECRET: bytes = (_session_secret_raw or "change-me").encode("utf-8")

HUMAN_COOKIE_NAME = "human_ok"
HUMAN_COOKIE_TTL_SECONDS = 6 * 3600  # 6h


class VerifyReq(BaseModel):
    token: str


def _sign_payload(payload: str) -> str:
    """Return ``payload.HMAC`` so the cookie value cannot be forged."""
    sig = hmac.new(SESSION_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_signed(value: str) -> Optional[str]:
    """Verify a signed cookie value and return the payload, or None if invalid."""
    try:
        payload, sig = value.rsplit(".", 1)
        expected = hmac.new(SESSION_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected):
            return payload
    except Exception:
        return None
    return None


def _is_human_cookie_valid(cookie_val: str) -> bool:
    """Return True when the Turnstile cookie is present, correctly signed, and not expired."""
    payload = _verify_signed(cookie_val)
    if not payload:
        return False
    try:
        exp = int(payload)
    except ValueError:
        return False
    return time.time() < exp


async def require_human(request: Request) -> None:
    """FastAPI dependency — reject the request with 401 if the Turnstile cookie is missing or expired."""
    cookie_val = request.cookies.get(HUMAN_COOKIE_NAME)
    if not cookie_val or not _is_human_cookie_valid(cookie_val):
        raise HTTPException(status_code=401, detail="Human verification required")


@router.post("/verify_human")
async def verify_human(req: VerifyReq, request: Request):
    if not TURNSTILE_SECRET:
        raise HTTPException(status_code=500, detail="TURNSTILE_SECRET missing")

    token = (req.token or "").strip()
    if not token:
        raise HTTPException(status_code=400, detail="Missing token")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                "https://challenges.cloudflare.com/turnstile/v0/siteverify",
                data={
                    "secret": TURNSTILE_SECRET,
                    "response": token,
                    "remoteip": request.client.host if request.client else None,
                },
            )
            r.raise_for_status()
            js = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail="Turnstile upstream error") from e
    except Exception as e:
        raise HTTPException(status_code=502, detail="Turnstile verify error") from e

    if not js.get("success"):
        raise HTTPException(status_code=403, detail="Turnstile failed")

    # Track the visit (fire-and-forget — never block the response on failure)
    try:
        user_id = _ip_to_id(_get_client_ip(request))
        await upsert_user_session(user_id)
    except Exception:
        pass

    exp = int(time.time()) + HUMAN_COOKIE_TTL_SECONDS
    cookie_val = _sign_payload(str(exp))

    resp = JSONResponse({"ok": True})

    is_https = (request.url.scheme or "").lower() == "https"
    secure_flag = bool(getattr(settings, "COOKIE_SECURE", False)) or is_https

    resp.set_cookie(
        HUMAN_COOKIE_NAME,
        cookie_val,
        max_age=HUMAN_COOKIE_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=secure_flag,
        path="/",
    )
    return resp


# ---------------------------------------------------------------------
# IP-based rate limiting (replaces email OTP auth)
# ---------------------------------------------------------------------

# Quotas per IP per UTC day
# Each LLM summary call consumes ~2000 tokens; each condition query ~130 tokens.
# 30 000 tokens ≈ 15 summaries + ~10 condition queries per user per day.
DAILY_HF_TOKEN_LIMIT = int(os.getenv("DAILY_HF_TOKEN_LIMIT", "30000"))
DAILY_TURSO_OP_LIMIT = int(os.getenv("DAILY_TURSO_OP_LIMIT", "5000"))
DAILY_EXPLORE_LIMIT = int(os.getenv("DAILY_EXPLORE_LIMIT", "25"))

# Global quotas (all IPs combined) — hard ceiling to cap total daily cost
DAILY_GLOBAL_HF_TOKEN_LIMIT = int(os.getenv("DAILY_GLOBAL_HF_TOKEN_LIMIT", "200000"))
DAILY_GLOBAL_EXPLORE_LIMIT = int(os.getenv("DAILY_GLOBAL_EXPLORE_LIMIT", "150"))
_GLOBAL_USER_ID = "_global"


def _get_client_ip(request: Request) -> str:
    """Return the real client IP, handling proxies (Vercel, etc.)."""
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _ip_to_id(ip: str) -> str:
    """Hash the IP with HMAC-SHA256 so raw IPs are never stored."""
    return hmac.new(SESSION_SECRET, ip.encode("utf-8"), hashlib.sha256).hexdigest()


async def get_ip_user_id(request: Request) -> str:
    """Return the HMAC-hashed IP to use as ``user_id`` in quota tables."""
    return _ip_to_id(_get_client_ip(request))


async def enforce_global_quota(add_hf_tokens: int = 0, add_explore: int = 0) -> None:
    """
    Check and increment the service-wide daily quota (key ``_global``).

    Raises HTTP 429 when the combined usage of all IPs would exceed
    ``DAILY_GLOBAL_HF_TOKEN_LIMIT`` or ``DAILY_GLOBAL_EXPLORE_LIMIT``.
    This is the last line of defence against proxy-based quota exhaustion.
    """
    hf_used, _, explore_used = await usage_get(_GLOBAL_USER_ID)

    if hf_used + add_hf_tokens > DAILY_GLOBAL_HF_TOKEN_LIMIT:
        raise HTTPException(status_code=429, detail="The service has reached its daily limit. Come back tomorrow — quotas reset at midnight UTC.")
    if explore_used + add_explore > DAILY_GLOBAL_EXPLORE_LIMIT:
        raise HTTPException(status_code=429, detail="The service has reached its daily exploration limit. Come back tomorrow — quotas reset at midnight UTC.")

    await usage_add(_GLOBAL_USER_ID, add_hf_tokens=add_hf_tokens, add_explore=add_explore)


async def enforce_quota(
    user_id: str,
    add_hf_tokens: int = 0,
    add_turso_ops: int = 1,
    add_explore: int = 0,
) -> None:
    """
    Check and increment the per-IP daily quota.

    All three counters (HF tokens, Turso operations, explore calls) are
    checked atomically before being incremented, so a single over-limit
    call never silently consumes quota.
    """
    hf_used, turso_used, explore_used = await usage_get(user_id)

    if hf_used + add_hf_tokens > DAILY_HF_TOKEN_LIMIT:
        raise HTTPException(status_code=429, detail="Your quota for today is reached. Come back tomorrow — quotas reset at midnight UTC.")
    if turso_used + add_turso_ops > DAILY_TURSO_OP_LIMIT:
        raise HTTPException(status_code=429, detail="Your quota for today is reached. Come back tomorrow — quotas reset at midnight UTC.")
    if explore_used + add_explore > DAILY_EXPLORE_LIMIT:
        raise HTTPException(status_code=429, detail="Your daily exploration quota is reached. Come back tomorrow — quotas reset at midnight UTC.")

    await usage_add(user_id, add_hf_tokens=add_hf_tokens, add_turso_ops=add_turso_ops, add_explore=add_explore)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token (GPT-style heuristic)."""
    n = len(text or "")
    return max(1, (n + 3) // 4)


@router.get("/auth/me")
async def auth_me(request: Request, _: None = Depends(require_human)):
    user_id = await get_ip_user_id(request)
    hf_used, turso_used, explore_used = await usage_get(user_id)
    return {
        "ok": True,
        "usage": {
            "hf_tokens_used": hf_used,
            "hf_tokens_limit": DAILY_HF_TOKEN_LIMIT,
            "turso_ops_used": turso_used,
            "turso_ops_limit": DAILY_TURSO_OP_LIMIT,
            "explore_used": explore_used,
            "explore_limit": DAILY_EXPLORE_LIMIT,
        },
    }


# ---------------------------------------------------------------------
# LLM providers config (OpenAI-compatible chat-completions APIs)
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class _LLMProvider:
    """One OpenAI-compatible chat-completions endpoint."""

    base_url: str
    api_key: str
    model: str

    @property
    def name(self) -> str:
        """Short label for logs and alerts, e.g. ``api.groq.com/openai/gpt-oss-120b``.

        Includes the model: two providers can share a host with separate quotas.
        """
        return f"{urlparse(self.base_url).netloc or self.base_url}/{self.model}"


def _load_llm_providers() -> List[_LLMProvider]:
    """
    Return the configured providers, in the order they are tried.

    ``LLM_*`` is the main provider and ``LLM_FALLBACK_*`` the optional fallback.
    When neither is set, fall back to the legacy Hugging Face config (``HF_TOKEN``).
    """
    providers: List[_LLMProvider] = []
    for prefix in ("LLM", "LLM_FALLBACK"):
        key = os.getenv(f"{prefix}_API_KEY", "").strip()
        base_url = os.getenv(f"{prefix}_BASE_URL", "").strip().rstrip("/")
        model = os.getenv(f"{prefix}_MODEL", "").strip()
        if key and base_url and model:
            providers.append(_LLMProvider(base_url=base_url, api_key=key, model=model))

    hf_token = (getattr(settings, "HF_TOKEN", None) or os.getenv("HF_TOKEN", "")).strip()
    if not providers and hf_token:
        providers.append(
            _LLMProvider(
                base_url="https://router.huggingface.co/v1",
                api_key=hf_token,
                model=os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct").strip(),
            )
        )
    return providers


LLM_PROVIDERS = _load_llm_providers()

# Status codes worth retrying on the next provider: quota/credit exhausted,
# rate-limited, or provider-side failure.
_FALLBACK_STATUSES = {402, 429}
# Status codes meaning the free quota/credit is exhausted — these trigger an email alert.
_QUOTA_STATUSES = {402, 429}
# Extra max_tokens granted to reasoning models (gpt-oss) for their hidden reasoning.
_REASONING_TOKEN_BUDGET = 512

_LLM_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=60.0, pool=10.0)
_LLM_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=60.0, pool=10.0)
_LIMITS = httpx.Limits(max_connections=10, max_keepalive_connections=5)
_TRANSPORT = httpx.AsyncHTTPTransport(http2=False)

# Alert email — sent at most once per provider per UTC day when its quota is exhausted
RESEND_API_KEY = os.getenv("RESEND_API_KEY", "").strip()
EMAIL_FROM = os.getenv("EMAIL_FROM", "Plant-Med <no-reply@plant-med.org>").strip()
ALERT_EMAIL = os.getenv("ALERT_EMAIL", "").strip()
_llm_quota_alerted: Dict[str, str] = {}  # provider name -> "YYYY-MM-DD" of last alert sent


async def _send_llm_quota_alert(provider: _LLMProvider, status_code: int) -> None:
    """Send a one-time-per-day email alert when an LLM provider's free quota is exhausted."""
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    if _llm_quota_alerted.get(provider.name) == today:
        return  # already sent today for this provider
    if not RESEND_API_KEY or not ALERT_EMAIL:
        print("[alert] RESEND_API_KEY or ALERT_EMAIL not configured — skipping email alert")
        return
    _llm_quota_alerted[provider.name] = today
    others = [p.name for p in LLM_PROVIDERS if p != provider]
    fallback_note = (
        f"Requests now go to the fallback provider ({', '.join(others)}) while available.\n"
        if others
        else "No fallback provider is configured: LLM summaries are unavailable until the quota resets.\n"
    )
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {RESEND_API_KEY}", "Content-Type": "application/json"},
                json={
                    "from": EMAIL_FROM,
                    "to": [ALERT_EMAIL],
                    "subject": f"[Plant-Med] LLM quota exhausted on {provider.name} — {today}",
                    "text": (
                        f"The LLM provider {provider.name} answered HTTP {status_code} "
                        f"(quota exhausted or rate-limited) on {today}.\n\n"
                        f"Model in use: {provider.model}\n"
                        f"{fallback_note}\n"
                        "— Plant-Med alert"
                    ),
                },
            )
        print(f"[alert] LLM quota alert for {provider.name} sent to {ALERT_EMAIL}")
    except Exception as e:
        print(f"[alert] Failed to send LLM quota alert: {e}")


def _clean_text(s: str) -> str:
    """Strip non-printable characters from LLM output, keeping newlines and tabs."""
    return "".join(ch for ch in s if ch in ("\n", "\t") or ord(ch) >= 32)


def _require_llm_providers() -> List[_LLMProvider]:
    """Return the configured providers, or raise when none is configured."""
    if not LLM_PROVIDERS:
        raise RuntimeError("No LLM provider configured (set LLM_API_KEY, LLM_BASE_URL and LLM_MODEL)")
    return LLM_PROVIDERS


def _llm_request(
    provider: _LLMProvider,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    stream: bool,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Build the ``(headers, payload)`` of a chat-completion request for ``provider``."""
    payload: Dict[str, Any] = {
        "model": provider.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if "gpt-oss" in provider.model:
        # Reasoning model: its hidden reasoning tokens count against max_tokens,
        # so keep the reasoning short and leave room for the visible answer.
        payload["reasoning_effort"] = "low"
        payload["max_tokens"] = max_tokens + _REASONING_TOKEN_BUDGET
    headers = {"Authorization": f"Bearer {provider.api_key}", "Content-Type": "application/json"}
    return headers, payload



def _should_fall_back(e: Exception) -> bool:
    """True when the error is worth retrying on the next provider."""
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        return code in _FALLBACK_STATUSES or code >= 500 or code in (401, 403)
    return isinstance(e, httpx.TransportError)


def _on_llm_status(provider: _LLMProvider, status_code: int) -> None:
    """Fire the quota alert when ``status_code`` means the provider's quota is exhausted."""
    if status_code in _QUOTA_STATUSES:
        asyncio.create_task(_send_llm_quota_alert(provider, status_code))


async def _llm_chat(
    messages: List[Dict[str, str]],
    max_tokens: int = 300,
    temperature: float = 0.2,
) -> str:
    """
    Send a blocking chat-completion request and return the text response.

    Providers are tried in order: on a quota, rate-limit, auth, server or network
    error, the same request goes to the next one.
    """
    providers = _require_llm_providers()
    js: Dict[str, Any] = {}
    for i, provider in enumerate(providers):
        headers, payload = _llm_request(provider, messages, max_tokens, temperature, stream=False)
        try:
            async with httpx.AsyncClient(timeout=_LLM_TIMEOUT, limits=_LIMITS, transport=_TRANSPORT) as client:
                r = await client.post(f"{provider.base_url}/chat/completions", headers=headers, json=payload)
                _on_llm_status(provider, r.status_code)
                r.raise_for_status()
                js = r.json()
            break
        except (httpx.HTTPStatusError, httpx.TransportError) as e:
            if i == len(providers) - 1 or not _should_fall_back(e):
                raise
            print(f"[llm] {provider.name} failed ({type(e).__name__}: {e}); falling back to {providers[i + 1].name}")

    choices = js.get("choices") or []
    if choices:
        msg = (choices[0].get("message") or {}).get("content")
        if msg:
            return _clean_text(msg).strip()
    return json.dumps(js, ensure_ascii=False)


async def _llm_chat_stream(
    messages: List[Dict[str, str]],
    max_tokens: int = 300,
    temperature: float = 0.2,
) -> AsyncIterator[str]:
    """
    Stream chat-completion tokens, yielding each text chunk as it arrives.

    Providers are tried in order, like ``_llm_chat``, but only until the first
    chunk is yielded: once text has reached the client, an error is raised
    instead of mixing two answers.
    """
    providers = _require_llm_providers()
    for i, provider in enumerate(providers):
        headers, payload = _llm_request(provider, messages, max_tokens, temperature, stream=True)
        started = False
        try:
            async with httpx.AsyncClient(timeout=_LLM_STREAM_TIMEOUT, limits=_LIMITS, transport=_TRANSPORT) as client:
                async with client.stream(
                    "POST",
                    f"{provider.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as r:
                    _on_llm_status(provider, r.status_code)
                    if r.status_code >= 400:
                        raw = await r.aread()
                        print(f"[LLM {r.status_code} BODY {provider.name}]", raw.decode("utf-8", errors="replace"))
                    r.raise_for_status()

                    async for line in r.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data = line[len("data: ") :].strip()
                        if data == "[DONE]":
                            break
                        try:
                            js = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        choices = js.get("choices") or []
                        if not choices:
                            continue
                        delta = (choices[0].get("delta") or {}).get("content")
                        if not delta:
                            continue
                        chunk = _clean_text(delta)
                        if chunk:
                            started = True
                            yield chunk
            return
        except (httpx.HTTPStatusError, httpx.TransportError) as e:
            if started or i == len(providers) - 1 or not _should_fall_back(e):
                raise
            print(f"[llm] {provider.name} failed ({type(e).__name__}: {e}); falling back to {providers[i + 1].name}")


# ---------------------------------------------------------------------
# Helpers: chunking abstracts
# ---------------------------------------------------------------------
def _sentence_split(text: str) -> List[str]:
    """Split text into sentences on sentence-ending punctuation."""
    sents = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [s for s in sents if s]


def _chunk_text_sentence_safe(txt: str, max_len: int = 800) -> List[str]:
    """Split text into chunks of at most ``max_len`` characters without breaking sentences."""
    sentences = _sentence_split(txt)
    chunks: List[str] = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 1 > max_len:
            if current:
                chunks.append(current.strip())
            current = s
        else:
            current += (" " + s) if current else s
    if current:
        chunks.append(current.strip())
    return chunks


def _make_corpus(doc: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build a list of labelled text chunks (title + abstract) from a PubMed article dict."""
    items: List[Dict[str, str]] = []
    if doc.get("title"):
        items.append({"id": "title", "text": doc["title"]})
    if doc.get("abstract"):
        for k, ch in enumerate(_chunk_text_sentence_safe(doc["abstract"])):
            items.append({"id": f"abs_{k}", "text": ch})
    return items


# ---------------------------------------------------------------------
# Plants DB
# ---------------------------------------------------------------------
PLANTS_DB = load_plants(Path(__file__).resolve().parent.parent / "data" / "seed_plants.csv")


# ---------------------------------------------------------------------
# Condition correction via Turso cache then LLM fallback
# ---------------------------------------------------------------------
def normalize_condition(s: str) -> str:
    """Lowercase and collapse whitespace in a condition string for consistent cache lookups."""
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


SQL_LOOKUP_MISSPELLING = """
SELECT condition
FROM condition_misspellings
WHERE misspelling = ?
LIMIT 1;
"""

SQL_UPSERT_CONDITION = """
INSERT INTO condition(condition, searched)
VALUES (?, 1)
ON CONFLICT(condition) DO UPDATE
SET searched = searched + 1;
"""

SQL_UPSERT_MISSPELLING = """
INSERT INTO condition_misspellings(misspelling, condition, misspelled_searched)
VALUES (?, ?, 1)
ON CONFLICT(misspelling) DO UPDATE
SET condition = excluded.condition,
    misspelled_searched = misspelled_searched + 1;
"""


async def _expand_condition_with_llm(cond: str) -> Tuple[str, List[str], bool]:
    """
    Use the LLM to correct spelling, return synonyms, and validate that the
    input is a recognisable medical condition.

    Returns ``(corrected, synonyms, is_condition)`` where ``is_condition`` is
    False when the input cannot be interpreted as a disease, symptom, or syndrome.
    Falls back to ``(original, [], True)`` on LLM failure (fail open).
    """
    cond = (cond or "").strip()
    if not cond:
        return "", [], False

    fallback_system = (
        "You are a medical terminology assistant.\n"
        "Your job is to interpret a user-entered condition name and return THREE lines.\n"
        "\n"
        "Line 1 — IS_CONDITION: YES or NO\n"
        "  Write YES if the input is a recognisable disease, symptom, syndrome, or medical condition.\n"
        "  Write NO if the input is a random word, a plant name, a food, a number, a question, or anything else.\n"
        "\n"
        "Line 2 — CORRECTED: <standard medical term in English>\n"
        "  Fix spelling and expand abbreviations. If IS_CONDITION is NO, write CORRECTED: N/A\n"
        "\n"
        "Line 3 — SYNONYMS: <synonym1>, <synonym2>, <synonym3>\n"
        "  Up to 3 EXACT synonyms used in clinical literature for the SAME condition.\n"
        "  Example: 'urticaria' → hives, urticaria chronica, nettle rash\n"
        "  Example: 'HTN' → high blood pressure, arterial hypertension\n"
        "  Do NOT add broader categories or parent diseases.\n"
        "  If no useful synonyms exist, or if IS_CONDITION is NO, write SYNONYMS: (empty)\n"
        "\n"
        "STRICT RULES:\n"
        "- Do NOT add any other text or explanation.\n"
        "- Answer with EXACTLY THREE LINES.\n"
    )

    fallback_user = (
        f"User input: {cond}\n\n"
        "IS_CONDITION: YES or NO\n"
        "CORRECTED: <standard medical term>\n"
        "SYNONYMS: <synonym1>, <synonym2>, ..."
    )

    messages_txt = [
        {"role": "system", "content": fallback_system},
        {"role": "user", "content": fallback_user},
    ]

    corrected = cond
    synonyms: List[str] = []
    is_condition = True  # fail open
    raw = await _llm_chat(messages_txt, max_tokens=150, temperature=0.0)
    raw = _clean_text(raw).strip()

    for line in raw.splitlines():
        ls = line.strip()
        if ls.upper().startswith("IS_CONDITION:"):
            value = ls[len("IS_CONDITION:"):].strip().upper()
            is_condition = value != "NO"
        elif ls.upper().startswith("CORRECTED:"):
            value = ls[len("CORRECTED:"):].strip()
            if value and value.upper() not in ("N/A", "NA"):
                corrected = value
        elif ls.upper().startswith("SYNONYMS:"):
            value = ls[len("SYNONYMS:"):].strip()
            if value and value.lower() != "(empty)":
                synonyms = [s.strip() for s in value.split(",") if s.strip()]

    return corrected, synonyms, is_condition


MAX_SEARCH_SYNONYMS = 4  # extra terms OR-ed with the corrected condition in PubMed

# Synonyms are OR-ed into the PubMed query, so a term with another scientific meaning
# pulls in off-topic articles (e.g. "climacteric" also names a type of fruit ripening).
_AMBIGUOUS_TERM_RULE = (
    "Also reject any term that has another common meaning in scientific literature outside "
    "human medicine (botany, agriculture, veterinary science, chemistry, physics, engineering...), "
    "because searching it would return off-topic articles — e.g. 'climacteric' also describes "
    "fruit ripening, 'stroke' a swimming or engine stroke.\n"
)


async def _filter_synonyms_with_llm(cond: str, synonyms: List[str]) -> List[str]:
    """
    Keep only the LLM-generated synonyms that are safe to OR into the PubMed query for
    ``cond``: same condition, and no other common scientific meaning. A second, closed-list
    pass is far stricter than the free generation; answers outside the list are ignored.
    """
    if not synonyms:
        return []
    listing = "\n".join(f"- {s}" for s in synonyms)
    system = (
        "You are a medical terminology assistant helping build a PubMed search.\n"
        "Given a condition and candidate synonyms, keep ONLY the candidates that name exactly "
        "the same human condition. Reject broader categories, distinct conditions, and terms "
        "that are only loosely related.\n"
        f"{_AMBIGUOUS_TERM_RULE}"
        "Answer with EXACTLY ONE LINE: KEEP: <term1>, <term2>, ... copied verbatim from the list, "
        "or KEEP: (none). No other text."
    )
    user = f"Condition: {cond}\nCandidates:\n{listing}"
    raw = await _llm_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=120,
        temperature=0.0,
    )
    allowed = {normalize_condition(s) for s in synonyms}
    kept: List[str] = []
    for line in _clean_text(raw).splitlines():
        if line.strip().upper().startswith("KEEP:"):
            for t in line.split(":", 1)[1].split(","):
                t = normalize_condition(t)
                if t in allowed and t not in kept:
                    kept.append(t)
    return kept


async def _select_synonyms_with_llm(cond: str, candidates: List[MeshCandidate]) -> List[str]:
    """
    Let the LLM pick, from a closed list of MeSH candidates, the terms whose studies
    count as evidence for ``cond``. Picking from a fixed list is far more stable than
    free generation, and answers outside the list are ignored. The main descriptor
    (MeSH files ``cond`` under it) is always kept and not submitted to the LLM.
    """
    main = [c.name for c in candidates if c.is_main]
    others = [c for c in candidates if not c.is_main]
    if not others:
        return main[:MAX_SEARCH_SYNONYMS]
    listing = "\n".join(f"- {c.name} ({c.count} articles)" for c in others)
    system = (
        "You are a medical terminology assistant helping build a PubMed search.\n"
        "Given a condition and a list of candidate MeSH terms, keep ONLY the candidates that "
        "name the same condition, a synonym of it, or one of its main forms that clinical "
        "studies commonly use for it (e.g. for 'eczema': 'atopic dermatitis'; for 'anxiety': "
        "'anxiety disorders', 'generalized anxiety disorder').\n"
        "Reject distinct diseases, rare genetic syndromes, conditions that merely share a word, "
        "and situational or niche variants that a patient searching this condition would not mean.\n"
        f"{_AMBIGUOUS_TERM_RULE}"
        "Answer with EXACTLY ONE LINE: KEEP: <term1>, <term2>, ... copied verbatim from the list, "
        "or KEEP: (none). No other text."
    )
    user = f"Condition: {cond}\nCandidates:\n{listing}"
    raw = await _llm_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=120,
        temperature=0.0,
    )
    allowed = {c.name for c in others}
    kept: List[str] = list(main)
    for line in _clean_text(raw).splitlines():
        if line.strip().upper().startswith("KEEP:"):
            for t in line.split(":", 1)[1].split(","):
                t = normalize_condition(t)
                if t in allowed and t not in kept:
                    kept.append(t)
    # Most productive first (candidates are already sorted by PubMed count)
    order = [c.name for c in candidates]
    return sorted(kept, key=order.index)[:MAX_SEARCH_SYNONYMS]


async def resolve_synonyms(cond: str, llm_synonyms: Optional[List[str]] = None) -> Tuple[List[str], bool]:
    """
    Return ``(synonyms, used_llm)`` for a corrected condition, cache-first.

    1. Turso cache (``condition_synonyms``) — no LLM, no NCBI call.
    2. MeSH candidates (deterministic) filtered by the LLM from that closed list.
    3. Fallback when MeSH has nothing (lay wording, rare terms): the LLM's own
       synonyms, from the correction call when available, then filtered by a
       second LLM pass that drops ambiguous or loosely related terms.
    The result is cached unless an upstream call failed, so a transient error never
    freezes a degraded synonym list.
    """
    try:
        cached = await get_condition_synonyms(cond)
    except Exception as e:
        print(f"[synonyms] cache read failed: {type(e).__name__}: {e}")
        cached = None
    if cached is not None:
        return cached, False

    used_llm = False
    cacheable = True
    synonyms: List[str] = []
    source = "mesh"
    try:
        candidates = await mesh_candidates(cond)
    except Exception as e:
        print(f"[synonyms] MeSH lookup failed: {type(e).__name__}: {e}")
        candidates, cacheable = [], False

    if candidates:
        try:
            synonyms = await _select_synonyms_with_llm(cond, candidates)
            used_llm = True
        except Exception as e:
            print(f"[synonyms] LLM selection failed: {type(e).__name__}: {e}")
            # Still use the main descriptor (safe without LLM), but don't cache.
            synonyms = [c.name for c in candidates if c.is_main]
            cacheable = False

    if not synonyms:
        source = "llm"
        if llm_synonyms is None:
            try:
                _, llm_synonyms, _ = await _expand_condition_with_llm(cond)
                used_llm = True
            except Exception as e:
                print(f"[synonyms] LLM fallback failed: {type(e).__name__}: {e}")
                llm_synonyms, cacheable = [], False
        synonyms = [normalize_condition(x) for x in llm_synonyms if normalize_condition(x) != cond]
        if synonyms:
            try:
                synonyms = await _filter_synonyms_with_llm(cond, synonyms)
                used_llm = True
            except Exception as e:
                # Unfiltered free-generated synonyms are unsafe: search without them, don't cache.
                print(f"[synonyms] LLM filter failed: {type(e).__name__}: {e}")
                synonyms, cacheable = [], False
        synonyms = synonyms[:MAX_SEARCH_SYNONYMS]

    if cacheable:
        try:
            await upsert_condition_synonyms(cond, synonyms, source)
        except Exception as e:
            print(f"[synonyms] cache write failed: {type(e).__name__}: {e}")
    return synonyms, used_llm


async def resolve_condition_db_first(raw_user_input: str) -> Tuple[str, str, bool]:
    """
    Resolve a raw condition string to its corrected canonical form.

    Strategy (cache-first to minimise LLM calls):
      1. Look up the normalised input in ``condition_misspellings``.
      2. On cache miss, call the LLM and persist the mapping.
      3. Increment the search counter for the corrected condition.

    Returns:
        (corrected, search_query, used_llm)
    """
    raw_norm = normalize_condition(raw_user_input)
    if not raw_norm:
        return "", "", False

    used_llm = False
    corrected_norm = ""

    # 1) DB cache lookup
    try:
        row = await db_fetchone(SQL_LOOKUP_MISSPELLING, (raw_norm,))
    except Exception as e:
        print(f"[cond-db] lookup failed: {type(e).__name__}: {e}")
        row = None

    synonyms: List[str] = []
    is_condition = True

    llm_synonyms: Optional[List[str]] = None
    correction_failed = False

    if row and row[0]:
        # Condition already known — cached correction; synonyms resolved below (cache-first)
        corrected_norm = normalize_condition(row[0])
    else:
        # 2) LLM fallback for both correction and synonyms
        try:
            corrected, llm_synonyms, is_condition = await _expand_condition_with_llm(raw_norm)
            corrected_norm = normalize_condition(corrected) or raw_norm
            used_llm = True
        except Exception as e:
            print(f"[cond-llm] failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            corrected_norm = raw_norm
            used_llm = False
            correction_failed = True

    # Skip DB writes if input is not a medical condition
    if not is_condition:
        return corrected_norm, corrected_norm, used_llm, synonyms, is_condition

    synonyms, synonyms_used_llm = await resolve_synonyms(corrected_norm, llm_synonyms)
    used_llm = used_llm or synonyms_used_llm

    # 3) increment corrected condition counter
    try:
        await db_execute(SQL_UPSERT_CONDITION, (corrected_norm,))
    except Exception as e:
        print(f"[cond-db] upsert condition failed: {type(e).__name__}: {e}")

    # 4) cache mapping — not after a failed LLM call: the uncorrected input would be
    #    cached as its own correction for good (e.g. "menoposis" → "menoposis").
    if not correction_failed:
        try:
            await db_execute(SQL_UPSERT_MISSPELLING, (raw_norm, corrected_norm))
        except Exception as e:
            print(f"[cond-db] upsert misspelling failed: {type(e).__name__}: {e}")

    return corrected_norm, corrected_norm, used_llm, synonyms, is_condition


# ---------------------------------------------------------------------
# Routes: now require both human + user session
# ---------------------------------------------------------------------
@router.get("/condition_query")
async def condition_query(
    condition: str = Query(..., min_length=2, max_length=100),
    request: Request = None,
    _: None = Depends(require_human),
):
    user_id = await get_ip_user_id(request)
    # baseline turso quota tick
    await enforce_quota(user_id, add_turso_ops=2)

    condition = (condition or "").strip()
    if not condition:
        raise HTTPException(status_code=400, detail="Empty condition")

    corrected = condition
    search_query = condition
    used_llm = False
    synonyms: List[str] = []
    is_condition = True

    try:
        corrected, search_query, used_llm, synonyms, is_condition = await resolve_condition_db_first(condition)
        if not corrected:
            corrected = condition
            search_query = condition
    except Exception as e:
        print(f"[cond_api] resolve_condition_db_first error: {type(e).__name__}: {e}")
        traceback.print_exc()

    if not is_condition:
        try:
            invalid_count = await increment_invalid_query(user_id)
        except Exception:
            invalid_count = 0
        if invalid_count >= 10:
            raise HTTPException(
                status_code=429,
                detail="Too many invalid requests today. Access is blocked until midnight UTC.",
            )
        return JSONResponse(
            content={
                "error": "no_condition",
                "message": (
                    "No medical condition could be deduced from your input. "
                    "Please enter a disease, symptom, or medical syndrome "
                    "(e.g. eczema, type 2 diabetes, anxiety)."
                ),
            }
        )

    # Record the search (fire-and-forget — never block the response on failure)
    try:
        await insert_user_search(user_id, corrected or condition)
    except Exception:
        pass

    # If LLM was used, charge HF tokens (approx)
    if used_llm:
        est = 128 + _estimate_tokens(condition)
        await enforce_global_quota(add_hf_tokens=est)
        await enforce_quota(user_id, add_hf_tokens=est, add_turso_ops=1)

    # Build expanded search query including synonyms (max MAX_SEARCH_SYNONYMS extra terms)
    all_terms = [corrected] + [s for s in synonyms[:MAX_SEARCH_SYNONYMS] if s.lower() != corrected.lower()]
    search_query = " OR ".join(all_terms)

    medline_html = ""
    try:
        medline_html = await get_medlineplus_fullsummary(corrected)
    except TypeError:
        try:
            medline_html = get_medlineplus_fullsummary(corrected)
        except Exception:
            medline_html = ""
    except Exception:
        medline_html = ""

    return {
        "condition": condition,
        "corrected": corrected,
        "synonyms": synonyms,
        "search_query": search_query,
        "medline_html": medline_html,
    }


_MARKER_LINE_PREFIXES = ("PLANT_VERDICT:", "VERDICT:")


def _is_marker_line(line: str) -> bool:
    """True if ``line`` is one of our internal verdict markers, not article text."""
    return line.strip().upper().startswith(_MARKER_LINE_PREFIXES)


def _pending_is_safe_to_flush(pending: str) -> bool:
    """False while ``pending`` (a not-yet-newline-terminated line fragment) is either
    a short ambiguous prefix of a marker keyword, or has already grown past one
    (confirmed marker line in progress) — in both cases it must be held back
    until the line's terminating newline resolves it."""
    upper = pending.upper()
    for prefix in _MARKER_LINE_PREFIXES:
        if upper.startswith(prefix) or prefix.startswith(upper):
            return False
    return True


def _pub_cache_id(pmid: str, plant: str, condition: str) -> str:
    """Cache key scoping a summary to its (article, plant, condition) triple.

    The same PMID can surface under different plant groups (an article naming
    several plants) and under different searched conditions (an article
    relevant to more than one condition) — the cached explanation must not be
    reused across those combinations.
    """
    plant_key = re.sub(r"\s+", " ", (plant or "").strip().lower())
    condition_key = re.sub(r"\s+", " ", (condition or "").strip().lower())
    return f"pub_{pmid}::{plant_key}::{condition_key}"


# plant_condition_verdict / plant_article_verdict codes ↔ stream status words
_VERDICT_WORDS = {0: "POSITIVE", 1: "NEGATIVE", 2: "NONE", 3: "IRRELEVANT"}


@router.get("/recommendations")
async def recommendations(
    condition: str = Query(..., min_length=2),
    from_year: Optional[int] = Query(None, ge=1800, le=3000),
    to_year: Optional[int] = Query(None, ge=1800, le=3000),
    llm_query: Optional[str] = Query(None),
    request: Request = None,
    _: None = Depends(require_human),
):
    user_id = await get_ip_user_id(request)
    # minimal quota tick (this endpoint does not call HF in your design)
    await enforce_quota(user_id, add_turso_ops=1)

    condition = (condition or "").strip()
    if not condition:
        raise HTTPException(status_code=400, detail="Empty condition")

    now_year = datetime.now(UTC).year
    to_year = to_year or now_year
    from_year = from_year or 2024

    if from_year > to_year:
        from_year, to_year = to_year, from_year

    search_query = (llm_query or condition).strip() or condition

    try:
        articles = await search_and_fetch(search_query, str(from_year), str(to_year))
    except Exception as e:
        print(f"[reco] search_and_fetch error: {type(e).__name__}: {e}")
        traceback.print_exc()
        return {"condition": condition, "search_query": search_query, "results": [], "error": "PubMed upstream error"}

    plant_groups: Dict[str, Dict[str, Any]] = {}

    for a in articles:
        # Skip articles whose parsed year falls outside the requested range.
        # PubMed sometimes returns articles with cross-year dates (e.g. accepted 2025,
        # published online 2026), causing duplicates across year sections.
        art_year = a.get("year", "")
        if art_year:
            try:
                y = int(art_year)
                if y < from_year or y > to_year:
                    continue
            except ValueError:
                pass

        text = f"{a.get('title','')} {a.get('abstract','')}"
        plants_found, negative_found = find_plants_in_text(text, PLANTS_DB)
        plants_unique = sorted(set(plants_found))
        if not plants_unique:
            continue

        group_label = plants_unique[0] if len(plants_unique) == 1 else ", ".join(plants_unique)

        grp = plant_groups.get(group_label)
        if not grp:
            grp = {"plants": plants_unique, "articles": [], "keyword_negative": set()}
            plant_groups[group_label] = grp
        grp["articles"].append(a)
        grp["keyword_negative"].update(negative_found)

    results: List[Dict[str, Any]] = []
    for label, grp in plant_groups.items():
        arts = grp["articles"]
        scored = sorted(arts, key=score_article, reverse=True)
        plant_score = sum(score_article(a) for a in scored[:5])
        summary = summarize_for_patients(label, scored)

        items = [
            {"pmid": a.get("pmid", ""), "title": a.get("title", ""), "year": a.get("year", ""), "journal": a.get("journal", "")}
            for a in scored[:5]
        ]

        keyword_neg = bool(grp["keyword_negative"])
        results.append({"plant": label, "score": round(plant_score, 2), "summary": summary, "top_studies": items, "keyword_negative": keyword_neg})

    results.sort(key=lambda x: x["score"], reverse=True)

    # Plants previously confirmed (via LLM explanation) to have a negative/adverse or no
    # meaningful effect on this condition: tagged on mixed cards, hidden when the whole
    # card is made of them (see below).
    try:
        plant_verdicts = await get_plant_verdicts_for_condition(condition)
    except Exception:
        plant_verdicts = {}

    # Plants confirmed IRRELEVANT (the name doesn't actually refer to the plant in a
    # given article — e.g. "Cinnamon" as part of the "Cinnamon/Nagoya" mouse strain
    # name) are dropped from future results entirely — unlike a negative
    # finding, they carry no information worth showing.
    IRRELEVANT_CODE = 3
    NONE_CODE = 2
    NEGATIVE_CODE = 1
    filtered_results: List[Dict[str, Any]] = []
    for r in results:
        names = [p.strip() for p in r["plant"].split(",") if p.strip()]
        relevant_names = [n for n in names if plant_verdicts.get(n.lower()) != IRRELEVANT_CODE]
        if not relevant_names:
            continue
        # Cards whose plants were all confirmed to have no effect (NONE) or a negative
        # effect on this condition are dropped too: none of them is worth suggesting.
        # Cards mixing such plants with a positive or unverified one stay, tagged.
        if all(plant_verdicts.get(n.lower()) in (NONE_CODE, NEGATIVE_CODE) for n in relevant_names):
            continue
        r["plant"] = ", ".join(relevant_names)

        flags = {}
        known_positive = 0
        known_bad = 0
        for n in relevant_names:
            v = plant_verdicts.get(n.lower())
            if v == 1:
                flags[n] = "NEGATIVE"
                known_bad += 1
            elif v == 2:
                flags[n] = "NONE"
                known_bad += 1
            elif v == 0:
                # Sent too, so live recoloring after an Explore click can apply the
                # same green/yellow rules as below without losing earlier verdicts.
                flags[n] = "POSITIVE"
                known_positive += 1
        r["plant_flags"] = flags
        r["_all_flagged"] = bool(relevant_names) and known_bad == len(relevant_names)
        r["_known_positive"] = known_positive
        r["_known_bad"] = known_bad
        filtered_results.append(r)
    results = filtered_results

    # Card colors come only from per-plant verdicts (aggregated over every explored
    # article, see turso_db.aggregate_plant_verdict) and toxicity keywords. The
    # per-article pub_resume.verdict is not used: it lumps "no effect" with "negative".
    for r in results:
        known_positive = r.pop("_known_positive", 0)
        known_bad = r.pop("_known_bad", 0)
        keyword_negative = r.pop("keyword_negative", False)
        r["has_negative"] = keyword_negative or r.pop("_all_flagged", False)

        # Which red badge to show: "none" (no effect shown) only when every flagged
        # plant is NONE and no toxicity keyword fired; anything else is "negative".
        flag_values = {v for v in r["plant_flags"].values() if v != "POSITIVE"}
        if not r["has_negative"]:
            r["negative_kind"] = None
        elif not keyword_negative and flag_values == {"NONE"}:
            r["negative_kind"] = "none"
        else:
            r["negative_kind"] = "negative"

        if r["has_negative"]:
            r["status_color"] = "red"
        elif known_bad > 0 and known_positive > 0:
            r["status_color"] = "yellow"
        elif known_positive > 0:
            r["status_color"] = "green"
        else:
            r["status_color"] = None

    # Each article's own verdicts, so the UI can tint it separately from the card
    # (which shows the aggregate: a negative article wins, then a positive one).
    try:
        article_verdicts = await get_article_verdicts_for_condition(
            condition, [s["pmid"] for r in results for s in r["top_studies"]]
        )
    except Exception as e:
        print(f"[turso] article verdict read failed: {type(e).__name__}: {e}")
        article_verdicts = {}
    for r in results:
        names = [n.strip() for n in r["plant"].split(",") if n.strip()]
        for s in r["top_studies"]:
            per_plant = article_verdicts.get(str(s["pmid"]), {})
            s["plant_verdicts"] = {
                n: _VERDICT_WORDS[per_plant[n.lower()]] for n in names if n.lower() in per_plant
            }

    return {"condition": condition, "search_query": search_query, "results": results}


@router.get("/explore_stream")
async def explore_stream(
    pmid: str = Query(..., min_length=1),
    plant: Optional[str] = Query(None, min_length=1),
    condition: Optional[str] = Query(None, min_length=1),
    request: Request = None,
    _: None = Depends(require_human),
):
    user_id = await get_ip_user_id(request)

    raw_plant = (plant or "").strip()
    raw_condition = (condition or "").strip()
    parts_pl = [p.strip() for p in raw_plant.split(",") if p.strip()]
    pub_id = _pub_cache_id(pmid, raw_plant, raw_condition)

    # 1) Turso cache — checked BEFORE any quota enforcement so cached summaries
    #    are always served even when the user's daily quota is exhausted.
    try:
        cached = await get_resume_by_pub_id(pub_id)
    except Exception as e:
        print(f"[turso] cache read failed: {type(e).__name__}: {e}")
        cached = None

    if cached:
        cached_text, cached_verdict = cached
        try:
            await increment_searched(pub_id)
        except Exception:
            pass

        async def gen_cached():
            yield cached_text
            verdict_label = "NEGATIVE" if cached_verdict == 1 else "POSITIVE"
            yield f"\n__VERDICT:{verdict_label}__"

            # Per-plant status from the aggregated verdict table (all articles), the
            # same values /recommendations colors cards with on the next search.
            if parts_pl and raw_condition:
                try:
                    verdict_map = await get_plant_verdicts_for_condition(raw_condition)
                except Exception:
                    verdict_map = {}
                for p in parts_pl:
                    status = _VERDICT_WORDS.get(verdict_map.get(p.lower()))
                    if status:  # plants never verified get no status
                        yield f"\n__PLANT_STATUS:{p}={status}__"
                try:
                    own = (await get_article_verdicts_for_condition(raw_condition, [pmid])).get(pmid, {})
                except Exception:
                    own = {}
                for p in parts_pl:
                    status = _VERDICT_WORDS.get(own.get(p.lower()))
                    if status:
                        yield f"\n__ARTICLE_STATUS:{p}={status}__"

        return StreamingResponse(gen_cached(), media_type="text/plain")

    # Cache miss — LLM call required: enforce quotas now
    await enforce_quota(user_id, add_turso_ops=1)
    await enforce_global_quota(add_explore=1)
    await enforce_quota(user_id, add_explore=1, add_turso_ops=1)

    # 2) efetch + LLM stream
    async with httpx.AsyncClient(
        timeout=_LLM_STREAM_TIMEOUT,
        limits=_LIMITS,
        transport=_TRANSPORT,
        trust_env=False,
    ) as http:
        arts = await efetch(http, [pmid])

    if not arts:
        async def gen_empty():
            yield "No abstract found.\n"
        return StreamingResponse(gen_empty(), media_type="text/plain")

    a = arts[0]
    doc = {
        "pmid": pmid,
        "title": a.get("title", ""),
        "abstract": a.get("abstract", ""),
        "journal": a.get("journal", ""),
        "year": a.get("year", ""),
    }

    chunks = _make_corpus(doc)
    if not chunks:
        async def gen_no_abs():
            yield "No abstract text available.\n"
        return StreamingResponse(gen_no_abs(), media_type="text/plain")

    # Build context and token estimate
    max_chars = 6000
    parts: List[str] = []
    if doc["title"]:
        parts.append(f"TITLE: {doc['title']}")
    abs_chunks = [c["text"] for c in chunks if c["id"].startswith("abs_")]
    for ch in abs_chunks[:6]:
        parts.append(ch)
    context = "\n".join(parts)[:max_chars]

    # charge HF tokens estimate once before streaming
    est_hf = _estimate_tokens(context) + 300  # output cap
    await enforce_global_quota(add_hf_tokens=est_hf)
    await enforce_quota(user_id, add_hf_tokens=est_hf, add_turso_ops=1)

    if len(parts_pl) == 1:
        plant_for_prompt = parts_pl[0]
    elif len(parts_pl) == 2:
        plant_for_prompt = " and ".join(parts_pl)
    elif len(parts_pl) > 2:
        plant_for_prompt = ", ".join(parts_pl[:-1]) + " and " + parts_pl[-1]
    else:
        plant_for_prompt = "all plants mentioned in the CONTEXT"

    condition_for_prompt = raw_condition or "the condition being researched in this search"

    _SYSTEM = (
        "You are a health science communicator explaining a scientific article to someone with "
        "no medical or scientific background — think of a curious adult reading this on their phone.\n"
        "\n"
        "RULES:\n"
        "1. Write at a general-public reading level: short sentences, common everyday words.\n"
        "2. If you must use a technical or medical term, immediately explain it in plain words right after (e.g. "
        "\"anti-inflammatory (it reduces swelling)\").\n"
        "3. Avoid statistical jargon — translate numbers into plain terms (e.g. \"improved in about 1 out of 3 "
        "people\" rather than \"p<0.05\" or raw odds ratios).\n"
        "4. Do NOT copy article identifiers, DOIs, or numeric codes.\n"
        "5. Be factual and neutral — do not overstate preliminary or observational findings.\n"
        "6. This is information only, not medical advice.\n"
        "7. Never assume a plant was used as a treatment just because its name appears somewhere in the "
        "CONTEXT (e.g. inside an animal strain name, a product code, a place or person's name, an unrelated "
        "compound). Only describe a treatment effect for a plant if the CONTEXT explicitly states that the "
        "plant, its extract, or a preparation of it was administered, tested or applied. If it wasn't, say so "
        "plainly instead of inferring or guessing that it might have been.\n"
    )

    _BASE_TMPL = (
        "Study: {title} — {year} / {journal}\n"
        "Health condition being researched: {condition}\n"
        "Plant/supplement being evaluated: {plant}\n\n"
        "CONTEXT:\n{context}\n\n"
        "FIRST, before writing anything: for each plant listed above, check whether the CONTEXT explicitly "
        "states that the plant itself (its extract, preparation, or the plant material) was administered, "
        "tested, or applied as part of the study. If a plant's name only appears inside something unrelated "
        "(an animal strain name, a product/study code, a place or person's name, an unrelated chemical), "
        "treat it as IRRELEVANT — do not invent or assume a formula, extract or treatment containing it.\n\n"
        "Write ONE paragraph of 4–6 short sentences, in plain language for a general audience, that:\n"
        "- States what the study looked at and how (describe the study type in plain terms, e.g. "
        "\"a small trial\", \"a review that combined several studies\").\n"
        "- Explains specifically how {plant} affects {condition} in this study — what changed, and why, in "
        "everyday terms (not just \"the condition\" — name {condition} directly). Only if the check above "
        "confirmed the plant was actually used — otherwise, briefly say what its name actually refers to "
        "instead.\n"
        "{multi_plant_rule}"
        "- Gives the size of the effect in everyday terms if the CONTEXT provides numbers (e.g. dose, how many "
        "people improved).\n"
        "- Mentions any limitations or caveats from the CONTEXT, explained simply.\n\n"
        "Return ONLY the paragraph, with no title, no bullet points, and no disclaimer.\n\n"
    )

    if len(parts_pl) > 1:
        multi_plant_rule = (
            "- More than one plant is listed above ({plant_list}) — address EACH one by name and say "
            "plainly whether the CONTEXT supports an effect for THAT specific plant on {condition}, rather "
            "than treating them as a single combined thing.\n"
        ).format(plant_list=", ".join(parts_pl), condition=condition_for_prompt)
    else:
        multi_plant_rule = ""

    user_content = _BASE_TMPL.format(
        title=doc["title"],
        year=doc["year"],
        journal=doc["journal"],
        context=context,
        plant=plant_for_prompt,
        condition=condition_for_prompt,
        multi_plant_rule=multi_plant_rule,
    )

    if parts_pl:
        verdict_lines = "\n".join(f"PLANT_VERDICT: {p}=<VERDICT>" for p in parts_pl)
        user_content += (
            "Then, on separate lines after the paragraph, output exactly one verdict line for EACH plant "
            "listed below, in this exact format (replace <VERDICT> with one of POSITIVE, NEGATIVE, NONE or "
            "IRRELEVANT — do not add anything else on these lines):\n"
            f"{verdict_lines}\n\n"
            f"- POSITIVE: the CONTEXT shows this plant has a helpful/therapeutic effect on {condition_for_prompt}.\n"
            f"- NEGATIVE: the CONTEXT shows this plant has an adverse, harmful or contraindicated effect on "
            f"{condition_for_prompt}, or {condition_for_prompt} appears only as a side effect of it.\n"
            f"- NONE: the CONTEXT does not show a meaningful effect of this plant on {condition_for_prompt}.\n"
            "- IRRELEVANT: the plant's name does not actually refer to the plant in this CONTEXT at all — e.g. "
            "it is part of an unrelated proper noun (an animal strain name such as \"Cinnamon/Nagoya mice\", a "
            "place, a person's name, an unrelated compound). Use IRRELEVANT whenever the CONTEXT does not "
            "explicitly state the plant itself was administered/tested — never guess or assume a formula, "
            "extract, or treatment contains it just because the name appears nearby. If you use IRRELEVANT for "
            "a plant, the paragraph must explain what the name actually refers to instead of describing a "
            "treatment effect for it."
        )
    else:
        user_content += (
            "Then, on the very last line, write exactly one of:\n"
            f"VERDICT:NEGATIVE  (if the treatment has an adverse, harmful or contraindicated effect on "
            f"{condition_for_prompt}, or if {condition_for_prompt} appears only as a side effect / adverse "
            "event of the treatment)\n"
            "VERDICT:POSITIVE  (otherwise)"
        )

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user_content},
    ]

    async def event_generator():
        buf_parts: List[str] = []
        pending = ""  # tail of the raw stream not yet confirmed safe to show
        try:
            async for chunk in _llm_chat_stream(messages, max_tokens=320, temperature=0.0):
                buf_parts.append(chunk)
                pending += chunk

                # Hold back marker lines (PLANT_VERDICT:/VERDICT:) so they never
                # reach the visible output — only flush text once a full line is
                # confirmed to not be one of them.
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    if not _is_marker_line(line):
                        yield line + "\n"

                if pending and _pending_is_safe_to_flush(pending):
                    yield pending
                    pending = ""
        except Exception as e:
            err = f"\n[ERROR] LLM call failed: {type(e).__name__}: {e}\n"
            print(err)
            traceback.print_exc()
            yield err
            return

        if pending and not _is_marker_line(pending):
            yield pending

        full_resume = "".join(buf_parts).strip()

        import re as _re

        plant_verdicts: Dict[str, str] = {}
        clean_resume = full_resume

        if parts_pl:
            # Multi/single-plant path: one PLANT_VERDICT line per named plant.
            for m in _re.finditer(
                r"PLANT_VERDICT:\s*(.+?)\s*=\s*(POSITIVE|NEGATIVE|NONE|IRRELEVANT)\b",
                full_resume,
                flags=_re.IGNORECASE,
            ):
                plant_verdicts[m.group(1).strip().lower()] = m.group(2).upper()
            clean_resume = _re.sub(
                r"\n?PLANT_VERDICT:.*", "", full_resume, flags=_re.IGNORECASE
            ).strip()

            parsed_words = [plant_verdicts.get(p.lower()) for p in parts_pl]
            known_words = [w for w in parsed_words if w]
            # Negative overall only if every plant we could parse came back
            # NEGATIVE/NONE/IRRELEVANT — i.e. none of them show a positive effect.
            verdict = "NEGATIVE" if known_words and all(w in ("NEGATIVE", "NONE", "IRRELEVANT") for w in known_words) else "POSITIVE"
        else:
            # Legacy path (no plant context supplied): single VERDICT line.
            verdict = "POSITIVE"
            verdict_match = _re.search(r"\nVERDICT:(NEGATIVE|POSITIVE)", full_resume)
            if verdict_match:
                verdict = verdict_match.group(1)
                clean_resume = full_resume[: verdict_match.start()].strip()

        verdict_int = 1 if verdict == "NEGATIVE" else 0
        yield f"\n__VERDICT:{verdict}__"

        verdict_code = {word: code for code, word in _VERDICT_WORDS.items()}

        # Store this article's verdict per plant, then report each plant's verdict
        # aggregated over all its articles — what the next search will color with.
        verdict_map: Dict[str, int] = {}
        if raw_condition:
            for p in parts_pl:
                word = plant_verdicts.get(p.lower())
                if not word:
                    continue
                try:
                    await upsert_plant_article_verdict(raw_condition, p, pmid, verdict_code[word])
                except Exception as e:
                    print(f"[turso] plant verdict upsert failed: {type(e).__name__}: {e}")
            try:
                verdict_map = await get_plant_verdicts_for_condition(raw_condition)
            except Exception as e:
                print(f"[turso] plant verdict read failed: {type(e).__name__}: {e}")

        for p in parts_pl:
            status = _VERDICT_WORDS.get(verdict_map.get(p.lower())) or plant_verdicts.get(p.lower())
            if status:
                yield f"\n__PLANT_STATUS:{p}={status}__"
        # This article's own verdicts (PLANT_STATUS above is the aggregate over all articles)
        for p in parts_pl:
            status = plant_verdicts.get(p.lower())
            if status:
                yield f"\n__ARTICLE_STATUS:{p}={status}__"

        if clean_resume:
            try:
                await insert_resume(pub_id, clean_resume, verdict_int)
            except Exception as e:
                print(f"[turso] insert failed: {type(e).__name__}: {e}")

    return StreamingResponse(event_generator(), media_type="text/plain")