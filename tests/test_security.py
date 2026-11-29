"""Human-verification cookie and IP pseudonymisation."""
import time

from starlette.requests import Request

from app.api import routes


def make_request(headers=None, client=("203.0.113.9", 1234)):
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "headers": raw, "client": client})


class TestSignedCookie:
    def test_roundtrip(self):
        assert routes._verify_signed(routes._sign_payload("123")) == "123"

    def test_tampered_payload_is_rejected(self):
        signed = routes._sign_payload("123")
        assert routes._verify_signed("999" + signed[3:]) is None

    def test_garbage_is_rejected(self):
        assert routes._verify_signed("no-signature") is None

    def test_valid_cookie(self):
        assert routes._is_human_cookie_valid(routes._sign_payload(str(int(time.time()) + 60)))

    def test_expired_cookie(self):
        assert not routes._is_human_cookie_valid(routes._sign_payload(str(int(time.time()) - 1)))

    def test_non_numeric_payload(self):
        assert not routes._is_human_cookie_valid(routes._sign_payload("abc"))


class TestClientIdentity:
    def test_uses_first_forwarded_ip(self):
        req = make_request({"X-Forwarded-For": "198.51.100.1, 10.0.0.1"})
        assert routes._get_client_ip(req) == "198.51.100.1"

    def test_falls_back_to_socket_peer(self):
        assert routes._get_client_ip(make_request()) == "203.0.113.9"

    def test_ip_is_hashed_deterministically(self):
        h = routes._ip_to_id("198.51.100.1")
        assert h == routes._ip_to_id("198.51.100.1")
        assert len(h) == 64 and "198.51" not in h
        assert h != routes._ip_to_id("198.51.100.2")
