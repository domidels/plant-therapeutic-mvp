import pytest

from app.services import medline


class FakeResponse:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        pass


def test_returns_full_summary(monkeypatch, fixture_bytes):
    calls = {}

    def fake_get(url, params, timeout):
        calls.update(url=url, params=params)
        return FakeResponse(fixture_bytes("medlineplus_sample.xml"))

    monkeypatch.setattr(medline.requests, "get", fake_get)
    summary = medline.get_medlineplus_fullsummary("asthma")

    assert summary == "<p>Asthma is a chronic disease.</p>"
    assert calls["params"]["term"] == "asthma"


@pytest.mark.parametrize("xml", [b"<nlmSearchResult><list num='0'/></nlmSearchResult>",
                                 b"<nlmSearchResult><document><content name='title'>x</content></document></nlmSearchResult>"])
def test_returns_none_when_no_summary(monkeypatch, xml):
    monkeypatch.setattr(medline.requests, "get", lambda *a, **k: FakeResponse(xml))
    assert medline.get_medlineplus_fullsummary("unknown") is None
