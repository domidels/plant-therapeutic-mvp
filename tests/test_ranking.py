import pytest

from app.services.ranking import score_article, summarize_for_patients


def article(**kw):
    return {"title": "", "abstract": "", "pubtype": "", "year": "", **kw}


@pytest.mark.parametrize(
    "stronger, weaker",
    [
        (article(pubtype="Meta-Analysis"), article(pubtype="Randomized Controlled Trial")),
        (article(title="A randomised trial"), article(title="A clinical trial")),
        (article(abstract="clinical trial"), article(abstract="cohort study")),
        (article(abstract="cohort study"), article(abstract="case report")),
    ],
)
def test_evidence_hierarchy(stronger, weaker):
    assert score_article(stronger) > score_article(weaker)


def test_recency_bump_only_after_2015():
    assert score_article(article(year="2010")) == 0
    assert score_article(article(year="2025")) == pytest.approx(2.0)


@pytest.mark.parametrize("year", ["", None, "n/a"])
def test_bad_year_does_not_crash(year):
    assert score_article(article(year=year)) == 0


def test_summary_without_articles():
    assert "No strong human evidence" in summarize_for_patients("ginger", [])


def test_summary_mentions_meta_analyses_and_rcts():
    arts = [article(pubtype="Meta-Analysis"), article(title="randomized trial")]
    text = summarize_for_patients("ginger", arts)
    assert "meta-analyses" in text and "randomized clinical trials" in text
