"""Data-quality checks on the curated plant dataset (run in CI on every change)."""
import csv

import pytest

from app.services.plants_v2 import norm
from tests.conftest import SEED_CSV

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def rows():
    with SEED_CSV.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["canonical", "aliases"]
        return list(reader)


def test_dataset_is_not_empty(rows):
    assert len(rows) >= 250


def test_canonical_names_are_present_and_unique(rows):
    names = [norm(r["canonical"]) for r in rows]
    assert all(names), "empty canonical name"
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f"duplicate canonical names: {sorted(dupes)}"


def test_aliases_are_clean(rows):
    for r in rows:
        for alias in (r["aliases"] or "").split(","):
            if alias:
                assert alias == alias.strip(), f"{r['canonical']!r}: alias with stray spaces {alias!r}"


def test_aliases_are_not_shorter_than_three_chars(rows):
    short = [(r["canonical"], a) for r in rows for a in (r["aliases"] or "").split(",") if a and len(norm(a)) < 3]
    assert not short, f"aliases too short to match safely: {short}"
