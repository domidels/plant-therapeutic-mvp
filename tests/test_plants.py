"""Plant entity extraction: lexical matching, disambiguation and context filtering."""
import pytest

from app.services.plants_v2 import (
    _filter_nested_plants,
    _split_clauses,
    find_plants_in_text,
    norm,
    token_regex,
)
import regex as re


def detect(text, plant_db):
    plants, _negative = find_plants_in_text(text, plant_db)
    return plants


class TestNormalisation:
    def test_norm_casefolds_strips_accents_and_collapses_spaces(self):
        assert norm("  Échinacée   PURPUREA ") == "echinacee purpurea"

    def test_norm_unifies_typographic_quotes_and_dashes(self):
        assert norm("St John’s wort – extract") == "st john's wort - extract"

    def test_norm_handles_none(self):
        assert norm(None) == ""

    @pytest.mark.parametrize("text", ["mentha piperita", "mentha-piperita", "Mentha  piperita", "mentha_piperita"])
    def test_token_regex_tolerates_separators(self, text):
        assert re.search(token_regex("mentha piperita"), text, flags=re.IGNORECASE)

    def test_token_regex_rejects_substrings(self):
        pattern = token_regex("sage")
        assert not re.search(pattern, "massage therapy")
        assert not re.search(pattern, "dosage")


class TestLexicalDetection:
    def test_common_name(self, plant_db):
        assert detect("Ginger reduced nausea in pregnant women.", plant_db) == ["ginger"]

    def test_latin_binomial_maps_to_canonical(self, plant_db):
        assert detect("Zingiber officinale was given for 4 weeks.", plant_db) == ["ginger"]

    def test_ambiguous_alias_without_context_is_ignored(self, plant_db):
        assert "sage" not in detect("A sage approach to chronic pain management.", plant_db)

    def test_ambiguous_alias_with_context_is_accepted(self, plant_db):
        assert "sage" in detect("Sage leaf extract improved memory scores.", plant_db)

    def test_binomial_resolves_ambiguous_plant(self, plant_db):
        assert "sage" in detect("Salvia officinalis improved memory scores.", plant_db)

    def test_nested_names_keep_the_longest(self, plant_db):
        found = detect("Ginger lily rhizome extract was evaluated.", plant_db)
        assert "ginger lily" in found
        assert "ginger" not in found

    def test_no_duplicates_when_several_aliases_match(self, plant_db):
        found = detect("Turmeric (Curcuma longa) and curcumin were compared.", plant_db)
        assert found.count("turmeric") == 1

    def test_empty_text(self, plant_db):
        assert find_plants_in_text("", plant_db) == ([], [])


class TestContextFiltering:
    def test_toxicity_is_flagged_negative_but_kept(self, plant_db):
        plants, negative = find_plants_in_text("Hepatotoxicity was reported after turmeric supplements.", plant_db)
        assert "turmeric" in plants
        assert negative == ["turmeric"]

    def test_negated_toxicity_is_not_flagged(self, plant_db):
        _, negative = find_plants_in_text("No hepatotoxicity was observed with turmeric.", plant_db)
        assert negative == []

    def test_plant_as_allergen_is_excluded(self, plant_db):
        plants, _ = find_plants_in_text("A case of contact dermatitis caused by lavender oil.", plant_db)
        assert "lavender" not in plants

    def test_plant_treating_allergic_condition_is_kept(self, plant_db):
        plants, _ = find_plants_in_text("Ginger extract reduced symptoms of allergic rhinitis.", plant_db)
        assert "ginger" in plants

    def test_control_group_plant_is_excluded(self, plant_db):
        text = "Patients received lavender oil. The control group received chamomile tea."
        plants, _ = find_plants_in_text(text, plant_db)
        assert plants == ["lavender"]

    def test_randomised_arms_with_placebo_are_not_controls(self, plant_db):
        text = "Participants were randomly allocated to three groups: ginger, lavender or placebo."
        plants, _ = find_plants_in_text(text, plant_db)
        assert set(plants) == {"ginger", "lavender"}


def test_split_clauses_on_contrast_connectors():
    clauses = _split_clauses("While ginger helped, peppermint did not. Garlic worked but onion failed.")
    assert clauses == ["while ginger helped", "peppermint did not.", "garlic worked", "but onion failed."]


def test_filter_nested_plants_keeps_input_order():
    assert _filter_nested_plants(["tea", "green tea", "ginger"]) == ["green tea", "ginger"]
