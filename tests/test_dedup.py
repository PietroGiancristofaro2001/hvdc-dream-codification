"""Test della deduplicazione silver/gold."""

import pandas as pd
import pytest

from hvdc.data.dedup import deduplicate, text_key
from hvdc.paths import GOLD_CSV, SILVER_CLEAN_CSV


# --- chiave di confronto ----------------------------------------------------

def test_key_ignores_case_punctuation_and_spacing():
    assert text_key("The dog, and I.") == text_key("the  dog and i")


def test_key_ignores_a_missing_space():
    """norms-m_0174 differisce tra i due export solo per uno spazio mancante."""
    assert text_key("the other boat something") == text_key("the other boatsomething")


def test_key_separates_different_dreams():
    assert text_key("I was flying") != text_key("I was falling")


# --- deduplicazione ---------------------------------------------------------

def _df(rows):
    return pd.DataFrame(rows, columns=["dream_id", "collection_name", "text"])


def test_matches_on_text_not_on_id():
    """I 250 sogni di Barb Sanders hanno id diversi nei due export."""
    gold = _df([("g1", "Barb Sanders: baseline", "I was flying over the sea.")])
    silver = _df([("s9", "Barb Sanders", "I was flying over the sea.")])
    clean, removed = deduplicate(gold, silver)
    assert clean.empty and list(removed["reason"]) == ["gold"]


def test_keeps_dreams_absent_from_gold():
    gold = _df([("g1", "c", "I was flying.")])
    silver = _df([("s1", "c", "I was flying."), ("s2", "c", "I was falling.")])
    clean, _ = deduplicate(gold, silver)
    assert list(clean["dream_id"]) == ["s2"]


def test_internal_duplicates_keep_one():
    gold = _df([("g1", "c", "unrelated")])
    silver = _df([("s1", "c", "same text"), ("s2", "c", "same text")])
    clean, removed = deduplicate(gold, silver)
    assert list(clean["dream_id"]) == ["s1"]
    assert list(removed["reason"]) == ["silver-interno"]


# --- invariante sul corpus reale --------------------------------------------

def test_silver_clean_does_not_intersect_gold():
    """L'invariante che protegge il pre-training: nessun sogno gold nel silver."""
    if not SILVER_CLEAN_CSV.exists():
        pytest.skip("silver_clean.csv assente: eseguire `python run.py data dedup`")

    gold = pd.read_csv(GOLD_CSV)
    clean = pd.read_csv(SILVER_CLEAN_CSV)
    shared = set(gold["text"].map(text_key)) & set(clean["text"].map(text_key))
    assert not shared, f"{len(shared)} sogni gold ancora presenti in silver_clean"
