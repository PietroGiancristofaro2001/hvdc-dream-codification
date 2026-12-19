"""Test della grammatica dei codici HVdC."""

import json

import pandas as pd
import pytest

from hvdc.config import CATEGORIES
from hvdc.eval.codes import parse, parse_character, referenced_characters, split_actor
from hvdc.paths import GOLD_CSV


# --- personaggi -------------------------------------------------------------

def test_character_slots():
    p = parse_character("1MKA")
    assert (p["count"], p["gender"], p["identity"], p["age"]) == ("1", "M", "K", "A")


@pytest.mark.parametrize("code,special", [("1ANI", "ANI"), ("2ANI", "ANI"), ("1CZZ", "CZZ"), ("2CCZ", "CCZ")])
def test_animals_and_creatures_have_no_slots(code, special):
    """1ANI non e' genere A, identita' N, eta' I: il suffisso e' indivisibile."""
    p = parse_character(code)
    assert p["special"] == special
    assert p["gender"] is p["identity"] is p["age"] is None


def test_dreamer_is_not_a_character():
    assert not parse("char", "D").valid
    assert not parse("char", "Q").valid


@pytest.mark.parametrize("bad", ["1XKA", "1MK", "1MKAA", "ANI", "9MKA", ""])
def test_invalid_characters(bad):
    assert not parse("char", bad).valid


# --- interazioni ------------------------------------------------------------

def test_interaction_components():
    c = parse("agg", "3>|1MKA|D")
    assert c.valid
    assert c.parts == {"subclass": "3", "symbol": ">", "initiator": "1MKA", "recipient": "D"}
    assert c.actors == ("1MKA", "D")


def test_self_directed_has_two_fields():
    c = parse("agg", "1*|D")
    assert c.valid and c.parts["recipient"] is None and c.parts["symbol"] == "*"


def test_symbols_are_preserved():
    for sym in ">R=":
        assert parse("fri", f"6{sym}|D|1MKA").component("symbol") == sym


def test_joint_actors_are_split():
    c = parse("agg", "4>|Q|D+2IUA")
    assert c.valid and set(c.actors) == {"Q", "D", "2IUA"}


@pytest.mark.parametrize("bad", ["3>|1MKA", "1>|D", "3X|1MKA|D", "9>|D|1MKA", "3>1MKA|D"])
def test_invalid_interactions(bad):
    """Un'interazione a due campi e' valida solo se auto-diretta."""
    assert not parse("agg", bad).valid


# --- attivita' --------------------------------------------------------------

def test_activity_non_interactive():
    c = parse("act", "M|D")
    assert c.valid and c.parts["recipient"] is None and c.parts["symbol"] is None


def test_activity_interactive_only_for_p_and_v():
    assert parse("act", "V>|1MKA|D").valid
    assert parse("act", "P=|D|1MKA").valid
    assert not parse("act", "M>|D|1MKA").valid   # movimento non e' interattivo
    assert not parse("act", "S>|D|1MKA").valid


# --- altre categorie --------------------------------------------------------

def test_simple_categories():
    assert parse("emot", "AP|D").parts == {"emotion": "AP", "character": "D"}
    assert parse("mf", "2|D").parts == {"subclass": "2", "character": "D"}
    assert parse("set", "IF").parts == {"location": "I", "familiarity": "F"}
    assert parse("set", "NS").valid
    assert parse("mod", "S+").parts == {"scale": "S", "polarity": "+"}
    assert parse("obj", "AR").valid
    assert parse("succ", "D+2FDA").actors == ("D", "2FDA")


def test_constructs_documented_but_absent_are_rejected():
    """Il manuale li prevede, il corpus non li contiene: fuori dallo spazio di output."""
    assert not parse("mod", "T").valid      # temporale senza polarita'
    assert not parse("mod", "N").valid      # negativo
    assert not parse("succ", "D(M)").valid  # conseguenza fra parentesi


# --- utilita' ---------------------------------------------------------------

def test_split_actor():
    assert split_actor("D+1MKA+Q") == ("D", "1MKA", "Q")
    assert split_actor(None) == ()


def test_referenced_characters_skips_char():
    parsed = {c: [] for c in CATEGORIES}
    parsed["char"] = [parse("char", "1MKA")]
    parsed["emot"] = [parse("emot", "AP|D")]
    assert referenced_characters(parsed) == [("emot", "D")]


# --- invariante sul corpus --------------------------------------------------

def test_grammar_covers_the_entire_gold_corpus():
    """Ogni codice del gold deve essere parsabile: se non lo e', la grammatica e' incompleta."""
    g = pd.read_csv(GOLD_CSV)
    bad = []
    for cat in CATEGORIES:
        for lst in g[cat].dropna().map(json.loads):
            bad += [(cat, x) for x in lst if not parse(cat, x).valid]
    assert not bad, f"{len(bad)} codici gold non parsabili, es. {bad[:5]}"
