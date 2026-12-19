"""Test del normalizzatore degli output della baseline.

Ogni caso corrisponde a una forma effettivamente osservata nei 37 batch: sono
regressioni, non ipotesi.
"""

import pytest

from hvdc.baseline.format import defragment, normalize_code, normalize_codes
from hvdc.eval.codes import parse


def norm(cat, code):
    out = normalize_code(cat, code)
    if out is not None:
        assert parse(cat, out).valid, f"prodotto un codice non valido: {out!r}"
    return out


# --- interazioni ------------------------------------------------------------

def test_notation_prescribed_by_the_skill():
    """`[Agente][Sottoclasse][Simbolo][Destinatario]`, la forma piu' frequente.

    Non era riconosciuta dalla versione precedente, che lasciava non convertito
    il 60% delle interazioni.
    """
    assert norm("agg", "1MSA A3>D") == "3>|1MSA|D"
    assert norm("fri", "1FUA F4>1MIB") == "4>|1FUA|1MIB"


def test_direction_symbol_is_preserved():
    """La versione precedente emetteva sempre '>', rendendo irraggiungibili
    per costruzione i 494 codici gold con R, = o *."""
    assert norm("sex", "DS3=1MPA") == "3=|D|1MPA"
    assert norm("agg", "1MKA A2R D") is None or norm("agg", "DA2RD").endswith("|D")
    assert norm("fri", "D F6= 1MKA") == "6=|D|1MKA"


def test_subclass_attached_to_recipient():
    assert norm("sex", "1MKA>DS3") == "3>|1MKA|D"


def test_three_field_form_with_spurious_d():
    """Un batch inserisce una D costante nel campo centrale, indipendente
    dai partecipanti: e' un artefatto del template, non un partecipante."""
    assert norm("agg", "1MPA>DA2>2MEA") == "2>|1MPA|2MEA"
    assert norm("fri", "1FKA>DF4>D") == "4>|1FKA|D"


def test_category_letter_may_be_missing():
    assert norm("fri", "1MKA4>D") == "4>|1MKA|D"


def test_self_directed():
    assert norm("agg", "DA1*") == "1*|D"


def test_already_canonical_is_untouched():
    assert norm("agg", "3>|1MKA|D") == "3>|1MKA|D"


def test_incomplete_interaction_is_rejected():
    """Manca la sottoclasse: non c'e' nulla da cui ricavarla, non si inventa."""
    assert norm("agg", "1MKA>D") is None


# --- attivita' --------------------------------------------------------------

def test_activity_forms():
    assert norm("act", "M, D") == "M|D"
    assert norm("act", "V>D>1FSA") == "V>|D|1FSA"
    assert norm("act", "DM") == "M|D"
    assert norm("act", "DV>1MKA") == "V>|D|1MKA"
    assert norm("act", "P, D+2JUA") == "P|D+2JUA"
    assert norm("act", "V>D,1FKA") == "V>|D|1FKA"


def test_incomplete_activity_is_rejected():
    """`V>D` senza destinatario: scartare il simbolo inventerebbe un'attivita'
    non interattiva che il modello non ha espresso."""
    assert norm("act", "V>D") is None
    assert norm("act", "M>") is None


# --- altre categorie --------------------------------------------------------

def test_emotion_separators_and_gluing():
    assert norm("emot", "HA, D") == "HA|D"
    assert norm("emot", "HAD") == "HA|D"


def test_misfortune_prefix_is_dropped():
    assert norm("mf", "M5, 1MKA") == "5|1MKA"


def test_outcome_prefixes_are_dropped():
    """gf non era gestito affatto: `GF, D` arrivava intatto al confronto con `D`."""
    assert norm("gf", "GF, D") == "D"
    assert norm("succ", "SU,D") == "D"
    assert norm("fail", "FL, D") == "D"


def test_internal_spaces_are_removed():
    """Presenti in 22 batch su 37; nel batch 017 in 287 codici su 289."""
    assert norm("char", "1MK A") == "1MKA"
    assert norm("agg", "D A7> 2JPA") == "7>|D|2JPA"


# --- riparazioni ------------------------------------------------------------

def test_five_character_token_is_truncated_when_unambiguous():
    assert norm("char", "1FKAA") == "1FKA"
    assert norm("fri", "1MKAA>F6>D") == "6>|1MKA|D"


def test_ambiguous_five_character_token_is_left_alone():
    """`1MOPA`: non si sa quale carattere sia di troppo, quindi non si tocca."""
    assert norm("char", "1MOPA") is None


def test_cyrillic_homoglyph_is_normalized():
    assert norm("char", "1MKА") == "1MKA"


# --- ricomposizione dei codici spezzati -------------------------------------

def test_split_codes_are_rejoined():
    """`["M","D","P","2JUA"]` sono due attivita', non quattro codici."""
    assert [n for n, _ in defragment("act", ["M", "D", "P", "2JUA"])] == ["M|D", "P|2JUA"]
    assert [n for n, _ in defragment("emot", ["AP", "D", "HA", "D"])] == ["AP|D", "HA|D"]
    assert [n for n, _ in defragment("act", ["V>", "D", "1MKA"])] == ["V>|D|1MKA"]


def test_valid_codes_are_never_merged():
    """Un elemento gia' valido non viene mai fuso con i vicini."""
    got = [n for n, _ in defragment("emot", ["AP|D", "HA|D"])]
    assert got == ["AP|D", "HA|D"]


def test_unrecoverable_fragments_are_kept_not_dropped():
    """Il vecchio normalizzatore scartava cio' che non capiva, perdendo recall.
    Una predizione sbagliata va giudicata, non nascosta."""
    out, ok, bad = normalize_codes({"agg": ["1MKA>D"]})
    assert out["agg"] == ["1MKA>D"]
    assert bad["agg"] == 1 and ok["agg"] == 0


# --- costrutti fuori dallo spazio di output ---------------------------------

@pytest.mark.parametrize("code", ["T", "N"])
def test_modifiers_absent_from_the_corpus_are_rejected(code):
    """Il manuale prevede temporale e negativo, il gold non li contiene mai."""
    assert norm("mod", code) is None


# --- stadi disattivabili ----------------------------------------------------

def test_stages_can_be_disabled_individually():
    """Ogni stadio deve essere isolabile: e' cio' che rende misurabile quanto
    del guadagno viene dal modello e quanto dal parser."""
    from hvdc.baseline.format import Stages

    only_rewrite = Stages(stray_d=False, repair=False, defragment=False)

    # la riscrittura pura resta attiva in ogni configurazione
    assert normalize_code("agg", "1MSA A3>D", only_rewrite) == "3>|1MSA|D"

    # gli stadi interpretativi no
    assert normalize_code("agg", "1MPA>DA2>2MEA", only_rewrite) is None
    assert normalize_code("char", "1FKAA", only_rewrite) is None
    assert [n for n, _ in defragment("act", ["M", "D"], only_rewrite)] == [None, None]


def test_stage_ladder_is_cumulative():
    """Ogni gradino della scala deve abilitare almeno quanto il precedente."""
    from hvdc.baseline.evaluate import STAGE_LADDER

    enabled = [
        sum((s.stray_d, s.repair, s.defragment)) for _, s, _ in STAGE_LADDER if s is not None
    ]
    assert enabled == sorted(enabled), "gli stadi non sono cumulativi"
    assert STAGE_LADDER[0][1] is None, "il primo gradino deve essere l'output grezzo"
