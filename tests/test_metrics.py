"""Test della suite di metriche."""

import pytest

from hvdc.config import CATEGORIES
from hvdc.eval.metrics import (
    PRF, Evaluation, aggregate, annotated_categories, bootstrap_ci, consistency, dream_counts,
    evaluate, relaxed_score,
)


def codes(**kw):
    """Costruisce un oggetto di codici completo, con le categorie non citate vuote."""
    return {c: kw.get(c, []) for c in CATEGORIES}


# --- primitive --------------------------------------------------------------

def test_prf_basic():
    m = PRF().add(["a", "b"], ["b", "c"])
    assert (m.tp, m.fp, m.fn) == (1, 1, 1)
    assert m.f1 == pytest.approx(0.5)


def test_multiset_semantics():
    """I codici ripetuti sono istanze distinte: 3 personaggi uguali non sono 1."""
    m = PRF().add(["1MKA", "1MKA", "1MKA"], ["1MKA"])
    assert (m.tp, m.fp, m.fn) == (1, 0, 2)
    assert m.recall == pytest.approx(1 / 3)


def test_empty_gold_and_empty_prediction_contribute_nothing():
    """Il cuore della scelta corpus-level: il silenzio corretto non da' punti."""
    m = PRF().add([], [])
    assert (m.tp, m.fp, m.fn) == (0, 0, 0)
    assert m.support == 0


def test_prediction_without_gold_is_false_positive():
    m = PRF().add([], ["1MKA"])
    assert (m.tp, m.fp, m.fn) == (0, 1, 0)
    assert m.precision == 0.0


# --- scope di annotazione ---------------------------------------------------

def test_annotated_categories():
    assert len(annotated_categories(is_9_cat=False)) == 13
    nine = annotated_categories(is_9_cat=True)
    assert len(nine) == 9
    assert not {"mod", "obj", "act", "set"} & set(nine)


def test_unannotated_categories_are_not_scored():
    """Su un sogno 9-cat, SET non deve produrre ne' falsi positivi ne' falsi negativi."""
    ev = Evaluation()
    ev.add_dream(codes(char=["1MKA"]), codes(char=["1MKA"], set=["IF"]), is_9_cat=True)
    assert ev.per_category["set"].n_dreams == 0
    assert ev.per_category["set"].fp == 0


# --- macro F1 ---------------------------------------------------------------

def test_macro_f1_is_corpus_level():
    """Due sogni: CHAR sempre giusto, SEX presente e sbagliato una volta sola.

    Corpus-level, SEX vale 0 e CHAR 1, quindi la media sulle due categorie
    valutate e' 0.5. Nella forma per-sogno il primo sogno avrebbe SEX vuoto-vuoto
    = 1.0 e la media risulterebbe 0.75.
    """
    ev = Evaluation()
    ev.add_dream(codes(char=["1MKA"]), codes(char=["1MKA"]), is_9_cat=True)
    ev.add_dream(codes(char=["1FKA"], sex=["3>|1MKA|D"]),
                 codes(char=["1FKA"], sex=["5>|1MKA|D"]), is_9_cat=True)
    assert ev.per_category["char"].f1 == pytest.approx(1.0)
    assert ev.per_category["sex"].f1 == pytest.approx(0.0)
    assert ev.macro_f1 == pytest.approx(0.5)


def test_macro_f1_ignores_categories_never_seen():
    ev = evaluate([(codes(char=["1MKA"]), codes(char=["1MKA"]), True)])
    assert ev.macro_f1 == pytest.approx(1.0)


# --- exact match ------------------------------------------------------------

def test_exact_match():
    ev = Evaluation()
    ev.add_dream(codes(char=["1MKA"]), codes(char=["1MKA"]), True)
    ev.add_dream(codes(char=["1MKA"]), codes(char=["1FKA"]), True)
    assert ev.exact_match == pytest.approx(0.5)


def test_exact_match_respects_multiplicity():
    ev = Evaluation()
    ev.add_dream(codes(char=["1MKA", "1MKA"]), codes(char=["1MKA"]), True)
    assert ev.exact_match == 0.0


# --- metriche strutturali ---------------------------------------------------

def test_structural_gives_partial_credit():
    """1MKA contro 1MFA: tre slot su quattro corretti."""
    ev = Evaluation()
    ev.add_dream(codes(char=["1MFA"]), codes(char=["1MKA"]), True)
    assert ev.per_category["char"].f1 == 0.0
    s = ev.structural["char"]
    assert s["count"].f1 == pytest.approx(1.0)
    assert s["gender"].f1 == pytest.approx(1.0)
    assert s["age"].f1 == pytest.approx(1.0)
    assert s["identity"].f1 == 0.0
    assert ev.structural_macro("char") == pytest.approx(0.75)


def test_unparsable_prediction_counts_as_error_at_component_level():
    """Un codice malformato non deve sparire dalle metriche strutturali."""
    ev = Evaluation()
    ev.add_dream(codes(char=["1MKA"]), codes(char=["1MK A"]), True)
    assert ev.structural["char"]["gender"].fp == 1
    assert ev.parse_rate == 0.0


def test_interaction_symbol_is_scored():
    """Un formatter che emette sempre '>' deve essere penalizzato qui."""
    ev = Evaluation()
    ev.add_dream(codes(agg=["3=|1MKA|D"]), codes(agg=["3>|1MKA|D"]), True)
    s = ev.structural["agg"]
    assert s["subclass"].f1 == pytest.approx(1.0)
    assert s["initiator"].f1 == pytest.approx(1.0)
    assert s["symbol"].f1 == 0.0


def test_object_family_credits_the_right_kind_of_object():
    """AR contro AV: tutti e due edifici, classe sbagliata."""
    ev = Evaluation()
    ev.add_dream(codes(obj=["AR"]), codes(obj=["AV"]), False)
    s = ev.structural["obj"]
    assert s["family"].f1 == pytest.approx(1.0)
    assert s["class"].f1 == 0.0


def test_object_family_does_not_group_by_first_letter():
    """CL (vestiti) e CM (comunicazione) non sono la stessa famiglia."""
    ev = Evaluation()
    ev.add_dream(codes(obj=["CL"]), codes(obj=["CM"]), False)
    assert ev.structural["obj"]["family"].f1 == 0.0


def test_object_relaxed_score_unchanged_by_the_family():
    """La F1 rilassata degli oggetti resta esatta: la famiglia sta solo nelle strutturali."""
    assert relaxed_score("obj", ["AR"], ["AV"]) == 0.0


# --- credito parziale -------------------------------------------------------

def test_relaxed_gives_partial_credit():
    """1MFA contro 1MKA: tre componenti su quattro."""
    assert relaxed_score("char", ["1MFA"], ["1MKA"]) == pytest.approx(0.75)


def test_relaxed_matching_is_deterministic():
    """Il matching ottimale non dipende dall'ordine di iterazione degli insiemi."""
    gold = ["1MKA", "1FKA", "2JUA"]
    pred = ["1FKA", "2JUA", "1MKA"]
    assert len({relaxed_score("char", gold, pred) for _ in range(20)}) == 1


def test_relaxed_never_below_exact():
    """Il credito parziale non puo' penalizzare rispetto al match esatto."""
    ev = Evaluation()
    ev.add_dream(codes(succ=["D+2FDA"]), codes(succ=["D"]), True)
    ev.add_dream(codes(char=["1MFA"]), codes(char=["1MKA"]), True)
    for cat in ("succ", "char"):
        assert ev.relaxed_f1(cat) >= ev.per_category[cat].f1


def test_relaxed_partial_credit_on_joint_actors():
    """succ/gf/fail: credito per aver individuato parte degli attori."""
    assert relaxed_score("succ", ["D+2FDA"], ["D"]) == pytest.approx(0.5)


# --- coerenza interna -------------------------------------------------------

def test_consistency_all_valid():
    valid, total = consistency(codes(char=["1MKA"], emot=["AP|D"], agg=["3>|1MKA|D"]))
    assert (valid, total) == (3, 3)


def test_consistency_detects_missing_character():
    """1FKA non e' nella lista CHAR: violazione di dipendenza."""
    valid, total = consistency(codes(char=["1MKA"], emot=["AP|1FKA"]))
    assert (valid, total) == (0, 1)


def test_dreamer_and_unknown_are_always_valid():
    valid, total = consistency(codes(char=[], emot=["AP|D"], agg=["3>|Q|D"]))
    assert valid == total == 3


def test_hcs_clean_rate():
    ev = Evaluation()
    ev.add_dream(codes(), codes(char=["1MKA"], emot=["AP|1MKA"]), True)
    ev.add_dream(codes(), codes(char=["1MKA"], emot=["AP|1FKA"]), True)
    assert ev.hcs_clean_rate == pytest.approx(0.5)
    assert ev.hcs == pytest.approx(0.5)


# --- casi limite ------------------------------------------------------------

def test_empty_prediction_everywhere():
    ev = evaluate([(codes(char=["1MKA"]), codes(), True)])
    assert ev.macro_f1 == 0.0
    assert ev.per_category["char"].recall == 0.0
    assert ev.hcs == 1.0  # nessun riferimento, nessuna violazione


def test_empty_gold_everywhere():
    ev = evaluate([(codes(), codes(char=["1MKA"]), True)])
    assert ev.per_category["char"].precision == 0.0
    assert ev.exact_match == 0.0


# --- incertezza -------------------------------------------------------------

def test_dream_counts_skips_unannotated_categories():
    c = dream_counts(codes(char=["1MKA"]), codes(char=["1MKA"], set=["IF"]), is_9_cat=True)
    assert "set" not in c["cats"]
    assert c["cats"]["char"] == (1, 0, 0)


def test_aggregate_matches_the_full_evaluation():
    """I conteggi precalcolati devono dare gli stessi numeri del percorso completo."""
    pairs = [
        (codes(char=["1MKA"], emot=["AP|D"]), codes(char=["1MKA"]), True),
        (codes(char=["1FKA"]), codes(char=["1FKA"], emot=["HA|D"]), True),
    ]
    ev = evaluate(pairs)
    agg = aggregate([dream_counts(*p) for p in pairs])
    assert agg["macro_f1"] == pytest.approx(ev.macro_f1)
    assert agg["micro_f1"] == pytest.approx(ev.overall.f1)
    assert agg["exact_match"] == pytest.approx(ev.exact_match)


def test_bootstrap_interval_contains_the_point_estimate():
    counts = [dream_counts(codes(char=["1MKA"]),
                           codes(char=["1MKA"] if i % 4 else ["1FKA"]), True)
              for i in range(200)]
    v, lo, hi = bootstrap_ci(counts, lambda a: a["macro_f1"], n_resamples=200)
    assert lo <= v <= hi


def test_bootstrap_is_reproducible():
    counts = [dream_counts(codes(char=["1MKA"]),
                           codes(char=["1MKA"] if i % 3 else ["1FKA"]), True)
              for i in range(100)]
    a = bootstrap_ci(counts, lambda x: x["macro_f1"], n_resamples=100, seed=7)
    b = bootstrap_ci(counts, lambda x: x["macro_f1"], n_resamples=100, seed=7)
    assert a == b


def test_smaller_samples_give_wider_intervals():
    """L'ampiezza dell'intervallo deve riflettere il numero di sogni: e' il motivo
    per cui l'augmentation non puo' comprare potenza statistica."""
    def width(n):
        counts = [dream_counts(codes(sex=["3>|1MKA|D"]),
                               codes(sex=["3>|1MKA|D"] if i % 2 else ["5>|1MKA|D"]), True)
                  for i in range(n)]
        _, lo, hi = bootstrap_ci(counts, lambda a: a["macro_f1"], n_resamples=300)
        return hi - lo
    assert width(20) > width(200)


# --- metriche pre-registrate il 2026-10-31 ------------------------------------

def test_accordo_perfetto_e_f1_su_due_meno_f1():
    """L'esempio di Domhoff: 48 accordi, 3 + 1 disaccordi, 0.92."""
    m = PRF(tp=48, fp=1, fn=3)
    assert m.agreement == pytest.approx(48 / 52)
    assert m.agreement == pytest.approx(m.f1 / (2 - m.f1))


def test_presenza_giusta_anche_con_il_codice_sbagliato():
    """Un'aggressione al posto di un'altra: F1 zero, presenza giusta."""
    ev = Evaluation()
    ev.add_dream(codes(agg=["7>|1MKA|D"]), codes(agg=["6>|1MKA|D"]), True)
    assert ev.per_category["agg"].f1 == 0.0
    assert ev.presence["agg"].f1 == 1.0
    ev.add_dream(codes(agg=["7>|1MKA|D"]), codes(), True)
    assert ev.presence["agg"].fn == 1
