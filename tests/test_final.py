"""Sessione 18: la pipeline della valutazione finale, senza aprire il test."""

import random

import numpy as np
import pytest

from hvdc.config import CATEGORIES
from hvdc.final import valuta as V


def _sogni(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        cats = {}
        for c in rng.sample(CATEGORIES, rng.randint(0, 6)):
            cats[c] = (rng.randint(0, 3), rng.randint(0, 2), rng.randint(0, 2))
        out.append({"cats": {c: v for c, v in cats.items() if any(v)}, "exact": False})
    return out


def _matrice(sogni):
    M = np.zeros((len(sogni), len(CATEGORIES), 3), dtype=np.int64)
    for i, s in enumerate(sogni):
        for c, v in s["cats"].items():
            M[i, CATEGORIES.index(c)] = v
    return M


def test_macro_f1_coincide_con_aggregate():
    from hvdc.eval.metrics import aggregate

    for seed in range(5):
        sogni = _sogni(40, seed)
        assert float(V.macro_f1(_matrice(sogni).sum(0))) == pytest.approx(aggregate(sogni)["macro_f1"])


def test_bootstrap_appaiato_stessi_sogni():
    W = V.pesi_bootstrap(30, b=50)
    assert W.shape == (50, 30) and (W.sum(1) == 30).all()
    m = _matrice(_sogni(30))[None]
    # un sistema contro se stesso: differenza zero in ogni ricampionamento
    assert np.allclose(V.distribuzione(m, W) - V.distribuzione(m, W), 0)


def test_media_dei_semi_non_il_migliore():
    a, b = _matrice(_sogni(30, 1)), _matrice(_sogni(30, 2))
    p = V.punteggi(np.stack([a, b]))
    assert p["media"] == pytest.approx(np.mean(p["per_seme"]))
    assert p["sd"] is not None


def test_il_test_resta_chiuso_senza_lo_sblocco(monkeypatch):
    """Dal 2026-11-09 il test e' aperto (`SBLOCCA_TEST = True`). La guardia resta:
    con la costante a False, ogni lettura del test nel modulo si ferma."""
    from hvdc.final import genera as G

    monkeypatch.setattr(V, "SBLOCCA_TEST", False)
    monkeypatch.setattr(G, "SBLOCCA_TEST", False)
    with pytest.raises(PermissionError):
        V.gold_fold("test")
    with pytest.raises(PermissionError):
        G.righe("test")


def test_confronti_solo_fra_sistemi_disponibili():
    c = V.confronti({"baseline", "gemma3_v1_tapt", "t5gemma2_v1_tapt"}, "t5gemma2_v1_tapt")
    etichette = [e for e, *_ in c]
    assert "RQ2: T5Gemma 2 − Gemma 3 (v1)" in etichette
    assert all(a in {"baseline", "gemma3_v1_tapt", "t5gemma2_v1_tapt"} for _, a, _ in c)


def test_holm_corregge_e_resta_monotono():
    """Holm: il p piu' piccolo per m, il successivo per m - 1, mai sotto il precedente."""
    assert V.holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert V.holm([0.5]) == [0.5]


def test_p_bootstrap_mai_zero():
    """Con mille ricampionamenti tutti positivi il p resta 2/1001, non zero."""
    assert V.p_bilaterale(np.ones(1000)) == pytest.approx(2 / 1001)
    assert V.p_bilaterale(np.array([-1.0, 1.0] * 500)) == 1.0


def test_accordo_perfetto_e_tp_su_tutto():
    """TP / (TP + FP + FN) per categoria, media dei semi."""
    m = np.zeros((1, 1, len(CATEGORIES), 3), dtype=np.int64)
    m[0, 0, 0] = (6, 2, 2)
    assert V.accordo_categorie(m)[0] == pytest.approx(0.6)
    assert np.isnan(V.accordo_categorie(m)[1])


def test_sd_delta_seme_per_seme():
    from hvdc.final import valuta as V

    p = {"a": {"per_seme": [0.5, 0.6, 0.7]}, "b": {"per_seme": [0.4, 0.4, 0.4]},
         "base": {"per_seme": [0.3]}}
    assert V.sd_delta(p, [("a", "b")]) == pytest.approx(0.1)
    # la baseline, un seme solo, vale per tutti i semi
    assert V.sd_delta(p, [("a", "base")]) == pytest.approx(0.1)
    assert V.sd_delta({"x": {"per_seme": [0.5]}, "y": {"per_seme": [0.4]}}, [("x", "y")]) is None


def test_vincolo_confronta_lo_stesso_seme_sugli_stessi_sogni(monkeypatch, tmp_path):
    """La sezione vincolata contro libera: un sistema vincolato identico al libero da'
    Δ zero, i non parsati si contano dai None, e senza file vincolati non c'e' sezione."""
    from hvdc.final import genera as G
    from hvdc.final import sistemi as S

    ids = [f"d{i}" for i in range(20)]
    m = _matrice(_sogni(20, 3))
    sistemi = {"gemma3_v1_tapt": np.stack([m, m])}
    libera, vinc = tmp_path / "l.json", tmp_path / "v.json"
    monkeypatch.setattr(S, "disponibili", lambda fold: {"gemma3_v1_tapt": {42: libera, 1000: libera}})
    monkeypatch.setattr(S, "carica", lambda f: {d: (None if f == vinc and d == "d0" else {}) for d in ids})
    monkeypatch.setattr(V, "matrice", lambda pred, gold, i: m)
    monkeypatch.setattr(G, "percorso_vincolato", lambda fold, s, seme: vinc)
    W = V.pesi_bootstrap(20, b=30)

    assert V.sezione_vincolo("dev", None, ids, sistemi, W) == []   # file vincolato assente
    vinc.write_text("[]")
    righe = [r for r in V.sezione_vincolo("dev", None, ids, sistemi, W) if r.startswith("| gemma3")]
    assert len(righe) == 1
    celle = [c.strip() for c in righe[0].strip("|").split("|")]
    assert celle[3] == "+0.000" and celle[6] == "0/20" and celle[7] == "1/20"
