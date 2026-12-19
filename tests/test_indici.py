"""Gli indici del sognatore: formule di Domhoff, h di Cohen, lettura rispetto alle norme."""

import math

import pytest

from hvdc.eval import indici as I


def _sogno(**kw):
    return {c: kw.get(c, []) for c in ("char", "agg", "fri", "sex", "emot", "mf", "mod", "obj",
                                       "act", "set", "succ", "gf", "fail")}


def test_personaggi_e_rapporti():
    """Due maschi e una femmina, un animale; un'aggressione: A/C sul totale dei personaggi."""
    v = I.indici([(_sogno(char=["1MKA", "2MSA", "1FKA", "1ANI"], agg=["7>|1MSA|D"]), True)])
    assert v["maschi_pct"] == pytest.approx(2 / 3)
    assert v["animali_pct"] == pytest.approx(1 / 4)
    assert v["amici_pct"] == pytest.approx(2 / 3)
    assert v["gruppi_pct"] == pytest.approx(1 / 3)
    assert v["a_c"] == pytest.approx(1 / 4)
    assert v["aggr_fisica_pct"] == 1.0


def test_aggressore_conta_solo_le_dirette():
    """Reciproche e mutue non entrano in aggressore %, come nelle tabelle delle norme."""
    v = I.indici([(_sogno(char=["1MKA"], agg=["2>|D|1MKA", "2R|D|1MKA", "3>|1MKA|D"]), True)])
    assert v["aggressore_pct"] == pytest.approx(0.5)
    assert v["aggr_amic_pct"] == 1.0


def test_indici_senza_dati_restano_vuoti():
    """Nessuna emozione: l'indice non vale zero, non c'e'. Ambientazioni solo a 13 categorie."""
    v = I.indici([(_sogno(char=["1MKA"], set=["IF"]), True)])
    assert v["emozioni_negative_pct"] is None
    assert v["interni_pct"] is None


def test_h_di_cohen():
    assert I.h(0.5, 0.5) == 0
    assert I.h(0.6, 0.4) == pytest.approx(2 * math.asin(math.sqrt(0.6)) - 2 * math.asin(math.sqrt(0.4)))
    assert I.h(1.2, 0.3) is None


def test_fasce_di_domhoff():
    assert I.fascia(0.20) == "piccola"
    assert I.fascia(-0.35) == "media"
    assert I.fascia(0.41) == "grande"


def test_differenza_piccola_non_ha_direzione():
    """Due valori entrambi vicini alla norma, uno sopra e uno sotto: stessa lettura."""
    assert I.lettura(0.33, 0.34) == I.lettura(0.35, 0.34) == ("=", "piccola")
    assert I.lettura(0.60, 0.34)[0] == "+"


def test_gli_indici_riproducono_le_norme_pubblicate():
    """Il controllo del codice: sulle collezioni normative di train e dev ogni
    indice resta a una differenza piccola dalla norma pubblicata."""
    from hvdc.config import CATEGORIES
    from hvdc.data.split import load_split
    from hvdc.eval.report import load_gold

    ids = set(load_split("train")) | set(load_split("dev"))
    g = load_gold()
    g = g[g.dream_id.isin(ids)]
    for col, sesso in (("Hall/VdC Norms: Male", "M"), ("Hall/VdC Norms: Female", "F")):
        d = g[g.collection_name == col]
        v = I.indici(({c: r[c] for c in CATEGORIES}, bool(r["is_9_category_only"]))
                     for _, r in d.iterrows())
        for nome, norma in I.NORME[sesso].items():
            assert abs(I.h(v[nome], norma)) < 0.10, (col, nome, v[nome], norma)
