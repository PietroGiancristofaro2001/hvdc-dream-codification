"""Il decoder: ogni codice gold ha la sua frase, un codice non valido nessuna."""

from hvdc.reporting.decoder import descrivi, frase


def test_ogni_codice_gold_di_train_e_dev_si_traduce():
    """La copertura promessa dalla roadmap: nessun codice gold resta senza frase."""
    from hvdc.config import CATEGORIES
    from hvdc.data.split import load_split
    from hvdc.eval.report import load_gold

    ids = set(load_split("train")) | set(load_split("dev"))
    g = load_gold()
    mancanti, n = [], 0
    for _, r in g[g.dream_id.isin(ids)].iterrows():
        for c in CATEGORIES:
            for x in r[c] or []:
                n += 1
                if not frase(c, x):
                    mancanti.append((c, x))
    assert n > 15000
    assert not mancanti, mancanti[:10]


def test_frasi_di_esempio():
    assert frase("char", "1MKA") == "A man the dreamer knows"
    assert frase("char", "3MFA") == "The dreamer's father (dead in the dream)"
    assert frase("char", "2ANI") == "A group of animals"
    assert frase("agg", "7>|1MKA|D") == "Physical attack by a man the dreamer knows toward the dreamer"
    assert frase("fri", "6=|D|1MKA").startswith("Mutual friendly physical contact between the dreamer")
    assert frase("emot", "AP|D") == "Apprehension (fear, anxiety) felt by the dreamer"
    assert frase("set", "NS") == "No setting described"


def test_un_animale_non_si_legge_per_posizioni():
    """1ANI non e' sesso A, identita' N, eta' I (code_syntax §4.1)."""
    assert frase("char", "1ANI") == "An animal"


def test_un_codice_non_valido_non_si_indovina():
    assert frase("char", "1XYZ") is None
    assert frase("agg", "9>|D|1MKA") is None
    d = descrivi({"char": ["1MKA", "boh"], "emot": ["HA|D"]})
    assert d["non_tradotti"] == [("char", "boh")]
    assert len(d["frasi"]["char"]) == 1
