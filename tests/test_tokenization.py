"""Test dell'analisi di tokenizzazione.

Solo la logica che non richiede i tokenizer reali: quella e' verificata dal
report che il modulo produce.
"""

import json

import numpy as np
import pandas as pd
import pytest

from hvdc.config import CATEGORIES, CATEGORIES_9
from hvdc.eda import tokenization as T
from hvdc.paths import GOLD_CSV


# --- bersaglio serializzato -------------------------------------------------

def test_il_bersaglio_usa_lo_schema_dello_scope():
    """9 categorie per le collection individuali, 13 per le normative."""
    g = pd.read_csv(GOLD_CSV)
    a9 = json.loads(T.target_json(g[g.is_9_category_only].iloc[0]))
    a13 = json.loads(T.target_json(g[~g.is_9_category_only].iloc[0]))
    assert list(a9) == CATEGORIES_9
    assert list(a13) == CATEGORIES


def test_il_bersaglio_non_inventa_categorie_non_annotate():
    """Un campo vuoto insegnerebbe 'assente' dove il vero valore e' 'non noto'."""
    g = pd.read_csv(GOLD_CSV)
    a9 = json.loads(T.target_json(g[g.is_9_category_only].iloc[0]))
    for c in ("mod", "obj", "act", "set"):
        assert c not in a9


def test_il_bersaglio_conserva_i_codici():
    g = pd.read_csv(GOLD_CSV)
    riga = g[g["char"] != "[]"].iloc[0]
    assert json.loads(T.target_json(riga))["char"] == json.loads(riga["char"])


# --- prompt -----------------------------------------------------------------

def test_si_misura_il_prompt_non_il_solo_sogno():
    """Misurare il solo testo sottostimerebbe: lo scheletro occupa token.

    Non piu' molti, pero'. La riga di istruzione e' caduta alla Sessione 13 --
    i checkpoint sono base, non instruction-tuned, e quella frase costava il
    19,2% dei token d'ingresso del train contro il 9,8% dello scheletro nudo.
    Il formato vero vive in `hvdc/prompt.py`, e questo modulo lo importa invece
    di tenerne una copia: due copie divergono, e cambierebbero solo dei numeri.
    """
    p = T.prompt_for("I was flying.", True)
    assert "I was flying." in p
    assert 0 < len(p) - len("I was flying.") < 40, p


# --- statistiche ------------------------------------------------------------

def test_riassunto():
    r = T.riassunto(np.array([1, 2, 3, 4, 100]))
    assert r["n"] == 5 and r["mediana"] == 3 and r["max"] == 100


def test_quota_sforo():
    v = np.array([10, 20, 30, 400])
    assert T.quota_sforo(v, 100) == 0.25
    assert T.quota_sforo(v, 1000) == 0.0


# --- scelta delle lunghezze -------------------------------------------------

def _finto(max_ing, max_usc):
    return {
        "ingresso_gold": {"max": max_ing},
        "uscita_gold": {"max": max_usc},
        "sforo_ingresso_silver": {str(c): 0.01 for c in T.CANDIDATI},
    }


def test_la_scelta_non_tronca_il_gold():
    """Il criterio: nessun troncamento sul materiale di addestramento."""
    s = T.scegli_lunghezze({"a": _finto(500, 100), "b": _finto(700, 90)})
    assert s["MAX_INPUT_TOKENS"] >= 700
    assert s["MAX_OUTPUT_TOKENS"] >= 100


def test_la_scelta_prende_il_peggiore_fra_i_tokenizer():
    """Una lunghezza sola per tutti: sceglierne una per modello sarebbe una
    variabile confondente in piu' nel confronto."""
    s = T.scegli_lunghezze({"a": _finto(300, 50), "b": _finto(900, 50)})
    assert s["massimo_ingresso_osservato"] == 900


def test_la_scelta_e_il_candidato_piu_piccolo_sufficiente():
    s = T.scegli_lunghezze({"a": _finto(513, 10)})
    assert s["MAX_INPUT_TOKENS"] == 768


def test_il_silver_puo_allungare_la_finestra_oltre_il_gold():
    """La condizione aggiunta alla Sessione 12.

    Il gold starebbe in 768, ma se a quella lunghezza il silver troncato supera
    la soglia la finestra sale: la stessa finestra governa il pre-training, e li'
    il taglio si concentra sui sognatori prolissi.
    """
    d = _finto(513, 10)
    d["sforo_ingresso_silver"] = {str(c): (0.05 if c <= 768 else 0.005)
                                  for c in T.CANDIDATI}
    s = T.scegli_lunghezze({"a": d})
    assert s["MAX_INPUT_TOKENS"] == 1024
    assert s["massimo_ingresso_osservato"] == 513


def test_il_silver_non_accorcia_mai_sotto_il_gold():
    """Le due condizioni si sommano, non si sostituiscono: il gold resta
    intoccabile anche se il silver fosse gia' a posto piu' in basso."""
    d = _finto(900, 10)
    d["sforo_ingresso_silver"] = {str(c): 0.0 for c in T.CANDIDATI}
    s = T.scegli_lunghezze({"a": d})
    assert s["MAX_INPUT_TOKENS"] >= 900


# --- coerenza fra config e misura -------------------------------------------

def test_le_lunghezze_di_config_non_troncano_il_gold():
    """L'invariante della Sessione 9, verificato contro i numeri misurati."""
    import json as _json
    from hvdc.config import MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
    from hvdc.paths import TOKENIZATION_STATS

    if not TOKENIZATION_STATS.exists():
        pytest.skip("statistiche assenti: eseguire `python run.py eda tokens`")

    s = _json.loads(TOKENIZATION_STATS.read_text(encoding="utf-8"))
    for k, d in s["per_tokenizer"].items():
        assert d["ingresso_gold"]["max"] <= MAX_INPUT_TOKENS, k
        assert d["uscita_gold"]["max"] <= MAX_OUTPUT_TOKENS, k


def test_config_concorda_con_la_scelta_misurata():
    import json as _json
    from hvdc.config import MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
    from hvdc.paths import TOKENIZATION_STATS

    if not TOKENIZATION_STATS.exists():
        pytest.skip("statistiche assenti")
    s = _json.loads(TOKENIZATION_STATS.read_text(encoding="utf-8"))["scelta"]
    assert MAX_INPUT_TOKENS == s["MAX_INPUT_TOKENS"]
    assert MAX_OUTPUT_TOKENS == s["MAX_OUTPUT_TOKENS"]
