"""Il formato di prompt e bersaglio (Sessione 13).

E' fissato una volta e congelato: un formato diverso per famiglia metterebbe una
seconda variabile libera in un confronto che dovrebbe isolarne una, e un formato
che cambia nel tempo rende incomparabili i numeri prodotti prima.
"""

import json

import pandas as pd
import pytest

from hvdc.config import CATEGORIES, CATEGORIES_13_ONLY, CATEGORIES_9
from hvdc.data.split import load_split
from hvdc.paths import GOLD_CSV
from hvdc import prompt as P


@pytest.fixture(scope="module")
def gold():
    return pd.read_csv(GOLD_CSV)


# --- il metadato di trascrizione --------------------------------------------

def test_nessun_prompt_contiene_il_marcatore(gold):
    """`[BL]` identifica perfettamente una collection su sei: 250 sogni su 250
    di `Barb Sanders: baseline`, zero altrove. Un modello fine-tuned lo
    userebbe come scorciatoia verso la distribuzione di etichette di quella
    dreamer, invece di codificare il sogno."""
    for _, r in gold.iterrows():
        assert "[BL]" not in P.prompt_for(r["text"], bool(r["is_9_category_only"]))


def test_il_marcatore_era_davvero_li(gold):
    """Se un giorno la fonte cambiasse, il test sopra passerebbe per il motivo
    sbagliato: verificando niente."""
    assert int(gold.text.str.contains(r"\[BL\]", regex=True, na=False).sum()) == 250


def test_pulisci_toglie_solo_quello():
    """`[illegible]` e `[see drawing]` compaiono una volta ciascuno e sono
    contenuto: una pulizia piu' larga inventerebbe una normalizzazione."""
    assert P.pulisci("Un sogno. [BL]") == "Un sogno."
    assert P.pulisci("Un sogno [illegible] lungo.") == "Un sogno [illegible] lungo."
    assert P.pulisci("  spazi intorno  ") == "spazi intorno"


def test_il_corpus_non_viene_toccato(gold):
    """`gold_corpus.csv` resta una trascrizione fedele del sorgente: alla
    Sessione 1 e' stato validato contro un file che non abbiamo prodotto noi,
    e quel controllo vale solo finche' il parse non ritocca il testo."""
    assert gold.text.str.contains(r"\[BL\]", regex=True, na=False).any()


# --- struttura del prompt ---------------------------------------------------

def test_lo_scope_e_dichiarato_nell_input():
    """Non si legge dal sogno: e' una proprieta' dell'annotazione."""
    assert P.prompt_for("x", True).startswith("Scope: 9\n")
    assert P.prompt_for("x", False).startswith("Scope: 13\n")


def test_il_marcatore_chiude_il_prompt():
    """La loss comincia subito dopo: se il confine fosse ambiguo, la maschera
    coprirebbe un pezzo di bersaglio o lascerebbe scoperto un pezzo di prompt."""
    p = P.prompt_for("un sogno", True)
    assert p.endswith(P.MARCATORE + "\n")
    assert p.count(P.MARCATORE) == 1


def test_il_prompt_e_identico_per_i_tre_modelli():
    """Non c'e' un ramo per famiglia: la stessa stringa va all'encoder di
    T5Gemma 2 e in testa alla sequenza dei due Gemma."""
    import inspect

    sorgente = inspect.getsource(P.prompt_for)
    for famiglia in ("gemma", "t5", "seq2seq", "encoder"):
        assert famiglia not in sorgente.lower()


def test_il_prompt_resta_minimale():
    """Niente riga di istruzione: i tre checkpoint sono base, non
    instruction-tuned, e la frase costava il doppio dello scheletro nudo."""
    p = P.prompt_for("", True)
    assert len(p) < 30, p
    assert "Hall" not in p and "system" not in p


# --- il bersaglio -----------------------------------------------------------

def test_due_schemi_e_non_campi_vuoti(gold):
    """Un campo vuoto in un sogno a 9 categorie insegnerebbe che quelle
    categorie sono *assenti* invece che *non annotate*."""
    r9 = gold[gold.is_9_category_only].iloc[0]
    r13 = gold[~gold.is_9_category_only.astype(bool)].iloc[0]
    assert list(json.loads(P.target_json(r9))) == CATEGORIES_9
    assert list(json.loads(P.target_json(r13))) == CATEGORIES
    for c in CATEGORIES_13_ONLY:
        assert c not in json.loads(P.target_json(r9))


def test_le_quattro_categorie_si_inseriscono_in_mezzo():
    """Lo schema a 9 e' quello a 13 meno quattro campi, non quattro campi
    appesi in coda: l'ordine degli altri nove non cambia."""
    assert CATEGORIES_9 == [c for c in CATEGORIES if c not in CATEGORIES_13_ONLY]
    assert CATEGORIES.index("mod") == 6 and CATEGORIES.index("set") == 9


def test_il_bersaglio_e_compatto_e_ordinato(gold):
    t = P.target_json(gold.iloc[0])
    assert ", " not in t and '": ' not in t
    assert list(json.loads(t)) == P.campi_di(bool(gold.iloc[0].is_9_category_only))


def test_i_codici_ripetuti_sopravvivono():
    """Sono istanze distinte, il 14,8% del gold. L'insieme le perderebbe."""
    riga = {"is_9_category_only": True,
            **{c: "[]" for c in CATEGORIES_9},
            "char": '["1MKA","1MKA","1MKA"]'}
    assert json.loads(P.target_json(riga))["char"] == ["1MKA", "1MKA", "1MKA"]


# --- coerenza con le lunghezze misurate -------------------------------------

def test_nessun_esempio_di_train_sfora_la_finestra(gold):
    """Verificato in caratteri, non in token, per non richiedere la rete: il
    controllo esatto vive in test_tokenization.py contro le misure salvate."""
    from hvdc.config import MAX_INPUT_TOKENS

    ids = set(load_split("train"))
    peggiore = max(len(P.prompt_for(r["text"], bool(r["is_9_category_only"])))
                   for _, r in gold[gold.dream_id.isin(ids)].iterrows())
    # ~4 caratteri per token e' prudente in eccesso su testo inglese
    assert peggiore / 4 < MAX_INPUT_TOKENS
