"""Fine-tuning supervisionato (Sessione 13).

Niente GPU. La parte verificabile qui e' quella dove un errore non fa rumore: la
maschera della loss, i due schemi, l'ordinamento dei batch, e il fatto che il
vincolo grammaticale accetti ogni codice vero e rifiuti quelli inventati.
"""

import json

import pandas as pd
import pydantic
import pytest

from hvdc.config import CATEGORIES, CATEGORIES_9, MAX_CODICI
from hvdc.data.split import load_split
from hvdc.finetune import data as D
from hvdc.finetune import generate as G
from hvdc.finetune.schema import schema_for
from hvdc.paths import GOLD_CSV


@pytest.fixture(scope="module")
def gold():
    return pd.read_csv(GOLD_CSV)


class _TokenizerFinto:
    """Un id per carattere. Serve a verificare confini e maschere, non testo."""

    pad_token_id = 0
    bos_token_id = 2
    eos_token_id = 1

    def __call__(self, testo, add_special_tokens=False, truncation=False,
                 max_length=None, **kw):
        ids = [5 + (ord(c) % 90) for c in testo]
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}


# --- lo schema vincolato ----------------------------------------------------

def test_lo_schema_accetta_ogni_codice_gold_di_train_e_dev(gold):
    """L'invariante che rende il vincolo usabile.

    Un vincolo che rifiuta un codice vero rende irraggiungibile la risposta
    corretta -- e' F3 nella sua forma piu' diretta, e sarebbe invisibile: il
    modello produrrebbe sempre output validi, solo mai quello giusto.
    """
    ids = set(load_split("train")) | set(load_split("dev"))
    for _, r in gold[gold.dream_id.isin(ids)].iterrows():
        S = schema_for(bool(r.is_9_category_only))
        S(**{c: json.loads(r[c]) for c in S.model_fields})


def test_lo_schema_rifiuta_codici_inventati():
    """Altrimenti il vincolo non vincolerebbe nulla."""
    S = schema_for(True)
    for cattivo in ("1MZA", "9MKA", "1MKAX", ""):
        with pytest.raises(pydantic.ValidationError):
            S(char=[cattivo])
    with pytest.raises(pydantic.ValidationError):
        S(emot=["XX|D"])


def test_lo_schema_applica_il_tetto():
    """Il tetto rende finito il linguaggio: senza, il modello non termina (F12)."""
    S = schema_for(True)
    assert S(char=["1MKA"] * MAX_CODICI)
    with pytest.raises(pydantic.ValidationError):
        S(char=["1MKA"] * (MAX_CODICI + 1))


def test_i_due_schemi_hanno_i_campi_giusti():
    assert list(schema_for(True).model_fields) == CATEGORIES_9
    assert list(schema_for(False).model_fields) == CATEGORIES


def test_lo_schema_rifiuta_campi_estranei():
    with pytest.raises(pydantic.ValidationError):
        schema_for(True)(char=[], inventata=[])


# --- la maschera della loss -------------------------------------------------

def _riga(gold, is_9=True):
    sub = gold[gold.is_9_category_only == is_9]
    return sub.iloc[0]


def test_la_loss_non_tocca_il_prompt(gold):
    """Senza maschera il modello impara anche a riprodurre il prompt, che al
    momento della predizione gli viene dato: capacita' spesa per niente."""
    tok = _TokenizerFinto()
    e = D.costruisci(_riga(gold), tok)
    b = D.collaziona_causale([e], pad_id=0)
    etichette = b["labels"][0].tolist()
    assert etichette[:len(e["prompt"])] == [D.IGNORA] * len(e["prompt"])
    assert etichette[len(e["prompt"]):] == e["bersaglio"]


def test_il_padding_non_entra_nella_loss(gold):
    tok = _TokenizerFinto()
    corti = [D.costruisci(_riga(gold), tok)]
    e2 = D.costruisci(gold[gold.word_count > 200].iloc[0], tok)
    b = D.collaziona_causale(corti + [e2], pad_id=0)
    for riga, ex in zip(b["labels"].tolist(), corti + [e2]):
        atteso = len(ex["prompt"]) + len(ex["bersaglio"])
        assert riga[atteso:] == [D.IGNORA] * (len(riga) - atteso)


def test_input_e_etichette_hanno_la_stessa_forma(gold):
    tok = _TokenizerFinto()
    esempi = [D.costruisci(r, tok) for _, r in gold.head(4).iterrows()]
    b = D.collaziona_causale(esempi, pad_id=0)
    assert b["input_ids"].shape == b["labels"].shape == b["attention_mask"].shape


def test_il_bersaglio_finisce_con_eos(gold):
    """Senza, il modello non impara a fermarsi: F12 spostata nei dati, dove
    nessun vincolo di decoding la salverebbe."""
    tok = _TokenizerFinto()
    e = D.costruisci(_riga(gold), tok)
    assert e["bersaglio"][-1] == tok.eos_token_id


def test_il_prompt_comincia_con_bos(gold):
    tok = _TokenizerFinto()
    assert D.costruisci(_riga(gold), tok)["prompt"][0] == tok.bos_token_id


def test_il_troncamento_e_separato(gold):
    """Troncare la concatenazione taglierebbe la coda del JSON, cioe'
    insegnerebbe a fermarsi a meta'."""
    tok = _TokenizerFinto()
    e = D.costruisci(_riga(gold), tok, max_input=20, max_output=10)
    assert len(e["prompt"]) <= 21          # +1 per il bos
    assert len(e["bersaglio"]) <= 10       # eos incluso
    assert e["bersaglio"][-1] == tok.eos_token_id


# --- il seq2seq -------------------------------------------------------------

def test_nel_seq2seq_il_prompt_non_e_nel_bersaglio(gold):
    tok = _TokenizerFinto()
    esempi = [D.costruisci(r, tok) for _, r in gold.head(3).iterrows()]
    b = D.collaziona_seq2seq(esempi, pad_id=0, inizio=2)
    assert b["input_ids"].shape[1] == max(len(e["prompt"]) for e in esempi)
    assert b["labels"].shape[1] == max(len(e["bersaglio"]) for e in esempi)
    assert b["decoder_input_ids"].shape == b["labels"].shape
    assert b["decoder_input_ids"][0][0].item() == 2


# --- ordinamento dei batch --------------------------------------------------

def test_i_lotti_raggruppano_per_lunghezza_del_bersaglio(gold):
    """Sull'uscita e non sull'ingresso: e' li' che i due scope differiscono di
    quasi il doppio (F16), quindi il raggruppamento per scope esce gratis."""
    tok = _TokenizerFinto()
    esempi = [D.costruisci(r, tok) for _, r in gold.head(40).iterrows()]
    for lotto in D.lotti_per_uscita(esempi, 4):
        lung = [len(esempi[i]["bersaglio"]) for i in lotto]
        assert max(lung) - min(lung) < 0.6 * max(lung) + 20


def test_i_lotti_coprono_tutto_una_volta_sola(gold):
    tok = _TokenizerFinto()
    esempi = [D.costruisci(r, tok) for _, r in gold.head(23).iterrows()]
    lotti = D.lotti_per_uscita(esempi, 4)
    assert sorted(i for l in lotti for i in l) == list(range(23))


def test_l_ordine_dei_lotti_e_mescolato_ma_riproducibile(gold):
    tok = _TokenizerFinto()
    esempi = [D.costruisci(r, tok) for _, r in gold.head(40).iterrows()]
    a = D.lotti_per_uscita(esempi, 4, mescola_seed=1)
    assert a == D.lotti_per_uscita(esempi, 4, mescola_seed=1)
    assert a != D.lotti_per_uscita(esempi, 4)


def test_non_c_e_curriculum():
    """Tolto alla Sessione 13 prima di scriverlo: effetto atteso dentro
    l'intervallo di confidenza del dev, e difficile non e' definito nei dati."""
    import inspect

    sorgente = inspect.getsource(D)
    assert "curriculum" in sorgente.lower(), "la ragione va lasciata scritta"
    assert "def curriculum" not in sorgente


# --- lettura delle uscite generate ------------------------------------------

def test_estrae_il_json_dal_testo_generato():
    assert G._pulisci_uscita('rumore {"char":["1MKA"]} coda') == {"char": ["1MKA"]}
    assert G._pulisci_uscita("nessun json qui") is None
    assert G._pulisci_uscita('{"char":[') is None


def test_un_uscita_illeggibile_diventa_vuota_non_scartata():
    """Scartarla toglierebbe il sogno dal denominatore e farebbe salire il
    punteggio per il motivo sbagliato."""
    fuori = G.normalizza(None, True)
    assert list(fuori) == CATEGORIES_9
    assert all(v == [] for v in fuori.values())


def test_le_chiavi_estranee_vengono_ignorate():
    fuori = G.normalizza({"char": ["1MKA"], "inventata": ["x"]}, True)
    assert list(fuori) == CATEGORIES_9
    assert fuori["char"] == ["1MKA"]


def test_un_campo_che_non_e_una_lista_diventa_vuoto():
    """Un intero fermava il run di Gemma 3 a 2,5e-5; una stringa diventava una
    lista di lettere, ognuna contata come un codice predetto."""
    fuori = G.normalizza({"char": 3, "emot": "AN 1MKA", "set": None,
                          "obj": ["IAC", 7]}, False)
    assert fuori["char"] == [] and fuori["emot"] == [] and fuori["set"] == []
    assert fuori["obj"] == ["IAC"]


def test_i_non_parsati_si_contano():
    """Senza quel numero, il modello produce sempre JSON valido resta
    un'impressione."""
    esiti = [("a", {}, True, '{"char":[]}'), ("b", {}, True, "boh")]
    assert G.quanti_non_parsati(esiti) == 1


# --- lo smoke ---------------------------------------------------------------

def test_la_sequenza_dello_smoke_e_completa():
    """Se si aggiunge un controllo e si scorda il conteggio, una sequenza
    interrotta a meta' passerebbe per completa."""
    import inspect

    from hvdc.finetune import smoke as S

    sorgente = inspect.getsource(S.prova)
    assert sorgente.count("Esito(") == 6
    assert sorgente.count("if not c.ok:") == 3, "un KO deve fermare la sequenza"


def test_lo_smoke_parte_dal_modello_base():
    """I pesi col TAPT fuso esistono solo dopo la Sessione 12, e il percorso di
    codice da provare e' lo stesso -- e' anche la condizione dell'ablazione."""
    import inspect

    from hvdc.finetune import smoke as S

    assert "da_tapt=False" in inspect.getsource(S.prova)


def test_lo_smoke_non_scrive_risultati():
    import inspect

    from hvdc.finetune import smoke as S

    assert "registra" not in inspect.getsource(S)


# --- il taglio del prompt dall'uscita generata ------------------------------
#
# Il bug che lo smoke ha mostrato: il taglio decideva confrontando le lunghezze
# invece che guardando l'architettura. Giusto per i decoder-only, distruttivo
# per l'encoder-decoder, e silenzioso in entrambi i casi.

def test_il_decoder_only_perde_il_prompt():
    """`generate` restituisce prompt piu' risposta: il prompt va tolto."""
    uscite = [list(range(10)), list(range(10))]
    tagliate = G.taglia_prompt(uscite, 4, encoder_decoder=False)
    assert all(list(t) == list(range(4, 10)) for t in tagliate)


def test_l_encoder_decoder_non_si_tocca():
    """Il prompt sta nell'encoder: l'uscita del decoder non lo contiene mai, e
    tagliarla amputa una risposta legittima."""
    uscite = [list(range(10))]
    assert list(G.taglia_prompt(uscite, 4, encoder_decoder=True)[0]) == list(range(10))


def test_il_taglio_non_dipende_dalla_lunghezza():
    """La regola precedente tagliava quando l'uscita superava l'ingresso.

    Per i due Gemma era sempre vero e funzionava; per T5Gemma 2 amputava i primi
    token ogni volta che il decoder superava la lunghezza dell'encoder. Qui le
    due uscite hanno lunghezze opposte rispetto al prompt e devono comportarsi
    allo stesso modo, perche' l'architettura e' la stessa.
    """
    corta, lunga = list(range(3)), list(range(50))
    for uscita in (corta, lunga):
        assert list(G.taglia_prompt([uscita], 10, encoder_decoder=True)[0]) == uscita


def test_l_architettura_si_legge_dalla_config():
    class _Cfg:
        is_encoder_decoder = True

    class _Modello:
        config = _Cfg()

    class _Senza:
        config = None

    assert G.e_encoder_decoder(_Modello())
    assert not G.e_encoder_decoder(_Senza())


def test_il_conteggio_delle_classi_oggetto_e_quello_vero():
    """Un numero scritto a mano in un commento diverge dal codice senza che
    nulla lo segnali. Qui il codice lo verifica."""
    import inspect

    from hvdc.eval import codes as K
    from hvdc.finetune import schema as S

    assert f"{len(K.OBJ_CLASSES)} classi" in inspect.getsource(S._pattern)


# --- i semi -----------------------------------------------------------------


def test_il_seme_di_sempre_non_cambia_i_percorsi():
    """I run della Sessione 13 sono gia' su disco con questi nomi."""
    from hvdc.config import SEED
    from hvdc.finetune import train as T

    assert T.percorso("gemma3", True, 1e-4, 16).name == "lr1e-04_r16"
    assert T.percorso("gemma3", True, 1e-4, 16, seme=SEED) == T.percorso("gemma3", True, 1e-4, 16)
    assert T.percorso_storia("gemma3", True, 1e-4, 16).name == "storia_gemma3_tapt_lr1e-04_r16.json"
    assert T.seme_init(SEED) is None


def test_gli_altri_semi_hanno_cartelle_e_storie_proprie():
    from hvdc.finetune import griglia as Gr
    from hvdc.finetune import train as T

    for s in T.SEMI_EXTRA:
        assert T.percorso("gemma3", True, 1e-4, 16, seme=s).name == f"lr1e-04_r16_s{s}"
        storia = T.percorso_storia("gemma3", True, 1e-4, 16, seme=s)
        # fuori dalla cartella che la griglia legge, e col nome che non riconosce
        assert storia.parent.name == "semi"
        assert not Gr._NOME.match(storia.name)
        assert T.seme_init(s) == s


def test_i_semi_non_condividono_l_ordine_di_nessuna_epoca():
    """Ordine e dropout usano `seme + epoca`: due semi vicini riuserebbero gli
    stessi ordini a epoche sfalsate."""
    from hvdc.config import SEED
    from hvdc.finetune import train as T

    semi = (SEED,) + T.SEMI_EXTRA
    assert len(semi) == 5
    usati = [s + e for s in semi for e in range(T.EPOCHE_TETTO + 1)]
    assert len(usati) == len(set(usati))


def test_l_ablazione_senza_tapt_comprende_i_tre_modelli():
    """Deciso il 2026-10-28: anche Gemma 4, il candidato di RQ1."""
    from hvdc.finetune import griglia as Gr

    assert set(Gr.MODELLI_PER_CONDIZIONE["base"]) == set(Gr.MODELLI_PER_CONDIZIONE["tapt"])


# --- la cross-validation ----------------------------------------------------


@pytest.fixture(scope="module")
def fold_cv():
    from hvdc.finetune import cv
    return cv.assegna()


def test_i_fold_coprono_train_e_dev_e_nient_altro(fold_cv):
    """Il test resta fuori: l'unione dei fold e' esattamente train + dev."""
    assert set(fold_cv) == set(load_split("train")) | set(load_split("dev"))
    assert set(fold_cv.values()) == set(range(5))


def test_i_fold_sono_bilanciati_anche_per_collection(fold_cv, gold):
    serie = pd.Series(fold_cv)
    assert serie.value_counts().max() - serie.value_counts().min() <= 10
    coll = gold.set_index("dream_id").collection_name
    for _, gruppo in serie.groupby(coll.reindex(serie.index)):
        if len(gruppo) >= 25:
            conti = gruppo.value_counts()
            assert conti.max() - conti.min() <= 3


def test_i_fold_sono_riproducibili(fold_cv):
    from hvdc.finetune import cv
    assert cv.assegna() == fold_cv


def test_train_e_valutazione_di_un_fold_non_si_toccano():
    from hvdc.finetune import cv
    tr, va = cv.dati(2)
    assert not set(tr.dream_id) & set(va.dream_id)
    assert len(tr) + len(va) == len(load_split("train")) + len(load_split("dev"))


def test_i_semi_della_cv_non_si_sovrappongono_agli_altri():
    from hvdc.config import SEED
    from hvdc.finetune import cv
    from hvdc.finetune import train as T

    semi = (SEED,) + T.SEMI_EXTRA + cv.SEMI_CV
    usati = [s + e for s in semi for e in range(T.EPOCHE_TETTO + 1)]
    assert len(usati) == len(set(usati))


def test_le_epoche_non_valutate_non_concorrono_alla_scelta():
    from hvdc.finetune import train as T

    storia = [{"epoca": 1, "macro_f1_dev": None}, {"epoca": 2, "macro_f1_dev": 0.3}]
    assert T.migliore(storia) == 2
    assert T.migliore([{"epoca": 1, "macro_f1_dev": None}]) is None


def test_un_fold_addestra_con_la_configurazione_congelata(monkeypatch):
    """Il percorso di `esegui` senza GPU: cosa passa al ciclo e cosa salva."""
    import tempfile
    from pathlib import Path

    tmp_path = Path(tempfile.mkdtemp())
    from hvdc.finetune import cv
    from hvdc.finetune import train as T

    chiamata = {}

    def finto(chiave, **kw):
        chiamata.update(kw, chiave=chiave)
        cartella = kw["radice"] / f"epoca{kw['epoche']}"
        cartella.mkdir(parents=True)
        (cartella / "predizioni_dev.json").write_text("[]", encoding="utf-8")
        storia = [{"epoca": e, "macro_f1_dev": None} for e in range(1, kw["epoche"])]
        return {"storia": storia + [{"epoca": kw["epoche"], "macro_f1_dev": 0.4}]}

    monkeypatch.setattr(T, "addestra", finto)
    monkeypatch.setattr(cv, "CHECKPOINTS", tmp_path / "ck")
    monkeypatch.setattr(cv, "CV", tmp_path / "cv")
    cv.esegui("t5gemma2", 3)

    lr, r, epoche = cv.configurazione("t5gemma2")
    assert (chiamata["lr"], chiamata["r"], chiamata["epoche"]) == (lr, r, epoche)
    assert chiamata["valuta_da"] == epoche and chiamata["estendi"] is False
    assert chiamata["seme"] == cv.SEMI_CV[3] and chiamata["da_tapt"] is True
    tr, va = chiamata["dati"]
    assert set(va.dream_id) == {d for d, f in cv.assegna().items() if f == 3}
    assert (tmp_path / "cv" / "predizioni_t5gemma2_fold3.json").exists()
    assert (tmp_path / "cv" / "storia_t5gemma2_fold3.json").exists()
