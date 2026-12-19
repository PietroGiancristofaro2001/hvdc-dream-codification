"""Hold-out e perplessita' del TAPT (Sessione 12).

Nessuno di questi test richiede una GPU. Sono il pezzo di Sessione 12 che si
puo' verificare senza affittare nulla, ed e' anche quello dove un errore non
farebbe rumore: una perplessita' calcolata male scende comunque, e sembrerebbe
un risultato.
"""

import json
import math

import pandas as pd
import pytest

from hvdc.paths import SILVER_CLEAN_CSV, TAPT_HOLDOUT, TAPT_LOCK, TAPT_TRAIN
from hvdc.tapt import holdout as H
from hvdc.tapt import perplexity as P


# --- hold-out ---------------------------------------------------------------

@pytest.fixture(scope="module")
def silver():
    return pd.read_csv(SILVER_CLEAN_CSV)


def test_le_due_parti_partizionano_il_silver(silver):
    train, hold = set(H.carica("train")), set(H.carica("holdout"))
    assert not (train & hold)
    assert train | hold == set(silver.dream_id)


def test_la_quota_e_quella_dichiarata(silver):
    hold = H.carica("holdout")
    assert abs(len(hold) / len(silver) - H.QUOTA_HOLDOUT) < 0.005


def test_ogni_collection_e_rappresentata(silver):
    """Una collection assente dall'hold-out non entra nella misura.

    La perplessita' e' sensibile allo stile, e lo stile qui varia per sognatore:
    un hold-out che ne salta qualcuno misura una distribuzione diversa da quella
    su cui il modello si e' adattato.
    """
    hold = set(H.carica("holdout"))
    presenti = silver[silver.dream_id.isin(hold)].collection_name.nunique()
    assert presenti == silver.collection_name.nunique()


def test_nessuna_collection_finisce_tutta_nell_holdout(silver):
    hold = set(H.carica("holdout"))
    per_coll = silver.assign(h=silver.dream_id.isin(hold)).groupby("collection_name").h
    assert (per_coll.sum() < per_coll.count()).all()


def test_e_riproducibile(silver):
    """Un hold-out irriproducibile renderebbe il lock una formalita'."""
    a = H.dividi(silver)
    b = H.dividi(silver)
    assert a.equals(b)


def test_il_lock_si_accorge_di_una_modifica():
    # i byte, non il testo: read_text riduce i CRLF di Windows a "\n" e write_text
    # li riscrive come vuole il sistema, quindi su macOS e Linux il "ripristino"
    # cambiava l'impronta del file vero e il lock scattava da li' in poi
    originale = TAPT_HOLDOUT.read_bytes()
    try:
        ids = json.loads(originale)
        TAPT_HOLDOUT.write_text(json.dumps(ids[:-1], indent=1), encoding="utf-8")
        with pytest.raises(RuntimeError, match="cambiato dopo il blocco"):
            H.verifica_lock()
    finally:
        TAPT_HOLDOUT.write_bytes(originale)
    H.verifica_lock()


def test_rigenerato_e_identico_byte_per_byte_su_ogni_sistema(silver, tmp_path, monkeypatch):
    """Rigenerare l'hold-out, su qualunque sistema, deve ridare i byte del lock.
    Con gli a capo del sistema, su macOS e Linux cambiava ogni impronta."""
    monkeypatch.setattr(H, "TAPT", tmp_path)
    monkeypatch.setattr(H, "TAPT_TRAIN", tmp_path / "train.json")
    monkeypatch.setattr(H, "TAPT_HOLDOUT", tmp_path / "holdout.json")
    monkeypatch.setattr(H, "TAPT_LOCK", tmp_path / "TAPT_LOCK.json")
    H.scrivi(silver, H.dividi(silver))
    for nuovo, bloccato in (("train.json", TAPT_TRAIN), ("holdout.json", TAPT_HOLDOUT),
                            ("TAPT_LOCK.json", TAPT_LOCK)):
        assert (tmp_path / nuovo).read_bytes() == bloccato.read_bytes(), nuovo


def test_l_holdout_non_contiene_sogni_gold(silver):
    """Garantito dalla deduplicazione della Sessione 7, verificato qui.

    Senza, il modello sarebbe pre-addestrato sul testo del proprio test set.
    """
    from hvdc.paths import GOLD_CSV
    gold = set(pd.read_csv(GOLD_CSV).dream_id)
    assert not (set(H.carica("holdout")) & gold)
    assert not (set(H.carica("train")) & gold)


def test_i_testi_seguono_l_ordine_degli_id():
    ids = H.carica("holdout")[:5]
    testi = H.carica_testi("holdout")[:5]
    df = pd.read_csv(SILVER_CLEAN_CSV).set_index("dream_id")
    assert testi == [df.loc[i, "text"] for i in ids]


# --- accumulatore di perplessita' -------------------------------------------

def test_la_perplessita_e_a_livello_di_corpus():
    """`exp(somma NLL / token)`, non la media delle perplessita' per sogno.

    Le due differiscono, e la seconda pesa un sogno da venti token quanto uno da
    ottocento. E' la stessa scelta gia' fatta per la Macro F1.
    """
    acc = P.Accumulatore().aggiungi(10.0, 10).aggiungi(90.0, 90)
    assert acc.perplessita == pytest.approx(math.exp(100.0 / 100))
    media_per_sogno = (math.exp(10.0 / 10) + math.exp(90.0 / 90)) / 2
    assert acc.perplessita == pytest.approx(media_per_sogno)  # qui coincidono

    # con perdite diverse non coincidono piu', ed e' il caso reale
    acc2 = P.Accumulatore().aggiungi(2.0, 10).aggiungi(90.0, 90)
    corpus = math.exp(92.0 / 100)
    per_sogno = (math.exp(0.2) + math.exp(1.0)) / 2
    assert acc2.perplessita == pytest.approx(corpus)
    assert abs(corpus - per_sogno) > 0.05


def test_un_accumulatore_vuoto_non_inventa_un_numero():
    with pytest.raises(ValueError, match="indefinita"):
        P.Accumulatore().perplessita


def test_l_accumulatore_rifiuta_conteggi_negativi():
    with pytest.raises(ValueError):
        P.Accumulatore().aggiungi(1.0, -1)


def test_i_lotti_coprono_tutto_una_volta_sola():
    seq = [list(range(n)) for n in (5, 100, 3, 50, 7)]
    visti = [i for lotto in P._lotti(seq, 2) for i in lotto]
    assert sorted(visti) == list(range(len(seq)))


def test_i_lotti_raggruppano_per_lunghezza():
    """E' il punto 2: padding dinamico con sequenze di lunghezza simile."""
    seq = [list(range(n)) for n in (5, 100, 3, 50, 7)]
    for lotto in P._lotti(seq, 2):
        lunghezze = [len(seq[i]) for i in lotto]
        assert max(lunghezze) - min(lunghezze) <= 45


# --- mascheramento della span corruption ------------------------------------

def test_la_maschera_e_deterministica():
    """Se cambiasse fra il 'prima' e il 'dopo', una parte della differenza
    misurata verrebbe dal sorteggio invece che dal pre-training."""
    s = P.seme_del_sogno("alta-0001")
    assert P.maschera_span(200, s) == P.maschera_span(200, s)


def test_sogni_diversi_ricevono_maschere_diverse():
    a = P.maschera_span(200, P.seme_del_sogno("alta-0001"))
    b = P.maschera_span(200, P.seme_del_sogno("alta-0002"))
    assert a != b


def test_le_span_non_si_sovrappongono():
    """Due maschere sullo stesso token darebbero un bersaglio ambiguo."""
    for lunghezza in (50, 200, 800):
        span = P.maschera_span(lunghezza, P.seme_del_sogno(f"d{lunghezza}"))
        for (a, b), (c, _) in zip(span, span[1:]):
            assert a < b <= c


def test_le_span_restano_dentro_la_sequenza():
    for lunghezza in (2, 17, 200, 1024):
        for a, b in P.maschera_span(lunghezza, P.seme_del_sogno("x")):
            assert 0 <= a < b <= lunghezza


def test_una_sequenza_troppo_corta_non_viene_corrotta():
    assert P.maschera_span(1, P.seme_del_sogno("x")) == []
    assert P.maschera_span(0, P.seme_del_sogno("x")) == []


def test_la_quota_corrotta_e_nell_ordine_del_15_percento():
    lunghezza = 600
    span = P.maschera_span(lunghezza, P.seme_del_sogno("x"))
    corrotti = sum(b - a for a, b in span)
    assert 0.08 * lunghezza <= corrotti <= 0.25 * lunghezza


# --- perplessita' su un modello vero, in miniatura e su CPU -----------------
#
# Un tokenizer finto, cosi' il test non scarica nulla e resta veloce. Serve solo
# a produrre id: la parte da verificare e' l'aggregazione, non la tokenizzazione.

class _TokenizerFinto:
    pad_token_id = 0

    def __call__(self, testo, truncation=False, max_length=None):
        ids = [1 + (ord(c) % 90) for c in testo]
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}


def _modello_giocattolo():
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(
        n_layer=1, n_head=2, n_embd=32, vocab_size=128, n_positions=256)).eval()


@pytest.fixture(scope="module")
def giocattolo():
    return _modello_giocattolo(), _TokenizerFinto()


def test_la_perplessita_non_dipende_dalla_dimensione_del_lotto(giocattolo):
    """Se dipendesse, il padding starebbe entrando nel conto."""
    modello, tok = giocattolo
    testi = ["breve", "un sogno un po' piu' lungo di quello prima",
             "x" * 120, "tre parole qui", "y" * 40]
    valori = [P.perplessita_causale(modello, tok, testi, batch=b).perplessita
              for b in (1, 2, 8)]
    for v in valori[1:]:
        assert v == pytest.approx(valori[0], rel=1e-5)


def test_conta_i_token_predetti_non_quelli_presenti(giocattolo):
    """Il primo token di ogni sequenza non ha un predecessore.

    Contarlo sottostimerebbe la perplessita' tanto piu' quanto i sogni sono
    brevi -- cioe' in modo diverso per collection.
    """
    modello, tok = giocattolo
    testi = ["abcde", "fg"]
    atteso = sum(len(tok(t)["input_ids"]) - 1 for t in testi)
    assert P.perplessita_causale(modello, tok, testi, batch=8).token == atteso


def test_il_padding_non_entra_nel_conto(giocattolo):
    """Stessa risposta con e senza un sogno lunghissimo che gonfia il batch."""
    modello, tok = giocattolo
    corti = ["abc", "de"]
    a = P.perplessita_causale(modello, tok, corti, batch=8)
    b = P.perplessita_causale(modello, tok, corti + ["z" * 200], batch=8)
    assert b.token > a.token
    # i token dei due corti restano gli stessi: il padding non ne aggiunge
    assert b.token - a.token == len(tok("z" * 200)["input_ids"]) - 1


# --- dove finiscono gli adapter LoRA ----------------------------------------
#
# E' F14, e vale nel TAPT quanto nel fine-tuning: se il pre-training spendesse
# un quarto della capacita' di Gemma 3 sulla torre visiva e niente di quella di
# Gemma 4, i modelli sarebbero diversi prima ancora di cominciare.

def _albero_finto():
    """Un modello giocattolo con la stessa trappola di quelli veri: gli stessi
    nomi di modulo nel ramo linguistico e nella torre visiva."""
    torch = pytest.importorskip("torch")
    from torch import nn

    def blocco():
        return nn.ModuleDict({n: nn.Linear(4, 4) for n in
                              ("q_proj", "k_proj", "v_proj", "o_proj")})

    return nn.ModuleDict({
        "language_model": nn.ModuleDict({"layers": nn.ModuleDict({"0": blocco()})}),
        "vision_tower": nn.ModuleDict({"layers": nn.ModuleDict({"0": blocco()})}),
        "audio_tower": nn.ModuleDict({"layers": nn.ModuleDict({"0": blocco()})}),
    })


def test_lora_non_aggancia_la_torre_visiva():
    from hvdc.tapt import train as T

    nomi = T.moduli_lora(_albero_finto())
    assert nomi, "nessun modulo trovato"
    assert all("vision" not in n for n in nomi)
    assert all("audio" not in n for n in nomi)
    assert all("language_model" in n for n in nomi)


def test_il_filtro_guarda_il_percorso_intero():
    """L'errore della Sessione 8: cercando in una chiave troncata, le torri di
    Gemma 4 risultavano zero -- non un risultato, una domanda mal posta."""
    from hvdc.tapt import train as T

    nomi = T.moduli_lora(_albero_finto())
    conti = T.conta_per_ramo(nomi)
    assert conti["vision"] == 0 and conti["audio"] == 0
    assert conti["linguaggio"] == len(nomi) == 4


def test_zero_moduli_e_un_errore_non_un_adapter_vuoto():
    """Se i nomi cambiassero in una versione futura, addestrare in silenzio
    produrrebbe un adapter che non aggancia nulla."""
    from torch import nn

    from hvdc.tapt import train as T

    with pytest.raises(RuntimeError, match="nessun modulo adattabile"):
        T.moduli_lora(nn.ModuleDict({"altro": nn.Linear(4, 4)}))


def test_la_perplessita_del_t5_non_si_confonde_con_quella_causale(monkeypatch):
    """Due obiettivi diversi danno due quantita' diverse: il T5 si misura sulla
    span corruption, e il risultato porta scritto quale delle due e'."""
    from hvdc.tapt import perplexity as Pm
    from hvdc.tapt import data as D
    from hvdc.tapt import train as T

    assert T.e_seq2seq("t5gemma2")
    assert not T.e_seq2seq("gemma3") and not T.e_seq2seq("gemma4")

    chiamate = []
    finto = lambda nome: (lambda *a, **k: chiamate.append(nome) or P.Accumulatore().aggiungi(1.0, 1))
    monkeypatch.setattr(Pm, "perplessita_span", finto("span"))
    monkeypatch.setattr(T, "perplessita_causale", finto("causale"))
    monkeypatch.setattr(T.H, "carica_testi", lambda parte: ["x"])
    monkeypatch.setattr(T.H, "carica", lambda parte: ["s0"])
    monkeypatch.setattr(D, "sentinelle_di", lambda tok: [1000])
    monkeypatch.setattr(D, "inizio_decoder", lambda tok, config: 2)

    assert "span" in T.misura_holdout("t5gemma2", None, None)["obiettivo"]
    assert T.misura_holdout("gemma3", None, None)["obiettivo"] == "causale"
    assert chiamate == ["span", "causale"]


def test_la_maschera_della_misura_e_fissa_quella_dell_addestramento_no():
    """Fissa nella misura, o "prima" e "dopo" ricostruirebbero pezzi diversi;
    diversa a ogni epoca nell'addestramento, o il T5 vedrebbe sempre lo stesso
    15 % di ogni sogno. Riproducibile in entrambi i casi."""
    from hvdc.tapt import data as D

    ids, sentinelle = list(range(10, 210)), list(range(1000, 1064))
    misura = D.corrompi(ids, "sogno-1", sentinelle)
    assert misura == D.corrompi(ids, "sogno-1", sentinelle)

    per_epoca = [D.corrompi(ids, "sogno-1", sentinelle, epoca=e) for e in range(1, 6)]
    assert per_epoca[0] == D.corrompi(ids, "sogno-1", sentinelle, epoca=1)
    assert len({tuple(b) for _, b in per_epoca}) == 5
    assert all(b != misura[1] for _, b in per_epoca)

    # in cinque epoche si ricostruisce ben piu' del 15 % del sogno
    visti = set()
    for e in range(1, 6):
        for a, b in P.maschera_span(len(ids), P.seme_del_sogno("sogno-1", e)):
            visti.update(range(a, b))
    assert len(visti) / len(ids) > 0.4


def test_la_perplessita_del_t5_conta_solo_il_testo_nascosto():
    """Le sentinelle nel bersaglio sono prevedibili per costruzione: contarle
    abbasserebbe la perplessita' senza dire nulla sull'adattamento."""
    from types import SimpleNamespace

    import torch

    from hvdc.tapt import data as D

    V = 1100
    sentinelle = list(range(1000, 1064))

    class Tok:
        pad_token_id = 0

        def __call__(self, testo, truncation=True, max_length=None):
            return {"input_ids": [int(t) for t in testo.split()]}

    class Uniforme(torch.nn.Module):
        def forward(self, input_ids, attention_mask, labels, decoder_input_ids):
            return SimpleNamespace(logits=torch.zeros(*labels.shape, V))

        def eval(self):
            return self

    testi = [" ".join(str(10 + i) for i in range(n)) for n in (60, 80, 100)]
    sogni = ["a", "b", "c"]
    acc = P.perplessita_span(Uniforme(), Tok(), testi, sogni, sentinelle, 2, batch=2)

    nascosti = 0
    for t, s in zip(testi, sogni):
        _, bersaglio = D.corrompi([int(x) for x in t.split()], s, sentinelle)
        nascosti += sum(1 for x in bersaglio if x not in sentinelle)
    assert acc.token == nascosti
    # logit uniformi: la perplessita' e' la dimensione del vocabolario
    assert acc.perplessita == pytest.approx(V, rel=1e-4)


# --- pipeline dei dati ------------------------------------------------------
#
# Il punto in cui un errore non fa rumore: un padding che entra nella perdita o
# un'etichetta spostata di una posizione non fanno fallire l'addestramento, fanno
# solo scendere una curva un po' diversamente. Verificabile senza GPU.

def test_il_padding_non_entra_nelle_etichette():
    """Altrimenti il modello impara a predire il riempimento -- e siccome il
    riempimento e' frequentissimo, lo impara bene."""
    pytest.importorskip("torch")
    from hvdc.tapt import data as D

    b = D.collaziona_causale([[1, 2, 3], [4, 5]], pad_id=0)
    assert b["labels"].tolist() == [[1, 2, 3], [4, 5, D.IGNORA]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_le_etichette_causali_sono_gli_input():
    """Lo spostamento di una posizione lo fa il modello, non il collator:
    farlo due volte disallineerebbe bersaglio e previsione."""
    pytest.importorskip("torch")
    from hvdc.tapt import data as D

    b = D.collaziona_causale([[7, 8, 9]], pad_id=0)
    assert b["labels"].tolist() == b["input_ids"].tolist()


def test_i_lotti_coprono_tutto_e_raggruppano():
    from hvdc.tapt import data as D

    seq = [list(range(n)) for n in (5, 300, 3, 120, 7, 9)]
    lotti = D.lotti_per_lunghezza(seq, 2)
    assert sorted(i for l in lotti for i in l) == list(range(len(seq)))
    for l in lotti:
        lung = [len(seq[i]) for i in l]
        assert max(lung) - min(lung) <= 180


def test_l_ordine_dei_lotti_e_mescolato_ma_riproducibile():
    """Senza mescolare, ogni epoca comincia dai sogni corti e finisce con i
    lunghi: la dimensione del gradiente sarebbe correlata al momento dell'epoca."""
    from hvdc.tapt import data as D

    seq = [list(range(n)) for n in range(1, 41)]
    a = D.lotti_per_lunghezza(seq, 4, mescola_seed=1)
    b = D.lotti_per_lunghezza(seq, 4, mescola_seed=1)
    ordinati = D.lotti_per_lunghezza(seq, 4)
    assert a == b
    assert a != ordinati
    assert sorted(a) == sorted(ordinati)


# --- span corruption --------------------------------------------------------

_SENT = [900, 901, 902, 903, 904, 905, 906, 907, 908, 909]


def test_la_corruzione_e_deterministica():
    from hvdc.tapt import data as D

    ids = list(range(1, 201))
    assert D.corrompi(ids, "alta-0001", _SENT) == D.corrompi(ids, "alta-0001", _SENT)


def test_il_bersaglio_contiene_esattamente_cio_che_e_stato_nascosto():
    from hvdc.tapt import data as D

    ids = list(range(1, 201))
    ingresso, bersaglio = D.corrompi(ids, "alta-0001", _SENT)
    nascosti = [t for t in ids if t not in ingresso]
    nel_bersaglio = [t for t in bersaglio if t not in _SENT]
    assert nel_bersaglio == nascosti


def test_ogni_sentinella_compare_una_volta_per_parte():
    """Una sentinella riusata renderebbe il bersaglio ambiguo."""
    from hvdc.tapt import data as D

    ingresso, bersaglio = D.corrompi(list(range(1, 401)), "x", _SENT)
    usate = [t for t in ingresso if t in _SENT]
    assert usate == sorted(set(usate))
    assert [t for t in bersaglio if t in _SENT] == usate


def test_ingresso_e_bersaglio_ricostruiscono_la_sequenza():
    from hvdc.tapt import data as D

    ids = list(range(1, 301))
    ingresso, _ = D.corrompi(ids, "y", _SENT)
    # il testo in chiaro resta nell'ordine originale
    chiaro = [t for t in ingresso if t not in _SENT]
    assert chiaro == [t for t in ids if t in chiaro]


def test_senza_sentinelle_sufficienti_si_corrompe_meno_non_di_piu():
    from hvdc.tapt import data as D

    ingresso, bersaglio = D.corrompi(list(range(1, 401)), "z", [900])
    assert sum(1 for t in ingresso if t == 900) == 1
    assert bersaglio[0] == 900


def test_una_sequenza_troppo_corta_passa_intatta():
    from hvdc.tapt import data as D

    ingresso, bersaglio = D.corrompi([5], "w", _SENT)
    assert ingresso == [5] and bersaglio == []


def test_il_padding_non_entra_nelle_etichette_del_seq2seq():
    pytest.importorskip("torch")
    from hvdc.tapt import data as D

    b = D.collaziona_span([{"ingresso": [1, 2], "bersaglio": [9, 8, 7]},
                           {"ingresso": [3], "bersaglio": [6]}], pad_id=0)
    assert b["labels"].tolist() == [[9, 8, 7], [6, D.IGNORA, D.IGNORA]]
    assert b["attention_mask"].tolist() == [[1, 1], [1, 0]]


def test_un_tokenizer_senza_sentinelle_solleva():
    """Inventare id plausibili darebbe un bersaglio fatto di token qualsiasi, e
    l'addestramento non se ne accorgerebbe."""
    from hvdc.tapt import data as D

    class _Senza:
        unk_token_id = 3

        def convert_tokens_to_ids(self, t):
            return 3

    with pytest.raises(RuntimeError, match="nessuna famiglia di sentinelle"):
        D.sentinelle_di(_Senza())


def test_uno_smoke_run_e_marcato_come_tale():
    """Il `limite` non e' un parametro di comodo: e' cio' che distingue una
    prova meccanica da un run i cui numeri possono essere riportati."""
    import inspect

    from hvdc.tapt import train as T

    assert "limite" in inspect.signature(T.addestra).parameters
    assert inspect.signature(T.addestra).parameters["limite"].default is None
    assert "limite" in inspect.getsource(T.smoke)
    # registra() e' l'unica via verso perplexity.json, e smoke non la chiama
    assert "registra" not in inspect.getsource(T.smoke)


# --- lo smoke run -----------------------------------------------------------

def test_la_sequenza_dello_smoke_e_completa():
    """Il conteggio degli attesi in `main` deve seguire i controlli scritti.

    E' il test che allo spike mancava: se si aggiunge un controllo e si scorda
    il conteggio, una sequenza interrotta a meta' passa per completa.
    """
    import inspect

    from hvdc.tapt import smoke as S

    sorgente = inspect.getsource(S.prova)
    controlli = sorgente.count("Esito(")
    opzionali = inspect.getsource(S.prova).count("if fondi:")
    assert controlli == 8 and opzionali == 1, controlli
    assert "attesi = 8 if a.fondi else 7" in inspect.getsource(S.main)


def test_lo_smoke_dichiara_di_non_essere_riportabile():
    """Con la ragione scritta, non come prudenza generica.

    Una delle due ragioni originali e' caduta alla prova dei fatti: il T4 di
    Kaggle riporta bf16 nativo, non emulato. Il test verifica che la regola
    poggi su quelle che reggono -- throughput non trasferibile, e hardware che
    non puo' variare fra i modelli confrontati.
    """
    from hvdc.tapt import smoke as S

    testo = S.__doc__.lower()
    assert "non e' trasferibile" in testo
    assert "stesso hardware" in testo or "variare hardware" in testo
    assert "non regge" in testo, "la ragione caduta va segnata come tale"


def test_l_ambiente_segnala_le_dipendenze_mancanti():
    from hvdc.tapt import smoke as S

    a = S.ambiente()
    for chiave in ("torch", "transformers", "peft", "bitsandbytes"):
        assert chiave in a
    assert a["precisione base"].startswith("nf4")
    assert a["finestra"] == 1024


def test_il_checkpoint_di_smoke_non_si_confonde_con_uno_vero():
    import inspect

    from hvdc.tapt import smoke as S

    assert "_smoke" in inspect.getsource(S.prova)


def test_l_ambiente_dichiara_lo_stato_del_token_hf():
    """Il 401 su repo gated non distingue fra token assente, token senza
    permesso e account non approvato. Il blocco d'ambiente deve dire almeno
    quale delle tre si puo' escludere subito."""
    from hvdc.tapt import smoke as S

    a = S.ambiente()
    assert a["HF_TOKEN"] in ("presente", "ASSENTE")
    if a["HF_TOKEN"] == "presente":
        assert "autenticato come" in a


def test_le_sentinelle_ripiegano_su_unused_quando_extra_id_manca():
    """T5Gemma 2 condivide il tokenizer di Gemma (F15), che di `<extra_id_N>`
    non ne ha mai avuti. Ha pero' 6241 `<unusedN>`, riservati e mai addestrati.
    Scoperto dallo smoke run, non dedotto."""
    from hvdc.tapt import data as D

    class _ComeGemma:
        unk_token_id = 3

        def convert_tokens_to_ids(self, t):
            if t.startswith("<unused"):
                return 6 + int(t[len("<unused"):-1])
            return self.unk_token_id

    assert D.sentinelle_di(_ComeGemma(), 4) == [6, 7, 8, 9]


def test_extra_id_ha_la_precedenza_quando_c_e():
    """Un modello che ha le sentinelle di T5 e' stato pre-addestrato con
    quelle: vanno preferite a una convenzione inventata da noi."""
    from hvdc.tapt import data as D

    class _ComeT5:
        unk_token_id = 3

        def convert_tokens_to_ids(self, t):
            if t.startswith("<extra_id_"):
                return 100 + int(t[len("<extra_id_"):-1])
            if t.startswith("<unused"):
                return 6 + int(t[len("<unused"):-1])
            return self.unk_token_id

    assert D.sentinelle_di(_ComeT5(), 3) == [100, 101, 102]


def test_i_decoder_input_ids_sono_le_etichette_spostate():
    """Lo spostamento si fa una volta sola. Farlo qui e dentro il modello
    disallineerebbe previsione e bersaglio senza che nulla lo segnali."""
    pytest.importorskip("torch")
    from hvdc.tapt import data as D

    b = D.collaziona_span([{"ingresso": [1, 2], "bersaglio": [9, 8, 7]}],
                          pad_id=0, inizio=2)
    assert b["labels"].tolist() == [[9, 8, 7]]
    assert b["decoder_input_ids"].tolist() == [[2, 9, 8]]
    assert b["decoder_input_ids"].shape == b["labels"].shape


def test_senza_inizio_il_collator_non_inventa_il_decoder():
    """Se `decoder_start_token_id` non c'e' e non glielo passiamo, meglio
    nessun `decoder_input_ids` che uno costruito su un default sconosciuto."""
    pytest.importorskip("torch")
    from hvdc.tapt import data as D

    b = D.collaziona_span([{"ingresso": [1], "bersaglio": [9]}], pad_id=0)
    assert "decoder_input_ids" not in b


def test_l_inizio_del_decoder_ripiega_sul_bos():
    """T5Gemma 2 non dichiara `decoder_start_token_id` da nessuna parte."""
    from hvdc.tapt import data as D

    class _Tok:
        bos_token_id = 2

    class _Config:
        decoder_start_token_id = 7

    assert D.inizio_decoder(_Tok()) == 2
    assert D.inizio_decoder(_Tok(), _Config()) == 7


def _ciclo_finto(monkeypatch, radice, visti=None, INIZIO=2, misura=None):
    """Il ciclo vero di `addestra`, con modello, dati e misura finti, su CPU.

    Il modello salva un adapter vero in safetensors, e peft e' sostituito dal
    minimo che serve a ricaricarlo: cosi' anche la ripresa gira davvero.
    """
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from hvdc.tapt import data as D
    from hvdc.tapt import train as T

    class Finto(torch.nn.Module):
        config = None

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, **lotto):
            if visti is not None:
                # anche modalita' e un'estrazione casuale: e' cio' che una
                # misura intermedia potrebbe disturbare senza che i dati cambino
                visti.append({**{k: v.clone() for k, v in lotto.items()},
                              "_train": self.training, "_caso": torch.rand(1).item()})
            return SimpleNamespace(loss=(self.w * 1.0).sum())

        def save_pretrained(self, percorso):
            Path(percorso).mkdir(parents=True, exist_ok=True)
            save_file({"w": self.w.detach().clone()},
                      str(Path(percorso) / "adapter_model.safetensors"))

    peft = ModuleType("peft")
    peft.set_peft_model_state_dict = lambda m, sd: m.w.data.copy_(sd["w"])
    monkeypatch.setitem(sys.modules, "peft", peft)

    sequenze = [list(range(10, 10 + n)) for n in (40, 45, 50, 55)]
    misure = iter([3.0, 2.5, 2.4, 2.6, 2.45, 2.7, 2.8])
    monkeypatch.setattr(T, "carica", lambda chiave: (Finto(), SimpleNamespace(pad_token_id=0)))
    monkeypatch.setattr(T, "prepara_peft", lambda chiave, m: (m, {"linguaggio": 1}))
    monkeypatch.setattr(T, "misura_holdout", misura or (lambda *a, **k: {
        "obiettivo": "finto", "perplessita": next(misure), "token": 1, "sogni": 1}))
    monkeypatch.setattr(T.H, "carica_testi", lambda parte: ["x"] * len(sequenze))
    monkeypatch.setattr(T.H, "carica", lambda parte: [f"s{i}" for i in range(len(sequenze))])
    monkeypatch.setattr(D, "tokenizza", lambda tok, testi, max_length: sequenze)
    monkeypatch.setattr(D, "sentinelle_di", lambda tok: list(range(1000, 1064)))
    monkeypatch.setattr(D, "inizio_decoder", lambda tok, config: INIZIO)
    return T


def test_il_ciclo_del_t5_passa_al_decoder_il_token_di_partenza(monkeypatch):
    """Il cronometro dell'epoca si chiamava `inizio` come il token di partenza
    del decoder, e lo sovrascriveva prima del primo lotto: T5Gemma 2 avrebbe
    ricevuto un timestamp come primo token di ogni bersaglio. I test sulle
    singole funzioni non potevano vederlo, perche' ognuna era corretta.
    """
    import tempfile
    from pathlib import Path

    import torch

    visti = []
    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, Path(d), visti)
        T.addestra("t5gemma2", epoche=2, batch=2, accumulo=1, device="cpu",
                   radice=Path(d))

    assert visti, "il ciclo non ha chiamato il modello"
    for lotto in visti:
        dec = lotto["decoder_input_ids"]
        assert dec.dtype == torch.long
        assert (dec[:, 0] == 2).all(), dec[:, 0]


def test_il_t5_vede_una_maschera_nuova_a_ogni_epoca(monkeypatch):
    """Con la maschera fissa, il T5 ricostruirebbe per tutte le epoche lo
    stesso 15 % di ogni sogno, mentre i due Gemma imparano da tutti i token."""
    import tempfile
    from pathlib import Path

    visti = []
    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, Path(d), visti)
        T.addestra("t5gemma2", epoche=2, batch=4, accumulo=1, device="cpu",
                   radice=Path(d))
    # un lotto per epoca, con tutti e quattro i sogni nello stesso ordine
    assert len(visti) == 2
    assert not visti[0]["labels"].equal(visti[1]["labels"])


def test_l_epoca_zero_e_il_prima_e_non_viene_scelta(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, Path(d))
        esito = T.addestra("gemma3", epoche=3, batch=2, accumulo=1, device="cpu",
                           radice=Path(d), frazioni=())
    # misure: epoca 0 -> 3.0, 1 -> 2.5, 2 -> 2.4, 3 -> 2.6
    assert [v["epoca"] for v in esito["storia"]] == [0, 1, 2, 3]
    assert esito["storia"][0]["perdita"] is None
    assert esito["epoca_migliore"] == 2
    assert T.migliore([{"epoca": 0, "holdout": {"perplessita": 1.0}}]) is None


def test_un_run_interrotto_riparte_dall_ultima_epoca_completa(monkeypatch):
    """Un job fermato dal limite delle 24 ore non deve rifare le epoche fatte,
    ne' perdere la loro storia, ne' rimisurare il "prima"."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        radice = Path(d)
        T = _ciclo_finto(monkeypatch, radice)
        T.addestra("gemma3", epoche=2, batch=2, accumulo=1, device="cpu",
                   radice=radice)
        # un'epoca 3 lasciata a meta': l'adapter c'e', storia e ottimizzatore no
        (radice / "epoca3").mkdir()
        (radice / "epoca3" / "adapter_model.safetensors").write_bytes(b"")
        assert T.ultima_epoca_completa(radice, 5) == 2
        # il checkpoint intermedio non ha l'ottimizzatore: non e' un punto di ripresa
        assert (radice / "epoca0.5" / "adapter_model.safetensors").exists()
        assert not T._completa(radice / "epoca0.5")

        visti = []
        T = _ciclo_finto(monkeypatch, radice, visti)
        esito = T.addestra("gemma3", epoche=3, batch=2, accumulo=1, device="cpu",
                           radice=radice, riprendi=True)

    # il punto dentro l'epoca 1 resta nella storia ripresa, senza essere rifatto
    assert [v["epoca"] for v in esito["storia"]] == [0, 0.5, 1, 2, 3]
    # solo l'epoca 3 e' stata addestrata: due lotti da due sogni
    assert len(visti) == 2


def test_una_prova_non_finisce_nei_risultati():
    from hvdc.tapt import train as T

    with pytest.raises(ValueError, match="limite"):
        T.registra("gemma3", {"limite": 32})


def test_il_fine_tuning_trova_i_pesi_che_la_fusione_scrive(monkeypatch):
    """`fondi` e `carica(da_tapt=True)` devono parlare dello stesso posto.

    Scrivevano in `epocaN_merged` e leggevano da `merged`, e la fusione non
    salvava il tokenizer che il caricamento cerca li': il fine-tuning dopo il
    TAPT sarebbe fallito al primo passo, dopo ore di pre-training. Lo smoke non
    poteva accorgersene, perche' il fine-tuning partiva dal modello base.
    """
    import sys
    import tempfile
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    import transformers

    from hvdc.tapt import train as T

    scritti, letti = {}, []

    class Salvabile:
        def __init__(self, tipo):
            self.tipo = tipo

        def save_pretrained(self, dove):
            Path(dove).mkdir(parents=True, exist_ok=True)
            scritti.setdefault(Path(dove), []).append(self.tipo)

    class Unito(Salvabile):
        def merge_and_unload(self):
            return self

    peft = ModuleType("peft")
    peft.PeftModel = SimpleNamespace(from_pretrained=lambda base, src: Unito("pesi"))
    monkeypatch.setitem(sys.modules, "peft", peft)

    def leggi(tipo):
        def f(repo, **kw):
            letti.append((tipo, str(repo)))
            return Salvabile(tipo)
        return staticmethod(f)

    for nome in ("AutoModelForCausalLM", "AutoModelForSeq2SeqLM"):
        monkeypatch.setattr(transformers, nome,
                            type(nome, (), {"from_pretrained": leggi("pesi")}))
    monkeypatch.setattr(transformers, "AutoTokenizer",
                        type("T", (), {"from_pretrained": leggi("tokenizer")}))
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **kw: kw)

    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(T, "CHECKPOINTS", Path(d))
        dove = T.fondi("gemma3", 3)
        assert set(scritti[dove]) == {"pesi", "tokenizer"}
        assert '"epoca": 3' in (dove / "origine.json").read_text(encoding="utf-8")

        letti.clear()
        T.carica("gemma3", da_tapt=True)
        assert {r for _, r in letti} == {str(dove)}


# --- perdita per sogno e bootstrap del delta ---------------------------------

def test_le_perdite_per_sogno_ricompongono_il_totale(giocattolo):
    """Il bootstrap ricampiona i sogni: se la scomposizione per sogno non
    ricomponesse il totale, l'intervallo sarebbe attorno a un altro numero."""
    modello, tok = giocattolo
    testi = ["breve", "un sogno un po' piu' lungo di quello prima", "x" * 120]
    sogni = ["a", "b", "c"]
    for b in (1, 2, 8):
        acc = P.perplessita_causale(modello, tok, testi, batch=b, ids_sogni=sogni)
        assert set(acc.per_sogno) == set(sogni)
        assert sum(v[0] for v in acc.per_sogno.values()) == pytest.approx(acc.nll, rel=1e-6)
        assert sum(v[1] for v in acc.per_sogno.values()) == acc.token
        # ogni sogno ha i suoi token, indipendentemente da chi gli sta nel lotto
        assert acc.per_sogno["a"][1] == len(tok("breve")["input_ids"]) - 1


def _storia(per_epoca):
    """per_epoca: {epoca: {sogno: (nll, token)}} -> la storia di `addestra`."""
    return [{"epoca": e, "holdout": {"per_sogno": {s: list(v) for s, v in d.items()}}}
            for e, d in per_epoca.items()]


def test_il_delta_e_quello_della_scelta_e_l_intervallo_lo_contiene():
    import math

    sogni = [f"s{i}" for i in range(60)]
    storia = _storia({
        0: {s: (3.0 * 10, 10) for s in sogni},
        1: {s: (2.5 * 10, 10) for s in sogni},
        2: {s: (2.2 * 10, 10) for s in sogni},
        3: {s: (2.4 * 10, 10) for s in sogni},
    })
    d = P.delta_bootstrap(storia)
    assert d["epoca_scelta"] == 2
    assert d["delta_relativo"] == pytest.approx(math.exp(2.2) / math.exp(3.0) - 1)
    # dati identici per ogni sogno: nessuna variabilita', l'intervallo e' il punto
    assert d["ic_basso"] == pytest.approx(d["delta_relativo"])
    assert d["ic_alto"] == pytest.approx(d["delta_relativo"])
    assert d["frequenza_scelta"][2] == 1.0


def test_la_scelta_viene_rifatta_in_ogni_ricampionamento():
    """Due epoche quasi pari, ciascuna migliore su meta' dei sogni: un
    intervallo che fissasse la scelta sceglierebbe sempre la stessa. Rifarla
    fa comparire entrambe, ed e' cosi' che l'ottimismo della scelta entra
    nell'intervallo."""
    import random

    rng = random.Random(1)
    sogni = [f"s{i}" for i in range(200)]
    meta = set(sogni[:100])
    storia = _storia({
        0: {s: (30.0, 10) for s in sogni},
        1: {s: ((24.0 if s in meta else 26.0) + rng.uniform(-1, 1), 10) for s in sogni},
        2: {s: ((26.0 if s in meta else 24.0) + rng.uniform(-1, 1), 10) for s in sogni},
    })
    d = P.delta_bootstrap(storia)
    assert d["frequenza_scelta"][1] > 0.1 and d["frequenza_scelta"][2] > 0.1
    assert sum(d["frequenza_scelta"].values()) == pytest.approx(1.0)
    assert d["ic_basso"] <= d["delta_relativo"] <= d["ic_alto"]
    assert d["ic_basso"] < d["ic_alto"]
    # riproducibile
    assert P.delta_bootstrap(storia) == d


def test_il_delta_rifiuta_epoche_misurate_su_sogni_diversi():
    storia = _storia({0: {"a": (1.0, 1), "b": (1.0, 1)}, 1: {"a": (1.0, 1)}})
    with pytest.raises(ValueError, match="sogni diversi"):
        P.delta_bootstrap(storia)
    with pytest.raises(ValueError, match="epoca 0"):
        P.delta_bootstrap(_storia({1: {"a": (1.0, 1)}}))


def test_i_punti_intermedi_cadono_dove_dichiarato_sul_run_vero():
    from hvdc.tapt import train as T

    # le dimensioni del run di Gemma 3: 16.705 sogni, lotti da 4, accumulo 4
    punti = T.punti_intermedi(4177, 4)
    assert list(punti.values()) == [0.25, 0.5, 0.75]
    assert all(lotto % 4 == 0 for lotto in punti)


def test_i_punti_intermedi_riportano_la_posizione_raggiunta():
    """Su pochi lotti 0.25 e 0.5 cadono sullo stesso passo: un punto solo, con
    l'etichetta vera. La fine dell'epoca non e' un punto intermedio."""
    from hvdc.tapt import train as T

    assert T.punti_intermedi(2, 1) == {1: 0.5}
    assert T.punti_intermedi(8, 4) == {4: 0.5}
    assert T.punti_intermedi(3, 4) == {}
    assert T.punti_intermedi(100, 1, ()) == {}


def test_i_nomi_delle_epoche():
    from hvdc.tapt import train as T

    assert T.nome_epoca(1) == "epoca1"
    assert T.nome_epoca(1.0) == "epoca1"
    assert T.nome_epoca(0.25) == "epoca0.25"
    assert T.percorso_checkpoint("gemma3", 0.5).name == "epoca0.5"


def test_un_punto_dentro_la_prima_epoca_puo_essere_scelto(monkeypatch):
    """E' il caso del primo run di Gemma 3: il minimo prima della fine
    dell'epoca 1, dove misurando solo a fine epoca nessuno guardava."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, Path(d))
        esito = T.addestra("gemma3", epoche=2, batch=2, accumulo=1, device="cpu",
                           radice=Path(d))
        assert [v["epoca"] for v in esito["storia"]] == [0, 0.5, 1, 2]
        assert (Path(d) / "epoca0.5" / "adapter_model.safetensors").exists()
        assert esito["storia"][1]["perdita"] is not None
    # 0 -> 3.0, 0.5 -> 2.5, 1 -> 2.4, 2 -> 2.6
    assert esito["epoca_migliore"] == 1
    assert T.migliore([{"epoca": 0, "holdout": {"perplessita": 3.0}},
                       {"epoca": 0.5, "holdout": {"perplessita": 2.0}},
                       {"epoca": 1, "holdout": {"perplessita": 2.4}}]) == 0.5


def test_misurare_dentro_l_epoca_non_cambia_l_addestramento(monkeypatch):
    """La misura mette il modello in eval e puo' consumare il generatore. Se non
    si rimette tutto com'era, il resto dell'epoca 1 gira senza dropout o con
    un'altra sequenza casuale, e il run nuovo non e' piu' confrontabile col
    vecchio: la fine dell'epoca 1 deve ridare lo stesso numero."""
    import tempfile
    from pathlib import Path

    import torch

    def misura_che_disturba(chiave, modello, *a, **k):
        modello.eval()
        torch.rand(5)
        return {"obiettivo": "finto", "perplessita": 1.0, "token": 1, "sogni": 1}

    corse = {}
    for frazioni in ((), (0.5,)):
        visti = []
        with tempfile.TemporaryDirectory() as d:
            T = _ciclo_finto(monkeypatch, Path(d), visti, misura=misura_che_disturba)
            T.addestra("gemma3", epoche=2, batch=1, accumulo=1, device="cpu",
                       radice=Path(d), frazioni=frazioni)
        corse[frazioni] = visti
    senza, con = corse[()], corse[(0.5,)]
    assert len(senza) == len(con) == 8
    assert all(v["_train"] for v in con)
    assert [v["_caso"] for v in con] == [v["_caso"] for v in senza]


def test_il_delta_non_confonde_un_punto_intermedio_col_prima():
    """`int(0.5)` e' 0: la scelta riportata sarebbe stata il "prima", che per
    definizione non e' mai candidato."""
    sogni = [f"s{i}" for i in range(20)]
    storia = _storia({
        0: {s: (30.0, 10) for s in sogni},
        0.5: {s: (22.0, 10) for s in sogni},
        1: {s: (24.0, 10) for s in sogni},
    })
    d = P.delta_bootstrap(storia)
    assert d["epoca_scelta"] == 0.5
    assert d["frequenza_scelta"] == {0.5: 1.0, 1: 0.0}


def test_un_lotto_di_sogni_troppo_corti_non_ferma_il_t5(monkeypatch):
    """Il run vero di T5Gemma 2 si e' fermato a meta' dell'epoca 1: i lotti sono
    per lunghezza, quattro sogni di tre token sono finiti insieme, nessuno aveva
    niente da nascondere, e le etichette avevano larghezza zero. Nella misura
    quei sogni erano gia' esclusi; nell'addestramento no."""
    import tempfile
    from pathlib import Path

    from hvdc.tapt import data as D

    visti = []
    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, Path(d), visti)
        sequenze = [[11, 12], [13, 14], list(range(10, 50)), list(range(10, 55))]
        monkeypatch.setattr(D, "tokenizza", lambda tok, testi, max_length: sequenze)
        monkeypatch.setattr(T.H, "carica_testi", lambda parte: ["x"] * 4)
        monkeypatch.setattr(T.H, "carica", lambda parte: [f"s{i}" for i in range(4)])
        esito = T.addestra("t5gemma2", epoche=1, batch=2, accumulo=1, device="cpu",
                           radice=Path(d), frazioni=())
    # il lotto dei due corti salta, quello dei due lunghi no
    assert len(visti) == 1
    assert visti[0]["labels"].shape[0] == 2
    assert esito["storia"][-1]["perdita"] is not None


def _storia_con_collection():
    """Due collection, venti sogni ciascuna; il minimo all'epoca 1, poi risale."""
    storia, collection = [], {}
    for e, fattore in ((0, 3.0), (1, 2.0), (2, 2.5)):
        per = {}
        for c in ("A", "B"):
            for i in range(20):
                s = f"{c}{i}"
                collection[s] = c
                lung = 10 + i
                # B peggiora il doppio di A dopo il minimo
                f = fattore if e < 2 or c == "A" else 3.0
                per[s] = [f * lung, lung]
        storia.append({"epoca": e, "perdita": None, "secondi": 0,
                       "holdout": {"perplessita": 1.0, "per_sogno": per}})
    return storia, collection


def test_la_diagnosi_vede_dove_risale_la_perplessita():
    from hvdc.tapt import report as R

    storia, collection = _storia_con_collection()
    dg = R.diagnosi(storia, 1, collection, {"A": 100, "B": 300})
    assert dg["sogni"] == 40
    assert dg["quota_peggiorati"] == 1.0
    assert dg["minimi"] == {1: 2}
    assert dg["ultima"] == 2
    assert len(dg["per_lunghezza"]) == 4


def test_il_report_si_scrive_dai_risultati(monkeypatch):
    import tempfile
    from pathlib import Path

    from hvdc.tapt import report as R

    storia, collection = _storia_con_collection()
    risultati = {"gemma3": {
        "obiettivo": "causale", "prima": {"perplessita": 20.0},
        "dopo": {"perplessita": 7.4}, "epoca_migliore": 1, "scheda": "NVIDIA A40",
        "delta": {"delta_relativo": -0.632, "ic_basso": -0.64, "ic_alto": -0.62,
                  "frequenza_scelta": {"1": 1.0, "2": 0.0}}}}
    dg = {"gemma3": R.diagnosi(storia, 1, collection, {"A": 100, "B": 300})}
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(R, "TAPT_REPORT", Path(d) / "tapt_report.md")
        testo = R.scrivi(risultati, {"gemma3": {2e-4: storia}}, dg).read_text(encoding="utf-8")
    # senza "lr" e' un risultato di prima della griglia: il learning rate di partenza
    assert "| gemma3 | causale | 20,00 | 2e-4 | 1 | 7,40 | -63,2 % | [-64,0 %, -62,0 %] | 100,0 % |" in testo
    assert "Non modificare a mano" in testo
    # l'epoca scelta e' in grassetto nella curva
    assert "| 1 | **1,000** | — |" in testo


def _run_finto(per_epoca, scheda="NVIDIA A40"):
    """{epoca: nll per token uguale per tutti i sogni} -> storia di un run."""
    sogni = [f"s{i}" for i in range(30)]
    return [{"epoca": e, "perdita": None, "secondi": 60, "scheda": scheda,
             "holdout": {"obiettivo": "causale", "perplessita": float(__import__("math").exp(x)),
                         "token": 300, "sogni": 30,
                         "per_sogno": {s: [x * 10, 10] for s in sogni}}}
            for e, x in per_epoca.items()]


def test_la_scelta_e_fra_learning_rate_ed_epoche_insieme():
    """Il minimo puo' stare in un altro run: la scelta guarda tutti i candidati,
    e l'intervallo la rifa' su tutti."""
    from hvdc.tapt import run as RUN

    storie = {2e-4: _run_finto({0: 3.0, 0.75: 2.5, 1: 2.6}),
              1e-4: _run_finto({0: 3.0, 0.75: 2.7, 1: 2.4, 2: 2.45})}
    misure, scheda = RUN.seleziona("gemma3", storie)
    assert (misure["lr"], misure["epoca_migliore"]) == (1e-4, 1)
    assert misure["delta"]["epoca_scelta"] == "1e-04@1"
    assert misure["delta"]["frequenza_scelta"]["1e-04@1"] == 1.0
    assert set(misure["curve"]) == {"0.0002", "0.0001"}
    assert scheda == "NVIDIA A40"
    # un "prima" solo: e' lo stesso modello per ogni learning rate
    assert sum(v["epoca"] == 0 for v in RUN.candidati(storie)) == 1


def test_la_scelta_rifiuta_run_su_schede_diverse():
    from hvdc.tapt import run as RUN

    storie = {2e-4: _run_finto({0: 3.0, 1: 2.5}),
              1e-4: _run_finto({0: 3.0, 1: 2.4}, scheda="Tesla V100")}
    with pytest.raises(RuntimeError, match="schede diverse"):
        RUN.seleziona("gemma3", storie)


def test_i_run_di_prima_della_griglia_prendono_la_scheda_registrata():
    """Le storie dei primi run non scrivevano la scheda in ogni voce."""
    from hvdc.tapt import run as RUN

    vecchia = _run_finto({0: 3.0, 1: 2.5})
    for v in vecchia:
        del v["scheda"]
    storie = {2e-4: vecchia, 1e-4: _run_finto({0: 3.0, 1: 2.4})}
    _, scheda = RUN.seleziona("gemma3", storie, scheda_registrata="NVIDIA A40")
    assert scheda == "NVIDIA A40"


def test_ogni_learning_rate_ha_la_sua_cartella_e_il_fuso_resta_uno():
    from hvdc.tapt import train as T

    assert T.percorso_checkpoint("gemma3", 0.75, 1e-4).parts[-2:] == ("lr1e-04", "epoca0.75")
    assert T.percorso_checkpoint("gemma3", lr=5e-5).name == "lr5e-05"
    assert T.percorso_fuso("gemma3").parent == T.percorso_checkpoint("gemma3")
    assert T.LR in T.LR_GRIGLIA


def test_una_fusione_di_prima_della_griglia_vale_per_il_learning_rate_di_partenza(monkeypatch):
    import json
    import tempfile
    from pathlib import Path

    from hvdc.tapt import run as RUN

    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(RUN.T, "percorso_fuso", lambda chiave: Path(d))
        (Path(d) / "origine.json").write_text(json.dumps({"epoca": 1}), encoding="utf-8")
        assert RUN.gia_fuso("gemma3", 1, RUN.T.LR)
        assert not RUN.gia_fuso("gemma3", 1, 1e-4)


def test_un_learning_rate_fuori_griglia_e_rifiutato():
    """Un punto in piu' per un modello solo gli darebbe un budget diverso."""
    from hvdc.tapt import run as RUN

    with pytest.raises(SystemExit):
        RUN.main(["--model", "gemma3", "--lr", "3e-4"])


def _ciclo_con_curva(monkeypatch, d, curva):
    valori = iter(curva)
    return _ciclo_finto(monkeypatch, d, misura=lambda *a, **k: {
        "obiettivo": "finto", "perplessita": next(valori), "token": 1, "sogni": 1})


def test_un_run_ancora_in_discesa_continua_finche_la_curva_risale(monkeypatch):
    """T5Gemma 2 a 5e-5 scendeva ancora alla quinta epoca: il suo minimo non
    era stato trovato. Si continua un'epoca alla volta, e ci si ferma alla
    prima che non e' piu' il minimo."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_con_curva(monkeypatch, Path(d), [3.0, 2.5, 2.4, 2.3, 2.35, 2.0])
        esito = T.addestra("gemma3", epoche=2, batch=2, accumulo=1, device="cpu",
                           radice=Path(d), frazioni=(), estendi=True)
    assert [v["epoca"] for v in esito["storia"]] == [0, 1, 2, 3, 4]
    assert esito["epoca_migliore"] == 3


def test_l_estensione_si_ferma_al_tetto(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_con_curva(monkeypatch, Path(d), [3.0 - 0.1 * i for i in range(20)])
        monkeypatch.setattr(T, "EPOCHE_TETTO", 4)
        esito = T.addestra("gemma3", epoche=2, batch=2, accumulo=1, device="cpu",
                           radice=Path(d), frazioni=(), estendi=True)
    assert [v["epoca"] for v in esito["storia"]] == [0, 1, 2, 3, 4]


def test_senza_estendi_le_epoche_sono_quelle_chieste(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_con_curva(monkeypatch, Path(d), [3.0, 2.5, 2.4, 2.3])
        esito = T.addestra("gemma3", epoche=2, batch=2, accumulo=1, device="cpu",
                           radice=Path(d), frazioni=())
    assert [v["epoca"] for v in esito["storia"]] == [0, 1, 2]


def test_un_run_esteso_riprende_oltre_le_epoche_chieste(monkeypatch):
    """Il run di T5 a 5e-5 riparte dalla quinta epoca salvata: la ripresa deve
    vederla, e continuare solo se il minimo e' li'."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_con_curva(monkeypatch, Path(d), [3.0, 2.5, 2.4, 2.3])
        T.addestra("gemma3", epoche=3, batch=2, accumulo=1, device="cpu",
                   radice=Path(d), frazioni=())
        assert T.ultima_epoca_completa(Path(d), 2) == 3
        visti = []
        T = _ciclo_finto(monkeypatch, Path(d), visti, misura=(lambda v: (
            lambda *a, **k: {"obiettivo": "finto", "perplessita": next(v),
                             "token": 1, "sogni": 1}))(iter([2.6])))
        esito = T.addestra("gemma3", epoche=3, batch=2, accumulo=1, device="cpu",
                           radice=Path(d), frazioni=(), riprendi=True, estendi=True)
    assert [v["epoca"] for v in esito["storia"]] == [0, 1, 2, 3, 4]
    assert len(visti) == 2   # solo l'epoca 4: due lotti
    assert esito["epoca_migliore"] == 3


def test_i_nomi_dei_learning_rate_non_arrotondano():
    from hvdc.tapt import train as T
    from hvdc.tapt.report import etichetta

    nomi = [T.nome_lr(lr) for lr in T.LR_GRIGLIA]
    assert nomi == ["lr2e-04", "lr1e-04", "lr5e-05", "lr2.5e-05"]
    assert len(set(nomi)) == len(nomi)
    # le etichette dei run gia' registrati restano le stesse
    assert etichetta(1e-4, 2) == "1e-04@2"
