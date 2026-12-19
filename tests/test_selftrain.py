"""Sessione 15: il campione del silver, i conti della confidenza, i pesi."""

import json

import pandas as pd
import pytest

from hvdc.config import CATEGORIES
from hvdc.prompt import target_json
from hvdc.selftrain import campione as C
from hvdc.selftrain import pesi as P
from hvdc.selftrain import pseudo as S
from hvdc.selftrain import verifica as V


# --- campione ---------------------------------------------------------------

@pytest.mark.parametrize("nome,atteso", [
    ("Barb Sanders", "Barb Sanders"), ("Barb Sanders #2", "Barb Sanders"),
    ("Madeline 3: Off-Campus", "Madeline"), ("Phil 1: teens", "Phil"),
    ("Bea 2: a college student", "Bea"),
    # gruppi di persone: restano separati
    ("Miami Home-Lab: Lab", "Miami Home-Lab: Lab"), ("Peruvian men", "Peruvian men"),
])
def test_persona(nome, atteso):
    assert C.persona(nome) == atteso


def test_quote_tetto_e_totale():
    q = C.quote({"a": 1000, "b": 50, "c": 300, "d": 10}, 400)
    assert sum(q.values()) == 400
    assert q["b"] == 50 and q["d"] == 10           # i piccoli entrano interi
    assert abs(q["a"] - q["c"]) <= 1               # i grandi si fermano insieme


def test_quote_sotto_il_totale():
    assert C.quote({"a": 3, "b": 4}, 100) == {"a": 3, "b": 4}


def test_sistematico_copre_le_lunghezze():
    import numpy as np

    righe = pd.DataFrame({"dream_id": [f"x{i:03d}" for i in range(100)],
                          "word_count": range(100)})
    scelti = C.sistematico(righe, 10, np.random.default_rng(0))
    lunghezze = sorted(int(s[1:]) for s in scelti)
    assert len(scelti) == 10
    assert lunghezze[0] < 10 and lunghezze[-1] >= 90   # dai corti ai lunghi


def test_estrai_deterministico_e_con_tetto():
    righe = []
    for coll, n in (("Barb Sanders", 300), ("Barb Sanders #2", 200), ("Kenneth", 250), ("Edna", 20)):
        righe += [{"dream_id": f"{coll}-{i}", "collection_name": coll, "word_count": i}
                  for i in range(n)]
    silver = pd.DataFrame(righe)
    a, qa = C.estrai(silver, totale=200, seed=1)
    b, _ = C.estrai(silver, totale=200, seed=1)
    assert a == b and len(a) == len(set(a)) == 200
    # le due serie di Barb Sanders contano come una persona sola
    assert set(qa) == {"Barb Sanders", "Kenneth", "Edna"}
    assert qa["Edna"] == 20 and qa["Barb Sanders"] == qa["Kenneth"] == 90


def test_estendi_contiene_il_pilota_e_rispetta_il_tetto():
    righe = []
    for coll, n in (("Barb Sanders", 300), ("Barb Sanders #2", 200), ("Kenneth", 250), ("Edna", 20)):
        righe += [{"dream_id": f"{coll}-{i}", "collection_name": coll, "word_count": i}
                  for i in range(n)]
    silver = pd.DataFrame(righe)
    pilota, _ = C.estrai(silver, totale=200, seed=1)
    nuovi, q = C.estendi(silver, pilota, totale=400, seed=1)
    assert len(nuovi) == len(set(nuovi)) == 200 and not set(nuovi) & set(pilota)
    assert nuovi == C.estendi(silver, pilota, totale=400, seed=1)[0]
    assert q == C.quote({"Barb Sanders": 500, "Kenneth": 250, "Edna": 20}, 400)
    tutti = pd.Series(pilota + nuovi).str.replace(r" #2", "", regex=False).str.rsplit("-", n=1).str[0]
    assert tutti.value_counts().to_dict() == q


def test_la_quantita_di_silver_si_sceglie_con_la_soglia():
    from hvdc.selftrain import v2

    assert v2.regola_taglia({5000: 0.50, 10000: 0.515}) == 10000
    assert v2.regola_taglia({5000: 0.50, 10000: 0.509}) == 5000     # entro la soglia: il pilota
    assert v2.regola_taglia({5000: 0.50, 10000: 0.48}) == 5000
    # il pilota tiene i nomi di prima; le altre quantita' li marcano, cosi' non si mescolano
    assert v2.storia_seme("gemma3", 2e-4, 16, 1000).name == "storia_gemma3_v2_lr2e-04_r16_s1000.json"
    assert v2.storia_seme("gemma3", 2e-4, 16, 42, 10000).name == "storia_gemma3_v2_10k_lr2e-04_r16_s42.json"
    assert v2.predizioni("gemma4", 42, 10000, da_tapt=False).name == "predizioni_gemma4_v2base_10k_s42.json"
    assert v2.radice("t5gemma2", "due_fasi", 1e-4, 16, 1000, False, 10000).parent.name == "due_fasi_base_10k"


# --- dove sta ogni categoria nel bersaglio -----------------------------------

def _bersaglio():
    riga = {c: [] for c in CATEGORIES}
    riga.update(char=["1MSA", "1FKA"], emot=["AP D"], set=["IQ"])
    riga["is_9_category_only"] = False
    return target_json(riga)


def test_spans_coprono_ogni_valore():
    testo = _bersaglio()
    s = {c: testo[i:f] for c, i, f in S.spans(testo)}
    assert list(s) == list(CATEGORIES)
    assert s["char"].startswith('["1MSA","1FKA"]')
    assert s["fail"] == "[]}"                         # l'ultimo campo fino alla graffa
    assert json.loads(testo)                          # il testo e' il bersaglio vero


def test_categoria_dei_token_offsets_a_caratteri():
    testo = _bersaglio()
    offsets = [(i, i + 1) for i in range(len(testo))]   # un token per carattere
    cat = S.categoria_dei_token(offsets, testo)
    assert cat[0] is None                                # la graffa d'apertura
    assert cat[testo.index("1MSA")] == "char"
    assert cat[testo.index("AP D")] == "emot"
    assert cat[testo.index('"fri"') + 1] is None         # la chiave non e' del valore


def test_medie_per_categoria():
    medie, n = S.medie_per_categoria([-1.0, -3.0, -0.5, -9.0], ["char", "char", "emot", None])
    assert medie == {"char": -2.0, "emot": -0.5} and n == {"char": 2, "emot": 1}


def test_accordo_multinsieme():
    greedy = {"char": ["1MSA", "1MSA"], "emot": []}
    campioni = [{"char": ["1MSA", "1MSA"], "emot": []}, {"char": ["1MSA"], "emot": []}]
    assert S.accordo(greedy, campioni) == {"char": 0.5, "emot": 1.0}
    assert S.accordo(greedy, []) is None


# --- verifica e pesi ---------------------------------------------------------

def test_auroc():
    assert V.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert V.auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert V.auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5   # pareggi a meta'
    assert V.auroc([0.3, 0.4], [1, 1]) is None


def test_peso_basso_con_pochi_casi():
    """Stessa F1, ma la categoria stimata su pochi sogni pesa meno."""
    def sogno(tp, fp, fn):
        return {"cats": {"char": (tp, fp, fn)}, "exact": False}

    molti = [sogno(1, 0, 0)] * 140 + [sogno(0, 1, 1)] * 60
    pochi = [sogno(1, 0, 0)] * 7 + [sogno(0, 1, 1)] * 3
    a, b = P.f1_bootstrap(molti, n=300)["char"], P.f1_bootstrap(pochi, n=300)["char"]
    assert a["f1"] == pytest.approx(b["f1"])
    assert b["basso"] < a["basso"]


# --- la loss pesata della v2 ---------------------------------------------------

class _TokCaratteri:
    """Un tokenizer finto: un token per carattere, con gli offset."""
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __call__(self, testo, add_special_tokens=False, truncation=True,
                 max_length=None, return_offsets_mapping=False):
        testo = testo[:max_length] if max_length else testo
        out = {"input_ids": [10 + (ord(c) % 50) for c in testo]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(testo))]
        return out


def _riga_silver(pesi=None, fattore=1.0):
    riga = {c: "[]" for c in CATEGORIES}
    riga.update(dream_id="s1", text="a dream", is_9_category_only=False,
                char='["1MSA"]', emot='["AP D"]')
    if pesi is not None:
        riga.update(pesi=pesi, fattore=fattore)
    return riga


def test_pesi_dei_token_per_categoria_e_fattore():
    from hvdc.finetune import data as D

    pesi = {c: 0.5 for c in CATEGORIES} | {"emot": 0.0}
    e = D.costruisci(_riga_silver(pesi, fattore=0.4), _TokCaratteri())
    assert len(e["pesi"]) == len(e["bersaglio"])
    testo = target_json(_riga_silver())
    assert e["pesi"][testo.index("1MSA")] == pytest.approx(0.2)    # 0,5 x 0,4
    assert e["pesi"][testo.index("AP D")] == 0.0                   # categoria a zero
    assert e["pesi"][0] == pytest.approx(0.4)                      # la graffa: 1 x 0,4
    assert e["pesi"][-1] == pytest.approx(0.4)                     # l'EOS


def test_lotto_di_solo_gold_senza_pesi():
    from hvdc.finetune import data as D

    tok = _TokCaratteri()
    gold = D.costruisci(_riga_silver(), tok)
    sil = D.costruisci(_riga_silver({c: 1.0 for c in CATEGORIES}), tok)
    assert "pesi" not in D.collaziona_causale([gold, gold], 0)
    misto = D.collaziona_causale([gold, sil], 0)
    assert misto["pesi"].shape == misto["labels"].shape
    # pesi a zero esattamente dove le etichette sono ignorate
    assert ((misto["labels"] == D.IGNORA) == (misto["pesi"] == 0)).all()
    s2s = D.collaziona_seq2seq([gold, sil], 0, inizio=1)
    assert s2s["pesi"].shape == s2s["labels"].shape


@pytest.mark.parametrize("seq2seq", [False, True])
def test_perdita_pesata_a_uno_e_la_loss_di_sempre(seq2seq):
    import torch
    import torch.nn.functional as F

    from hvdc.finetune import data as D

    torch.manual_seed(0)
    logits = torch.randn(2, 7, 11)
    etichette = torch.randint(0, 11, (2, 7))
    etichette[0, :3] = D.IGNORA
    pesi = (etichette != D.IGNORA).float()
    if seq2seq:
        atteso = F.cross_entropy(logits.reshape(-1, 11), etichette.reshape(-1), ignore_index=D.IGNORA)
    else:
        atteso = F.cross_entropy(logits[:, :-1].reshape(-1, 11), etichette[:, 1:].reshape(-1),
                                 ignore_index=D.IGNORA)
    assert D.perdita_pesata(logits, etichette, pesi, seq2seq) == pytest.approx(float(atteso), rel=1e-5)
    # meta' peso, meta' loss: non rinormalizza
    assert D.perdita_pesata(logits, etichette, pesi * 0.5, seq2seq) == pytest.approx(float(atteso) / 2, rel=1e-5)


def test_filtro_strutturale():
    from hvdc.selftrain.v2 import passa_filtro

    buono = {"parsato": True, "codici_validi": True, "hcs": [3, 3]}
    assert passa_filtro(buono)
    assert not passa_filtro(buono | {"hcs": [2, 3]})
    assert not passa_filtro(buono | {"codici_validi": False})
    assert not passa_filtro(buono | {"parsato": False})


def test_peso_per_accordo():
    from hvdc.selftrain.v2 import pesi_del_sogno

    pesi = {"char": 0.6, "gf": 0.0}
    assert pesi_del_sogno(pesi, {"accordo_cat": {"char": 0.4, "gf": 1.0}}) == pytest.approx({"char": 0.24, "gf": 0.0})
    assert pesi_del_sogno(pesi, {"accordo_cat": None}) == pesi


# --- la griglia B della v2 (deciso il 2026-10-29) -------------------------------

def _storia(f1, epoche=3):
    return [{"epoca": e, "macro_f1_dev": f1 if e == 2 else f1 - 0.05} for e in range(1, epoche + 1)]


def test_regola_del_pilota(monkeypatch):
    import json
    import tempfile
    from pathlib import Path

    from hvdc.selftrain import v2

    d = Path(tempfile.mkdtemp())
    monkeypatch.setattr(v2, "RISULTATI", d)
    monkeypatch.setattr(v2, "FORMA", d / "forma_v2.json")
    for insieme, due, atteso in ((0.50, 0.495, "due_fasi"),   # entro la soglia: due fasi
                                 (0.52, 0.50, "insieme"),
                                 (0.48, 0.50, "due_fasi")):
        (d / "storia_gemma3_v2_insieme.json").write_text(json.dumps(_storia(insieme)))
        (d / "storia_gemma3_v2_due_fasi.json").write_text(json.dumps(_storia(due)))
        assert v2.decidi_forma() == atteso
        assert v2.forma_scelta() == atteso


def test_griglia_legge_la_condizione_v2():
    import json
    import tempfile
    from pathlib import Path

    from hvdc.finetune import griglia as G
    from hvdc.selftrain import v2

    d = Path(tempfile.mkdtemp())
    p = d / v2.storia_griglia("gemma3", 1e-4, 16).name
    p.write_text(json.dumps(_storia(0.5)))
    run = G.carica_run(d)
    assert ("gemma3", "v2") in run and (1e-4, 16) in run[("gemma3", "v2")]
    # gli altri modelli non hanno ancora la fase 1: si aspetta, come nella v1
    assert G.prossimo_passo(run, "gemma3", "v2")[0] == "attendi"
