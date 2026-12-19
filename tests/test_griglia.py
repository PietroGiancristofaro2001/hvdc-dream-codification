"""La griglia B del fine-tuning (Sessione 13): regole di scelta, cartelle, e il
ciclo con ripresa ed estensione. Niente GPU."""

import json

import pytest

from hvdc.finetune import griglia as G
from hvdc.finetune import train as T


@pytest.fixture(autouse=True)
def _base_a_due_modelli(monkeypatch):
    """Le regole si provano qui su due modelli per condizione, com'era scritta la
    condizione `base` quando questi casi sono nati: la regola non dipende da
    quanti sono, e la condizione vera e' controllata a parte."""
    monkeypatch.setitem(G.MODELLI_PER_CONDIZIONE, "base", ("gemma3", "t5gemma2"))


def _storia(*f1):
    """Una storia con queste Macro F1 per epoca."""
    return [{"epoca": i + 1, "macro_f1_dev": x, "micro_f1_dev": x, "scheda": "NVIDIA A40",
             "f1_per_categoria": {}, "non_parsati": 0} for i, x in enumerate(f1)]


def _run(condizione="tapt", **per_modello):
    """per_modello: {chiave: {(lr, r): migliore Macro F1}}."""
    return {(k, condizione): {cfg: _storia(0.1, f) for cfg, f in d.items()}
            for k, d in per_modello.items()}


def _griglia(punti, r=16):
    return {(lr, r): f for lr, f in zip(T.LR_GRIGLIA, punti)}


def test_la_fase_1_aspetta_tutta_la_griglia_di_tutti():
    run = _run("base", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
               t5gemma2=dict(list(_griglia([0.30, 0.31, 0.30, 0.29]).items())[:3]))
    f = G.fase1(run, "base")
    assert f["mancanti"] == {"t5gemma2": [2.5e-5]}
    assert G.prossimo_passo(run, "gemma3", "base")[0] == "attendi"


def test_un_vincitore_interno_passa_alla_fase_2():
    run = _run("base", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
               t5gemma2=_griglia([0.30, 0.31, 0.33, 0.32]))
    f = G.fase1(run, "base")
    assert f["da_aggiungere"] == []
    assert f["migliore"] == {"gemma3": 1e-4, "t5gemma2": 5e-5}
    assert G.prossimo_passo(run, "t5gemma2", "base") == ("addestra", 5e-5, 64)


def test_il_bordo_oltre_la_soglia_aggiunge_un_passo_per_tutti():
    """T5 vince al bordo basso con 0,02 sul vicino: la meta' di 2,5e-5 tocca a
    entrambi i modelli, anche a Gemma 3 che ha un vincitore interno."""
    run = _run("base", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
               t5gemma2=_griglia([0.28, 0.30, 0.31, 0.33]))
    assert G.fase1(run, "base")["da_aggiungere"] == [1.25e-5]
    assert G.prossimo_passo(run, "gemma3", "base") == ("addestra", 1.25e-5, 16)
    assert 1.25e-5 in G.ammessi(run, "base")


def test_il_bordo_sotto_la_soglia_non_aggiunge_nulla():
    """La lezione del TAPT: un guadagno dentro la risoluzione del dev non vale
    un altro giro."""
    run = _run("base", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
               t5gemma2=_griglia([0.28, 0.30, 0.320, 0.325]))
    f = G.fase1(run, "base")
    assert f["da_aggiungere"] == []
    assert f["migliore"]["t5gemma2"] == 2.5e-5


def test_prima_si_pareggiano_i_modelli_poi_si_guarda_il_bordo():
    """Chi ha gia' girato il passo oltre il bordo aspetta gli altri, invece di
    andare ancora oltre da solo."""
    g3 = _griglia([0.30, 0.32, 0.31, 0.29])
    t5 = _griglia([0.28, 0.30, 0.31, 0.33])
    t5[(1.25e-5, 16)] = 0.36
    run = _run("base", gemma3=g3, t5gemma2=t5)
    assert G.fase1(run, "base")["da_aggiungere"] == [1.25e-5]
    assert G.prossimo_passo(run, "t5gemma2", "base")[0] == "attendi"


def test_il_rank_alto_vince_solo_oltre_la_soglia():
    base = _griglia([0.30, 0.32, 0.31, 0.29])
    run = _run("base", gemma3={**base, (1e-4, 64): 0.325},
               t5gemma2={**_griglia([0.30, 0.31, 0.33, 0.32]), (5e-5, 64): 0.35})
    assert G.prossimo_passo(run, "gemma3", "base") == ("scegli", 1e-4, 16)
    assert G.prossimo_passo(run, "t5gemma2", "base") == ("scegli", 5e-5, 64)


def test_il_bordo_vale_dentro_una_condizione_sola():
    """Un bordo dell'ablazione non allarga la griglia dei modelli col TAPT."""
    run = {**_run("base", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
                  t5gemma2=_griglia([0.28, 0.30, 0.31, 0.33])),
           **_run("tapt", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
                  t5gemma2=_griglia([0.30, 0.32, 0.31, 0.29]),
                  gemma4=_griglia([0.30, 0.32, 0.31, 0.29]))}
    assert G.fase1(run, "tapt")["da_aggiungere"] == []
    assert G.fase1(run, "base")["da_aggiungere"] == [1.25e-5]


def test_le_storie_si_ritrovano_dal_nome_del_file(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(T, "RESULTS", Path(d))
        for lr, r in ((1e-4, 16), (2.5e-5, 64), (1.25e-5, 16)):
            p = T.percorso_storia("t5gemma2", False, lr, r)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(_storia(0.2)), encoding="utf-8")
        run = G.carica_run(Path(d) / "finetune")
    assert set(run[("t5gemma2", "base")]) == {(1e-4, 16), (2.5e-5, 64), (1.25e-5, 16)}


def test_ogni_configurazione_ha_la_sua_cartella():
    a = T.percorso("gemma3", True, 1e-4, 16, 3)
    b = T.percorso("gemma3", False, 1e-4, 16, 3)
    assert a != b, "l'ablazione scriverebbe sopra il v1 vero"
    assert a.parts[-3:] == ("tapt", "lr1e-04_r16", "epoca3")
    assert T.percorso("gemma3", True, 1.25e-5, 64).name == "lr1.25e-05_r64"


def test_i_nomi_dei_learning_rate_tengono_il_passo_oltre_il_bordo():
    from hvdc.tapt.train import nome_lr

    assert nome_lr(1.25e-5) == "lr1.25e-05"
    assert nome_lr(4e-4) == "lr4e-04"
    assert [nome_lr(x) for x in (2e-4, 1e-4, 5e-5, 2.5e-5)] == \
        ["lr2e-04", "lr1e-04", "lr5e-05", "lr2.5e-05"]


def test_alpha_segue_il_rank():
    assert [T.alpha_di(r) for r in T.RANK_GRIGLIA] == [32, 128]
    assert T.alpha_di(T.LORA_R) == T.LORA_ALPHA


def test_un_learning_rate_fuori_griglia_e_rifiutato():
    from hvdc.finetune import run as RUN

    with pytest.raises(SystemExit):
        RUN.main(["--model", "gemma3", "--lr", "3e-4"])
    with pytest.raises(SystemExit):
        RUN.main(["--model", "gemma4", "--senza-tapt", "--lr", "1e-4"])


# --- il ciclo, con modello e valutazione finti ---------------------------------

def _ciclo_finto(monkeypatch, curva, visti=None):
    """Il ciclo vero di `addestra`, su CPU, con una Macro F1 per epoca data."""
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    import pandas as pd
    import torch
    from safetensors.torch import save_file

    from hvdc.finetune import data as D
    from hvdc.finetune import generate as GEN

    class Finto(torch.nn.Module):
        config = None

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, **lotto):
            if visti is not None:
                visti.append(torch.rand(1).item())
            return SimpleNamespace(loss=(self.w * 1.0).sum())

        def save_pretrained(self, percorso):
            Path(percorso).mkdir(parents=True, exist_ok=True)
            save_file({"w": self.w.detach().clone()},
                      str(Path(percorso) / "adapter_model.safetensors"))

    peft = ModuleType("peft")
    peft.set_peft_model_state_dict = lambda m, sd: m.w.data.copy_(sd["w"])
    monkeypatch.setitem(sys.modules, "peft", peft)
    valori = iter(curva)
    ev = lambda: SimpleNamespace(macro_f1=next(valori), overall=SimpleNamespace(f1=0.5),
                                 per_category={"char": SimpleNamespace(f1=0.4)})
    fold = pd.DataFrame({"dream_id": ["a", "b"], "text": ["x", "y"],
                         "is_9_category_only": [True, True]})
    monkeypatch.setattr(T, "carica", lambda chiave, da_tapt: (Finto(), SimpleNamespace(pad_token_id=0)))
    monkeypatch.setattr(T, "prepara_peft", lambda chiave, m, r, alpha: (m, {"linguaggio": 1}))
    monkeypatch.setattr(T, "carica_fold", lambda nome: fold)
    monkeypatch.setattr(D, "costruisci_tutti", lambda df, tok: [{}, {}, {}, {}])
    monkeypatch.setattr(D, "lotti_per_uscita", lambda es, b, mescola_seed: [[0, 1], [2, 3]])
    monkeypatch.setattr(D, "collaziona_causale", lambda g, pad: {"x": torch.zeros(1)})
    monkeypatch.setattr(GEN, "genera", lambda *a, **k: [("a", {}, True, "{}")])
    monkeypatch.setattr(GEN, "valuta", lambda esiti, gold: ev())
    monkeypatch.setattr(GEN, "quanti_non_parsati", lambda esiti: 0)
    return T


def test_un_run_ancora_in_salita_continua_finche_la_curva_scende(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, [0.20, 0.25, 0.27, 0.26, 0.9])
        esito = T.addestra("gemma3", epoche=2, device="cpu", radice=Path(d), estendi=True)
        assert (Path(d) / "epoca3" / "predizioni_dev.json").exists()
    assert [v["epoca"] for v in esito["storia"]] == [1, 2, 3, 4]
    assert esito["epoca_migliore"] == 3
    assert esito["storia"][0]["f1_per_categoria"] == {"char": 0.4}


def test_la_ripresa_rifa_esattamente_cio_che_avrebbe_fatto(monkeypatch):
    """Un job fermato alle 24 ore: le epoche fatte non si rifanno, e quelle dopo
    vedono la stessa sequenza casuale di un run mai interrotto."""
    import tempfile
    from pathlib import Path

    intero = []
    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, [0.2, 0.3, 0.4], intero)
        T.addestra("gemma3", epoche=3, device="cpu", radice=Path(d))
    ripreso = []
    with tempfile.TemporaryDirectory() as d:
        T = _ciclo_finto(monkeypatch, [0.2, 0.3], ripreso)
        T.addestra("gemma3", epoche=2, device="cpu", radice=Path(d))
        T = _ciclo_finto(monkeypatch, [0.4], ripreso)
        esito = T.addestra("gemma3", epoche=3, device="cpu", radice=Path(d), riprendi=True)
    assert [v["epoca"] for v in esito["storia"]] == [1, 2, 3]
    assert ripreso == intero


def test_warmup_e_clipping_a_ogni_passo_anche_dopo_la_ripresa(monkeypatch):
    """Il learning rate sale linearmente per `warmup` passi e poi resta fisso;
    ogni passo e' preceduto dal clipping; un run ripreso riparte dal punto
    giusto del warmup senza averlo salvato."""
    import tempfile
    from pathlib import Path

    import torch

    lrs, clip = [], []

    class Registra(torch.optim.AdamW):
        def step(self, *a, **k):
            lrs.append(self.param_groups[0]["lr"])
            return super().step(*a, **k)

    vero_clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.optim, "AdamW", Registra)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda p, m: clip.append(m) or vero_clip(p, m))
    monkeypatch.setattr(T, "WARMUP_QUOTA", 0.5)    # 8 epoche x 1 passo: 4 di warmup
    with tempfile.TemporaryDirectory() as d:
        T_ = _ciclo_finto(monkeypatch, [0.2, 0.3])
        T_.addestra("gemma3", epoche=2, device="cpu", radice=Path(d), lr=1e-4)
        T_ = _ciclo_finto(monkeypatch, [0.4, 0.5])
        esito = T_.addestra("gemma3", epoche=4, device="cpu", radice=Path(d),
                            lr=1e-4, riprendi=True)
    # due lotti, accumulo 4: un passo per epoca, quello del resto
    assert lrs == pytest.approx([2.5e-5, 5e-5, 7.5e-5, 1e-4])
    assert clip == [T.CLIP] * 4
    assert all(v["norma_grad_max"] is not None for v in esito["storia"])


def test_il_primo_giro_archiviato_non_entra_nella_scelta(monkeypatch):
    """Le storie senza clipping stanno in una sottocartella: mescolate ai run
    nuovi, la scelta confronterebbe due procedure di addestramento diverse."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(T, "RESULTS", Path(d))
        nuova = T.percorso_storia("gemma3", True, 1e-4, 16)
        vecchia = nuova.parent / "giro1_senza_clipping" / nuova.name.replace("1e-04", "2e-04")
        for p in (nuova, vecchia):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(_storia(0.3)), encoding="utf-8")
        run = G.carica_run(Path(d) / "finetune")
    assert set(run[("gemma3", "tapt")]) == {(1e-4, 16)}


# --- la regola della divergenza (2026-11-06) ------------------------------------

def _crollata(*f1, morta=3):
    """Una storia con un'epoca, la `morta`, tutta non parsata."""
    s = _storia(*f1)
    s[morta - 1]["non_parsati"] = G.N_DEV
    return s


def test_n_dev_e_il_dev_vero():
    from hvdc.data.split import load_split

    assert G.N_DEV == len(load_split("dev"))


def test_divergente_vuole_tutto_il_dev_non_parsato():
    s = _storia(0.3, 0.3, 0.3)
    s[1]["non_parsati"] = G.N_DEV - 1
    assert not G.divergente(s)
    assert G.divergente(_crollata(0.3, 0.3, 0.3, morta=2))


def test_un_punto_divergente_non_vince_ma_conta_come_provato():
    """Il caso di Gemma 4 nella v2: 2e-4 vince sul seme 42 ma crolla, e la scelta
    ricade su 1e-4 -- che non e' al bordo, perche' oltre si e' gia' provato."""
    g3 = _griglia([0.30, 0.32, 0.31, 0.29])
    # LR_GRIGLIA va dal piu' alto: 2e-4 crolla, 1e-4 batte 5e-5 di 0,02
    run = _run("base", gemma3=g3, t5gemma2=_griglia([0.0, 0.33, 0.31, 0.30]))
    run[("t5gemma2", "base")][(2e-4, 16)] = _crollata(0.1, 0.40, 0.0)
    f = G.fase1(run, "base")
    assert f["mancanti"] == {}
    assert f["da_aggiungere"] == []
    assert f["migliore"]["t5gemma2"] == 1e-4
    assert G.prossimo_passo(run, "t5gemma2", "base") == ("addestra", 1e-4, 64)


def test_i_semi_divergenti_tolgono_la_configurazione():
    """Una divergenza in un seme, non nella griglia, basta: r 64 esce e resta r 16."""
    run = _run("base", gemma3=_griglia([0.30, 0.32, 0.31, 0.29]),
               t5gemma2=_griglia([0.30, 0.31, 0.33, 0.32]))
    run[("t5gemma2", "base")][(5e-5, 64)] = _storia(0.1, 0.36)
    assert G.prossimo_passo(run, "t5gemma2", "base") == ("scegli", 5e-5, 64)
    fuori = {("t5gemma2", 5e-5, 64)}
    assert G.prossimo_passo(run, "t5gemma2", "base", fuori) == ("scegli", 5e-5, 16)
    # e se cade anche r 16, la fase 1 passa al migliore che resta (2,5e-5, 0,32);
    # e' al bordo, ma il suo vicino e' divergente: nessun confronto, nessun passo oltre
    fuori.add(("t5gemma2", 5e-5, 16))
    assert G.fase1(run, "base", fuori)["da_aggiungere"] == []
    assert G.prossimo_passo(run, "t5gemma2", "base", fuori) == ("addestra", 2.5e-5, 64)


def test_divergenti_legge_semi_fase_silver_e_v2_senza_tapt():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        file = {
            "finetune/semi/storia_gemma4_base_lr1e-04_r64_s3000.json": _crollata(0.3, 0.3, 0.3),
            "finetune/semi/storia_gemma4_tapt_lr2e-04_r16_s1000.json": _storia(0.3),
            "selftrain/semi/fase1/storia_gemma4_v2_10k_lr2e-04_r16_s2000.json":
                _crollata(0.0, 0.0, morta=2),
            "selftrain/senza_tapt/storia_gemma3_v2base_lr1e-04_r16_s42.json":
                _crollata(0.3, 0.3, 0.3, morta=1),
            # il primo giro archiviato non conta
            "finetune/giro1_senza_clipping/storia_gemma3_tapt_lr4e-04_r16.json":
                _crollata(0.3, 0.3, 0.3),
        }
        for nome, s in file.items():
            (d / nome).parent.mkdir(parents=True, exist_ok=True)
            (d / nome).write_text(json.dumps(s), encoding="utf-8")
        assert G.divergenti("base", d) == {("gemma4", 1e-4, 64)}
        assert G.divergenti("tapt", d) == set()
        assert G.divergenti("v2", d) == {("gemma4", 2e-4, 16), ("gemma3", 1e-4, 16)}
