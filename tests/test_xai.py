"""La XAI su CPU: unita', punteggio, metodi e fedelta' su modelli minuscoli casuali.

I modelli veri non servono a provare i conti: un Gemma 3 e un T5Gemma 2 con due strati
e pesi casuali hanno la stessa forma, e il tokenizer di prova e' a parole, con gli
offset come quello vero.
"""

import json
import os
import time

import numpy as np
import pytest

from hvdc.prompt import prompt_for, target_json
from hvdc.xai import fedelta as F
from hvdc.xai import unita as U

SOGNO = "I was at the station with my friend Marco. It didn't rain, really."
CODICI = {"char": ["1MKA", "2ISA", "1MKA"], "agg": ["7>|1MKA|D"], "fri": [], "sex": [],
          "mf": [], "succ": [], "fail": [], "gf": [], "emot": ["AP|D"]}


def _tokenizer(testi):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    pre = pre_tokenizers.Whitespace()
    parole = sorted({p for t in testi for p, _ in pre.pre_tokenize_str(t)})
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    vocab.update({p: i + 4 for i, p in enumerate(parole)})
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<bos>",
                                   eos_token="<eos>", unk_token="<unk>")


@pytest.fixture(scope="module")
def tok():
    testi = [prompt_for(SOGNO, True), U.bersaglio(CODICI, True)[0],
             prompt_for(F.applica_sonda(SOGNO, F.SONDE["sconosciuto"]), True), "There was a dog."]
    return _tokenizer(testi)


# --- unita ----------------------------------------------------------------------

def test_bersaglio_come_target_json_e_span_sui_codici():
    testo, ist = U.bersaglio(CODICI, True)
    riga = {"is_9_category_only": True, **{c: json.dumps(v) for c, v in CODICI.items()}}
    assert testo == target_json(riga)
    assert [testo[i["inizio"]:i["fine"]] for i in ist] == ["1MKA", "2ISA", "1MKA", "7>|1MKA|D", "AP|D"]
    assert [i["occorrenza"] for i in ist] == [0, 0, 1, 0, 0]


def test_token_dei_codici(tok):
    ids, ist, spans = U.codifica_bersaglio(tok, CODICI, True)
    assert ids[-1] == tok.eos_token_id
    for i, s in zip(ist, spans):
        assert "".join(tok.convert_ids_to_tokens([ids[t] for t in s])).replace('"', "") \
            .startswith(i["codice"].split("|")[0][:1])
    # le due istanze di 1MKA hanno token distinti
    assert set(spans[0]).isdisjoint(spans[2])


def test_parole_e_mappa(tok):
    ids, mappa, parole = U.codifica_sogno(tok, SOGNO, True)
    assert parole[:4] == ["I", "was", "at", "the"]
    assert "didn't" in parole and "Marco" in parole and "." not in parole
    assert mappa[0] is None                      # BOS
    assert sum(w is not None for w in mappa) >= len(parole)
    assert sorted({w for w in mappa if w is not None}) == list(range(len(parole)))
    # "Scope" e "JSON" sono template, non parole
    toks = tok.convert_ids_to_tokens(ids)
    assert all(mappa[t] is None for t, x in enumerate(toks) if x in ("Scope", "JSON", "Dream"))


def test_togli_e_tieni(tok):
    ids, mappa, parole = U.codifica_sogno(tok, SOGNO, True)
    w = parole.index("friend")
    via = U.togli(ids, mappa, [w])
    assert len(via) == len(ids) - sum(1 for x in mappa if x == w)
    solo = U.tieni(ids, mappa, [w])
    assert [mappa[t] for t in range(len(ids)) if mappa[t] is not None and ids[t] in solo] \
        .count(w) >= 1
    assert len(solo) == sum(1 for x in mappa if x is None or x == w)


def test_quante_e_classifica():
    assert U.quante(0.01, 50) == 1 and U.quante(0.2, 50) == 10 and U.quante(0.5, 3) == 2
    assert U.classifica([0.1, 0.5, 0.5, -1]) == [1, 2, 0, 3]


@pytest.mark.parametrize("quota", F.LIVELLI)
def test_probabilita_a_quota_fissata(quota):
    rng = np.random.default_rng(0)
    s = list(rng.normal(size=40))
    p = U.probabilita(s, quota)
    assert np.mean(p) == pytest.approx(quota, abs=1e-6)
    assert all(0 <= x <= 1 for x in p)
    # piu' punteggio, piu' perturbazione: l'ordine resta quello dei punteggi
    ordine = sorted(range(40), key=lambda w: s[w])
    assert all(p[a] <= p[b] + 1e-12 for a, b in zip(ordine, ordine[1:]))
    assert max(p) < 1
    assert U.probabilita([0, 0, 0], 0.2) == [0.2] * 3


def test_probabilita_scala_invariante():
    """Lo stesso ordine con punteggi dieci volte piu' grandi da' le stesse probabilita':
    e' cio' che toglie il vantaggio ai metodi con punteggi grandi."""
    s = [0.3, 0.1, 0.05, 0.0, 0.2]
    assert np.allclose(U.probabilita(s, 0.2), U.probabilita([10 * x for x in s], 0.2))


def test_testo_senza():
    sp = U.parole(prompt_for(SOGNO, True))
    via = [i for i, (_, _, w) in enumerate(sp) if w in ("my", "friend")]
    assert U.testo_senza(SOGNO, via) == "I was at the station with Marco. It didn't rain, really."


# --- modelli minuscoli ------------------------------------------------------------

def _testo_cfg(v):
    return dict(vocab_size=v, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=512,
                max_position_embeddings=512, layer_types=["sliding_attention", "full_attention"])


# gemma4: le classi di `gemma4_unified`, quelle con cui si carica Gemma 4 12B (non `gemma4`)
@pytest.fixture(scope="module", params=["gemma3", "gemma4", "t5gemma2"])
def modello(request, tok):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    v = len(tok)
    if request.param == "gemma3":
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig

        m = Gemma3ForCausalLM(Gemma3TextConfig(**_testo_cfg(v)))
    elif request.param == "gemma4":
        from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

        m = Gemma4UnifiedForCausalLM(Gemma4UnifiedTextConfig(
            **_testo_cfg(v), global_head_dim=16, attention_k_eq_v=True,
            use_bidirectional_attention=None))
    else:
        from transformers import T5Gemma2Config, T5Gemma2ForConditionalGeneration

        vis = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                   num_attention_heads=2, image_size=28, patch_size=14)
        enc = dict(text_config=_testo_cfg(v + 3), vision_config=vis, mm_tokens_per_image=4,
                   boi_token_index=v, eoi_token_index=v + 1, image_token_index=v + 2)
        m = T5Gemma2ForConditionalGeneration(T5Gemma2Config(
            encoder=enc, decoder=_testo_cfg(v + 3), image_token_index=v + 2, eoi_token_index=v + 1))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, request.param == "t5gemma2"


def _sogno(tok, modello):
    from hvdc.xai.punteggio import Valutatore

    m, seq2seq = modello
    b, ist, spans = U.codifica_bersaglio(tok, CODICI, True)
    ids, mappa, parole = U.codifica_sogno(tok, SOGNO, True)
    val = Valutatore(m, tok, seq2seq, b, spans, inizio=tok.bos_token_id, lotto=3)
    return val, ids, mappa, parole, ist


def test_valutatore_indipendente_dal_lotto(tok, modello):
    """Lo stesso ingresso da' lo stesso log-prob da solo e in lotto con ingressi piu'
    corti: il padding (in testa per i decoder-only) non deve spostare niente."""
    val, ids, mappa, parole, _ = _sogno(tok, modello)
    solo = val.per_codice([ids])[0]
    lotto = val.per_codice([U.togli(ids, mappa, [0, 1, 2]), ids, U.togli(ids, mappa, [3])])
    assert np.allclose(lotto[1], solo, atol=1e-4)
    assert np.all(solo < 0)


def test_valutatore_embedding_come_id(tok, modello):
    val, ids, mappa, parole, _ = _sogno(tok, modello)
    corto = U.togli(ids, mappa, [5])
    a = val.per_codice([ids, corto])
    b = val.per_codice([val.embedding(ids), val.embedding(corto)])
    assert np.allclose(a, b, atol=1e-4)


def test_valutatore_come_la_loss(tok, modello):
    """La somma dei log-prob per token e' meno la loss del modello per il numero di token."""
    import torch

    val, ids, mappa, parole, _ = _sogno(tok, modello)
    m, seq2seq = modello
    per_token = val.per_token([ids])[0]
    b = val.bersaglio[None]
    if seq2seq:
        dec = torch.cat([torch.tensor([[tok.bos_token_id]]), b[:, :-1]], 1)
        loss = m(input_ids=torch.tensor([ids]), decoder_input_ids=dec, labels=b).loss
    else:
        x = torch.cat([torch.tensor([ids]), b], 1)
        etichette = torch.cat([torch.full((1, len(ids)), -100), b], 1)
        loss = m(input_ids=x, labels=etichette).loss
    assert per_token.mean() == pytest.approx(-float(loss), abs=1e-4)


def test_occlusione(tok, modello):
    from hvdc.xai import metodi as M

    val, ids, mappa, parole, ist = _sogno(tok, modello)
    occ = M.occlusione(val, ids, mappa, len(parole))
    assert occ.shape == (len(ist), len(parole))
    w = parole.index("friend")
    atteso = val.per_codice([ids])[0] - val.per_codice([U.togli(ids, mappa, [w])])[0]
    assert np.allclose(occ[:, w], atteso, atol=1e-4)


def test_gradiente_input(tok, modello):
    import torch

    from hvdc.xai import metodi as M

    val, ids, mappa, parole, ist = _sogno(tok, modello)
    g = M.gradiente_input(val, ids, mappa, len(parole))
    assert g.shape == (len(ist), len(parole)) and np.isfinite(g).all()
    # a mano, per il primo codice
    emb = val.embedding(ids).detach().requires_grad_(True)
    val.per_codice([emb], grad=True)[0][0].backward()
    per_token = (emb.grad * emb.detach()).sum(-1).numpy()
    assert np.allclose(g[0], U.per_parola(per_token, mappa, len(parole)), atol=1e-4)
    assert not any(p.grad is not None for p in val.m.parameters())
    del torch


def test_attention(tok, modello):
    from hvdc.xai import metodi as M

    val, ids, mappa, parole, ist = _sogno(tok, modello)
    m, seq2seq = modello
    M.imposta_kernel(m, "eager")
    try:
        att = M.attention(val, ids, mappa, len(parole), seq2seq,
                          M.strati_globali(m, seq2seq), teste=True)
    finally:
        M.imposta_kernel(m, "sdpa")
    attese = {"ultimo", "media", "globali", "teste"} | (set() if seq2seq else {"rollout"})
    assert set(att) == attese
    for k in attese - {"teste"}:
        assert att[k].shape == (len(ist), len(parole))
        assert np.allclose(att[k].sum(1), 1, atol=1e-5)
    assert att["teste"].shape == (len(ist), 2, 2, len(parole))
    assert M.strati_globali(m, seq2seq) == [1]


def test_curve_e_casuali(tok, modello):
    from hvdc.xai import metodi as M

    val, ids, mappa, parole, ist = _sogno(tok, modello)
    pieno = val.per_codice([ids])[0]
    occ = M.occlusione(val, ids, mappa, len(parole), pieno)
    cur = F.curve(val, ids, mappa, len(parole), pieno, occ)
    assert set(cur) == set(F.TIPI)
    assert all(v.shape == (len(ist), len(F.LIVELLI)) for v in cur.values())
    # all'1 % la comprehensiveness dura dell'occlusione e' l'occlusione della prima parola
    n1 = U.quante(F.LIVELLI[0], len(parole))
    assert n1 == 1
    assert np.allclose(cur["comp"][:, 0], occ.max(1), atol=1e-4)
    # rifatte, le maschere soft sono le stesse
    di_nuovo = F.curve(val, ids, mappa, len(parole), pieno, occ)
    assert np.allclose(cur["soft_comp"], di_nuovo["soft_comp"])
    caso = F.casuali(len(ist), len(parole), 2, seme=1)
    assert len(caso) == 2 and caso[0].shape == occ.shape


# --- statistiche, sanita', sonde --------------------------------------------------

def test_contro_caso_orientato():
    rng = np.random.default_rng(0)
    caso = rng.normal(1, 0.1, 60)
    sogni = np.repeat(np.arange(20), 3)
    meglio = F.contro_caso(caso + 0.5, caso, sogni, "comp")
    assert meglio["guadagno"] == pytest.approx(0.5) and meglio["p_wilcoxon"] < 1e-6
    assert meglio["ic95"][0] <= 0.5 <= meglio["ic95"][1] and meglio["log_rapporto"] > 0
    # per la sufficiency piu' basso e' meglio
    assert F.contro_caso(caso - 0.5, caso, sogni, "suff")["guadagno"] == pytest.approx(0.5)
    assert F.contro_caso(caso, caso, sogni, "comp")["p_wilcoxon"] == 1.0


def test_riassumi():
    righe = [{"sogno": i // 2, "categoria": "char" if i % 2 else "agg",
              "aopc": {"occlusione": {t: 1.0 + i / 100 for t in F.TIPI},
                       "caso": {t: 0.5 for t in F.TIPI}}} for i in range(40)]
    r = F.riassumi(righe, ["occlusione"], n_boot=50)
    assert r["occlusione"]["comp"]["tutti"]["guadagno"] > 0
    assert r["occlusione"]["suff"]["tutti"]["guadagno"] < 0
    assert {"tutti", "char", "agg"} == set(r["occlusione"]["comp"])


def test_sanita():
    a = [list(range(10)), list(range(10))]
    s = F.sanita({"m": a}, {"m": [list(range(10)), list(range(10))[::-1]]})
    assert s["m"]["n"] == 2 and s["m"]["spearman_mediana"] == pytest.approx(0.0)
    assert F.somiglianza([1, 1, 1], [1, 2, 3]) is None


def test_sonde():
    t = F.applica_sonda(SOGNO, F.SONDE["sconosciuto"])
    assert "a man I had never seen Marco" in t
    assert F.applica_sonda("Nobody else was there.", F.SONDE["sconosciuto"]) is None
    assert F.applica_sonda(SOGNO, F.SONDE["cane"]).endswith("really. There was a dog.")
    e = F.esito_sonda([0.1, 0.9, 0.0], ["a", "dog", "b"], {"dog"})
    assert e["prima"] and e["rango"] == 1 and e["quota_massa"] == pytest.approx(0.9)


def test_sopravvive():
    ist = {"categoria": "char", "codice": "1MKA", "occorrenza": 1}
    assert F.sopravvive({"char": ["1MKA", "1MKA"]}, ist)
    assert not F.sopravvive({"char": ["1MKA"]}, ist)


# --- AttnLRP, NAOPC, evidenze -----------------------------------------------------

def _conserva(blocco, x):
    """Rilevanza in ingresso (x * gradiente) contro rilevanza in uscita (y * 1)."""
    x = x.clone().requires_grad_(True)
    y = blocco(x)
    y.sum().backward()
    return float((x * x.grad).sum()), float(y.detach().sum())


@pytest.mark.parametrize("quale", ["gemma3", "gemma4", "t5gemma2", "gemma4_unified"])
def test_attnlrp_conserva_in_norme_e_mlp(quale):
    """Con le regole, norma e MLP senza bias conservano la rilevanza esattamente; senza,
    no: e' cio' che rende il gradiente x input una rilevanza LRP."""
    torch = pytest.importorskip("torch")
    from hvdc.xai.attnlrp import _bersagli, regole

    torch.manual_seed(0)
    modulo, mlp, norme = dict(zip(("gemma3", "gemma4", "t5gemma2", "gemma4_unified"),
                                   _bersagli()))[quale]
    if quale == "gemma4_unified":
        from transformers import Gemma4UnifiedTextConfig
        blocco_mlp = mlp[0](Gemma4UnifiedTextConfig(**_testo_cfg(64)), 0)
    elif quale == "gemma4":
        from transformers import Gemma4TextConfig
        cfg = Gemma4TextConfig(**{k: v for k, v in _testo_cfg(64).items() if k != "layer_types"},
                               num_kv_shared_layers=0)
        blocco_mlp = mlp[0](cfg, 0)
    else:
        cfg = (__import__("transformers").Gemma3TextConfig(**_testo_cfg(64)) if quale == "gemma3"
               else __import__("transformers").models.t5gemma2.configuration_t5gemma2
               .T5Gemma2DecoderConfig(**_testo_cfg(64), dropout_rate=0.0))
        blocco_mlp = mlp[0](cfg)
    norma = norme[0](32)
    with torch.no_grad():
        for p in list(blocco_mlp.parameters()) + list(norma.parameters()):
            p.normal_()
    x = torch.randn(3, 32)
    with regole():
        for b in (blocco_mlp, norma):
            entra, esce = _conserva(b, x)
            assert entra == pytest.approx(esce, rel=1e-4)
    entra, esce = _conserva(blocco_mlp, x)
    assert entra != pytest.approx(esce, rel=1e-2)
    # fuori dal blocco le classi tornano quelle di prima
    assert mlp[0].forward.__name__ == "forward"


def test_attnlrp_sul_modello(tok, modello):
    from hvdc.xai import metodi as M
    from hvdc.xai.attnlrp import attnlrp

    from hvdc.xai.attnlrp import coperto

    assert coperto(modello[0])
    val, ids, mappa, parole, ist = _sogno(tok, modello)
    r = attnlrp(val, ids, mappa, len(parole))
    g = M.gradiente_input(val, ids, mappa, len(parole))
    assert r.shape == g.shape and np.isfinite(r).all()
    assert not np.allclose(r, g)      # le regole cambiano qualcosa
    # e non restano attive: il gradiente x input dopo e' quello di prima
    assert np.allclose(M.gradiente_input(val, ids, mappa, len(parole)), g)


def test_attnlrp_rifiuta_un_modello_senza_regole(tok):
    """Classi senza regole: un errore, non il gradiente x input sotto un altro nome."""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from hvdc.xai.attnlrp import attnlrp, coperto

    torch.manual_seed(0)
    cfg = {k: v for k, v in _testo_cfg(len(tok)).items() if k not in ("head_dim", "layer_types")}
    m = Qwen2ForCausalLM(Qwen2Config(**cfg)).eval()
    assert not coperto(m)
    val, ids, mappa, parole, _ = _sogno(tok, (m, False))
    with pytest.raises(RuntimeError, match="senza regole"):
        attnlrp(val, ids, mappa, len(parole))


def test_limiti_e_naopc(tok, modello):
    from hvdc.xai import metodi as M

    val, ids, mappa, parole, ist = _sogno(tok, modello)
    pieno = val.per_codice([ids])[0]
    livelli = (0.05, 0.10)
    lim = F.limiti(val, ids, mappa, len(parole), pieno, 0, livelli=livelli, fascio=2)
    occ = M.occlusione(val, ids, mappa, len(parole), pieno)
    cur = F.curve(val, ids, mappa, len(parole), pieno, occ, livelli=livelli, soft=False)
    for tipo in ("comp", "suff"):
        lo, hi = lim[tipo]
        assert lo <= hi
        # una mappa qualunque sta fra i limiti, a meno del fascio approssimato
        assert lo - 1e-3 <= cur[tipo][0].mean() <= hi + 1e-3
    # alla soglia piu' bassa (una parola) il massimo e' l'occlusione migliore
    assert F.limiti(val, ids, mappa, len(parole), pieno, 0, livelli=(0.01,))["comp"][1] \
        == pytest.approx(occ[0].max(), abs=1e-4)
    assert F.naopc(1.0, 0.0, 2.0, "comp") == 0.5 and F.naopc(0.5, 0.0, 2.0, "suff") == 0.75
    assert F.naopc(1.0, 1.0, 1.0, "comp") is None


def test_evidenze():
    rec = {"parole": ["my", "friend", "Marco", "rain"],
           "codici": [{"categoria": "char", "codice": "1MKA",
                       "mappe": {"occlusione": [0.1, 0.9, 0.5, -0.2]}}]}
    assert U.evidenze_del_sogno(rec, "occlusione", 3, soglia=0.0) == [
        {"category": "char", "code": "1MKA", "evidence_spans": ["friend", "Marco", "my"]}]
    assert U.evidenze([-1, -2], ["a", "b"]) == []
    # sotto il rumore non e' evidenza: per l'occlusione la soglia c'e' gia'
    rec["codici"][0]["mappe"]["occlusione"] = [0.05, 0.9, 0.5, -0.2]
    assert U.evidenze_del_sogno(rec, "occlusione")[0]["evidence_spans"] == ["friend", "Marco"]
    rec["codici"][0]["mappe"]["gradiente"] = [0.05, 0.9, 0.5, -0.2]
    assert U.evidenze_del_sogno(rec, "gradiente")[0]["evidence_spans"] == ["friend", "Marco", "my"]
    assert U.soglia_rumore("gemma3_v1_tapt", 42) == pytest.approx(0.0889, abs=1e-3)
    assert U.soglia_rumore("gemma3_v2", 1000) == U.RUMORE


def test_rumore(tok, modello):
    from hvdc.xai import run as R

    m, seq2seq = modello
    riga = {"dream_id": "x", "text": SOGNO, "is_9": True, "pred": CODICI,
            "gold": CODICI}
    esito = R.rumore(m, tok, seq2seq, tok.bos_token_id, [riga], 1, lotto=4)
    assert esito["sogni"] == 1 and esito["confronti"] == 4 * 5
    # in float32 sulla CPU il lotto non sposta niente
    assert esito["rumore"]["massimo"] < 1e-3
    assert 0 <= esito["quota_migliori_sopra_p95_rumore"] <= 1


def test_report_xai(tmp_path, monkeypatch):
    from hvdc.xai import report as R

    voce = {"guadagno": 0.5, "ic95": [0.2, 0.8], "p_wilcoxon": 0.01, "metodo": 1.0, "caso": 0.5,
            "n_codici": 30}
    riassunto = {"sistema": "gemma3_v1_tapt", "seme": 42, "fold": "dev", "sogni": 3, "codici": 30,
                 "fedelta": {"occlusione": {t: {"tutti": voce, "char": voce} for t in F.TIPI}},
                 "fedelta_corretti": {},
                 "sanita": {"occlusione": {"n": 30, "spearman_mediana": 0.4, "quota_sopra_0_9": 0.1}},
                 "sonde": {"cane": {"provati": 5, "comparsi": 4, "metodi": {
                     "occlusione": {"prima": 0.75, "rango_mediano": 1.0, "quota_massa_media": 0.6}}}},
                 "sopravvivenza": {"occlusione": {"n": 30, "sopravvive": 0.3},
                                   "caso": {"n": 30, "sopravvive": 0.8}},
                 "naopc": {"occlusione": {"comp": {"n": 5, "media": 0.9, "mediana": 0.9},
                                          "suff": {"n": 5, "media": 0.7, "mediana": 0.7}}}}
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "gemma3_v1_tapt_s42_riassunto.json").write_text(json.dumps(riassunto))
    monkeypatch.setattr(R, "CARTELLA", tmp_path)
    t = R.testo("dev", *R.carica("dev"))
    assert "+0.500 [+0.200, +0.800] *" in t
    assert "| occlusione | 0.40 |" in t and "| caso | 80% |" in t
    assert "| gemma3_v1_tapt_s42 | — | occlusione | si |" in t
    r = {"fedelta": {m: {"soft_comp": {"tutti": {"guadagno": g}}} for m, g in
                     (("occlusione", 0.2), ("gradiente", 0.5), ("att_media", 0.3), ("att_ultimo", 0.1))}}
    assert R.scelte(r) == {"attention": "att_media", "evidenze": "gradiente"}
    assert "comparso in 4 sogni su 5" in t and "| gemma3_v1_tapt_s42 | occlusione | 0.90 | 0.70 | 5 |" in t


def test_naopc_riprende_dai_sogni_mancanti(tmp_path, monkeypatch):
    """Un job fermato a meta' non rifa' i sogni scritti, e il riassunto e' quello di un
    run solo; un file piu' lungo del --naopc chiesto non allarga il campione."""
    from hvdc.xai import run as X

    fatti = []

    class Finto:
        def __init__(self, modello, tok, seq2seq, inizio, r, lotto):
            fatti.append(r["dream_id"])
            self.val = self.ids = self.mappa = self.n = self.pieno = None

    monkeypatch.setattr(X, "Sogno", Finto)
    monkeypatch.setattr(X.F, "limiti", lambda *a, **k: {"comp": (0, 1), "suff": (0, 1)})
    monkeypatch.setattr(X.F, "naopc", lambda a, lo, hi, tipo: a)
    righe = [{"dream_id": f"d{i}"} for i in range(3)]
    reg = [{"sogno": f"d{i}", "codici": [{"aopc": {"occlusione": {"comp": i, "suff": 2 * i}}}]}
           for i in range(3)]
    file = tmp_path / "naopc.jsonl"
    intero = X.naopc(None, None, False, None, reg, righe)
    X.naopc(None, None, False, None, reg[:2], righe, file=file)
    fatti.clear()
    ripreso = X.naopc(None, None, False, None, reg, righe, file=file)
    assert fatti == ["d2"] and ripreso == intero
    assert intero["occlusione"]["comp"] == {"n": 3, "media": 1.0, "mediana": 1.0}
    assert X.naopc(None, None, False, None, reg[:1], righe, file=file)["occlusione"]["comp"]["n"] == 1

    # due fette scritte in parallelo, ognuna nel suo file: il run che le riunisce non rifa' nulla
    fette = [tmp_path / "f0.jsonl", tmp_path / "f1.jsonl"]
    for i in (0, 1):
        X.naopc(None, None, False, None, reg[i::2], righe, file=fette[i])
    fatti.clear()
    assert X.naopc(None, None, False, None, reg, righe, file=tmp_path / "u.jsonl",
                   leggi=fette) == intero and fatti == []


def test_naopc_riprende_a_meta_sogno(tmp_path, monkeypatch):
    """Un job fermato a meta' di un sogno (il limite delle 24 ore) non rifa' i codici
    finiti, e il risultato e' identico a quello di un run senza interruzioni; il run che
    riunisce le fette prende anche i codici di un sogno che una fetta ha lasciato a meta'."""
    from hvdc.xai import run as X

    class Finto:
        def __init__(self, modello, tok, seq2seq, inizio, r, lotto):
            self.val = self.ids = self.mappa = self.n = self.pieno = None

    calcolati = []
    ferma_dopo = [None]

    def limiti(val, ids, mappa, n, pieno, c, fascio=1):
        if ferma_dopo[0] is not None and len(calcolati) == ferma_dopo[0]:
            raise TimeoutError("walltime")
        calcolati.append(c)
        return {"comp": (0.1 * c, 1.0 + c / 3), "suff": (-0.2, 0.7 + c / 7)}

    monkeypatch.setattr(X, "Sogno", Finto)
    monkeypatch.setattr(X.F, "limiti", limiti)
    righe = [{"dream_id": f"d{i}"} for i in range(2)]
    reg = [{"sogno": f"d{i}", "codici": [{"aopc": {"occlusione": {"comp": 0.3 * c + i,
                                                                  "suff": 0.5 - c / 9}}}
                                         for c in range(4)]} for i in range(2)]
    intero = X.naopc(None, None, False, None, reg, righe)

    file = tmp_path / "x_fetta0.jsonl"
    calcolati.clear()
    ferma_dopo[0] = 6   # d0 intero, d1 fermato dopo due codici su quattro
    with pytest.raises(TimeoutError):
        X.naopc(None, None, False, None, reg, righe, file=file)
    assert len(X.leggi_jsonl(file)) == 1
    assert len(X.leggi_jsonl(X.file_codici_naopc(file))) == 6
    calcolati.clear()
    ferma_dopo[0] = None
    assert X.naopc(None, None, False, None, reg, righe, file=file) == intero
    assert calcolati == [2, 3]

    # la riunione: una fetta con d1 a meta', il run intero finisce solo i codici mancanti
    fetta = tmp_path / "y_fetta1.jsonl"
    calcolati.clear()
    ferma_dopo[0] = 5
    with pytest.raises(TimeoutError):
        X.naopc(None, None, False, None, reg, righe, file=fetta)
    calcolati.clear()
    ferma_dopo[0] = None
    assert X.naopc(None, None, False, None, reg, righe, file=tmp_path / "y.jsonl",
                   leggi=[fetta]) == intero
    assert calcolati == [1, 2, 3]


def test_campione_naopc_casuale_e_stabile():
    """Sul test il campione si estrae con un seme fra tutti i sogni del fold: non dipende
    dall'ordine dei sogni gia' fatti, e le fette lo dividono senza perderne."""
    from hvdc.xai import run as X

    righe = [{"dream_id": f"d{i:02d}"} for i in range(40)]
    fatti = [{"sogno": f"d{i:02d}"} for i in range(40)]
    a = X.campione_naopc(fatti, righe, 10, True)
    assert a == X.campione_naopc(fatti[::-1], righe[::-1], 10, True)
    assert len({f["sogno"] for f in a}) == 10 and a != fatti[:10]
    assert X.campione_naopc(fatti, righe, 10, False) == fatti[:10]   # il dev, come prima
    assert sorted(f["sogno"] for f in a[0::2] + a[1::2]) == sorted(f["sogno"] for f in a)


def test_calcolo(tmp_path):
    from hvdc.reporting import calcolo as C

    (tmp_path / "tapt").mkdir()
    (tmp_path / "finetune" / "semi").mkdir(parents=True)
    (tmp_path / "tapt" / "storia_gemma3_lr1e-04.json").write_text(json.dumps(
        [{"epoca": 0, "secondi": 0}, {"epoca": 0.5, "secondi": 1800, "scheda": "A40"},
         {"epoca": 1, "secondi": 3600, "scheda": "A40"}, {"epoca": 2, "secondi": 3600}]))
    (tmp_path / "finetune" / "storia_gemma4_base_lr1e-04_r16.json").write_text(json.dumps(
        [{"epoca": 1, "minuti": 30, "scheda": "A40"}, {"epoca": 2, "minuti": 30, "scheda": "A40"}]))
    (tmp_path / "finetune" / "semi" / "storia_t5gemma2_tapt_lr2e-04_r16_s1000.json").write_text(
        json.dumps([{"epoca": 1, "minuti": 90, "scheda": "A40"}]))
    d = C.raccogli(tmp_path)
    assert d[("TAPT (Sessione 12)", "gemma3")]["ore"] == pytest.approx(2.0)
    assert d[("Griglia B, v1 senza TAPT (ablazione)", "gemma4")]["ore"] == pytest.approx(1.0)
    assert d[("Semi in piu', v1 col TAPT", "t5gemma2")]["ore"] == pytest.approx(1.5)
    assert C.tabella(d)[2] == pytest.approx(4.5)


def test_le_fette_delle_mappe_si_riuniscono_come_un_run_solo(tmp_path, monkeypatch):
    """Due fette scritte in parallelo, piu' un sogno gia' nel file del run: riunite danno
    i sogni nell'ordine del fold, senza doppioni, e riunite due volte lo stesso file."""
    from hvdc.xai import run as X

    righe = [{"dream_id": f"d{i}"} for i in range(5)]
    jsonl = tmp_path / "gemma3_v1_tapt_s42.jsonl"
    rec = lambda i: json.dumps({"sogno": f"d{i}", "codici": []}) + "\n"
    jsonl.write_text(rec(1), encoding="utf-8")
    for i, k in ((0, 2), (1, 2)):
        X.file_fetta_mappe(jsonl, i).write_text(
            "".join(rec(int(r["dream_id"][1:])) for r in righe[i::k]), encoding="utf-8")
    X.riunisci_fette_mappe(jsonl, righe)
    primo = jsonl.read_text(encoding="utf-8")
    assert [json.loads(x)["sogno"] for x in primo.splitlines()] == [f"d{i}" for i in range(5)]
    X.riunisci_fette_mappe(jsonl, righe)
    assert jsonl.read_text(encoding="utf-8") == primo
    # le fette non rientrano nel glob dei file del NAOPC
    assert not X.fette_naopc("dev", "gemma3_v1_tapt", 42, 1)
    # e nemmeno i file dei codici delle fette del NAOPC, che non sono sogni
    monkeypatch.setattr(X, "CARTELLA", tmp_path)
    (tmp_path / "dev").mkdir()
    base = X.file_naopc("dev", "gemma3_v1_tapt", 42, 1)
    for nome in (f"{base.stem}_fetta0.jsonl", f"{base.stem}_fetta0_codici.jsonl"):
        (base.parent / nome).write_text("", encoding="utf-8")
    assert [f.name for f in X.fette_naopc("dev", "gemma3_v1_tapt", 42, 1)] == \
        [f"{base.stem}_fetta0.jsonl"]


def test_coda_naopc_worker_e_lucchetti(tmp_path, monkeypatch):
    """La coda del NAOPC: le unita' piu' care prima; un lucchetto vivo non si prende, uno
    scaduto (job morto a meta' codice) si'; due worker e la riunione danno lo stesso
    risultato di un run solo, senza codici fatti due volte."""
    from hvdc.xai import run as X

    class Finto:
        def __init__(self, modello, tok, seq2seq, inizio, r, lotto):
            self.val = self.ids = self.mappa = self.n = self.pieno = None

    calcolati = []
    ferma_dopo = [None]

    def limiti(val, ids, mappa, n, pieno, c, fascio=1):
        if ferma_dopo[0] is not None and len(calcolati) == ferma_dopo[0]:
            raise TimeoutError("walltime")
        calcolati.append(c)
        return {"comp": (0.1 * c, 1.0 + c / 3), "suff": (-0.2, 0.7 + c / 7)}

    monkeypatch.setattr(X, "Sogno", Finto)
    monkeypatch.setattr(X.F, "limiti", limiti)
    monkeypatch.setattr(X, "CARTELLA", tmp_path)
    (tmp_path / "test").mkdir()
    righe = [{"dream_id": f"d{i}"} for i in range(3)]
    # d1 il piu' lungo: i suoi codici vengono per primi
    reg = [{"sogno": f"d{i}", "parole": ["w"] * (10, 40, 20)[i],
            "codici": [{"aopc": {"occlusione": {"comp": 0.3 * c + i, "suff": 0.5 - c / 9}}}
                       for c in range((2, 3, 2)[i])]} for i in range(3)]
    assert X.unita_naopc(reg, {("d1", 0)})[:3] == [("d1", 1), ("d1", 2), ("d2", 0)]
    intero = X.naopc(None, None, False, None, reg, righe)

    # il lucchetto: preso una volta sola; scaduto, si riprende
    lu = tmp_path / "lu"
    lu.mkdir()
    assert X.prendi(lu, "d0", 0) and not X.prendi(lu, "d0", 0)
    assert X.prendi(lu, "d0", 0, ora=time.time() + X.DURATA_LUCCHETTO + 1)

    argomenti = (None, None, False, None, reg, righe, "test", "g3", 42)
    # il primo worker muore a meta' del terzo codice, col lucchetto preso
    calcolati.clear()
    ferma_dopo[0] = 2
    with pytest.raises(TimeoutError):
        X.naopc_coda(*argomenti, lavoratore="101", attendi=False)
    ferma_dopo[0] = None
    # il secondo, subito dopo: il lucchetto e' ancora fresco, quel codice non lo tocca
    calcolati.clear()
    assert X.naopc_coda(*argomenti, lavoratore="102", attendi=False) == 4
    assert ("d1", 2) not in X.limiti_scritti("test", "g3", 42, 1)
    # mezz'ora dopo il lucchetto e' scaduto: un terzo worker lo riprende
    vero = time.time
    monkeypatch.setattr(X.time, "time", lambda: vero() + X.DURATA_LUCCHETTO + 1)
    calcolati.clear()
    assert X.naopc_coda(*argomenti, lavoratore="103", attendi=False) == 1
    assert len(X.limiti_scritti("test", "g3", 42, 1)) == 7
    # la riunione trova tutti i limiti e non ricalcola nulla
    calcolati.clear()
    riunito = X.naopc(None, None, False, None, reg, righe,
                      file=X.file_naopc("test", "g3", 42, 1),
                      leggi=X.fette_naopc("test", "g3", 42, 1))
    assert riunito == intero and calcolati == []


def test_battito_tiene_vivo_il_lucchetto(tmp_path):
    from hvdc.xai import run as X

    p = tmp_path / "l"
    p.write_text("1")
    os.utime(p, (0, 0))
    with X.Battito(p, ogni=0.05):
        time.sleep(0.3)
    assert time.time() - p.stat().st_mtime < 60


def test_rifai_attnlrp_sostituisce_solo_attnlrp(tok, tmp_path, monkeypatch):
    """Il ricalcolo del 2026-12-09 su un run registrato con l'AttnLRP difettosa (il
    gradiente): a fette, poi applicato. Cambia la sola AttnLRP, nelle mappe, nella fedelta'
    e nel NAOPC; tutto il resto resta identico, e il file di prima resta accanto."""
    torch = pytest.importorskip("torch")
    from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

    from hvdc.xai import metodi as M
    from hvdc.xai import run as X

    torch.manual_seed(0)
    m = Gemma4UnifiedForCausalLM(Gemma4UnifiedTextConfig(
        **_testo_cfg(len(tok)), global_head_dim=16, attention_k_eq_v=True,
        use_bidirectional_attention=None)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    monkeypatch.setattr(X, "CARTELLA", tmp_path)
    righe = [{"dream_id": d, "text": t, "is_9": True, "pred": CODICI, "gold": CODICI}
             for d, t in (("d0", SOGNO), ("d1", "There was a dog."))]
    globali = M.strati_globali(m, False)
    jsonl, riassunto_file, _ = X.percorsi("test", "g4", 42)
    jsonl.parent.mkdir(parents=True)

    # il run di prima: l'AttnLRP era il gradiente x input
    with monkeypatch.context() as mp:
        mp.setattr(X, "attnlrp", M.gradiente_input)
        fatti = [X.spiega(X.Sogno(m, tok, False, None, r, lotto=3), globali, estrazioni=2)[0]
                 for r in righe]
        jsonl.write_text("".join(json.dumps(f) + "\n" for f in fatti), encoding="utf-8")
        righe_cod = [{**c, "sogno": f["sogno"]} for f in fatti for c in f["codici"]]
        metodi = [k for k in righe_cod[0]["aopc"] if k != "caso"]
        prima = {"fedelta": X.F.riassumi(righe_cod, metodi),
                 "fedelta_corretti": X.F.riassumi(righe_cod, metodi),
                 "naopc": X.naopc(m, tok, False, None, fatti, righe, lotto=3,
                                  file=X.file_naopc("test", "g4", 42, 1))}
        riassunto_file.write_text(json.dumps(prima), encoding="utf-8")
    assert prima["naopc"]["attnlrp"] == prima["naopc"]["gradiente"]
    for i in (0, 1):
        X.rifai_attnlrp(m, tok, False, None, fatti[i::2], righe, jsonl,
                        X.file_attnlrp(jsonl, i), lotto=3)
    assert X.rifai_attnlrp(m, tok, False, None, fatti, righe, jsonl, X.file_attnlrp(jsonl),
                           lotto=3) == 0   # nulla da rifare: le fette bastano
    r = X.applica_attnlrp(jsonl, riassunto_file, X.leggi_jsonl(jsonl), "test", "g4", 42,
                          naopc_n=2, righe=righe)
    assert r["attnlrp_rifatto"]["gradiente_rho_mediana"] > 0.99   # le mappe salvate sono arrotondate
    assert r["naopc"]["attnlrp"] != r["naopc"]["gradiente"]
    assert r["naopc"]["occlusione"] == prima["naopc"]["occlusione"]
    assert r["fedelta"]["occlusione"] == prima["fedelta"]["occlusione"]
    nuovi = X.leggi_jsonl(jsonl)
    c0 = nuovi[0]["codici"][0]
    assert c0["mappe"]["attnlrp"] != c0["mappe"]["gradiente"]
    assert c0["mappe"]["occlusione"] == fatti[0]["codici"][0]["mappe"]["occlusione"]
    assert X.leggi_jsonl(jsonl.with_name(f"{jsonl.stem}_prima_attnlrp.jsonl")) == fatti
    # i file dei sogni del NAOPC hanno i valori nuovi; applicare due volte non cambia nulla
    assert X.leggi_jsonl(X.file_naopc("test", "g4", 42, 1))[0]["valori"]["attnlrp"] != \
        X.leggi_jsonl(X.file_naopc("test", "g4", 42, 1))[0]["valori"]["gradiente"]
    assert X.applica_attnlrp(jsonl, riassunto_file, X.leggi_jsonl(jsonl), "test", "g4", 42,
                             naopc_n=2, righe=righe)["naopc"] == r["naopc"]
    assert X.leggi_jsonl(jsonl.with_name(f"{jsonl.stem}_prima_attnlrp.jsonl")) == fatti


def test_limiti_mancanti_e_ricalcolo_senza_scritture_a_meta(tmp_path, monkeypatch):
    """Il seme 42 di Gemma 4 sul test (2026-12-14): sogni scritti nei file dei sogni prima
    che i limiti si salvassero. Il ricalcolo si ferma senza toccare i file; la coda con
    --limiti-mancanti rifa' solo quei limiti, e dopo il ricalcolo da' il NAOPC di prima."""
    from hvdc.xai import run as X

    class Finto:
        def __init__(self, modello, tok, seq2seq, inizio, r, lotto):
            self.val = self.ids = self.mappa = self.n = self.pieno = None

    calcolati = []

    def limiti(val, ids, mappa, n, pieno, c, fascio=1):
        calcolati.append(c)
        return {"comp": (0.1 * c, 1.0 + c / 3), "suff": (-0.2, 0.7 + c / 7)}

    monkeypatch.setattr(X, "Sogno", Finto)
    monkeypatch.setattr(X.F, "limiti", limiti)
    monkeypatch.setattr(X, "CARTELLA", tmp_path)
    (tmp_path / "test").mkdir()
    righe = [{"dream_id": f"d{i}"} for i in range(3)]
    reg = [{"sogno": f"d{i}", "parole": ["w"] * 10,
            "codici": [{"aopc": {"occlusione": {"comp": 0.3 * c + i, "suff": 0.5 - c / 9}}}
                       for c in range(2)]} for i in range(3)]
    fetta = X.file_naopc("test", "g4", 42, 1, 0)
    prima = X.naopc(None, None, False, None, reg, righe, file=fetta)
    # d1 e d2 come nel primo giro: nel file dei sogni, senza limiti
    codici = X.file_codici_naopc(fetta)
    tenuti = [r for r in X.leggi_jsonl(codici) if r["sogno"] == "d0"]
    codici.write_text("".join(json.dumps(r) + "\n" for r in tenuti), encoding="utf-8")
    byte = fetta.read_bytes()
    with pytest.raises(SystemExit, match="2 sogni scritti senza"):
        X.ricalcola_naopc("test", "g4", 42, 1, reg)
    assert fetta.read_bytes() == byte

    argomenti = (None, None, False, None, reg, righe, "test", "g4", 42)
    calcolati.clear()
    assert X.naopc_coda(*argomenti, lavoratore="7", attendi=False) == 0   # come prima
    assert X.naopc_coda(*argomenti, lavoratore="7", attendi=False, limiti_mancanti=True) == 4
    assert len(X.limiti_scritti("test", "g4", 42, 1)) == 6
    nuovo, testi = X.ricalcola_naopc("test", "g4", 42, 1, reg)
    assert nuovo == prima and set(testi) == {fetta}
    assert fetta.read_bytes() == byte   # scrive chi ha controllato, non ricalcola_naopc
