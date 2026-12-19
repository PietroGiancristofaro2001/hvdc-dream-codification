"""La spiegazione dei codici di un sistema e un seme, sul cluster (Sessioni 20-21).

    python -m hvdc.xai.run --sistema gemma3_v1_tapt --smoke          # un sogno, i controlli
    python -m hvdc.xai.run --sistema gemma3_v1_tapt --limite 20      # una prova breve
    python -m hvdc.xai.run --sistema gemma3_v1_tapt --sanita 30 --sonde 40 --sopravvivenza 30
    python -m hvdc.xai.run --sistema gemma3_v1_tapt --fold test --naopc 60 --naopc-casuali --fetta 0/2
    python -m hvdc.xai.run --sistema gemma3_v1_tapt --fold test --naopc 60 --naopc-casuali  # le riunisce

Per ogni sogno del fold e ogni codice predetto: le mappe dei tre metodi, le curve di
fedelta' dure e soft, le stesse per cinque estrazioni casuali. Un sogno per riga in
`results/xai/<fold>/<sistema>_s<seme>.jsonl`, che resta sul cluster e fuori da git;
il riassunto in `..._riassunto.json`, che invece si versiona. Interrotto, riparte dai
sogni mancanti.

Prima di fidarsi di un numero, lo `--smoke` controlla su un sogno le due trappole del
progetto: i logit con attention eager devono coincidere con quelli SDPA e non avere
NaN ([F13]), e l'attention restituita deve avere tanti strati quanti il ramo testuale
([F14]).
"""

import argparse
import json
import os
import re
import time
import zlib

import numpy as np

from hvdc.config import SEED
from hvdc.paths import RESULTS
from hvdc.salvataggi import leggi_jsonl, scrivi_json, scrivi_testo
from hvdc.xai import fedelta as F
from hvdc.xai import metodi as M
from hvdc.xai.attnlrp import attnlrp
from hvdc.xai import unita as U

CARTELLA = RESULTS / "xai"
#: la soglia della sopravvivenza alla rigenerazione: si tolgono le prime 20 parole su 100
QUOTA_RIGENERA = 0.20
#: l'ordine dei metodi nei risultati; le aggregazioni dell'attention come metodi a se'
METODI_BASE = ("occlusione", "gradiente", "attnlrp")


def percorsi(fold, sistema, seme):
    base = CARTELLA / fold / f"{sistema}_s{seme}"
    return (base.with_suffix(".jsonl"), base.parent / f"{base.name}_riassunto.json",
            base.parent / f"{base.name}_teste")


# --- caricamento ----------------------------------------------------------------

def carica_sistema(sistema, seme):
    from peft import PeftModel

    from hvdc.final.genera import checkpoint
    from hvdc.final.sistemi import scomponi
    from hvdc.finetune import train as T
    from hvdc.tapt.data import inizio_decoder

    chiave = scomponi(sistema)[0]
    cartella, da_tapt = checkpoint(sistema, seme)
    base, tok = T.carica(chiave, da_tapt=da_tapt)
    modello = PeftModel.from_pretrained(base, cartella)
    modello.eval()
    for p in modello.parameters():   # il gradiente serve solo sugli embedding
        p.requires_grad_(False)
    seq2seq = T.e_seq2seq(chiave)
    inizio = inizio_decoder(tok, getattr(modello, "config", None)) if seq2seq else None
    print(f"{sistema} seme {seme}: {cartella} ({T.scheda()})")
    return modello, tok, seq2seq, inizio


def dati(fold, sistema, seme):
    """Le righe del fold con le predizioni del run e il gold."""
    import json as _json

    from hvdc.final import sistemi as S
    from hvdc.prompt import campi_di
    from hvdc.final.genera import righe

    file = S.trova(fold, sistema, seme)
    if file is None:
        raise SystemExit(f"{sistema} seme {seme}: nessuna predizione su {fold}")
    pred = S.carica(file)
    out = []
    for r in righe(fold).to_dict("records"):
        if r["dream_id"] not in pred:
            continue
        is_9 = bool(r["is_9_category_only"])
        gold = {c: _json.loads(r[c]) for c in campi_di(is_9)}
        out.append({**r, "is_9": is_9, "pred": pred[r["dream_id"]], "gold": gold})
    return out


def corretto(istanza, gold):
    """L'istanza e' un vero positivo: il gold ha quel codice almeno altrettante volte."""
    return gold.get(istanza["categoria"], []).count(istanza["codice"]) > istanza["occorrenza"]


# --- un sogno -------------------------------------------------------------------

class Sogno:
    """Tutto cio' che serve a spiegare i codici di un sogno con un modello."""

    def __init__(self, modello, tok, seq2seq, inizio, riga, codici=None, lotto=16):
        from hvdc.xai.punteggio import Valutatore

        self.riga, self.seq2seq = riga, seq2seq
        codici = riga["pred"] if codici is None else codici
        self.bersaglio, self.istanze, spans = U.codifica_bersaglio(tok, codici, riga["is_9"])
        self.ids, self.mappa, self.parole = U.codifica_sogno(tok, riga["text"], riga["is_9"])
        self.n = len(self.parole)
        self.val = Valutatore(modello, tok, seq2seq, self.bersaglio, spans, inizio, lotto)
        self.pieno = self.val.per_codice([self.ids])[0] if self.istanze else None

    def mappe(self, globali, teste=False, solo=None):
        """{metodo: [codici, parole]}, attention con ogni aggregazione. Con `solo` =
        "attnlrp", la sola mappa AttnLRP (il ricalcolo del 2026-12-09)."""
        m = self.val.m
        if solo == "attnlrp":
            return {"attnlrp": attnlrp(self.val, self.ids, self.mappa, self.n)}, None
        if solo is not None:
            raise ValueError(f"solo={solo!r}: si rifa' solo l'AttnLRP")
        out = {"occlusione": M.occlusione(self.val, self.ids, self.mappa, self.n, self.pieno),
               "gradiente": M.gradiente_input(self.val, self.ids, self.mappa, self.n),
               "attnlrp": attnlrp(self.val, self.ids, self.mappa, self.n)}
        M.imposta_kernel(m, "eager")
        try:
            att = M.attention(self.val, self.ids, self.mappa, self.n, self.seq2seq,
                              globali, teste)
        finally:
            M.imposta_kernel(m, "sdpa")
        teste_arr = att.pop("teste", None)
        out.update({f"att_{k}": v for k, v in att.items()})
        return out, teste_arr


def spiega(s, globali, soft=True, estrazioni=F.ESTRAZIONI_CASUALI, teste=False):
    """Mappe e AOPC di ogni codice del sogno, piu' il caso."""
    mappe, teste_arr = s.mappe(globali, teste)
    aopc = {k: F.aopc(F.curve(s.val, s.ids, s.mappa, s.n, s.pieno, v, soft=soft))
            for k, v in mappe.items()}
    caso = [F.aopc(F.curve(s.val, s.ids, s.mappa, s.n, s.pieno, r, soft=soft, seme=e + 1))
            for e, r in enumerate(F.casuali(len(s.istanze), s.n, estrazioni,
                                            seme=zlib.crc32(s.riga["dream_id"].encode())))]
    aopc["caso"] = {t: np.mean([c[t] for c in caso], 0) for t in caso[0]}
    codici = []
    for c, ist in enumerate(s.istanze):
        codici.append({
            "categoria": ist["categoria"], "codice": ist["codice"],
            "occorrenza": ist["occorrenza"], "corretto": corretto(ist, s.riga["gold"]),
            "logp": round(float(s.pieno[c]), 4),
            "mappe": {k: [round(float(x), 5) for x in v[c]] for k, v in mappe.items()},
            "aopc": {k: {t: round(float(x[c]), 5) for t, x in a.items()} for k, a in aopc.items()},
        })
    return {"sogno": s.riga["dream_id"], "parole": s.parole, "codici": codici}, mappe, teste_arr


# --- i controlli di partenza ----------------------------------------------------

def smoke(modello, tok, seq2seq, inizio, riga):
    """Su un sogno: eager contro SDPA, NaN, strati di attention, coerenza del padding,
    e il tempo di ogni passo."""
    s = Sogno(modello, tok, seq2seq, inizio, riga)
    t0 = time.time()
    sdpa = s.val.per_token([s.ids])
    M.imposta_kernel(modello, "eager")
    try:
        eager = s.val.per_token([s.ids])
    finally:
        M.imposta_kernel(modello, "sdpa")
    diff = float(np.abs(sdpa - eager).max())
    print(f"F13: log-prob per token, eager contro SDPA: differenza massima {diff:.4f}; "
          f"NaN {int(np.isnan(sdpa).sum())} e {int(np.isnan(eager).sum())}")
    if np.isnan(sdpa).any() or np.isnan(eager).any():
        raise SystemExit("logit NaN: nessuna spiegazione e' affidabile (F13)")
    # lo stesso ingresso da solo e dentro un lotto con un ingresso piu' corto
    insieme = s.val.per_codice([s.ids, U.togli(s.ids, s.mappa, [0])])[0]
    print(f"padding: log-prob dei codici da solo e in lotto, differenza massima "
          f"{float(np.abs(insieme - s.pieno).max()):.4f}")
    print(f"{len(s.istanze)} codici, {s.n} parole, {len(s.ids)} token di prompt, "
          f"{len(s.bersaglio)} di bersaglio")
    t = time.time()
    mappe, _ = s.mappe(M.strati_globali(modello, seq2seq))
    print(f"mappe ({', '.join(mappe)}): {time.time() - t:.1f} s; strati di attention "
          f"come il ramo testuale ({M.strati_attesi(modello, seq2seq)})")
    t = time.time()
    F.curve(s.val, s.ids, s.mappa, s.n, s.pieno, mappe["occlusione"])
    un_metodo = time.time() - t
    n_metodi = len(mappe) + F.ESTRAZIONI_CASUALI
    print(f"curve di fedelta' di un metodo: {un_metodo:.1f} s; per sogno con {n_metodi} "
          f"metodi e caso, circa {un_metodo * n_metodi / 60:.1f} min")
    # i limiti NAOPC fino al 5 %, poi in proporzione alle forward fino al 50 %
    t = time.time()
    F.limiti(s.val, s.ids, s.mappa, s.n, s.pieno, 0, livelli=(0.05,))
    def forward(k):
        return sum(s.n - i for i in range(k))
    stima = (time.time() - t) * forward(U.quante(max(F.LIVELLI), s.n)) / forward(U.quante(0.05, s.n))
    print(f"limiti NAOPC di un codice (fascio 1): circa {stima / 60:.1f} min")
    for c, ist in enumerate(s.istanze[:3]):
        top = U.classifica(list(mappe["occlusione"][c]))[:5]
        print(f"  {ist['codice']:<12} occlusione: {[s.parole[w] for w in top]}")
    print(f"smoke in {time.time() - t0:.0f} s")


def rumore(modello, tok, seq2seq, inizio, righe, quanti, lotto=16):
    """Quanto cambia il log-prob dello stesso ingresso col lotto in cui sta.

    In bf16 il risultato dipende dalla forma del lotto: lo stesso sogno da solo, primo o
    ultimo fra varianti piu' corte, o accanto a una variante cortissima che allarga il
    padding, non da' lo stesso numero. Un'occlusione piu' piccola di questa
    oscillazione non si distingue dal rumore. Si confronta con le occlusioni vere.
    """
    diffs, occ_tutte, occ_prime = [], [], []
    fatti = 0
    for r in righe:
        if fatti == quanti:
            break
        s = Sogno(modello, tok, seq2seq, inizio, r, lotto=lotto)
        if not s.istanze or s.n < 3:
            continue
        fatti += 1
        varianti = [U.togli(s.ids, s.mappa, [w]) for w in range(min(s.n, lotto - 1))]
        corta = U.tieni(s.ids, s.mappa, [0])
        contesti = [[s.ids] + varianti, varianti + [s.ids], [s.ids, corta],
                    [corta] * (lotto - 1) + [s.ids]]
        posizioni = [0, len(varianti), 0, lotto - 1]
        for ingressi, k in zip(contesti, posizioni):
            lp = s.val.per_codice(ingressi)[k]
            diffs.extend(np.abs(lp - s.pieno).tolist())
        occ = M.occlusione(s.val, s.ids, s.mappa, s.n, s.pieno)
        occ_tutte.extend(np.abs(occ).ravel().tolist())
        occ_prime.extend(occ.max(1).tolist())
        print(f"  {r['dream_id']}: rumore massimo {max(diffs[-4 * len(s.istanze):]):.4f}, "
              f"occlusione migliore mediana {np.median(occ.max(1)):.3f}")
    d, o, p = np.array(diffs), np.array(occ_tutte), np.array(occ_prime)
    soglia = float(np.percentile(d, 95))
    return {"sogni": fatti, "confronti": int(len(d)),
            "rumore": {"mediana": float(np.median(d)), "p95": soglia, "massimo": float(d.max())},
            "occlusione_abs": {"mediana": float(np.median(o)), "p95": float(np.percentile(o, 95))},
            "occlusione_migliore": {"mediana": float(np.median(p)), "p5": float(np.percentile(p, 5))},
            "quota_occlusioni_sopra_p95_rumore": float(np.mean(o > soglia)),
            "quota_migliori_sopra_p95_rumore": float(np.mean(p > soglia))}


# --- prova di sanita', sonde, sopravvivenza -------------------------------------

def sanita(modello, tok, seq2seq, inizio, righe, globali, solo=None):
    """Le mappe di nuovo con l'adapter spento, sugli stessi codici."""
    con, senza = {}, {}
    for r in righe:
        s = Sogno(modello, tok, seq2seq, inizio, r)
        if not s.istanze:
            continue
        a, _ = s.mappe(globali, solo=solo)
        with modello.disable_adapter():
            s.pieno = s.val.per_codice([s.ids])[0]
            b, _ = s.mappe(globali, solo=solo)
        for k in a:
            con.setdefault(k, []).extend(list(a[k]))
            senza.setdefault(k, []).extend(list(b[k]))
    return F.sanita(con, senza)


def sonde(modello, tok, seq2seq, inizio, righe, quante, globali, solo=None):
    """Le modifiche con risposta nota: il codice compare, e la spiegazione lo lega
    alle parole cambiate?"""
    from hvdc.finetune.generate import genera

    out = {}
    for nome, sonda in F.SONDE.items():
        candidati = []
        for r in righe:
            if sonda["codice"] in r["pred"].get(sonda["categoria"], []):
                continue   # il codice c'era gia': la comparsa non sarebbe della modifica
            testo = F.applica_sonda(r["text"], sonda)
            if testo is not None:
                candidati.append({**r, "text": testo})
            if len(candidati) == quante:
                break
        esiti = genera(modello, tok, [{"dream_id": c["dream_id"], "text": c["text"],
                                       "is_9_category_only": c["is_9"]} for c in candidati],
                       device="cuda")
        comparsi, per_metodo = 0, {}
        for c, (_, codici, _, _) in zip(candidati, esiti):
            if sonda["codice"] not in codici.get(sonda["categoria"], []):
                continue
            comparsi += 1
            s = Sogno(modello, tok, seq2seq, inizio, {**c, "pred": codici})
            k = next(i for i, ist in enumerate(s.istanze)
                     if ist["categoria"] == sonda["categoria"] and ist["codice"] == sonda["codice"])
            mappe, _ = s.mappe(globali, solo=solo)
            for metodo, v in mappe.items():
                per_metodo.setdefault(metodo, []).append(F.esito_sonda(v[k], s.parole, sonda["parole"]))
        out[nome] = {"provati": len(candidati), "comparsi": comparsi,
                     "metodi": {m: {"prima": float(np.mean([e["prima"] for e in v])),
                                    "rango_mediano": float(np.median(
                                        [e["rango"] for e in v if e["rango"] is not None] or [np.nan])),
                                    "quota_massa_media": float(np.nanmean(
                                        [np.nan if e["quota_massa"] is None else e["quota_massa"]
                                         for e in v]))}
                                for m, v in per_metodo.items()}}
        print(f"sonda {nome}: {comparsi}/{len(candidati)} comparsi")
    return out


def sopravvivenza(modello, tok, registrati, righe, quota=QUOTA_RIGENERA, seme=SEED, solo=None):
    """Si tolgono dal testo le parole in cima alla mappa, si rigenera: il codice resta?
    Secondaria: binaria e rumorosa (Chan et al. 2022). Con `solo`, quel metodo e basta,
    senza il caso."""
    from hvdc.finetune.generate import genera

    rng = np.random.default_rng(seme)
    per_id = {r["dream_id"]: r for r in righe}
    lavori = []
    for rec in registrati:
        r = per_id[rec["sogno"]]
        n = len(rec["parole"])
        k = U.quante(quota, n)
        for ist in rec["codici"]:
            metodi = {m: v for m, v in ist["mappe"].items() if solo in (None, m)}
            caso = list(rng.random(n))   # estratto comunque: l'ordine del generatore resta
            if solo is None:
                metodi["caso"] = caso
            for m, v in metodi.items():
                lavori.append((m, ist, {"dream_id": r["dream_id"], "is_9_category_only": r["is_9"],
                                        "text": U.testo_senza(r["text"], U.classifica(v)[:k])}))
    # il device esplicito: senza, l'encoder di T5Gemma 2 riceveva gli id sulla CPU
    esiti = genera(modello, tok, [x for _, _, x in lavori], device="cuda")
    resta = {}
    for (m, ist, _), (_, codici, _, _) in zip(lavori, esiti):
        resta.setdefault(m, []).append(F.sopravvive(codici, ist))
    return {m: {"n": len(v), "sopravvive": float(np.mean(v))} for m, v in resta.items()}


def file_naopc(fold, sistema, seme, fascio, fetta=None):
    """Un sogno per riga, come le mappe: il NAOPC di 30 sogni non sta in 24 ore, e
    tenuto solo in memoria un job fermato al limite lo perdeva tutto (2026-11-02). Ogni
    fetta di un run diviso ha il suo file: due job che appendono allo stesso si mescolano."""
    base = CARTELLA / fold / f"{sistema}_s{seme}"
    coda = "" if fetta is None else f"_fetta{fetta}"
    return base.parent / f"{base.name}_naopc_f{fascio}{coda}.jsonl"


def file_fetta_mappe(jsonl, i):
    """Il file di una fetta delle mappe: le mappe di Gemma 4 sul test sono circa 44 ore,
    e il NAOPC non parte finche' non ci sono tutte."""
    return jsonl.with_name(f"{jsonl.stem}_mappe{i}.jsonl")


def riunisci_fette_mappe(jsonl, righe):
    """Le fette delle mappe nel file del run, nell'ordine del fold: lo stesso file che
    avrebbe scritto un run solo. Un sogno gia' nel file non si duplica. Le fette restano
    dove sono, cosi' un run riunito due volte da' lo stesso file."""
    fette = sorted(jsonl.parent.glob(f"{jsonl.stem}_mappe*.jsonl"))
    if not fette:
        return
    per_sogno = {}
    for f in [jsonl] + fette:
        for rec in leggi_jsonl(f):
            per_sogno.setdefault(rec["sogno"], rec)
    ordine = [r["dream_id"] for r in righe if r["dream_id"] in per_sogno]
    nel_fold = set(ordine)
    ordine += [s for s in per_sogno if s not in nel_fold]
    scrivi_testo(jsonl, "".join(json.dumps(per_sogno[s], ensure_ascii=False) + "\n"
                                for s in ordine))
    print(f"riunite {len(fette)} fette delle mappe: {len(ordine)} sogni in {jsonl.name}")


def fette_naopc(fold, sistema, seme, fascio):
    """I file dei sogni delle fette, non quelli dei loro codici (`file_codici_naopc`)."""
    base = file_naopc(fold, sistema, seme, fascio)
    return sorted(f for f in base.parent.glob(f"{base.stem}_fetta*.jsonl")
                  if re.fullmatch(rf"{re.escape(base.stem)}_fetta\d+\.jsonl", f.name))


def file_codici_naopc(file):
    """I limiti di ogni codice finito, accanto al file dei sogni: sul test un sogno lungo
    supera da solo le 24 ore di un job (2026-11-10), e salvato per sogno ripartiva da zero
    a ogni ripresa. Il costo dei limiti e' quadratico nelle parole del sogno."""
    return file.with_name(f"{file.stem}_codici.jsonl")


def campione_naopc(fatti, righe, n, casuali, seme=SEED):
    """I sogni del NAOPC. Sul dev i primi `n`; con `casuali`, `n` estratti con un seme fisso
    fra tutti quelli del fold, cosi' il campione non dipende dall'ordine del file ne' da
    quali sogni un job ha gia' fatto (il test, deciso il 2026-11-06)."""
    if not casuali:
        return fatti[:n]
    ids = sorted(r["dream_id"] for r in righe)
    scelti = [ids[i] for i in np.random.default_rng(seme).permutation(len(ids))[:n]]
    per_id = {f["sogno"]: f for f in fatti}
    return [per_id[d] for d in scelti if d in per_id]


def riassumi_naopc(per_sogno):
    """{metodo: {tipo: n, media, mediana}} dai valori di ogni sogno."""
    valori = {}
    for d in per_sogno:
        for metodo, tipi in d.items():
            for tipo, v in tipi.items():
                valori.setdefault(metodo, {}).setdefault(tipo, []).extend(v)
    return {m: {t: {"n": len(v), "media": float(np.mean(v)), "mediana": float(np.median(v))}
                for t, v in d.items()} for m, d in valori.items()}


def naopc(modello, tok, seq2seq, inizio, registrati, righe, fascio=1, lotto=16, file=None,
          leggi=()):
    """L'AOPC duro di ogni metodo fra i limiti del suo codice: il confronto fra
    architetture, esplorativo (knowledge_base, Task 7). Con `file`, i limiti di ogni
    codice si scrivono appena fatti nel file dei codici e il sogno, finiti tutti, nel
    file dei sogni; un job ripreso salta i sogni scritti e, nel sogno a meta', i codici
    scritti. `leggi` sono altri file da cui prendere sogni e codici fatti, le fette di un
    run diviso."""
    per_id = {r["dream_id"]: r for r in righe}
    fatti, limiti_fatti = {}, {}
    for f in [*leggi, *([file] if file is not None else [])]:
        for r in leggi_jsonl(f):
            fatti[r["sogno"]] = r["valori"]
        for r in leggi_jsonl(file_codici_naopc(f)):
            limiti_fatti[(r["sogno"], r["codice"])] = {t: tuple(v) for t, v in r["limiti"].items()}
    fh = file.open("a", encoding="utf-8") if file is not None else None
    fc = file_codici_naopc(file).open("a", encoding="utf-8") if file is not None else None
    try:
        for rec in registrati:
            if not rec["codici"] or rec["sogno"] in fatti:
                continue
            s = None   # il sogno si prepara solo se manca almeno un codice
            valori = {}
            t0 = time.time()
            for c, ist in enumerate(rec["codici"]):
                lim = limiti_fatti.get((rec["sogno"], c))
                if lim is None:
                    if s is None:
                        s = Sogno(modello, tok, seq2seq, inizio, per_id[rec["sogno"]], lotto=lotto)
                    lim = F.limiti(s.val, s.ids, s.mappa, s.n, s.pieno, c, fascio=fascio)
                    if fc is not None:
                        fc.write(json.dumps({"sogno": rec["sogno"], "codice": c,
                                             "limiti": lim}) + "\n")
                        fc.flush()
                    print(f"    codice {c + 1}/{len(rec['codici'])}: "
                          f"{(time.time() - t0) / 60:.1f} min dall'inizio del sogno")
                for metodo, a in ist["aopc"].items():
                    for tipo in ("comp", "suff"):
                        x = F.naopc(a[tipo], *lim[tipo], tipo)
                        if x is not None:
                            valori.setdefault(metodo, {}).setdefault(tipo, []).append(x)
            fatti[rec["sogno"]] = valori
            if fh is not None:
                fh.write(json.dumps({"sogno": rec["sogno"], "valori": valori}) + "\n")
                fh.flush()
            print(f"  NAOPC {len(fatti)}/{len(registrati)} {rec['sogno']}: "
                  f"{len(rec['codici'])} codici")
    finally:
        for h in (fh, fc):
            if h is not None:
                h.close()
    # solo i sogni chiesti: un file scritto con un --naopc piu' grande non li allarga
    return riassumi_naopc([fatti[r["sogno"]] for r in registrati if r["sogno"] in fatti])


# Il worker ritocca il suo lucchetto ogni BATTITO: uno fermo da DURATA_LUCCHETTO e' di un
# job morto (il walltime arriva a meta' di un codice) e un altro worker lo riprende.
BATTITO = 300
DURATA_LUCCHETTO = 1800


class Battito:
    """Tiene vivo un lucchetto mentre il codice si calcola, da un thread a parte."""

    def __init__(self, percorso, ogni=BATTITO):
        import threading

        self.percorso, self.ogni = percorso, ogni
        self.fermo = threading.Event()
        self.thread = threading.Thread(target=self._batti, daemon=True)

    def _batti(self):
        while not self.fermo.wait(self.ogni):
            try:
                os.utime(self.percorso)
            except FileNotFoundError:
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.fermo.set()
        self.thread.join()


def limiti_scritti(fold, sistema, seme, fascio):
    """Le unita' (sogno, codice) gia' nei file dei codici, di ogni fetta e worker."""
    fatte = set()
    for f in [file_naopc(fold, sistema, seme, fascio), *fette_naopc(fold, sistema, seme, fascio)]:
        fatte |= {(r["sogno"], r["codice"]) for r in leggi_jsonl(file_codici_naopc(f))}
    return fatte


def unita_naopc(registrati, fatte, sogni_fatti=()):
    """Le unita' ancora da fare, le piu' care prima: un sogno lungo comincia subito e i suoi
    codici si spargono su piu' job. Il costo di un codice va come le parole al quadrato,
    e cresce con i codici del sogno (misurato il 2026-11-11 sui log del test)."""
    out = [(len(r["parole"]) ** 2 * len(r["codici"]), r["sogno"], c)
           for r in registrati if r["sogno"] not in sogni_fatti
           for c in range(len(r["codici"])) if (r["sogno"], c) not in fatte]
    return [(s, c) for _, s, c in sorted(out, key=lambda x: (-x[0], x[1], x[2]))]


def prendi(lucchetti, sogno, c, ora=None):
    """Prende l'unita' creando il suo lucchetto, atomicamente; False se e' di un altro job.
    Un lucchetto scaduto (job morto al walltime con l'unita' a meta') si riprende
    rinominandolo: fra due job che lo trovano scaduto, il rename riesce a uno solo."""
    p = lucchetti / f"{sogno}__{c}"
    chi = f"{os.environ.get('SLURM_JOB_ID', os.getpid())}\n"
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, chi.encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                eta = (time.time() if ora is None else ora) - p.stat().st_mtime
            except FileNotFoundError:
                continue
            if eta < DURATA_LUCCHETTO:
                return False
            try:
                p.rename(p.with_name(f"{p.name}.scaduto{chi.strip()}_{time.time_ns()}"))
            except FileNotFoundError:
                return False
    return False


def naopc_coda(modello, tok, seq2seq, inizio, registrati, righe, fold, sistema, seme,
               fascio=1, lotto=16, lavoratore=None, attendi=True, limiti_mancanti=False):
    """Un worker della coda del NAOPC: prende un codice alla volta, fra tutti quelli dei
    sogni del campione non ancora fatti, e ne scrive i limiti nel suo file. Piu' worker
    girano insieme senza dividersi i sogni in anticipo: un sogno da 240 ore-GPU (Gemma 4
    sul test) si sparge su tutti invece di occupare una fetta per dieci giorni. Il sogno
    intero lo scrive il run senza --coda, che trova i limiti e non ricalcola nulla.

    Con `limiti_mancanti` entrano anche i sogni gia' scritti nei file dei sogni ma senza i
    limiti di ogni codice: quelli del primo giro del test (2026-11-09/10), prima che i
    limiti si salvassero. Servono per rifare il NAOPC di un metodo (l'AttnLRP di Gemma 4,
    2026-12-09): i limiti non dipendono dal metodo, quindi gli altri metodi devono tornare
    uguali, e `applica_attnlrp` lo controlla."""
    lavoratore = lavoratore or os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    if not lavoratore.isdigit():
        raise SystemExit(f"--coda: identificativo del worker non numerico: {lavoratore}")
    file = file_naopc(fold, sistema, seme, fascio, lavoratore)
    lucchetti = file.parent / f"{file_naopc(fold, sistema, seme, fascio).stem}_lucchetti"
    lucchetti.mkdir(parents=True, exist_ok=True)
    per_id = {r["dream_id"]: r for r in righe}
    sogni_fatti = set()
    if not limiti_mancanti:
        for f in [file_naopc(fold, sistema, seme, fascio), *fette_naopc(fold, sistema, seme, fascio)]:
            sogni_fatti |= {r["sogno"] for r in leggi_jsonl(f)}
    per_sogno = {r["sogno"]: r for r in registrati}
    s, corrente, fatte_qui, fc = None, None, 0, None

    def giro():
        # le unita' da fare, e quelle fra loro che questo worker riesce a prendere
        restano = unita_naopc(registrati, limiti_scritti(fold, sistema, seme, fascio), sogni_fatti)
        for u in restano:
            if prendi(lucchetti, *u):
                yield u
        # nessuna libera: se altri le hanno ancora, una sola attesa oltre la durata del
        # lucchetto, per riprendere quelle di un job morto nel frattempo
        if attesa[0] and unita_naopc(registrati, limiti_scritti(fold, sistema, seme, fascio),
                                     sogni_fatti):
            attesa[0] = False
            time.sleep(DURATA_LUCCHETTO + BATTITO)
            yield from giro()

    attesa = [attendi]
    try:
        for sogno, c in giro():
            # un altro worker puo' averla finita fra la lettura dei file e il lucchetto
            # (un lucchetto scaduto ripreso): si rilegge prima di spendere ore
            if (sogno, c) in limiti_scritti(fold, sistema, seme, fascio):
                continue
            if corrente != sogno:   # le unita' di un sogno sono contigue: si prepara una volta
                s, corrente = Sogno(modello, tok, seq2seq, inizio, per_id[sogno], lotto=lotto), sogno
            t0 = time.time()
            with Battito(lucchetti / f"{sogno}__{c}"):
                lim = F.limiti(s.val, s.ids, s.mappa, s.n, s.pieno, c, fascio=fascio)
            if fc is None:
                file.touch()   # il file dei sogni, vuoto: e' quello che fette_naopc trova
                fc = file_codici_naopc(file).open("a", encoding="utf-8")
            fc.write(json.dumps({"sogno": sogno, "codice": c, "limiti": lim}) + "\n")
            fc.flush()
            fatte_qui += 1
            print(f"    {sogno} codice {c + 1}/{len(per_sogno[sogno]['codici'])}: "
                  f"{(time.time() - t0) / 60:.1f} min")
    finally:
        if fc is not None:
            fc.close()
    print(f"worker {lavoratore}: {fatte_qui} codici; coda vuota o presa tutta da altri")
    return fatte_qui


# --- l'AttnLRP di Gemma 4, rifatto ----------------------------------------------
#
# Fino al 2026-12-09 le regole AttnLRP si applicavano alle classi di `gemma4`, mentre Gemma
# 4 12B si carica con quelle di `gemma4_unified`: la sua "AttnLRP" era il gradiente x
# input, su dev e test. Si rifanno la sola mappa AttnLRP, le sue curve (con le stesse
# maschere soft: il loro seme e' per codice, soglia e tipo) e cio' che ne dipende; le mappe
# degli altri metodi restano quelle registrate, e il riassunto rifatto deve ridarle
# identiche. Gemma 3 e T5Gemma 2 non sono toccati.

DATA_ATTNLRP = "2026-12-09"
# Quanto media e mediana del NAOPC degli altri metodi possono spostarsi quando i limiti di
# un sogno si rifanno sulla GPU: rumore numerico, non un cambio di metodo. Fissata prima di
# lanciare il ricalcolo (2026-12-18); lo scarto vero va nel riassunto.
TOLLERANZA_NAOPC = 1e-3


def file_attnlrp(jsonl, fetta=None):
    """Il file del ricalcolo, uno per fetta: due job non appendono allo stesso."""
    return jsonl.with_name(f"{jsonl.stem}_attnlrp{'' if fetta is None else fetta}.jsonl")


def attnlrp_rifatti(jsonl):
    """{sogno: record} da tutti i file del ricalcolo del run, fette comprese."""
    out = {}
    for f in sorted(jsonl.parent.glob(f"{jsonl.stem}_attnlrp*.jsonl")):
        if re.fullmatch(rf"{re.escape(jsonl.stem)}_attnlrp\d*\.jsonl", f.name):
            for r in leggi_jsonl(f):
                out.setdefault(r["sogno"], r)
    return out


def rifai_attnlrp_sogno(s, rec, soft=True):
    """La mappa AttnLRP di un sogno registrato e le sue AOPC, piu' il controllo che il
    modello sia quello del run: il gradiente x input rifatto contro quello salvato, il
    log-prob contro quello salvato."""
    chiave = lambda i: (i["categoria"], i["codice"], i["occorrenza"])   # noqa: E731
    if [chiave(i) for i in s.istanze] != [chiave(c) for c in rec["codici"]]:
        raise RuntimeError(f"{rec['sogno']}: i codici non sono quelli registrati")
    mappa = attnlrp(s.val, s.ids, s.mappa, s.n)
    grad = M.gradiente_input(s.val, s.ids, s.mappa, s.n)
    rho = [F.somiglianza(g, c["mappe"]["gradiente"]) for g, c in zip(grad, rec["codici"])]
    a = F.aopc(F.curve(s.val, s.ids, s.mappa, s.n, s.pieno, mappa, soft=soft))
    logp = np.array([c["logp"] for c in rec["codici"]])
    return {"sogno": rec["sogno"],
            "mappe": [[round(float(x), 5) for x in v] for v in mappa],
            "aopc": [{t: round(float(x[c]), 5) for t, x in a.items()} for c in range(len(mappa))],
            "controllo": {"gradiente_rho": [None if r is None else round(r, 4) for r in rho],
                          "logp_diff": round(float(np.abs(s.pieno - logp).max()), 4)}}


def rifai_attnlrp(modello, tok, seq2seq, inizio, registrati, righe, jsonl, destinazione,
                  soft=True, lotto=16):
    """I sogni registrati non ancora rifatti, in `destinazione`; riprende dove si e' fermato."""
    import torch

    per_id = {r["dream_id"]: r for r in righe}
    gia = set(attnlrp_rifatti(jsonl))
    t0, fatti = time.time(), 0
    with destinazione.open("a", encoding="utf-8") as fh:
        for rec in registrati:
            if not rec["codici"] or rec["sogno"] in gia:
                continue
            s = Sogno(modello, tok, seq2seq, inizio, per_id[rec["sogno"]], lotto=lotto)
            out = rifai_attnlrp_sogno(s, rec, soft)
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            fatti += 1
            torch.cuda.empty_cache()
            rho = [r for r in out["controllo"]["gradiente_rho"] if r is not None]
            print(f"  attnlrp {fatti} {rec['sogno']}: {len(rec['codici'])} codici, gradiente "
                  f"rho min {min(rho, default=float('nan')):.3f}, logp diff "
                  f"{out['controllo']['logp_diff']:.3f}, {(time.time() - t0) / 60:.1f} min")
    return fatti


def ricalcola_naopc(fold, sistema, seme, fascio, registrati):
    """Il NAOPC di ogni metodo dai limiti registrati: non dipendono dal metodo, quindi una
    mappa nuova non chiede di cercarli di nuovo. Restituisce il riassunto e i testi con cui
    riscrivere i file dei sogni (cosi' un run successivo non riprende i valori vecchi):
    li scrive chi ha controllato il riassunto, o un controllo fallito lascerebbe i file a
    meta'. Un sogno dei file senza tutti i limiti ferma tutto: sul test il seme 42 di
    Gemma 4 ne aveva 27 su 57, scritti prima che i limiti si salvassero (2026-12-14)."""
    files = [file_naopc(fold, sistema, seme, fascio), *fette_naopc(fold, sistema, seme, fascio)]
    limiti = {}
    for f in files:
        for r in leggi_jsonl(file_codici_naopc(f)):
            limiti[(r["sogno"], r["codice"])] = r["limiti"]
    if not limiti:
        return None, {}   # limiti mai salvati (il NAOPC del dev): non si puo' rifare senza GPU
    per_sogno = {}
    for rec in registrati:
        if not rec["codici"]:
            continue
        if any((rec["sogno"], c) not in limiti for c in range(len(rec["codici"]))):
            continue   # come nel run: un sogno senza tutti i limiti non entra
        valori = {}
        for c, ist in enumerate(rec["codici"]):
            lim = limiti[(rec["sogno"], c)]
            for metodo, a in ist["aopc"].items():
                for tipo in ("comp", "suff"):
                    x = F.naopc(a[tipo], *lim[tipo], tipo)
                    if x is not None:
                        valori.setdefault(metodo, {}).setdefault(tipo, []).append(x)
        per_sogno[rec["sogno"]] = valori
    scritti, testi = set(), {}
    for f in files:
        vecchi = leggi_jsonl(f)
        scritti |= {r["sogno"] for r in vecchi}
        if vecchi:
            senza = sorted({r["sogno"] for r in vecchi} - per_sogno.keys())
            if senza:
                raise SystemExit(
                    f"naopc: {len(senza)} sogni scritti senza i limiti di ogni codice "
                    f"({', '.join(senza[:5])}...): prima --coda --limiti-mancanti")
            testi[f] = "".join(json.dumps({"sogno": r["sogno"],
                                           "valori": per_sogno[r["sogno"]]}) + "\n"
                               for r in vecchi)
    return (riassumi_naopc([per_sogno[r["sogno"]] for r in registrati if r["sogno"] in scritti]),
            testi)


def _uguali(a, b, tolleranza=1e-9):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            _uguali(a[k], b[k], tolleranza) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(
            _uguali(x, y, tolleranza) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tolleranza or (np.isnan(a) and np.isnan(b))
    return a == b


def applica_attnlrp(jsonl, riassunto_file, fatti, fold, sistema, seme, fascio=1,
                    naopc_n=0, naopc_casuali=False, righe=()):
    """Le mappe rifatte nel file del run e il riassunto ricalcolato. Il file di prima resta
    accanto (`_prima_attnlrp`); i metodi non toccati devono dare numeri identici, o si
    ferma tutto senza scrivere."""
    nuovi = attnlrp_rifatti(jsonl)
    mancano = [f["sogno"] for f in fatti if f["codici"] and f["sogno"] not in nuovi]
    if mancano:
        raise SystemExit(f"attnlrp: mancano {len(mancano)} sogni, prima il ricalcolo")
    rho, diff = [], []
    for f in fatti:
        if not f["codici"]:
            continue
        n = nuovi[f["sogno"]]
        rho += [r for r in n["controllo"]["gradiente_rho"] if r is not None]
        diff.append(n["controllo"]["logp_diff"])
        for c, ist in enumerate(f["codici"]):
            ist["mappe"]["attnlrp"] = n["mappe"][c]
            ist["aopc"]["attnlrp"] = n["aopc"][c]
    prima = json.loads(riassunto_file.read_text(encoding="utf-8"))
    righe_cod = [{**c, "sogno": f["sogno"]} for f in fatti for c in f["codici"]]
    metodi = list(prima["fedelta"])
    riassunto = {**prima,
                 "fedelta": F.riassumi(righe_cod, metodi),
                 "fedelta_corretti": F.riassumi([x for x in righe_cod if x["corretto"]], metodi)}
    for k in ("fedelta", "fedelta_corretti"):
        for m in metodi:
            if m != "attnlrp" and not _uguali(riassunto[k][m], prima[k][m]):
                raise SystemExit(f"attnlrp: {k}/{m} cambia ricalcolando, e non dovrebbe")
    controllo = {"data": DATA_ATTNLRP,
                 "motivo": "le regole AttnLRP non erano applicate alle classi gemma4_unified",
                 "sogni": len(nuovi),
                 "gradiente_rho_mediana": float(np.median(rho)),
                 "gradiente_rho_p1": float(np.percentile(rho, 1)),
                 "logp_diff_max": float(max(diff))}
    testi_naopc = {}
    if "naopc" in prima:
        nuovo, testi_naopc = ricalcola_naopc(fold, sistema, seme, fascio,
                                             campione_naopc(fatti, righe, naopc_n, naopc_casuali))
        if nuovo is not None:
            # i limiti rifatti sulla GPU (--limiti-mancanti) possono differire per rumore
            # numerico da quelli del primo giro: gli altri metodi devono restare entro
            # TOLLERANZA_NAOPC, e lo scarto si registra
            for m in prima["naopc"]:
                if m != "attnlrp" and not _uguali(nuovo[m], prima["naopc"][m], TOLLERANZA_NAOPC):
                    raise SystemExit(f"attnlrp: naopc/{m} cambia ricalcolando, e non dovrebbe")
            riassunto["naopc"] = nuovo
            controllo["naopc_scarto_max_altri_metodi"] = max(
                (abs(nuovo[m][t][k] - prima["naopc"][m][t][k])
                 for m in prima["naopc"] if m != "attnlrp"
                 for t in prima["naopc"][m] for k in ("media", "mediana")), default=0.0)
        controllo["naopc"] = nuovo is not None
    riassunto["attnlrp_rifatto"] = {**prima.get("attnlrp_rifatto", {}), **controllo}
    for f, t in testi_naopc.items():
        scrivi_testo(f, t)
    prima_file = jsonl.with_name(f"{jsonl.stem}_prima_attnlrp.jsonl")
    testo = "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in fatti)
    if not prima_file.exists():
        os.replace(jsonl, prima_file)
    scrivi_testo(jsonl, testo)
    scrivi_json(riassunto_file, riassunto, indent=2, ensure_ascii=False)
    print(f"attnlrp applicato: {len(nuovi)} sogni; gradiente rifatto contro salvato, rho "
          f"mediana {controllo['gradiente_rho_mediana']:.4f}; logp diff max "
          f"{controllo['logp_diff_max']:.4f}")
    return riassunto


def rifai_verifiche(modello, tok, seq2seq, inizio, a, righe, fatti, globali, riassunto,
                    riassunto_file):
    """Sanita', sonde e sopravvivenza per la sola AttnLRP, sostituita nel riassunto; gli
    altri metodi restano quelli registrati. Le sonde rigenerano: i sogni provati e i
    codici comparsi devono essere gli stessi di prima."""
    fatto = riassunto["attnlrp_rifatto"]
    if a.sanita and "sanita" in riassunto and not fatto.get("sanita"):
        n = sanita(modello, tok, seq2seq, inizio, righe[:a.sanita], globali, solo="attnlrp")
        if n["attnlrp"]["n"] != riassunto["sanita"]["attnlrp"]["n"]:
            raise SystemExit("sanita': codici diversi da quelli di prima")
        riassunto["sanita"]["attnlrp"], fatto["sanita"] = n["attnlrp"], True
        scrivi_json(riassunto_file, riassunto, indent=2, ensure_ascii=False)
    if a.sonde and "sonde" in riassunto and not fatto.get("sonde"):
        n = sonde(modello, tok, seq2seq, inizio, righe, a.sonde, globali, solo="attnlrp")
        for nome, v in n.items():
            p = riassunto["sonde"][nome]
            if (v["provati"], v["comparsi"]) != (p["provati"], p["comparsi"]):
                raise SystemExit(f"sonda {nome}: {v['provati']}/{v['comparsi']} contro "
                                 f"{p['provati']}/{p['comparsi']} di prima")
            if "attnlrp" in v["metodi"]:
                p["metodi"]["attnlrp"] = v["metodi"]["attnlrp"]
        fatto["sonde"] = True
        scrivi_json(riassunto_file, riassunto, indent=2, ensure_ascii=False)
    if a.sopravvivenza and "sopravvivenza" in riassunto and not fatto.get("sopravvivenza"):
        n = sopravvivenza(modello, tok, fatti[:a.sopravvivenza], righe, solo="attnlrp")
        if n["attnlrp"]["n"] != riassunto["sopravvivenza"]["attnlrp"]["n"]:
            raise SystemExit("sopravvivenza: codici diversi da quelli di prima")
        riassunto["sopravvivenza"]["attnlrp"], fatto["sopravvivenza"] = n["attnlrp"], True
        scrivi_json(riassunto_file, riassunto, indent=2, ensure_ascii=False)


# --- il run ---------------------------------------------------------------------

def esegui(a):
    import torch

    fold = a.fold
    if fold == "test":
        from hvdc.final import SBLOCCA_TEST
        if not SBLOCCA_TEST:
            raise SystemExit("il test resta chiuso fino alla Sessione 18")
    righe = righe_tutte = dati(fold, a.sistema, a.seme)
    if a.limite:
        righe = righe[:a.limite]
    modello, tok, seq2seq, inizio = carica_sistema(a.sistema, a.seme)
    globali = M.strati_globali(modello, seq2seq)
    if a.smoke:
        smoke(modello, tok, seq2seq, inizio, next(r for r in righe if any(r["pred"].values())))
        return
    if a.rumore:
        esito = rumore(modello, tok, seq2seq, inizio, righe, a.rumore, a.lotto)
        destinazione = percorsi(fold, a.sistema, a.seme)[1].with_name(
            f"{a.sistema}_s{a.seme}_rumore.json")
        destinazione.parent.mkdir(parents=True, exist_ok=True)
        destinazione.write_text(json.dumps(esito, indent=2), encoding="utf-8")
        print(json.dumps(esito, indent=2))
        return

    jsonl, riassunto_file, teste_file = percorsi(fold, a.sistema, a.seme)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    if a.limiti_mancanti and not a.coda:
        raise SystemExit("--limiti-mancanti vale solo con --coda")
    if a.coda and (a.fetta or a.fetta_mappe or not a.naopc):
        raise SystemExit("--coda e' un worker del NAOPC: con --naopc, senza --fetta ne' --fetta-mappe")
    if a.fetta_mappe and a.fetta:
        raise SystemExit("--fetta-mappe e --fetta insieme: prima le mappe, poi il NAOPC")
    if a.fetta_mappe and not a.rifai_attnlrp:
        # una fetta delle mappe: il suo file, i sogni i, i+k, ...; niente riassunto
        i, k = (int(x) for x in a.fetta_mappe.split("/"))
        jsonl = file_fetta_mappe(jsonl, i)
        righe = righe[i::k]
    elif not (a.fetta or a.coda or a.rifai_attnlrp):
        # solo il run intero riunisce: le fette del NAOPC girano insieme, e riscriverebbero
        # lo stesso file nello stesso momento
        riunisci_fette_mappe(jsonl, righe)
    fatti = leggi_jsonl(jsonl)
    gia = {f["sogno"] for f in fatti}
    if a.rifai_attnlrp:
        if len(gia) < len(righe_tutte):
            raise SystemExit(f"--rifai-attnlrp: mappe per {len(gia)} sogni su "
                             f"{len(righe_tutte)}, prima il run intero")
        registrati = fatti[:a.limite] if a.limite else fatti
        if a.fetta_mappe:
            i, k = (int(x) for x in a.fetta_mappe.split("/"))
            rifai_attnlrp(modello, tok, seq2seq, inizio, registrati[i::k], righe_tutte, jsonl,
                          file_attnlrp(jsonl, i), not a.senza_soft, a.lotto)
            print(f"fetta {a.fetta_mappe}: l'applica il run senza --fetta-mappe")
            return
        rifai_attnlrp(modello, tok, seq2seq, inizio, registrati, righe_tutte, jsonl,
                      file_attnlrp(jsonl), not a.senza_soft, a.lotto)
        if a.limite:
            print("--limite: il ricalcolo resta nel suo file, il riassunto non si tocca")
            return
        riassunto = applica_attnlrp(jsonl, riassunto_file, fatti, fold, a.sistema, a.seme,
                                    a.fascio, a.naopc, a.naopc_casuali, righe)
        rifai_verifiche(modello, tok, seq2seq, inizio, a, righe, fatti, globali, riassunto,
                        riassunto_file)
        return
    if a.coda:
        if len(gia) < len(righe):
            raise SystemExit(f"--coda: mappe per {len(gia)} sogni su {len(righe)}, prima il run intero")
        naopc_coda(modello, tok, seq2seq, inizio,
                   campione_naopc(fatti, righe, a.naopc, a.naopc_casuali), righe,
                   fold, a.sistema, a.seme, a.fascio, a.lotto,
                   limiti_mancanti=a.limiti_mancanti)
        return
    if a.fetta:
        # una fetta del NAOPC e basta: le mappe devono esserci gia' tutte, o due fette
        # le scriverebbero insieme nello stesso file
        if len(gia) < len(righe):
            raise SystemExit(f"--fetta: mappe per {len(gia)} sogni su {len(righe)}, prima il run intero")
        i, k = (int(x) for x in a.fetta.split("/"))
        scelti = campione_naopc(fatti, righe, a.naopc, a.naopc_casuali)[i::k]
        naopc(modello, tok, seq2seq, inizio, scelti, righe, a.fascio, a.lotto,
              file_naopc(fold, a.sistema, a.seme, a.fascio, i))
        print(f"fetta {i}/{k}: {len(scelti)} sogni; il riassunto lo scrive il run senza --fetta")
        return
    t0 = time.time()
    with jsonl.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(righe):
            if r["dream_id"] in gia:
                continue
            s = Sogno(modello, tok, seq2seq, inizio, r, lotto=a.lotto)
            if not s.istanze:
                rec = {"sogno": r["dream_id"], "parole": s.parole, "codici": []}
            else:
                rec, _, t_arr = spiega(s, globali, soft=not a.senza_soft,
                                       estrazioni=a.estrazioni, teste=a.teste)
                if t_arr is not None:
                    # un file per sogno: un job interrotto non perde quelle gia' fatte
                    teste_file.mkdir(parents=True, exist_ok=True)
                    np.save(teste_file / f"{r['dream_id']}.npy", t_arr)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            fatti.append(rec)
            torch.cuda.empty_cache()
            print(f"  {i + 1}/{len(righe)} {r['dream_id']}: {len(rec['codici'])} codici, "
                  f"{(time.time() - t0) / 60:.1f} min")
    if a.fetta_mappe:
        print(f"fetta delle mappe {a.fetta_mappe}: {len(fatti)} sogni; "
              "il riassunto lo scrive il run senza --fetta-mappe")
        return

    righe_cod = [{**c, "sogno": f["sogno"]} for f in fatti for c in f["codici"]]
    metodi = [m for m in (righe_cod[0]["aopc"] if righe_cod else {}) if m != "caso"]
    riassunto = {"sistema": a.sistema, "seme": a.seme, "fold": fold,
                 "sogni": len(fatti), "codici": len(righe_cod),
                 "fedelta": F.riassumi(righe_cod, metodi),
                 "fedelta_corretti": F.riassumi([x for x in righe_cod if x["corretto"]], metodi)}
    # le verifiche gia' fatte da un job precedente restano, e il riassunto si scrive dopo
    # ognuna: un errore nell'ultima non deve far perdere le prime (e' successo alle sonde)
    if riassunto_file.exists():
        prima = json.loads(riassunto_file.read_text(encoding="utf-8"))
        riassunto.update({k: prima[k] for k in ("sanita", "sonde", "sopravvivenza", "naopc")
                          if k in prima})

    def scrivi():
        scrivi_json(riassunto_file, riassunto, indent=2, ensure_ascii=False)

    scrivi()
    extra = (("sanita", a.sanita, lambda: sanita(modello, tok, seq2seq, inizio,
                                                 righe[:a.sanita], globali)),
             ("sonde", a.sonde, lambda: sonde(modello, tok, seq2seq, inizio, righe, a.sonde,
                                              globali)),
             ("sopravvivenza", a.sopravvivenza,
              lambda: sopravvivenza(modello, tok, fatti[:a.sopravvivenza], righe)),
             ("naopc", a.naopc, lambda: naopc(
                 modello, tok, seq2seq, inizio,
                 campione_naopc(fatti, righe, a.naopc, a.naopc_casuali), righe, a.fascio,
                 a.lotto, file_naopc(fold, a.sistema, a.seme, a.fascio),
                 fette_naopc(fold, a.sistema, a.seme, a.fascio))))
    for chiave, chiesto, calcola in extra:
        if chiesto and chiave not in riassunto:
            riassunto[chiave] = calcola()
            scrivi()
    print(f"riassunto in {riassunto_file}")


def main(argv=None):
    from hvdc.final import sistemi as S

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sistema", required=True, choices=S.tutti())
    ap.add_argument("--seme", type=int, default=SEED, choices=S.semi())
    ap.add_argument("--fold", default="dev", choices=("dev", "test"))
    ap.add_argument("--smoke", action="store_true", help="un sogno: controlli e tempi")
    ap.add_argument("--rumore", type=int, default=0,
                    help="su N sogni: quanto il lotto sposta il log-prob, contro le occlusioni")
    ap.add_argument("--limite", type=int, help="solo i primi N sogni")
    ap.add_argument("--lotto", type=int, default=16)
    ap.add_argument("--estrazioni", type=int, default=F.ESTRAZIONI_CASUALI)
    ap.add_argument("--senza-soft", action="store_true", help="solo le curve dure")
    ap.add_argument("--teste", action="store_true",
                    help="salva l'attention per strato e testa (per scegliere sul dev)")
    ap.add_argument("--sanita", type=int, default=0, help="prova di sanita' su N sogni")
    ap.add_argument("--sonde", type=int, default=0, help="sonde controfattuali, N sogni per sonda")
    ap.add_argument("--naopc", type=int, default=0,
                    help="NAOPC (Edin et al. 2025) sui codici di N sogni: esplorativo e costoso")
    ap.add_argument("--fascio", type=int, default=1, help="il fascio della ricerca dei limiti")
    ap.add_argument("--naopc-casuali", action="store_true",
                    help="i sogni del NAOPC estratti con un seme fisso, non i primi")
    ap.add_argument("--coda", action="store_true",
                    help="un worker del NAOPC: un codice alla volta dalla coda comune")
    ap.add_argument("--limiti-mancanti", action="store_true",
                    help="con --coda: anche i sogni gia' scritti senza i limiti di ogni codice")
    ap.add_argument("--fetta", help="i/k: solo la fetta i di k del NAOPC, in parallelo alle altre")
    ap.add_argument("--fetta-mappe",
                    help="i/k: solo le mappe dei sogni i, i+k, ...; il run senza la riunisce")
    ap.add_argument("--sopravvivenza", type=int, default=0,
                    help="sopravvivenza alla rigenerazione su N sogni")
    ap.add_argument("--rifai-attnlrp", action="store_true",
                    help="solo la mappa AttnLRP e cio' che ne dipende, con le regole corrette "
                         "(Gemma 4, 2026-12-09); con --fetta-mappe i/k, una fetta")
    esegui(ap.parse_args(argv))


if __name__ == "__main__":
    main()
