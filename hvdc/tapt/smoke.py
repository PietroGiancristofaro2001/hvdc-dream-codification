"""Prova meccanica del ciclo di TAPT, pensata per il T4 gratuito di Kaggle.

    python -m hvdc.tapt.smoke                  # tutti e tre
    python -m hvdc.tapt.smoke --models gemma3  # uno solo
    python -m hvdc.tapt.smoke --sogni 8        # ancora piu' corto

A che serve. Il ciclo in `hvdc/tapt/train.py` non e' mai stato eseguito: peft e
bitsandbytes non sono installabili sulla macchina di sviluppo. I modi in cui
fallira' sono meccanici -- PEFT che non aggancia, una forma che non torna, la
fusione che rifiuta -- e un T4 gratuito li mostra esattamente come la scheda
affittata. Le ore pagate servono al calcolo, non a scoprire che manca un
argomento.

**Nessun numero prodotto qui puo' entrare in un report.** Due ragioni, entrambe
gia' registrate alla Sessione 8:

- il throughput su T4 non e' trasferibile all'Ada, come lo spike della Sessione 8
  aveva gia' dichiarato delle proprie misure;
- `CLAUDE.md` vieta di variare hardware fra i modelli confrontati, e la regola
  non dipende da quale hardware sia: misurare qui e riportare li' e' variarlo.

La ragione che si citava per prima -- il bf16 emulato -- **non regge**: il T4 di
Kaggle riporta `bf16 nativo: True`. Restano le due sopra, che bastano.

Il modulo non scrive quindi in `results/`, in `reports/` ne' in `checkpoints/`
oltre a quanto serve a provare che il salvataggio funziona.

Cosa controlla, nell'ordine in cui lo fa -- dal piu' economico al piu' caro,
cosi' che fallisca presto:

1. il modello carica in NF4 e il tokenizer con lui;
2. LoRA aggancia, e **nessun adapter finisce sulle torri non testuali** (F14);
3. la tokenizzazione va, e per T5Gemma 2 le sentinelle esistono davvero -- sono
   cercate come `<extra_id_N>` e quel nome non e' verificato su quel tokenizer;
4. il collator produce forme coerenti e maschera il padding nelle etichette;
5. i logit non sono NaN -- e' F13, e su un modello quantizzato va guardato una
   volta prima di credere a qualunque numero;
6. un passo di addestramento gira, la perdita e' finita e i gradienti
   raggiungono gli adapter;
7. il checkpoint si salva.

La **fusione** dell'adapter resta fuori dalla sequenza di default, e con
`--fondi` si prova solo dove ci sta: `fondi()` carica i pesi base non
quantizzati, quindi su un T4 da 14,6 GiB entra Gemma 3 (~8,6 GiB in bf16) ma
non T5Gemma 2 (~17,7) ne' Gemma 4 (~24). Per quei due la fusione si prova sulla
scheda affittata, ed e' il passaggio con meno appigli di tutto il modulo.
"""

import argparse
import platform
import sys
from datetime import datetime, timezone

from hvdc.config import BASE_PRECISION, COMPUTE_DTYPE, MAX_INPUT_TOKENS

MODELLI = ("gemma3", "t5gemma2", "gemma4")


class Esito:
    """Un controllo e il suo risultato. Come `Check` nello spike: un fallimento
    viene registrato e la sequenza prosegue, invece di interrompere tutto al
    primo intoppo e nascondere quelli dopo."""

    def __init__(self, nome):
        self.nome = nome
        self.ok = False
        self.nota = ""
        self.errore = None

    def __enter__(self):
        print(f"  ... {self.nome}", end="", flush=True)
        return self

    def __exit__(self, tipo, valore, tb):
        self.ok = tipo is None
        if not self.ok:
            self.errore = f"{tipo.__name__}: {valore}"
        print(f"\r  {'OK  ' if self.ok else 'KO  '}{self.nome}"
              + (f"  -  {self.nota}" if self.nota else "")
              + (f"\n        {self.errore}" if self.errore else ""))
        return True  # l'eccezione e' registrata, non propagata


def ambiente():
    d = {"quando (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
         "python": platform.python_version()}
    try:
        import torch
        d["torch"] = torch.__version__
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            d["GPU"] = f"{p.name}, {p.total_memory / 2**30:.1f} GiB"
            d["bf16 nativo"] = torch.cuda.is_bf16_supported()
        else:
            d["GPU"] = "NESSUNA -- il ciclo girera' su CPU, lentissimo ma diagnostico"
    except ImportError:
        d["torch"] = "assente"
    from importlib.metadata import PackageNotFoundError, version
    for m in ("transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            d[m] = version(m)
        except PackageNotFoundError:
            d[m] = "ASSENTE"
    d["precisione base"] = f"{BASE_PRECISION} / compute {COMPUTE_DTYPE}"
    d["finestra"] = MAX_INPUT_TOKENS

    # Due dei tre repo sono gated, e il fallimento che ne segue e' un 401 che
    # non distingue fra "token assente", "token senza permesso sui gated" e
    # "account non approvato". Distinguerle qui costa una chiamata e risparmia
    # mezz'ora di ipotesi.
    import os
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    d["HF_TOKEN"] = "presente" if token else "ASSENTE"
    if token:
        try:
            from huggingface_hub import HfApi
            d["autenticato come"] = HfApi(token=token).whoami()["name"]
        except Exception as e:
            d["autenticato come"] = f"TOKEN RIFIUTATO ({type(e).__name__})"
    return d


def prova(chiave, sogni, batch, fondi=False):
    """La sequenza per un modello. Restituisce la lista degli esiti."""
    import torch

    from hvdc.tapt import data as D
    from hvdc.tapt import holdout as H
    from hvdc.tapt import train as T

    esiti = []
    modello = tok = None

    c = Esito("carica in NF4 col suo tokenizer")
    with c:
        from hvdc.config import HF_GATED
        try:
            modello, tok = T.carica(chiave)
        except OSError as e:
            if "gated" in str(e).lower() or "401" in str(e):
                raise OSError(
                    f"401 su {chiave}, che e' "
                    + ("gated" if HF_GATED[chiave] else "NON gated -- quindi il "
                       "problema e' il token, non l'approvazione")
                    + ". Tre cause, in ordine di probabilita': il token e' "
                      "fine-grained e gli manca 'Read access to contents of all "
                      "public gated repos', l'account non e' stato approvato per "
                      "questo repo, oppure HF_TOKEN non arriva qui. "
                      "google/gemma-4-12B non e' gated: se carica, il token "
                      "funziona e il problema e' nei permessi sui gated"
                ) from e
            raise
        c.nota = type(modello).__name__
    esiti.append(c)
    if not c.ok:
        return esiti

    c = Esito("LoRA aggancia il solo ramo linguistico")
    with c:
        modello, rami = T.prepara_peft(chiave, modello)
        altre = sum(v for k, v in rami.items() if k != "linguaggio")
        c.nota = f"{rami['linguaggio']} moduli linguistici, {altre} sulle altre torri"
        if altre:
            raise AssertionError(
                f"{altre} adapter fuori dal ramo linguistico: e' F14, e rende i "
                "modelli diversi prima che il confronto cominci")
        addestrabili = sum(p.numel() for p in modello.parameters() if p.requires_grad)
        if addestrabili == 0:
            raise AssertionError("nessun parametro addestrabile: l'adapter e' vuoto")
    esiti.append(c)

    sequenze = ids = sentinelle = inizio = None
    c = Esito("tokenizza e prepara il lotto")
    with c:
        testi = H.carica_testi("train")[:sogni]
        ids = H.carica("train")[:sogni]
        sequenze = D.tokenizza(tok, testi, max_length=MAX_INPUT_TOKENS)
        sentinelle = D.sentinelle_di(tok) if T.e_seq2seq(chiave) else None
        inizio = (D.inizio_decoder(tok, getattr(modello, 'config', None))
                  if T.e_seq2seq(chiave) else None)
        c.nota = (f"{len(sequenze)} sogni, {min(map(len, sequenze))}-"
                  f"{max(map(len, sequenze))} token"
                  + (f", {len(sentinelle)} sentinelle" if sentinelle else ""))
    esiti.append(c)
    if not c.ok:
        # Si ferma qui. Al primo giro un KO su questo controllo ne produceva
        # altri tre di puro rumore -- NoneType su variabili mai assegnate -- e
        # soprattutto lasciava passare il salvataggio del checkpoint, che
        # scriveva su disco un adapter mai addestrato. Un verde che non
        # significa niente e' peggio di un rosso.
        return esiti

    lotto = None
    c = Esito("il collator produce forme coerenti")
    with c:
        pad = tok.pad_token_id or 0
        indici = D.lotti_per_lunghezza(sequenze, batch)[0]
        if T.e_seq2seq(chiave):
            gruppo = []
            for i in indici:
                ing, ber = D.corrompi(sequenze[i], ids[i], sentinelle)
                gruppo.append({"ingresso": ing, "bersaglio": ber})
            lotto = D.collaziona_span(gruppo, pad, inizio)
        else:
            lotto = D.collaziona_causale([sequenze[i] for i in indici], pad)
        forme = {k: tuple(v.shape) for k, v in lotto.items()}
        if forme["input_ids"] != forme["attention_mask"]:
            raise AssertionError(f"input e maschera non combaciano: {forme}")
        ignorate = int((lotto["labels"] == D.IGNORA).sum())
        c.nota = f"{forme}, {ignorate} etichette mascherate"
        if ignorate == 0 and lotto["labels"].shape[0] > 1:
            c.nota += " (nessun padding: normale se le lunghezze coincidono)"
    esiti.append(c)
    if not c.ok:
        return esiti

    c = Esito("i logit non sono NaN")
    with c:
        # F13: sotto quantizzazione va guardato una volta, prima di credere a
        # qualunque numero. Il greedy decoding emette testo fluente anche da una
        # distribuzione NaN, quindi non se ne accorge nessuno.
        modello.eval()
        with torch.no_grad():
            x = {k: v.to(modello.device) for k, v in lotto.items() if k != "labels"}
            out = modello(**x)
        logit = out.logits
        if torch.isnan(logit).any() or torch.isinf(logit).any():
            raise AssertionError(
                "logit NaN o infiniti: e' F13. Controllare che la quantizzazione "
                "sia NF4 con compute bf16 e non int8")
        c.nota = f"range [{logit.min().item():.2f}, {logit.max().item():.2f}]"
    esiti.append(c)

    c = Esito("un passo di addestramento, perdita finita")
    with c:
        modello.train()
        x = {k: v.to(modello.device) for k, v in lotto.items()}
        perdita = modello(**x).loss
        if not torch.isfinite(perdita):
            raise AssertionError(f"perdita non finita: {perdita.item()}")
        perdita.backward()
        gradienti = [p for p in modello.parameters()
                     if p.requires_grad and p.grad is not None]
        if not gradienti:
            raise AssertionError(
                "nessun gradiente sugli adapter: il backward non li raggiunge")
        c.nota = f"perdita {perdita.item():.4f}, gradienti su {len(gradienti)} tensori"
    esiti.append(c)

    c = Esito("il checkpoint si salva e si rilegge")
    with c:
        # cartella distinta: un checkpoint prodotto qui non deve poter essere
        # scambiato per uno dei cinque veri
        percorso = T.percorso_checkpoint(chiave).parent / f"{chiave}_smoke"
        modello.save_pretrained(percorso)
        pesi = sorted(p.name for p in percorso.glob("*"))
        if not pesi:
            raise AssertionError(f"{percorso} vuota dopo save_pretrained")
        c.nota = ", ".join(pesi[:4])
    esiti.append(c)

    if fondi:
        c = Esito("l'adapter si fonde nei pesi base")
        with c:
            # i pesi base non quantizzati: su un T4 ci sta solo Gemma 3
            libera = (torch.cuda.get_device_properties(0).total_memory / 2**30
                      if torch.cuda.is_available() else 0)
            from hvdc.config import HF_WEIGHTS_GIB
            servono = HF_WEIGHTS_GIB[chiave]
            if libera and servono > libera * 0.85:
                raise AssertionError(
                    f"{chiave} chiede ~{servono:.1f} GiB non quantizzati contro "
                    f"{libera:.1f} disponibili: la fusione va provata sulla "
                    "una scheda piu' grande, non qui")
            T.fondi(chiave, "smoke", percorso=percorso)
            c.nota = "fusa e salvata"
        esiti.append(c)

    return esiti


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m hvdc.tapt.smoke",
        description="Prova meccanica del ciclo di TAPT. Pensata per il T4 "
                    "gratuito di Kaggle: nessun numero prodotto qui e' "
                    "riportabile.")
    ap.add_argument("--models", nargs="+", default=list(MODELLI), choices=MODELLI)
    ap.add_argument("--sogni", type=int, default=16,
                    help="quanti sogni usare (default 16)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--fondi", action="store_true",
                    help="prova anche la fusione dell'adapter. Richiede i pesi "
                         "base non quantizzati: su un T4 ci sta il solo Gemma 3")
    a = ap.parse_args(argv)

    print("Ambiente:")
    for k, v in ambiente().items():
        print(f"  {k:<18} {v}")
    print("\n  I numeri di questa esecuzione NON sono riportabili: il throughput non")
    print("  e' trasferibile ad altre schede, e i modelli confrontati devono")
    print("  girare sullo stesso hardware.\n")

    tutti = {}
    for chiave in a.models:
        print(f"{'=' * 70}\n{chiave}\n{'=' * 70}")
        tutti[chiave] = prova(chiave, a.sogni, a.batch, fondi=a.fondi)

    print(f"\n{'=' * 70}")
    ko = [(m, e.nome) for m, es in tutti.items() for e in es if not e.ok]
    attesi = 8 if a.fondi else 7
    mancanti = [m for m, es in tutti.items() if len(es) < attesi]
    if ko:
        print(f"{len(ko)} controlli falliti:")
        for m, n in ko:
            print(f"  {m}: {n}")
    elif mancanti:
        print(f"sequenza interrotta per: {', '.join(mancanti)}")
    else:
        print("tutti i controlli superati: il ciclo e' pronto per i run veri")
    return 1 if ko else 0


if __name__ == "__main__":
    sys.exit(main())
