"""La valutazione intrinseca sul silver (Sessione 19, Task 4b).

    python -m hvdc.final.silver genera --sistema gemma3_v1_tapt --fetta 0/4   # GPU, cluster
    python -m hvdc.final.silver report                                         # CPU

I sei sistemi finali (v1 col TAPT e v2, tre modelli), seme 42, codificano tutto
`silver_clean.csv` in modo libero: la stessa generazione del test. Ogni sogno con lo schema
a 13 categorie, come le pseudo-label: il silver non ha uno scope di annotazione. Il gold non
c'e', quindi si misura cio' che non lo chiede: la conformita' dei codici alla grammatica,
l'HCS e i sogni senza violazioni, contro le stesse misure sul test.

**Si genera tutto, i sottoinsiemi si leggono dopo.** Il silver non e' ugualmente nuovo per
tutti: le v2 si sono addestrate sulle pseudo-label di parte del campione di 10.000 sogni, e
i modelli col TAPT ne hanno letto il testo, tranne l'hold-out del TAPT. Il report da' tre
righe per sistema: tutto il silver; fuori dal campione di 10.000, lo stesso insieme per i
sei; e l'hold-out del TAPT fuori dal campione, i soli sogni mai letti in nessuna forma.

Un sogno per riga, a blocchi: un job interrotto riparte da dove era. Le fette dividono il
silver in i, i+k, ...: ognuna e' un job sotto le 24 ore.
"""

import argparse
import json
import time
from collections import defaultdict

from hvdc.config import SEED
from hvdc.final import sistemi as S
from hvdc.paths import REPORTS, SILVER_CLEAN_CSV
from hvdc.salvataggi import leggi_jsonl, scrivi_json, scrivi_testo

CARTELLA = S.FINALE / "silver"
#: i sistemi della valutazione finale sul test
SISTEMI = tuple(S.nome(m, v) for m in S.MODELLI for v in ("v1_tapt", "v2"))
BLOCCO = 64
#: una collezione entra nella tabella per collezione con almeno tanti sogni
MIN_COLLEZIONE = 50
REPORT = REPORTS / "silver_intrinseca.md"
RIASSUNTO = CARTELLA / "riassunto.json"


def file_fetta(sistema, i, seme=SEED):
    return CARTELLA / f"{sistema}_s{seme}_fetta{i}.jsonl"


def silver():
    """Il silver pulito, nell'ordine del file; sempre a 13 categorie."""
    import pandas as pd

    df = pd.read_csv(SILVER_CLEAN_CSV, usecols=["dream_id", "collection_name", "text"])
    return [{**r, "is_9_category_only": False} for r in df.to_dict("records")]


# --- la generazione, sul cluster ------------------------------------------------

def genera_fetta(sistema, i, k, seme=SEED):
    import torch
    from peft import PeftModel

    from hvdc.final.genera import checkpoint
    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera

    righe = silver()[i::k]
    file = file_fetta(sistema, i, seme)
    gia = set(predizioni(sistema, seme))   # di ogni fetta: una prova breve non si rifa'
    da_fare = [r for r in righe if r["dream_id"] not in gia]
    print(f"{sistema} seme {seme} fetta {i}/{k}: {len(gia)} gia' fatti, {len(da_fare)} da fare")
    if not da_fare:
        return
    cartella, da_tapt = checkpoint(sistema, seme)
    base, tok = T.carica(S.scomponi(sistema)[0], da_tapt=da_tapt)
    modello = PeftModel.from_pretrained(base, cartella)
    modello.eval()
    print(f"checkpoint {cartella} ({T.scheda()})")
    file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with file.open("a", encoding="utf-8") as fh:
        for b in range(0, len(da_fare), BLOCCO):
            esiti = genera(modello, tok, da_fare[b:b + BLOCCO], device="cuda")
            for d, codici, _, grezzo in esiti:
                fh.write(json.dumps({"dream_id": d, "codici": codici, "grezzo": grezzo},
                                    ensure_ascii=False) + "\n")
            fh.flush()
            torch.cuda.empty_cache()
            fatti = b + len(esiti)
            print(f"  {fatti}/{len(da_fare)}: {(time.time() - t0) / fatti:.2f} s/sogno")


# --- le misure, su CPU ----------------------------------------------------------

def misure(predizioni):
    """Conformita', HCS e sogni puliti di un insieme di predizioni {dream_id: riga}."""
    from hvdc.eval.codes import parse
    from hvdc.eval.metrics import consistency
    from hvdc.finetune.generate import _pulisci_uscita

    n = len(predizioni)
    if not n:
        return None
    validi = totali = hv = ht = puliti = non_parsati = 0
    for r in predizioni.values():
        codici = r["codici"] or {}
        if _pulisci_uscita(r["grezzo"]) is None:
            non_parsati += 1
        for cat, v in codici.items():
            for x in v or []:
                totali += 1
                validi += parse(cat, x).valid
        a, b = consistency({c: v or [] for c, v in codici.items()})
        hv, ht, puliti = hv + a, ht + b, puliti + (a == b)
    return {"sogni": n, "non_parsati": non_parsati / n,
            "codici_per_sogno": totali / n,
            "codici_conformi": validi / totali if totali else None,
            "hcs": hv / ht if ht else None, "sogni_senza_violazioni": puliti / n}


def predizioni(sistema, seme=SEED):
    """Tutte le fette del sistema, {dream_id: riga}."""
    out = {}
    for f in sorted(CARTELLA.glob(f"{sistema}_s{seme}_fetta*.jsonl")):
        for r in leggi_jsonl(f):
            out.setdefault(r["dream_id"], r)
    return out


def sottoinsiemi():
    """{nome: insieme di dream_id}: tutto, fuori dal campione, l'hold-out fuori dal campione."""
    from hvdc.selftrain import campione as C
    from hvdc.tapt import holdout as H

    tutti = {r["dream_id"] for r in silver()}
    campione = set(C.carica()) | set(C.carica_estensione())
    fuori = tutti - campione
    return {"tutto il silver": tutti, "fuori dal campione": fuori,
            "hold-out TAPT, fuori dal campione": fuori & set(H.carica("holdout"))}


def riassumi(sistemi=SISTEMI):
    collezione = {r["dream_id"]: r["collection_name"] for r in silver()}
    insiemi = sottoinsiemi()
    out = {"silver": len(collezione), "insiemi": {k: len(v) for k, v in insiemi.items()},
           "sistemi": {}}
    for sistema in sistemi:
        p = predizioni(sistema)
        if not p:
            continue
        per_coll = defaultdict(dict)
        for d, r in p.items():
            if d in insiemi["fuori dal campione"]:
                per_coll[collezione[d]][d] = r
        out["sistemi"][sistema] = {
            "generati": len(p),
            "insiemi": {k: misure({d: p[d] for d in v if d in p}) for k, v in insiemi.items()},
            "collezioni": {c: misure(v) for c, v in sorted(per_coll.items())
                           if len(v) >= MIN_COLLEZIONE}}
    return out


def _f(x, cifre=3):
    return "—" if x is None else f"{x:.{cifre}f}"


def test_seme42(sistema):
    """Le stesse misure sulle predizioni del test gia' generate (seme 42), lette e basta:
    nessuna valutazione rifatta, nessuna scelta che ne dipenda."""
    file = S.percorso("test", sistema, SEED)
    if not file.exists():
        return None
    righe = json.loads(file.read_text(encoding="utf-8"))
    return misure({r["dream_id"]: r for r in righe})


def scrivi_report(r):
    righe = ["# Valutazione intrinseca sul silver", "",
             "Generato da `python -m hvdc.final.silver report`. Sessione 19: i sistemi finali, "
             "seme 42, su `silver_clean.csv`, schema a 13 categorie, generazione libera. "
             "Nessun gold: conformita' alla grammatica e HCS (riferimenti a personaggi validi).",
             "", f"Silver: {r['silver']} sogni. Insiemi: " +
             "; ".join(f"{k} {n}" for k, n in r["insiemi"].items()) + ".", "",
             "**Fuori dal campione** e' lo stesso insieme per i sei sistemi: nessuno ha visto le "
             "pseudo-label di quei sogni. L'**hold-out del TAPT** fuori dal campione sono i soli "
             "sogni mai letti, nemmeno come testo. Il **test** e' il seme 42 sullo split di test, "
             "dalle predizioni gia' generate.", "",
             "| sistema | insieme | sogni | JSON non leggibile | codici per sogno | "
             "codici conformi | HCS | sogni senza violazioni |",
             "|---|---|---|---|---|---|---|---|"]
    for sistema, v in r["sistemi"].items():
        voci = list(v["insiemi"].items()) + [("test, seme 42", test_seme42(sistema))]
        for nome, m in voci:
            if m is None:
                continue
            righe.append(f"| {sistema} | {nome} | {m['sogni']} | {_f(m['non_parsati'])} | "
                         f"{_f(m['codici_per_sogno'], 1)} | {_f(m['codici_conformi'])} | "
                         f"{_f(m['hcs'])} | {_f(m['sogni_senza_violazioni'])} |")
        if v["generati"] < r["silver"]:
            righe.append(f"| {sistema} | *in corso: {v['generati']} su {r['silver']}* "
                         "| | | | | | |")
    righe += ["", f"## Per collezione, fuori dal campione", "",
              f"HCS / sogni senza violazioni, collezioni con almeno {MIN_COLLEZIONE} sogni.", ""]
    sistemi = list(r["sistemi"])
    collezioni = sorted({c for v in r["sistemi"].values() for c in v["collezioni"]})
    if collezioni:
        righe += ["| collezione | " + " | ".join(sistemi) + " |",
                  "|---|" + "---|" * len(sistemi)]
        for c in collezioni:
            celle = []
            for s in sistemi:
                m = r["sistemi"][s]["collezioni"].get(c)
                celle.append("—" if m is None else
                             f"{_f(m['hcs'])} / {_f(m['sogni_senza_violazioni'])} ({m['sogni']})")
            righe.append(f"| {c} | " + " | ".join(celle) + " |")
    scrivi_testo(REPORT, "\n".join(righe) + "\n")
    print(f"report in {REPORT}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cosa", required=True)
    g = sub.add_parser("genera", help="una fetta di un sistema, sulla GPU")
    g.add_argument("--sistema", required=True, choices=S.tutti())
    g.add_argument("--fetta", default="0/1", help="i/k: i sogni i, i+k, ...")
    sub.add_parser("report", help="le misure e il report, su CPU")
    a = ap.parse_args(argv)
    if a.cosa == "genera":
        i, k = (int(x) for x in a.fetta.split("/"))
        genera_fetta(a.sistema, i, k)
    else:
        r = riassumi()
        scrivi_json(RIASSUNTO, r, indent=2, ensure_ascii=False)
        scrivi_report(r)


if __name__ == "__main__":
    main()
