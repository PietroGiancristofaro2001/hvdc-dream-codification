"""Quanto il teacher merita fiducia, categoria per categoria (Sessione 15).

    python run.py selftrain pesi

Il peso di una categoria nella loss del silver e' il **limite inferiore
dell'intervallo bootstrap al 95 % della F1 del teacher su quella categoria**,
sul dev. La F1 conta i due errori che una pseudo-label insegna -- un codice
sbagliato e uno mancato, che insegna un'assenza -- e il limite inferiore fa
pagare la stima fatta su pochi casi: una categoria con 14 codici nel dev scende
verso zero da sola, senza una soglia da scegliere. Il disegno e' in
docs/knowledge_base.md, Task 4.

Il teacher e' la v1 seme 42 col TAPT; le sue predizioni sul dev sono quelle
salvate dal run, all'epoca scelta. Tutto il dev, 276 sogni: qui non c'e' un
confronto con la baseline, quindi il sogno few-shot non va tolto.
"""

import json
import random

from hvdc.config import CATEGORIES
from hvdc.paths import RESULTS

RISULTATI = RESULTS / "selftrain"
N_BOOT = 1000
MODELLI = ("gemma3", "t5gemma2", "gemma4")


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def f1_bootstrap(conteggi, n=N_BOOT, seed=0):
    """F1 di ogni categoria, e il suo intervallo al 95 % ricampionando i sogni.

    `conteggi` e' una lista di `dream_counts`: per sogno, {cat: (tp, fp, fn)}.
    """
    rng = random.Random(seed)

    def f1_per_cat(campione):
        somme = {c: [0, 0, 0] for c in CATEGORIES}
        for d in campione:
            for c, v in d["cats"].items():
                for k in range(3):
                    somme[c][k] += v[k]
        return {c: (_f1(*s) if any(s) else None) for c, s in somme.items()}

    punto = f1_per_cat(conteggi)
    repliche = {c: [] for c in CATEGORIES}
    for _ in range(n):
        r = f1_per_cat([conteggi[rng.randrange(len(conteggi))] for _ in conteggi])
        for c, v in r.items():
            if v is not None:
                repliche[c].append(v)
    out = {}
    for c in CATEGORIES:
        x = sorted(repliche[c])
        if punto[c] is None or not x:
            continue
        out[c] = {"f1": punto[c], "basso": x[int(0.025 * len(x))],
                  "alto": x[min(int(0.975 * len(x)), len(x) - 1)]}
    return out


def file_pesi(chiave, da_tapt=True):
    return RISULTATI / f"pesi_{chiave}{'' if da_tapt else '_base'}.json"


def calcola(chiave, da_tapt=True):
    from hvdc.finetune.report import conteggi_finetune, gold_dev

    c = list(conteggi_finetune(f"{chiave}_{'tapt' if da_tapt else 'base'}", gold_dev()).values())
    stime = f1_bootstrap(c)
    return {cat: {**s, "peso": max(0.0, s["basso"])} for cat, s in stime.items()}


def main(modelli=MODELLI, condizioni=(True, False)):
    RISULTATI.mkdir(parents=True, exist_ok=True)
    # anche i teacher senza TAPT, per la v2 senza TAPT: stessa regola, altro teacher
    from hvdc.finetune.report import PREDIZIONI
    from hvdc.salvataggi import scrivi_json

    for k in modelli:
        for da_tapt in condizioni:
            nome = f"{k}_{'tapt' if da_tapt else 'base'}"
            if not (PREDIZIONI / f"{nome}.json").exists():
                # un teacher riaperto dalla regola della divergenza: le sue predizioni
                # arrivano da `hvdc.finetune.raccogli` dopo la scelta nuova
                print(f"{nome}: nessuna predizione del teacher sul dev, pesi non ricalcolati")
                continue
            pesi = calcola(k, da_tapt)
            scrivi_json(file_pesi(k, da_tapt), pesi, indent=2)
            print(f"{k}{'' if da_tapt else ' senza TAPT'}: "
                  + ", ".join(f"{c} {v['peso']:.2f}" for c, v in pesi.items()))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=MODELLI, help="un modello solo (di default tutti)")
    ap.add_argument("--senza-tapt", action="store_true", help="solo i teacher senza TAPT")
    a = ap.parse_args()
    main((a.model,) if a.model else MODELLI, (False,) if a.senza_tapt else (True, False))
