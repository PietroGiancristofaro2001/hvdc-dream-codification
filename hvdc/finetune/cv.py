"""Cross-validation a 5 fold su train + dev (decisa il 2026-10-28, Sessione 14).

Una prova di robustezza, non il risultato principale: il distacco fra T5Gemma 2
e Gemma 3 sul dev e' di circa 3,5 punti con l'intervallo che tocca lo zero, e la
regola fissata in anticipo dice che un distacco stretto chiede la
cross-validation. Domanda: il distacco regge su altre divisioni dei dati?

Cosa e' fissato, e perche':

- **solo train + dev.** Il test resta chiuso fino alla Sessione 18;
- **fold stratificati dentro ogni collection**, con lo stesso algoritmo dello
  split (`hvdc.data.split.stratifica`), cosi' nessun fold perde una serie;
- **configurazioni congelate**: learning rate, rank ed epoche sono quelli scelti
  sul dev dalla griglia della Sessione 13, senza ricerca dentro i fold. E' una
  cross-validation non annidata: il dev che ha scelto gli iperparametri ora sta
  dentro i fold, e i numeri assoluti ne escono un po' ottimisti -- allo stesso
  modo per tutti i modelli, quindi si usa per confrontare, non per citare;
- **epoche fisse, valutata solo l'ultima**: scegliere l'epoca sul fold tenuto
  fuori userebbe gli stessi sogni per scegliere e per misurare;
- **un seme per fold**, lo stesso per tutti i modelli: i cinque risultati
  comprendono la variabilita' dei dati e quella dell'addestramento insieme, e il
  confronto resta appaiato fold per fold;
- **i tre modelli**, sulla condizione col TAPT.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from hvdc.config import SEED
from hvdc.finetune import train as T
from hvdc.paths import CHECKPOINTS, GOLD_CSV, RESULTS

N_FOLD = 5
#: lontani dagli altri semi e fra loro, per la stessa ragione di `SEMI_EXTRA`
SEMI_CV = (5000, 6000, 7000, 8000, 9000)
CV = RESULTS / "finetune" / "cv"


def assegna():
    """{dream_id: fold} per i sogni di train e dev. Deterministico."""
    from hvdc.data.split import load_split, matrice_presenza, stratifica

    gold = pd.read_csv(GOLD_CSV)
    ids = set(load_split("train")) | set(load_split("dev"))
    df = gold[gold.dream_id.isin(ids)].reset_index(drop=True)
    quote = {k: 1 / N_FOLD for k in range(N_FOLD)}
    fold = {}
    for coll, gruppo in df.groupby("collection_name", sort=True):
        rng = np.random.default_rng(
            int(hashlib.sha256(f"{SEED}|cv|{coll}".encode()).hexdigest()[:8], 16))
        for d, f in zip(gruppo.dream_id, stratifica(matrice_presenza(gruppo), quote, rng)):
            fold[d] = int(f)
    return fold


def dati(k):
    """(train, valutazione) del fold k: valuta sul fold k, addestra sugli altri."""
    gold = pd.read_csv(GOLD_CSV)
    fold = assegna()
    sub = gold[gold.dream_id.isin(fold)].copy()
    sub["fold"] = sub.dream_id.map(fold)
    return (sub[sub.fold != k].drop(columns="fold").reset_index(drop=True),
            sub[sub.fold == k].drop(columns="fold").reset_index(drop=True))


def configurazione(chiave):
    """lr, r ed epoca scelti dalla griglia col TAPT: congelati."""
    m = json.loads((RESULTS / "finetune" / "dev_metrics.json").read_text(encoding="utf-8"))
    m = m.get(f"{chiave}_tapt")
    if not m or "vincolo" not in m:
        raise SystemExit(f"{chiave}: griglia col TAPT non chiusa, niente da congelare")
    return m["lr"], m["r"], m["epoca"]


def percorso_storia(chiave, k):
    return CV / f"storia_{chiave}_fold{k}.json"


def percorso_predizioni(chiave, k):
    return CV / f"predizioni_{chiave}_fold{k}.json"


def esegui(chiave, k):
    from hvdc.tapt.perplexity import salva

    lr, r, epoche = configurazione(chiave)
    radice = CHECKPOINTS / f"{chiave}_v1" / "cv" / f"fold{k}"
    esito = T.addestra(chiave, da_tapt=True, lr=lr, r=r, epoche=epoche,
                       radice=radice, riprendi=True, estendi=False,
                       seme=SEMI_CV[k], dati=dati(k), valuta_da=epoche)
    salva(percorso_storia(chiave, k), esito["storia"])
    pred = radice / f"epoca{epoche}" / "predizioni_dev.json"
    percorso_predizioni(chiave, k).write_bytes(pred.read_bytes())
    ultima = esito["storia"][-1]
    print(f"\n{chiave} fold {k}: lr {lr:g} r {r}, {epoche} epoche, seme {SEMI_CV[k]}, "
          f"Macro F1 sul fold {ultima['macro_f1_dev']:.4f}")
    return esito
