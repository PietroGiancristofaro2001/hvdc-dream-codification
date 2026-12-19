"""I 5.000 sogni del silver da pseudo-etichettare (Sessione 15).

    python run.py selftrain campione

**Un tetto per sognatore.** Il silver pulito non contiene testo normativo
([F11]) ed e' fatto di serie di singole persone: estratto a caso, Barb Sanders
da sola ne sarebbe quasi un quarto, e la v2 imparerebbe il suo modo di
raccontare invece della codifica. Le serie di una stessa persona contano una
volta sola; il tetto e' il piu' grande che tiene il totale a `N_CAMPIONE`, cosi'
i sognatori piccoli entrano interi e i grandi si fermano tutti allo stesso
punto.

**Sparso sulla lunghezza.** Dentro ogni sognatore i sogni si ordinano per
lunghezza e se ne prende uno ogni tanti, da un punto di partenza casuale: un
campione sistematico, che copre corti e lunghi nella proporzione in cui ci sono
senza bisogno di scegliere delle fasce.

Il risultato e' deterministico dato il seme, e porta l'impronta del silver da
cui e' tratto: se `silver_clean.csv` cambiasse, il campione non varrebbe piu'.

**L'estensione a 10.000** (decisa il 2026-11-04, `python run.py selftrain
estensione`): il pilota e' migliorato sul dev, e la regola fissata prima diceva di
allargare. I 10.000 contengono i 5.000 del pilota, piu' 5.000 nuovi con il tetto
ricalcolato sul totale: la curva fra le due misure cambia solo la quantita' di
silver, e le pseudo-label gia' fatte non si rifanno. Il tetto, 525, tiene ogni
sognatore intorno al 5 % del totale; tutto il silver, senza tetto, darebbe a Barb
Sanders il 23 %.
"""

import hashlib
import json
import re

import numpy as np
import pandas as pd

from hvdc.config import SEED
from hvdc.paths import DATA_PROCESSED, SILVER_CLEAN_CSV

N_CAMPIONE = 5000
#: i primi del campione, gia' in ordine casuale: la misura dei tempi
N_VELOCITA = 100
CAMPIONE = DATA_PROCESSED / "silver_pilota.json"
N_ESTESO = 10000
#: solo i sogni che i 10.000 aggiungono al pilota
ESTENSIONE = DATA_PROCESSED / "silver_estensione.json"

#: le serie di una stessa persona, riconosciute dal nome della collezione.
#: Scritte una per una invece che con una regola generale: "Miami Home-Lab:
#: Lab" e "Miami Home-Lab: Home" o le due "Peruvian" sono gruppi di persone,
#: e una regola sul prefisso li fonderebbe come se fossero una.
_STESSA_PERSONA = [
    (re.compile(r"^Barb Sanders( #\d+)?$"), "Barb Sanders"),
    (re.compile(r"^Madeline \d+:"), "Madeline"),
    (re.compile(r"^Phil \d+:"), "Phil"),
    (re.compile(r"^Bea \d+:"), "Bea"),
]


def persona(collezione):
    for schema, nome in _STESSA_PERSONA:
        if schema.search(collezione):
            return nome
    return collezione


def quote(dimensioni, totale):
    """Quanti sogni per sognatore: il tetto piu' grande che non supera `totale`,
    poi il resto distribuito, uno a testa, ai sognatori che il tetto ha fermato.

    `dimensioni` e' {sognatore: sogni disponibili}. Restituisce {sognatore: quota}.
    """
    if sum(dimensioni.values()) <= totale:
        return dict(dimensioni)
    tetto = 0
    while sum(min(n, tetto + 1) for n in dimensioni.values()) <= totale:
        tetto += 1
    quota = {k: min(n, tetto) for k, n in dimensioni.items()}
    resto = totale - sum(quota.values())
    # in ordine di grandezza, poi di nome: deterministico
    for k in sorted((k for k, n in dimensioni.items() if n > tetto),
                    key=lambda k: (-dimensioni[k], k))[:resto]:
        quota[k] += 1
    return quota


def sistematico(righe, n, rng):
    """`n` righe sparse sulla lunghezza: ordinate per parole, una ogni len/n."""
    if n >= len(righe):
        return list(righe.dream_id)
    ordinate = righe.sort_values(["word_count", "dream_id"]).dream_id.tolist()
    passo = len(ordinate) / n
    inizio = rng.random() * passo
    return [ordinate[int(inizio + i * passo)] for i in range(n)]


def estrai(silver, totale=N_CAMPIONE, seed=SEED):
    rng = np.random.default_rng(seed)
    silver = silver.assign(persona=silver.collection_name.map(persona))
    gruppi = dict(tuple(silver.groupby("persona", sort=True)))
    quota = quote({k: len(v) for k, v in gruppi.items()}, totale)
    scelti = []
    for k in sorted(gruppi):
        scelti += sistematico(gruppi[k], quota[k], rng)
    # l'ordine finale casuale: i primi N_VELOCITA sono un sotto-campione onesto
    scelti = [scelti[i] for i in rng.permutation(len(scelti))]
    return scelti, quota


def estendi(silver, gia, totale=N_ESTESO, seed=SEED):
    """I sogni da aggiungere a `gia` perche' il campione arrivi a `totale` con il tetto
    ricalcolato: per ogni sognatore la quota nuova meno quelli gia' presi, sparsi sulla
    lunghezza fra i sogni rimasti. Restituisce (nuovi, quota del totale)."""
    rng = np.random.default_rng([seed, totale])
    silver = silver.assign(persona=silver.collection_name.map(persona))
    gruppi = dict(tuple(silver.groupby("persona", sort=True)))
    quota = quote({k: len(v) for k, v in gruppi.items()}, totale)
    gia = set(gia)
    nuovi = []
    for k in sorted(gruppi):
        presi = gruppi[k].dream_id.isin(gia)
        mancano = quota[k] - int(presi.sum())
        if mancano < 0:
            raise ValueError(f"{k}: {int(presi.sum())} sogni gia' presi, quota {quota[k]}")
        nuovi += sistematico(gruppi[k][~presi], mancano, rng)
    nuovi = [nuovi[i] for i in rng.permutation(len(nuovi))]
    return nuovi, quota


def impronta(silver):
    """Sul contenuto, id e testo, non sui byte del file: fine riga o ordine
    delle colonne non devono invalidare il campione, un sogno cambiato si'."""
    coppie = sorted(zip(silver.dream_id.astype(str), silver.text.astype(str)))
    return hashlib.sha256(json.dumps(coppie, ensure_ascii=False).encode()).hexdigest()


def main():
    silver = pd.read_csv(SILVER_CLEAN_CSV)
    impronta_silver = impronta(silver)
    scelti, quota = estrai(silver)
    tetto = max(quota.values())
    CAMPIONE.write_text(json.dumps({
        "seed": SEED, "n": len(scelti), "tetto_per_persona": tetto,
        "silver_sha256": impronta_silver, "quote": dict(sorted(quota.items(), key=lambda x: -x[1])),
        "dream_id": scelti,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(scelti)} sogni da {len(quota)} sognatori, tetto {tetto}: {CAMPIONE}")


def _impronta_ids(ids):
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def main_estensione():
    silver = pd.read_csv(SILVER_CLEAN_CSV)
    pilota = carica()
    nuovi, quota = estendi(silver, pilota)
    ESTENSIONE.write_text(json.dumps({
        "seed": SEED, "totale": N_ESTESO, "n": len(nuovi), "tetto_per_persona": max(quota.values()),
        "silver_sha256": impronta(silver), "pilota_sha256": _impronta_ids(pilota),
        "quote": dict(sorted(quota.items(), key=lambda x: -x[1])), "dream_id": nuovi,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(nuovi)} sogni in piu' del pilota, {len(pilota) + len(nuovi)} in tutto, "
          f"tetto {max(quota.values())}: {ESTENSIONE}")


def carica(velocita=False):
    """Gli id del campione, controllando che il silver sia quello da cui e' tratto."""
    d = json.loads(CAMPIONE.read_text(encoding="utf-8"))
    if impronta(pd.read_csv(SILVER_CLEAN_CSV)) != d["silver_sha256"]:
        raise RuntimeError("silver_clean.csv e' cambiato dopo l'estrazione del campione")
    return d["dream_id"][:N_VELOCITA] if velocita else d["dream_id"]


def carica_estensione():
    """Gli id che l'estensione aggiunge, controllando silver e pilota da cui e' tratta."""
    d = json.loads(ESTENSIONE.read_text(encoding="utf-8"))
    if _impronta_ids(carica()) != d["pilota_sha256"]:
        raise RuntimeError("il pilota e' cambiato dopo l'estrazione dell'estensione")
    if impronta(pd.read_csv(SILVER_CLEAN_CSV)) != d["silver_sha256"]:
        raise RuntimeError("silver_clean.csv e' cambiato dopo l'estrazione dell'estensione")
    return d["dream_id"]


if __name__ == "__main__":
    main()
