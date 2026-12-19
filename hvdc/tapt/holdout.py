"""L'hold-out del silver per la perplessita' (Sessione 12 della roadmap).

A che serve. Il TAPT deve far sentire il modello a casa fra i sogni di
DreamBank, e lo si verifica misurando la perplessita' -- quanto il modello si
stupisce leggendo -- prima e dopo. Misurarla sul testo su cui si e' addestrato
non direbbe nulla: scenderebbe comunque, perche' quei sogni li ha visti. Serve
un mucchio di sogni che il modello non tocca mai, ed e' questo.

Tre proprieta', e ognuna c'e' per un motivo.

**Stratificato per collection.** Ogni sognatore compare nell'hold-out nella
stessa proporzione in cui sta nel corpus. Un sorteggio libero potrebbe pescare
troppo da un sognatore e niente da un altro, e la perplessita' e' sensibile
allo stile: confronteremmo due distribuzioni diverse credendo di confrontare
due modelli.

**Bloccato con un checksum.** Se l'hold-out cambiasse fra la misura "prima" e
quella "dopo", il confronto non varrebbe piu' e nessun errore lo segnalerebbe.
E' la stessa ragione di `SPLITS_LOCK.json` alla Sessione 10.

**Sul silver pulito e su nient'altro.** `silver_clean.csv` e' gia' al netto dei
1.845 sogni gold: senza quella deduplicazione il modello sarebbe pre-addestrato
sul testo del proprio test set.

Nota: i sogni tenuti da parte qui restano utilizzabili alla Sessione 15 per la
pseudo-etichettatura. Sono esclusi dal pre-training, non messi al bando.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from hvdc.config import SEED
from hvdc.paths import (
    SILVER_CLEAN_CSV, TAPT, TAPT_HOLDOUT, TAPT_LOCK, TAPT_TRAIN,
)

#: quota di silver tenuta fuori dall'addestramento.
#:
#: Il 5%, cioe' circa 880 sogni. La perplessita' si media su token, non su
#: sogni, quindi gia' a questa dimensione la stima e' stretta; il 10% toglierebbe
#: materiale al pre-training senza guadagnare precisione.
QUOTA_HOLDOUT = 0.05


def _seme(collection):
    """Un seme per collection, derivato con SHA-256.

    Non con `hash()`, che Python randomizza a ogni processo: lo split della
    Sessione 10 sarebbe stato irriproducibile, che e' il difetto che rende
    inutile qualunque lock.
    """
    return int(hashlib.sha256(f"{SEED}|tapt|{collection}".encode()).hexdigest()[:8], 16)


def dividi(df, quota=QUOTA_HOLDOUT):
    """Assegna ogni sogno a 'train' o 'holdout', stratificando per collection."""
    assegnazione = pd.Series("train", index=df.index, dtype=object)
    for coll, gruppo in df.groupby("collection_name"):
        rng = np.random.default_rng(_seme(coll))
        n = int(round(len(gruppo) * quota))
        # almeno uno per collection, purche' ne resti almeno uno per addestrare:
        # una collection assente dall'hold-out non e' rappresentata nella misura
        n = min(max(n, 1), len(gruppo) - 1) if len(gruppo) > 1 else 0
        if n:
            scelti = rng.choice(gruppo.index.to_numpy(), size=n, replace=False)
            assegnazione.loc[scelti] = "holdout"
    return assegnazione


#: a capo di Windows su ogni sistema, come gli split (`hvdc.data.split.A_CAPO`):
#: il lock registra i byte nati su Windows.
A_CAPO = "\r\n"


def _sha(percorso):
    return hashlib.sha256(percorso.read_bytes()).hexdigest()


def scrivi(df, assegnazione):
    TAPT.mkdir(parents=True, exist_ok=True)
    for nome, percorso in (("train", TAPT_TRAIN), ("holdout", TAPT_HOLDOUT)):
        ids = sorted(df.loc[assegnazione == nome, "dream_id"].tolist())
        percorso.write_text(json.dumps(ids, indent=1), encoding="utf-8", newline=A_CAPO)
    TAPT_LOCK.write_text(json.dumps({
        "seed": SEED,
        "quota_holdout": QUOTA_HOLDOUT,
        "n": {"train": int((assegnazione == "train").sum()),
              "holdout": int((assegnazione == "holdout").sum())},
        "sha256": {"train": _sha(TAPT_TRAIN), "holdout": _sha(TAPT_HOLDOUT)},
    }, indent=2), encoding="utf-8", newline=A_CAPO)


def verifica_lock():
    """I file su disco sono quelli registrati al momento del blocco?

    Un hold-out rigenerato con un'altra quota non da' errore da nessuna parte:
    rende solo incomparabili le perplessita' misurate prima, in silenzio.
    """
    if not TAPT_LOCK.exists():
        raise FileNotFoundError(
            f"{TAPT_LOCK} assente: eseguire `python run.py tapt holdout`")
    lock = json.loads(TAPT_LOCK.read_text(encoding="utf-8"))
    difformi = sorted(n for n, atteso in lock["sha256"].items()
                      if _sha(TAPT_TRAIN if n == "train" else TAPT_HOLDOUT) != atteso)
    if difformi:
        raise RuntimeError(
            f"l'hold-out del TAPT e' cambiato dopo il blocco: {difformi}. "
            "Le perplessita' misurate prima non sono piu' confrontabili.")
    return lock


def carica(nome):
    """I dream_id di 'train' o 'holdout', verificando prima il lock."""
    if nome not in ("train", "holdout"):
        raise ValueError(f"parte sconosciuta: {nome!r}")
    verifica_lock()
    percorso = TAPT_TRAIN if nome == "train" else TAPT_HOLDOUT
    return json.loads(percorso.read_text(encoding="utf-8"))


def carica_testi(nome):
    """I testi corrispondenti, nell'ordine dei dream_id."""
    ids = carica(nome)
    df = pd.read_csv(SILVER_CLEAN_CSV).set_index("dream_id")
    return df.loc[ids, "text"].tolist()


def main():
    df = pd.read_csv(SILVER_CLEAN_CSV)
    assegnazione = dividi(df)
    scrivi(df, assegnazione)
    lock = verifica_lock()
    n_coll = df.loc[assegnazione == "holdout", "collection_name"].nunique()
    print(f"silver: {len(df)} sogni")
    print(f"  train   {lock['n']['train']:6d}")
    print(f"  holdout {lock['n']['holdout']:6d}  "
          f"({100 * lock['n']['holdout'] / len(df):.2f}%, "
          f"{n_coll} collection su {df.collection_name.nunique()})")
    print(f"bloccato in {TAPT_LOCK}")


if __name__ == "__main__":
    main()
