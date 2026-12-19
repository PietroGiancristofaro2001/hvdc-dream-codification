"""Split stratificato train/dev/test (Sessione 10 della roadmap).

Divide i 1.845 sogni annotati in 65/15/20. Il train e' cio' che il modello
vede, il dev serve a scegliere fra varianti, il test da' il voto finale e va
usato **una volta sola**, alla Sessione 18.

Perche' non uno split casuale. Le categorie HVdC sono multi-etichetta e molto
sbilanciate: `gf` compare in 5 sogni di Barb Sanders, `succ` in 3 di Emma. Una
divisione casuale puo' facilmente lasciarne zero in un fold, e una categoria
assente dal test non ha F1 -- non zero: indefinito. Serve quindi una
stratificazione multi-etichetta, qui l'algoritmo iterativo di Sechidis, Tsoumakas
e Vlahavas (2011): a ogni passo si guarda l'etichetta con meno esempi ancora da
assegnare e la si distribuisce dove serve di piu'.

Perche' dentro ciascuna collection. Stratificare sulle sole categorie potrebbe
mettere un'intera serie di un sognatore nel training e niente nel test.
Eseguendo l'algoritmo separatamente per collection, le proporzioni per
collection sono esatte per costruzione e non c'e' un secondo obiettivo da
bilanciare.

Perche' sulle 9 categorie comuni e non su tutte e 13. Le altre quattro
(`mod`, `obj`, `act`, `set`) esistono solo nelle due collection normative:
sono determinate dalla collection, e includerle duplicherebbe un segnale gia'
catturato in modo esatto.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from hvdc.config import CATEGORIES, CATEGORIES_9, SEED
from hvdc.paths import GOLD_CSV, SPLITS, SPLIT_FILE, SPLITS_LOCK

#: proporzioni, decise in knowledge_base.md sezione 9 e non riaperte qui
PROPORZIONI = {"train": 0.65, "dev": 0.15, "test": 0.20}

#: sotto questo numero di positivi nel test, l'intervallo di confidenza su una
#: categoria e' cosi' largo che una differenza fra modelli non e' distinguibile
#: dal rumore. Non e' una soglia statistica formale: e' un promemoria per non
#: presentare come risultati differenze che non lo sono.
SOGLIA_POTENZA = 40


def matrice_presenza(df, categorie=CATEGORIES_9):
    """Matrice booleana sogni x categorie: True se il sogno ha almeno un codice."""
    return np.array([[len(json.loads(df.iloc[i][c])) > 0 for c in categorie]
                     for i in range(len(df))], dtype=bool)


def stratifica(Y, proporzioni, rng):
    """Stratificazione iterativa multi-etichetta (Sechidis et al., 2011).

    Y: matrice booleana (esempi x etichette). Restituisce un array di nomi di
    fold, uno per esempio.

    L'idea: si tratta per prima l'etichetta piu' rara ancora da assegnare,
    perche' e' quella che si puo' rovinare piu' facilmente. Ogni suo esempio va
    nel fold a cui quell'etichetta manca di piu'; a parita', nel fold piu'
    vuoto in assoluto; a parita' ancora, si sorteggia.
    """
    nomi = list(proporzioni)
    n, n_etichette = Y.shape

    # quanti esempi desidera ciascun fold, in totale e per etichetta
    desiderati = np.array([proporzioni[k] * n for k in nomi], dtype=float)
    per_etichetta = np.array([[proporzioni[k] * Y[:, j].sum() for j in range(n_etichette)]
                              for k in nomi], dtype=float)

    assegnato = np.full(n, -1, dtype=int)
    rimasti = set(range(n))

    while rimasti:
        idx = np.fromiter(rimasti, dtype=int)
        conteggi = Y[idx].sum(axis=0)

        if conteggi.sum() == 0:
            # esempi senza alcuna etichetta: nel fold piu' bisognoso
            for i in rng.permutation(idx):
                f = int(np.argmax(desiderati))
                assegnato[i] = f
                desiderati[f] -= 1
                rimasti.discard(int(i))
            break

        # l'etichetta piu' rara fra quelle ancora presenti
        conteggi_masked = np.where(conteggi > 0, conteggi, np.iinfo(np.int64).max)
        j = int(np.argmin(conteggi_masked))

        candidati = idx[Y[idx, j]]
        for i in rng.permutation(candidati):
            i = int(i)
            if i not in rimasti:
                continue
            colonna = per_etichetta[:, j]
            migliori = np.flatnonzero(colonna == colonna.max())
            if len(migliori) > 1:
                sub = desiderati[migliori]
                migliori = migliori[np.flatnonzero(sub == sub.max())]
            f = int(migliori[0] if len(migliori) == 1 else rng.choice(migliori))

            assegnato[i] = f
            desiderati[f] -= 1
            per_etichetta[f, Y[i]] -= 1
            rimasti.discard(i)

    return np.array([nomi[a] for a in assegnato])


def costruisci(df, seed=SEED):
    """Assegna ogni sogno a un fold, stratificando dentro ciascuna collection."""
    fold = pd.Series(index=df.index, dtype=object)
    for coll, gruppo in df.groupby("collection_name", sort=True):
        # seed derivato dal nome della collection con sha256, non con hash():
        # quello di Python e' randomizzato fra le esecuzioni e renderebbe lo
        # split irriproducibile. Derivarlo per collection evita anche che il
        # risultato di una dipenda dall'ordine delle altre.
        rng = np.random.default_rng(
            int(hashlib.sha256(f"{seed}|{coll}".encode()).hexdigest()[:8], 16))
        Y = matrice_presenza(gruppo)
        fold.loc[gruppo.index] = stratifica(Y, PROPORZIONI, rng)
    return fold


# --- scrittura e blocco -----------------------------------------------------

#: a capo di Windows su ogni sistema. I file sono nati su Windows, e il lock (con
#: l'impronta del test citata nella preregistrazione) registra quei byte: scritti
#: con "\n" su macOS o Linux, gli stessi sogni darebbero un'impronta diversa.
A_CAPO = "\r\n"


def _sha(percorso):
    return hashlib.sha256(percorso.read_bytes()).hexdigest()


def scrivi(df, fold, seed=SEED):
    SPLITS.mkdir(parents=True, exist_ok=True)
    for nome in PROPORZIONI:
        ids = sorted(df.loc[fold == nome, "dream_id"].tolist())
        with open(SPLIT_FILE(nome), "w", encoding="utf-8", newline=A_CAPO) as f:
            json.dump({"split": nome, "seed": seed, "n": len(ids), "dream_ids": ids},
                      f, indent=1, ensure_ascii=False)

    lock = {
        "seed": seed,
        "proporzioni": PROPORZIONI,
        "categorie_di_stratificazione": CATEGORIES_9,
        "sha256": {n: _sha(SPLIT_FILE(n)) for n in PROPORZIONI},
        "nota": ("Rigenerare lo split cambia questi checksum e rende incomparabili "
                 "tutte le metriche calcolate prima. Il test non va aperto fino "
                 "alla Sessione 18."),
    }
    with open(SPLITS_LOCK, "w", encoding="utf-8", newline=A_CAPO) as f:
        json.dump(lock, f, indent=2, ensure_ascii=False)
    return lock


def verifica_lock():
    """I file sullo disco sono quelli registrati nel lock?

    Uno split rigenerato con un seed diverso non da' errore da nessuna parte:
    semplicemente rende incomparabili le metriche calcolate prima, in silenzio.
    Questo lo trasforma in un fallimento rumoroso.
    """
    if not SPLITS_LOCK.exists():
        raise FileNotFoundError(
            f"{SPLITS_LOCK} assente: eseguire `python run.py data split`")
    lock = json.loads(SPLITS_LOCK.read_text(encoding="utf-8"))
    difformi = {n: (atteso, _sha(SPLIT_FILE(n)))
                for n, atteso in lock["sha256"].items()
                if _sha(SPLIT_FILE(n)) != atteso}
    if difformi:
        raise RuntimeError(
            f"gli split sono cambiati dopo il blocco: {sorted(difformi)}. "
            "Le metriche calcolate prima non sono piu' confrontabili.")
    return lock


def load_split(nome, unlock_test=False):
    """Restituisce i dream_id di un fold.

    Il test e' protetto: `CLAUDE.md` vieta di aprirlo prima della Sessione 18, e
    una regola che vive solo nella memoria di chi lavora si viola per
    distrazione, non per scelta. Chiederlo richiede un gesto esplicito che
    resta scritto nel codice e nel diff.
    """
    if nome == "test" and not unlock_test:
        raise PermissionError(
            "il test set e' bloccato fino alla Sessione 18 della roadmap. "
            "Guardarlo e poi cambiare qualcosa invalida il risultato finale, e "
            "non e' recuperabile. Se e' davvero il momento, chiamare "
            "load_split('test', unlock_test=True): il gesto resta nel diff.")
    verifica_lock()
    return json.loads(SPLIT_FILE(nome).read_text(encoding="utf-8"))["dream_ids"]


# --- verifiche e report -----------------------------------------------------

def verifica(df, fold):
    """Le tre verifiche che la roadmap chiede, piu' i denominatori del test."""
    n = len(df)
    esiti = {}

    esiti["proporzioni"] = {
        k: {"n": int((fold == k).sum()),
            "quota": round(float((fold == k).mean()), 4),
            "attesa": PROPORZIONI[k]}
        for k in PROPORZIONI
    }

    # ogni collection presente in tutti e tre i fold, in proporzione
    per_coll = {}
    for coll, gruppo in df.groupby("collection_name", sort=True):
        f = fold.loc[gruppo.index]
        per_coll[coll] = {k: int((f == k).sum()) for k in PROPORZIONI}
        per_coll[coll]["quote"] = {k: round(float((f == k).mean()), 4)
                                   for k in PROPORZIONI}
    esiti["per_collection"] = per_coll
    esiti["ogni_collection_in_ogni_fold"] = all(
        v[k] > 0 for v in per_coll.values() for k in PROPORZIONI)

    # prevalenza per categoria: corpus contro fold, e deviazione
    prevalenze, deviazione_max = {}, 0.0
    for c in CATEGORIES:
        # le 4 categorie normative si valutano solo dove sono annotate
        mask = df[c].notna()
        presente = df[c].apply(lambda s: len(json.loads(s)) > 0)
        base = float(presente[mask].mean())
        voci = {"corpus": round(base, 4)}
        for k in PROPORZIONI:
            sel = (fold == k) & mask
            v = float(presente[sel].mean()) if sel.any() else float("nan")
            voci[k] = round(v, 4)
            if v == v:
                deviazione_max = max(deviazione_max, abs(v - base))
        prevalenze[c] = voci
    esiti["prevalenza"] = prevalenze
    esiti["deviazione_massima"] = round(deviazione_max, 4)

    # denominatore di ogni intervallo di confidenza successivo
    esiti["positivi_attesi_nel_test"] = {
        c: int((df[c].apply(lambda s: len(json.loads(s)) > 0) & (fold == "test")).sum())
        for c in CATEGORIES
    }
    return esiti


def scrivi_report(esiti, lock):
    from hvdc.paths import SPLIT_REPORT

    with open(SPLIT_REPORT, "w", encoding="utf-8") as f:
        f.write("# Split train / dev / test\n\n")
        f.write("Generato da `python run.py data split`. Non modificare a mano.\n\n")
        f.write(f"Seed `{lock['seed']}`. Stratificazione iterativa multi-etichetta "
                "(Sechidis et al., 2011) eseguita **dentro ciascuna collection**, "
                "sulle 9 categorie annotate ovunque. Le altre quattro esistono solo "
                "nelle due collection normative, quindi sono gia' determinate dalla "
                "collection.\n\n")
        f.write("> **Il test set e' bloccato fino alla Sessione 18.** "
                "`load_split('test')` solleva un'eccezione; per aprirlo serve un "
                "`unlock_test=True` esplicito, che resta scritto nel diff.\n\n")

        f.write("## Proporzioni\n\n| fold | n | quota | attesa |\n|---|---|---|---|\n")
        for k, v in esiti["proporzioni"].items():
            f.write(f"| {k} | {v['n']} | {v['quota']:.2%} | {v['attesa']:.0%} |\n")

        f.write("\n## Per collection\n\n")
        f.write("| collection | train | dev | test | quota test |\n|---|---|---|---|---|\n")
        for coll, v in esiti["per_collection"].items():
            f.write(f"| {coll} | {v['train']} | {v['dev']} | {v['test']} | "
                    f"{v['quote']['test']:.1%} |\n")
        f.write(f"\nOgni collection presente in tutti e tre i fold: "
                f"**{esiti['ogni_collection_in_ogni_fold']}**\n")

        f.write("\n## Prevalenza per categoria\n\n")
        f.write("Le quattro categorie normative sono valutate solo dove sono "
                "annotate: contarle come assenti altrove le sottostimerebbe.\n\n")
        f.write("| categoria | corpus | train | dev | test |\n|---|---|---|---|---|\n")
        for c, v in esiti["prevalenza"].items():
            f.write(f"| {c} | {v['corpus']:.1%} | {v['train']:.1%} | "
                    f"{v['dev']:.1%} | {v['test']:.1%} |\n")
        f.write(f"\nDeviazione massima rispetto al corpus: "
                f"**{esiti['deviazione_massima']:.2%}**\n")

        f.write("\n## Positivi attesi nel test\n\n")
        f.write(
            "E' il denominatore di ogni intervallo di confidenza calcolato "
            f"piu' avanti. Sotto {SOGLIA_POTENZA} positivi l'intervallo e' "
            "cosi' largo che una differenza fra modelli non e' distinguibile "
            "dal rumore: va riportata come tale, non presentata come "
            "risultato.\n\n")
        f.write("| categoria | positivi nel test |\n|---|---|\n")
        for c, n in sorted(esiti["positivi_attesi_nel_test"].items(),
                           key=lambda kv: kv[1]):
            allarme = "  **potenza bassa**" if n < SOGLIA_POTENZA else ""
            f.write(f"| {c} | {n}{allarme} |\n")

        f.write("\n## Checksum\n\n")
        for n, s in lock["sha256"].items():
            f.write(f"- `{n}.json`: `{s[:16]}...`\n")
        f.write("\nUno split rigenerato con un seed diverso cambia questi valori e "
                "rende incomparabili tutte le metriche calcolate prima, senza dare "
                "errore da nessuna parte. `verifica_lock()` lo trasforma in un "
                "fallimento rumoroso.\n")


def main():
    df = pd.read_csv(GOLD_CSV)
    print(f"split di {len(df)} sogni, seed {SEED}...")

    fold = costruisci(df)
    lock = scrivi(df, fold)
    esiti = verifica(df, fold)
    scrivi_report(esiti, lock)

    for k, v in esiti["proporzioni"].items():
        print(f"  {k:<6} {v['n']:>5}  {v['quota']:.2%}  (atteso {v['attesa']:.0%})")
    print(f"  ogni collection in ogni fold: {esiti['ogni_collection_in_ogni_fold']}")
    print(f"  deviazione massima di prevalenza: {esiti['deviazione_massima']:.2%}")

    scarsi = {c: n for c, n in esiti["positivi_attesi_nel_test"].items()
              if n < SOGLIA_POTENZA}
    if scarsi:
        print(f"  categorie con pochi positivi nel test: {scarsi}")

    from hvdc.paths import SPLIT_REPORT
    print(f"\nscritti {SPLITS}/[train|dev|test].json e SPLITS_LOCK.json")
    print(f"report in {SPLIT_REPORT}")
    print("\nIL TEST SET E' ORA BLOCCATO fino alla Sessione 18.")


if __name__ == "__main__":
    main()
