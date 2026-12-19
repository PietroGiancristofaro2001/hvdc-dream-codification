"""Statistiche misurate sul solo fold di train (Sessione 11 della roadmap).

A che serve. Due quantita' del progetto sono **iperparametri stimati dai dati**:
i bersagli delle classi rare, che decidono dove vale la pena aumentare gli
esempi, e il tetto sulla lunghezza delle liste, che entra nello schema del
decoding vincolato. Fino a qui erano state misurate sul corpus intero, test set
compreso. Sono numeri piccoli e l'errore sarebbe stato piccolo, ma e' comunque
una fuga di informazione dal test verso il modello -- e gratuita da evitare.

Questo modulo le rimisura sul solo train, che e' l'unica base lecita. Il dev
entra solo come *verifica* di una stima gia' fatta sul train, mai come sua
fonte: e' quello a cui serve.

Cosa non c'e' qui. La generazione delle parafrasi, che era il resto della
Sessione 11, e' rinviata alla Sessione 14. La ragione e' misurata e sta nel
report: `gf` ha 14 positivi nel dev e 20 nel test, quindi un guadagno da
augmentation non sarebbe distinguibile dal rumore, e non si spende su una cosa
che non si sa leggere.
"""

import json

import pandas as pd

from hvdc.config import CATEGORIES, CATEGORIES_9, CATEGORIES_13_ONLY
from hvdc.data.split import load_split
from hvdc.paths import (
    GOLD_CSV, TRAIN_RARE_CLASS_TARGETS, TRAIN_STATS, TRAIN_STATS_REPORT,
    ensure_dirs,
)

#: una categoria e' "rara" se sta sotto questa prevalenza, o sotto questo
#: numero assoluto di sogni positivi. E' la stessa regola dell'EDA, applicata
#: a una base diversa; la soglia non viene riaperta qui.
SOGLIA_PREVALENZA = 10.0
SOGLIA_POSITIVI = 20

#: moltiplicatore fra il massimo osservato sul train e il tetto adottato.
#:
#: Perche' un margine, e perche' cosi' largo. Il tetto ha una funzione sola --
#: rendere finito il linguaggio che il decoder vincolato puo' produrre -- e
#: stringerlo non compra niente: un tetto alto non obbliga il modello a
#: riempirlo. Il danno e' tutto dall'altra parte, e non e' graduale: se il
#: tetto tronca, la risposta giusta diventa *irraggiungibile* e il vincolo
#: smette di garantire la forma per impedire il contenuto (F3).
#:
#: Con una perdita asimmetrica e illimitata da un lato, il massimo osservato e'
#: lo stimatore sbagliato: un massimo campionario non e' un estremo della
#: popolazione, e il test set e' piu' grande del train. Si prende quindi il
#: lato sicuro, con un fattore fissato in anticipo invece che scelto guardando
#: il risultato.
CAP_MARGINE = 2


def carica_train():
    """Il gold ristretto ai soli id del fold di train."""
    gold = pd.read_csv(GOLD_CSV)
    ids = set(load_split("train"))
    df = gold[gold.dream_id.isin(ids)].reset_index(drop=True)
    if len(df) != len(ids):
        raise RuntimeError(f"attesi {len(ids)} sogni nel train, trovati {len(df)}")
    return df


def _annotati(df, categoria):
    """I soli sogni in cui `categoria` e' annotata.

    Non e' un dettaglio: `mod`, `obj`, `act` e `set` esistono solo nelle due
    collection normative. Contarne la prevalenza su tutti i sogni le farebbe
    sembrare meno frequenti di quanto sono, dividendo per un denominatore che
    include 562 sogni dove la categoria non e' *assente* ma *non annotata*.
    """
    if categoria in CATEGORIES_13_ONLY:
        return df[~df.is_9_category_only.astype(bool)]
    return df


def _liste(sub, categoria):
    return [json.loads(v) for v in sub[categoria]]


def prevalenze(df):
    """Per ogni categoria: sogni annotati, positivi, prevalenza, istanze, massimo."""
    righe = []
    for cat in CATEGORIES:
        sub = _annotati(df, cat)
        liste = _liste(sub, cat)
        positivi = sum(1 for l in liste if l)
        righe.append({
            "categoria": cat,
            "sogni_annotati": len(sub),
            "sogni_positivi": positivi,
            "prevalenza_pct": 100.0 * positivi / len(sub) if len(sub) else 0.0,
            "istanze": sum(len(l) for l in liste),
            "max_codici_per_sogno": max((len(l) for l in liste), default=0),
        })
    return pd.DataFrame(righe)


def classi_rare(prev):
    """Le categorie che la regola marca come rare, sul train."""
    m = (prev.prevalenza_pct < SOGLIA_PREVALENZA) | (prev.sogni_positivi < SOGLIA_POSITIVI)
    return prev[m].sort_values("sogni_positivi").reset_index(drop=True)


def cap_liste(prev):
    """Il tetto sulla lunghezza delle liste, e come ci si arriva."""
    osservato = int(prev.max_codici_per_sogno.max())
    quale = prev.loc[prev.max_codici_per_sogno.idxmax(), "categoria"]
    return {
        "max_osservato_train": osservato,
        "categoria_del_massimo": quale,
        "margine": CAP_MARGINE,
        "cap": osservato * CAP_MARGINE,
    }


def verifica_su_dev(cap):
    """Controlla sul dev un tetto gia' deciso sul train.

    Solo una verifica. Se il dev fosse usato per *scegliere* il tetto sarebbe
    diventato materiale di addestramento, e la prossima cosa da fare sarebbe
    stata tenere da parte un altro fold.
    """
    gold = pd.read_csv(GOLD_CSV)
    dev = gold[gold.dream_id.isin(set(load_split("dev")))]
    massimi = {}
    for cat in CATEGORIES:
        sub = _annotati(dev, cat)
        massimi[cat] = max((len(l) for l in _liste(sub, cat)), default=0)
    peggiore = max(massimi.values())
    return {
        "max_osservato_dev": peggiore,
        "categoria_del_massimo": max(massimi, key=massimi.get),
        "sogni_troncati_dal_cap": int(sum(
            1 for _, r in dev.iterrows()
            if any(len(json.loads(r[c])) > cap
                   for c in (CATEGORIES_9 if r.is_9_category_only else CATEGORIES))
        )),
    }


def _report(prev, rare, cap, dev, n_train):
    L = [
        "# Statistiche del fold di train",
        "",
        "Generato da `python run.py data trainstats`. Numeri misurati sul **solo fold di "
        "train** (Sessione 11). Il corrispettivo su corpus intero, "
        "`results/eda/rare_class_targets.csv`, descrive il corpus e non va usato per "
        "tarare nulla.",
        "",
        f"Sogni nel train: **{n_train}**.",
        "",
        "## Prevalenza per categoria",
        "",
        "| Categoria | Sogni annotati | Positivi | Prevalenza | Istanze | Max/sogno |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in prev.iterrows():
        L.append(f"| `{r.categoria}` | {r.sogni_annotati} | {r.sogni_positivi} | "
                 f"{r.prevalenza_pct:.2f} % | {r.istanze} | {r.max_codici_per_sogno} |")
    L += [
        "",
        "Il denominatore non e' lo stesso per tutte: `mod`, `obj`, `act` e `set` sono "
        "annotate solo nelle due collection normative, e contarle sull'intero train le "
        "farebbe sembrare piu' rare di quanto sono.",
        "",
        "## Classi rare",
        "",
        f"Regola: prevalenza sotto il {SOGLIA_PREVALENZA:.0f} % **oppure** meno di "
        f"{SOGLIA_POSITIVI} sogni positivi.",
        "",
        "| Categoria | Positivi | Prevalenza | Istanze |",
        "|---|---:|---:|---:|",
    ]
    for _, r in rare.iterrows():
        L.append(f"| `{r.categoria}` | {r.sogni_positivi} | {r.prevalenza_pct:.2f} % | "
                 f"{r.istanze} |")
    L += [
        "",
        "## Tetto sulla lunghezza delle liste",
        "",
        f"- massimo osservato sul train: **{cap['max_osservato_train']}** "
        f"(`{cap['categoria_del_massimo']}`)",
        f"- margine fissato in anticipo: x{cap['margine']}",
        f"- **cap adottato: {cap['cap']}**",
        "",
        f"Verifica sul dev, che non ha concorso alla scelta: massimo "
        f"{dev['max_osservato_dev']} (`{dev['categoria_del_massimo']}`), "
        f"{dev['sogni_troncati_dal_cap']} sogni troncati dal cap.",
        "",
        "Il margine non e' prudenza generica. Il tetto serve solo a rendere finito il "
        "linguaggio del decoder vincolato, quindi allargarlo non costa nulla di "
        "misurabile; stringerlo troppo rende irraggiungibile la risposta giusta. Con una "
        "perdita asimmetrica di questa forma il massimo campionario e' lo stimatore "
        "sbagliato, tanto piu' che il test e' piu' grande del train.",
        "",
    ]
    return "\n".join(L)


def main():
    ensure_dirs()
    df = carica_train()
    prev = prevalenze(df)
    rare = classi_rare(prev)
    cap = cap_liste(prev)
    dev = verifica_su_dev(cap["cap"])

    rare.to_csv(TRAIN_RARE_CLASS_TARGETS, index=False)
    TRAIN_STATS.write_text(json.dumps({
        "n_train": len(df),
        "prevalenze": prev.to_dict("records"),
        "classi_rare": list(rare.categoria),
        "cap_liste": cap,
        "verifica_dev": dev,
    }, indent=2), encoding="utf-8")
    TRAIN_STATS_REPORT.write_text(_report(prev, rare, cap, dev, len(df)), encoding="utf-8")

    print(f"train: {len(df)} sogni")
    print(f"classi rare: {', '.join(rare.categoria)}")
    print(f"cap liste: {cap['cap']} (max train {cap['max_osservato_train']}, "
          f"max dev {dev['max_osservato_dev']})")
    print(f"-> {TRAIN_STATS_REPORT}")


if __name__ == "__main__":
    main()
