"""Analisi di tokenizzazione (Sessione 9 della roadmap).

Serve a fissare `max_length` con un numero invece che con una convenzione. La
posta e' alta e il guasto e' silenzioso: un sogno troncato in ingresso insegna
al modello a produrre codici per contenuto che non ha mai visto, e un bersaglio
troncato in uscita gli insegna a fermarsi a meta'. In entrambi i casi il
training procede senza segnalare nulla e il danno si vede solo nelle metriche
finali, dove non e' piu' attribuibile.

Criterio adottato: **nessun troncamento sul gold**, che e' il materiale su cui
i modelli vengono addestrati e valutati. Sul silver, usato solo per il
pre-training non supervisionato, un troncamento residuo e' accettabile purche'
sia misurato e dichiarato.

Report separato da `eda_report.md` per due motivi: quello viene riscritto da
capo a ogni esecuzione di `eda run`, e questa analisi richiede `transformers` e
la rete, mentre il resto della pipeline gira ovunque senza dipendenze pesanti.
"""

import json
import os

import numpy as np
import pandas as pd

from hvdc.config import CATEGORIES, CATEGORIES_9, HF_MODELS, HF_REVISIONS
from hvdc.paths import (
    GOLD_CSV, SILVER_CLEAN_CSV, TOKENIZATION_REPORT, TOKENIZATION_STATS, ensure_dirs,
)

#: lunghezze candidate da valutare, in token
CANDIDATI = [256, 384, 512, 768, 1024, 1536, 2048]


#: quota massima di silver che una finestra puo' troncare. Non e' un percentile
#: scelto per comodita': sotto l'1% il taglio smette di concentrarsi su pochi
#: sognatori abbastanza da spostare cio' che il pre-training assorbe.
SOGLIA_SFORO_SILVER = 0.01


# Il formato non e' piu' definito qui: sta in `hvdc/prompt.py`, fissato alla
# Sessione 13 e congelato. Averne una copia in questo modulo voleva dire
# misurare le lunghezze di un prompt diverso da quello che il modello vede --
# e la differenza non si sarebbe notata, perche' cambiano solo dei numeri.
from hvdc.prompt import prompt_for, pulisci, target_json  # noqa: E402,F401


def carica_tokenizer(chiave):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF_MODELS[chiave],
                                         revision=HF_REVISIONS[chiave])


def lunghezze(tok, testi, batch=256):
    """Numero di token per ciascun testo. In lotti, perche' i tokenizer veloci
    sono molto piu' efficienti cosi' che chiamati uno per volta."""
    out = []
    for i in range(0, len(testi), batch):
        cod = tok(testi[i:i + batch], add_special_tokens=True)["input_ids"]
        out.extend(len(x) for x in cod)
    return np.array(out)


def riassunto(v):
    return {
        "n": int(len(v)),
        "media": round(float(v.mean()), 1),
        "mediana": int(np.median(v)),
        "p90": int(np.percentile(v, 90)),
        "p99": int(np.percentile(v, 99)),
        "max": int(v.max()),
    }


def quota_sforo(v, soglia):
    return float((v > soglia).mean())


def verifica_tokenizer_identici(tokenizers):
    """I tre modelli condividono davvero un tokenizer?

    Il primo report dava statistiche identiche fino all'ultima cifra per tutti
    e tre, il che poteva essere un fatto o un bug. E' un fatto: T5Gemma 2 e'
    adattato da Gemma 3, e Gemma 4 ha mantenuto lo stesso vocabolario. Ma va
    verificato e dichiarato, non dedotto dalla coincidenza dei numeri.

    Conta perche' ha due conseguenze: una sola `max_length` vale per tutti, e i
    conteggi di token sono confrontabili fra i modelli senza correzioni.
    """
    prove = [
        "I was flying over a strange city with my sister.",
        prompt_for("A large dog appeared and I felt afraid.", True),
        '{"char":["1MKA","2FKA"],"agg":["4>|D|1MKA"]}',
    ]
    chiavi = list(tokenizers)
    riferimento = chiavi[0]
    identici, differenze = True, {}
    for k in chiavi[1:]:
        uguali = all(tokenizers[k](p)["input_ids"] == tokenizers[riferimento](p)["input_ids"]
                     for p in prove)
        differenze[f"{riferimento} == {k}"] = uguali
        identici &= uguali
    return {
        "identici": identici,
        "confronti": differenze,
        "vocab_size": {k: t.vocab_size for k, t in tokenizers.items()},
        "len(tokenizer)": {k: len(t) for k, t in tokenizers.items()},
        "token aggiunti": {k: len(t.get_added_vocab()) for k, t in tokenizers.items()},
    }


def analizza():
    gold = pd.read_csv(GOLD_CSV)
    silver = pd.read_csv(SILVER_CLEAN_CSV)

    # Sul gold si misura il prompt vero, scope compreso. Sul silver si misura il
    # **testo nudo**: il pre-training non ha prompt, e infilarcelo misurerebbe
    # una lunghezza che nessun modello vedra' mai su quel corpus.
    prompt_gold = [prompt_for(r["text"], bool(r["is_9_category_only"]))
                   for _, r in gold.iterrows()]
    prompt_silver = [pulisci(t) for t in silver["text"].astype(str)]
    bersagli = [target_json(r) for _, r in gold.iterrows()]
    a9 = gold["is_9_category_only"].to_numpy(dtype=bool)

    dati, tokenizers = {}, {}
    for chiave in HF_MODELS:
        print(f"  {chiave}: carico il tokenizer...")
        tok = carica_tokenizer(chiave)
        print(f"  {chiave}: {len(gold)} gold + {len(silver)} silver...")

        ing_gold = lunghezze(tok, prompt_gold)
        ing_silver = lunghezze(tok, prompt_silver)
        usc = lunghezze(tok, bersagli)

        tokenizers[chiave] = tok
        dati[chiave] = {
            "repo": HF_MODELS[chiave],
            "revisione": HF_REVISIONS[chiave][:12],
            "vocab": len(tok),
            "ingresso_gold": riassunto(ing_gold),
            "ingresso_silver": riassunto(ing_silver),
            "uscita_gold": riassunto(usc),
            "uscita_9cat": riassunto(usc[a9]),
            "uscita_13cat": riassunto(usc[~a9]),
            "sforo_ingresso_gold": {str(c): quota_sforo(ing_gold, c) for c in CANDIDATI},
            "sforo_ingresso_silver": {str(c): quota_sforo(ing_silver, c) for c in CANDIDATI},
            "sforo_uscita_gold": {str(c): quota_sforo(usc, c) for c in CANDIDATI},
            # governa il throughput: quanti token si consumano per ognuno prodotto
            "rapporto_ingresso_uscita": round(float(ing_gold.mean() / usc.mean()), 2),
        }
    return dati, verifica_tokenizer_identici(tokenizers)


def scegli_lunghezze(dati):
    """Il piu' piccolo candidato che non tronca il gold e quasi nulla del silver.

    In ingresso la regola ha due condizioni. La prima: **nessun troncamento sul
    gold**, che e' materiale di addestramento e di valutazione, dove un sogno
    tagliato rende irraggiungibile la risposta corretta -- lo stesso criterio
    del tetto sulle liste. La seconda, aggiunta alla Sessione 12: **al piu'
    l'1% del silver**, perche' la stessa finestra governa il pre-training, e li'
    il troncamento non e' innocuo come sembra.

    Perche' la seconda condizione. A 768 il silver troncato e' il 2,52%, ma non
    e' distribuito a caso: sono i sognatori prolissi. Il 39% dei sogni di
    Melvin, il 29% di Melora, il 25% di Alta -- che si chiama "a detailed
    dreamer". Una finestra corta fa assorbire meno stile proprio da chi ne ha di
    piu', ed e' la forma di F11. A 1024 quelle quote scendono a 29%, 15% e 11%,
    e il silver complessivo allo 0,99%.

    Perche' non costa. Con padding dinamico raggruppato per lunghezza si paga la
    lunghezza vera degli esempi, non il tetto: alzare la finestra fa pagare di
    piu' i soli sogni che superavano il tetto precedente. Sul gold nemmeno
    quelli, visto che il massimo osservato e' 684.

    In uscita resta la sola condizione sul gold: il silver non ha bersagli.
    """
    def minimo(chiave_max, sforo=None):
        peggiore = max(d[chiave_max]["max"] for d in dati.values())
        for c in CANDIDATI:
            if c < peggiore:
                continue
            if sforo is not None and max(d[sforo][str(c)] for d in dati.values()) > SOGLIA_SFORO_SILVER:
                continue
            return c, peggiore
        return None, peggiore

    ingresso, max_ing = minimo("ingresso_gold", "sforo_ingresso_silver")
    uscita, max_usc = minimo("uscita_gold")
    return {
        "MAX_INPUT_TOKENS": ingresso,
        "MAX_OUTPUT_TOKENS": uscita,
        "massimo_ingresso_osservato": max_ing,
        "massimo_uscita_osservato": max_usc,
        "soglia_sforo_silver": SOGLIA_SFORO_SILVER,
        "sforo_silver_alla_scelta": {
            k: round(d["sforo_ingresso_silver"][str(ingresso)], 4)
            for k, d in dati.items()
        } if ingresso else {},
    }


def ricalcola_scelta():
    """Riapplica la regola alle misure gia' salvate, senza rete ne' tokenizer.

    Le misure in `tokenization_stats.json` costano un download dei tre
    tokenizer; la regola che le legge no. Tenerle separate fa si' che un
    cambiamento di criterio -- come quello della Sessione 12 -- si possa
    applicare e verificare ovunque, invece che solo dove c'e' un token
    HuggingFace.
    """
    with open(TOKENIZATION_STATS, encoding="utf-8") as f:
        salvato = json.load(f)
    dati, identita = salvato["per_tokenizer"], salvato["identita"]
    scelta = scegli_lunghezze(dati)
    scrivi_report(dati, scelta, identita)
    print(f"  MAX_INPUT_TOKENS  = {scelta['MAX_INPUT_TOKENS']}"
          f"  (massimo gold {scelta['massimo_ingresso_osservato']}, "
          f"silver troncato {max(scelta['sforo_silver_alla_scelta'].values()):.2%})")
    print(f"  MAX_OUTPUT_TOKENS = {scelta['MAX_OUTPUT_TOKENS']}"
          f"  (massimo gold {scelta['massimo_uscita_osservato']})")
    print(f"  report in {TOKENIZATION_REPORT}")
    return scelta


def scrivi_report(dati, scelta, identita):
    ensure_dirs()
    with open(TOKENIZATION_REPORT, "w", encoding="utf-8") as f:
        f.write("# Tokenization analysis\n\n")
        f.write("Generato da `python run.py eda tokens` (misure) e "
                "`python run.py eda lengths` (sola regola, senza rete). "
                "Non modificare a mano.\n\n")
        f.write("Fissa `MAX_INPUT_TOKENS` e `MAX_OUTPUT_TOKENS`. Il criterio in "
                "ingresso e' **nessun troncamento sul gold** e **al piu' l'1% del "
                "silver**; in uscita il solo gold, che e' l'unico ad avere "
                "bersagli. Un sogno troncato in ingresso fa produrre codici per "
                "contenuto mai visto, un bersaglio troncato in uscita insegna a "
                "fermarsi a meta', e il training non segnala ne' l'uno ne' "
                "l'altro.\n\n")
        f.write("La condizione sul silver e' della Sessione 12, quando la stessa "
                "finestra ha iniziato a governare anche il pre-training. Li' il "
                "troncamento non corrompe etichette, ma non colpisce a caso: sono "
                "i sognatori prolissi, e una finestra corta fa assorbire meno "
                "stile proprio da chi ne ha di piu'.\n\n")

        f.write("## Scelta\n\n| | |\n|---|---|\n")
        f.write(f"| `MAX_INPUT_TOKENS` | **{scelta['MAX_INPUT_TOKENS']}** |\n")
        f.write(f"| `MAX_OUTPUT_TOKENS` | **{scelta['MAX_OUTPUT_TOKENS']}** |\n")
        f.write(f"| massimo osservato in ingresso (gold) | {scelta['massimo_ingresso_osservato']} |\n")
        f.write(f"| massimo osservato in uscita (gold) | {scelta['massimo_uscita_osservato']} |\n")
        f.write("\nQuota di silver troncata a questa lunghezza, per tokenizer:\n\n")
        for k, v in scelta["sforo_silver_alla_scelta"].items():
            f.write(f"- **{k}**: {v:.2%}\n")
        f.write("\nSul silver un sogno tagliato resta testo valido e non "
                "corrompe alcuna etichetta: il pre-training non ne ha. Quel che conta "
                "non e' la percentuale ma la sua distribuzione, che uniforme non e' "
                "-- vedi F19 in docs/findings.md.\n")

        f.write("\n## I tre modelli condividono un tokenizer\n\n")
        f.write(
            "Verificato confrontando gli id prodotti su testo, prompt e JSON: "
            + ("**identici**" if identita["identici"] else "**DIVERSI**")
            + ". Non e' dedotto dalla coincidenza delle statistiche, che da "
              "sola poteva anche essere un difetto del codice.\n\n")
        f.write("| tokenizer | `vocab_size` | `len()` | token aggiunti |\n"
                "|---|---|---|---|\n")
        for k in dati:
            f.write(f"| {k} | {identita['vocab_size'][k]:,} | "
                    f"{identita['len(tokenizer)'][k]:,} | "
                    f"{identita['token aggiunti'][k]:,} |\n")
        f.write(
            "\nLe differenze in `len()` sono token speciali aggiunti, che non "
            "toccano la codifica del testo. Due conseguenze: **una sola "
            "`max_length` vale per tutti e tre**, e i conteggi di token sono "
            "confrontabili fra i modelli senza correzioni. Rafforza anche "
            "l'argomento della famiglia unica: i tre non sono soltanto "
            "imparentati, leggono il testo nello stesso modo.\n")

        f.write("\n## Lunghezze in ingresso (prompt completo, non il solo testo)\n\n")
        f.write("| tokenizer | vocab | corpus | media | mediana | p90 | p99 | max |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for k, d in dati.items():
            for corpus, chiave in (("gold", "ingresso_gold"), ("silver", "ingresso_silver")):
                r = d[chiave]
                f.write(f"| {k} | {d['vocab']:,} | {corpus} | {r['media']} | "
                        f"{r['mediana']} | {r['p90']} | {r['p99']} | {r['max']} |\n")

        f.write("\n## Lunghezze in uscita (JSON bersaglio)\n\n")
        f.write("| tokenizer | ambito | n | media | mediana | p90 | p99 | max |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for k, d in dati.items():
            for ambito, chiave in (("tutti", "uscita_gold"), ("9 categorie", "uscita_9cat"),
                                   ("13 categorie", "uscita_13cat")):
                r = d[chiave]
                f.write(f"| {k} | {ambito} | {r['n']} | {r['media']} | {r['mediana']} | "
                        f"{r['p90']} | {r['p99']} | {r['max']} |\n")

        f.write("\n## Quota di sogni che sfora, per lunghezza candidata\n\n")
        f.write("| tokenizer | dove | " + " | ".join(str(c) for c in CANDIDATI) + " |\n")
        f.write("|---" * (len(CANDIDATI) + 2) + "|\n")
        for k, d in dati.items():
            for dove, chiave in (("ingresso gold", "sforo_ingresso_gold"),
                                 ("ingresso silver", "sforo_ingresso_silver"),
                                 ("uscita gold", "sforo_uscita_gold")):
                celle = " | ".join(f"{d[chiave][str(c)]:.2%}" for c in CANDIDATI)
                f.write(f"| {k} | {dove} | {celle} |\n")

        f.write("\n## Rapporto ingresso:uscita\n\n")
        f.write("Governa il throughput di addestramento: quanti token si consumano "
                "per ognuno prodotto.\n\n")
        for k, d in dati.items():
            f.write(f"- **{k}**: {d['rapporto_ingresso_uscita']}:1\n")

    with open(TOKENIZATION_STATS, "w", encoding="utf-8") as f:
        json.dump({"per_tokenizer": dati, "scelta": scelta, "identita": identita},
                  f, indent=2, ensure_ascii=False)


def main():
    if not os.environ.get("HF_TOKEN") and not (
            os.path.expanduser("~/.cache/huggingface/token") and
            os.path.exists(os.path.expanduser("~/.cache/huggingface/token"))):
        print("ATTENZIONE: HF_TOKEN non in ambiente. Due dei tre repo sono ad "
              "accesso condizionato e il download del tokenizer fallira'.")

    print("Analisi di tokenizzazione...")
    dati, identita = analizza()
    scelta = scegli_lunghezze(dati)
    print(f"\n  tokenizer identici fra i tre modelli: {identita['identici']}")
    print(f"\n  MAX_INPUT_TOKENS  = {scelta['MAX_INPUT_TOKENS']}"
          f"  (massimo gold osservato: {scelta['massimo_ingresso_osservato']})")
    print(f"  MAX_OUTPUT_TOKENS = {scelta['MAX_OUTPUT_TOKENS']}"
          f"  (massimo gold osservato: {scelta['massimo_uscita_osservato']})")
    for k, v in scelta["sforo_silver_alla_scelta"].items():
        print(f"  silver troncato con {k}: {v:.2%}")

    scrivi_report(dati, scelta, identita)
    print(f"\nreport in {TOKENIZATION_REPORT}")
    print(f"numeri in {TOKENIZATION_STATS}")


if __name__ == "__main__":
    main()
