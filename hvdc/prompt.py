"""Il formato di prompt e bersaglio, fissato una volta e congelato.

Vive qui e non dentro un modulo di addestramento perche' lo usano in tre: il
fine-tuning, la misura delle lunghezze e la valutazione. Due copie divergono, e
quando divergono nessuno se ne accorge: cambierebbero solo i numeri.

**Identico per i tre modelli.** RQ2 confronta architetture; un formato per
famiglia metterebbe una seconda variabile libera nel confronto. Il testo e'
byte per byte lo stesso anche per l'encoder-decoder -- il marcatore finale
`JSON:` resta nell'ingresso dell'encoder, dove strutturalmente non servirebbe,
perche' costa quattro token e in cambio l'identita' e' esatta.

**Minimale, di proposito.** Niente riga di istruzione. Per un modello
fine-tuned il prompt e' un delimitatore, non un'istruzione: la mappa
sogno-JSON si impara dai 1.199 esempi. E i tre checkpoint sono **base**, non
instruction-tuned, quindi un'istruzione non la seguirebbero comunque. Misurato:
la frase costava il 19,2% dei token d'ingresso del train contro il 9,8% dello
scheletro nudo.

**Lo scope e' nell'input.** Meta' del train e' annotata per 9 categorie e meta'
per 13, e quale delle due non si legge dal sogno: e' una proprieta'
dell'annotazione, nota a priori dalla collection. Senza dichiararla, la scelta
dello schema resterebbe a indovinare.

Struttura, per un sogno a 9 categorie:

    <bos>Scope: 9
    Dream: {testo}
    JSON:
    {"char":[...],...}<eos>

La loss copre il solo tratto dopo `JSON:\\n`, `<eos>` incluso. Per T5Gemma 2 il
prompt va all'encoder e il bersaglio al decoder, quindi la separazione e'
strutturale e la maschera non serve.
"""

import json
import re

from hvdc.config import CATEGORIES, CATEGORIES_9

#: marcatore che apre la completion. La loss comincia subito dopo.
MARCATORE = "JSON:"

#: metadato di trascrizione di DreamBank, non contenuto del sogno. Compare in
#: **250 sogni su 250** di `Barb Sanders: baseline` e in nessun altro, sempre
#: una volta sola e sempre in fondo: e' un identificatore perfetto di una
#: collection su sei.
#:
#: Va tolto perche' un modello fine-tuned su 1.199 esempi, di cui il 13,6% porta
#: un marcatore unico correlato a una distribuzione di etichette specifica,
#: imparerebbe la scorciatoia invece della codifica. Non e' ipotetico in
#: generale, anche se la baseline in few-shot non ne aveva tratto vantaggio
#: visibile -- quella collection e' quarta su sei per Macro F1. I due regimi non
#: si trasferiscono.
#:
#: Non si tocca `parse.py`: `gold_corpus.csv` resta una trascrizione fedele del
#: sorgente, che alla Sessione 1 e' stata validata contro un file di
#: riferimento non prodotto da noi. La rimozione e' un passo dichiarato, qui.
MARCATORI_METADATO = (re.compile(r"\s*\[BL\]\s*$"),)


def pulisci(testo):
    """Il testo del sogno come entra nel prompt: senza metadati di trascrizione."""
    t = str(testo).strip()
    for pat in MARCATORI_METADATO:
        t = pat.sub("", t)
    return t.strip()


def scope_di(is_9_category_only):
    return 9 if is_9_category_only else 13


def campi_di(is_9_category_only):
    """Le categorie del bersaglio, nell'ordine fisso di `CATEGORIES`.

    Lo schema a 9 e' quello a 13 meno quattro campi tolti dalle posizioni 7-10,
    non quattro campi appesi in coda: l'ordine degli altri nove non cambia.
    """
    return CATEGORIES_9 if is_9_category_only else CATEGORIES


def prompt_for(testo, is_9_category_only):
    """Il prompt, cioe' tutto cio' su cui la loss e' mascherata."""
    return (f"Scope: {scope_di(is_9_category_only)}\n"
            f"Dream: {pulisci(testo)}\n"
            f"{MARCATORE}\n")


def target_json(riga):
    """Il bersaglio serializzato, compatto e a chiavi ordinate.

    Liste e non insiemi: i codici ripetuti in uno stesso sogno sono istanze
    distinte, il 14,8% del gold, e l'insieme le perderebbe.
    """
    campi = campi_di(riga["is_9_category_only"])
    valori = {c: (json.loads(riga[c]) if isinstance(riga[c], str) else riga[c])
              for c in campi}
    return json.dumps(valori, ensure_ascii=False, separators=(",", ":"))


def esempio(riga, eos=""):
    """Prompt e bersaglio concatenati, come li vede un modello decoder-only."""
    return prompt_for(riga["text"], riga["is_9_category_only"]) + target_json(riga) + eos
