"""Scrivere e rileggere i risultati senza che un job interrotto li corrompa.

I job del cluster si fermano al limite delle 24 ore con un segnale, e il segnale
puo' arrivare a meta' di una scrittura. Due conseguenze, entrambe silenziose:

- un JSON scritto a meta' resta sul disco troncato. Se e' la storia di un'epoca,
  l'epoca conta come completa e la ripresa si ferma su un file illeggibile; se e'
  una predizione del test, il run conta come fatto e non si rigenera mai. Per
  questo `scrivi_testo` e `scrivi_json` scrivono su un file temporaneo accanto e lo
  sostituiscono in un colpo solo: il file c'e' intero o non c'e'.
- un file `.jsonl` scritto a righe puo' finire con una riga a meta'. `leggi_jsonl`
  la toglie, e solo quella: una riga rotta in mezzo non e' un'interruzione ma un
  errore, e deve fermare il run. Toglierla dal file, e non solo dalla lettura,
  serve perche' la ripresa appende: la riga nuova si incollerebbe a quella rotta.

Il formato su disco non cambia: stesso testo, stessa codifica, stessi a capo di
`Path.write_text`.
"""

import json
import os


def scrivi_testo(percorso, testo, encoding="utf-8"):
    """`percorso.write_text`, ma atomico."""
    percorso.parent.mkdir(parents=True, exist_ok=True)
    temporaneo = percorso.with_name(f".{percorso.name}.{os.getpid()}.tmp")
    temporaneo.write_text(testo, encoding=encoding)
    os.replace(temporaneo, percorso)


def scrivi_json(percorso, oggetto, **opzioni):
    """`json.dumps` scritto con `scrivi_testo`. `opzioni` vanno a `json.dumps`."""
    scrivi_testo(percorso, json.dumps(oggetto, **opzioni))


def ripara_jsonl(percorso):
    """Toglie dal file un'ultima riga senza a capo, cioe' scritta a meta'.
    Restituisce quanti caratteri ha tolto."""
    if not percorso.exists():
        return 0
    dati = percorso.read_bytes()
    if not dati or dati.endswith(b"\n"):
        return 0
    fine = dati.rfind(b"\n") + 1
    with percorso.open("r+b") as f:
        f.truncate(fine)
    return len(dati) - fine


def leggi_jsonl(percorso):
    """Le righe di un `.jsonl`, dopo averne tolto un'ultima riga troncata."""
    if not percorso.exists():
        return []
    tolti = ripara_jsonl(percorso)
    if tolti:
        print(f"{percorso.name}: tolta un'ultima riga interrotta ({tolti} byte)")
    return [json.loads(x) for x in percorso.read_text(encoding="utf-8").splitlines() if x.strip()]
