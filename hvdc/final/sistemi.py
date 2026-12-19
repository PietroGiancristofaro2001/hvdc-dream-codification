"""I sistemi della valutazione finale e dove stanno le loro predizioni.

Un sistema fine-tunato e' (modello, versione, condizione): la v1 col TAPT, la
v1 senza (l'ablazione della Sessione 14), la v2 (self-training) e la v2 senza
TAPT, la quarta cella del disegno TAPT x self-training. Ogni sistema
ha cinque semi, salvo la v1 senza TAPT dei modelli per cui la regola dei semi
extra non e' scattata. La baseline e' un sistema a un seme solo.

Le predizioni di un fold stanno in `results/final/<fold>/<sistema>_s<seme>.json`,
scritte da `hvdc.final.genera`. Per il dev, finche' non sono state rigenerate,
si leggono quelle salvate dai run all'epoca scelta: sono le stesse, a meno del
non determinismo della generazione (F26).
"""

import json

from hvdc.config import SEED
from hvdc.paths import RESULTS

MODELLI = ("gemma3", "t5gemma2", "gemma4")
VERSIONI = ("v1_tapt", "v1_base", "v2", "v2_base")
FINALE = RESULTS / "final"
BASELINE = "baseline"


def nome(modello, versione):
    return f"{modello}_{versione}"


def scomponi(sistema):
    modello, versione = sistema.split("_", 1)
    return modello, versione


def tutti():
    return [nome(m, v) for m in MODELLI for v in VERSIONI]


def semi():
    from hvdc.finetune.train import SEMI_EXTRA

    return (SEED, *SEMI_EXTRA)


def percorso(fold, sistema, seme):
    return FINALE / fold / f"{sistema}_s{seme}.json"


def _dev_salvate(sistema, seme):
    """Le predizioni sul dev gia' salvate dai run, se ci sono."""
    modello, versione = scomponi(sistema)
    if versione in ("v2", "v2_base"):
        from hvdc.selftrain import v2

        # la quantita' di silver scelta sul dev, la stessa con e senza TAPT
        return v2.predizioni(modello, seme, v2.taglia_scelta(modello), versione == "v2")
    cond = versione.split("_")[1]
    if seme == SEED:
        return RESULTS / "finetune" / "predizioni" / f"{modello}_{cond}.json"
    return RESULTS / "finetune" / "semi" / f"predizioni_{modello}_{cond}_s{seme}.json"


def trova(fold, sistema, seme):
    """Il file delle predizioni di un run su un fold, o None se non esiste."""
    p = percorso(fold, sistema, seme)
    if p.exists():
        return p
    if fold == "dev":
        q = _dev_salvate(sistema, seme)
        if q.exists():
            return q
    return None


def carica(file):
    """{dream_id: codici} dal formato dei run: [{dream_id, codici, ...}]."""
    return {p["dream_id"]: p["codici"] for p in json.loads(file.read_text(encoding="utf-8"))}


def disponibili(fold):
    """{sistema: {seme: file}} per i sistemi fine-tunati che hanno predizioni."""
    out = {}
    for s in tutti():
        file = {x: f for x in semi() if (f := trova(fold, s, x)) is not None}
        if file:
            out[s] = file
    return out
