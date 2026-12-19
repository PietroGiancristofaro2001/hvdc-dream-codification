"""Le regole della griglia B (Sessione 13), fissate il 2026-10-26 prima dei run.

Funzioni pure sulle storie dei run gia' fatti, cosi' le regole si provano
senza GPU e chi lancia i job non le reinterpreta a mano:

- **fase 1**: i learning rate di `LR_GRIGLIA` a r 16. Vince il piu' alto in
  Macro F1 su dev, all'epoca migliore del suo run;
- **bordo con soglia**: se vince un estremo dei learning rate provati e batte
  il vicino di almeno `SOGLIA`, si aggiunge un passo oltre -- il doppio o la
  meta' -- **per tutti i modelli della condizione**, perche' il budget resti
  uguale. Sotto la soglia la differenza e' dentro la risoluzione del dev, e ci
  si ferma: e' la lezione del TAPT, dove una regola senza soglia ha costretto a
  una deviazione dichiarata;
- **fase 2**: r 64 al learning rate migliore di ciascun modello. Vince solo se
  batte r 16 di almeno `SOGLIA`; a parita' vince r 16, il piu' semplice;
- **divergenza** (fissata il 2026-11-06, dopo i crolli di Gemma 4 nella v2): un
  run diverge se un'epoca valutata ha tutti i sogni del dev non parsati, fase
  silver compresa. Una configurazione con anche un solo run divergente, a
  qualunque seme e quantita' di silver, e' fuori, in tutte le condizioni: le due
  fasi si rileggono senza di lei, con le stesse regole. Conta come provata --
  non e' mancante, e oltre di lei non si allarga il bordo -- ma non puo' vincere.

Le condizioni sono tre, e la regola del bordo vale dentro ciascuna: `tapt`
(Sessione 13), `base` (l'ablazione, Sessione 14) e `v2` (il self-training,
Sessione 16, storie in `results/selftrain/griglia/`), tutte sui tre modelli.
"""

import re

from hvdc.finetune.train import LR_GRIGLIA, RANK_GRIGLIA, RESULTS, migliore

#: la risoluzione della Macro F1 sul dev: l'intervallo bootstrap e' circa
#: +-0,013, e una differenza piu' piccola di cosi' non si distingue dal rumore
SOGLIA = 0.01

MODELLI_PER_CONDIZIONE = {
    "tapt": ("gemma3", "t5gemma2", "gemma4"),
    # Gemma 4 aggiunto il 2026-10-28: prima non si ablava per risparmiare ore di
    # GPU a noleggio, ma sul cluster non costano, e senza di lui non si saprebbe
    # se il TAPT serve anche al modello piu' grande -- che e' il candidato di
    # RQ1. Stessa regola del bordo condivisa: gli altri due aspettano la sua
    # fase 1, come nella Sessione 13
    "base": ("gemma3", "t5gemma2", "gemma4"),
    # la v2 del self-training (Sessione 16): stessa griglia, deciso il 2026-10-29
    "v2": ("gemma3", "t5gemma2", "gemma4"),
}

_NOME = re.compile(r"storia_(?P<k>\w+?)_(?P<c>tapt|base|v2)_lr(?P<lr>[0-9.e+-]+)_r(?P<r>\d+)\.json$")


def carica_run(cartella=None):
    """{(chiave, condizione): {(lr, r): storia}} di tutti i run salvati."""
    import json

    cartella = cartella or RESULTS / "finetune"
    run = {}
    if not cartella.exists():
        return run
    for f in sorted(cartella.glob("storia_*.json")):
        m = _NOME.match(f.name)
        if not m:
            continue
        chiave = (m["k"], m["c"])
        run.setdefault(chiave, {})[(float(m["lr"]), int(m["r"]))] = json.loads(
            f.read_text(encoding="utf-8"))
    return run


#: i sogni del dev: un'epoca con tutti questi non parsati e' un modello crollato
N_DEV = 276

#: dove stanno le storie di ogni run di una condizione, griglia e semi, fase
#: silver compresa. La v2 senza TAPT conta per la v2: ne eredita la configurazione
CARTELLE_STORIE = {
    "tapt": ("finetune", "finetune/semi"),
    "base": ("finetune", "finetune/semi"),
    "v2": ("selftrain/griglia", "selftrain/griglia/fase1", "selftrain/semi",
           "selftrain/semi/fase1", "selftrain/senza_tapt", "selftrain/senza_tapt/fase1"),
}
_FILE_DELLA_CONDIZIONE = {"tapt": ("tapt",), "base": ("base",), "v2": ("v2", "v2base")}
_NOME_TUTTI = re.compile(
    r"storia_(?P<k>gemma3|gemma4|t5gemma2)_(?P<c>tapt|base|v2base|v2)(?:_\d+k)?"
    r"_lr(?P<lr>[0-9.e+-]+)_r(?P<r>\d+)(?:_s\d+)?\.json$")


def divergente(storia):
    """Almeno un'epoca valutata con tutti i sogni del dev non parsati."""
    return any(v.get("non_parsati") == N_DEV for v in storia)


def divergenti(condizione, radice=None):
    """{(chiave, lr, r)} delle configurazioni con almeno un run divergente, fra
    tutte le storie salvate della condizione: griglia, semi, fase silver."""
    import json

    radice = radice or RESULTS
    fuori = set()
    for sotto in CARTELLE_STORIE[condizione]:
        cartella = radice / sotto
        if not cartella.exists():
            continue
        for f in sorted(cartella.glob("storia_*.json")):
            m = _NOME_TUTTI.match(f.name)
            if not m or m["c"] not in _FILE_DELLA_CONDIZIONE[condizione]:
                continue
            if divergente(json.loads(f.read_text(encoding="utf-8"))):
                fuori.add((m["k"], float(m["lr"]), int(m["r"])))
    return fuori


def _esclusi(run, condizione, fuori):
    """Le configurazioni fuori: quelle date, piu' i run di griglia divergenti."""
    return set(fuori or ()) | {(k, lr, r) for (k, c), s in run.items() if c == condizione
                               for (lr, r), storia in s.items() if divergente(storia)}


def punteggio(storia):
    """La Macro F1 su dev all'epoca migliore del run."""
    e = migliore(storia)
    return next(v["macro_f1_dev"] for v in storia if v["epoca"] == e)


def fase1(run, condizione, fuori=None):
    """Lo stato della fase 1 per una condizione.

    `run`: quello di `carica_run`; `fuori`: le configurazioni divergenti nei semi
    (`divergenti`), a cui si aggiungono da sole quelle divergenti nella griglia.
    Restituisce un dict con:
    - `mancanti`: {modello: [lr]} della griglia non ancora girati a r 16;
    - `da_aggiungere`: i learning rate oltre il bordo che la regola richiede,
      per tutti i modelli della condizione;
    - `migliore`: {modello: lr} -- definitivo solo se le due liste sono vuote.
    """
    r0 = RANK_GRIGLIA[0]
    modelli = MODELLI_PER_CONDIZIONE[condizione]
    esclusi = _esclusi(run, condizione, fuori)
    # provati contano per il budget e per il bordo; solo i punti possono vincere
    provati = {k: {lr for (lr, r) in run.get((k, condizione), {}) if r == r0}
               for k in modelli}
    punti = {k: {lr: punteggio(s) for (lr, r), s in run.get((k, condizione), {}).items()
                 if r == r0 and (k, lr, r) not in esclusi}
             for k in modelli}
    mancanti = {k: [lr for lr in LR_GRIGLIA if lr not in provati[k]] for k in modelli}
    mancanti = {k: v for k, v in mancanti.items() if v}
    migliori = {k: max(p, key=p.get) for k, p in punti.items() if p}
    # un passo oltre il bordo gia' richiesto e non ancora girato da tutti: prima
    # si pareggiano i modelli, poi si guarda di nuovo il bordo
    insiemi = list(provati.values())
    unione = set().union(*insiemi)
    da_aggiungere = {lr for lr in unione if any(lr not in s for s in insiemi)}
    if not mancanti and not da_aggiungere:
        for k, p in punti.items():
            # il bordo e' quello dei learning rate provati: un vincitore con un
            # vicino divergente non e' al bordo, perche' oltre si e' gia' provato
            lrs = sorted(provati[k])
            best = migliori.get(k)
            if best is None or len(lrs) < 2 or best not in (lrs[0], lrs[-1]):
                continue
            vicino = lrs[1] if best == lrs[0] else lrs[-2]
            if vicino in p and p[best] - p[vicino] >= SOGLIA:
                # oltre il bordo comune a tutti: un modello solo che allarga la
                # sua griglia avrebbe un budget diverso dagli altri
                tutti = sorted({lr for q in provati.values() for lr in q})
                da_aggiungere.add(tutti[0] / 2 if best == lrs[0] else tutti[-1] * 2)
    return {"mancanti": mancanti, "da_aggiungere": sorted(da_aggiungere),
            "migliore": migliori}


def fase2(run, chiave, condizione, lr, fuori=None):
    """r 64 contro r 16 allo stesso learning rate. None se r 64 manca, r 16 se
    r 64 diverge."""
    r0, r1 = RANK_GRIGLIA
    storie = run.get((chiave, condizione), {})
    if (lr, r1) not in storie:
        return None
    if (chiave, lr, r1) in _esclusi(run, condizione, fuori):
        return r0
    base, alto = punteggio(storie[(lr, r0)]), punteggio(storie[(lr, r1)])
    return r1 if alto - base >= SOGLIA else r0


def prossimo_passo(run, chiave, condizione, fuori=None):
    """Cosa fare dopo per un modello: ("attendi", motivo), ("addestra", lr, r)
    o ("scegli", lr, r). `fuori` come in `fase1`."""
    r0, r1 = RANK_GRIGLIA
    f1 = fase1(run, condizione, fuori)
    if f1["mancanti"]:
        return ("attendi", f"fase 1 incompleta: {f1['mancanti']}")
    storie = run.get((chiave, condizione), {})
    for lr in f1["da_aggiungere"]:
        if (lr, r0) not in storie:
            return ("addestra", lr, r0)
    if f1["da_aggiungere"]:
        return ("attendi", f"gli altri modelli devono ancora girare {f1['da_aggiungere']}")
    if chiave not in f1["migliore"]:
        return ("attendi", f"{chiave} {condizione}: divergono tutte le configurazioni")
    lr = f1["migliore"][chiave]
    r = fase2(run, chiave, condizione, lr, fuori)
    if r is None:
        return ("addestra", lr, r1)
    return ("scegli", lr, r)


def ammessi(run, condizione):
    """I learning rate che un run puo' usare: la griglia, piu' cio' che la regola
    del bordo ha aggiunto. Un valore fuori da qui darebbe a un modello un budget
    diverso dagli altri."""
    return set(LR_GRIGLIA) | set(fase1(run, condizione)["da_aggiungere"]) | {
        lr for (k, c), s in run.items() if c == condizione for (lr, _) in s}


def main():
    """Lo stato delle tre griglie: il passo di ogni modello e le configurazioni
    fuori per divergenza. Solo lettura: e' il controllo in fondo a una catena."""
    cartelle = {"tapt": None, "base": None, "v2": RESULTS / "selftrain" / "griglia"}
    for condizione, cartella in cartelle.items():
        run, fuori = carica_run(cartella), divergenti(condizione)
        for k in MODELLI_PER_CONDIZIONE[condizione]:
            print(f"{condizione} {k}: {prossimo_passo(run, k, condizione, fuori)}")
        print(f"{condizione}, fuori per divergenza: "
              + (", ".join(f"{k} {lr:g} r{r}" for k, lr, r in sorted(fuori)) or "nessuna"))


if __name__ == "__main__":
    main()
