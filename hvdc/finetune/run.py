"""La Sessione 13 (e la 14) di un modello, un passo della griglia B per job.

    python -m hvdc.finetune.run --model gemma3 --lr 1e-4               # fase 1
    python -m hvdc.finetune.run --model gemma3 --prosegui              # il passo dopo
    python -m hvdc.finetune.run --model gemma3 --senza-tapt --lr 1e-4  # ablazione
    python -m hvdc.finetune.run --model gemma3 --seme 1000             # un altro seme
    python -m hvdc.finetune.run --model gemma3 --fold 0                # cross-validation

I run della fase 1 girano in parallelo. `--prosegui` legge i run gia' fatti e fa
cio' che le regole di `hvdc.finetune.griglia` chiedono per quel modello: un
passo oltre il bordo, oppure r 64 al learning rate migliore, oppure la scelta
finale -- registrata in `results/finetune/dev_metrics.json` col confronto fra
decodifica libera e vincolata. Se non c'e' niente da fare lo dice ed esce prima
di caricare un modello, quindi lo si puo' accodare piu' volte senza danno.

`--seme` riaddestra la configurazione gia' scelta con un altro dei semi di
`SEMI_EXTRA`: stessa procedura, epoca compresa scelta sul dev, storia in
`results/finetune/semi/`.

Ogni run riparte dall'ultima epoca completa se il job si ferma alle 24 ore.
"""

import argparse
import json

from hvdc.finetune import griglia as G
from hvdc.finetune import train as T
from hvdc.paths import RESULTS
from hvdc.tapt.perplexity import salva

MODELLI = ("gemma3", "t5gemma2", "gemma4")
METRICHE = RESULTS / "finetune" / "dev_metrics.json"


def chiave_risultato(chiave, da_tapt):
    return f"{chiave}_{T.condizione(da_tapt)}"


def addestra(chiave, da_tapt, lr, r):
    esito = T.addestra(chiave, da_tapt=da_tapt, lr=lr, r=r, riprendi=True, estendi=True)
    salva(T.percorso_storia(chiave, da_tapt, lr, r), esito["storia"])
    print(f"\n{chiave} {T.condizione(da_tapt)} lr {lr:g} r {r}: epoca migliore "
          f"{esito['epoca_migliore']}, storia in {T.percorso_storia(chiave, da_tapt, lr, r)}")
    return esito


def ripeti(chiave, da_tapt, seme):
    """La configurazione scelta, riaddestrata con un altro seme."""
    m = (json.loads(METRICHE.read_text(encoding="utf-8")).get(chiave_risultato(chiave, da_tapt))
         if METRICHE.exists() else None)
    if not m or "vincolo" not in m:
        raise SystemExit(f"{chiave} {T.condizione(da_tapt)}: nessuna configurazione "
                         "scelta ancora, prima va chiusa la griglia")
    lr, r = m["lr"], m["r"]
    esito = T.addestra(chiave, da_tapt=da_tapt, lr=lr, r=r, riprendi=True,
                       estendi=True, seme=seme)
    destinazione = T.percorso_storia(chiave, da_tapt, lr, r, seme=seme)
    salva(destinazione, esito["storia"])
    print(f"\n{chiave} {T.condizione(da_tapt)} lr {lr:g} r {r} seme {seme}: epoca "
          f"migliore {esito['epoca_migliore']}, storia in {destinazione}")
    return esito


def prova(chiave, da_tapt):
    """Il ciclo intero in piccolo sulla scheda vera: 32 sogni di train, due
    epoche, una cartella a parte, niente storia nei risultati. Il dev resta
    intero, perche' il suo costo -- la generazione a ogni epoca -- e' proprio il
    numero che serve per stimare le ore della griglia."""
    from hvdc.paths import CHECKPOINTS

    esito = T.addestra(chiave, da_tapt=da_tapt, epoche=2, limite=32,
                       radice=CHECKPOINTS / f"{chiave}_v1_prova", riprendi=False)
    for v in esito["storia"]:
        print(f"prova {chiave}: epoca {v['epoca']}, {v['minuti_train']} min di train, "
              f"{v['minuti'] - v['minuti_train']:.1f} min di generazione sul dev intero")
    print("Numeri NON riportabili: 32 sogni di train.")
    return esito


def gia_scelto(chiave, da_tapt, lr, r):
    if not METRICHE.exists():
        return False
    m = json.loads(METRICHE.read_text(encoding="utf-8")).get(chiave_risultato(chiave, da_tapt))
    return bool(m) and m.get("lr") == lr and m.get("r") == r and "vincolo" in m


def scegli(chiave, da_tapt, lr, r, run):
    """Registra la configurazione scelta, e confronta libero e vincolato su di essa."""
    storia = run[(chiave, T.condizione(da_tapt))][(lr, r)]
    epoca = T.migliore(storia)
    voce = next(v for v in storia if v["epoca"] == epoca)
    schede = {v["scheda"] for s in run[(chiave, T.condizione(da_tapt))].values() for v in s}
    if len(schede) != 1:
        raise RuntimeError(f"{chiave}: run su schede diverse {schede}")
    vincolo = T.confronta_vincolo(chiave, epoca, da_tapt=da_tapt, lr=lr, r=r)
    misure = {
        "lr": lr, "r": r, "alpha": T.alpha_di(r), "epoca": epoca,
        "macro_f1_dev": voce["macro_f1_dev"], "micro_f1_dev": voce["micro_f1_dev"],
        "f1_per_categoria": voce["f1_per_categoria"],
        "non_parsati": voce["non_parsati"], "scheda": schede.pop(),
        # la griglia intera, cosi' la scelta si vede
        "griglia": {f"{x:g}/r{y}": G.punteggio(s)
                    for (x, y), s in sorted(run[(chiave, T.condizione(da_tapt))].items())},
        "vincolo": vincolo,
    }
    T.registra(chiave_risultato(chiave, da_tapt), misure)
    print(f"\n{chiave} {T.condizione(da_tapt)}: scelto lr {lr:g}, r {r}, epoca {epoca}, "
          f"Macro F1 dev {voce['macro_f1_dev']:.4f}; vincolato meno libero "
          f"{vincolo['delta_macro_f1']:+.4f}")
    return misure


def prosegui(chiave, da_tapt):
    run = G.carica_run()
    condizione = T.condizione(da_tapt)
    passo = G.prossimo_passo(run, chiave, condizione, G.divergenti(condizione))
    print(f"{chiave} {condizione}: {passo}")
    if passo[0] == "attendi":
        return passo
    _, lr, r = passo
    if passo[0] == "addestra":
        addestra(chiave, da_tapt, lr, r)
    elif gia_scelto(chiave, da_tapt, lr, r):
        print(f"{chiave} {condizione}: gia' scelto e registrato, niente da fare")
    else:
        scegli(chiave, da_tapt, lr, r, run)
    return passo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=MODELLI)
    ap.add_argument("--senza-tapt", action="store_true",
                    help="parte dal modello base: l'ablazione della Sessione 14")
    ap.add_argument("--lr", type=float, help="un run della fase 1 a questo learning rate")
    ap.add_argument("--rank", type=int, default=T.RANK_GRIGLIA[0], choices=T.RANK_GRIGLIA)
    ap.add_argument("--prosegui", action="store_true",
                    help="il passo successivo che le regole della griglia chiedono")
    ap.add_argument("--prova", action="store_true",
                    help="32 sogni, due epoche, dev intero: misura i tempi, non registra")
    ap.add_argument("--seme", type=int, choices=T.SEMI_EXTRA,
                    help="riaddestra la configurazione scelta con un altro seme")
    ap.add_argument("--fold", type=int, choices=range(5),
                    help="un fold della cross-validation su train + dev (hvdc.finetune.cv)")
    a = ap.parse_args(argv)
    da_tapt = not a.senza_tapt
    condizione = T.condizione(da_tapt)
    if a.model not in G.MODELLI_PER_CONDIZIONE[condizione]:
        ap.error(f"{a.model} non fa parte della condizione {condizione}")
    if a.prova:
        prova(a.model, da_tapt)
        return
    if a.prosegui:
        prosegui(a.model, da_tapt)
        return
    if a.seme is not None:
        ripeti(a.model, da_tapt, a.seme)
        return
    if a.fold is not None:
        if not da_tapt:
            ap.error("la cross-validation e' sulla condizione col TAPT")
        from hvdc.finetune import cv
        cv.esegui(a.model, a.fold)
        return
    if a.lr is None:
        ap.error("serve --lr oppure --prosegui")
    if a.lr not in G.ammessi(G.carica_run(), condizione):
        ap.error(f"--lr {a.lr:g} fuori dalla griglia {T.LR_GRIGLIA}: darebbe a un "
                 "modello un budget diverso dagli altri")
    addestra(a.model, da_tapt, a.lr, a.rank)


if __name__ == "__main__":
    main()
