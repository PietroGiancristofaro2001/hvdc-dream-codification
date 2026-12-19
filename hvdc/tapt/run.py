"""La Sessione 12 di un modello, dall'inizio alla fusione.

    python -m hvdc.tapt.run --model gemma3 --lr 1e-4    # un punto della griglia
    python -m hvdc.tapt.run --model gemma3 --scegli     # scelta fra i punti, e fusione
    python -m hvdc.tapt.run --model gemma3              # 2e-4, poi la scelta
    python -m hvdc.tapt.run --model gemma3 --prova      # in piccolo

La sequenza e' quella fissata alla Sessione 12:

1. per ogni learning rate della griglia (`train.LR_GRIGLIA`): misura "prima"
   (l'epoca 0), fino a cinque epoche misurate sull'hold-out, piu' tre punti
   dentro la prima; la storia, con le perdite per sogno, va in `results/tapt/`;
2. scelta del candidato migliore fra **tutti** i learning rate e tutte le
   epoche, con la stessa regola per i tre modelli;
3. registrazione in `results/tapt/perplexity.json`, con scheda e seme, le curve
   e il delta prima/dopo con un intervallo bootstrap che rifa' la scelta di
   learning rate ed epoca in ogni ricampionamento (`perplexity.delta_bootstrap`);
4. fusione dell'adapter scelto nei pesi base, da cui partira' il fine-tuning.

I passi 1 girano in job separati e in parallelo; il 2-4 in un job che parte
dopo tutti (`--scegli`). Rilanciato dopo un'interruzione, un run riparte
dall'ultima epoca completa.

`--prova` usa pochi sogni, due epoche e una cartella a parte, e non registra
ne' fonde: serve a vedere il ciclo intero girare sulla scheda vera prima delle
ore di calcolo.
"""

import argparse
import gc
import json

from hvdc.paths import CHECKPOINTS, TAPT_PERPLEXITY
from hvdc.tapt import train as T
from hvdc.tapt.perplexity import delta_bootstrap, salva
from hvdc.tapt.report import carica_storie, etichetta, percorso_storia
from hvdc.tapt.smoke import MODELLI


def gia_fuso(chiave, epoca, lr):
    origine = T.percorso_fuso(chiave) / "origine.json"
    if not origine.exists():
        return False
    o = json.loads(origine.read_text(encoding="utf-8"))
    # le fusioni di prima della griglia non scrivevano il learning rate: erano
    # tutte a quello di partenza
    return o.get("epoca") == epoca and (o.get("lr") or T.LR) == lr


def addestra(chiave, lr=T.LR, epoche=T.EPOCHE_MAX, batch=4):
    """Un punto della griglia: addestra e salva la storia, senza scegliere."""
    # la regola di estensione vale per ogni run vero, di ogni modello
    esito = T.addestra(chiave, epoche=epoche, batch=batch, lr=lr, riprendi=True,
                       estendi=True)
    # accanto ai risultati: accanto ai checkpoint resterebbe sul cluster, e
    # scelta e report ne hanno bisogno
    salva(percorso_storia(chiave, lr), esito["storia"])
    print(f"\n{chiave} lr {lr:g}: storia in {percorso_storia(chiave, lr)}")
    return esito


def candidati(storie):
    """Un "prima" solo e le voci di tutti i run, ciascuna col suo candidato.

    Il "prima" e' lo stesso modello per ogni learning rate -- l'adapter appena
    agganciato e' nullo -- quindi se ne tiene uno, quello del run di partenza.
    """
    base = storie[T.LR] if T.LR in storie else storie[min(storie)]
    voci = [next(v for v in base if v["epoca"] == 0)]
    for lr, storia in sorted(storie.items(), reverse=True):
        voci += [{**v, "lr": lr, "candidato": etichetta(lr, v["epoca"])}
                 for v in storia if v["epoca"] != 0]
    return voci


def seleziona(chiave, storie, scheda_registrata=None):
    """La scelta fra learning rate ed epoche, e le misure da registrare."""
    schede = {v.get("scheda") or scheda_registrata
              for s in storie.values() for v in s}
    if len(schede) != 1:
        raise RuntimeError(f"{chiave}: run su schede diverse {schede}. La regola "
                           "dello stesso hardware fra modelli vale anche fra i "
                           "punti della griglia")
    voci = candidati(storie)
    delta = delta_bootstrap(voci)
    scelta = min((v for v in voci if v["epoca"] != 0),
                 key=lambda v: v["holdout"]["perplessita"])
    assert scelta["candidato"] == delta["epoca_scelta"]
    senza_dettaglio = lambda h: {k: v for k, v in h.items() if k != "per_sogno"}
    misure = {
        "obiettivo": voci[0]["holdout"]["obiettivo"],
        "prima": senza_dettaglio(voci[0]["holdout"]),
        "dopo": senza_dettaglio(scelta["holdout"]),
        "lr": scelta["lr"],
        "epoca_migliore": scelta["epoca"],
        "griglia": sorted(storie, reverse=True),
        # l'intervallo rifa' la scelta di learning rate ed epoca in ogni
        # ricampionamento
        "delta": delta,
        "curve": {f"{lr:g}": [{"epoca": v["epoca"], "perdita": v["perdita"],
                               "secondi": v["secondi"],
                               "perplessita": v["holdout"]["perplessita"]}
                              for v in s]
                  for lr, s in sorted(storie.items(), reverse=True)},
        "limite": None,
    }
    return misure, schede.pop()


def scegli(chiave):
    """Sceglie fra tutti i run del modello, registra e fonde il vincitore."""
    storie = carica_storie(chiave)
    if not storie:
        raise RuntimeError(f"{chiave}: nessun run in results/tapt, niente da scegliere")
    mancanti = [lr for lr in T.LR_GRIGLIA if lr not in storie]
    if mancanti:
        print(f"ATTENZIONE {chiave}: mancano i run a {mancanti}; la scelta e' "
              "fra quelli presenti")
    registrata = None
    if TAPT_PERPLEXITY.exists():
        registrata = json.loads(TAPT_PERPLEXITY.read_text(encoding="utf-8")) \
            .get(chiave, {}).get("scheda")
    misure, scheda = seleziona(chiave, storie, registrata)
    T.registra(chiave, misure, scheda_run=scheda)
    d = misure["delta"]
    print(f"\n{chiave}: perplessita' hold-out ({misure['obiettivo']}) "
          f"{misure['prima']['perplessita']:.3f} prima, "
          f"{misure['dopo']['perplessita']:.3f} con lr {misure['lr']:g} all'epoca "
          f"{misure['epoca_migliore']:g}; delta {d['delta_relativo']:+.1%} "
          f"[{d['ic_basso']:+.1%}, {d['ic_alto']:+.1%}] al 95 %, scelta di "
          f"learning rate ed epoca rifatta in ogni ricampionamento")
    if misure["epoca_migliore"] >= T.EPOCHE_TETTO:
        print(f"ATTENZIONE {chiave}: il minimo e' al tetto di {T.EPOCHE_TETTO} "
              "epoche, ancora in discesa: va dichiarato irrisolto")
    if misure["lr"] == min(T.LR_GRIGLIA):
        # regola fissata prima dei run: il bordo basso della griglia non e' una
        # risposta, e si estende per tutti e tre
        print(f"ATTENZIONE {chiave}: vince il learning rate piu' basso della "
              "griglia. La regola e' estenderla a meta' di quello per tutti e tre")

    # la fusione carica i pesi base non quantizzati: liberare prima la memoria
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    if gia_fuso(chiave, misure["epoca_migliore"], misure["lr"]):
        print(f"{chiave}: gia' fuso")
    else:
        T.fondi(chiave, misure["epoca_migliore"], lr=misure["lr"])
    return misure


def prova(chiave, batch=4):
    esito = T.addestra(chiave, epoche=2, batch=batch, limite=32,
                       radice=CHECKPOINTS / f"{chiave}_tapt_prova", riprendi=False)
    # anche il bootstrap, perche' la prova eserciti tutto il percorso
    delta = delta_bootstrap(esito["storia"])
    print(f"\nprova {chiave}: epoca scelta {esito['epoca_migliore']}, "
          f"obiettivo {esito['obiettivo']}, delta {delta['delta_relativo']:+.1%} "
          f"[{delta['ic_basso']:+.1%}, {delta['ic_alto']:+.1%}]. "
          f"Numeri NON riportabili.")
    return esito


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=MODELLI)
    ap.add_argument("--prova", action="store_true",
                    help="pochi sogni, due epoche, cartella a parte, niente registrazione")
    ap.add_argument("--lr", type=float,
                    help="addestra solo questo punto della griglia, senza scegliere")
    ap.add_argument("--scegli", action="store_true",
                    help="sceglie fra i run gia' fatti, registra e fonde")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args(argv)
    if a.prova:
        prova(a.model, batch=a.batch)
    elif a.scegli:
        scegli(a.model)
    elif a.lr is not None:
        if a.lr not in T.LR_GRIGLIA:
            ap.error(f"--lr {a.lr:g} non e' nella griglia {T.LR_GRIGLIA}: un punto "
                     "fuori griglia darebbe a un modello un budget diverso dagli altri")
        addestra(a.model, lr=a.lr, batch=a.batch)
    else:
        addestra(a.model, batch=a.batch)
        scegli(a.model)


if __name__ == "__main__":
    main()
