"""Le predizioni di ogni run scelto su un fold (Sessione 18), sulla GPU.

    python -m hvdc.final.genera --fold dev --sistemi gemma3_v1_tapt
    python -m hvdc.final.genera --fold test            # solo con SBLOCCA_TEST

Per ogni sistema e ogni seme carica il checkpoint dell'epoca scelta sul dev da
quel run e genera in modo libero: la decodifica di riferimento per ogni sistema
da quando il vincolo ha abbassato la Macro F1 di tutti e tre ([F23]). Un run gia'
generato non si rigenera, quindi il job si puo' rilanciare dopo un'interruzione.
Un run chiesto che non si puo' generare ferma il job con un errore, dopo gli altri.
"""

import argparse
import json

from hvdc.final import SBLOCCA_TEST, SPLITS
from hvdc.final import sistemi as S
from hvdc.salvataggi import scrivi_json


def righe(fold):
    """Il fold dal gold. Il test passa da `SBLOCCA_TEST`, e da nient'altro."""
    import pandas as pd

    from hvdc.data.split import load_split
    from hvdc.paths import GOLD_CSV

    ids = set(load_split(fold, unlock_test=SBLOCCA_TEST) if fold == "test" else load_split(fold))
    gold = pd.read_csv(GOLD_CSV)
    return gold[gold.dream_id.isin(ids)].reset_index(drop=True)


def checkpoint(sistema, seme):
    """La cartella dell'epoca scelta sul dev da questo run, e se e' col TAPT."""
    from hvdc.config import SEED
    from hvdc.finetune import train as T
    from hvdc.finetune.run import METRICHE

    modello, versione = S.scomponi(sistema)
    if versione == "v2":
        from hvdc.selftrain import v2

        m = v2.configurazione(modello)   # la scelta della griglia B della v2
        t = v2.taglia_scelta(modello)    # e la quantita' di silver scelta sul dev
        if seme == SEED and t == v2.TAGLIA_PILOTA:
            epoca = m["epoca"]
        else:
            storia = v2.storia_seme(modello, m["lr"], m["r"], seme, t)
            epoca = T.migliore(json.loads(storia.read_text(encoding="utf-8")))
        return v2.radice(modello, m["forma"], m["lr"], m["r"], seme, taglia=t) / f"epoca{epoca}", True
    if versione == "v2_base":
        from hvdc.selftrain import v2

        # la configurazione e il silver della v2 col TAPT, senza una scelta sua
        m, t = v2.configurazione(modello), v2.taglia_scelta(modello)
        storia = v2.storia_senza_tapt(modello, m["lr"], m["r"], seme, t)
        epoca = T.migliore(json.loads(storia.read_text(encoding="utf-8")))
        return (v2.radice(modello, m["forma"], m["lr"], m["r"], seme, False, t) / f"epoca{epoca}",
                False)
    cond = versione.split("_")[1]
    da_tapt = cond == "tapt"
    m = json.loads(METRICHE.read_text(encoding="utf-8"))[f"{modello}_{cond}"]
    if seme == SEED:
        epoca = m["epoca"]
    else:
        storia = T.percorso_storia(modello, da_tapt, m["lr"], m["r"], seme=seme)
        epoca = T.migliore(json.loads(storia.read_text(encoding="utf-8")))
    return T.percorso(modello, da_tapt, m["lr"], m["r"], epoca, seme=seme), da_tapt


def percorso_vincolato(fold, sistema, seme):
    """Le predizioni vincolate, a parte: il confronto esplorativo col libero, mai un
    sistema della valutazione."""
    return S.FINALE / fold / "vincolato" / f"{sistema}_s{seme}.json"


def esegui(fold, quali, semi=None, vincolato=False):
    """`semi`: solo questi (di default tutti e cinque), per dividere un sistema fra
    piu' job; `vincolato`: la decodifica vincolata, scritta a parte."""
    import torch
    from peft import PeftModel

    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera, quanti_non_parsati

    dati = righe(fold).to_dict("records")
    mancanti = []
    for sistema in quali:
        modello = None
        for seme in semi or S.semi():
            destinazione = (percorso_vincolato if vincolato else S.percorso)(fold, sistema, seme)
            if destinazione.exists():
                continue
            # ogni sistema ha cinque semi: un run che non si trova e' un errore, non un
            # seme in meno. Saltarlo darebbe una media su quattro, senza dirlo
            try:
                cartella, da_tapt = checkpoint(sistema, seme)
            except (FileNotFoundError, KeyError, SystemExit) as e:
                mancanti.append(f"{sistema} seme {seme}: {e}")
                continue
            if not cartella.exists():
                mancanti.append(f"{sistema} seme {seme}: checkpoint assente {cartella}")
                continue
            base, tok = T.carica(S.scomponi(sistema)[0], da_tapt=da_tapt)
            modello = PeftModel.from_pretrained(base, cartella)
            modello.eval()
            esiti = genera(modello, tok, dati, vincolato=vincolato, device="cuda")
            # atomico: un file a meta' conterebbe come fatto e non si rigenererebbe mai
            scrivi_json(destinazione,
                        [{"dream_id": d, "codici": c, "is_9": n9, "grezzo": g}
                         for d, c, n9, g in esiti], ensure_ascii=False)
            print(f"{sistema} seme {seme} su {fold}{' vincolato' if vincolato else ''}: "
                  f"{len(esiti)} sogni, "
                  f"{quanti_non_parsati(esiti)} non parsati, da {cartella}")
            del modello, base
            torch.cuda.empty_cache()
    if mancanti:
        # dopo aver generato tutto il resto, e con un codice d'uscita che ferma la catena
        raise SystemExit("run non generabili:\n  " + "\n  ".join(mancanti))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True, choices=SPLITS)
    ap.add_argument("--sistemi", nargs="+", default=S.tutti(), choices=S.tutti())
    ap.add_argument("--semi", nargs="+", type=int, choices=S.semi(),
                    help="solo questi semi (di default tutti): un job per seme va piu' in fretta")
    ap.add_argument("--vincolato", action="store_true",
                    help="decodifica vincolata, in <fold>/vincolato/: il confronto esplorativo")
    a = ap.parse_args(argv)
    esegui(a.fold, a.sistemi, a.semi, a.vincolato)


if __name__ == "__main__":
    main()
