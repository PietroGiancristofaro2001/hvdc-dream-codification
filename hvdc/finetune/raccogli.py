"""Le predizioni sul dev dei checkpoint scelti, dai checkpoint ai risultati.

    python -m hvdc.finetune.raccogli      # sul cluster, dove stanno i checkpoint

I checkpoint restano sul cluster; il report gira ovunque e legge solo
`results/`. Per ogni configurazione scelta (`dev_metrics.json`) e per ogni seme
in piu' della stessa configurazione, copia le predizioni dell'epoca migliore:
sono cio' che serve per gli intervalli appaiati, e rigenerarle costerebbe
quanto la valutazione.
"""

import filecmp
import json
import re
import shutil

from hvdc.finetune import train as T
from hvdc.finetune.run import METRICHE
from hvdc.paths import RESULTS

PREDIZIONI = RESULTS / "finetune" / "predizioni"
SEMI = RESULTS / "finetune" / "semi"


def copia(sorgente, destinazione):
    """Copia se la destinazione manca **o e' diversa**. Prima copiava solo se mancava:
    quando la regola della divergenza ha cambiato la configurazione di Gemma 4 senza
    TAPT, le predizioni vecchie sarebbero rimaste al loro posto (2026-11-07)."""
    if not sorgente.exists():
        return False
    if destinazione.exists() and filecmp.cmp(sorgente, destinazione, shallow=False):
        return False
    shutil.copyfile(sorgente, destinazione)
    return True


def main():
    from hvdc.tapt.train import nome_lr

    metriche = json.loads(METRICHE.read_text(encoding="utf-8"))
    PREDIZIONI.mkdir(parents=True, exist_ok=True)
    for chiave_m, m in metriche.items():
        if "vincolo" not in m:
            continue
        k, cond = chiave_m.rsplit("_", 1)
        da_tapt = cond == "tapt"
        sorgente = T.percorso(k, da_tapt, m["lr"], m["r"], m["epoca"]) / "predizioni_dev.json"
        if copia(sorgente, PREDIZIONI / f"{chiave_m}.json"):
            print(f"{chiave_m}: epoca {m['epoca']}")
        # solo le storie della configurazione scelta: con un glob su tutte, l'epoca di
        # un seme di un'altra configurazione finiva sulla cartella di questa
        schema = f"storia_{k}_{cond}_{nome_lr(m['lr'])}_r{m['r']}_s*.json"
        for f in sorted(SEMI.glob(schema)) if SEMI.exists() else []:
            seme = int(re.search(r"_s(\d+)\.json$", f.name).group(1))
            e = T.migliore(json.loads(f.read_text(encoding="utf-8")))
            if e is None:
                continue
            sorgente = T.percorso(k, da_tapt, m["lr"], m["r"], e, seme=seme) / "predizioni_dev.json"
            if copia(sorgente, SEMI / f"predizioni_{k}_{cond}_s{seme}.json"):
                print(f"{chiave_m} seme {seme}: epoca {e}")


if __name__ == "__main__":
    main()
