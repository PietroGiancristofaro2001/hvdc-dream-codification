"""Quanto costa il vincolo in tempo, sui modelli addestrati (Sessione 17).

    python -m hvdc.finetune.latenza --models gemma3 t5gemma2 gemma4

La Sessione 8 aveva misurato 1,44x per token generato, sul modello base senza
adapter. Qui sul checkpoint scelto di ciascun modello, sugli stessi `N` sogni
del dev, tre modi:

- **libero, un sogno alla volta**: il confronto alla pari col vincolato, che
  outlines genera uno alla volta;
- **libero, a lotti di 8**: il modo in cui la pipeline genera davvero;
- **vincolato**.

Secondi per sogno e per token generato. Il primo sogno di ogni modo si scarta:
la prima chiamata paga compilazione e allocazioni. Scrive
`results/finetune/latenza.json`.
"""

import argparse
import json
import time

from hvdc.paths import RESULTS

N = 40
DESTINAZIONE = RESULTS / "finetune" / "latenza.json"


def misura(chiave):
    import torch
    from peft import PeftModel

    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera
    from hvdc.finetune.run import METRICHE

    m = json.loads(METRICHE.read_text(encoding="utf-8"))[f"{chiave}_tapt"]
    modello, tok = T.carica(chiave, da_tapt=True)
    modello = PeftModel.from_pretrained(
        modello, T.percorso(chiave, True, m["lr"], m["r"], m["epoca"]))
    modello.eval()
    righe = T.carica_fold("dev").head(N + 1).to_dict("records")

    out = {}
    for nome, vincolato, batch in (("libero_1", False, 1), ("libero_8", False, 8),
                                   ("vincolato", True, 1)):
        genera(modello, tok, righe[:1], vincolato=vincolato, batch=1, device="cuda")
        torch.cuda.synchronize()
        t = time.time()
        esiti = genera(modello, tok, righe[1:], vincolato=vincolato, batch=batch, device="cuda")
        torch.cuda.synchronize()
        secondi = time.time() - t
        token = sum(len(tok(g, add_special_tokens=False)["input_ids"]) for *_, g in esiti)
        out[nome] = {"secondi_per_sogno": secondi / N, "secondi_per_token": secondi / max(token, 1),
                     "token_per_sogno": token / N}
        print(f"  {chiave} {nome}: {secondi / N:.2f} s/sogno, {1000 * secondi / max(token, 1):.1f} ms/token")
    out["rapporto_per_token"] = (out["vincolato"]["secondi_per_token"]
                                 / out["libero_1"]["secondi_per_token"])
    out["scheda"] = T.scheda()
    del modello
    torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["gemma3", "t5gemma2", "gemma4"],
                    choices=("gemma3", "t5gemma2", "gemma4"))
    a = ap.parse_args(argv)
    tutto = json.loads(DESTINAZIONE.read_text(encoding="utf-8")) if DESTINAZIONE.exists() else {}
    for k in a.models:
        tutto[k] = misura(k)
        DESTINAZIONE.write_text(json.dumps(tutto, indent=2), encoding="utf-8")
        print(f"{k}: vincolato / libero per token {tutto[k]['rapporto_per_token']:.2f}x")


if __name__ == "__main__":
    main()
