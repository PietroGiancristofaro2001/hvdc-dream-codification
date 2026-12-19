"""L'immagine riproduce i run del venv?

    python hpc/valida_container.py gemma3            # nel venv
    apptainer exec ... python hpc/valida_container.py gemma3   # nell'immagine

Sul checkpoint scelto alla Sessione 13 (condizione col TAPT), due misure:

- la loss teacher-forced, sogno per sogno, sui primi `N_PERDITA` sogni del dev:
  un passo in avanti senza campionamento, quindi a parita' di librerie e di
  scheda dovrebbe coincidere fino all'ultima cifra. E' il confronto stretto;
- la Macro F1 della generazione libera sul dev intero, come la misura il run.
  Qui la coincidenza esatta non e' attesa nemmeno fra due passi nel venv: la
  generazione dallo stesso checkpoint varia fino a 0,004 (knowledge_base,
  limitazioni). E' la soglia del confronto largo.

Stampa una riga JSON, con l'interprete e le versioni: dice da se' dove ha girato.
"""

import hashlib
import json
import sys

N_PERDITA = 32


def main(chiave):
    import bitsandbytes
    import peft
    import torch
    import transformers
    from peft import PeftModel

    from hvdc.finetune import data as D
    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera, quanti_non_parsati, valuta
    from hvdc.paths import RESULTS
    from hvdc.tapt.data import inizio_decoder

    m = json.loads((RESULTS / "finetune" / "dev_metrics.json").read_text(encoding="utf-8"))
    m = m[f"{chiave}_tapt"]
    modello, tok = T.carica(chiave, da_tapt=True)
    modello = PeftModel.from_pretrained(
        modello, T.percorso(chiave, True, m["lr"], m["r"], m["epoca"]))
    modello.eval()
    dev = T.carica_fold("dev")

    esempi = D.costruisci_tutti(dev.head(N_PERDITA), tok)
    pad = tok.pad_token_id or 0
    seq2seq = T.e_seq2seq(chiave)
    inizio = inizio_decoder(tok, modello.config) if seq2seq else None
    perdite = []
    with torch.no_grad():
        for e in esempi:   # uno alla volta: niente padding che dipenda dal lotto
            lotto = (D.collaziona_seq2seq([e], pad, inizio) if seq2seq
                     else D.collaziona_causale([e], pad))
            lotto = {k: v.to("cuda") for k, v in lotto.items()}
            perdite.append(float(modello(**lotto).loss))

    esiti = genera(modello, tok, dev.to_dict("records"), vincolato=False, device="cuda")
    ev = valuta(esiti, dev.set_index("dream_id"))
    testi = hashlib.sha256(json.dumps([str(x) for x in esiti]).encode()).hexdigest()[:16]
    print(json.dumps({
        "modello": chiave, "python": sys.executable,
        "versioni": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__,
                     "bitsandbytes": bitsandbytes.__version__},
        "scheda": T.scheda(), "checkpoint": f"lr {m['lr']:g} r {m['r']} epoca {m['epoca']}",
        "perdite": perdite,
        "macro_f1_dev": ev.macro_f1, "non_parsati": quanti_non_parsati(esiti),
        "impronta_uscite": testi,
        "registrata": m["macro_f1_dev"], "rigenerata_nel_venv": m["vincolo"]["libero"]["macro_f1"],
    }))


def confronta(righe):
    """Venv contro immagine, modello per modello, dal file JSONL del job."""
    per = {}
    for r in righe:
        per.setdefault(r["modello"], {})["sif" if "/usr/" in r["python"] else "venv"] = r
    for k, d in per.items():
        if set(d) != {"venv", "sif"}:
            print(f"{k}: manca una delle due misure {sorted(d)}")
            continue
        a, b = d["venv"], d["sif"]
        dp = max(abs(x - y) for x, y in zip(a["perdite"], b["perdite"]))
        df = b["macro_f1_dev"] - a["macro_f1_dev"]
        print(f"{k}: versioni uguali {a['versioni'] == b['versioni']}; loss max |diff| "
              f"{dp:.2e}; Macro F1 venv {a['macro_f1_dev']:.4f}, immagine "
              f"{b['macro_f1_dev']:.4f} ({df:+.4f}, soglia 0.004); uscite identiche "
              f"{a['impronta_uscite'] == b['impronta_uscite']}; registrata {a['registrata']:.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "confronta":
        confronta(json.loads(x) for x in open(sys.argv[2], encoding="utf-8") if x.strip())
    else:
        main(sys.argv[1])
