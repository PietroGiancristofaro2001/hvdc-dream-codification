"""Prova meccanica del self-training sulla scheda vera (Sessioni 15-16).

    python -m hvdc.selftrain.smoke --models gemma3 t5gemma2 gemma4

I test unitari girano senza modelli: provano i conti, non che i conti tornino
sui tokenizer e sui modelli veri. Questo li prova in piccolo, prima dei job
lunghi. **Nessun numero prodotto qui e' riportabile**, e non si scrive in
`results/`: i checkpoint vanno in `checkpoints/<modello>_v2_smoke/`.

Cosa controlla:

1. il teacher carica dal checkpoint scelto;
2. la generazione greedy e quella campionata producono JSON leggibile;
3. **gli offset tornano**: il bersaglio riletto ha un token per offset piu'
   l'EOS, e ogni categoria con codici ha dei token suoi;
4. la log-probabilita' per categoria e' finita e non positiva;
5. **la loss pesata con i pesi a 1 e' la loss del modello**, sul lotto vero;
6. un'epoca della forma congiunta su 8 sogni di gold e 8 di silver;
7. le due fasi: la seconda parte esattamente dall'adapter della prima.
"""

import argparse
import math
import shutil
import sys

from hvdc.tapt.smoke import Esito, ambiente

MODELLI = ("gemma3", "t5gemma2", "gemma4")
N = 8


def prova(chiave):
    import json

    import pandas as pd
    import torch
    from peft import PeftModel

    from hvdc.config import CATEGORIES, MAX_OUTPUT_TOKENS
    from hvdc.finetune import data as D
    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera, quanti_non_parsati
    from hvdc.finetune.run import METRICHE
    from hvdc.paths import CHECKPOINTS
    from hvdc.prompt import target_json
    from hvdc.selftrain import pseudo as S
    from hvdc.tapt.data import inizio_decoder

    esiti = []
    m = json.loads(METRICHE.read_text(encoding="utf-8"))[f"{chiave}_tapt"]
    radice = CHECKPOINTS / f"{chiave}_v2_smoke"
    shutil.rmtree(radice, ignore_errors=True)

    c = Esito("il teacher carica dal checkpoint scelto")
    with c:
        modello, tok = T.carica(chiave, da_tapt=True)
        modello = PeftModel.from_pretrained(
            modello, T.percorso(chiave, True, m["lr"], m["r"], m["epoca"]))
        modello.eval()
        c.nota = f"lr {m['lr']:g} r {m['r']} epoca {m['epoca']}"
    esiti.append(c)
    if not c.ok:
        return esiti

    righe = S.righe_di("velocita")[:N]
    greedy = None
    c = Esito("greedy e campionata producono JSON leggibile")
    with c:
        greedy = genera(modello, tok, righe, device="cuda")
        torch.manual_seed(0)
        camp = genera(modello, tok, righe, device="cuda", temperatura=S.TEMPERATURA)
        acc = [S.accordo(g[1], [s[1]]) for g, s in zip(greedy, camp)]
        assert all(0 <= v <= 1 for a in acc for v in a.values())
        c.nota = (f"non parsati: greedy {quanti_non_parsati(greedy)}/{N}, "
                  f"campionata {quanti_non_parsati(camp)}/{N}")
    esiti.append(c)
    if not greedy:
        return esiti

    scritte = [{**r, **codici} for r, (_, codici, _, _) in zip(righe, greedy)]
    c = Esito("gli offset tornano col bersaglio")
    with c:
        for r in scritte:
            b = target_json(r)
            off = tok(b, add_special_tokens=False, truncation=True,
                      max_length=MAX_OUTPUT_TOKENS - 1,
                      return_offsets_mapping=True)["offset_mapping"]
            e = D.costruisci(r, tok)
            assert len(off) + 1 == len(e["bersaglio"]), (len(off), len(e["bersaglio"]))
            cat = D.categoria_dei_token(off, b)
            for k in CATEGORIES:
                if r[k]:
                    assert k in cat, f"{k} ha codici ma nessun token"
        c.nota = f"{len(scritte)} bersagli"
    esiti.append(c)

    c = Esito("log-probabilita' per categoria finita e non positiva")
    with c:
        lp = S.log_probabilita(modello, tok, chiave, scritte)
        medie = [S.medie_per_categoria(*x)[0] for x in lp]
        valori = [v for d in medie for v in d.values()]
        assert valori and all(math.isfinite(v) and v <= 1e-6 for v in valori)
        c.nota = f"media {sum(valori) / len(valori):.3f} su {len(valori)} categorie"
    esiti.append(c)

    c = Esito("loss pesata a 1 = loss del modello")
    with c:
        seq2seq = T.e_seq2seq(chiave)
        inizio = inizio_decoder(tok, modello.config) if seq2seq else None
        es = [D.costruisci(r, tok) for r in scritte[:4]]
        lotto = (D.collaziona_seq2seq(es, tok.pad_token_id or 0, inizio) if seq2seq
                 else D.collaziona_causale(es, tok.pad_token_id or 0))
        lotto = {k: v.to("cuda") for k, v in lotto.items()}
        with torch.no_grad():
            out = modello(**lotto)
            pesi = (lotto["labels"] != D.IGNORA).float()
            nostra = D.perdita_pesata(out.logits, lotto["labels"], pesi, seq2seq)
        diff = abs(float(nostra) - float(out.loss))
        assert diff < 1e-3 * max(1.0, float(out.loss)), (float(nostra), float(out.loss))
        c.nota = f"modello {float(out.loss):.5f}, nostra {float(nostra):.5f}"
    esiti.append(c)
    del modello
    torch.cuda.empty_cache()

    pesi = {k: v["peso"] for k, v in json.loads(
        (S.RISULTATI / f"pesi_{chiave}.json").read_text(encoding="utf-8")).items()}
    sil = pd.DataFrame([{"dream_id": r["dream_id"], "text": r["text"],
                         "is_9_category_only": False,
                         **{k: json.dumps(r[k]) for k in CATEGORIES},
                         "pesi": pesi, "fattore": 0.4} for r in scritte])
    gold, dev = T.carica_fold("train").head(N), T.carica_fold("dev").head(4)

    c = Esito("un'epoca della forma congiunta")
    with c:
        e = T.addestra(chiave, da_tapt=True, lr=m["lr"], r=m["r"], epoche=1,
                       radice=radice / "insieme", dati=(pd.concat([gold, sil], ignore_index=True), dev))
        v = e["storia"][-1]
        assert math.isfinite(v["perdita"])
        c.nota = f"perdita {v['perdita']:.4f}"
    esiti.append(c)

    c = Esito("due fasi: la seconda parte dall'adapter della prima")
    with c:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file

        from hvdc.tapt.train import carica, prepara_peft

        T.addestra(chiave, da_tapt=True, lr=m["lr"], r=m["r"], epoche=1,
                   radice=radice / "fase1", dati=(sil.assign(fattore=1.0), dev))
        file = radice / "fase1" / "epoca1" / "adapter_model.safetensors"
        # lo stesso caricamento che fa `addestra(inizia_da=...)`
        mm, _ = carica(chiave, da_tapt=True)
        mm, _ = prepara_peft(chiave, mm, r=m["r"], alpha=T.alpha_di(m["r"]))
        salvati = load_file(str(file))
        set_peft_model_state_dict(mm, salvati)
        ora = get_peft_model_state_dict(mm)
        assert set(ora) == set(salvati), "chiavi diverse fra adapter salvato e caricato"
        caricati = ora
        uguali = sum(torch.equal(ora[k].float().cpu(), salvati[k].float().cpu()) for k in salvati)
        assert uguali == len(caricati), f"{uguali}/{len(caricati)} tensori uguali"
        del mm
        torch.cuda.empty_cache()
        e = T.addestra(chiave, da_tapt=True, lr=m["lr"], r=m["r"], epoche=1,
                       radice=radice / "fase2", dati=(gold, dev),
                       inizia_da=radice / "fase1" / "epoca1")
        c.nota = f"{len(caricati)} tensori ricaricati, fase 2 perdita {e['storia'][-1]['perdita']:.4f}"
    esiti.append(c)
    shutil.rmtree(radice, ignore_errors=True)
    return esiti


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(MODELLI), choices=MODELLI)
    a = ap.parse_args(argv)
    for k, v in ambiente().items():
        print(f"{k}: {v}")
    falliti = 0
    for k in a.models:
        print(f"\n=== {k} ===")
        falliti += sum(not e.ok for e in prova(k))
    print(f"\n{'tutto ok' if not falliti else f'{falliti} controlli falliti'}")
    sys.exit(1 if falliti else 0)


if __name__ == "__main__":
    main()
