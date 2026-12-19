"""Le pseudo-label del teacher, con la confidenza per categoria (Sessione 15).

    python -m hvdc.selftrain.pseudo --model gemma3 --insieme velocita --campioni 5
    python -m hvdc.selftrain.pseudo --model gemma3 --insieme dev --campioni 5
    python -m hvdc.selftrain.pseudo --model gemma3 --insieme pilota

Il teacher e' la v1 seme 42 col TAPT, il checkpoint scelto sul dev
(`dev_metrics.json`); con `--senza-tapt`, la v1 seme 42 senza TAPT, per la v2 senza
TAPT (l'interazione fra i due, esplorativa: deciso il 2026-11-01). Per ogni sogno:

- **la codifica greedy**, che e' la pseudo-label;
- **la log-probabilita' media per categoria**: si rilegge la pseudo-label, nella
  forma esatta in cui lo studente la vedra' come bersaglio, e si media la
  log-probabilita' dei token di ciascuna categoria. Solo i token della
  risposta: col prompt, la confidenza misurerebbe quanto era prevedibile il
  sogno;
- con `--campioni k`, **l'accordo per categoria**: k codifiche campionate, e la
  quota di quelle in cui la categoria coincide con la greedy (self-consistency);
- validita' strutturale e HCS.

Gli insiemi: `velocita` (i primi 100 del campione, per misurare i tempi),
`dev` (276 sogni col loro scope, per verificare che la confidenza separi i
giusti dagli sbagliati), `pilota` (i 5.000), `estensione` (i 5.000 che li portano a
10.000, dal 2026-11-04). I sogni del silver si codificano
tutti con lo schema a 13: non hanno uno scope di annotazione.

Si scrive un sogno per riga, a blocchi: un job interrotto riparte da dove era.
"""

import argparse
import json
import time
from collections import Counter

from hvdc.config import MAX_OUTPUT_TOKENS
# dove sta ogni categoria nel bersaglio: lo stesso calcolo che pesa la loss
from hvdc.finetune.data import categoria_dei_token, spans  # noqa: F401
from hvdc.paths import RESULTS
from hvdc.salvataggi import leggi_jsonl

RISULTATI = RESULTS / "selftrain"
BLOCCO = 32
#: fissata prima di misurare, uguale per i tre modelli
TEMPERATURA = 0.7
INSIEMI = ("velocita", "dev", "pilota", "estensione")


def _base(da_tapt):
    # col TAPT i nomi restano quelli di sempre: i file della Sessione 15 non cambiano
    return "" if da_tapt else "_base"


def percorso(chiave, insieme, da_tapt=True):
    return RISULTATI / f"pseudo_{chiave}{_base(da_tapt)}_{insieme}.jsonl"


def medie_per_categoria(logprob, categorie):
    somme, n = Counter(), Counter()
    for lp, c in zip(logprob, categorie):
        if c is not None:
            somme[c] += lp
            n[c] += 1
    return {c: somme[c] / n[c] for c in n}, dict(n)


def accordo(greedy, campioni):
    """Per categoria, la quota di campioni con gli stessi codici della greedy.

    Come multinsieme: i codici ripetuti sono istanze distinte.
    """
    if not campioni:
        return None
    return {c: sum(Counter(s.get(c) or []) == Counter(greedy.get(c) or [])
                   for s in campioni) / len(campioni) for c in greedy}


def struttura(codici):
    """Tutti i codici validi per la grammatica, e l'HCS (riferimenti validi, totali)."""
    from hvdc.eval.codes import parse
    from hvdc.eval.metrics import consistency

    validi = all(parse(c, x).valid for c, v in codici.items() for x in v)
    return validi, consistency(codici)


def log_probabilita(modello, tok, chiave, righe):
    """Per ogni riga (testo e codici), la log-probabilita' di ogni token del
    bersaglio e la sua categoria. Uno alla volta: niente padding da cui dipenda."""
    import torch

    from hvdc.finetune import data as D
    from hvdc.prompt import target_json
    from hvdc.tapt.data import inizio_decoder
    from hvdc.tapt.train import e_seq2seq

    seq2seq = e_seq2seq(chiave)
    inizio = inizio_decoder(tok, modello.config) if seq2seq else None
    pad = tok.pad_token_id or 0
    out = []
    for r in righe:
        e = D.costruisci(r, tok)
        bersaglio = target_json(r)
        offsets = tok(bersaglio, add_special_tokens=False, truncation=True,
                      max_length=MAX_OUTPUT_TOKENS - 1,
                      return_offsets_mapping=True)["offset_mapping"]
        lotto = (D.collaziona_seq2seq([e], pad, inizio) if seq2seq
                 else D.collaziona_causale([e], pad))
        etichette = lotto.pop("labels")[0]
        lotto = {k: v.to("cuda") for k, v in lotto.items()}
        with torch.no_grad():
            logits = modello(**lotto).logits[0].float()
        if seq2seq:
            pos = torch.arange(len(etichette))
            prev = pos
        else:   # il token t lo predice la posizione t - 1
            pos = torch.nonzero(etichette != D.IGNORA).squeeze(1)
            prev = pos - 1
        ids = etichette[pos].to(logits.device)
        lp = torch.log_softmax(logits[prev.to(logits.device)], dim=-1).gather(
            1, ids.unsqueeze(1)).squeeze(1).tolist()
        # l'ultimo token e' l'EOS, che non ha offset nel testo
        cat = categoria_dei_token(offsets, bersaglio) + [None] * (len(lp) - len(offsets))
        out.append((lp, cat))
    return out


def righe_di(insieme):
    import pandas as pd

    from hvdc.finetune.train import carica_fold
    from hvdc.paths import SILVER_CLEAN_CSV
    from hvdc.selftrain import campione

    if insieme == "dev":
        return carica_fold("dev").to_dict("records")
    ids = (campione.carica_estensione() if insieme == "estensione"
           else campione.carica(velocita=insieme == "velocita"))
    s = pd.read_csv(SILVER_CLEAN_CSV).set_index("dream_id").loc[ids].reset_index()
    return [{"dream_id": r.dream_id, "text": r.text, "is_9_category_only": False}
            for r in s.itertuples()]


def esegui(chiave, insieme, campioni=0, da_tapt=True):
    import torch
    from peft import PeftModel

    from hvdc.finetune import train as T
    from hvdc.finetune.generate import _pulisci_uscita, genera
    from hvdc.finetune.run import METRICHE

    m = json.loads(METRICHE.read_text(encoding="utf-8"))[f"{chiave}_{T.condizione(da_tapt)}"]
    destinazione = percorso(chiave, insieme, da_tapt)
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    # un job fermato a meta' di una riga la lascia rotta: si toglie, e il sogno si rifa'
    fatti = {r["dream_id"] for r in leggi_jsonl(destinazione)}
    righe = [r for r in righe_di(insieme) if r["dream_id"] not in fatti]
    print(f"{chiave} {insieme}: {len(fatti)} gia' fatti, {len(righe)} da fare")
    if not righe:
        return destinazione

    modello, tok = T.carica(chiave, da_tapt=da_tapt)
    modello = PeftModel.from_pretrained(
        modello, T.percorso(chiave, da_tapt, m["lr"], m["r"], m["epoca"]))
    modello.eval()
    tempi = Counter()
    for b in range(0, len(righe), BLOCCO):
        gruppo = righe[b:b + BLOCCO]
        t = time.time()
        esiti = genera(modello, tok, gruppo, device="cuda")
        tempi["greedy"] += time.time() - t
        t = time.time()
        scritte = [{**r, **{c: v for c, v in codici.items()}}
                   for r, (_, codici, _, _) in zip(gruppo, esiti)]
        lp = log_probabilita(modello, tok, chiave, scritte)
        tempi["punteggio"] += time.time() - t
        t = time.time()
        campionati = []
        for j in range(campioni):
            torch.manual_seed(T.SEED + j)
            campionati.append(genera(modello, tok, gruppo, device="cuda",
                                     temperatura=TEMPERATURA))
        tempi["campioni"] += time.time() - t
        with destinazione.open("a", encoding="utf-8") as f:
            for i, (dream_id, codici, is_9, grezzo) in enumerate(esiti):
                validi, (hv, ht) = struttura(codici)
                medie, n_tok = medie_per_categoria(*lp[i])
                f.write(json.dumps({
                    "dream_id": dream_id, "is_9": is_9, "codici": codici,
                    "parsato": _pulisci_uscita(grezzo) is not None,
                    "codici_validi": validi, "hcs": [hv, ht],
                    "logprob_cat": medie, "token_cat": n_tok,
                    "accordo_cat": accordo(codici, [c[i][1] for c in campionati]),
                    "campioni": campioni,
                }, ensure_ascii=False) + "\n")
        fatto = b + len(gruppo)
        print(f"  {fatto}/{len(righe)}: " + ", ".join(
            f"{k} {v / fatto:.2f} s/sogno" for k, v in tempi.items()), flush=True)

    tempo = {k: v / len(righe) for k, v in tempi.items()}
    (RISULTATI / f"tempi_{chiave}{_base(da_tapt)}_{insieme}.json").write_text(json.dumps({
        "secondi_per_sogno": tempo, "sogni": len(righe), "campioni": campioni,
        "scheda": T.scheda(), "checkpoint": f"lr {m['lr']:g} r {m['r']} epoca {m['epoca']}",
    }, indent=2), encoding="utf-8")
    return destinazione


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=("gemma3", "t5gemma2", "gemma4"))
    ap.add_argument("--insieme", required=True, choices=INSIEMI)
    ap.add_argument("--campioni", type=int, default=0,
                    help="codifiche campionate per la self-consistency (0: nessuna)")
    ap.add_argument("--senza-tapt", action="store_true",
                    help="il teacher e' la v1 senza TAPT: per la v2 senza TAPT")
    a = ap.parse_args(argv)
    print(f"scritto {esegui(a.model, a.insieme, a.campioni, da_tapt=not a.senza_tapt)}")


if __name__ == "__main__":
    main()
