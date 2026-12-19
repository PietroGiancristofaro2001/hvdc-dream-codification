"""Prova meccanica del fine-tuning, per il T4 gratuito di Kaggle.

    python -m hvdc.finetune.smoke --models gemma3
    python -m hvdc.finetune.smoke --models gemma3 --vincolato

Stessa disciplina della Sessione 12, che ha funzionato: il ciclo non e' mai
girato sulla macchina di sviluppo -- peft e bitsandbytes non ci sono
installabili -- e i modi in cui fallira' sono meccanici. Un T4 li mostra quanto
la scheda affittata, e le ore pagate servono al calcolo.

**Nessun numero prodotto qui e' riportabile**: pochi sogni, poche epoche, e il
throughput su T4 non e' trasferibile. Non si scrive in `results/`.

Parte dal modello **base**, non dai pesi col TAPT fuso: quelli esistono solo
dopo la Sessione 12, e il percorso di codice da provare e' lo stesso -- e' anche
la condizione dell'ablazione della Sessione 14.

Cosa controlla, dal piu' economico al piu' caro:

1. il modello carica e LoRA aggancia il solo ramo linguistico;
2. gli esempi si costruiscono, e **la maschera copre esattamente il prompt**;
3. un passo di addestramento gira, con gradienti che raggiungono gli adapter;
4. la generazione libera produce qualcosa di leggibile;
5. il valutatore accetta le predizioni e restituisce una Macro F1;
6. con `--vincolato`, l'automa di outlines si innesta e produce JSON valido.
"""

import argparse
import sys

from hvdc.config import MAX_INPUT_TOKENS
from hvdc.tapt.smoke import Esito, ambiente

MODELLI = ("gemma3", "t5gemma2", "gemma4")


def prova(chiave, sogni, batch, vincolato=False):
    import torch

    from hvdc.finetune import data as D
    from hvdc.finetune import train as T
    from hvdc.finetune.generate import genera, quanti_non_parsati, valuta
    from hvdc.tapt.data import inizio_decoder
    from hvdc.tapt.train import carica, e_seq2seq, prepara_peft

    esiti, modello, tok = [], None, None

    c = Esito("carica e aggancia LoRA al ramo linguistico")
    with c:
        modello, tok = carica(chiave, da_tapt=False)
        modello, rami = prepara_peft(chiave, modello, r=T.LORA_R, alpha=T.LORA_ALPHA)
        altre = sum(v for k, v in rami.items() if k != "linguaggio")
        c.nota = f"{rami['linguaggio']} moduli linguistici, {altre} altrove"
        if altre:
            raise AssertionError(f"{altre} adapter fuori dal ramo linguistico (F14)")
    esiti.append(c)
    if not c.ok:
        return esiti

    esempi = lotto = dev = None
    c = Esito("costruisce gli esempi e maschera esattamente il prompt")
    with c:
        train = T.carica_fold("train").head(sogni)
        dev = T.carica_fold("dev").head(sogni)
        esempi = D.costruisci_tutti(train, tok)
        pad = tok.pad_token_id or 0
        indici = D.lotti_per_uscita(esempi, batch)[0]
        gruppo = [esempi[i] for i in indici]
        if e_seq2seq(chiave):
            inizio = inizio_decoder(tok, getattr(modello, "config", None))
            lotto = D.collaziona_seq2seq(gruppo, pad, inizio)
        else:
            lotto = D.collaziona_causale(gruppo, pad)
            # il controllo che conta: la loss non deve toccare il prompt
            for riga, g in zip(lotto["labels"].tolist(), gruppo):
                n = len(g["prompt"])
                if riga[:n] != [D.IGNORA] * n:
                    raise AssertionError(
                        "la maschera non copre tutto il prompt: il modello "
                        "imparerebbe a riprodurre cio' che gli viene dato")
                if riga[n] == D.IGNORA:
                    raise AssertionError("la maschera invade il bersaglio")
        mascherate = int((lotto["labels"] == D.IGNORA).sum())
        c.nota = (f"{len(esempi)} esempi, lotto "
                  f"{tuple(lotto['input_ids'].shape)}, {mascherate} etichette ignorate")
        if max(len(e["prompt"]) for e in esempi) > MAX_INPUT_TOKENS + 1:
            raise AssertionError("un prompt sfora la finestra")
    esiti.append(c)
    if not c.ok:
        return esiti

    c = Esito("un passo di addestramento, perdita finita")
    with c:
        modello.train()
        x = {k: v.to(modello.device) for k, v in lotto.items()}
        perdita = modello(**x).loss
        if not torch.isfinite(perdita):
            raise AssertionError(f"perdita non finita: {perdita.item()}")
        perdita.backward()
        con_grad = [p for p in modello.parameters()
                    if p.requires_grad and p.grad is not None]
        if not con_grad:
            raise AssertionError("nessun gradiente sugli adapter")
        c.nota = f"perdita {perdita.item():.4f}, gradienti su {len(con_grad)} tensori"
    esiti.append(c)
    if not c.ok:
        return esiti

    generati = None
    c = Esito("genera in modo libero")
    with c:
        from hvdc.finetune.generate import e_encoder_decoder

        generati = genera(modello, tok, dev.to_dict("records"),
                          vincolato=False, batch=batch, device=modello.device)
        illeggibili = quanti_non_parsati(generati)
        # quale percorso di taglio si e' preso: e' l'informazione che mancava
        # quando l'uscita dell'encoder-decoder usciva amputata in testa
        via = "encoder-decoder" if e_encoder_decoder(modello) else "decoder-only"
        c.nota = f"{len(generati)} predizioni, {illeggibili} non parsate, via {via}"
    esiti.append(c)

    if generati:
        # "N non parsate" senza vedere cosa e' uscito e' un'impressione, non una
        # misura: da un modello quasi non addestrato ci si aspetta spazzatura, ma
        # *quale* spazzatura distingue un modello che non sa ancora rispondere da
        # un prompt o una maschera sbagliati.
        print("\n  primo output grezzo, troncato a 200 caratteri:")
        for _, _, _, grezzo in generati[:2]:
            print("    " + repr(grezzo[:200]))
        print()

    if generati:
        c = Esito("il valutatore accetta le predizioni")
        with c:
            ev = valuta(generati, dev.set_index("dream_id"))
            c.nota = (f"Macro F1 {ev.macro_f1:.4f} su {sogni} sogni "
                      "-- NON riportabile, e' un campione giocattolo")
        esiti.append(c)

    if vincolato:
        c = Esito("genera con il vincolo grammaticale")
        with c:
            v = genera(modello, tok, dev.to_dict("records"),
                       vincolato=True, batch=batch, device=modello.device)
            illeggibili = quanti_non_parsati(v)
            c.nota = f"{len(v)} predizioni, {illeggibili} non parsate"
            if illeggibili:
                raise AssertionError(
                    "il vincolo dovrebbe rendere impossibile un JSON illeggibile: "
                    "se ne escono, l'automa non e' innestato")
        esiti.append(c)

    return esiti


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m hvdc.finetune.smoke",
        description="Prova meccanica del fine-tuning. Nessun numero prodotto "
                    "qui e' riportabile.")
    ap.add_argument("--models", nargs="+", default=["gemma3"], choices=MODELLI)
    ap.add_argument("--sogni", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--vincolato", action="store_true",
                    help="prova anche il decoding vincolato (richiede outlines)")
    a = ap.parse_args(argv)

    print("Ambiente:")
    for k, v in ambiente().items():
        print(f"  {k:<18} {v}")
    print("\n  Campione giocattolo: i numeri di qui non vanno in alcun report.\n")

    ko = []
    for chiave in a.models:
        print(f"{'=' * 70}\n{chiave}\n{'=' * 70}")
        for e in prova(chiave, a.sogni, a.batch, a.vincolato):
            if not e.ok:
                ko.append((chiave, e.nome))

    print(f"\n{'=' * 70}")
    if ko:
        print(f"{len(ko)} controlli falliti:")
        for m, n in ko:
            print(f"  {m}: {n}")
    else:
        print("tutti i controlli superati")
    return 1 if ko else 0


if __name__ == "__main__":
    sys.exit(main())
