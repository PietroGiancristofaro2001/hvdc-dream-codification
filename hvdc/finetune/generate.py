"""Generazione delle predizioni, libera o vincolata dalla grammatica.

Il vincolo non tocca l'addestramento: li' il modello impara per teacher forcing,
gli si da' il JSON vero e si misura quanto era sorpreso. Vive qui, in
generazione, dove serve.

**Come funziona.** Outlines costruisce dallo schema Pydantic un automa che sa,
a ogni passo, quali token possono legalmente venire dopo. Prima che il modello
scelga, i token che porterebbero l'automa in uno stato illegale vengono messi a
meno infinito. Il formato non puo' essere sbagliato perche' i token che lo
sbaglierebbero non sono selezionabili.

**Quello che garantisce, e quello che no.** Garantisce JSON che si parsa, solo
codici che esistono nella grammatica, e le chiavi giuste per lo scope. Non
garantisce che le risposte siano *piu' giuste*: un modello costretto a scegliere
fra codici validi puo' scegliere un codice valido e sbagliato dove libero
avrebbe prodotto spazzatura riconoscibile. [F3] e' il precedente che consiglia
prudenza -- un normalizzatore che convertiva *piu* codici ha ottenuto un
punteggio peggiore, perche' per soddisfare il formato inventava contenuto.

**Come lo usiamo** (deciso alla Sessione 13, dopo che la Sessione 8 aveva
stabilito la sola fattibilita'): generazione libera a ogni epoca per scegliere
il checkpoint, e **un confronto vincolato contro libero una volta sola**, sul
checkpoint scelto di ciascun modello. Tre confronti invece di quindici, e
rispondono alla domanda posta.
"""

import json

from hvdc.config import MAX_OUTPUT_TOKENS
from hvdc.finetune.schema import schema_for
from hvdc.prompt import campi_di, prompt_for


def e_encoder_decoder(modello):
    """Che cosa restituisce `generate`: dipende dall'architettura, non dalla misura."""
    cfg = getattr(modello, "config", None)
    return bool(getattr(cfg, "is_encoder_decoder", False))


def taglia_prompt(uscite, lunghezza_prompt, encoder_decoder):
    """Toglie il prompt dall'uscita generata, ma **solo dove c'e'**.

    Un decoder-only continua la sequenza che gli si da': `generate` restituisce
    prompt piu' risposta, e il prompt va tolto. Un encoder-decoder no -- il
    prompt sta nell'encoder, e `generate` restituisce la sola uscita del
    decoder, che il prompt non lo contiene mai.

    La versione precedente decideva confrontando le lunghezze: taglia se
    l'uscita e' piu' lunga dell'ingresso. Per i due Gemma e' sempre vero e
    funzionava; per T5Gemma 2 amputava i primi token di una risposta legittima
    ogni volta che il decoder superava la lunghezza dell'encoder. Lo smoke lo ha
    mostrato con un'uscita che cominciava a meta' frase, mentre il percorso
    vincolato -- che passa da outlines e non di qui -- restava pulito.

    Non e' un dettaglio di forma: tutte le predizioni dell'encoder-decoder
    sarebbero state corrotte, e RQ2 avrebbe confrontato un'architettura che
    sembra peggiore per una ragione che con l'architettura non c'entra.
    """
    if encoder_decoder:
        return list(uscite)
    return [u[lunghezza_prompt:] for u in uscite]


def _pulisci_uscita(testo):
    """Il primo oggetto JSON nel testo generato, se c'e'."""
    inizio = testo.find("{")
    if inizio < 0:
        return None
    profondita = 0
    for i, ch in enumerate(testo[inizio:], inizio):
        profondita += (ch == "{") - (ch == "}")
        if profondita == 0:
            try:
                return json.loads(testo[inizio:i + 1])
            except json.JSONDecodeError:
                return None
    return None


def normalizza(oggetto, is_9):
    """Un dizionario con esattamente i campi dello scope, liste di stringhe.

    Un'uscita non parsabile diventa tutte liste vuote, **non** viene scartata:
    scartarla toglierebbe il sogno dal denominatore e farebbe salire il
    punteggio per il motivo sbagliato. E' la stessa scelta della baseline.
    """
    campi = campi_di(is_9)
    if not isinstance(oggetto, dict):
        return {c: [] for c in campi}
    # solo le liste: un intero fermava il run (Gemma 3 a 2,5e-5, all'epoca 4),
    # e una stringa sola veniva iterata carattere per carattere, come se ogni
    # lettera fosse un codice predetto
    fuori = {c: [x for x in v if isinstance(x, str)] if isinstance(v := oggetto.get(c), list)
             else [] for c in campi}
    return fuori


def genera(modello, tokenizer, righe, vincolato=False, batch=8,
           max_new_tokens=MAX_OUTPUT_TOKENS, device=None, temperatura=None):
    """Predizioni per un insieme di sogni.

    Restituisce `[(dream_id, codici, is_9, grezzo)]`. Il grezzo serve a poter
    contare quante uscite non si sono parsate: senza quel numero, "il modello
    produce sempre JSON valido" resta un'impressione.

    `temperatura` campiona invece di scegliere il token piu' probabile: serve
    alla self-consistency della Sessione 15, mai alla valutazione.
    """
    import torch

    modello.eval()
    # un decoder-only a lotti vuole il padding a sinistra, o il primo token generato
    # esce dalla posizione di un pad. I tre Gemma lo hanno di default nella classe del
    # tokenizer (verificato il 2026-11-07, transformers 5.20); scritto qui, un cambio
    # di default della libreria non puo' cambiarlo in silenzio
    if not e_encoder_decoder(modello):
        tokenizer.padding_side = "left"
    esiti = []
    righe = list(righe)
    for i in range(0, len(righe), batch):
        gruppo = righe[i:i + batch]
        prompt = [prompt_for(r["text"], bool(r["is_9_category_only"]))
                  for r in gruppo]
        if vincolato:
            testi = _genera_vincolato(modello, tokenizer, gruppo, prompt,
                                      max_new_tokens)
        else:
            enc = tokenizer(prompt, return_tensors="pt", padding=True,
                            add_special_tokens=True)
            if device is not None:
                enc = {k: v.to(device) for k, v in enc.items()}
            # top_k e top_p espliciti: altrimenti valgono quelli della
            # generation_config di ciascun modello, diversi fra i tre
            campiona = ({"do_sample": True, "temperature": temperatura, "top_k": 0, "top_p": 1.0}
                        if temperatura else {"do_sample": False})
            with torch.no_grad():
                out = modello.generate(**enc, max_new_tokens=max_new_tokens,
                                       pad_token_id=tokenizer.pad_token_id,
                                       **campiona)
            tagliati = taglia_prompt(out, enc["input_ids"].shape[1],
                                     e_encoder_decoder(modello))
            testi = tokenizer.batch_decode(tagliati, skip_special_tokens=True)

        for r, grezzo in zip(gruppo, testi):
            is_9 = bool(r["is_9_category_only"])
            esiti.append((r["dream_id"], normalizza(_pulisci_uscita(grezzo), is_9),
                          is_9, grezzo))
    return esiti


def _genera_vincolato(modello, tokenizer, gruppo, prompt, max_new_tokens):
    """Un automa per scope, non per sogno.

    La compilazione dello schema costa, e gli schemi distinti sono due: si
    pagano una volta per esecuzione invece che 276 volte. La Sessione 8 aveva
    misurato l'overhead a 1,44x per token generato, e quello resta.
    """
    import outlines

    modello_outlines = outlines.from_transformers(modello, tokenizer)
    cache, testi = {}, []
    for r, p in zip(gruppo, prompt):
        is_9 = bool(r["is_9_category_only"])
        if is_9 not in cache:
            cache[is_9] = outlines.Generator(modello_outlines, schema_for(is_9))
        testi.append(cache[is_9](p, max_new_tokens=max_new_tokens))
    return testi


def valuta(esiti, gold):
    """Macro F1 e compagnia, riusando il valutatore condiviso.

    `gold` e' un DataFrame indicizzato per `dream_id`. Le metriche non vengono
    ricalcolate qui: sono le stesse di ogni altro sistema del progetto, ed e'
    il motivo per cui i numeri si possono confrontare.
    """
    from hvdc.eval.metrics import evaluate

    coppie = []
    for dream_id, pred, is_9, _ in esiti:
        riga = gold.loc[dream_id]
        vero = {c: json.loads(riga[c]) for c in campi_di(is_9)}
        coppie.append((vero, pred, is_9))
    return evaluate(coppie)


def quanti_non_parsati(esiti):
    """Quante uscite non contenevano un oggetto JSON leggibile."""
    return sum(1 for _, _, _, grezzo in esiti if _pulisci_uscita(grezzo) is None)
