"""Come i sogni annotati arrivano al modello nel fine-tuning (Sessione 13).

Tre cose vivono qui, e nessuna delle tre fa rumore quando e' sbagliata.

**La maschera della loss.** Il modello deve imparare a produrre il JSON, non a
riprodurre il prompt. Senza maschera impara anche quello, e spende capacita' su
un testo che al momento della predizione gli viene dato. Il confine e' esatto:
`hvdc/prompt.py` chiude il prompt con `JSON:\\n`, e tutto cio' che sta prima --
quel marcatore compreso -- va a `IGNORA`.

**L'ordine dei batch.** Bucketing per lunghezza del **bersaglio**, non
dell'ingresso: i bersagli a 13 categorie sono in media 114 token contro i 67 di
quelli a 9 ([F16]), quindi un batch misto padda quasi al doppio il 47% del
corpus. Ordinando sull'uscita, i due scope si separano da soli e il
raggruppamento per scope esce gratis invece di essere un secondo criterio da
bilanciare col primo.

**Nessun curriculum.** Era previsto -- categorie frequenti, poi interazioni, poi
classi rare -- ed e' stato tolto alla Sessione 13, prima di scriverlo. Tre
ragioni: l'effetto atteso nel fine-tuning di un modello gia' pre-addestrato e'
di uno o due punti e sta dentro l'intervallo di confidenza del dev; "difficile"
non e' definito nei nostri dati, visto che un sogno contiene piu' categorie
insieme, quindi l'ordinamento sarebbe una scelta arbitraria nostra; e su 1.199
esempi visti cinque volte gli effetti d'ordine si lavano via. Sarebbe stata una
variabile in piu' senza modo di attribuirla.
"""

import re

from hvdc.config import CATEGORIES, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from hvdc.prompt import prompt_for, target_json

#: valore che le funzioni di perdita di torch ignorano
IGNORA = -100


_CHIAVE = re.compile(r'"(' + "|".join(CATEGORIES) + r')"\s*:')


def spans(testo):
    """(categoria, inizio, fine) dei valori di ogni campo nel JSON del bersaglio.

    Il valore va dalla fine di `"cat":` all'inizio del campo seguente; l'ultimo
    fino alla graffa di chiusura. Virgole e graffe fra un campo e l'altro
    finiscono nel campo che precede: sono la decisione di chiudere la lista.
    """
    trovati = list(_CHIAVE.finditer(testo))
    fine_oggetto = testo.rfind("}")
    out = []
    for i, m in enumerate(trovati):
        fine = trovati[i + 1].start() if i + 1 < len(trovati) else (
            fine_oggetto + 1 if fine_oggetto > m.end() else len(testo))
        out.append((m.group(1), m.end(), fine))
    return out


def categoria_dei_token(offsets, testo):
    """La categoria di ogni token del bersaglio, o None (chiavi, graffe, EOS).

    Un token appartiene al campo in cui comincia. `offsets` sono le coppie
    (inizio, fine) in caratteri del tokenizer.
    """
    s = spans(testo)
    out = []
    for a, _ in offsets:
        out.append(next((c for c, i, f in s if i <= a < f), None))
    return out


def costruisci(riga, tokenizer, max_input=MAX_INPUT_TOKENS,
               max_output=MAX_OUTPUT_TOKENS):
    """Un esempio: gli id del prompt, quelli del bersaglio, e dove si separano.

    Il troncamento e' su prompt e bersaglio separatamente, non sulla
    concatenazione: tagliare la coda di un esempio lungo toglierebbe la fine del
    JSON, cioe' insegnerebbe a fermarsi a meta'. Sul gold nessuno dei due sfora
    -- massimo 669 e 263 token contro 1024 e 384 -- ma il codice non deve
    dipendere da un fatto misurato altrove.
    """
    prompt = prompt_for(riga["text"], bool(riga["is_9_category_only"]))
    bersaglio = target_json(riga)

    id_prompt = tokenizer(prompt, add_special_tokens=False,
                          truncation=True, max_length=max_input)["input_ids"]
    id_bersaglio = tokenizer(bersaglio, add_special_tokens=False,
                             truncation=True, max_length=max_output - 1)["input_ids"]

    bos = getattr(tokenizer, "bos_token_id", None)
    eos = tokenizer.eos_token_id
    if bos is not None:
        id_prompt = [bos] + id_prompt
    # l'EOS non e' decorativo: senza, il modello non impara a fermarsi, ed e'
    # F12 spostata dai vincoli di decoding ai dati, dove nessun vincolo aiuta
    id_bersaglio = id_bersaglio + [eos]
    esempio = {"prompt": id_prompt, "bersaglio": id_bersaglio,
               "dream_id": riga["dream_id"],
               "is_9": bool(riga["is_9_category_only"])}
    pesi = riga.get("pesi")
    if isinstance(pesi, dict):
        esempio["pesi"] = pesi_dei_token(riga, tokenizer, bersaglio, pesi, max_output)
    return esempio


def pesi_dei_token(riga, tokenizer, bersaglio, pesi, max_output=MAX_OUTPUT_TOKENS):
    """Il peso di ogni token del bersaglio di un sogno del silver (Sessione 16).

    I token di una categoria pesano quanto il teacher merita fiducia su di
    essa (`hvdc.selftrain.pesi`); chiavi, graffe ed EOS pesano 1, perche' il
    formato non e' cio' su cui il teacher sbaglia. Tutto per `fattore`: 0,4
    nella forma congiunta, dove il silver conta meno del gold, 1 nelle due fasi.
    """
    offsets = tokenizer(bersaglio, add_special_tokens=False, truncation=True,
                        max_length=max_output - 1,
                        return_offsets_mapping=True)["offset_mapping"]
    fattore = float(riga.get("fattore", 1.0))
    per_token = [pesi.get(c, 1.0) if c is not None else 1.0
                 for c in categoria_dei_token(offsets, bersaglio)]
    return [fattore * w for w in per_token + [1.0]]   # l'EOS


def costruisci_tutti(righe, tokenizer, **kw):
    return [costruisci(r, tokenizer, **kw) for _, r in righe.iterrows()]


def lotti_per_uscita(esempi, dimensione, mescola_seed=None):
    """Indici raggruppati per lunghezza del bersaglio.

    Sull'uscita e non sull'ingresso: e' li' che i due scope differiscono di
    quasi il doppio, e ordinare sull'uscita li separa da solo. L'ordine dei
    batch viene mescolato -- non quello interno -- perche' senza, ogni epoca
    comincerebbe dai bersagli corti e finirebbe con i lunghi, e la dimensione
    del gradiente sarebbe correlata al momento dell'epoca.
    """
    ordinati = sorted(range(len(esempi)), key=lambda i: len(esempi[i]["bersaglio"]))
    lotti = [ordinati[i:i + dimensione]
             for i in range(0, len(ordinati), dimensione)]
    if mescola_seed is not None:
        import numpy as np
        np.random.default_rng(mescola_seed).shuffle(lotti)
    return lotti


def collaziona_causale(gruppo, pad_id):
    """Una sequenza per esempio, con la loss sul solo tratto di completion.

    Il modello vede `prompt + bersaglio`; le etichette ripetono la sequenza ma
    con `IGNORA` su tutto il prompt e su tutto il padding. Lo spostamento di una
    posizione lo fa il modello: farlo anche qui disallineerebbe previsione e
    bersaglio senza che nulla lo segnali.
    """
    import torch

    sequenze = [g["prompt"] + g["bersaglio"] for g in gruppo]
    larghezza = max(len(s) for s in sequenze)
    x, att, y, w = [], [], [], []
    for g, s in zip(gruppo, sequenze):
        riempimento = larghezza - len(s)
        x.append(s + [pad_id] * riempimento)
        att.append([1] * len(s) + [0] * riempimento)
        y.append([IGNORA] * len(g["prompt"]) + list(g["bersaglio"])
                 + [IGNORA] * riempimento)
        w.append([0.0] * len(g["prompt"]) + _pesi_o_uno(g) + [0.0] * riempimento)
    lotto = {"input_ids": torch.tensor(x),
             "attention_mask": torch.tensor(att),
             "labels": torch.tensor(y)}
    return _con_pesi(lotto, gruppo, w)


def _pesi_o_uno(g):
    return list(g.get("pesi") or [1.0] * len(g["bersaglio"]))


def _con_pesi(lotto, gruppo, w):
    """I pesi entrano nel lotto solo se un esempio del silver c'e': un lotto di
    solo gold resta quello di sempre, e la v1 non cambia di un bit."""
    import torch

    if any("pesi" in g for g in gruppo):
        lotto["pesi"] = torch.tensor(w, dtype=torch.float32)
    return lotto


def collaziona_seq2seq(gruppo, pad_id, inizio):
    """Prompt all'encoder, bersaglio al decoder: la separazione e' strutturale.

    Qui non serve maschera sul prompt -- sta in un'altra torre -- ma serve
    ancora sul padding del bersaglio, e i `decoder_input_ids` vanno costruiti a
    mano: T5Gemma 2 non dichiara `decoder_start_token_id` da nessuna parte.
    """
    import torch

    larghezza_in = max(len(g["prompt"]) for g in gruppo)
    larghezza_out = max(len(g["bersaglio"]) for g in gruppo)
    x, att, y, dec, w = [], [], [], [], []
    for g in gruppo:
        p, b = g["prompt"], g["bersaglio"]
        x.append(p + [pad_id] * (larghezza_in - len(p)))
        att.append([1] * len(p) + [0] * (larghezza_in - len(p)))
        y.append(b + [IGNORA] * (larghezza_out - len(b)))
        spostato = ([inizio] + b)[:larghezza_out]
        dec.append(spostato + [pad_id] * (larghezza_out - len(spostato)))
        w.append(_pesi_o_uno(g) + [0.0] * (larghezza_out - len(b)))
    lotto = {"input_ids": torch.tensor(x),
             "attention_mask": torch.tensor(att),
             "labels": torch.tensor(y),
             "decoder_input_ids": torch.tensor(dec)}
    return _con_pesi(lotto, gruppo, w)


def perdita_pesata(logits, etichette, pesi, seq2seq):
    """Cross-entropy per token per il suo peso, divisa per i token del bersaglio.

    Divisa per il numero di token e non per la somma dei pesi: dividere per i
    pesi rinormalizzerebbe, e un lotto di solo silver a peso 0,4 conterebbe
    quanto uno di gold. Con tutti i pesi a 1 e' la loss di HuggingFace.
    """
    import torch.nn.functional as F

    if not seq2seq:   # il token t lo predice la posizione t - 1
        logits, etichette, pesi = logits[:, :-1], etichette[:, 1:], pesi[:, 1:]
    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                         etichette.reshape(-1), ignore_index=IGNORA, reduction="none")
    validi = (etichette.reshape(-1) != IGNORA)
    return (ce * pesi.reshape(-1).to(ce.dtype)).sum() / validi.sum().clamp(min=1)
