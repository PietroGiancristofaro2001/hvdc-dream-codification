"""Come i sogni del silver arrivano al modello durante il TAPT.

Tre decisioni della Sessione 12 vivono qui, e sono tutte verificabili senza GPU:
il raggruppamento per lunghezza invece del packing, il mascheramento del padding
nelle etichette, e la corruzione a span riproducibile per T5Gemma 2.

E' il punto in cui un errore non fa rumore. Un padding che entra nella perdita,
una maschera che cambia fra due esecuzioni, un'etichetta spostata di una
posizione: nessuna di queste tre cose fa fallire l'addestramento. Fa solo
scendere una curva un po' meno, o un po' di piu', e sembra un risultato.
"""

from hvdc.config import MAX_INPUT_TOKENS
from hvdc.tapt.perplexity import maschera_span, seme_del_sogno

#: valore che le funzioni di perdita di torch ignorano
IGNORA = -100


def tokenizza(tokenizer, testi, max_length=MAX_INPUT_TOKENS):
    return [tokenizer(t, truncation=True, max_length=max_length)["input_ids"]
            for t in testi]


def lotti_per_lunghezza(sequenze, dimensione, mescola_seed=None):
    """Indici raggruppati in batch di lunghezza simile.

    Niente packing (punto 2 della Sessione 12): il packing concatenerebbe piu'
    sogni in una sequenza sola, cosa naturale per il causal LM e scomoda per la
    span corruption, che e' definita per documento. Ne verrebbe un trattamento
    diverso per architettura, cioe' una variabile in piu' dentro il confronto
    che dovrebbe isolarne una.

    L'ordine dei batch viene mescolato -- non quello interno, che deve restare
    ordinato per lunghezza. Senza, ogni epoca comincerebbe dai sogni piu' corti e
    finirebbe con i piu' lunghi, e la dimensione del gradiente sarebbe correlata
    al momento dell'epoca.
    """
    ordinate = sorted(range(len(sequenze)), key=lambda i: len(sequenze[i]))
    lotti = [ordinate[i:i + dimensione]
             for i in range(0, len(ordinate), dimensione)]
    if mescola_seed is not None:
        import numpy as np
        np.random.default_rng(mescola_seed).shuffle(lotti)
    return lotti


def collaziona_causale(gruppo, pad_id):
    """Padding dinamico, con le etichette mascherate dove c'e' padding.

    Le etichette sono gli input stessi: nel causal LM il bersaglio e' il testo
    che si sta leggendo. Ma nelle posizioni di padding vanno messe a `IGNORA`,
    altrimenti il modello viene addestrato a predire il riempimento -- e siccome
    il riempimento e' frequentissimo, lo impara bene.
    """
    import torch

    larghezza = max(len(g) for g in gruppo)
    x, att, y = [], [], []
    for g in gruppo:
        riempimento = larghezza - len(g)
        x.append(g + [pad_id] * riempimento)
        att.append([1] * len(g) + [0] * riempimento)
        y.append(g + [IGNORA] * riempimento)
    return {"input_ids": torch.tensor(x),
            "attention_mask": torch.tensor(att),
            "labels": torch.tensor(y)}


def corrompi(ids, dream_id, sentinelle, epoca=None):
    """Span corruption: cosa vede l'encoder e cosa deve ricostruire il decoder.

    Le posizioni corrotte sono sostituite da una sentinella; il decoder riceve
    come bersaglio le sentinelle seguite dal contenuto che nascondevano. E' lo
    schema di T5 (Raffel et al., 2020).

    Senza `epoca` la maschera e' **fissa per sogno**: e' quella della misura
    sull'hold-out, e deve restare la stessa nel "prima" e nel "dopo", o una
    parte della differenza verrebbe dal sorteggio. Con `epoca` e' quella
    dell'addestramento, **diversa a ogni passata**: fissa, il modello
    ricostruirebbe per tutte le epoche lo stesso 15 % di ogni sogno e del resto
    non gli verrebbe mai chiesto nulla. Riproducibile in entrambi i casi.

    `sentinelle` sono gli id dei token sentinella, dal piu' esterno in poi. Se
    le span superano le sentinelle disponibili, le eccedenti restano in chiaro:
    meglio corrompere meno del previsto che riusare una sentinella, che renderebbe
    il bersaglio ambiguo.
    """
    span = maschera_span(len(ids), seme_del_sogno(dream_id, epoca))
    span = span[:len(sentinelle)]
    if not span:
        return list(ids), []

    ingresso, bersaglio, posizione = [], [], 0
    for indice, (a, b) in enumerate(span):
        ingresso.extend(ids[posizione:a])
        ingresso.append(sentinelle[indice])
        bersaglio.append(sentinelle[indice])
        bersaglio.extend(ids[a:b])
        posizione = b
    ingresso.extend(ids[posizione:])
    return ingresso, bersaglio


def collaziona_span(gruppo, pad_id, inizio=None):
    """Padding dinamico per encoder-decoder, etichette mascherate sul padding.

    I `decoder_input_ids` si costruiscono qui, esplicitamente, invece di
    lasciarli dedurre a transformers dalle etichette. Il motivo e' che quella
    deduzione usa `decoder_start_token_id`, che **T5Gemma 2 non dichiara** da
    nessuna parte: con `None` fallisce. Passando `inizio` (vedi
    `inizio_decoder`) la convenzione e' visibile nel codice del progetto invece
    di dipendere dai default di una versione di libreria.

    Lo spostamento e' di una posizione: il decoder legge `[inizio] + bersaglio`
    senza l'ultimo token, e deve predire `bersaglio`. Farlo due volte -- qui e
    dentro il modello -- disallineerebbe previsione e bersaglio senza che nulla
    lo segnali.
    """
    import torch

    larghezza_in = max(len(g["ingresso"]) for g in gruppo)
    larghezza_out = max(len(g["bersaglio"]) for g in gruppo)
    x, att, y, dec = [], [], [], []
    for g in gruppo:
        i, b = g["ingresso"], g["bersaglio"]
        x.append(i + [pad_id] * (larghezza_in - len(i)))
        att.append([1] * len(i) + [0] * (larghezza_in - len(i)))
        y.append(b + [IGNORA] * (larghezza_out - len(b)))
        if inizio is not None:
            spostato = ([inizio] + b)[:larghezza_out] if b else [inizio]
            dec.append(spostato + [pad_id] * (larghezza_out - len(spostato)))
    lotto = {"input_ids": torch.tensor(x),
             "attention_mask": torch.tensor(att),
             "labels": torch.tensor(y)}
    if inizio is not None:
        lotto["decoder_input_ids"] = torch.tensor(dec)
    return lotto


def sentinelle_di(tokenizer, quante=64):
    """Gli id dei token da usare come sentinelle.

    Non si indovinano: si cercano, e se mancano si solleva. Inventare id
    plausibili produrrebbe un bersaglio fatto di token qualsiasi, e
    l'addestramento non se ne accorgerebbe.

    Due famiglie, nell'ordine. `<extra_id_N>` e' la convenzione di T5, e va
    provata per prima perche' un modello che ce l'ha e' stato pre-addestrato
    con quella. **T5Gemma 2 non ce l'ha**: condivide esattamente il tokenizer
    di Gemma ([F15]), che di sentinelle T5 non ne ha mai avute -- ed e' il modo
    in cui lo smoke run se n'e' accorto. Ha pero' 6241 token `<unusedN>`,
    riservati e mai addestrati, che e' precisamente cio' che serve: il modello
    deve imparare cosa significano, come farebbe con le sentinelle di T5.

    Il config di T5Gemma 2 non dichiara alcuna convenzione di corruzione, quindi
    non c'e' uno schema nativo da seguire e la scelta e' nostra. Va dichiarata,
    ed e' questa.
    """
    for modello in ("<extra_id_{}>", "<unused{}>"):
        ids, ignoto = [], getattr(tokenizer, "unk_token_id", None)
        for i in range(quante):
            n = tokenizer.convert_tokens_to_ids(modello.format(i))
            if n is None or n == ignoto:
                break
            ids.append(n)
        if len(ids) == quante:
            return ids
    raise RuntimeError(
        "nessuna famiglia di sentinelle nel tokenizer: cercati "
        f"<extra_id_N> e <unusedN>, servono {quante} consecutivi. La span "
        "corruption non e' rappresentabile e il bersaglio sarebbe arbitrario")


def inizio_decoder(tokenizer, config=None):
    """Il token con cui comincia la sequenza del decoder.

    Serve a costruire i `decoder_input_ids`, che sono le etichette spostate di
    una posizione a destra. Normalmente lo prende transformers da
    `decoder_start_token_id`, ma **T5Gemma 2 non lo dichiara** -- ne' nel
    config, ne' nel generation_config, ne' nelle sotto-config. Con `None` la
    costruzione automatica fallisce.

    Si ripiega quindi sul BOS, che e' la convenzione dei modelli Gemma, e lo si
    fa **esplicitamente qui** invece di sperare in un default: cosi' la scelta
    e' visibile nel codice del progetto e non ereditata in silenzio da una
    versione di libreria.
    """
    for fonte in (config, tokenizer):
        valore = getattr(fonte, "decoder_start_token_id", None)
        if valore is not None:
            return valore
    if tokenizer.bos_token_id is not None:
        return tokenizer.bos_token_id
    raise RuntimeError(
        "ne' decoder_start_token_id ne' bos_token_id: non c'e' modo di far "
        "cominciare la sequenza del decoder")
