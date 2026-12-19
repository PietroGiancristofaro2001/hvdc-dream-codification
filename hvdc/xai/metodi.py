"""I tre metodi di attribuzione, identici sui tre modelli (knowledge_base, Task 7).

Ognuno restituisce, per ogni codice del sogno, un punteggio per ogni parola del sogno:
piu' alto, piu' quella parola ha spinto il modello a scrivere il codice.

- **Occlusione**: il calo del log-prob del codice togliendo una parola alla volta. E'
  il riferimento causale, e qui costa poco: una forward per parola misura tutti i
  codici del sogno.
- **Gradiente x input**: il prodotto fra embedding del token e gradiente del log-prob
  del codice rispetto a quell'embedding, sommato sulle dimensioni e poi nella parola.
  Una backward per codice. Scritto qui e non preso da Captum (`InputXGradient` sugli
  embedding fa lo stesso conto): una funzione sola per le tre architetture, perche' due
  implementazioni diverse sarebbero una variabile in piu' dentro RQ2. Il gradiente
  attraversa i pesi NF4 congelati come nell'addestramento QLoRA, quindi spiega il
  modello quantizzato davvero valutato.
- **Attention**: dove il modello guardava mentre scriveva il codice. Baseline e
  visualizzazione, non spiegazione: le ragioni sono nel Task 7.
"""

import numpy as np

from hvdc.xai import unita as U

#: le aggregazioni dell'attention fra cui il dev sceglie, poi congelata prima del test
AGGREGAZIONI = ("ultimo", "media", "globali", "rollout")


# --- occlusione -----------------------------------------------------------------

def occlusione(val, ids, mappa, n_parole, pieno=None):
    """[codici, parole]: log-prob pieno meno log-prob senza la parola."""
    if pieno is None:
        pieno = val.per_codice([ids])[0]
    senza = val.per_codice([U.togli(ids, mappa, [w]) for w in range(n_parole)])
    return (pieno[None, :] - senza).T


# --- gradiente x input ----------------------------------------------------------

def gradiente_input(val, ids, mappa, n_parole):
    """[codici, parole]: gradiente x input sommato sulle dimensioni e nella parola."""
    import torch

    emb = val.embedding(ids).detach().requires_grad_(True)
    lp = val.per_codice([emb], grad=True)[0]
    out = np.zeros((len(val.spans), n_parole))
    for c in range(len(val.spans)):
        (g,) = torch.autograd.grad(lp[c], emb, retain_graph=c + 1 < len(val.spans))
        per_token = (g.float() * emb.detach().float()).sum(-1).cpu().numpy()
        out[c] = U.per_parola(per_token, mappa, n_parole)
    return out


# --- attention ------------------------------------------------------------------

def _config_testo(modello, seq2seq):
    """La config del ramo che scrive: il decoder, o il modello di linguaggio."""
    return modello.config.decoder if seq2seq else modello.config.get_text_config()


def strati_globali(modello, seq2seq):
    """Gli strati ad attenzione globale (gli altri hanno la finestra locale)."""
    tipi = getattr(_config_testo(modello, seq2seq), "layer_types", None) or []
    return [i for i, t in enumerate(tipi) if t == "full_attention"]


def strati_attesi(modello, seq2seq):
    """Quanti strati di attention deve restituire il ramo testuale (F14)."""
    return _config_testo(modello, seq2seq).num_hidden_layers


def imposta_kernel(modello, nome):
    """Eager per avere i pesi (SDPA e flash non li restituiscono), sdpa per il resto."""
    modello.set_attn_implementation(nome)


def attention(val, ids, mappa, n_parole, seq2seq, globali=(), teste=False):
    """Le mappe di attention di ogni codice, rinormalizzate sulle parole del sogno.

    Una forward con teacher forcing e pesi eager. Le righe sono le posizioni che
    predicono i token del codice, tutte (Chen et al. 2020, Shift-Att: letta alla posizione
    che predice un token, l'attention si allinea con lui; prenderle tutte e' un'estensione
    nostra); le colonne i token del sogno, sommati nella parola e
    rinormalizzati: il sink dei primi token assorbe attention qualunque sia il
    significato, e la domanda diventa "dove, dentro il sogno". In T5Gemma 2 self e
    cross attention sono una sola softmax su [prefisso del decoder; encoder]: la fetta
    sull'encoder (`cross_attentions` in transformers) e' la cross-attention.

    Restituisce `{aggregazione: [codici, parole]}`, e con `teste` anche l'array
    [codici, strati, teste, parole] da cui il dev sceglie le teste migliori.
    """
    import torch

    T = len(val.bersaglio)
    P = len(ids)
    x = torch.tensor([ids], device=val.dev)
    with torch.no_grad():
        if seq2seq:
            dec = torch.cat([torch.tensor([val.inizio], device=val.dev), val.bersaglio[:-1]])[None]
            out = val.m(input_ids=x, attention_mask=torch.ones_like(x), decoder_input_ids=dec,
                        output_attentions=True)
            mats = out.cross_attentions               # [1, H, T, P] per strato
            righe = [list(s) for s in val.spans]      # la posizione t predice il token t
        else:
            seq = torch.cat([x, val.bersaglio[None]], dim=1)
            out = val.m(input_ids=seq, attention_mask=torch.ones_like(seq),
                        output_attentions=True, logits_to_keep=1)
            mats = out.attentions                     # [1, H, P+T, P+T] per strato
            righe = [[P + t - 1 for t in s] for s in val.spans]
    atteso = strati_attesi(val.m, seq2seq)
    if len(mats) != atteso:
        raise RuntimeError(f"{len(mats)} matrici di attention contro {atteso} strati del "
                           "ramo testuale: torri non testuali dentro (F14)?")

    colonne = [t for t, w in enumerate(mappa) if w is not None]
    parole_col = torch.tensor([mappa[t] for t in colonne], device=val.dev)
    # [strati, teste, codici, parole]
    A = []
    for m in mats:
        m = m[0].float()
        per_codice = torch.stack([m[:, r][:, :, colonne].mean(1) for r in righe], 1)
        somma = torch.zeros(*per_codice.shape[:2], n_parole, device=val.dev)
        somma.index_add_(2, parole_col, per_codice)
        A.append(somma)
    A = torch.stack(A)

    def norma(x):
        return (x / x.sum(-1, keepdim=True).clamp(min=1e-12)).cpu().numpy()

    mappe = {"ultimo": norma(A[-1].mean(0)), "media": norma(A.mean((0, 1)))}
    if globali:
        mappe["globali"] = norma(A[list(globali)].mean((0, 1)))
    if not seq2seq:
        mappe["rollout"] = _rollout(mats, righe, colonne, parole_col, n_parole, norma)
    if teste:
        mappe["teste"] = norma(A).transpose(2, 0, 1, 3).astype(np.float16)
    return mappe


def _rollout(mats, righe, colonne, parole_col, n_parole, norma):
    """Attention rollout (Abnar & Zuidema 2020): media sulle teste, mezza identita' per
    la connessione residua, prodotto sugli strati. Solo per i decoder-only: per
    l'encoder-decoder il flusso passa da due torri e il rollout non e' definito."""
    import torch

    R = None
    for m in mats:
        a = m[0].float().mean(0)
        a = 0.5 * a + 0.5 * torch.eye(a.shape[0], device=a.device)
        a = a / a.sum(-1, keepdim=True)
        R = a if R is None else a @ R
    per_codice = torch.stack([R[r][:, colonne].mean(0) for r in righe])
    somma = torch.zeros(len(righe), n_parole, device=R.device)
    somma.index_add_(1, parole_col, per_codice)
    return norma(somma)
