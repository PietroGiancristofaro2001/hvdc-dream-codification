"""Il log-prob di ogni codice con teacher forcing, per molti ingressi insieme.

E' l'unica misura su cui stanno i metodi e la fedelta': quanto il modello e' sicuro
di scrivere quel codice, con l'uscita tenuta fissa e il sogno perturbato. Una forward
sul sogno meno una parola misura **tutti** i codici del sogno insieme, ed e' cio' che
rende l'occlusione economica qui (circa 13,6 codici per sogno).

**Decoder-only.** Gli ingressi si allineano a sinistra (padding in testa), cosi' il
bersaglio, uguale per tutti, sta nelle stesse ultime posizioni di ogni riga e i logit
si calcolano solo li' (`logits_to_keep`). Le posizioni si passano esplicite: senza,
il padding in testa sposterebbe le posizioni rotary di ogni riga.

**Encoder-decoder.** Il sogno va all'encoder, il bersaglio al decoder come in
addestramento (`collaziona_seq2seq`): la perturbazione tocca solo l'encoder.

Le softmax si fanno in float32 riga per riga: in bf16 la differenza fra due log-prob
vicini sparirebbe nell'arrotondamento.
"""

import numpy as np


def _dispositivo(modello):
    return next(p for p in modello.parameters()).device


class Valutatore:
    """Il log-prob dei codici di un sogno, per un elenco di ingressi perturbati.

    `bersaglio` sono gli id dell'uscita (EOS compreso), `spans` i token di ciascun
    codice. Gli ingressi sono liste di id del prompt, oppure tensori di embedding
    (per la perturbazione soft e il gradiente).
    """

    def __init__(self, modello, tokenizer, seq2seq, bersaglio, spans, inizio=None, lotto=16):
        import torch

        self.m, self.seq2seq, self.lotto = modello, seq2seq, lotto
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.dev = _dispositivo(modello)
        self.bersaglio = torch.tensor(bersaglio, device=self.dev)
        self.spans = spans
        self.inizio = inizio
        # la matrice codici x token: il log-prob di un codice e' la somma dei suoi token
        S = torch.zeros(len(spans), len(bersaglio), device=self.dev)
        for c, s in enumerate(spans):
            S[c, s] = 1.0
        self.S = S

    def embedding(self, ids):
        """Gli embedding di una sequenza di id, come li calcola il modello stesso
        (scalati, per i Gemma)."""
        import torch

        return self.m.get_input_embeddings()(torch.tensor([ids], device=self.dev))[0]

    # --- la forward ---------------------------------------------------------

    def _per_token(self, logits, n):
        """Log-prob dei token del bersaglio: [n, T], in float32."""
        import torch

        out = []
        for r in range(n):
            lp = torch.log_softmax(logits[r].float(), dim=-1)
            out.append(lp.gather(-1, self.bersaglio[:, None])[:, 0])
        return torch.stack(out)

    def _forward(self, ingressi):
        """Log-prob per token di un lotto di ingressi (id o embedding del prompt)."""
        import torch

        T = len(self.bersaglio)
        n = len(ingressi)
        embed = not isinstance(ingressi[0], (list, tuple))
        lunghezze = [len(x) for x in ingressi]
        L = max(lunghezze)
        if self.seq2seq:
            # padding in coda all'encoder, il decoder uguale per tutti
            if embed:
                d = ingressi[0].shape[-1]
                x = torch.zeros(n, L, d, dtype=ingressi[0].dtype, device=self.dev)
                for r, e in enumerate(ingressi):
                    x[r, :len(e)] = e
            else:
                x = torch.full((n, L), self.pad, device=self.dev)
                for r, e in enumerate(ingressi):
                    x[r, :len(e)] = torch.tensor(e, device=self.dev)
            mask = torch.zeros(n, L, dtype=torch.long, device=self.dev)
            for r, k in enumerate(lunghezze):
                mask[r, :k] = 1
            dec = torch.cat([torch.tensor([self.inizio], device=self.dev),
                             self.bersaglio[:-1]])[None].expand(n, -1)
            kw = {"inputs_embeds": x} if embed else {"input_ids": x}
            logits = self.m(attention_mask=mask, decoder_input_ids=dec, **kw).logits
            return self._per_token(logits, n)
        # decoder-only: padding in testa, bersaglio in coda a ogni riga
        W = L + T
        mask = torch.zeros(n, W, dtype=torch.long, device=self.dev)
        for r, k in enumerate(lunghezze):
            mask[r, L - k:] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        if embed:
            d = ingressi[0].shape[-1]
            tgt = self.embedding(self.bersaglio.tolist()).to(ingressi[0].dtype)
            x = torch.zeros(n, W, d, dtype=ingressi[0].dtype, device=self.dev)
            for r, e in enumerate(ingressi):
                x[r, L - len(e):L] = e
                x[r, L:] = tgt
            kw = {"inputs_embeds": x}
        else:
            x = torch.full((n, W), self.pad, device=self.dev)
            for r, e in enumerate(ingressi):
                x[r, L - len(e):L] = torch.tensor(e, device=self.dev)
            x[:, L:] = self.bersaglio
            kw = {"input_ids": x}
        # il token t del bersaglio lo predice la posizione L + t - 1
        logits = self.m(attention_mask=mask, position_ids=pos, logits_to_keep=T + 1,
                        **kw).logits[:, :-1]
        return self._per_token(logits, n)

    def per_codice(self, ingressi, grad=False):
        """Log-prob di ogni codice per ogni ingresso: [n, codici] (numpy), oppure il
        tensore con il grafo se `grad`."""
        import torch

        if grad:
            return self._forward(ingressi) @ self.S.T
        out = []
        with torch.no_grad():
            for i in range(0, len(ingressi), self.lotto):
                out.append((self._forward(ingressi[i:i + self.lotto]) @ self.S.T).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, len(self.spans)))

    def per_token(self, ingressi):
        """Log-prob per token del bersaglio: serve al controllo dei kernel (F13)."""
        import torch

        with torch.no_grad():
            return self._forward(ingressi).cpu().numpy()
