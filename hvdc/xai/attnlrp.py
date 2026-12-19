"""AttnLRP (Achtibat et al. 2024) come gradiente x input su un modello con le regole LRP.

Il Task 7 prevedeva AttnLRP al posto del gradiente x input se LXT, la libreria degli
autori, avesse passato uno smoke test su Gemma 3 in NF4. Non ci arriva: LXT 2.1 non si
importa con transformers 5 (cerca `find_pruneable_heads_and_indices`, che non c'e' piu'),
e la sua patch dell'attention sostituisce il registro delle funzioni di attention con un
dizionario, a cui manca il `get_interface` che transformers 5 chiama. Supporta poi Gemma
3, non Gemma 4 ne' T5Gemma 2.

Le regole, pero', nella forma "efficiente" di LXT sono poche e indipendenti dal modello:
con loro il gradiente x input sugli embedding **e'** la rilevanza LRP. Qui sono scritte
per le tre architetture, dagli stessi blocchi:

- normalizzazione RMS: regola identita', il gradiente non passa dalla varianza;
- MLP con gate: regola identita' sull'attivazione (il gradiente diventa act(x)/x) e regola
  uniforme sul prodotto (gradiente diviso per 2);
- attention: regola uniforme sui prodotti matriciali, gradiente diviso per 4 su query e
  chiavi e per 2 sui valori. Richiede l'attention eager, l'unica il cui kernel e' una
  funzione Python del modulo.

La verifica e' la conservazione blocco per blocco: in norme e MLP, senza bias, la
rilevanza che entra e' quella che esce, esattamente (test in `tests/test_xai.py`). Sul
modello intero no, e non deve: la regola della softmax non e' conservativa, e parte della
rilevanza finisce nel bias implicito, come nell'articolo.
"""

import contextlib


def _ferma(x):
    return x.detach()


def _identita(fn, x):
    """fn(x) in avanti; all'indietro il gradiente moltiplicato per fn(x)/x."""
    import torch

    class Identita(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            y = fn(x)
            ctx.save_for_backward(torch.nan_to_num(y / x, nan=0.0, posinf=0.0, neginf=0.0))
            return y

        @staticmethod
        def backward(ctx, g):
            (r,) = ctx.saved_tensors
            return g * r

    return Identita.apply(x)


def _dividi(x, k):
    """x in avanti, gradiente diviso per k all'indietro."""
    return x / k + (x - x / k).detach()


def _norma(self, x):
    eps = getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6))
    return x * _ferma(x.pow(2).mean(-1, keepdim=True).add(eps).rsqrt())


def _mlp(self, x):
    gate = _identita(self.act_fn, self.gate_proj(x))
    return self.down_proj(_dividi(gate * self.up_proj(x), 2))


def _attention(originale):
    def attention(module, query, key, value, *args, **kwargs):
        kwargs["dropout"] = 0.0
        return originale(module, _dividi(query, 4), _dividi(key, 4), _dividi(value, 2),
                         *args, **kwargs)
    return attention


def _bersagli():
    """(modulo, classi MLP, classi RMSNorm) delle tre architetture.

    Gemma 4 12B dichiara `model_type: gemma4_unified` e si carica con le classi di quel
    modulo, non di `gemma4`: fino al 9 dicembre 2026 le regole erano solo su `gemma4`, e
    l'AttnLRP di Gemma 4 era il gradiente x input. `gemma4` resta per i modelli che lo
    usano; `coperto()` impedisce che si ripeta in silenzio.
    """
    from transformers.models.gemma3 import modeling_gemma3 as g3
    from transformers.models.gemma4 import modeling_gemma4 as g4
    from transformers.models.gemma4_unified import modeling_gemma4_unified as g4u
    from transformers.models.t5gemma2 import modeling_t5gemma2 as t5

    return [(g3, [g3.Gemma3MLP], [g3.Gemma3RMSNorm]),
            (g4, [g4.Gemma4TextMLP], [g4.Gemma4RMSNorm]),
            (t5, [t5.T5Gemma2MLP], [t5.T5Gemma2RMSNorm]),
            (g4u, [g4u.Gemma4UnifiedTextMLP], [g4u.Gemma4UnifiedRMSNorm])]


def coperto(modello):
    """Il modello usa le classi MLP, RMSNorm e attention a cui si applicano le regole?

    Le regole si applicano alle classi: un modello che ne usa altre riceverebbe il
    gradiente x input senza un errore. Si chiede che ci siano MLP e norme sostituite, e
    un'attention in un modulo di cui si sostituisce la funzione eager (non tutte: la
    torre visiva ha le sue, e su un ingresso di solo testo non gira).
    """
    bersagli = _bersagli()
    mlp = tuple(c for _, m, _ in bersagli for c in m)
    norme = tuple(c for _, _, n in bersagli for c in n)
    moduli = {m.__name__ for m, _, _ in bersagli}
    att = [type(x) for x in modello.modules() if type(x).__name__.endswith("Attention")
           and hasattr(x, "q_proj")]
    return (any(isinstance(x, mlp) for x in modello.modules())
            and any(isinstance(x, norme) for x in modello.modules())
            and any(c.__module__ in moduli for c in att))


@contextlib.contextmanager
def regole():
    """Le regole AttnLRP attive dentro il blocco, tolte all'uscita anche se fallisce.

    Si applicano alle classi, quindi a ogni modello caricato nel processo: fuori dal
    blocco nulla resta toccato, e gli altri metodi non vedono le regole.
    """
    salvati = []
    try:
        for modulo, mlp, norme in _bersagli():
            for c in mlp:
                salvati.append((c, "forward", c.forward))
                c.forward = _mlp
            for c in norme:
                salvati.append((c, "_norm", c._norm))
                c._norm = _norma
            salvati.append((modulo, "eager_attention_forward", modulo.eager_attention_forward))
            modulo.eager_attention_forward = _attention(modulo.eager_attention_forward)
        yield
    finally:
        for oggetto, nome, valore in reversed(salvati):
            setattr(oggetto, nome, valore)


def attnlrp(val, ids, mappa, n_parole):
    """[codici, parole]: la rilevanza AttnLRP del log-prob di ogni codice.

    Con le regole attive e l'attention eager, il gradiente x input e' la rilevanza.
    """
    from hvdc.xai import metodi as M

    if not getattr(val, "_attnlrp_coperto", False):
        if not coperto(val.m):
            raise RuntimeError(
                f"AttnLRP: {type(val.m).__name__} usa classi senza regole; il risultato "
                "sarebbe il gradiente x input. Aggiungere il modulo in `_bersagli()`.")
        val._attnlrp_coperto = True
    M.imposta_kernel(val.m, "eager")
    try:
        with regole():
            return M.gradiente_input(val, ids, mappa, n_parole)
    finally:
        M.imposta_kernel(val.m, "sdpa")
