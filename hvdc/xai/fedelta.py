"""Le spiegazioni sono vere? Le misure di fedelta' del Task 7.

**Comprehensiveness e sufficiency** (DeYoung et al. 2020), in log-prob del codice:

- comprehensiveness: log-prob pieno meno log-prob **senza** le parole piu' importanti.
  Piu' alta, meglio: togliendo cio' che la spiegazione indica il codice deve crollare;
- sufficiency: log-prob pieno meno log-prob con **solo** quelle parole. Piu' bassa,
  meglio: tenendo solo quelle il codice deve restare probabile.

Ognuna come AOPC, la media sulle soglie dell'1, 5, 10, 20 e 50 % delle parole del
sogno: la soglia di ERASER, presa dalla lunghezza dei rationale umani, qui non esiste.

**Dura e soft.** La dura toglie parole intere, ed e' essa stessa un'occlusione: da sola
farebbe vincere l'occlusione per costruzione (Ju et al. 2022). La soft maschera a caso
parti dell'embedding in proporzione al punteggio (Zhao & Aletras 2023), a quota
controllata come in Huang & Chan (2026): vedi `unita.probabilita`.

**Contro il caso.** Ogni metodo si confronta con punteggi casuali (almeno cinque
estrazioni), sugli stessi codici: differenza, rapporto in log, Wilcoxon sui codici,
intervallo bootstrap sui sogni (Zhao & Shan 2024).
"""

import numpy as np

from hvdc.xai import unita as U

LIVELLI = (0.01, 0.05, 0.10, 0.20, 0.50)
ESTRAZIONI_CASUALI = 5
TIPI = ("comp", "suff", "soft_comp", "soft_suff")
#: per la comprehensiveness piu' alto e' meglio, per la sufficiency piu' basso
MEGLIO_ALTO = {"comp": True, "suff": False, "soft_comp": True, "soft_suff": False}
N_BOOT = 1000


# --- le curve -------------------------------------------------------------------

def curve(val, ids, mappa, n_parole, pieno, punteggi, livelli=LIVELLI, soft=True, seme=0):
    """{tipo: [codici, livelli]} per una matrice di punteggi [codici, parole].

    Gli ingressi duri identici (stesse parole tolte per due codici) si valutano una
    volta sola. Le maschere soft hanno un seme per (codice, livello, tipo): rifatte,
    sono le stesse.
    """
    n_cod = len(punteggi)
    out = {t: np.zeros((n_cod, len(livelli))) for t in (TIPI if soft else TIPI[:2])}

    richieste, unici = [], {}
    for c in range(n_cod):
        ordine = U.classifica(list(punteggi[c]))
        for j, q in enumerate(livelli):
            top = frozenset(ordine[:U.quante(q, n_parole)])
            for tipo, f in (("comp", U.togli), ("suff", U.tieni)):
                chiave = (tipo, top)
                if chiave not in unici:
                    unici[chiave] = (len(unici), f(ids, mappa, top))
                richieste.append((tipo, c, j, unici[chiave][0]))
    lp = val.per_codice([x for _, x in sorted(unici.values(), key=lambda v: v[0])])
    for tipo, c, j, k in richieste:
        out[tipo][c, j] = pieno[c] - lp[k, c]

    if soft:
        _curve_soft(val, ids, mappa, pieno, punteggi, livelli, seme, out)
    return out


def _curve_soft(val, ids, mappa, pieno, punteggi, livelli, seme, out):
    """Le curve soft, un lotto di embedding mascherati alla volta."""
    import torch

    emb = val.embedding(ids).detach()
    parola = torch.tensor([-1 if w is None else w for w in mappa], device=emb.device)
    sogno = parola >= 0

    def maschera(p, tipo, chiave):
        g = torch.Generator(device=emb.device).manual_seed(chiave)
        p = torch.tensor(p, device=emb.device, dtype=torch.float32)
        # probabilita' di togliere ogni dimensione dell'embedding di ogni token
        via = torch.zeros(len(mappa), device=emb.device)
        pt = p[parola.clamp(min=0)]
        via[sogno] = pt[sogno] if tipo == "soft_comp" else 1 - pt[sogno]
        tieni = torch.rand(emb.shape, generator=g, device=emb.device) >= via[:, None]
        return emb * tieni.to(emb.dtype)

    lavori = [(c, j, tipo) for c in range(len(punteggi)) for j in range(len(livelli))
              for tipo in ("soft_comp", "soft_suff")]
    for i in range(0, len(lavori), val.lotto):
        gruppo = lavori[i:i + val.lotto]
        ingressi = [maschera(U.probabilita(list(punteggi[c]), livelli[j]), tipo,
                             seme * 1_000_003 + (c * len(livelli) + j) * 2 + (tipo == "soft_suff"))
                    for c, j, tipo in gruppo]
        lp = val.per_codice(ingressi)
        for (c, j, tipo), riga in zip(gruppo, lp):
            out[tipo][c, j] = pieno[c] - riga[c]


def aopc(curve_):
    """{tipo: [codici]}: la media sulle soglie."""
    return {t: v.mean(1) for t, v in curve_.items()}


def casuali(n_codici, n_parole, estrazioni=ESTRAZIONI_CASUALI, seme=0):
    """Punteggi casuali, una matrice [codici, parole] per estrazione."""
    rng = np.random.default_rng(seme)
    return [rng.random((n_codici, n_parole)) for _ in range(estrazioni)]


# --- NAOPC ----------------------------------------------------------------------

def limiti(val, ids, mappa, n_parole, pieno, c, livelli=LIVELLI, fascio=1):
    """Gli AOPC duri piu' basso e piu' alto raggiungibili per un codice (Edin et al. 2025).

    NAOPC normalizza l'AOPC fra questi due limiti, che dipendono dal modello e dal sogno:
    senza, l'AOPC di due architetture misura anche quanto ognuna sparge l'evidenza. Il
    limite esatto chiede tutti gli ordinamenti delle parole; qui, come in NAOPC_beam,
    una ricerca a fascio che aggiunge una parola alla volta, guidata dalla somma dei cali
    a ogni passo (l'AOPC dell'articolo, su tutti i passi) e letta alle nostre soglie.
    Costo per tipo e direzione: `fascio` x somma delle parole rimaste, fino alla soglia
    piu' alta. Restituisce `{tipo: (minimo, massimo)}` per comp e suff.
    """
    K = U.quante(max(livelli), n_parole)
    soglie = [U.quante(q, n_parole) for q in livelli]
    out = {}
    for tipo, f in (("comp", U.togli), ("suff", U.tieni)):
        estremi = []
        for verso in (1, -1):   # massimo, poi minimo
            fasci = [((), 0.0, ())]   # (parole scelte, somma dei cali, cali per passo)
            for _ in range(K):
                candidati = [(scelte + (w,), somma, cali) for scelte, somma, cali in fasci
                             for w in range(n_parole) if w not in scelte]
                lp = val.per_codice([f(ids, mappa, s) for s, _, _ in candidati])[:, c]
                cali = pieno[c] - lp
                nuovi = [(s, somma + d, cal + (d,)) for (s, somma, cal), d
                         in zip(candidati, cali)]
                nuovi.sort(key=lambda x: -verso * x[1])
                fasci, visti = [], set()
                for x in nuovi:   # due ordini delle stesse parole sono lo stesso stato
                    if frozenset(x[0]) not in visti:
                        visti.add(frozenset(x[0]))
                        fasci.append(x)
                    if len(fasci) == fascio:
                        break
            valori = [float(np.mean([cal[k - 1] for k in soglie])) for _, _, cal in fasci]
            estremi.append(max(valori) if verso == 1 else min(valori))
        out[tipo] = (estremi[1], estremi[0])
    return out


def naopc(valore, minimo, massimo, tipo):
    """L'AOPC fra i limiti, orientato: 1 come il miglior ordine trovato, 0 come il peggiore.

    La ricerca a fascio approssima i limiti, quindi un metodo puo' uscire da [0, 1]:
    vuol dire che ha trovato un ordine migliore di quello della ricerca.
    """
    if massimo - minimo <= 0:
        return None
    x = (valore - minimo) / (massimo - minimo)
    return x if MEGLIO_ALTO[tipo] else 1 - x


# --- il confronto col caso ------------------------------------------------------

def contro_caso(metodo, caso, sogni, tipo, n_boot=N_BOOT, seme=0):
    """Un metodo contro il caso sugli stessi codici.

    `metodo` e `caso` sono le AOPC per codice (il caso gia' mediato sulle estrazioni),
    `sogni` il sogno di ogni codice. Il guadagno e' orientato: positivo vuol dire
    meglio del caso, per la comprehensiveness come per la sufficiency.
    """
    from scipy.stats import wilcoxon

    m, r = np.asarray(metodo, float), np.asarray(caso, float)
    segno = 1 if MEGLIO_ALTO[tipo] else -1
    d = segno * (m - r)
    esito = {"n_codici": int(len(d)), "metodo": float(m.mean()), "caso": float(r.mean()),
             "guadagno": float(d.mean())}
    # il rapporto in log di ReAGent, dove ha senso: entrambe le medie positive
    if m.mean() > 0 and r.mean() > 0:
        esito["log_rapporto"] = float(segno * np.log(m.mean() / r.mean()))
    esito["p_wilcoxon"] = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    esito["ic95"] = _bootstrap_sogni(d, sogni, n_boot, seme)
    return esito


def _bootstrap_sogni(d, sogni, n_boot, seme):
    """Intervallo al 95 % del guadagno medio, ricampionando i sogni (non i codici: i
    codici di uno stesso sogno non sono indipendenti)."""
    gruppi = {}
    for x, s in zip(d, sogni):
        gruppi.setdefault(s, []).append(x)
    somme = np.array([sum(v) for v in gruppi.values()])
    conti = np.array([len(v) for v in gruppi.values()])
    rng = np.random.default_rng(seme)
    idx = rng.integers(0, len(somme), size=(n_boot, len(somme)))
    medie = somme[idx].sum(1) / conti[idx].sum(1)
    return [float(np.percentile(medie, 2.5)), float(np.percentile(medie, 97.5))]


def riassumi(righe, metodi, n_boot=N_BOOT):
    """Il riassunto di un run: per metodo, tipo e categoria, il confronto col caso.

    `righe` sono i codici spiegati, ognuno con `sogno`, `categoria` e
    `aopc[metodo][tipo]`, compreso `aopc["caso"][tipo]` (media delle estrazioni).
    """
    out = {}
    categorie = sorted({r["categoria"] for r in righe})
    for metodo in metodi:
        out[metodo] = {}
        for tipo in TIPI:
            sel = [r for r in righe if tipo in r["aopc"].get(metodo, {})]
            if not sel:
                continue
            voce = {"tutti": contro_caso([r["aopc"][metodo][tipo] for r in sel],
                                         [r["aopc"]["caso"][tipo] for r in sel],
                                         [r["sogno"] for r in sel], tipo, n_boot)}
            for cat in categorie:
                sc = [r for r in sel if r["categoria"] == cat]
                if len(sc) >= 10:
                    voce[cat] = contro_caso([r["aopc"][metodo][tipo] for r in sc],
                                            [r["aopc"]["caso"][tipo] for r in sc],
                                            [r["sogno"] for r in sc], tipo, n_boot)
            out[metodo][tipo] = voce
    return out


# --- la prova di sanita' --------------------------------------------------------

def somiglianza(a, b):
    """Spearman fra due mappe di uno stesso codice; None se una e' costante."""
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def sanita(con, senza):
    """Quanto la spiegazione resta uguale togliendo l'adapter (Adebayo et al. 2018).

    `con` e `senza` sono {metodo: [mappe per codice]} sugli stessi codici. Una
    spiegazione che non cambia col modello legge il testo, non il modello: la
    correlazione mediana deve stare lontana da 1.
    """
    out = {}
    for metodo in con:
        rho = [s for a, b in zip(con[metodo], senza[metodo])
               if (s := somiglianza(a, b)) is not None]
        out[metodo] = {"n": len(rho), "spearman_mediana": float(np.median(rho)) if rho else None,
                       "quota_sopra_0_9": float(np.mean(np.array(rho) > 0.9)) if rho else None}
    return out


# --- le sonde controfattuali ----------------------------------------------------

#: modifiche con risposta nota (knowledge_base, Task 7). `cerca` None vuol dire
#: aggiungere la frase in coda; altrimenti si sostituisce la prima occorrenza.
SONDE = {
    "cane": {"cerca": None, "testo": " There was a dog.", "categoria": "char",
             "codice": "1ANI", "parole": {"dog"}},
    "sconosciuto": {"cerca": r"\bmy friend\b", "testo": "a man I had never seen",
                    "categoria": "char", "codice": "1MSA", "parole": {"man", "never", "seen"}},
}


def applica_sonda(testo, sonda):
    """Il testo modificato, o None se la sonda non si applica a questo sogno."""
    import re

    if sonda["cerca"] is None:
        return U.testo_senza(testo, []) + sonda["testo"]
    t = U.testo_senza(testo, [])
    if not re.search(sonda["cerca"], t, flags=re.IGNORECASE):
        return None
    return re.sub(sonda["cerca"], sonda["testo"], t, count=1, flags=re.IGNORECASE)


def esito_sonda(mappa_codice, parole, attese):
    """Per una mappa del codice comparso: la parola attesa e' in cima? Dove sta?"""
    ordine = U.classifica(list(mappa_codice))
    pos = [k for k, w in enumerate(ordine) if parole[w].lower() in attese]
    positivo = np.clip(np.asarray(mappa_codice, float), 0, None)
    massa = positivo.sum()
    return {"prima": bool(pos and pos[0] == 0),
            "rango": int(pos[0]) + 1 if pos else None,
            "quota_massa": float(sum(positivo[w] for w in range(len(parole))
                                     if parole[w].lower() in attese) / massa) if massa else None}


# --- la sopravvivenza alla rigenerazione ----------------------------------------

def sopravvive(codici_dopo, istanza):
    """Il codice c'e' ancora, almeno quante volte serviva per questa istanza?"""
    return codici_dopo.get(istanza["categoria"], []).count(istanza["codice"]) > istanza["occorrenza"]
