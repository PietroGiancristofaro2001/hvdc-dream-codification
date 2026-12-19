"""Le unita' della spiegazione: i codici nel bersaglio, le parole nel sogno.

**Il codice da spiegare e' quello che il modello ha scritto.** L'uscita resta fissa
(teacher forcing) e si perturba solo il sogno: la spiegazione e' il contributo del
sogno dato il JSON scritto fin li'. Il bersaglio si ricostruisce dalle predizioni
salvate con la stessa serializzazione dell'addestramento (`hvdc.prompt.target_json`),
quindi i token sono quelli che il modello ha imparato a produrre.

**Ogni istanza a se'.** I codici ripetuti sono istanze distinte (il 14,8 % del gold):
il secondo `1MKA` di un sogno ha i suoi token e la sua spiegazione.

**La parola e' l'unita'.** I tre modelli condividono il tokenizer, quindi le parole
coincidono fra architetture; i punteggi dei sotto-token si sommano nella parola che
li contiene, ritrovata dagli offset sul testo originale. Punteggiatura, spazi e
template non sono unita': non si tolgono mai.
"""

import json
import math
import re

from hvdc.config import MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from hvdc.prompt import MARCATORE, campi_di, prompt_for

#: una parola: lettere e cifre, con gli apostrofi interni ("didn't", "Marco's")
PAROLA = re.compile(r"\w+(?:['’]\w+)*")

_APERTURA = "Dream: "


# --- il bersaglio ---------------------------------------------------------------

def bersaglio(codici, is_9):
    """Il JSON delle predizioni e la posizione di ogni codice al suo interno.

    Restituisce `(testo, istanze)`. Ogni istanza e' un dizionario con categoria,
    codice, posizione nella lista, occorrenza (la n-esima volta che quel codice
    compare nella categoria) e lo span in caratteri del codice **senza virgolette**.
    Il testo e' identico, byte per byte, a `target_json` sulle stesse liste.
    """
    pezzi, istanze, pos = ["{"], [], 1
    for i, cat in enumerate(campi_di(is_9)):
        chiave = ("," if i else "") + json.dumps(cat) + ":["
        pezzi.append(chiave)
        pos += len(chiave)
        visti = {}
        for j, codice in enumerate(codici.get(cat, [])):
            if j:
                pezzi.append(",")
                pos += 1
            letterale = json.dumps(codice, ensure_ascii=False)
            istanze.append({"categoria": cat, "codice": codice, "indice": j,
                            "occorrenza": visti.get(codice, 0),
                            "inizio": pos + 1, "fine": pos + len(letterale) - 1})
            visti[codice] = visti.get(codice, 0) + 1
            pezzi.append(letterale)
            pos += len(letterale)
        pezzi.append("]")
        pos += 1
    pezzi.append("}")
    testo = "".join(pezzi)
    atteso = json.dumps({c: list(codici.get(c, [])) for c in campi_di(is_9)},
                        ensure_ascii=False, separators=(",", ":"))
    if testo != atteso:
        raise AssertionError("serializzazione divergente da target_json")
    return testo, istanze


def token_dei_codici(offsets, istanze):
    """Gli indici dei token di ciascun codice: quelli che toccano il suo span.

    Un token che tocca anche le virgolette (`"1`, `A"`) appartiene al codice: la
    decisione di scriverlo e' in quel token.
    """
    return [[t for t, (a, b) in enumerate(offsets) if a < ist["fine"] and b > ist["inizio"]]
            for ist in istanze]


def codifica_bersaglio(tokenizer, codici, is_9):
    """Id del bersaglio (con EOS, come in addestramento), istanze e loro token."""
    testo, istanze = bersaglio(codici, is_9)
    enc = tokenizer(testo, add_special_tokens=False, truncation=True,
                    max_length=MAX_OUTPUT_TOKENS - 1, return_offsets_mapping=True)
    ids = list(enc["input_ids"]) + [tokenizer.eos_token_id]
    spans = token_dei_codici(enc["offset_mapping"], istanze)
    tenuti = [(i, s) for i, s in zip(istanze, spans) if s]   # troncati: fuori
    return ids, [i for i, _ in tenuti], [s for _, s in tenuti]


# --- il sogno -------------------------------------------------------------------

def parole(prompt):
    """(inizio, fine, parola) di ogni parola del sogno, in caratteri del prompt."""
    inizio = prompt.index(_APERTURA) + len(_APERTURA)
    fine = prompt.rindex("\n" + MARCATORE)
    return [(m.start() + inizio, m.end() + inizio, m.group())
            for m in PAROLA.finditer(prompt[inizio:fine])]


def parola_dei_token(offsets, spans_parole):
    """Per ogni token, l'indice della prima parola che tocca, o None."""
    out = []
    for a, b in offsets:
        out.append(next((w for w, (i, f, _) in enumerate(spans_parole)
                         if a < f and b > i and b > a), None))
    return out


def codifica_sogno(tokenizer, testo, is_9):
    """Il prompt come in addestramento (BOS in testa), le parole, e la mappa token-parola.

    Restituisce `(ids, mappa, parole)`: `mappa[t]` e' la parola del token t, None
    per BOS, template e punteggiatura.
    """
    prompt = prompt_for(testo, is_9)
    enc = tokenizer(prompt, add_special_tokens=False, truncation=True,
                    max_length=MAX_INPUT_TOKENS, return_offsets_mapping=True)
    sp = parole(prompt)
    mappa = parola_dei_token(enc["offset_mapping"], sp)
    ids = list(enc["input_ids"])
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        ids, mappa = [bos] + ids, [None] + mappa
    # una parola tagliata dal troncamento non e' un'unita'
    presenti = sorted({w for w in mappa if w is not None})
    rinumera = {w: k for k, w in enumerate(presenti)}
    return ids, [rinumera.get(w) for w in mappa], [sp[w][2] for w in presenti]


def per_parola(valori_token, mappa, n_parole):
    """Somma i valori dei token nella parola che li contiene."""
    out = [0.0] * n_parole
    for v, w in zip(valori_token, mappa):
        if w is not None:
            out[w] += float(v)
    return out


# --- le perturbazioni -----------------------------------------------------------

def togli(ids, mappa, via):
    """Gli id senza i token delle parole in `via`."""
    via = set(via)
    return [t for t, w in zip(ids, mappa) if w is None or w not in via]


def tieni(ids, mappa, restano):
    """Gli id con le sole parole in `restano`, piu' template e punteggiatura."""
    restano = set(restano)
    return [t for t, w in zip(ids, mappa) if w is None or w in restano]


def quante(quota, n):
    """Quante parole fa una quota: almeno una, arrotondando per eccesso."""
    return min(n, max(1, math.ceil(quota * n)))


def classifica(punteggi):
    """Le parole dalla piu' importante; a parita', la prima nel testo."""
    return sorted(range(len(punteggi)), key=lambda w: (-punteggi[w], w))


#: i punteggi riportati in [BORDO, 1 - BORDO]: la potenza di `probabilita` non sposta ne'
#: lo 0 ne' l'1, e senza margine la parola migliore e la peggiore resterebbero fisse
BORDO = 1e-3


def probabilita(punteggi, quota):
    """Quanto perturbare ogni parola, in ordine di punteggio, a quota fissata.

    La versione soft (Zhao & Aletras 2023) maschera parti dell'embedding di ogni parola
    con probabilita' pari al suo punteggio in [0, 1]. Huang & Chan (2026, §3.1, eq. 6-7)
    mostrano che cosi' un metodo con punteggi piu' grandi conserva meno informazione e
    vince per quello, e controllano la ritenzione: s^alpha, con alpha trovato per
    bisezione perche' la media valga pi. Qui pi e' `quota`, la stessa delle soglie dure.

    I punteggi vanno prima in [0, 1], e l'articolo non dice come: qui min-max sulle
    parole del sogno, con un margine `BORDO`. Punteggi tutti uguali non ordinano niente,
    e danno `quota` a ogni parola.
    """
    n = len(punteggi)
    if not n:
        return []
    s = [float(x) for x in punteggi]
    lo_s, hi_s = min(s), max(s)
    if hi_s - lo_s <= 0:
        return [quota] * n
    s = [BORDO + (1 - 2 * BORDO) * (x - lo_s) / (hi_s - lo_s) for x in s]
    # la media di s^alpha scende da 1 (alpha 0) verso 0: bisezione in log alpha
    lo, hi = -30.0, 30.0
    for _ in range(80):
        a = math.exp((lo + hi) / 2)
        if sum(x ** a for x in s) / n > quota:
            lo = (lo + hi) / 2
        else:
            hi = (lo + hi) / 2
    a = math.exp((lo + hi) / 2)
    return [x ** a for x in s]


def testo_senza(testo, via):
    """Il testo del sogno senza le parole in `via` (indici di `parole`), per rigenerare."""
    prompt = prompt_for(testo, True)
    sp = parole(prompt)
    inizio = prompt.index(_APERTURA) + len(_APERTURA)
    sogno = prompt[inizio:prompt.rindex("\n" + MARCATORE)]
    via = sorted(set(via))
    pezzi, pos = [], 0
    for w in via:
        a, b = sp[w][0] - inizio, sp[w][1] - inizio
        pezzi.append(sogno[pos:a])
        pos = b
    pezzi.append(sogno[pos:])
    return re.sub(r"\s{2,}", " ", "".join(pezzi)).strip()


# --- l'evidenza per chi legge ---------------------------------------------------

#: il rumore del lotto, in log-prob, quando non e' stato misurato per il sistema: il
#: 95-esimo percentile piu' alto dei tre modelli v1 col TAPT (0,089 / 0,095 / 0,101,
#: `results/xai/dev/*_rumore.json`), arrotondato per eccesso
RUMORE = 0.11


def soglia_rumore(sistema, seme, fold="dev"):
    """Il 95-esimo percentile del rumore misurato per questo run, o `RUMORE`."""
    from hvdc.paths import RESULTS

    f = RESULTS / "xai" / fold / f"{sistema}_s{seme}_rumore.json"
    if f.exists():
        return float(json.loads(f.read_text(encoding="utf-8"))["rumore"]["p95"])
    return RUMORE


def evidenze(mappa_codice, parole, quante_parole=3, soglia=0.0):
    """Le parole che piu' hanno spinto verso il codice, nell'ordine, sopra `soglia`.

    Una parola che rende il codice meno probabile non e' evidenza, e nemmeno una che lo
    sposta meno del rumore del lotto: misurato, la coda di ogni mappa e' rumore, e
    mostrarla a uno psicologo come prova vorrebbe dire inventarla. Puo' restare vuota:
    nel 4-9 % dei codici nemmeno la parola migliore supera il rumore.
    """
    return [parole[w] for w in classifica(list(mappa_codice))[:quante_parole]
            if mappa_codice[w] > soglia]


def evidenze_del_sogno(record, metodo, quante_parole=3, soglia=None):
    """`[{"code": ..., "evidence_spans": [...]}]` per un sogno spiegato da `run`, col metodo
    scelto: la forma che il modulo per gli psicologi legge.

    La soglia del rumore e' in log-prob, quindi vale per l'occlusione, l'unico metodo i
    cui punteggi sono cali di log-prob; per gli altri si tengono le parole positive.
    Senza `soglia`, per l'occlusione vale `RUMORE`.
    """
    if soglia is None:
        soglia = RUMORE if metodo == "occlusione" else 0.0
    return [{"category": c["categoria"], "code": c["codice"],
             "evidence_spans": evidenze(c["mappe"][metodo], record["parole"], quante_parole,
                                        soglia)}
            for c in record["codici"]]
