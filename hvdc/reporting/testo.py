"""Il testo per lo psicologo: il resoconto di un sogno e il profilo di un sognatore.

Inglese, a template fisso (Task 8): ogni frase viene da un codice attraverso il decoder,
o da un indice attraverso le norme pubblicate, e nient'altro. Nessun modello
linguistico, quindi nessun fatto che i codici non contengano. La riscrittura con un
LLM locale e' lo strato successivo, e questo testo e' cio' contro cui la si controlla.

- **Resoconto di un sogno:** per categoria, le frasi dei codici, con le parole del sogno
  che li sostengono (la XAI, solo sopra il rumore) e quanto il modello e' affidabile su
  quella categoria (la F1 sul dev).
- **Profilo di un sognatore:** i 29 indici di Hall e Van de Castle contro le norme del
  suo sesso, con la *h* di Cohen e le fasce di Domhoff. Una differenza piccola si dice
  "in line with the norms", senza direzione.

Nell'uso reale non c'e' gold: il profilo si legge dai codici predetti, e quanto ci si
puo' fidare lo dice la tesi, che lo misura sui sognatori del dev (F33), non il testo.
"""

from __future__ import annotations

from hvdc.config import CATEGORIES
from hvdc.eval import indici as I
from hvdc.reporting.decoder import descrivi, frase

TITOLI = {"char": "Characters", "agg": "Aggression", "fri": "Friendliness", "sex": "Sexuality",
          "emot": "Emotions", "mf": "Misfortunes", "gf": "Good fortunes", "succ": "Successes",
          "fail": "Failures", "act": "Activities", "set": "Settings", "obj": "Objects",
          "mod": "Modifiers"}

#: le fasce dell'affidabilita' mostrate al lettore: scelta di presentazione, non di
#: misura, e il numero accanto resta quello vero
AFFIDABILITA = ((0.6, "good"), (0.4, "moderate"), (0.0, "low"))

#: che cosa misura ogni indice, per una frase di chi non conosce HVdC
INDICI_EN = {
    "maschi_pct": "male characters among the men and women",
    "familiarita_pct": "familiar characters among the human ones",
    "amici_pct": "friends and acquaintances among the human characters",
    "famiglia_pct": "family members among the human characters",
    "gruppi_pct": "groups among the human characters",
    "animali_pct": "animals among all characters",
    "aggr_amic_pct": "aggression among the dreamer's aggressive and friendly interactions",
    "befriender_pct": "friendly interactions the dreamer starts, among those involving them",
    "aggressore_pct": "aggressions the dreamer starts, among those involving them",
    "vittima_pct": "aggressions the dreamer suffers, among those involving them",
    "aggr_fisica_pct": "physical aggressions among all aggressions",
    "a_c": "aggressions per character",
    "f_c": "friendly interactions per character",
    "s_c": "sexual interactions per character",
    "interni_pct": "indoor settings among indoor and outdoor ones",
    "ambient_familiari_pct": "familiar settings among familiar and unfamiliar ones",
    "autonegativita_pct": "negative outcomes for the dreamer among all outcomes",
    "successo_pct": "successes among the dreamer's successes and failures",
    "sfortune_corporee_pct": "misfortunes to the body among all misfortunes",
    "torso_anatomia_pct": "torso and anatomy among body parts",
    "emozioni_negative_pct": "negative emotions among all emotions",
    "sogni_aggressione": "dreams with at least one aggression",
    "sogni_amicizia": "dreams with at least one friendly interaction",
    "sogni_sessualita": "dreams with at least one sexual interaction",
    "sogni_sfortuna": "dreams with at least one misfortune",
    "sogni_buona_sorte": "dreams with at least one good fortune",
    "sogni_successo": "dreams with at least one success",
    "sogni_fallimento": "dreams with at least one failure",
    "sogni_striving": "dreams with at least one success or failure",
}

_FASCE_EN = {"piccola": "small", "media": "medium", "grande": "large"}
_GRUPPI_EN = {"personaggi": "Characters", "interazioni": "Social interactions",
              "rapporti": "Interactions per character", "ambientazioni": "Settings",
              "se'": "Self-concept", "almeno uno": "Share of dreams with..."}


def affidabilita(f1):
    """La parola e il numero: "good (F1 0.63)"."""
    if f1 is None:
        return None
    parola = next(nome for soglia, nome in AFFIDABILITA if f1 >= soglia)
    return f"{parola} (F1 {f1:.2f})"


def _quota(x):
    return f"{x:.0%}" if x is not None else "n/a"


# --- il sogno -------------------------------------------------------------------

def resoconto_sogno(codici, evidenze=None, f1_dev=None, titolo=None):
    """Il resoconto di un sogno in testo semplice.

    `codici` e' `{categoria: [codice, ...]}`; `evidenze` la lista di
    `unita.evidenze_del_sogno` (categoria, codice, parole) nello stesso ordine; `f1_dev`
    `{categoria: F1 sul dev}` del sistema che ha predetto i codici.
    """
    per_codice = {}
    for e in evidenze or []:
        per_codice.setdefault((e["category"], e["code"]), []).append(e["evidence_spans"])
    righe = [titolo] if titolo else []
    for cat in CATEGORIES:
        lista = codici.get(cat) or []
        frasi = []
        for raw in lista:
            t = frase(cat, raw)
            if t is None:
                continue
            prove = per_codice.get((cat, raw), [])
            parole = prove.pop(0) if prove else None   # istanze ripetute, una alla volta
            prova = (" (in the text: " + ", ".join(f'"{w}"' for w in parole) + ")") if parole else ""
            frasi.append(f"  - {t}{prova}")
        if frasi:
            aff = affidabilita((f1_dev or {}).get(cat))
            righe.append(f"{TITOLI[cat]}" + (f" — model reliability: {aff}" if aff else "") + ":")
            righe.extend(frasi)
    scartati = descrivi(codici)["non_tradotti"]
    if scartati:
        righe.append(f"Not translated ({len(scartati)}): codes the grammar does not recognise, "
                     "left out rather than guessed.")
    if len(righe) == (1 if titolo else 0):
        righe.append("No codes.")
    return "\n".join(righe)


# --- il sognatore ---------------------------------------------------------------

def lettura_en(valore, norma):
    """La frase di un indice rispetto alla norma."""
    d = I.h(valore, norma)
    if d is None:
        return "no comparison with the norms (not a proportion)" if valore is not None else None
    f = I.fascia(d)
    if f == "piccola":
        return f"in line with the norms (h = {d:+.2f})"
    verso = "higher" if d > 0 else "lower"
    return f"{verso} than the norms, {_FASCE_EN[f]} difference (h = {d:+.2f})"


def profilo_sognatore(sogni, sesso, nome=None):
    """Il profilo di un sognatore dai codici di molti suoi sogni.

    `sogni` come in `indici.indici`: `(codici, is_9_cat)`; `sesso` "F" o "M", per le
    norme. Le differenze non piccole vengono prima, perche' sono cio' che il profilo ha
    da dire; le altre seguono, in una riga.
    """
    sogni = list(sogni)
    valori = I.indici(sogni)
    norme = I.NORME[sesso]
    norma_di = "women" if sesso == "F" else "men"
    righe = [f"Dream profile{' of ' + nome if nome else ''}: {len(sogni)} dreams, compared with "
             f"the Hall and Van de Castle norms for {norma_di}."]
    notevoli, in_linea, gruppo = [], [], None
    for nome_i, g in I.INDICI:
        v, n = valori.get(nome_i), norme.get(nome_i)
        if v is None:
            continue
        testo = f"{INDICI_EN[nome_i][0].upper() + INDICI_EN[nome_i][1:]}: {_quota(v) if nome_i not in ('a_c', 'f_c', 's_c') else f'{v:.2f}'}"
        if n is None:
            notevoli.append((g, f"{testo} (no published norm)"))
            continue
        d = I.h(v, n)
        norma = _quota(n) if nome_i not in ("a_c", "f_c", "s_c") else f"{n:.2f}"
        if d is not None and I.fascia(d) == "piccola":
            in_linea.append(INDICI_EN[nome_i])
        else:
            notevoli.append((g, f"{testo} against {norma}: {lettura_en(v, n)}"))
    for g, t in notevoli:
        if g != gruppo:
            righe.append(f"{_GRUPPI_EN[g]}:")
            gruppo = g
        righe.append(f"  - {t}")
    if in_linea:
        righe.append("In line with the norms: " + "; ".join(in_linea) + ".")
    return "\n".join(righe)
