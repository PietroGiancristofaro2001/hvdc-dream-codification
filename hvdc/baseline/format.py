"""Normalizza gli output grezzi della baseline Claude nel formato canonico.

La skill istruiva Claude a usare la notazione del manuale — `[Agente][Sottoclasse]
[Simbolo][Destinatario]`, cioe' `1MSA A3>D` — mentre il gold usa `3>|1MSA|D`.
Questo modulo fa la traduzione. Non e' un dettaglio: sessioni indipendenti hanno
prodotto serializzazioni diverse della stessa informazione, e un normalizzatore
che non le copra tutte penalizza il modello per errori che non ha commesso.

Due principi, dedotti dai difetti delle versioni precedenti:

1. **Non inventare e non scartare.** Un codice che non si riesce a convertire va
   restituito com'e' e *contato*, non silenziosamente eliminato (perdita di
   recall) ne' lasciato passare come se fosse valido (perdita di precisione).
   `normalize_codes` riporta sempre quanti codici ha convertito.
2. **Preservare tutto cio' che il modello ha espresso.** In particolare il simbolo
   di direzione: una versione precedente emetteva sempre `>`, rendendo
   irraggiungibili per costruzione i 494 codici gold con `R`, `=` o `*`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from hvdc.config import CATEGORIES
from hvdc.eval.codes import ACTOR, SPECIAL_CHAR, parse
from hvdc.paths import BASELINE_RAW_BATCHES, ensure_dirs, model_predictions

MODEL = "baseline"


@dataclass(frozen=True)
class Stages:
    """Quali trasformazioni il normalizzatore ha il permesso di applicare.

    Serve a rispondere a una domanda che la tesi deve poter reggere: *quanto del
    guadagno viene dal modello e quanto dal parser?* Disattivando gli stadi uno
    alla volta si misura il contributo di ciascuno.

    `rewrite` e' sempre attivo: e' la riscrittura pura del formato, biiettiva,
    che non aggiunge informazione. Gli altri tre fanno inferenze di grado
    crescente.
    """

    stray_d: bool = True      # scarta la D costante nel campo centrale
    repair: bool = True       # omoglifi cirillici, troncamento a 4 caratteri
    defragment: bool = True   # ricompone codici spezzati su piu' voci


FULL = Stages()

# --- forme osservate negli output ------------------------------------------

_A = ACTOR                      # personaggio, eventualmente congiunto con '+'
_CAT = "[AFS]"                  # lettera di categoria: Aggressive / Friendly / Sexual
_SYM = "[>R=*]"

#: `1MSA A3>D` — la notazione prescritta dalla skill, di gran lunga la piu' comune
_INIT_FIRST = re.compile(rf"^({_A}){_CAT}?(\d)({_SYM})({_A})$")
#: `1MKA>DS3` — sottoclasse attaccata al destinatario
_REC_LAST = re.compile(rf"^({_A})({_SYM})({_A}){_CAT}(\d)$")
#: `D>F4>1MKA` — tre campi separati da '>'. In un batch il campo centrale porta
#: una `D` spuria costante (`1FKA>DF4>D`), indipendente dai partecipanti: si scarta.
_THREE = re.compile(rf"^({_A})>D?{_CAT}(\d)({_SYM}?)>({_A})$")
#: variante senza la tolleranza per la D spuria, per misurarne il contributo
_THREE_STRICT = re.compile(rf"^({_A})>{_CAT}(\d)({_SYM}?)>({_A})$")
#: `1MSA A3*` — auto-diretta, un solo partecipante
_SELF = re.compile(rf"^({_A}){_CAT}?(\d)(\*)$")
#: gia' canonica
_CANON = re.compile(rf"^(\d)({_SYM})\|({_A})(?:\|({_A}))?$")

#: `V>1MKA>D` / `VD` / `V,D` — attivita'
_ACT_THREE = re.compile(rf"^([PMLVESAC])({_SYM})({_A})>({_A})$")
_ACT_TWO = re.compile(rf"^([PMLVESAC])({_A})$")
#: `DM` — attore prima della classe
_ACT_TWO_REV = re.compile(rf"^({_A})([PMLVESAC])$")
#: `V=D+1FKA` — simbolo con attori congiunti anziche' campi separati
_ACT_JOINT = re.compile(rf"^([PMLVESAC])({_SYM})({_A})$")
#: `DV>1MKA` — attore per primo, classe interattiva attaccata
_ACT_THREE_REV = re.compile(rf"^({_A})([PV])({_SYM})({_A})$")
#: `V>D,1FKA` — virgola come separatore fra attore e destinatario
_ACT_MIXED = re.compile(rf"^([PMLVESAC])({_SYM})({_A})\|({_A})$")

#: `HAD` / `APD` — emozione e personaggio senza separatore
_EMOT_GLUED = re.compile(rf"^(AN|AP|SD|CO|HA)({_A})$")

_OUTCOME_PREFIX = re.compile(r"^(?:SU|SC|FL|FA|GF|M[1-6])[,:]?\s*")
_MF_PREFIX = re.compile(r"^[MG]([1-6])[,:]?\s*")


def _strip(code: str) -> str:
    """Rimuove ogni spazio, anche interno.

    Gli spazi dentro i codici (`1MK A`, `D A7> 2JPA`) compaiono in 22 batch su 37
    e non portano informazione: sono rumore di formattazione.
    """
    return re.sub(r"\s+", "", code)


def normalize_interaction(code: str, stages: Stages = FULL) -> str | None:
    """Porta un'interazione al formato `[sottoclasse][simbolo]|[iniziatore]|[destinatario]`."""
    s = _strip(code)
    if _CANON.match(s):
        return s
    m = _INIT_FIRST.match(s)
    if m:
        return f"{m[2]}{m[3]}|{m[1]}|{m[4]}"
    m = _REC_LAST.match(s)
    if m:
        return f"{m[4]}{m[2]}|{m[1]}|{m[3]}"
    m = (_THREE if stages.stray_d else _THREE_STRICT).match(s)
    if m:
        return f"{m[2]}{m[3] or '>'}|{m[1]}|{m[4]}"
    m = _SELF.match(s)
    if m:
        return f"{m[2]}{m[3]}|{m[1]}"
    return None


def normalize_activity(code: str, stages: Stages = FULL) -> str | None:
    """Porta un'attivita' al formato `[classe][simbolo]|[attore]|[destinatario]`."""
    s = _strip(code).replace(",", "|")
    if parse("act", s).valid:
        return s
    m = _ACT_THREE.match(s)
    if m:
        return f"{m[1]}{m[2]}|{m[3]}|{m[4]}"
    m = _ACT_MIXED.match(s)
    if m:
        return f"{m[1]}{m[2]}|{m[3]}|{m[4]}"
    m = _ACT_TWO.match(s)
    if m:
        return f"{m[1]}|{m[2]}"
    m = _ACT_THREE_REV.match(s)
    if m:
        return f"{m[2]}{m[3]}|{m[1]}|{m[4]}"
    m = _ACT_TWO_REV.match(s)
    if m:
        return f"{m[2]}|{m[1]}"
    m = _ACT_JOINT.match(s)
    if m:
        cls, sym, actors = m[1], m[2], m[3].split("+")
        # due attori e classe interattiva: sono i due campi di un'attivita' reciproca
        if len(actors) == 2 and cls in "PV":
            return f"{cls}{sym}|{actors[0]}|{actors[1]}"
        # un solo attore con un simbolo e' un'interazione incompleta: scartare il
        # simbolo inventerebbe un'attivita' non interattiva che il modello non ha
        # espresso. Meglio non convertire e lasciare che il frammento si ricomponga
        # con l'elemento successivo.
        return None
    return None


#: omoglifi cirillici indistinguibili dalle lettere latine
_HOMOGLYPHS = str.maketrans({"А": "A", "Е": "E", "М": "M", "О": "O",
                             "С": "C", "Р": "P", "Т": "T", "В": "B"})
_FIVE_CHAR = re.compile(r"\d[A-Z]{4}")


def _repair(code: str) -> str:
    """Ripara difetti tipografici, senza inventare informazione.

    Due soli interventi: gli omoglifi cirillici tornano latini, e un token
    personaggio di cinque caratteri viene troncato a quattro *solo se* i primi
    quattro formano un codice valido. `1MOPA` resta intatto, perche' non e' chiaro
    quale carattere sia di troppo.
    """
    out = code.translate(_HOMOGLYPHS)

    def fix(m):
        tok = m.group(0)
        return tok[:4] if parse("char", tok[:4]).valid else tok

    return _FIVE_CHAR.sub(fix, out)


def normalize_code(category: str, code: str, stages: Stages = FULL,
                   _repaired: bool = False) -> str | None:
    """Converte un codice nella forma canonica, o None se non ci riesce."""
    s = _strip(code)
    if not s:
        return None

    if category in ("agg", "fri", "sex", "act"):
        fn = normalize_activity if category == "act" else normalize_interaction
        out = fn(s, stages)
        if out is None and stages.repair and not _repaired:
            fixed = _repair(s)
            if fixed != s:
                out = fn(fixed, stages)
        # il risultato passa comunque dalla grammatica: nessuna via d'uscita
        # puo' restituire un codice non valido
        return out if out is not None and parse(category, out).valid else None

    if category == "emot":
        s = s.replace(",", "|").replace(";", "|")
        m = _EMOT_GLUED.match(s)
        if m:
            s = f"{m[1]}|{m[2]}"

    elif category == "mf":
        # `M1,D` -> `1|D`; la lettera di categoria e' implicita nel campo JSON
        s = _MF_PREFIX.sub(r"\1,", s).replace(",", "|")

    elif category in ("succ", "gf", "fail"):
        # `SU,D` / `FL,D` / `GF,D` -> `D`: resta solo il personaggio
        s = _OUTCOME_PREFIX.sub("", s)
        if "," in s and "+" not in s:
            s = s.split(",")[-1]
        s = s.replace(",", "+")

    elif category == "char":
        s = s.upper()

    if parse(category, s).valid:
        return s
    # ripiego: si riprova una volta sola, sul codice riparato
    if stages.repair and not _repaired:
        fixed = _repair(_strip(code))
        if fixed != _strip(code):
            return normalize_code(category, fixed, stages, _repaired=True)
    return None


#: massimo numero di elementi che possono comporre un solo codice
#: (classe, attore, destinatario)
_MAX_FRAGMENTS = 3


def defragment(category: str, codes: list[str], stages: Stages = FULL) -> list[str | None]:
    """Ricompone i codici spezzati su piu' elementi della lista.

    Diverse sessioni hanno serializzato un singolo codice come piu' voci
    separate: `["M", "D", "P", "2JUA"]` sono due attivita', non quattro codici, e
    `["AP", "D", "HA", "D"]` sono due emozioni. E' lo stesso difetto che la
    documentazione originale chiamava *emotion-character pairs split*.

    La ricomposizione e' prudente: un elemento gia' valido da solo non viene mai
    fuso con i vicini, e si accorpa solo quando la giunzione produce un codice
    conforme alla grammatica.

    Ritorna coppie `(normalizzato, testo_originale)`; il primo elemento e' None
    quando la conversione non riesce. La lista puo' essere piu' corta dell'input,
    proprio perche' piu' voci possono confluire in un solo codice.
    """
    if not stages.defragment:
        return [(normalize_code(category, str(x), stages), _strip(str(x))) for x in codes]

    out: list[tuple[str | None, str]] = []
    i = 0
    while i < len(codes):
        single = normalize_code(category, str(codes[i]), stages)
        if single is not None:      # gia' valido: non toccare
            out.append((single, str(codes[i])))
            i += 1
            continue

        merged = None
        for length in range(2, min(_MAX_FRAGMENTS, len(codes) - i) + 1):
            window = [_strip(str(x)) for x in codes[i:i + length]]
            for joined in ("|".join(window), "".join(window)):
                merged = normalize_code(category, joined, stages)
                if merged is not None:
                    break
            if merged is not None:
                out.append((merged, " ".join(window)))
                i += length
                break
        if merged is None:
            out.append((None, _strip(str(codes[i]))))
            i += 1
    return out


def normalize_codes(codes: dict[str, list[str]],
                    stages: Stages = FULL) -> tuple[dict[str, list[str]], Counter, Counter]:
    """Normalizza un oggetto di codici.

    Ritorna i codici convertiti, il conteggio dei convertiti per categoria e
    quello dei non convertibili. Un codice non convertibile viene comunque
    conservato nella sua forma originale ripulita dagli spazi: e' una predizione
    che il modello ha fatto, e va giudicata, non nascosta.
    """
    out, ok, bad = {c: [] for c in CATEGORIES}, Counter(), Counter()
    for cat in CATEGORIES:
        for norm, raw in defragment(cat, codes.get(cat) or [], stages):
            if norm is None:
                bad[cat] += 1
                out[cat].append(raw)
            else:
                ok[cat] += 1
                out[cat].append(norm)
    return out, ok, bad


def load_batches() -> tuple[list[dict], Counter]:
    """Carica i 37 batch grezzi, tollerando le forme diverse in cui sono salvati."""
    dreams, shapes = [], Counter()
    for path in sorted(BASELINE_RAW_BATCHES.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            # due batch incapsulano la risposta in un oggetto: iterare sulle sue
            # chiavi e' il bug che nella pipeline precedente costo' 91 sogni
            batch = data.get("dreams", [])
            shapes["oggetto"] += 1
        else:
            batch = data
            shapes["lista"] += 1
        for d in batch:
            if isinstance(d, dict) and d.get("dream_id"):
                dreams.append({**d, "_batch": path.stem[-3:]})
    return dreams, shapes


def process_batches() -> pd.DataFrame:
    ensure_dirs()
    dreams, shapes = load_batches()
    print(f"batch letti: {dict(shapes)}  |  predizioni: {len(dreams)}")

    rows, ok_tot, bad_tot = [], Counter(), Counter()
    for d in dreams:
        norm, ok, bad = normalize_codes(d.get("codes") or {})
        ok_tot += ok
        bad_tot += bad
        row = {"dream_id": d["dream_id"], "batch": d["_batch"],
               "n_codes": sum(len(v) for v in norm.values())}
        row.update({c: json.dumps(norm[c]) for c in CATEGORIES})
        rows.append(row)

    df = pd.DataFrame(rows).drop_duplicates(subset=["dream_id"], keep="last")

    total = sum(ok_tot.values()) + sum(bad_tot.values())
    print(f"codici normalizzati: {sum(ok_tot.values())}/{total} "
          f"({100 * sum(ok_tot.values()) / total:.1f}%)")
    if bad_tot:
        print("  non convertibili:", dict(bad_tot.most_common()))

    out = model_predictions(MODEL)
    df.to_csv(out, index=False)
    print(f"salvato in {out} ({len(df)} predizioni)")
    return df


def main():
    process_batches()


if __name__ == "__main__":
    main()
