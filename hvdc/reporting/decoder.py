"""Dal codice HVdC alla frase: `1MKA` diventa "a man the dreamer knows".

Le frasi si costruiscono pezzo per pezzo dalla grammatica di `hvdc.eval.codes`,
con un vocabolario fisso: nessun modello linguistico, quindi nessun fatto che il
codice non contenga. Un codice non valido non si traduce -- `frase` ritorna None --
invece di essere indovinato: il resoconto deve dire solo cio' che il codice dice.

Ogni voce del vocabolario riassume la definizione ufficiale della sua classe nelle
regole di codifica di Hall e Van de Castle (<https://dreams.ucsc.edu/Coding/>,
verificate il 2026-10-31). Le frasi sono in inglese: la riscrittura in altre lingue
e' lo strato successivo (Task 8), con il suo controllo di fedelta'.
"""

from __future__ import annotations

from hvdc.eval.codes import DREAMER, UNKNOWN, parse, parse_character, split_actor

# --- personaggi --------------------------------------------------------------

#: (singolare, plurale) per sesso ed eta'
PERSONE = {
    ("M", "A"): ("man", "men"), ("M", "T"): ("teenage boy", "teenage boys"),
    ("M", "C"): ("boy", "boys"), ("M", "B"): ("baby boy", "baby boys"),
    ("F", "A"): ("woman", "women"), ("F", "T"): ("teenage girl", "teenage girls"),
    ("F", "C"): ("girl", "girls"), ("F", "B"): ("baby girl", "baby girls"),
    ("I", "A"): ("person", "people"), ("I", "T"): ("teenager", "teenagers"),
    ("I", "C"): ("child", "children"), ("I", "B"): ("baby", "babies"),
    ("J", "A"): ("person", "men and women"), ("J", "T"): ("teenager", "teenage boys and girls"),
    ("J", "C"): ("child", "boys and girls"), ("J", "B"): ("baby", "babies"),
}
#: la famiglia del sognatore: (singolare, plurale)
FAMIGLIA = {
    "F": ("father", "fathers"), "M": ("mother", "mothers"), "X": ("parents", "parents"),
    "B": ("brother", "brothers"), "T": ("sister", "sisters"), "H": ("husband", "husbands"),
    "W": ("wife", "wives"), "A": ("son", "sons"), "D": ("daughter", "daughters"),
    "C": ("child", "children"), "I": ("baby", "babies"), "Y": ("family member", "family members"),
}
#: le altre identita': cosa si aggiunge al nome
IDENTITA = {
    "R": "related to the dreamer",
    "K": "the dreamer knows",
    "P": "who is prominent or fictional",
    "O": "identified by occupation",
    "E": "identified by ethnicity, nationality or region",
    "S": "the dreamer does not know",
    "U": "of uncertain identity",
}
ETA = {"T": ("a teenager", "teenagers"), "C": ("a child", "children"), "B": ("a baby", "babies")}
#: la posizione del numero, oltre a singolo e gruppo
STATO = {"3": "dead in the dream", "4": "dead in the dream", "5": "imaginary",
         "6": "imaginary", "7": "before a transformation", "8": "after a transformation"}
PLURALI = set("246")


def _art(parola: str) -> str:
    return ("an " if parola[0] in "aeiou" else "a ") + parola


def personaggio(codice: str) -> str | None:
    """Un codice personaggio in parole. None se non e' un personaggio valido."""
    p = parse_character(codice.strip())
    if p is None or p["special"] in (DREAMER, UNKNOWN):
        return None
    n = p["count"]
    plurale = n in PLURALI
    if p["special"]:
        nome = "animal" if p["special"] == "ANI" else "creature"
        testo = f"a group of {nome}s" if plurale else _art(nome)
    elif p["identity"] in FAMIGLIA:
        rel = FAMIGLIA[p["identity"]][plurale or p["identity"] == "X"]
        testo = f"the dreamer's {rel}"
        if p["age"] in ETA and p["identity"] not in "CI":
            testo += f", {ETA[p['age']][plurale]}"
    else:
        nome = PERSONE[p["gender"], p["age"]][plurale]
        testo = f"a group of {nome}" if plurale else _art(nome)
        testo += " " + IDENTITA[p["identity"]]
    if n in STATO:
        testo += f" ({STATO[n]})"
    return testo


def attore(campo: str | None) -> str | None:
    """Un campo di partecipanti -- `D`, `Q`, `1MKA`, `D+2FDA` -- in parole."""
    parti = []
    for x in split_actor(campo):
        if x == DREAMER:
            parti.append("the dreamer")
        elif x == UNKNOWN:
            parti.append("someone unidentified")
        else:
            t = personaggio(x)
            if t is None:
                return None
            parti.append(t)
    return " and ".join(parti) if parti else None


# --- interazioni e attivita' ---------------------------------------------------

INTERAZIONI = {
    "agg": {"1": "covert hostility", "2": "verbal or expressive aggression",
            "3": "rejection, exploitation or control", "4": "serious threat or accusation",
            "5": "theft or destruction of possessions", "6": "chasing, confining or coercion",
            "7": "physical attack", "8": "killing"},
    "fri": {"1": "covert friendliness", "2": "verbal or gestural friendliness",
            "3": "gift or loan", "4": "help or protection",
            "5": "invitation to a shared activity", "6": "friendly physical contact",
            "7": "wish for a lasting close relationship"},
    "sex": {"1": "sexual thoughts or fantasies", "2": "sexual overture", "3": "kissing",
            "4": "sexual contact short of intercourse", "5": "sexual intercourse"},
}
ATTIVITA = {"P": "physical activity", "M": "movement", "L": "change of location",
            "V": "verbal activity", "E": "expressive communication (laughing, crying)",
            "S": "seeing", "A": "hearing", "C": "thinking"}


def _diretta(nome, simbolo, a, b):
    """La frase di un'interazione secondo il simbolo: diretta, ricambiata, mutua,
    rivolta a se'."""
    if simbolo == ">":
        return f"{nome} by {a} toward {b}"
    if simbolo == "R":
        return f"{nome} by {a} toward {b}, returned"
    if simbolo == "=":
        return f"mutual {nome} between {a} and {b}"
    return f"{nome} by {a} toward themself"


# --- il resto ------------------------------------------------------------------

EMOZIONI = {"AN": "anger", "AP": "apprehension (fear, anxiety)", "SD": "sadness",
            "CO": "confusion", "HA": "happiness"}
SFORTUNE = {"1": "an obstacle, being lost or being late", "2": "falling or nearly falling",
            "3": "a threat from the environment", "4": "an accident, or a possession lost or damaged",
            "5": "injury or illness", "6": "death"}
ESITI = {"succ": "success after deliberate effort by {}",
         "fail": "failure despite deliberate effort by {}",
         "gf": "good fortune for {}"}
LUOGHI = {"I": "an indoor setting", "O": "an outdoor setting",
          "A": "a setting not clearly indoor or outdoor"}
FAMILIARITA = {"F": "familiar to the dreamer", "D": "familiar but distorted",
               "G": "a real place identified geographically", "U": "unfamiliar to the dreamer",
               "Q": "of uncertain familiarity"}
OGGETTI = {
    "AR": "a residential building or room", "AV": "a building or room for work",
    "AE": "a place of entertainment", "AI": "an institutional building",
    "AD": "an architectural detail (door, window, floor)", "AB": "building materials",
    "AM": "another building or structure", "HH": "a household object", "FO": "food or drink",
    "IT": "a tool", "IW": "a weapon", "IR": "an object for recreation (sport, games, music)",
    "TR": "a means of travel", "ST": "a street or road", "RG": "a region (park, city, yard)",
    "NA": "nature (plants, terrain, weather)", "BH": "a part of the head",
    "BE": "an arm, leg or other extremity", "BT": "the torso", "BA": "an internal body part",
    "BS": "a sexual or excretory body part", "CL": "clothing", "CM": "an object for communication",
    "MO": "money", "MS": "a miscellaneous object",
}
MODIFICATORI = {
    "C+": "coloured", "C-": "black, white or grey", "S+": "large", "S-": "small",
    "A+": "old", "A-": "young or new", "D+": "full or crowded", "D-": "empty",
    "T+": "warm or hot", "T-": "cool or cold", "V+": "fast", "V-": "slow",
    "L+": "straight", "L-": "curved or crooked", "I+": "intense or strong", "I-": "weak",
    "E+": "good or beautiful", "E-": "bad or ugly",
}


def frase(categoria: str, codice: str) -> str | None:
    """Il codice di una categoria in una frase. None se il codice non e' valido."""
    c = parse(categoria, codice)
    if not c.valid:
        return None
    k = c.component
    if categoria == "char":
        t = personaggio(codice)
    elif categoria in INTERAZIONI:
        a, b = attore(k("initiator")), attore(k("recipient")) if k("recipient") else None
        t = None if a is None or (k("recipient") and b is None) else \
            _diretta(INTERAZIONI[categoria][k("subclass")], k("symbol"), a, b)
    elif categoria == "act":
        a = attore(k("actor"))
        if a is None:
            return None
        nome = ATTIVITA[k("activity")]
        if k("recipient"):
            b = attore(k("recipient"))
            t = None if b is None else _diretta(nome, k("symbol"), a, b)
        else:
            t = f"{nome} by {a}"
    elif categoria == "emot":
        a = attore(k("character"))
        t = None if a is None else f"{EMOZIONI[k('emotion')]} felt by {a}"
    elif categoria == "mf":
        a = attore(k("character"))
        t = None if a is None else f"misfortune, {SFORTUNE[k('subclass')]}, for {a}"
    elif categoria in ESITI:
        a = attore(k("character"))
        t = None if a is None else ESITI[categoria].format(a)
    elif categoria == "set":
        if codice.strip() == "NS":
            t = "no setting described"
        else:
            t = f"{LUOGHI[k('location')]}, {FAMILIARITA[k('familiarity')]}"
    elif categoria == "obj":
        t = OGGETTI[codice.strip()]
    elif categoria == "mod":
        t = f"something described as {MODIFICATORI[codice.strip()]}"
    else:
        return None
    return t[0].upper() + t[1:] if t else None


def descrivi(codici: dict[str, list[str]]) -> dict:
    """Un sogno: `{categoria: [frasi]}` per le categorie con codici, e i codici che
    non si sono potuti tradurre, che il resoconto deve dichiarare, non nascondere."""
    frasi, scartati = {}, []
    for cat, lista in codici.items():
        for raw in lista or []:
            t = frase(cat, raw)
            if t is None:
                scartati.append((cat, raw))
            else:
                frasi.setdefault(cat, []).append(t)
    return {"frasi": frasi, "non_tradotti": scartati}
