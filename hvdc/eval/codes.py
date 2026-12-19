"""Grammatica dei codici HVdC: parsing, decomposizione, validazione.

Implementa il formato canonico documentato in `docs/code_syntax.md`, cioe' quello
del corpus gold. Ogni modulo che tocca i codici passa da qui: le metriche
strutturali hanno bisogno dei componenti, l'HCS dei personaggi referenziati, il
normalizzatore della baseline della forma di destinazione.

Invariante verificata sul corpus: tutti i codici gold sono parsabili.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from hvdc.config import CATEGORIES

# --- alfabeti ---------------------------------------------------------------

COUNT = "12345678"
GENDER = "MFJI"
IDENTITY = "FMXBTHWADCIYRKPOESU"
AGE = "ATCB"

#: suffissi che NON si decompongono: animali e creature usano solo il conteggio
SPECIAL_CHAR = ("ANI", "CZZ", "CCZ")

SYMBOLS = ">R=*"
EMOTIONS = ("AN", "AP", "SD", "CO", "HA")
MF_SUBCLASSES = "123456"
ACT_CLASSES = "PMLVESAC"
#: solo attivita' fisiche e verbali possono essere interattive
ACT_INTERACTIVE = "PV"

SET_LOCATION = "IOA"
SET_FAMILIARITY = "FDGUQ"
MOD_SCALES = "CSADTVLIE"
OBJ_CLASSES = (
    "AR AV AE AI AD AB AM HH FO IT IW IR TR ST RG NA BH BE BT BA BS CL CM MO MS"
).split()
#: le tre famiglie del manuale che raggruppano piu' classi: architettura,
#: attrezzi, corpo. Le altre classi sono famiglia di se stesse -- la prima
#: lettera non basta, CL e CM o MO e MS non hanno niente in comune
OBJ_FAMILIES = {"A": "architecture", "I": "implements", "B": "body"}


def obj_family(code: str) -> str:
    return OBJ_FAMILIES.get(code[0], code)

DREAMER = "D"
UNKNOWN = "Q"

# --- espressioni regolari ---------------------------------------------------

_CHAR_PERSON = re.compile(rf"^([{COUNT}])([{GENDER}])([{IDENTITY}])([{AGE}])$")
_CHAR_SPECIAL = re.compile(rf"^([{COUNT}])({'|'.join(SPECIAL_CHAR)})$")

_ACTOR_ONE = rf"(?:{DREAMER}|{UNKNOWN}|[{COUNT}](?:[{GENDER}][{IDENTITY}][{AGE}]|{'|'.join(SPECIAL_CHAR)}))"
ACTOR = rf"{_ACTOR_ONE}(?:\+{_ACTOR_ONE})*"

_INTERACTION = re.compile(rf"^([1-8])([{re.escape(SYMBOLS)}])\|({ACTOR})(?:\|({ACTOR}))?$")
_EMOT = re.compile(rf"^({'|'.join(EMOTIONS)})\|({ACTOR})$")
_MF = re.compile(rf"^([{MF_SUBCLASSES}])\|({ACTOR})$")
_ACT = re.compile(rf"^([{ACT_CLASSES}])([{re.escape(SYMBOLS)}]?)\|({ACTOR})(?:\|({ACTOR}))?$")
_OUTCOME = re.compile(rf"^({ACTOR})$")
_SET = re.compile(rf"^(?:NS|[{SET_LOCATION}][{SET_FAMILIARITY}])$")
_MOD = re.compile(rf"^([{MOD_SCALES}])([+-])$")

#: categorie con struttura interna, e i componenti su cui si calcolano le
#: sub-metriche strutturali
COMPONENTS = {
    "char": ("count", "gender", "identity", "age"),
    "agg": ("subclass", "symbol", "initiator", "recipient"),
    "fri": ("subclass", "symbol", "initiator", "recipient"),
    "sex": ("subclass", "symbol", "initiator", "recipient"),
    "emot": ("emotion", "character"),
    "mf": ("subclass", "character"),
    "act": ("activity", "symbol", "actor", "recipient"),
    "set": ("location", "familiarity"),
    "mod": ("scale", "polarity"),
    # aggiunto il 2026-10-31: la famiglia da' credito a chi riconosce un edificio
    # e sbaglia quale; la classe e' il codice intero, cioe' la F1 esatta
    "obj": ("family", "class"),
}

OUTCOME_CATEGORIES = ("succ", "gf", "fail")


@dataclass(frozen=True)
class Code:
    """Un codice HVdC parsato.

    `parts` contiene i componenti per le metriche strutturali; `actors` i
    personaggi referenziati, usati dall'HCS. Un codice non parsabile ha
    `valid=False` e `parts` vuoto, ma resta confrontabile per stringa.
    """

    category: str
    raw: str
    valid: bool
    parts: dict[str, str | None] = field(default_factory=dict)
    actors: tuple[str, ...] = ()

    def component(self, name: str) -> str | None:
        return self.parts.get(name)


def split_actor(actor: str | None) -> tuple[str, ...]:
    """Scompone un attore congiunto (`D+1MKA`) nei singoli personaggi."""
    return tuple(p for p in actor.split("+") if p) if actor else ()


def parse_character(code: str) -> dict[str, str | None] | None:
    """Decompone un codice personaggio nei quattro slot.

    Ritorna None se il codice non e' un personaggio. Animali e creature
    (`1ANI`, `1CZZ`) hanno solo il conteggio: gli altri slot restano None,
    perche' leggerli posizionalmente produrrebbe valori inesistenti.
    """
    if code == DREAMER:
        return {"count": None, "gender": None, "identity": None, "age": None, "special": DREAMER}
    if code == UNKNOWN:
        return {"count": None, "gender": None, "identity": None, "age": None, "special": UNKNOWN}
    m = _CHAR_SPECIAL.match(code)
    if m:
        return {"count": m[1], "gender": None, "identity": None, "age": None, "special": m[2]}
    m = _CHAR_PERSON.match(code)
    if m:
        return {"count": m[1], "gender": m[2], "identity": m[3], "age": m[4], "special": None}
    return None


def parse(category: str, raw: str) -> Code:
    """Parsa un codice nella categoria data. Non solleva mai: vedi `Code.valid`."""
    if category not in CATEGORIES:
        raise ValueError(f"categoria sconosciuta: {category!r}")
    code = raw.strip()
    bad = Code(category, raw, valid=False)

    if category == "char":
        p = parse_character(code)
        # il sognatore non e' mai un personaggio, e Q non compare da solo
        if p is None or p["special"] in (DREAMER, UNKNOWN):
            return bad
        return Code(category, raw, True, {k: p[k] for k in COMPONENTS["char"]}, (code,))

    if category in ("agg", "fri", "sex"):
        m = _INTERACTION.match(code)
        if not m:
            return bad
        sub, sym, init, rec = m[1], m[2], m[3], m[4]
        # solo l'auto-diretto puo' avere un partecipante solo
        if (rec is None) != (sym == "*"):
            return bad
        parts = {"subclass": sub, "symbol": sym, "initiator": init, "recipient": rec}
        return Code(category, raw, True, parts, split_actor(init) + split_actor(rec))

    if category == "emot":
        m = _EMOT.match(code)
        if not m:
            return bad
        return Code(category, raw, True, {"emotion": m[1], "character": m[2]}, split_actor(m[2]))

    if category == "mf":
        m = _MF.match(code)
        if not m:
            return bad
        return Code(category, raw, True, {"subclass": m[1], "character": m[2]}, split_actor(m[2]))

    if category == "act":
        m = _ACT.match(code)
        if not m:
            return bad
        cls, sym, actor, rec = m[1], m[2] or None, m[3], m[4]
        # interattiva solo con destinatario e simbolo, e solo per P e V
        if rec is not None and (cls not in ACT_INTERACTIVE or sym is None):
            return bad
        if rec is None and sym is not None:
            return bad
        parts = {"activity": cls, "symbol": sym, "actor": actor, "recipient": rec}
        return Code(category, raw, True, parts, split_actor(actor) + split_actor(rec))

    if category in OUTCOME_CATEGORIES:
        if not _OUTCOME.match(code):
            return bad
        return Code(category, raw, True, {"character": code}, split_actor(code))

    if category == "set":
        if not _SET.match(code):
            return bad
        loc, fam = (code, None) if code == "NS" else (code[0], code[1])
        return Code(category, raw, True, {"location": loc, "familiarity": fam}, ())

    if category == "mod":
        m = _MOD.match(code)
        if not m:
            return bad
        return Code(category, raw, True, {"scale": m[1], "polarity": m[2]}, ())

    if category == "obj":
        if code not in OBJ_CLASSES:
            return bad
        return Code(category, raw, True, {"family": obj_family(code), "class": code}, ())

    return bad


def parse_all(codes: dict[str, list[str]]) -> dict[str, list[Code]]:
    """Parsa un intero oggetto di codici, categoria per categoria."""
    return {c: [parse(c, x) for x in codes.get(c, []) or []] for c in CATEGORIES}


def referenced_characters(parsed: dict[str, list[Code]]) -> list[tuple[str, str]]:
    """Tutti i personaggi citati fuori da CHAR, come coppie (categoria, codice).

    E' la base dell'HCS: ognuno di questi deve essere il sognatore, un ignoto, o
    comparire nella lista CHAR dello stesso sogno.
    """
    out = []
    for cat, codes in parsed.items():
        if cat == "char":
            continue
        for c in codes:
            out += [(cat, a) for a in c.actors]
    return out
