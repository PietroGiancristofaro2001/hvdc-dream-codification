"""Lo schema di uscita HVdC, definitivo (Sessione 13).

Sostituisce quello provvisorio di `hvdc/spike/schema.py`, che esisteva per una
sola domanda -- il decoding vincolato e' praticabile su entrambe le
architetture? -- e ne copriva la sola categoria `char`.

**Due schemi e non uno.** I sogni delle collection individuali sono annotati per
9 categorie, i normativi per 13. Un campo vuoto in un sogno a 9 categorie
insegnerebbe che quelle categorie sono *assenti* invece che *non note*, e
sopprimerebbe proprio le quattro che la baseline gestisce meglio.

**I pattern vengono dalla grammatica, non riscritti qui.** `hvdc/eval/codes.py`
e' l'unico posto dove la sintassi HVdC e' definita, ed e' verificata contro il
corpus: tutti i 25.017 codici gold si parsano. Riscrivere le stesse regole in
un secondo posto vorrebbe dire tenerle allineate a mano, e quando divergessero
il vincolo permetterebbe codici che il valutatore considera invalidi -- o
vieterebbe codici veri.

**Il tetto sulle liste rende il linguaggio finito.** Senza, il modello resta
dentro una struttura aperta fino a esaurire il budget di token: la Sessione 8 ha
misurato che uno schema con `List[str]` non forza la terminazione ([F12]).
`MAX_CODICI` sta in `config.py` ed e' ricavato dal solo fold di train.
"""

from typing import Annotated, List

from pydantic import BaseModel, Field, StringConstraints

from hvdc.config import CATEGORIES, CATEGORIES_9, MAX_CODICI
from hvdc.eval import codes as K


def _pattern(categoria):
    """La regex della categoria, presa dalla grammatica e non riscritta."""
    if categoria == "char":
        # due forme alternative: persona a quattro posizioni, oppure animale e
        # creatura, che usano il solo conteggio e non si decompongono
        return (f"(?:{K._CHAR_PERSON.pattern.strip('^$')}"
                f"|{K._CHAR_SPECIAL.pattern.strip('^$')})")
    if categoria in ("agg", "fri", "sex"):
        return K._INTERACTION.pattern.strip("^$")
    if categoria == "emot":
        return K._EMOT.pattern.strip("^$")
    if categoria == "mf":
        return K._MF.pattern.strip("^$")
    if categoria == "act":
        return K._ACT.pattern.strip("^$")
    if categoria == "set":
        return K._SET.pattern.strip("^$")
    if categoria == "mod":
        return K._MOD.pattern.strip("^$")
    if categoria == "obj":
        # niente struttura interna: un elenco chiuso di 25 classi
        return "(?:" + "|".join(sorted(K.OBJ_CLASSES)) + ")"
    if categoria in K.OUTCOME_CATEGORIES:
        return K._OUTCOME.pattern.strip("^$")
    raise ValueError(f"categoria senza pattern: {categoria}")


#: un tipo stringa vincolato per categoria
TIPI = {c: Annotated[str, StringConstraints(pattern=f"^{_pattern(c)}$")]
        for c in CATEGORIES}


def _modello(nome, categorie):
    return type(nome, (BaseModel,), {
        "__annotations__": {c: List[TIPI[c]] for c in categorie},
        **{c: Field(default_factory=list, max_length=MAX_CODICI)
           for c in categorie},
        "model_config": {"extra": "forbid"},
    })


#: 9 categorie: tutte le collection tranne le due normative
HVdCOutput9 = _modello("HVdCOutput9", CATEGORIES_9)

#: 13 categorie: solo norms-f e norms-m
HVdCOutput13 = _modello("HVdCOutput13", CATEGORIES)


def schema_for(is_9_category_only):
    return HVdCOutput9 if is_9_category_only else HVdCOutput13
