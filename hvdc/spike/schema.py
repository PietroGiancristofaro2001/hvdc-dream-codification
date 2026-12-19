"""Schema di output HVdC per il decoding vincolato.

PROVVISORIO. Serve allo spike per avere qualcosa da imporre al decoder; la
versione definitiva nasce alla Sessione 13, quando si fissa il formato di
addestramento. Qui interessa una sola domanda: il decoding vincolato riesce a
produrre JSON valido su questa forma, per entrambe le architetture.

Due schemi e non uno, per la ragione registrata in knowledge_base.md, sezione 9: i
sogni delle collection individuali sono annotati per 9 categorie, quelli
normativi per 13. Un campo vuoto in un sogno a 9 categorie insegnerebbe al
modello che quelle categorie sono *assenti* invece che *non note*.
"""

from typing import List

from pydantic import BaseModel, Field

from hvdc.config import CATEGORIES, CATEGORIES_9


def _model(name: str, categories) -> type[BaseModel]:
    return type(name, (BaseModel,), {
        "__annotations__": {c: List[str] for c in categories},
        **{c: Field(default_factory=list) for c in categories},
        "model_config": {"extra": "forbid"},
    })


#: 9 categorie: tutte le collection tranne le due normative
HVdCOutput9 = _model("HVdCOutput9", CATEGORIES_9)

#: 13 categorie: solo norms-f e norms-m
HVdCOutput13 = _model("HVdCOutput13", CATEGORIES)


def schema_for(is_9_category_only: bool) -> type[BaseModel]:
    return HVdCOutput9 if is_9_category_only else HVdCOutput13


# --- schema limitato --------------------------------------------------------
#
# La Sessione 8 ha mostrato che uno schema con `List[str]` non forza la
# terminazione: la stringa e' illimitata, il modello ci resta dentro e sbatte
# contro il budget di token a struttura aperta (F12).
#
# Qui il vincolo si sposta dentro lo schema invece di essere una regex scritta
# a mano e passata a parte -- quella outlines l'ha rifiutata, mentre il
# percorso JSON-schema funziona. Ogni codice deve rispettare il pattern della
# grammatica, e la lista ha un tetto: il linguaggio diventa finito.

from typing import Annotated

from pydantic import StringConstraints

from hvdc.eval import codes as _K

# Il tetto sulla lista non e' piu' definito qui: sta in `hvdc.config`, ed e'
# ricavato dal solo fold di train alla Sessione 11. Lo spike ne aveva una copia
# calcolata sul corpus intero, test set compreso -- piccola, ma una fuga di
# informazione dal test verso un iperparametro del modello.
from hvdc.config import MAX_CODICI  # noqa: E402

#: pattern di un codice personaggio, derivato dalle costanti della grammatica
CHAR_PATTERN = (f"^(?:[{_K.COUNT}][{_K.GENDER}][{_K.IDENTITY}][{_K.AGE}]"
                f"|[{_K.COUNT}](?:{'|'.join(_K.SPECIAL_CHAR)}))$")

CodiceChar = Annotated[str, StringConstraints(pattern=CHAR_PATTERN)]


class CharLimitato(BaseModel):
    """Solo la categoria char, con contenuto e cardinalita' vincolati.

    Serve alla prova di fattibilita': se outlines accetta questo, il vincolo
    grammaticale e' praticabile e la scelta se usarlo passa alla Sessione 13.
    """

    char: List[CodiceChar] = Field(default_factory=list, max_length=MAX_CODICI)

    model_config = {"extra": "forbid"}
