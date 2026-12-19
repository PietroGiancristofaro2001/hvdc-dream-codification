"""Test dello spike di fattibilita' -- solo la logica che non richiede GPU."""

import pytest

from hvdc.config import CATEGORIES, CATEGORIES_9, HF_MODELS, HF_REVISIONS
from hvdc.spike import feasibility as F
from hvdc.spike.schema import HVdCOutput9, HVdCOutput13, schema_for


# --- schema di output -------------------------------------------------------

def test_i_due_schemi_hanno_le_categorie_giuste():
    assert list(HVdCOutput9.model_fields) == CATEGORIES_9
    assert list(HVdCOutput13.model_fields) == CATEGORIES


def test_lo_schema_a_9_non_espone_le_quattro_non_annotate():
    """Un campo vuoto insegnerebbe 'assente' dove il vero valore e' 'non noto'."""
    for c in ("mod", "obj", "act", "set"):
        assert c not in HVdCOutput9.model_fields


def test_schema_for_sceglie_in_base_allo_scope():
    assert schema_for(True) is HVdCOutput9
    assert schema_for(False) is HVdCOutput13


def test_lo_schema_e_serializzabile_come_json_schema():
    """E' cio' che il decoding vincolato riceve in ingresso."""
    js = HVdCOutput9.model_json_schema()
    assert set(js["properties"]) == set(CATEGORIES_9)


# --- isolamento dei controlli -----------------------------------------------

def test_un_controllo_fallito_non_propaga():
    """L'invariante dello spike: un check rosso e' un risultato, non un abort."""
    c = F.Check("finto")
    with c:
        raise ValueError("boom")
    assert c.ok is False
    assert "ValueError" in c.errore
    assert "traceback" in c.info


def test_un_controllo_riuscito_e_verde():
    c = F.Check("finto")
    with c:
        pass
    assert c.ok is True and c.errore is None


# --- guardia sul proxy ------------------------------------------------------

def test_il_proxy_e_vietato_dove_la_classe_cambia():
    """gemma3/gemma4 piccoli sono un'altra architettura: un verde non trasferirebbe."""
    for chiave in ("gemma3", "gemma4"):
        with pytest.raises(SystemExit):
            F.run_model(chiave, proxy=True)


def test_il_proxy_e_ammesso_per_t5gemma2():
    assert "t5gemma2" in F.PROXY


# --- config -----------------------------------------------------------------

def test_ogni_modello_ha_una_revisione_fissata():
    """Senza revisione i pesi possono cambiare sotto i piedi e i numeri non tornano."""
    assert set(HF_REVISIONS) == set(HF_MODELS)
    for k, sha in HF_REVISIONS.items():
        assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), k


# --- campionamento ----------------------------------------------------------

def test_i_sogni_dello_spike_sono_corti_e_reali():
    d = F.dreams(5)
    assert len(d) == 5
    assert all(set(x) == {"dream_id", "text", "is_9_category_only"} for x in d)


def test_il_prompt_e_unico_per_tutte_le_architetture():
    """I checkpoint base non hanno chat template: il formato lo definiamo noi."""
    p = F.prompt_for("I was flying.")
    assert "I was flying." in p and p.rstrip().endswith("JSON:")


# --- schema limitato --------------------------------------------------------

def test_lo_schema_limitato_accetta_i_codici_validi():
    from hvdc.spike.schema import CharLimitato
    assert CharLimitato(char=["1MKA", "2ANI", "1CZZ"]).char


def test_lo_schema_limitato_rifiuta_cio_che_non_e_grammatica():
    from pydantic import ValidationError
    from hvdc.spike.schema import CharLimitato
    for cattivo in (["1XKA"],   # X non e' un genere
                    ["9MKA"],   # il conteggio arriva a 8
                    ["1MK"],    # slot mancante
                    ["D"]):     # il sognatore non e' un personaggio
        with pytest.raises(ValidationError):
            CharLimitato(char=cattivo)


def test_lo_schema_limitato_ha_un_tetto():
    """E' il punto: senza tetto il vincolo non forza la chiusura (F12)."""
    from pydantic import ValidationError
    from hvdc.spike.schema import CharLimitato, MAX_CODICI
    assert CharLimitato(char=["1MKA"] * MAX_CODICI)
    with pytest.raises(ValidationError):
        CharLimitato(char=["1MKA"] * (MAX_CODICI + 1))


def test_il_vincolo_arriva_nel_json_schema():
    """E' quello che outlines legge: se pattern e maxItems non ci sono, non vincola."""
    import json
    from hvdc.spike.schema import CharLimitato
    js = json.dumps(CharLimitato.model_json_schema())
    assert "pattern" in js and "maxItems" in js


def test_il_pattern_deriva_dalla_grammatica_unica():
    """Non riscritto a mano: i simboli vengono da hvdc.eval.codes."""
    from hvdc.eval import codes as K
    from hvdc.spike.schema import CHAR_PATTERN
    assert K.IDENTITY in CHAR_PATTERN and K.GENDER in CHAR_PATTERN and K.AGE in CHAR_PATTERN


# --- token_type_ids ---------------------------------------------------------

class _ModelloFinto:
    """Un modello che, come Gemma 3, dichiara token_type_ids nel forward."""

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                labels=None):
        return None


class _Involucro:
    """Come PeftModel: firma generica, il vero modello e' sotto."""

    def __init__(self, base):
        self._base = base

    def get_base_model(self):
        return self._base

    def forward(self, *args, **kwargs):
        return None


def test_token_type_ids_aggiunti_se_il_modello_li_dichiara():
    import torch
    x = {"input_ids": torch.tensor([[1, 2, 3]])}
    fuori = F.aggiungi_token_type_ids(_ModelloFinto(), x)
    assert "token_type_ids" in fuori
    assert fuori["token_type_ids"].shape == x["input_ids"].shape
    assert int(fuori["token_type_ids"].sum()) == 0   # solo testo


def test_token_type_ids_trovati_anche_sotto_involucro():
    """L'errore commesso: PeftModel ha firma (*args, **kwargs) e li nascondeva."""
    import torch
    x = {"input_ids": torch.tensor([[1, 2, 3]])}
    assert "token_type_ids" in F.aggiungi_token_type_ids(_Involucro(_ModelloFinto()), x)


def test_token_type_ids_non_aggiunti_a_chi_non_li_vuole():
    """T5Gemma non li accetta: aggiungerli sempre romperebbe l'encoder-decoder."""
    import torch

    class SenzaTokenTypeIds:
        def forward(self, input_ids=None, labels=None):
            return None

    x = {"input_ids": torch.tensor([[1, 2, 3]])}
    assert "token_type_ids" not in F.aggiungi_token_type_ids(SenzaTokenTypeIds(), x)


def test_il_tetto_non_tronca_il_gold():
    """Un tetto che tronca impedisce al modello di dare la risposta giusta."""
    import json
    import pandas as pd
    from hvdc.config import CATEGORIES
    from hvdc.paths import GOLD_CSV
    from hvdc.spike.schema import MAX_CODICI

    g = pd.read_csv(GOLD_CSV)
    peggiore = max(g[c].apply(lambda s: len(json.loads(s))).max() for c in CATEGORIES)
    assert MAX_CODICI >= peggiore, (
        f"tetto {MAX_CODICI} sotto il massimo osservato {peggiore}: "
        "il vincolo impedirebbe la risposta corretta")


# --- integrita' della sequenza dei controlli --------------------------------

def test_tutti_i_controlli_della_sequenza_esistono():
    """Il test che mancava.

    Una riscrittura di check_latency aveva cancellato due funzioni che stavano
    nel blocco sostituito. Nessun test le nominava, quindi la suite restava
    verde e il guasto e' emerso su GPU dopo 22 GiB di download.
    """
    import inspect
    for f, nome in F.SEQUENZA:
        assert callable(f), nome
        assert getattr(F, f.__name__, None) is f, f"{f.__name__} non e' nel modulo"
        firma = list(inspect.signature(f).parameters)
        assert firma == ["modello", "tok", "seq2seq"], (f.__name__, firma)


def test_le_colonne_del_report_coprono_la_sequenza():
    """Un controllo assente dalle colonne sparirebbe in silenzio dalla tabella."""
    for _, nome in F.SEQUENZA:
        assert nome in F.NOMI_CONTROLLI, nome
    assert len(F.NOMI_CONTROLLI) == len(set(F.NOMI_CONTROLLI)), "nomi duplicati"


def test_i_nomi_dei_controlli_sono_unici():
    nomi = [n for _, n in F.SEQUENZA]
    assert len(nomi) == len(set(nomi))
