"""Statistiche del fold di train (Sessione 11).

Il punto di questi test e' uno solo, ed e' metodologico: le quantita' che
finiscono in un iperparametro devono venire dal train e da nient'altro. Un
errore qui non fa fallire niente a valle -- produce solo numeri leggermente
ottimisti nella tesi, che e' peggio.
"""

import json

import pandas as pd
import pytest

from hvdc.config import CATEGORIES, CATEGORIES_9, CATEGORIES_13_ONLY, MAX_CODICI
from hvdc.data.split import load_split
from hvdc.data.train_stats import (
    CAP_MARGINE, cap_liste, carica_train, classi_rare, prevalenze, verifica_su_dev,
)
from hvdc.paths import GOLD_CSV


@pytest.fixture(scope="module")
def train():
    return carica_train()


@pytest.fixture(scope="module")
def prev(train):
    return prevalenze(train)


def test_il_train_e_esattamente_il_fold(train):
    assert len(train) == len(load_split("train"))
    assert set(train.dream_id) == set(load_split("train"))


def test_non_tocca_il_test(train):
    """La proprieta' che rende lecito tutto il resto."""
    with pytest.raises(PermissionError):
        load_split("test")
    gold = pd.read_csv(GOLD_CSV)
    fuori = set(gold.dream_id) - set(train.dream_id) - set(load_split("dev"))
    assert not (set(train.dream_id) & fuori)


def test_le_categorie_normative_hanno_il_denominatore_giusto(prev, train):
    """562 sogni del train non sono annotati per `mod`, `obj`, `act`, `set`.

    Contarli al denominatore le farebbe sembrare piu' rare di quanto sono, che
    e' esattamente l'errore che questa sessione corregge altrove.
    """
    normativi = int((~train.is_9_category_only.astype(bool)).sum())
    for _, r in prev.iterrows():
        atteso = normativi if r.categoria in CATEGORIES_13_ONLY else len(train)
        assert r.sogni_annotati == atteso, r.categoria


def test_le_prevalenze_differiscono_da_quelle_di_corpus(prev):
    """Se coincidessero, staremmo ancora leggendo il corpus intero."""
    gold = pd.read_csv(GOLD_CSV)
    for cat in ["gf", "succ", "fail"]:
        su_corpus = sum(1 for v in gold[cat] if json.loads(v))
        su_train = int(prev.loc[prev.categoria == cat, "sogni_positivi"].iloc[0])
        assert su_train < su_corpus


def test_le_classi_rare_sono_un_sottoinsieme(prev):
    rare = classi_rare(prev)
    assert set(rare.categoria) <= set(CATEGORIES)
    assert len(rare) >= 1
    for _, r in rare.iterrows():
        assert r.prevalenza_pct < 10.0 or r.sogni_positivi < 20


def test_il_cap_viene_dal_train_col_margine_dichiarato(prev):
    cap = cap_liste(prev)
    assert cap["cap"] == cap["max_osservato_train"] * CAP_MARGINE
    assert cap["max_osservato_train"] == int(prev.max_codici_per_sogno.max())
    assert MAX_CODICI == cap["cap"], (
        "hvdc.config.MAX_CODICI non corrisponde piu' al valore derivato dal "
        "train: rigenera con `python run.py data trainstats`"
    )


def test_il_cap_non_tronca_ne_train_ne_dev(train):
    """Un tetto che tronca rende irraggiungibile la risposta giusta (F3)."""
    for _, r in train.iterrows():
        cats = CATEGORIES_9 if r.is_9_category_only else CATEGORIES
        assert all(len(json.loads(r[c])) <= MAX_CODICI for c in cats)
    assert verifica_su_dev(MAX_CODICI)["sogni_troncati_dal_cap"] == 0


def test_il_dev_verifica_e_non_decide():
    """Il massimo del dev non entra nel cap: lo controlla soltanto.

    Se il dev spostasse il cap sarebbe materiale di addestramento, e servirebbe
    tenere da parte un altro fold per verificarlo. Il controllo e' diretto: i
    due massimi differiscono, quindi un cap derivato dal dev sarebbe un altro
    numero, e quello adottato e' il numero del train.
    """
    cap = cap_liste(prevalenze(carica_train()))
    dev = verifica_su_dev(cap["cap"])
    assert dev["max_osservato_dev"] != cap["max_osservato_train"]
    assert MAX_CODICI == cap["max_osservato_train"] * CAP_MARGINE
    assert MAX_CODICI != dev["max_osservato_dev"] * CAP_MARGINE
