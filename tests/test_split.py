"""Test dello split train/dev/test."""

import json

import numpy as np
import pandas as pd
import pytest

from hvdc.config import CATEGORIES_9, SEED
from hvdc.data import split as S
from hvdc.paths import GOLD_CSV, SPLIT_FILE, SPLITS_LOCK


# --- l'algoritmo, su dati sintetici ----------------------------------------

def _Y(n, p, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, 4)) < p


def test_le_proporzioni_sono_rispettate():
    fold = S.stratifica(_Y(1000, 0.3), S.PROPORZIONI, np.random.default_rng(0))
    for k, atteso in S.PROPORZIONI.items():
        assert abs((fold == k).mean() - atteso) < 0.03, k


def test_ogni_esempio_finisce_in_un_fold_solo():
    Y = _Y(200, 0.4)
    fold = S.stratifica(Y, S.PROPORZIONI, np.random.default_rng(1))
    assert len(fold) == len(Y)
    assert set(fold) <= set(S.PROPORZIONI)


def test_una_etichetta_rara_non_sparisce_da_un_fold():
    """Il motivo per cui non si usa uno split casuale."""
    Y = np.zeros((300, 3), dtype=bool)
    Y[:, 0] = True
    Y[:12, 1] = True          # etichetta rara: 12 esempi su 300
    fold = S.stratifica(Y, S.PROPORZIONI, np.random.default_rng(2))
    for k in S.PROPORZIONI:
        assert Y[fold == k, 1].sum() > 0, f"etichetta rara assente da {k}"


def test_gli_esempi_senza_etichette_sono_comunque_assegnati():
    Y = np.zeros((50, 3), dtype=bool)
    fold = S.stratifica(Y, S.PROPORZIONI, np.random.default_rng(3))
    assert len(fold) == 50 and all(f in S.PROPORZIONI for f in fold)


def test_lo_stesso_seed_da_lo_stesso_split():
    Y = _Y(300, 0.35)
    a = S.stratifica(Y, S.PROPORZIONI, np.random.default_rng(7))
    b = S.stratifica(Y, S.PROPORZIONI, np.random.default_rng(7))
    assert list(a) == list(b)


# --- lo split reale ---------------------------------------------------------

def _ids(nome):
    return set(json.loads(SPLIT_FILE(nome).read_text(encoding="utf-8"))["dream_ids"])


def _esiste():
    return all(SPLIT_FILE(n).exists() for n in S.PROPORZIONI) and SPLITS_LOCK.exists()


def test_lo_split_e_una_partizione_del_corpus():
    if not _esiste():
        pytest.skip("split assente: eseguire `python run.py data split`")
    g = pd.read_csv(GOLD_CSV)
    fold = {n: _ids(n) for n in S.PROPORZIONI}
    assert set().union(*fold.values()) == set(g["dream_id"])
    assert sum(len(v) for v in fold.values()) == len(g)
    for a in fold:
        for b in fold:
            if a < b:
                assert not (fold[a] & fold[b]), f"{a} e {b} si sovrappongono"


def test_ogni_collection_e_in_ogni_fold():
    if not _esiste():
        pytest.skip("split assente")
    g = pd.read_csv(GOLD_CSV).set_index("dream_id")
    for n in S.PROPORZIONI:
        colls = set(g.loc[sorted(_ids(n)), "collection_name"])
        assert colls == set(g["collection_name"].unique()), n


def test_le_proporzioni_reali_sono_vicine_alle_attese():
    if not _esiste():
        pytest.skip("split assente")
    tot = sum(len(_ids(n)) for n in S.PROPORZIONI)
    for n, atteso in S.PROPORZIONI.items():
        assert abs(len(_ids(n)) / tot - atteso) < 0.01, n


def test_lo_split_e_riproducibile():
    """Se non lo fosse, il lock non proteggerebbe nulla."""
    if not _esiste():
        pytest.skip("split assente")
    g = pd.read_csv(GOLD_CSV)
    fold = S.costruisci(g, seed=SEED)
    for n in S.PROPORZIONI:
        assert set(g.loc[fold == n, "dream_id"]) == _ids(n), n


# --- il blocco --------------------------------------------------------------

def test_il_test_set_e_bloccato():
    """L'invariante di questa sessione: aprirlo deve costare un gesto esplicito."""
    if not _esiste():
        pytest.skip("split assente")
    with pytest.raises(PermissionError):
        S.load_split("test")


def test_train_e_dev_si_caricano_senza_ostacoli():
    if not _esiste():
        pytest.skip("split assente")
    assert len(S.load_split("train")) > 0
    assert len(S.load_split("dev")) > 0


def test_lo_sblocco_esplicito_funziona():
    if not _esiste():
        pytest.skip("split assente")
    assert len(S.load_split("test", unlock_test=True)) > 0


def test_il_lock_rileva_un_file_modificato():
    """Uno split rigenerato con un altro seed non darebbe errore da nessuna parte."""
    if not _esiste():
        pytest.skip("split assente")
    percorso = SPLIT_FILE("dev")
    originale = percorso.read_bytes()
    try:
        percorso.write_text(originale.decode("utf-8") + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="cambiati dopo il blocco"):
            S.verifica_lock()
    finally:
        percorso.write_bytes(originale)
    S.verifica_lock()   # ripristinato: non deve piu' sollevare


def test_rigenerato_e_identico_byte_per_byte_su_ogni_sistema(tmp_path, monkeypatch):
    """L'impronta del test e' nella preregistrazione: rigenerare lo split, su
    qualunque sistema, deve ridare gli stessi byte, non solo gli stessi sogni.
    Con gli a capo del sistema, su macOS e Linux cambiava ogni impronta."""
    if not _esiste():
        pytest.skip("split non ancora generato")
    monkeypatch.setattr(S, "SPLITS", tmp_path)
    monkeypatch.setattr(S, "SPLIT_FILE", lambda nome: tmp_path / f"{nome}.json")
    monkeypatch.setattr(S, "SPLITS_LOCK", tmp_path / "SPLITS_LOCK.json")
    df = pd.read_csv(GOLD_CSV)
    S.scrivi(df, S.costruisci(df))
    for nome in S.PROPORZIONI:
        assert (tmp_path / f"{nome}.json").read_bytes() == SPLIT_FILE(nome).read_bytes(), nome
    assert (tmp_path / "SPLITS_LOCK.json").read_bytes() == SPLITS_LOCK.read_bytes()
