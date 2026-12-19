"""Tests that need the DreamBank corpus, or the training libraries, are skipped without them.

The corpus is not redistributed with this repository (see the README, "Data"). Without it,
a test that reads it fails with FileNotFoundError on a path under ``data/``: that one case,
and only that one, becomes a skip with the reason spelled out. Any other error, including a
missing file elsewhere, still fails, so a clone without the data still tests all the code
that does not depend on it (metrics, code grammar, decoder, schemas, training utilities...).

The same holds for the training libraries (torch, transformers...), which ``pip install -e .``
does not install: a test that imports one of them is skipped when it is missing.
"""

from pathlib import Path

import pytest

from hvdc.paths import DATA, GOLD_CSV

CORPUS_PRESENTE = GOLD_CSV.exists()
MOTIVO = "needs the DreamBank corpus in data/ (not redistributed: see README, 'Data')"
LIBRERIE_TRAINING = {"torch", "transformers", "tokenizers", "peft", "accelerate", "datasets",
                     "sentencepiece", "safetensors", "huggingface_hub", "outlines", "torchao"}


def _manca_il_corpus(exc: BaseException) -> bool:
    if CORPUS_PRESENTE or not isinstance(exc, FileNotFoundError) or not exc.filename:
        return False
    try:
        Path(exc.filename).resolve().relative_to(DATA.resolve())
    except ValueError:
        return False
    return True


def _salta_se_manca_il_corpus():
    try:
        return (yield)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in LIBRERIE_TRAINING:
            pytest.skip(f"needs the training libraries ({exc.name}): see README, 'Run it'")
        raise
    except FileNotFoundError as exc:
        if _manca_il_corpus(exc):
            pytest.skip(MOTIVO)
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    return (yield from _salta_se_manca_il_corpus())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _salta_se_manca_il_corpus())
