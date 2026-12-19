"""Nessun testo di sogno entra nel repository.

DreamBank non si ridistribuisce: qui stanno identificativi, codici e risultati aggregati.
Questo test cerca in ogni file di testo del repository una sequenza di otto parole di fila
presa da un sogno, gold o silver. Ha bisogno del corpus, quindi senza i dati viene saltato
(vedi conftest.py): lo fa girare chi li ha, prima di ogni commit che tocca results/ o reports/.
"""

import csv
import re
import subprocess

from hvdc.paths import GOLD_CSV, ROOT, SILVER_CSV

N = 8
PAROLA = re.compile(r"[a-z0-9']+")


def _parole(testo: str) -> list[str]:
    return PAROLA.findall(testo.lower().replace("\u2019", "'"))


def _frammenti(percorso) -> set[int]:
    csv.field_size_limit(10**9)
    visti = set()
    with open(percorso, newline="", encoding="utf-8") as f:
        for riga in csv.DictReader(f):
            p = _parole(riga["text"])
            visti.update(hash(" ".join(p[i:i + N])) for i in range(len(p) - N + 1))
    return visti


def _file_del_repository():
    fuori = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in fuori.splitlines()]


def test_nessun_file_contiene_il_testo_di_un_sogno():
    sogni = _frammenti(GOLD_CSV) | _frammenti(SILVER_CSV)
    colpiti = {}
    for f in _file_del_repository():
        try:
            p = _parole(f.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        n = sum(hash(" ".join(p[i:i + N])) in sogni for i in range(len(p) - N + 1))
        if n:
            colpiti[str(f.relative_to(ROOT))] = n
    assert not colpiti, f"testo di sogni nei file: {colpiti}"
