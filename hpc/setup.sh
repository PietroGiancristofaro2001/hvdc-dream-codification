#!/bin/bash
# Installazione una tantum: venv in $HOME e dipendenze del progetto.
# Si lancia DENTRO una sessione interattiva, non sul nodo di login (la guida
# vieta lavori pesanti li', e scaricare torch lo e'):
#
#   srun --partition=cpu_sapphire --nodes=1 --ntasks=1 --cpus-per-task=4 \
#        --mem=16G --time=01:00:00 --pty bash
#   bash hpc/setup.sh
#
# I nodi di calcolo vedono pypi.org (verificato con hpc/controllo.sh il
# 2026-10-19), quindi l'installazione puo' stare fuori dal nodo di login.
#
# torch da pip porta con se' la propria CUDA, quindi nessun `module load` di
# CUDA. Ma il driver dei nodi deve supportarla: il driver delle A40 arriva a
# CUDA 12.8, e il torch di default su PyPI e' per CUDA 13, che il driver rifiuta
# -- torch non vede la GPU e tutto gira sulla CPU senza fermarsi. Per questo
# torch viene dall'indice cu128 e la versione e' fissata: 2.11.0 e' la piu'
# recente pubblicata per cu128.

set -euo pipefail

TESI="${TESI:-$HOME/tesi}"
VENV="${VENV:-$HOME/venv-tesi}"

# il python di sistema e' il 3.9; il modulo da' il 3.13, come in sviluppo.
# Lo stesso modulo lo carica hpc/env.sh a ogni job.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
set +u   # gli script dei moduli leggono variabili non definite
module load miniconda3/3.13.25
set -u
PYTHON="$(command -v python3)"

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' \
    || { echo "serve python >= 3.10, trovato $("$PYTHON" --version)" >&2; exit 1; }

# --clear: rilanciato, riparte da un venv vuoto invece di sovrapporsi al vecchio
"$PYTHON" -m venv --clear "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q --upgrade pip
# Un vincolo, non un'installazione a parte: cosi' anche le altre dipendenze si
# risolvono contro questa torch, invece di sostituirla con quella di PyPI o di
# scegliere versioni compilate per un'altra.
VINCOLI="$VENV/torch-cu128.txt"
echo "torch==2.11.0" > "$VINCOLI"
INDICE=(--extra-index-url https://download.pytorch.org/whl/cu128 -c "$VINCOLI")
pip install -q torch "${INDICE[@]}"
pip install -q -e "$TESI" "${INDICE[@]}"
pip install -q -r "$TESI/requirements-gpu.txt" "${INDICE[@]}"

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__)
EOF
echo "venv pronto in $VENV"
