#!/bin/bash
# Costruisce l'immagine di hpc/tesi.def in $HOME/tesi.sif e ne stampa l'impronta,
# che e' cio' che la tesi cita. Su un nodo CPU: costruire non richiede la GPU.
#
#   sbatch hpc/container.sbatch
#
#SBATCH --job-name=container
#SBATCH --partition=cpu_sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -euo pipefail
: "${SCRATCH_FLASH:?SCRATCH_FLASH non definita: lanciare da una shell di login}"
cd "${TESI:-$HOME/tesi}"
# la cache degli strati e i file temporanei sono grandi e rigenerabili: scratch
export APPTAINER_CACHEDIR="$SCRATCH_FLASH/apptainer/cache"
export APPTAINER_TMPDIR="$SCRATCH_FLASH/apptainer/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

apptainer build --fakeroot --force "$HOME/tesi.sif.nuovo" hpc/tesi.def
apptainer exec "$HOME/tesi.sif.nuovo" python -c 'import torch, transformers, peft, bitsandbytes; print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "bitsandbytes", bitsandbytes.__version__)'
mv "$HOME/tesi.sif.nuovo" "$HOME/tesi.sif"
sha256sum "$HOME/tesi.sif"
