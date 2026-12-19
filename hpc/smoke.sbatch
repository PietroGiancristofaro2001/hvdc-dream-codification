#!/bin/bash
# Smoke run dei tre modelli sulla A40, prima di qualunque run vero.
# Lo smoke era stato fatto sul T4 di Kaggle: sulla scheda che produrra' i numeri
# va ripetuto, e qui costa un'ora invece di un run da buttare.
#
#   sbatch hpc/smoke.sbatch            # tutti e tre
#   sbatch hpc/smoke.sbatch gemma3     # uno solo
#
# Nessun numero prodotto qui entra in un report: smoke() non scrive in results/.
#
#SBATCH --job-name=smoke
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL

set -uo pipefail
source hpc/env.sh
scheda_attesa

MODELLI="${*:-gemma3 t5gemma2 gemma4}"
esito=0
for m in $MODELLI; do
    echo "=== $m: TAPT ==="
    # --fondi: sulla A40 la fusione ci sta per tutti e tre, sul T4 solo Gemma 3
    python -m hvdc.tapt.smoke --models "$m" --fondi || esito=1
    echo "=== $m: fine-tuning ==="
    python -m hvdc.finetune.smoke --models "$m" --vincolato || esito=1
done
exit $esito
