#!/bin/bash
# Sessione 15: pseudo-label del teacher con la confidenza per categoria.
#
#   sbatch hpc/pseudo.sbatch gemma3 --insieme velocita --campioni 5
#   sbatch hpc/pseudo.sbatch gemma3 --insieme dev --campioni 5
#   sbatch hpc/pseudo.sbatch gemma3 --insieme pilota
#
# Scrive un sogno per riga: rilanciato con gli stessi argomenti, riparte da dove
# si era fermato (hvdc/selftrain/pseudo.py).
#
#SBATCH --job-name=pseudo
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh
scheda_attesa

MODELLO="${1:?quale modello? gemma3, t5gemma2 o gemma4}"
shift
python -m hvdc.selftrain.pseudo --model "$MODELLO" "$@"
