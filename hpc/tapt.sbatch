#!/bin/bash
# Sessione 12, un modello per job.
#
#   sbatch hpc/tapt.sbatch gemma3 --prova     # il ciclo intero, in piccolo
#   sbatch hpc/tapt.sbatch gemma3 --lr 1e-4   # un punto della griglia
#   sbatch hpc/tapt.sbatch gemma3 --scegli    # dopo tutti: scelta e fusione
#
# Se il job si ferma al limite delle 24 ore, lo stesso comando riparte
# dall'ultima epoca completa (hvdc/tapt/run.py).
#
#SBATCH --job-name=tapt
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL

set -uo pipefail
source hpc/env.sh
scheda_attesa

MODELLO="${1:?quale modello? gemma3, t5gemma2 o gemma4}"
shift
python -m hvdc.tapt.run --model "$MODELLO" "$@"
