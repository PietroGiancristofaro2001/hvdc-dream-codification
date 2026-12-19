#!/bin/bash
# Sessioni 13 e 14, un passo della griglia B per job.
#
#   sbatch hpc/finetune.sbatch gemma3 --prova                 # in piccolo: i tempi veri
#   sbatch hpc/finetune.sbatch gemma3 --lr 1e-4               # fase 1
#   sbatch hpc/finetune.sbatch gemma3 --prosegui              # il passo dopo
#   sbatch hpc/finetune.sbatch gemma3 --senza-tapt --lr 1e-4  # ablazione
#   sbatch hpc/finetune.sbatch gemma3 --seme 1000             # un altro seme
#   sbatch hpc/finetune.sbatch gemma3 --fold 0                # cross-validation
#
# Se il job si ferma al limite delle 24 ore, lo stesso comando riparte
# dall'ultima epoca completa (hvdc/finetune/run.py).
#
#SBATCH --job-name=ft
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
python -m hvdc.finetune.run --model "$MODELLO" "$@"
