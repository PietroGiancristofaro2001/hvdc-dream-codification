#!/bin/bash
# Un passo senza GPU dentro una catena: raccogliere predizioni, ricalcolare pesi,
# scegliere, controllare. Sul nodo di login non si calcola (guida del cluster).
#
#   sbatch hpc/passo_cpu.sbatch hvdc.finetune.raccogli
#   sbatch hpc/passo_cpu.sbatch hvdc.selftrain.pesi --model gemma4 --senza-tapt
#   sbatch hpc/passo_cpu.sbatch hvdc.finetune.griglia
#
#SBATCH --job-name=cpu
#SBATCH --partition=cpu_sapphire
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh

MODULO="${1:?quale modulo? per esempio hvdc.finetune.raccogli}"
shift
python -m "$MODULO" "$@"
