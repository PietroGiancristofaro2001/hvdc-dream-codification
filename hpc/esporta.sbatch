#!/bin/bash
# Appendice B: il modello di un sistema esportato per un computer qualunque.
#
#   sbatch hpc/esporta.sbatch --sistema gemma3_v1_tapt
#
# Fusione in bf16, poi GGUF Q4_K_M (Gemma) o int8 (T5Gemma 2): hvdc/app/esporta.py.
#
#SBATCH --job-name=esporta
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh
scheda_attesa
python -m hvdc.app.esporta "$@"
