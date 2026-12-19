#!/bin/bash
# Sessione 19: una fetta del silver codificata da un sistema finale, seme 42.
#
#   sbatch hpc/silver.sbatch --sistema gemma3_v1_tapt --fetta 0/4
#
# Rilanciato con gli stessi argomenti riparte dai sogni mancanti (hvdc/final/silver.py).
#
#SBATCH --job-name=silver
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
python -m hvdc.final.silver genera "$@"
