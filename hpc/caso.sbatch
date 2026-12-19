#!/bin/bash
# Appendice A: il caso reale, Barb Sanders dai sogni non annotati.
#
#   sbatch hpc/caso.sbatch --sistema t5gemma2_v1_tapt
#
# Riparte dai sogni mancanti se interrotto.
#
#SBATCH --job-name=caso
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
python -m hvdc.reporting.caso "$@"
