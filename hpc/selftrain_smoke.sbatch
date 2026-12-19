#!/bin/bash
# Prova meccanica del self-training sui tre modelli, prima dei job lunghi.
#
#   sbatch hpc/selftrain_smoke.sbatch
#
#SBATCH --job-name=st-smoke
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh
scheda_attesa
python -m hvdc.selftrain.smoke --models gemma3 t5gemma2 gemma4
