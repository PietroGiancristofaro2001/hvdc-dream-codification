#!/bin/bash
# Sessione 17: la latenza del vincolo sui modelli addestrati.
#
#   sbatch hpc/latenza.sbatch
#
#SBATCH --job-name=latenza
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
python -m hvdc.finetune.latenza --models gemma3 t5gemma2 gemma4
