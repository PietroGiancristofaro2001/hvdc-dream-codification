#!/bin/bash
# Sessione 16: la v2, studente nuovo su gold piu' silver pesato.
#
#   sbatch hpc/v2.sbatch gemma3 --forma insieme     # pilota
#   sbatch hpc/v2.sbatch gemma3 --forma due_fasi    # pilota
#
# Riparte dall'ultima epoca completa se il job si ferma alle 24 ore.
#
#SBATCH --job-name=v2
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
python -m hvdc.selftrain.v2 --model "$MODELLO" "$@"
