#!/bin/bash
# Sessioni 20-21: la spiegazione dei codici di un sistema e un seme.
#
#   sbatch hpc/xai.sbatch --sistema gemma3_v1_tapt --smoke
#   sbatch hpc/xai.sbatch --sistema gemma3_v1_tapt --teste --sanita 30 --sonde 40 --sopravvivenza 30
#
# Interrotto, riparte dai sogni mancanti. Il test resta chiuso fino alla Sessione 18.
#
#SBATCH --job-name=xai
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
python -m hvdc.xai.run "$@"
