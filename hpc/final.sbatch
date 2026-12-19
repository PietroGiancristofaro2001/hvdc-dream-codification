#!/bin/bash
# Sessione 18: le predizioni di ogni run scelto su un fold.
#
#   sbatch hpc/final.sbatch --fold dev --sistemi gemma3_v2
#   sbatch hpc/final.sbatch --fold test     # solo con SBLOCCA_TEST
#
# Un run gia' generato non si rigenera: rilanciato, riprende da quelli mancanti.
#
#SBATCH --job-name=final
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
python -m hvdc.final.genera "$@"
