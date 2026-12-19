#!/bin/bash
# Appendice B: la Macro F1 sul dev del modello esportato, su CPU (hvdc/app/misura.py).
#
#   sbatch hpc/misura_app.sbatch --modello checkpoints/app/gemma3_v1_tapt_s42/gemma3_v1_tapt-Q4_K_M.gguf --sistema gemma3_v1_tapt
#   sbatch hpc/misura_app.sbatch --modello checkpoints/app/t5gemma2_v1_tapt_s42/int8 --sistema t5gemma2_v1_tapt
#
# Su un nodo senza GPU: con la decodifica greedy le risposte non dipendono dalla macchina,
# quindi la F1 si misura qui e il PC dell'autore resta libero. I tempi invece dipendono
# dalla macchina: quelli di questo job non si riportano, si misurano sul PC su 20 sogni.
# Riparte dai sogni gia' fatti se interrotto.
#
#SBATCH --job-name=misura-app
#SBATCH --partition=cpu_sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh
python -m hvdc.app.misura --thread "${SLURM_CPUS_PER_TASK:-16}" "$@"
