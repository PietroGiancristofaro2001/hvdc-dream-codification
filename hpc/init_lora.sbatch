#!/bin/bash
# Il controllo di hpc/init_lora.py sui tre modelli: due processi senza seme,
# poi uno col seme letto dal primo fissato a mano. Lo stesso nodo e la stessa
# scheda dei run veri.
#
#   sbatch hpc/init_lora.sbatch
#
#SBATCH --job-name=init-lora
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh
scheda_attesa

for m in gemma3 t5gemma2 gemma4; do
    python hpc/init_lora.py "$m" default 2>/dev/null | tail -1 | tee -a "hpc/logs/init_lora-$SLURM_JOB_ID.jsonl"
    python hpc/init_lora.py "$m" default 2>/dev/null | tail -1 | tee -a "hpc/logs/init_lora-$SLURM_JOB_ID.jsonl"
    seme=$(head -1 "hpc/logs/init_lora-$SLURM_JOB_ID.jsonl" | python -c 'import json,sys; print(json.load(sys.stdin)["seme_iniziale_cpu"])')
    python hpc/init_lora.py "$m" esplicito "$seme" 2>/dev/null | tail -1 | tee -a "hpc/logs/init_lora-$SLURM_JOB_ID.jsonl"
done
