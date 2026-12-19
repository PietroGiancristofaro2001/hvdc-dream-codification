#!/bin/bash
# Il controllo di hpc/valida_container.py sui tre modelli: ogni misura una
# volta nel venv e una nell'immagine, sullo stesso nodo e sulla stessa scheda.
#
#   sbatch hpc/valida_container.sbatch
#
#SBATCH --job-name=valida-sif
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --exclude=compute-4-15,compute-5-11,compute-7-13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=hpc/logs/%x-%j.out

set -uo pipefail
source hpc/env.sh
scheda_attesa

SIF="${SIF:-$HOME/tesi.sif}"
OUT="hpc/logs/valida_container-$SLURM_JOB_ID.jsonl"
sha256sum "$SIF"

for m in gemma3 t5gemma2 gemma4; do
    python hpc/valida_container.py "$m" | tail -1 | tee -a "$OUT"
    # --cleanenv: altrimenti PATH e VIRTUAL_ENV del venv attivo passano dentro,
    # e "python" sarebbe di nuovo quello del venv, montato con la $HOME
    apptainer exec --nv --cleanenv --bind "$SCRATCH_FLASH" \
        --env "HF_HOME=$HF_HOME,HF_TOKEN_PATH=$HF_TOKEN_PATH,PYTHONPATH=$TESI,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
        "$SIF" /usr/local/bin/python hpc/valida_container.py "$m" | tail -1 | tee -a "$OUT"
done

python hpc/valida_container.py confronta "$OUT"
