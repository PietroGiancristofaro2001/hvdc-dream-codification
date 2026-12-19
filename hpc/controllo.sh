#!/bin/bash
# Primo controllo del cluster: solo letture, non modifica nulla.
# Si lancia dal nodo di login:   bash hpc/controllo.sh
#
# Risponde alle domande che la guida HPC@PoliTO lascia aperte e da cui dipende
# l'installazione: che python e che CUDA ci sono, quanto spazio, e soprattutto
# se i nodi di calcolo vedono internet (decide se i pesi vanno scaricati prima).

echo "== partizioni A40 =="
sinfo -p gpu_a40,gpu_a40_ext -o "%P %a %l %D %t" 2>&1

echo; echo "== python e CUDA disponibili come moduli =="
module avail 2>&1 | grep -iE "python|cuda|nvhpc" | head -30

echo; echo "== python di sistema =="
command -v python3 && python3 --version

echo; echo "== spazio =="
echo "HOME=$HOME  SCRATCH_FLASH=$SCRATCH_FLASH"
df -h "$HOME" "$SCRATCH_FLASH" 2>&1 | tail -n +1

echo; echo "== internet dal nodo di login =="
curl -sS -o /dev/null -w "huggingface.co -> %{http_code}\n" --max-time 10 https://huggingface.co 2>&1
curl -sS -o /dev/null -w "github.com -> %{http_code}\n" --max-time 10 https://github.com 2>&1
curl -sS -o /dev/null -w "pypi.org -> %{http_code}\n" --max-time 10 https://pypi.org/simple/ 2>&1

echo; echo "== internet da un nodo di calcolo (job CPU di un minuto) =="
srun --partition=cpu_sapphire --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=1G \
     --time=00:02:00 \
     bash -c 'hostname; curl -sS -o /dev/null -w "huggingface.co -> %{http_code}\n" --max-time 10 https://huggingface.co' 2>&1
