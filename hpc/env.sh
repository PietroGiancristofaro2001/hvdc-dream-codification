# Ambiente comune a tutti i job su Legion (HPC@PoliTO). Si include, non si esegue:
#
#   source hpc/env.sh
#
# Dove sta cosa, e perche':
# - il repository, il venv e i checkpoint stanno in $HOME (NAS, persistente, 2 TB).
#   Gli adapter sono piccoli, e i pesi fusi si leggono una volta per run;
# - anche la cache di HuggingFace sta in $HOME (~/hf), dal 2026-11-08. Prima era in
#   $SCRATCH_FLASH, piu' veloce, ma lo scratch cancella i file piu' vecchi di 30
#   giorni senza preavviso, e i pesi base scaricati il 2026-10-19 sarebbero spariti
#   a meta' della catena del test: un riscaricamento dipende dalla rete dei nodi,
#   e una cache cancellata a meta' lascia link rotti. 45 GB, letti una volta per job.
#   I checkpoint non vanno MAI nello scratch.

# Python: quello di sistema e' il 3.9, il progetto vuole >= 3.10. Il modulo da'
# il 3.13, la stessa versione della macchina di sviluppo. Il venv punta a questo
# interprete, quindi il modulo va caricato anche a ogni job, non solo al setup.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
set +u   # gli script dei moduli leggono variabili non definite
module load miniconda3/3.13.25
# il compilatore C++: senza, torch.compile non lo trova, ripiega sull'esecuzione
# normale e riempie il log di traceback innocui che nascondono quelli veri
module load gcc/12.4.0
set -u

# $SCRATCH_FLASH esiste nelle shell di login e nei job lanciati da li', ma non in
# un `ssh host comando`: vuota, gli script che la usano (container.sbatch) scrivono
# in /. Meglio fermarsi, anche se la cache HF non ci sta piu'.
: "${SCRATCH_FLASH:?SCRATCH_FLASH non definita: lanciare da una shell di login}"

export TESI="${TESI:-$HOME/tesi}"
export VENV="${VENV:-$HOME/venv-tesi}"
export HF_HOME="${HF_HOME:-$HOME/hf}"
# il token resta fuori da HF_HOME, dove l'aveva messo lo scratch: se la cache
# tornasse li', la pulizia dei 30 giorni lo cancellerebbe, e i job fallirebbero
# sui Gemma gated con un errore di permessi, non di file mancante
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1          # il log del job si aggiorna mentre gira

mkdir -p "$HF_HOME"
# Il 2026-10-28 compute-4-15 non montava /mnt/beegfs: i dodici job della fase 1
# della Sessione 14 sono falliti li' in pochi secondi, e proprio perche' fallivano
# subito lo scheduler ve li ha mandati tutti. I run col TAPT non se n'erano
# accorti, perche' leggono i pesi fusi da $HOME. Meglio dirlo chiaro.
# Il 2026-10-31 compute-5-11 dava la GPU "busy or unavailable": tre semi su tre
# morti li' in pochi secondi, stesso meccanismo. I nodi guasti stanno in
# `#SBATCH --exclude` in testa a ogni script GPU; un --exclude da riga di comando
# lo sostituisce invece di aggiungersi, quindi va ripetuta la lista intera.
[ -w "$HF_HOME" ] || {
    echo "ERRORE: $HF_HOME non scrivibile su $(hostname): disco non montato? Rilanciare con --exclude=$(hostname -s)" >&2
    exit 4
}
# shellcheck disable=SC1091
source "$VENV/bin/activate"
cd "$TESI" || exit 1

# La regola dello stesso hardware fra i modelli vale solo se e' verificata: un
# job finito per errore su una V100 (niente bf16 nativo, F13) si ferma qui
# invece di produrre numeri non confrontabili.
scheda_attesa() {
    local nome
    nome=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    echo "nodo $(hostname), scheda: $nome, job ${SLURM_JOB_ID:-interattivo}"
    case "$nome" in
        *A40*) ;;
        *) echo "ERRORE: attesa una A40, trovata '$nome'" >&2; exit 2 ;;
    esac
    # Che la scheda ci sia non basta: deve vederla torch. Al primo smoke torch era
    # compilato per una CUDA piu' nuova del driver, non ha visto la GPU, e tutto e'
    # girato sulla CPU chiudendo con "tutti i controlli superati".
    python - <<'EOF' || exit 3
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"ERRORE: torch {torch.__version__} non vede la GPU (CUDA {torch.version.cuda}): "
             "probabilmente compilato per una CUDA piu' nuova del driver, vedi hpc/setup.sh")
# vederla non basta nemmeno: su compute-5-11 la scheda c'era ma non accettava
# allocazioni, e il job moriva al primo lotto con un traceback lungo
try:
    torch.zeros(1, device="cuda")
except Exception as e:
    import socket
    sys.exit(f"ERRORE: la GPU di {socket.gethostname()} non accetta allocazioni ({e}). "
             "Aggiungere il nodo a #SBATCH --exclude negli script")
print(f"torch {torch.__version__} vede {torch.cuda.get_device_name(0)}, "
      f"bf16 {'si' if torch.cuda.is_bf16_supported() else 'NO'}")
EOF
}
