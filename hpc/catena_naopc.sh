#!/bin/bash
# Il NAOPC del seme 42 sul test, ripreso con la coda di lavoro (2026-11-11). La catena
# del test lo divideva in fette di sogni con due giri da 24 ore: i tempi misurati sul
# test (33-284 minuti a codice, fino a ~240 ore-GPU per un sogno di Gemma 4) non ci
# stavano, e 22 secondi giri erano finiti sul nodo L40S della partizione.
#
#   bash hpc/catena_naopc.sh          # da una shell di login, in ~/tesi
#   PROVA=1 bash hpc/catena_naopc.sh  # stampa i comandi, non lancia nulla
#
# Per ogni modello, W catene di worker (`--coda`), ognuna di GIRI job da 24 ore uno
# dopo l'altro: i worker prendono un codice alla volta dalla coda comune, e un worker
# di un giro in piu' che trova la coda vuota esce in pochi minuti. Poi il run che
# riunisce (senza --coda), e in fondo il report XAI su CPU, con mail.
#
# W in proporzione alle ore stimate che restavano l'11 novembre (Gemma 3 ~490, T5Gemma 2
# ~440, Gemma 4 ~1.180, +-50%); GIRI con margine circa doppio.
set -euo pipefail
cd "${TESI:-$HOME/tesi}"

declare -A WORKER=([gemma3]=6 [t5gemma2]=6 [gemma4]=14)
GIRI=${GIRI:-7}
NAOPC=(--seme 42 --fold test --naopc 60 --naopc-casuali)

lancia() {   # lancia <dipendenza o ""> <opzioni sbatch e script> <argomenti...>: il job id
    local dip=$1; shift
    local opz=(--parsable)
    [ -n "$dip" ] && opz+=(--dependency="$dip" --kill-on-invalid-dep=yes)
    if [ -n "${PROVA:-}" ]; then
        echo "sbatch ${opz[*]} $*" >&2
        echo "$RANDOM"
        return
    fi
    # un sbatch che non raggiunge il controller non ha accodato nulla: riprovare non duplica
    local t
    for t in 1 2 3 4 5 6; do
        sbatch "${opz[@]}" "$@" && return
        echo "sbatch fallito (tentativo $t), riprovo fra $((t * 10)) s" >&2
        sleep $((t * 10))
    done
    echo "sbatch fallito sei volte: catena interrotta" >&2
    exit 1
}
unisci() { local IFS=:; echo "$*"; }

riunioni=()
for m in gemma3 t5gemma2 gemma4; do
    ultimi=()
    for ((w = 0; w < ${WORKER[$m]}; w++)); do
        prec=""
        for ((g = 0; g < GIRI; g++)); do
            prec=$(lancia "${prec:+afterany:$prec}" hpc/xai.sbatch \
                --sistema "${m}_v1_tapt" "${NAOPC[@]}" --coda)
        done
        ultimi+=("$prec")
    done
    riunioni+=("$(lancia "afterany:$(unisci "${ultimi[@]}")" --mail-type=END,FAIL \
        hpc/xai.sbatch --sistema "${m}_v1_tapt" "${NAOPC[@]}")")
done
report=$(lancia "afterany:$(unisci "${riunioni[@]}")" --mail-type=END,FAIL \
    hpc/passo_cpu.sbatch hvdc.xai.report test)
echo "NAOPC in coda: riunioni ${riunioni[*]}, report XAI nel job $report"
