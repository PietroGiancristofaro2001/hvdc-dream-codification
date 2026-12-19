#!/bin/bash
# Il 18 dicembre 2026: i limiti NAOPC mancanti del seme 42 di Gemma 4 sul test, poi
# l'AttnLRP rifatta applicata a quel seme e il report XAI del test.
#
#   bash hpc/catena_limiti_g4.sh          # da una shell di login (bash -lc), in ~/tesi
#   PROVA=1 bash hpc/catena_limiti_g4.sh  # stampa i comandi, non lancia nulla
#
# Il run che applicava l'AttnLRP rifatta al seme 42 (catena_attnlrp_silver.sh) si e'
# fermato il 14 dicembre: 27 dei 57 sogni del NAOPC erano stati scritti il 9-10 novembre,
# prima che i limiti di ogni codice si salvassero, e senza limiti il NAOPC dell'AttnLRP
# nuova non si calcola. I limiti non dipendono dal metodo: si rifanno con la coda
# (--limiti-mancanti), 311 codici di sogni brevi (93 parole in mediana), e gli altri metodi
# devono tornare uguali entro TOLLERANZA_NAOPC, o il run che applica si ferma senza scrivere.
#
# W worker, ognuno di GIRI job da 24 ore: uno che trova la coda vuota esce in pochi minuti.
set -euo pipefail
cd "${TESI:-$HOME/tesi}"

W=${W:-8}
GIRI=${GIRI:-2}
G4=(--sistema gemma4_v1_tapt --fold test --seme 42 --naopc 60 --naopc-casuali)

lancia() {   # lancia <dipendenza o ""> <opzioni sbatch e script> <argomenti...>: il job id
    local dip=$1; shift
    local opz=(--parsable)
    [ -n "$dip" ] && opz+=(--dependency="$dip" --kill-on-invalid-dep=yes)
    if [ -n "${PROVA:-}" ]; then
        echo "sbatch ${opz[*]} $*" >&2
        echo "$RANDOM"
        return
    fi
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

ultimi=()
for ((w = 0; w < W; w++)); do
    prec=""
    for ((g = 0; g < GIRI; g++)); do
        prec=$(lancia "${prec:+afterany:$prec}" hpc/xai.sbatch "${G4[@]}" --coda --limiti-mancanti)
    done
    ultimi+=("$prec")
done
applica=$(lancia "afterany:$(unisci "${ultimi[@]}")" --mail-type=END,FAIL \
    hpc/xai.sbatch "${G4[@]}" --rifai-attnlrp)
report=$(lancia "afterok:$applica" --mail-type=END,FAIL hpc/passo_cpu.sbatch hvdc.xai.report test)
echo "limiti: ${#ultimi[@]} worker x $GIRI giri; applica $applica; report test $report"
