#!/bin/bash
# Il 9 dicembre 2026: l'AttnLRP di Gemma 4 rifatta con le regole giuste, e la Sessione 19.
#
#   PROVE=<job>:<job> bash hpc/catena_attnlrp_silver.sh   # da una shell di login, in ~/tesi
#   PROVA=1 bash hpc/catena_attnlrp_silver.sh             # stampa i comandi, non lancia nulla
#
# PROVE sono i job brevi che misurano i tempi (l'AttnLRP su tre sogni del dev, il silver su
# una fetta di Gemma 4): tutto parte solo se riescono, e cio' che hanno fatto non si rifa'.
#
# 1. AttnLRP di Gemma 4, `--rifai-attnlrp`: il dev (seme 42) e i cinque semi del test, a
#    fette; poi per ognuno il run che applica e riscrive il riassunto (sul dev anche
#    sanita', sonde e sopravvivenza; sul test seme 42 anche il NAOPC, dai limiti salvati).
#    In fondo i report XAI di dev e test, su CPU, con mail.
# 2. Sessione 19: i sei sistemi finali, seme 42, su tutto il silver pulito a fette; poi il
#    report su CPU, con mail.
#
# Fette stimate senza misura (il cluster era in manutenzione): AttnLRP ~1 minuto a sogno
# per Gemma 4, il silver 2-3 s a sogno come le pseudo-label. Ogni job riprende da dove si
# era fermato, e il run che applica completa cio' che una fetta ha lasciato.
set -euo pipefail
cd "${TESI:-$HOME/tesi}"

PROVE=${PROVE:-}
FETTE_ATTNLRP=2
FETTE_SILVER=4
SEMI=(42 1000 2000 3000 4000)
SISTEMI=(gemma3_v1_tapt gemma3_v2 t5gemma2_v1_tapt t5gemma2_v2 gemma4_v1_tapt gemma4_v2)
G4=(--sistema gemma4_v1_tapt --rifai-attnlrp)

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
dopo_prove="${PROVE:+afterok:$PROVE}"

# 1. AttnLRP di Gemma 4
applicati=()
fette=()
for ((i = 0; i < FETTE_ATTNLRP; i++)); do
    fette+=("$(lancia "$dopo_prove" hpc/xai.sbatch "${G4[@]}" --fold dev \
        --fetta-mappe "$i/$FETTE_ATTNLRP")")
done
dev=$(lancia "afterany:$(unisci "${fette[@]}")" hpc/xai.sbatch "${G4[@]}" --fold dev \
    --sanita 30 --sonde 40 --sopravvivenza 30)
for s in "${SEMI[@]}"; do
    fette=()
    for ((i = 0; i < FETTE_ATTNLRP; i++)); do
        fette+=("$(lancia "$dopo_prove" hpc/xai.sbatch "${G4[@]}" --fold test --seme "$s" \
            --fetta-mappe "$i/$FETTE_ATTNLRP")")
    done
    extra=()
    [ "$s" = 42 ] && extra=(--naopc 60 --naopc-casuali)
    applicati+=("$(lancia "afterany:$(unisci "${fette[@]}")" hpc/xai.sbatch "${G4[@]}" \
        --fold test --seme "$s" "${extra[@]}")")
done
report_dev=$(lancia "afterok:$dev" --mail-type=END,FAIL hpc/passo_cpu.sbatch hvdc.xai.report dev)
report_test=$(lancia "afterok:$(unisci "${applicati[@]}")" --mail-type=END,FAIL \
    hpc/passo_cpu.sbatch hvdc.xai.report test)

# 2. Sessione 19
silver=()
for sistema in "${SISTEMI[@]}"; do
    for ((i = 0; i < FETTE_SILVER; i++)); do
        silver+=("$(lancia "$dopo_prove" hpc/silver.sbatch --sistema "$sistema" \
            --fetta "$i/$FETTE_SILVER")")
    done
done
report_silver=$(lancia "afterany:$(unisci "${silver[@]}")" --mail-type=END,FAIL \
    hpc/passo_cpu.sbatch hvdc.final.silver report)

echo "AttnLRP: dev $dev, test ${applicati[*]}; report XAI $report_dev (dev) $report_test (test)"
echo "Silver: ${#silver[@]} fette, report $report_silver"
