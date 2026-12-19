#!/bin/bash
# La Sessione 18 e le Sessioni 20-21 sul test, in una volta sola: tutto quello che si
# puo' fare in parallelo parte insieme, il resto parte appena finisce cio' da cui dipende.
#
#   bash hpc/catena_test.sh          # da una shell di login, in ~/tesi
#   PROVA=1 bash hpc/catena_test.sh  # stampa i comandi, non lancia nulla
#
# Si rifiuta di partire finche' SBLOCCA_TEST non e' True nel commit allineato: aprire il
# test resta il gesto esplicito di hvdc/final/__init__.py, non di questo script.
#
# Quattro rami, ordinati per quando servono i risultati:
#   1. generazione libera: un job per sistema e seme (60), poi la valutazione su CPU,
#      che scrive reports/final_test.md e manda una mail. Sono le cinque domande;
#   2. decodifica vincolata, solo seme 42 di v1 col TAPT e senza (6 job): il confronto
#      esplorativo con la libera, come sul dev;
#   3. XAI della v1 col TAPT, cinque semi: le mappe a fette (ognuna appena c'e' la
#      generazione del suo seme), poi il run intero che le riunisce e scrive il riassunto;
#   4. NAOPC del seme 42 sui 60 sogni estratti: fette in parallelo appena le mappe del
#      seme 42 sono riunite, ognuna con un secondo giro per il limite delle 24 ore, poi
#      il run che le riunisce. In fondo il report XAI su CPU, con mail.
#
# Le fette sono dimensionate sui tempi del dev riportati a 370 sogni: mappe ~22 h per
# Gemma 3 e T5Gemma 2 e ~44 h per Gemma 4; NAOPC ~3 h a sogno, ~5 per Gemma 4. Ogni job
# riprende da dove si era fermato, e i run che riuniscono completano cio' che manca.
set -euo pipefail
cd "${TESI:-$HOME/tesi}"

if ! grep -q "^SBLOCCA_TEST = True" hvdc/final/__init__.py; then
    if [ -n "${PROVA:-}" ]; then
        echo "(prova: SBLOCCA_TEST e' ancora False, nel run vero lo script si fermerebbe qui)" >&2
    else
        echo "SBLOCCA_TEST e' False: il test e' chiuso. Prima il commit che lo apre." >&2
        exit 1
    fi
fi

MODELLI=(gemma3 t5gemma2 gemma4)
VERSIONI=(v1_tapt v1_base v2 v2_base)
SEMI=(42 1000 2000 3000 4000)
declare -A FETTE_MAPPE=([gemma3]=2 [t5gemma2]=2 [gemma4]=4)
declare -A FETTE_NAOPC=([gemma3]=12 [t5gemma2]=12 [gemma4]=20)
NAOPC=(--fold test --naopc 60 --naopc-casuali)

lancia() {   # lancia <dipendenza o ""> <opzioni sbatch e script> <argomenti...>: il job id
    local dip=$1; shift
    local opz=(--parsable)
    [ -n "$dip" ] && opz+=(--dependency="$dip" --kill-on-invalid-dep=yes)
    if [ -n "${PROVA:-}" ]; then
        echo "sbatch ${opz[*]} $*" >&2
        echo "$RANDOM"
        return
    fi
    # Il 2026-11-09 il primo lancio si e' fermato al quinto job: il nodo di login per un
    # attimo non risolveva "frontend", e con set -e la catena restava a meta', con le
    # dipendenze dei job gia' lanciati mai create. Un sbatch che non raggiunge il
    # controller non ha accodato nulla, quindi riprovare non duplica.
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

# 1. generazione libera, un job per sistema e seme
declare -A GEN
for m in "${MODELLI[@]}"; do
    for v in "${VERSIONI[@]}"; do
        for s in "${SEMI[@]}"; do
            GEN[${m}_${v}_$s]=$(lancia "" hpc/final.sbatch --fold test --sistemi "${m}_$v" --semi "$s")
        done
    done
done
valuta=$(lancia "afterany:$(unisci "${GEN[@]}")" --mail-type=END,FAIL \
    hpc/passo_cpu.sbatch hvdc.final.valuta test)

# 2. vincolata, seme 42, v1 col TAPT e senza
for m in "${MODELLI[@]}"; do
    for v in v1_tapt v1_base; do
        lancia "" hpc/final.sbatch --fold test --sistemi "${m}_$v" --semi 42 --vincolato >/dev/null
    done
done

# 3. XAI della v1 col TAPT: mappe a fette, poi il run che le riunisce
declare -A RIUNITE
for m in "${MODELLI[@]}"; do
    for s in "${SEMI[@]}"; do
        k=${FETTE_MAPPE[$m]}
        fette=()
        for ((i = 0; i < k; i++)); do
            fette+=("$(lancia "afterok:${GEN[${m}_v1_tapt_$s]}" hpc/xai.sbatch \
                --sistema "${m}_v1_tapt" --seme "$s" --fold test --fetta-mappe "$i/$k")")
        done
        RIUNITE[${m}_$s]=$(lancia "afterany:$(unisci "${fette[@]}")" hpc/xai.sbatch \
            --sistema "${m}_v1_tapt" --seme "$s" --fold test)
    done
done

# 4. NAOPC del seme 42: fette, secondo giro di ognuna, poi la riunione
ultimi=()
for m in "${MODELLI[@]}"; do
    k=${FETTE_NAOPC[$m]}
    fette=()
    for ((i = 0; i < k; i++)); do
        x=$(lancia "afterok:${RIUNITE[${m}_42]}" hpc/xai.sbatch \
            --sistema "${m}_v1_tapt" --seme 42 "${NAOPC[@]}" --fetta "$i/$k")
        fette+=("$x" "$(lancia "afterany:$x" hpc/xai.sbatch \
            --sistema "${m}_v1_tapt" --seme 42 "${NAOPC[@]}" --fetta "$i/$k")")
    done
    ultimi+=("$(lancia "afterany:$(unisci "${fette[@]}")" hpc/xai.sbatch \
        --sistema "${m}_v1_tapt" --seme 42 "${NAOPC[@]}")")
done
report=$(lancia "afterany:$(unisci "${ultimi[@]}" "${RIUNITE[@]}")" --mail-type=END,FAIL \
    hpc/passo_cpu.sbatch hvdc.xai.report test)

echo "catena del test lanciata: ${#GEN[@]} generazioni, valutazione nel job $valuta, report XAI nel job $report"
