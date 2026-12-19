#!/bin/bash
# La regola della divergenza (2026-11-06) riapre due scelte di Gemma 4: la v1
# senza TAPT (1e-4 r64 -> 1e-4 r16) e la v2 (2e-4 r16 -> 1e-4, con r 64 da
# provare). Questo script lancia in una volta sola tutto quello che ne segue,
# in catena: ogni job parte quando finiscono quelli da cui dipende.
#
#   bash hpc/catena_divergenza.sh          # da una shell di login, in ~/tesi
#   PROVA=1 bash hpc/catena_divergenza.sh  # stampa i comandi, non lancia nulla
#
# I job che possono toccare le 24 ore (le pseudo-label, circa 24 h ciascuna)
# hanno un secondo giro uguale, in `afterany`: riprende da dove si era fermato
# il primo e, se aveva finito, esce subito. Un job che fallisce cancella quelli
# che dipendono da lui (`--kill-on-invalid-dep`), invece di lasciarli in coda.
#
# In fondo, un passo CPU raccoglie le predizioni, sceglie la quantita' di silver
# e stampa lo stato delle griglie (`python -m hvdc.finetune.griglia`). Se un run
# nuovo e' divergente, la regola chiede un altro giro: la catena si ferma li',
# e si rilancia dopo aver guardato.
set -euo pipefail
cd "${TESI:-$HOME/tesi}"
M=gemma4
SEMI=(1000 2000 3000 4000)

lancia() {   # lancia <dipendenza o ""> <script> <argomenti...>: stampa il job id
    local dip=$1; shift
    local opz=(--parsable)
    [ -n "$dip" ] && opz+=(--dependency="$dip" --kill-on-invalid-dep=yes)
    if [ -n "${PROVA:-}" ]; then
        echo "sbatch ${opz[*]} $*" >&2
        echo "$RANDOM"
        return
    fi
    sbatch "${opz[@]}" "$@"
}
unisci() { local IFS=:; echo "$*"; }

# 1. v1 senza TAPT: la scelta nuova (col confronto vincolato, su GPU), poi i semi
a=$(lancia "" hpc/finetune.sbatch $M --senza-tapt --prosegui)
semi=()
for s in "${SEMI[@]}"; do
    semi+=("$(lancia "afterok:$a" hpc/finetune.sbatch $M --senza-tapt --seme "$s")")
done

# 2. il teacher senza TAPT e' cambiato: le sue predizioni sul dev, i pesi, le
#    pseudo-label dei 10.000 sogni (pilota ed estensione, cinque campioni)
r=$(lancia "afterok:$a" hpc/passo_cpu.sbatch hvdc.finetune.raccogli)
p=$(lancia "afterok:$r" hpc/passo_cpu.sbatch hvdc.selftrain.pesi --model $M --senza-tapt)
pseudo=()
for insieme in pilota estensione; do
    x=$(lancia "afterok:$a" hpc/pseudo.sbatch $M --senza-tapt --insieme $insieme --campioni 5)
    pseudo+=("$(lancia "afterany:$x" hpc/pseudo.sbatch $M --senza-tapt --insieme $insieme --campioni 5)")
done

# 3. v2 col TAPT: r 64 a 1e-4, poi la scelta. Il terzo passo registra la scelta
#    se il secondo ha dovuto riprendere il run; altrimenti la riscrive uguale
c1=$(lancia "" hpc/v2.sbatch $M --prosegui)
c2=$(lancia "afterany:$c1" hpc/v2.sbatch $M --prosegui)
c3=$(lancia "afterok:$c2" hpc/v2.sbatch $M --prosegui)

# 4. v2 col TAPT, cinque semi a 5.000 (il 42 e' il run della griglia) e a 10.000
for s in "${SEMI[@]}"; do
    semi+=("$(lancia "afterok:$c3" hpc/v2.sbatch $M --seme "$s")")
done
for s in 42 "${SEMI[@]}"; do
    semi+=("$(lancia "afterok:$c3" hpc/v2.sbatch $M --seme "$s" --silver 10000)")
done

# 5. v2 senza TAPT: aspetta la configurazione, i pesi e le pseudo-label nuove
dip="afterok:$(unisci "$c3" "$p" "${pseudo[@]}")"
for t in 5000 10000; do
    for s in 42 "${SEMI[@]}"; do
        semi+=("$(lancia "$dip" hpc/v2.sbatch $M --senza-tapt --seme "$s" --silver $t)")
    done
done

# 6. in fondo: le predizioni dei semi, la quantita' di silver, lo stato
f1=$(lancia "afterany:$(unisci "${semi[@]}")" hpc/passo_cpu.sbatch hvdc.finetune.raccogli)
f2=$(lancia "afterok:$f1" hpc/passo_cpu.sbatch hvdc.selftrain.v2 --model $M --scegli-silver)
f3=$(lancia "afterany:$f2" --mail-type=END,FAIL hpc/passo_cpu.sbatch hvdc.finetune.griglia)

echo "catena lanciata: ${#semi[@]} run di training; controllo finale nel job $f3"
echo "  v1 senza TAPT $a, v2 col TAPT $c1 $c2 $c3, pseudo-label ${pseudo[*]}"
