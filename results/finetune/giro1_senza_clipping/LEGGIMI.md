# Primo giro della griglia B, senza clipping né warmup (2026-10-26/27)

Storie dei 15 run della fase 1 (quattro learning rate più il passo oltre il bordo, 4e-4),
tutti col TAPT e r 16, addestrati **senza gradient clipping e senza warmup**. Gemma 4 a 2e-4
e 4e-4 e T5Gemma 2 a 4e-4 sono collassati (perdita da circa 0,2 a 3,8 in un'epoca, nessuna
uscita leggibile); Gemma 3 no. La griglia è stata rifatta da capo con clipping e warmup,
uguali per tutti: questi numeri restano come documentazione del motivo, e **non entrano
nella scelta** -- `hvdc.finetune.griglia.carica_run` legge solo `results/finetune/`, non le
sottocartelle. Knowledge base §9, punto 7.
