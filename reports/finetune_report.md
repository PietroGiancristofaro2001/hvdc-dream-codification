# Fine-tuning: risultati sul dev

Generato da `python run.py finetune report` a partire da `results/finetune/`. Non modificare a mano.

Scheda di tutti i run: NVIDIA A40.
La griglia usa un seme solo (42); la variabilita' fra semi si misura sulle configurazioni scelte, nella sezione dedicata.

## La griglia B

Macro F1 sul dev intero (276 sogni) all'epoca migliore di ogni run. In grassetto la configurazione scelta dalle regole di `hvdc/finetune/griglia.py`.

### gemma3 — base

| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |
|---|---|---|---|---|---|---|
| 0.0008 | 16 | 6 / 8 | 0.397 | 0.516 | 0 | 7.0 |
| **0.0004** | 16 | 7 / 8 | **0.445** | 0.548 | 4 | 12.6 |
| 0.0002 | 16 | 7 / 8 | 0.434 | 0.528 | 8 | 18.6 |
| 0.0001 | 16 | 8 / 9 | 0.411 | 0.509 | 3 | 10.5 |
| 5e-05 | 16 | 9 / 10 | 0.362 | 0.449 | 7 | 12.6 |
| 2.5e-05 | 16 | 8 / 9 | 0.302 | 0.363 | 12 | 12.5 |
| 0.0004 | 64 | 9 / 10 | 0.417 | 0.493 | 6 | 42.1 |

### gemma3 — tapt

| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |
|---|---|---|---|---|---|---|
| **0.0004** | 16 | 7 / 8 | **0.465** | 0.545 | 2 | 8.4 |
| 0.0002 | 16 | 7 / 8 | 0.455 | 0.537 | 3 | 10.7 |
| 0.0001 | 16 | 8 / 9 | 0.443 | 0.512 | 2 | 10.8 |
| 5e-05 | 16 | 8 / 9 | 0.404 | 0.471 | 2 | 10.5 |
| 2.5e-05 | 16 | 13 / 14 | 0.333 | 0.389 | 4 | 9.5 |
| 0.0004 | 64 | 8 / 9 | 0.440 | 0.515 | 0 | 17.7 |

### gemma4 — base

| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |
|---|---|---|---|---|---|---|
| 0.0008 | 16 | 5 / 8 | 0.288 | 0.407 | 7 | 2454.0 |
| 0.0004 | 16 | 6 / 8 | 0.457 | 0.532 | 11 | 25392.3 |
| 0.0002 | 16 | 4 / 8 | 0.471 | 0.580 | 2 | 2548.7 |
| **0.0001** | 16 | 8 / 9 | **0.482** | 0.572 | 0 | 10.0 |
| 5e-05 | 16 | 7 / 8 | 0.464 | 0.561 | 1 | 596.2 |
| 2.5e-05 | 16 | 8 / 9 | 0.439 | 0.520 | 4 | 28.3 |
| 0.0001 | 64 | 6 / 8 | 0.507 | 0.590 | 0 | 21.0 |

### gemma4 — tapt

| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |
|---|---|---|---|---|---|---|
| 0.0004 | 16 | 1 / 8 | 0.070 | 0.149 | 9 | 444.2 |
| **0.0002** | 16 | 7 / 8 | **0.491** | 0.587 | 1 | 48.1 |
| 0.0001 | 16 | 6 / 8 | 0.483 | 0.545 | 8 | 15.6 |
| 5e-05 | 16 | 7 / 8 | 0.462 | 0.544 | 4 | 30.7 |
| 2.5e-05 | 16 | 8 / 9 | 0.409 | 0.497 | 5 | 23.6 |
| 0.0002 | 64 | 3 / 8 | 0.389 | 0.480 | 22 | 29520.4 |

### t5gemma2 — base

| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |
|---|---|---|---|---|---|---|
| 0.0008 | 16 | 8 / 9 | 0.060 | 0.062 | 67 | 3244626.8 |
| 0.0004 | 16 | 8 / 9 | 0.436 | 0.537 | 1 | 68.4 |
| **0.0002** | 16 | 7 / 8 | **0.507** | 0.590 | 0 | 45.5 |
| 0.0001 | 16 | 6 / 8 | 0.501 | 0.564 | 10 | 67.5 |
| 5e-05 | 16 | 9 / 10 | 0.502 | 0.578 | 1 | 243.8 |
| 2.5e-05 | 16 | 8 / 9 | 0.463 | 0.528 | 1 | 93.6 |
| 0.0002 | 64 | 8 / 9 | 0.442 | 0.516 | 3 | 117.2 |

### t5gemma2 — tapt

| lr | r | epoca migliore / epoche | Macro F1 | Micro F1 | non parsati | norma grad. max |
|---|---|---|---|---|---|---|
| 0.0004 | 16 | 8 / 9 | 0.442 | 0.521 | 2 | 73.3 |
| **0.0002** | 16 | 8 / 9 | **0.505** | 0.589 | 0 | 37.7 |
| 0.0001 | 16 | 6 / 8 | 0.492 | 0.596 | 1 | 46.9 |
| 5e-05 | 16 | 7 / 8 | 0.489 | 0.562 | 1 | 38.1 |
| 2.5e-05 | 16 | 8 / 9 | 0.461 | 0.539 | 0 | 41.8 |
| 0.0002 | 64 | 7 / 8 | 0.442 | 0.500 | 3 | 95.7 |

## Decodifica libera contro vincolata

Sul checkpoint scelto, stessi sogni. Ipotesi registrata prima del run: il vincolo non migliora la Macro F1 ([F3](../docs/findings.md)). "Libero, rigenerato" e' la stessa generazione libera ripetuta: la differenza dalla colonna precedente e' il non determinismo della generazione, non del modello.

| modello | Macro F1 libero (selezione) | libero, rigenerato | vincolato | vincolato − libero |
|---|---|---|---|---|
| gemma3_tapt | 0.4646 | 0.4688 | 0.4419 | -0.0269 |
| t5gemma2_tapt | 0.5052 | 0.5038 | 0.4656 | -0.0382 |
| gemma4_tapt | 0.4914 | 0.4929 | 0.4687 | -0.0242 |
| gemma3_base | 0.4449 | 0.4561 | 0.4263 | -0.0298 |
| t5gemma2_base | 0.5071 | 0.5114 | 0.4763 | -0.0351 |
| gemma4_base | 0.4824 | 0.4810 | 0.4692 | -0.0118 |

## Confronto con la baseline

Dev meno 1 sogno/i few-shot della baseline (norms-m_0462): **275 sogni**, gli stessi per tutti. Intervalli bootstrap al 95 % sui sogni. La differenza dalla baseline e' appaiata: stessi sogni ricampionati per i due sistemi.

| sistema | Macro F1 [IC 95 %] | Micro F1 | Macro F1 senza le 4 rare | Δ Macro F1 dalla baseline [IC 95 %] |
|---|---|---|---|---|
| baseline (Sonnet 4.6 + skill) | 0.330 [0.298, 0.357] | 0.345 | 0.329 | — |
| gemma3_tapt | 0.467 [0.429, 0.502] | 0.547 | 0.514 | +0.137 [+0.097, +0.177] |
| t5gemma2_tapt | 0.501 [0.469, 0.534] | 0.587 | 0.541 | +0.171 [+0.136, +0.208] |
| gemma4_tapt | 0.493 [0.457, 0.523] | 0.587 | 0.548 | +0.163 [+0.131, +0.197] |
| gemma3_base | 0.446 [0.410, 0.480] | 0.547 | 0.512 | +0.116 [+0.077, +0.155] |
| t5gemma2_base | 0.508 [0.474, 0.539] | 0.590 | 0.546 | +0.178 [+0.144, +0.217] |
| gemma4_base | 0.475 [0.439, 0.508] | 0.571 | 0.532 | +0.145 [+0.106, +0.185] |

Le 4 rare sono sex, succ, gf, fail: insieme meno positivi di ognuna delle altre categorie. La colonna dice quanto della Macro F1 dipende da loro.

### F1 per categoria

| categoria | baseline (Sonnet 4.6 + skill) | gemma3_tapt | t5gemma2_tapt | gemma4_tapt | gemma3_base | t5gemma2_base | gemma4_base |
|---|---|---|---|---|---|---|---|
| char | 0.360 | 0.604 | 0.632 | 0.610 | 0.578 | 0.603 | 0.593 |
| fri | 0.109 | 0.263 | 0.278 | 0.375 | 0.284 | 0.357 | 0.335 |
| agg | 0.115 | 0.182 | 0.227 | 0.248 | 0.281 | 0.270 | 0.224 |
| sex | 0.105 | 0.310 | 0.424 | 0.442 | 0.278 | 0.361 | 0.376 |
| emot | 0.545 | 0.702 | 0.685 | 0.716 | 0.673 | 0.707 | 0.734 |
| mf | 0.369 | 0.451 | 0.468 | 0.446 | 0.389 | 0.476 | 0.409 |
| mod | 0.329 | 0.649 | 0.718 | 0.638 | 0.666 | 0.705 | 0.635 |
| obj | 0.461 | 0.708 | 0.756 | 0.737 | 0.695 | 0.756 | 0.713 |
| act | 0.312 | 0.491 | 0.559 | 0.567 | 0.495 | 0.553 | 0.570 |
| set | 0.364 | 0.578 | 0.543 | 0.594 | 0.551 | 0.489 | 0.577 |
| succ | 0.328 | 0.444 | 0.448 | 0.426 | 0.326 | 0.632 | 0.462 |
| gf | 0.519 | 0.231 | 0.308 | 0.182 | 0.133 | 0.111 | 0.125 |
| fail | 0.373 | 0.455 | 0.471 | 0.429 | 0.450 | 0.586 | 0.421 |

### Il contingente dell'ablazione di precisione

Scatta se il migliore fine-tunato resta oltre 10 punti di Macro F1 sotto la baseline sul dev. Migliore: t5gemma2_base, 0.508 contro 0.330: **non scatta**.

### Controprova

Macro F1 sul dev intero ricalcolata dalle predizioni salvate, contro quella registrata dal run all'epoca scelta. Devono coincidere.

| modello | registrata | ricalcolata |
|---|---|---|
| gemma3_tapt | 0.4646 | 0.4646 |
| t5gemma2_tapt | 0.5052 | 0.5052 |
| gemma4_tapt | 0.4914 | 0.4914 |
| gemma3_base | 0.4449 | 0.4449 |
| t5gemma2_base | 0.5071 | 0.5071 |
| gemma4_base | 0.4824 | 0.4824 |

## Ablazione del TAPT

Stessa griglia B, stesse regole, partendo dal modello base invece che dai pesi col TAPT. Dev intero. Se la griglia senza TAPT non e' ancora chiusa, la colonna riporta il migliore finora, segnato come provvisorio.

| modello | col TAPT | senza TAPT | Δ (TAPT − base) [IC 95 %] | sd fra semi (TAPT) | semi extra all'ablazione |
|---|---|---|---|---|---|
| gemma3 | 0.465 | 0.445 | +0.020 [-0.011, +0.050] | 0.005 (5 semi) | no |
| gemma4 | 0.491 | 0.482 | +0.009 [-0.032, +0.050] | 0.014 (5 semi) | si' |
| t5gemma2 | 0.505 | 0.507 | -0.002 [-0.040, +0.033] | 0.008 (5 semi) | si' |

## Variabilita' fra semi

La configurazione scelta riaddestrata con i semi 42, 1000, 2000, 3000, 4000: Macro F1 sul dev all'epoca migliore di ciascun run, scelta sul dev come per il seme 42. Si riporta la media, mai il seme migliore.

| modello | condizione | seme 42 | seme 1000 | seme 2000 | seme 3000 | seme 4000 | media ± sd | semi |
|---|---|---|---|---|---|---|---|---|
| gemma3 | base | 0.445 | 0.446 | 0.438 | 0.472 | 0.489 | 0.458 ± 0.022 | 5 |
| gemma3 | tapt | 0.465 | 0.457 | 0.459 | 0.452 | 0.464 | 0.459 ± 0.005 | 5 |
| gemma4 | base | 0.482 | 0.475 | 0.506 | 0.490 | 0.481 | 0.487 ± 0.012 | 5 |
| gemma4 | tapt | 0.491 | 0.506 | 0.502 | 0.528 | 0.499 | 0.505 ± 0.014 | 5 |
| t5gemma2 | base | 0.507 | 0.505 | 0.500 | 0.475 | 0.505 | 0.499 ± 0.013 | 5 |
| t5gemma2 | tapt | 0.505 | 0.516 | 0.515 | 0.506 | 0.495 | 0.507 ± 0.008 | 5 |

## Cross-validation a 5 fold (train + dev)

Configurazioni congelate dalla griglia col TAPT, epoche fisse, valutata solo l'ultima; un seme per fold, lo stesso per i tre modelli. Il test non c'entra. Non annidata: misura quanto la classifica regge al cambio di split, non una stima imparziale del punteggio (Cawley & Talbot, 2010).

| modello | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | media ± sd |
|---|---|---|---|---|---|---|
| gemma3 | 0.423 | 0.470 | 0.474 | 0.408 | 0.459 | 0.447 ± 0.030 |
| t5gemma2 | 0.463 | 0.497 | 0.453 | 0.473 | 0.461 | 0.469 ± 0.017 |
| gemma4 | 0.445 | 0.502 | 0.493 | 0.489 | 0.463 | 0.478 ± 0.024 |

### Differenze appaiate (1475 sogni fuori fold)

L'intervallo ricampiona i sogni, non gli addestramenti: dice quanto la differenza dipende da quali sogni capitano, non quanto cambierebbe riaddestrando. La variabilita' fra addestramenti e' la colonna per fold, e la misurano i cinque semi.

| confronto | vinti / 5 fold | Δ media per fold ± sd | Δ Macro F1 fuori fold [IC 95 %] |
|---|---|---|---|
| t5gemma2 − gemma3 | 4 | +0.023 ± 0.033 | +0.021 [+0.004, +0.037] |
| gemma4 − t5gemma2 | 4 | +0.009 ± 0.021 | +0.009 [-0.008, +0.026] |
| gemma4 − gemma3 | 5 | +0.032 ± 0.029 | +0.030 [+0.015, +0.045] |
