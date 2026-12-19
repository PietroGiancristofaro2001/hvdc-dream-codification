# Valutazione finale — test

Generato da `python run.py final test`. Non modificare a mano.

Insieme di confronto: 369 sogni del test, meno 1 few-shot della baseline (b-baseline_1170). Decodifica libera per tutti. Macro F1 corpus-level: media dei semi, deviazione standard fra semi, intervallo bootstrap al 95 % sui sogni (10000 ricampionamenti, gli stessi per tutti).

## Tabella principale

| sistema | semi | Macro F1 (media) | sd fra semi | IC 95 % sui sogni |
|---|---|---|---|---|
| t5gemma2_v2_base | 5 | 0.513 | 0.012 | [0.488, 0.537] |
| t5gemma2_v2 | 5 | 0.509 | 0.009 | [0.482, 0.532] |
| gemma4_v2 | 5 | 0.493 | 0.010 | [0.468, 0.516] |
| gemma4_v2_base | 5 | 0.489 | 0.008 | [0.463, 0.513] |
| t5gemma2_v1_base | 5 | 0.486 | 0.007 | [0.461, 0.509] |
| t5gemma2_v1_tapt | 5 | 0.483 | 0.010 | [0.458, 0.505] |
| gemma3_v2 | 5 | 0.479 | 0.010 | [0.455, 0.502] |
| gemma4_v1_tapt | 5 | 0.471 | 0.012 | [0.446, 0.494] |
| gemma3_v2_base | 5 | 0.469 | 0.015 | [0.441, 0.492] |
| gemma4_v1_base | 5 | 0.463 | 0.020 | [0.439, 0.485] |
| gemma3_v1_base | 5 | 0.454 | 0.018 | [0.429, 0.477] |
| gemma3_v1_tapt | 5 | 0.446 | 0.010 | [0.421, 0.468] |
| baseline | 1 | 0.314 | — | [0.286, 0.341] |

## Domande dichiarate

Le cinque domande pre-registrate prima di aprire il test (le prime quattro il 2026-10-31, la quinta il 2026-11-03): solo su queste la tesi conclude. p bootstrap a due code, corretti insieme con Holm; quelle sui modelli sono un test ciascuna sulla media dei Δ dei modelli disponibili. Tutti gli altri confronti sono **esplorativi**.

| domanda | Δ Macro F1 | IC 95 % | sd fra semi | modelli | p | p Holm | a α = 0.05 |
|---|---|---|---|---|---|---|---|
| RQ1: migliore fine-tunato − baseline | +0.195 | [+0.167, +0.223] | 0.009 | 1 | 0.0002 | 0.0010 | si |
| RQ2: T5Gemma 2 − Gemma 3 (v1) | +0.037 | [+0.023, +0.051] | 0.015 | 1 | 0.0002 | 0.0010 | si |
| TAPT: v1 − v1 senza TAPT, media dei modelli | -0.001 | [-0.009, +0.007] | 0.003 | 3 | 0.7401 | 0.8771 | no |
| self-training: v2 − v1, media dei modelli | +0.027 | [+0.020, +0.035] | 0.006 | 3 | 0.0002 | 0.0010 | si |
| TAPT dopo il self-training: v2 − v2 senza TAPT, media dei modelli | +0.003 | [-0.005, +0.012] | 0.008 | 3 | 0.4386 | 0.8771 | no |

**Interazione TAPT × self-training** (descrittiva, senza test): (v2 − v2 senza TAPT) − (v1 − v1 senza TAPT), media di 3 modelli, +0.005 [-0.006, +0.016]. E' la differenza fra la quinta domanda e la terza: un test suo conterebbe due volte gli stessi dati.

### RQ1 senza Ed (esplorativo)

Lo stesso confronto sui 340 sogni fuori da `Ed: dreams of his late wife`: nessun test dichiarato, RQ1 resta quella sopra.

| sistema | Δ Macro F1 contro la baseline, senza Ed | IC 95 % |
|---|---|---|
| t5gemma2_v2 | +0.172 | [+0.146, +0.198] |

## Confronti appaiati

Sistema di RQ1, scelto sul dev: **t5gemma2_v2**. Δ = A − B sulla media dei semi; intervallo sui sogni ricampionati insieme per A e B.

| confronto | A | B | Δ Macro F1 | IC 95 % | P(Δ > 0) |
|---|---|---|---|---|---|
| RQ1: migliore fine-tunato − baseline | t5gemma2_v2 | baseline | +0.195 | [+0.167, +0.223] | 1.00 |
| gemma3 v1 − baseline | gemma3_v1_tapt | baseline | +0.132 | [+0.105, +0.158] | 1.00 |
| t5gemma2 v1 − baseline | t5gemma2_v1_tapt | baseline | +0.169 | [+0.140, +0.196] | 1.00 |
| gemma4 v1 − baseline | gemma4_v1_tapt | baseline | +0.157 | [+0.127, +0.185] | 1.00 |
| RQ2: T5Gemma 2 − Gemma 3 (v1) | t5gemma2_v1_tapt | gemma3_v1_tapt | +0.037 | [+0.023, +0.051] | 1.00 |
| RQ2: T5Gemma 2 − Gemma 3 (v2) | t5gemma2_v2 | gemma3_v2 | +0.029 | [+0.013, +0.045] | 1.00 |
| Gemma 4 − T5Gemma 2 (v1) | gemma4_v1_tapt | t5gemma2_v1_tapt | -0.011 | [-0.027, +0.004] | 0.07 |
| Gemma 4 − Gemma 3 (v1) | gemma4_v1_tapt | gemma3_v1_tapt | +0.025 | [+0.010, +0.040] | 1.00 |
| TAPT, gemma3: v1 − v1 senza TAPT | gemma3_v1_tapt | gemma3_v1_base | -0.008 | [-0.020, +0.003] | 0.08 |
| TAPT, t5gemma2: v1 − v1 senza TAPT | t5gemma2_v1_tapt | t5gemma2_v1_base | -0.003 | [-0.016, +0.010] | 0.30 |
| TAPT, gemma4: v1 − v1 senza TAPT | gemma4_v1_tapt | gemma4_v1_base | +0.008 | [-0.005, +0.021] | 0.89 |
| self-training, gemma3: v2 − v1 | gemma3_v2 | gemma3_v1_tapt | +0.034 | [+0.022, +0.045] | 1.00 |
| self-training, t5gemma2: v2 − v1 | t5gemma2_v2 | t5gemma2_v1_tapt | +0.026 | [+0.012, +0.040] | 1.00 |
| self-training, gemma4: v2 − v1 | gemma4_v2 | gemma4_v1_tapt | +0.022 | [+0.010, +0.036] | 1.00 |
| TAPT, gemma3: v2 − v2 senza TAPT | gemma3_v2 | gemma3_v2_base | +0.011 | [+0.001, +0.021] | 0.98 |
| TAPT, t5gemma2: v2 − v2 senza TAPT | t5gemma2_v2 | t5gemma2_v2_base | -0.005 | [-0.021, +0.010] | 0.26 |
| TAPT, gemma4: v2 − v2 senza TAPT | gemma4_v2 | gemma4_v2_base | +0.004 | [-0.009, +0.019] | 0.74 |
| self-training senza TAPT, gemma3: v2 − v1 | gemma3_v2_base | gemma3_v1_base | +0.014 | [+0.001, +0.028] | 0.98 |
| self-training senza TAPT, t5gemma2: v2 − v1 | t5gemma2_v2_base | t5gemma2_v1_base | +0.027 | [+0.015, +0.041] | 1.00 |
| self-training senza TAPT, gemma4: v2 − v1 | gemma4_v2_base | gemma4_v1_base | +0.026 | [+0.012, +0.040] | 1.00 |

## Per categoria

F1 media dei semi. Le categorie marcate † sono rare: confronti **esplorativi**.

| categoria | codici gold | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| char | 1126 | 0.377 | 0.591 | 0.627 | 0.607 | 0.599 | 0.632 | 0.634 |
| fri | 341 | 0.108 | 0.256 | 0.308 | 0.298 | 0.271 | 0.313 | 0.297 |
| agg | 264 | 0.132 | 0.222 | 0.248 | 0.269 | 0.230 | 0.305 | 0.273 |
| sex † | 52 | 0.126 | 0.188 | 0.218 | 0.238 | 0.236 | 0.227 | 0.221 |
| emot | 277 | 0.542 | 0.706 | 0.734 | 0.748 | 0.735 | 0.754 | 0.763 |
| mf | 186 | 0.312 | 0.380 | 0.424 | 0.424 | 0.421 | 0.440 | 0.442 |
| mod | 530 | 0.389 | 0.694 | 0.720 | 0.690 | 0.738 | 0.769 | 0.726 |
| obj | 1057 | 0.495 | 0.637 | 0.689 | 0.672 | 0.709 | 0.729 | 0.716 |
| act | 949 | 0.315 | 0.505 | 0.553 | 0.534 | 0.515 | 0.578 | 0.562 |
| set | 246 | 0.365 | 0.531 | 0.578 | 0.556 | 0.579 | 0.595 | 0.587 |
| succ † | 29 | 0.405 | 0.471 | 0.457 | 0.420 | 0.481 | 0.466 | 0.454 |
| gf † | 20 | 0.242 | 0.294 | 0.356 | 0.292 | 0.337 | 0.435 | 0.360 |
| fail † | 30 | 0.272 | 0.320 | 0.362 | 0.376 | 0.383 | 0.367 | 0.379 |

## Per collezione e per scope

Macro F1 media dei semi sui sottoinsiemi. Collezioni con meno di 20 sogni nel fold: solo indicative.

| sottoinsieme | sogni | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| collezione: Barb Sanders: baseline | 49 | 0.150 | 0.312 | 0.310 | 0.342 | 0.299 | 0.334 | 0.337 |
| collezione: Bea 1: a high school student | 34 | 0.195 | 0.344 | 0.375 | 0.365 | 0.396 | 0.396 | 0.387 |
| collezione: Ed: dreams of his late wife | 29 | 0.060 | 0.410 | 0.502 | 0.447 | 0.434 | 0.517 | 0.476 |
| collezione: Emma: 48 years of dreams | 61 | 0.281 | 0.441 | 0.518 | 0.465 | 0.499 | 0.501 | 0.494 |
| collezione: Hall/VdC Norms: Female | 97 | 0.342 | 0.431 | 0.463 | 0.442 | 0.468 | 0.489 | 0.487 |
| collezione: Hall/VdC Norms: Male | 99 | 0.379 | 0.436 | 0.459 | 0.448 | 0.463 | 0.480 | 0.463 |
| scope: 9 categorie | 173 | 0.186 | 0.382 | 0.415 | 0.421 | 0.415 | 0.445 | 0.434 |
| scope: 13 categorie | 196 | 0.372 | 0.440 | 0.467 | 0.455 | 0.469 | 0.488 | 0.483 |

## Struttura e coerenza

Media dei semi. HCS: riferimenti a personaggi validi; codici conformi alla grammatica.

| sistema | Micro F1 | exact match | HCS | sogni senza violazioni | codici conformi |
|---|---|---|---|---|---|
| baseline | 0.361 | 0.003 | 0.989 | 0.949 | 0.954 |
| gemma3_v1_tapt | 0.543 | 0.014 | 0.995 | 0.982 | 0.997 |
| t5gemma2_v1_tapt | 0.582 | 0.031 | 0.996 | 0.983 | 0.997 |
| gemma4_v1_tapt | 0.569 | 0.031 | 0.998 | 0.990 | 0.997 |
| gemma3_v2 | 0.573 | 0.024 | 0.998 | 0.989 | 0.996 |
| t5gemma2_v2 | 0.609 | 0.040 | 0.996 | 0.982 | 0.997 |
| gemma4_v2 | 0.595 | 0.031 | 0.999 | 0.991 | 0.998 |

## Vincolata contro libera

Esplorativo. Seme 42, v1 col TAPT e senza; lo stesso checkpoint generato libero e con la grammatica dei codici (`hvdc/finetune/schema.py`). Δ = vincolata − libera, intervallo sui 369 sogni ricampionati insieme. Il sistema di ogni domanda resta quello libero.

| sistema | libera | vincolata | Δ Macro F1 | IC 95 % | P(Δ > 0) | non parsati libera | non parsati vincolata |
|---|---|---|---|---|---|---|---|
| gemma3_v1_tapt | 0.438 | 0.432 | -0.005 | [-0.025, +0.015] | 0.30 | 0/369 | 0/369 |
| gemma3_v1_base | 0.445 | 0.438 | -0.007 | [-0.025, +0.012] | 0.22 | 0/369 | 0/369 |
| t5gemma2_v1_tapt | 0.480 | 0.461 | -0.019 | [-0.039, +0.000] | 0.03 | 0/369 | 0/369 |
| t5gemma2_v1_base | 0.477 | 0.458 | -0.019 | [-0.036, -0.002] | 0.01 | 0/369 | 0/369 |
| gemma4_v1_tapt | 0.459 | 0.450 | -0.009 | [-0.029, +0.012] | 0.20 | 0/369 | 0/369 |
| gemma4_v1_base | 0.470 | 0.433 | -0.037 | [-0.055, -0.019] | 0.00 | 0/369 | 0/369 |

## Presenza per sogno

La categoria c'e' o no nel sogno, nel gold e nella predizione: giusta anche quando il codice e' sbagliato. F1 di presenza, media dei semi; esplorativa.

| categoria | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|
| char | 0.996 | 0.989 | 0.992 | 0.985 | 0.994 | 0.994 | 0.991 |
| fri | 0.741 | 0.797 | 0.828 | 0.809 | 0.801 | 0.844 | 0.820 |
| agg | 0.779 | 0.799 | 0.839 | 0.830 | 0.812 | 0.851 | 0.831 |
| sex † | 0.706 | 0.719 | 0.749 | 0.777 | 0.775 | 0.773 | 0.776 |
| emot | 0.814 | 0.905 | 0.906 | 0.911 | 0.915 | 0.927 | 0.914 |
| mf | 0.688 | 0.770 | 0.787 | 0.771 | 0.789 | 0.770 | 0.793 |
| mod | 0.805 | 0.957 | 0.963 | 0.945 | 0.970 | 0.972 | 0.954 |
| obj | 0.992 | 0.981 | 0.987 | 0.978 | 0.994 | 0.991 | 0.989 |
| act | 0.990 | 0.974 | 0.983 | 0.963 | 0.983 | 0.982 | 0.975 |
| set | 1.000 | 0.986 | 0.995 | 0.981 | 0.998 | 0.998 | 0.992 |
| succ † | 0.528 | 0.540 | 0.547 | 0.520 | 0.559 | 0.542 | 0.539 |
| gf † | 0.375 | 0.354 | 0.405 | 0.347 | 0.399 | 0.498 | 0.479 |
| fail † | 0.359 | 0.373 | 0.393 | 0.415 | 0.421 | 0.443 | 0.417 |
| **media** | 0.752 | 0.780 | 0.798 | 0.787 | 0.801 | 0.814 | 0.805 |

## Accordo perfetto

La misura di affidabilita' di Hall e Van de Castle, TP / (TP + FP + FN), media dei semi; accanto, l'accordo fra codificatori umani nello studio su Barb Sanders. Gli umani sono confrontati fra loro, il modello con un gold di consenso: il confronto e' indicativo.

| categoria | umani | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| char | 0.92 | 0.233 | 0.420 | 0.456 | 0.436 | 0.428 | 0.462 | 0.465 |
| fri | 0.84 | 0.057 | 0.147 | 0.182 | 0.175 | 0.157 | 0.186 | 0.175 |
| agg | 0.92 | 0.070 | 0.125 | 0.142 | 0.155 | 0.130 | 0.180 | 0.158 |
| sex † | 1.00 | 0.067 | 0.104 | 0.125 | 0.135 | 0.135 | 0.129 | 0.124 |
| emot | 0.88 | 0.371 | 0.546 | 0.580 | 0.598 | 0.582 | 0.606 | 0.617 |
| mf | 0.88 | 0.185 | 0.235 | 0.269 | 0.269 | 0.267 | 0.282 | 0.284 |
| mod | — | 0.241 | 0.532 | 0.563 | 0.528 | 0.585 | 0.624 | 0.571 |
| obj | — | 0.329 | 0.468 | 0.526 | 0.507 | 0.549 | 0.574 | 0.558 |
| act | — | 0.187 | 0.338 | 0.382 | 0.365 | 0.347 | 0.407 | 0.391 |
| set | — | 0.224 | 0.362 | 0.407 | 0.387 | 0.407 | 0.424 | 0.417 |
| succ † | 0.78 | 0.254 | 0.310 | 0.298 | 0.266 | 0.317 | 0.305 | 0.294 |
| gf † | 0.88 | 0.138 | 0.174 | 0.217 | 0.172 | 0.204 | 0.279 | 0.220 |
| fail † | 0.78 | 0.157 | 0.192 | 0.222 | 0.232 | 0.238 | 0.228 | 0.235 |

## Indici del sognatore

Gli indici HVdC calcolati dai codici gold e dai predetti, ognuno letto rispetto alle norme pubblicate del sesso del sognatore con la *h* di Cohen (fasce di Domhoff: fino a 0.20 piccola, fino a 0.40 media, oltre grande). Quota di indici su cui il resoconto dai codici predetti dice la stessa cosa (direzione e fascia), media dei semi; esplorativa.

| sognatore | sogni | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| Barb Sanders: baseline | 49 | 0.48 | 0.75 | 0.69 | 0.66 | 0.64 | 0.70 | 0.69 |
| Bea 1: a high school student | 34 | 0.40 | 0.64 | 0.74 | 0.65 | 0.67 | 0.71 | 0.75 |
| Emma: 48 years of dreams | 61 | 0.68 | 0.68 | 0.78 | 0.72 | 0.77 | 0.74 | 0.70 |
| Hall/VdC Norms: Female | 97 | 0.75 | 0.78 | 0.90 | 0.89 | 0.92 | 0.87 | 0.89 |
| Hall/VdC Norms: Male | 99 | 0.71 | 0.84 | 0.89 | 0.86 | 0.93 | 0.92 | 0.90 |

Il dettaglio per **t5gemma2_v2**: valore dal gold / dai predetti (media dei semi), e *h* fra i due. Sotto 0.20 la differenza e' piccola per gli standard HVdC.

**Barb Sanders: baseline** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.50 | 0.50 | 0.01 |
| familiarita_pct | 0.58 | 0.30 | 0.33 | 0.06 |
| amici_pct | 0.37 | 0.15 | 0.17 | 0.07 |
| famiglia_pct | 0.19 | 0.12 | 0.12 | -0.00 |
| gruppi_pct | 0.28 | 0.28 | 0.26 | -0.05 |
| animali_pct | 0.04 | 0.05 | 0.06 | 0.03 |
| aggr_amic_pct | 0.51 | 0.43 | 0.48 | 0.09 |
| befriender_pct | 0.49 | 0.57 | 0.57 | -0.01 |
| aggressore_pct | 0.33 | 0.69 | 0.67 | -0.06 |
| vittima_pct | 0.67 | 0.31 | 0.33 | 0.06 |
| aggr_fisica_pct | 0.34 | 0.27 | 0.29 | 0.03 |
| a_c | 0.24 | 0.26 | 0.28 | 0.06 |
| f_c | 0.22 | 0.34 | 0.27 | -0.14 |
| s_c | 0.01 | 0.07 | 0.09 | 0.05 |
| autonegativita_pct | 0.66 | 0.58 | 0.58 | -0.00 |
| successo_pct | 0.42 | 0.60 | 0.87 | 0.63 |
| sfortune_corporee_pct | 0.35 | 0.41 | 0.31 | -0.21 |
| emozioni_negative_pct | 0.80 | 0.88 | 0.87 | -0.03 |
| sogni_aggressione | 0.44 | 0.55 | 0.61 | 0.12 |
| sogni_amicizia | 0.42 | 0.53 | 0.53 | 0.01 |
| sogni_sessualita | 0.04 | 0.18 | 0.17 | -0.03 |
| sogni_sfortuna | 0.33 | 0.43 | 0.40 | -0.07 |
| sogni_buona_sorte | 0.06 | 0.02 | 0.02 | -0.03 |
| sogni_successo | 0.08 | 0.06 | 0.07 | 0.02 |
| sogni_fallimento | 0.10 | 0.04 | 0.02 | -0.12 |
| sogni_striving | — | 0.10 | 0.08 | -0.09 |

**Bea 1: a high school student** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.58 | 0.60 | 0.04 |
| familiarita_pct | 0.58 | 0.78 | 0.77 | -0.02 |
| amici_pct | 0.37 | 0.55 | 0.53 | -0.04 |
| famiglia_pct | 0.19 | 0.17 | 0.18 | 0.04 |
| gruppi_pct | 0.28 | 0.29 | 0.31 | 0.04 |
| animali_pct | 0.04 | 0.03 | 0.04 | 0.04 |
| aggr_amic_pct | 0.51 | 0.34 | 0.41 | 0.15 |
| befriender_pct | 0.49 | 0.44 | 0.40 | -0.08 |
| aggressore_pct | 0.33 | 0.31 | 0.39 | 0.17 |
| vittima_pct | 0.67 | 0.69 | 0.61 | -0.17 |
| aggr_fisica_pct | 0.34 | 0.29 | 0.31 | 0.06 |
| a_c | 0.24 | 0.19 | 0.22 | 0.07 |
| f_c | 0.22 | 0.39 | 0.30 | -0.18 |
| s_c | 0.01 | 0.04 | 0.03 | -0.03 |
| autonegativita_pct | 0.66 | 0.58 | 0.59 | 0.02 |
| successo_pct | 0.42 | 0.75 | 0.63 | -0.26 |
| sfortune_corporee_pct | 0.35 | 0.20 | 0.22 | 0.06 |
| emozioni_negative_pct | 0.80 | 0.88 | 0.92 | 0.13 |
| sogni_aggressione | 0.44 | 0.62 | 0.61 | -0.01 |
| sogni_amicizia | 0.42 | 0.85 | 0.74 | -0.28 |
| sogni_sessualita | 0.04 | 0.15 | 0.15 | 0.00 |
| sogni_sfortuna | 0.33 | 0.56 | 0.59 | 0.06 |
| sogni_buona_sorte | 0.06 | 0.06 | 0.03 | -0.15 |
| sogni_successo | 0.08 | 0.09 | 0.08 | -0.04 |
| sogni_fallimento | 0.10 | 0.03 | 0.06 | 0.17 |
| sogni_striving | — | 0.12 | 0.13 | 0.04 |

**Emma: 48 years of dreams** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.59 | 0.59 | -0.00 |
| familiarita_pct | 0.58 | 0.66 | 0.65 | -0.02 |
| amici_pct | 0.37 | 0.39 | 0.41 | 0.04 |
| famiglia_pct | 0.19 | 0.23 | 0.21 | -0.05 |
| gruppi_pct | 0.28 | 0.26 | 0.23 | -0.07 |
| animali_pct | 0.04 | 0.01 | 0.01 | -0.02 |
| aggr_amic_pct | 0.51 | 0.22 | 0.24 | 0.05 |
| befriender_pct | 0.49 | 0.48 | 0.58 | 0.19 |
| aggressore_pct | 0.33 | 0.62 | 0.57 | -0.10 |
| vittima_pct | 0.67 | 0.38 | 0.43 | 0.10 |
| aggr_fisica_pct | 0.34 | 0.11 | 0.10 | -0.03 |
| a_c | 0.24 | 0.11 | 0.11 | -0.00 |
| f_c | 0.22 | 0.33 | 0.30 | -0.07 |
| s_c | 0.01 | 0.03 | 0.03 | 0.04 |
| autonegativita_pct | 0.66 | 0.43 | 0.50 | 0.15 |
| successo_pct | 0.42 | 0.50 | 1.00 | 1.57 |
| sfortune_corporee_pct | 0.35 | 0.18 | 0.24 | 0.15 |
| emozioni_negative_pct | 0.80 | 0.61 | 0.56 | -0.11 |
| sogni_aggressione | 0.44 | 0.23 | 0.23 | 0.00 |
| sogni_amicizia | 0.42 | 0.61 | 0.58 | -0.05 |
| sogni_sessualita | 0.04 | 0.07 | 0.07 | 0.01 |
| sogni_sfortuna | 0.33 | 0.31 | 0.30 | -0.04 |
| sogni_buona_sorte | 0.06 | 0.03 | 0.03 | -0.04 |
| sogni_successo | 0.08 | 0.02 | 0.01 | -0.03 |
| sogni_fallimento | 0.10 | 0.03 | 0.01 | -0.20 |
| sogni_striving | — | 0.05 | 0.02 | -0.17 |

**Hall/VdC Norms: Female** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.49 | 0.52 | 0.06 |
| familiarita_pct | 0.58 | 0.55 | 0.55 | 0.00 |
| amici_pct | 0.37 | 0.32 | 0.32 | -0.01 |
| famiglia_pct | 0.19 | 0.21 | 0.22 | 0.03 |
| gruppi_pct | 0.28 | 0.27 | 0.30 | 0.07 |
| animali_pct | 0.04 | 0.03 | 0.04 | 0.02 |
| aggr_amic_pct | 0.51 | 0.47 | 0.51 | 0.09 |
| befriender_pct | 0.49 | 0.58 | 0.58 | -0.01 |
| aggressore_pct | 0.33 | 0.26 | 0.35 | 0.21 |
| vittima_pct | 0.67 | 0.74 | 0.65 | -0.21 |
| aggr_fisica_pct | 0.34 | 0.41 | 0.44 | 0.07 |
| a_c | 0.24 | 0.23 | 0.25 | 0.05 |
| f_c | 0.22 | 0.23 | 0.21 | -0.04 |
| s_c | 0.01 | 0.01 | 0.01 | 0.04 |
| interni_pct | 0.61 | 0.61 | 0.64 | 0.05 |
| ambient_familiari_pct | 0.79 | 0.81 | 0.76 | -0.13 |
| autonegativita_pct | 0.66 | 0.66 | 0.69 | 0.06 |
| successo_pct | 0.42 | 0.36 | 0.31 | -0.10 |
| sfortune_corporee_pct | 0.35 | 0.44 | 0.43 | -0.02 |
| torso_anatomia_pct | 0.20 | 0.25 | 0.19 | -0.15 |
| emozioni_negative_pct | 0.80 | 0.82 | 0.79 | -0.07 |
| sogni_aggressione | 0.44 | 0.44 | 0.48 | 0.07 |
| sogni_amicizia | 0.42 | 0.42 | 0.44 | 0.04 |
| sogni_sessualita | 0.04 | 0.03 | 0.04 | 0.07 |
| sogni_sfortuna | 0.33 | 0.34 | 0.26 | -0.17 |
| sogni_buona_sorte | 0.06 | 0.06 | 0.05 | -0.07 |
| sogni_successo | 0.08 | 0.06 | 0.05 | -0.07 |
| sogni_fallimento | 0.10 | 0.09 | 0.06 | -0.12 |
| sogni_striving | — | 0.15 | 0.10 | -0.16 |

**Hall/VdC Norms: Male** (norme maschili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.67 | 0.60 | 0.61 | 0.01 |
| familiarita_pct | 0.45 | 0.43 | 0.43 | 0.02 |
| amici_pct | 0.31 | 0.28 | 0.29 | 0.03 |
| famiglia_pct | 0.12 | 0.13 | 0.13 | -0.02 |
| gruppi_pct | 0.31 | 0.31 | 0.32 | 0.02 |
| animali_pct | 0.06 | 0.08 | 0.07 | -0.04 |
| aggr_amic_pct | 0.59 | 0.65 | 0.59 | -0.13 |
| befriender_pct | 0.50 | 0.45 | 0.47 | 0.03 |
| aggressore_pct | 0.40 | 0.43 | 0.37 | -0.14 |
| vittima_pct | 0.60 | 0.57 | 0.63 | 0.14 |
| aggr_fisica_pct | 0.50 | 0.48 | 0.55 | 0.14 |
| a_c | 0.34 | 0.34 | 0.32 | -0.04 |
| f_c | 0.21 | 0.19 | 0.19 | 0.01 |
| s_c | 0.06 | 0.07 | 0.06 | -0.04 |
| interni_pct | 0.48 | 0.47 | 0.50 | 0.06 |
| ambient_familiari_pct | 0.62 | 0.55 | 0.58 | 0.06 |
| autonegativita_pct | 0.65 | 0.67 | 0.67 | -0.01 |
| successo_pct | 0.51 | 0.48 | 0.53 | 0.09 |
| sfortune_corporee_pct | 0.29 | 0.30 | 0.24 | -0.12 |
| torso_anatomia_pct | 0.31 | 0.32 | 0.37 | 0.10 |
| emozioni_negative_pct | 0.80 | 0.79 | 0.83 | 0.10 |
| sogni_aggressione | 0.47 | 0.46 | 0.46 | -0.00 |
| sogni_amicizia | 0.38 | 0.37 | 0.36 | -0.04 |
| sogni_sessualita | 0.12 | 0.11 | 0.10 | -0.04 |
| sogni_sfortuna | 0.36 | 0.36 | 0.33 | -0.08 |
| sogni_buona_sorte | 0.06 | 0.06 | 0.03 | -0.17 |
| sogni_successo | 0.15 | 0.14 | 0.11 | -0.08 |
| sogni_fallimento | 0.15 | 0.15 | 0.11 | -0.11 |
| sogni_striving | — | 0.24 | 0.22 | -0.05 |


![confronti](figures/final_test_confronti.png)

![per categoria](figures/final_test_categorie.png)
