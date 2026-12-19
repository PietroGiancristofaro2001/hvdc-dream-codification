# Valutazione finale — dev

Generato da `python run.py final dev`. Non modificare a mano.

Insieme di confronto: 275 sogni del dev, meno 1 few-shot della baseline (norms-m_0462). Decodifica libera per tutti. Macro F1 corpus-level: media dei semi, deviazione standard fra semi, intervallo bootstrap al 95 % sui sogni (10000 ricampionamenti, gli stessi per tutti).

> **Prova della pipeline sul dev.** Il dev ha scelto configurazioni ed epoche: questi numeri sono ottimisti e non sono il risultato della tesi.

## Tabella principale

| sistema | semi | Macro F1 (media) | sd fra semi | IC 95 % sui sogni |
|---|---|---|---|---|
| t5gemma2_v2 | 5 | 0.541 | 0.009 | [0.510, 0.567] |
| t5gemma2_v2_base | 5 | 0.533 | 0.016 | [0.505, 0.557] |
| gemma4_v2 | 5 | 0.511 | 0.008 | [0.482, 0.537] |
| gemma4_v2_base | 5 | 0.506 | 0.008 | [0.479, 0.529] |
| t5gemma2_v1_tapt | 5 | 0.504 | 0.008 | [0.477, 0.528] |
| gemma4_v1_tapt | 5 | 0.503 | 0.015 | [0.474, 0.530] |
| gemma3_v2 | 5 | 0.497 | 0.004 | [0.469, 0.522] |
| t5gemma2_v1_base | 5 | 0.496 | 0.013 | [0.469, 0.518] |
| gemma4_v1_base | 5 | 0.483 | 0.011 | [0.455, 0.507] |
| gemma3_v2_base | 5 | 0.483 | 0.011 | [0.455, 0.507] |
| gemma3_v1_tapt | 5 | 0.460 | 0.005 | [0.432, 0.484] |
| gemma3_v1_base | 5 | 0.456 | 0.021 | [0.429, 0.480] |
| baseline | 1 | 0.330 | — | [0.298, 0.357] |

## Domande dichiarate

Le cinque domande pre-registrate prima di aprire il test (le prime quattro il 2026-10-31, la quinta il 2026-11-03): solo su queste la tesi conclude. p bootstrap a due code, corretti insieme con Holm; quelle sui modelli sono un test ciascuna sulla media dei Δ dei modelli disponibili. Tutti gli altri confronti sono **esplorativi**.

| domanda | Δ Macro F1 | IC 95 % | sd fra semi | modelli | p | p Holm | a α = 0.05 |
|---|---|---|---|---|---|---|---|
| RQ1: migliore fine-tunato − baseline | +0.212 | [+0.180, +0.243] | 0.009 | 1 | 0.0002 | 0.0010 | si |
| RQ2: T5Gemma 2 − Gemma 3 (v1) | +0.044 | [+0.026, +0.063] | 0.009 | 1 | 0.0002 | 0.0010 | si |
| TAPT: v1 − v1 senza TAPT, media dei modelli | +0.011 | [+0.000, +0.021] | 0.010 | 3 | 0.0464 | 0.0928 | no |
| self-training: v2 − v1, media dei modelli | +0.027 | [+0.018, +0.036] | 0.006 | 3 | 0.0002 | 0.0010 | si |
| TAPT dopo il self-training: v2 − v2 senza TAPT, media dei modelli | +0.009 | [-0.001, +0.019] | 0.011 | 3 | 0.0772 | 0.0928 | no |

**Interazione TAPT × self-training** (descrittiva, senza test): (v2 − v2 senza TAPT) − (v1 − v1 senza TAPT), media di 3 modelli, -0.002 [-0.014, +0.010]. E' la differenza fra la quinta domanda e la terza: un test suo conterebbe due volte gli stessi dati.

### RQ1 senza Ed (esplorativo)

Lo stesso confronto sui 254 sogni fuori da `Ed: dreams of his late wife`: nessun test dichiarato, RQ1 resta quella sopra.

| sistema | Δ Macro F1 contro la baseline, senza Ed | IC 95 % |
|---|---|---|
| t5gemma2_v2 | +0.197 | [+0.165, +0.230] |

## Confronti appaiati

Sistema di RQ1, scelto sul dev: **t5gemma2_v2**. Δ = A − B sulla media dei semi; intervallo sui sogni ricampionati insieme per A e B.

| confronto | A | B | Δ Macro F1 | IC 95 % | P(Δ > 0) |
|---|---|---|---|---|---|
| RQ1: migliore fine-tunato − baseline | t5gemma2_v2 | baseline | +0.212 | [+0.180, +0.243] | 1.00 |
| gemma3 v1 − baseline | gemma3_v1_tapt | baseline | +0.130 | [+0.098, +0.162] | 1.00 |
| t5gemma2 v1 − baseline | t5gemma2_v1_tapt | baseline | +0.175 | [+0.144, +0.205] | 1.00 |
| gemma4 v1 − baseline | gemma4_v1_tapt | baseline | +0.174 | [+0.144, +0.202] | 1.00 |
| RQ2: T5Gemma 2 − Gemma 3 (v1) | t5gemma2_v1_tapt | gemma3_v1_tapt | +0.044 | [+0.026, +0.063] | 1.00 |
| RQ2: T5Gemma 2 − Gemma 3 (v2) | t5gemma2_v2 | gemma3_v2 | +0.045 | [+0.023, +0.065] | 1.00 |
| Gemma 4 − T5Gemma 2 (v1) | gemma4_v1_tapt | t5gemma2_v1_tapt | -0.001 | [-0.023, +0.021] | 0.45 |
| Gemma 4 − Gemma 3 (v1) | gemma4_v1_tapt | gemma3_v1_tapt | +0.043 | [+0.021, +0.066] | 1.00 |
| TAPT, gemma3: v1 − v1 senza TAPT | gemma3_v1_tapt | gemma3_v1_base | +0.004 | [-0.012, +0.020] | 0.69 |
| TAPT, t5gemma2: v1 − v1 senza TAPT | t5gemma2_v1_tapt | t5gemma2_v1_base | +0.009 | [-0.009, +0.027] | 0.83 |
| TAPT, gemma4: v1 − v1 senza TAPT | gemma4_v1_tapt | gemma4_v1_base | +0.020 | [-0.002, +0.041] | 0.97 |
| self-training, gemma3: v2 − v1 | gemma3_v2 | gemma3_v1_tapt | +0.037 | [+0.023, +0.052] | 1.00 |
| self-training, t5gemma2: v2 − v1 | t5gemma2_v2 | t5gemma2_v1_tapt | +0.037 | [+0.022, +0.053] | 1.00 |
| self-training, gemma4: v2 − v1 | gemma4_v2 | gemma4_v1_tapt | +0.008 | [-0.010, +0.026] | 0.81 |
| TAPT, gemma3: v2 − v2 senza TAPT | gemma3_v2 | gemma3_v2_base | +0.014 | [-0.002, +0.030] | 0.96 |
| TAPT, t5gemma2: v2 − v2 senza TAPT | t5gemma2_v2 | t5gemma2_v2_base | +0.008 | [-0.009, +0.025] | 0.81 |
| TAPT, gemma4: v2 − v2 senza TAPT | gemma4_v2 | gemma4_v2_base | +0.005 | [-0.011, +0.022] | 0.73 |
| self-training senza TAPT, gemma3: v2 − v1 | gemma3_v2_base | gemma3_v1_base | +0.027 | [+0.009, +0.044] | 1.00 |
| self-training senza TAPT, t5gemma2: v2 − v1 | t5gemma2_v2_base | t5gemma2_v1_base | +0.038 | [+0.022, +0.053] | 1.00 |
| self-training senza TAPT, gemma4: v2 − v1 | gemma4_v2_base | gemma4_v1_base | +0.023 | [+0.007, +0.039] | 1.00 |

## Per categoria

F1 media dei semi. Le categorie marcate † sono rare: confronti **esplorativi**.

| categoria | codici gold | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| char | 814 | 0.360 | 0.583 | 0.614 | 0.607 | 0.591 | 0.621 | 0.636 |
| fri | 258 | 0.109 | 0.278 | 0.312 | 0.353 | 0.304 | 0.342 | 0.344 |
| agg | 225 | 0.115 | 0.199 | 0.266 | 0.286 | 0.242 | 0.289 | 0.275 |
| sex † | 44 | 0.105 | 0.324 | 0.378 | 0.395 | 0.346 | 0.390 | 0.342 |
| emot | 232 | 0.545 | 0.692 | 0.703 | 0.725 | 0.719 | 0.721 | 0.738 |
| mf | 131 | 0.369 | 0.426 | 0.464 | 0.441 | 0.452 | 0.461 | 0.473 |
| mod | 375 | 0.329 | 0.657 | 0.701 | 0.664 | 0.700 | 0.741 | 0.703 |
| obj | 711 | 0.461 | 0.683 | 0.742 | 0.739 | 0.752 | 0.780 | 0.776 |
| act | 686 | 0.312 | 0.514 | 0.569 | 0.566 | 0.542 | 0.587 | 0.604 |
| set | 197 | 0.364 | 0.544 | 0.568 | 0.583 | 0.619 | 0.593 | 0.619 |
| succ † | 20 | 0.328 | 0.428 | 0.463 | 0.444 | 0.438 | 0.509 | 0.423 |
| gf † | 13 | 0.519 | 0.261 | 0.380 | 0.349 | 0.290 | 0.523 | 0.279 |
| fail † | 24 | 0.373 | 0.391 | 0.399 | 0.392 | 0.465 | 0.482 | 0.432 |

## Per collezione e per scope

Macro F1 media dei semi sui sottoinsiemi. Collezioni con meno di 20 sogni nel fold: solo indicative.

| sottoinsieme | sogni | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| collezione: Barb Sanders: baseline | 37 | 0.329 | 0.324 | 0.332 | 0.430 | 0.366 | 0.387 | 0.425 |
| collezione: Bea 1: a high school student | 26 | 0.177 | 0.334 | 0.443 | 0.404 | 0.401 | 0.512 | 0.389 |
| collezione: Ed: dreams of his late wife | 21 | 0.093 | 0.510 | 0.500 | 0.478 | 0.470 | 0.478 | 0.422 |
| collezione: Emma: 48 years of dreams | 44 | 0.238 | 0.348 | 0.363 | 0.358 | 0.337 | 0.452 | 0.272 |
| collezione: Hall/VdC Norms: Female | 75 | 0.361 | 0.451 | 0.497 | 0.499 | 0.491 | 0.554 | 0.498 |
| collezione: Hall/VdC Norms: Male | 72 | 0.383 | 0.488 | 0.527 | 0.511 | 0.512 | 0.546 | 0.532 |
| scope: 9 categorie | 128 | 0.238 | 0.372 | 0.397 | 0.419 | 0.412 | 0.452 | 0.393 |
| scope: 13 categorie | 147 | 0.373 | 0.468 | 0.510 | 0.504 | 0.495 | 0.549 | 0.515 |

## Struttura e coerenza

Media dei semi. HCS: riferimenti a personaggi validi; codici conformi alla grammatica.

| sistema | Micro F1 | exact match | HCS | sogni senza violazioni | codici conformi |
|---|---|---|---|---|---|
| baseline | 0.345 | 0.011 | 0.984 | 0.924 | 0.935 |
| gemma3_v1_tapt | 0.547 | 0.020 | 0.999 | 0.991 | 0.997 |
| t5gemma2_v1_tapt | 0.588 | 0.033 | 0.996 | 0.985 | 0.998 |
| gemma4_v1_tapt | 0.589 | 0.031 | 0.998 | 0.993 | 0.997 |
| gemma3_v2 | 0.582 | 0.022 | 0.999 | 0.996 | 0.997 |
| t5gemma2_v2 | 0.613 | 0.033 | 0.998 | 0.991 | 0.997 |
| gemma4_v2 | 0.613 | 0.033 | 0.998 | 0.995 | 0.997 |

## Presenza per sogno

La categoria c'e' o no nel sogno, nel gold e nella predizione: giusta anche quando il codice e' sbagliato. F1 di presenza, media dei semi; esplorativa.

| categoria | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|
| char | 0.994 | 0.991 | 0.995 | 0.996 | 0.996 | 0.997 | 0.998 |
| fri | 0.759 | 0.786 | 0.806 | 0.830 | 0.806 | 0.833 | 0.827 |
| agg | 0.779 | 0.819 | 0.853 | 0.845 | 0.824 | 0.841 | 0.849 |
| sex † | 0.807 | 0.792 | 0.845 | 0.867 | 0.836 | 0.855 | 0.908 |
| emot | 0.804 | 0.912 | 0.913 | 0.920 | 0.941 | 0.940 | 0.924 |
| mf | 0.683 | 0.773 | 0.778 | 0.781 | 0.775 | 0.770 | 0.775 |
| mod | 0.805 | 0.932 | 0.943 | 0.923 | 0.947 | 0.950 | 0.939 |
| obj | 0.972 | 0.980 | 0.988 | 0.980 | 0.996 | 0.994 | 0.991 |
| act | 0.983 | 0.972 | 0.980 | 0.975 | 0.984 | 0.983 | 0.985 |
| set | 1.000 | 0.989 | 0.996 | 0.991 | 1.000 | 0.999 | 0.999 |
| succ † | 0.444 | 0.567 | 0.568 | 0.513 | 0.605 | 0.583 | 0.518 |
| gf † | 0.538 | 0.299 | 0.438 | 0.383 | 0.364 | 0.564 | 0.279 |
| fail † | 0.386 | 0.459 | 0.478 | 0.454 | 0.542 | 0.545 | 0.489 |
| **media** | 0.766 | 0.790 | 0.814 | 0.805 | 0.817 | 0.835 | 0.806 |

## Accordo perfetto

La misura di affidabilita' di Hall e Van de Castle, TP / (TP + FP + FN), media dei semi; accanto, l'accordo fra codificatori umani nello studio su Barb Sanders. Gli umani sono confrontati fra loro, il modello con un gold di consenso: il confronto e' indicativo.

| categoria | umani | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| char | 0.92 | 0.220 | 0.412 | 0.443 | 0.436 | 0.420 | 0.451 | 0.466 |
| fri | 0.84 | 0.058 | 0.162 | 0.185 | 0.214 | 0.179 | 0.207 | 0.208 |
| agg | 0.92 | 0.061 | 0.111 | 0.154 | 0.167 | 0.137 | 0.169 | 0.159 |
| sex † | 1.00 | 0.056 | 0.194 | 0.233 | 0.247 | 0.210 | 0.242 | 0.209 |
| emot | 0.88 | 0.374 | 0.529 | 0.542 | 0.569 | 0.561 | 0.563 | 0.585 |
| mf | 0.88 | 0.226 | 0.271 | 0.303 | 0.284 | 0.292 | 0.300 | 0.310 |
| mod | — | 0.197 | 0.489 | 0.539 | 0.497 | 0.539 | 0.588 | 0.542 |
| obj | — | 0.299 | 0.519 | 0.589 | 0.586 | 0.603 | 0.639 | 0.634 |
| act | — | 0.184 | 0.346 | 0.397 | 0.395 | 0.372 | 0.416 | 0.433 |
| set | — | 0.222 | 0.374 | 0.396 | 0.413 | 0.448 | 0.421 | 0.449 |
| succ † | 0.78 | 0.196 | 0.273 | 0.304 | 0.287 | 0.281 | 0.343 | 0.269 |
| gf † | 0.88 | 0.350 | 0.151 | 0.236 | 0.218 | 0.171 | 0.359 | 0.162 |
| fail † | 0.78 | 0.229 | 0.245 | 0.250 | 0.245 | 0.303 | 0.320 | 0.276 |

## Indici del sognatore

Gli indici HVdC calcolati dai codici gold e dai predetti, ognuno letto rispetto alle norme pubblicate del sesso del sognatore con la *h* di Cohen (fasce di Domhoff: fino a 0.20 piccola, fino a 0.40 media, oltre grande). Quota di indici su cui il resoconto dai codici predetti dice la stessa cosa (direzione e fascia), media dei semi; esplorativa.

| sognatore | sogni | baseline | gemma3_v1_tapt | t5gemma2_v1_tapt | gemma4_v1_tapt | gemma3_v2 | t5gemma2_v2 | gemma4_v2 |
|---|---|---|---|---|---|---|---|---|
| Barb Sanders: baseline | 37 | 0.32 | 0.62 | 0.56 | 0.56 | 0.69 | 0.55 | 0.59 |
| Bea 1: a high school student | 26 | 0.44 | 0.52 | 0.60 | 0.62 | 0.58 | 0.62 | 0.71 |
| Emma: 48 years of dreams | 44 | 0.60 | 0.67 | 0.71 | 0.63 | 0.67 | 0.75 | 0.63 |
| Hall/VdC Norms: Female | 75 | 0.61 | 0.73 | 0.89 | 0.85 | 0.86 | 0.81 | 0.83 |
| Hall/VdC Norms: Male | 72 | 0.68 | 0.78 | 0.82 | 0.77 | 0.83 | 0.81 | 0.86 |

Il dettaglio per **t5gemma2_v2**: valore dal gold / dai predetti (media dei semi), e *h* fra i due. Sotto 0.20 la differenza e' piccola per gli standard HVdC.

**Barb Sanders: baseline** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.48 | 0.49 | 0.01 |
| familiarita_pct | 0.58 | 0.43 | 0.47 | 0.08 |
| amici_pct | 0.37 | 0.13 | 0.20 | 0.20 |
| famiglia_pct | 0.19 | 0.28 | 0.24 | -0.10 |
| gruppi_pct | 0.28 | 0.22 | 0.23 | 0.02 |
| animali_pct | 0.04 | 0.04 | 0.04 | 0.03 |
| aggr_amic_pct | 0.51 | 0.46 | 0.50 | 0.07 |
| befriender_pct | 0.49 | 0.41 | 0.46 | 0.10 |
| aggressore_pct | 0.33 | 0.52 | 0.65 | 0.26 |
| vittima_pct | 0.67 | 0.48 | 0.35 | -0.26 |
| aggr_fisica_pct | 0.34 | 0.21 | 0.24 | 0.07 |
| a_c | 0.24 | 0.31 | 0.32 | 0.03 |
| f_c | 0.22 | 0.36 | 0.35 | -0.01 |
| s_c | 0.01 | 0.09 | 0.11 | 0.07 |
| autonegativita_pct | 0.66 | 0.61 | 0.52 | -0.19 |
| successo_pct | 0.42 | 0.50 | 0.87 | 0.83 |
| sfortune_corporee_pct | 0.35 | 0.30 | 0.45 | 0.31 |
| emozioni_negative_pct | 0.80 | 0.80 | 0.80 | 0.00 |
| sogni_aggressione | 0.44 | 0.54 | 0.65 | 0.23 |
| sogni_amicizia | 0.42 | 0.54 | 0.65 | 0.22 |
| sogni_sessualita | 0.04 | 0.19 | 0.21 | 0.05 |
| sogni_sfortuna | 0.33 | 0.43 | 0.32 | -0.24 |
| sogni_buona_sorte | 0.06 | 0.03 | 0.06 | 0.16 |
| sogni_successo | 0.08 | 0.05 | 0.07 | 0.07 |
| sogni_fallimento | 0.10 | 0.05 | 0.02 | -0.21 |
| sogni_striving | — | 0.11 | 0.09 | -0.07 |

**Bea 1: a high school student** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.56 | 0.58 | 0.04 |
| familiarita_pct | 0.58 | 0.78 | 0.78 | -0.01 |
| amici_pct | 0.37 | 0.63 | 0.62 | -0.02 |
| famiglia_pct | 0.19 | 0.06 | 0.07 | 0.02 |
| gruppi_pct | 0.28 | 0.29 | 0.28 | -0.03 |
| animali_pct | 0.04 | 0.05 | 0.06 | 0.03 |
| aggr_amic_pct | 0.51 | 0.42 | 0.53 | 0.21 |
| befriender_pct | 0.49 | 0.41 | 0.39 | -0.02 |
| aggressore_pct | 0.33 | 0.27 | 0.28 | 0.02 |
| vittima_pct | 0.67 | 0.73 | 0.72 | -0.02 |
| aggr_fisica_pct | 0.34 | 0.36 | 0.39 | 0.05 |
| a_c | 0.24 | 0.27 | 0.31 | 0.08 |
| f_c | 0.22 | 0.35 | 0.25 | -0.21 |
| s_c | 0.01 | 0.04 | 0.04 | -0.01 |
| autonegativita_pct | 0.66 | 0.64 | 0.67 | 0.07 |
| successo_pct | 0.42 | 0.50 | 0.63 | 0.27 |
| sfortune_corporee_pct | 0.35 | 0.13 | 0.21 | 0.21 |
| emozioni_negative_pct | 0.80 | 0.92 | 0.84 | -0.25 |
| sogni_aggressione | 0.44 | 0.58 | 0.69 | 0.24 |
| sogni_amicizia | 0.42 | 0.69 | 0.55 | -0.30 |
| sogni_sessualita | 0.04 | 0.15 | 0.18 | 0.06 |
| sogni_sfortuna | 0.33 | 0.58 | 0.46 | -0.23 |
| sogni_buona_sorte | 0.06 | 0.04 | 0.03 | -0.04 |
| sogni_successo | 0.08 | 0.08 | 0.05 | -0.09 |
| sogni_fallimento | 0.10 | 0.04 | 0.02 | -0.09 |
| sogni_striving | — | 0.12 | 0.07 | -0.16 |

**Emma: 48 years of dreams** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.62 | 0.63 | 0.02 |
| familiarita_pct | 0.58 | 0.67 | 0.67 | 0.00 |
| amici_pct | 0.37 | 0.39 | 0.40 | 0.01 |
| famiglia_pct | 0.19 | 0.26 | 0.24 | -0.04 |
| gruppi_pct | 0.28 | 0.23 | 0.24 | 0.02 |
| animali_pct | 0.04 | 0.02 | 0.02 | -0.01 |
| aggr_amic_pct | 0.51 | 0.30 | 0.25 | -0.11 |
| befriender_pct | 0.49 | 0.52 | 0.54 | 0.04 |
| aggressore_pct | 0.33 | 0.61 | 0.62 | 0.01 |
| vittima_pct | 0.67 | 0.39 | 0.38 | -0.01 |
| aggr_fisica_pct | 0.34 | 0.26 | 0.20 | -0.15 |
| a_c | 0.24 | 0.20 | 0.16 | -0.10 |
| f_c | 0.22 | 0.40 | 0.39 | -0.01 |
| s_c | 0.01 | 0.04 | 0.04 | -0.00 |
| autonegativita_pct | 0.66 | 0.46 | 0.42 | -0.09 |
| successo_pct | 0.42 | 0.00 | 0.00 | 0.00 |
| sfortune_corporee_pct | 0.35 | 0.12 | 0.11 | -0.01 |
| emozioni_negative_pct | 0.80 | 0.50 | 0.52 | 0.04 |
| sogni_aggressione | 0.44 | 0.25 | 0.25 | 0.00 |
| sogni_amicizia | 0.42 | 0.64 | 0.67 | 0.07 |
| sogni_sessualita | 0.04 | 0.07 | 0.07 | 0.02 |
| sogni_sfortuna | 0.33 | 0.32 | 0.29 | -0.07 |
| sogni_buona_sorte | 0.06 | 0.02 | 0.03 | 0.06 |
| sogni_successo | 0.08 | 0.00 | 0.01 | 0.19 |
| sogni_fallimento | 0.10 | 0.02 | 0.01 | -0.11 |
| sogni_striving | — | 0.02 | 0.02 | -0.03 |

**Hall/VdC Norms: Female** (norme femminili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.48 | 0.39 | 0.40 | 0.03 |
| familiarita_pct | 0.58 | 0.59 | 0.59 | -0.01 |
| amici_pct | 0.37 | 0.34 | 0.37 | 0.06 |
| famiglia_pct | 0.19 | 0.23 | 0.20 | -0.08 |
| gruppi_pct | 0.28 | 0.24 | 0.27 | 0.07 |
| animali_pct | 0.04 | 0.05 | 0.04 | -0.03 |
| aggr_amic_pct | 0.51 | 0.55 | 0.54 | -0.01 |
| befriender_pct | 0.49 | 0.55 | 0.67 | 0.25 |
| aggressore_pct | 0.33 | 0.50 | 0.45 | -0.10 |
| vittima_pct | 0.67 | 0.50 | 0.55 | 0.10 |
| aggr_fisica_pct | 0.34 | 0.39 | 0.40 | 0.02 |
| a_c | 0.24 | 0.25 | 0.25 | 0.01 |
| f_c | 0.22 | 0.19 | 0.20 | 0.02 |
| s_c | 0.01 | 0.01 | 0.01 | -0.03 |
| interni_pct | 0.61 | 0.63 | 0.63 | -0.01 |
| ambient_familiari_pct | 0.79 | 0.78 | 0.78 | 0.00 |
| autonegativita_pct | 0.66 | 0.66 | 0.73 | 0.14 |
| successo_pct | 0.42 | 0.56 | 0.54 | -0.04 |
| sfortune_corporee_pct | 0.35 | 0.38 | 0.50 | 0.25 |
| torso_anatomia_pct | 0.20 | 0.28 | 0.22 | -0.14 |
| emozioni_negative_pct | 0.80 | 0.78 | 0.81 | 0.06 |
| sogni_aggressione | 0.44 | 0.43 | 0.41 | -0.03 |
| sogni_amicizia | 0.42 | 0.40 | 0.43 | 0.07 |
| sogni_sessualita | 0.04 | 0.04 | 0.03 | -0.06 |
| sogni_sfortuna | 0.33 | 0.32 | 0.32 | 0.00 |
| sogni_buona_sorte | 0.06 | 0.05 | 0.02 | -0.21 |
| sogni_successo | 0.08 | 0.07 | 0.07 | 0.03 |
| sogni_fallimento | 0.10 | 0.08 | 0.09 | 0.02 |
| sogni_striving | — | 0.12 | 0.14 | 0.06 |

**Hall/VdC Norms: Male** (norme maschili)

| indice | norma | gold | predetto | h predetto − gold |
|---|---|---|---|---|
| maschi_pct | 0.67 | 0.64 | 0.63 | -0.02 |
| familiarita_pct | 0.45 | 0.46 | 0.45 | -0.01 |
| amici_pct | 0.31 | 0.29 | 0.28 | -0.02 |
| famiglia_pct | 0.12 | 0.15 | 0.15 | -0.00 |
| gruppi_pct | 0.31 | 0.33 | 0.35 | 0.04 |
| animali_pct | 0.06 | 0.03 | 0.03 | 0.02 |
| aggr_amic_pct | 0.59 | 0.60 | 0.56 | -0.07 |
| befriender_pct | 0.50 | 0.57 | 0.52 | -0.09 |
| aggressore_pct | 0.40 | 0.31 | 0.31 | 0.01 |
| vittima_pct | 0.60 | 0.69 | 0.69 | -0.01 |
| aggr_fisica_pct | 0.50 | 0.44 | 0.50 | 0.13 |
| a_c | 0.34 | 0.32 | 0.29 | -0.07 |
| f_c | 0.21 | 0.20 | 0.22 | 0.05 |
| s_c | 0.06 | 0.06 | 0.06 | -0.00 |
| interni_pct | 0.48 | 0.53 | 0.54 | 0.01 |
| ambient_familiari_pct | 0.62 | 0.62 | 0.62 | 0.00 |
| autonegativita_pct | 0.65 | 0.70 | 0.68 | -0.05 |
| successo_pct | 0.51 | 0.48 | 0.44 | -0.06 |
| sfortune_corporee_pct | 0.29 | 0.26 | 0.41 | 0.32 |
| torso_anatomia_pct | 0.31 | 0.17 | 0.11 | -0.16 |
| emozioni_negative_pct | 0.80 | 0.79 | 0.82 | 0.07 |
| sogni_aggressione | 0.47 | 0.49 | 0.44 | -0.09 |
| sogni_amicizia | 0.38 | 0.38 | 0.41 | 0.07 |
| sogni_sessualita | 0.12 | 0.12 | 0.13 | 0.02 |
| sogni_sfortuna | 0.36 | 0.36 | 0.26 | -0.21 |
| sogni_buona_sorte | 0.06 | 0.06 | 0.05 | -0.04 |
| sogni_successo | 0.15 | 0.15 | 0.09 | -0.20 |
| sogni_fallimento | 0.15 | 0.17 | 0.12 | -0.14 |
| sogni_striving | — | 0.26 | 0.20 | -0.14 |


![confronti](figures/final_dev_confronti.png)

![per categoria](figures/final_dev_categorie.png)
