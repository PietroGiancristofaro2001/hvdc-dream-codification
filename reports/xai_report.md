# XAI — fedelta' delle spiegazioni (dev)

Generato da `python run.py xai dev`. Disegno e
motivazioni in [`knowledge_base.md`](../docs/knowledge_base.md), Task 7.

**Come si legge.** Ogni cella e' il **guadagno sul caso**: quanto il metodo fa meglio di
punteggi casuali sugli stessi codici, nella media delle soglie 1/5/10/20/50 % (AOPC, in
log-prob). Positivo = meglio del caso, per la comprehensiveness come per la sufficiency.
Fra parentesi l'intervallo al 95 % ricampionando i sogni; * = Wilcoxon sui codici p < 0,05.
I numeri si confrontano **dentro** un modello: fra architetture solo con NAOPC.

## Le scelte del dev

Regola fissata prima dei risultati: vince il guadagno sul caso piu' alto in
comprehensiveness soft, per l'aggregazione dell'attention e per il metodo delle evidenze.
Valgono sul dev e si congelano prima del test.

| run | aggregazione dell'attention | metodo delle evidenze | soglia del rumore |
|---|---|---|---|
| gemma3_v1_tapt_s42 | att_globali | occlusione | si |
| gemma4_v1_tapt_s42 | att_globali | occlusione | si |
| t5gemma2_v1_tapt_s42 | att_globali | occlusione | si |

## Il rumore del lotto

Quanto cambia il log-prob dello stesso ingresso secondo il lotto, contro le occlusioni vere.

| run | rumore p95 | occlusione migliore, mediana | migliori sopra il rumore | occlusioni sopra il rumore |
|---|---|---|---|---|
| gemma3_v1_tapt_s42 | 0.089 | 3.47 | 96% | 21% |
| gemma4_v1_tapt_s42 | 0.101 | 3.68 | 93% | 17% |
| t5gemma2_v1_tapt_s42 | 0.095 | 2.27 | 91% | 15% |

## Fedelta' per metodo, tutti i codici predetti

### gemma3_v1_tapt_s42 (276 sogni, 3988 codici)

| metodo | comprehensiveness | sufficiency | comprehensiveness soft | sufficiency soft |
|---|---|---|---|---|
| occlusione | +3.831 [+3.712, +3.952] * | +2.718 [+2.629, +2.809] * | +2.526 [+2.422, +2.637] * | +1.561 [+1.482, +1.641] * |
| gradiente | +0.817 [+0.733, +0.909] * | +0.208 [+0.122, +0.293] * | +0.303 [+0.246, +0.359] * | +0.138 [+0.068, +0.202] * |
| attnlrp | +3.726 [+3.608, +3.843] * | +2.692 [+2.602, +2.782] * | +1.897 [+1.796, +1.994] * | +1.530 [+1.436, +1.621] * |
| att_ultimo | +0.890 [+0.820, +0.967] * | +0.678 [+0.614, +0.748] * | -0.010 [-0.048, +0.031] * | +0.328 [+0.277, +0.384] * |
| att_media | +3.086 [+2.981, +3.196] * | +2.360 [+2.275, +2.446] * | +2.164 [+2.060, +2.276] * | +1.599 [+1.517, +1.692] * |
| att_globali | +3.109 [+3.002, +3.222] * | +2.333 [+2.246, +2.422] * | +2.206 [+2.112, +2.310] * | +1.601 [+1.521, +1.691] * |
| att_rollout | +0.330 [+0.263, +0.395] * | +0.546 [+0.482, +0.606] * | +0.060 [+0.018, +0.102] * | +0.449 [+0.393, +0.507] * |

### gemma4_v1_tapt_s42 (276 sogni, 3647 codici)

| metodo | comprehensiveness | sufficiency | comprehensiveness soft | sufficiency soft |
|---|---|---|---|---|
| occlusione | +3.903 [+3.774, +4.042] * | +2.787 [+2.696, +2.883] * | +2.677 [+2.535, +2.821] * | +1.848 [+1.778, +1.921] * |
| gradiente | +1.069 [+0.968, +1.161] * | +0.658 [+0.569, +0.748] * | +0.304 [+0.233, +0.379] * | +0.482 [+0.420, +0.542] * |
| attnlrp | +2.900 [+2.761, +3.039] * | +2.084 [+1.999, +2.166] * | +1.463 [+1.359, +1.563] * | +1.386 [+1.314, +1.454] * |
| att_ultimo | +0.773 [+0.703, +0.847] * | +0.661 [+0.598, +0.730] * | -0.177 [-0.210, -0.140] * | +0.524 [+0.476, +0.574] * |
| att_media | +3.255 [+3.139, +3.372] * | +2.545 [+2.456, +2.635] * | +1.911 [+1.794, +2.026] * | +1.965 [+1.892, +2.031] * |
| att_globali | +3.335 [+3.216, +3.455] * | +2.616 [+2.520, +2.712] * | +2.220 [+2.102, +2.345] * | +2.056 [+1.979, +2.128] * |
| att_rollout | +0.343 [+0.270, +0.422] * | +0.581 [+0.515, +0.644] * | -0.134 [-0.176, -0.094] * | +0.546 [+0.496, +0.596] * |

### t5gemma2_v1_tapt_s42 (276 sogni, 3953 codici)

| metodo | comprehensiveness | sufficiency | comprehensiveness soft | sufficiency soft |
|---|---|---|---|---|
| occlusione | +3.775 [+3.662, +3.906] * | +2.761 [+2.680, +2.847] * | +2.590 [+2.468, +2.727] * | +1.594 [+1.530, +1.662] * |
| gradiente | +1.102 [+1.018, +1.189] * | +0.703 [+0.623, +0.782] * | +0.607 [+0.545, +0.682] * | +0.419 [+0.361, +0.477] * |
| attnlrp | +4.109 [+3.993, +4.228] * | +2.846 [+2.773, +2.928] * | +2.235 [+2.124, +2.360] * | +1.720 [+1.658, +1.789] * |
| att_ultimo | +1.072 [+0.998, +1.153] * | +0.876 [+0.809, +0.944] * | +0.045 [+0.002, +0.095] * | +0.525 [+0.481, +0.566] * |
| att_media | +3.356 [+3.249, +3.464] * | +2.760 [+2.674, +2.846] * | +2.492 [+2.383, +2.614] * | +1.980 [+1.915, +2.052] * |
| att_globali | +3.301 [+3.198, +3.406] * | +2.726 [+2.641, +2.814] * | +2.517 [+2.409, +2.634] * | +1.968 [+1.900, +2.038] * |


## Fedelta' sui soli codici corretti

### gemma3_v1_tapt_s42 (276 sogni, 3988 codici)

| metodo | comprehensiveness | sufficiency | comprehensiveness soft | sufficiency soft |
|---|---|---|---|---|
| occlusione | +3.827 [+3.677, +3.975] * | +3.039 [+2.934, +3.151] * | +2.544 [+2.419, +2.675] * | +1.832 [+1.729, +1.937] * |
| gradiente | +0.817 [+0.708, +0.944] * | +0.312 [+0.189, +0.448] * | +0.320 [+0.248, +0.408] * | +0.165 [+0.070, +0.272] * |
| attnlrp | +3.952 [+3.804, +4.102] * | +3.064 [+2.954, +3.181] * | +2.128 [+2.004, +2.270] * | +1.915 [+1.806, +2.038] * |
| att_ultimo | +1.032 [+0.937, +1.124] * | +0.874 [+0.773, +0.977] * | +0.058 [+0.005, +0.114] * | +0.377 [+0.304, +0.455] * |
| att_media | +3.302 [+3.182, +3.433] * | +2.755 [+2.661, +2.855] * | +2.377 [+2.250, +2.513] * | +1.926 [+1.819, +2.040] * |
| att_globali | +3.297 [+3.176, +3.432] * | +2.744 [+2.657, +2.847] * | +2.398 [+2.281, +2.531] * | +1.928 [+1.832, +2.041] * |
| att_rollout | +0.497 [+0.413, +0.581] * | +0.698 [+0.609, +0.793] * | +0.155 [+0.105, +0.206] | +0.520 [+0.444, +0.600] * |

### gemma4_v1_tapt_s42 (276 sogni, 3647 codici)

| metodo | comprehensiveness | sufficiency | comprehensiveness soft | sufficiency soft |
|---|---|---|---|---|
| occlusione | +3.737 [+3.598, +3.877] * | +2.843 [+2.738, +2.947] * | +2.464 [+2.323, +2.615] * | +1.903 [+1.819, +1.991] * |
| gradiente | +1.037 [+0.915, +1.168] * | +0.785 [+0.677, +0.900] * | +0.311 [+0.218, +0.407] * | +0.517 [+0.434, +0.603] * |
| attnlrp | +2.811 [+2.675, +2.956] * | +2.139 [+2.036, +2.244] * | +1.467 [+1.350, +1.585] * | +1.463 [+1.380, +1.555] * |
| att_ultimo | +0.779 [+0.700, +0.867] * | +0.720 [+0.636, +0.808] * | -0.134 [-0.176, -0.090] * | +0.496 [+0.439, +0.556] * |
| att_media | +3.231 [+3.113, +3.359] * | +2.714 [+2.615, +2.822] * | +2.020 [+1.894, +2.162] * | +2.121 [+2.037, +2.205] * |
| att_globali | +3.272 [+3.146, +3.404] * | +2.768 [+2.668, +2.874] * | +2.210 [+2.085, +2.347] * | +2.197 [+2.113, +2.287] * |
| att_rollout | +0.434 [+0.351, +0.520] * | +0.599 [+0.517, +0.687] * | -0.081 [-0.125, -0.033] * | +0.537 [+0.475, +0.601] * |

### t5gemma2_v1_tapt_s42 (276 sogni, 3953 codici)

| metodo | comprehensiveness | sufficiency | comprehensiveness soft | sufficiency soft |
|---|---|---|---|---|
| occlusione | +3.753 [+3.607, +3.909] * | +2.952 [+2.843, +3.063] * | +2.616 [+2.455, +2.771] * | +1.786 [+1.697, +1.876] * |
| gradiente | +1.160 [+1.060, +1.267] * | +0.901 [+0.777, +1.012] * | +0.694 [+0.609, +0.793] * | +0.506 [+0.420, +0.595] * |
| attnlrp | +4.313 [+4.162, +4.472] * | +3.081 [+2.978, +3.182] * | +2.407 [+2.260, +2.553] * | +1.978 [+1.893, +2.063] * |
| att_ultimo | +1.210 [+1.114, +1.311] * | +1.082 [+0.998, +1.175] * | +0.121 [+0.061, +0.189] * | +0.566 [+0.513, +0.628] * |
| att_media | +3.395 [+3.272, +3.533] * | +2.986 [+2.888, +3.091] * | +2.585 [+2.429, +2.737] * | +2.207 [+2.120, +2.296] * |
| att_globali | +3.329 [+3.211, +3.465] * | +2.952 [+2.850, +3.060] * | +2.572 [+2.430, +2.724] * | +2.192 [+2.109, +2.285] * |


## Per categoria (comprehensiveness soft)

Esplorativo; categorie con almeno 10 codici.

### gemma3_v1_tapt_s42

| metodo | act | agg | char | emot | fail | fri | gf | mf | mod | obj | set | sex | succ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| occlusione | +2.63 * | +2.06 * | +3.13 * | +3.14 * | +0.58 | +3.16 * | +0.76 | +1.99 * | +2.78 * | +1.93 * | +1.40 * | +2.63 * | +1.52 |
| gradiente | +0.13 * | +0.10 * | +0.65 * | +0.47 | -0.00 * | +0.21 | +0.71 | +0.27 | +0.36 * | +0.15 * | +0.29 | +0.26 | +0.09 |
| attnlrp | +1.83 * | +1.02 * | +2.44 * | +2.75 * | +0.12 | +1.90 * | +1.00 | +1.17 * | +2.37 * | +1.71 * | +1.01 * | +1.77 * | +0.31 |
| att_ultimo | -0.28 * | -0.10 * | +0.26 | +0.04 * | +0.08 | -0.11 * | -0.22 | +0.10 | -0.08 * | +0.07 * | +0.01 * | -0.43 * | -0.15 * |
| att_media | +2.36 * | +1.36 * | +2.94 * | +2.58 * | +0.40 | +2.34 * | +0.71 | +1.20 * | +2.68 * | +1.54 * | +1.30 * | +1.52 * | +0.53 |
| att_globali | +2.34 * | +1.56 * | +3.07 * | +2.78 * | +0.35 | +2.33 * | +1.20 | +1.23 * | +2.74 * | +1.47 * | +1.22 * | +1.64 * | +0.58 |
| att_rollout | +0.01 * | -0.23 * | +0.36 * | -0.32 * | -0.10 * | -0.23 * | -0.22 * | +0.10 | -0.17 * | +0.16 | +0.50 * | -0.10 * | -0.08 * |

### gemma4_v1_tapt_s42

| metodo | act | agg | char | emot | fail | fri | mf | mod | obj | set | sex | succ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| occlusione | +2.89 * | +3.03 * | +3.30 * | +3.69 * | +0.25 * | +3.03 * | +1.85 * | +2.82 * | +1.77 * | +1.16 * | +2.86 * | +0.88 * |
| gradiente | +0.20 * | +0.19 * | +0.31 * | +0.94 | +0.06 * | +0.15 * | +0.16 * | +0.39 | +0.30 | +0.09 | +0.14 | +0.01 |
| attnlrp | +1.45 * | +1.31 * | +1.72 * | +2.20 * | -0.02 | +1.39 * | +0.80 | +2.05 * | +1.15 * | +0.42 * | +1.65 * | +0.06 |
| att_ultimo | -0.33 * | -0.44 * | +0.02 * | -0.31 * | -0.07 * | -0.30 * | -0.15 * | -0.16 * | -0.12 * | -0.07 * | -0.55 * | -0.05 * |
| att_media | +2.04 * | +1.23 * | +2.72 * | +2.85 * | +0.06 | +1.33 * | +0.91 * | +2.53 * | +1.28 * | +0.65 * | +1.20 * | +0.04 |
| att_globali | +2.37 * | +2.35 * | +2.93 * | +3.10 * | +0.16 | +2.43 * | +1.43 * | +2.62 * | +1.26 * | +0.73 * | +2.67 * | +0.12 * |
| att_rollout | -0.24 * | -0.44 * | +0.03 * | -0.39 * | -0.07 * | -0.28 * | -0.12 * | -0.24 * | -0.02 * | +0.16 | -0.02 * | -0.06 * |

### t5gemma2_v1_tapt_s42

| metodo | act | agg | char | emot | fail | fri | gf | mf | mod | obj | set | sex | succ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| occlusione | +2.58 * | +2.28 * | +3.28 * | +3.27 * | +0.52 * | +2.68 * | +0.16 * | +1.33 * | +3.43 * | +2.12 * | +1.30 * | +1.49 * | +0.52 * |
| gradiente | +0.61 * | +0.25 | +0.93 | +0.71 | -0.06 | +0.34 | +0.03 | +0.45 | +0.66 * | +0.58 * | +0.32 | +0.45 | +0.01 |
| attnlrp | +2.17 * | +1.67 * | +2.87 * | +2.88 * | +0.14 * | +2.09 * | +0.11 | +1.13 * | +3.12 * | +1.95 * | +1.07 * | +1.02 * | +0.58 * |
| att_ultimo | -0.26 * | -0.22 * | +0.28 * | +0.05 * | -0.21 * | -0.29 * | -0.06 * | -0.18 * | +0.02 * | +0.39 * | +0.08 | -0.32 * | -0.02 * |
| att_media | +2.65 * | +2.31 * | +3.32 * | +3.06 * | +0.38 * | +2.29 * | +0.14 | +1.30 * | +3.34 * | +1.76 * | +1.32 * | +1.26 * | +0.56 * |
| att_globali | +2.66 * | +2.40 * | +3.27 * | +3.16 * | +0.35 * | +2.67 * | +0.16 | +1.37 * | +3.36 * | +1.72 * | +1.18 * | +1.54 * | +0.60 * |


## Prova di sanita' (Adebayo et al. 2018)

Spearman mediana fra la mappa col modello addestrato e quella con l'adapter LoRA spento.
Vicina a 1 vuol dire che il metodo legge il testo, non il modello.

| metodo | gemma3_v1_tapt_s42 | gemma4_v1_tapt_s42 | t5gemma2_v1_tapt_s42 |
|---|---|---|---|
| att_globali | 0.59 | 0.63 | 0.44 |
| att_media | 0.67 | 0.76 | 0.46 |
| att_rollout | 0.96 | 0.98 | — |
| att_ultimo | 0.77 | 0.75 | 0.56 |
| attnlrp | 0.03 | 0.07 | 0.01 |
| gradiente | -0.00 | 0.02 | 0.00 |
| occlusione | 0.01 | 0.01 | 0.00 |

## Sonde controfattuali

**gemma3_v1_tapt_s42, sonda cane:** il codice e' comparso in 40 sogni su 40.

| metodo | parola attesa prima | rango mediano | quota della massa |
|---|---|---|---|
| occlusione | 92% | 1 | 78% |
| gradiente | 0% | 118 | 0% |
| attnlrp | 100% | 1 | 49% |
| att_ultimo | 12% | 3 | 5% |
| att_media | 90% | 1 | 22% |
| att_globali | 95% | 1 | 29% |
| att_rollout | 0% | 108 | 0% |

**gemma3_v1_tapt_s42, sonda sconosciuto:** il codice e' comparso in 3 sogni su 10.

| metodo | parola attesa prima | rango mediano | quota della massa |
|---|---|---|---|
| occlusione | 100% | 1 | 49% |
| gradiente | 33% | 6 | 14% |
| attnlrp | 100% | 1 | 43% |
| att_ultimo | 0% | 39 | 2% |
| att_media | 100% | 1 | 24% |
| att_globali | 100% | 1 | 34% |
| att_rollout | 0% | 72 | 0% |

**gemma4_v1_tapt_s42, sonda cane:** il codice e' comparso in 39 sogni su 40.

| metodo | parola attesa prima | rango mediano | quota della massa |
|---|---|---|---|
| occlusione | 95% | 1 | 79% |
| gradiente | 5% | 132 | 2% |
| attnlrp | 44% | 6 | 18% |
| att_ultimo | 0% | 14 | 1% |
| att_media | 92% | 1 | 18% |
| att_globali | 92% | 1 | 27% |
| att_rollout | 0% | 134 | 0% |

**gemma4_v1_tapt_s42, sonda sconosciuto:** il codice e' comparso in 4 sogni su 10.

| metodo | parola attesa prima | rango mediano | quota della massa |
|---|---|---|---|
| occlusione | 100% | 1 | 72% |
| gradiente | 25% | 5 | 9% |
| attnlrp | 100% | 1 | 36% |
| att_ultimo | 0% | 26 | 3% |
| att_media | 100% | 1 | 19% |
| att_globali | 100% | 1 | 31% |
| att_rollout | 0% | 77 | 1% |

**t5gemma2_v1_tapt_s42, sonda cane:** il codice e' comparso in 39 sogni su 40.

| metodo | parola attesa prima | rango mediano | quota della massa |
|---|---|---|---|
| occlusione | 95% | 1 | 75% |
| gradiente | 26% | 61 | 5% |
| attnlrp | 97% | 1 | 53% |
| att_ultimo | 0% | 9 | 2% |
| att_media | 97% | 1 | 24% |
| att_globali | 97% | 1 | 36% |

**t5gemma2_v1_tapt_s42, sonda sconosciuto:** il codice e' comparso in 5 sogni su 10.

| metodo | parola attesa prima | rango mediano | quota della massa |
|---|---|---|---|
| occlusione | 60% | 1 | 55% |
| gradiente | 0% | 119 | 2% |
| attnlrp | 100% | 1 | 45% |
| att_ultimo | 0% | 75 | 1% |
| att_media | 60% | 1 | 23% |
| att_globali | 100% | 1 | 32% |


## Sopravvivenza alla rigenerazione (secondaria)

Quota dei codici ancora predetti dopo aver tolto il 20 % delle parole in cima alla mappa.
Piu' bassa = la mappa indica parole che servono davvero; si confronta con `caso`.

| metodo | gemma3_v1_tapt_s42 | gemma4_v1_tapt_s42 | t5gemma2_v1_tapt_s42 |
|---|---|---|---|
| att_globali | 4% | 9% | 8% |
| att_media | 4% | 10% | 7% |
| att_rollout | 42% | 44% | — |
| att_ultimo | 20% | 34% | 28% |
| attnlrp | 10% | 23% | 11% |
| caso | 47% | 54% | 54% |
| gradiente | 30% | 33% | 39% |
| occlusione | 12% | 14% | 17% |

## NAOPC (esplorativo)

L'AOPC fra il peggiore e il migliore ordinamento trovati per ogni codice (Edin et al. 2025):
1 = come il migliore. E' l'unico numero confrontabile fra architetture.

Non ancora misurato (`--naopc`).
