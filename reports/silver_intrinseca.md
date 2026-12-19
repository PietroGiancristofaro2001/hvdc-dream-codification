# Valutazione intrinseca sul silver

Generato da `python -m hvdc.final.silver report`. Sessione 19: i sistemi finali, seme 42, su `silver_clean.csv`, schema a 13 categorie, generazione libera. Nessun gold: conformita' alla grammatica e HCS (riferimenti a personaggi validi).

Silver: 17585 sogni. Insiemi: tutto il silver 17585; fuori dal campione 7585; hold-out TAPT, fuori dal campione 377.

**Fuori dal campione** e' lo stesso insieme per i sei sistemi: nessuno ha visto le pseudo-label di quei sogni. L'**hold-out del TAPT** fuori dal campione sono i soli sogni mai letti, nemmeno come testo. Il **test** e' il seme 42 sullo split di test, dalle predizioni gia' generate.

| sistema | insieme | sogni | JSON non leggibile | codici per sogno | codici conformi | HCS | sogni senza violazioni |
|---|---|---|---|---|---|---|---|
| gemma3_v1_tapt | tutto il silver | 17585 | 0.079 | 21.2 | 0.995 | 0.998 | 0.987 |
| gemma3_v1_tapt | fuori dal campione | 7585 | 0.081 | 22.2 | 0.995 | 0.998 | 0.989 |
| gemma3_v1_tapt | hold-out TAPT, fuori dal campione | 377 | 0.090 | 21.8 | 0.995 | 0.999 | 0.989 |
| gemma3_v1_tapt | test, seme 42 | 370 | 0.003 | 14.8 | 0.995 | 0.996 | 0.986 |
| gemma3_v2 | tutto il silver | 17585 | 0.010 | 14.6 | 0.996 | 0.998 | 0.992 |
| gemma3_v2 | fuori dal campione | 7585 | 0.004 | 12.3 | 0.996 | 0.998 | 0.991 |
| gemma3_v2 | hold-out TAPT, fuori dal campione | 377 | 0.008 | 11.9 | 0.996 | 0.999 | 0.995 |
| gemma3_v2 | test, seme 42 | 370 | 0.003 | 13.1 | 0.996 | 0.998 | 0.992 |
| t5gemma2_v1_tapt | tutto il silver | 17585 | 0.033 | 22.1 | 0.995 | 0.996 | 0.979 |
| t5gemma2_v1_tapt | fuori dal campione | 7585 | 0.032 | 23.1 | 0.996 | 0.996 | 0.978 |
| t5gemma2_v1_tapt | hold-out TAPT, fuori dal campione | 377 | 0.045 | 22.5 | 0.998 | 0.997 | 0.995 |
| t5gemma2_v1_tapt | test, seme 42 | 370 | 0.003 | 14.3 | 0.994 | 0.997 | 0.984 |
| t5gemma2_v2 | tutto il silver | 17585 | 0.014 | 17.6 | 0.996 | 0.998 | 0.990 |
| t5gemma2_v2 | fuori dal campione | 7585 | 0.005 | 15.9 | 0.996 | 0.998 | 0.993 |
| t5gemma2_v2 | hold-out TAPT, fuori dal campione | 377 | 0.003 | 15.3 | 0.999 | 0.998 | 0.992 |
| t5gemma2_v2 | test, seme 42 | 370 | 0.000 | 14.0 | 0.997 | 0.998 | 0.986 |
| gemma4_v1_tapt | tutto il silver | 17585 | 0.047 | 11.9 | 0.996 | 0.997 | 0.990 |
| gemma4_v1_tapt | fuori dal campione | 7585 | 0.033 | 9.5 | 0.996 | 0.997 | 0.992 |
| gemma4_v1_tapt | hold-out TAPT, fuori dal campione | 377 | 0.029 | 9.4 | 0.997 | 1.000 | 0.997 |
| gemma4_v1_tapt | test, seme 42 | 370 | 0.011 | 13.2 | 0.998 | 0.998 | 0.989 |
| gemma4_v2 | tutto il silver | 17585 | 0.035 | 10.5 | 0.998 | 0.998 | 0.994 |
| gemma4_v2 | fuori dal campione | 7585 | 0.025 | 8.7 | 0.998 | 0.998 | 0.995 |
| gemma4_v2 | hold-out TAPT, fuori dal campione | 377 | 0.021 | 8.6 | 0.999 | 1.000 | 1.000 |
| gemma4_v2 | test, seme 42 | 370 | 0.005 | 13.1 | 0.999 | 0.999 | 0.995 |

## Per collezione, fuori dal campione

HCS / sogni senza violazioni, collezioni con almeno 50 sogni.

| collezione | gemma3_v1_tapt | gemma3_v2 | t5gemma2_v1_tapt | t5gemma2_v2 | gemma4_v1_tapt | gemma4_v2 |
|---|---|---|---|---|---|---|
| Barb Sanders | 0.998 / 0.990 (2472) | 0.998 / 0.993 (2472) | 0.996 / 0.973 (2472) | 0.999 / 0.994 (2472) | 0.998 / 0.993 (2472) | 1.000 / 0.998 (2472) |
| Barb Sanders #2 | 0.999 / 0.991 (1007) | 0.999 / 0.993 (1007) | 0.998 / 0.982 (1007) | 1.000 / 0.996 (1007) | 0.999 / 0.996 (1007) | 0.999 / 0.996 (1007) |
| College women, late 1940s | 0.994 / 0.962 (157) | 1.000 / 1.000 (157) | 0.991 / 0.975 (157) | 0.999 / 0.987 (157) | 0.999 / 0.994 (157) | 1.000 / 1.000 (157) |
| Dorothea: 53 years of dreams | 1.000 / 0.997 (375) | 0.997 / 0.984 (375) | 0.996 / 0.987 (375) | 0.998 / 0.992 (375) | 0.997 / 0.995 (375) | 0.999 / 0.995 (375) |
| Emma: 48 years of dreams | 1.000 / 0.997 (397) | 0.999 / 0.995 (397) | 0.998 / 0.990 (397) | 0.999 / 0.997 (397) | 0.999 / 0.997 (397) | 1.000 / 1.000 (397) |
| Kenneth | 0.997 / 0.981 (1497) | 0.997 / 0.989 (1497) | 0.995 / 0.969 (1497) | 0.997 / 0.989 (1497) | 0.997 / 0.988 (1497) | 0.997 / 0.990 (1497) |
| Madeline 2: College Dorms | 1.000 / 1.000 (92) | 0.999 / 0.989 (92) | 0.996 / 0.989 (92) | 0.999 / 0.989 (92) | 1.000 / 1.000 (92) | 1.000 / 1.000 (92) |
| Madeline 3: Off-Campus | 1.000 / 1.000 (143) | 0.999 / 0.993 (143) | 0.999 / 0.993 (143) | 1.000 / 1.000 (143) | 1.000 / 1.000 (143) | 1.000 / 1.000 (143) |
| Madeline 4: After College | 0.997 / 0.977 (130) | 0.994 / 0.977 (130) | 0.997 / 0.977 (130) | 1.000 / 1.000 (130) | 1.000 / 1.000 (130) | 0.999 / 0.992 (130) |
| Norman: a child molester | 1.000 / 1.000 (709) | 0.999 / 0.997 (709) | 0.996 / 0.996 (709) | 1.000 / 1.000 (709) | 0.999 / 0.997 (709) | 1.000 / 0.999 (709) |
| Pegasus: a factory worker | 0.997 / 0.975 (569) | 0.997 / 0.981 (569) | 0.996 / 0.977 (569) | 0.995 / 0.981 (569) | 0.991 / 0.979 (569) | 0.993 / 0.977 (569) |
