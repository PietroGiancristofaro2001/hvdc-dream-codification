# Caso reale: Barb Sanders

Generato da `python -m hvdc.reporting.caso --sistema t5gemma2_v1_tapt --profilo`. Codici predetti sui
sogni non annotati del silver; nessun gold. Da leggere accanto a cio' che Domhoff ha
pubblicato su di lei, non come misura.

```
Dream profile of Barb Sanders (2676 unannotated dreams, codes predicted by t5gemma2_v1_tapt, seed 42): 2676 dreams, compared with the Hall and Van de Castle norms for women.
Characters:
  - Familiar characters among the human ones: 39% against 58%: lower than the norms, medium difference (h = -0.39)
  - Friends and acquaintances among the human characters: 20% against 37%: lower than the norms, medium difference (h = -0.39)
Social interactions:
  - Aggressions the dreamer starts, among those involving them: 46% against 33%: higher than the norms, medium difference (h = +0.27)
  - Aggressions the dreamer suffers, among those involving them: 54% against 67%: lower than the norms, medium difference (h = -0.27)
  - Physical aggressions among all aggressions: 22% against 34%: lower than the norms, medium difference (h = -0.26)
Interactions per character:
  - Aggressions per character: 0.35 against 0.24: higher than the norms, medium difference (h = +0.25)
  - Friendly interactions per character: 0.37 against 0.22: higher than the norms, medium difference (h = +0.33)
  - Sexual interactions per character: 0.08 against 0.01: higher than the norms, medium difference (h = +0.39)
Settings:
  - Familiar settings among familiar and unfamiliar ones: 54% against 79%: lower than the norms, large difference (h = -0.53)
Self-concept:
  - Successes among the dreamer's successes and failures: 71% against 42%: higher than the norms, large difference (h = +0.59)
  - Misfortunes to the body among all misfortunes: 17% against 35%: lower than the norms, large difference (h = -0.42)
Share of dreams with...:
  - Dreams with at least one aggression: 58% against 44%: higher than the norms, medium difference (h = +0.28)
  - Dreams with at least one friendly interaction: 64% against 42%: higher than the norms, large difference (h = +0.45)
  - Dreams with at least one sexual interaction: 18% against 4%: higher than the norms, large difference (h = +0.47)
  - Dreams with at least one misfortune: 51% against 33%: higher than the norms, medium difference (h = +0.37)
  - Dreams with at least one success: 20% against 8%: higher than the norms, medium difference (h = +0.36)
  - Dreams with at least one success or failure: 27% (no published norm)
In line with the norms: male characters among the men and women; family members among the human characters; groups among the human characters; animals among all characters; aggression among the dreamer's aggressive and friendly interactions; friendly interactions the dreamer starts, among those involving them; indoor settings among indoor and outdoor ones; negative outcomes for the dreamer among all outcomes; torso and anatomy among body parts; negative emotions among all emotions; dreams with at least one good fortune; dreams with at least one failure.
```

## Contro il profilo pubblicato

La *h* contro le norme femminili, pubblicata da Domhoff per il campione baseline di 250 sogni
(fonti in `PUBBLICATI`, `hvdc/reporting/caso.py`), e quella dai codici predetti. Stessa
lettura = stessa direzione e stessa fascia (piccola senza direzione). Campioni diversi: il
suo e' la baseline codificata a mano, questo sono i sogni non annotati della stessa serie,
nella stessa finestra di 50-300 parole.

| indice | h pubblicata (baseline 250) | h predetta | stessa lettura |
|---|---|---|---|
| a_c | +0.21 (media) | +0.25 (media) | si |
| f_c | +0.24 (media) | +0.33 (media) | si |
| s_c | +0.19 (piccola) | +0.39 (media) | no |
| aggr_amic_pct | -0.05 (piccola) | -0.08 (piccola) | si |
| aggressore_pct | +0.36 (media) | +0.27 (media) | si |
| befriender_pct | +0.11 (piccola) | -0.03 (piccola) | si |
| amici_pct | -0.49 (grande) | -0.39 (media) | no |
| sogni_sessualita | +0.55 (grande) | +0.47 (grande) | si |
| maschi_pct | +0.11 (piccola) | +0.15 (piccola) | si |
| familiarita_pct | -0.45 (grande) | -0.39 (media) | no |
| famiglia_pct | -0.05 (piccola) | -0.12 (piccola) | si |
| animali_pct | +0.11 (piccola) | +0.09 (piccola) | si |
| sfortune_corporee_pct | -0.13 (piccola) | -0.42 (grande) | no |
| emozioni_negative_pct | +0.16 (piccola) | -0.01 (piccola) | si |
| successo_pct | +0.34 (media) | +0.59 (grande) | no |
| sogni_aggressione | +0.19 (piccola) | +0.28 (media) | no |
| sogni_amicizia | +0.22 (media) | +0.45 (grande) | no |
| sogni_sfortuna | +0.19 (piccola) | +0.37 (media) | no |
| sogni_buona_sorte | -0.19 (piccola) | -0.05 (piccola) | si |
| sogni_successo | -0.05 (piccola) | +0.36 (media) | no |
| sogni_fallimento | -0.20 (piccola) | -0.03 (piccola) | si |

Stessa direzione e fascia di Domhoff: 12 indici su 21.
