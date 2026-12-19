# Calcolo speso

Generato da `python run.py compute report`. Ore di GPU sommate dalle storie dei run in
`results/`, epoca per epoca, generazione sul dev compresa (e' dentro i minuti di ogni
epoca). Tutti i run su una scheda sola.

| esperimento | modello | run | ore GPU | scheda |
|---|---|---|---|---|
| TAPT (Sessione 12) | gemma3 | 4 | 19.7 | NVIDIA A40 |
| TAPT (Sessione 12) | t5gemma2 | 4 | 27.2 | NVIDIA A40 |
| TAPT (Sessione 12) | gemma4 | 4 | 48.0 | NVIDIA A40 |
| Griglia v1, primo giro senza clipping (scartato) | gemma3 | 5 | 10.5 | NVIDIA A40 |
| Griglia v1, primo giro senza clipping (scartato) | t5gemma2 | 5 | 8.7 | NVIDIA A40 |
| Griglia v1, primo giro senza clipping (scartato) | gemma4 | 5 | 20.6 | NVIDIA A40 |
| Cross-validation (5 fold) | gemma3 | 5 | 4.1 | NVIDIA A40 |
| Cross-validation (5 fold) | t5gemma2 | 5 | 4.9 | NVIDIA A40 |
| Cross-validation (5 fold) | gemma4 | 5 | 9.7 | NVIDIA A40 |
| Semi in piu', v1 col TAPT | gemma3 | 4 | 6.9 | NVIDIA A40 |
| Semi in piu', v1 col TAPT | t5gemma2 | 4 | 7.6 | NVIDIA A40 |
| Semi in piu', v1 col TAPT | gemma4 | 4 | 14.5 | NVIDIA A40 |
| Semi in piu', v1 senza TAPT | gemma3 | 4 | 7.3 | NVIDIA A40 |
| Semi in piu', v1 senza TAPT | t5gemma2 | 4 | 7.0 | NVIDIA A40 |
| Semi in piu', v1 senza TAPT | gemma4 | 8 | 32.1 | NVIDIA A40 |
| Griglia B, v1 col TAPT | gemma3 | 6 | 13.3 | NVIDIA A40 |
| Griglia B, v1 col TAPT | t5gemma2 | 6 | 11.4 | NVIDIA A40 |
| Griglia B, v1 col TAPT | gemma4 | 6 | 24.3 | NVIDIA A40 |
| Griglia B, v1 senza TAPT (ablazione) | gemma3 | 7 | 13.6 | NVIDIA A40 |
| Griglia B, v1 senza TAPT (ablazione) | t5gemma2 | 7 | 12.6 | NVIDIA A40 |
| Griglia B, v1 senza TAPT (ablazione) | gemma4 | 7 | 26.2 | NVIDIA A40 |
| Pilota della v2 | gemma3 | 3 | 8.1 | NVIDIA A40 |
| Griglia B, v2 | gemma3 | 12 | 15.9 | NVIDIA A40 |
| Griglia B, v2 | t5gemma2 | 12 | 16.1 | NVIDIA A40 |
| Griglia B, v2 | gemma4 | 14 | 48.4 | NVIDIA A40 |
| Semi in piu', v2 | gemma3 | 18 | 28.2 | NVIDIA A40 |
| Semi in piu', v2 | t5gemma2 | 18 | 28.5 | NVIDIA A40 |
| Semi in piu', v2 | gemma4 | 36 | 143.4 | NVIDIA A40 |
| **totale** | | 222 | **618.8** | NVIDIA A40 |

**Per modello:** gemma3 127.6 h, t5gemma2 124.0 h, gemma4 367.2 h; totale
618.8 ore, 25.8 giorni-GPU.

**Non contati**, perche' non scrivono una storia: pseudo-etichettatura del silver,
generazione finale sui fold, XAI, smoke test, latenze, confronto vincolato contro libero
(dentro il job della scelta, fuori dalle epoche). Sono una parte minore, ma il totale e' un
limite inferiore.
