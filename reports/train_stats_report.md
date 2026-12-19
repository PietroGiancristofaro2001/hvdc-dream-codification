# Statistiche del fold di train

Generato da `python run.py data trainstats`. Numeri misurati sul **solo fold di train** (Sessione 11). Il corrispettivo su corpus intero, `results/eda/rare_class_targets.csv`, descrive il corpus e non va usato per tarare nulla.

Sogni nel train: **1199**.

## Prevalenza per categoria

| Categoria | Sogni annotati | Positivi | Prevalenza | Istanze | Max/sogno |
|---|---:|---:|---:|---:|---:|
| `char` | 1199 | 1155 | 96.33 % | 3420 | 14 |
| `fri` | 1199 | 602 | 50.21 % | 1055 | 7 |
| `agg` | 1199 | 514 | 42.87 % | 924 | 8 |
| `sex` | 1199 | 123 | 10.26 % | 171 | 5 |
| `emot` | 1199 | 599 | 49.96 % | 913 | 9 |
| `mf` | 1199 | 450 | 37.53 % | 581 | 4 |
| `mod` | 637 | 523 | 82.10 % | 1615 | 15 |
| `obj` | 637 | 614 | 96.39 % | 3231 | 18 |
| `act` | 637 | 630 | 98.90 % | 3128 | 17 |
| `set` | 637 | 637 | 100.00 % | 835 | 5 |
| `succ` | 1199 | 90 | 7.51 % | 95 | 2 |
| `gf` | 1199 | 66 | 5.50 % | 67 | 2 |
| `fail` | 1199 | 98 | 8.17 % | 104 | 2 |

Il denominatore non e' lo stesso per tutte: `mod`, `obj`, `act` e `set` sono annotate solo nelle due collection normative, e contarle sull'intero train le farebbe sembrare piu' rare di quanto sono.

## Classi rare

Regola: prevalenza sotto il 10 % **oppure** meno di 20 sogni positivi.

| Categoria | Positivi | Prevalenza | Istanze |
|---|---:|---:|---:|
| `gf` | 66 | 5.50 % | 67 |
| `succ` | 90 | 7.51 % | 95 |
| `fail` | 98 | 8.17 % | 104 |

## Tetto sulla lunghezza delle liste

- massimo osservato sul train: **18** (`obj`)
- margine fissato in anticipo: x2
- **cap adottato: 36**

Verifica sul dev, che non ha concorso alla scelta: massimo 17 (`act`), 0 sogni troncati dal cap.

Il margine non e' prudenza generica. Il tetto serve solo a rendere finito il linguaggio del decoder vincolato, quindi allargarlo non costa nulla di misurabile; stringerlo troppo rende irraggiungibile la risposta giusta. Con una perdita asimmetrica di questa forma il massimo campionario e' lo stimatore sbagliato, tanto piu' che il test e' piu' grande del train.
