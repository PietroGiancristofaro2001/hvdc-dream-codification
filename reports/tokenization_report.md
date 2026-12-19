# Tokenization analysis

Generato da `python run.py eda tokens` (misure) e `python run.py eda lengths` (sola regola, senza rete). Non modificare a mano.

Fissa `MAX_INPUT_TOKENS` e `MAX_OUTPUT_TOKENS`. Il criterio in ingresso e' **nessun troncamento sul gold** e **al piu' l'1% del silver**; in uscita il solo gold, che e' l'unico ad avere bersagli. Un sogno troncato in ingresso fa produrre codici per contenuto mai visto, un bersaglio troncato in uscita insegna a fermarsi a meta', e il training non segnala ne' l'uno ne' l'altro.

La condizione sul silver e' della Sessione 12, quando la stessa finestra ha iniziato a governare anche il pre-training. Li' il troncamento non corrompe etichette, ma non colpisce a caso: sono i sognatori prolissi, e una finestra corta fa assorbire meno stile proprio da chi ne ha di piu'.

## Scelta

| | |
|---|---|
| `MAX_INPUT_TOKENS` | **1024** |
| `MAX_OUTPUT_TOKENS` | **384** |
| massimo osservato in ingresso (gold) | 669 |
| massimo osservato in uscita (gold) | 263 |

Quota di silver troncata a questa lunghezza, per tokenizer:

- **t5gemma2**: 0.89%
- **gemma3**: 0.89%
- **gemma4**: 0.89%

Sul silver un sogno tagliato resta testo valido e non corrompe alcuna etichetta: il pre-training non ne ha. Quel che conta non e' la percentuale ma la sua distribuzione, che uniforme non e' -- vedi F19 in docs/findings.md.

## I tre modelli condividono un tokenizer

Verificato confrontando gli id prodotti su testo, prompt e JSON: **identici**. Non e' dedotto dalla coincidenza delle statistiche, che da sola poteva anche essere un difetto del codice.

| tokenizer | `vocab_size` | `len()` | token aggiunti |
|---|---|---|---|
| t5gemma2 | 262,144 | 262,144 | 6,414 |
| gemma3 | 262,144 | 262,145 | 6,415 |
| gemma4 | 262,144 | 262,144 | 24 |

Le differenze in `len()` sono token speciali aggiunti, che non toccano la codifica del testo. Due conseguenze: **una sola `max_length` vale per tutti e tre**, e i conteggi di token sono confrontabili fra i modelli senza correzioni. Rafforza anche l'argomento della famiglia unica: i tre non sono soltanto imparentati, leggono il testo nello stesso modo.

## Lunghezze in ingresso (prompt completo, non il solo testo)

| tokenizer | vocab | corpus | media | mediana | p90 | p99 | max |
|---|---|---|---|---|---|---|---|
| t5gemma2 | 262,144 | gold | 161.1 | 145 | 267 | 436 | 669 |
| t5gemma2 | 262,144 | silver | 202.8 | 143 | 434 | 992 | 2604 |
| gemma3 | 262,145 | gold | 161.1 | 145 | 267 | 436 | 669 |
| gemma3 | 262,145 | silver | 202.8 | 143 | 434 | 992 | 2604 |
| gemma4 | 262,144 | gold | 161.1 | 145 | 267 | 436 | 669 |
| gemma4 | 262,144 | silver | 202.8 | 143 | 434 | 992 | 2604 |

## Lunghezze in uscita (JSON bersaglio)

| tokenizer | ambito | n | media | mediana | p90 | p99 | max |
|---|---|---|---|---|---|---|---|
| t5gemma2 | tutti | 1845 | 92.3 | 87 | 147 | 212 | 263 |
| t5gemma2 | 9 categorie | 864 | 67.5 | 61 | 102 | 166 | 246 |
| t5gemma2 | 13 categorie | 981 | 114.1 | 107 | 164 | 220 | 263 |
| gemma3 | tutti | 1845 | 92.3 | 87 | 147 | 212 | 263 |
| gemma3 | 9 categorie | 864 | 67.5 | 61 | 102 | 166 | 246 |
| gemma3 | 13 categorie | 981 | 114.1 | 107 | 164 | 220 | 263 |
| gemma4 | tutti | 1845 | 92.3 | 87 | 147 | 212 | 263 |
| gemma4 | 9 categorie | 864 | 67.5 | 61 | 102 | 166 | 246 |
| gemma4 | 13 categorie | 981 | 114.1 | 107 | 164 | 220 | 263 |

## Quota di sogni che sfora, per lunghezza candidata

| tokenizer | dove | 256 | 384 | 512 | 768 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|---|
| t5gemma2 | ingresso gold | 11.49% | 1.84% | 0.33% | 0.00% | 0.00% | 0.00% | 0.00% |
| t5gemma2 | ingresso silver | 25.87% | 12.89% | 6.82% | 2.27% | 0.89% | 0.16% | 0.04% |
| t5gemma2 | uscita gold | 0.05% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gemma3 | ingresso gold | 11.49% | 1.84% | 0.33% | 0.00% | 0.00% | 0.00% | 0.00% |
| gemma3 | ingresso silver | 25.87% | 12.89% | 6.82% | 2.27% | 0.89% | 0.16% | 0.04% |
| gemma3 | uscita gold | 0.05% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| gemma4 | ingresso gold | 11.49% | 1.84% | 0.33% | 0.00% | 0.00% | 0.00% | 0.00% |
| gemma4 | ingresso silver | 25.87% | 12.89% | 6.82% | 2.27% | 0.89% | 0.16% | 0.04% |
| gemma4 | uscita gold | 0.05% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

## Rapporto ingresso:uscita

Governa il throughput di addestramento: quanti token si consumano per ognuno prodotto.

- **t5gemma2**: 1.75:1
- **gemma3**: 1.75:1
- **gemma4**: 1.75:1
