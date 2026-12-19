# Feasibility spike

Generato da `python -m hvdc.spike.feasibility --single-gpu --quant nf4` su Kaggle
(2 x Tesla T4). Non modificare a mano: e' rigenerato a ogni esecuzione.

## Ambiente

| | |
|---|---|
| quando (UTC) | 2026-09-07 15:47 |
| python | 3.12.13 |
| os | Linux-6.12.90+-x86_64-with-glibc2.35 |
| torch | 2.10.0+cu128 |
| cuda | 12.8 |
| GPU | Tesla T4, 14.6 GiB |
| n GPU | 2 |
| bf16 supportato | True |
| transformers | 5.16.1 |
| peft | 0.20.0 |
| bitsandbytes | 0.50.2 |
| accelerate | 1.14.0 |
| outlines | 1.3.3 |

## Esito per modello

| modello | accesso al repo | caricamento | coerenza tokenizer | generate semplice | salute dei logit | decoding vincolato | schema limitato | scala regex | latenza | LoRA + training |
|---|---|---|---|---|---|---|---|---|---|---|
| t5gemma2 | ok | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| gemma3 | ok | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| gemma4 | ok | ok | ok | ok | ok | ok | ok | ok | ok | ok |

## Sintesi

| | t5gemma2 4B-4B | gemma3 4B | gemma4 12B |
|---|---|---|---|
| parametri | 8,85 G | 4,30 G | 11,96 G |
| architettura | `T5Gemma2ForConditionalGeneration` | `Gemma3ForConditionalGeneration` | `Gemma4UnifiedForConditionalGeneration` |
| classe Auto | `AutoModelForSeq2SeqLM` | `AutoModelForCausalLM` | `AutoModelForCausalLM` |
| VRAM caricamento (NF4) | 4,55 GiB | 3,03 GiB | 7,17 GiB |
| **VRAM picco training** | **7,06 GiB** | **5,54 GiB** | **10,92 GiB** |
| s/passo (batch 1, T4) | 2,28 | 1,43 | 4,48 |
| parametri LoRA (r=16) | 62,6 M (1,51 %) | 32,8 M (1,30 %) | 65,6 M (1,00 %) |
| adattatori totali | 1114 | 638 | 656 |
| **di cui torre visiva** | **162 (14,5 %)** | **162 (25,4 %)** | **0** |
| `token_type_ids` richiesti | no | si | no |
| logit sani in NF4/bf16 | si | si | si |

## Note di lettura

**I s/passo sono su T4, con bf16 emulato.** Non trasferiscono alla scheda Ada:
vanno letti come ordinamento relativo fra i modelli, non come stime di durata.

**L'overhead del decoding vincolato e' 1,44x per token**, misurato su gemma3,
l'unico caso con abbastanza token generati (331) perche' il rapporto sia
significativo. Su t5gemma2 e gemma4 il vincolo produce 25 e 18 token in tre
sogni, e il ms/token resta dominato dai costi fissi: il report lo segnala.

**Il `delta VRAM` non e' attendibile in un'esecuzione multi-modello**, perche'
la memoria del modello precedente non e' interamente restituita. Il valore da
usare e' `VRAM dopo il caricamento`.

**`outlines` non accetta regex contenenti graffe letterali** su nessuno dei tre
tokenizer: 5 costrutti su 7 passano, falliscono `\{"a": [0-9]\}` e l'oggetto
completo. Il percorso JSON-schema produce le stesse strutture senza difficolta'.
I vincoli vanno quindi espressi come schema pydantic. Vedi F12.
