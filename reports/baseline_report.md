# Claude Sonnet 4.6 few-shot — evaluation report

Valutati **1842** sogni. Generato da `python run.py baseline evaluate`.

Esclusi da gold e predizioni: b-baseline_1170, norms-m_0462, norms-m_0469 (gli esempi few-shot della skill: il modello li ha visti risolti).

## Metriche principali

| Metrica | Valore |
|---|---|
| **Macro F1** (corpus-level, primaria) | **0.3228** |
| Micro F1 | 0.3602 |
| Precision | 0.4260 |
| Recall | 0.3120 |
| Exact match | 0.0081 |
| HCS — riferimenti validi | 0.9897 |
| HCS — sogni senza violazioni | 0.9501 |
| Codici conformi alla grammatica | 0.9467 |

Intervalli di confidenza bootstrap al 95%, ricampionando i **sogni** — l'unita'
indipendente — non i singoli codici.

| Metrica | Valore | IC 95% |
|---|---|---|
| macro_f1 | 0.3228 | [0.3113, 0.3362] |
| micro_f1 | 0.3602 | [0.3522, 0.3683] |
| exact_match | 0.0081 | [0.0043, 0.0119] |

## Impatto della normalizzazione

| Metrica | Raw | Normalizzato | Δ |
|---|---|---|---|
| macro_f1 | 0.1800 | 0.3228 | +0.1429 |
| micro_f1 | 0.2153 | 0.3602 | +0.1449 |
| precision | 0.2404 | 0.4260 | +0.1856 |
| recall | 0.1949 | 0.3120 | +0.1171 |
| exact_match | 0.0054 | 0.0081 | +0.0027 |
| parse_rate | 0.4526 | 0.9467 | +0.4942 |

### Da dove viene quel guadagno

Il normalizzatore riscrive, non interpreta — se non dove indicato. Riattivando gli
stadi uno alla volta si distingue cio' che il modello aveva gia' espresso da cio' che
il parser deduce. La prima riga e' l'output grezzo; le successive sono cumulative.

| Stadio | Macro F1 | Δ | Quota del guadagno | Conformi |
|---|---|---|---|---|
| grezzo | 0.1800 | — | — | 45.3% |
| riscrittura del formato | 0.2846 | +0.1047 | 73.3% | 76.3% |
| + D spuria | 0.2854 | +0.0008 | 0.5% | 76.7% |
| + riparazioni | 0.2877 | +0.0023 | 1.6% | 77.7% |
| + ricomposizione | 0.3228 | +0.0351 | 24.5% | 94.7% |

Cosa fa ciascuno stadio:

- **grezzo** — output di Claude senza alcuna conversione
- **riscrittura del formato** — spazi, separatori, riordino dei campi, prefissi: biiettiva, non aggiunge informazione
- **+ D spuria** — scarta la D costante nel campo centrale, verificata indipendente dai partecipanti
- **+ riparazioni** — omoglifi cirillici e troncamento a 4 caratteri quando i primi 4 sono validi
- **+ ricomposizione** — unisce voci adiacenti quando la grammatica ammette una sola lettura

La riscrittura del formato, da sola, vale il **73%** del
guadagno totale, ed e' una trasformazione biiettiva: sottoclasse, simbolo,
iniziatore e destinatario erano gia' tutti nell'output del modello. Anche la
ricomposizione non introduce scelte, perche' la grammatica ammette una sola
lettura valida delle voci adiacenti. L'unico stadio che compie davvero una
scelta e' il troncamento dei codici a cinque caratteri, dentro *riparazioni*.

## Per categoria

| Categoria | F1 | IC 95% | Precision | Recall | Support | Strutturale | Relaxed |
|---|---|---|---|---|---|---|---|
| **CHAR** | 0.3829 | [0.368, 0.399] | 0.4249 | 0.3484 | 5353 | 0.7062 | 0.6889 |
| **FRI** | 0.1084 | [0.092, 0.126] | 0.1286 | 0.0937 | 1654 | 0.3927 | 0.3844 |
| **AGG** | 0.1298 | [0.109, 0.150] | 0.1585 | 0.1099 | 1411 | 0.4239 | 0.4081 |
| **SEX** | 0.1350 | [0.096, 0.178] | 0.1486 | 0.1236 | 267 | 0.4347 | 0.4192 |
| **EMOT** | 0.5557 | [0.533, 0.580] | 0.5271 | 0.5876 | 1421 | 0.6333 | 0.6319 |
| **MF** | 0.3248 | [0.295, 0.356] | 0.3411 | 0.3099 | 897 | 0.4445 | 0.4398 |
| **MOD** | 0.3646 | [0.345, 0.384] | 0.5478 | 0.2732 | 2515 | 0.4258 | 0.4189 |
| **OBJ** | 0.4863 | [0.475, 0.498] | 0.7483 | 0.3602 | 4994 | 0.5096 | 0.4863 |
| **ACT** | 0.3161 | [0.301, 0.332] | 0.3741 | 0.2737 | 4754 | 0.4479 | 0.5534 |
| **SET** | 0.3797 | [0.355, 0.404] | 0.3719 | 0.3879 | 1276 | 0.6226 | 0.6122 |
| **SUCC** | 0.3803 | [0.321, 0.439] | 0.2862 | 0.5664 | 143 | — | 0.4045 |
| **GF** | 0.2754 | [0.192, 0.368] | 0.3433 | 0.2300 | 100 | — | 0.2934 |
| **FAIL** | 0.3575 | [0.296, 0.420] | 0.2891 | 0.4684 | 158 | — | 0.3639 |

L'intervallo piu' ampio e' **GF**, 0.176 punti: su una categoria cosi' rara un confronto fra modelli e' informativo solo se il divario supera quell'ampiezza.

## Sub-metriche strutturali

Ogni componente del codice valutato separatamente. Per CHAR e le interazioni l'exact match sottostima sistematicamente le prestazioni.

- **CHAR** (macro 0.7062): count 0.784 · gender 0.753 · identity 0.557 · age 0.731
- **AGG** (macro 0.4239): subclass 0.434 · symbol 0.584 · initiator 0.316 · recipient 0.362
- **FRI** (macro 0.3927): subclass 0.411 · symbol 0.536 · initiator 0.308 · recipient 0.316
- **SEX** (macro 0.4347): subclass 0.466 · symbol 0.474 · initiator 0.425 · recipient 0.373
- **EMOT** (macro 0.6333): emotion 0.646 · character 0.620
- **MF** (macro 0.4445): subclass 0.467 · character 0.422
- **ACT** (macro 0.4479): activity 0.547 · symbol 0.423 · actor 0.503 · recipient 0.319
- **SET** (macro 0.6226): location 0.799 · familiarity 0.446
- **MOD** (macro 0.4258): scale 0.393 · polarity 0.459
- **OBJ** (macro 0.5096): family 0.533 · class 0.486

## Per collection

| Collection | N | Macro F1 | Micro F1 | Exact |
|---|---|---|---|---|
| Barb Sanders: baseline | 249 | 0.2382 | 0.2892 | 0.0040 |
| Bea 1: a high school student | 171 | 0.2010 | 0.1828 | 0.0058 |
| Ed: dreams of his late wife | 143 | 0.0649 | 0.1466 | 0.0070 |
| Emma: 48 years of dreams | 300 | 0.2549 | 0.3196 | 0.0400 |
| Hall/VdC Norms: Female | 490 | 0.3583 | 0.3987 | 0.0000 |
| Hall/VdC Norms: Male | 489 | 0.3828 | 0.4016 | 0.0000 |

## Per scope di annotazione

| Scope | N | Macro F1 | Micro F1 |
|---|---|---|---|
| 13cat | 979 | 0.3731 | 0.4001 |
| 9cat | 863 | 0.2092 | 0.2482 |

## Copertura

- Sogni gold: 1842 · predizioni: 1851
- Sogni gold senza predizione: **0**
- Predizioni con `dream_id` inesistente: **9** — emma_1993-009, emma_1993-010, emma_1993-011, emma_1993-012, emma_1993-013, emma_1993-014, emma_1993-015, emma_1993-016, emma_1993-017

Codici non conformi alla grammatica, per categoria:

```
{
  "act": 361,
  "mod": 226,
  "fri": 110,
  "char": 106,
  "agg": 87,
  "sex": 24,
  "obj": 20,
  "set": 18,
  "mf": 17,
  "emot": 3,
  "succ": 1
}
```
