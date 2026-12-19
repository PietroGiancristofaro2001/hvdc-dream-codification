# HVdC Exploratory Data Analysis Report

## 1. Corpus-Level Stats

### Silver Corpus (deduplicated against gold)
- Total dreams: 17585
- Total collections: 57
- Word Count: Mean=164.1, Median=114.0, Std=167.4, Min=1, Max=2278, P5=19.0, P95=473.0

### Gold Corpus
- Total dreams: 1845
- Total collections: 6 (K=6)
- Dreams by annotation scope: 9-cat=864, 13-cat=981
- Word Count: Mean=126.7, Median=114.0, Std=68.1, Min=8, Max=544, P5=45.0, P95=256.79999999999995
- Total occurrences of codes: 25017
- Total UNIQUE HVdC codes: 3108

## 2. Category Prevalence

- **CHAR**: 96.37%
- **FRI**: 50.51%
- **AGG**: 42.98%
- **SEX**: 10.19%
- **EMOT**: 49.97%
- **MF**: 37.51%
- **MOD**: 44.44%
- **OBJ**: 51.54%
- **ACT**: 52.30%
- **SET**: 53.17%
- **SUCC**: 7.43%
- **GF**: 5.42%
- **FAIL**: 8.08%

**Sanity Checks:**
- Confirm CHAR > 95%: YES (96.37%)
- Confirm SEX < 12%: YES (10.19%)
- Confirm GF < 10%: YES (5.42%)
- Confirm SUCC/FAIL 15-25%: SUCC=7.43%, FAIL=8.08%

## 3. Per-Category Code Count Distribution (conditioned on > 0)

- **CHAR**: Mean=3.02, Median=3.0, Std=2.01, Max=16
- **FRI**: Mean=1.78, Median=1.0, Std=1.11, Max=7
- **AGG**: Mean=1.78, Median=1.0, Std=1.14, Max=8
- **SEX**: Mean=1.43, Median=1.0, Std=0.80, Max=5
- **EMOT**: Mean=1.54, Median=1.0, Std=0.91, Max=9
- **MF**: Mean=1.30, Median=1.0, Std=0.64, Max=5
- **MOD**: Mean=3.08, Median=3.0, Std=2.19, Max=15
- **OBJ**: Mean=5.27, Median=5.0, Std=2.88, Max=20
- **ACT**: Mean=4.95, Median=5.0, Std=2.90, Max=21
- **SET**: Mean=1.30, Median=1.0, Std=0.60, Max=5
- **SUCC**: Mean=1.05, Median=1.0, Std=0.22, Max=2
- **GF**: Mean=1.01, Median=1.0, Std=0.10, Max=2
- **FAIL**: Mean=1.06, Median=1.0, Std=0.24, Max=2

- % of dreams with >3 AGG codes: 3.63%
- % of dreams with >5 CHAR codes: 10.57%

## 4. CHAR Code Frequency Analysis

- Distinct CHAR codes: 223
- Exact N codes with >10 occurrences: 62
- Exact N codes with <3 occurrences (merge candidates): 111
- Cumulative coverage by top-50 codes: 88.83%

### Most frequent CHAR codes (Top 20)
  - 1MKA: 571
  - 1FKA: 486
  - 1MSA: 239
  - 1MOA: 173
  - 1FSA: 163
  - 2JUA: 156
  - 2JSA: 156
  - 1FWA: 152
  - 1MKT: 148
  - 1FKT: 145
  - 1ANI: 141
  - 1FMA: 134
  - 1MFA: 117
  - 1MUA: 117
  - 1IUA: 116
  - 1FUA: 98
  - 1MHA: 96
  - 2ANI: 89
  - 1FOA: 88
  - 2MOA: 86
### Least frequent CHAR codes (Sample of 10)
  - 7MFA: 1
  - 8MPA: 1
  - 2IRC: 1
  - 2FSC: 1
  - 1MRC: 1
  - 7MOA: 2
  - 8MOA: 1
  - 2FKC: 1
  - 7ANI: 1
  - 8MUA: 1

## 5. Inter-Category Co-occurrence Matrix ( P(B|A) )

Key values requested:
- P(EMOT|CHAR) = 0.5067
- P(AGG|CHAR) = 0.4443
- P(SEX|AGG) = 0.1160
- P(SUCC|GF) = 0.0500

## 6. Per-Collection Statistics

### Barb Sanders: baseline
- N dreams: 250
- Mean word count: 155.4
- Mean n_codes: 8.2
- Distinct CHAR vocabulary size: 113
- Category prevalence (%):
  - CHAR: 98.0%
  - FRI: 53.2%
  - AGG: 54.0%
  - SEX: 20.0%
  - EMOT: 60.4%
  - MF: 42.8%
  - MOD: 0.0%
  - OBJ: 0.0%
  - ACT: 0.0%
  - SET: 0.0%
  - SUCC: 6.4%
  - GF: 2.0%
  - FAIL: 4.8%

### Bea 1: a high school student
- N dreams: 171
- Mean word count: 159.7
- Mean n_codes: 10.2
- Distinct CHAR vocabulary size: 94
- Category prevalence (%):
  - CHAR: 99.4%
  - FRI: 72.5%
  - AGG: 59.6%
  - SEX: 15.8%
  - EMOT: 57.9%
  - MF: 56.7%
  - MOD: 0.0%
  - OBJ: 0.0%
  - ACT: 0.0%
  - SET: 0.0%
  - SUCC: 8.2%
  - GF: 5.8%
  - FAIL: 3.5%

### Ed: dreams of his late wife
- N dreams: 143
- Mean word count: 172.0
- Mean n_codes: 5.2
- Distinct CHAR vocabulary size: 1
- Category prevalence (%):
  - CHAR: 100.0%
  - FRI: 70.6%
  - AGG: 28.7%
  - SEX: 11.9%
  - EMOT: 75.5%
  - MF: 35.7%
  - MOD: 0.0%
  - OBJ: 0.0%
  - ACT: 0.0%
  - SET: 0.0%
  - SUCC: 0.0%
  - GF: 10.5%
  - FAIL: 0.0%

### Emma: 48 years of dreams
- N dreams: 300
- Mean word count: 69.7
- Mean n_codes: 5.2
- Distinct CHAR vocabulary size: 93
- Category prevalence (%):
  - CHAR: 94.7%
  - FRI: 61.7%
  - AGG: 23.7%
  - SEX: 6.3%
  - EMOT: 27.0%
  - MF: 31.7%
  - MOD: 0.0%
  - OBJ: 0.0%
  - ACT: 0.0%
  - SET: 0.0%
  - SUCC: 1.0%
  - GF: 3.3%
  - FAIL: 3.3%

### Hall/VdC Norms: Female
- N dreams: 490
- Mean word count: 130.1
- Mean n_codes: 20.2
- Distinct CHAR vocabulary size: 108
- Category prevalence (%):
  - CHAR: 96.9%
  - FRI: 41.2%
  - AGG: 43.5%
  - SEX: 3.5%
  - EMOT: 57.1%
  - MF: 33.1%
  - MOD: 87.6%
  - OBJ: 97.8%
  - ACT: 98.0%
  - SET: 100.0%
  - SUCC: 6.5%
  - GF: 5.7%
  - FAIL: 8.8%

### Hall/VdC Norms: Male
- N dreams: 491
- Mean word count: 118.9
- Mean n_codes: 18.4
- Distinct CHAR vocabulary size: 80
- Category prevalence (%):
  - CHAR: 93.9%
  - FRI: 38.1%
  - AGG: 47.0%
  - SEX: 11.8%
  - EMOT: 41.3%
  - MF: 36.7%
  - MOD: 79.6%
  - OBJ: 96.1%
  - ACT: 98.8%
  - SET: 100.0%
  - SUCC: 14.7%
  - GF: 6.5%
  - FAIL: 15.9%

## 7. CHAR Slot-Level & Interaction Subclass Analysis

- **CHAR Slot 1 (Count) Distribution**:
  - 1: 3755
  - 2: 1443
  - 5: 91
  - 8: 23
  - 7: 20
  - 6: 15
  - 3: 12
  - 4: 5
- **CHAR Slot 2 (Gender) Distribution**:
  - M: 2119
  - F: 1760
  - J: 674
  - I: 543
  - A: 240
  - C: 28
- **CHAR Slot 3 (Familiarity) Distribution**:
  - K: 1785
  - S: 830
  - U: 758
  - O: 507
  - N: 240
  - R: 176
  - W: 152
  - P: 144
  - M: 136
  - F: 122
  - H: 97
  - E: 92
  - D: 74
  - B: 73
  - T: 51
  - X: 41
  - Z: 27
  - A: 27
  - Y: 20
  - C: 7
  - I: 5
- **CHAR Slot 4 (Age) Distribution**:
  - A: 4321
  - T: 547
  - I: 240
  - C: 161
  - B: 67
  - Z: 28

- **AGG Subclasses (DA1-DA8) Distribution**:
  - 3: 388
  - 2: 256
  - 1: 222
  - 7: 218
  - 6: 180
  - 5: 73
  - 4: 44
  - 8: 33
- **FRI Subclasses (DF1-DF7) Distribution**:
  - 4: 418
  - 2: 412
  - 6: 270
  - 1: 193
  - 5: 167
  - 3: 130
  - 7: 68
- **SEX Subclasses (DS1-DS5) Distribution**:
  - 2: 63
  - 5: 57
  - 1: 55
  - 3: 53
  - 4: 41

## 8. Rare Class Identification

> Counted on the **whole corpus, test set included**. Descriptive only — the figures that may inform a hyperparameter are measured on the train fold alone, in [`train_stats_report.md`](train_stats_report.md).

Rare classes exported to `rare_class_targets.csv`.
Identified rare global categories:
- SUCC: 7.43% (approx 137 dreams)
- GF: 5.42% (approx 100 dreams)
- FAIL: 8.08% (approx 149 dreams)

## 9. Correlation Analysis (Word Count vs N_Codes)

- Pearson Correlation (word_count, n_codes): 0.4234


## Tokenization

In un report a parte, perche' richiede i tokenizer reali: [tokenization_report.md](tokenization_report.md), rigenerabile con `python run.py eda tokens`.
