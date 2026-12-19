# TAPT — pre-training adattivo sul silver (Sessione 12)

Generato da `python run.py tapt report` a partire da `results/tapt/`. Non modificare a mano.

Perplessita' sull'hold-out del silver (880 sogni, il 5 %, stratificato per collection e mai visto in addestramento). Ogni modello sul **proprio obiettivo**: causale per i due Gemma, span corruption (solo testo nascosto) per T5Gemma 2. **Le perplessita' del T5 non si confrontano con quelle dei Gemma**, e il suo delta non misura l'adattamento ai sogni: le sentinelle sono token mai addestrati, quindi il "prima" e' un modello che non conosce ancora il formato ([F20](../docs/findings.md)). Se il TAPT ha aiutato T5Gemma 2 lo dice l'ablazione della Sessione 14.

## Sintesi

| modello | obiettivo | prima | learning rate | epoca | dopo | delta | IC 95 % | scelta stabile | scheda |
|---|---|---|---|---|---|---|---|---|---|
| gemma3 | causale | 17,56 | 1e-4 | 2 | 12,44 | -29,1 % | [-30,5 %, -27,8 %] | 100,0 % | NVIDIA A40 |
| gemma4 | causale | 15,78 | 5e-5 | 2 | 11,34 | -28,1 % | [-29,5 %, -26,9 %] | 100,0 % | NVIDIA A40 |
| t5gemma2 | span corruption, solo testo nascosto | 124,31 | 2.5e-5 | 5 | 4,28 | -96,6 % | [-96,8 %, -96,4 %] | 99,2 % | NVIDIA A40 |

*Scelta stabile*: in quale quota dei 1.000 ricampionamenti bootstrap viene scelto lo stesso candidato (learning rate ed epoca). L'intervallo rifa' la scelta in ogni ricampionamento, quindi contiene anche l'ottimismo di aver scelto il migliore sullo stesso hold-out. Precisione NF4 con compute bfloat16, finestra 1.024 token, seme 42, LoRA r 16 / alpha 32 sul solo ramo linguistico, learning rate costante nell'addestramento. Griglia dei learning rate, uguale per i tre: 2e-4, 1e-4, 5e-5, 2.5e-5.

## Curve

Perplessita' sull'hold-out per learning rate; in grassetto il candidato scelto. Le epoche 0,25 / 0,5 / 0,75 sono misure dentro la prima epoca, candidate come le epoche intere. La perdita e' quella di addestramento del learning rate scelto, media sull'epoca (o sulla parte gia' fatta).

### gemma3

| epoca | lr 2e-4 | lr 1e-4 | lr 5e-5 | lr 2.5e-5 | perdita train (lr scelto) |
|---|---|---|---|---|---|
| 0 | 17,563 | 17,563 | 17,563 | 17,563 | — |
| 0,25 | 13,220 | 13,288 | 13,464 | 13,700 | 2,7538 |
| 0,5 | 12,928 | 12,926 | 13,100 | 13,307 | 2,7175 |
| 0,75 | 12,687 | 12,673 | 12,843 | 13,082 | 2,6999 |
| 1 | 12,608 | 12,556 | 12,699 | 12,921 | 2,6863 |
| 2 | 12,871 | **12,444** | 12,477 | 12,642 | 2,5025 |
| 3 | 13,741 | 12,891 | 12,589 | 12,647 | 2,3016 |
| 4 | 14,798 | 13,541 | 12,711 | 12,649 | 2,0733 |
| 5 | 15,670 | 14,363 | 13,102 | 12,769 | 1,8531 |

Circa 59 minuti per epoca su NVIDIA A40.

### gemma4

| epoca | lr 2e-4 | lr 1e-4 | lr 5e-5 | lr 2.5e-5 | perdita train (lr scelto) |
|---|---|---|---|---|---|
| 0 | 15,782 | 15,782 | 15,782 | 15,782 | — |
| 0,25 | 12,057 | 12,048 | 12,147 | 12,286 | 2,6780 |
| 0,5 | 11,953 | 11,926 | 11,850 | 11,985 | 2,6415 |
| 0,75 | 11,632 | 11,666 | 11,626 | 11,778 | 2,6238 |
| 1 | 12,066 | 11,466 | 11,512 | 11,658 | 2,6104 |
| 2 | 11,950 | 11,698 | **11,340** | 11,449 | 2,4551 |
| 3 | 12,808 | 11,766 | 11,504 | 11,510 | 2,3081 |
| 4 | 13,696 | 12,350 | 11,791 | 11,602 | 2,1410 |
| 5 | 14,746 | 13,160 | 12,322 | 11,760 | 1,9605 |

Circa 144 minuti per epoca su NVIDIA A40.

### t5gemma2

| epoca | lr 2e-4 | lr 1e-4 | lr 5e-5 | lr 2.5e-5 | perdita train (lr scelto) |
|---|---|---|---|---|---|
| 0 | 124,307 | 124,307 | 124,307 | 124,307 | — |
| 0,25 | 5,600 | 5,155 | 5,157 | 5,375 | 1,6039 |
| 0,5 | 5,916 | 4,950 | 4,864 | 5,030 | 1,4480 |
| 0,75 | 5,494 | 4,863 | 4,780 | 4,857 | 1,3814 |
| 1 | 6,031 | 4,859 | 4,894 | 4,882 | 1,3404 |
| 2 | 6,175 | 4,840 | 4,493 | 4,513 | 1,1803 |
| 3 | 7,596 | 5,076 | 4,425 | 4,430 | 1,1432 |
| 4 | 7,271 | 5,074 | 4,348 | 4,319 | 1,1069 |
| 5 | 7,361 | 4,863 | 4,322 | **4,285** | 1,0997 |
| 6 | — | — | 4,433 | 4,337 | 1,0774 |

Circa 74 minuti per epoca su NVIDIA A40.

## Dove risale la perplessita' dopo il minimo

Nel run del learning rate scelto, fra l'epoca scelta e l'ultima, sogno per sogno e collection per collection. Se la risalita fosse dovuta ai dati -- un sognatore molto rappresentato imparato a memoria -- sarebbe concentrata su poche collection e crescerebbe con il loro peso nel train ([F22](../docs/findings.md)).

| modello | sogni peggiorati | quota dei peggioramenti dal 10 % dei sogni peggiori | collection col minimo all'epoca... | Spearman peso nel train / risalita | risalita per quartile di lunghezza (corti → lunghi) |
|---|---|---|---|---|---|
| gemma3 | 99,2 % | 22 % | 0,25: 5, 0,5: 3, 0,75: 16, 1: 9, 2: 23, 3: 1 (di 57) | ρ = 0,06, p = 0,81 (21 collection) | +55 % / +28 % / +17 % / +9 % |
| gemma4 | 95,8 % | 24 % | 0,25: 2, 0,5: 3, 0,75: 10, 1: 13, 2: 26, 3: 3 (di 57) | ρ = 0,21, p = 0,37 (21 collection) | +39 % / +16 % / +10 % / +5 % |
| t5gemma2 | 55,6 % | 47 % | 0,5: 1, 0,75: 1, 1: 1, 2: 3, 3: 7, 4: 17, 5: 18, 6: 9 (di 57) | ρ = -0,01, p = 0,98 (21 collection) | +8 % / +2 % / +1 % / +1 % |

Spearman sulle sole collection con almeno 10 sogni nell'hold-out: sotto, la perplessita' di una collection e' troppo rumorosa per essere letta.
