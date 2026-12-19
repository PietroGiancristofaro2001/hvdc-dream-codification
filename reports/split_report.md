# Split train / dev / test

Generato da `python run.py data split`. Non modificare a mano.

Seed `42`. Stratificazione iterativa multi-etichetta (Sechidis et al., 2011) eseguita **dentro ciascuna collection**, sulle 9 categorie annotate ovunque. Le altre quattro esistono solo nelle due collection normative, quindi sono gia' determinate dalla collection.

> **Il test set e' bloccato fino alla Sessione 18.** `load_split('test')` solleva un'eccezione; per aprirlo serve un `unlock_test=True` esplicito, che resta scritto nel diff.

## Proporzioni

| fold | n | quota | attesa |
|---|---|---|---|
| train | 1199 | 64.99% | 65% |
| dev | 276 | 14.96% | 15% |
| test | 370 | 20.05% | 20% |

## Per collection

| collection | train | dev | test | quota test |
|---|---|---|---|---|
| Barb Sanders: baseline | 163 | 37 | 50 | 20.0% |
| Bea 1: a high school student | 111 | 26 | 34 | 19.9% |
| Ed: dreams of his late wife | 93 | 21 | 29 | 20.3% |
| Emma: 48 years of dreams | 195 | 44 | 61 | 20.3% |
| Hall/VdC Norms: Female | 318 | 75 | 97 | 19.8% |
| Hall/VdC Norms: Male | 319 | 73 | 99 | 20.2% |

Ogni collection presente in tutti e tre i fold: **True**

## Prevalenza per categoria

Le quattro categorie normative sono valutate solo dove sono annotate: contarle come assenti altrove le sottostimerebbe.

| categoria | corpus | train | dev | test |
|---|---|---|---|---|
| char | 96.4% | 96.3% | 96.7% | 96.2% |
| fri | 50.5% | 50.2% | 50.4% | 51.6% |
| agg | 43.0% | 42.9% | 43.1% | 43.2% |
| sex | 10.2% | 10.3% | 10.5% | 9.7% |
| emot | 50.0% | 50.0% | 50.0% | 50.0% |
| mf | 37.5% | 37.5% | 37.7% | 37.3% |
| mod | 44.4% | 43.6% | 44.9% | 46.8% |
| obj | 51.5% | 51.2% | 52.2% | 52.2% |
| act | 52.3% | 52.5% | 51.8% | 51.9% |
| set | 53.2% | 53.1% | 53.6% | 53.0% |
| succ | 7.4% | 7.5% | 7.2% | 7.3% |
| gf | 5.4% | 5.5% | 5.1% | 5.4% |
| fail | 8.1% | 8.2% | 8.0% | 7.8% |

Deviazione massima rispetto al corpus: **2.31%**

## Positivi attesi nel test

E' il denominatore di ogni intervallo di confidenza calcolato piu' avanti. Sotto 40 positivi l'intervallo e' cosi' largo che una differenza fra modelli non e' distinguibile dal rumore: va riportata come tale, non presentata come risultato.

| categoria | positivi nel test |
|---|---|
| gf | 20  **potenza bassa** |
| succ | 27  **potenza bassa** |
| fail | 29  **potenza bassa** |
| sex | 36  **potenza bassa** |
| mf | 138 |
| agg | 160 |
| mod | 173 |
| emot | 185 |
| fri | 191 |
| act | 192 |
| obj | 193 |
| set | 196 |
| char | 356 |

## Checksum

- `train.json`: `2fdcc8ccfde36fac...`
- `dev.json`: `4c1b45c47ab7c01b...`
- `test.json`: `c04d9b8bb352b238...`

Uno split rigenerato con un seed diverso cambia questi valori e rende incomparabili tutte le metriche calcolate prima, senza dare errore da nessuna parte. `verifica_lock()` lo trasforma in un fallimento rumoroso.
