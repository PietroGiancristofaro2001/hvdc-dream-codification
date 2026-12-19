# Legacy baseline evaluation

Residuo della **prima** pipeline di valutazione della baseline, il cui codice
(`normalizer.py`, `parser.py`, `metrics.py`, `pipeline.py`) è andato perduto: sopravvivono
solo gli output. I file qui dentro non sono risultati validi — sono un riferimento storico.

## Perché quei numeri non si usano

**1. Due batch erano corrotti.** Nei batch 003 e 007 Claude aveva incapsulato la risposta in
un oggetto invece che in una lista. La pipeline iterava sulle chiavi del dizionario, così
`batch_id`, `n_dreams`, `excluded_categories` e `dreams` sono finiti nell'output **come se
fossero sogni**, con tutti i codici vuoti. I 100 sogni di quei due batch si sono ridotti a 9:
**91 sogni persi in silenzio**, su 1.854 totali.

Di conseguenza tutte le metriche qui sotto sono calcolate su 1.763 sogni, non 1.854.

Questo corregge anche una conclusione della documentazione: i batch 003 e 007 non andavano a
zero per *format drift del modello* — il loro output grezzo è pulito — ma per questo bug.
Solo il batch 011 ha un problema reale (spazi dentro i codici).

**2. Formato canonico diverso.** La vecchia pipeline normalizzava gold e predizioni in una
forma diversa da quella del corpus attuale:

| | Gold attuale | Vecchia pipeline |
|---|---|---|
| FRI | `1>\|D\|1MKA` | `D>F1>1MKA` |
| EMOT | `AP\|D` | `AP,D` |

Entrambe corrette e internamente coerenti, ma i valori non sono confrontabili con quelli
prodotti oggi senza una conversione.

**3. Definizione di Macro F1 ignota.** Non sappiamo se aggregasse per sogno o per corpus —
una differenza che sugli stessi dati vale più del doppio (0.63 contro 0.28).

## Cosa c'è

| File | Contenuto |
|---|---|
| `cleaning_impact.csv` | Confronto raw contro cleaned, con delta per ogni metrica. È la fonte numerica dei quattro *diagnostic findings* citati nella documentazione |
| `metrics_spec.txt` | L'elenco completo delle metriche che la vecchia pipeline produceva, ricavato dalle intestazioni dei CSV. È la **specifica** per la riscrittura |
| `folder_structure.md` | Com'era organizzato il lavoro originale, incluso il ruolo dei quattro moduli perduti |

## Cosa conferma

Anche con i suoi difetti, la vecchia valutazione conferma con numeri le intuizioni della
documentazione:

- **CHAR**: F1 esatta 0.360 contro strutturale **0.744** — l'exact match sottostima di oltre
  il doppio, quindi la sub-metrica strutturale è la misura corretta per i personaggi.
- **EMOT**: da 0.144 raw a **0.284** cleaned. Il "+14 punti" della prima diagnosi, verificato.
- **SEX strutturale**: da 0.058 a **0.304** con la sola pulizia del formato.
- **MOD, OBJ, SET**: delta esattamente **zero**. La pulizia non li toccava, coerente con il
  fatto che il normalizzatore li lasciava passare inalterati.

## Cosa non è stato conservato

Le metriche per-sogno e per-batch (oltre 9 MB) e i quattro grafici: calcolati sui dati
corrotti descritti sopra e con definizioni di metrica sconosciute, quindi non utilizzabili
nemmeno come riferimento di regressione. Verranno rigenerati dalla pipeline nuova.

Gli input esatti dati a Claude sono invece conservati, in
`results/baseline/input_batches/` (non pubblicati: contengono il testo dei sogni): sono ciò che
rende l'esperimento riproducibile.
