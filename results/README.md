# results/ — output leggibili da programma

Tutto qui dentro è **rigenerabile** con `python run.py`, tranne
`baseline/raw_batches/` (gli output originali di Claude, non riproducibili).
Gli output destinati alla lettura umana — markdown e figure — stanno in `reports/`.

## Una cartella per modello

Ogni sistema dell'ablation study ha la propria cartella, con gli **stessi identici
nomi di file**. Confrontare N modelli è quindi un ciclo sui nomi, senza casi speciali:

```
results/<modello>/
├── predictions.csv          predizioni HVdC, una riga per sogno
├── metrics_summary.json     numeri aggregati — la tabella della tesi
└── metrics_per_dream.csv    dettaglio per sogno — per l'error analysis
```

| Cartella | Modello |
|---|---|
| `baseline/` | Claude Sonnet few-shot |
| `t5gemma2_v1/` | T5Gemma 2, fine-tuned su gold |
| `t5gemma2_v2/` | T5Gemma 2, + self-training sui silver |
| `qwen_v1/` | Qwen3.5 9B, fine-tuned su gold |
| `qwen_v2/` | Qwen3.5 9B, + self-training sui silver |

I nomi delle cartelle sono definiti in `hvdc/config.py` (`MODELS`) e i percorsi si
ottengono con le funzioni di `hvdc/paths.py`:

```python
from hvdc.paths import model_predictions, model_metrics_summary
model_metrics_summary("qwen_v2")   # -> results/qwen_v2/metrics_summary.json
```

## Le altre cartelle

- `eda/` — sottoprodotti dell'analisi esplorativa (es. `rare_class_targets.csv`).
- `final/` — `ablation_table.csv`, i cinque modelli affiancati: il risultato principale
  della tesi.
- `baseline/raw_batches/` — i 37 JSON prodotti da Claude, **immutabili**. Formati e
  sintassi non sono uniformi fra i batch: `hvdc/baseline/format.py` li normalizza.

## Stato

Al momento è popolata solo `baseline/`, e con i valori della prima valutazione.
`metrics_summary.json` non esiste ancora per nessun modello: verrà introdotto con la
revisione delle metriche, che ne definisce il contenuto.
