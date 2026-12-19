"""Percorsi del progetto.

Unico posto in cui compaiono percorsi su disco. Tutto e' derivato da questo file,
quindi il progetto e' portabile: funziona identico su Windows, macOS, Colab e Legion senza
modifiche, purche' l'albero delle cartelle resti quello descritto nel README.
"""

from pathlib import Path

from hvdc.config import MODELS

ROOT = Path(__file__).resolve().parents[1]

# --- dati -------------------------------------------------------------------
DATA = ROOT / "data"
DATA_RAW = DATA / "raw"                 # INPUT IMMUTABILE: mai riscritto dal codice
DATA_INTERIM = DATA / "interim"         # json per-collection, rigenerabili
DATA_PROCESSED = DATA / "processed"     # corpora consolidati, rigenerabili

GOLD_XML = DATA_RAW / "dreambank_coded.xml"
SILVER_XML = DATA_RAW / "dreambank_uncoded.xml"

GOLD_INTERIM = DATA_INTERIM / "gold"
SILVER_INTERIM = DATA_INTERIM / "silver"

GOLD_CSV = DATA_PROCESSED / "gold_corpus.csv"
SILVER_CSV = DATA_PROCESSED / "silver_corpus.csv"
EMPTY_DREAMS_LOG = DATA_PROCESSED / "empty_dreams_removed.txt"

#: silver al netto dei sogni che compaiono anche nel gold. E' l'unico artefatto
#: silver che le fasi a valle devono leggere: SILVER_CSV contiene il test set.
SILVER_CLEAN_CSV = DATA_PROCESSED / "silver_clean.csv"
SILVER_DEDUP_LOG = DATA_PROCESSED / "silver_dedup_removed.txt"

# --- split ------------------------------------------------------------------
#: train/dev/test, congelati alla Sessione 10. Contengono solo dream_id: il
#: testo resta nel corpus, cosi' esiste una sola fonte di verita' per i dati.
SPLITS = DATA / "splits"
SPLITS_LOCK = SPLITS / "SPLITS_LOCK.json"


def SPLIT_FILE(nome: str):
    if nome not in ("train", "dev", "test"):
        raise ValueError(f"split sconosciuto: {nome!r}")
    return SPLITS / f"{nome}.json"

# --- output macchina --------------------------------------------------------
RESULTS = ROOT / "results"

RESULTS_EDA = RESULTS / "eda"
#: classi rare contate sul corpus INTERO, test compreso. Serve a descrivere il
#: corpus nell'EDA e a nient'altro: non usarlo per tarare alcunche'.
RARE_CLASS_TARGETS = RESULTS_EDA / "rare_class_targets.csv"
TOKENIZATION_STATS = RESULTS_EDA / "tokenization_stats.json"

#: le stesse quantita' misurate sul solo fold di train. Sono queste che possono
#: entrare in un iperparametro (Sessione 11).
TRAIN_RARE_CLASS_TARGETS = RESULTS_EDA / "train_rare_class_targets.csv"
TRAIN_STATS = RESULTS_EDA / "train_stats.json"

# --- pre-training adattivo al compito (Sessione 12) -------------------------
#: il sottoinsieme di silver tenuto fuori dal TAPT e usato per la perplessita'.
#: Bloccato con un checksum: se cambiasse fra il "prima" e il "dopo", il
#: confronto perderebbe senso senza che nulla segnali l'errore.
TAPT = DATA_PROCESSED / "tapt"
TAPT_HOLDOUT = TAPT / "holdout.json"
TAPT_TRAIN = TAPT / "train.json"
TAPT_LOCK = TAPT / "TAPT_LOCK.json"

#: pesi e adapter. Fuori dal versionamento (.gitignore): un checkpoint non e'
#: una sorgente, e si rigenera dallo script che l'ha prodotto.
CHECKPOINTS = ROOT / "checkpoints"

RESULTS_TAPT = RESULTS / "tapt"
TAPT_PERPLEXITY = RESULTS_TAPT / "perplexity.json"

RESULTS_FINAL = RESULTS / "final"
ABLATION_TABLE = RESULTS_FINAL / "ablation_table.csv"

# --- output umano -----------------------------------------------------------
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES_EDA = FIGURES / "eda"
EDA_REPORT = REPORTS / "eda_report.md"
SPLIT_REPORT = REPORTS / "split_report.md"
TOKENIZATION_REPORT = REPORTS / "tokenization_report.md"
TRAIN_STATS_REPORT = REPORTS / "train_stats_report.md"
TAPT_REPORT = REPORTS / "tapt_report.md"


# --- risultati per modello --------------------------------------------------
# Ogni modello dell'ablation study ha una propria cartella sotto results/, con
# gli stessi identici nomi di file: confrontare N modelli e' un ciclo sui nomi,
# senza casi speciali per la baseline.
#
#   results/<modello>/predictions.csv          predizioni sul test set
#   results/<modello>/metrics_summary.json     numeri aggregati (tabella di tesi)
#   results/<modello>/metrics_per_dream.csv    dettaglio per sogno (error analysis)

def model_dir(model: str) -> Path:
    _check(model)
    return RESULTS / model


def model_predictions(model: str) -> Path:
    return model_dir(model) / "predictions.csv"


def model_metrics_summary(model: str) -> Path:
    return model_dir(model) / "metrics_summary.json"


def model_metrics_per_dream(model: str) -> Path:
    return model_dir(model) / "metrics_per_dream.csv"


def model_report(model: str) -> Path:
    _check(model)
    return REPORTS / f"{model}_report.md"


def model_figures(model: str) -> Path:
    _check(model)
    return FIGURES / model


def _check(model: str) -> None:
    if model not in MODELS:
        raise ValueError(f"modello sconosciuto: {model!r}. Attesi: {MODELS}")


#: output grezzi della baseline Claude (immutabili, non rigenerabili dal codice)
BASELINE_RAW_BATCHES = RESULTS / "baseline" / "raw_batches"

# --- altro ------------------------------------------------------------------
DOCS = ROOT / "docs"
SKILLS = ROOT / "skills"

#: directory che il codice puo' creare al volo se mancanti
_WRITABLE_DIRS = (
    DATA_INTERIM, GOLD_INTERIM, SILVER_INTERIM, DATA_PROCESSED, SPLITS,
    TAPT, RESULTS_TAPT,
    RESULTS, RESULTS_EDA, RESULTS_FINAL,
    REPORTS, FIGURES, FIGURES_EDA,
)


def ensure_dirs() -> None:
    """Crea le directory di output mancanti. Non tocca mai data/raw."""
    for d in _WRITABLE_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        (RESULTS / m).mkdir(parents=True, exist_ok=True)
