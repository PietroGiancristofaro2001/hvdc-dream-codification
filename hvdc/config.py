"""Costanti e scelte metodologiche del progetto.

Tutto cio' che e' un *parametro* della tesi vive qui, non sparso nel codice:
serve perche' questi valori vanno citati e giustificati nell'elaborato.
"""

# --- categorie HVdC ---------------------------------------------------------
#: le 13 categorie, nell'ordine canonico usato ovunque (parsing, csv, report)
CATEGORIES = [
    "char", "fri", "agg", "sex", "emot", "mf",
    "mod", "obj", "act", "set",
    "succ", "gf", "fail",
]

#: annotate solo nelle collection norms-f / norms-m (i sogni "13-cat")
CATEGORIES_13_ONLY = ["mod", "obj", "act", "set"]

#: annotate in tutti i sogni del gold corpus
CATEGORIES_9 = [c for c in CATEGORIES if c not in CATEGORIES_13_ONLY]

#: categorie con struttura interna [initiator]|[subclass]|[recipient]
INTERACTION_CATEGORIES = ["agg", "fri", "sex"]

# --- collection -------------------------------------------------------------
#: le 6 collection del gold corpus
GOLD_COLLECTIONS = ["b-baseline", "bea1", "ed", "emma", "norms-f", "norms-m"]

#: collection annotate per tutte e 13 le categorie
COLLECTIONS_13_CAT = ["norms-f", "norms-m"]

# --- modelli dell'ablation study --------------------------------------------
#: i sistemi da confrontare (Task 6). L'ordine e' quello della tabella di tesi.
#:
#: Tre modelli addestrati, ognuno con due ruoli nell'analisi:
#: - t5gemma2  encoder-decoder, ~7B totali (4B encoder + 4B decoder)
#: - gemma3    il decoder-only da cui T5Gemma 2 e' stato adattato: stesso genitore,
#:             stesso tokenizer, stessi dati di pre-training. Isola l'architettura
#: - gemma4    il miglior modello piccolo disponibile: risponde alla RQ1
MODELS = [
    "baseline",
    "t5gemma2_v1", "t5gemma2_v2",
    "gemma3_v1", "gemma3_v2",
    "gemma4_v1", "gemma4_v2",
]

#: etichette leggibili, per report e grafici
MODEL_LABELS = {
    "baseline": "Claude Sonnet 4.6 few-shot",
    "t5gemma2_v1": "T5Gemma 2 4B-4B v1 (gold)",
    "t5gemma2_v2": "T5Gemma 2 4B-4B v2 (+ self-training)",
    "gemma3_v1": "Gemma 3 4B v1 (gold)",
    "gemma3_v2": "Gemma 3 4B v2 (+ self-training)",
    "gemma4_v1": "Gemma 4 12B v1 (gold)",
    "gemma4_v2": "Gemma 4 12B v2 (+ self-training)",
}

#: identificativi HuggingFace con la revisione esatta, verificati sull'API il
#: 2026-09-07 (Sessione 8). La revisione va passata a `from_pretrained`: senza,
#: un aggiornamento del repo a monte cambia i pesi sotto i piedi e i numeri
#: della tesi non sono piu' riproducibili.
#:
#: Attenzione al naming, che cambia tra le due generazioni: Gemma 3 usa
#: "gemma-3-4b-pt" (b minuscola, suffisso -pt per il pre-addestrato), Gemma 4
#: usa "gemma-4-12B" (B maiuscola, nessun suffisso; il -it e' l'istruito).
HF_MODELS = {
    "t5gemma2": "google/t5gemma-2-4b-4b",
    "gemma3": "google/gemma-3-4b-pt",
    "gemma4": "google/gemma-4-12B",
}

#: revisione (commit sha) fissata per ogni repo
HF_REVISIONS = {
    "t5gemma2": "487d4acf21a4d70c70bf534265b5263c9424979e",
    "gemma3": "cc012e0a6d0787b4adcc0fa2c4da74402494554d",
    "gemma4": "023679ed352de9bb66cc873c9009ce3482585c08",
}

#: parametri totali misurati dall'indice safetensors, non dedotti dal nome.
#: t5gemma2 e' 8,85 G e non i ~7 G che il nome "4b-4b" suggerisce: encoder e
#: decoder non esauriscono il conteggio.
HF_PARAMS = {
    "t5gemma2": 8_851_108_720,
    "gemma3": 4_300_079_472,
    "gemma4": 11_959_730_224,
}

#: peso dei soli .safetensors da scaricare, in GiB
HF_WEIGHTS_GIB = {"t5gemma2": 13.99, "gemma3": 8.01, "gemma4": 22.28}

#: due repo su tre sono ad accesso condizionato con approvazione manuale: vanno
#: richiesti su huggingface.co con anticipo, non il giorno del noleggio GPU.
HF_GATED = {"t5gemma2": True, "gemma3": True, "gemma4": False}

#: precisione dei pesi base in addestramento. Deve essere identica per tutti i
#: modelli confrontati, altrimenti diventa una variabile confondente.
#:
#: nf4 e non int8, deciso nella Sessione 8 sulla base di una misura. LLM.int8
#: di bitsandbytes calcola in fp16 per costruzione e non espone un compute
#: dtype; le attivazioni di Gemma 3 in fp16 traboccano e i logit escono NaN.
#: Il greedy non lo segnala: produce output ben formati a partire da niente.
#: nf4 quantizza a 4 bit ma lascia il calcolo in bfloat16, e per giunta occupa
#: MENO memoria dell'int8 (3,02 GiB contro 4,67 su Gemma 3 4B): sotto ogni
#: profilo l'int8 e' dominato. Vedi F13.
BASE_PRECISION = "nf4"

#: dtype di calcolo. I Gemma sono addestrati in bfloat16 e in float16 si
#: rompono: non e' una preferenza, e' un requisito del modello.
COMPUTE_DTYPE = "bfloat16"

# --- lunghezze di sequenza --------------------------------------------------
#
# Misurate nella Sessione 9 sui tokenizer reali, non stimate: vedi
# reports/tokenization_report.md e results/eda/tokenization_stats.json.
#
# Criterio: NESSUN TRONCAMENTO SUL GOLD. Un sogno troncato in ingresso fa
# produrre codici per contenuto mai visto; un bersaglio troncato in uscita
# insegna al modello a fermarsi a meta'. Nessuno dei due si vede durante il
# training, e a valle il danno non e' piu' attribuibile.
#
# I tre modelli condividono lo stesso tokenizer -- verificato confrontando gli
# id, non dedotto -- quindi un solo valore vale per tutti e tre e non c'e' una
# variabile in piu' nel confronto.

#: 1024. Massimo osservato sul gold: 684 token, prompt incluso -- quindi sul
#: gold la finestra non e' vincolante e 768 basterebbe. Il valore lo decide il
#: silver: la stessa finestra governa il pre-training (Sessione 12), e a 768 ne
#: resterebbe troncato il 2,52% concentrato sui sognatori prolissi (39% dei
#: sogni di Melvin, 25% di Alta), cioe' proprio quelli il cui stile il TAPT
#: dovrebbe assorbire. A 1024 il silver troncato e' lo 0,99%.
#:
#: Non costa: con padding dinamico raggruppato per lunghezza si paga la
#: lunghezza vera degli esempi, non il tetto. Sul gold, dove nessun sogno
#: supera 768, alzare la finestra non cambia una sola operazione.
MAX_INPUT_TOKENS = 1024

#: 384. Massimo osservato sul gold: 263 token. Sui sogni a 13 categorie la
#: media e' 114 contro i 67 di quelli a 9: le quattro categorie in piu' quasi
#: raddoppiano il bersaglio.
MAX_OUTPUT_TOKENS = 384

#: massimo di codici per categoria ammesso dallo schema del decoding vincolato.
#: Misurato sul **solo fold di train** alla Sessione 11 -- massimo osservato 18
#: (`obj`) -- e moltiplicato per il margine fissato in anticipo in
#: `hvdc/data/train_stats.py`. Il valore precedente, 24, veniva dal corpus
#: intero, test compreso.
#:
#: Il margine non e' prudenza generica: il tetto serve solo a rendere finito il
#: linguaggio del decoder, quindi allargarlo non costa nulla di misurabile,
#: mentre stringerlo troppo rende irraggiungibile la risposta giusta (F3). Con
#: una perdita asimmetrica cosi' il massimo campionario e' lo stimatore
#: sbagliato. Verifica sul dev, che non ha concorso alla scelta: massimo 17.
MAX_CODICI = 36

#: quota di silver troncata alla finestra scelta. Deciso alla Sessione 12: il
#: costo quadratico dell'attenzione si paga sul tetto solo con padding fisso,
#: e con padding dinamico raggruppato per lunghezza decade. La finestra e'
#: quindi 1024 e identica per i tre modelli.
SILVER_TRUNCATION_AT_MAX_INPUT = 0.0099

# --- riproducibilita' -------------------------------------------------------
SEED = 42
