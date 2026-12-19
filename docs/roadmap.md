# Roadmap

Work plan for the thesis, from the first line of parsing to the last of writing.
**23 sessions: 1–17 and 19 done**; 18, 20 and 21 one step short each, 22–23 (writing) not
started. Appendix A short of the real case with the final model; Oniria (Appendix B) released
on 2026-12-14. Session 18 under way: test opened on 2026-11-09, main evaluation done
([`final_test.md`](../reports/final_test.md), [F38](findings.md)). XAI on test done on 2026-11-20
([`xai_report_test.md`](../reports/xai_report_test.md)), NAOPC on every preregistered dream with at least one code.
Session 19 done on 2026-12-14 ([`silver_intrinseca.md`](../reports/silver_intrinseca.md)). Gemma 4's
AttnLRP recomputed on dev and on four test seeds; seed 42 on test, whose NAOPC needs 27 dreams' bounds
recomputed, and the test XAI report relaunched on 2026-12-18 ([F40](findings.md)).

**How to read it.** Sessions are ordered by dependency — a session cannot start until
everything above it is done, except where marked as parallelizable. Each states its goal, its
output, and an effort estimate. Estimates are **rough and unverified**; the GPU ones matter
most, because they decide what fits.

**Two rules fixed in advance**, so that later decisions are not made under the pressure of
sunk cost:

- After **Session 14**, the measured gap between the two architectures decides whether
  cross-validation is worth its cost.
- After **Session 16**, the pilot decides whether self-training continues. A negative result
  is reportable and was anticipated.

Methodology and rationale: [`knowledge_base.md`](knowledge_base.md).

---

## ✅ Phase 0 — Foundations (done)

### Session 1 — Corpus construction and audit ✅
**Output:** `data/processed/gold_corpus.csv` (1,845 dreams), `silver_corpus.csv` (19,431).

- [x] Parse the DreamBank XML into a canonical per-collection JSON, then a consolidated CSV
- [x] Normalize codes at parse time; record `is_9_category_only` per dream
- [x] Remove empty reports, logging every removal to `data/processed/empty_dreams_removed.txt`
- [x] Flag duplicate texts across collections without deduplicating them
- [x] **Independently validated**: the parse yields exactly the 1,845 rows of the reference
      `dreambank_parsed.csv`, a file we did not produce

### Session 2 — Exploratory analysis ✅
**Output:** [`reports/eda_report.md`](../reports/eda_report.md), `results/eda/rare_class_targets.csv`,
4 figures.

- [x] Corpus statistics, category prevalence, codes per dream, character-code frequency
- [x] Inter-category co-occurrence, per-collection statistics, slot and subclass distributions
- [x] Rare-class identification
- [x] **Tokenization analysis** — done in [Session 9](#session-9--tokenization-analysis)

### Session 3 — Project restructuring ✅
*Not in the original plan; became necessary once training on Colab came into view.*
**Output:** the `hvdc` package, `run.py`, git history.

- [x] Reorganize into an installable package by pipeline phase; single CLI entry point
- [x] Centralize every path in `hvdc/paths.py` — no absolute paths, works unchanged on Colab
- [x] Separate immutable inputs from regenerable artefacts; one directory per model under
      `results/`
- [x] Initialize git; move the project out of OneDrive, which was syncing the repository
      internals
- [x] Recover the baseline inputs and the legacy evaluation material from Drive

### Session 4 — HVdC code grammar ✅
*Not in the original plan; three different notations were circulating and had already caused
bugs.*
**Output:** [`code_syntax.md`](code_syntax.md), `hvdc/eval/codes.py`.

- [x] Derive the grammar from the data rather than from the manual; **parses 25,017 gold codes
      out of 25,017**
- [x] Document that animal and creature codes do not decompose into slots, that field counts
      vary within a category, and that three constructs the manual describes never occur
- [x] Map the three notations: manual, DreamBank export, baseline output

### Session 5 — Evaluation framework ✅
**Output:** `hvdc/eval/`, `tests/`, `metrics_summary.json` per model.

- [x] Corpus-level Macro F1 as the primary metric, with the definition stated formally
- [x] Multiset semantics; categories scored only where annotated
- [x] Exact match, per-category and per-collection breakdowns, per-scope breakdown
- [x] Structural sub-metrics per component; partial credit via optimal matching, deterministic
- [x] HVdC Consistency Score; grammar-conformity rate
- [x] Model-agnostic reporting, identical file names per model, so the ablation is a loop
- [x] 75 tests, including the invariant that every gold code parses

### Session 6 — Baseline ✅
**Output:** [`reports/baseline_report.md`](../reports/baseline_report.md),
[`baseline_audit.md`](../reports/baseline_audit.md),
[`baseline_documentation.md`](baseline_documentation.md).

- [x] Audit data, code, skill and documentation against reality
- [x] Rewrite the normalizer as a grammar-driven parser; conformity from about 40 % to 94.8 %
- [x] Report normalization coverage, and validate predicted `dream_id`s — which surfaced nine
      fabricated dreams that an inner join had been hiding
- [x] Publish raw-versus-normalized metrics, and **decompose the gain by transformation**: 73 %
      is bijective format rewriting, and only 1.6 % involves a genuine judgment by the parser
- [x] Correct the documentation: few-shot not zero-shot, the lost four-module pipeline, two
      metrics that were never implemented, the dream count

---

## Phase A — Prerequisites and de-risking

Nothing downstream is safe until these three are done. Two of them exist to fail early rather
than late.

### Session 7 — Silver/gold deduplication ✅
**Why now.** Every one of the 1,845 gold dreams is also in the silver export. Left as is, the
models would be pre-trained on the text of their own test set, and later pseudo-label dreams
they had memorized. This blocks Phase C, not just the self-training.
**Output:** `data/processed/silver_clean.csv` (17,585 dreams), `silver_dedup_removed.txt`,
`hvdc/data/dedup.py`, 12 tests.

- [x] Match silver against gold on normalized text, not on `dream_id` — a join on identifiers
      succeeds for five collections and silently loses the 250 `Barb Sanders` dreams ([F10](findings.md))
- [x] Report the counts: 1,845 of 1,845 gold dreams found and removed, 17,585 genuinely
      unannotated remain
- [x] Check for near-duplicates inside silver itself — **exactly one**, and no fuzzy matching
      was needed: a comparison key that ignores whitespace as well as case and punctuation
      reaches 1,845/1,845 while staying an exact match, so no similarity threshold enters the
      method
- [x] Make `silver_clean` the only silver artefact read downstream, the EDA included —
      `silver_corpus.csv` is now only the input that produces it. Regenerating the EDA changed
      the silver block alone (19,431 → 17,585 dreams, 60 → 57 collections) and surfaced
      [F11](findings.md): deduplication removes all normative text
- [x] Add a test asserting the intersection with gold is empty

### Session 8 — Model availability and constrained-decoding spike ✅
**Why now.** Constrained decoding underpins one of the three stated contributions, and
Outlines must hook into 8-bit quantized models — one of which is encoder-decoder, the
architecture such libraries support least well. Discovering a failure after six models have
been trained leaves no time to react. Discovering it now leaves the whole project.
**Output:** `reports/feasibility_spike.md`.
**Effort:** half a day, mostly downloads.

**Output:** [`reports/feasibility_spike.md`](../reports/feasibility_spike.md),
`hvdc/spike/`, revisions and precision fixed in `hvdc/config.py`. All three models green,
measured in one environment. Run free on Kaggle; no GPU was rented.

- [x] Three models confirmed with exact revision hashes. Two corrections: `gemma-4-12b-pt`
      **does not exist** (the naming convention changes between generations; it is
      `gemma-4-12B`), and T5Gemma 2 4B-4B is **8.85 G parameters**, not the ~7 G the name
      suggests. Gemma 4 is apache-2.0 and ungated, the other two are gated Gemma licence
- [x] `T5Gemma2ForConditionalGeneration` loads and trains under PEFT — the path with no
      Unsloth fallback works, via `AutoModelForSeq2SeqLM`
- [x] VRAM measured for all three. **Training peaks: 5.54 / 7.06 / 10.92 GiB** for Gemma 3,
      T5Gemma 2 and Gemma 4. The 12 B fits a 14.6 GiB T4, so the 24 GiB card has ample room
- [x] Constrained generation on 5 dreams with no training, both architectures: valid JSON.
      But a plain JSON schema does **not** terminate ([F12](findings.md)); a bounded schema
      does, 5/5
- [x] Latency overhead measured: **1.44x per generated token** ([F12](findings.md))
- [x] Throughput measured, with a caveat: 1.43 / 2.28 / 4.48 s per step at batch 1 **on a T4
      with emulated bf16**. Usable as a relative ordering, not as a duration estimate for the
      Ada card. The effort figures below Session 12 are therefore left as estimates
- [x] Constrained decoding did not fail, so no fallback was needed. `outlines` does refuse
      hand-written regexes containing literal braces, on all three tokenizers: constraints go
      through the pydantic schema ([F12](findings.md))
- [x] **Not planned, and the session's most consequential result:** `LLM.int8` computes in
      fp16 and Gemma 3 emits NaN logits under it, silently ([F13](findings.md)). Base precision
      moves to **NF4 with bf16 compute**, which uses *less* memory and works
- [x] **Not planned:** LoRA by module name lands on the vision tower, in different proportions
      per model — 25.4 %, 14.5 %, 0 % ([F14](findings.md)). Must be restricted at Session 13,
      or RQ2 compares different effective capacities
- [x] Version floor found: `transformers>=5.10`, below which `gemma4_unified` is unknown

### Session 9 — Tokenization analysis ✅
**Why now.** Sizing the context window wrongly silently truncates dreams throughout training.
Completes the one item left over from Session 2.
**Output:** section appended to `reports/eda_report.md`.
**Effort:** 1–2 h, CPU.

**Output:** [`reports/tokenization_report.md`](../reports/tokenization_report.md),
`results/eda/tokenization_stats.json`, lengths fixed in `hvdc/config.py`.

- [x] Input length distributions on gold and clean silver. Gold: median 159 tokens, p99 451,
      **max 684**, prompt included. Silver: median 169, p99 1018, max 2630
- [x] Output length of the target JSON: median 87, max 263 — but **67 tokens for 9-category
      dreams against 114 for 13-category ones** ([F16](findings.md))
- [x] Exceedance measured for seven candidate lengths, on input and output, gold and silver
- [x] Input:output ratio **1.91:1**
- [x] `MAX_INPUT_TOKENS = 768` and `MAX_OUTPUT_TOKENS = 384` in `hvdc/config.py`, chosen as the
      smallest candidates that truncate **no gold dream**. Not a percentile: truncation puts
      the correct answer out of reach, the same reasoning as the list cap in Session 8. Two
      tests enforce it against the measured figures.
      **Superato alla Sessione 12**: la regola d'ingresso ha una seconda condizione — al piu'
      l'1 % del silver — e il valore e' ora **1024** ([F19](findings.md)). L'uscita resta 384.
      I massimi osservati sono anche cambiati, perche' erano misurati su un prompt provvisorio:
      col formato congelato della Sessione 13 il massimo gold in ingresso e' 669, non 684
- [x] **Not planned:** the three models share one tokenizer *exactly* — same ids, verified
      rather than inferred ([F15](findings.md)). One `max_length` covers all three, and the
      analysis needed running once instead of three times
- [x] 2.52 % of silver is truncated at 768, against 0.99 % at 1024, with the decision on
      widening left to Session 12, where the cost is paid. **Resolved there, and against the
      reading recorded here**: a cut dream does stay valid text, but the 2.52 % is not spread
      evenly — it is concentrated on the most verbose dreamers ([F19](findings.md)). The
      window moved to 1024 and the rule gained a second condition

---

## Phase B — Data preparation

### Session 10 — Stratified split ✅
**Output:** `data/splits/{train,dev,test}.json` + `SPLITS_LOCK.json`,
[`reports/split_report.md`](../reports/split_report.md), `hvdc/data/split.py`.

- [x] Iterative multi-label stratification (Sechidis et al., 2011), implemented in-repo rather
      than pulled from an unmaintained dependency. **1199 / 276 / 370**, i.e. 64.99 / 14.96 /
      20.05 %, seeded from `config.SEED`
- [x] Stratified **within each collection**, which makes the collection proportions exact by
      construction instead of trading one objective against another. On the 9 categories
      annotated everywhere: the other four exist only in the two normative collections, so they
      are already determined by the collection
- [x] Every collection present in all three folds, between 19.8 % and 20.3 % in test
- [x] Per-category prevalence per fold reported; **maximum deviation from the corpus 2.31 %**
- [x] Positives per category in test recorded. Four are below 40 and flagged as low-power:
      `gf` 20, `succ` 27, `fail` 29, `sex` 36 — differences there will not be separable from
      noise, and must be reported as such
- [x] **Test set locked, and enforced rather than agreed:** `load_split("test")` raises, and
      opening it takes an explicit `unlock_test=True` that stays in the diff. `SPLITS_LOCK.json`
      holds the SHA-256 of each file, so a split silently regenerated with another seed becomes
      a loud failure instead of a quiet incomparability
- [x] Verified reproducible: rerunning produces byte-identical files. 13 tests

### Session 11 — Train-fold statistics ✅ (augmentation deferred to Session 14)
**Output:** [`reports/train_stats_report.md`](../reports/train_stats_report.md),
`results/eda/train_{rare_class_targets.csv,stats.json}`, `hvdc/data/train_stats.py`,
`MAX_CODICI` in `hvdc/config.py`, 8 tests.

- [x] Recompute the rare-class targets on the **train fold only**. The corpus-level figures
      were wrong in both directions: SUCC 137 → **90**, GF 100 → **66**, FAIL 149 → **98**,
      and the four normative categories had been divided by 1,845 rather than by the 637 dreams
      where they are actually annotated
- [x] Recompute the **list cap** on the train fold. The old value of 24 came from the corpus,
      test set included; the train maximum is 18 (`obj`). The cap is now `18 × 2 = 36`, with the
      factor fixed in advance and verified — not chosen — against dev: 0 dreams truncated
      ([F18](findings.md))
- [x] `hvdc/spike/schema.py` no longer keeps its own copy of the cap; `hvdc/config.py` is the
      single definition
- [x] The corpus-level `rare_class_targets.csv` stays, marked in the EDA report as descriptive
      only

> **Paraphrase generation deferred to Session 14**, where the augmentation decision is taken
> with per-category dev F1 in hand. The reason is measured, not preferential: `gf` has **14
> positives in dev** and 20 in test ([F17](findings.md)), so a plausible augmentation gain of
> one to three F1 points on the rare classes cannot be separated from noise — we would be
> paying for an effect we could not read. There is a substantive risk as well: `gf`, `succ` and
> `fail` depend on the *outcome* of the narrative, and a paraphrase instructed to vary the
> setting can move the outcome while the labels are copied verbatim, producing mislabelled
> examples in exactly the categories it was meant to strengthen — [F3](findings.md) again.
> The constraints below carry over unchanged when it is taken up.
>
> **Not taken up: no augmentation, decided 2026-10-28** at the
> [Session 14 decision point](#-decision-point--targeted-augmentation). The list stays as the
> constraints any later augmentation would have to meet.

- Paraphrase with the explicit constraint: vary setting and peripheral detail, keep the
      people, the actions and the direction of the interaction unchanged
- Copy labels verbatim — the text is paraphrased, the codes are not re-derived
- Validate every augmented example with the grammar in `hvdc/eval/codes.py` plus the
      dependency rule
- Report class counts before and after
- Keep the augmented examples traceable to their source dream, so the effect of
      augmentation can be ablated later

> **Never outside train.** Paraphrases are not independent observations; in dev or test they
> would leak training material and produce confidence intervals narrower than the evidence
> supports.

---

## Phase C — Domain adaptation

Independent of Phase B — can run in parallel with Sessions 10 and 11.

### Session 12 — Task-adaptive pre-training ✅ (chiusa il 2026-10-25, griglia dei learning rate compresa)
**Output:** `hvdc/tapt/`, `data/processed/tapt/` con `TAPT_LOCK.json`, i tre adapter fusi in
`checkpoints/<modello>_tapt/merged/` sul cluster, `results/tapt/` (misure e storie per sogno),
[`reports/tapt_report.md`](../reports/tapt_report.md) (`python run.py tapt report`). Chiusa il
2026-10-22.
**Effort:** stime della Sessione 8 lasciate cadere; si misura la prima epoca di Gemma 3 e si
ricalibra prima di lanciare Gemma 4.

- [x] **Griglia dei learning rate** (fatta, sessione del 2026-10-23; decisa il 2026-10-22, prima di qualunque run nuovo):
      2e-4 (gia' fatto), 1e-4, 5e-5, uguale per i tre, costante, tutto il resto invariato.
      Learning rate ed epoca si scelgono **insieme** sulla perplessita' dell'hold-out, col
      bootstrap che rifa' la scelta congiunta. Motivo: la perdita di T5Gemma 2 sale dopo
      l'epoca 1 e i Gemma no ([F22](findings.md)); un TAPT riuscito peggio sul T5
      sottostimerebbe nell'ablazione della Sessione 14 cio' che il TAPT fa per lui. Se vince
      5e-5 per un modello, la griglia si estende a 2,5e-5 per tutti e tre
      ([knowledge_base §9](knowledge_base.md), punto 7). Job del 2026-10-22: Gemma 3 2014655 / 2014656 e
      scelta 2014657; T5Gemma 2 2014658 / 2014659 e 2014660; Gemma 4 2014661 / 2014662 e
      2014663. I run a 2e-4 sono in `checkpoints/<modello>_tapt/lr2e-04/` sul cluster.
      **Esito** ([report](../reports/tapt_report.md)): piu' basso e' meglio per tutti;
      Gemma 3 vince a 1e-4, Gemma 4 e T5Gemma 2 a 5e-5, il bordo
- [x] **Secondo giro** (deciso il 2026-10-23, prima di lanciare): 2,5e-5 per tutti e tre,
      come da regola; e **un run col minimo all'ultima epoca continua un'epoca alla volta
      finche' la curva risale**, fino a 15 (`EPOCHE_TETTO`), uguale per tutti. Oggi scatta solo
      per T5Gemma 2 a 5e-5, ancora in discesa alla quinta. Se vince di nuovo il bordo, si
      dimezza ancora per tutti e tre. Job del 2026-10-23: 2,5e-5 Gemma 3 2017858, Gemma 4 2017859,
      T5Gemma 2 2017860; T5Gemma 2 a 5e-5 esteso 2017861; scelte 2017862, 2017863, 2017864.
      Falliti tutti e quattro all'avvio sullo stesso nodo, compute-5-11 ("CUDA-capable
      device(s) is/are busy or unavailable"), un guasto del nodo; rilanciati il 2026-10-24
      escludendolo: 2019945-2019948, scelte 2019949-2019951.
      **Esito**: i due Gemma non cambiano scelta (1e-4 e 5e-5, minimo interno alla griglia);
      T5Gemma 2 vince di nuovo al bordo, 2,5e-5 all'epoca 5, ma con meno dell'1 % di
      guadagno. **Terzo giro non fatto, deviazione dichiarata** dalla regola del
      dimezzamento: curva appiattita ([knowledge_base §9](knowledge_base.md), punto 7)

Fatto senza GPU, perche' le ore di scheda siano solo quelle di calcolo:

- [x] **Hold-out del silver tenuto fuori dal pre-training**: 880 sogni, il 5 %, stratificati
      per collection — tutte e 57 rappresentate, nessuna interamente sottratta
      all'addestramento — e bloccati con checksum. Se cambiasse fra la misura "prima" e quella
      "dopo", il confronto perderebbe senso senza che nulla lo segnali
- [x] **Finestra portata a 1024**, per il TAPT e per il fine-tuning. La regola ha ora due
      condizioni, nessun troncamento sul gold **e** al piu' l'1 % del silver, e il valore ne
      esce da solo: a 768 il taglio si concentra sui sognatori prolissi, il 39 % dei sogni di
      Melvin e il 25 % di quelli di Alta ([F19](findings.md))
- [x] **Niente packing**: padding dinamico con batch raggruppati per lunghezza, identico ai
      tre modelli. Il packing e' naturale per il causal LM e scomodo per la span corruption,
      e introdurrebbe un trattamento diverso per architettura
- [x] **Adapter LoRA sul solo ramo linguistico**, filtrando sul percorso intero. Vale nel TAPT
      quanto al fine-tuning: altrimenti il pre-training e' gia' diverso per modello prima di
      cominciare ([F14](findings.md))
- [x] **Perplessita' a livello di corpus**, `exp(somma NLL / token)`, non la media per sogno —
      la stessa scelta gia' fatta per la Macro F1. Verificata contro un calcolo di riferimento
      su un modello vero in miniatura: coincide a meno di 4e-7, ed e' invariante alla
      dimensione del batch
- [x] **Mascheramento della span corruption riproducibile**: **fisso per sogno nella misura**,
      perche' se cambiasse fra il "prima" e il "dopo" una parte della differenza verrebbe dal
      sorteggio; **diverso a ogni epoca nell'addestramento** (corretto il 2026-10-20). Era
      fisso anche li': il T5 avrebbe ricostruito per cinque epoche lo stesso 15 % di ogni
      sogno, mentre i due Gemma imparano da tutti i token a ogni epoca — uno svantaggio
      creato da noi, non dall'architettura, dentro il confronto di RQ2. Con la maschera per
      epoca, in cinque epoche si ricostruisce circa il 56 % dei token
- [x] NF4 con compute bf16, mai int8 ([F13](findings.md)); `use_reentrant=False` esplicito

Fatto gratis sul T4 di Kaggle, prima di affittare qualsiasi cosa:

- [x] **Smoke run meccanico sui tre modelli** (`python -m hvdc.tapt.smoke`): sette controlli
      ciascuno, **tutti e tre verdi**. Gemma 3 e Gemma 4 al primo colpo, T5Gemma 2 dopo due
      correzioni ([F20](findings.md)). Il ciclo non era mai stato eseguito — peft e
      bitsandbytes non sono installabili sulla macchina di sviluppo — e i modi in cui e'
      fallito sono stati esattamente quelli meccanici previsti
- [x] **Adapter sul solo ramo linguistico, verificato sui modelli veri**: 238 / 476 / 328
      moduli, **0 sulle altre torri** in tutti e tre. [F14](findings.md) chiusa sul campo, non
      per costruzione
- [x] **Logit senza NaN sotto NF4** su tutti e tre — [F13](findings.md) sotto controllo in
      questa configurazione
- [x] **Un numero che non tornava, guardato invece che spiegato via.** Gemma 3 e Gemma 4
      davano la stessa perdita a quattro decimali (3.2876 / 3.2875) sullo stesso batch. Su un
      batch diverso si separano, 3.6639 contro 3.5370 col 12 B sotto: era una coincidenza su
      161 token predetti, non una perdita insensibile al modello — che avrebbe reso inutile
      l'intera sessione
- [x] **La fusione dell'adapter** (`--fondi`), provata su Gemma 3 — l'unico che ci sta in un
      T4, ~8,6 GiB non quantizzati contro 14,6. Era il passaggio con meno appigli del modulo ed
      e' l'unico che ha fallito: non per il codice, ma perche' l'immagine Kaggle monta
      torchao 0.10.0 e transformers 5.17 vuole la 0.16. Vincolo registrato in
      `requirements-gpu.txt`; su Kaggle la via pulita e' disinstallarlo, visto che il progetto
      non lo usa. Poi verde

> **Nessun numero prodotto li' entra in un report**, e `smoke()` non scrive in
> `perplexity.json` per costruzione. Una delle due ragioni per cui era stato deciso e' pero'
> caduta: il T4 di Kaggle riporta **bf16 nativo**, non emulato. Resta l'altra, che basta — il
> throughput non e' trasferibile all'Ada, e la regola che vieta di variare hardware fra i
> modelli confrontati non dipende da quale hardware sia.

Poi sulla A40 dell'HPC PoliTo (`hpc/`), i tre modelli sullo stesso hardware:

- [x] **Smoke ripetuto sulla A40** (`sbatch hpc/smoke.sbatch`, job 2011680): tre modelli,
      TAPT e fine-tuning, **tutti verdi in 19 minuti**, fusione compresa per T5Gemma 2 e
      Gemma 4, che sul T4 non ci stavano. Prima, due bug trovati leggendo il codice e corretti
      con un test ciascuno (sessione del 2026-10-19). E un primo smoke da buttare: il torch di
      PyPI e' per CUDA 13, il driver dei nodi arriva a 12.8, e tutto era girato sulla CPU
      chiudendo con "tutti i controlli superati". Ora `hpc/env.sh` ferma il job se torch non
      vede la GPU

- [x] **Prova del ciclo intero sulla A40** (`--prova`, job 2012074 e 2012075, 2026-10-20):
      Gemma 3 e T5Gemma 2 verdi, bootstrap compreso. Stima rozza dai tempi: circa 2,5 ore per
      epoca per Gemma 3, quindi cinque epoche entro le 24 ore; Gemma 4 probabilmente no, e
      riprendera' da solo. **Misurato poi: 58 minuti per epoca per Gemma 3**
- [x] **Gemma 3, primo run** (job 2012411, 2026-10-21): perplessita' hold-out 17,56 → 12,61
      alla fine dell'epoca 1, poi in risalita fino a 15,65 all'epoca 5; 58 minuti per epoca,
      non le 2,5 ore stimate. Il minimo e' caduto sulla prima misura dopo lo 0, quindi poteva
      stare prima, dove nessuno guardava ([F22](findings.md))
- [x] **Misure dentro l'epoca 1** (deciso il 2026-10-21): a 0,25, 0,5 e 0,75 dell'epoca,
      ciascuna con un checkpoint candidato come le epoche intere (`FRAZIONI_PRIMA_EPOCA` in
      `hvdc/tapt/train.py`). Solo nella prima epoca, dove la curva e' ripida. La misura
      ripristina il generatore casuale e la modalita' train, quindi il run ripercorre la
      traiettoria di uno senza misure intermedie: la fine dell'epoca 1 ha dato 12,608 contro
      12,605, uno scarto dello 0,02 % compatibile con il non determinismo della GPU. Vale per i tre
      modelli, che scelgono cosi' con la stessa regola
- [x] **Gemma 3, secondo run** con le misure intermedie, da capo: job 2014077. Il primo resta
      in `checkpoints/gemma3_tapt_run1/` sul cluster, con la sua `perplexity_run1.json`
- [x] **T5Gemma 2**, run vero: il job 2014078 si e' fermato su un lotto di sogni troppo corti
      per essere corrotti (corretto); rifatto col 2014227
- [x] **Gemma 4**, run vero: job 2014079, in 12 ore senza ripresa (il 2014080 cancellato)

Esiti nel [report](../reports/tapt_report.md). **Due modelli su tre hanno il minimo dentro
l'epoca 1** (a 0,75), dove le sole misure a fine epoca non avrebbero guardato; tutti e tre
risalgono dopo. Per i due Gemma e' overfitting uniforme, per T5Gemma 2 no ([F22](findings.md))

I tre partono solo se passano le prove del codice nuovo (job 2014075 e 2014076, Gemma 3 e
T5Gemma 2 con `--prova`), accodati il 2026-10-21. Girano in parallelo, su A40 diverse ma
dello stesso modello, come la regola dell'hardware richiede.

Tutto in fila con un comando, `sbatch hpc/tapt.sbatch <modello>` (`hvdc/tapt/run.py`), che
riparte dall'ultima epoca completa se il job si ferma al limite delle 24 ore. Prima del run
vero, lo stesso comando con `--prova`: pochi sogni, due epoche, niente registrazione. Lo
smoke prova i passi uno per uno, e il ciclo intero non e' mai girato su una scheda.

- [x] **Misurare la perplessita' prima**: e' l'epoca 0, il modello con l'adapter appena
      agganciato e ancora nullo. Fra "prima" e "dopo" l'unica differenza e' l'addestramento,
      non anche la preparazione del modello
- [x] Cinque epoche al massimo, un checkpoint per epoca, si tiene il migliore sull'hold-out.
      **La regola e' la stessa per i tre**, ciascuno sul proprio obiettivo: perplessita'
      causale per i due Gemma, perplessita' della span corruption per T5Gemma 2, con le
      maschere fisse della misura e contando **solo il testo nascosto**, non le sentinelle,
      che sono prevedibili per costruzione (deciso il 2026-10-20). Scartate: il decoder del
      T5 usato come modello causale, che misura un compito su cui non e' addestrato; la scelta
      sulla Macro F1 dopo un fine-tuning per epoca, cinque volte piu' cara e con una regola
      diversa dai Gemma; l'ultima epoca sempre, idem
- [x] T5Gemma 2: span corruption. I due Gemma: causal LM. Ognuno con l'obiettivo per cui la
      sua architettura e' stata progettata
- [x] **Fondere l'adapter nei pesi base** prima che il fine-tuning ne apra uno nuovo
- [x] Riportare il delta di perplessita' e la scheda usata. Un risultato piatto e' una
      scoperta onesta. **Con un intervallo bootstrap che rifa' la scelta dell'epoca in ogni
      ricampionamento** (`perplexity.delta_bootstrap`, deciso il 2026-10-20): l'epoca "dopo"
      e' scelta sullo stesso hold-out su cui e' misurata, e cosi' l'ottimismo della scelta
      sta dentro l'intervallo invece di essere solo dichiarato. Scartata la divisione
      dell'hold-out in due, che al T5 lascerebbe 11.700 token per meta'. Piu' la curva intera.
      **Per T5Gemma 2 il delta non si legge come adattamento ai sogni** (deciso il
      2026-10-21): le sue sentinelle sono token mai addestrati, alla prova la perplessita' e'
      scesa da 130 a 23 in due mini-epoche, e il delta mescola l'apprendimento del formato con
      l'adattamento. Si riporta la curva con questa avvertenza, e se il TAPT ha aiutato il T5
      lo dice l'ablazione della Sessione 14 ([F20](findings.md)). Scartata una misura di
      controllo su testo non di sogni: un corpus e una pipeline in piu' per un numero
      secondario

> **Cosa non e' confrontabile.** Gemma 3 e Gemma 4 si confrontano fra loro: stesso obiettivo,
> e il tokenizer e' letteralmente lo stesso ([F15](findings.md)). La perplessita' di
> T5Gemma 2 non e' confrontabile con nessuna delle due — ricostruire pezzi nascosti non e'
> predire il token successivo. Per il T5 l'unico confronto lecito e' prima contro dopo, dentro
> lo stesso modello. Ogni misura porta scritto il proprio obiettivo, cosi' un numero del T5
> non puo' finire accanto a uno dei Gemma senza che si veda.

---

## Phase D — Fine-tuning and the first decision point

### Session 13 — Teacher v1, all three models ✅ (chiusa il 2026-10-28)
**Output:** `checkpoints/{t5gemma2,gemma3,gemma4}_v1/`, dev metrics.
**Effort:** ~30 min for Gemma 3 4B, ~45 min for T5Gemma 2, ~1.5 h for Gemma 4 12B.

- [x] **Smoke su Kaggle, gratis, prima di affittare**: Gemma 3 e T5Gemma 2, sei controlli
      ciascuno, tutti verdi. Il vincolo grammaticale si innesta su un modello PEFT quantizzato
      — il dubbio vero, visto che lo spike l'aveva provato sul modello nudo — e porta le uscite
      non parsate da 6/8 a 0/8 su un modello con un solo passo di addestramento. **Non** e' la
      risposta alla domanda pre-registrata, che riguarda la Macro F1 e non il parsing
- [x] **Un bug che avrebbe reso RQ2 privo di senso**, trovato li'. Il taglio del prompt
      dall'uscita generata decideva confrontando le lunghezze invece che l'architettura:
      corretto per i decoder-only, distruttivo per l'encoder-decoder, dove il prompt sta
      nell'encoder e l'uscita del decoder non lo contiene mai. Ogni predizione di T5Gemma 2
      sarebbe stata amputata in testa. Corretto in `taglia_prompt`, che decide dalla config
- [x] **`gemma4` sul percorso del fine-tuning**: stesso codice di Gemma 3, ma la generazione su
      un 12 B con la cache KV e' l'unica cosa che i 4 B non dicono. Verde allo smoke sulla A40,
      libera e vincolata
- [x] **Due schemi di uscita**, in `hvdc/finetune/schema.py`, con i pattern presi dalla
      grammatica invece che riscritti. Verificato che accettano **ogni codice gold di train e
      dev** e che rifiutano quelli inventati: un vincolo che rifiuta un codice vero rende
      irraggiungibile la risposta corretta, ed e' invisibile — il modello produrrebbe sempre
      output validi, solo mai quello giusto
- [x] T5Gemma: sogno all'encoder, JSON al decoder, loss sul solo JSON. I
      `decoder_input_ids` costruiti a mano, visto che `decoder_start_token_id` non e'
      dichiarato ([F20](findings.md))
- [x] **`target_modules` ristretto al modello di linguaggio**, riusando la funzione della
      Sessione 12 invece di riscriverla, e con un controllo che solleva se un adapter finisce
      altrove ([F14](findings.md))
- [x] **Cap sulle liste ricalcolato sul train** alla Sessione 11: 36, contro il 24 che veniva
      dal corpus intero ([F18](findings.md))
- [x] **Ricerca degli iperparametri del fine-tuning, obbligatoria** (decisa il 2026-10-21;
      la griglia si fissa prima di lanciare, non dopo aver visto i numeri). Oggi learning
      rate 1e-4, r 16, alpha 32 sono fissi e uguali per i tre, e si sceglie solo l'epoca: un
      valore comodo per un'architettura e scomodo per l'altra diventerebbe parte della
      differenza misurata da RQ2. Regole: **stesso budget di ricerca per i tre modelli**, su
      **dev** e mai sul test, con la Macro F1 a livello di corpus come criterio, e la
      configurazione vincente congelata prima di proseguire. Almeno il learning rate (tre
      valori); rank e alpha solo se il budget di ore lo permette prima della scadenza del
      cluster. Al TAPT non si applica: la perplessita' e' un mezzo, non l'obiettivo, e li'
      basta trovare il punto giusto sulla curva ([knowledge_base §9](knowledge_base.md))
      **Griglia fissata il 2026-10-26, prima di qualunque run**: in due fasi.
      *Fase 1*: lr ∈ {2e-4, 1e-4, 5e-5, 2,5e-5} con r 16 / alpha 32. *Fase 2*: r 64 /
      alpha 128 al solo lr migliore di ciascun modello. 5 run per modello, 15 in tutto.
      Regole: stessa griglia per i tre; **bordo con soglia** (se vince un estremo si aggiunge
      un passo oltre per tutti e tre, solo se batte il vicino di almeno 0,01 di Macro F1 sul
      dev); **parita'** entro 0,01, vince r 16; epoche fino a 8 con la regola di estensione
      del TAPT; tutto il resto fisso (batch 16, dropout 0,05, lr costante, decodifica greedy).
      Il resto non si cerca: l'epoca e' gia' scelta in ogni run, il batch ripete la ricerca
      sul lr, dropout e weight decay contano poco con LoRA, i moduli sono fissati da F14, e un
      lr non costante romperebbe l'esattezza dell'estensione. **Possibilita' futura, non
      inclusa** (decisa il 2026-10-26): ripetere la configurazione scelta con altri seed, per
      misurare la variabilita' da seed, solo dopo aver visto i risultati. **Decisa il
      2026-10-28: cinque semi** sulle configurazioni finali, media ± dev. std
      ([knowledge_base §9](knowledge_base.md), punto 7); `--seme` in `hvdc/finetune/run.py`
- [x] **Codice della griglia** (2026-10-26): `hvdc/finetune/griglia.py` con le regole come
      funzioni pure e i loro test, `hvdc/finetune/run.py` e `hpc/finetune.sbatch`, un passo
      per job. Una cartella per configurazione e per TAPT si'/no, ripresa dopo le 24 ore,
      estensione delle epoche come nel TAPT, predizioni sul dev salvate a ogni epoca per la
      F1 per categoria della Sessione 14. `confronta_vincolo` ora carica i pesi della
      condizione giusta, non sempre quelli col TAPT
- [x] **Run della griglia** accodati il 2026-10-26, fuori dal nodo guasto compute-5-11:
      prove 2020497-2020499 (Gemma 3, T5Gemma 2, Gemma 4); fase 1 2020500-2020511, nello
      stesso ordine, quattro learning rate ciascuno, solo se le prove passano; tre giri di
      `--prosegui`, 2020512-2020514, 2020515-2020517, 2020518-2020520.
      **Primo giro scartato** (2026-10-27): senza clipping ne' warmup, Gemma 4 e T5Gemma 2
      collassavano ai learning rate alti e Gemma 3 no. Griglia rifatta da capo con clipping
      a 1,0 e warmup sul 5 % dei passi, uguali per tutti; regole invariate. Storie del primo
      giro in `results/finetune/giro1_senza_clipping/`
      ([knowledge_base §9](knowledge_base.md), punto 7). Secondo giro accodato il 2026-10-27: fase 1
      2024515-2024526, `--prosegui` 2024527-2024529, 2024530-2024532, 2024533-2024535.
      **Chiusa il 2026-10-28**: Gemma 3 a 4e-4 r 16, T5Gemma 2 e Gemma 4 a 2e-4 r 16; r 64
      perde per tutti; Gemma 4 resta instabile in cima alla griglia anche col clipping
      ([F24](findings.md)). Numeri in [`finetune_report.md`](../reports/finetune_report.md)
- [x] ~~Gemma 3 needs `token_type_ids` during training~~ — **non e' vero su questo percorso.**
      Lo smoke della Sessione 12 ha fatto girare un passo di addestramento su Gemma 3 senza
      passarli, con transformers 5.17. La nota veniva dallo spike della Sessione 8, che
      chiamava il modello in un altro modo: era vera li', non qui. Se un giorno ricomparisse,
      il messaggio e' "`token_type_ids` is required as a model input"
- [x] `use_reentrant=False` esplicito per il gradient checkpointing — dalla torch 2.9 il
      default solleva. Gia' fatto alla Sessione 12: il fine-tuning riusa `prepara_peft` di
      `hvdc/tapt/train.py`, che lo passa a `prepare_model_for_kbit_training`
- [x] **Formato di prompt e bersaglio fissato e congelato** in `hvdc/prompt.py`, identico ai
      tre modelli e byte per byte lo stesso anche per l'encoder-decoder — il marcatore finale
      `JSON:` resta nell'ingresso dell'encoder, dove non servirebbe, perche' costa quattro
      token e in cambio l'identita' e' esatta. Tre compiti e poco altro: delimitare il sogno,
      **dichiarare lo scope** (`Scope: 9` / `Scope: 13`), marcare l'inizio della completion.
      Niente riga di istruzione: i checkpoint sono base, non instruction-tuned, e misurata
      costava il 19,2 % dei token d'ingresso del train contro il 9,8 % dello scheletro nudo.
      `<eos>` esplicito nel bersaglio, senza il quale il modello non impara a fermarsi —
      [F12](findings.md) spostata nei dati, dove nessun vincolo di decoding la salverebbe
- [x] **`[BL]` rimosso dal testo che entra nei prompt** ([F21](findings.md)): compare in 250
      sogni su 250 di `Barb Sanders: baseline` e in nessuno degli altri 1.595, ed e' un
      identificatore perfetto di una collection su sei nel 13,6 % del corpus. Tolto dove il
      testo diventa prompt, non in `parse.py`, che deve restare fedele al sorgente
- [x] **Lunghezze rimisurate col formato vero**: massimo gold 669 token contro i 684 del
      prompt provvisorio, silver troncato allo 0,89 % a 1024. La finestra regge, e 768 resta
      escluso dalla regola (2,27 % contro la soglia dell'1 %)
- [x] **Batch raggruppati per lunghezza del bersaglio**, non dell'ingresso: e' li' che i due
      scope differiscono di quasi il doppio ([F16](findings.md)), quindi il raggruppamento per
      scope esce gratis invece di essere un secondo criterio da bilanciare col primo
- [x] ~~Curriculum~~ — **tolto prima di scriverlo.** Tre ragioni, decise insieme alla
      Sessione 13: l'effetto atteso nel fine-tuning di un modello gia' pre-addestrato e' di
      uno o due punti e sta dentro l'intervallo di confidenza del dev, quindi non sarebbe
      leggibile; "difficile" non e' definito nei nostri dati, visto che un sogno contiene piu'
      categorie insieme, quindi l'ordinamento sarebbe una scelta arbitraria nostra; e su 1.199
      esempi visti cinque volte gli effetti d'ordine si lavano via. **Non rimandato ad
      ablazione**: sarebbe la stessa misura non leggibile, su un effetto atteso piu' piccolo
      di quello del pre-training
- [x] Valutazione su dev **intero** a ogni epoca con `hvdc.eval`, selezione per Macro F1.
      Non un sottoinsieme: `gf` ha 14 positivi nel dev intero ([F17](findings.md)), e ridurli
      renderebbe la selezione un sorteggio. La loss non e' la metrica della tesi
- [x] Report per-category dev F1 — Session 16 needs it to decide what to trust.
      `python run.py finetune report` → [`finetune_report.md`](../reports/finetune_report.md),
      col confronto contro la baseline sul dev meno il sogno few-shot, intervalli bootstrap
      appaiati e la Macro F1 senza le quattro categorie rare ([F25](findings.md))
- [x] **Ipotesi pre-registrata sul vincolo: confermata.** Il vincolo abbassa la Macro F1 di
      2,4-3,8 punti su tutti e tre ([F23](findings.md))
- [x] **Contingente dell'ablazione di precisione: non scatta.** Il migliore sta 17 punti
      sopra la baseline, non 10 sotto
- [x] **Riproducibilita'** (2026-10-28): l'init di LoRA dei run col seme 42 non e'
      deterministica, la generazione ripetuta differisce fino a 0,004 ([F26](findings.md));
      ambiente fissato in `requirements-lock.txt` e nell'immagine Apptainer `hpc/tesi.def`
      (sha256 `eb88fd63…`). La Sessione 14 gira ancora nel venv, come la 13

> **Deferred from Session 8 — is grammar-constrained decoding worth it?**
>
> Session 8 measured that a plain JSON schema does **not** force termination — a `List[str]`
> field lets the model run to the token limit with the structure still open ([F12](findings.md))
> — and tests whether `outlines` accepts a regex instead, which would bound the language. That
> is a feasibility question. Whether grammar constraint *helps accuracy* is a separate,
> methodological question needing a trained model and dev metrics, so it is settled here.
>
> **Pre-registered hypothesis, so the result cannot be rationalized after the fact:**
> constraining to the HVdC grammar raises the conformity rate to 100 % by construction, and
> **the expectation is that Macro F1 does not improve, and may fall**. [F3](findings.md) is
> the reason: a normalizer that converted *more* codes scored *worse*, because it invented
> content to satisfy the format. A hard grammatical constraint can repeat exactly that error,
> forcing a valid code where the model had no evidence for any.
>
> **Measure:** free decoding versus grammar-constrained, same checkpoint, on dev. Report Macro
> F1, conformity, HCS and the per-token latency overhead — **1.44x**, the only valid figure
> from Session 8: the 1.08x and 1.12x this line used to quote came from runs whose logits were
> NaN ([F13](findings.md)) and are void ([F12](findings.md)). A negative result is publishable
> and is the point of writing the hypothesis down now.
>
> **Implementato alla Sessione 13.** `hvdc/finetune/generate.py`, interruttore `vincolato`,
> con l'automa costruito una volta per scope e non per sogno. Cadenza decisa: **generazione
> libera a ogni epoca** per selezionare il checkpoint, e **un confronto vincolato contro libero
> una volta sola** sul checkpoint scelto di ciascun modello (`confronta_vincolo`). Tre
> confronti invece di quindici: la domanda e' una sola, e si risponde su un modello buono, non
> quindici volte su modelli intermedi che non useremo.

> **Contingency, pre-registered — precision ablation.**
>
> Base weights are NF4 4-bit with bfloat16 compute, identically for all three models
> ([F13](findings.md)). 4-bit is more aggressive than the design first assumed, so if the three
> models land far below the baseline, quantization becomes a candidate explanation and has to
> be excluded rather than argued away.
>
> **Trigger, fixed in advance:** if the best of the three is more than 10 Macro F1 points below
> the baseline on dev.
>
> **Then:** retrain **Gemma 3 4B only** — the smallest, so the cheapest — with 8-bit
> weight-only quantization (`torchao`, which unlike `LLM.int8` keeps bf16 compute) and report
> the difference. That attributes the gap to precision with a number instead of an assumption.
> If the trigger does not fire, the ablation is not run and nothing is owed.

### Session 14 — Pre-training ablation (all three models) ✅ (closed 2026-11-01; Gemma 4 without TAPT redone under the divergence rule, 2026-11-08)
**Why all three.** Gemma 4 added on 2026-10-28: it was left out to save rented hours, which
the cluster removed, and without it RQ1 would not know whether TAPT matters for its strongest
candidate ([knowledge_base](knowledge_base.md), Task 1 point 3). What follows is the original
reasoning for the two RQ2 models. A measured answer to *did task-adaptive pre-training
help?* instead of an assumption. Both sides of RQ2, because with Gemma 3 alone a T5Gemma 2
advantage could not be split between the architecture and a TAPT that helped it more. It was
Gemma 3 alone to save rented hours; reopened on 2026-10-20, once the university cluster
removed that cost.
**Effort:** la griglia B intera per tre modelli: 4 learning rate, i passi oltre il bordo che
la regola chiede (qui due, 4e-4 e 8e-4), r 64 e la scelta. Circa 21 run.

**Stato al 2026-10-29:** fase 1 e due passi oltre il bordo chiusi; 8e-4 non migliora nessun
modello, quindi la ricerca del learning rate e' finita. In coda r 64 (2030279-2030281) e la
scelta (2030282-2030284). In parallelo, accodati lo stesso giorno: i quattro semi in piu'
delle tre configurazioni col TAPT (2034457-2034468, `--seme`) e il controllo dell'immagine
contro il venv (2034456, `hpc/valida_container.sbatch`). I semi misurano anche la deviazione
standard che decide se l'ablazione ne prende altri.

- [x] Fine-tune Gemma 3 4B v1, T5Gemma 2 v1 and Gemma 4 12B v1 from the base model,
      skipping Session 12. **Accodati il 2026-10-28**, due volte: il primo lotto (2029658-2029681)
      e' finito per intero su compute-4-15, che non monta lo scratch, ed e' fallito in pochi
      secondi; `hpc/env.sh` ora lo rileva. Rilanciato fuori da quel nodo: fase 1
      2030261-2030272 (Gemma 3, T5Gemma 2, Gemma 4, quattro learning rate ciascuno), quattro
      giri di `--prosegui` 2030273-2030275, 2030276-2030278, 2030279-2030281, 2030282-2030284. Stessa regola del
      bordo condivisa fra i tre: Gemma 3 e T5Gemma 2 aspettano la fase 1 di Gemma 4
- [x] **Con la stessa ricerca degli iperparametri** delle versioni con TAPT (decisa il
      2026-10-26): la griglia B completa, 5 run per modello, con le stesse regole. Con la
      configurazione trovata per la versione con TAPT, il confronto la favorirebbe, perche'
      quella configurazione e' stata ottimizzata per lei. Scartata la sola fase 1 del
      learning rate col rank preso dalla versione con TAPT: stesso difetto, piu' piccolo
- [x] **Separate checkpoint directories** (gia' alla Sessione 13: `tapt`/`base` nel percorso,
      e `confronta_vincolo` carica la condizione giusta). Era: `hvdc/finetune/train.py` writes every v1 to
      `checkpoints/<model>_v1` whatever `da_tapt` says, so an ablation run would overwrite the
      real v1. And `confronta_vincolo` always loads `da_tapt=True`
- [x] Compare on dev against the pre-trained v1, per model: no measurable gain for any of the
      three ([F34](findings.md); `reports/final_dev.md`)
- [x] Either outcome goes in the thesis; a null result is a finding

> ### ▶ Decision point — cross-validation
> With the three v1 models measured on dev, the gap between architectures is known.
> **Wide gap** → the 370-dream test set can resolve it; proceed on the single split.
> **Narrow gap** → five-fold cross-validation over the whole corpus raises the smallest
> detectable difference from roughly 0.30 to 0.14 on rare categories, at five training runs per
> architecture. Affordable only for the v1 comparison, never for the self-training stage.
> Decide here, record the reasoning, and do not revisit it after seeing test results.
>
> **Decided 2026-10-28: cross-validate**, on train + dev only, all three models, frozen
> configurations, fixed epochs ([knowledge_base §9](knowledge_base.md), point 2). The RQ2 gap
> is +0.035 with an interval touching zero. Queued 2026-10-28, `--fold`, jobs
> 2030415-2030429 (Gemma 3, T5Gemma 2, Gemma 4, five folds each), in parallel with the
> ablation, which it does not depend on.

> ### ▶ Decision point — targeted augmentation
> Deferred here from [Session 11](#session-11--train-fold-statistics--augmentation-deferred-to-session-14),
> because it needs per-category dev F1 to be readable at all. Two questions, in order.
> **Are the rare classes the bottleneck?** If `gf`, `succ` and `fail` sit far below the other
> ten, augmentation has a target; if they are already high, the money buys nothing.
> **Would we see the gain?** With 14 `gf` positives in dev, one dream recovered moves recall by
> seven points, so any effect of the size the literature reports sits inside the noise — and an
> unreadable gain is not worth paying for whatever its sign. If it goes ahead, the constraints
> listed at Session 11 apply unchanged, and the outcome-dependence of those three categories is
> the specific failure to check for.
>
> **Decided 2026-10-28: no augmentation.** Only `gf` is low, and its dev interval runs from
> about 0 to 0.56, so no plausible gain would be readable ([knowledge_base §9](knowledge_base.md),
> point 6; [F25](findings.md)).

---

## Phase E — Self-training (conditional)

### Session 15 — Pseudo-labelling pilot ✅
**Output:** `data/processed/silver_pilota.json` (the sample), `results/selftrain/` (pseudo-labels
per model with per-category confidence, dev verification of the confidence, category weights).
**Effort:** ~2–3 h GPU per model greedy, five times that with self-consistency —
**measure throughput on 100 dreams first**.
**Design decided 2026-10-29** before any silver dream was labelled
([knowledge_base](knowledge_base.md), Task 4): teacher seed-42 v1 of each model, 13-category
schema, cap per dreamer, confidence per category verified on dev, weights per category.

- [x] Sample 5,000 dreams with a **cap per dreamer** (series of one person merged), spread over
      report length inside each dreamer (`hvdc/selftrain/campione.py`)
- [x] Incremental writing with resume, so an interrupted job is not a lost job
- [x] Record per category: the mean log-probability of its tokens over the **response only**,
      and, with `--campioni 5`, the self-consistency agreement
- [x] Measure throughput on 100 dreams, greedy and with 5 samples, all three models: it decides
      self-consistency against log-probability
- [x] Verify the confidence on dev: AUROC ≥ 0.60 or it is not used. Both measures pass
      (0.73–0.79); it enters as teacher weight × agreement (2026-10-29)
- [x] Category weights: lower bound of the 95 % bootstrap interval of the teacher's dev F1
- [x] Record structural validity and HCS for every prediction (`hvdc/selftrain/pseudo.py`)

### Session 16 — Filtering and v2 ✅ (closed 2026-11-08: Gemma 4 completed under the divergence rule)
**Output:** `checkpoints/{t5gemma2,gemma3,gemma4}_v2/`, dev delta against v1.
**Effort:** 1–2 h CPU for filtering, ~2 h GPU per 4 B model, ~5 h for the 12 B — per seed,
so five times that for the final v2 (unverified, to remeasure on the first run).

- [x] Filter in order of authority: structural validity, then HCS, then the confidence if it
      passed its dev check
- [x] Weight the loss **per category** with the teacher's weights; every dream kept. Replaces
      the dream-level reliable set, which would have dropped the dreams with rare categories
- [x] **Pilot on Gemma 3**, seed 42: joint (silver × 0.4) against two-stage (silver, then
      gold). Higher dev Macro F1 wins for all three models; within 0.01, two-stage.
      **Done 2026-10-30**: two-stage 0.489, joint 0.453; `forma_v2.json` says `due_fasi`
      ([F32](findings.md)). Grid B phase 1 queued for the three models on 2026-10-31
- [x] Fine-tune a **fresh student** — from the TAPT model, like v1, not continued from the v1
      checkpoint. **Decided 2026-10-29**: all three models; the teacher is the **seed-42 v1**
      (the one selected on dev), and v2 is retrained with the same five seeds
      ([knowledge_base](knowledge_base.md), Tasks 3–4). Continuing from v1 would confound the
      silver with extra training on gold, and is not the standard recipe (Noisy Student,
      He et al. 2020)
- [x] v2 hyperparameters: **the full grid B** (decided 2026-10-29, whichever form wins), then
      five seeds. `python -m hvdc.selftrain.v2 --decidi-forma` after the pilot, then `--lr` and
      `--prosegui` as in v1 (`hpc/v2.sbatch`)
- [x] Evaluate on dev: self-training helps all three models, with or without TAPT
      ([F36](findings.md))

- [x] **v2 without TAPT** (decided 2026-11-01, exploratory): pseudo-labels from the v1
      teacher without TAPT (`hpc/pseudo.sbatch <m> --insieme pilota --campioni 5 --senza-tapt`),
      then the chosen v2 configuration from the base model, five seeds (`--senza-tapt --seme`)

- [x] **More silver** (decided 2026-11-04, `preregistrazione-v4`): the pilot improved dev, so v2
      is retrained on 10,000 dreams containing the pilot's 5,000 (`python run.py selftrain
      estensione`; pseudo-labels `--insieme estensione` for both teachers; `hpc/v2.sbatch <m>
      --silver 10000 --seme <s>`, with and without TAPT). Then `--scegli-silver` per model: the
      higher mean dev Macro F1 wins, within 0.01 the pilot. **5,000 for all three** (Gemma 4's
      10,000 lost to one collapsed seed, [F37](findings.md)); recorded in `preregistrazione-v6`

> ### ▶ Decision point — does self-training continue?
> **Dev Macro F1 improves** → scale the pilot up towards the full silver set, budget allowing.
> **It does not** → stop, and report it. *Self-training does not help in this regime, and here
> is why* is a publishable finding, provided it was anticipated and measured rather than
> suffered. The silver corpus still contributes through Session 12 and Session 19.

---

## Phase F — Constrained inference and final evaluation

### Session 17 — Constrained decoding ✅
**Output:** `hvdc/finetune/{schema.py,generate.py}` — **costruiti alla Sessione 13**, non qui:
il fine-tuning aveva bisogno della generazione per valutare su dev a ogni epoca, e una seconda
implementazione del vincolo sarebbe divergita dalla prima. Questa sessione resta per la parte
che a quel punto non si poteva fare.
**Effort:** poche ore.

- [x] Due schemi Pydantic, 9 e 13 categorie, scelti per sogno
- [x] Vincoli oltre `List[str]`: un pattern per categoria, **derivato da `hvdc/eval/codes.py`**
      invece che riscritto — una seconda copia della sintassi divergerebbe, e quando divergesse
      il vincolo permetterebbe codici che il valutatore considera invalidi, o vieterebbe codici
      veri. Verificato che accetta **ogni codice gold di train e dev** e rifiuta quelli inventati
- [x] Verificato su dev che l'uscita vincolata sia sempre leggibile: allo smoke della
      Sessione 13, 0 non parsate su 8 contro 6 su 8 in generazione libera
- [x] **Misurare l'overhead di latenza** sui modelli addestrati, contro l'1,44x della
      Sessione 8: 5,0-7,4x per token, 20-30x per sogno contro la generazione a lotti
      ([F30](findings.md), 2026-10-29)
- [x] **Rispondere alla domanda pre-registrata** con `confronta_vincolo`: il vincolo aiuta la
      Macro F1, la lascia uguale, o la peggiora? L'ipotesi scritta in anticipo dice che non
      migliorera' e potrebbe scendere ([F3](findings.md)). Risposta: la peggiora per tutti e
      tre, di 2,4-3,8 punti ([F23](findings.md)); sul test si genera libero

> Do not treat conformity as the objective. Rewriting the baseline normalizer taught this
> concretely: a version that converted *more* codes scored *worse*, because it invented content
> to satisfy the format. A constraint that forces a valid but wrong code is not an improvement.

### Session 18 — Final evaluation and ablation
**Output:** `results/final/ablation_table.csv`, `reports/ablation_report.md`.
**Effort:** 2–4 h.

- [x] **Pipeline ready and tried on dev** (2026-10-29): `hvdc/final/` — generation per fold
      (`hpc/final.sbatch`), `python run.py final dev|test`, report `reports/final_<fold>.md`,
      `results/final/ablation_table.csv`. RQ1's system is chosen on dev among the full pipelines
      (v1 with TAPT, v2), never on test
- [x] **Brainstorming sulle metriche, prima di aprire il test** (chiesto il 2026-10-29;
      **chiuso il 2026-10-31**: quattro domande dichiarate con Holm, presenza per sogno,
      indici del sognatore con *h* di Domhoff, accordo perfetto, oggetti per famiglia —
      [knowledge_base §7](knowledge_base.md). Implementate lo stesso giorno e provate sul
      dev, `reports/final_dev.md`).
      Verificare che le metriche attuali dicano cio' che serve, e valutare metriche nuove, piu'
      vicine all'uso di uno psicologo. Si calcolano sempre dalle predizioni salvate, anche
      dopo; ma **solo quelle decise prima di aprire il test sono pre-registrate**: una metrica
      scelta dopo aver visto i numeri del test entra fra le analisi esplorative, dichiarata
      come tale. Una metrica nuova non cambia quelle esistenti (`CLAUDE.md`: mai cambiare una
      metrica in silenzio)
- [x] Deposit [`preregistrazione.md`](preregistrazione.md) and its tagged commit hash on OSF,
      and tag `preregistrazione-v2` with the XAI choices fixed on dev. Tagged up to
      `preregistrazione-v6` (2026-11-08: divergence rule, frozen configurations, RQ1 system);
      v6 deposited on OSF on 2026-11-09, under embargo: https://osf.io/r8jsq/
- [x] **Unlock the test set** (2026-11-09, fbe3928, after the OSF deposit) — first and only time: set `SBLOCCA_TEST = True` in
      `hvdc/final/__init__.py`, the one line every test read passes through
- [x] Run **free** inference for every fine-tuned model (60 runs, `hpc/catena_test.sh`): it is the reference for every system
      since constrained decoding lowered Macro F1 on all three ([F23](findings.md)). Constrained
      inference is run once more, on test, only as the comparison it already is on dev.
      Six runs (`results/final/test/vincolato/`), compared in `final_test.md`: the constraint
      lowers Macro F1 for all six, as on dev ([F23](findings.md))
- [x] Evaluate every system with `hvdc.eval` — written to `results/final/test/`, one file per
      system and seed, so the comparison is a loop
- [x] Primary table: corpus-level Macro F1 with **bootstrap confidence intervals**, not point
      estimates
- [x] Breakdowns: per category, per collection, per annotation scope, structural sub-metrics,
      HCS, rare classes
- [x] Answer RQ1 — the best fine-tuned system against the baseline — and RQ2 — T5Gemma 2
      against Gemma 3 4B, the model it was adapted from. Both hold ([F38](findings.md))
- [x] Quantify the value of self-training (v1 → v2) and of pre-training (Session 14):
      self-training +0.027, TAPT null ([F38](findings.md))
- [x] Mark rare-class comparisons **exploratory**: with roughly twenty positive instances the
      smallest detectable difference is around 0.30
- [ ] Publication-quality plots
- [ ] **Subito dopo i risultati del test: analisi esplorative dei risultati** (chiesto il
      2026-10-28). Prima di scrivere, una sessione di brainstorming su quali analisi in piu'
      valgano la pena sui risultati del test; da decidere allora, non prima di avere i numeri

### Session 19 — Intrinsic evaluation at scale
**Why.** HCS needs no gold labels, so the whole clean silver corpus becomes an evaluation set.
*The model produces internally consistent output on 17,000 dreams it has never seen* is a real,
checkable claim about generalization, and no competing system reports anything comparable.
**Effort:** 2–4 h GPU.

- [x] Run the final models over clean silver; report HCS and grammar conformity — the six
      final systems, seed 42, all 17,585 dreams, done 2026-12-14 (`hvdc/final/silver.py`,
      `reports/silver_intrinseca.md`); subsets read after: outside the v2 sample, TAPT hold-out
- [x] Break down by collection — the silver collections are far more varied than the gold ones
- [x] Compare against the same measures on test, as a generalization check

---

## Phase G — Explainability

### Session 20 — Attribution
**Decided 2026-10-31** after a literature review
([knowledge_base, Task 7](knowledge_base.md)): three methods, the same on all three models,
because attention alone does not show what caused a code.
**Output:** `hvdc/xai/` (written 2026-10-31, tested on tiny random models on CPU, not yet
run on a GPU), `results/xai/<fold>/<system>_s<seed>.jsonl` per dream and `_riassunto.json`.
**Run:** `sbatch hpc/xai.sbatch --sistema <system> --smoke`, then without `--smoke`.
**Effort:** 1–2 days; the code can be written and tried on dev before the test is opened.

- [x] Smoke test per model on one dev dream: eager logits equal SDPA logits ([F13](findings.md)),
      no NaN attributions, vision-tower attentions excluded ([F14](findings.md))
- [x] **Occlusion** word by word: teacher-forced log-probability of every code of the dream,
      one forward pass per removed word
- [x] **Gradient × input** on each code's log-probability, one function of ours for all three
      (Captum's `InputXGradient` computes the same)
- [~] **AttnLRP** beside it: LXT does not run under transformers 5, so its rules are ours, in
      `hvdc/xai/attnlrp.py`, for all three models. On Gemma 4 the rules never applied (its
      classes are `gemma4_unified`): fixed and recomputed on dev and on test seeds 1000-4000
      (2026-12-14); seed 42 on test waits on the NAOPC bounds of 27 dreams written before
      bounds were saved, relaunched 2026-12-18 (`hpc/catena_limiti_g4.sh`) ([F40](findings.md))
- [x] **Attention** as baseline: separate eager pass, dream columns only and renormalized
      (attention sink), aggregated over the code's tokens; T5Gemma 2's merged self/cross
      attention read on its encoder part; layer/head aggregation chosen on dev, then frozen
- [x] Words, not sub-tokens, from original-text offsets; repeated codes one instance at a time
- [x] Emit `{"code": "1MKA", "evidence_spans": ["friend", "Marco"]}` per predicted code
      (`unita.evidenze_del_sogno`, with the method chosen on dev; the
      earlier example, `["brother", "male"]`, contradicted the grammar: a brother is `1MBA`)
- [x] Run over the test set after Session 18, all five seeds (done 2026-11-20,
      [`xai_report_test.md`](../reports/xai_report_test.md))

### Session 21 — Faithfulness
**Why quantitative.** No domain expert is available for a blind review, and the automatic
measures test whether an explanation *describes what the model actually did*, not whether it
looks convincing (Jacovi & Goldberg 2020; Jain & Wallace 2019; Wiegreffe & Pinter 2019).
**Output:** `reports/xai_report.md` (dev), `reports/xai_report_test.md` (test). Boxes
aligned with the reports on 2026-12-10. Sanity check and regeneration survival on dev only:
the preregistration puts the probes on dev and names no fold for the other two.
**Effort:** about a day.

- [x] **Comprehensiveness** and **sufficiency** as AOPC over 1/5/10/20/50 % of the dream's
      words, on the teacher-forced log-probability of the code; hard and soft versions
- [x] Against at least five random attributions: log-ratio to random, Wilcoxon over codes,
      bootstrap over dreams
- [x] **Sanity check**: attributions with the LoRA weights reset must change
- [x] **Counterfactual edits** on dev dreams (`1MKA` → `1MSA` when the friend becomes a
      stranger; an inserted dog becomes `1ANI` attributed to "dog")
- [x] Regeneration survival rate as a secondary check
- [x] Per category; mean ± sd over the five seeds
- [x] Which method is faithful **within** each model; across architectures only with NAOPC
      (Edin et al. 2025), exploratory
- [ ] Optionally annotate a handful of dreams by hand as illustration, labelled as such

---

## Phase G2 — Applied: reporting for psychologists

Added 2026-10-27, an applied objective of the thesis and an appendix in the text
([knowledge_base §2, Task 8](knowledge_base.md)). Not numbered among the 23: it depends on
the final model (Session 18) and can run beside Sessions 19–21.

### Appendix A — Reporting module
**Effort:** about a session and a half, almost all CPU; the cluster only for the LLM layer.

- [x] Code decoder from the grammar: every code to an English phrase, tested against every
      gold code of train and dev — `hvdc/reporting/decoder.py`, 2026-10-31; the vocabulary
      summarizes the official class definitions, and an invalid code gets no phrase
- [x] Dreamer indices and Cohen's *h* against the **published** norms (changed 2026-10-31:
      the normative gold reproduces them within |*h*| < 0.08 and stays as a check); Domhoff's
      *h* bands fixed before any dreamer was looked at — `hvdc/eval/indici.py`
- [x] Template text for one dream and for one dreamer, English — `hvdc/reporting/testo.py`,
      2026-11-01: phrases from the decoder, evidence words above the noise, model reliability
      per category from the dev F1; the profile reads the 29 indices against the norms
- [~] ~~LLM rewrite with a local model~~ **moved to future work (2026-11-01):** without
      psychologists to try it, only its faithfulness could be measured, not whether it helps;
      the template text is already readable and always correct. Free questions to an LLM are
      future work for the same reason, and because an answering LLM can invent
- [x] Gold against predicted: indices, direction and *h* band on Barb Sanders, Bea, Emma (dev
      first, test after Session 18). **Dev done 2026-10-31** in `reports/final_dev.md`, with
      the two normative collections too ([F33](findings.md)); **test done 2026-11-09**,
      "Indici del sognatore" in [`final_test.md`](../reports/final_test.md)
- [~] Real case: overview of Barb Sanders from the silver predictions (`hvdc/reporting/caso.py`,
      `hpc/caso.sbatch`: 4,004 silver dreams; with the current best model, redone with the final one).
      **Done 2026-11-01 with `t5gemma2_v1_tapt`** ([`caso_barb_sanders.md`](../reports/caso_barb_sanders.md),
      2,676 unannotated dreams); still to redo with the RQ1 system, `t5gemma2_v2`, whose
      silver predictions now exist (`results/final/silver/`, Session 19)
- [x] Latency per dream and memory on the hardware a psychologist could have — whole dev,
      `results/app/misura_*.json`: Gemma 3 Q4_K_M 4.5 s median and 4.7 GB on CPU, 2.6 s and
      3.2 GB on the Mac's GPU; Gemma 4 Q4_K_M 12.7 s and 13.2 GB on CPU, 9.1 s and 8.1 GB on
      the GPU; T5Gemma 2 int8 47 s and 9.5 GB on 16 CPU threads. All within the thresholds of
      Appendix B

### Appendix B — Web app (optional, if time allows)

**Interface and architecture frozen 2026-11-01**, after a brainstorm with the author and
drafts he approved (private canvas "Oniria — bozze",
https://claude.ai/artifact/8YqkK7De4vf95deyXfKpx6). No code written yet; what follows is
the agreed design, each item to be built and, where it says so, measured first.

**First slice built 2026-11-14** (`hvdc/app/`, session of that day,
`python -m hvdc.app`): local server and page in Italian; SQLite archive outside the repository;
dreamers and dreams (paste, `.txt`, `.csv`); analysis queue with the exported GGUF models and
the Flash/Pro choice; Italian reports written by hand (`italiano.py`, a phrase for every gold
code the English decoder translates); manual correction that leaves the model's codes intact;
notes; search over text and codes; profile against the norms, provisional under 75 dreams;
trend in windows of dreams; the personal view (counts only, no norms, no codes); CSV and JSON
export, erasure of a dreamer, print to PDF; token and Host checks against other sites in the
browser. **Second round, 2026-11-15:** the optional enrichments (cast of the dreamer and places
with the text enriched *before* the model, "Pietro (my brother)", the original always kept;
the waking questionnaire as separate fields; the link to an earlier dream); the transcript
cleaner (removal only, shown struck through, the raw text kept); "Dona i miei sogni" as a
pseudonymised file reviewed by the donor, **with no recipient**, the page saying the collection
is not active; per-category reliability produced by `python -m hvdc.app.affidabilita` from the
dev predictions of each exported model (dev only). Gemma 4 12B had in fact already been
measured on the author's PC (median 12.7 s, 13.2 GB, dev Macro F1 0.486), and the full dev run
of Gemma 3 gives a median of 4.5 s and 4.7 GB at 16 threads: the cards use these, not the
10-dream partial run.

**Third round, 2026-11-15:** fonts bundled (Newsreader, Instrument Sans, OFL); the look from the
drafts (night header while analysing, ink-settling on first open, watercolour highlight,
constellation of characters) and a phone layout pass; **"Spiega"** by sentence occlusion with
llama.cpp (`spiega.py`, measured: 75 s for a 3-sentence dream on Gemma 3, about 19 s per pass,
so a typical dream is minutes; no prefix cache yet; its faithfulness is *not* measured); the
encrypted exchange file "Manda al PC" (`pacchetto.py`, AES-256-GCM, PBKDF2; written by the
phone page with WebCrypto and read by Oniria, tested end to end); audio (`audio.py`) and Italian
translation (`traduzione.py`, `misura_traduzione.py`) as **pluggable services with no transcriber
or translator installed**, the page saying so; the static site (`sito/`: landing with a
precomputed example, and the phone diary as an installable PWA, offline, with the optional
reminder switched off); drafts, **never deployed or tried**, of the two Cloudflare Workers
(`cloud/`: signalling and reminder) and of a Windows installer (`installer/`).
**Not done:** the WebRTC client on both sides (prototype first), the live reminder, the
installer built, in-app download of the model, the archive itself encrypted (SQLCipher, a
decision), translation and audio *measured*, T5Gemma 2 int8 inside the app. The model reads
**English** dreams only until the translation is measured.

**State on 2026-12-18**, checked against the code, `results/app/` and the session files
(session log of 2026-12-11 and after).
The paragraphs above are the history; the items below are the design as agreed, ticked where
built, with the changes listed here. Oniria is **released** (v1.0, 2026-12-14: `Oniria.dmg`
and `Oniria-installer.exe` in the public repository `PietroGiancristofaro2001/oniria`), the
landing page and the phone diary are online (`cloud/README.md`), the models are on Hugging
Face (`PietroGiancri/oniria-modelli`).

- **Changed from the design:** the phone records by keyboard dictation, with no transcriber
  shipped; the two views became «Per me» (one's own diary, also on the PC) and «Per le
  persone che seguo» (the psychologist's app), chosen at first start (2026-12-14); phone
  and PC are linked by a QR and a relay that never reads a dream (`cloud/PROTOCOLLO.md`)
  instead of WebRTC; a psychologist receives dreams only as an encrypted file sent by the
  dreamer; the server answers only on `127.0.0.1`, so the institution's local-network
  target is dropped (2026-12-11); the look is the night palette "Alba" (2026-12-10), not
  the notebook of the drafts.
- **Not done:** T5Gemma 2 inside the app (measured, not shipped); the app ships the **v1
  TAPT** models, not v2; the translation-quality warning (MetricX/CometKiwi); "Spiega" by
  words and with prefix reuse, and the faithfulness of the sentence map; WebGPU.
- **Built but never tried by a stranger or on a real phone:** the QR link, the morning
  reminder, the installers on another person's computer.

- [x] **The app is called Oniria.** A small Python server with a page opened in the browser
      on `localhost`. For a psychologist in private practice everything runs on their own PC,
      without a network once the model is downloaded (the one exception, optional, is the
      signalling that introduces phone and PC, below); the same program, started on one
      machine, serves an institution's local network. GGUF models through llama.cpp, T5Gemma 2
      int8 through PyTorch. Interface and reports in **Italian** (the templates of
      `hvdc/reporting/testo.py` translated by hand: deterministic, always correct)
- [x] **Screens:** add dreams (paste, `.txt`/`.csv`, audio); dreamers and their dreams; one
      dream with its report; the dreamer's profile; analysis in progress. Desktop in three
      columns, phone in one with a bottom bar
- [x] **Features of the first version:** dreams added one at a time, the profile updating with
      each; a notes field per dream and per dreamer; **manual correction of a code**, the
      profile recomputed (the corrections are the data offline active learning would need:
      future work); the trend of an index over time, in windows of dreams; search over the
      predicted codes; PDF and CSV export. Comparison between two groups **dropped**
- [x] **Flash / Pro:** the psychologist chooses Gemma 3 4B or Gemma 4 12B, with a line on what
      each costs and gives; numbers filled in with the final models. *Shipped with the v1
      TAPT models (2.5 and 7.4 GB); v2 not exported*
- [x] **Profile caution:** below 75–100 dreams the profile is shown as provisional, the range
      Domhoff and Schneider (1998) give for one individual
- [x] **Two views of one app, in the first version** (extended 2026-11-01, later the same day).
      **Personale**, for anyone keeping their own diary: the dream diary on the phone, dark and
      dim for the moment of waking, one large record button; the report as phrases; descriptive
      statistics (who appears most, emotions, settings, dreams per week, change over time);
      correction; export for the psychologist; "Dona i miei sogni". **No norms, no *h* bands, no
      HVdC codes** there: "much higher than the norm", read alone at seven in the morning, is an
      interpretation, and interpreting is the psychologist's. A line says the reading is
      automatic and can be wrong; the least reliable categories shown with more caution.
      **Professionale**: everything, norms, profile and codes included. Keeping the personal
      view descriptive also keeps it further from a medical device and from the Gemma use
      restrictions; and someone using it on their own dreams, on their own devices, is likely
      in the GDPR's personal-activity exemption (art. 2), to be verified
- [x] **Phone for the diary, PC for the analysis.** A 4B model on a phone, if it starts at all,
      would be too slow and drain the battery (not measured); so the phone records and reads,
      the user's PC (Oniria open) analyses. Analysis in the cloud stays excluded
- [~] **Sync by QR, with a file as fallback.** *Built 2026-12-13, tested locally, online since
      2026-12-14 (`cloud/README.md`), not yet tried on a real phone; the design as built is in `cloud/PROTOCOLLO.md` (the QR carries a
      shared key, which replaces the fingerprint and the confirmation word below). **Changed 2026-12-14:** the QR links only one's own
      phone to one's own PC («Per me» profile), every saved dream goes by itself, and a phone that lost its data gets every dream
      back on reconnecting; a psychologist receives dreams only by file, which the dreamer decides to send. The phone also
      keeps an encrypted backup file and reminds after 14 days of dreams stored nowhere else.* The PC shows a QR once; the phone scans it; from
      then on, whenever the phone is home and Oniria is open on the PC, new dreams go to the PC
      and reports and statistics come back, and the phone keeps a copy readable offline. The
      phone page is loaded from Oniria's HTTPS site (so the microphone and offline use work)
      and the PC page is on `localhost` (a secure context too); they cannot reach each other
      directly over plain HTTP, so they connect **peer to peer with WebRTC**, introduced by a
      small **signalling server** that never sees a dream. **Hosting, decided:** the landing page
      on Vercel; the signalling and the reminders (below) on **Cloudflare Workers**, free,
      which holds WebSocket connections (Vercel functions do not) and runs scheduled jobs every
      minute. Two hosts, each the better fit. The same channel can hand dreams to the
      psychologist. **Fallback:** "Manda al PC" builds an
      encrypted file sent through the phone's share sheet, imported on the PC, and a results
      file sent back. **A small WebRTC prototype comes first**, before anything relies on it.
      Security measures agreed:
      - a long random code, single use, expiring after 2 minutes, plus a confirmation on the PC
        showing the same word on both screens;
      - the QR carries the fingerprint of the PC's key, and the phone refuses a peer without
        it, so a tampered signalling server cannot sit in the middle;
      - the signalling server keeps no log and deletes each introduction once done, said in the
        privacy policy, and limits requests per address;
      - the app locked by PIN or fingerprint on the phone; "Dispositivi collegati" on the PC to
        unpair a lost phone;
      - the phone page served from the site is the weakest point (a tampered site could serve
        a page that leaks dreams): open source, signed releases, integrity checks.

      **iPhone:** Safari deletes the storage of sites unused for 7 days unless they are added to
      the Home screen, so the app guides the user to install it once; the PC keeps the main
      archive in any case
- [x] **Clean transcript, confirmed** (2026-11-01): a local noise filter before whisper.cpp,
      then fillers, stutters and words repeated twice in a row removed by simple rules
      (Whisper already drops many). **Removal only, never rewriting**: a cleaner that "fixes"
      invents content ([F3](findings.md)); no LLM here. The confirmation screen shows what was
      removed, struck through, and the user rereads, edits and confirms; the raw transcript is
      kept, since hesitations can matter to the psychologist
- [x] **Optional enrichments, the user's choice** (2026-11-01): skipping them leaves the app as
      it is; filling them in gives better codes and a better-informed psychologist, and they
      travel in the file handed over.
      - **Cast of the dreamer:** after an analysis Oniria lists new proper names ("Pietro,
        in 3 dreams: who is he?"), the user picks a role (brother, mother, friend, partner,
        colleague, stranger…), sex and age; from then on the text is **enriched before the
        model** — "Pietro" becomes "Pietro (my brother)", the way DreamBank dreamers write —
        so the model is untouched. The donation then replaces him with "[fratello]", not
        "[persona 1]", and the profile's constellation names him
      - **Places:** recurring places marked known or unknown, enriched the same way
        ("(a place I know well)"), aimed at settings, the model's least reliable category
      - **A short waking questionnaire:** nightmare yes/no, recurring dream, how they slept, how
        they felt on waking. **Separate fields, never HVdC codes**: HVdC codes an emotion only
        when stated in the dream
      - **Link to an earlier dream** ("like the one of 5 March"), so recurring themes show
      - Asking the user when the model is uncertain: rejected for now, future work

      The thesis numbers stay those of the model **without** these aids; what the cast adds is
      described apart, and a small dev check can show whether "(my brother)" helps characters
- [~] **Morning reminder** (personal view): the user sets their usual waking time, weekend
      apart if they like; at that time a notification "Cosa hai sognato?" opens the recorder
      directly, dark, one tap from waking to telling. An installed web page cannot schedule a
      notification by itself (the API that allowed it was trialled by Chrome and dropped), so a
      scheduled job on Cloudflare Workers sends a Web Push at the chosen time; on iPhone web
      push needs the app on the Home screen (iOS 16.4 and later), already asked for. The server
      holds only an anonymous push subscription and a time; the text is always the same,
      nothing personal on the lock screen; switching it off deletes the subscription. A native
      app would schedule it on the phone without a server: one more reason for that later step
- [~] **Audio:** a file or a recording in the app, transcribed locally (whisper.cpp), the text
      reviewed and corrected before the analysis. *`hvdc/app/audio.py` uses whisper if
      installed; none is shipped, and the diary relies on the keyboard's dictation*
- [x] **Dreams written in Italian.** *Measured 2026-12-11 (`results/app/traduzione/`,
      threshold fixed in `preregistrazione.json`): Opus-MT within 0.03 dev Macro F1 of the
      English text, Italian read directly not; Opus-MT is in the app. The quality warning is
      not built.* A local translator to English before the model
      (candidates: Gemma itself, NLLB, Opus-MT it-en), the translation shown beside the
      original and editable, and a warning for doubtful translations from a reference-free
      quality estimate (MetricX-24 Large, Apache 2.0; CometKiwi as the alternative).
      **Measured first**, as an "AskQE with codes" (AskQE, Ki et al. 2025, asks questions of
      the source and of the back-translation; here the HVdC codes are the questions): the dev
      dreams taken to Italian, about thirty of them translated by hand by the author to
      control for machine-translated Italian being easier than native Italian, brought back
      with each local translator, coded, and the Macro F1 lost against gold compared with a
      threshold **fixed before measuring**. Also measured: whether the quality estimate
      predicts that loss, which decides whether the warning is justified. A paid translation
      API only with the author's agreement. Building the translator into the app is light; the
      measurement is about a session
- [x] **Data kept between sessions, GDPR:** the dreams are health data (art. 9), the
      psychologist is the controller and keeps them as clinical notes. Nothing leaves the
      computer, so there is no processor or transfer. In the app: an archive **encrypted with
      a password**, pseudonyms instead of names, "delete everything of this dreamer" and
      "export everything of this dreamer" (erasure and access), no log containing dream text,
      no telemetry, fonts and scripts bundled. A sample patient notice can be provided; the
      notice itself is the psychologist's. Not a legal opinion: to be checked and cited
- [x] **"Dona i miei sogni":** creates a pseudonymized file. Names of people and places found
      locally and replaced (`[persona 1]`, `[luogo 1]`), reviewed by the donor before saving;
      HVdC codes depend on the role, not the name, so the data survive. **No receiver yet**:
      the app says the collection is not active. Collecting needs a recipient, a notice, a way
      to withdraw consent and probably an ethics committee: future work. The third parties
      named in a dream did not consent, which is why pseudonymization is required, not
      optional. A **public online version was rejected**: the author would become the
      controller of strangers' health data
- [x] **Descriptive, not diagnostic.** Under the EU medical-device rules what counts is the
      intended purpose (MDCG 2019-11); the interface never says "diagnosi", "rischio" or
      "patologia". A rule for every text in the app; to be verified
- [x] **Licences, checked 2026-11-01:** Gemma 3 derivatives may be distributed with a copy of
      the Gemma Terms, a notice of modification and the use restrictions passed on (they
      include the unlicensed practice of a profession, medical included); a licensed
      psychologist using a descriptive tool should fall outside it, stated in the app's terms.
      Gemma 4 is under Apache 2.0, confirmed on Google's Open Source Blog (2026-04-02, "Gemma 4:
      Expanding the Gemmaverse with Apache 2.0"; checked 2026-12-13); T5Gemma 2 to be checked.
      The models are published with `hvdc/app/pubblica_modelli.py`, which uploads the Gemma notice
      and the Apache text from `hvdc/app/licenze/` with them
- [x] **GPU when there is one:** llama.cpp offloads the model's layers to an NVIDIA (CUDA) or
      Apple (Metal) GPU, partially when its memory is short, detected at startup. **Found
      2026-11-01:** `hvdc/app/misura.py` never asks for offload, so every number so far is
      CPU-only; the author's PC has an NVIDIA MX250 with 2 GB, but `llama-cpp-python` and
      `torch` are installed as CPU builds. Partial offload is tried there as the realistic
      "small laptop GPU"; the 10 s GPU threshold is measured on Kaggle's T4
- [~] **Explainability on request** (asked 2026-11-01). *Built by sentence occlusion
      (`hvdc/app/spiega.py`); word refinement, prefix reuse and the faithfulness of the
      sentence map are not done:* a "Spiega" button per code shows the
      dream with the words that caused it highlighted, as in the results dashboard. Occlusion
      only: it needs forward passes alone, which llama.cpp can do on a laptop, while AttnLRP and
      gradients need backward passes. One pass gives the log-probability of every code at
      once, so a dream is explained once and "per code" filters it. **The 1-3 minute estimate
      is probably optimistic:** each forward re-reads the dream and the codes, some 250-500
      tokens, so word by word on CPU it is more likely 5-10 minutes per dream — measure on the
      author's PC first. Two remedies agreed: reuse the cached prefix (removing word *k*
      recomputes only from *k* on), and **progressive refinement**: occlude sentences first,
      shown at once, then words only inside the sentences that matter, while the time budget
      lasts. How far the sentence map agrees with the word map is measured on dev with the
      faithfulness metrics of `hvdc/xai/fedelta.py`
- [x] **Installation:** `pip` for everyone, and a **Windows installer** that carries its own
      Python (a `.bat` would need Python already installed). The model is not in the installer:
      downloaded at first start, with the Flash/Pro choice. Unsigned, so Windows warns of an
      unknown publisher; explained on the landing page
- [x] **Landing page:** static, online; what Oniria is, how it works, the privacy, the
      download and a guide, with **precomputed examples** (choose a dream, see the report,
      "Spiega" and a profile). No live demo, which would need a cloud GPU and invite real
      dreams online. The example dreams are invented, or DreamBank once its terms are checked
- [x] **Look, from the approved drafts** (*replaced by the night palette "Alba",
      2026-12-10*): by day a notebook (warm paper, Newsreader for dreams,
      Instrument Sans for the interface, blue-black ink); during the analysis the screen turns
      to night and a filling moon is the progress bar; the dream appears like ink settling,
      only the first time it is opened; "Spiega" is a watercolour highlight plus an
      underline, so it is not colour alone; the profile has a constellation of the dreamer's
      characters. Reduced-motion settings turn the animations off
- [x] Targets, decided 2026-10-27 (*met for PC and Mac; the local-network server dropped,
      WebGPU not pursued*): a PC with an NVIDIA GPU; any laptop or Mac via a GGUF
      conversion, re-scored on dev; a server inside the institution reached by the PWA over
      the local network; in the browser via WebGPU **only if** neither too slow nor unstable.
      No cloud GPU for real patients (GDPR), only for a public demo
- [x] Acceptance thresholds per target fixed before measuring: seconds per dream, distance
      from the evaluated model's dev Macro F1, failures over a batch
      **Fixed 2026-11-01:** at most 60 s per dream on a CPU-only PC, 10 s with a GPU; the
      GGUF model loses at most 0.02 dev Macro F1; at most 1 % of dreams without a readable
      output. Measured on the author's CPU-only PC and on the A40 as the upper bound.
      **Constraint found:** llama.cpp supports Gemma 3 and Gemma 4 but not T5Gemma 2, so on a
      laptop only the decoder-only models run in GGUF. **Decided:** both Gemma 3 4B (fast) and Gemma 4 12B
      (close to the best) in the app; T5Gemma 2 tried on CPU with 8-bit weights in PyTorch, and
      otherwise only on a server with a GPU.
      **How it is measured (2026-11-01):** the dev Macro F1 of each exported model on a CPU
      node of the cluster (`hpc/misura_app.sbatch`: greedy answers do not depend on the machine);
      speed and memory on the author's PC, 20 dreams per model, with the final models at the end.
      First measure, Gemma 3 v1 Q4_K_M on 10 dev dreams: 17.5 s per dream (median), 4.3 GB.
      Dev Macro F1 of the exported v1 models (whole dev, cluster CPU): Gemma 3 Q4_K_M 0.482
      against 0.465 evaluated, Gemma 4 Q4_K_M 0.486 against 0.491; unreadable outputs 0.4 % and
      0 %. Both within the thresholds; T5Gemma 2 int8 pending

---

## Phase H — Writing

### Session 22 — Results and discussion
- [ ] Ablation table with confidence intervals, and commentary
- [ ] RQ1: does specialization beat scale?
- [ ] RQ2: encoder-decoder against decoder-only, with the effect size and its uncertainty
- [ ] Value of self-training, of pre-training, of augmentation
- [ ] The collection-level performance gap, and what it says about generalization — including
      how much of the gain over the baseline is dreamer-specific convention rather than HVdC
      competence (the `Ed` case)
- [ ] Rare-class performance, honestly framed

### Session 23 — Related work, contributions, limitations
- [ ] Related work: Fogli et al. 2020, Cortal 2024, Bertolini et al. 2024 (CLPsych, DReAMy), PreDA; DreamCoder only as grey literature
- [ ] Contributions C1–C3
- [ ] **Limitations**, stated plainly: no human ceiling, so no reference for what a good score
      is; rare categories underpowered; augmentation and curriculum never isolated; results
      specific to DreamBank; parts of the baseline configuration unrecoverable
- [ ] Future work: leave-one-collection-out generalization, character grouping as an ablation,
      offline active learning, dreamer metadata, paraphrase robustness, the second baseline run
      separating format from coding error
- [ ] Proofread and format

---

## Running throughout

- [x] A commit at the end of every session, with a message that says *why*
- [x] A `reports/` entry per session that produces findings
- [x] Every training run logged with hyper-parameters, seed, **GPU model** and duration — the
      *identical hardware* claim requires evidence, and Colab does not always give the same card.
      The card per run is in the run histories, summed in [`compute_report.md`](../reports/compute_report.md)
- [x] Tests for every new module; the suite green before each commit
- [x] `checkpoints/` stays out of git — see `.gitignore`

---

## Where the risk is

| Risk | Session | Mitigation |
|---|---|---|
| Constrained decoding incompatible with the stack | 8 | Spike before any training; fallbacks identified |
| Pseudo-labelling exceeds the session limit | 15 | Throughput measured first; 5,000-dream pilot; resumable writes |
| Self-training does not help | 16 | Pre-registered rule; a negative result is reportable |
| Rare-class comparisons inconclusive | 18 | Declared in advance; bootstrap intervals; cross-validation decided at Session 14 |
| A run lands on a different card | all | `hpc/env.sh` refuses anything but an A40; the card and node are recorded per run |
| The HPC account expires (28 Feb 2027) | 12–21 | GPU work scheduled well before; outputs copied off the cluster as they are produced |
| T5Gemma 2 has no Unsloth path | 8, 12, 13 | HuggingFace + PEFT for all three, so the framework stays uniform — verified in the spike |

Rough total for three models with self-training: **35–50 GPU hours** on a T4-class card. The
work runs on the A40s of HPC@PoliTO, at no hourly cost; the binding constraints are the
24-hour limit per job on `gpu_a40` and the account's expiry on 28 February 2027, not money.

These are estimates derived from model size and data volume, **not measurements**, and the
Session 8 throughput figures were taken on a T4. The first TAPT epoch of Gemma 3 on the A40
replaces them before Gemma 4 is launched.
