# Baseline audit

An audit of the Claude few-shot baseline: what exists, what works, what is broken, and what
is missing. All figures were measured on the code and data **as they stood when the audit was
written**, and are kept unchanged as a record.

> **Status.** Defects D1–D5 are fixed and recommendations 1–4 implemented; see the commits
> rewriting `hvdc/eval/` and `hvdc/baseline/format.py`. Current numbers are in
> [`reports/baseline_report.md`](baseline_report.md); the method is documented in
> [`docs/baseline_documentation.md`](../docs/baseline_documentation.md). Two items remain
> open: a second run separating format error from coding error (recommendation 6), and the
> unrecoverable parts of the run configuration (recommendation 5).

**Headline finding.** The baseline's interaction scores are substantially an artifact of the
evaluation harness, not of the model. The skill instructs Claude to emit interaction codes in
the manual's notation (`1MSA A3>D`); Claude complied; the normalizer does not recognize that
notation and leaves **60 % of all interaction predictions unconverted**, where they can only
count as false positives. Fixing the normalizer alone raises Macro F1 from 0.279 to 0.297,
and roughly doubles the F1 of SEX and GF.

---

## 1. Inventory

| Artefact | Location | Size |
|---|---|---|
| Raw Claude outputs | `results/baseline/raw_batches/` | 37 JSON files, 1,854 predictions |
| Normalized predictions | `results/baseline/predictions.csv` | 1,854 rows |
| Per-dream metrics | `results/baseline/metrics_per_dream.csv` | 1,845 rows |
| Aggregate report | `reports/baseline_report.md` | prose only |
| Normalizer | `hvdc/baseline/format.py` | 160 lines |
| Evaluator | `hvdc/baseline/evaluate.py` | 137 lines |
| Metrics | `hvdc/eval/metrics.py` | 110 lines |
| Skill | `skills/skill.md`, `skills/hvdc_dream_coder.skill` | SKILL.md 3.4 KB + manual 17 KB + 3 examples 3.8 KB |

**Batch structure.** Batches 001–017 cover the four individual-dreamer collections (9
annotated categories); batches 018–037 cover the two normative collections (13 categories).
35 batches hold 50 dreams; batch 017 holds 59 and batch 037 holds 45. The documented
"37 × 50 = 1,850" is therefore wrong: the real total is 1,854.

---

## 2. What is solid

- **Complete coverage.** All 1,845 gold dreams have a prediction. No duplicate `dream_id`
  across batches. Nothing was silently skipped.
- **Independent sessions per batch.** Resetting the context for every batch of 50 is the
  right call: it avoids context-length degradation and cross-contamination of coding
  decisions between dreams. This is a genuine methodological strength and should be stated
  as such in the thesis.
- **The skill is well built.** A complete operational manual, an explicit workflow, a strict
  output rule, and targeted reminders for the error-prone rules (dreamer never in CHAR, no
  emotion inference, SUCC/FAIL requires deliberate effort).
- **Independent validation of the parser.** Our gold parse yields 1,845 dreams, exactly
  matching the reference `data/raw/dreambank_parsed.csv`. The XML conversion is confirmed
  correct by a source we did not produce.

---

## 3. Defects, by impact

### D1 — The normalizer does not recognize the notation the skill prescribes

**Severity: high.** `skills/skill.md` tells Claude:

> Syntax for interactions (AGG, FRI, SEX, ACT): `[Agent][Subclass][Symbol][Recipient]`

Claude complied. `hvdc/baseline/format.py::parse_interaction` splits on `>` and expects the
subclass to be a separate field; when the subclass is attached to the agent — which is what
the instruction asks for — no branch matches and the code is returned **unchanged**.

**1,644 of 2,758 predicted interaction codes (60 %) are never converted.** Shape breakdown:

| Count | Shape | Example | Recoverable? |
|---|---|---|---|
| 538 | `CHAR SUB> D` | `1MSA A3>D` | yes — the prescribed notation |
| 225 | `CHAR` alone | `2FUA` | no — no subclass, malformed |
| 134 | `SUB>` alone | `A3>` | no — no participants |
| 125 | `D` alone | `D` | no |
| 107 | `CHAR SUB> CHAR` | `1FUA A7>1MIB` | yes |
| 66 | `D SUB> CHAR` | `D A7> 2JPA` | yes |
| 60 | `D SUB= CHAR` | `DS3=1MPA` | yes |
| 34 | `CHAR> D` | `2MKA>D` | partly — subclass missing |
| 28 | `Q SUB> D` | `QA7>D` | yes |

Roughly half are recoverable by a correct parser; the rest are genuinely malformed model
output and should be counted as errors — but counted knowingly, not by accident.

### D2 — The direction symbol is hardcoded

`parse_interaction` ends with:

```python
return f"{level}>|{init}|{rec}"
```

The symbol is always `>`. The gold corpus contains **494 interaction codes (14.8 %)** with
`R` (reciprocated), `=` (mutual) or `*` (self-directed). Every one of them is **impossible to
match by construction**, regardless of how well the model coded the dream. Confirmed: the
normalized predictions contain zero non-`>` symbols.

### D3 — Good Fortune is not handled at all

The `elif` chain in `format_codes` covers `char/set/obj/mod`, `agg/fri/sex`, `emot`, `mf`,
`fail/succ`, `act` — and then `else`. **`gf` is missing**, so it falls through unchanged:
`GF, D` is compared against a gold value of `D`. Fixing this single omission takes GF from
F1 0.189 to 0.284.

### D4 — Internal spaces are never stripped

`c.strip()` removes only leading and trailing whitespace. **1,167 predicted codes (5.6 %)
contain internal spaces** — `1FO A`, `1MPP F4>D` — and 22 of the 37 batches are affected.
Batch 017 is nearly destroyed: 287 of its 289 codes contain a space.

### D5 — Nine hallucinated predictions

Batch 017 contains predictions for `emma_1993-009` through `emma_1993-017`. **These dreams do
not exist** — not in the gold XML, not in the reference CSV, nowhere. The `emma_1993` series
ends at `-008`. Claude invented nine dream identifiers and produced plausible-looking codes
for them.

They are silently discarded by the inner join in `evaluate.py`, so the metrics are not
corrupted — but nothing detects or reports them, and nobody knew they were there.

### D6 — Format drift is far more widespread than documented

Documentation names batches 003, 007 and 011. Measured reality:

| Defect | Batches affected |
|---|---|
| Internal spaces in codes | **22 of 37** |
| Interaction syntax without the category letter | 8 batches (030 uses it exclusively) |
| Response wrapped in an object instead of a bare list | 2 batches |
| Emotions with no comma separator | 9 batches |

Format drift is not a handful of anomalies. It is the normal condition of the output, which
strengthens rather than weakens the argument for constrained decoding.

### D7 — One session ignored the scope instruction

Batch 002 emitted **453 ACT/SET/OBJ/MOD codes** for Barb Sanders dreams, which are annotated
for 9 categories only. The other sixteen 9-category batches emitted zero.

*Corrected after the audit was written*: the prompt **did** specify the annotation scope per
batch — 9 categories for the individual-dreamer collections, 13 for the normative ones. So
this is not a missing instruction but a single session out of thirty-seven failing to follow
one it was given. Harmless for the metrics, since the evaluator excludes those categories, but
a more interesting datum than originally recorded: it measures the reliability of few-shot
instruction across independent sessions.

---

## 4. Measured cost of the defects

Corpus-level F1, current normalizer versus a corrected one that strips spaces, parses the
prescribed interaction notation, preserves the direction symbol, and handles GF:

| Category | Current | Corrected | Δ |
|---|---|---|---|
| **GF** | 0.189 | **0.284** | +0.095 |
| **SEX** | 0.052 | **0.104** | +0.052 |
| **AGG** | 0.062 | **0.103** | +0.041 |
| **FRI** | 0.060 | **0.089** | +0.029 |
| CHAR | 0.379 | 0.390 | +0.011 |
| FAIL | 0.358 | 0.363 | +0.005 |
| others | — | — | ≈ 0 |
| **Macro F1 (13 cat)** | **0.279** | **0.297** | **+0.018** |

The absolute gain is modest because the baseline is genuinely weak — which is the expected
result and good for the thesis argument. But the *relative* gain on the interaction
categories is large (SEX doubles, AGG +65 %), and reporting a number depressed by a harness
bug would be a real methodological error in the comparison against the fine-tuned models.

---

## 5. What is missing

**In the code**

- No validation of normalizer output. A code that fails to convert is indistinguishable from
  a code the model got wrong.
- No normalization-coverage report. The 60 % failure rate of D1 was invisible.
- No check that predicted `dream_id`s exist. D5 went unnoticed.
- No tests.
- No raw-versus-cleaned comparison, although the documentation promises it and it is the
  quantitative form of the "format errors, not coding errors" finding.

**In the documentation** (`docs/baseline_documentation.md`)

- §5.3 describes a four-module pipeline — `normalizer.py`, `parser.py`, `metrics.py`,
  `pipeline.py`. **None of them exists.** The real code is `hvdc/baseline/format.py` plus
  `hvdc/eval/metrics.py`.
- §6 lists **Hamming Loss** and **Levenshtein Similarity** among the metrics used. Neither is
  implemented.
- §1 calls the baseline "zero-shot" while §3.3 describes three few-shot examples.
- §1 names FLAN-T5-Large as the target model, superseded by T5Gemma 2 and Qwen3.5 9B.
- Coverage is stated as 1,850 dreams; it is 1,854 across two irregular batches.
- Nothing on cost, token usage or wall-clock time — all of which belong in a thesis that
  argues a small specialized model is preferable to a frontier API.

**Reproducibility**

*Largely resolved after the audit was written.* The batch input CSVs were recovered and are in
`results/baseline/input_batches/` (not published: they contain the dream texts); the configuration is
Claude Sonnet 4.6 at temperature 0, with the skill carrying the task specification. What
remains unrecoverable — session dates, the per-batch message wording, token usage and cost —
is listed in [`docs/baseline_documentation.md` §8](../docs/baseline_documentation.md).

---

## 6. Recommendations

Ordered by value per unit of effort.

1. **Rewrite the normalizer as a grammar-driven parser** against
   [`docs/code_syntax.md`](../docs/code_syntax.md), accepting every notation observed in the
   batches and emitting canonical form. Preserve the direction symbol. Handle GF. Strip
   internal whitespace. *Fixes D1–D4.*
2. **Report normalization coverage before reporting metrics**: how many codes converted, how
   many were left unparsed, broken down by category and batch. A model score computed over
   40 %-converted interactions is not interpretable without it.
3. **Validate predictions against the gold index** and report unknown `dream_id`s instead of
   dropping them silently. *Fixes D5.*
4. **Publish raw-versus-cleaned metrics.** The gap between them *is* diagnostic finding 1,
   and right now it is asserted rather than measured.
5. **Reconstruct what can be reconstructed of the run configuration** — model version, date,
   the input CSV format — and record explicitly what is unrecoverable. Better an honest
   limitation than a silent one.
6. **Consider a second baseline run that asks for canonical pipe notation directly.** The
   difference between the two runs would cleanly separate *format* error from *coding* error
   — which is exactly the claim the thesis makes about the baseline, currently supported only
   by the effect of a cleaning pass. This is the highest-value optional experiment, and it is
   cheap.
7. ~~Exclude non-annotated categories from the prompt for 9-category dreams.~~ **Already
   done** — the scope was specified per batch. D7 is a session that disregarded the
   instruction, not a gap in it, and nothing in the harness can prevent that.

Items 1–4 are corrections and should be done before any model is compared against this
baseline. Items 5–7 are improvements.
