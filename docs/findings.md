# Findings

Noteworthy results and observations worth citing in the thesis: things that were discovered
rather than planned, and that would otherwise survive only in commit messages.

**Format.** One entry per finding: what it is, the evidence, and where it belongs in the
thesis. Keep entries short — the detail lives in the report or the code that produced them.
Add a new entry whenever an analysis turns up something that changes an interpretation, not
merely something that confirms an expectation.

---

## F1 — The `Ed` collection: perfectly predictable, worst score

**What.** All 143 dreams in `Ed: dreams of his late wife` are about the same person, so the
gold character list is the same single code in every one: `1FWA` — one female adult, wife. It
is the most predictable collection in the corpus. The baseline scores **worst** on it.

**Evidence.** Claude predicts `1FKA` (known adult female) 142 times out of 143, and `1FWA`
only 14 times: it codes the wife as an acquaintance. CHAR exact F1 on `Ed` is **0.0705**, the
lowest of the six collections. The structural sub-metrics separate the two things: count
0.710, gender 0.717, age 0.722 — **identity 0.071**. One slot wrong, the same way, every time.

**Where it belongs.**
- *Results* — the clearest single illustration that exact match understates performance.
- *Discussion* — a fine-tuned model that sees `Ed` dreams in training will learn that constant
  immediately and jump from near zero to near perfect on 7.8 % of the corpus. What it will
  have learned is **a convention specific to one dreamer**, not how to code dreams, and the
  gain flows straight into the comparison that answers RQ1. It has to be reported, not
  absorbed.
- *Future work* — motivates a leave-one-collection-out analysis: does the system work on a
  patient it has never seen?

---

## F2 — Format error, not comprehension error, quantified

**What.** The claim that most of the baseline's apparent error is syntax rather than
understanding is usually asserted from the effect of a cleaning pass. That conflates *the
model knew the answer* with *our parser is good*. Decomposing the normalizer by transformation
separates them.

**Evidence.** Normalization takes Macro F1 from 0.1815 to 0.3249. Of that +0.1434:

| Transformation | Δ | Share |
|---|---|---|
| Format rewriting — spaces, separators, field order, prefixes | +0.1053 | **73.4 %** |
| Recomposing codes split across list entries | +0.0350 | 24.4 % |
| Repairs — homoglyphs, five-character truncation | +0.0023 | 1.6 % |
| Discarding a spurious constant field | +0.0008 | 0.5 % |

Format rewriting is **bijective**: subclass, symbol, initiator and recipient were all already
in the model's output. Recomposition introduces no choice either, because the grammar admits
only one valid reading of adjacent entries. The only stage that genuinely decides anything is
the five-character truncation, worth 1.6 %.

**Where it belongs.** *Results*, as the quantitative form of the diagnostic claim, and as the
pre-emptive answer to the obvious question — *how do you know it isn't your parser?* Regenerated
by `python run.py baseline evaluate`; the table is in `reports/baseline_report.md`.

---

## F3 — Converting more codes made the score worse

**What.** While rewriting the normalizer, a branch that turned `V>D` into `V|D` — silently
dropping the direction symbol — was removed. Conversion coverage went *down*; Macro F1 went
*up*, from 0.3202 to 0.3240.

**Evidence.** The branch was inventing a non-interactive activity the model had never
expressed, to satisfy the output format.

**Where it belongs.** *Discussion of constrained decoding.* Conformity is not the objective. A
constraint that forces a valid but wrong code is not an improvement, and the temptation to
maximize the share of well-formed output is a trap. This is a concrete, measured instance of a
principle that is usually only stated.

---

## F4 — Nine fabricated dreams in the baseline output

**What.** The baseline produced 1,854 predictions for 1,845 inputs. The nine extra —
`emma_1993-009` through `emma_1993-017`, in batch 017 — refer to dreams that do not exist in
any source: the `emma_1993` series ends at `-008`. The model invented the identifiers and
produced plausible codes for them.

**Evidence.** Absent from the gold XML, from the reference `dreambank_parsed.csv`, and from
the input CSV given to the model. An inner join on `dream_id` had been silently discarding
them, so the metrics were never affected — but nothing detected or reported them.

**Where it belongs.** *Baseline analysis*, as a failure mode of frontier LLMs on batch tasks
that is distinct from coding error, and as an argument for validating identifiers rather than
joining on them. The evaluator now reports unknown `dream_id`s explicitly.

---

## F5 — Format drift is the normal condition, not an anomaly

**What.** Independent sessions given the same skill serialized the same information
differently.

**Evidence.** Internal spaces inside codes in **22 of 37** batches — in batch 017, 287 codes
out of 289. Interaction syntax without the category letter in 8 batches. The response wrapped
in an object rather than a list in 2. One batch out of 37 emitted categories it had been
explicitly told to skip.

**Where it belongs.** *Motivation for constrained decoding.* The earlier documentation named
three anomalous batches; the reality is that drift is the default. That strengthens the
argument rather than weakening it. Also *Discussion*, on the reliability of few-shot
instruction across independent sessions.

---

## F6 — Two of the three "zero-F1 batches" were a pipeline bug

**What.** The original documentation attributed the collapse of batches 003, 007 and 011 to
model format drift. For two of the three it was a defect in the (now lost) cleaning pipeline.

**Evidence.** Those two batches are the only ones where the model wrapped its response in an
object. The pipeline iterated over the dictionary's keys, so `batch_id`, `n_dreams`,
`excluded_categories` and `dreams` were written out as if they were dreams, with empty codes.
The 100 dreams of those batches became 9: **91 lost silently**. Their raw output is clean.

**Where it belongs.** *Baseline analysis*, corrected. Also a methodological note: an
evaluation that does not check its own record count can lose 5 % of the corpus without
anyone noticing.

---

## F7 — Exact match understates character coding by roughly half

**What.** Character codes have four positions, and two codes differing in one position count
as a total miss under exact match.

**Evidence.** Baseline CHAR: exact F1 **0.3839**, structural macro F1 **0.7067**. Per position:
count 0.761, gender 0.730, age 0.710, identity 0.537. The same pattern holds for the
interaction categories — AGG 0.132 exact against 0.425 structural.

**Where it belongs.** *Metrics*, as the justification for reporting structural sub-metrics
alongside exact match, and *Results*, where the two numbers tell different stories about the
same system.

---

## F8 — The silver corpus contains the entire gold corpus

**What.** The public DreamBank export is a superset of the annotated corpus: all 1,845 gold
dreams appear in it.

**Evidence.** Matching on normalized text gives an intersection of **1,845 out of 1,845**.
Removing them, plus one duplicate internal to the silver export, leaves **17,585** genuinely
unannotated dreams rather than the ~18,000 assumed. Produced by `python run.py data dedup`;
every removed row is listed in `data/processed/silver_dedup_removed.txt`.

**Where it belongs.** *Method*, as a mandatory deduplication step: without it the models would
be pre-trained on the text of their own test set and would later pseudo-label dreams they had
memorized, invalidating both the v1→v2 comparison and the final evaluation. Worth stating
because the trap is invisible — nothing in either file suggests the overlap.

---

## F9 — Three constructs of the manual never occur in the data

**What.** The HVdC manual documents consequence codes in parentheses for outcomes, a temporal
modifier `T` and a negative modifier `N` without polarity, and a `{` linker for multiple
interaction subclasses.

**Evidence.** Zero occurrences of each across all 25,017 gold codes. The baseline, following
the manual, emitted `T` 133 times and `N` 90 times — codes that can never match.

**Where it belongs.** *Method*, defining the target output space, and *Limitations*: whether
the export omits them or the annotators never used them is an open question. Either way they
are outside what any model should be asked to produce.

---

## F10 — Matching the two exports on `dream_id` silently loses 250 dreams

**What.** The obvious way to deduplicate silver against gold is to join on `dream_id`. It
appears to work — and quietly misses one collection out of six.

**Evidence.** Five of the six gold collections carry identical identifiers in both exports
(`Bea 1`, `Ed`, `Emma`, both `Hall/VdC Norms`: 1,595 ids in common). `Barb Sanders: baseline`
carries **zero**: in the public export those 250 dreams sit under the collection name
`Barb Sanders` with an unrelated id scheme. Matching on normalized text instead recovers all
250, in a clean one-to-one mapping — no gold dream matches more than one silver dream.

A second detail makes even exact text matching insufficient on its own: `norms-m_0174` differs
between the two exports by a single missing space mid-word (`boat something` versus
`boatsomething`). A comparison key that discards whitespace along with case and punctuation
recovers it while remaining an exact match, so no similarity threshold has to be chosen or
defended. It is safe because it was checked: the key collapses no two distinct gold dreams.

**Where it belongs.** *Method*, as the justification for how deduplication is performed — and
as a caution for anyone reproducing the work on the same public data, since a join on
identifiers looks successful and leaves 13.5 % of the gold corpus in the pre-training set.

---

## F11 — After deduplication the silver corpus contains no normative text at all

**What.** Deduplication does not thin the silver corpus uniformly. Three collections vanish
from it completely, and two of them are the entire 13-category portion of the gold.

**Evidence.** `Hall/VdC Norms: Female` (490 dreams), `Hall/VdC Norms: Male` (491) and
`Ed: dreams of his late wife` (143) were annotated in full, so nothing of them survives in
`silver_clean.csv`. The individual-dreamer series survive largely intact — `Barb Sanders`
3,116 → 2,866, `Emma` 1,221 → 921, `Bea 1` 223 → 52. The clean silver corpus therefore falls
from 60 collections to 57 and is composed almost entirely of long single-dreamer series.

**Where it belongs.** *Method* and *Discussion*, as a stated limit of task-adaptive
pre-training: the text it adapts to is not a sample of the evaluation distribution. The 981
normative dreams are 53 % of the gold corpus and the only ones carrying `mod`, `obj`, `act`
and `set`, and TAPT sees none of their register — normative reports are one dream per
participant, collected under instruction, and read differently from a decades-long personal
series. It gives a concrete reason for a flat TAPT result should one occur, and it is a reason
to read the perplexity delta on a held-out silver subset as *adaptation to dream diaries*
rather than *adaptation to the task*.

---

## F12 — Constrained decoding guarantees the grammar, not termination

**What.** Constraining generation to a JSON schema does not guarantee valid JSON. The
constraint governs the structure around the values, not the values themselves, so a field
typed as a list of free strings leaves the model free to generate indefinitely inside a string
and hit the token limit with the object still open. What is emitted is then truncated, and
therefore invalid — despite the constraint having been applied correctly throughout.

**Evidence.** T5Gemma 2 270M, untrained, `outlines` 1.3.3, `max_new_tokens=256`, five dreams
constrained to the HVdC schema. Output lengths in tokens: **278, 6, 6, 6, 272**. The three
short outputs are empty lists (`{"gf":[]}`) and parse; the two long ones open a string and
fill it with noise until the budget runs out:

```
{"succ":[">ileobj...  TVA sillons decrire :]onX...
```

Three of five parsed as JSON. The structure `{"succ":[` is well-formed throughout — the
constraint is working; it simply has no reason to end an unbounded string.

**Where it belongs.** *Method*, as the reason the output type is not a free string: the HVdC
grammar is already expressed as regular expressions in `hvdc/eval/codes.py`, and bounding the
repetition of `+`-joined actors (5 at most in the gold, 99.9 % at 3 or fewer) makes the
language finite, which forces closure. Also *Discussion*, because it qualifies a claim usually
made too broadly in the literature — "constrained decoding guarantees valid output" holds for
the grammar, not for the generation completing within a budget.

Replicated three times on different dreams: output lengths `[278,6,6,6,272]`,
`[279,6,6,276,6]`, `[6,6,270,6,6]`, three to four of five parsing each time. The two modes are
stable, not an artefact of one sample.

**The fix, and the evidence it works.** Bounding the language forces closure. Giving the field
a pattern from the grammar and the list a cap — expressed inside the pydantic schema, not as a
separate regex — yields **5/5 valid, 5/5 schema-conformant, and every output 6 tokens long** on
the same model and prompts. The constraint has to make the language finite; it is not enough
for it to make the language well-formed.

**A practical limit of the tooling, found by bisecting the constructs.** `outlines` 1.3.3
cannot build its automaton from a hand-written regex containing a literal brace, on this
tokenizer. Working up from the trivial: a three-digit number, a four-letter word, a bare
character code, a quoted four-letter word and a one-element list are all accepted; an object
as small as `{"a": 1}` is **rejected** with *"Found no transitions from state 128"*, and so is
the full object. The failure is the brace, not the complexity of the grammar — the same object
is produced without difficulty when the constraint goes through the JSON-schema path, which
builds the automaton differently. **Constraints must therefore be expressed as a pydantic
schema, never as a hand-written regex.** Worth recording because the error message names the
vocabulary and points nowhere near the cause.

**Overhead.** **1.44x per generated token**, measured on Gemma 3 4B, the only case producing
enough tokens (331 over three dreams) for the ratio to mean anything. T5Gemma 2 and Gemma 4
emit 25 and 18 tokens under the constraint, so their per-token figures are dominated by fixed
costs and the report says so rather than printing them as measurements. The earlier values of
1.08x and 1.12x came from runs whose logits were NaN ([F13](findings.md)) and are void. Per *dream* the constrained run
looks faster, but that comparison is meaningless: an untrained model never emits EOS, so free
generation always runs to the token limit while the constrained one stops when the schema is
satisfied. The per-token figure is the honest one.

All measured on T5Gemma 2 270M, the proxy sharing the architecture class of the 4B-4B
checkpoint. Whether constraining to the HVdC grammar *improves accuracy* is deliberately not
settled here — the hypothesis is pre-registered against Session 13 in the roadmap, and
[F3](findings.md) is the reason to expect it may not.

---

## F13 — 8-bit quantization silently breaks Gemma 3, and 4-bit does not

**What.** Loading Gemma 3 4B with `bitsandbytes` `load_in_8bit=True` produces **NaN logits**.
The model does not crash and generation does not stop: under greedy decoding it emits
well-formed text, and under a constrained decoder it emits schema-valid JSON. All of it is
produced from a distribution carrying no information. The failure is silent, and every
measurement taken downstream of it is void.

**Evidence.** Three configurations, one variable moved at a time, same model, prompts and card:

| weights | compute | logits | free-generation output | VRAM |
|---|---|---|---|---|
| none | bf16 | healthy | English about the dream | ~8.6 GiB |
| **int8** | **fp16** | **NaN** | `شنoqoudтпlizenerkpfjegtifiz` | 4.67 GiB |
| NF4 (4-bit) | bf16 | healthy, `[-14.2, 18.9]` | `{"dream": "Playing tennis with a former neighbor..."` | **3.02 GiB** |

NF4 compresses *twice as hard* as int8 and works, so compression is not the cause. The only
variable tracking the failure is the compute dtype: `LLM.int8` casts activations to fp16 by
construction and exposes no compute dtype option, while the 4-bit path accepts
`bnb_4bit_compute_dtype`. Gemma is trained in bfloat16 and its activations overflow fp16.

**How it surfaced, and why that matters.** Not as a wrong number but as a `device-side assert`
inside `torch.multinomial`, which rejects a distribution containing NaN. Switching to greedy
decoding removed the crash and produced valid output — it had removed the *symptom*, and would
have carried a silently broken model into every result. It was caught only because a check
looked at the logits themselves. **Any quantized model should have its logits inspected once
before it is trusted**, since the failure mode is plausible output rather than an error.

**Where it belongs.** *Method*, as the justification for NF4 with bf16 compute; and
*Limitations*, since 4-bit is more aggressive compression than the design first assumed —
mitigated by this being QLoRA's own configuration, and by nothing having been traded, as int8
was both broken and larger. Also worth reporting as a practical caution: the constraint is a
property of the library, not of the GPU, so it would have reproduced identically on the rented
card.

---

## F14 — LoRA lands on the vision tower, in a different proportion for each model

**What.** Targeting LoRA by module name attaches adapters to the vision tower as well as the
language model, because the projections are named identically in both. The fraction differs
per model, so the three systems do not dedicate the same share of their adapter budget to the
task — which is precisely the variable the one-family design exists to hold constant.

**Evidence.** Same LoRA configuration (r=16, the seven usual projections) on all three:

| | adapters | on the vision tower |
|---|---|---|
| Gemma 3 4B | 638 | **162 (25.4 %)** |
| T5Gemma 2 4B-4B | 1114 | **162 (14.5 %)** |
| Gemma 4 12B | 656 | 0 |

A quarter of Gemma 3's adapters train a modality the task never uses; T5Gemma 2 spends a
seventh; Gemma 4 spends none, its towers not matching the same names. The branch breakdown
confirms where they land: `encoder.vision_tower` for T5Gemma 2, `vision_tower.encoder` for
Gemma 3.

**Why it matters more than the waste.** RQ2 compares an encoder-decoder against the
decoder-only it was derived from. Leaving this alone, the comparison runs between a model with
85.5 % of its adapters on the task and one with 74.6 %, and any difference is partly a
difference in effective capacity rather than in architecture. The absolute waste is a
secondary concern; the asymmetry is the problem.

**Where it belongs.** *Method*, as the reason `target_modules` is restricted to the language
model rather than given as bare suffixes. Also as a caution worth stating plainly: the usual
LoRA recipe of listing projection names was written for text-only models, and silently does
something different on a multimodal checkpoint. Nothing in the training logs would have shown
it — the loss decreases either way.

---

## F15 — The three models share one tokenizer, exactly

**What.** T5Gemma 2 4B-4B, Gemma 3 4B and Gemma 4 12B do not merely belong to one family: they
encode text identically, token for token. A single `max_length` therefore governs all three,
and token counts are comparable across them without correction.

**Evidence.** Same `GemmaTokenizer` class and the same `vocab_size` of 262,144 in all three.
Encoding plain text, a full prompt and a serialized HVdC target yields identical id sequences
in every case. The reported `len()` differs — 262,145 for Gemma 3 against 262,144 for the other
two — but that counts added special tokens (6,415, 6,414 and 24 respectively), which play no
part in encoding ordinary text. Verified by comparison, not inferred: every length statistic
in [`tokenization_report.md`](../reports/tokenization_report.md) came out identical to the last
digit across the three, which is equally consistent with a bug in the measuring code.

**Where it belongs.** *Method*, strengthening the reason for choosing one family: the models
are not just related, they read the input the same way, so neither the sequence budget nor the
tokenization is a free variable between architectures. Also a small practical gain — the
tokenization analysis needs running once, not once per model.

---

## F16 — The 13-category target is nearly twice the 9-category one

**What.** The serialized target for a normative dream averages **114 tokens**, against **67**
for an individual-dreamer dream. The four extra categories — `mod`, `obj`, `act`, `set` — do not
add a third of the output, they add three quarters of it.

**Evidence.** Measured over the gold corpus with the shared tokenizer: 9-category dreams
average 67.5 tokens (median 61, max 246), 13-category dreams 114.1 (median 107, max 263).
Consistent with the category count distributions — `obj` and `act` are the two densest
categories, reaching 20 and 21 codes in a single dream where the nine common ones rarely pass 8.

**Where it belongs.** *Method*, as a reason the two output schemas are not merely a correctness
matter but a cost one: a training batch mixing the two scopes has targets of very different
length, and padding to the longer wastes a substantial share of the budget on the 864
9-category dreams, 47 % of the corpus. Worth considering when batching is designed at Session
13 — grouping by scope would reduce padding measurably. The input:output ratio is 1.91:1
overall, so output length is not a minor term in throughput.

---

## F17 — Four categories carry almost no statistical power in test

**What.** The 20 % test fold contains **20 positive instances of `gf`, 27 of `succ`, 29 of
`fail` and 36 of `sex`**. Those counts are the denominator of every confidence interval
reported for those categories, and at that size the interval is wide enough that a difference
between two models is not separable from noise.

**Evidence.** From the stratified split, which distributes them as evenly as the corpus allows:
the shortage is in the data, not the split. `succ` appears in 3 of Emma's 300 dreams and in
none of Ed's 143; `gf` in 5 of Barb Sanders' 250. Nine categories have between 138 and 356
positives in test; these four have fewer than 40.

**Where it belongs.** *Results*, as the reason per-category comparisons are reported with their
intervals rather than as point estimates, and *Limitations*. It also bears on the primary
metric: corpus-level Macro F1 averages over 13 categories, four of which are estimated from
fewer than 40 instances, so part of its variance comes from there rather than from any
difference between systems. Worth stating before the numbers arrive, not after — the same
reason the cross-validation rule was fixed in advance at Session 14, which this gives a
concrete argument for.

---

## F18 — The observed maximum is the wrong estimator for a decoding cap

**What.** The list cap in the constrained-decoding schema was 24, taken as the largest number
of codes any category reaches in one dream — 21 for `act` — plus a little room. Two things are
wrong with it. It is measured on the **whole corpus, test set included**, so a test-set
statistic reaches a hyperparameter of the model being tested. And the estimator itself is the
wrong one: a sample maximum is not a population extreme, and the test fold is larger than the
train fold, so the largest dream in test is *expected* to exceed the largest in train.

**Evidence.** Measured on the train fold alone: the maximum is **18** (`obj`); on dev it is 17
(`act`); on the corpus it is 21 (`act`). A cap set at the train maximum would therefore have
truncated the corpus's longest dream, which lies outside train. The cap is now derived from the
train fold with a factor fixed in advance — `MAX_CODICI = 36` in `hvdc/config.py` — and
verified, not chosen, against dev: 0 dreams truncated.

**Why a generous factor rather than a tight fit.** The cap exists only to make the decoder's
language finite; widening it costs nothing measurable, because a high cap does not oblige the
model to fill it. The whole penalty sits on the other side, and it is not gradual: a cap that
truncates makes the correct answer **unreachable**, turning the constraint from something that
guarantees form into something that prevents content — F3 in its most direct form. When
one side of a trade-off carries an unbounded loss and the other carries none, the quantity to
optimize is not the fit.

**Where it belongs.** *Method*, where the constrained-decoding schema is described, and as a
worked instance of the rule that every hyperparameter estimated from data is estimated on train.
The same reasoning applies to `MAX_INPUT_TOKENS` and `MAX_OUTPUT_TOKENS`, also measured on the
whole corpus — but the direction of the error is safe there: the corpus maximum is at least the
train maximum, so the window is if anything too wide rather than too narrow. The input window
was subsequently widened again, for an unrelated reason recorded in
[F19](#f19--truncation-at-768-tokens-falls-on-the-most-verbose-dreamers-not-at-random).

---

## F19 — Truncation at 768 tokens falls on the most verbose dreamers, not at random

**What.** Session 9 fixed the context window at 768 tokens, the smallest candidate that
truncates no gold dream, and recorded that 2.52 % of the silver corpus is cut — accepted as
harmless, since silver feeds unsupervised pre-training and a cut dream stays valid text. The
second half of that argument holds; the first hides something. **The 2.52 % is not spread
evenly across the corpus. It is concentrated in a handful of dreamers.**

**Evidence.** Share of each collection's dreams cut at 768, against 1024:

| Collection | at 768 | at 1024 |
|---|---:|---:|
| Melvin | **39 %** | 29 % |
| Melora | 29 % | 15 % |
| Alta: *a detailed dreamer* | 25 % | 11 % |
| Miami Home-Lab: Lab | 19 % | 13 % |

At 768 the cut reaches 31 of 57 collections; corpus-wide it is 2.52 %, against 0.99 % at 1024.

**Why it matters.** Task-adaptive pre-training exists to absorb DreamBank's narrative style. A
window that systematically removes the endings of two dreams in five from Melvin, and a quarter
of Alta's — a dreamer the corpus itself labels *detailed* — makes the model absorb least from
the dreamers who have most of it. The corpus-level percentage is reassuring precisely because it
averages over the structure that matters, which is the same shape as
[F11](#f11--after-deduplication-the-silver-corpus-contains-no-normative-text-at-all): a
removal that looks uniform in aggregate and is not.

**What changed.** The selection rule gained a second condition — no gold dream truncated **and
at most 1 % of silver** — and now yields **1024**, applied to pre-training and fine-tuning
alike. The cost is close to zero and the reason is worth recording on its own: with dynamic
padding and length-bucketed batches, compute follows the actual length of the examples, not the
cap, so raising the window is paid only on the dreams that exceeded the old one. On gold, where
no dream reaches 768 — the longest is 684 — it costs literally nothing.

**Where it belongs.** *Method*, where the context window is justified, and as the second worked
instance (with [F18](#f18--the-observed-maximum-is-the-wrong-estimator-for-a-decoding-cap)) of a
recurring pattern in this project: a hyperparameter that looks settled by an aggregate figure,
where the aggregate is the wrong statistic to look at.

---

## F20 — T5Gemma 2 ships no span-corruption scaffolding, and pays for it at the start

**What.** The encoder-decoder is trained with span corruption, the objective its architecture
was designed for. Implementing it turned out to need two things the checkpoint does not
provide, and neither is documented as missing.

**No sentinel tokens.** T5's `<extra_id_N>` are absent: T5Gemma 2 uses the Gemma tokenizer,
*exactly* — [F15](#f15--the-three-models-share-one-tokenizer-exactly) — and Gemma has never had
them. What it does have is **6,241 `<unusedN>` tokens**, reserved and never trained, which is
what the role requires: the model must learn what they mean, as it would with T5's. `<unused0>`
is id 6, a single token, distinct from `unk`. The config declares no corruption convention of
its own, so there is no native scheme to follow and the choice is ours — recorded in
`hvdc/tapt/data.py` rather than left implicit.

**No `decoder_start_token_id`.** Absent from the config, the generation config and every
sub-config. Passing `labels` to a seq2seq model makes `transformers` build `decoder_input_ids`
by shifting them right and prefixing that token; with `None` it fails. The shift is now done
explicitly in the collator, prefixed with BOS.

**The cost, which is the part that matters for the thesis.** At the first training step the
span-corruption loss is **10.29**, against 3.29 for Gemma 3 on the same dreams under causal LM.
With a vocabulary of 262,144, a model guessing uniformly would score ln(262144) ≈ **12.5** — so
T5Gemma 2 starts barely below chance. It is not a defect: the sentinel embeddings are untrained
by construction, and the model has no idea what they denote. But it means part of the TAPT
budget goes into learning the sentinel convention rather than DreamBank's style, a start-up cost
the two decoder-only models do not pay, their objective being native to them.

**The consequence for the before/after measure** (trial run, 2026-10-20). The trial run of the
whole TAPT loop — 32 dreams, two epochs, numbers not reportable — shows the shape clearly. On
the held-out set Gemma 3 goes from a perplexity of 15.75 to 14.22, a 10 % drop; T5Gemma 2
goes from **130.2 to 74.4 to 23.3**, an 82 % drop in two passes over 32 dreams. No amount of
adaptation to a writing style moves a model that far that fast: the drop is the model learning
what the sentinels ask of it. For T5Gemma 2, therefore, **the before/after delta mixes learning
the task format with adapting to dream text, and the first dominates**. It cannot be read as
adaptation to DreamBank, and the thesis does not read it that way: the T5 curve is reported
with this caveat, and whether TAPT helped T5Gemma 2 is answered by the pre-training ablation on
fine-tuned Macro F1, extended to T5Gemma 2 for this reason among others. A control measure on
non-dream text, which would separate the two, was considered and not adopted: it would need a
control corpus and its own pipeline for a secondary number, when the ablation already answers
the question that matters.

**Where it belongs.** *Method*, where the pre-training objectives are described, and
*Limitations* as a declared asymmetry in RQ2. It does not invalidate the architecture
comparison — the objectives already differ by architectural necessity, and perplexities across
the two families are not comparable ([F15](#f15--the-three-models-share-one-tokenizer-exactly)
notwithstanding) — but it is one more thing charged to the encoder-decoder's account, and
leaving it unsaid would overstate the fairness of the comparison.

---

## F21 — A transcription marker identifies one collection perfectly, in 13.6 % of the corpus

**What.** The string `[BL]` appears in the dream text of **250 of the 250 dreams** of
`Barb Sanders: baseline` — exactly once each, always as the final characters — and in **none**
of the 1,595 dreams of the other five collections. It is not the dreamer's language: it is a
transcription marker that DreamBank carries in the text field, and it is a perfect,
deterministic identifier of one collection out of six.

**Evidence.** It is present in the source XML, not introduced by our parse (750 occurrences
across the three raw files, 250 per file), and the same 250 appear in `silver_corpus.csv`,
where deduplication removed them along with their gold twins. A scan for other systematic
markers found none: the remaining bracketed strings (`[illegible]`, `[see drawing]`, `[22]`)
occur once each, and the other recurring per-collection patterns — Bea's "I dreamed that", the
29 dreams of Ed opening "Mary and I are" — are genuine stylistic regularities of the dreamer,
which is content rather than metadata.

**Why it matters, and why the baseline does not settle it.** A model fine-tuned on 1,199
examples, 13.6 % of which carry a unique token correlated with one dreamer's label
distribution, is in exactly the situation where a shortcut is learned instead of the task. The
frozen baseline shows no sign of having exploited it — that collection ranks fourth of six at
0.2405 Macro F1 — but few-shot prompting of a frontier model and gradient descent over a small
labelled set are different regimes, and the first tells us little about the second.

**What changed.** The marker is stripped where text becomes a prompt (`hvdc/prompt.py`), not in
the parser: `gold_corpus.csv` stays a faithful transcription of the source, which Session 1
validated against a reference file we did not produce, and that validation holds only while the
parse leaves the text alone. Measured after the change: 0 prompts contain it, of 250 dreams
that did.

**Where it belongs.** *Method*, as a declared preprocessing step, and *Limitations* for the
asymmetry it creates: the baseline was generated with the marker present and cannot be
regenerated. The difference is three tokens on 250 dreams and it cuts **against** the
fine-tuned models, which face the comparison with one piece of information less — so a
favourable RQ1 result is not inflated by this choice. Saying so is part of the result.

---

## F22 — TAPT overfits within one epoch on all three models: uniformly on the Gemmas, not on T5Gemma 2

**What.** In the first Gemma 3 TAPT run, held-out causal perplexity fell from 17.56 to 12.61
at the end of epoch 1 and rose at every epoch after (12.87, 13.76, 14.65, 15.65) while the
training loss kept falling (2.68 → 1.68). The selected epoch was therefore the *first* point
measured after "before", the edge of the grid: the true minimum could lie inside epoch 1,
and a per-epoch grid cannot see it.

**Evidence — it is the model, not the data.** Per-dream losses over the 880 held-out dreams:
98.4 % get worse between epoch 1 and 5; the worst 10 % carry only 24 % of the total rise; 52
of 57 collections have their minimum at epoch 1 and the other 5 at epoch 2; and the rise does
not depend on how much of a collection the model trained on (Spearman 0.12, p = 0.60, over
collections with at least 10 held-out dreams) — Barb Sanders, 23 % of the silver corpus, rises
by 22 %, in line with the rest. The silver corpus has no duplicate texts after normalization.
The rise is steepest on the shortest quarter of dreams (+77 %, against +17 % on the longest),
the signature of a model growing overconfident. The likely causes are the size of the corpus
(about 3.4 M tokens for a 4 B model) and a constant learning rate of 2e-4, not an imbalance in
what it contains.

**What changed.** Three extra candidate checkpoints inside epoch 1, at ¼, ½ and ¾, for all three
models, with the random state restored after each measurement so the trajectory is unchanged
(`FRAZIONI_PRIMA_EPOCA`, `hvdc/tapt/train.py`). The rerun gave 12.608 against 12.605, a
0.02 % gap consistent with GPU non-determinism on another node.

**What the full runs added (2026-10-22).** Numbers in
[`reports/tapt_report.md`](../reports/tapt_report.md), regenerated by `python run.py tapt
report`; the figures above are from the first Gemma 3 run.
- **The finer grid mattered.** Gemma 4 and T5Gemma 2 both reach their minimum at 0.75 of
  epoch 1, which a per-epoch grid would have missed; Gemma 3 at the end of epoch 1. The choice
  is stable under the bootstrap for all three.
- **Gemma 4 repeats Gemma 3's pattern**: almost every dream worse after the minimum, no
  relation with how much a collection weighs in the training set, the shortest dreams worst.
  Same diagnosis: the model, not the data.
- **T5Gemma 2 does not.** Fewer dreams get worse, the rise is concentrated on a minority of
  them, it is **inversely** related to a collection's weight in the training set (the
  collections it saw most rise least), and it grows with dream length instead of shrinking.
  Its training loss also stops falling after epoch 1 and drifts up, which the Gemmas' never
  does. *Hypothesis, not tested*: the constant 2e-4 learning rate is too high for the
  encoder-decoder, so what follows the minimum is instability rather than memorization. It is
  not a defect of the chosen checkpoint, which precedes it, but it is one more sign that a
  shared fixed hyper-parameter does not treat the two architectures alike.
- **Confirmed by the learning-rate grid (2026-10-23).** At 1e-4 and 5e-5 T5Gemma 2's training
  loss falls at every epoch and its held-out perplexity keeps improving through epoch 5, well
  below the 2e-4 minimum. The instability was the step size. Lower was also better for both
  Gemmas, by less. Kept at 2e-4, the TAPT ablation of Session 14 would have measured a TAPT
  that worked worse on the encoder-decoder than on the decoder-only model.
- **Final choices (2026-10-25)**: Gemma 3 at 1e-4, Gemma 4 at 5e-5, both at epoch 2;
  T5Gemma 2 at 2.5e-5, epoch 5, the lower edge of the grid, left there by a declared
  deviation because the gain had flattened below 1 %. The encoder-decoder wants a step about
  two to four times shorter than the decoder-only models' winners (5e-5 for Gemma 4, 1e-4
  for Gemma 3) — itself worth a line in *Method*, since a shared learning rate would have
  hidden it.

**Where it belongs.** *Method*, as the reason for the measurement grid; *Results*, the curve
itself. It also argues that a fixed hyper-parameter is not neutral across models, which is why
the fine-tuning search is mandatory ([knowledge_base §9](knowledge_base.md), item 7).

---

## F23 — Constrained decoding lowers the score of every fine-tuned model

**Observation (2026-10-28, dev).** On the chosen checkpoint of each model, the same 276
dreams decoded freely and under the grammar of `hvdc/finetune/schema.py`: the constraint
costs Gemma 3, T5Gemma 2 and Gemma 4 between 2.4 and 3.8 Macro F1 points, while bringing the
unparsable outputs from at most one to zero. Numbers in
[`reports/finetune_report.md`](../reports/finetune_report.md).

**On test (2026-11-09, exploratory).** Seed 42, v1 with and without TAPT, the same 369 dreams
([`final_test.md`](../reports/final_test.md), "Vincolata contro libera"): the constraint
lowers Macro F1 for all six, by 0.005 to 0.037. The interval excludes zero for two
(T5Gemma 2 without TAPT, Gemma 4 without TAPT) and touches it for a third. Free decoding
leaves no output unparsed on test either, so the constraint repairs nothing.

**Why it matters.** It was the pre-registered hypothesis of Session 13, and it is the shape of
F3: forcing conformity makes a model emit codes it would not have chosen. A fine-tuned
model has already learned the format — free decoding leaves almost nothing to repair — so the
constraint only has accuracy left to take. It also refutes the second half of the thesis'
original RQ1 hypothesis ("fine-tuning *combined with constrained decoding*").

**Where it belongs.** *Results*, next to the baseline comparison; *Discussion*, with F3, as
evidence that conformity is not the objective. Free decoding stays the reference for every
system.

---

## F24 — Gradient clipping fixes T5Gemma 2's instability but not Gemma 4's

**Observation (2026-10-28).** The first round of the grid, without clipping or warmup, saw
Gemma 4 collapse at 2e-4 and 4e-4 and T5Gemma 2 at 4e-4, while Gemma 3 never did. With
clipping at 1.0 and a 5 % warmup, the same for all, T5Gemma 2 trains at 4e-4 and Gemma 4 at
2e-4 — but Gemma 4 still collapses at 4e-4 (best epoch 1, Macro F1 0.07), and at 2e-4 with
r 64 its pre-clipping gradient norm reaches about 3·10^4, against at most about 10^2 for the
other two models anywhere in the grid.

**It recurs in v2 (2026-11-01).** In the silver phase of the two-stage v2, Gemma 4 collapses
at 4e-4 r 16 and at 2e-4 r 64 within the first epoch (pre-clipping gradient norm about
2.6·10^4 and 1.5·10^4, against 89 at 2e-4 r 16) and never recovers: by epoch 2 the gradient
is near 3, the loss flat at 1.82 in both runs, no dev output parses, and the gold phase starts
from a dead adapter (loss 3.8, Macro F1 0). The identical loss is the same degenerate state
reached on the same silver in the same order, not a bug. Gemma 3 and T5Gemma 2 do not
collapse anywhere in the v2 grid.

**Why it matters.** The 12 B decoder-only model is the most fragile at high learning rates,
the 4 B one the least. Its r 64 loss is a stability failure rather than a verdict on adapter
capacity: a lower learning rate at r 64 was not tested, and is a limitation to declare. The
fix being shared keeps the comparison fair; that it works unequally is itself a property of
the architectures.

**Where it belongs.** *Method*, with the grid; *Limitations*, for r 64 on Gemma 4.

---

## F25 — The baseline still beats every fine-tuned model on good fortune

**Observation (2026-10-28, dev minus the few-shot dream).** The fine-tuned models lead the
Claude baseline on twelve of thirteen categories, and on Macro F1 by 0.14 to 0.17, with paired
bootstrap intervals well clear of zero. The exception is `gf`, where the baseline is ahead by
about 0.2. Removing the four rarest categories (`sex`, `succ`, `gf`, `fail`, together 102
positive codes in dev, fewer than the next smallest category alone) raises the fine-tuned
models' Macro F1 by 0.04 to 0.06 and leaves the baseline's unchanged.

**Why it matters.** The rare categories are where gold examples are scarcest, so they are
where fine-tuning has least to learn from and the manual most to offer. `gf` has 14 positives
in dev (F17), so its interval is wide, but the direction is the input the Session 14
decision on targeted augmentation was waiting for.

**Where it belongs.** *Results*, per-category; Session 14, augmentation decision.

---

## F26 — Neither training nor generation is bit-exact, and the size of each is known

**Observation (2026-10-28).** The LoRA initialization of the Session 13 runs is not
reproducible: no seed is set before the adapters are created, and PyTorch's initial seed
differs in every process — two processes on the same node gave two different adapters for
each of the three models (`hpc/init_lora.py`). Setting that seed explicitly reproduces the
adapter exactly, so the extra seeds now fix it. Separately, regenerating greedily from the
same checkpoint changes dev Macro F1 by up to 0.004 (4-bit kernels and batch composition).

**Why it matters.** "Same seed, same result" does not hold for the seed-42 runs, and saying
so is better than having a reader discover it. Both effects are an order of magnitude below
the differences the thesis reports, and the five-seed runs measure the training variability
directly instead of assuming it away.

**Where it belongs.** *Method*, reproducibility paragraph; *Limitations*.

---

## F27 — The container reproduces the venv runs exactly

**Observation (2026-10-29).** On one A40 node, the chosen checkpoint of each model was run once
in the venv and once in the Apptainer image (`hpc/valida_container.sbatch`, job 2034456):
teacher-forced loss on 32 dev dreams identical to the last digit, greedy dev outputs identical
(same fingerprint), so the same Macro F1, on all three models. Library versions were identical,
as built from `requirements-lock.txt`.

**Why it matters.** The image is what the thesis cites as the environment, while every run was
made in the venv; this is the evidence that the two are the same thing, not an assumption.
It also narrows F26: the up-to-0.004 regeneration difference is between the pass made during
training and later passes, not noise between two passes in the same conditions.

**Where it belongs.** *Method*, reproducibility paragraph.

---

## F28 — The teacher is least precise exactly where self-training was meant to help

**Observation (2026-10-29).** Per-category precision of the seed-42 v1 on dev, code level:
0.57–0.76 on characters, objects, modifiers, emotions, activities and settings; 0.22–0.50 on
`succ`, `gf` and `fail`, and 0.15–0.26 on `agg`, for all three models
(`results/finetune/predizioni/`). The recipe for rare classes in imbalanced self-training,
CReST, rests on the opposite premise: rare-class pseudo-labels precise but few, so worth
oversampling.

**Why it matters.** It changed the Session 16 design before any silver was labelled. The
planned dream-level filter would have dropped the dreams with rare categories; oversampling
them would multiply wrong codes. Every dream is kept, with each category weighted by the lower
bound of the teacher's dev F1 — `gf` falls to zero by itself. It also fixes the expectation in
advance: with this teacher, self-training can help the frequent categories, not the rare ones.

**Where it belongs.** *Method*, Session 16; *Discussion*, on what self-training can and cannot do.

---

## F29 — Out of fold, T5Gemma 2 beats Gemma 3 with an interval that excludes zero

**Observation (2026-10-29).** Five-fold cross-validation on train + dev, frozen TAPT
configurations ([`finetune_report.md`](../reports/finetune_report.md)). Pooling the 1,475
out-of-fold predictions, corpus-level Macro F1 T5Gemma 2 − Gemma 3 = +0.021, paired bootstrap
95 % [+0.004, +0.037]; T5Gemma 2 wins 4 folds of 5. Gemma 4 − Gemma 3 = +0.030 [+0.015,
+0.045], 5 of 5; Gemma 4 − T5Gemma 2 = +0.009 [−0.008, +0.026], 4 of 5. On dev alone the RQ2
gap was +0.035 with an interval touching zero.

**Why it matters.** It is the first RQ2 evidence that does not rest on the 276 dev dreams.
Two limits keep it from being the answer: the interval resamples dreams, not training runs,
and the configurations were chosen on dev, which is inside the CV data — the non-nested
optimism of Cawley & Talbot (2010), shared by the three models but not zero. The answer stays
the test set, with five seeds.

**Where it belongs.** *Results*, RQ2, as supporting evidence next to the test result.

---

## F30 — On the trained models the constraint costs 5–7× per token, not 1.44×

**Observation (2026-10-29).** Same 40 dev dreams, chosen checkpoint of each model, one A40
(`results/finetune/latenza.json`, `hvdc/finetune/latenza.py`). Per generated token,
constrained over free generation one dream at a time: Gemma 3 7.4×, T5Gemma 2 6.7×, Gemma 4
5.0×. Per dream, against the batched free generation the pipeline actually uses: about 32 s
against 1.0–1.6 s, twenty to thirty times slower. Session 8 had measured 1.44× on a base
model without adapters.

**Why it matters.** Constrained decoding was already worse on Macro F1 for all three models
([F23](#f23--constrained-decoding-lowers-the-score-of-every-fine-tuned-model)); it is also far
slower than the spike suggested, and it cannot be batched in our setup. Nothing argues for it
except the guarantee of parsable output, which free generation already nearly meets.

**Where it belongs.** *Results*, constrained decoding; Session 17.

---

## F31 — Seed variability is small next to the architecture gap

**Observation (2026-10-29).** The chosen TAPT configuration retrained with five seeds (42,
1000–4000), dev Macro F1 at each run's best epoch: Gemma 3 0.459 ± 0.005, T5Gemma 2 0.507 ±
0.008 ([`finetune_report.md`](../reports/finetune_report.md)). The T5Gemma 2 − Gemma 3 gap of
the seed means, +0.048, is six to ten standard deviations of either. By the rule fixed in
advance, the TAPT ablation takes extra seeds for T5Gemma 2 (gap −0.002) and not for Gemma 3
(+0.020).

**Why it matters.** Training randomness is not what makes RQ2 uncertain: the dev intervals
are wide because 276 dreams are few, not because a run is a lottery. It also bounds what a
single-seed comparison could have got wrong elsewhere in the project.

**Where it belongs.** *Results*, RQ2; *Method*, seeds.

---

## F32 — A silver phase first is worth more than silver mixed in, and teaches the format at once

**Observation (2026-10-30).** Session 16 pilot, Gemma 3, seed 42, at the v1 configuration
(lr 4e-4, r 16), 4,275 of 5,000 silver dreams past the structural filter
([`results/selftrain/`](../results/selftrain/)). Dev Macro F1 at the best epoch: two-stage
(two epochs on silver alone, then gold as in v1) **0.489**, joint (gold plus silver × 0.4)
**0.453**; seed-42 v1, 0.465. Over epochs 3–8 the two-stage run stays at 0.457–0.489, the
joint one at 0.390–0.453. After the silver phase the first gold epoch already scores 0.451
with 11 unparsed outputs out of 276; v1's first epoch scored 0.076 with 109.

**Why it matters.** The pre-registered rule picks two-stage for all three models, by more than
three times its 0.01 threshold, and two-stage is also five times cheaper per epoch (6 against
35 minutes of training). The jump at epoch 1 suggests that much of what silver gives is the
output format, learned before gold is seen. The gain over v1 is one seed at one configuration
and best-epoch selection on dev, which favours whichever curve oscillates more: the grid and
five seeds decide it, not this.

**Where it belongs.** *Method*, Session 16 (the choice of form); *Results*, self-training,
next to the v2 grid.

---

## F33 — Codes far from human agreement still give much of a dreamer's profile right

**Observation (2026-10-31, dev, exploratory).** Percentage of perfect agreement, the HVdC
reliability measure, for T5Gemma 2 v1: 0.44 on characters, 0.15 on aggression, 0.54 on
emotions, against 0.92, 0.92 and 0.88 between human coders in the Barb Sanders study
([`final_dev.md`](../reports/final_dev.md)). Yet the dreamer indices computed from its codes
read the same as those from gold — same direction and band of *h* against the published
norms — on 56–71 % of the indices for Barb Sanders, Bea and Emma, and 82–89 % for the two
normative collections; the baseline 32–60 % and 61–68 %. With 26 to 75 dreams per dreamer.

**Why it matters.** Code-level agreement and profile-level agreement are different
questions, and the second is the one a psychologist depends on: errors partly cancel over a
series. It also bounds the claim from the other side — a third of the indices or more still
read differently for the individual dreamers, so a profile from predicted codes is not yet a
substitute for coding by hand. On test this is exploratory, like every metric beyond the four
declared questions.

**Where it belongs.** *Results*, applied objective; *Discussion*, on what the system can be
trusted for.

---

## F34 — On dev, task-adaptive pre-training does not measurably help any of the three models

**Observation (2026-11-01).** The TAPT ablation closed with five seeds wherever the rule asked
for them ([`finetune_report.md`](../reports/finetune_report.md)). Seed means, dev Macro F1,
with against without TAPT: Gemma 4 0.505 ± 0.014 against 0.499 ± 0.014, T5Gemma 2 0.507 ±
0.008 against 0.499 ± 0.013; Gemma 3, one seed without TAPT by the rule, 0.465 against 0.445.
As the pre-registered test, the mean of the three Δ is +0.010, 95 % interval [−0.002, +0.021],
p 0.106 after Holm ([`final_dev.md`](../reports/final_dev.md)).

**Updated 2026-11-03.** With Gemma 3's four extra seeds without TAPT, Gemma 3 is 0.460 against
0.456 over five seeds each, and the test on the mean Δ becomes +0.007, [−0.004, +0.016], p 0.197
after Holm over five questions. The conclusion stands. In v2 the same comparison is the fifth
declared question ([F36](#f36--self-training-helps-all-three-models-on-dev-with-or-without-tapt)).

**Why it matters.** TAPT was the step meant to adapt the models to dream language before
seeing any code. On dev it moves Macro F1 by a hundredth at most, within the seed spread, and
not in one direction for every model. The test will decide; if it agrees, the thesis says
that 17,585 unannotated dreams of continued pre-training buy nothing measurable here, while
the same silver used as pseudo-labels does (Session 16).

**Where it belongs.** *Results*, TAPT ablation; *Discussion*, what unlabelled data is for.

---

## F35 — Our gold and index code reproduce Domhoff's published profile of Barb Sanders

**Observation (2026-11-01).** The 200 dreams of `Barb Sanders: baseline` in train + dev, all
50–300 words like Domhoff's sample, give A/C 0.343, F/C 0.311, S/C 0.095, A/F 50 %, aggressor
46 %, befriender 51 %, friends 16 % and at least one sexual interaction in 20 % of dreams. The
values Domhoff published for the 250-dream baseline (Domhoff 2003, ch. 5; Domhoff & Schneider
2008) are 0.33, 0.32, 0.09, 49 %, 50 %, 53 %, 16 % and 20 %: every |h| is below 0.08. The test
dreams of the collection were not used.

**Why it matters.** It checks, on a published case, both the gold codes and the index code of
`hvdc/eval/indici.py`, as the normative collections did for the norms. The real case of
Appendix A — the profile predicted on about four thousand unannotated dreams of hers — can
therefore be read against Domhoff's numbers, with the same length window.

**Where it belongs.** *Method*, dreamer indices; *Appendix A*, real case.

---

## F36 — Self-training helps all three models on dev, with or without TAPT

**Superseded for Gemma 4 (2026-11-06).** Its v2 and v2 without TAPT, and its v1 without TAPT, are being rerun under the divergence rule of [F37](#f37--gemma-4-diverges-in-half-its-v2-runs-at-the-configuration-the-grid-chose-mostly-without-tapt): the Gemma 4 figures below, and the averages that include them, will change.

**Observation (2026-11-03).** With five seeds for every system
([`final_dev.md`](../reports/final_dev.md)), v2 beats v1 with TAPT on each model: the
pre-registered test on the mean Δ is +0.031, [+0.021, +0.040], significant after Holm. By model
it is +0.037 for Gemma 3 and T5Gemma 2 and +0.018 for Gemma 4, whose interval nearly touches
zero. Without TAPT the gain is about the same: +0.027, +0.038 and +0.018. TAPT within v2, now the
fifth declared question, is +0.010, [−0.001, +0.021], not significant. The interaction
(TAPT's gain in v2 minus its gain in v1) is +0.003, [−0.009, +0.016]. The RQ1 system chosen on
dev moves from T5Gemma 2 v1 to **T5Gemma 2 v2**, +0.212 over the baseline. RQ2 holds in v2:
+0.045, as in v1.

**Why it matters.** The two uses of the same 17,585 unannotated dreams part ways: as
pseudo-labels they buy three hundredths, as continued pre-training about one, and neither
depends on the other. Gemma 4, the largest model, gains least from self-training and is the
only one that collapses in its silver phase at high learning rates ([F24](#f24--gradient-clipping-fixes-t5gemma-2s-instability-but-not-gemma-4s)).
v2 without TAPT inherits the configuration chosen with TAPT, so any bias favours TAPT; even so
TAPT does not separate from zero.

**Where it belongs.** *Results*, self-training and the TAPT × self-training design;
*Discussion*, what unlabelled data is for.


## F37 — Gemma 4 diverges in half its v2 runs at the configuration the grid chose, mostly without TAPT

**Observation (2026-11-06).** Counting a run as divergent when an evaluated epoch leaves all
276 dev dreams unparsed, silver phase included, Gemma 4's v2 at 2e-4 r 16 diverges in 8 of its
20 runs: 1 of 10 with TAPT (seed 2000 at 10,000 silver dreams, dead from the silver phase on)
and 7 of 10 without (seeds 42, 1000 and 2000 at 5,000; 42, 1000, 2000 and 4000 at 10,000).
Two leave no usable model (Macro F1 0.000 and 0.078 at the chosen epoch); three collapse after
their best epoch, which early stopping keeps; three collapse in the silver phase or for one gold
epoch and recover, so their dev score looks normal. The pre-clipping gradient norm reaches 10^3–10^4 in the
collapsing epochs. The grid had chosen 2e-4 over 1e-4 by 0.0105 on seed 42, just over the
0.01 threshold. Gemma 3 and T5Gemma 2 have no divergent run at any chosen configuration. In
v1, one seed of Gemma 4 without TAPT (1e-4 r 64, seed 3000) loses one epoch and recovers to its
best at epoch 10.

**What was done.** A rule fixed after seeing this, and applied to every condition and model
([`griglia.py`](../hvdc/finetune/griglia.py)): a configuration with even one divergent run, at
any seed or silver size, is out, and the grid is re-read without it under its usual rules. It
reopens exactly two choices, both Gemma 4: v1 without TAPT (1e-4 r 64 → 1e-4 r 16, which moves
the teacher of v2 without TAPT and so its pseudo-labels) and v2 (2e-4 r 16 → 1e-4, with r 64
still to try). Averaging over the four surviving seeds was rejected: it conditions on success,
makes the mean optimistic and the interval narrow, and only for one model. The superseded
outputs are kept under `scartati_divergenza/`.

**What the rule does not see (2026-11-08).** At the new configuration, 1e-4 r 16, one of the
ten v2 runs with TAPT collapses without ever leaving the dev unreadable: seed 2000 at 10,000
silver dreams. Its silver-phase loss rises from 0.22 to 0.72 (pre-clipping gradient norm about
1.2·10^3), the silver phase ends at Macro F1 0.007 with every output parseable, and the gold
phase never recovers: best epoch 9, Macro F1 0.102, at most 145 of 276 outputs unparsed. Under
the rule as fixed the configuration stays, and the seed counts with its score. **Decided:
the rule is not widened.** Redefining divergence a second time, again after seeing the runs,
would be harder to defend than reporting the collapse; the thesis states that the rule catches
unreadable collapses and not readable ones, and names this run. It is not neutral: it pulls the
10,000-dream mean down, and the silver-size rule fixed on 2026-11-04 then keeps 5,000, where
all five seeds are sound. A scan of every run of every model finds collapses of this kind
only in Gemma 4. Also at 1e-4, r 64 collapses in its silver phase (loss ×8.5) and recovers
in the gold one, unreadable at one epoch; the rule excludes it.

**Why it matters.** Instability is a property of the configuration, not of a seed, and with
one seed per grid point it is invisible to the grid. That TAPT cuts divergences from 7 in 10 to
1 in 10 is a stabilising effect of continued pre-training on self-training that the dev score
alone does not show. The rule is a declared deviation: the thesis reports the discarded
configuration and its divergence rate alongside the rerun.

**Where it belongs.** *Method*, grid selection; *Results*, self-training of Gemma 4;
*Discussion*, what TAPT buys besides accuracy ([F24](#f24--gradient-clipping-fixes-t5gemma-2s-instability-but-not-gemma-4s), [F36](#f36--self-training-helps-all-three-models-on-dev-with-or-without-tapt)).

---

## F38 — On test, the five declared questions: RQ1, RQ2 and self-training hold; TAPT does not

**Observation (2026-11-09, test, opened once).** 369 test dreams (370 less the baseline's
few-shot), twelve fine-tuned systems at five seeds each plus the baseline, free decoding, the
analyses of `preregistrazione-v6` ([`final_test.md`](../reports/final_test.md)). Holm over five:
RQ1, T5Gemma 2 v2 against the baseline, Δ Macro F1 +0.195 [+0.167, +0.223]; RQ2, T5Gemma 2
against Gemma 3 at v1, +0.037 [+0.023, +0.051]; self-training, v2 against v1 averaged over the
three models, +0.027 [+0.020, +0.035], each model between +0.022 and +0.034. All three at
p Holm 0.001. TAPT at v1 −0.001 [−0.009, +0.007] and after self-training +0.003 [−0.005,
+0.012], both p Holm 0.88. Every system scores 0.01–0.03 below its dev mean, the baseline
included (0.330 → 0.314); no comparison changes sign.

**Why it matters.** It answers both research questions. A 4B-4B encoder-decoder fine-tuned on
1,200 dreams codes better than a general model with the manual by about 0.2 Macro F1, and the
RQ2 gap, whose dev interval touched zero, is now clear of it, as cross-validation suggested
([F29](#f29--out-of-fold-t5gemma-2-beats-gemma-3-with-an-interval-that-excludes-zero)). The
TAPT null replicates on test what dev showed
([F34](#f34--on-dev-task-adaptive-pre-training-does-not-measurably-help-any-of-the-three-models)),
with intervals narrow enough to rule out gains above about 0.01. Self-training is the one stage
of the pipeline that pays on held-out data. Two things the reader should see beside these: the
best system on test is T5Gemma 2 v2 *without* TAPT (0.513 against 0.509, within noise), not the
one chosen on dev, which stays RQ1's system as pre-registered; and the deposit on OSF was
requested before the test was opened but approved after (the registration date must be read
with that in mind).

**Where it belongs.** *Results*, the main table and the five questions; *Discussion*, what each
stage contributes.

## F39 — On test, Gemma 4 12B does not beat T5Gemma 2 4B-4B

**Observation (2026-11-09, test, exploratory).** At v1 with TAPT, Gemma 4 − T5Gemma 2 =
−0.011 [−0.027, +0.004], P(Δ > 0) = 0.07; at v2, 0.493 against 0.509. On dev the same
difference was −0.001 [−0.023, +0.021], out of fold +0.009 [−0.008, +0.026]. Gemma 4 beats
Gemma 3 (+0.025 [+0.010, +0.040]) but not the encoder-decoder a third of its decoder size.

**Why it matters.** RQ1's best system is not the largest model. Three times the parameters in
the decoder-only family buy less than the encoder-decoder architecture at 4B, and Gemma 4 is
also the only model with unstable self-training
([F37](#f37--gemma-4-diverges-in-half-its-v2-runs-at-the-configuration-the-grid-chose-mostly-without-tapt)).
Exploratory: not one of the declared questions, no test of its own.

**Where it belongs.** *Results*, model comparison; *Discussion*, size against architecture.

---

## F40 — Gemma 4's AttnLRP was gradient × input, on dev and test

**Observation (2026-12-09).** On Gemma 4 12B, AttnLRP and gradient × input had the same
mean and standard deviation over the five test seeds (soft comprehensiveness gain +0.36 ± 0.09
for both, differing only in the third decimal); on dev they matched in the probes and the
sanity check as well. The cause: Gemma 4 12B declares `model_type: gemma4_unified` and loads
with the classes of that module, while `hvdc/xai/attnlrp.py` replaced only those of
`gemma4`. No rule was ever active on Gemma 4. Reproduced on a tiny random `gemma4_unified`
model: with the old rules AttnLRP and the gradient differ by 5·10⁻⁸, with the fixed ones by
as much as the signal. The block-wise conservation test had covered `gemma4`, not the class
the real model uses, and the whole-model test only Gemma 3 and T5Gemma 2.

**What it touches.** Gemma 4's AttnLRP only: its maps, AOPC, NAOPC, sanity check, probes and
regeneration survival, on dev and test. Not the choices made on dev — the evidence method went
to occlusion and the attention aggregation to the global layers, neither involving AttnLRP —
and not Gemma 3 or T5Gemma 2.

**What was done.** The rules now cover `gemma4_unified`, and AttnLRP refuses to run on a
model whose MLP, norm or attention classes have none (`coperto()`), so the failure cannot
recur silently. `--rifai-attnlrp` recomputes the AttnLRP map alone and what depends on it,
keeping every other method's maps; the rewritten summary must reproduce them exactly, and the
NAOPC is recomputed from the limits already saved, which do not depend on the method. Launched
on the cluster on 2026-12-09. On test this is a **declared deviation**: a measurement redone
with a corrected implementation, after the results were seen, with nothing chosen on it.

**Not all limits had been saved (2026-12-14).** The NAOPC of seed 42 on test covers 57
dreams; 27 of them were written on 2026-11-09/10, before the limits were saved per code
(the change of 2026-11-10), so the recompute from saved limits stopped there. Those limits
are recomputed on the GPU (`--coda --limiti-mancanti`, `hpc/catena_limiti_g4.sh`, launched
2026-12-18). Being method-independent, they must give back every other method's NAOPC: the
check stays, with a tolerance of 1e-3 on mean and median fixed before the recompute against
GPU numerical noise, and the actual deviation recorded in the summary. On dev the corrected
AttnLRP separates from gradient × input as expected
([`xai_report.md`](../reports/xai_report.md)).

**Where it belongs.** *Methods*, XAI implementation and its validation; *Threats to validity*,
as a reported correction. Numbers: [`xai_report_test.md`](../reports/xai_report_test.md) once
regenerated.
