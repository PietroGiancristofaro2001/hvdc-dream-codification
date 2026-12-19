# Pre-registration — analyses fixed before the test set is opened

**Frozen on 2026-11-01**, git tags `preregistrazione-v1` and, the same day after a review of the
literature, `preregistrazione-v2` (changes listed at the end). The test set has not been opened:
`load_split("test")` raises without an explicit `unlock_test=True`, and
`hvdc.final.SBLOCCA_TEST` was `False` until 2026-11-09, when it became `True` after this
preregistration was deposited. Both are visible in the diff the day they change
(roadmap Session 18). This document collects what is already fixed, scattered across
[`knowledge_base.md`](knowledge_base.md), so that the test results can be checked against it.
Where the two disagree, the knowledge base was written first and this is a summary of it; any
disagreement is an error to report, not a choice.

**The tag alone is not a third-party timestamp.** The repository is private, and git dates
can be rewritten. A copy of this file at tag `preregistrazione-v6`, with the tagged commit hash,
the SHA-256 of the file and that of the test split, was **deposited on OSF on 2026-11-09**,
before the test set was opened: https://osf.io/r8jsq/ (open-ended registration, under embargo,
CC-BY 4.0). OSF's registration date is the independent timestamp. Versions v1 to v5 were
not deposited: they exist only as tags.

## Data

- Gold: 1,845 DreamBank dreams coded by Hall/Van de Castle; split 65 / 15 / 20, stratified,
  seed 42 (`data/splits/SPLITS_LOCK.json`). SHA-256 of the test split:
  `c04d9b8bb352b238b678a5153b77b1df58aa981efd0ddc5da4f41969e80dbca5`.
- The test set (370 dreams) is used **once**, at Session 18, for every system at the same
  time. Nothing is tuned on it.
- The baseline's few-shot dreams are excluded from scoring for every system.

## Systems

- **Baseline:** Claude Sonnet 4.6 in the claude.ai chat with the HVdC skill, outputs frozen
  in `results/baseline/raw_batches/`.
- **Fine-tuned:** T5Gemma 2 4B-4B, Gemma 3 4B, Gemma 4 12B; LoRA over NF4 base weights with
  bfloat16 compute, A40 48 GB. Four versions: v1 with TAPT, v1 without TAPT (ablation), v2
  (self-training) and v2 without TAPT. Hyper-parameters chosen on dev by grid B and its rules
  (`hvdc/finetune/griglia.py`), the same for every model and version, with the divergence rule
  of `preregistrazione-v6`. For v2, the amount of silver too is chosen on dev, 5,000 or
  10,000 dreams, by the rule in `preregistrazione-v4`. The resulting configurations are
  listed, frozen, under `preregistrazione-v6`.
- **Five seeds** (42, 1000, 2000, 3000, 4000) for every chosen configuration, v1 without TAPT
  included. A system's score is the **mean over seeds**, never the best seed.
- **Free decoding** for every fine-tuned system: constrained decoding lowered Macro F1 on dev
  for all three ([F23](findings.md)).

## Primary metric

**Macro F1 at corpus level**: per category, TP, FP and FN pooled over the corpus, one F1, then
the unweighted mean over the 13 categories. Categories are scored only on dreams that annotate
them (9 or 13). Definition and reasons: [`knowledge_base.md` §7](knowledge_base.md).

## The five declared questions

Each is a paired bootstrap on the dreams of the test set (**10,000 resamples**, the same for
every system and every seed), two-sided p with the +1 correction; the five p-values are
corrected together with **Holm**, α = 0.05. Only these five lead to conclusions. Beside each
interval, the **standard deviation over seeds** of the Δ (seed i of A against seed i of B; the
baseline, one run, the same for every seed): the bootstrap resamples dreams, not training
runs, and the two uncertainties are reported apart.

| | Comparison | Test |
|---|---|---|
| **RQ1** | the best fine-tuned system against the baseline | Δ Macro F1 |
| **RQ2** | T5Gemma 2 against Gemma 3, v1 with TAPT | Δ Macro F1 |
| **TAPT** | v1 with TAPT against v1 without, the three models | one test on the mean Δ |
| **Self-training** | v2 against v1 with TAPT, the three models | one test on the mean Δ |
| **TAPT after self-training** | v2 against v2 without TAPT, the three models | one test on the mean Δ |

- **The RQ1 system is chosen on dev**, among the complete pipelines (v1 with TAPT or v2, any
  model), as the highest mean Macro F1 over seeds. It enters Holm once.
- **A tie for RQ1**, within 0.01 on dev: the tied systems are reported on test beside it,
  with what separates them, without a test of their own.

## Exploratory, described and never concluded

**RQ1 without the Ed collection**: the same Δ on the dreams outside `Ed`, whose gold repeats
one code the baseline gets wrong every time ([F1](findings.md)); RQ1 stays the one with Ed.
**The TAPT × self-training interaction**, (v2 − v2 without TAPT) − (v1 − v1 without TAPT):
the fifth declared question minus the third, so it gets an interval and no test of its own.
Gemma 4 against the other two; rare categories (sex, succ, gf, fail: with about twenty
positives the minimum detectable difference is around 0.30); per collection and per
annotation scope; structural sub-metrics (objects by family); presence per dream; percentage
of perfect agreement beside the human figures of the Barb Sanders study; the 29 dreamer
indices against the **published** norms with Cohen's *h* and Domhoff's bands; constrained
against free decoding; cross-validation; everything else chosen after the test is seen.

## Explainability (Task 7)

Fixed: three attribution methods plus AttnLRP on all three models (occlusion, gradient ×
input, AttnLRP, attention); faithfulness as comprehensiveness and sufficiency, hard and soft,
AOPC over 1/5/10/20/50 % of the dream's words on the teacher-forced log-probability of each
code, against five random draws (log-ratio, Wilcoxon over codes, bootstrap over dreams);
sanity check with the LoRA adapter off; counterfactual probes on dev; regeneration survival
as secondary; per category; within-model comparisons as the main result, NAOPC across
architectures as exploratory, on **60 test dreams** drawn with seed 42 from all test dreams,
the seed-42 model of each architecture, beam 1.

**Chosen on dev by a rule fixed before any dev result was read** (`hvdc/xai/report.py`,
`scelte`): the attention aggregation is, per model, the one with the highest gain over random
in **soft comprehensiveness** among those with faithfulness curves (last layer, mean, global
layers, rollout; best heads have no curves and are out); the method whose words are shown as
evidence to a reader is, by the same criterion, the best of all methods. Soft, because the
hard version favours occlusion by construction. The measured noise threshold applies to the
evidence only if occlusion is chosen; otherwise only positive words are shown. Both choices
are frozen before the test.

## Deviations

Any departure from this document after the tag is reported as a **declared deviation**, with
its reason, in the results chapter — as was done for the TAPT grid on 2026-10-23.

### Changes in `preregistrazione-v2` (2026-11-01, before the test)

After the literature review in `docs/ricerche/reports/Competitor e strategie della tesi.md`:
bootstrap resamples from 1,000 to 10,000 (Monte Carlo error near the strictest Holm threshold);
the seed standard deviation beside each declared interval; RQ1 without Ed and v2 without TAPT
added as exploratory; four more seeds for Gemma 3 without TAPT, so the TAPT question has five
per model (the rule of 2026-10-28 had asked for one); the XAI choice rules above.

### Changes in `preregistrazione-v3` (2026-11-03, before the test)

**v2 without TAPT moves from exploratory to declared**, as the fifth question: TAPT after
self-training, v2 against v2 without TAPT, one test on the mean Δ over the three models, in
the same Holm family as the other four. v2 without TAPT is teacher v1 without TAPT, its own
pseudo-labels and weights, a student from the base model, at the configuration of the v2
grid with TAPT, five seeds. Reasons and costs, declared:

- the change comes **after its dev results were read** (`reports/final_dev.md`, 2026-11-03),
  though before the test;
- Holm over five tests instead of four makes every correction slightly stricter;
- the configuration was chosen by the grid **with** TAPT and inherited without a grid of its
  own, so the test can only favour TAPT;
- the interaction is not a sixth test: it is exactly the fifth question minus the third, and
  a test of its own would count the same data twice. It is reported with an interval.

### Changes in `preregistrazione-v4` (2026-11-04, before the test and before the runs)

**The amount of silver becomes a v2 hyper-parameter, chosen on dev.** The pilot improved dev,
and the rule fixed in advance said to scale up (`knowledge_base.md`, Task 3). v2 is retrained
on **10,000** silver dreams, which contain the pilot's 5,000 plus 5,000 more drawn with the cap
per dreamer recomputed on the total (525, so no dreamer is much above 5 %; all 17,585 without
a cap would give one dreamer 23 %). Same configuration as the v2 grid at 5,000, two epochs of
silver, five seeds, with and without TAPT, the three models.

**The rule, fixed before any 10,000-dream run:** per model, on v2 with TAPT, the amount with
the higher mean dev Macro F1 over the five seeds wins; within **0.01**, the grid's tie
threshold, the pilot's 5,000 win, since less silver teaches less of single dreamers' style.
v2 without TAPT follows the amount chosen for v2 with TAPT, as it follows its configuration.
The chosen amount is the v2 of every declared question; the other is reported on dev as the
two-point curve of how much silver helps. Declared costs: the configuration is inherited from
the 5,000-dream grid, and more silver at fixed epochs is also more steps.

### Changes in `preregistrazione-v5` (2026-11-06, before the test)

**NAOPC moves from dev to test, on 60 dreams.** No dev choice depends on NAOPC (the XAI choices
use soft comprehensiveness), so as a reported result it belongs on test like every other. Its
beam search costs about 1.5 n² forward passes per code for a dream of n words: measured on
dev, about 3 hours per dream for Gemma 3 and T5Gemma 2 and 5 for Gemma 4. The whole test set
would take about 4,000 GPU hours; 60 dreams take about 660 and narrow the interval by about 1.4
against 30. The 60 are drawn with seed 42 among all test dreams (`campione_naopc`), not the
first of the file, and only for seed 42: five seeds would take about 3,300 hours. The dev
NAOPC runs were stopped before finishing and are not reported.

### Changes in `preregistrazione-v6` (2026-11-08, before the test)

**The divergence rule enters the pre-registration.** It was fixed on 2026-11-06, after the v5
tag, and recorded only in [`knowledge_base.md`](knowledge_base.md) §9: a run diverges if an
evaluated epoch, silver phase included, leaves all 276 dev dreams unparsed; a configuration
with even one divergent run, at any seed or silver size, is out of the grid in every
condition, and the grid is re-read without it under the same rules. It still counts as tried,
so the grid's edge does not extend past it. Divergent seeds are never dropped or replaced,
which would condition the mean on success. Declared costs:

- it was fixed **after** Gemma 4's v2 diverged in 8 of 20 runs ([F37](findings.md)), so it is
  a declared deviation, not a rule written in advance;
- it changes two configurations, both of Gemma 4: v1 without TAPT (r 64 → r 16) and v2
  (lr 2e-4 → 1e-4). Every other choice is the same as before the rule;
- **what the rule does not see.** At the new v2 configuration, Gemma 4's seed 2000 at 10,000
  silver dreams collapses to 0.10 dev Macro F1 without ever leaving the dev unreadable
  ([F37](findings.md)). The rule is not widened to catch it: that would redefine divergence
  a second time after seeing the runs. The collapse decides that Gemma 4's silver stays at
  5,000 (without it, 10,000 would win by about 0.016), and is reported as a limitation.

**The configurations going to test, frozen.** Read from `results/finetune/dev_metrics.json`
and `results/selftrain/v2_metrics.json` at this tag. Each system runs at five seeds (42, 1000,
2000, 3000, 4000); each seed keeps its own best dev epoch. LoRA α = 2r throughout. v2 is the
two-phase form (silver, then gold); v2 without TAPT inherits the configuration of v2 with TAPT.

| Model | v1 with TAPT | v1 without TAPT | v2 and v2 without TAPT | Silver |
|---|---|---|---|---|
| Gemma 3 4B | lr 4e-4, r 16 | lr 4e-4, r 16 | lr 2e-4, r 16 | 5,000 |
| T5Gemma 2 4B-4B | lr 2e-4, r 16 | lr 2e-4, r 16 | lr 1e-4, r 16 | 5,000 |
| Gemma 4 12B | lr 2e-4, r 16 | lr 1e-4, r 16 | lr 1e-4, r 16 | 5,000 |

The silver amount was chosen by the `preregistrazione-v4` rule for all three models (mean dev
Macro F1 over five seeds, 5,000 against 10,000: Gemma 3 0.500 against 0.493, T5Gemma 2 0.544
against 0.534, Gemma 4 0.514 against 0.444). For Gemma 3 and T5Gemma 2 the choice was applied
but not recorded until this tag; the code fell back on 5,000, the same answer.

**The RQ1 system, chosen on dev: T5Gemma 2 v2** (mean dev Macro F1 0.541 over five seeds). The
next complete pipeline, Gemma 4 v2 at 0.511, is outside the 0.01 tie threshold, so no tied
system is reported beside it ([`final_dev.md`](../reports/final_dev.md)).
