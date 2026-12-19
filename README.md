# hvdc-dream-codification

Automated **Hall & Van de Castle** coding of dream reports with fine-tuned small language
models. This repository holds the code, the pre-registration and the full set of results of a
Master's thesis in Data Science & Engineering at Politecnico di Torino (A.Y. 2025–2026).

The models are the ones inside [Oniria](https://oniria-1ph.pages.dev), a dream diary that
reads dreams on your own computer. The quantized models are on Hugging Face
([`PietroGiancri/oniria-modelli`](https://huggingface.co/PietroGiancri/oniria-modelli)), and the
app is in [its own repository](https://github.com/PietroGiancristofaro2001/oniria).

---

## The question

The Hall & Van de Castle (HVdC) system is the standard way to count what happens in a dream:
who appears, who does what to whom, which emotions, settings and objects. It has 13 categories
and a combinatorial space of several thousand codes. Coding by hand takes a trained person, so
most of the dreams ever collected remain uncoded.

The thesis asks two questions, fixed before the test set was opened:

- **RQ1.** Can a small model fine-tuned on coded dreams match a large general-purpose model
  given the coding manual? The comparator is Claude Sonnet 4.6, few-shot, used the way a
  practitioner would use it.
- **RQ2.** Does an encoder-decoder model beat the decoder-only model it was derived from
  (T5Gemma 2 against Gemma 3)?

It also measures what two training techniques add: task-adaptive pre-training (TAPT) on
uncoded dreams, and self-training on pseudo-labels.

**Results:** [`reports/final_test.md`](reports/final_test.md) (generated, in Italian) answers the
five pre-registered questions with bootstrap intervals and Holm-corrected tests. The numbers
are deliberately not copied here: the report is the only place they live.

![Pre-registered comparisons on the test set](reports/figures/final_test_confronti.png)

## What was done

| Step | What | Where |
|---|---|---|
| Data | DreamBank XML parsed, empty reports removed, the uncoded ("silver") corpus deduplicated against the coded ("gold") one, which it contained entirely | `hvdc/data/` |
| Split | 65 / 15 / 20 stratified split, frozen and hashed; the test hash is in the pre-registration | `data/splits/` |
| Baseline | Claude Sonnet 4.6 with written instructions and three examples, scored with the same metrics | `hvdc/baseline/`, `results/baseline/raw_batches/` |
| TAPT | span corruption or next-token training on uncoded dreams, before any code is seen | `hvdc/tapt/` |
| Fine-tuning | LoRA on NF4 4-bit weights with bfloat16 compute, the same recipe for T5Gemma 2 4B-4B, Gemma 3 4B and Gemma 4 12B | `hvdc/finetune/` |
| Self-training | the first model labels 10,000 silver dreams; a fresh student learns from gold and silver, weighted per category | `hvdc/selftrain/` |
| Evaluation | corpus-level macro F1 on exact codes (structural metrics give partial credit separately), five seeds per configuration, paired bootstrap over dreams | `hvdc/eval/`, `hvdc/final/` |
| Explanations | which sentence produced each code, validated by faithfulness metrics (NAOPC) rather than by eye | `hvdc/xai/` |

Every choice, and the reason for it, is in [`docs/knowledge_base.md`](docs/knowledge_base.md).
What was found along the way and changes how the results should be read is in
[`docs/findings.md`](docs/findings.md): the overlap between silver and gold, a degenerate
collection, the silent NaN logits of Gemma under 8-bit quantization, and others.

## Why the numbers can be trusted

- **Pre-registered.** The analyses were frozen before the test set was opened
  ([`docs/preregistrazione.md`](docs/preregistrazione.md), deposited on
  [OSF](https://osf.io/r8jsq/)). The test set was evaluated once.
- **Locked splits.** `data/splits/SPLITS_LOCK.json` holds the SHA-256 of each split. The code
  refuses to read the test split without an explicit `unlock_test=True`.
- **No dropped seeds.** A configuration with even one divergent run is out of the comparison.
  Divergent runs are kept in `results/*/scartati_divergenza/`, never replaced.
- **Regenerated, not transcribed.** Every report in `reports/` is written by `run.py` from the
  files in `results/`; none is edited by hand. With the data in place, `run.py all` reproduces
  them byte for byte.

## Data

The dreams are **not** in this repository. They come from
[DreamBank](https://www.dreambank.net), maintained at UC Santa Cruz, and are not ours to
redistribute. What is here are dream identifiers, codes and aggregate results.

To reproduce the work, request the two XML exports from the DreamBank maintainers and put them
in `data/raw/`:

| File | Content | SHA-256 |
|---|---|---|
| `dreambank_coded.xml` | the dreams with HVdC codes (gold) | `aee3f9cdcc58024c07d03d6045bd37d1e9eac7de690a69f2c5654f4b2906b22f` |
| `dreambank_uncoded.xml` | the uncoded dreams (silver) | `949ee3b31c4f0daca64b3c0924b4c57d0f417d3d619ba82f349e174c87c71911` |

```bash
shasum -a 256 data/raw/*.xml
```

With matching files, `run.py` rebuilds exactly the corpus, the splits and the reports of the
thesis, and the hashes in `data/splits/SPLITS_LOCK.json` confirm it.

## Run it

Python 3.10 or later; the thesis used 3.13.

```bash
git clone https://github.com/PietroGiancristofaro2001/hvdc-dream-codification
```

```bash
cd hvdc-dream-codification && python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

```bash
python -m pytest tests
```

Two groups of tests are skipped, each with a message saying why: those that read the corpus,
when the data are not in `data/`, and those that use the training libraries, when they are not
installed. Everything else runs: code grammar, metrics, decoder, schemas, the pipeline logic. To
run the second group on a machine without a GPU, install the CPU versions listed in
[`.github/workflows/tests.yml`](.github/workflows/tests.yml); with the data as well, all of
them run.

```bash
python run.py --help
```

```bash
python run.py all
```

`run.py all` rebuilds the corpus, the splits and every report from the results in `results/`,
in about two minutes on a laptop. It does not open the test set again and makes no paid API call.

**Training** needs a GPU with native bfloat16. The thesis used an NVIDIA A40 48 GB for every
model, so that hardware and precision are identical across the comparison.

```bash
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements-lock.txt` pins the exact versions of the training runs (Linux, CUDA 12.8, Python 3.13.5);
`requirements-gpu.txt` lists the same libraries without the pins. The SLURM
scripts and the Apptainer definition used on the cluster are in [`hpc/`](hpc/); the partition
and paths need adapting to another cluster.

## Layout

```
hvdc/          the package: data, eda, baseline, tapt, finetune, selftrain, eval, final, xai, reporting
run.py         every pipeline stage, in order
tests/         the test suite
data/splits/   train, dev and test as dream identifiers, with their hashes
results/       machine-readable outputs: predictions, metrics, training histories
reports/       human-readable reports and figures, generated by run.py
docs/          knowledge base, findings, code grammar, baseline, pre-registration, papers
hpc/           SLURM scripts and container definition
skills/        the baseline's instructions and the identifiers of its three examples
```

## Language

The reference documents in `docs/` are in English. Code comments, identifiers and generated
reports are in Italian, the language of the thesis.

## Limits

- The models **describe** what is in a dream, in HVdC terms. They do not interpret it, and they
  are not a diagnostic tool.
- The gold corpus is small (1,845 dreams) and comes from a few dreamers plus the normative
  sample. One collection (`Ed`) uses a single character code throughout.
- Four of the thirteen categories are annotated only on the normative dreams, so they are
  scored only there.
- The full list is in [`docs/knowledge_base.md`](docs/knowledge_base.md), section 9.

## Cite

Use "Cite this repository" on GitHub, or [`CITATION.cff`](CITATION.cff).

## License

Code: [Apache License 2.0](LICENSE). Documents, reports and figures:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). DreamBank data are not included and
remain under their own terms. The fine-tuned models follow the Gemma terms of use, as stated on
their Hugging Face page.
