# Baseline Project — Folder Structure

```
Baseline/
│
├── Code/
│   ├── normalizer.py           # Converts GT from fragmented DreamBank CSV to canonical JSON schema
│   ├── parser.py               # Decomposes HVdC tokens into structural components (initiator, subclass, recipient)
│   ├── metrics.py              # Computes all evaluation metrics (Exact Match, Macro F1, Hamming Loss, etc.)
│   └── pipeline.py             # Orchestrates the full cleaning and evaluation workflow across all 37 batches
│
├── Data/
│   ├── batches_csv/
│   │   ├── batches_predict_50/
│   │   │   ├── predict_batch_001.csv
│   │   │   ├── predict_batch_002.csv
│   │   │   ├── ...
│   │   │   └── predict_batch_037.csv
│   │   │
│   │   └── batches_test_50/
│   │       ├── test_batch_001.csv
│   │       ├── test_batch_002.csv
│   │       ├── ...
│   │       └── test_batch_037.csv
│   │
│   ├── batches_json/
│   │   ├── batches_test_50_json/
│   │   │   ├── gt_batch_001.json
│   │   │   ├── gt_batch_002.json
│   │   │   ├── ...
│   │   │   └── gt_batch_037.json
│   │   │
│   │   └── Claude_sonnet_4.6_prediction/
│   │       ├── Raw_output/
│   │       │   ├── test_results_batch_001.json
│   │       │   ├── test_results_batch_002.json
│   │       │   ├── ...
│   │       │   └── test_results_batch_037.json
│   │       │
│   │       └── Cleaned_output/
│   │           ├── cleaned_results_batch_001.json
│   │           ├── cleaned_results_batch_002.json
│   │           ├── ...
│   │           └── cleaned_results_batch_037.json
│   │
│   ├── coded_full_dreambank_dataset/
│   │   ├── coded_dreams.xml        # Original XML dataset with GT annotations (source: UC Santa Cruz)
│   │   └── dreambank_parsed.csv    # Parsed version of the XML dataset in CSV format
│   │
│   └── few_shot_examples.csv       # 3 few-shot annotated examples embedded in the Claude skill
│
├── Documentation/
│   ├── HVdC skill - unzipped version/
│   │   ├── SKILL.md                # Claude skill definition: workflow, output schema, key reminders
│   │   └── References/
│   │       ├── hvdc-manual.md      # Operational HVdC reference manual (generated via Gemini 2.5 Pro)
│   │       └── Examples.md         # 3 fully annotated few-shot dream coding examples
│   │
│   ├── HVdC_Baseline_Documentation.md   # Full technical documentation of the baseline pipeline
│   ├── HVdC-Complete-Manual.pdf          # PDF version of the complete HVdC coding manual
│   └── hvdc-dream-coder.skill            # Claude skill file (zipped, ready for import into Claude)
│
└── Results/
    ├── Raw_output/                 # Metrics computed on Claude's raw outputs (before cleaning)
    └── Cleaned_output/             # Metrics computed on Claude's cleaned outputs (after normalization)
```

## Notes

- **`batches_predict_50/`**: contains the 37 input CSV files fed to Claude, each with 50 rows (`dream_id` + dream report text). No ground truth codes included.
- **`batches_test_50/`**: contains the 37 corresponding CSV files with the same dreams plus their ground truth HVdC annotations, used for evaluation.
- **`batches_test_50_json/`**: ground truth batches converted from the fragmented DreamBank CSV format to the canonical JSON schema via `normalizer.py`.
- **`Raw_output/`** (predictions): Claude's original JSON outputs, one file per batch, as produced during the prediction sessions. May contain format inconsistencies.
- **`Cleaned_output/`** (predictions): Claude's outputs after the normalization pipeline has been applied. Auto-fixable errors corrected; irrecoverable tokens flagged.
- **`coded_full_dreambank_dataset/`**: the original source data as provided by UC Santa Cruz, in XML format, alongside its parsed CSV representation covering the full DreamBank annotated corpus.
- **`few_shot_examples.csv`**: the three annotated dream examples used as few-shot demonstrations in the Claude skill (`Examples.md`).
- **`HVdC skill - unzipped version/`**: the unpacked skill folder as structured for Claude's skill system, with `SKILL.md` at root and reference files under `References/`.
- **`hvdc-dream-coder.skill`**: the same skill in zipped format, ready for direct import into Claude.
- **`Results/`**: will be populated after metric computation is complete, with separate outputs for raw and cleaned predictions.
