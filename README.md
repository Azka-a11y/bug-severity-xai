# Explainable Bug Severity Prediction Using DistilBERT

A Master's research project investigating multi-class bug severity classification on Bugzilla bug reports using fine-tuned transformer architectures (DistilBERT) and post-hoc model explainability (SHAP).

---

## Problem Statement

Accurate bug severity assessment is crucial for software triage, resource allocation, and timely bug resolution in large-scale software engineering projects. When bug reports arrive in high volumes, manual severity assignment can be inconsistent, slow, and subjective. Automated severity prediction using natural language processing helps triage teams prioritize defects according to their real impact.

## Base Research Paper

This work builds upon and extends the research conducted in:

- **Paper:** *SevPredict: Exploring the Potential of Large Language Models in Software Maintenance*
- **Authors:** Ali Arshad et al. (2024)
- **Publication:** *AI*, 5(4), 132
- **DOI:** [10.3390/ai5040132](https://doi.org/10.3390/ai5040132)

### Research Extension
The base paper focuses primarily on binary bug severity prediction (e.g., severe vs. non-severe). This project extends that formulation to the full **six-class severity taxonomy**:
1. `blocker`
2. `critical`
3. `major`
4. `normal`
5. `minor`
6. `trivial`

To balance classification performance with computational efficiency, we employ **DistilBERT**, a distilled and lightweight transformer model. Furthermore, we incorporate post-hoc explainable AI (XAI) using **SHAP (SHapley Additive exPlanations)** to interpret token-level feature attribution and understand which textual patterns influence severity decisions.

---

## Dataset

We use the public Bugzilla Eclipse bug reports dataset published by the base paper's authors:

- **Source:** [AliArshad/Bugzilla_Eclipse_Bug_Reports_Dataset](https://huggingface.co/datasets/AliArshad/Bugzilla_Eclipse_Bug_Reports_Dataset) on Hugging Face
- **Domain:** Eclipse open-source bug reports extracted from Bugzilla
- **Size:** Approximately 88,682 bug reports labeled across the six severity classes

Detailed empirical schema and distribution metrics derived from the raw data are tracked in [`data/dataset_summary.md`](data/dataset_summary.md).

---

## Current Project Status

- [x] Initial repository setup and dependency specification
- [x] Automated dataset download and inspection pipeline (`src/prepare_data.py`)
- [x] Initial dataset inspection and empirical summary (`data/dataset_summary.md`)
- [x] Detailed offline EDA, quality/leakage checks, tables, and Matplotlib plots (`src/explore_data.py`)
- [x] Audit lock and grouped leakage-free 70/15/15 train/val/test split (`src/split_data.py`)
- [x] Logistic Regression baseline (TF-IDF unigrams/bigrams, weighted vs. unweighted ablation, `src/train_logreg.py`)
- [x] Text CNN baseline (Hybrid Word + Character 1D CNN, unweighted vs. balanced vs. logit-adjusted ablation, `src/train_textcnn.py`)
- [ ] DistilBERT fine-tuning for 6-class classification (`distilbert-base-uncased`)
- [ ] Held-out evaluation (macro-F1, per-class recall, 6x6 confusion matrix, bootstrap CIs)
- [ ] SHAP attribution and token-masking faithfulness study

---

## Repository Structure

```text
bug-severity-xai/
├── data/
│   ├── .gitkeep
│   ├── dataset_summary.md       # Empirical dataset statistics and schema
│   ├── eclipse_bug_reports.csv  # Raw local CSV export
│   └── splits/                  # Locked 70/15/15 grouped train/val/test CSVs
├── src/
│   ├── prepare_data.py          # Data download, inspection, and summary generator
│   ├── explore_data.py          # Detailed offline EDA and Matplotlib plots
│   ├── split_data.py            # Audit-locked grouped leakage-free 70/15/15 split
│   ├── train_logreg.py          # TF-IDF + Logistic Regression baseline (unweighted vs. balanced)
│   └── train_textcnn.py         # Hybrid Word + Char 1D Text CNN baseline (W3)
├── reports/
│   ├── eda/                     # Generated EDA report, tables, and figures
│   ├── splits/                  # Split audit report, tables, metadata, and figures
│   └── baselines/
│       ├── logreg/              # W2 LogReg report, tables, figures, metadata, and predictions
│       └── textcnn/             # W3 Text CNN report, tables, figures, metadata, and predictions
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup & Execution (Windows)

### 1. Prerequisites
- Python 3.10+ (tested with Python 3.13)
- Internet connection (to download dataset from Hugging Face)

### 2. Virtual Environment Setup

Open PowerShell or Command Prompt in the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Run Dataset Preparation & Inspection

```powershell
python src/prepare_data.py
```

This script will:
1. Download the raw dataset from Hugging Face into cache.
2. Inspect schema, record counts, and column types.
3. Verify class distribution across all six severity categories.
4. Export a local CSV copy to `data/eclipse_bug_reports.csv` (git-ignored).
5. Generate an updated empirical report at `data/dataset_summary.md` (git-tracked).

### 5. Run Detailed Exploratory Data Analysis

After preparing the CSV, run:

```powershell
python src/explore_data.py
```

The command reads the local CSV without network access or changes to the source.
It creates `reports/eda/report.md` with embedded Matplotlib figures, `metadata.json`
with the input hash and run configuration, `row_features.csv` for record-level
auditing, and complete CSV tables in `reports/eda/tables/`.

The analysis covers:

- All six severity counts, missing/unknown labels, class imbalance, exploratory
  class weights, and an always-majority reference baseline.
- Column completeness, exact duplicate rows/texts, normalized duplicate text,
  conflicting labels, and candidate `(Project, Bug ID)` collisions.
- Character and whitespace-word distributions, quantiles, outliers, and word
  budget thresholds overall and by severity.
- Project, resolution, and existing split class composition when present,
  plus normalized-text overlap across existing splits.
- Unigram/bigram document frequencies, frequent terms by severity, and
  smoothed class-versus-rest term enrichment.

Matplotlib PNGs are saved under `reports/eda/figures/`: severity distribution,
full-range text-length histograms, word-count boxplots by class, quality indicators,
severity mix by available metadata fields, frequent unigrams/bigrams, and term
prevalence by class. Empty or missing classes remain visible in the outputs.

Customize the input, output, column mapping, or lexical thresholds:

```powershell
python src/explore_data.py --input data/eclipse_bug_reports.csv --output-dir reports/eda --top-n 15 --min-df 10
python src/explore_data.py --input data/custom.csv --text-column "Summary" --label-column "Severity"
```

Blank text is excluded from length and duplicate-text statistics. Labels are
trimmed and lowercased for analysis; invalid labels remain visible in quality
and segment tables. Word counts are **not** DistilBERT tokenizer lengths, and
term associations are **not** SHAP attributions. Full-dataset EDA weights and
vocabulary statistics must be recomputed on training data before modeling.
No train/test partition or preprocessing changes are made by this command.

### 6. Run Audit Lock & Grouped Train/Val/Test Split

After verifying the EDA audit, generate the leakage-free 70/15/15 grouped partitions:

```powershell
python src/split_data.py
```

This command verifies `data/eclipse_bug_reports.csv` against the SHA-256 hash and dataset invariants locked in `reports/eda/metadata.json`, keeps all exact and normalized duplicate description groups (`NFKC`, casefold, whitespace-collapsed) inside a single partition, flags conflicting-label text groups without auto-relabeling, stratifies across the six severity classes and seven projects with seed `42`, and computes balanced class weights strictly on the training split.

Outputs:
- `data/splits/train.csv`, `data/splits/val.csv`, `data/splits/test.csv`, and `data/splits/split_assignments.csv`
- `reports/splits/split_report.md`, `reports/splits/split_metadata.json`, audit CSV tables in `reports/splits/tables/`, and stratification/weight figures in `reports/splits/figures/`

### 7. Run TF-IDF + Logistic Regression Baseline (W2)

After generating the locked splits, train and evaluate the unweighted vs. balanced-weighted TF-IDF (unigram/bigram) Logistic Regression baseline:

```powershell
python src/train_logreg.py
```

This command verifies `data/splits/{train,val,test}.csv` against `reports/splits/split_metadata.json` (zero cross-split text leakage and exact train-only balanced weight match), fits TF-IDF strictly on `train.csv`, tunes `C` and `min_df` strictly on `val.csv` by Macro-F1 independently for both ablation arms, and evaluates the selected models on `val.csv` and held-out `test.csv`.

Outputs:
- `reports/baselines/logreg/logreg_report.md` and `reports/baselines/logreg/logreg_metadata.json`
- Evaluation, per-class, confusion-matrix, project-level, and top-feature tables in `reports/baselines/logreg/tables/`
- Matplotlib evaluation figures in `reports/baselines/logreg/figures/`
- Saved `val` and `test` prediction/probability CSVs in `reports/baselines/logreg/predictions/` (for W6–W7 paired bootstrap CIs)
- Serialized `.joblib` pipelines in `models/logreg/` (git-ignored)

### 8. Run Hybrid Word + Character 1D Text CNN Baseline (W3)

After generating the locked splits (and optionally W2 LogReg metrics for side-by-side comparison), train and evaluate the multi-scale 1D Text CNN across unweighted, exact balanced-weighted, and train-prior logit-adjusted ablation arms:

```powershell
python src/train_textcnn.py
```

This command verifies `data/splits/{train,val,test}.csv` against `reports/splits/split_metadata.json`, builds code-aware word/sub-identifier and case-sensitive character vocabularies strictly on `train.csv`, runs validation candidate search and epoch checkpointing strictly on `val.csv` by Macro-F1 (auto-using CUDA if available), and evaluates the selected models on `val.csv` and held-out `test.csv`. Pass `--quick` for a 3-configuration smoke run.

Outputs:
- `reports/baselines/textcnn/textcnn_report.md` and `reports/baselines/textcnn/textcnn_metadata.json`
- Evaluation, per-class, confusion-matrix, training-history, project-level, and gradient-salience tables in `reports/baselines/textcnn/tables/`
- Matplotlib evaluation and learning-curve figures in `reports/baselines/textcnn/figures/`
- Saved `val` and `test` prediction/probability CSVs in `reports/baselines/textcnn/predictions/` (matching the W2 schema for W6–W7 paired bootstrap CIs)
- Serialized PyTorch `.pt` checkpoints in `models/textcnn/` (git-ignored)

---

## Planned Next Steps

1. **DistilBERT Fine-Tuning (W4–W5):** Fine-tune `distilbert-base-uncased` for six-class classification on the identical locked partitions with unweighted, balanced, and logit-adjusted comparison.
2. **Held-Out Evaluation & SHAP Faithfulness (W6–W7):** Compare all models (Majority, LogReg, Text CNN, DistilBERT) on `data/splits/test.csv` using macro-F1, per-class recall, and paired bootstrap intervals, followed by top-$k$ vs. random token-masking SHAP faithfulness checks.
