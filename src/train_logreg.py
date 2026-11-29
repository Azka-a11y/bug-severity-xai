"""TF-IDF + Logistic Regression 6-class bug severity baseline (IPR W2).

Run ``python src/train_logreg.py --help`` for the command-line interface.
Fits TF-IDF (unigram/bigram) vectorizers and multinomial Logistic Regression
strictly on the locked training split (``data/splits/train.csv``), tunes
regularization and vocabulary thresholds strictly on ``data/splits/val.csv``
using Macro-F1 for both unweighted and balanced-weighted ablations, and
evaluates the selected models on ``val.csv`` and held-out ``test.csv``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

try:
    from explore_data import COLORS, ROOT, SEVERITIES, markdown_table, strings
except ImportError:  # pragma: no cover - supports `python -m src.train_logreg`
    from src.explore_data import COLORS, ROOT, SEVERITIES, markdown_table, strings


DEFAULT_SEED = 42
DEFAULT_C_GRID = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
DEFAULT_MIN_DF_GRID = (2, 5)
VARIANTS = ("unweighted", "balanced")
VARIANT_LABELS = {
    "majority_normal": "Majority baseline (normal)",
    "unweighted": "LogReg (unweighted)",
    "balanced": "LogReg (balanced)",
}
VARIANT_COLORS = {
    "majority_normal": "#8C96A0",
    "unweighted": "#356C9B",
    "balanced": "#A44864",
}
EVAL_SPLITS = ("val", "test")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(SEVERITIES)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_splits(
    splits_dir: Path,
    split_metadata_path: Path,
    *,
    skip_split_lock: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, float], dict]:
    """Load train/val/test CSVs and verify invariants against W1 split metadata."""
    dfs: dict[str, pd.DataFrame] = {}
    file_hashes: dict[str, str] = {}
    required_cols = {"Short Description", "Severity Label", "source_record", "normalized_text_sha256"}

    for split_name in ("train", "val", "test"):
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Required split file not found: {csv_path}. Run src/split_data.py first."
            )
        file_hashes[split_name] = sha256_file(csv_path)
        df = pd.read_csv(csv_path, dtype="string", keep_default_na=False)
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing_cols)}")
        df["_text"] = strings(df["Short Description"])
        df["_label"] = strings(df["Severity Label"]).str.strip().str.casefold()
        invalid_labels = set(df["_label"].unique()) - set(SEVERITIES)
        if invalid_labels:
            raise ValueError(f"{csv_path} contains invalid labels: {sorted(invalid_labels)}")
        if df["_text"].str.strip().eq("").any():
            raise ValueError(f"{csv_path} contains blank descriptions.")
        dfs[split_name] = df

    # Verify zero cross-split normalized text overlap.
    norm_sets = {s: set(dfs[s]["normalized_text_sha256"]) for s in ("train", "val", "test")}
    for a, b in itertools.combinations(("train", "val", "test"), 2):
        overlap = len(norm_sets[a] & norm_sets[b])
        if overlap > 0:
            raise ValueError(f"Cross-split text leakage detected between {a} and {b}: {overlap} hashes.")

    # Compute train-only balanced weights strictly from train.csv.
    train_counts = dfs["train"]["_label"].value_counts().to_dict()
    missing_train = [s for s in SEVERITIES if train_counts.get(s, 0) == 0]
    if missing_train:
        raise ValueError(f"Training split is missing classes: {missing_train}")
    n_train = len(dfs["train"])
    train_weights = {s: n_train / (len(SEVERITIES) * int(train_counts[s])) for s in SEVERITIES}

    lock_info = {
        "verified": not skip_split_lock,
        "skipped": skip_split_lock,
        "split_metadata_path": str(split_metadata_path) if not skip_split_lock else None,
        "split_file_sha256": file_hashes,
        "zero_text_leakage": True,
        "counts": {s: len(dfs[s]) for s in ("train", "val", "test")},
    }

    if not skip_split_lock:
        if not split_metadata_path.exists():
            raise FileNotFoundError(
                f"W1 split metadata not found at {split_metadata_path}. "
                "Run src/split_data.py first or pass --skip-split-lock."
            )
        meta = json.loads(split_metadata_path.read_text(encoding="utf-8"))
        expected_counts = {row["split"]: int(row["records"]) for row in meta.get("partitions", [])}
        for s in ("train", "val", "test"):
            if expected_counts.get(s) != len(dfs[s]):
                raise ValueError(
                    f"Split lock row count mismatch for {s}: expected {expected_counts.get(s)}, got {len(dfs[s])}."
                )
        expected_weights = {
            row["severity"]: float(row["balanced_weight"]) for row in meta.get("train_class_weights", [])
        }
        for s in SEVERITIES:
            if s not in expected_weights or abs(expected_weights[s] - train_weights[s]) > 1e-9:
                raise ValueError(
                    f"Train balanced weight mismatch for {s}: expected {expected_weights.get(s)}, got {train_weights[s]}."
                )
        lock_info["source_dataset_sha256"] = meta.get("input_sha256")
        lock_info["split_seed"] = meta.get("seed")

    return dfs, train_weights, lock_info


def make_vectorizer(
    *,
    min_df: int,
    max_features: int | None,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Create the TF-IDF unigram+bigram feature extractor (fit strictly on train)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        max_features=max_features,
        token_pattern=r"(?u)\b\w\w+\b",
        dtype=np.float64,
    )


def fit_logreg_classifier(
    x_train,
    y_train: np.ndarray,
    *,
    c_value: float,
    class_weight: dict[int, float] | None,
    seed: int,
    max_iter: int,
) -> LogisticRegression:
    """Fit L2-regularized multinomial Logistic Regression on sparse TF-IDF features."""
    clf = LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=max_iter,
        random_state=seed,
    )
    clf.fit(x_train, y_train)
    return clf


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Compute overall metrics, per-class precision/recall/F1, and 6x6 confusion matrix."""
    label_indices = list(range(len(SEVERITIES)))
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_indices,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    macro_f1 = float(f1_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=label_indices, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    blocker_rec = float(rec[LABEL_TO_INDEX["blocker"]])
    critical_rec = float(rec[LABEL_TO_INDEX["critical"]])
    bc_macro_rec = 0.5 * (blocker_rec + critical_rec)
    ll = float(log_loss(y_true, y_prob, labels=label_indices)) if y_prob is not None else float("nan")

    overall = {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "blocker_recall": blocker_rec,
        "critical_recall": critical_rec,
        "blocker_critical_macro_recall": bc_macro_rec,
        "log_loss": ll,
    }

    per_class = pd.DataFrame(
        [
            {
                "severity": SEVERITIES[i],
                "support": int(supp[i]),
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "predicted_count": int(cm[:, i].sum()),
            }
            for i in label_indices
        ]
    )
    return overall, per_class, cm


def compute_majority_reference(
    y_train: np.ndarray,
    eval_labels: dict[str, np.ndarray],
) -> tuple[list[dict], list[dict]]:
    """Compute the always-majority ('normal') baseline on val and test splits."""
    counts = np.bincount(y_train, minlength=len(SEVERITIES))
    maj_idx = int(np.argmax(counts))
    overall_rows: list[dict] = []
    per_class_rows: list[dict] = []

    for split_name in EVAL_SPLITS:
        y_true = eval_labels[split_name]
        y_pred = np.full_like(y_true, maj_idx)
        # Empirical train prior probabilities for reference log-loss.
        priors = counts / counts.sum()
        y_prob = np.tile(priors, (len(y_true), 1))
        overall, per_class, _ = evaluate_predictions(y_true, y_pred, y_prob)
        overall_rows.append({"variant": "majority_normal", "split": split_name, **overall})
        for row in per_class.to_dict(orient="records"):
            per_class_rows.append({"variant": "majority_normal", "split": split_name, **row})

    return overall_rows, per_class_rows


def extract_top_features(
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
    *,
    top_n: int = 15,
) -> pd.DataFrame:
    """Extract top positive log-odds n-gram features for each severity class."""
    feature_names = vectorizer.get_feature_names_out()
    coef = clf.coef_
    rows = []
    for class_idx, severity in enumerate(SEVERITIES):
        weights = coef[class_idx]
        top_indices = np.argsort(weights)[::-1][:top_n]
        for rank, feat_idx in enumerate(top_indices, start=1):
            rows.append(
                {
                    "severity": severity,
                    "rank": rank,
                    "term": str(feature_names[feat_idx]),
                    "coefficient": float(weights[feat_idx]),
                }
            )
    return pd.DataFrame(rows)


def compute_project_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    variant: str,
    split_name: str,
) -> list[dict]:
    """Compute Macro-F1, Weighted-F1, and Accuracy broken down by Project."""
    if "Project" not in df.columns:
        return []
    rows = []
    projects = strings(df["Project"]).str.strip()
    project_order = projects.value_counts().index.tolist()
    for proj in project_order:
        mask = projects.eq(proj).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        present = sorted(set(yt.tolist()))
        rows.append(
            {
                "variant": variant,
                "split": split_name,
                "project": proj,
                "records": int(mask.sum()),
                "macro_f1_all6": float(
                    f1_score(yt, yp, labels=list(range(len(SEVERITIES))), average="macro", zero_division=0)
                ),
                "macro_f1_present": float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)),
                "weighted_f1": float(
                    f1_score(yt, yp, labels=list(range(len(SEVERITIES))), average="weighted", zero_division=0)
                ),
                "accuracy": float(accuracy_score(yt, yp)),
            }
        )
    return rows


def format_confusion_df(cm: np.ndarray, *, normalized: bool = False) -> pd.DataFrame:
    """Convert a 6x6 confusion matrix array into a labeled DataFrame."""
    if normalized:
        row_sums = cm.sum(axis=1, keepdims=True)
        values = np.divide(100.0 * cm, np.maximum(row_sums, 1))
        df = pd.DataFrame(values, index=SEVERITIES, columns=[f"pred_{s}" for s in SEVERITIES])
    else:
        df = pd.DataFrame(cm, index=SEVERITIES, columns=[f"pred_{s}" for s in SEVERITIES])
    df.index.name = "true_severity"
    return df.reset_index()


def save_plots(
    overall_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    search_df: pd.DataFrame,
    cms: dict[tuple[str, str], np.ndarray],
    top_features_df: pd.DataFrame,
    primary_variant: str,
    figures_dir: Path,
) -> list[str]:
    """Generate evaluation, ablation, confusion-matrix, and feature-weight figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def save(fig, name: str) -> None:
        fig.savefig(figures_dir / name, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append(name)

    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.constrained_layout.use": True,
        }
    ):
        # 1. Overall model comparison on validation & test splits
        metric_specs = [
            ("macro_f1", "Macro-F1"),
            ("weighted_f1", "Weighted-F1"),
            ("accuracy", "Accuracy"),
            ("blocker_recall", "Blocker Recall"),
            ("critical_recall", "Critical Recall"),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
        x = np.arange(len(metric_specs))
        width = 0.25
        variants_order = ("majority_normal", "unweighted", "balanced")
        for ax, split_name in zip(axes, EVAL_SPLITS):
            sub = overall_df.loc[overall_df["split"].eq(split_name)].set_index("variant")
            for offset, variant in zip((-width, 0.0, width), variants_order):
                vals = [float(sub.loc[variant, key]) for key, _ in metric_specs]
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width,
                    label=VARIANT_LABELS[variant],
                    color=VARIANT_COLORS[variant],
                )
                ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=3, fontsize=8, rotation=90)
            ax.set_xticks(x, [label for _, label in metric_specs], rotation=15, ha="right")
            ax.set(
                title=f"{split_name.upper()} Split Comparison",
                ylabel="Score",
                ylim=(0, 1.08),
            )
            ax.grid(axis="y", linestyle=":", alpha=0.45)
            ax.set_axisbelow(True)
        axes[0].legend(frameon=False, loc="upper left")
        fig.suptitle("Logistic Regression Baseline vs. Majority Reference (Val & Held-Out Test)")
        save(fig, "model_comparison.png")

        # 2. Per-class F1 and Recall comparison on held-out test set
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
        x_cls = np.arange(len(SEVERITIES))
        width_cls = 0.34
        test_pc = per_class_df.loc[per_class_df["split"].eq("test")]
        for ax, metric_col, metric_title in zip(
            axes, ("f1", "recall"), ("Per-Class F1 (Test)", "Per-Class Recall (Test)")
        ):
            for offset, variant in zip((-width_cls / 2, width_cls / 2), VARIANTS):
                sub = test_pc.loc[test_pc["variant"].eq(variant)].set_index("severity").reindex(SEVERITIES)
                vals = sub[metric_col].to_numpy(dtype=float)
                bars = ax.bar(
                    x_cls + offset,
                    vals,
                    width=width_cls,
                    label=VARIANT_LABELS[variant],
                    color=VARIANT_COLORS[variant],
                )
                ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=3, fontsize=8.5)
            ax.set_xticks(x_cls, SEVERITIES)
            ax.set(title=metric_title, ylabel="Score", ylim=(0, 1.08))
            ax.grid(axis="y", linestyle=":", alpha=0.45)
            ax.set_axisbelow(True)
        axes[0].legend(frameon=False, loc="upper right")
        fig.suptitle("Weighted vs. Unweighted Ablation: Per-Class Test Performance")
        save(fig, "per_class_f1_recall_test.png")

        # 3. 6x6 Normalized Confusion Matrices (for both val and test)
        for split_name in EVAL_SPLITS:
            fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
            im = None
            for ax, variant in zip(axes, VARIANTS):
                cm = cms[(variant, split_name)]
                row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
                cm_pct = 100.0 * cm / row_sums
                im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
                ax.set_xticks(range(len(SEVERITIES)), SEVERITIES, rotation=30, ha="right")
                ax.set_yticks(range(len(SEVERITIES)), SEVERITIES)
                ax.set(
                    title=f"{VARIANT_LABELS[variant]} ({split_name.upper()})",
                    xlabel="Predicted Severity",
                    ylabel="True Severity",
                )
                for i in range(len(SEVERITIES)):
                    for j in range(len(SEVERITIES)):
                        pct = cm_pct[i, j]
                        cnt = cm[i, j]
                        txt_color = "white" if pct >= 52.0 else "#1E242B"
                        ax.text(
                            j,
                            i,
                            f"{pct:.1f}%\n({cnt:,})",
                            ha="center",
                            va="center",
                            fontsize=7.8,
                            color=txt_color,
                        )
            cbar = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.02)
            cbar.set_label("Row-normalized recall (%)")
            cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            fig.suptitle(f"6x6 Confusion Matrices on {split_name.upper()} Split (Row-Normalized % & Count)")
            save(fig, f"confusion_matrices_{split_name}.png")

        # 4. Validation regularization (C) & min_df ablation curve
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        linestyles = ["-", "--", ":"]
        min_dfs = sorted(search_df["min_df"].unique().tolist())
        for ax, metric_col, title, ylabel in (
            (axes[0], "val_macro_f1", "Validation Macro-F1 vs. C", "Validation Macro-F1"),
            (
                axes[1],
                "val_blocker_critical_macro_recall",
                "Validation Mean (Blocker, Critical) Recall vs. C",
                "Mean Blocker & Critical Recall",
            ),
        ):
            for variant in VARIANTS:
                for idx_m, mdf in enumerate(min_dfs):
                    sub = search_df.loc[
                        search_df["variant"].eq(variant) & search_df["min_df"].eq(mdf)
                    ].sort_values("C")
                    ax.plot(
                        sub["C"],
                        sub[metric_col],
                        marker="o",
                        linestyle=linestyles[idx_m % len(linestyles)],
                        color=VARIANT_COLORS[variant],
                        linewidth=1.8,
                        label=f"{variant} (min_df={mdf})",
                    )
            ax.set_xscale("log")
            ax.set(title=title, xlabel="Inverse Regularization Strength (C, log scale)", ylabel=ylabel)
            ax.grid(True, linestyle=":", alpha=0.45)
        axes[0].legend(frameon=False, fontsize=8.5, handlelength=2.8)
        fig.suptitle("Validation Hyperparameter Selection (Strictly on val.csv)")
        save(fig, "val_hyperparameter_ablation.png")

        # 5. Top TF-IDF learned n-gram features by severity class (primary model)
        fig, axes = plt.subplots(3, 2, figsize=(13, 11.5))
        for ax, severity in zip(axes.flat, SEVERITIES):
            sub = top_features_df.loc[top_features_df["severity"].eq(severity)].head(10).iloc[::-1]
            bars = ax.barh(sub["term"], sub["coefficient"], color=COLORS[severity])
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
            max_val = float(sub["coefficient"].max()) if not sub.empty else 1.0
            ax.set(
                title=f"{severity}",
                xlabel="Positive Logistic Regression Weight",
                xlim=(0, max_val * 1.18),
            )
            ax.grid(axis="x", linestyle=":", alpha=0.4)
            ax.set_axisbelow(True)
        fig.suptitle(f"Top 10 Positive TF-IDF Features per Severity Class ({VARIANT_LABELS[primary_variant]})")
        save(fig, "top_features_by_class.png")

    return saved


def write_report(
    output_dir: Path,
    lock_info: dict,
    selected: dict[str, dict],
    primary_variant: str,
    overall_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    search_df: pd.DataFrame,
    project_df: pd.DataFrame,
    top_features_df: pd.DataFrame,
    figures: list[str],
    seed: int,
) -> None:
    """Write the Markdown technical report for Milestone W2."""

    def fmt_float(df: pd.DataFrame, cols: tuple[str, ...], digits: int = 4) -> pd.DataFrame:
        out = df.copy()
        for col in cols:
            if col in out.columns:
                out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{float(v):.{digits}f}")
        return out

    val_overall = overall_df.loc[overall_df["split"].eq("val")].drop(columns=["split"])
    test_overall = overall_df.loc[overall_df["split"].eq("test")].drop(columns=["split"])

    unw_test = overall_df.loc[overall_df["variant"].eq("unweighted") & overall_df["split"].eq("test")].iloc[0]
    bal_test = overall_df.loc[overall_df["variant"].eq("balanced") & overall_df["split"].eq("test")].iloc[0]
    maj_test = overall_df.loc[overall_df["variant"].eq("majority_normal") & overall_df["split"].eq("test")].iloc[0]

    unw_val = overall_df.loc[overall_df["variant"].eq("unweighted") & overall_df["split"].eq("val")].iloc[0]
    bal_val = overall_df.loc[overall_df["variant"].eq("balanced") & overall_df["split"].eq("val")].iloc[0]

    metric_cols = (
        "macro_f1",
        "weighted_f1",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "blocker_recall",
        "critical_recall",
        "blocker_critical_macro_recall",
        "log_loss",
    )

    lines = [
        "# Classical Baseline Report: TF-IDF + Logistic Regression (IPR W2)",
        "",
        "Trained L2-regularized multinomial Logistic Regression on TF-IDF unigram/bigram features "
        f"(seed `{seed}`) strictly using the locked W1 grouped splits (`train={lock_info['counts']['train']:,}`, "
        f"`val={lock_info['counts']['val']:,}`, `test={lock_info['counts']['test']:,}`).",
        "",
        "## Key Findings & Weighted vs. Unweighted Ablation Summary",
        "",
        f"- **Split lock verified:** `{lock_info['verified']}` (`zero_text_leakage={lock_info['zero_text_leakage']}`). "
        "TF-IDF vocabularies, IDF weights, and balanced class weights were computed strictly on `train.csv`.",
        f"- **Primary model by Validation Macro-F1:** `{primary_variant}` "
        f"(Val Macro-F1 = **{max(unw_val['macro_f1'], bal_val['macro_f1']):.4f}**, "
        f"Test Macro-F1 = **{(bal_test if primary_variant == 'balanced' else unw_test)['macro_f1']:.4f}**).",
        f"- **Gain over majority reference (`normal`):** Both Logistic Regression variants substantially outperform "
        f"the always-`normal` baseline on held-out Test Macro-F1 (`{maj_test['macro_f1']:.4f}` → "
        f"**`{unw_test['macro_f1']:.4f}`** unweighted, **`{bal_test['macro_f1']:.4f}`** balanced).",
        f"- **Ablation trade-off (Macro-F1 & minority recall vs. overall accuracy):**",
        f"  - **Unweighted LogReg** achieves higher overall Test Accuracy (**{100*unw_test['accuracy']:.2f}%**) "
        f"and Weighted-F1 (**{unw_test['weighted_f1']:.4f}**), with Test Macro-F1 = **{unw_test['macro_f1']:.4f}**, "
        f"`blocker` recall = **{100*unw_test['blocker_recall']:.2f}%**, and `critical` recall = **{100*unw_test['critical_recall']:.2f}%**.",
        f"  - **Balanced LogReg** (train-only inverse-frequency weights, `blocker=18.64` to `normal=0.20`) "
        f"raises minority sensitivity dramatically — `blocker` recall = **{100*bal_test['blocker_recall']:.2f}%**, "
        f"`critical` recall = **{100*bal_test['critical_recall']:.2f}%**, Test Macro-Recall = **{bal_test['macro_recall']:.4f}** — "
        f"with Test Macro-F1 = **{bal_test['macro_f1']:.4f}** and Test Accuracy = **{100*bal_test['accuracy']:.2f}%** due to increased minority false positives on `normal` reports.",
        "",
        "## Selected Configurations (Tuned Strictly on `val.csv`)",
        "",
    ]

    sel_rows = []
    for variant in VARIANTS:
        cfg = selected[variant]
        sel_rows.append(
            {
                "variant": variant,
                "min_df": cfg["min_df"],
                "max_features": cfg["max_features"] if cfg["max_features"] is not None else "all",
                "vocab_size": cfg["vocab_size"],
                "C": cfg["C"],
                "n_iter": cfg["n_iter"],
                "val_macro_f1": f"{cfg['val_macro_f1']:.4f}",
                "val_blocker_critical_recall": f"{cfg['val_blocker_critical_macro_recall']:.4f}",
                "fit_seconds": f"{cfg['fit_seconds']:.2f}",
            }
        )
    lines += [markdown_table(pd.DataFrame(sel_rows)), ""]

    lines += [
        "## Overall Performance: Validation Split (`val.csv`)",
        "",
        markdown_table(fmt_float(val_overall, metric_cols, 4)),
        "",
        "## Overall Performance: Held-Out Test Split (`test.csv`)",
        "",
        markdown_table(fmt_float(test_overall, metric_cols, 4)),
        "",
        "## Per-Class Performance on Held-Out Test Split (`test.csv`)",
        "",
    ]

    for variant in VARIANTS:
        sub = per_class_df.loc[per_class_df["split"].eq("test") & per_class_df["variant"].eq(variant)].drop(
            columns=["variant", "split"]
        )
        lines += [
            f"### {VARIANT_LABELS[variant]} — Test Per-Class Metrics",
            "",
            markdown_table(fmt_float(sub, ("precision", "recall", "f1"), 4)),
            "",
        ]

    lines += [
        "## Per-Class Performance on Validation Split (`val.csv`)",
        "",
    ]
    for variant in VARIANTS:
        sub = per_class_df.loc[per_class_df["split"].eq("val") & per_class_df["variant"].eq(variant)].drop(
            columns=["variant", "split"]
        )
        lines += [
            f"### {VARIANT_LABELS[variant]} — Validation Per-Class Metrics",
            "",
            markdown_table(fmt_float(sub, ("precision", "recall", "f1"), 4)),
            "",
        ]

    if not project_df.empty:
        test_proj = project_df.loc[project_df["split"].eq("test") & project_df["variant"].eq(primary_variant)].drop(
            columns=["variant", "split"]
        )
        lines += [
            f"## Held-Out Test Performance by Project ({VARIANT_LABELS[primary_variant]})",
            "",
            markdown_table(fmt_float(test_proj, ("macro_f1_all6", "macro_f1_present", "weighted_f1", "accuracy"), 4)),
            "",
            "Full project tables for both `unweighted` and `balanced` models on `val` and `test` are saved in `tables/project_metrics.csv`.",
            "",
        ]

    # Top 5 features preview table
    feat_preview_rows = []
    for severity in SEVERITIES:
        terms = top_features_df.loc[top_features_df["severity"].eq(severity)].head(8)
        formatted = ", ".join(f"`{t}` ({w:.2f})" for t, w in zip(terms["term"], terms["coefficient"]))
        feat_preview_rows.append({"severity": severity, "top_positive_tfidf_features": formatted})
    lines += [
        f"## Top Learned Positive TF-IDF Features ({VARIANT_LABELS[primary_variant]})",
        "",
        markdown_table(pd.DataFrame(feat_preview_rows)),
        "",
        "Full top-15 feature weights per severity class are saved in `tables/top_features_by_class.csv`.",
        "",
        "## Validation Grid Search Summary",
        "",
        f"Evaluated **{len(search_df)}** hyperparameter configurations strictly on `val.csv` (see `tables/val_hyperparameter_search.csv`).",
        "",
        "## Figures",
        "",
    ]
    for fig_name in figures:
        lines += [f"![{fig_name.removesuffix('.png').replace('_', ' ')}](figures/{fig_name})", ""]

    (output_dir / "logreg_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(
    splits_dir: Path,
    split_metadata_path: Path,
    output_dir: Path,
    models_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    c_grid: tuple[float, ...] = DEFAULT_C_GRID,
    min_df_grid: tuple[int, ...] = DEFAULT_MIN_DF_GRID,
    max_features: int | None = None,
    max_iter: int = 1000,
    skip_split_lock: bool = False,
) -> dict:
    splits_dir = splits_dir.resolve()
    split_metadata_path = split_metadata_path.resolve()
    output_dir = output_dir.resolve()
    models_dir = models_dir.resolve()

    dfs, train_weights_by_name, lock_info = load_and_verify_splits(
        splits_dir,
        split_metadata_path,
        skip_split_lock=skip_split_lock,
    )
    train_weights_by_idx = {LABEL_TO_INDEX[s]: w for s, w in train_weights_by_name.items()}

    x_texts = {s: dfs[s]["_text"].tolist() for s in ("train", "val", "test")}
    y_arrays = {s: dfs[s]["_label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64) for s in ("train", "val", "test")}

    # Pre-fit TF-IDF vectorizers per min_df strictly on training text.
    vectorizers: dict[int, TfidfVectorizer] = {}
    x_matrices: dict[int, dict[str, object]] = {}
    for min_df in min_df_grid:
        vec = make_vectorizer(min_df=min_df, max_features=max_features, sublinear_tf=True)
        x_tr = vec.fit_transform(x_texts["train"])
        x_va = vec.transform(x_texts["val"])
        x_te = vec.transform(x_texts["test"])
        vectorizers[min_df] = vec
        x_matrices[min_df] = {"train": x_tr, "val": x_va, "test": x_te}

    # Validation hyperparameter search independently for unweighted vs balanced.
    search_rows: list[dict] = []
    best_models: dict[str, tuple[int, LogisticRegression, dict]] = {}

    for variant in VARIANTS:
        cw = None if variant == "unweighted" else train_weights_by_idx
        best_key: tuple[float, float, float] | None = None
        best_bundle = None

        for min_df in min_df_grid:
            x_tr = x_matrices[min_df]["train"]
            x_va = x_matrices[min_df]["val"]
            vocab_size = int(len(vectorizers[min_df].vocabulary_))

            for c_val in c_grid:
                t0 = time.perf_counter()
                clf = fit_logreg_classifier(
                    x_tr,
                    y_arrays["train"],
                    c_value=c_val,
                    class_weight=cw,
                    seed=seed,
                    max_iter=max_iter,
                )
                elapsed = time.perf_counter() - t0
                val_prob = clf.predict_proba(x_va)
                val_pred = np.argmax(val_prob, axis=1)
                val_metrics, _, _ = evaluate_predictions(y_arrays["val"], val_pred, val_prob)
                n_iter = int(np.max(clf.n_iter_))

                row = {
                    "variant": variant,
                    "min_df": int(min_df),
                    "max_features": max_features,
                    "vocab_size": vocab_size,
                    "C": float(c_val),
                    "n_iter": n_iter,
                    "fit_seconds": elapsed,
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics["weighted_f1"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_blocker_recall": val_metrics["blocker_recall"],
                    "val_critical_recall": val_metrics["critical_recall"],
                    "val_blocker_critical_macro_recall": val_metrics["blocker_critical_macro_recall"],
                    "val_log_loss": val_metrics["log_loss"],
                }
                search_rows.append(row)

                # Primary selection criterion: Validation Macro-F1; tie-break by Blocker/Critical recall, then simpler C.
                score_key = (
                    round(val_metrics["macro_f1"], 8),
                    round(val_metrics["blocker_critical_macro_recall"], 8),
                    -float(c_val),
                )
                if best_key is None or score_key > best_key:
                    best_key = score_key
                    best_bundle = (min_df, clf, row)

        assert best_bundle is not None
        best_models[variant] = best_bundle

    search_df = pd.DataFrame(search_rows).sort_values(
        ["variant", "val_macro_f1", "val_blocker_critical_macro_recall"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    # Evaluate selected models + majority reference on val and held-out test.
    overall_rows, per_class_rows = compute_majority_reference(
        y_arrays["train"],
        {"val": y_arrays["val"], "test": y_arrays["test"]},
    )
    project_rows: list[dict] = []
    cms: dict[tuple[str, str], np.ndarray] = {}
    selected_meta: dict[str, dict] = {}
    saved_prediction_files: list[str] = []
    saved_model_files: list[str] = []

    preds_dir = output_dir / "predictions"
    tables_dir = output_dir / "tables"
    preds_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    for variant in VARIANTS:
        min_df, clf, best_row = best_models[variant]
        vec = vectorizers[min_df]
        selected_meta[variant] = best_row

        # Save fitted sklearn Pipeline (.joblib) under git-ignored models/logreg/.
        pipe = Pipeline([("tfidf", vec), ("logreg", clf)])
        model_path = models_dir / f"logreg_{variant}.joblib"
        joblib.dump(pipe, model_path)
        saved_model_files.append(str(model_path))

        for split_name in EVAL_SPLITS:
            x_eval = x_matrices[min_df][split_name]
            y_true = y_arrays[split_name]
            y_prob = clf.predict_proba(x_eval)
            y_pred = np.argmax(y_prob, axis=1)

            overall, per_class, cm = evaluate_predictions(y_true, y_pred, y_prob)
            overall_rows.append({"variant": variant, "split": split_name, **overall})
            for row in per_class.to_dict(orient="records"):
                per_class_rows.append({"variant": variant, "split": split_name, **row})
            cms[(variant, split_name)] = cm

            # Save confusion matrices (counts and row-normalized %)
            format_confusion_df(cm, normalized=False).to_csv(
                tables_dir / f"confusion_matrix_{variant}_{split_name}_counts.csv",
                index=False,
            )
            format_confusion_df(cm, normalized=True).to_csv(
                tables_dir / f"confusion_matrix_{variant}_{split_name}_pct.csv",
                index=False,
            )

            project_rows.extend(
                compute_project_metrics(
                    dfs[split_name],
                    y_true,
                    y_pred,
                    variant=variant,
                    split_name=split_name,
                )
            )

            # Save row-level predictions & probabilities for W6-W7 paired bootstrap analysis.
            pred_df = pd.DataFrame(
                {
                    "source_record": dfs[split_name]["source_record"].to_numpy(),
                    "Project": dfs[split_name]["Project"].to_numpy() if "Project" in dfs[split_name].columns else "",
                    "Bug ID": dfs[split_name]["Bug ID"].to_numpy() if "Bug ID" in dfs[split_name].columns else "",
                    "true_label": [SEVERITIES[i] for i in y_true],
                    "pred_label": [SEVERITIES[i] for i in y_pred],
                    "is_correct": (y_true == y_pred),
                }
            )
            for idx_s, sev in enumerate(SEVERITIES):
                pred_df[f"prob_{sev}"] = np.round(y_prob[:, idx_s], 6)
            pred_filename = f"logreg_{variant}_{split_name}_predictions.csv"
            pred_df.to_csv(preds_dir / pred_filename, index=False)
            saved_prediction_files.append(f"predictions/{pred_filename}")

    overall_df = pd.DataFrame(overall_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    project_df = pd.DataFrame(project_rows)

    primary_variant = max(
        VARIANTS,
        key=lambda v: (
            selected_meta[v]["val_macro_f1"],
            selected_meta[v]["val_blocker_critical_macro_recall"],
        ),
    )
    primary_min_df, primary_clf, _ = best_models[primary_variant]
    top_features_df = extract_top_features(vectorizers[primary_min_df], primary_clf, top_n=15)

    # Also save top features for both variants for complete interpretability comparison.
    all_feat_frames = []
    for variant in VARIANTS:
        mdf, clf, _ = best_models[variant]
        df_f = extract_top_features(vectorizers[mdf], clf, top_n=15)
        df_f.insert(0, "variant", variant)
        all_feat_frames.append(df_f)
    all_top_features_df = pd.concat(all_feat_frames, ignore_index=True)

    # Export summary tables
    overall_df.to_csv(tables_dir / "overall_metrics.csv", index=False)
    per_class_df.to_csv(tables_dir / "per_class_metrics.csv", index=False)
    search_df.to_csv(tables_dir / "val_hyperparameter_search.csv", index=False)
    if not project_df.empty:
        project_df.to_csv(tables_dir / "project_metrics.csv", index=False)
    top_features_df.to_csv(tables_dir / "top_features_by_class.csv", index=False)
    all_top_features_df.to_csv(tables_dir / "top_features_all_variants.csv", index=False)

    figures = save_plots(
        overall_df,
        per_class_df,
        search_df,
        cms,
        top_features_df,
        primary_variant,
        output_dir / "figures",
    )

    write_report(
        output_dir,
        lock_info,
        selected_meta,
        primary_variant,
        overall_df,
        per_class_df,
        search_df,
        project_df,
        top_features_df,
        figures,
        seed,
    )

    import scipy
    import sklearn

    metadata = {
        "milestone": "W2",
        "model_family": "TF-IDF (unigram/bigram) + Multinomial Logistic Regression",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": seed,
        "split_lock": lock_info,
        "train_balanced_weights": train_weights_by_name,
        "search_grid": {
            "C": list(c_grid),
            "min_df": list(min_df_grid),
            "max_features": max_features,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "max_iter": max_iter,
        },
        "primary_variant_by_val_macro_f1": primary_variant,
        "selected_configs": selected_meta,
        "overall_metrics": overall_df.to_dict(orient="records"),
        "artifacts": {
            "report_file": "logreg_report.md",
            "metadata_file": "logreg_metadata.json",
            "tables": sorted(p.name for p in tables_dir.glob("*.csv")),
            "figures": [f"figures/{name}" for name in figures],
            "predictions": saved_prediction_files,
            "models": saved_model_files,
        },
    }
    (output_dir / "logreg_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def _parse_float_list(raw: str) -> tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in raw.split(",") if x.strip())
    if not vals or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("Values must be comma-separated positive floats.")
    return vals


def _parse_int_list(raw: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError("Values must be comma-separated integers >= 1.")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits", help="Directory with train/val/test CSVs")
    parser.add_argument(
        "--split-metadata",
        type=Path,
        default=ROOT / "reports" / "splits" / "split_metadata.json",
        help="Locked W1 split metadata JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "baselines" / "logreg",
        help="Directory for W2 baseline reports, tables, figures, and predictions",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / "models" / "logreg",
        help="Directory for serialized joblib pipelines (git-ignored)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    parser.add_argument(
        "--c-grid",
        type=_parse_float_list,
        default=DEFAULT_C_GRID,
        help="Comma-separated C values for validation tuning (default: 0.25,0.5,1.0,2.0,5.0,10.0,20.0)",
    )
    parser.add_argument(
        "--min-df-grid",
        type=_parse_int_list,
        default=DEFAULT_MIN_DF_GRID,
        help="Comma-separated TF-IDF min_df values for validation tuning (default: 2,5)",
    )
    parser.add_argument("--max-features", type=int, default=None, help="Optional TF-IDF vocabulary cap (default: uncapped)")
    parser.add_argument("--max-iter", type=int, default=1000, help="Max L-BFGS iterations (default: 1000)")
    parser.add_argument(
        "--skip-split-lock",
        action="store_true",
        help="Skip W1 split_metadata.json verification (for custom splits)",
    )
    args = parser.parse_args()

    try:
        meta = run(
            args.splits_dir,
            args.split_metadata,
            args.output_dir,
            args.models_dir,
            seed=args.seed,
            c_grid=args.c_grid,
            min_df_grid=args.min_df_grid,
            max_features=args.max_features,
            max_iter=args.max_iter,
            skip_split_lock=args.skip_split_lock,
        )
    except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError) as err:
        parser.exit(1, f"Logistic Regression baseline failed: {err}\n")

    primary = meta["primary_variant_by_val_macro_f1"]
    test_scores = {
        r["variant"]: r for r in meta["overall_metrics"] if r["split"] == "test"
    }
    print(
        "W2 Logistic Regression complete | "
        f"unweighted test Macro-F1={test_scores['unweighted']['macro_f1']:.4f} "
        f"(Acc={100*test_scores['unweighted']['accuracy']:.2f}%), "
        f"balanced test Macro-F1={test_scores['balanced']['macro_f1']:.4f} "
        f"(Acc={100*test_scores['balanced']['accuracy']:.2f}%) | "
        f"primary={primary} | Report: {(args.output_dir / 'logreg_report.md').resolve()}"
    )


if __name__ == "__main__":
    main()
