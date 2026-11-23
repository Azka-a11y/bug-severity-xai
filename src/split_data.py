"""Audit-locked, leakage-free grouped 70/15/15 train/val/test split (IPR W1).

Run ``python src/split_data.py --help`` for the command-line interface.
The raw input CSV is never modified. Duplicate normalized descriptions are kept
in a single partition to prevent train/validation/test text leakage, conflicting
labels are flagged without relabeling, and class weights are computed strictly
from the training partition.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
from pathlib import Path
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

try:
    from explore_data import (
        COLORS,
        ROOT,
        SEVERITIES,
        markdown_table,
        normalize_text,
        resolve_column,
        strings,
    )
except ImportError:  # pragma: no cover - supports `python -m src.split_data`
    from src.explore_data import (
        COLORS,
        ROOT,
        SEVERITIES,
        markdown_table,
        normalize_text,
        resolve_column,
        strings,
    )


SPLITS = ("train", "val", "test")
SPLIT_COLORS = {"train": "#356C9B", "val": "#C97835", "test": "#73395D"}
DEFAULT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 42


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def verify_audit_lock(
    df: pd.DataFrame,
    raw_bytes: bytes,
    columns: dict[str, str | None],
    eda_metadata_path: Path,
    *,
    skip_audit_lock: bool = False,
) -> dict:
    """Verify source bytes and dataset invariants against the locked EDA metadata."""
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = strings(df[columns["text"]])
    labels = strings(df[columns["label"]]).str.strip().str.casefold()
    blank_text_rows = int(text.str.strip().eq("").sum())
    missing_label_rows = int(labels.eq("").sum())
    unknown_label_rows = int((~labels.isin(SEVERITIES) & labels.ne("")).sum())
    valid_label_rows = int(labels.isin(SEVERITIES).sum())
    absent_classes = [s for s in SEVERITIES if not labels.eq(s).any()]

    duplicate_bug_key_groups = 0
    if columns["project"] is not None and columns["bug_id"] is not None:
        proj = strings(df[columns["project"]]).str.strip()
        bug_id = strings(df[columns["bug_id"]]).str.strip()
        present = proj.ne("") & bug_id.ne("")
        key_df = pd.DataFrame({"project": proj.loc[present], "bug_id": bug_id.loc[present]})
        dup_mask = key_df.duplicated(["project", "bug_id"], keep=False)
        duplicate_bug_key_groups = int(key_df.loc[dup_mask].groupby(["project", "bug_id"]).ngroups)

    if blank_text_rows or missing_label_rows or unknown_label_rows:
        raise ValueError(
            "Input contains invalid rows "
            f"(blank_text={blank_text_rows}, missing_label={missing_label_rows}, unknown_label={unknown_label_rows})."
        )
    if absent_classes:
        raise ValueError(f"Input is missing expected severity classes: {absent_classes}")

    expected_sha256 = None
    expected_records = len(df)
    if not skip_audit_lock:
        if not eda_metadata_path.exists():
            raise ValueError(
                f"EDA metadata lock file not found at {eda_metadata_path}. "
                "Run src/explore_data.py first or pass --skip-audit-lock for custom data."
            )
        eda_meta = json.loads(eda_metadata_path.read_text(encoding="utf-8"))
        expected_sha256 = eda_meta.get("input_sha256")
        if expected_sha256 != actual_sha256:
            raise ValueError(
                f"Audit lock SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}."
            )
        eda_metrics = eda_meta.get("metrics", {})
        expected_records = int(eda_metrics.get("records", -1))
        checks = [
            ("records", len(df), expected_records),
            ("valid_label_rows", valid_label_rows, eda_metrics.get("valid_label_rows")),
            ("missing_label_rows", missing_label_rows, eda_metrics.get("missing_label_rows")),
            ("unknown_label_rows", unknown_label_rows, eda_metrics.get("unknown_label_rows")),
            ("blank_text_rows", blank_text_rows, eda_metrics.get("blank_text_rows")),
            ("duplicate_bug_key_groups", duplicate_bug_key_groups, eda_metrics.get("duplicate_bug_key_groups")),
        ]
        for name, actual_val, expected_val in checks:
            if actual_val != expected_val:
                raise ValueError(f"Audit lock mismatch for {name}: expected {expected_val}, got {actual_val}.")

    return {
        "verified": not skip_audit_lock,
        "skipped": skip_audit_lock,
        "eda_metadata_path": str(eda_metadata_path) if not skip_audit_lock else None,
        "expected_sha256": expected_sha256,
        "actual_sha256": actual_sha256,
        "records": len(df),
        "valid_label_rows": valid_label_rows,
        "missing_label_rows": missing_label_rows,
        "unknown_label_rows": unknown_label_rows,
        "blank_text_rows": blank_text_rows,
        "duplicate_bug_key_groups": duplicate_bug_key_groups,
    }


def prepare_grouped_records(df: pd.DataFrame, columns: dict[str, str | None]) -> pd.DataFrame:
    """Attach canonical severity labels, text hashes, and duplicate/conflict audit flags."""
    text = strings(df[columns["text"]])
    labels = strings(df[columns["label"]]).str.strip().str.casefold()
    normalized = normalize_text(text)
    project_vals = (
        strings(df[columns["project"]]).str.strip().replace("", "<missing>")
        if columns["project"] is not None
        else pd.Series("<none>", index=df.index, dtype="string")
    )

    records = df.copy().reset_index(drop=True)
    records.insert(0, "source_record", records.index + 1)
    records["_severity"] = labels.to_numpy()
    records["_project"] = project_vals.to_numpy()
    records["exact_text_sha256"] = text.map(sha256_text)
    records["normalized_text_sha256"] = normalized.map(sha256_text)

    group_stats = (
        records.groupby("normalized_text_sha256", sort=False)["_severity"]
        .agg(
            group_size="size",
            distinct_labels="nunique",
            group_labels=lambda s: ", ".join(sorted(s.unique())),
        )
        .reset_index()
    )
    records = records.merge(group_stats, on="normalized_text_sha256", how="left", sort=False)
    records["is_normalized_duplicate"] = records["group_size"] > 1
    records["has_label_conflict"] = records["distinct_labels"] > 1
    return records


def assign_grouped_splits(
    records: pd.DataFrame,
    ratios: dict[str, float],
    seed: int,
) -> pd.Series:
    """Partition normalized-text groups into train/val/test preserving 6-class & project balance."""
    if not all(r > 0 for r in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must be positive and sum to 1.0; got {ratios}.")

    global_class_counts = records["_severity"].value_counts().to_dict()
    rarity_rank = {s: idx for idx, s in enumerate(sorted(SEVERITIES, key=lambda c: (global_class_counts.get(c, 0), c)))}

    # Build one entry per indivisible normalized_text_sha256 group.
    group_entries: dict[str, dict] = {}
    for gid, lbl, proj in zip(records["normalized_text_sha256"], records["_severity"], records["_project"]):
        entry = group_entries.get(gid)
        if entry is None:
            entry = {"gid": gid, "size": 0, "classes": Counter(), "projects": Counter()}
            group_entries[gid] = entry
        entry["size"] += 1
        entry["classes"][lbl] += 1
        entry["projects"][proj] += 1

    strata: dict[tuple[str, str], list[dict]] = {}
    for entry in group_entries.values():
        # Assign primary label by rarest class in group so minority instances are stratified early.
        primary_label = min(entry["classes"], key=lambda c: (rarity_rank[c], -entry["classes"][c], c))
        primary_project = min(entry["projects"], key=lambda p: (-entry["projects"][p], p))
        entry["primary_label"] = primary_label
        strata.setdefault((primary_label, primary_project), []).append(entry)

    rng = random.Random(seed)
    class_target = {s: {c: global_class_counts.get(c, 0) * ratios[s] for c in SEVERITIES} for s in SPLITS}
    class_rows = {s: Counter() for s in SPLITS}
    global_target = {s: len(records) * ratios[s] for s in SPLITS}
    global_rows = {s: 0 for s in SPLITS}

    gid_to_split: dict[str, str] = {}
    ordered_strata = sorted(strata.keys(), key=lambda key: (rarity_rank[key[0]], key[1]))

    for stratum_key in ordered_strata:
        groups = sorted(strata[stratum_key], key=lambda g: g["gid"])
        rng.shuffle(groups)
        stratum_total = sum(g["size"] for g in groups)
        stratum_target = {s: stratum_total * ratios[s] for s in SPLITS}
        stratum_rows = {s: 0 for s in SPLITS}
        primary_label = stratum_key[0]

        for group in groups:
            def score_split(split_name: str) -> tuple[float, float, int]:
                c_target = max(class_target[split_name][primary_label], 1e-9)
                s_target = max(stratum_target[split_name], 1e-9)
                g_target = max(global_target[split_name], 1e-9)
                c_def = (class_target[split_name][primary_label] - class_rows[split_name][primary_label]) / c_target
                s_def = (stratum_target[split_name] - stratum_rows[split_name]) / s_target
                g_def = (global_target[split_name] - global_rows[split_name]) / g_target
                combined = 0.50 * c_def + 0.35 * s_def + 0.15 * g_def
                # Tie-break deterministically in order train -> val -> test.
                return (combined, g_def, -SPLITS.index(split_name))

            chosen = max(SPLITS, key=score_split)
            gid_to_split[group["gid"]] = chosen
            stratum_rows[chosen] += group["size"]
            global_rows[chosen] += group["size"]
            for cls_name, cnt in group["classes"].items():
                class_rows[chosen][cls_name] += cnt

    return records["normalized_text_sha256"].map(gid_to_split)


def verify_zero_leakage(records: pd.DataFrame) -> pd.DataFrame:
    """Assert zero exact/normalized text overlap across splits and full 6-class coverage."""
    norm_sets = {s: set(records.loc[records["split"].eq(s), "normalized_text_sha256"]) for s in SPLITS}
    exact_sets = {s: set(records.loc[records["split"].eq(s), "exact_text_sha256"]) for s in SPLITS}

    rows = []
    for split_a, split_b in itertools.combinations(SPLITS, 2):
        shared_norm = norm_sets[split_a] & norm_sets[split_b]
        shared_exact = exact_sets[split_a] & exact_sets[split_b]
        rows_in_a = int((records["split"].eq(split_a) & records["normalized_text_sha256"].isin(shared_norm)).sum())
        rows_in_b = int((records["split"].eq(split_b) & records["normalized_text_sha256"].isin(shared_norm)).sum())
        rows.append(
            {
                "split_a": split_a,
                "split_b": split_b,
                "shared_normalized_texts": len(shared_norm),
                "shared_exact_texts": len(shared_exact),
                "rows_in_a": rows_in_a,
                "rows_in_b": rows_in_b,
            }
        )
        if shared_norm or shared_exact:
            raise ValueError(
                f"Leakage detected between {split_a} and {split_b}: "
                f"shared_normalized={len(shared_norm)}, shared_exact={len(shared_exact)}."
            )

    for split_name in SPLITS:
        subset = records.loc[records["split"].eq(split_name)]
        missing_classes = [s for s in SEVERITIES if not subset["_severity"].eq(s).any()]
        if missing_classes:
            raise ValueError(f"Split {split_name!r} is missing severity classes: {missing_classes}")

    return pd.DataFrame(rows)


def compute_tables(
    records: pd.DataFrame,
    leakage_df: pd.DataFrame,
    columns: dict[str, str | None],
) -> dict[str, pd.DataFrame]:
    """Compute summary, stratification, weight, leakage, conflict, and baseline tables."""
    total_rows = len(records)
    summary_rows = []
    for split_name in SPLITS:
        sub = records.loc[records["split"].eq(split_name)]
        summary_rows.append(
            {
                "split": split_name,
                "records": len(sub),
                "share_pct": 100.0 * len(sub) / total_rows,
                "distinct_text_groups": int(sub["normalized_text_sha256"].nunique()),
                "normalized_duplicate_rows": int(sub["is_normalized_duplicate"].sum()),
                "conflicting_label_rows": int(sub["has_label_conflict"].sum()),
            }
        )
    partition_summary = pd.DataFrame(summary_rows)

    cross = pd.crosstab(records["_severity"], records["split"]).reindex(index=SEVERITIES, columns=SPLITS, fill_value=0)
    class_counts = cross.reset_index().rename(columns={"_severity": "severity"})
    class_counts["total"] = class_counts[list(SPLITS)].sum(axis=1)

    split_totals = {s: int(cross[s].sum()) for s in SPLITS}
    class_pct_rows = []
    for severity in SEVERITIES:
        row_total = int(cross.loc[severity].sum())
        class_pct_rows.append(
            {
                "severity": severity,
                "train_within_split_pct": 100.0 * int(cross.loc[severity, "train"]) / split_totals["train"],
                "val_within_split_pct": 100.0 * int(cross.loc[severity, "val"]) / split_totals["val"],
                "test_within_split_pct": 100.0 * int(cross.loc[severity, "test"]) / split_totals["test"],
                "train_class_share_pct": 100.0 * int(cross.loc[severity, "train"]) / row_total,
                "val_class_share_pct": 100.0 * int(cross.loc[severity, "val"]) / row_total,
                "test_class_share_pct": 100.0 * int(cross.loc[severity, "test"]) / row_total,
            }
        )
    partition_class_pct = pd.DataFrame(class_pct_rows)

    train_n = split_totals["train"]
    train_weights = pd.DataFrame(
        [
            {
                "severity": s,
                "train_records": int(cross.loc[s, "train"]),
                "train_pct": 100.0 * int(cross.loc[s, "train"]) / train_n,
                "balanced_weight": train_n / (len(SEVERITIES) * int(cross.loc[s, "train"])),
                "unweighted_weight": 1.0,
            }
            for s in SEVERITIES
        ]
    )

    train_majority_class = str(cross["train"].idxmax())
    baseline_rows = []
    for split_name in SPLITS:
        sub = records.loc[records["split"].eq(split_name)]
        maj_count = int(sub["_severity"].eq(train_majority_class).sum())
        acc = maj_count / len(sub)
        macro_f1 = (2.0 * acc / (1.0 + acc)) / len(SEVERITIES)
        baseline_rows.append(
            {
                "split": split_name,
                "records": len(sub),
                "majority_class": train_majority_class,
                "majority_count": maj_count,
                "accuracy": acc,
                "macro_f1_six_classes": macro_f1,
            }
        )
    majority_baseline = pd.DataFrame(baseline_rows)

    tables: dict[str, pd.DataFrame] = {
        "partition_summary": partition_summary,
        "partition_class_counts": class_counts,
        "partition_class_pct": partition_class_pct,
        "train_class_weights": train_weights,
        "leakage_audit": leakage_df,
        "majority_baseline_by_split": majority_baseline,
    }

    if columns["project"] is not None:
        proj_cross = pd.crosstab(records["_project"], records["split"]).reindex(columns=SPLITS, fill_value=0)
        proj_cross["total"] = proj_cross.sum(axis=1)
        proj_cross = proj_cross.sort_values("total", ascending=False, kind="stable")
        for s in SPLITS:
            proj_cross[f"{s}_pct"] = 100.0 * proj_cross[s] / proj_cross["total"]
        tables["partition_project_counts"] = proj_cross.reset_index().rename(columns={"_project": "project"})

    conflict_cols = ["source_record", "split"]
    for role in ("project", "bug_id", "label", "text"):
        col_name = columns[role]
        if col_name is not None:
            conflict_cols.append(col_name)
    conflict_cols += ["normalized_text_sha256", "group_size", "group_labels"]
    conflicts = (
        records.loc[records["has_label_conflict"], conflict_cols]
        .sort_values(["normalized_text_sha256", "source_record"])
        .reset_index(drop=True)
    )
    tables["conflicting_label_rows"] = conflicts
    return tables


def save_plots(tables: dict[str, pd.DataFrame], figures_dir: Path) -> list[str]:
    """Generate split stratification and train-only class-weight verification plots."""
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
        pct_table = tables["partition_class_pct"]
        x = range(len(SEVERITIES))
        width = 0.26
        fig, ax = plt.subplots(figsize=(10.5, 5))
        for offset, split_name in zip((-width, 0.0, width), SPLITS):
            vals = pct_table[f"{split_name}_within_split_pct"]
            bars = ax.bar(
                [pos + offset for pos in x],
                vals,
                width=width,
                label=split_name,
                color=SPLIT_COLORS[split_name],
            )
            ax.bar_label(bars, labels=[f"{v:.2f}%" for v in vals], padding=3, fontsize=8, rotation=90)
        ax.set_xticks(list(x), SEVERITIES)
        ax.set(
            title="Severity class distribution across grouped splits (within-split %)",
            ylabel="Share of partition records (%)",
            ylim=(0, max(1.0, pct_table["train_within_split_pct"].max()) * 1.22),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.legend(frameon=False)
        save(fig, "partition_severity_distribution.png")

        weights = tables["train_class_weights"]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1, zorder=1, label="Unweighted (1.00)")
        bars = ax.bar(
            weights["severity"],
            weights["balanced_weight"],
            color=[COLORS[s] for s in weights["severity"]],
            zorder=2,
        )
        labels = ax.bar_label(
            bars,
            labels=[f"{w:.2f}\n(n={n:,})" for w, n in zip(weights["balanced_weight"], weights["train_records"])],
            padding=6,
            zorder=3,
        )
        for text_obj, w in zip(labels, weights["balanced_weight"]):
            if w < 1.5:
                # Anchor annotation above the y=1.0 reference line so text does not cross the dashed stroke.
                text_obj.xy = (text_obj.xy[0], 1.0)
        ax.set(
            title="Train-only balanced class weights (N_train / (6 x count_train))",
            ylabel="Class weight",
            ylim=(0, weights["balanced_weight"].max() * 1.22),
        )
        ax.legend(frameon=False)
        save(fig, "train_class_weights.png")

    return saved


def write_split_report(
    output_dir: Path,
    audit_lock: dict,
    tables: dict[str, pd.DataFrame],
    figures: list[str],
    seed: int,
    ratios: dict[str, float],
) -> None:
    """Write the Markdown audit report for the locked 70/15/15 grouped partitions."""
    summary = tables["partition_summary"]
    conflicts = tables["conflicting_label_rows"]
    conflict_groups = int(conflicts["normalized_text_sha256"].nunique()) if not conflicts.empty else 0

    lines = [
        "# Grouped Leakage-Free Train / Validation / Test Split Report (IPR W1)",
        "",
        f"Partitioned **{audit_lock['records']:,} source records** using seed `{seed}` and target ratios "
        f"`{ratios['train']:.2f} / {ratios['val']:.2f} / {ratios['test']:.2f}` (`train / val / test`).",
        "",
        "## Audit lock verification",
        "",
        f"- **Audit lock verified:** `{audit_lock['verified']}` (`skipped={audit_lock['skipped']}`)",
        f"- **Input SHA-256:** `{audit_lock['actual_sha256']}`",
        f"- **Valid six-class rows:** {audit_lock['valid_label_rows']:,} "
        f"(blank texts: {audit_lock['blank_text_rows']}, missing labels: {audit_lock['missing_label_rows']}, "
        f"unknown labels: {audit_lock['unknown_label_rows']}, duplicate `(Project, Bug ID)` groups: {audit_lock['duplicate_bug_key_groups']})",
        "",
        "## Partition summary",
        "",
        markdown_table(summary),
        "",
        "## Cross-split leakage audit",
        "",
        markdown_table(tables["leakage_audit"]),
        "",
        "All pairwise intersections of exact and normalized description hashes across `train`, `val`, and `test` are verified to be **0**.",
        "",
        "## Severity class distribution across splits",
        "",
        markdown_table(tables["partition_class_counts"]),
        "",
        markdown_table(tables["partition_class_pct"]),
        "",
    ]

    if "partition_project_counts" in tables:
        lines += [
            "## Project distribution across splits",
            "",
            markdown_table(tables["partition_project_counts"]),
            "",
        ]

    baseline_display = tables["majority_baseline_by_split"].copy()
    baseline_display["accuracy"] = baseline_display["accuracy"].map(lambda v: f"{v:.4f}")
    baseline_display["macro_f1_six_classes"] = baseline_display["macro_f1_six_classes"].map(lambda v: f"{v:.4f}")

    lines += [
        "## Train-only balanced class weights",
        "",
        markdown_table(tables["train_class_weights"]),
        "",
        "Weights are computed strictly from the `train` partition (`N_train / (6 * n_c)`) for the planned weighted vs. unweighted ablation.",
        "",
        "## Majority-class reference baseline by split",
        "",
        markdown_table(baseline_display),
        "",
        "## Conflicting-label text groups",
        "",
        f"- Detected **{conflict_groups:,}** normalized duplicate groups (**{len(conflicts):,}** rows) carrying more than one severity label.",
        "- Consistent with IPR Section 3.4, conflicting rows are preserved without automatic relabeling, kept indivisible within a single partition, and logged in `tables/conflicting_label_rows.csv`.",
        "",
        "## Figures",
        "",
    ]
    for fig_name in figures:
        lines += [f"![{fig_name.removesuffix('.png').replace('_', ' ')}](figures/{fig_name})", ""]

    (output_dir / "split_report.md").write_text("\n".join(lines), encoding="utf-8")


def export_splits(
    records: pd.DataFrame,
    columns: dict[str, str | None],
    splits_dir: Path,
) -> list[str]:
    """Write split_assignments.csv and train/val/test CSV files."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    assignment_cols = ["source_record"]
    for role in ("project", "bug_id", "label"):
        if columns[role] is not None:
            assignment_cols.append(columns[role])
    assignment_cols += [
        "split",
        "normalized_text_sha256",
        "group_size",
        "is_normalized_duplicate",
        "has_label_conflict",
    ]
    records[assignment_cols].to_csv(splits_dir / "split_assignments.csv", index=False)

    original_cols = [c for c in records.columns if not c.startswith("_") and c not in {
        "source_record", "exact_text_sha256", "normalized_text_sha256",
        "group_size", "distinct_labels", "group_labels",
        "is_normalized_duplicate", "has_label_conflict", "split",
    }]
    split_cols = original_cols + [
        "source_record",
        "split",
        "normalized_text_sha256",
        "is_normalized_duplicate",
        "has_label_conflict",
    ]
    exported = ["split_assignments.csv"]
    for split_name in SPLITS:
        filename = f"{split_name}.csv"
        sub = records.loc[records["split"].eq(split_name), split_cols]
        sub.to_csv(splits_dir / filename, index=False)
        exported.append(filename)
    return exported


def run(
    input_path: Path,
    eda_metadata_path: Path,
    splits_dir: Path,
    output_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    text_column: str | None = None,
    label_column: str | None = None,
    skip_audit_lock: bool = False,
) -> dict:
    input_path = input_path.resolve()
    eda_metadata_path = eda_metadata_path.resolve()
    splits_dir = splits_dir.resolve()
    output_dir = output_dir.resolve()

    raw_bytes = input_path.read_bytes()
    df = pd.read_csv(io.BytesIO(raw_bytes), dtype="string", keep_default_na=False)
    if df.empty:
        raise ValueError("Input CSV contains no rows.")

    columns = {
        role: resolve_column(df, role, explicit)
        for role, explicit in (
            ("text", text_column),
            ("label", label_column),
            ("project", None),
            ("bug_id", None),
            ("resolution", None),
        )
    }
    if columns["text"] == columns["label"]:
        raise ValueError("Text and label columns must be distinct.")

    audit_lock = verify_audit_lock(
        df, raw_bytes, columns, eda_metadata_path, skip_audit_lock=skip_audit_lock
    )
    records = prepare_grouped_records(df, columns)
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    records["split"] = assign_grouped_splits(records, ratios, seed)
    leakage_df = verify_zero_leakage(records)
    tables = compute_tables(records, leakage_df, columns)

    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / "tables" / f"{name}.csv", index=False)

    figures = save_plots(tables, output_dir / "figures")
    write_split_report(output_dir, audit_lock, tables, figures, seed, ratios)
    split_files = export_splits(records, columns, splits_dir)

    metadata = {
        "input_path": str(input_path),
        "input_sha256": audit_lock["actual_sha256"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": seed,
        "ratios": ratios,
        "audit_lock": audit_lock,
        "columns": columns,
        "partitions": tables["partition_summary"].to_dict(orient="records"),
        "leakage_audit": {
            "zero_text_leakage": True,
            "pairs": tables["leakage_audit"].to_dict(orient="records"),
        },
        "train_class_weights": tables["train_class_weights"].to_dict(orient="records"),
        "majority_baseline": tables["majority_baseline_by_split"].to_dict(orient="records"),
        "artifacts": {
            "splits_dir": str(splits_dir),
            "split_files": split_files,
            "report_files": ["split_report.md", "split_metadata.json"]
            + [f"tables/{name}.csv" for name in tables]
            + [f"figures/{name}" for name in figures],
        },
    }
    (output_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "eclipse_bug_reports.csv", help="Source dataset CSV")
    parser.add_argument("--eda-metadata", type=Path, default=ROOT / "reports" / "eda" / "metadata.json", help="Locked EDA metadata JSON")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "splits", help="Directory for train/val/test CSVs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "splits", help="Directory for split audit reports and figures")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for grouped splitting (default: 42)")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Target training share (default: 0.70)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Target validation share (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Target test share (default: 0.15)")
    parser.add_argument("--text-column", help="Override automatic text-column detection")
    parser.add_argument("--label-column", help="Override automatic severity-column detection")
    parser.add_argument("--skip-audit-lock", action="store_true", help="Skip SHA-256 and EDA metadata verification (for custom inputs)")
    args = parser.parse_args()

    try:
        meta = run(
            args.input,
            args.eda_metadata,
            args.splits_dir,
            args.output_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            text_column=args.text_column,
            label_column=args.label_column,
            skip_audit_lock=args.skip_audit_lock,
        )
    except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError) as err:
        parser.exit(1, f"Split failed: {err}\n")

    summary = ", ".join(f"{r['split']}={r['records']:,} ({r['share_pct']:.2f}%)" for r in meta["partitions"])
    print(f"Split complete ({summary}). Report: {(args.output_dir / 'split_report.md').resolve()}")


if __name__ == "__main__":
    main()
