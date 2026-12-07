"""TF-IDF + Balanced Logistic Regression baseline for 6-class bug severity prediction.

Trains the best-performing classical model (TF-IDF unigrams/bigrams + L2-regularized
balanced Logistic Regression, selected via validation Macro-F1) on the locked
train/val/test splits, evaluates on val and test, and saves the model and predictions.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
MODEL_PATH = ROOT / "models" / "logreg" / "logreg_balanced.joblib"
PRED_DIR = ROOT / "reports" / "baselines" / "logreg" / "predictions"

SEVERITIES = ["blocker", "critical", "major", "normal", "minor", "trivial"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(SEVERITIES)}
SEED = 42


def load_split(split_name: str) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Load one split CSV and return the dataframe, texts, and integer labels."""
    df = pd.read_csv(SPLITS_DIR / f"{split_name}.csv", dtype="string", keep_default_na=False)
    texts = df["Short Description"].fillna("").tolist()
    labels = df["Severity Label"].fillna("").str.strip().str.casefold()
    y = labels.map(LABEL_TO_ID).to_numpy(dtype=np.int64)
    return df, texts, y


def evaluate_and_save(
    split_name: str,
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
) -> None:
    """Print metrics and save per-row predictions/probabilities for later evaluation."""
    y_pred = np.argmax(probs, axis=1)
    labels = list(range(len(SEVERITIES)))

    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    per_class_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    print(f"\n=== {split_name.upper()} RESULTS ===")
    print(f"Macro-F1        : {macro_f1:.4f}")
    print(f"Weighted-F1     : {weighted_f1:.4f}")
    print(f"Accuracy        : {acc * 100:.2f}%")
    print(f"Blocker Recall  : {per_class_recall[LABEL_TO_ID['blocker']] * 100:.2f}%")
    print(f"Critical Recall : {per_class_recall[LABEL_TO_ID['critical']] * 100:.2f}%\n")
    print(classification_report(y_true, y_pred, labels=labels, target_names=SEVERITIES, digits=4, zero_division=0))

    # Save predictions in the shared CSV format used for plotting and bootstrap tests
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "source_record": df["source_record"].to_numpy(),
            "Project": df["Project"].to_numpy(),
            "Bug ID": df["Bug ID"].to_numpy(),
            "true_label": [SEVERITIES[i] for i in y_true],
            "pred_label": [SEVERITIES[i] for i in y_pred],
            "is_correct": y_true == y_pred,
        }
    )
    for idx, sev in enumerate(SEVERITIES):
        pred_df[f"prob_{sev}"] = np.round(probs[:, idx], 6)

    out_path = PRED_DIR / f"logreg_balanced_{split_name}_predictions.csv"
    pred_df.to_csv(out_path, index=False)


def main() -> None:
    print("Loading locked train/val/test splits...")
    _, train_texts, y_train = load_split("train")
    val_df, val_texts, y_val = load_split("val")
    test_df, test_texts, y_test = load_split("test")

    # Best configuration selected on validation Macro-F1:
    # TF-IDF (unigrams + bigrams, min_df=2, sublinear TF) + Balanced Logistic Regression (C=10.0)
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    strip_accents="unicode",
                    sublinear_tf=True,
                    min_df=2,
                    token_pattern=r"(?u)\b\w\w+\b",
                    dtype=np.float64,
                ),
            ),
            (
                "logreg",
                LogisticRegression(
                    C=10.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )

    print(f"Training Balanced Logistic Regression on {len(train_texts):,} bug reports...")
    model.fit(train_texts, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    evaluate_and_save("val", val_df, y_val, model.predict_proba(val_texts))
    evaluate_and_save("test", test_df, y_test, model.predict_proba(test_texts))


if __name__ == "__main__":
    main()
