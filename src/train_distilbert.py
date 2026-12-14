"""DistilBERT fine-tuning for 6-class bug severity prediction.

Fine-tunes distilbert-base-uncased with train-prior logit-adjusted cross-entropy
(tau=0.50, selected on validation Macro-F1) on the locked train/val/test splits,
keeps the best epoch by validation Macro-F1, evaluates on val and test, and saves
the model, predictions, and training curve.
"""

from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models" / "distilbert" / "distilbert_logit_adjusted"
PRED_DIR = ROOT / "reports" / "distilbert" / "predictions"
HISTORY_PATH = ROOT / "reports" / "distilbert" / "tables" / "training_history_best.csv"

SEVERITIES = ["blocker", "critical", "major", "normal", "minor", "trivial"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(SEVERITIES)}

# Best hyperparameters selected on validation Macro-F1 (logit_adjusted, tau=0.50)
MODEL_NAME = "distilbert-base-uncased"
SEED = 42
EPOCHS = 4
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 256
LR = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
MAX_LEN = 64
LOGIT_ADJ_TAU = 0.50


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(split_name: str) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Load one split CSV and return the dataframe, texts, and integer labels."""
    df = pd.read_csv(SPLITS_DIR / f"{split_name}.csv", dtype="string", keep_default_na=False)
    texts = df["Short Description"].fillna("").tolist()
    labels = df["Severity Label"].fillna("").str.strip().str.casefold()
    y = labels.map(LABEL_TO_ID).to_numpy(dtype=np.int64).copy()
    return df, texts, y


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> np.ndarray:
    """Return predicted class probabilities (N, 6) for a DataLoader."""
    model.eval()
    probs_list = []
    for ids, mask, _ in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=ids, attention_mask=mask).logits
        probs_list.append(F.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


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

    out_path = PRED_DIR / f"distilbert_logit_adjusted_{split_name}_predictions.csv"
    pred_df.to_csv(out_path, index=False)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Fine-tuning Logit-Adjusted {MODEL_NAME} (tau={LOGIT_ADJ_TAU}) on {device}")

    # 1. Load locked splits
    _, train_texts, y_train = load_split("train")
    val_df, val_texts, y_val = load_split("val")
    test_df, test_texts, y_test = load_split("test")

    # 2. Tokenize with the pre-trained WordPiece tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def make_loader(texts: list[str], y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        enc = tokenizer(texts, max_length=MAX_LEN, truncation=True, padding="max_length", return_tensors="pt")
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.from_numpy(y))
        gen = torch.Generator().manual_seed(SEED) if shuffle else None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=use_amp, generator=gen)

    train_loader = make_loader(train_texts, y_train, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(val_texts, y_val, EVAL_BATCH_SIZE, shuffle=False)
    test_loader = make_loader(test_texts, y_test, EVAL_BATCH_SIZE, shuffle=False)

    # 3. Initialize model, optimizer, scheduler, and logit-adjustment bias (train priors only)
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(SEVERITIES),
        id2label=dict(enumerate(SEVERITIES)),
        label2id=LABEL_TO_ID,
    ).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=LR)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_steps), total_steps)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_priors = np.bincount(y_train, minlength=len(SEVERITIES)) / len(y_train)
    logit_bias = LOGIT_ADJ_TAU * torch.tensor(np.log(train_priors), dtype=torch.float32, device=device)

    # 4. Train and keep the best epoch strictly by validation Macro-F1
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    history = []
    labels = list(range(len(SEVERITIES)))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for ids, mask, yb in train_loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = criterion(logits.float() + logit_bias, yb)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            running_loss += float(loss.item()) * yb.size(0)
            seen += yb.size(0)

        train_loss = running_loss / seen
        val_preds = np.argmax(predict_proba(model, val_loader, device, use_amp), axis=1)
        val_macro_f1 = f1_score(y_val, val_preds, labels=labels, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, val_preds)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_macro_f1,
                "val_accuracy": val_acc,
            }
        )
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={train_loss:.4f} | "
            f"val_MacroF1={val_macro_f1:.4f} | val_Acc={val_acc * 100:.2f}%",
            flush=True,
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 5. Save best model + tokenizer + training curve, then evaluate on val and test
    print(f"\nBest epoch on validation: {best_epoch}/{EPOCHS}")
    model.load_state_dict(best_state)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"Saved model to {MODEL_DIR}")

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

    evaluate_and_save("val", val_df, y_val, predict_proba(model, val_loader, device, use_amp))
    evaluate_and_save("test", test_df, y_test, predict_proba(model, test_loader, device, use_amp))


if __name__ == "__main__":
    main()
