"""Hybrid Word + Character 1D Text CNN for 6-class bug severity prediction.

Trains the best-performing neural baseline (code-aware word CNN with max+avg pooling
+ case-sensitive character CNN, trained with logit-adjusted cross-entropy, tau=0.50)
on the locked train/val/test splits, selects the best epoch on validation Macro-F1,
evaluates on val and test, and saves the checkpoint, predictions, and training curve.
"""

from collections import Counter
from pathlib import Path
import random
import re
import unicodedata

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


ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
MODEL_PATH = ROOT / "models" / "textcnn" / "textcnn_logit_adjusted.pt"
PRED_DIR = ROOT / "reports" / "baselines" / "textcnn" / "predictions"
HISTORY_PATH = ROOT / "reports" / "baselines" / "textcnn" / "tables" / "training_history_best.csv"

SEVERITIES = ["blocker", "critical", "major", "normal", "minor", "trivial"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(SEVERITIES)}

# Best hyperparameters selected on validation Macro-F1 (logit_adjusted, max_avg)
SEED = 42
EPOCHS = 16
BATCH_SIZE = 256
EVAL_BATCH_SIZE = 512
LR = 2.0e-3
WEIGHT_DECAY = 1e-2
LOGIT_ADJ_TAU = 0.50
WORD_DROPOUT = 0.05
EMB_DROPOUT = 0.15
DROPOUT = 0.30
MAX_WORD_LEN = 64
MAX_CHAR_LEN = 160
WORD_MIN_FREQ = 2
CHAR_MIN_FREQ = 5

CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
ALNUM_RE = re.compile(r"[a-z0-9]+")
RAW_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\[\]\(\):/\.\-\?!@#]+")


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


def tokenize_code_aware(text: str) -> list[str]:
    """Split bug titles while keeping code identifiers and camelCase/snake_case subtokens."""
    norm = unicodedata.normalize("NFKC", text)
    tokens: list[str] = []
    for match in RAW_TOKEN_RE.findall(norm):
        if match.isalnum() or "_" in match:
            low = match.casefold()
            split_s = CAMEL_RE_1.sub(r"\1 \2", CAMEL_RE_2.sub(r"\1 \2", match))
            parts = ALNUM_RE.findall(split_s.casefold())
            if len(parts) > 1:
                tokens.append(low)
                tokens.extend(parts)
            elif parts:
                tokens.append(parts[0])
        else:
            tokens.append(match)
    return tokens if tokens else ["<unk>"]


def build_vocab(sequences: list, min_freq: int) -> dict[str, int]:
    """Build a token-to-ID mapping strictly from training sequences."""
    counts = Counter()
    for seq in sequences:
        counts.update(seq)
    vocab = {"<pad>": 0, "<unk>": 1}
    for item, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= min_freq:
            vocab[item] = len(vocab)
    return vocab


def encode_sequences(sequences: list, vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Convert token or character sequences into padded integer ID arrays."""
    arr = np.zeros((len(sequences), max_len), dtype=np.int64)
    unk_id = vocab["<unk>"]
    for i, seq in enumerate(sequences):
        for j, item in enumerate(seq[:max_len]):
            arr[i, j] = vocab.get(item, unk_id)
    return arr


class SamePadConv1dBlock(nn.Module):
    """1D convolution block with length-preserving padding, BatchNorm, and GELU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = kernel_size - 1 - self.pad_left
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.act(self.bn(self.conv(x)))


class HybridTextCNN(nn.Module):
    """Multi-scale Word + Character 1D CNN with max+average word pooling."""

    def __init__(
        self,
        word_vocab_size: int,
        char_vocab_size: int,
        num_classes: int = len(SEVERITIES),
        word_embed_dim: int = 192,
        char_embed_dim: int = 32,
        word_kernels: tuple[int, ...] = (1, 2, 3, 4),
        word_filters: int = 128,
        char_kernels: tuple[int, ...] = (3, 5, 7),
        char_filters: int = 64,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(word_vocab_size, word_embed_dim, padding_idx=0)
        self.char_emb = nn.Embedding(char_vocab_size, char_embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(EMB_DROPOUT)

        self.word_convs = nn.ModuleList(
            [SamePadConv1dBlock(word_embed_dim, word_filters, k) for k in word_kernels]
        )
        self.char_convs = nn.ModuleList(
            [SamePadConv1dBlock(char_embed_dim, char_filters, k) for k in char_kernels]
        )

        feat_dim = word_filters * len(word_kernels) * 2 + char_filters * len(char_kernels)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(DROPOUT),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT * 0.6),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, word_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        w_mask = (word_ids != 0).unsqueeze(1)
        c_mask = (char_ids != 0).unsqueeze(1)

        w = self.emb_drop(self.word_emb(word_ids)).transpose(1, 2)
        c = self.emb_drop(self.char_emb(char_ids)).transpose(1, 2)
        feats: list[torch.Tensor] = []

        # Word branch: max pooling + masked average pooling per kernel size
        w_mask_f = w_mask.float()
        w_denom = w_mask_f.sum(dim=2).clamp(min=1.0)
        for conv in self.word_convs:
            h = conv(w)
            feats.append(h.masked_fill(~w_mask, -1e4).amax(dim=2))
            feats.append((h * w_mask_f).sum(dim=2) / w_denom)

        # Character branch: max pooling per kernel size
        for conv in self.char_convs:
            h = conv(c)
            feats.append(h.masked_fill(~c_mask, -1e4).amax(dim=2))

        return self.head(torch.cat(feats, dim=1))


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> np.ndarray:
    """Return predicted class probabilities (N, 6) for a DataLoader."""
    model.eval()
    probs_list = []
    for wb, cb, _ in loader:
        wb = wb.to(device, non_blocking=True)
        cb = cb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(wb, cb)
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

    out_path = PRED_DIR / f"textcnn_logit_adjusted_{split_name}_predictions.csv"
    pred_df.to_csv(out_path, index=False)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Training Logit-Adjusted Hybrid Text CNN on {device}")

    # 1. Load locked splits
    _, train_texts, y_train = load_split("train")
    val_df, val_texts, y_val = load_split("val")
    test_df, test_texts, y_test = load_split("test")

    # 2. Build word & character vocabularies strictly on train.csv
    train_words = [tokenize_code_aware(t) for t in train_texts]
    val_words = [tokenize_code_aware(t) for t in val_texts]
    test_words = [tokenize_code_aware(t) for t in test_texts]

    train_chars = [unicodedata.normalize("NFKC", t) for t in train_texts]
    val_chars = [unicodedata.normalize("NFKC", t) for t in val_texts]
    test_chars = [unicodedata.normalize("NFKC", t) for t in test_texts]

    word_vocab = build_vocab(train_words, min_freq=WORD_MIN_FREQ)
    char_vocab = build_vocab(train_chars, min_freq=CHAR_MIN_FREQ)
    print(f"Vocabularies built: {len(word_vocab):,} words, {len(char_vocab):,} chars")

    # 3. Encode sequences into DataLoaders
    def make_loader(words: list, chars: list, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(encode_sequences(words, word_vocab, MAX_WORD_LEN)),
            torch.from_numpy(encode_sequences(chars, char_vocab, MAX_CHAR_LEN)),
            torch.from_numpy(y),
        )
        gen = torch.Generator().manual_seed(SEED) if shuffle else None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=use_amp, generator=gen)

    train_loader = make_loader(train_words, train_chars, y_train, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(val_words, val_chars, y_val, EVAL_BATCH_SIZE, shuffle=False)
    test_loader = make_loader(test_words, test_chars, y_test, EVAL_BATCH_SIZE, shuffle=False)

    # 4. Initialize model, optimizer, scheduler, and logit-adjustment bias (train priors only)
    set_seed(SEED)
    model = HybridTextCNN(len(word_vocab), len(char_vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR,
        total_steps=EPOCHS * len(train_loader),
        pct_start=0.15,
        anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_priors = np.bincount(y_train, minlength=len(SEVERITIES)) / len(y_train)
    logit_bias = LOGIT_ADJ_TAU * torch.tensor(np.log(train_priors), dtype=torch.float32, device=device)

    # 5. Train and keep the best epoch strictly by validation Macro-F1
    best_key = None
    best_epoch = 0
    best_state = None
    history = []
    labels = list(range(len(SEVERITIES)))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for wb, cb, yb in train_loader:
            wb = wb.to(device, non_blocking=True)
            cb = cb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # Word dropout: randomly replace 5% of non-pad/non-unk tokens with <unk>
            drop_mask = (torch.rand_like(wb, dtype=torch.float32) < WORD_DROPOUT) & (wb > 1)
            wb = wb.masked_fill(drop_mask, 1)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(wb, cb)
                loss = criterion(logits + logit_bias, yb)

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
        val_probs = predict_proba(model, val_loader, device, use_amp)
        val_preds = np.argmax(val_probs, axis=1)
        val_macro_f1 = f1_score(y_val, val_preds, labels=labels, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, val_preds)
        val_rec = recall_score(y_val, val_preds, labels=labels, average=None, zero_division=0)
        bc_recall = 0.5 * (val_rec[LABEL_TO_ID["blocker"]] + val_rec[LABEL_TO_ID["critical"]])

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_macro_f1,
                "val_accuracy": val_acc,
            }
        )
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | loss={train_loss:.4f} | "
            f"val_MacroF1={val_macro_f1:.4f} | val_Acc={val_acc * 100:.2f}%",
            flush=True,
        )

        key = (round(val_macro_f1, 8), round(bc_recall, 8))
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 6. Save best checkpoint + training curve, then evaluate on val and test
    print(f"\nBest epoch on validation: {best_epoch}/{EPOCHS}")
    model.load_state_dict(best_state)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "word_vocab": word_vocab,
            "char_vocab": char_vocab,
            "severities": SEVERITIES,
            "best_epoch": best_epoch,
            "seed": SEED,
        },
        MODEL_PATH,
    )
    print(f"Saved checkpoint to {MODEL_PATH}")

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

    evaluate_and_save("val", val_df, y_val, predict_proba(model, val_loader, device, use_amp))
    evaluate_and_save("test", test_df, y_test, predict_proba(model, test_loader, device, use_amp))


if __name__ == "__main__":
    main()
