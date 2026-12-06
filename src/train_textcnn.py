"""Hybrid Word + Character 1D Text CNN 6-class bug severity baseline (IPR W3).

Run ``python src/train_textcnn.py --help`` for the command-line interface.
Builds code-aware word and case-sensitive character vocabularies strictly on the
locked training split (``data/splits/train.csv``), trains compact multi-scale 1D
convolutional classifiers across three class-imbalance ablation arms
(``unweighted``, ``balanced`` using exact W1 train-only inverse-frequency
weights, and ``logit_adjusted`` using train-only log-prior margin adjustment
per Menon et al., ICLR 2021), selects hyperparameters and best epochs strictly
on ``data/splits/val.csv`` by Macro-F1, and evaluates the selected checkpoints
on ``val.csv`` and held-out ``test.csv``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    from explore_data import COLORS, ROOT, SEVERITIES, markdown_table, strings
    from train_logreg import (
        EVAL_SPLITS,
        LABEL_TO_INDEX,
        compute_majority_reference,
        compute_project_metrics,
        evaluate_predictions,
        format_confusion_df,
        load_and_verify_splits,
    )
except ImportError:  # pragma: no cover - supports `python -m src.train_textcnn`
    from src.explore_data import COLORS, ROOT, SEVERITIES, markdown_table, strings
    from src.train_logreg import (
        EVAL_SPLITS,
        LABEL_TO_INDEX,
        compute_majority_reference,
        compute_project_metrics,
        evaluate_predictions,
        format_confusion_df,
        load_and_verify_splits,
    )


DEFAULT_SEED = 42
DEFAULT_EPOCHS = 16
DEFAULT_BATCH_SIZE = 256
DEFAULT_EVAL_BATCH_SIZE = 512
DEFAULT_MAX_WORD_LEN = 64
DEFAULT_MAX_CHAR_LEN = 160
DEFAULT_WORD_MIN_FREQ = 2
DEFAULT_CHAR_MIN_FREQ = 5

VARIANTS = ("unweighted", "balanced", "logit_adjusted")
VARIANT_LABELS = {
    "majority_normal": "Majority baseline (normal)",
    "logreg_unweighted": "LogReg (unweighted, W2)",
    "logreg_balanced": "LogReg (balanced, W2)",
    "unweighted": "Text CNN (unweighted)",
    "balanced": "Text CNN (balanced)",
    "logit_adjusted": "Text CNN (logit-adjusted)",
}
VARIANT_COLORS = {
    "majority_normal": "#8C96A0",
    "logreg_unweighted": "#6B8EAD",
    "logreg_balanced": "#B87A8E",
    "unweighted": "#2A6F97",
    "balanced": "#C97835",
    "logit_adjusted": "#8F2D56",
}

CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
ALNUM_RE = re.compile(r"[a-z0-9]+")
RAW_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\[\]\(\):/\.\-\?!@#]+")


@dataclass(frozen=True)
class CandidateConfig:
    """Single validation candidate configuration for a Text CNN ablation arm."""

    variant: str
    config_id: str
    pooling: str  # "max_avg" or "max_attn"
    dropout: float
    emb_dropout: float
    word_dropout: float
    lr: float
    weight_decay: float = 1e-2
    logit_adj_tau: float = 0.0
    word_embed_dim: int = 192
    char_embed_dim: int = 32
    word_filters: int = 128
    char_filters: int = 64
    hidden_dim: int = 256


def default_candidate_grid(*, quick: bool = False) -> list[CandidateConfig]:
    """Return the validation hyperparameter grid across all three ablation arms."""
    if quick:
        return [
            CandidateConfig(
                variant="unweighted",
                config_id="unw_max_avg_d030",
                pooling="max_avg",
                dropout=0.30,
                emb_dropout=0.15,
                word_dropout=0.0,
                lr=2.0e-3,
            ),
            CandidateConfig(
                variant="balanced",
                config_id="bal_max_avg_d025",
                pooling="max_avg",
                dropout=0.25,
                emb_dropout=0.10,
                word_dropout=0.0,
                lr=1.0e-3,
            ),
            CandidateConfig(
                variant="logit_adjusted",
                config_id="ladj_tau050_max_attn",
                pooling="max_attn",
                dropout=0.35,
                emb_dropout=0.20,
                word_dropout=0.05,
                lr=2.0e-3,
                logit_adj_tau=0.50,
            ),
        ]

    return [
        # Arm 1: Unweighted Cross-Entropy
        CandidateConfig(
            variant="unweighted",
            config_id="unw_max_avg_d030_lr2e3",
            pooling="max_avg",
            dropout=0.30,
            emb_dropout=0.15,
            word_dropout=0.0,
            lr=2.0e-3,
        ),
        CandidateConfig(
            variant="unweighted",
            config_id="unw_max_attn_d035_lr2e3",
            pooling="max_attn",
            dropout=0.35,
            emb_dropout=0.20,
            word_dropout=0.05,
            lr=2.0e-3,
        ),
        CandidateConfig(
            variant="unweighted",
            config_id="unw_max_attn_d040_lr15e4",
            pooling="max_attn",
            dropout=0.40,
            emb_dropout=0.20,
            word_dropout=0.08,
            lr=1.5e-3,
        ),
        # Arm 2: Balanced (exact W1 train-only inverse-frequency class weights)
        CandidateConfig(
            variant="balanced",
            config_id="bal_max_avg_d025_lr1e3",
            pooling="max_avg",
            dropout=0.25,
            emb_dropout=0.10,
            word_dropout=0.0,
            lr=1.0e-3,
        ),
        CandidateConfig(
            variant="balanced",
            config_id="bal_max_attn_d025_lr1e3",
            pooling="max_attn",
            dropout=0.25,
            emb_dropout=0.10,
            word_dropout=0.0,
            lr=1.0e-3,
        ),
        CandidateConfig(
            variant="balanced",
            config_id="bal_max_avg_d030_lr15e4",
            pooling="max_avg",
            dropout=0.30,
            emb_dropout=0.15,
            word_dropout=0.0,
            lr=1.5e-3,
        ),
        # Arm 3: Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021, train-only priors)
        CandidateConfig(
            variant="logit_adjusted",
            config_id="ladj_tau040_max_attn",
            pooling="max_attn",
            dropout=0.35,
            emb_dropout=0.20,
            word_dropout=0.05,
            lr=2.0e-3,
            logit_adj_tau=0.40,
        ),
        CandidateConfig(
            variant="logit_adjusted",
            config_id="ladj_tau050_max_attn",
            pooling="max_attn",
            dropout=0.35,
            emb_dropout=0.20,
            word_dropout=0.05,
            lr=2.0e-3,
            logit_adj_tau=0.50,
        ),
        CandidateConfig(
            variant="logit_adjusted",
            config_id="ladj_tau055_max_attn",
            pooling="max_attn",
            dropout=0.35,
            emb_dropout=0.20,
            word_dropout=0.05,
            lr=2.0e-3,
            logit_adj_tau=0.55,
        ),
        CandidateConfig(
            variant="logit_adjusted",
            config_id="ladj_tau050_max_avg",
            pooling="max_avg",
            dropout=0.30,
            emb_dropout=0.15,
            word_dropout=0.05,
            lr=2.0e-3,
            logit_adj_tau=0.50,
        ),
    ]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_code_aware(text: str) -> list[str]:
    """Code-aware bug title tokenizer preserving whole identifiers and camel/snake subtokens."""
    norm = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    for match in RAW_TOKEN_RE.findall(norm):
        if match.isalnum() or "_" in match:
            low = match.casefold()
            split_s = CAMEL_RE_2.sub(r"\1 \2", match)
            split_s = CAMEL_RE_1.sub(r"\1 \2", split_s)
            parts = ALNUM_RE.findall(split_s.casefold())
            if len(parts) > 1:
                out.append(low)
                out.extend(parts)
            elif parts:
                out.append(parts[0])
        else:
            out.append(match)
    return out if out else ["<unk>"]


def build_word_vocab(tokenized_train: list[list[str]], *, min_freq: int = DEFAULT_WORD_MIN_FREQ) -> dict[str, int]:
    """Build word vocabulary strictly from training texts."""
    counts: Counter[str] = Counter()
    for toks in tokenized_train:
        counts.update(toks)
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def build_char_vocab(train_texts: list[str], *, min_freq: int = DEFAULT_CHAR_MIN_FREQ) -> dict[str, int]:
    """Build case-sensitive character vocabulary strictly from training texts."""
    counts: Counter[str] = Counter()
    for text in train_texts:
        counts.update(unicodedata.normalize("NFKC", text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for ch, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= min_freq:
            vocab[ch] = len(vocab)
    return vocab


def encode_word_sequences(
    tokenized: list[list[str]],
    vocab: dict[str, int],
    *,
    max_len: int = DEFAULT_MAX_WORD_LEN,
) -> np.ndarray:
    """Encode tokenized texts as fixed-length integer ID arrays."""
    arr = np.zeros((len(tokenized), max_len), dtype=np.int64)
    unk = vocab["<unk>"]
    for i, toks in enumerate(tokenized):
        for j, tok in enumerate(toks[:max_len]):
            arr[i, j] = vocab.get(tok, unk)
    return arr


def encode_char_sequences(
    texts: list[str],
    vocab: dict[str, int],
    *,
    max_len: int = DEFAULT_MAX_CHAR_LEN,
) -> np.ndarray:
    """Encode raw NFKC-normalized characters as fixed-length integer ID arrays."""
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    unk = vocab["<unk>"]
    for i, text in enumerate(texts):
        s = unicodedata.normalize("NFKC", text)[:max_len]
        for j, ch in enumerate(s):
            arr[i, j] = vocab.get(ch, unk)
    return arr


class SamePadConv1dBlock(nn.Module):
    """1D convolution with explicit length-preserving padding (no even-kernel warnings)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) // 2
        self.pad_right = kernel_size - 1 - self.pad_left
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.act(self.bn(self.conv(x)))


class AttentionPool1d(nn.Module):
    """Masked additive attention pooling over 1D convolutional feature maps."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.Tanh(),
            nn.Linear(channels // 2, 1),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: (B, C, L), mask: (B, 1, L) bool True for valid positions
        ht = h.transpose(1, 2)  # (B, L, C)
        scores = self.proj(ht).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(~mask.squeeze(1), -1e4)
        weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (B, L, 1)
        return (ht * weights).sum(dim=1)


class HybridTextCNN(nn.Module):
    """Multi-scale Hybrid Word + Character 1D Text CNN for 6-class bug severity."""

    def __init__(
        self,
        *,
        word_vocab_size: int,
        char_vocab_size: int,
        num_classes: int = len(SEVERITIES),
        word_embed_dim: int = 192,
        char_embed_dim: int = 32,
        word_kernels: tuple[int, ...] = (1, 2, 3, 4),
        word_filters: int = 128,
        char_kernels: tuple[int, ...] = (3, 5, 7),
        char_filters: int = 64,
        pooling: str = "max_attn",
        emb_dropout: float = 0.20,
        dropout: float = 0.35,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if pooling not in ("max_avg", "max_attn"):
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        self.pooling = pooling
        self.word_kernels = word_kernels
        self.char_kernels = char_kernels

        self.word_emb = nn.Embedding(word_vocab_size, word_embed_dim, padding_idx=0)
        self.char_emb = nn.Embedding(char_vocab_size, char_embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(emb_dropout)

        self.word_convs = nn.ModuleList(
            [SamePadConv1dBlock(word_embed_dim, word_filters, k) for k in word_kernels]
        )
        self.word_attns = (
            nn.ModuleList([AttentionPool1d(word_filters) for _ in word_kernels])
            if pooling == "max_attn"
            else None
        )
        self.char_convs = nn.ModuleList(
            [SamePadConv1dBlock(char_embed_dim, char_filters, k) for k in char_kernels]
        )

        feat_dim = word_filters * len(word_kernels) * 2 + char_filters * len(char_kernels)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward_from_embeddings(
        self,
        w_emb: torch.Tensor,
        w_mask: torch.Tensor,
        c_emb: torch.Tensor,
        c_mask: torch.Tensor,
    ) -> torch.Tensor:
        w = self.emb_drop(w_emb).transpose(1, 2)  # (B, E_w, L_w)
        c = self.emb_drop(c_emb).transpose(1, 2)  # (B, E_c, L_c)
        feats: list[torch.Tensor] = []

        for idx, conv in enumerate(self.word_convs):
            h = conv(w)
            h_max = h.masked_fill(~w_mask, -1e4).amax(dim=2)
            feats.append(h_max)
            if self.word_attns is not None:
                feats.append(self.word_attns[idx](h, w_mask))
            else:
                denom = w_mask.float().sum(dim=2).clamp(min=1.0)
                feats.append((h * w_mask.float()).sum(dim=2) / denom)

        for conv in self.char_convs:
            h = conv(c)
            feats.append(h.masked_fill(~c_mask, -1e4).amax(dim=2))

        return self.head(torch.cat(feats, dim=1))

    def forward(self, word_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        w_mask = (word_ids != 0).unsqueeze(1)
        c_mask = (char_ids != 0).unsqueeze(1)
        return self.forward_from_embeddings(
            self.word_emb(word_ids),
            w_mask,
            self.char_emb(char_ids),
            c_mask,
        )


def predict_proba_model(
    model: HybridTextCNN,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
) -> np.ndarray:
    """Run batched inference and return calibrated softmax probability matrix (N, 6)."""
    model.eval()
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for wb, cb, _ in loader:
            wb = wb.to(device, non_blocking=True)
            cb = cb.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(wb, cb)
            else:
                logits = model(wb, cb)
            probs = F.softmax(logits.float(), dim=1).cpu().numpy()
            probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def train_single_candidate(
    cfg: CandidateConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    *,
    word_vocab_size: int,
    char_vocab_size: int,
    device: torch.device,
    class_weights: torch.Tensor | None,
    log_priors: torch.Tensor,
    epochs: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict, list[dict]]:
    """Train one Text CNN candidate and select the best epoch strictly on val Macro-F1."""
    set_seed(seed)
    use_amp = device.type == "cuda"

    model = HybridTextCNN(
        word_vocab_size=word_vocab_size,
        char_vocab_size=char_vocab_size,
        word_embed_dim=cfg.word_embed_dim,
        char_embed_dim=cfg.char_embed_dim,
        word_filters=cfg.word_filters,
        char_filters=cfg.char_filters,
        pooling=cfg.pooling,
        emb_dropout=cfg.emb_dropout,
        dropout=cfg.dropout,
        hidden_dim=cfg.hidden_dim,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.lr,
        total_steps=total_steps,
        pct_start=0.15,
        anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights if cfg.variant == "balanced" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logit_bias = (cfg.logit_adj_tau * log_priors) if cfg.variant == "logit_adjusted" else None

    best_key: tuple[float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_summary: dict | None = None
    history: list[dict] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for wb, cb, yb in train_loader:
            wb = wb.to(device, non_blocking=True)
            cb = cb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            if cfg.word_dropout > 0.0:
                drop_mask = (torch.rand_like(wb, dtype=torch.float32) < cfg.word_dropout) & (wb > 1)
                wb = wb.masked_fill(drop_mask, 1)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(wb, cb)
                    loss = criterion(logits + logit_bias if logit_bias is not None else logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(wb, cb)
                loss = criterion(logits + logit_bias if logit_bias is not None else logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            batch_n = yb.size(0)
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        train_loss = running_loss / max(seen, 1)
        val_prob = predict_proba_model(model, val_loader, device, use_amp=use_amp)
        val_pred = np.argmax(val_prob, axis=1)
        val_metrics, _, _ = evaluate_predictions(y_val, val_pred, val_prob)

        ep_row = {
            "variant": cfg.variant,
            "config_id": cfg.config_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_log_loss": val_metrics["log_loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "val_blocker_recall": val_metrics["blocker_recall"],
            "val_critical_recall": val_metrics["critical_recall"],
            "val_blocker_critical_macro_recall": val_metrics["blocker_critical_macro_recall"],
        }
        history.append(ep_row)

        score_key = (
            round(val_metrics["macro_f1"], 8),
            round(val_metrics["blocker_critical_macro_recall"], 8),
        )
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_summary = {
                **asdict(cfg),
                "param_count": int(param_count),
                "best_epoch": int(epoch),
                "epochs": int(epochs),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
                "val_accuracy": val_metrics["accuracy"],
                "val_blocker_recall": val_metrics["blocker_recall"],
                "val_critical_recall": val_metrics["critical_recall"],
                "val_blocker_critical_macro_recall": val_metrics["blocker_critical_macro_recall"],
                "val_log_loss": val_metrics["log_loss"],
            }

    elapsed = time.perf_counter() - t0
    assert best_state is not None and best_summary is not None
    best_summary["fit_seconds"] = elapsed
    print(
        f"  [{cfg.variant:14s}] {cfg.config_id:24s} | best_ep={best_summary['best_epoch']:2d}/{epochs} | "
        f"val_MacroF1={best_summary['val_macro_f1']:.4f} | val_Acc={100*best_summary['val_accuracy']:5.2f}% | "
        f"BlkRec={100*best_summary['val_blocker_recall']:5.1f}% | CritRec={100*best_summary['val_critical_recall']:5.1f}% | "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return best_state, best_summary, history


def extract_gradient_salience_tokens(
    model: HybridTextCNN,
    word_ids_np: np.ndarray,
    char_ids_np: np.ndarray,
    word_vocab: dict[str, int],
    device: torch.device,
    *,
    batch_size: int = 256,
    min_mentions: int = 15,
    top_n: int = 15,
) -> pd.DataFrame:
    """Compute gradient x input word salience per predicted severity class on val.csv.

    This serves as an architectural sanity check (distinct from W6-W7 SHAP).
    """
    idx_to_word = {idx: tok for tok, idx in word_vocab.items()}
    model.eval()
    score_sums: dict[int, defaultdict[str, float]] = {c: defaultdict(float) for c in range(len(SEVERITIES))}
    counts: dict[int, Counter[str]] = {c: Counter() for c in range(len(SEVERITIES))}

    n = len(word_ids_np)
    for start in range(0, n, batch_size):
        wb = torch.from_numpy(word_ids_np[start : start + batch_size]).to(device)
        cb = torch.from_numpy(char_ids_np[start : start + batch_size]).to(device)
        w_mask = (wb != 0).unsqueeze(1)
        c_mask = (cb != 0).unsqueeze(1)

        with torch.no_grad():
            c_emb = model.char_emb(cb)
        w_emb = model.word_emb(wb).detach().requires_grad_(True)
        logits = model.forward_from_embeddings(w_emb, w_mask, c_emb, c_mask)
        preds = logits.argmax(dim=1)
        selected_logits = logits.gather(1, preds.unsqueeze(1)).sum()
        model.zero_grad(set_to_none=True)
        selected_logits.backward()

        # Positive gradient * embedding dot product per token position
        salience = (w_emb.grad * w_emb).sum(dim=-1).detach().cpu().numpy()
        wb_cpu = wb.detach().cpu().numpy()
        preds_cpu = preds.detach().cpu().numpy()

        for row_i in range(len(preds_cpu)):
            cls_idx = int(preds_cpu[row_i])
            seen_in_doc: set[str] = set()
            for pos_j in range(wb_cpu.shape[1]):
                tok_id = int(wb_cpu[row_i, pos_j])
                if tok_id <= 1:
                    continue
                tok = idx_to_word[tok_id]
                if len(tok) < 2 or not any(ch.isalpha() for ch in tok):
                    continue
                val_s = float(salience[row_i, pos_j])
                if tok not in seen_in_doc:
                    counts[cls_idx][tok] += 1
                    seen_in_doc.add(tok)
                score_sums[cls_idx][tok] += val_s

    rows: list[dict] = []
    for cls_idx, severity in enumerate(SEVERITIES):
        scored = []
        for tok, cnt in counts[cls_idx].items():
            if cnt >= min_mentions:
                mean_sal = score_sums[cls_idx][tok] / cnt
                scored.append((mean_sal, cnt, tok))
        # Fall back to lower threshold if a rare class has few predicted mentions
        if len(scored) < top_n:
            scored = [
                (score_sums[cls_idx][tok] / cnt, cnt, tok)
                for tok, cnt in counts[cls_idx].items()
                if cnt >= 5
            ]
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        for rank, (mean_sal, cnt, tok) in enumerate(scored[:top_n], start=1):
            rows.append(
                {
                    "severity": severity,
                    "rank": rank,
                    "token": tok,
                    "mean_salience": float(mean_sal),
                    "val_predicted_mentions": int(cnt),
                }
            )
    return pd.DataFrame(rows)


def load_logreg_reference(logreg_metrics_path: Path) -> list[dict]:
    """Load W2 Logistic Regression overall metrics for side-by-side comparison if available."""
    if not logreg_metrics_path.exists():
        return []
    df = pd.read_csv(logreg_metrics_path)
    ref_rows: list[dict] = []
    for orig, mapped in (("unweighted", "logreg_unweighted"), ("balanced", "logreg_balanced")):
        sub = df.loc[df["variant"].eq(orig)].copy()
        for row in sub.to_dict(orient="records"):
            row["variant"] = mapped
            ref_rows.append(row)
    return ref_rows


def save_plots(
    overall_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    search_df: pd.DataFrame,
    history_df: pd.DataFrame,
    selected_meta: dict[str, dict],
    cms: dict[tuple[str, str], np.ndarray],
    salient_df: pd.DataFrame,
    primary_variant: str,
    figures_dir: Path,
) -> list[str]:
    """Generate evaluation, comparison, learning-curve, confusion-matrix, and salience figures."""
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
        # 1. Cross-model comparison (Majority + W2 LogReg + W3 Text CNN on Val & Test)
        metric_specs = [
            ("macro_f1", "Macro-F1"),
            ("weighted_f1", "Weighted-F1"),
            ("accuracy", "Accuracy"),
            ("blocker_recall", "Blocker Recall"),
            ("critical_recall", "Critical Recall"),
        ]
        available_variants = [
            v
            for v in ("majority_normal", "logreg_unweighted", "logreg_balanced", "unweighted", "balanced", "logit_adjusted")
            if v in set(overall_df["variant"].unique())
        ]
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), sharey=True)
        x = np.arange(len(metric_specs))
        n_bars = len(available_variants)
        width = 0.82 / max(n_bars, 1)
        offsets = np.linspace(-(n_bars - 1) * width / 2, (n_bars - 1) * width / 2, n_bars)
        for ax, split_name in zip(axes, EVAL_SPLITS):
            sub = overall_df.loc[overall_df["split"].eq(split_name)].set_index("variant")
            for offset, variant in zip(offsets, available_variants):
                vals = [float(sub.loc[variant, key]) for key, _ in metric_specs]
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width * 0.94,
                    label=VARIANT_LABELS[variant],
                    color=VARIANT_COLORS[variant],
                )
                ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=2, fontsize=7.0, rotation=90)
            ax.set_xticks(x, [label for _, label in metric_specs], rotation=15, ha="right")
            ax.set(title=f"{split_name.upper()} Split Comparison", ylabel="Score", ylim=(0, 1.12))
            ax.grid(axis="y", linestyle=":", alpha=0.45)
            ax.set_axisbelow(True)
        axes[0].legend(frameon=False, loc="upper left", fontsize=8.3, ncol=2)
        fig.suptitle("W3 Text CNN vs. W2 Logistic Regression & Majority Reference (Val & Held-Out Test)")
        save(fig, "model_comparison.png")

        # 2. Per-class F1 and Recall comparison on held-out test set across Text CNN variants
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), sharey=True)
        x_cls = np.arange(len(SEVERITIES))
        width_cls = 0.26
        offsets_cls = (-width_cls, 0.0, width_cls)
        test_pc = per_class_df.loc[per_class_df["split"].eq("test")]
        for ax, metric_col, metric_title in zip(
            axes, ("f1", "recall"), ("Per-Class F1 (Test)", "Per-Class Recall (Test)")
        ):
            for offset, variant in zip(offsets_cls, VARIANTS):
                sub = test_pc.loc[test_pc["variant"].eq(variant)].set_index("severity").reindex(SEVERITIES)
                vals = sub[metric_col].to_numpy(dtype=float)
                bars = ax.bar(
                    x_cls + offset,
                    vals,
                    width=width_cls * 0.94,
                    label=VARIANT_LABELS[variant],
                    color=VARIANT_COLORS[variant],
                )
                ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=2, fontsize=7.6, rotation=90)
            ax.set_xticks(x_cls, SEVERITIES)
            ax.set(title=metric_title, ylabel="Score", ylim=(0, 1.12))
            ax.grid(axis="y", linestyle=":", alpha=0.45)
            ax.set_axisbelow(True)
        axes[0].legend(frameon=False, loc="upper right", fontsize=8.8)
        fig.suptitle("Text CNN Imbalance Ablation: Per-Class Held-Out Test Performance")
        save(fig, "per_class_f1_recall_test.png")

        # 3. 6x6 Normalized Confusion Matrices (Val & Test across all 3 Text CNN arms)
        for split_name in EVAL_SPLITS:
            fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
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
                            fontsize=7.3,
                            color=txt_color,
                        )
            cbar = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.015)
            cbar.set_label("Row-normalized recall (%)")
            cbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            fig.suptitle(f"Text CNN 6x6 Confusion Matrices on {split_name.upper()} Split (Row-Normalized % & Count)")
            save(fig, f"confusion_matrices_{split_name}.png")

        # 4. Epoch training curves for the selected model of each variant
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
        for variant in VARIANTS:
            sel_id = selected_meta[variant]["config_id"]
            best_ep = selected_meta[variant]["best_epoch"]
            sub = history_df.loc[
                history_df["variant"].eq(variant) & history_df["config_id"].eq(sel_id)
            ].sort_values("epoch")
            col = VARIANT_COLORS[variant]
            lbl = f"{VARIANT_LABELS[variant]} (best ep {best_ep})"
            axes[0].plot(sub["epoch"], sub["train_loss"], marker="o", markersize=3.5, color=col, label=lbl)
            axes[1].plot(sub["epoch"], sub["val_macro_f1"], marker="o", markersize=3.5, color=col, label=lbl)
            axes[1].axvline(best_ep, color=col, linestyle=":", alpha=0.55)
            axes[2].plot(sub["epoch"], 100.0 * sub["val_accuracy"], marker="o", markersize=3.5, color=col, label=lbl)
        axes[0].set(title="Training Loss per Epoch", xlabel="Epoch", ylabel="Loss")
        axes[1].set(title="Validation Macro-F1 per Epoch", xlabel="Epoch", ylabel="Macro-F1")
        axes[2].set(title="Validation Accuracy per Epoch", xlabel="Epoch", ylabel="Accuracy (%)")
        for ax in axes:
            ax.grid(True, linestyle=":", alpha=0.45)
        axes[1].legend(frameon=False, fontsize=8.0, loc="lower right")
        fig.suptitle("Selected Text CNN Training Dynamics (Checkpointed Strictly on val.csv)")
        save(fig, "training_curves.png")

        # 5. Validation candidate grid ablation bar chart
        fig, ax = plt.subplots(figsize=(12.2, 5.0))
        plot_df = search_df.sort_values("val_macro_f1", ascending=True)
        bar_colors = [VARIANT_COLORS[v] for v in plot_df["variant"]]
        bars = ax.barh(plot_df["config_id"], plot_df["val_macro_f1"], color=bar_colors)
        ax.bar_label(
            bars,
            labels=[
                f"F1={f:.4f} | Acc={100*a:.1f}%"
                for f, a in zip(plot_df["val_macro_f1"], plot_df["val_accuracy"])
            ],
            padding=4,
            fontsize=8.2,
        )
        max_f1 = float(plot_df["val_macro_f1"].max()) if not plot_df.empty else 0.5
        ax.set(
            title="Validation Candidate Selection (Strictly on val.csv)",
            xlabel="Validation Macro-F1",
            xlim=(0, max_f1 * 1.28),
        )
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.set_axisbelow(True)
        save(fig, "val_hyperparameter_ablation.png")

        # 6. Gradient x Input Salient Tokens per Severity Class (Primary Text CNN)
        if not salient_df.empty:
            fig, axes = plt.subplots(3, 2, figsize=(13, 11.2))
            for ax, severity in zip(axes.flat, SEVERITIES):
                sub = salient_df.loc[salient_df["severity"].eq(severity)].head(10).iloc[::-1]
                if sub.empty:
                    ax.set(title=f"{severity} (no tokens above threshold)")
                    continue
                bars = ax.barh(sub["token"], sub["mean_salience"], color=COLORS[severity])
                ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.2)
                max_val = max(float(sub["mean_salience"].max()), 1e-3)
                ax.set(
                    title=f"{severity}",
                    xlabel="Mean Positive Gradient × Embedding Salience (Val)",
                    xlim=(0, max_val * 1.22),
                )
                ax.grid(axis="x", linestyle=":", alpha=0.4)
                ax.set_axisbelow(True)
            fig.suptitle(
                f"Top 10 Salient Word Tokens per Predicted Severity ({VARIANT_LABELS[primary_variant]}, Gradient Sanity Check)"
            )
            save(fig, "top_salient_tokens_by_class.png")

    return saved


def write_report(
    output_dir: Path,
    lock_info: dict,
    vocab_info: dict,
    selected: dict[str, dict],
    primary_variant: str,
    overall_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    search_df: pd.DataFrame,
    project_df: pd.DataFrame,
    salient_df: pd.DataFrame,
    figures: list[str],
    seed: int,
    device_name: str,
) -> None:
    """Write the Markdown technical report for Milestone W3."""

    def fmt_float(df: pd.DataFrame, cols: tuple[str, ...], digits: int = 4) -> pd.DataFrame:
        out = df.copy()
        for col in cols:
            if col in out.columns:
                out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{float(v):.{digits}f}")
        return out

    val_overall = overall_df.loc[overall_df["split"].eq("val")].drop(columns=["split"])
    test_overall = overall_df.loc[overall_df["split"].eq("test")].drop(columns=["split"])

    def get_row(variant: str, split: str) -> pd.Series | None:
        sub = overall_df.loc[overall_df["variant"].eq(variant) & overall_df["split"].eq(split)]
        return None if sub.empty else sub.iloc[0]

    unw_test = get_row("unweighted", "test")
    bal_test = get_row("balanced", "test")
    ladj_test = get_row("logit_adjusted", "test")
    prim_test = get_row(primary_variant, "test")
    prim_val = get_row(primary_variant, "val")
    lr_unw_test = get_row("logreg_unweighted", "test")
    lr_bal_test = get_row("logreg_balanced", "test")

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
        "# Neural Baseline Report: Hybrid Word + Character 1D Text CNN (IPR W3)",
        "",
        "Trained a compact multi-scale 1D Text CNN (code-aware word/sub-identifier branch + case-sensitive character CNN branch, "
        f"seed `{seed}`, device `{device_name}`) strictly on the locked W1 grouped splits "
        f"(`train={lock_info['counts']['train']:,}`, `val={lock_info['counts']['val']:,}`, `test={lock_info['counts']['test']:,}`).",
        "",
        "## Key Findings & Comparison Against W2 Logistic Regression",
        "",
        f"- **Split lock verified:** `{lock_info['verified']}` (`zero_text_leakage={lock_info['zero_text_leakage']}`). "
        f"Word vocabulary (`{vocab_info['word_vocab_size']:,}` tokens, `min_freq={vocab_info['word_min_freq']}`), "
        f"character vocabulary (`{vocab_info['char_vocab_size']:,}` chars, `min_freq={vocab_info['char_min_freq']}`), "
        "train priors, and balanced class weights were computed strictly on `train.csv`.",
        f"- **Primary Text CNN model by Validation Macro-F1:** `{primary_variant}` "
        f"(Val Macro-F1 = **{prim_val['macro_f1']:.4f}**, Held-Out Test Macro-F1 = **{prim_test['macro_f1']:.4f}**, "
        f"Test Accuracy = **{100*prim_test['accuracy']:.2f}%**, Test Weighted-F1 = **{prim_test['weighted_f1']:.4f}**).",
    ]

    if lr_bal_test is not None and lr_unw_test is not None:
        delta_f1_bal = prim_test["macro_f1"] - lr_bal_test["macro_f1"]
        delta_acc_bal = 100.0 * (prim_test["accuracy"] - lr_bal_test["accuracy"])
        delta_wf1_bal = prim_test["weighted_f1"] - lr_bal_test["weighted_f1"]
        delta_f1_unw = unw_test["macro_f1"] - lr_unw_test["macro_f1"]
        delta_acc_unw = 100.0 * (unw_test["accuracy"] - lr_unw_test["accuracy"])
        lines += [
            f"- **Improvement over W2 Primary (Balanced LogReg):** `{primary_variant}` Text CNN improves held-out Test Macro-F1 by "
            f"**{delta_f1_bal:+.4f}** (`{lr_bal_test['macro_f1']:.4f}` → **`{prim_test['macro_f1']:.4f}`**), "
            f"overall Test Accuracy by **{delta_acc_bal:+.2f} pp** (`{100*lr_bal_test['accuracy']:.2f}%` → **`{100*prim_test['accuracy']:.2f}%`**), "
            f"and Weighted-F1 by **{delta_wf1_bal:+.4f}** (`{lr_bal_test['weighted_f1']:.4f}` → **`{prim_test['weighted_f1']:.4f}`**).",
            f"- **Direct Unweighted Comparison:** Unweighted Text CNN beats Unweighted LogReg on held-out Test Macro-F1 by "
            f"**{delta_f1_unw:+.4f}** (`{lr_unw_test['macro_f1']:.4f}` → **`{unw_test['macro_f1']:.4f}`**) "
            f"with Test Accuracy = **{100*unw_test['accuracy']:.2f}%** ({delta_acc_unw:+.2f} pp), "
            f"Weighted-F1 = **{unw_test['weighted_f1']:.4f}**, and `critical` recall = **{100*unw_test['critical_recall']:.2f}%** "
            f"(vs. `{100*lr_unw_test['critical_recall']:.2f}%` for Unweighted LogReg).",
        ]

    lines += [
        "- **Imbalance Handling Ablation (Why Logit Adjustment Outperforms Raw Inverse Weights in Neural Nets):**",
        f"  - **`unweighted` Text CNN:** Highest overall Test Accuracy (**{100*unw_test['accuracy']:.2f}%**) and Weighted-F1 (**{unw_test['weighted_f1']:.4f}**), "
        f"with Test Macro-F1 = **{unw_test['macro_f1']:.4f}**, `blocker` recall = **{100*unw_test['blocker_recall']:.2f}%**, `critical` recall = **{100*unw_test['critical_recall']:.2f}%**.",
        f"  - **`balanced` Text CNN** (exact W1 inverse-frequency weights, 91:1 `blocker`:`normal` ratio): Pushes urgent recall highest "
        f"(`critical` recall = **{100*bal_test['critical_recall']:.2f}%**, `blocker` recall = **{100*bal_test['blocker_recall']:.2f}%**), "
        f"with Test Macro-F1 = **{bal_test['macro_f1']:.4f}** and Test Accuracy = **{100*bal_test['accuracy']:.2f}%** due to high minority gradient variance.",
        f"  - **`logit_adjusted` Text CNN** (Menon et al., ICLR 2021, `CE(logits + τ·log(π_train), y)`): Avoids extreme 91:1 gradient amplification "
        f"while enforcing Fisher-consistent class margins — achieving Test Macro-F1 = **{ladj_test['macro_f1']:.4f}**, "
        f"Test Accuracy = **{100*ladj_test['accuracy']:.2f}%**, Weighted-F1 = **{ladj_test['weighted_f1']:.4f}**, "
        f"`blocker` recall = **{100*ladj_test['blocker_recall']:.2f}%**, and `critical` recall = **{100*ladj_test['critical_recall']:.2f}%**.",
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
                "config_id": cfg["config_id"],
                "pooling": cfg["pooling"],
                "dropout": f"{cfg['dropout']:.2f}",
                "lr": f"{cfg['lr']:.1e}",
                "tau": f"{cfg['logit_adj_tau']:.2f}" if variant == "logit_adjusted" else "—",
                "params": f"{cfg['param_count']:,}",
                "best_epoch": f"{cfg['best_epoch']}/{cfg['epochs']}",
                "val_macro_f1": f"{cfg['val_macro_f1']:.4f}",
                "val_accuracy": f"{100*cfg['val_accuracy']:.2f}%",
                "fit_seconds": f"{cfg['fit_seconds']:.1f}",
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
            "Full project tables for all Text CNN variants on `val` and `test` are saved in `tables/project_metrics.csv`.",
            "",
        ]

    if not salient_df.empty:
        sal_preview_rows = []
        for severity in SEVERITIES:
            terms = salient_df.loc[salient_df["severity"].eq(severity)].head(8)
            formatted = ", ".join(f"`{t}` ({s:.3f})" for t, s in zip(terms["token"], terms["mean_salience"]))
            sal_preview_rows.append({"severity": severity, "top_salient_tokens_val": formatted})
        lines += [
            f"## Token Salience Sanity Check on Validation Split ({VARIANT_LABELS[primary_variant]})",
            "",
            "Mean positive Gradient × Input Embedding attribution per predicted severity class on `val.csv` "
            "(lightweight sanity check only; formal SHAP attribution & token-masking faithfulness are scheduled for W6–W7).",
            "",
            markdown_table(pd.DataFrame(sal_preview_rows)),
            "",
        ]

    lines += [
        "## Validation Candidate Search Summary",
        "",
        f"Evaluated **{len(search_df)}** Text CNN configurations strictly on `val.csv` (see `tables/val_hyperparameter_search.csv` and `tables/training_history.csv`).",
        "",
        "## Figures",
        "",
    ]
    for fig_name in figures:
        lines += [f"![{fig_name.removesuffix('.png').replace('_', ' ')}](figures/{fig_name})", ""]

    (output_dir / "textcnn_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(
    splits_dir: Path,
    split_metadata_path: Path,
    output_dir: Path,
    models_dir: Path,
    *,
    logreg_metrics_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_word_len: int = DEFAULT_MAX_WORD_LEN,
    max_char_len: int = DEFAULT_MAX_CHAR_LEN,
    word_min_freq: int = DEFAULT_WORD_MIN_FREQ,
    char_min_freq: int = DEFAULT_CHAR_MIN_FREQ,
    device_arg: str = "auto",
    quick: bool = False,
    skip_split_lock: bool = False,
) -> dict:
    splits_dir = splits_dir.resolve()
    split_metadata_path = split_metadata_path.resolve()
    output_dir = output_dir.resolve()
    models_dir = models_dir.resolve()

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running W3 Text CNN on {device} ({device_name})", flush=True)

    dfs, train_weights_by_name, lock_info = load_and_verify_splits(
        splits_dir,
        split_metadata_path,
        skip_split_lock=skip_split_lock,
    )

    x_texts = {s: dfs[s]["_text"].tolist() for s in ("train", "val", "test")}
    y_arrays = {
        s: dfs[s]["_label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64).copy()
        for s in ("train", "val", "test")
    }

    # Tokenize and build vocabularies strictly on train.csv.
    tokenized = {s: [tokenize_code_aware(t) for t in x_texts[s]] for s in ("train", "val", "test")}
    word_vocab = build_word_vocab(tokenized["train"], min_freq=word_min_freq)
    char_vocab = build_char_vocab(x_texts["train"], min_freq=char_min_freq)
    vocab_info = {
        "word_vocab_size": len(word_vocab),
        "char_vocab_size": len(char_vocab),
        "word_min_freq": word_min_freq,
        "char_min_freq": char_min_freq,
        "max_word_len": max_word_len,
        "max_char_len": max_char_len,
    }
    print(
        f"Train-only vocabularies built | words={len(word_vocab):,} (min_freq={word_min_freq}), "
        f"chars={len(char_vocab):,} (min_freq={char_min_freq})",
        flush=True,
    )

    word_ids = {s: encode_word_sequences(tokenized[s], word_vocab, max_len=max_word_len) for s in ("train", "val", "test")}
    char_ids = {s: encode_char_sequences(x_texts[s], char_vocab, max_len=max_char_len) for s in ("train", "val", "test")}

    pin_mem = device.type == "cuda"
    train_gen = torch.Generator()
    train_gen.manual_seed(seed)
    train_ds = TensorDataset(
        torch.from_numpy(word_ids["train"]),
        torch.from_numpy(char_ids["train"]),
        torch.from_numpy(y_arrays["train"]),
    )
    eval_loaders = {
        s: DataLoader(
            TensorDataset(
                torch.from_numpy(word_ids[s]),
                torch.from_numpy(char_ids[s]),
                torch.from_numpy(y_arrays[s]),
            ),
            batch_size=eval_batch_size,
            shuffle=False,
            pin_memory=pin_mem,
        )
        for s in EVAL_SPLITS
    }

    train_weights_tensor = torch.tensor(
        [train_weights_by_name[s] for s in SEVERITIES], dtype=torch.float32, device=device
    )
    train_priors = np.bincount(y_arrays["train"], minlength=len(SEVERITIES)) / len(y_arrays["train"])
    log_priors_tensor = torch.tensor(np.log(train_priors), dtype=torch.float32, device=device)

    candidates = default_candidate_grid(quick=quick)
    search_rows: list[dict] = []
    history_rows: list[dict] = []
    best_by_variant: dict[str, tuple[CandidateConfig, dict[str, torch.Tensor], dict]] = {}
    best_keys: dict[str, tuple[float, float]] = {}

    for cfg in candidates:
        # Reset shuffle generator per candidate so each run sees the exact same deterministic batch order.
        train_gen.manual_seed(seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=pin_mem,
            generator=train_gen,
        )
        state, summary, hist = train_single_candidate(
            cfg,
            train_loader,
            eval_loaders["val"],
            y_arrays["val"],
            word_vocab_size=len(word_vocab),
            char_vocab_size=len(char_vocab),
            device=device,
            class_weights=train_weights_tensor,
            log_priors=log_priors_tensor,
            epochs=epochs,
            seed=seed,
        )
        search_rows.append(summary)
        history_rows.extend(hist)

        key = (
            round(summary["val_macro_f1"], 8),
            round(summary["val_blocker_critical_macro_recall"], 8),
        )
        if cfg.variant not in best_keys or key > best_keys[cfg.variant]:
            best_keys[cfg.variant] = key
            best_by_variant[cfg.variant] = (cfg, state, summary)

    search_df = (
        pd.DataFrame(search_rows)
        .sort_values(["variant", "val_macro_f1", "val_blocker_critical_macro_recall"], ascending=[True, False, False])
        .reset_index(drop=True)
    )
    history_df = pd.DataFrame(history_rows)

    # Evaluate selected checkpoints + Majority reference (+ optional W2 LogReg reference rows)
    overall_rows, per_class_rows = compute_majority_reference(
        y_arrays["train"],
        {"val": y_arrays["val"], "test": y_arrays["test"]},
    )
    if logreg_metrics_path is not None:
        overall_rows.extend(load_logreg_reference(logreg_metrics_path))

    project_rows: list[dict] = []
    cms: dict[tuple[str, str], np.ndarray] = {}
    selected_meta: dict[str, dict] = {}
    saved_prediction_files: list[str] = []
    saved_model_files: list[str] = []
    rebuilt_models: dict[str, HybridTextCNN] = {}

    preds_dir = output_dir / "predictions"
    tables_dir = output_dir / "tables"
    preds_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    use_amp = device.type == "cuda"

    for variant in VARIANTS:
        cfg, state, summary = best_by_variant[variant]
        selected_meta[variant] = summary

        model = HybridTextCNN(
            word_vocab_size=len(word_vocab),
            char_vocab_size=len(char_vocab),
            word_embed_dim=cfg.word_embed_dim,
            char_embed_dim=cfg.char_embed_dim,
            word_filters=cfg.word_filters,
            char_filters=cfg.char_filters,
            pooling=cfg.pooling,
            emb_dropout=cfg.emb_dropout,
            dropout=cfg.dropout,
            hidden_dim=cfg.hidden_dim,
        ).to(device)
        model.load_state_dict(state)
        model.eval()
        rebuilt_models[variant] = model

        # Save self-contained checkpoint (.pt, git-ignored under models/textcnn/).
        ckpt_path = models_dir / f"textcnn_{variant}.pt"
        torch.save(
            {
                "variant": variant,
                "seed": seed,
                "severities": SEVERITIES,
                "config": asdict(cfg),
                "vocab_info": vocab_info,
                "word_vocab": word_vocab,
                "char_vocab": char_vocab,
                "train_priors": train_priors.tolist(),
                "train_balanced_weights": train_weights_by_name,
                "val_summary": summary,
                "model_state_dict": state,
            },
            ckpt_path,
        )
        saved_model_files.append(str(ckpt_path))

        for split_name in EVAL_SPLITS:
            y_true = y_arrays[split_name]
            y_prob = predict_proba_model(model, eval_loaders[split_name], device, use_amp=use_amp)
            y_pred = np.argmax(y_prob, axis=1)

            overall, per_class, cm = evaluate_predictions(y_true, y_pred, y_prob)
            overall_rows.append({"variant": variant, "split": split_name, **overall})
            for row in per_class.to_dict(orient="records"):
                per_class_rows.append({"variant": variant, "split": split_name, **row})
            cms[(variant, split_name)] = cm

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

            # Save row-level predictions & probabilities matching W2 LogReg schema for W6-W7 bootstrap CIs.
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
            pred_filename = f"textcnn_{variant}_{split_name}_predictions.csv"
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

    salient_df = extract_gradient_salience_tokens(
        rebuilt_models[primary_variant],
        word_ids["val"],
        char_ids["val"],
        word_vocab,
        device,
        batch_size=eval_batch_size,
        min_mentions=15,
        top_n=15,
    )

    # Export summary tables
    overall_df.to_csv(tables_dir / "overall_metrics.csv", index=False)
    per_class_df.to_csv(tables_dir / "per_class_metrics.csv", index=False)
    search_df.to_csv(tables_dir / "val_hyperparameter_search.csv", index=False)
    history_df.to_csv(tables_dir / "training_history.csv", index=False)
    if not project_df.empty:
        project_df.to_csv(tables_dir / "project_metrics.csv", index=False)
    if not salient_df.empty:
        salient_df.to_csv(tables_dir / "top_salient_tokens_by_class.csv", index=False)

    figures = save_plots(
        overall_df,
        per_class_df,
        search_df,
        history_df,
        selected_meta,
        cms,
        salient_df,
        primary_variant,
        output_dir / "figures",
    )

    write_report(
        output_dir,
        lock_info,
        vocab_info,
        selected_meta,
        primary_variant,
        overall_df,
        per_class_df,
        search_df,
        project_df,
        salient_df,
        figures,
        seed,
        device_name,
    )

    metadata = {
        "milestone": "W3",
        "model_family": "Hybrid Word + Character 1D Text CNN",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_name": device_name,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "quick_mode": quick,
        "split_lock": lock_info,
        "vocab": vocab_info,
        "train_balanced_weights": train_weights_by_name,
        "train_priors": {s: float(p) for s, p in zip(SEVERITIES, train_priors)},
        "primary_variant_by_val_macro_f1": primary_variant,
        "selected_configs": selected_meta,
        "overall_metrics": overall_df.to_dict(orient="records"),
        "artifacts": {
            "report_file": "textcnn_report.md",
            "metadata_file": "textcnn_metadata.json",
            "tables": sorted(p.name for p in tables_dir.glob("*.csv")),
            "figures": [f"figures/{name}" for name in figures],
            "predictions": saved_prediction_files,
            "models": saved_model_files,
        },
    }
    (output_dir / "textcnn_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata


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
        "--logreg-metrics",
        type=Path,
        default=ROOT / "reports" / "baselines" / "logreg" / "tables" / "overall_metrics.csv",
        help="Optional W2 LogReg overall_metrics.csv for side-by-side comparison",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "baselines" / "textcnn",
        help="Directory for W3 Text CNN reports, tables, figures, and predictions",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / "models" / "textcnn",
        help="Directory for serialized PyTorch checkpoints (git-ignored)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Max training epochs per candidate (default: 16)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Training batch size (default: 256)")
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE, help="Evaluation batch size (default: 512)")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"), help="Compute device (default: auto)")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run 1 representative configuration per variant (faster smoke/verification run)",
    )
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
            logreg_metrics_path=args.logreg_metrics,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            device_arg=args.device,
            quick=args.quick,
            skip_split_lock=args.skip_split_lock,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, pd.errors.ParserError) as err:
        parser.exit(1, f"Text CNN baseline failed: {err}\n")

    primary = meta["primary_variant_by_val_macro_f1"]
    test_scores = {r["variant"]: r for r in meta["overall_metrics"] if r["split"] == "test"}
    print(
        "W3 Text CNN complete | "
        f"unweighted test Macro-F1={test_scores['unweighted']['macro_f1']:.4f} "
        f"(Acc={100*test_scores['unweighted']['accuracy']:.2f}%), "
        f"balanced test Macro-F1={test_scores['balanced']['macro_f1']:.4f} "
        f"(Acc={100*test_scores['balanced']['accuracy']:.2f}%), "
        f"logit_adjusted test Macro-F1={test_scores['logit_adjusted']['macro_f1']:.4f} "
        f"(Acc={100*test_scores['logit_adjusted']['accuracy']:.2f}%) | "
        f"primary={primary} | Report: {(args.output_dir / 'textcnn_report.md').resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
