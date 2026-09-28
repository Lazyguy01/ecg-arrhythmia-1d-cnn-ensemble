#!/usr/bin/env python3
"""
NPPE2 ECG classification: PyTorch model trained from scratch.

No pre-trained model, no pre-trained weights, no transfer learning.

Kaggle:
  1. Enable GPU in Notebook Settings.
  2. Put this file in the notebook working directory, or paste cells from it.
  3. Run:
       !python nppe2_scratch_cnn_gpu.py
  4. Submit submission.csv.
"""

from __future__ import annotations

import gc
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


KAGGLE_DATA_DIR = Path(
    "/kaggle/input/competitions/nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset"
)
LOCAL_DATA_DIR = Path(
    "nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset"
)
DATA_DIR = KAGGLE_DATA_DIR if KAGGLE_DATA_DIR.exists() else LOCAL_DATA_DIR
OUT_PATH = Path("submission.csv")
SAVE_PROBS_PATH = Path("test_proba.npy")

SEED = 42
N_FOLDS = 5
EPOCHS = 18
BATCH_SIZE = 512
LR = 6.0e-4
WEIGHT_DECAY = 1.0e-3
PATIENCE = 5
FINAL_SEEDS = [42, 2026, 777]
USE_BALANCED_SAMPLER = False

SIG_COLS = [f"sig_{i}" for i in range(250)]
RR_COLS = ["pre_rr", "post_rr", "rr_ratio"]
N_CLASSES = 4


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def log(s: str) -> None:
    print(s, flush=True)


def make_arrays(train: pd.DataFrame, test: pd.DataFrame):
    x_sig = train[SIG_COLS].to_numpy(np.float32)
    xt_sig = test[SIG_COLS].to_numpy(np.float32)
    x_sig = np.nan_to_num(x_sig, nan=0.0, posinf=0.0, neginf=0.0)
    xt_sig = np.nan_to_num(xt_sig, nan=0.0, posinf=0.0, neginf=0.0)

    # Per-beat normalization preserves morphology and removes baseline/amplitude drift.
    mu = x_sig.mean(axis=1, keepdims=True)
    sd = x_sig.std(axis=1, keepdims=True) + 1e-6
    x_sig = (x_sig - mu) / sd

    mu_t = xt_sig.mean(axis=1, keepdims=True)
    sd_t = xt_sig.std(axis=1, keepdims=True) + 1e-6
    xt_sig = (xt_sig - mu_t) / sd_t

    x_rr = train[RR_COLS].to_numpy(np.float32)
    xt_rr = test[RR_COLS].to_numpy(np.float32)
    x_rr = np.nan_to_num(x_rr, nan=0.0, posinf=0.0, neginf=0.0)
    xt_rr = np.nan_to_num(xt_rr, nan=0.0, posinf=0.0, neginf=0.0)

    rr_scaler = StandardScaler()
    x_rr = rr_scaler.fit_transform(x_rr).astype(np.float32)
    xt_rr = rr_scaler.transform(xt_rr).astype(np.float32)

    y = train["label"].to_numpy(np.int64)
    return x_sig, x_rr, y, xt_sig, xt_rr


class ECGDataset(Dataset):
    def __init__(self, sig, rr, y=None, augment=False):
        self.sig = sig.astype(np.float32)
        self.rr = rr.astype(np.float32)
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.sig)

    def __getitem__(self, idx):
        x = self.sig[idx].copy()
        rr = self.rr[idx]

        if self.augment:
            # Small scratch-training augmentations only from current sample.
            if random.random() < 0.75:
                x += np.random.normal(0.0, 0.04, size=x.shape).astype(np.float32)
            if random.random() < 0.50:
                x *= np.float32(np.random.uniform(0.80, 1.20))
            if random.random() < 0.50:
                shift = random.randint(-8, 8)
                x = np.roll(x, shift)
            if random.random() < 0.25:
                start = random.randint(0, 225)
                x[start : start + 25] *= np.float32(np.random.uniform(0.85, 1.05))

        x = torch.from_numpy(x[None, :])
        rr = torch.from_numpy(rr)
        if self.y is None:
            return x, rr
        return x, rr, torch.tensor(self.y[idx], dtype=torch.long)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel // 2)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class ECGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, 9, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResBlock1D(64, 7, 1, 0.08),
            ResBlock1D(64, 7, 2, 0.08),
            ResBlock1D(64, 5, 4, 0.08),
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            ResBlock1D(128, 5, 1, 0.10),
            ResBlock1D(128, 5, 2, 0.10),
            ResBlock1D(128, 3, 4, 0.10),
            nn.Conv1d(128, 192, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            ResBlock1D(192, 3, 1, 0.12),
            ResBlock1D(192, 3, 2, 0.12),
        )
        self.rr_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(192 * 2 + 32, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, N_CLASSES),
        )

    def forward(self, sig, rr):
        x = self.stem(sig)
        x = self.blocks(x)
        avg = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        mx = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        r = self.rr_mlp(rr)
        return self.head(torch.cat([avg, mx, r], dim=1))


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.5):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits, target):
        ce_unweighted = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce_unweighted).clamp(1e-5, 1.0)
        focal = ((1.0 - pt) ** self.gamma) * ce_unweighted
        if self.weight is not None:
            focal = focal * self.weight[target]
        return focal.mean()


def macro_f1_from_logits(logits, y, multipliers=None):
    p = torch.softmax(torch.tensor(logits), dim=1).numpy()
    if multipliers is not None:
        p = p * multipliers
    return f1_score(y, p.argmax(1), average="macro")


def tune_multipliers(y, proba):
    best_m = np.ones(4, dtype=np.float32)
    best = f1_score(y, proba.argmax(1), average="macro")
    grids = [
        np.linspace(0.85, 1.15, 7),
        np.linspace(0.80, 2.30, 16),
        np.linspace(0.85, 1.25, 9),
        np.linspace(0.80, 4.50, 20),
    ]
    for a in grids[0]:
        for b in grids[1]:
            for c in grids[2]:
                for d in grids[3]:
                    m = np.array([a, b, c, d], dtype=np.float32)
                    s = f1_score(y, (proba * m).argmax(1), average="macro")
                    if s > best:
                        best = s
                        best_m = m
    return best, best_m


def train_one_fold(x_sig, x_rr, y, trn_idx, val_idx, seed):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    counts = np.bincount(y[trn_idx], minlength=N_CLASSES).astype(np.float32)
    cls_w = counts.sum() / (N_CLASSES * counts)
    cls_w = np.sqrt(cls_w)
    cls_w = np.clip(cls_w, 0.8, 6.0).astype(np.float32)
    loss_w = torch.tensor(cls_w, device=device)

    sample_w = np.sqrt(cls_w[y[trn_idx]]).astype(np.float64)
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    tr_ds = ECGDataset(x_sig[trn_idx], x_rr[trn_idx], y[trn_idx], augment=True)
    va_ds = ECGDataset(x_sig[val_idx], x_rr[val_idx], y[val_idx], augment=False)
    if USE_BALANCED_SAMPLER:
        tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True)
    else:
        tr_dl = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    va_dl = DataLoader(va_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2, pin_memory=True)

    model = ECGNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * len(tr_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=steps, pct_start=0.12, div_factor=10, final_div_factor=80
    )
    crit = FocalLoss(weight=loss_w, gamma=1.0)

    best_f1 = -1.0
    best_state = None
    bad = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, rb, yb in tr_dl:
            xb = xb.to(device, non_blocking=True)
            rb = rb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb, rb)
            loss = crit(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss. Check input preprocessing and learning rate.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            sched.step()
            total += loss.item() * len(yb)

        model.eval()
        logits = []
        with torch.no_grad():
            for xb, rb, _ in va_dl:
                xb = xb.to(device, non_blocking=True)
                rb = rb.to(device, non_blocking=True)
                logits.append(model(xb, rb).float().cpu())
        logits = torch.cat(logits).numpy()
        proba = torch.softmax(torch.tensor(logits), dim=1).numpy()
        f1 = f1_score(y[val_idx], proba.argmax(1), average="macro")
        log(f"epoch={epoch:02d} loss={total / len(tr_ds):.5f} val_macro_f1={f1:.6f}")

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    logits = []
    with torch.no_grad():
        for xb, rb, _ in va_dl:
            xb = xb.to(device, non_blocking=True)
            rb = rb.to(device, non_blocking=True)
            logits.append(model(xb, rb).float().cpu())
    proba = torch.softmax(torch.cat(logits), dim=1).numpy().astype(np.float32)
    return model, proba, best_f1


def predict_model(model, x_sig, x_rr):
    device = next(model.parameters()).device
    ds = ECGDataset(x_sig, x_rr, None, augment=False)
    dl = DataLoader(ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for xb, rb in dl:
            xb = xb.to(device, non_blocking=True)
            rb = rb.to(device, non_blocking=True)
            out.append(torch.softmax(model(xb, rb).float().cpu(), dim=1))
    return torch.cat(out).numpy().astype(np.float32)


def predict_model_tta(model, x_sig, x_rr):
    probs = []
    for shift in [0, -3, 3, -6, 6]:
        xs = np.roll(x_sig, shift, axis=1) if shift else x_sig
        probs.append(predict_model(model, xs, x_rr))
    return np.mean(probs, axis=0).astype(np.float32)


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    test_ids = test["id"].copy()
    x_sig, x_rr, y, xt_sig, xt_rr = make_arrays(train, test)
    log(f"train={x_sig.shape} test={xt_sig.shape} labels={np.bincount(y).tolist()}")
    del train, test
    gc.collect()

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), N_CLASSES), dtype=np.float32)
    test_proba = np.zeros((len(xt_sig), N_CLASSES), dtype=np.float32)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(x_sig, y), 1):
        log(f"\nFOLD {fold}/{N_FOLDS}")
        model, p_val, best_f1 = train_one_fold(
            x_sig, x_rr, y, trn_idx, val_idx, FINAL_SEEDS[(fold - 1) % len(FINAL_SEEDS)] + fold
        )
        oof[val_idx] = p_val
        test_proba += predict_model_tta(model, xt_sig, xt_rr) / N_FOLDS
        log(f"fold_best_macro_f1={best_f1:.6f}")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    raw = f1_score(y, oof.argmax(1), average="macro")
    tuned, mult = tune_multipliers(y, oof)
    log(f"\nOOF argmax macro_f1={raw:.6f}")
    log(f"OOF tuned  macro_f1={tuned:.6f}")
    log(f"multipliers={mult.tolist()}")

    np.save(SAVE_PROBS_PATH, test_proba)
    log(f"saved_probabilities={SAVE_PROBS_PATH}")

    candidates = {
        "submission_argmax.csv": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        "submission_slight_normal.csv": np.array([1.12, 0.90, 0.92, 0.75], dtype=np.float32),
        "submission_keep_class2.csv": np.array([1.05, 0.85, 1.12, 0.70], dtype=np.float32),
        "submission_tuned_oof.csv": mult,
    }

    for name, m in candidates.items():
        pred = (test_proba * m).argmax(1).astype(int)
        sub = pd.DataFrame({"id": test_ids, "label": pred})
        sub.to_csv(name, index=False)
        log(f"wrote={name} multipliers={m.tolist()}")
        log(f"label_counts={sub['label'].value_counts().sort_index().to_dict()}")

    # Default file for Kaggle output. The public LB punished OOF tuning and
    # minority boosting, so use raw averaged fold probabilities.
    best_guess = "submission_argmax.csv"
    pd.read_csv(best_guess).to_csv(OUT_PATH, index=False)
    log(f"copied {best_guess} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
