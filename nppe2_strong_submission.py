#!/usr/bin/env python3
"""
CPU-only strong submission script for:
NPPE2-T2-26 ECG Heartbeat Arrhythmia Classification

Default behavior:
  - reads train.csv/test.csv from the provided Kaggle dataset folder
  - builds ECG shape + RR interval features
  - runs LightGBM stratified OOF validation
  - tunes class probability multipliers for macro F1
  - trains final multi-seed ensemble on all train data
  - writes submission.csv

Kaggle notebook command:
  !python nppe2_strong_submission.py

If deadline is very close:
  set RUN_CV = False near the top, keep DEFAULT_MULTIPLIERS, then run.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "-1"
os.environ["MKL_NUM_THREADS"] = "-1"
os.environ["OPENBLAS_NUM_THREADS"] = "-1"

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight


# ------------------------- EDIT THESE ONLY IF NEEDED -------------------------

DATA_DIR = Path("nppe-2-t-2-26-ecg-heartbeat-arrhythmia-classification/nppe2_dataset")
OUT_PATH = Path("submission.csv")

# Strongest setting: True. If you have almost no time, set False.
RUN_CV = False

# 5 is best for trust. Use 3 if Kaggle CPU time is tight.
N_FOLDS = 5

# Final model seeds. More seeds = smoother predictions but slower.
FINAL_SEEDS = [42, 2026, 777]

# Used only when RUN_CV=False.
# These are conservative rare-class boosts for macro-F1; CV tuning is better.
DEFAULT_MULTIPLIERS = np.array([1.00, 1.20, 1.00, 1.60], dtype=np.float32)

# LightGBM rounds. CV will choose final rounds from early stopping.
MAX_ESTIMATORS = 2500
LEARNING_RATE = 0.035

# ---------------------------------------------------------------------------

SIG_COLS = [f"sig_{i}" for i in range(250)]
RR_COLS = ["pre_rr", "post_rr", "rr_ratio"]
N_CLASSES = 4


def log(s: str) -> None:
    print(s, flush=True)


def slope_feature(a: np.ndarray) -> np.ndarray:
    t = np.linspace(-0.5, 0.5, a.shape[1], dtype=np.float32)
    return (a @ t / np.sum(t * t)).astype(np.float32)


def add_stats(stats: list[np.ndarray], a: np.ndarray, prefix: str) -> None:
    del prefix
    stats.extend(
        [
            a.mean(1),
            a.std(1),
            a.min(1),
            a.max(1),
            np.median(a, axis=1),
            np.percentile(a, 5, axis=1),
            np.percentile(a, 10, axis=1),
            np.percentile(a, 25, axis=1),
            np.percentile(a, 75, axis=1),
            np.percentile(a, 90, axis=1),
            np.percentile(a, 95, axis=1),
            a.max(1) - a.min(1),
            slope_feature(a),
            np.mean(a > 0, axis=1),
        ]
    )


def make_features(df: pd.DataFrame) -> np.ndarray:
    sig = df[SIG_COLS].to_numpy(np.float32)
    rr = df[RR_COLS].to_numpy(np.float32)

    mean = sig.mean(1, keepdims=True)
    std = sig.std(1, keepdims=True) + 1e-6
    z = ((sig - mean) / std).astype(np.float32)

    d1 = np.diff(sig, axis=1).astype(np.float32)
    d2 = np.diff(d1, axis=1).astype(np.float32)

    stats: list[np.ndarray] = []
    for name, arr in [("sig", sig), ("z", z), ("d1", d1), ("d2", d2)]:
        add_stats(stats, arr, name)

    argmax = sig.argmax(1).astype(np.float32)
    argmin = sig.argmin(1).astype(np.float32)
    z_argmax = z.argmax(1).astype(np.float32)
    z_argmin = z.argmin(1).astype(np.float32)

    stats.extend(
        [
            argmax,
            argmin,
            argmax - argmin,
            z_argmax,
            z_argmin,
            z_argmax - z_argmin,
            np.mean(sig * sig, axis=1),
            np.mean(np.abs(sig), axis=1),
            np.mean(np.abs(d1), axis=1),
            np.mean(np.diff(np.signbit(sig), axis=1), axis=1),
        ]
    )

    pre = rr[:, 0]
    post = rr[:, 1]
    ratio = rr[:, 2]
    stats.extend(
        [
            pre - post,
            np.abs(pre - post),
            pre / (post + 1e-6),
            post / (pre + 1e-6),
            pre * post,
            ratio / (pre + 1e-6),
            ratio / (post + 1e-6),
            np.minimum(pre, post),
            np.maximum(pre, post),
        ]
    )

    # Local morphology: means/std/min/max over time chunks.
    for parts in (5, 10, 25):
        for chunk in np.array_split(sig, parts, axis=1):
            stats.extend([chunk.mean(1), chunk.std(1), chunk.min(1), chunk.max(1)])

    # Low-frequency spectral shape from normalized ECG.
    fft = np.abs(np.fft.rfft(z, axis=1))[:, 1:65].astype(np.float32)

    X = np.hstack([sig, z, rr, fft, np.vstack(stats).T.astype(np.float32)])
    return X.astype(np.float32)


def class_weights(y: np.ndarray) -> dict[int, float]:
    w = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y)
    return {i: float(w[i]) for i in range(N_CLASSES)}


def make_lgbm(seed: int, weights: dict[int, float], n_estimators: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=N_CLASSES,
        n_estimators=n_estimators,
        learning_rate=LEARNING_RATE,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=25,
        subsample=0.90,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.05,
        reg_lambda=2.0,
        max_bin=255,
        class_weight=weights,
        random_state=seed,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
    )


def tune_multipliers(y: np.ndarray, proba: np.ndarray) -> tuple[float, np.ndarray]:
    best_mult = np.ones(N_CLASSES, dtype=np.float32)
    best_score = f1_score(y, proba.argmax(1), average="macro")

    # Main grid: class 1 and 3 are rare, class 3 is extremely rare.
    grids = [
        np.linspace(0.85, 1.15, 7),
        np.linspace(0.80, 2.20, 15),
        np.linspace(0.85, 1.25, 9),
        np.linspace(0.80, 4.00, 17),
    ]
    for a in grids[0]:
        for b in grids[1]:
            for c in grids[2]:
                for d in grids[3]:
                    m = np.array([a, b, c, d], dtype=np.float32)
                    score = f1_score(y, (proba * m).argmax(1), average="macro")
                    if score > best_score:
                        best_score = score
                        best_mult = m

    # Fine grid around best.
    fine = [
        np.linspace(max(0.25, best_mult[i] * 0.85), best_mult[i] * 1.15, 11)
        for i in range(N_CLASSES)
    ]
    for a in fine[0]:
        for b in fine[1]:
            for c in fine[2]:
                for d in fine[3]:
                    m = np.array([a, b, c, d], dtype=np.float32)
                    score = f1_score(y, (proba * m).argmax(1), average="macro")
                    if score > best_score:
                        best_score = score
                        best_mult = m

    return best_score, best_mult


def run_cv(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof = np.zeros((len(y), N_CLASSES), dtype=np.float32)
    best_iters: list[int] = []

    for fold, (trn, val) in enumerate(skf.split(X, y), 1):
        log(f"\nFold {fold}/{N_FOLDS}")
        model = make_lgbm(1000 + fold, class_weights(y[trn]), MAX_ESTIMATORS)
        model.fit(
            X[trn],
            y[trn],
            eval_set=[(X[val], y[val])],
            eval_metric="multi_logloss",
            callbacks=[early_stopping(150), log_evaluation(100)],
        )
        p = model.predict_proba(X[val]).astype(np.float32)
        oof[val] = p
        pred = p.argmax(1)
        score = f1_score(y[val], pred, average="macro")
        best_iter = int(model.best_iteration_ or MAX_ESTIMATORS)
        best_iters.append(best_iter)
        log(f"fold_macro_f1_argmax={score:.6f} best_iter={best_iter}")
        del model
        gc.collect()

    raw = f1_score(y, oof.argmax(1), average="macro")
    tuned, mult = tune_multipliers(y, oof)
    tuned_pred = (oof * mult).argmax(1)

    log("\nOOF RESULTS")
    log(f"argmax_macro_f1={raw:.6f}")
    log(f"tuned_macro_f1={tuned:.6f}")
    log(f"multipliers={mult.tolist()}")
    log(classification_report(y, tuned_pred, digits=5))
    log(str(confusion_matrix(y, tuned_pred)))

    # Slightly above mean best iteration because final train sees more data.
    final_rounds = int(np.ceil(np.mean(best_iters) * 1.08))
    final_rounds = max(300, min(final_rounds, MAX_ESTIMATORS))
    log(f"final_rounds={final_rounds}")

    Path("cv_result.json").write_text(
        json.dumps(
            {
                "argmax_macro_f1": float(raw),
                "tuned_macro_f1": float(tuned),
                "multipliers": mult.tolist(),
                "best_iters": best_iters,
                "final_rounds": final_rounds,
            },
            indent=2,
        )
    )
    return mult, final_rounds


def main() -> None:
    log("Reading data")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["label"].to_numpy(np.int64)
    test_ids = test["id"].copy()
    log(f"train={train.shape} test={test.shape} labels={np.bincount(y).tolist()}")

    log("Building train features")
    X = make_features(train)
    log(f"X={X.shape}")
    log("Building test features")
    X_test = make_features(test)
    log(f"X_test={X_test.shape}")

    del train, test
    gc.collect()

    if RUN_CV:
        multipliers, final_rounds = run_cv(X, y)
    else:
        multipliers = DEFAULT_MULTIPLIERS
        final_rounds = 1200
        log(f"Skipping CV. multipliers={multipliers.tolist()} final_rounds={final_rounds}")

    test_proba = np.zeros((X_test.shape[0], N_CLASSES), dtype=np.float32)
    w = class_weights(y)

    for seed in FINAL_SEEDS:
        log(f"\nFinal full-data model seed={seed}, rounds={final_rounds}")
        model = make_lgbm(seed, w, final_rounds)
        model.fit(X, y, callbacks=[log_evaluation(200)])
        test_proba += model.predict_proba(X_test).astype(np.float32) / len(FINAL_SEEDS)
        del model
        gc.collect()

    pred = (test_proba * multipliers).argmax(1).astype(int)
    sub = pd.DataFrame({"id": test_ids, "label": pred})
    sub.to_csv(OUT_PATH, index=False)
    log(f"\nWrote {OUT_PATH}")
    log(f"submission label counts={sub['label'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
