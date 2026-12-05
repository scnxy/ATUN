"""Exploratory downstream clinical classification pipeline (Section 2.7 & Table 5).

Protocol matching Section 2.7 verbatim:
- The brain-age backbone (ATUN-S or ATUN-O, including fine-tuned Conv1/Conv2 and
  BatchNorm statistics) remains completely frozen in eval() mode.
- Extracts exclusively the 20,480-dimensional penultimate encoded image feature
  vector (WITHOUT scalar predicted brain age or brain-age gap).
- Trains a regularized two-layer MLP head (FrozenFeatureMLPClassifier) with
  dropout, weight decay, class-weighted cross-entropy via AdamW, and early
  stopping on an inner validation split inside participant-level stratified 5-fold CV.
- Selects the operating decision threshold by maximizing Youden's J on the inner
  validation split of each outer training fold and applies it unchanged to the
  outer test fold.
- Supports --demographic-only for the age + sex control classifier (Table 5 & Appendix G).
"""

import argparse
import os
import pickle
import random
import sys
import zlib
from typing import Dict, List, Tuple

import lmdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.atun import (
    DemographicMLPClassifier,
    FrozenFeatureMLPClassifier,
    UNetWithTransformerEncoder,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select operating threshold maximizing Youden's J = sensitivity + specificity - 1."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "sen": float(sen),
        "spe": float(spe),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


@torch.no_grad()
def extract_frozen_20480_features(
    lmdb_path: str,
    subject_ids: List[str],
    modality_suffix: str,
    ckpt_path: str,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Extract 20,480-D penultimate encoder features from frozen ATUN backbone."""
    backbone = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    backbone.load_state_dict(sd, strict=True)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    vols = []
    with env.begin(write=False) as txn:
        for sid in subject_ids:
            raw = None
            for key in (f"{sid}{modality_suffix}", f"{sid}_{modality_suffix}", sid):
                raw = txn.get(key.encode())
                if raw is not None:
                    break
            if raw is None:
                raise KeyError(f"Missing LMDB entry for subject {sid!r}")
            try:
                arr = pickle.loads(zlib.decompress(raw)).astype(np.float32)
            except Exception:
                arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(91, 109, 91)
            if arr.ndim == 3:
                arr = np.expand_dims(arr, 0)
            nz = arr != 0
            if nz.any():
                arr[nz] = (arr[nz] - arr[nz].mean()) / (arr[nz].std() + 1e-8)
            vols.append(arr)
    env.close()

    x_all = torch.from_numpy(np.stack(vols))
    feats = []
    for i in range(0, len(x_all), batch_size):
        xb = x_all[i : i + batch_size].to(device)
        feats.append(backbone.extract_features(xb).cpu().numpy())
    return np.concatenate(feats, axis=0)


def train_one_fold(
    x_train_full: np.ndarray,
    y_train_full: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    demographic_only: bool,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    set_seed(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=args.inner_val_ratio, random_state=seed)
    tr_sub, va_sub = next(sss.split(x_train_full, y_train_full))

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_train_full[tr_sub]).astype(np.float32)
    x_va = scaler.transform(x_train_full[va_sub]).astype(np.float32)
    x_te = scaler.transform(x_test).astype(np.float32)
    y_tr, y_va = y_train_full[tr_sub], y_train_full[va_sub]

    n_pos = max(float(np.sum(y_tr == 1)), 1.0)
    n_neg = max(float(np.sum(y_tr == 0)), 1.0)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    head: nn.Module = (
        DemographicMLPClassifier(in_features=x_tr.shape[1], hidden_dim=32, dropout=0.2)
        if demographic_only
        else FrozenFeatureMLPClassifier(
            in_features=x_tr.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout
        )
    ).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=args.batch_size,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = None
    best_thr = 0.5
    patience_ctr = 0

    x_va_t = torch.from_numpy(x_va).to(device)
    y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(device)

    for _ in range(args.epochs):
        head.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(head(bx).view(-1), by)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            va_logits = head(x_va_t).view(-1)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_prob = torch.sigmoid(va_logits).cpu().numpy()

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            best_thr = youden_threshold(y_va, va_prob)
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                break

    if best_state is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        te_prob = torch.sigmoid(head(torch.from_numpy(x_te).to(device)).view(-1)).cpu().numpy()
    return compute_binary_metrics(y_test, te_prob, best_thr)


def run_cv(
    df: pd.DataFrame,
    pos_label: str,
    neg_label: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Tuple[float, float]]:
    sub = df[df["diagnosis"].isin([pos_label, neg_label])].reset_index(drop=True)
    y = (sub["diagnosis"].values == pos_label).astype(int)

    if args.demographic_only:
        sex_num = pd.to_numeric(sub["sex"], errors="coerce")
        if sex_num.isna().any():
            sex_num = sub["sex"].astype(str).str.lower().map({"f": 0.0, "female": 0.0, "m": 1.0, "male": 1.0}).fillna(0.0)
        x_all = np.column_stack([pd.to_numeric(sub["age"], errors="raise").values, sex_num.values]).astype(np.float32)
    else:
        x_all = extract_frozen_20480_features(
            args.lmdb_path,
            sub["subjid"].astype(str).tolist(),
            args.modality_suffix,
            args.ckpt_path,
            device=device,
            batch_size=args.batch_size,
        )

    if "pid" in sub.columns:
        splitter = StratifiedGroupKFold(n_splits=5)
        splits = splitter.split(x_all, y, groups=sub["pid"].values)
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        splits = splitter.split(x_all, y)

    fold_metrics: List[Dict[str, float]] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        res = train_one_fold(
            x_all[tr_idx],
            y[tr_idx],
            x_all[te_idx],
            y[te_idx],
            demographic_only=args.demographic_only,
            args=args,
            device=device,
            seed=args.seed + fold_idx,
        )
        fold_metrics.append(res)

    summary = {}
    for k in ("acc", "auc", "sen", "spe", "f1"):
        vals = [m[k] for m in fold_metrics]
        summary[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Downstream classification on frozen 20,480-D ATUN features (Section 2.7)")
    parser.add_argument("--meta-csv", type=str, required=True, help="CSV with columns: subjid, diagnosis[, pid, age, sex]")
    parser.add_argument("--pos-label", type=str, required=True, help="Positive class label (e.g., AD, MDD)")
    parser.add_argument("--neg-label", type=str, required=True, help="Negative class label (e.g., HC, MCI, DEP)")
    parser.add_argument("--lmdb-path", type=str, default="", help="LMDB path (not required if --demographic-only)")
    parser.add_argument("--modality-suffix", type=str, default="", help="LMDB key suffix (e.g., T1, FLAIR)")
    parser.add_argument("--ckpt-path", type=str, default="", help="Frozen ATUN checkpoint path")
    parser.add_argument("--demographic-only", action="store_true", help="Run age + sex baseline MLP instead of imaging features")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--inner-val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.demographic_only and (not args.lmdb_path or not args.ckpt_path):
        raise ValueError("--lmdb-path and --ckpt-path are required unless --demographic-only is set.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.meta_csv)
    summary = run_cv(df, args.pos_label, args.neg_label, args, device)
    mode = "Demographic-only (age+sex)" if args.demographic_only else "Frozen 20,480-D ATUN features"
    print(f"\n=== {args.pos_label} vs. {args.neg_label} [{mode}] ===")
    for k, (mean_v, std_v) in summary.items():
        print(f"  {k.upper():4s}: {mean_v:.3f} ± {std_v:.3f}")


if __name__ == "__main__":
    main()
