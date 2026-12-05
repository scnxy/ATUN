"""External CBPD healthy-control evaluation & cross-modality equivalence script.

Implements the exact protocol in Section 2.3, Section 2.6, Section 3.2, and Appendix I:
- Filters valid adult scans (non-missing age >= 18; n=284 adult scans from 143 unique
  healthy adults in CBPD).
- Evaluates ATUN-O strictly zero-shot on 3D T1w using frozen Stage-1 fold-1 weights.
- Evaluates ATUN-S on 3D FLAIR via participant-grouped five-fold out-of-fold (OOF)
  cross-validation: all longitudinal visits of any participant stay in one fold,
  supervised solely by chronological age (zero T1w/ATUN-O supervision), updating ONLY
  AttU_Net.Conv1 and AttU_Net.Conv2 from Stage-1 fold-1 ATUN-S weights.
- Outputs a paired prediction CSV compatible with evaluate/agreement_tost.py and
  evaluate/reliability_icc.py.
"""

import argparse
import csv
import math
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
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.atun import UNetWithTransformerEncoder, freeze_except_first_two_conv_layers


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_lmdb_volumes(lmdb_path: str, subject_ids: List[str]) -> torch.Tensor:
    """Load standardized (91, 109, 91) volumes and apply within-brain nonzero z-score."""
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    imgs = []
    with env.begin(write=False) as txn:
        for sid in subject_ids:
            raw = txn.get(str(sid).encode())
            if raw is None:
                raise KeyError(f"Missing key {sid!r} in {lmdb_path}")
            try:
                arr = pickle.loads(zlib.decompress(raw)).astype(np.float32)
            except Exception:
                arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(91, 109, 91)
            if arr.ndim == 3:
                arr = np.expand_dims(arr, 0)
            nz = arr != 0
            if nz.any():
                m = float(arr[nz].mean())
                s = float(arr[nz].std())
                arr[nz] = (arr[nz] - m) / (s + 1e-8)
            imgs.append(arr)
    env.close()
    return torch.from_numpy(np.stack(imgs))


def assign_participant_folds(meta_df: pd.DataFrame, pid_col: str = "pid", age_col: str = "age_num", k: int = 5) -> np.ndarray:
    """Serpentine age-ordered participant-grouped k-fold assignment (all visits stay together)."""
    pid_stats = meta_df.groupby(pid_col).agg(mean_age=(age_col, "mean")).reset_index()
    pid_stats["has_age"] = pid_stats["mean_age"].notna().astype(int)
    pid_stats = pid_stats.sort_values(["has_age", "mean_age", pid_col]).reset_index(drop=True)

    folds_pid: List[List[str]] = [[] for _ in range(k)]
    for idx, pid in enumerate(pid_stats[pid_col]):
        grp = idx // k
        fold = (idx % k) if (grp % 2 == 0) else (k - 1 - (idx % k))
        folds_pid[fold].append(pid)

    fold_of_scan = np.full(len(meta_df), -1, dtype=int)
    for fold in range(k):
        pset = set(folds_pid[fold])
        for i, pid in enumerate(meta_df[pid_col]):
            if pid in pset:
                fold_of_scan[i] = fold
    return fold_of_scan


def load_clean_state_dict(ckpt_path: str) -> Dict[str, torch.Tensor]:
    sd = torch.load(ckpt_path, map_location="cpu")
    for key in ("model_state_dict", "model", "state_dict"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    return {k.replace("module.", ""): v for k, v in sd.items()}


def gpu_augment(xb: torch.Tensor) -> torch.Tensor:
    b = xb.shape[0]
    out = xb.clone()
    flip_mask = torch.rand(b, device=xb.device) < 0.5
    if flip_mask.any():
        out[flip_mask] = torch.flip(out[flip_mask], dims=[2])
    sh = (random.randint(-2, 2), random.randint(-2, 2), random.randint(-2, 2))
    if sh != (0, 0, 0):
        out = torch.roll(out, shifts=sh, dims=(2, 3, 4))
    scales = torch.empty((b, 1, 1, 1, 1), device=xb.device).uniform_(0.93, 1.07)
    nz = (out != 0).to(out.dtype)
    noise = torch.randn_like(out) * 0.03 * nz
    return out * scales + noise


@torch.no_grad()
def predict_zeroshot_atun_o(x_t1w: torch.Tensor, atun_o_ckpt: str, device: torch.device, batch_size: int = 16) -> np.ndarray:
    model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1).to(device)
    model.load_state_dict(load_clean_state_dict(atun_o_ckpt), strict=True)
    model.eval()
    preds = []
    for i in range(0, len(x_t1w), batch_size):
        xb = x_t1w[i : i + batch_size].to(device)
        preds.append(model(xb).view(-1).float().cpu().numpy())
    return np.concatenate(preds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CBPD healthy-control 5-fold OOF FLAIR & zero-shot T1w evaluation")
    parser.add_argument("--meta-csv", type=str, required=True, help="Cleaned CBPD metadata CSV (Subject ID, age)")
    parser.add_argument("--flair-lmdb", type=str, required=True, help="CBPD 3D FLAIR LMDB")
    parser.add_argument("--t1w-lmdb", type=str, required=True, help="CBPD 3D T1w LMDB")
    parser.add_argument("--atun-s-init", type=str, required=True, help="Stage-1 fold-1 ATUN-S checkpoint")
    parser.add_argument("--atun-o-ckpt", type=str, required=True, help="Stage-1 fold-1 ATUN-O checkpoint")
    parser.add_argument("--out-csv", type=str, default="./cbpd_hc_pair_oof.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_df = pd.read_csv(args.meta_csv)
    id_col = "Subject ID" if "Subject ID" in meta_df.columns else "subjid"
    meta_df["pid"] = meta_df[id_col].astype(str).apply(lambda s: s.split("_")[0])
    meta_df["age_num"] = pd.to_numeric(meta_df["age"], errors="coerce")
    valid_adult = (~np.isnan(meta_df["age_num"].values)) & (meta_df["age_num"].values >= 18.0)

    sids = meta_df[id_col].astype(str).tolist()
    x_flair = load_lmdb_volumes(args.flair_lmdb, sids)
    x_t1w = load_lmdb_volumes(args.t1w_lmdb, sids)
    y_age = meta_df["age_num"].values.astype(np.float32)

    # Zero-shot ATUN-O on same-session 3D T1w
    pred_o = predict_zeroshot_atun_o(x_t1w, args.atun_o_ckpt, device, batch_size=args.batch_size)

    # Participant-grouped 5-fold OOF ATUN-S on 3D FLAIR (Conv1 + Conv2 only, chronological age only)
    fold_of_scan = assign_participant_folds(meta_df, pid_col="pid", age_col="age_num", k=5)
    base_sd = load_clean_state_dict(args.atun_s_init)
    oof_s = np.zeros(len(meta_df), dtype=np.float32)

    for fold in range(5):
        set_seed(args.seed + fold)
        te_idx = np.where(fold_of_scan == fold)[0]
        tr_idx = np.where((fold_of_scan != fold) & valid_adult)[0]

        tr_ages = y_age[tr_idx]
        bins = np.digitize(tr_ages, [23.0, 27.0, 33.0, 45.0])
        counts = np.bincount(bins, minlength=5)
        sample_w = np.array([1.0 / math.sqrt(max(counts[b], 1)) for b in bins], dtype=np.float64)
        sample_w /= sample_w.sum()

        model = UNetWithTransformerEncoder(32, 8, 6, 512, 0.1).to(device)
        model.load_state_dict(base_sd, strict=True)
        freeze_except_first_two_conv_layers(model)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=1e-2,
        )
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-6)
        n_steps = max(len(tr_idx) // args.batch_size, 1)

        for _ in range(args.epochs):
            model.train()
            chosen = np.random.choice(tr_idx, size=n_steps * args.batch_size, replace=True, p=sample_w)
            for i in range(0, len(chosen), args.batch_size):
                b_idx = chosen[i : i + args.batch_size]
                xb = gpu_augment(x_flair[b_idx].to(device))
                ya = torch.from_numpy(y_age[b_idx]).to(device)
                opt.zero_grad(set_to_none=True)
                pr = model(xb).view(-1)
                loss = F.mse_loss(pr, ya)
                loss.backward()
                opt.step()
            sch.step()

        model.eval()
        preds_f = []
        with torch.no_grad():
            for i in range(0, len(te_idx), args.batch_size):
                xb = x_flair[te_idx[i : i + args.batch_size]].to(device)
                p1 = model(xb).view(-1).float()
                p2 = model(torch.flip(xb, dims=[2])).view(-1).float()
                preds_f.append(((p1 + p2) * 0.5).cpu().numpy())
        oof_s[te_idx] = np.concatenate(preds_f)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["SubjID", "pid", "age", "Pred_ATUNO", "Pred_ATUNS", "fold"])
        for i in range(len(meta_df)):
            if not valid_adult[i]:
                continue
            writer.writerow([
                meta_df[id_col].iloc[i],
                meta_df["pid"].iloc[i],
                f"{y_age[i]:.1f}",
                f"{pred_o[i]:.6f}",
                f"{oof_s[i]:.6f}",
                int(fold_of_scan[i]),
            ])
    print(f"Saved CBPD adult paired predictions (n={int(valid_adult.sum())}) to {args.out_csv}")


if __name__ == "__main__":
    main()
