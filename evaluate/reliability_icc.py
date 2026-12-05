"""Longitudinal test-retest reliability with bootstrap CIs, SEM, and MDC95.

Implements Section 2.9, Section 3.3, Appendix A (Table A2), and Appendix I (Table A6):
- Average-measures two-way random-effects ICC(2,k) with 1,000 participant-level
  bootstrap resamples (DS1-DS3 cohorts)
- Single-measurement two-way random-effects ICC(2,1) with 2,000 participant-level
  bootstrap resamples (two-visit CBPD healthy adults)
- SEM = SD * sqrt(1 - ICC) and MDC95 = 1.96 * sqrt(2) * SEM
"""

import argparse
import csv
import math
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np


def compute_icc_2_k(mat: np.ndarray) -> Tuple[float, float, float]:
    """Compute average-measures ICC(2,k), SEM, and MDC95 on an (n_subj, k_scans) matrix."""
    mat = np.asarray(mat, dtype=np.float64)
    n, k = mat.shape
    if n < 3 or k < 2:
        return float("nan"), float("nan"), float("nan")
    grand = mat.mean()
    row_m = mat.mean(axis=1)
    col_m = mat.mean(axis=0)
    msr = k * np.sum((row_m - grand) ** 2) / (n - 1)
    msc = n * np.sum((col_m - grand) ** 2) / (k - 1)
    res = mat - row_m[:, None] - col_m[None, :] + grand
    mse = np.sum(res ** 2) / ((n - 1) * (k - 1))
    denom = msr + (msc - mse) / n
    icc = float((msr - mse) / denom) if denom > 0 else float("nan")
    sd_total = float(np.std(mat, ddof=1))
    sem = sd_total * math.sqrt(max(1.0 - icc, 0.0)) if not math.isnan(icc) else float("nan")
    mdc95 = 1.96 * math.sqrt(2.0) * sem if not math.isnan(sem) else float("nan")
    return icc, sem, mdc95


def compute_icc_2_1(mat: np.ndarray) -> Tuple[float, float, float]:
    """Compute single-measurement ICC(2,1), SEM, and MDC95 on an (n_subj, k_scans) matrix."""
    mat = np.asarray(mat, dtype=np.float64)
    n, k = mat.shape
    if n < 3 or k < 2:
        return float("nan"), float("nan"), float("nan")
    grand = mat.mean()
    row_m = mat.mean(axis=1)
    col_m = mat.mean(axis=0)
    msr = k * np.sum((row_m - grand) ** 2) / (n - 1)
    msc = n * np.sum((col_m - grand) ** 2) / (k - 1)
    res = mat - row_m[:, None] - col_m[None, :] + grand
    mse = np.sum(res ** 2) / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + (k / n) * (msc - mse)
    icc = float((msr - mse) / denom) if denom > 0 else float("nan")
    sd_total = float(np.std(mat, ddof=1))
    sem = sd_total * math.sqrt(max(1.0 - icc, 0.0)) if not math.isnan(icc) else float("nan")
    mdc95 = 1.96 * math.sqrt(2.0) * sem if not math.isnan(sem) else float("nan")
    return icc, sem, mdc95


def bootstrap_reliability(
    mat: np.ndarray,
    mode: str = "icc2k",
    n_boot: int = 1000,
    seed: int = 20261106,
) -> Dict[str, float]:
    """Compute ICC, SEM, MDC95, and participant-level bootstrap 95% CI."""
    fn = compute_icc_2_k if mode == "icc2k" else compute_icc_2_1
    icc, sem, mdc95 = fn(mat)
    n = mat.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = fn(mat[idx])[0]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {
        "n_subjects": float(n),
        "k_scans": float(mat.shape[1]),
        "icc": icc,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "sem": sem,
        "mdc95": mdc95,
    }


def load_wide_matrix(csv_path: str, cols: Sequence[str]) -> np.ndarray:
    rows: List[List[float]] = []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                vals = [float(row[c]) for c in cols]
            except (KeyError, ValueError):
                continue
            if any(math.isnan(v) for v in vals):
                continue
            rows.append(vals)
    return np.asarray(rows, dtype=np.float64)


def load_long_matrix(csv_path: str, id_col: str, time_col: str, val_col: str) -> np.ndarray:
    by_subj: Dict[str, Dict[str, float]] = defaultdict(dict)
    timepoints = set()
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                sid = str(row[id_col])
                tp = str(row[time_col])
                val = float(row[val_col])
            except (KeyError, ValueError):
                continue
            if not math.isnan(val):
                by_subj[sid][tp] = val
                timepoints.add(tp)
    tps = sorted(timepoints)
    mat_rows = [[d[tp] for tp in tps] for d in by_subj.values() if all(tp in d for tp in tps)]
    return np.asarray(mat_rows, dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Longitudinal test-retest ICC, bootstrap 95% CI, SEM, and MDC95")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--mode", choices=["icc2k", "icc21"], default="icc2k")
    parser.add_argument("--cols", nargs="+", default=[], help="Wide-format scan columns (e.g., scan1 scan2)")
    parser.add_argument("--id-col", type=str, default="SampleID")
    parser.add_argument("--time-col", type=str, default="TimePoint")
    parser.add_argument("--val-col", type=str, default="Value")
    parser.add_argument("--n-boot", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cols:
        mat = load_wide_matrix(args.csv, args.cols)
    else:
        mat = load_long_matrix(args.csv, args.id_col, args.time_col, args.val_col)
    res = bootstrap_reliability(mat, mode=args.mode, n_boot=args.n_boot)
    print(
        f"{args.mode.upper()} (n={int(res['n_subjects'])}, k={int(res['k_scans'])}): "
        f"{res['icc']:.3f} [{res['ci_low']:.3f}, {res['ci_high']:.3f}] | "
        f"SEM={res['sem']:.2f} y | MDC95={res['mdc95']:.2f} y"
    )


if __name__ == "__main__":
    main()
