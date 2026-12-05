"""Real clinical FLAIR brain-age accuracy evaluation (Section 3.2, Table 4, Table A3).

Computes MAE, RMSE, Pearson's r, R^2, OLS slope, shrinkage ratio
(SD_pred / SD_age), and mean signed bias against chronological age, plus
out-of-fold linear age-bias correction (cBA; Beheshti et al., 2020;
de Lange and Cole, 2020) when fold assignments are provided.
"""

import argparse
import csv
import math
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple


def _ols_fit(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if sxx == 0.0:
        return 0.0, my
    slope = sum((v - mx) * (w - my) for v, w in zip(x, y)) / sxx
    intercept = my - slope * mx
    return slope, intercept


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den > 0 else float("nan")


def compute_regression_metrics(age: Sequence[float], pred: Sequence[float]) -> Dict[str, float]:
    """Compute MAE, RMSE, Pearson r, R^2, OLS slope, shrinkage ratio, and bias."""
    n = len(age)
    if n < 2:
        raise ValueError("Need at least 2 samples to compute regression metrics.")
    errs = [p - a for p, a in zip(pred, age)]
    mae = sum(abs(e) for e in errs) / n
    rmse = math.sqrt(sum(e * e for e in errs) / n)
    r = _pearson(age, pred)
    mean_age = st.mean(age)
    ss_tot = sum((a - mean_age) ** 2 for a in age)
    ss_res = sum(e * e for e in errs)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
    slope, _ = _ols_fit(age, pred)
    sd_age = st.stdev(age)
    sd_pred = st.stdev(pred)
    shrinkage = sd_pred / sd_age if sd_age > 0 else float("nan")
    bias = st.mean(errs)
    return {
        "n": float(n),
        "mae": mae,
        "rmse": rmse,
        "r": r,
        "r2": r2,
        "slope": slope,
        "shrinkage": shrinkage,
        "bias": bias,
    }


def apply_oof_cba(
    age: Sequence[float], pred: Sequence[float], folds: Sequence[int]
) -> List[float]:
    """Apply strictly out-of-fold linear age-bias correction (Beheshti et al., 2020).

    For each held-out fold f, fits pred = b * age + a on samples with fold != f,
    then calibrates fold f predictions via cBA = pred + (age - (b * age + a)).
    """
    unique_folds = sorted(set(folds))
    if len(unique_folds) < 2:
        raise ValueError("Need at least 2 folds for out-of-fold cBA calibration.")
    calibrated = [0.0] * len(pred)
    for f in unique_folds:
        tr_age = [a for a, fl in zip(age, folds) if fl != f]
        tr_pred = [p for p, fl in zip(pred, folds) if fl != f]
        b, a_int = _ols_fit(tr_age, tr_pred)
        for idx, fl in enumerate(folds):
            if fl == f:
                calibrated[idx] = pred[idx] + (age[idx] - (b * age[idx] + a_int))
    return calibrated


def load_columns(
    csv_path: str, age_col: str, pred_col: str, fold_col: Optional[str] = None
) -> Tuple[List[float], List[float], Optional[List[int]]]:
    ages: List[float] = []
    preds: List[float] = []
    folds: Optional[List[int]] = [] if fold_col else None
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                a = float(row[age_col])
                p = float(row[pred_col])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isnan(a) or math.isnan(p):
                continue
            ages.append(a)
            preds.append(p)
            if folds is not None and fold_col is not None:
                folds.append(int(float(row[fold_col])))
    return ages, preds, folds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate real-FLAIR brain-age accuracy (Table 4 & Table A3)")
    parser.add_argument("--csv", type=str, required=True, help="CSV with chronological age and predictions")
    parser.add_argument("--age-col", type=str, default="age")
    parser.add_argument("--pred-col", type=str, default="Pred_ATUNS")
    parser.add_argument("--fold-col", type=str, default="", help="Optional fold column for OOF cBA calibration")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fold_col = args.fold_col if args.fold_col else None
    ages, preds, folds = load_columns(args.csv, args.age_col, args.pred_col, fold_col=fold_col)
    m = compute_regression_metrics(ages, preds)
    print(f"Raw metrics (n={int(m['n'])}):")
    print(
        f"  MAE={m['mae']:.2f} | RMSE={m['rmse']:.2f} | r={m['r']:.3f} | "
        f"R2={m['r2']:.3f} | slope={m['slope']:.3f} | shrinkage={m['shrinkage']:.3f} | bias={m['bias']:+.2f}"
    )
    if folds is not None and len(set(folds)) >= 2:
        cba_preds = apply_oof_cba(ages, preds, folds)
        mc = compute_regression_metrics(ages, cba_preds)
        print("OOF cBA calibrated metrics:")
        print(
            f"  MAE={mc['mae']:.2f} | RMSE={mc['rmse']:.2f} | r={mc['r']:.3f} | "
            f"R2={mc['r2']:.3f} | slope={mc['slope']:.3f} | shrinkage={mc['shrinkage']:.3f} | bias={mc['bias']:+.2f}"
        )


if __name__ == "__main__":
    main()
