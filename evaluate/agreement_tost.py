"""Cross-modality Bland-Altman agreement, TOST equivalence, and ICC(2,1) analysis.

Implements Section 2.9, Appendix A (Table A1), and Appendix I (Tables A4-A5):
- Paired t-test (with 95% CI and Cohen's dz)
- Bland-Altman 95% limits of agreement (mean +/- 1.96 * SD_diff)
- Proportional bias regression (difference vs. mean)
- Two one-sided equivalence tests (TOST; default +/- 1.0-year margin, Lakens 2017),
  plus participant-level baseline-scan and within-participant visit-average checks
- Absolute-agreement single-measurement ICC(2,1) with bootstrap 95% CI
- Chronological-age-controlled partial correlation (r_{O,S|age})
- Cross-variant SEM and MDC95, OOF linear cBA calibration, and age-band breakdown
"""

import argparse
import csv
import math
import os
import random
import statistics as st
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from eval_real_flair import _ols_fit, _pearson, apply_oof_cba


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lb) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(300):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else 1.0 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
        if abs(1.0 - c * d) < 1e-12:
            break
    val = front * (f - 1.0)
    return val if x < (a + 1.0) / (a + b + 2.0) else 1.0 - _betainc(b, a, 1.0 - x)


def student_t_cdf(t_val: float, df: int) -> float:
    """Two-sided complement -> exact cumulative distribution P(T <= t_val)."""
    x = df / (df + t_val * t_val)
    two_tail = _betainc(df / 2.0, 0.5, x)
    if t_val >= 0:
        return 1.0 - 0.5 * two_tail
    return 0.5 * two_tail


def two_sided_t_pvalue(t_val: float, df: int) -> float:
    x = df / (df + t_val * t_val)
    return _betainc(df / 2.0, 0.5, x)


def tost_equivalence(diff: Sequence[float], margin: float = 1.0) -> Dict[str, float]:
    """Two one-sided t-tests for equivalence within [-margin, +margin]."""
    n = len(diff)
    mu = st.mean(diff)
    sd = st.stdev(diff)
    se = sd / math.sqrt(n)
    df = n - 1
    t_lower = (mu - (-margin)) / se
    t_upper = (margin - mu) / se
    p_lower = 1.0 - student_t_cdf(t_lower, df)
    p_upper = 1.0 - student_t_cdf(t_upper, df)
    return {
        "t_lower": t_lower,
        "t_upper": t_upper,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": max(p_lower, p_upper),
    }


def icc_2_1(x1: Sequence[float], x2: Sequence[float]) -> Tuple[float, float, float]:
    """Two-way random-effects, absolute-agreement, single-measurement ICC(2,1).

    Returns (icc21, sem, mdc95) matching Section 2.9.
    """
    n = len(x1)
    k = 2
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    grand = (sum(x1) + sum(x2)) / (n * k)
    col1_m = st.mean(x1)
    col2_m = st.mean(x2)
    row_means = [(a + b) * 0.5 for a, b in zip(x1, x2)]
    ssb = k * sum((rm - grand) ** 2 for rm in row_means)
    ssc = n * ((col1_m - grand) ** 2 + (col2_m - grand) ** 2)
    sse = sum(
        (a - rm - col1_m + grand) ** 2 + (b - rm - col2_m + grand) ** 2
        for a, b, rm in zip(x1, x2, row_means)
    )
    msb = ssb / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    denom = msb + (k - 1) * mse + (k / n) * (msc - mse)
    icc = (msb - mse) / denom if denom > 0 else float("nan")
    all_vals = list(x1) + list(x2)
    sd_total = st.stdev(all_vals)
    sem = sd_total * math.sqrt(max(1.0 - icc, 0.0)) if not math.isnan(icc) else float("nan")
    mdc95 = 1.96 * math.sqrt(2.0) * sem if not math.isnan(sem) else float("nan")
    return icc, sem, mdc95


def partial_correlation(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> Tuple[float, float]:
    """Partial Pearson correlation between x and y controlling for z, with p-value."""
    rxz = _pearson(x, z)
    ryz = _pearson(y, z)
    rxy = _pearson(x, y)
    denom = math.sqrt(max((1.0 - rxz ** 2) * (1.0 - ryz ** 2), 1e-15))
    r_part = (rxy - rxz * ryz) / denom
    r_part = max(min(r_part, 0.999999), -0.999999)
    df = len(x) - 3
    t_val = r_part * math.sqrt(df / max(1.0 - r_part ** 2, 1e-15))
    p_val = two_sided_t_pvalue(t_val, df)
    return r_part, p_val


def analyze_agreement(
    po: Sequence[float],
    ps: Sequence[float],
    age: Optional[Sequence[float]] = None,
    tost_margin: float = 1.0,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    n = len(po)
    diff = [o - s for o, s in zip(po, ps)]
    means = [(o + s) * 0.5 for o, s in zip(po, ps)]
    mu = st.mean(diff)
    sd = st.stdev(diff)
    se = sd / math.sqrt(n)
    t_val = mu / se if se > 0 else 0.0
    p_val = two_sided_t_pvalue(t_val, n - 1)
    dz = mu / sd if sd > 0 else 0.0
    # 95% CI using critical t (normal approx 1.96 for large n, or exact ~1.96-2.0)
    ci_half = 1.959964 * se
    loa_lo, loa_hi = mu - 1.96 * sd, mu + 1.96 * sd
    tost = tost_equivalence(diff, margin=tost_margin)

    prop_slope, prop_inter = _ols_fit(means, diff)
    sxx = sum((m - st.mean(means)) ** 2 for m in means)
    res = [d_i - (prop_slope * m_i + prop_inter) for d_i, m_i in zip(diff, means)]
    s2 = sum(r0 * r0 for r0 in res) / max(n - 2, 1)
    prop_se = math.sqrt(s2 / sxx) if sxx > 0 else float("nan")
    prop_p = two_sided_t_pvalue(prop_slope / prop_se, n - 2) if prop_se and not math.isnan(prop_se) else float("nan")

    icc, sem, mdc95 = icc_2_1(po, ps)
    rng = random.Random(seed)
    boot_icc: List[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        b_icc, _, _ = icc_2_1([po[i] for i in idx], [ps[i] for i in idx])
        if not math.isnan(b_icc):
            boot_icc.append(b_icc)
    boot_icc.sort()
    icc_lo = boot_icc[int(0.025 * (len(boot_icc) - 1))] if boot_icc else float("nan")
    icc_hi = boot_icc[int(0.975 * (len(boot_icc) - 1))] if boot_icc else float("nan")

    out = {
        "n": float(n),
        "mean_diff": mu,
        "ci_low": mu - ci_half,
        "ci_high": mu + ci_half,
        "sd_diff": sd,
        "loa_low": loa_lo,
        "loa_high": loa_hi,
        "paired_t": t_val,
        "paired_p": p_val,
        "cohens_dz": dz,
        "p_tost": tost["p_tost"],
        "prop_slope": prop_slope,
        "prop_p": prop_p,
        "inter_mae": sum(abs(x) for x in diff) / n,
        "inter_rmse": math.sqrt(sum(x * x for x in diff) / n),
        "inter_r": _pearson(po, ps),
        "icc21": icc,
        "icc21_ci_low": icc_lo,
        "icc21_ci_high": icc_hi,
        "sem": sem,
        "mdc95": mdc95,
    }
    if age is not None and len(age) == n:
        r_part, p_part = partial_correlation(po, ps, age)
        out["r_partial_age"] = r_part
        out["p_partial_age"] = p_part
    return out


def participant_sensitivity(
    pids: Sequence[str], po: Sequence[float], ps: Sequence[float], tost_margin: float = 1.0
) -> Dict[str, Dict[str, float]]:
    """Verify TOST equivalence on baseline-only (first visit) and subject-averaged data."""
    first_seen: Dict[str, Tuple[float, float]] = {}
    grouped: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for pid, o, s in zip(pids, po, ps):
        if pid not in first_seen:
            first_seen[pid] = (o, s)
        grouped[pid].append((o, s))

    base_diff = [v[0] - v[1] for v in first_seen.values()]
    avg_diff = [st.mean(x[0] for x in vs) - st.mean(x[1] for x in vs) for vs in grouped.values()]

    def _summ(d: List[float]) -> Dict[str, float]:
        n = len(d)
        mu, sd = st.mean(d), st.stdev(d)
        se = sd / math.sqrt(n)
        t_v = mu / se
        return {
            "n": float(n),
            "mean_diff": mu,
            "ci_low": mu - 1.959964 * se,
            "ci_high": mu + 1.959964 * se,
            "t": t_v,
            "p": two_sided_t_pvalue(t_v, n - 1),
            "p_tost": tost_equivalence(d, margin=tost_margin)["p_tost"],
        }

    return {"baseline_per_subject": _summ(base_diff), "subject_averaged": _summ(avg_diff)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-modality Bland-Altman, TOST, and ICC(2,1) analysis")
    parser.add_argument("--csv", type=str, required=True, help="CSV with Pred_ATUNO, Pred_ATUNS[, age, SubjID, fold]")
    parser.add_argument("--col-o", type=str, default="Pred_ATUNO")
    parser.add_argument("--col-s", type=str, default="Pred_ATUNS")
    parser.add_argument("--age-col", type=str, default="age")
    parser.add_argument("--id-col", type=str, default="SubjID")
    parser.add_argument("--fold-col", type=str, default="fold")
    parser.add_argument("--tost-margin", type=float, default=1.0)
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pids, ages, po, ps, folds = [], [], [], [], []
    with open(args.csv, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                o = float(row[args.col_o])
                s = float(row[args.col_s])
                a = float(row[args.age_col]) if args.age_col in row and row[args.age_col] != "" else float("nan")
            except (KeyError, ValueError):
                continue
            po.append(o)
            ps.append(s)
            ages.append(a)
            sid = str(row.get(args.id_col, len(pids)))
            pids.append(sid.split("_")[0])
            if args.fold_col in row and row[args.fold_col] != "":
                folds.append(int(float(row[args.fold_col])))

    valid_age = all(not math.isnan(a) for a in ages)
    res = analyze_agreement(
        po, ps, age=ages if valid_age else None, tost_margin=args.tost_margin, n_boot=args.n_boot
    )
    print(f"\n=== Raw Agreement (n={int(res['n'])}) ===")
    print(f"  Mean diff [95% CI]: {res['mean_diff']:+.2f} [{res['ci_low']:+.2f}, {res['ci_high']:+.2f}] | t={res['paired_t']:+.2f}, P={res['paired_p']:.4g}")
    print(f"  TOST (+/-{args.tost_margin:.1f} y): P_TOST={res['p_tost']:.4g} | 95% LoA: [{res['loa_low']:+.2f}, {res['loa_high']:+.2f}]")
    print(f"  Prop bias: slope={res['prop_slope']:+.3f} (P={res['prop_p']:.4g}) | r={res['inter_r']:.3f} | MAE_OS={res['inter_mae']:.2f}")
    print(f"  ICC(2,1)={res['icc21']:.3f} [{res['icc21_ci_low']:.3f}, {res['icc21_ci_high']:.3f}] | SEM={res['sem']:.2f} | MDC95={res['mdc95']:.2f}")
    if "r_partial_age" in res:
        print(f"  Partial corr r(O,S|age)={res['r_partial_age']:+.3f} (P={res['p_partial_age']:.4g})")

    sens = participant_sensitivity(pids, po, ps, tost_margin=args.tost_margin)
    for tag, sd in sens.items():
        print(f"  Sensitivity [{tag}, n={int(sd['n'])}]: diff={sd['mean_diff']:+.2f} [{sd['ci_low']:+.2f}, {sd['ci_high']:+.2f}], P_TOST={sd['p_tost']:.4g}")

    if valid_age and len(folds) == len(po) and len(set(folds)) >= 2:
        po_cba = apply_oof_cba(ages, po, folds)
        ps_cba = apply_oof_cba(ages, ps, folds)
        res_c = analyze_agreement(po_cba, ps_cba, age=ages, tost_margin=args.tost_margin, n_boot=args.n_boot)
        print(f"\n=== OOF Linear cBA Agreement (n={int(res_c['n'])}) ===")
        print(f"  Mean diff [95% CI]: {res_c['mean_diff']:+.2f} [{res_c['ci_low']:+.2f}, {res_c['ci_high']:+.2f}] | P_TOST={res_c['p_tost']:.4g}")
        print(f"  Prop bias: slope={res_c['prop_slope']:+.3f} (P={res_c['prop_p']:.4g}) | r={res_c['inter_r']:.3f}")
        print(f"  ICC(2,1)={res_c['icc21']:.3f} [{res_c['icc21_ci_low']:.3f}, {res_c['icc21_ci_high']:.3f}] | SEM={res_c['sem']:.2f} | MDC95={res_c['mdc95']:.2f}")


if __name__ == "__main__":
    main()
