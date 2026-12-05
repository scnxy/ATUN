"""PET attention-map alignment and volume-matched random control testing (Section 2.8 & Appendix H).

Implements:
- Extraction of cumulative attention map A_final on the standardized 91 x 109 x 91 (2 mm MNI) grid
- Strict within-brain-mask upper-tail percentile binarization (primary: 90th percentile / top 10%;
  sensitivity: 85th and 80th percentiles)
- Individual-level Dice similarity coefficient aggregated across cohort as mean +/- SD
- Volume-matched random binary control maps constrained to the identical brain mask
- Two-sided paired Wilcoxon signed-rank test comparing attention Dice vs. random-control Dice
"""

import argparse
import math
from typing import Dict, List, Sequence

import numpy as np

try:
    from scipy.stats import wilcoxon as _scipy_wilcoxon
except Exception:  # pragma: no cover
    _scipy_wilcoxon = None


def paired_wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray):
    """Two-sided paired Wilcoxon signed-rank test (uses SciPy if available, else pure-NumPy)."""
    if _scipy_wilcoxon is not None:
        return _scipy_wilcoxon(x, y, alternative="two-sided")
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    nz = diff[diff != 0.0]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_d[order[j]] == abs_d[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    stat = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (stat - mean_w) / sd_w if sd_w > 0 else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return stat, p_val


def binarize_upper_tail_in_mask(
    volume: np.ndarray, mask: np.ndarray, percentile: float = 90.0
) -> np.ndarray:
    """Binarize a 3D volume at an upper-tail percentile restricted to `mask`."""
    vol = np.asarray(volume, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if vol.shape != m.shape:
        raise ValueError(f"Shape mismatch: volume {vol.shape} vs mask {m.shape}")
    in_mask_vals = vol[m]
    if in_mask_vals.size == 0:
        raise ValueError("Brain mask contains zero voxels.")
    thr = np.percentile(in_mask_vals, percentile)
    return m & (vol >= thr)


def dice_coefficient(a: np.ndarray, b: np.ndarray) -> float:
    a_b = np.asarray(a, dtype=bool)
    b_b = np.asarray(b, dtype=bool)
    denom = int(a_b.sum() + b_b.sum())
    if denom == 0:
        return 0.0
    inter = int(np.logical_and(a_b, b_b).sum())
    return 2.0 * inter / denom


def volume_matched_random_mask(
    mask: np.ndarray, target_voxel_count: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample a binary map uniformly within `mask` matching `target_voxel_count` voxels."""
    m = np.asarray(mask, dtype=bool)
    valid_idx = np.flatnonzero(m)
    k = min(int(target_voxel_count), valid_idx.size)
    rand_map = np.zeros(m.size, dtype=bool)
    if k > 0:
        chosen = rng.choice(valid_idx, size=k, replace=False)
        rand_map[chosen] = True
    return rand_map.reshape(m.shape)


def evaluate_pet_hotspot_alignment(
    attention_maps: Sequence[np.ndarray],
    pet_suvr_maps: Sequence[np.ndarray],
    brain_mask: np.ndarray,
    percentiles: Sequence[float] = (90.0, 85.0, 80.0),
    lower_is_hot: bool = False,
    seed: int = 2026,
) -> Dict[float, Dict[str, float]]:
    """Evaluate individual-level Dice vs. volume-matched random controls across thresholds.

    Args:
        attention_maps: Sequence of [D, H, W] cumulative attention volumes A_final.
        pet_suvr_maps: Sequence of [D, H, W] coregistered PET SUVr volumes.
        brain_mask: Standardized [D, H, W] boolean brain mask.
        percentiles: Upper-tail percentile thresholds (90th primary; 85th, 80th sensitivity).
        lower_is_hot: Set True for hypometabolic FDG-PET where lower SUVr indicates pathology.
    """
    if len(attention_maps) != len(pet_suvr_maps):
        raise ValueError("attention_maps and pet_suvr_maps must have equal length.")
    rng = np.random.default_rng(seed)
    results: Dict[float, Dict[str, float]] = {}

    for pct in percentiles:
        att_dices: List[float] = []
        rnd_dices: List[float] = []
        for att, pet in zip(attention_maps, pet_suvr_maps):
            m_att = binarize_upper_tail_in_mask(att, brain_mask, percentile=pct)
            pet_signal = -np.asarray(pet, dtype=np.float64) if lower_is_hot else pet
            m_pet = binarize_upper_tail_in_mask(pet_signal, brain_mask, percentile=pct)
            m_rnd = volume_matched_random_mask(brain_mask, int(m_att.sum()), rng)

            att_dices.append(dice_coefficient(m_att, m_pet))
            rnd_dices.append(dice_coefficient(m_rnd, m_pet))

        att_arr = np.asarray(att_dices, dtype=np.float64)
        rnd_arr = np.asarray(rnd_dices, dtype=np.float64)
        stat, p_val = paired_wilcoxon_signed_rank(att_arr, rnd_arr)
        results[float(pct)] = {
            "n": float(len(att_arr)),
            "dice_mean": float(att_arr.mean()),
            "dice_sd": float(att_arr.std(ddof=1)) if len(att_arr) > 1 else 0.0,
            "random_dice_mean": float(rnd_arr.mean()),
            "random_dice_sd": float(rnd_arr.std(ddof=1)) if len(rnd_arr) > 1 else 0.0,
            "exceed_count": float(np.sum(att_arr > rnd_arr)),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(p_val),
        }
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PET attention-map hotspot Dice & random control test (Section 2.8)")
    parser.add_argument("--att-npz", type=str, required=True, help="NPZ containing `att` [N,91,109,91]")
    parser.add_argument("--pet-npz", type=str, required=True, help="NPZ containing `pet` [N,91,109,91]")
    parser.add_argument("--mask-npy", type=str, required=True, help="NPY boolean brain mask [91,109,91]")
    parser.add_argument("--lower-is-hot", action="store_true", help="Use lower tail for hypometabolic FDG-PET")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    atts = np.load(args.att_npz)["att"]
    pets = np.load(args.pet_npz)["pet"]
    mask = np.load(args.mask_npy).astype(bool)
    summary = evaluate_pet_hotspot_alignment(atts, pets, mask, lower_is_hot=args.lower_is_hot)
    for pct, stats_dict in summary.items():
        print(
            f"Threshold p{int(pct)}: Dice={stats_dict['dice_mean']:.3f} ± {stats_dict['dice_sd']:.3f} | "
            f"Random={stats_dict['random_dice_mean']:.3f} | "
            f"Exceed={int(stats_dict['exceed_count'])}/{int(stats_dict['n'])} | "
            f"Wilcoxon P={stats_dict['wilcoxon_p']:.3e}"
        )


if __name__ == "__main__":
    main()
