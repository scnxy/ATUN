# ATUN: Attention-gate and Transformer U-Net for Brain-Age Estimation from Routine Clinical MRI

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **"Bridging the Lab-to-Clinic Gap: Simulation-guided Adaptation of Deep Learning for Brain-age Estimation from Routine Clinical MRI"** (*Computer Methods and Programs in Biomedicine*).

**Authors:** Jiaxiang Cao\*, Ke Liu\*, Hu Wang, Aihong Yu, Gang Wang, Lihong Qiao, Baobin Li†, and Zhi Yang†, for the Alzheimer's Disease Neuroimaging Initiative  
*\*Equal contribution · †Corresponding authors: Baobin Li (`libb@ucas.ac.cn`), Zhi Yang (`yangz@mail.ccmu.edu.cn`)*

---

## Overview

Deep learning brain-age models trained on 1 mm isotropic T1-weighted (T1w) research MRI scans typically degrade on routine clinical acquisitions due to thicker 2D slices (e.g., 4.0–5.0 mm) and contrast differences (e.g., T2-FLAIR and T1 dark-fluid TIRM). **ATUN** addresses this gap by combining:

1. **Five-level 3D Attention U-Net Backbone with Skip-Connection Attention Gates (AG):** Generates native voxel-wise spatial attention tensors $\alpha^{(k)}$ across five spatial scales, summed into a cumulative attention map $A_{\text{final}}$ (Eq. 1) without post-hoc saliency heuristics.
2. **Transformer-based Age Prediction Block (APB):** Pools and projects multi-scale encoder/decoder representations into a sequence processed by a 6-layer Transformer encoder, yielding a **20,480-dimensional penultimate representation** prior to linear age regression.
3. **Simulation-Guided Adaptation (`ATUN-S`) & Lightweight Cross-Modality Fine-Tuning:** Pre-trained on 4:1 axial slice-averaged T1w scans (`n = 10,748`, ages 5.1–97.0 years) to approximate 4.0–5.0 mm partial-volume effects, then adapted to clinical T2-FLAIR by updating **only the first two convolutional blocks (`Conv1`, `Conv2`)** while keeping all deeper encoder, decoder, attention-gate, and APB weights frozen.

---

## Architecture & Study Design

### ATUN Framework (Figure 3)

<p align="center">
  <img src="figures/neuroimageNet.png" width="90%" alt="ATUN Architecture">
</p>

### Subject-Level Data Allocation (Figure 2)

<p align="center">
  <img src="figures/Fig_data_allocation_nature.png" width="92%" alt="Subject-level Data Allocation">
</p>

- **Stage 1 (Normative Development, `n = 10,748`):** Lifespan healthy corpus (ages 5.1–97.0 years, mean 35.4 years; ABIDE I/II, ADHD-200, CORR, FCP, IXI, ACPI, OASIS-3, BGSP, NKI-RS, HBN), evaluated via participant-level 5-fold cross-validation (`~2,150` participants/fold). All hyperparameters were selected exclusively on Stage 1; downstream evaluations use frozen Stage-1 fold-1 weights without full-corpus refitting.
- **Stage 2 (Lightweight Cross-Modality Fine-Tuning, `n = 154` HC):** Confined strictly to healthy calibration subsets (`38` ADNI-1 HC via 1:1 split; `116` LEMON 3D SPACE FLAIR participants), updating only `AttU_Net.Conv1` and `AttU_Net.Conv2`.
- **Stage 3 (Held-Out & External Evaluation, zero overlap with Stage 2):** Real-FLAIR age accuracy on held-out ADNI-1 HC (`n = 38`) and LEMON 2D FLAIR (`n = 110`); exploratory classification on non-fine-tuning ADNI-1 participants (`n = 223`: 38 HC, 135 MCI, 50 AD) and the in-house T1 dark-fluid TIRM cohort (`n = 250`: 125 recurrent MDD, 125 DEP; Beijing Anding Hospital IRB No. 2025-51); test–retest repeatability on DS1–DS3 (`197` subjects, `453` scans); PET alignment on ADNI-2 (`n = 98` cognitively unimpaired); and independent external paired 3D T1w/3D FLAIR healthy-control validation on **CBPD** (`n = 284` adult scans from `143` unique healthy adults, aged 18–61 years).

<p align="center">
  <img src="figures/dataset_overview_final.png" width="85%" alt="Healthy Training Corpus Age Distribution">
</p>

---

## Key Quantitative Results (Matching Manuscript Tables 2–5 & Appendices)

### 1. Stage-1 Benchmark & Component/Depth Ablations (`n = 10,748`, 5-Fold CV; Tables 2–3)

| Model / Variant | Input | MAE (years) | MSE | $r$ | $R^2$ | FLOPs (G) | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 3D-ResNet18 | 1 mm T1w | $3.369 \pm 0.056$ | $27.971 \pm 1.236$ | $0.972 \pm 0.004$ | $0.918 \pm 0.023$ | 15.54 | 28.01 |
| Vision Transformer | 1 mm T1w | $3.524 \pm 0.092$ | $27.368 \pm 1.879$ | $0.977 \pm 0.002$ | $0.948 \pm 0.004$ | 15.09 | 29.41 |
| SFCN | 1 mm T1w | $2.832 \pm 0.193$ | $18.014 \pm 2.558$ | $0.986 \pm 0.001$ | $0.966 \pm 0.004$ | 11.53 | 2.96 |
| DACNN | 1 mm T1w | $3.068 \pm 0.089$ | $22.981 \pm 2.218$ | $0.979 \pm 0.001$ | $0.941 \pm 0.003$ | 103.32 | 16.82 |
| GLT | 1 mm T1w | $3.004 \pm 0.077$ | $22.071 \pm 1.420$ | $0.982 \pm 0.001$ | $0.958 \pm 0.002$ | 4.47 | 20.45 |
| 3D-MaxViT-Tiny | 1 mm T1w | $2.790 \pm 0.085$ | $19.200 \pm 1.905$ | $0.984 \pm 0.002$ | $0.963 \pm 0.004$ | 82.00 | 31.00 |
| SQET | 1 mm T1w | $2.536 \pm 0.082$ | $17.407 \pm 1.487$ | $0.987 \pm 0.001$ | $0.968 \pm 0.003$ | 44.21 | 17.40 |
| **ATUN-O (Full, depth 5)** | 1 mm T1w | **$2.501 \pm 0.020$** | **$15.240 \pm 0.844$** | **$0.987 \pm 0.0006$** | **$0.974 \pm 0.0012$** | 52.05 | 5.63 |
| **ATUN-S (Simulated thick-slice)** | 4:1 axial T1w | $2.633 \pm 0.031$ | $16.703 \pm 0.498$ | $0.986 \pm 0.0003$ | $0.971 \pm 0.0005$ | 52.05 | 5.63 |
| *Ablation:* Baseline U-Net (no AG/APB) | 1 mm T1w | $2.756 \pm 0.081$ | $17.020 \pm 1.121$ | — | — | 14.93 | 5.42 |
| *Ablation:* AG only (`ATUN-NoAPB`) | 1 mm T1w | $2.716 \pm 0.041$ | $16.874 \pm 1.030$ | — | — | 31.62 | 5.50 |
| *Ablation:* APB only | 1 mm T1w | $2.660 \pm 0.041$ | $16.574 \pm 1.080$ | — | — | 50.65 | 5.58 |
| *Ablation:* Full ATUN, depth 3 / 4 | 1 mm T1w | $2.632 \pm 0.095$ / $2.620 \pm 0.076$ | $16.530 \pm 1.398$ / $16.162 \pm 0.793$ | — | — | 21.91 / 31.46 | 5.48 / 5.58 |

### 2. Accuracy on Real Clinical FLAIR & Cross-Modality Equivalence (Table 4 & Appendix I)

| Cohort & Protocol | $n$ | Adapted `ATUN-S` MAE / RMSE / $r$ / $R^2$ / Bias | Unadapted `ATUN-O` Reference MAE / RMSE / $r$ / $R^2$ / Bias |
| :--- | :---: | :---: | :---: |
| ADNI-1 held-out (2D FLAIR, 5.0 mm) | 38 | **3.86** / 4.71 / 0.620 / 0.339 / $-0.72$ | 4.16 / 5.30 / 0.434 / 0.163 / $-0.40$ |
| LEMON (2D FLAIR, 4.0 mm; 5-y age bins) | 110 | **3.93** / 5.46 / 0.970 / 0.936 / $+0.52$ | 4.92 / 6.33 / 0.963 / 0.914 / $+1.35$ |
| CBPD HC (3D FLAIR, 5-fold OOF; `ATUN-O` on 3D T1w) | 284 | **3.08** / **4.57** / **0.822** / **0.675** / **$+0.05$** | 3.51 / 5.04 / 0.779 / 0.606 / $-0.28$ |

- **CBPD Cross-Modality Agreement & TOST Equivalence (`n = 284` paired scans from 143 adults; Tables A1 & A4):**
  - *Raw predictions:* Mean paired difference (`ATUN-O - ATUN-S`) = $-0.33$ y (95% CI $-0.80$ to $+0.14$), statistically equivalent within $\pm 1.0$ y ($P_{\mathrm{TOST}} = 0.0029$; confirmed at baseline [$n=143$, $P_{\mathrm{TOST}} = 0.0103$] and visit-average [$n=143$, $P_{\mathrm{TOST}} = 0.0246$]), 95% LoA $-8.29$ to $+7.63$ y, $\mathrm{ICC}(2,1) = 0.704$ [95% CI 0.533, 0.805].
  - *Out-of-fold linear age-bias corrected (cBA):* MAE improves to 2.42 y (`ATUN-S`, $r=0.916$) and 2.30 y (`ATUN-O`, $r=0.922$); mean paired difference $+0.03$ y ($P_{\mathrm{TOST}} = 5.5\times10^{-5}$), proportional bias eliminated ($P=0.64$), and individual-level $\mathrm{ICC}(2,1) = \mathbf{0.881}$ [95% CI 0.813, 0.920]. Because cross-variant LoA remain wider than single-modality longitudinal $\mathrm{MDC}_{95}$ (2.66–3.52 y), maintaining a consistent acquisition modality remains preferable for subtle individual longitudinal monitoring.

<p align="center">
  <img src="figures/BrainAge_Final_Consistency.png" width="85%" alt="Paired ATUN-O vs ATUN-S Comparisons">
</p>

### 3. Longitudinal Test–Retest Reliability (Figure 5 & Tables A2, A6)

<p align="center">
  <img src="figures/ICC.png" width="75%" alt="Test-Retest Reliability">
</p>

- **DS1–DS3 (`ICC(2,k)`, 197 subjects / 453 scans):** `ATUN-S` achieved $\mathrm{ICC}(2,k) = 0.909\text{–}0.991$ ($\mathrm{SEM} = 0.36\text{–}1.26$ y; $\mathrm{MDC}_{95} = 1.00\text{–}3.50$ y) vs. `ATUN-O` $0.752\text{–}0.981$ ($\mathrm{MDC}_{95} = 2.45\text{–}5.81$ y).
- **CBPD Two-Visit Adults (`ICC(2,1)`, `n = 43`):** `ATUN-S` on 3D FLAIR achieved $\mathrm{ICC}(2,1) = 0.926$ [0.816, 0.970] ($\mathrm{SEM} = 1.27$, $\mathrm{MDC}_{95} = 3.52$ y) vs. `ATUN-O` on 3D T1w $0.911$ [0.811, 0.944] ($\mathrm{SEM} = 0.96$, $\mathrm{MDC}_{95} = 2.66$ y).

### 4. PET Spatial Correspondence & APB Ablation (Figure 6 & Appendix H)

<p align="center">
  <img src="figures/pet.png" width="88%" alt="PET Alignment and APB Ablation">
</p>

Across all `n = 98` cognitively unimpaired ADNI-2 participants (`n = 23` with paired FLAIR), mature 90th-percentile attention hotspots achieved individual-level Dice $0.427 \pm 0.073$ against A$\beta$-PET (0.360 at 85th; 0.274 at 80th), exceeding volume-matched brain-masked random controls in all 98 participants ($P < 0.001$, Wilcoxon signed-rank test). Across 40 epochs under matched visualization thresholds, foreground Dice converged for `ATUN-O` ($0.517 \to 0.698$, peak 0.715) and `ATUN-S` ($0.463 \to 0.688$, peak 0.699), whereas ablating APB (`ATUN-NoAPB`) stalled at 0.603.

### 5. Exploratory Downstream Clinical Classification (Frozen 20,480-D Features; Table 5)

| Task (Cohort) | Modality | ACC | AUC | SEN | SPE | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AD vs. HC (`n = 88`, ADNI-1 held-out) | FLAIR / T1w | $0.881 \pm 0.034$ / **$0.905 \pm 0.054$** | $0.904 \pm 0.060$ / **$0.941 \pm 0.039$** | $0.820 \pm 0.075$ / **$0.920 \pm 0.117$** | **$0.922 \pm 0.048$** / $0.895 \pm 0.099$ | $0.845 \pm 0.046$ / **$0.885 \pm 0.065$** |
| AD vs. MCI (`n = 185`, ADNI-1 held-out) | FLAIR / T1w | $0.805 \pm 0.040$ / **$0.843 \pm 0.011$** | $0.819 \pm 0.031$ / **$0.857 \pm 0.029$** | $0.680 \pm 0.117$ / **$0.720 \pm 0.147$** | $0.852 \pm 0.074$ / **$0.889 \pm 0.062$** | $0.653 \pm 0.060$ / **$0.708 \pm 0.037$** |
| HC vs. MCI (`n = 173`, ADNI-1 held-out) | FLAIR / T1w | **$0.744 \pm 0.038$** / $0.739 \pm 0.046$ | $0.735 \pm 0.046$ / **$0.742 \pm 0.080$** | $0.763 \pm 0.081$ / **$0.800 \pm 0.085$** | **$0.714 \pm 0.156$** / $0.632 \pm 0.137$ | $0.792 \pm 0.032$ / **$0.796 \pm 0.040$** |
| MDD vs. DEP (`n = 250`, In-house) | T1 dark-fluid TIRM | $0.661 \pm 0.090$ | $0.727 \pm 0.030$ | $0.609 \pm 0.312$ | $0.712 \pm 0.161$ | $0.598 \pm 0.236$ |

*Note:* Demographic-only MLP control (chronological age + sex alone) on MDD vs. DEP yielded `AUC = 0.554`. These exploratory results support further retrospective investigation; broader external, multi-scanner, and prospective validation is required before clinical deployment.

---

## Repository Structure

```
ATUN/
├── models/
│   ├── atun.py                      # AttU_Net, UNetWithTransformerEncoder (extract_features,
│   │                                # compute_cumulative_attention, freeze_except_first_two_conv_layers),
│   │                                # FrozenFeatureMLPClassifier, DemographicMLPClassifier
│   ├── ablations.py                 # BaselineUNet, ATUN_NoAPB (AG-only), ATUN_APBOnly, ATUNConfigurable (depth 3/4/5)
│   ├── maxvit3d.py                  # MaxViT3DTiny 3D hybrid attention benchmark baseline (Table 2)
│   └── datasets.py                  # LMDB datasets, 4:1 axial downsampling (downsample_4x_3d), ClinicalMRIDataset
├── train/
│   ├── pretrain_5fold.py            # Stage-1 5-fold CV pretraining & Table 2/3 ablation runner
│   ├── finetune_flair_adni.py       # Stage-2 2-layer FLAIR fine-tuning on ADNI-1 HC (38/38 split)
│   ├── finetune_flair_lemon.py      # Stage-2 2-layer FLAIR fine-tuning on LEMON (3D->2D FLAIR)
│   ├── finetune_cbpd_5fold.py       # External CBPD 5-fold OOF 3D FLAIR + zero-shot T1w evaluation
│   ├── classify_downstream.py       # Section 2.7 frozen 20,480-D MLP + Youden's J + --demographic-only
│   ├── classify_mdd.py              # MDD vs. DEP (T1 dark-fluid TIRM) wrapper for classify_downstream.py
│   ├── finetune_sag_adni.py         # T1w sagittal fine-tuning reference
│   └── finetune_sag_lemon.py        # T1w LEMON fine-tuning reference
├── evaluate/
│   ├── eval_real_flair.py           # MAE, RMSE, r, R^2, shrinkage, bias & OOF linear cBA (Table 4 / A3)
│   ├── agreement_tost.py            # Paired t, Bland-Altman LoA, TOST (+/-1.0 y), ICC(2,1) & partial r (A1 / A4-A5)
│   ├── reliability_icc.py           # ICC(2,k) / ICC(2,1) with bootstrap 95% CIs, SEM, MDC95 (A2 / A6)
│   ├── pet_alignment.py             # A_final PET hotspot Dice (p90/p85/p80), random controls, Wilcoxon test (App. H)
│   ├── predict_icc.py               # Legacy ICC inference helper
│   ├── compute_icc.py               # Legacy Pingouin ICC helper
│   └── compare_icc.py               # Legacy ICC plotting comparison
├── visualize/                       # Attention-map & PET overlap visualization scripts
├── figures/                         # Final manuscript Figures 1-6
├── requirements.txt
└── LICENSE
```

---

## Preprocessing & Usage

### Preprocessing
All T1w and FLAIR scans were preprocessed with **sMRIPrep** (N4ITK bias correction, ANTs skull-stripping with the `OASIS30ANTs` template) and nonlinearly normalized to **MNI152 (ICBM 2009c asymmetric)** space at $91 \times 109 \times 91$ (2 mm isotropic resolution).

### Installation

```bash
git clone https://github.com/scnxy/ATUN.git
cd ATUN
pip install -r requirements.txt
```

### Quick Commands

```bash
# 1. Stage-1 5-fold pretraining (ATUN-S, ATUN-O, Table 2/3 baselines & ablations)
python train/pretrain_5fold.py --variant atun_s --lmdb-path /path/to/hc_lmdb --split-dir /path/to/splits
python train/pretrain_5fold.py --variant maxvit3d --lmdb-path /path/to/hc_lmdb --split-dir /path/to/splits
python train/pretrain_5fold.py --variant ag_only --lmdb-path /path/to/hc_lmdb --split-dir /path/to/splits

# 2. Stage-2 lightweight 2-layer cross-modality fine-tuning (Conv1 + Conv2 only)
python train/finetune_flair_adni.py --train-csv adni_hc_train38.csv --test-csv adni_hc_test38.csv \
    --lmdb-path /path/to/adni_flair_lmdb --pretrained-weights checkpoint_atun_s_fold1.pth
python train/finetune_flair_lemon.py --train-csv lemon_3d116.csv --test-csv lemon_2d110.csv \
    --lmdb-path /path/to/lemon_flair_lmdb --pretrained-weights checkpoint_atun_s_fold1.pth

# 3. External CBPD healthy-control 5-fold OOF FLAIR + zero-shot T1w evaluation
python train/finetune_cbpd_5fold.py --meta-csv cbpd_meta.csv --flair-lmdb /path/to/cbpd_flair \
    --t1w-lmdb /path/to/cbpd_t1w --atun-s-init checkpoint_atun_s_fold1.pth --atun-o-ckpt checkpoint_atun_o_fold1.pth

# 4. Statistical & biological validation (Tables 4, A1-A6, Appendix H)
python evaluate/eval_real_flair.py --csv cbpd_hc_pair_oof.csv --pred-col Pred_ATUNS --fold-col fold
python evaluate/agreement_tost.py --csv cbpd_hc_pair_oof.csv --tost-margin 1.0 --n-boot 2000
python evaluate/reliability_icc.py --csv ds1_retest.csv --mode icc2k --cols scan1 scan2 --n-boot 1000
python evaluate/pet_alignment.py --att-npz adni2_att.npz --pet-npz adni2_abeta.npz --mask-npy brainmask.npy

# 5. Exploratory downstream classification on frozen 20,480-D encoder features (Table 5)
python train/classify_downstream.py --meta-csv adni_heldout223.csv --pos-label AD --neg-label HC \
    --lmdb-path /path/to/adni_flair_lmdb --ckpt-path atun_s_adni_flair.pth
python train/classify_mdd.py --meta-csv anding_250.csv --lmdb-path /path/to/tirm_lmdb \
    --ckpt-path atun_s_adni_flair.pth
python train/classify_mdd.py --meta-csv anding_250.csv --demographic-only
```

---

## Model Configuration

| Hyperparameter | Value (`ATUN-O` & `ATUN-S`) |
| :--- | :--- |
| Input Grid | $91 \times 109 \times 91$ (2 mm isotropic ICBM 2009c) |
| Simulation Downsampling (`ATUN-S`) | 4:1 slice averaging along the axial (I–S) axis (`downsample_4x_3d`) |
| `d_model` / `nhead` / `num_layers` / `dim_feedforward` | 32 / 8 / 6 / 512 |
| Dropout / Loss / Optimizer / LR / Batch Size / Epochs | 0.1 / MSE / AdamW / $7 \times 10^{-4}$ / 16 / 150 |
| Stage-2 Fine-Tuning Scope | `AttU_Net.Conv1` and `AttU_Net.Conv2` only (deeper layers frozen) |

---

## Data Availability, Ethics, Funding & Acknowledgements

- **Ethics:** Approved by the Institutional Review Board of Beijing Anding Hospital (No. 2025-51).
- **Data Availability:** ADNI (`https://ida.loni.usc.edu`) and LEMON (`http://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html`) are available via their respective data-use agreements. Institutional clinical data (in-house T1 dark-fluid TIRM), DS1–DS3, and CBPD are not publicly available due to participant privacy restrictions and may be requested from the corresponding authors subject to institutional ethical approval.
- **Funding:** National Natural Science Foundation of China (No. 62236006; No. 82471576), Beijing Research Ward Excellence Program (BRWEP 2024W072120106), Chongqing Big Data Collaborative Innovation Center Funding (CQBDCIC202303), Beijing High-Level Innovation and Entrepreneurship Talent Support Program–Dengfeng Project (G202512066), and Research Fund from Beijing Anding Hospital (YG202302).
- **Acknowledgements:** We acknowledge Beijing AnTu Brain Tech. Co. for assistance with data management, computing, and software implementation, as well as the Alzheimer's Disease Neuroimaging Initiative (ADNI; NIH U01 AG024904, DOD W81XWH-12-2-0012).

---

## Citation

```bibtex
@article{cao2026atun,
  title={Bridging the Lab-to-Clinic Gap: Simulation-guided Adaptation of Deep Learning for Brain-age Estimation from Routine Clinical MRI},
  author={Cao, Jiaxiang and Liu, Ke and Wang, Hu and Yu, Aihong and Wang, Gang and Qiao, Lihong and Li, Baobin and Yang, Zhi},
  journal={Computer Methods and Programs in Biomedicine},
  year={2026}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
