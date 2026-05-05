# ATUN: Attention U-Net with Transformer Encoder for Brain Age Estimation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **"ATUN: Attention U-Net with Transformer Encoder for Brain Age Estimation from 3D Structural MRI"**.

This repository provides the source code for ATUN, a multi-scale attention-guided transformer framework for brain age prediction from 3D structural MRI. We introduce two model variants — **ATUN-O** (original resolution) and **ATUN-S** (spatially downsampled) — and demonstrate their effectiveness through pre-training, cross-dataset fine-tuning (ADNI, LEMON), test-retest reliability analysis (ICC), neurobiological validation via PET alignment, and downstream classification (MDD vs. HC).

---

## 🏗️ Network Architecture

<p align="center">
  <img src="figures/network.png" width="80%">
</p>

ATUN combines a 3D Attention U-Net backbone with a Transformer Encoder for cross-scale feature interaction. Multi-scale features from five decoder levels are pooled, channel-adjusted, and concatenated as a token sequence, which is processed by the Transformer to capture long-range dependencies for brain age regression.

---

## 🔑 Key Features

- **Multi-scale Feature Extraction**: 5-level 3D Attention U-Net with attention gates for hierarchical representation
- **Transformer-based Cross-scale Interaction**: Multi-head self-attention over concatenated multi-scale tokens
- **Two Model Variants**:
  - **ATUN-O**: Original 1:1 resolution input (T1w / Flair)
  - **ATUN-S**: 4:1 spatially downsampled input for efficiency
- **Test-Retest Reliability**: ICC analysis across multi-scan datasets demonstrating ATUN-S's superior consistency
- **Neurobiological Validation**: Attention map overlap with FDG-PET and Amyloid-PET confirming pathological relevance
- **Downstream Classification**: MDD vs. HC with multi-scale attention-fused classifier

---

## 📊 Results Overview

### Brain Age Prediction Consistency

<p align="center">
  <img src="figures/BrainAge_Final_Consistency.png" width="70%">
</p>

### Test-Retest Reliability (ICC)

<p align="center">
  <img src="figures/ICC2.png" width="70%">
</p>

ATUN-S demonstrates significantly higher test-retest reliability (ICC) across multiple scan sessions compared to ATUN-O.

### PET Neurobiological Validation

<p align="center">
  <img src="figures/PET2.png" width="70%">
</p>

Model attention maps show strong spatial overlap with PET-derived pathological patterns (FDG-PET hypometabolism and Amyloid-PET deposition).

### Training Dynamics

<p align="center">
  <img src="figures/Publication_High_Density_Plot.png" width="70%">
</p>

### Dataset Overview

<p align="center">
  <img src="figures/dataset_overview_final.png" width="60%">
</p>

---

## 📁 Repository Structure

```
ATUN/
├── models/                            # Core model & data utilities
│   ├── atun.py                        #   ATUN architecture (AttU_Net, UNetWithTransformerEncoder, MultiScaleClassifier)
│   └── datasets.py                    #   Dataset classes & data loaders (LMDB-based, MONAI augmentation)
├── train/                             # Training & fine-tuning scripts
│   ├── pretrain_5fold.py              #   Pre-training with 5-fold cross-validation
│   ├── finetune_flair_adni.py         #   Fine-tune ATUN-S on ADNI (Flair)
│   ├── finetune_sag_adni.py           #   Fine-tune ATUN-O on ADNI (T1w sagittal)
│   ├── finetune_flair_lemon.py        #   Fine-tune ATUN-S on LEMON (Flair + T1w distillation)
│   ├── finetune_sag_lemon.py          #   Fine-tune ATUN-O on LEMON (T1w)
│   └── classify_mdd.py                #   MDD vs. HC downstream classification
├── evaluate/                          # Evaluation & reliability analysis
│   ├── predict_icc.py                 #   Generate predictions for ICC analysis
│   ├── compute_icc.py                 #   Compute ICC (test-retest reliability)
│   └── compare_icc.py                 #   Compare ICC: ATUN-O vs ATUN-S with plotting
├── visualize/                         # Visualization & plotting
│   ├── pet_amyloid_flair.py           #   Amyloid-PET overlap analysis (Flair input)
│   ├── pet_fdg_t1w.py                 #   FDG-PET overlap analysis (T1w input)
│   ├── pet_amyloid_flair_nc.py        #   Amyloid-PET analysis (Flair, NC only)
│   ├── attention_t1w_fdg.py           #   Attention map visualization (T1w / FDG-PET)
│   ├── attention_flair_amyloid.py     #   Attention map visualization (Flair / Amyloid-PET)
│   ├── plot_icc_2scan.py              #   2-scan ICC consistency plot
│   ├── plot_icc_2scan_filtered.py     #   2-scan ICC plot (filtered variant)
│   ├── plot_icc_3scan.py              #   3-scan ICC 3D consistency plot
│   ├── plot_icc_3scan_filtered.py     #   3-scan ICC plot (filtered variant)
│   └── plot_training_comparison.py    #   ATUN-O vs ATUN-S training dynamics
├── figures/                           # Result figures
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/your-username/ATUN.git
cd ATUN
pip install -r requirements.txt
```

### Dependencies

- Python >= 3.8
- PyTorch >= 1.12
- MONAI >= 1.0
- einops, thop, lmdb, pingouin, audtorch, nilearn, nibabel
- accelerate (HuggingFace, for distributed training)

### Data Preparation

The models expect 3D brain MRI data stored in **LMDB** format for high-throughput access. Each subject is stored as a key-value pair where the key is `{subject_id}_{modality}` and the value is the compressed 3D volume.

Required datasets:
| Dataset | Description | Modality |
|---------|-------------|----------|
| HC | Healthy controls (pre-training) | T1w |
| ADNI | Alzheimer's Disease Neuroimaging Initiative | Flair, T1w |
| LEMON | Leipzig Mind-Brain-Body | Flair, T1w |
| CHCEXIDU | Test-retest (ICC analysis) | T1w |
| LK | ADNI with PET labels (validation) | T1w, Flair, FDG-PET, Amyloid-PET |

> **Note**: Due to data privacy regulations, the neuroimaging datasets cannot be publicly released. Please apply for access through the respective data portals (ADNI, LEMON Open Access).

---

## 🧠 Usage

### 1. Pre-training (5-Fold Cross-Validation)

```bash
# ATUN-S (4:1 downsampled, default)
python train/pretrain_5fold.py

# ATUN-O (original resolution) - modify dataset class in script
# Change MyDataseT1w_4to1 -> MyDataseT1w in pretrain_5fold.py
```

### 2. Fine-tuning on Clinical Datasets

```bash
# ATUN-S on ADNI (Flair)
python train/finetune_flair_adni.py

# ATUN-O on ADNI (T1w sagittal)
python train/finetune_sag_adni.py

# ATUN-S on LEMON (Flair with T1w distillation)
python train/finetune_flair_lemon.py

# ATUN-O on LEMON (T1w)
python train/finetune_sag_lemon.py
```

### 3. Test-Retest Reliability (ICC)

```bash
# Step 1: Generate predictions for ICC analysis
python evaluate/predict_icc.py

# Step 2: Compute ICC values
python evaluate/compute_icc.py --input predictions.csv --output icc_results.csv --method ICC

# Step 3: Detailed ICC comparison (ATUN-O vs ATUN-S)
python evaluate/compare_icc.py

# Step 4: Generate publication-quality ICC plots
python visualize/plot_icc_2scan.py   # 2-scan consistency
python visualize/plot_icc_3scan.py   # 3-scan consistency
```

### 4. PET Neurobiological Validation

```bash
# Amyloid-PET overlap analysis (Flair input)
python visualize/pet_amyloid_flair.py

# FDG-PET overlap analysis (T1w input)
python visualize/pet_fdg_t1w.py

# Attention map visualization (T1w / FDG)
python visualize/attention_t1w_fdg.py

# Attention map visualization (Flair / Amyloid)
python visualize/attention_flair_amyloid.py
```

### 5. MDD vs. HC Classification

```bash
python train/classify_mdd.py
```

---

## ⚙️ Model Configuration

| Parameter | ATUN-O | ATUN-S |
|-----------|--------|--------|
| Input Resolution | 91 × 109 × 91 | 91 × 109 × 91 (pre-downsampled 4:1) |
| d_model | 32 | 32 |
| nhead | 8 | 8 |
| num_layers | 6 | 6 |
| dim_feedforward | 512 | 512 |
| Dropout | 0.1 | 0.1 |
| Optimizer | AdamW | AdamW |
| Learning Rate | 7e-4 | 7e-4 |

The 4:1 downsampling in ATUN-S averages every 4 slices along the spatial axis via `downsample_4x_3d()` in `models/datasets.py`, reducing effective input resolution while preserving structural information.

---

## 🔬 Citation

If you find this work useful, please cite:

```bibtex
@article{atun2024,
  title={ATUN: Attention U-Net with Transformer Encoder for Brain Age Estimation from 3D Structural MRI},
  author={Cao, Jiaxiang},
  journal={},
  year={2024}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [ADNI](http://adni.loni.usc.edu/) - Alzheimer's Disease Neuroimaging Initiative
- [LEMON](http://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html) - Leipzig Mind-Brain-Body
- [MONAI](https://monai.io/) - Medical Open Network for AI
- [Attention U-Net](https://arxiv.org/abs/1804.03999) - Oktay et al.
