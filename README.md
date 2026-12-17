# ThermoPlug-FS

Official PyTorch implementation of **"ThermoPlug-FS: Zero-Forgetting Few-Shot RGB-to-Thermal Adaptation with Radiometric–Spectral Asymmetric De-Artifacting for Resilient Pavement Crack Segmentation"**.

**Author:** Xiaoning Chang (School of Information and Communication Engineering, Hainan University)
**Contact:** `Changxiaoning@hainanu.edu.cn`

---

## Overview

![ThermoPlug-FS Architecture](assets/Fig1_Overall_Architecture.png)

**ThermoPlug-FS** upgrades frozen large-scale visible-spectrum (RGB) crack segmentation networks into all-weather RGB–Thermal (RGB-T) inspection models from **5–20 paired RGB-T images**:

- **Zero-Forgetting Parameter-Efficient Plug-In (`0.56–0.61 M` trainable, `2.0–2.2%`)**: Permanently freezes the 27.00 M Stage-1 RGB crack foundation (pretrained on 9,055 deduplicated public RGB images) and attaches zero-initialized thermal plug-in modules that algebraically collapse to an exact identity mapping (`0.00 pp` source-domain forgetting) when thermal input is detached (`m_T = 0`).
- **Intra-Stage Zero-Init Thermal Token Injection + Signed ASDF v2**: Injects thermal tokens directly into the 16 frozen MiT-B2 Transformer blocks and fuses RGB/Thermal streams asymmetrically via illumination-gated unsharp masking (RGB→T) and signed directional conflict gating (T→RGB).
- **Anti-Modality-Laziness Training (Zero Inference Cost)**: Combines frozen-prototype cross-modal manifold alignment with dual-view degradation-induced modality dropout (`+DegDrop`), eliminating the `0.00%` thermal-only collapse observed across conventional dual-encoder RGB-T networks.

---

## Key Benchmark Results (IRT_Pavement, Fair `+DegDrop` 5-Seed Protocol)

| Method (`+DegDrop`) | Trainable | 5-Shot mIoU / BF2px | 20-Shot mIoU ± SD / F1 ± SD | 20-Shot BF2px | 20-Shot T-Only / OOD | Source RGB Forget | 382/66 mIoU / F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CMX-B2 (T-ITS 2023) | 62.16 M | 79.84 / 61.68 | 83.11±0.20 / 81.18±0.28 | 72.22±1.33 | 52.92 / 71.61 | −4.47 pp | 89.52 / 89.03 |
| IRFusionFormer (BMVC 2024) | 58.27 M | 78.97 / 59.22 | 82.77±0.76 / 80.72±1.06 | 71.85±1.45 | 47.43 / 70.09 | −6.97 pp | 88.82 / 88.21 |
| EarlyFusion-B2 | 27.01 M | 82.05 / 70.69 | 84.49±0.44 / 82.97±0.55 | 76.64±0.85 | 54.07 / 74.27 | −2.74 pp | 90.13 / 89.73 |
| PEAFusion-Style (SymAttn) | 0.60 M | 82.13 / 70.27 | 84.03±0.43 / 82.39±0.56 | 75.32±0.88 | 48.05 / 74.35 | +0.00 pp | — |
| **ThermoPlug-FS v5 (Ours)** | **0.61 M** | **81.85 / 71.38** | **83.85±0.30 / 82.15±0.40** | **75.15±0.98** | **48.94 / 73.33** | **+0.00 pp** | **89.17 / 88.62** |

---

## Repository Structure

```text
ThermoPlug-FS/
├── models/
│   ├── mit_b2.py                 # Mix Vision Transformer (MiT-B2) backbone
│   ├── rgb_foundation.py         # Stage-1 RGB Crack Foundation (27.00M)
│   ├── thermoplug_fs.py          # Core ASDF, ThermalSideAdapter, FixedSpatialGradient
│   ├── thermoplug_v3.py          # Zero-Initialized Cross-Modal Decoder Calibration (CMDC)
│   ├── thermoplug_v4.py          # ThermoPlug-FS (0.56M trainable plug-in)
│   ├── thermoplug_v5.py          # ThermoPlug-FS v5 (0.61M, Intra-Stage Injection + Signed ASDF v2)
│   ├── mdss_thermoplug.py        # Backbone-agnostic plug-in for MDSSegNet (0.37M)
│   └── baselines_rgbt.py         # CMX-B2, IRFusionFormer, EarlyFusion-B2, SegFormer-B2
├── datasets/
│   ├── rgb_dataset.py            # Public RGB multi-corpus loader
│   └── rgbt_dataset.py           # Paired RGB-T loader + realistic photometric degradation
├── scripts/
│   ├── build_rgbt_splits.py      # Stratified 5-seed nested few-shot split generator
│   ├── train_stage1_public3.py   # Stage-1 deduplicated public RGB pretraining (9,055 images)
│   ├── run_v4_final.py           # Stage-2 ThermoPlug-FS training & ablation
│   ├── run_v5_pilot_and_fair.py  # Fair +DegDrop, PEAFusion-style, OOD & 382/66 benchmark
│   ├── run_baselines_rgbt.py     # Competing RGB-T baseline training & source retention audit
│   ├── run_q1_deep_eval.py       # clDice, BF2px, stratified & continuous degradation evaluation
│   ├── run_q1_sensitivity.py     # Hyperparameter & GroupNorm vs. BatchNorm sensitivity
│   ├── eval_v4_efficiency.py     # RTX A5000 GPU & ONNX Runtime CPU profiling + MCS2 transfer
│   └── aggregate_v5_formal.py    # 5-seed CI, Holm-Bonferroni paired t-test & Cohen's d
├── results/
│   └── summary_v5_formal.json    # Complete aggregated 5-seed formal benchmark statistics
└── assets/
    └── Fig1_Overall_Architecture.png
```

---

## Quick Start

### 1. Environment
```bash
conda create -n thermoplug python=3.9 -y
conda activate thermoplug
pip install -r requirements.txt
```

### 2. Datasets
All benchmarks used in this study are publicly available:
- **Stage-1 Public RGB**: [CrackSeg9k](https://github.com/Dhananjay42/crackseg9k), [Crack500](https://github.com/fyangneil/pavement-crack-detection), [DeepCrack](https://github.com/yhlleo/DeepCrack)
- **Stage-2 Target RGB-T**: [IRT_Pavement](https://doi.org/10.5281/zenodo.11624965) (Liu et al., IEEE T-ITS 2022)
- **Zero-Shot Cross-Material**: [MCS2 Marble Crack Dataset](https://github.com/MachineLearningVisionRG/mcs2-dataset) (Vrochidou et al., IEEE AIIoT 2023)

### 3. Training & Evaluation
```bash
# 1) Generate stratified 5-seed nested few-shot splits for IRT_Pavement
python scripts/build_rgbt_splits.py

# 2) Train Stage-1 frozen RGB crack foundation (deduplicated 9,055 public RGB images)
python scripts/train_stage1_public3.py

# 3) Train Stage-2 ThermoPlug-FS v5 (20-shot, Seed 0) with OOD & source-retention verification
python scripts/run_v5_pilot_and_fair.py     --mode thermoplug_v5 --fusion_mode asdf_v2 --intra_inject --tag intra     --shot 20 --seed 0 --eval_source_retention --save_ckpt

# 4) Official 382/66 IRT_Pavement split evaluation
python scripts/run_v5_pilot_and_fair.py     --mode thermoplug_v5 --fusion_mode asdf_v2 --intra_inject --tag intra     --split_mode 382_66 --seed 0
```

---

## License

This project is released under the [MIT License](LICENSE).
