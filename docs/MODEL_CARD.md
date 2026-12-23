# OphthalmoAI Model Card (Mitchell et al. Schema)

**Model Release Version:** 0.1.0-alpha  
**Date:** October 17, 2026  
**License:** Apache 2.0 (Code) / Pretrained Research Licenses (Weights)  
**System Type:** Vision Ensemble & Interpretability Pipeline for Retinal Fundus Screening  
**Primary Contact:** Akash Kundu ([akashkundu1152@gmail.com](mailto:akashkundu1152@gmail.com))

---

## 1. Model Details

### 1.1 Architecture, Classes & Ensembling
- **Classification Taxonomy (6 Classes):** Shipped `.pth` checkpoints and backend code (`backend/config.py`, `backend/medical_data.py`) train and predict **6 classes**: `Normal`, `Diabetic Retinopathy`, `Glaucoma`, `Cataract`, `Age-related Macular Degeneration`, and `Hypertensive Retinopathy / Pathological Myopia`. *(Note: the separate `research/results/canonical_eval_test_v2.json` benchmark evaluates **5 classes**, excluding Hypertensive Retinopathy / Pathological Myopia.)*
- **Primary Monolithic Backbone:** `EfficientNet-B4` (19.3M parameters, $384\times384\times3$ input) utilizing compound depth, width, and resolution scaling. Serves synchronous predictions and high-resolution spatial Grad-CAM saliency extraction.
- **Heterogeneous Soft-Voting Vision Ensemble:**
  1. `DenseNet-201` (20.0M parameters, dense feature concatenation for boundary delineation)
  2. `ConvNeXt-Small` (50.2M parameters, inverted bottleneck depthwise separable convolutions)
  3. `EfficientNet-V2-M` (54.1M parameters, progressive training with fused MBConv layers)
- **Edge Deployment Architecture:** `MobileNet-V3-Small` (FP32/INT8 quantized ONNX runtime, $224\times224\times3$ input) designed for in-browser zero-cloud inference via WebAssembly SIMD.

### 1.2 Checkpoint Integrity & Cryptographic Checksums

| Model Checkpoint | Parameter Size | Input Tensor | SHA256 Cryptographic Checksum |
| :--- | :---: | :---: | :--- |
| `efficientnet_b4.pth` | 71.0 MB | $384\times384\times3$ | `be34c046d616d18f7b30559af202840fa8ff04aa4a20328af0bfb5b448ad5328` |
| `densenet201.pth` | 73.8 MB | $384\times384\times3$ | `b64aea9e8980ba30f620d9bfcbc6aba5a1dcf8eea7753c1d74a10a8ffdf7834c` |
| `convnext_small.pth` | 198.0 MB | $384\times384\times3$ | `7959ebbd5203c07c3510eedb6c0bba97452459b8a2f2dfb6d53563e74ee23a7b` |
| `efficientnet_v2_m.pth` | 213.0 MB | $384\times384\times3$ | `e526d41c4edfc0b4a463810d5c48df1b1072279a311b5d083632ee25cc4d1250` |
| `edge_model_fp32.onnx` | 6.1 MB | $224\times224\times3$ | `b8da84126bfd66ad82ef6947725ee88db9ae3b3fb1e1df23888b4958c6b7de1c` |

---

## 2. Intended Use & Target Users

- **Intended Purpose:** Investigational clinical decision-support and educational screening assistance for ophthalmologists, optometrists, and research institutions.
- **Target Population:** Adult individuals undergoing routine ocular screening with color fundus photography centered on the macula and optic disc.
- **Out-of-Scope Uses (STRICT PROHIBITION):**
  - Standalone, autonomous medical diagnosis without clinician oversight.
  - Triage in acute emergency ocular trauma (e.g., globe rupture, chemical burns).
  - Pediatric retinopathy screening (e.g., Retinopathy of Prematurity - ROP).
  - External eye photography (slit-lamp, anterior segment, or smartphone selfies).

---

## 3. Training & Validation Datasets

- **Forensics-Verified Corpus (`DATASET_FORENSICS_REPORT.md`):** Aggregated from `Peacein/color-fundus-eye` (`16,140` raw), `ODIR-5K` (`2,559` raw), `APTOS 2019` (`1,006` raw), and `preprocessed_fundus` (`2,664` raw), totaling **22,369 raw images**. After quarantining **8,477 images** (`excluded_samples_v2.csv`: `1,592` conflicting-label duplicates, `3,145` invalid clinical mergers, `2,120` synthetic data leakage, `1,620` unresolved overlap), the clean dataset contains **13,892 unique clean images** (`manifest_v2.csv`: **9,725** train / **1,389** val / **1,389** cal / **1,389** test). *(Replaces the unsupported legacy `38,788` corpus claim.)*
- **Patient Identity Caveat:** True bilateral patient IDs exist **only for ODIR-5K (`2,559` images)**. Other web-curated sources lack hospital patient IDs and are grouped via exact SHA-256 and perceptual dHash clustering (`duplicate-cluster-separated` / `perceptual-cluster-stratified`).
- **External Validation Benchmarks:** Independent **IDRiD** ($N=413$ images, Kowa VX-10$\alpha$, Nanded, India) and **RIM-ONE DL** ($N=485$ cohort / $447$ confusion-matrix samples, Nidek AFC-210 & Topcon TRC-NW400, Spain).

---

## 4. Empirical Evaluation Metrics (Measured)

### 4.1 Clean 6-Class Patient-Level Test Split ($n = 2{,}249$, Primary)

Measured on `dataset/processed/test_patient_clean.csv` per [`research_audit/00_EXECUTIVE_SUMMARY.md`](../research_audit/00_EXECUTIVE_SUMMARY.md) and [`research_audit/06_STATISTICAL_AUDIT.md`](../research_audit/06_STATISTICAL_AUDIT.md):

| Model | Top-1 Accuracy | Macro AUROC | Macro F1 | Equal-Width ECE |
| :--- | :---: | :---: | :---: | :---: |
| **Meta-Classifier (Stacked, 6-Class)** | **89.77%** [88.44%, 90.97%] | **0.9914** [0.9889, 0.9933] | **0.9034** [0.8908, 0.9149] | **0.0263** [0.0212, 0.0385] |
| **Soft-Voting Ensemble (Calibrated, 6-Class)** | **89.42%** | **0.9920** | **0.8993** | **0.0760** |

### 4.2 Separate 5-Class Canonical Benchmark (`test_v2.csv`, $n = 1{,}389$)

From `research/results/canonical_eval_test_v2.json` (**5 classes only**, distinct from the shipped 6-class weights and app code):

| Model | Top-1 Accuracy | Macro AUROC | Macro F1 | ECE |
| :--- | :---: | :---: | :---: | :---: |
| **Meta-Ensemble (5-Class)** | **98.70%** | **0.9985** | **0.9803** | **0.0389** |
| **Soft-Voting (5-Class)** | **98.56%** | **0.9988** | **0.9821** | **0.0477** |

### 4.3 Superseded / Invalidated Historical Test Benchmark ($n = 938$)

> **INVALIDATED DUE TO DATA LEAKAGE:** Previously reported headline figures of `97.23%` accuracy, `0.999` Macro AUROC, `97.04%` Macro F1, `97.23%` weighted F1, `0.0884`/`0.0845` pre-calibration ECE, and `0.0312` post-calibration ECE on `test.csv` ($n=938$) are **superseded and invalidated due to 35.96% patient-level contamination (319/887 overlapping subjects)** per `research_audit/00_EXECUTIVE_SUMMARY.md`. Unsupported `0.0644` and `0.0381` headline ECE claims are also retired (`0.0381` came from a hardcoded summary string in `models/extended_clinical_battery_report.json`, flagged for circular synthetic EHR leakage).

### 4.4 Legacy Multi-Seed Report ($K = 5$ seeds: 42, 101, 2024, 7, 999)
From `models/multi_seed_statistical_report.json` (legacy FP16 soft-voting report):
- **Ensemble Mean Accuracy:** $85.18\% \pm 0.17\%$
- **DenseNet-201 Mean Accuracy:** $84.43\% \pm 0.17\%$
- **McNemar Test vs. ResNet-50 Baseline:** $\chi^2 = 51.97$, $p = 5.63 \times 10^{-13}$ (vs. DenseNet-201: $\chi^2 = 0.88$, $p = 0.349$, not significant).

### 4.5 External Dataset Generalization (`models/external_validation_report.json`)
- **IDRiD ($N = 413$, DR, Ben Graham):** Accuracy **72.64%**, Sensitivity **99.64%** [98.91%, 100.00%], **Specificity 16.42%** [10.40%, 22.63%] (112/134 normal eyes misclassified as DR), AUROC **0.8005**, **ECE 0.4404** (`conformal_coverage: 0.0`, `human_review_trigger_rate: 1.0`). *(Reinhard: Acc 68.52%, Sens 100.0%, Spec 2.99%, AUROC 0.7230, ECE 0.2686.)*
- **RIM-ONE DL ($N = 485$ cohort / $447$ confusion-matrix samples, Glaucoma, Ben Graham):** Accuracy **36.91%**, Sensitivity **100.0%**, **Specificity 1.05%** (282/285 normal eyes misclassified as glaucoma), AUROC **0.6175**, ECE **0.2609** (`conformal_coverage: 0.0`, `human_review_trigger_rate: 1.0`). *(Reinhard: Acc 37.81%, Sens 99.38%, Spec 2.81%, AUROC 0.6577, ECE 0.2425.)*
- **Interpretation:** On both external cohorts, `human_review_trigger_rate: 1.0` and `conformal_coverage: 0.0` reflect **severe domain shift and calibration collapse** under external camera optics rather than targeted OOD detection.

---

## 5. Post-Hoc Calibration & Conformal Prediction

- **Platt Temperature Scaling:** Fitted temperatures stored in `models/calibration.json`:
  - EfficientNet-B4: $T = 1.2099$
  - ConvNeXt-Small: $T = 1.2073$
  - DenseNet-201: $T = 1.1799$
  - EfficientNet-V2-M: $T = 1.2097$
- **Adaptive Weight Conformal Risk Control (AW-CRC):** Targets $95\%$ coverage ($\alpha = 0.05$) on in-distribution calibration sets. *(Note: audit found mean set size `0.9686` in `models/aw_crc_calibration.json`, indicating ~3.14% empty sets prior to non-empty fallback enforcement, and `conformal_coverage: 0.0` under external camera shift.)*

---

## 6. Limitations & Caveats

1. **Optical Sensor Shift:** Camera hardware differences (Topcon vs. Zeiss vs. Kowa) introduce color balance and luminance variations.
2. **Dense Media Opacity:** Severe cataracts cause diffuse blurring that can degrade visualization of subtle microaneurysms.
3. **Severe Pathology Co-occurrence:** Patients presenting with simultaneous proliferative DR and wet AMD may trigger multi-label uncertainty warnings.
4. **Research Prototype Designation:** Software performance in software testing does not substitute for prospective multi-center clinical trials.
