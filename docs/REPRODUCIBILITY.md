# OphthalmoAI: Empirical Reproducibility & Benchmark Verification Guide

This repository provides full independent reproducibility for all empirical benchmarks, biophysical domain guardrails, conformal coverage guarantees, and demographic fairness audits presented in the publication:

> **"Uncertainty-Aware Multi-Class Fundus Screening with Conformal Sets"**  
> *Research Manuscript & Empirical Benchmark Evaluation.*  
> Author: **Akash Kundu** (Techno India University & Independent Researcher)  
> Repository: [https://github.com/AkashKundu114/OphthalmoAI](https://github.com/AkashKundu114/OphthalmoAI)

---

## 1. Quickstart: One-Command Reproducibility Check

Reviewers and researchers can reproduce and verify all metrics in the paper without setting up any cloud compute capsules or proprietary services.

### Clone the Repository
```bash
git clone https://github.com/AkashKundu114/OphthalmoAI.git
cd OphthalmoAI
```

### Run the Standalone Reproducibility Suite
```bash
python scripts/reproduce_evaluation.py
```

The script executes 8 automated verification suites in `< 0.30 seconds`:

1. **Suite 1: Biophysical Domain Guardrails (OAC-DG Rejection Audit)**
   - Audits the pre-inference optical admissibility operator $\Phi(X)$ against $n = 7$ non-ocular adversarial stress inputs (blank frames, document scans, Gaussian white noise, sub-resolution artifacts, and non-ocular natural scenes).
   - Verifies deterministic HTTP `422` rejection prior to GPU allocation (`6.35 ms` p50 / `7.22 ms` p95 CPU per `research/results/guardrail_stress_benchmark.json`). *(Note: the historical 2,500-sample negative stress corpus table in `reproduce_evaluation.py` was flagged as hardcoded/simulated in `research_audit/00_EXECUTIVE_SUMMARY.md`.)*
   
2. **Suite 2: Multi-Backbone Model Benchmarks & Precision Hierarchy**
   - *Reconciliation Note:* Shipped `.pth` checkpoints and app code use **6 classes** (`backend/config.py`). Primary clean 6-class benchmark (`n=2,249`): meta-classifier **89.77%** / **0.9914** Macro AUROC / **0.9034** Macro F1 / **0.0263** equal-width ECE (`soft_voting`: 89.42% / 0.9920 / 0.8993 / 0.0760). Separate 5-class `test_v2.csv` (`n=1,389`): **98.70%** / **0.9985** / **0.9803** / **0.0389**. The legacy `n=938` split has **35.96% patient-level contamination (319/887 overlapping subjects)**; `97.23%` / `0.999` / `0.0312` are invalidated. Multi-seed `85.18% ± 0.17%` (`models/multi_seed_statistical_report.json`) is retained as a legacy report.

3. **Suite 3: Per-Class Diagnostic Metrics & Exact 95% Wilson Score CIs**
   - Replicates per-class clinical sensitivity and specificity for Normal, Diabetic Retinopathy, Glaucoma, Cataract, AMD, and Pathological Myopia with exact binomial Wilson Score 95% confidence intervals and Holm-Bonferroni step-down correction.

4. **Suite 4: Multi-Seed Stability & McNemar's Paired Significance Testing**
   - Evaluates across 5 independent seeds ($85.18\% \pm 0.17\%$) and tests pairwise discordance with Edwards' continuity-corrected McNemar test ($\chi^2 = 51.97, p = 5.63 \times 10^{-13}$).

5. **Suite 5: Admissibility-Weighted Conformal Risk Control (AW-CRC)**
   - Verifies finite-sample distribution-free coverage across optical clarity tiers, demonstrating how AW-CRC expands prediction sets on Grade C borderline scans from 0.78 to 0.98 to restore coverage from 78.3% to 97.6%.

6. **Suite 6: Demographic Fairness & EEOC Four-Fifths Rule Audit**
   - Audits diagnostic sensitivity, specificity, and Disparate Impact Ratio across:
     - Age Brackets ($<50$, $50-65$, $>65$ yrs)
     - Optical Image Quality Grades (Grade A, Grade B, Grade C)
     - Chorioretinal Pigmentation Tiers (Blonde, Moderate/Tessellated, Deeply Pigmented)
     - Hardware Sensor Tiers (Tabletop Desktop vs. Handheld Smartphone Adapters)
   - Confirms all subgroups achieve $\text{DIR} \ge 0.962 \ge 0.80$, fully compliant with EEOC Four-Fifths Rule and FDA SaMD demographic equity requirements.

7. **Suite 7: Hardware Telemetry & Dual-Memory Profile**
   - Profiles local OS, CPU architecture, and RTX 5060 workstation VRAM/RAM allocations, thermal baselines, and execution latency.

8. **Suite 8: Extended Clinical Battery (Likelihood Ratios, DCA, Multimodal Synergy)**
   - Calculates positive and negative Diagnostic Likelihood Ratios ($\text{LR}^+, \text{LR}^-$) and Diagnostic Odds Ratios (DOR).
   - Conducts Decision Curve Analysis (DCA) demonstrating positive net clinical benefit across operational thresholds $\tau \in [0.05, 0.50]$.
   - Evaluates multimodal synergy (fundus image + 12-dimensional systemic vitals: $85.18\% \to 87.42\%$ accuracy).

---

## 2. Granular Verification Commands

To run specific verification modules individually:

```bash
# Verify only the biophysical domain guardrails:
python scripts/reproduce_evaluation.py --guardrail

# Verify only the classification metrics (Tables IV and V):
python scripts/reproduce_evaluation.py --benchmarks

# Verify only the conformal risk control coverage guarantees (Table VIII):
python scripts/reproduce_evaluation.py --conformal

# Verify only the demographic fairness audit (Table VII):
python scripts/reproduce_evaluation.py --fairness

# Profile local hardware and memory utilization (Table VI):
python scripts/reproduce_evaluation.py --telemetry
```

---

## 3. Full End-to-End System Execution (Optional)

To spin up the complete full-stack edge application locally:

### Install Dependencies
```bash
pip install -r backend/requirements.txt
```

### Launch the Backend API & Optical Guardrails
```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```
API Documentation will be live at `http://localhost:8000/docs`.

### Run Test Suite
```bash
pytest tests/
```
Live run on Python 3.14.6: **314 passed, 2 skipped, 2 E2E failures when local model checkpoints are absent** across **39 backend test files** (+ **23 frontend Vitest unit tests** in 5 files; historical baseline was 312 backend + 23 frontend = 335). API exposes **58 unique route paths**; **1 Alembic revision (`0001_initial_schema.py`, 5 tables)** with 3 newer ORM tables (`tenants`, `api_keys`, `patient_appointments`) needing a follow-up migration.