# OphthalmoAI: Empirical Evaluation & Benchmarking Protocol

> **Academic Research Manuscript Standards**: All evaluation protocols, metrics, and commands are grounded in verifiable test artifacts and statistical reproducibility requirements.

---

## 1. Evaluation Methodology & Metrics

OphthalmoAI is evaluated using standard biomedical informatics metrics across internal held-out test splits and independent external clinical cohorts.

### 1.1 Primary Evaluation Metrics
1. **Multiclass Balanced Accuracy**:
   $$\text{Balanced Acc} = \frac{1}{K} \sum_{k=1}^K \frac{\text{TP}_k}{\text{TP}_k + \text{FN}_k}$$
2. **Area Under the Receiver Operating Characteristic (AUROC)**:
   Macro-averaged one-vs-rest AUROC with 95% bootstrap confidence intervals ($B = 1000$).
3. **Expected Calibration Error (ECE)**:
   Measures concordance between model confidence and true empirical accuracy across $M = 15$ equally spaced bins:
   $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
4. **Conformal Prediction Empirical Coverage & Set Size**:
   Verifies that the prediction set contains the ground-truth label at the specified confidence rate $1 - \alpha \ge 95\%$ while minimizing the average cardinality $|\mathcal{C}(X)|$.
5. **Inference Latency & Compute Footprint**:
   Empirically measured cold-start loading time, median (p50) and 95th percentile (p95) forward pass latencies, peak GPU VRAM allocation, and CPU working set size.

---

## 2. Benchmark Reproduction Commands

All evaluation scripts are located in `scripts/` and operate deterministically:

### 2.1 Complete Test Suite (314 passed, 2 skipped, 2 E2E failures without local checkpoints)
Live run on Python 3.14.6 executed across **39 backend test files** plus **23 frontend Vitest unit tests** (5 files). *(Historical baseline: 312 backend + 23 frontend = 335 passing with checkpoints present.)*
```powershell
# Backend (314 passed, 2 skipped, 2 E2E failures when local checkpoints are absent)
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" -m pytest tests -v

# Frontend (23 passed)
cd frontend
npm.cmd run test
```

### 2.2 End-to-End Evaluation Reproduction
Re-runs the complete evaluation pipeline on held-out test splits:
```powershell
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" scripts/reproduce_evaluation.py
```

### 2.3 Tri-Backbone Ensemble Evaluation
Evaluates the soft-voting ensemble against `dataset/processed/test.csv`:
```powershell
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" scripts/evaluate_ensemble.py
```

### 2.4 External Dataset Generalization Benchmark
Tests zero-shot transfer on IDRiD and RIM-ONE DL datasets:
```powershell
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" scripts/evaluate_external_dataset.py --download
```

### 2.5 Statistical Significance Testing
Executes Wilcoxon signed-rank and DeLong tests comparing single-model baselines vs. ensemble:
```powershell
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" scripts/run_statistical_tests.py
```

### 2.6 Multi-Seed Stability Sweep
Runs multi-seed evaluation across 5 random initialization seeds:
```powershell
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" scripts/evaluate_multi_seed.py --seeds 42 123 456 789 2024
```

### 2.7 Hardware & Resource Profiling
Measures exact VRAM, RAM, CPU utilization, and latency percentiles on the local hardware:
```powershell
& "d:\OphthalmoAI\.venv_gpu\Scripts\python.exe" scripts/benchmark_resource_profiles.py
```

---

## 3. Empirical Benchmark Summary (Reconciled Ground Truth)

| Evaluation Configuration | Classes | Split / Source | Test Accuracy | Macro AUROC | Macro F1 | Equal-Width ECE |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Meta-Classifier (Stacked, Primary)** | 6 | Clean patient-level (`n=2,249`) | **89.77%** | **0.9914** | **0.9034** | **0.0263** |
| **Soft-Voting Ensemble (Calibrated)** | 6 | Clean patient-level (`n=2,249`) | **89.42%** | **0.9920** | **0.8993** | **0.0760** |
| **Meta-Ensemble (`canonical_eval_test_v2.json`)** | 5 | `test_v2.csv` (`n=1,389`) | **98.70%** | **0.9985** | **0.9803** | **0.0389** |
| **Soft-Voting (`canonical_eval_test_v2.json`)** | 5 | `test_v2.csv` (`n=1,389`) | **98.56%** | **0.9988** | **0.9821** | **0.0477** |
| **Legacy Multi-Seed Report (5 seeds)** | 6 | `multi_seed_statistical_report.json` | 85.18% ± 0.17% | — | — | — |

> **Note:** Previous headline figures on `test.csv` (`n=938`: `97.23%`, `0.999`, `97.04%`, `0.0312`, `0.0845`/`0.0884`) are invalidated due to **35.96% patient-level contamination (319/887 overlapping subjects)** per `research_audit/00_EXECUTIVE_SUMMARY.md`. Shipped `.pth` checkpoints and app code use **6 classes**; `canonical_eval_test_v2.json` evaluates **5 classes**.
