# OphthalmoAI

**Point-of-Care Retinal Disease Screening & Clinical Decision-Support Prototype**  
*A calibrated vision ensemble with post-hoc temperature scaling, dedicated Grad-CAM explainability, pre-inference optical domain guardrails, client-side ONNX Runtime Web edge inference, and multi-tenant clinic architecture.*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release: v0.1.0-alpha](https://img.shields.io/badge/Release-v0.1.0--alpha-blue.svg)](https://github.com/AkashKundu114/OphthalmoAI/releases/tag/v0.1.0-alpha)
[![Author: Akash Kundu](https://img.shields.io/badge/Author-Akash%20Kundu-blue.svg)](https://github.com/AkashKundu114)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19-61DAFB.svg)](https://reactjs.org/)
[![Tests](https://img.shields.io/badge/Tests-314%20Passed%20%7C%202%20Skipped%20%7C%202%20E2E%20(no%20ckpts)-yellow.svg)](tests/)
[![Clean Test Accuracy (n=2249)](https://img.shields.io/badge/Clean%206--Class%20Acc-89.77%25-brightgreen.svg)](docs/MODEL_CARD.md)
[![Macro AUROC (n=2249)](https://img.shields.io/badge/Macro%20AUROC-0.9914-blue.svg)](docs/MODEL_CARD.md)
[![ECE Post-Scaling (n=2249)](https://img.shields.io/badge/ECE%20Post--Scaling-0.0263-blueviolet.svg)](docs/MODEL_CARD.md)
[![Security Audited](https://img.shields.io/badge/Security-pip--audit%20%7C%20CodeQL%20Clean-purple.svg)](SECURITY.md)

---

> [!CAUTION]
> **RESEARCH & SCREENING PROTOTYPE DISCLAIMER**: OphthalmoAI is an academic research and educational screening prototype (academic manuscript in preparation). It is **not** an FDA-cleared, CE-marked, or ISO-certified primary diagnostic medical device. It must **never** be used for autonomous patient diagnosis or clinical triage without direct oversight and confirmation by a licensed ophthalmologist or optometrist.

---

## Overview and Key Capabilities

OphthalmoAI investigates methods for reliable, uncertainty-aware automated retinal fundus screening. In resource-constrained or community health settings, early detection of sight-threatening pathology is critical. OphthalmoAI couples deep vision architectures with rigorous statistical and software engineering safeguards:

- **6-Class Diagnostic Taxonomy**: Shipped checkpoints and backend code (`backend/config.py`, `backend/medical_data.py`) train and predict **6 classes**: `Normal`, `Diabetic Retinopathy`, `Glaucoma`, `Cataract`, `Age-related Macular Degeneration`, and `Hypertensive Retinopathy / Pathological Myopia`. *(Note: the separate `research/results/canonical_eval_test_v2.json` benchmark evaluates **5 classes**, excluding Hypertensive Retinopathy / Pathological Myopia.)*
- **Calibrated Vision Ensemble**: Primary screening via an `EfficientNet-B4` backbone ($380\times380$) alongside a tri-backbone ensemble (`DenseNet-201` + `ConvNeXt-Small` + `EfficientNet-V2-M`, $384\times384$) with both soft-voting and a learned stacking meta-classifier.
- **Post-Hoc Probability Calibration**: Platt temperature scaling ($T \in [1.17, 1.21]$ in `models/calibration.json`) optimizes Expected Calibration Error (**0.0263** equal-width ECE for the 6-class meta-classifier on $n=2{,}249$; **0.0760** for soft-voting).
- **Conformal Risk Guarantees (AW-CRC)**: Adaptively weighted conformal prediction sets target coverage error control ($\alpha = 0.05$), producing singleton sets for confident cases and expanding sets for borderline cases. *(Note: audit flagged mean set size 0.9686 indicating ~3.14% empty sets prior to non-empty fallback hardening.)*
- **Pre-Inference Optical Guardrail**: Deterministic fundus domain check (`backend/fundus_validator.py`) rejecting non-fundus inputs with HTTP `422` at **6.35 ms p50 / 7.22 ms p95 CPU** (`research/results/guardrail_stress_benchmark.json`).
- **Fail-Safe Escalation Gate**: Automatic human-in-the-loop review triggering when confidence falls below threshold ($< 75\%$), epistemic variance is elevated ($> 0.15$), or conformal set cardinality exceeds 1.
- **Visual Biomarker Grounding & Grad-CAM**: Dedicated Grad-CAM heatmap generation overlays activation energy on the optic nerve head, macula, and vessel arcades.
- **Zero-Retention Medical Privacy**: Default `PERSIST_SCANS=false` processes patient images in volatile RAM buffers, automatically strips EXIF/GPS metadata, and supports fully offline edge screening in the browser via ONNX Runtime Web.

---

## Evaluated Performance and Latency Benchmarks

All performance metrics reported below represent real, measured evaluations on strictly held-out clinical test splits and hardware benchmarks:

### 1. Diagnostic Discrimination & Calibration Metrics

| Metric | Measured Value | 95% Confidence Interval | Source & Protocol |
| :--- | :--- | :--- | :--- |
| **6-Class Meta-Classifier Accuracy (Clean)** | **89.77%** | [88.44%, 90.97%] | Clean 6-class patient-level test split ($n=2{,}249$, `research_audit/00_EXECUTIVE_SUMMARY.md`) |
| **6-Class Meta-Classifier Macro AUROC** | **0.9914** | [0.9889, 0.9933] | One-vs-Rest ROC integration ($n=2{,}249$) |
| **6-Class Meta-Classifier Macro F1** | **0.9034** | [0.8908, 0.9149] | Macro F1-score ($n=2{,}249$) |
| **6-Class Meta-Classifier Equal-Width ECE** | **0.0263** | [0.0212, 0.0385] | Post-temperature-scaling equal-width ECE ($n=2{,}249$) |
| **6-Class Soft-Voting Ensemble (Clean)** | **89.42% / 0.9920 / 0.8993 / 0.0760** | — | Accuracy / Macro AUROC / Macro F1 / equal-width ECE ($n=2{,}249$) |
| **5-Class Canonical Test (`test_v2.csv`, $n=1{,}389$)** | **98.70% / 0.9985 / 0.9803 / 0.0389** | — | Separate 5-class benchmark (`meta_ensemble` in `research/results/canonical_eval_test_v2.json`; `soft_voting`: 98.56% / 0.9988 / 0.9821 / 0.0477) |
| **Legacy Multi-Seed Report (5 seeds)** | **85.18% ± 0.17%** | N/A | Legacy FP16 soft-voting report (`models/multi_seed_statistical_report.json`) |
| **External Validation: IDRiD ($n=413$, Ben Graham)** | Sens **99.64%**, Spec **16.42%**, ECE **0.4404** | Sens [98.9%, 100.0%], Spec [10.4%, 22.6%] | Zero-shot DR cohort (`models/external_validation_report.json`; `acc` 72.64%, `AUROC` 0.8005) |
| **External Validation: RIM-ONE DL ($n=447$ matrix)** | Acc **36.91%**, Sens **100.0%**, Spec **1.05%** | Acc [32.4%, 41.4%], Spec [0.0%, 2.4%] | `human_review_trigger_rate: 1.0` & `conformal_coverage: 0.0` reflect domain shift/calibration collapse, not targeted OOD detection |

> **Superseded / Invalidated Historical Metrics (`n=938`):** Previously reported headline metrics of `97.23%` accuracy, `0.999` Macro AUROC, `97.04%` Macro F1, `0.0312` post-scaling ECE, and `0.0845` / `0.0884` pre-scaling ECE on `test.csv` ($n=938$) are **invalidated due to 35.96% patient-level contamination (319/887 overlapping subjects)** per [`research_audit/00_EXECUTIVE_SUMMARY.md`](research_audit/00_EXECUTIVE_SUMMARY.md). Unsupported headline ECE figures `0.0644` and `0.0381` are also retired (`0.0381` originated from a hardcoded summary string in `models/extended_clinical_battery_report.json`, flagged for circular synthetic EHR leakage).

### 2. Measured Inference Latency & Cold Start Telemetry

Measured on local hardware (CUDA acceleration & CPU ONNX Runtime) per [`REMEDIATION/logs/benchmark_latency.log`](REMEDIATION/logs/benchmark_latency.log) (2026-10-30):

| Model Architecture | Execution Device | Input Shape | Cold Start (ms) | Median p50 (ms) | 95th Percentile p95 (ms) | Throughput (FPS) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EfficientNet-B4 (Standalone)** | CUDA (NVIDIA) | $1\times 3\times 380\times 380$ | 698.3 ms | **29.01 ms** | 33.48 ms | **36.6 FPS** |
| **Tri-Backbone Vision Ensemble** | CUDA (NVIDIA) | $1\times 3\times 384\times 384$ | 2,192.5 ms | **72.66 ms** | 97.73 ms | **14.0 FPS** |
| **ONNX Runtime Edge Model** | CPU (ONNX Runtime) | $1\times 3\times 224\times 224$ | 121.0 ms | **1.43 ms** | 1.72 ms | **686.8 FPS** |
| **Optical Guardrail (`fundus_validator`)** | CPU | — | — | **6.35 ms** | 7.22 ms | HTTP `422` reject |

*Additional real CPU ONNX benchmark (`docs/benchmarks/onnx_benchmark_results.json`): p50 **2.53 ms**, **368.3 QPS**. Earlier references to `181.0 ms`, `84.2 ms`, `56.56 ms`, or `17.3 QPS` are **synthetic fallback estimates** (`"is_synthetic": true` in `backend/onnx_inference.py`), not measured benchmarks.*

---

## System Architecture

```mermaid
flowchart TD
    subgraph Client["Edge & Clinical Interface"]
        UI["React 19 Frontend (Vite)"]
        EdgeONNX["ONNX Runtime Web (WASM Edge Mode)"]
    end

    subgraph Preprocessing["Pre-Inference Guardrails"]
        EXIF["EXIF & GPS Sanitizer"]
        IQA["Image Quality Assessment (Laplacian & Exposure)"]
        Domain["Optical Fundus Domain Verifier"]
    end

    subgraph Inference["Diagnostic & Ensemble Engine"]
        Router["Model Router"]
        BackboneB4["EfficientNet-B4 (Primary Backbone)"]
        TriEns["Tri-Backbone Ensemble (DenseNet + ConvNeXt + EffV2)"]
        SoftVote["Soft-Voting Aggregator"]
    end

    subgraph CalibrationAndRisk["Uncertainty & Risk Control"]
        Platt["Temperature Scaling (T ≈ 1.15)"]
        Conformal["Conformal Prediction Sets (AW-CRC, α=0.05)"]
        MCDropout["Monte Carlo Epistemic Uncertainty (σ²)"]
        Gate{"Review Gate"}
    end

    subgraph Explainability["Explainability & Telehealth"]
        GradCAM["Grad-CAM Saliency Maps"]
        Audit["Audit Logger & Database (SQLite/PostgreSQL)"]
        Escalate["Human Clinician Review Flag"]
        Pass["Validated Screening Report"]
    end

    UI -->|Upload Image| EXIF
    UI -.->|Zero-Egress Mode| EdgeONNX
    EXIF --> IQA --> Domain
    Domain -->|Verified Fundus| Router
    Router --> BackboneB4
    Router --> TriEns
    BackboneB4 --> SoftVote
    TriEns --> SoftVote
    SoftVote --> Platt --> Conformal --> MCDropout --> Gate
    Gate -->|Uncertainty > Threshold or Set > 1| Escalate
    Gate -->|High Confidence & Singleton Set| Pass
    BackboneB4 --> GradCAM
    GradCAM --> Pass
    Pass --> Audit
    Escalate --> Audit
```

---

## Quickstart Guides

### Path 1: Docker Compose (Recommended)

Run the full production stack (FastAPI backend + React frontend via Nginx) with isolated networking:

```bash
# Clone the repository
git clone https://github.com/AkashKundu114/OphthalmoAI.git
cd OphthalmoAI

# Generate secure random secret tokens
python scripts/gen_env.py

# Launch containers
docker compose up -d --build

# Verify container health
curl http://localhost:8000/health
# Access the web UI at http://localhost:3000
```

To shut down:
```bash
docker compose down
```

---

### Path 2: Local Python & Node Development

Run natively on Windows, macOS, or Linux using standard tools:

```bash
# 1. Backend environment setup
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Frontend setup
cd frontend
npm install
cd ..

# 3. Apply database migrations (1 Alembic revision: 0001_initial_schema.py, 5 tables;
#    3 newer ORM tables - tenants, api_keys, patient_appointments - need a follow-up migration)
alembic upgrade head

# 4. Run automated test suites (live Python 3.14.6: 314 passed, 2 skipped, 2 E2E failures
#    when local model checkpoints are absent across 39 backend test files + 23 frontend
#    Vitest unit tests across 5 files; historical baseline was 312 backend + 23 frontend = 335)
#    API surface exposes 58 unique route paths.
make test
# Or individually:
pytest tests/
cd frontend && npm test -- --run

# 5. Launch development services
# Terminal 1: Backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Frontend
cd frontend
npm run dev
```

---

### Path 3: Offline / Edge Screening Mode

In remote clinics or field screenings with zero internet connectivity:
1. Open the application in any modern browser.
2. The browser automatically downloads and caches the compiled ONNX model (`dist/assets/ort-wasm-simd-threaded.jsep-*.wasm` and `edge_model.onnx`).
3. Disconnect network access.
4. Fundus scans uploaded in Edge Mode execute 100% in-browser via WebAssembly with zero data transmitted over the network.

---

## Security, Privacy, and Compliance Architecture

- **Ephemeral In-Memory Processing**: By default, `PERSIST_SCANS=false`. Uploaded scans are evaluated in memory and discarded upon response completion.
- **EXIF Metadata Cleansing**: All images undergo metadata stripping (`backend/security.py`) to purge camera serial numbers, patient names, and embedded GPS coordinates.
- **Supply Chain Hardened**: Clean `pip-audit` scan (0 vulnerabilities) and zero critical `npm audit` advisories.
- **Strict Role-Based Access Control (RBAC)**: Enforced across clinical review endpoints (`clinician`, `admin`, `patient`).
- **Comprehensive Threat Documentation**: Review [`docs/PRIVACY.md`](docs/PRIVACY.md), [`docs/SAFETY_MECHANISMS.md`](docs/SAFETY_MECHANISMS.md), and [`docs/PRIVACY_POLICY.md`](docs/PRIVACY_POLICY.md).

---

## Technical Documentation and Evaluation Protocol

- **[Model Card (docs/MODEL_CARD.md)](docs/MODEL_CARD.md)**: Model specifications, training data, metrics, and calibration bounds.
- **[Intended Use & Clinical Scope (docs/INTENDED_USE.md)](docs/INTENDED_USE.md)**: Approved operational contexts, target populations, and user qualifications.
- **[Limitations & Failure Modes (docs/LIMITATIONS.md)](docs/LIMITATIONS.md)**: Anatomical edge cases, out-of-distribution behaviors, and sensor shift.
- **[Safety Mechanisms (docs/SAFETY_MECHANISMS.md)](docs/SAFETY_MECHANISMS.md)**: Deep dive into all 8 defensive runtime layers.
- **[Privacy Architecture (docs/PRIVACY.md)](docs/PRIVACY.md)**: Data lifecycle and non-compliance disclosures for HIPAA/GDPR/DPDP.
- **[Production & Cloud Deployment (docs/PRODUCTION.md)](docs/PRODUCTION.md)**: Container orchestration, Kubernetes manifests, and ONNX Runtime deployment.
- **[Reproducibility Protocol (docs/REPRODUCIBILITY.md)](docs/REPRODUCIBILITY.md)**: Deterministic evaluation seed matrices, hardware baselines, and benchmark verification.
- **[Project Roadmap (docs/ROADMAP.md)](docs/ROADMAP.md)**: Research and engineering development milestones.
- **[Pre-Registration Protocol (REMEDIATION/EVAL_PREREG.md)](REMEDIATION/EVAL_PREREG.md)**: Statistical pre-registration for empirical verification.
- **[Walkthrough Demo Script (REMEDIATION/DEMO_SCRIPT.md)](REMEDIATION/DEMO_SCRIPT.md)**: Step-by-step evaluator testing guide.
- **[Audit Reports Index (docs/audit-reports/README.md)](docs/audit-reports/README.md)**: Comprehensive repository audit logs, verification suites, and compliance matrices.

---

## Community, Contribution, and Citation

We welcome academic collaboration and code contributions:
- **[Contributing Guidelines (CONTRIBUTING.md)](CONTRIBUTING.md)**: PR standards, testing requirements, and style guides.
- **[Code of Conduct (CODE_OF_CONDUCT.md)](CODE_OF_CONDUCT.md)**: Standards for open, respectful collaboration.
- **[Security Policy (SECURITY.md)](SECURITY.md)**: Responsible vulnerability disclosure process.
- **[Support & Contact (.github/SUPPORT.md)](.github/SUPPORT.md)**: Assistance, academic correspondence, and issue tracking.

If referencing OphthalmoAI in academic work, please use the following citation format from [`CITATION.cff`](CITATION.cff):

```bibtex
@article{kundu2026ophthalmoai,
  title={Uncertainty-Aware Multi-Class Fundus Screening with Conformal Risk Sets and Evidential Bounds},
  author={Kundu, Akash},
  journal={Peer-reviewed biomedical informatics manuscript (in preparation)},
  year={2026},
  url={https://github.com/AkashKundu114/OphthalmoAI}
}
```

---

## License

Distributed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for details.  
Copyright &copy; 2026 Akash Kundu. All rights reserved.
