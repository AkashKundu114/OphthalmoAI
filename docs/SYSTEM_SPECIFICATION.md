# OphthalmoAI: System Specification & Architecture

## 1. System Summary
OphthalmoAI is a clinical decision-support and retinal disease screening platform for color fundus photography. The platform combines a Calibrated Tri-Backbone Deep Vision Ensemble with Explainable AI (Grad-CAM saliency), Conformal Risk Control, and an AI Clinical Assistant with dual Public and Academic/Clinical interfaces.

---

## 2. Target Diagnostic Taxonomy (6 Retinal Classes)
1. **Normal (Healthy Fundus)**: Clear retina, healthy macula, well-defined optic disc margins.
2. **Diabetic Retinopathy (DR)**: Microaneurysms, hemorrhages, lipid exudates, neovascularization (ICD-10: E11.319).
3. **Glaucoma**: Pathological optic cup-to-disc ratio enlargement, neuroretinal rim thinning (ICD-10: H40.9).
4. **Cataract (Media Opacity)**: Fundus obscuration and vascular haze secondary to crystalline lens opacity (ICD-10: H25.9).
5. **Age-related Macular Degeneration (AMD)**: Drusen deposits, geographic atrophy, choroidal neovascularization (ICD-10: H35.30).
6. **Hypertensive Retinopathy / Pathological Myopia**: Arteriolar narrowing, AV nicking, flame hemorrhages, myopic staphyloma (ICD-10: H35.00).

---

## 3. Deep Learning Inference Pipeline
- **Backbone Architectures**:
  - **DenseNet-201**: Dense feature-reuse network (201 layers, 20.0M parameters), capturing fine retinal microvasculature.
  - **ConvNeXt-Small**: Modern pure-convolutional network with $7 \times 7$ depthwise convolutions and inverted bottleneck design (50.2M parameters).
  - **EfficientNet-V2-M**: Progressive-learning neural architecture with Fused-MBConv layers (54.1M parameters).
  - **EfficientNet-B4**: Dedicated high-resolution backbone for pixel-aligned Grad-CAM saliency heatmaps (19.3M parameters).
- **Ensemble Strategy**: Soft-voting with Platt temperature scaling. Each backbone's logits are divided by its empirical validation temperature $T_m^*$ prior to softmax probability averaging:
  $$P_{\text{ensemble}}(y = c \mid X) = \frac{1}{M} \sum_{m=1}^{M} \text{softmax}\left(\frac{z_m(X)}{T_m^*}\right)_c$$
- **Explainability**: Dedicated Grad-CAM heatmap extraction from EfficientNet-B4 top convolutional feature maps, blended with viridis colormap over fundus imagery with anatomical energy grounding ($\eta_{\text{macula}}, \eta_{\text{disc}}$).
- **Pre-Inference Guardrails**: Optical Aperture & Chromophore Domain Validator (OAC-DG) rejecting non-fundus photographs deterministically with HTTP 422.

---

## 4. Software Architecture & API
- **Backend**: FastAPI (Python 3.10+ / 3.14), PyTorch (CUDA 12.x / FP16 Mixed Precision & BF16 Native), ONNX Runtime FP16 serving engine, SQLAlchemy (asyncpg + aiosqlite), Alembic migrations, SlowAPI rate limiting, Structlog structured logging, OpenTelemetry distributed tracing, and Prometheus metrics exposition.
- **Frontend**: React 19 SPA, Tailwind CSS, Vite 7, Lucide Icons, jsPDF clinical report generator with side-by-side fundus and Grad-CAM embeddings, and HTML5 Canvas offline edge screening engine.
- **Audience Mode**:
  - **Public View**: Plain-language explanations, urgency badges, patient action steps, and doctor consultation checklists.
  - **Academic / Clinical View**: Deep statistical metrics (AUROC, Macro F1, ECE, temperature $T$), raw probability distributions, 1-click BibTeX citation, and tensor JSON export.
- **Enterprise Capabilities & Measured Serving:**
  - **Measured Latency (`REMEDIATION/logs/benchmark_latency.log`, 2026-10-30):** EfficientNet-B4 CUDA p50 **`29.01 ms`** (`36.6 FPS`), Tri-Backbone Ensemble CUDA p50 **`72.66 ms`** (`14.0 FPS`), ONNX Edge CPU p50 **`1.43 ms`** (`686.8 FPS`). Real CPU ONNX (`docs/benchmarks/onnx_benchmark_results.json`): p50 **`2.53 ms`**, **`368.3 QPS`**. *(Earlier `181.0 ms`, `84.2 ms`, `56.56 ms`, `17.3 QPS` figures are synthetic fallback estimates from `"is_synthetic": true` in `backend/onnx_inference.py`.)*
  - **Optical Guardrail Latency:** **`6.35 ms` p50 / `7.22 ms` p95 CPU** (`research/results/guardrail_stress_benchmark.json`), HTTP `422`.
  - **API & Migrations:** **58 unique API route paths**; **1 Alembic revision (`0001_initial_schema.py`, 5 tables)** with 3 newer ORM tables (`tenants`, `api_keys`, `patient_appointments`) needing a follow-up migration.
  - **Asynchronous Task Queue**: `POST /api/v1/screen/async` with `202 Accepted` tickets and live WebSocket stage telemetry (`/ws/jobs/{id}`).
  - **Color Constancy Domain Adaptation**: Reinhard $L\alpha\beta$ color normalization neutralizing optical sensor drift.
  - **Content-Based Medical Image Retrieval (CBMIR)**: 512-dim visual embedding cosine vector search retrieving multimodal ophthalmic & OCT-confirmed reference cases.
  - **Demographic Fairness Audit**: EEOC 4/5ths compliant slice auditor across age cohorts and optical quality grades.
  - **Multi-Tenant Clinic RLS Isolation**: Cryptographic tenant boundaries with automated SQL row-level filters.
- **Interactive Architecture Map**: An interactive, standalone system architecture diagram generated via Archify is available at [`docs/architecture.html`](architecture.html) (featuring pan/zoom, node/route inspection, search (`/`), trace (`R`), presentation mode (`F`), and theme toggle (`T`)).

---

## 5. Verification & Quality Assurance Checklist
- [x] Preprocessing: Ben Graham circular illumination subtraction at $384 \times 384$.
- [x] Multi-backbone weights loaded at backend startup with graceful single-model fallback.
- [x] Platt temperature scaling calibrated across shipped 6-class backbones (`models/calibration.json`, $T \in [1.1707, 1.2099]$).
- [x] Clean 6-class patient-level test split ($n=2{,}249$): meta-classifier **89.77% Accuracy**, **0.9914 Macro AUROC**, **0.9034 Macro F1**, **0.0263 equal-width ECE** (`soft_voting`: 89.42% / 0.9920 / 0.8993 / 0.0760). Separate 5-class `test_v2.csv` ($n=1{,}389$): **98.70% / 0.9985 / 0.9803 / 0.0389**. *(Legacy `n=938` metrics invalidated due to 35.96% patient overlap; `0.0644`/`0.0381` ECE retired.)*
- [x] Pre-inference Retinal Domain Guardrails blocking non-fundus uploads with HTTP `422` (`6.35 ms` p50 / `7.22 ms` p95 CPU).
- [x] Red-Team audited chatbot defenses against jailbreaks and off-topic prompts.
- [x] Measured ONNX CPU latency (`1.43 ms` p50 / `686.8 FPS` in `benchmark_latency.log`; `2.53 ms` p50 / `368.3 QPS` in `onnx_benchmark_results.json`).
- [x] Zero console warnings and passing production builds (`npm run build`).
- [x] Automated test suite: **314 passed, 2 skipped, 2 E2E failures when local checkpoints are absent** (39 backend files, Python 3.14.6) + **23 frontend Vitest tests** (5 files; historical baseline was 312 + 23 = 335).
- [x] Interactive Archify architecture validation map verified at `docs/architecture.html`.

