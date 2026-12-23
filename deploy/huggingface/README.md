---
title: OphthalmoAI API
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# OphthalmoAI Backend Inference Engine

Point-of-care retinal disease screening API powered by a Calibrated Tri-Backbone Soft Ensemble (DenseNet-201 + ConvNeXt-Small + EfficientNet-V2-M), Optical Aperture & Chromophore Domain Guardrails (OAC-DG), dedicated Grad-CAM saliency heatmaps (EfficientNet-B4), and a Red-Team hardened AI clinical assistant (Gemini 2.0 Flash).

### Key Highlights
- **89.77% Accuracy, 0.9914 Macro AUROC, 0.9034 Macro F1, 0.0263 ECE** (6-class meta-classifier on clean patient-level test split, $n = 2{,}249$; `soft_voting`: 89.42% / 0.9920 / 0.8993 / 0.0760). *(Separate 5-class `test_v2.csv`, $n = 1{,}389$: 98.70% / 0.9985 / 0.9803 / 0.0389. Legacy `n = 938` metrics invalidated due to 35.96% patient overlap.)*
- **Deterministic Non-Fundus Rejection**: Optical aperture and chromophore backscatter checks block non-medical imagery with HTTP 422.
- **Explainable Saliency**: High-resolution Grad-CAM overlays highlighting pathognomonic microvascular lesions.

### API Endpoints
- `GET /health` - Liveness health check
- `GET /ready` - Readiness check for models and database
- `POST /predict` - Retinal fundus disease screening, domain verification & Grad-CAM analysis
- `POST /api/v1/screen/async` - Asynchronous task queue yielding 202 job tickets
- `POST /chat` - Grounded clinical reasoning assistant with red-team guardrails
- `POST /api/v1/cases/similar` - CBMIR vector search for historical reference cases
- `GET /conditions` - List detectable retinal conditions (6 diagnostic classes)
- `GET /metrics` - Prometheus metrics exposition
- `GET /metrics/system` - Live hardware telemetry (VRAM, RAM, throughput)
- `GET /api/v1/traces/recent` - OpenTelemetry distributed span traces
