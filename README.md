# AI-Based Digital Learning Assistant — MLOps Project

[![MLOps CI/CD Pipeline](https://github.com/suhaybfr/ML-ops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/suhaybfr/ML-ops/actions)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-blue)](https://dagshub.com/suhaybfr/ML-ops.mlflow)
[![DVC](https://img.shields.io/badge/DVC-Versioned-9cf)](https://dagshub.com/suhaybfr/ML-ops.dvc)
[![Azure Container Apps](https://img.shields.io/badge/Azure-Live%20Cloud%20API-0078D4)](https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/tutor/)
[![Grafana Cloud](https://img.shields.io/badge/Grafana%20Cloud-27%20Panels-F46800)](https://steadycandy2312.grafana.net/d/student-perf-mlops)

## Overview

An end-to-end production **MLOps platform** and **AI-based digital learning assistant** that predicts student problem-attempt correctness (`correct` in `{0, 1}`) on the **ASSISTments Skill Builder** dataset (`525,534` rows) so a grounded Socratic tutor knows when a student is struggling (`correct == 0`, `needs_intervention == true`) and provides timely instructional support.

- **Live Student Study Room (`/tutor/`):** https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/tutor/
- **Live MLOps Console (`/console/`):** https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/console/
- **Live OpenAPI / Swagger Docs (`/docs`):** https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/docs
- **Live Grafana Cloud Dashboard:** https://steadycandy2312.grafana.net/d/student-perf-mlops
- **DAGsHub MLflow Tracking & Registry:** https://dagshub.com/suhaybfr/ML-ops.mlflow

### Lifecycle Across Phases

- **Phase 1 (Data, Features & Benchmarks):** DVC dataset/model versioning, unified 11-feature leakage-free contract (`src/features.py`), Logistic Regression / Random Forest / RBF-SVM training, multi-split & 5-fold cross-validation, and subgroup slice diagnostics (`src/evaluation.py`).
- **Phase 2 (Quality Gates, Model Registry, Serving, Docker & CI/CD):** 42-check Model-Risk & Calibration Quality Gate (`src/validate_model.py`), DAGsHub MLflow Model Registry (`src/register_model.py`), FastAPI + Pydantic 11-feature inference service (`app/main.py`) serving the **Champion Random Forest** (`models/baseline_model.pkl`), lean multi-stage Docker containerization, and GitHub Actions CI/CD.
- **Phase 3 (Productionization, Drift, Cloud & Governance):**
  - **Data & Model Drift (`src/monitoring.py`, `src/induce_drift.py`):** 11-feature covariate drift (Evidently / SciPy KS fallback) and concept/F1 degradation detection.
  - **Model Versioning & Shadow Challenger (`src/retrain.py`, `src/artifact_store.py`, `docs/MODEL_VERSIONING.md`):** Out-of-band scheduled retraining (`src/worker_retrain.py`), Shadow Challenger parallel scoring, side-by-side held-out + live comparison (`/models/candidate`), and human-approved Blue-Green promotion & rollback.
  - **Cloud Persistence & Socratic RAG Tutor (`sql/001_init_supabase.sql`, `app/pgvector_store.py`, `src/assessment.py`, `src/pdf_quiz_generator.py`):** Supabase PostgreSQL online Feature Store, `pgvector(384)` RAG retrieval, Gemini (`gemini-flash-lite-latest`), instant PDF practice quizzes, Shapley XAI (`/predict/explain`), and 9-check adversarial RAG eval gate (`src/evaluate_tutor.py`).
  - **Full-Pipeline Observability & Alerting (`monitoring/`, `src/grafana_push.py`, `src/alerts.py`):** 27-panel Grafana Cloud dashboard (OTLP pusher), PromQL alert rules, and deduplicated Gmail SMTP incident paging.
  - **Governance (`docs/MODEL_GOVERNANCE.md`, `src/security.py`):** Privacy/anonymization, anti-leakage guardrails, Class-0 fairness slices, admin key auth + rate limiting, and human-in-the-loop promotion control.

---

## Technology Stack

| Component | Tool |
|---|---|
| Language | Python (`3.11` in Docker/CI; `3.11–3.14` supported locally) |
| Data & ML | Pandas, NumPy (`>=2.0`), scikit-learn (`RandomForestClassifier`, `SVC`, `LogisticRegression`) |
| Dataset & Artifact Versioning | DVC + DAGsHub HTTP Remote, Azure Blob Storage (`src/artifact_store.py`) |
| Experiment Tracking & Model Registry | MLflow (`@champion` / `@challenger` aliases) on DAGsHub |
| Inference API & Console | FastAPI + Pydantic v2 + Uvicorn + MLOps Console (`/console/`) + Study Room (`/tutor/`) |
| Online Feature Store & Vector DB | Supabase PostgreSQL + `pgvector(384)` + Supabase Storage (`course-pdfs`) |
| LLM, RAG & XAI | Google Gemini (`google-genai` / `gemini-flash-lite-latest`), LlamaIndex, Monte-Carlo Shapley |
| Drift Detection & Retraining | Evidently AI + SciPy KS-test fallback (`src/monitoring.py`, `src/induce_drift.py`, `src/retrain.py`) |
| Observability & Alerting | Prometheus (`prometheus_client`), Grafana Cloud (OTLP JSON pusher, 27 panels), Gmail SMTP |
| Testing & Quality Gates | PyTest, `src/validate_model.py` (42 checks), `src/evaluate_tutor.py` (9 checks), Flake8 |
| Cloud Hosting & CI/CD | Azure Container Apps + Azure Container Apps Job (`infra/deploy_azure.sh`), GitHub Actions (6 jobs) + GHCR |

---

## Project Structure

```text
ML-ops/
├── .dvc/                               # DVC configuration (credentials in gitignored config.local)
├── .github/workflows/ci.yml            # 6-job CI/CD workflow (lint, gates, registry, docker, GHCR, Azure CD)
├── app/
│   ├── main.py                         # FastAPI 11-feature API, /predict/explain, shadow mode, /console/, /metrics
│   ├── tutor.py                        # Socratic RAG tutor router (Gemini + pgvector)
│   ├── pgvector_store.py               # Supabase pgvector(384) cosine-similarity store
│   ├── tutor_library.py                # Course PDF library management (Supabase Storage)
│   ├── tutor_ui.py                     # Static Study Room & MLOps Console mounts
│   └── static/tutor/                   # Study Room & MLOps Console HTML/CSS/JS frontend
├── data/
│   ├── raw/                            # Raw 525,534-row ASSISTments CSV (.dvc pointer)
│   ├── interim/                        # Cleaned intermediate dataset (.dvc pointer)
│   └── processed/                      # 17-column engineered_features.csv & train/test splits
├── docs/
│   ├── MLOPS_PROJECT_REPORT.md         # End-to-end production MLOps report & runbook
│   ├── MODEL_VERSIONING.md             # 5-layer versioning guide, lifecycle & justification
│   ├── MODEL_GOVERNANCE.md             # 5-pillar governance framework & justifications
│   ├── MODEL_VALIDATION.md             # Validation methodology, metrics & model comparison
│   ├── MLOPS_FLOW.md                   # Pipeline architecture & DVC workflow guide
│   ├── CLOUD_DEPLOYMENT_GUIDE.md       # Azure Container Apps, Grafana Cloud & Gmail setup
│   └── END_TO_END_TEST_GUIDE.md        # Complete live & offline QA verification checklist
├── infra/
│   └── deploy_azure.sh                 # Idempotent Azure Container Apps + Job provisioning script
├── models/                             # DVC-tracked serialized models (baseline_model.pkl immutable)
├── monitoring/
│   ├── grafana/dashboards/             # 27-panel 5-row MLOps Grafana dashboard JSON
│   ├── grafana-cloud/                  # Grafana Alloy scrape configuration
│   └── prometheus/                     # prometheus.yml & alert_rules.yml (serving + drift + SLA alerts)
├── notebooks/                          # Exploratory & baseline modelling notebooks
├── reports/                            # Git-tracked metrics, slice diagnostics, CV tables & figures
├── scripts/                            # Cloud comparison, Grafana dashboard publisher & simulation scripts
├── sql/
│   └── 001_init_supabase.sql           # Idempotent Supabase Postgres + pgvector schema (7 tables)
├── src/
│   ├── features.py                     # Canonical 11-feature schema & anti-leakage guardrails
│   ├── prepare.py                      # Stratified 80k/20k split & attempt_count capping
│   ├── train.py / train_svm.py         # Baseline RF, LogReg & RBF-SVM training + MLflow logging
│   ├── experiments.py / evaluation.py  # Multi-split CV comparison, Brier calibration & slice checks
│   ├── validate_model.py               # 42-check Model-Risk, Calibration & Latency Quality Gate
│   ├── register_model.py               # MLflow Model Registry registration & @champion promotion
│   ├── monitoring.py                   # 11-feature covariate & concept drift detection (Evidently / KS)
│   ├── induce_drift.py                 # Controlled data & concept drift induction utility
│   ├── retrain.py / worker_retrain.py  # Drift-gated retraining, Shadow Challenger & Azure Job worker
│   ├── assessment.py                   # Real-time 11-feature computation & 3-tier intervention policy
│   ├── pdf_quiz_generator.py           # Instant 4-MCQ Socratic quiz generator from uploaded PDFs
│   ├── evaluate_tutor.py               # 9-check Socratic Adversarial & Citation Eval Gate
│   ├── storage.py / artifact_store.py  # Supabase Postgres + Azure Blob Storage abstractions
│   ├── security.py                     # ADMIN_API_KEY auth & sliding-window IP rate limiter
│   ├── alerts.py / grafana_push.py     # Deduplicated Gmail SMTP paging & OTLP Grafana Cloud pusher
│   ├── telemetry.py / latency_tracker.py
│   └── utils.py                        # DAGsHub MLflow setup, offline fallback & MLmodel upload
├── tests/                              # Offline-safe PyTest suites (pipeline, drift, RAG, security, storage)
├── Dockerfile                          # Multi-stage slim FastAPI runtime image
├── docker-compose.yml                  # Local API + optional Phase 3 monitoring profiles
├── dvc.yaml / dvc.lock / params.yaml   # Reproducible DVC pipeline stages & hyperparameters
├── requirements.txt                    # Full dev, training & test dependencies (Python 3.11–3.14)
└── requirements-serving.txt            # Lean runtime dependencies for Docker serving
```

---

## Documentation Index

| Document | Purpose |
|---|---|
| [docs/MLOPS_PROJECT_REPORT.md](docs/MLOPS_PROJECT_REPORT.md) | Full production cloud report, architecture diagram & operational runbook |
| [docs/MODEL_VERSIONING.md](docs/MODEL_VERSIONING.md) | 5-layer model versioning architecture, promotion/rollback & justification |
| [docs/MODEL_GOVERNANCE.md](docs/MODEL_GOVERNANCE.md) | 5-pillar governance framework (privacy, anti-leakage, fairness, CI, RAG safety) |
| [docs/MODEL_VALIDATION.md](docs/MODEL_VALIDATION.md) | Model selection, 8 metrics, Brier calibration & subgroup slice diagnostics |
| [docs/MLOPS_FLOW.md](docs/MLOPS_FLOW.md) | End-to-end Git, DVC & MLflow workflow guide |
| [docs/CLOUD_DEPLOYMENT_GUIDE.md](docs/CLOUD_DEPLOYMENT_GUIDE.md) | Azure Container Apps, Grafana Cloud & Gmail SMTP deployment guide |
| [docs/END_TO_END_TEST_GUIDE.md](docs/END_TO_END_TEST_GUIDE.md) | Step-by-step QA test script across Study Room, Console & Alerts |

---

## Quick Start

### 1. Install dependencies & pull DVC artifacts

`requirements.txt` uses PEP 508 environment markers, so the same file works across both **Linux** and **Windows** (Python 3.11–3.14):

```bash
git clone https://github.com/suhaybfr/ML-ops.git
cd ML-ops

python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
dvc pull
```

### 2. Run Quality Gates, Drift Induction & Tests

```bash
# 42-check Model-Risk & Latency Gate
python -m src.validate_model --require-artifact

# 9-check Socratic Adversarial & RAG Eval Gate (offline CI mode)
python -m src.evaluate_tutor

# Verify MLflow Model Registry @champion
python -m src.register_model --verify-only

# Induce 11-feature covariate + concept drift and run monitoring
python src/induce_drift.py --input data/processed/test.csv --model models/baseline_model.pkl --run-monitoring --no-mlflow

# Run full offline test suite
pytest tests/ -v
```

### 3. Run the FastAPI Service (Local or Docker)

#### Option A — Pull & Run the Pre-Built Container Image (No Repo Clone Required)

**Linux (Ubuntu / Debian):**
```bash
sudo docker pull ghcr.io/suhaybfr/student-performance-predictor:latest
sudo docker run --rm -p 8000:8000 --name student-api ghcr.io/suhaybfr/student-performance-predictor:latest
```

**Windows (PowerShell or Command Prompt with Docker Desktop running):**
```powershell
docker pull ghcr.io/suhaybfr/student-performance-predictor:latest
docker run --rm -p 8000:8000 --name student-api ghcr.io/suhaybfr/student-performance-predictor:latest
```

Open **http://localhost:8000/docs** (Swagger UI), **http://localhost:8000/tutor/** (Study Room), or **http://localhost:8000/console/** (MLOps Console).

#### Option B — Run from Source or Docker Compose

```bash
# Local Uvicorn server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Containerized API service built from local source
docker compose up --build

# Optional local Prometheus + Grafana monitoring profile
docker compose --profile monitoring up --build -d
docker compose --profile full up --build -d
```

---

## Key API Endpoints (`app/main.py`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness and model-readiness probe |
| `GET` | `/model/info` | Deployed model metadata, version & 11-feature contract |
| `GET` | `/metrics` | Prometheus metrics exposition (`ADMIN_API_KEY` protected when set) |
| `POST` | `/predict` | Single student-attempt prediction (`11` engineered features) |
| `POST` | `/predict/batch` | Vectorized batch predictions (up to `1,000` attempts) |
| `POST` | `/predict/explain` | Monte-Carlo Shapley feature attributions for a prediction |
| `GET` | `/models/comparison`, `/models/candidate` | RF vs. SVM vs. LogReg benchmarks & live Shadow Challenger comparison |
| `POST` | `/model/retrain`, `/model/shadow/*`, `/model/reload` | Trigger retraining, promote/reject candidate, or hot-reload/rollback |
| `POST` | `/telemetry/simulate`, `/telemetry/reset` | Simulate normal/drifted student batches or reset demo state |
| `GET/POST` | `/tutor/*`, `/assessment/*` | Interactive Digital Literacy Study Room, PDF library & Socratic RAG tutor |

### Canonical 11-Feature Request & Response (`POST /predict`)

All predictions strictly validate the 11 leakage-free `ENGINEERED_FEATURES` defined in `src/features.py` (unknown, missing, or leaky fields such as `first_try_correct` return HTTP `422`):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "log_opportunity": 2.3979,
    "attempt_count": 1.0,
    "hint_count": 0.0,
    "bottom_hint": 0,
    "hint_ratio": 0.0,
    "user_prev_acc": 0.78,
    "problem_difficulty": 0.71,
    "skill_difficulty": 0.68,
    "is_skill_unmapped": 0,
    "log_response_time": 9.62,
    "is_rapid_guess": 0
  }'
```

```json
{
  "prediction": 1,
  "probability": 0.9476,
  "needs_intervention": false,
  "confidence": 0.9476,
  "label": "Correct",
  "model_version": "random_forest_baseline_v2"
}
```

---

## Validated Benchmark Results & Model Registry

All models are trained and evaluated on the unified 11 engineered features (`log_opportunity`, `attempt_count`, `hint_count`, `bottom_hint`, `hint_ratio`, `user_prev_acc`, `problem_difficulty`, `skill_difficulty`, `is_skill_unmapped`, `log_response_time`, `is_rapid_guess`) and logged to the `student_performance_baseline` experiment on DAGsHub MLflow.

### Full-Split Hold-Out Evaluation (`80,000` train / `20,000` test)

| Model | Artifact | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC | MCC | Brier | Class-0 Recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Random Forest (Champion)** | `models/baseline_model.pkl` | **0.9468** | **0.9305** | **0.9960** | **0.9621** | **0.9362** | **0.9773** | **0.9876** | **0.8785** | **0.0434** | **0.8423** |
| **RBF-kernel SVM** (`30k` train cap) | `models/svm_model.pkl` | 0.9288 | 0.9107 | 0.9924 | 0.9498 | 0.9135 | 0.9313 | 0.9183 | 0.8369 | — | 0.7938 |
| **Logistic Regression** (`balanced`) | `models/logreg_baseline.pkl` | 0.8917 | 0.9188 | 0.9221 | 0.9204 | 0.8754 | 0.9404 | 0.9614 | 0.7509 | 0.0821 | 0.8272 |

### 30k-Capped Multi-Split (`80/20`) & 5-Fold Cross-Validation Suite (`src/experiments.py`)

| Model | 80/20 Accuracy | 80/20 F1 | 80/20 ROC-AUC | 80/20 MCC | 5-Fold CV F1 | 5-Fold CV ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.9435** | **0.9598** | **0.9742** | **0.8707** | **0.9611 ± 0.0016** | **0.9759 ± 0.0018** |
| **RBF-kernel SVM** | 0.9259 | 0.9478 | 0.9259 | 0.8300 | 0.9491 ± 0.0014 | 0.9291 ± 0.0028 |
| **Logistic Regression** | 0.9085 | 0.9353 | 0.9338 | 0.7869 | 0.9378 ± 0.0021 | 0.9375 ± 0.0031 |

### MLflow Model Registry (`src/register_model.py`)
- **Registered Model:** `student_performance_predictor` (aliases `@champion` / `@challenger`)
- **Baseline Source Run:** `random_forest_baseline_v2` (`160e5351896f46e6b359316808177e86`, `runs:/160e5351896f46e6b359316808177e86/model`)
- Register or verify via CLI:
  ```bash
  python -m src.register_model
  python -m src.register_model --verify-only
  ```

---

## CI/CD Pipeline (`.github/workflows/ci.yml`)

Six automated jobs run on push/PR:

```text
lint-and-test (flake8 + offline model gate + offline RAG eval gate + unit PyTest)
    └── model-gate-and-registry (DVC pull + 42-check gate + full PyTest + MLflow Registry check)
            ├── docker-build (slim image + 11-feature /predict & offline tutor smoke tests)
            │       └── docker-push (GHCR :latest + :sha-<short>)
            │               └── deploy-azure (Azure Container Apps API + retrain worker CD + /health)
            └── metrics-comment (PR champion summary)
```

### Required GitHub Actions Secrets

| Secret | Purpose |
|---|---|
| `DAGSHUB_USERNAME` / `DAGSHUB_PASSWORD` | DVC remote & MLflow authentication |
| `AZURE_CREDENTIALS` | Azure Service Principal JSON for automated Azure Container Apps CD |
| `DOCKER_USERNAME` / `DOCKER_PASSWORD` | Optional Docker Hub push (GHCR uses built-in `GITHUB_TOKEN`) |

---

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/baseline_model.pkl` | Path to local DVC-tracked baseline model artifact |
| `MLFLOW_MODEL_URI` | _(unset)_ | Optional MLflow Registry URI (`models:/student_performance_predictor@champion`) |
| `DATABASE_URL` | _(unset)_ | Supabase PostgreSQL + `pgvector` connection string (falls back to local CSVs when unset) |
| `AZURE_STORAGE_CONNECTION_STRING` | _(unset)_ | Azure Blob Storage connection for durable promoted `.pkl` artifacts |
| `ADMIN_API_KEY` | _(unset)_ | Protects privileged ops/retrain/metrics routes when set |
| `GOOGLE_API_KEY` | _(unset)_ | Gemini API key for `/tutor/*` & PDF quiz endpoints (`GEMINI_MODEL=gemini-flash-lite-latest`) |
| `GRAFANA_OTLP_ENDPOINT` / `GRAFANA_OTLP_TOKEN` | _(unset)_ | Grafana Cloud OTLP metrics push credentials (`src/grafana_push.py`) |
| `SMTP_HOST` / `SMTP_USER` / `SMTP_PASSWORD` / `ALERT_EMAIL_TO` | _(unset)_ | Gmail SMTP incident & resolution alert paging (`src/alerts.py`) |

---

## Contributors

* **Suhayb** ([@suhaybfr](https://github.com/suhaybfr)) — Project Lead, Cloud Architecture (Azure/Supabase/Grafana), MLOps Console, Shadow Challenger & Serving
* **Monica** ([@monicaguru10](https://github.com/monicaguru10)) — CI/CD Pipeline, MLflow Artifact Logging & Phase 3 Data/Model Drift Monitoring & Alerting
* **Neetu** ([@aekaboteneetu](https://github.com/aekaboteneetu)) — DVC Dataset Tracking, Feature Engineering Mapping, Governance Framework & Documentation
* **Akhilesh** ([@akhileshchandaluri](https://github.com/akhileshchandaluri)) — Baseline Modeling, Course PDF Library & Study Room Q&A, Model Versioning Guide
