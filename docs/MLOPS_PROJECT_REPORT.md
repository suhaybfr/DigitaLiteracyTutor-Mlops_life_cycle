# AI-Based Digital Literacy Assistant — End-to-End Production MLOps Report

**Repository:** `github.com/suhaybfr/ML-ops`  
**Live Cloud API & Study Room:** `https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/tutor/`  
**Live OpenAPI / Swagger Docs:** `https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/docs`  
**Live Observability Dashboard:** `https://steadycandy2312.grafana.net/d/student-perf-mlops`  
**Experiment Tracking & Registry:** `https://dagshub.com/suhaybfr/ML-ops.mlflow`

---

## 1. Executive Summary

The **AI-Based Digital Literacy Assistant** is a production-deployed, end-to-end MLOps platform that predicts whether a student will answer a Digital Literacy assessment item correctly (`correct = 1`) or is struggling and requires pedagogical intervention (`correct = 0`, `needs_intervention = true`).

Every live prediction is:
1. **Computed from 11 leakage-free behavioral and contextual features** engineered in real time from student assessment telemetry and persisted in an online PostgreSQL Feature Store (Supabase).
2. **Explained via Monte-Carlo Shapley attributions** (`/predict/explain`) so educators and students see *why* intervention was triggered.
3. **Routed through a 3-tier intervention policy** to a **grounded Socratic RAG Tutor** powered by Gemini (`gemini-flash-lite-latest`) and Supabase `pgvector(384)`, which guides struggling learners with hints and citations without ever revealing direct answers.
4. **Continuously monitored for covariate and concept drift** (Evidently / SciPy KS tests), automatically retrained out-of-band in **Shadow Challenger Mode**, gated by a **42-check model-risk quality gate** and a **9-check Socratic adversarial RAG eval gate**, versioned in **DVC**, **MLflow Model Registry**, and **Azure Blob Storage**, and observed live via **Grafana Cloud**, **Discord**, and **Gmail SMTP** alerting.

---

## 2. Production Cloud Architecture

```mermaid
flowchart LR
    User["Student / Educator Browser"] -->|"HTTPS"| ACA["Azure Container Apps<br/>student-performance-api<br/>(FastAPI + RF Champion + RAG Tutor)"]
    ACA -->|"Online Feature Store & Telemetry"| SupaDB["Supabase PostgreSQL<br/>(7 Tables)"]
    ACA -->|"384-d Cosine Search"| PGVec["Supabase pgvector<br/>(rag_chunks)"]
    ACA -->|"Course PDFs"| SupaStore["Supabase Storage<br/>(course-pdfs)"]
    ACA -->|"Grounded Socratic Generation"| Gemini["Google Gemini API<br/>(gemini-flash-lite-latest)"]
    ACA -->|"Versioned .pkl Artifacts"| Blob["Azure Blob Storage<br/>(mlopsmodels77144b/models)"]
    ACA -->|"OTLP/HTTP JSON (20s)"| Grafana["Grafana Cloud<br/>(27 Panels + 6 Alert Rules)"]
    ACA -->|"Drift / Gate / Promotion Alerts"| Alerts["Discord Webhook + Gmail SMTP"]
    Grafana -->|"SLA / Drift / APIDown Alerts"| Alerts

    Cron["Azure Container Apps Job<br/>student-retrain-worker (0 */6 * * *)"] -->|"Read Live Window"| SupaDB
    Cron -->|"42-Check Gate + Log Run"| MLflow["DAGsHub MLflow<br/>(@champion / @challenger)"]
    Cron -->|"Upload Candidate .pkl"| Blob
    Cron -->|"Deploy Shadow Challenger"| ACA

    GH["GitHub Actions CI/CD<br/>(6 Jobs)"] -->|"DVC Pull + Gates + Docker Build"| GHCR["GitHub Container Registry<br/>(ghcr.io/suhaybfr/...)"]
    GH -->|"Automated CD Rollout"| ACA
```

### Cloud Stack Summary

| Layer | Technology / Service | Purpose |
|---|---|---|
| **Serving Compute** | Azure Container Apps (`student-performance-api`, `uaenorth`) | Autoscaling HTTPS FastAPI inference & RAG service (`minReplicas: 0` scale-to-zero, `maxReplicas: 2`) |
| **Scheduled Retraining** | Azure Container Apps Job (`student-retrain-worker`, `mlops-jobs-env`) | Out-of-band retraining every 6 hours (`0 */6 * * *`) in Shadow Challenger Mode |
| **Operational DB & Feature Store** | Supabase PostgreSQL (`ap-south-1` Mumbai, co-located near Azure `uaenorth`) | 7 tables: `students`, `assessment_items`, `interaction_events`, `drift_snapshots`, `retrain_runs`, `rag_documents`, `rag_chunks` |
| **Vector Database & PDF Store** | Supabase `pgvector(384)` + Supabase Storage (`course-pdfs`) | Persistent 384-dimensional cosine-similarity RAG retrieval and course handout PDF storage |
| **Model Artifact Store** | Azure Blob Storage (`mlopsmodels77144b/models`) | Durable versioned `.pkl` champion & challenger storage (immutable `baseline_model.pkl`) |
| **Experiment Tracking & Registry** | DAGsHub MLflow + DVC | Full run lineage (`ModelSignature`, `input_example`, `.pkl` + `model/` bundle), `@champion` / `@challenger` aliases, DVC dataset/model versioning |
| **LLM & RAG Framework** | `google-genai` + `llama-index-llms-google-genai` (`gemini-flash-lite-latest`) | Slim Python 3.11 Socratic tutor with zero deprecated SDKs and zero PyTorch/CUDA bloat |
| **Observability & Alerting** | Grafana Cloud (`steadycandy2312.grafana.net`) + Discord Webhook + Gmail SMTP | 27-panel MLOps dashboard, 6 Grafana Cloud alert rules, live OTLP push every 20s, and dual Discord/Email paging |
| **CI/CD Automation** | GitHub Actions (`.github/workflows/ci.yml`) + GHCR | 6-job pipeline: lint, offline & DVC quality gates, adversarial tutor eval, Docker smoke test, GHCR publish, and automated Azure CD |

---

## 3. Core MLOps Phases (Phases 1–3)

### Phase 1 — Leakage-Free Data Engineering & Baseline Model
- Engineered **11 canonical, leakage-free features** (`src/features.py`) from the ASSISTments Skill Builder pipeline:
  `log_opportunity`, `attempt_count`, `hint_count`, `bottom_hint`, `hint_ratio`, `user_prev_acc`, `problem_difficulty`, `skill_difficulty`, `is_skill_unmapped`, `log_response_time`, `is_rapid_guess`.
- Reproducible data and training pipeline managed via **DVC** (`dvc.yaml`, `params.yaml`) with remote artifact storage on DAGsHub.
- Trained and preserved the **Random Forest Champion** (`models/baseline_model.pkl`, `random_forest_baseline_v2`) with full MLflow logging (`src/utils.py`: parameters, metrics, tags, `ModelSignature`, `input_example`, and both `.pkl` and `model/` artifacts).

#### Champion Offline Benchmark Performance
| Metric | Champion Value (`random_forest_baseline_v2`) |
|---|---|
| **Accuracy** | `94.68%` |
| **F1-Score** | `96.21%` |
| **ROC-AUC** | `97.73%` |
| **Matthews Correlation Coefficient (MCC)** | `0.8785` |
| **Brier Calibration Score** *(lower is better)* | `0.0434` |
| **Class-0 Struggling Student Recall** | `84.23%` |
| **Quality Gate Status** | **42 / 42 Checks Passed** |

### Phase 2 — Automated Model-Risk Gate, Registry & Containerized Serving
- **42-Check Model Quality Gate (`src/validate_model.py`):** Enforces minimum thresholds across overall classification metrics, struggling-student (Class-0) recall, calibration (Brier score), subgroup/slice performance (`mapped_skills`, `unmapped_skills`, rapid-guess cohorts), and inference latency SLAs.
- **MLflow Model Registry (`src/register_model.py`):** Idempotent model registration into `student_performance_predictor` on DAGsHub with guarded `@champion` / `@challenger` alias promotion.
- **FastAPI Serving Layer (`app/main.py`):** Exposes `/health`, `/model/info`, `/predict`, `/predict/batch`, `/predict/explain` (Monte-Carlo Shapley attributions), `/metrics`, `/model/reload`, and interactive tutor/assessment endpoints inside a slim Python 3.11 Docker image (`Dockerfile`).

### Phase 3 — Drift Monitoring, Automated Retraining & Observability
- **Covariate & Concept Drift (`src/monitoring.py`):** Dual-engine monitoring (Evidently `DataDriftPreset` + SciPy two-sample KS fallback) across all 11 engineered features plus live F1 and Class-0 recall drop detection. Hardened against unlabeled (`NaN`) target rows and duplicate snapshot writes.
- **Drift-Gated Retraining (`src/retrain.py`):** Trains a candidate Random Forest on combined reference + adapted live telemetry, validates against the 42-check gate, adapts `active_reference.csv` without replacement (preventing statistical power inflation on small cohorts), logs to MLflow, and supports zero-downtime hot-reload or Shadow Challenger deployment.
- **Prometheus & Grafana Stack (`monitoring/`):** 27-panel 5-row dashboard (`mlops_dashboard.json`) covering Pipeline Health, Champion Quality, Live Serving Telemetry, Data/Model Drift & Alerts, and Retraining & RAG Tutor Observability, backed by 9 PromQL alert rules (`alert_rules.yml`).

---

## 4. Production Cloud Upgrade (Milestones 1–5)

### Milestone 1 — Cloud Persistence, Online Feature Store & `pgvector` RAG
- Authored idempotent Postgres schema (`sql/001_init_supabase.sql`) creating the `vector` extension and 7 operational tables in Supabase.
- Built dual-mode storage abstraction (`src/storage.py`: `PostgresStorageBackend` with PgBouncer-safe `prepare_threshold=None` + `LocalStorageBackend` CSV fallback for offline CI) and `SupabaseObjectStorage` for course PDFs.
- Built `PgVectorTutorStore` (`app/pgvector_store.py`) performing 384-dimensional cosine-similarity retrieval (`<=>`) with strict HTTP 500 error propagation on internal failures.

### Milestone 2 — Real Interactive Student Assessment Loop
- Authored 18 calibrated Digital Literacy assessment items across 5 skills (`src/assessment.py`: Phishing & Cyber Hygiene, Source Credibility, Digital Privacy, Search Strategies, Software Navigation) seeded into Supabase `assessment_items` without leaking `correct_answer` to clients.
- Built automated live 11-feature computation (`compute_11_engineered_features`) from real student clicks, response timing, hint usage, and online Feature Store accuracy/opportunity history.
- Implemented a **3-tier intervention policy** (`mastery` >= 0.50, `light_support` 0.25–0.50, `tutor_intervention` < 0.25 or bottom-out hint or >= 2 wrong attempts) and a crisp monochrome Study Room UI (`app/static/tutor/{index.html,study.css,study.js}`) with Start/Pause/End Quiz lifecycle, manual question advancement, and unified XAI verdict cards.

### Milestone 3 — API Security, Out-of-Band Worker & Shadow Challenger Mode
- **Security (`src/security.py`):** `ADMIN_API_KEY` protection (`X-API-Key` or `Authorization: Bearer`) on all privileged endpoints (`/metrics`, `/model/reload`, `/model/retrain*`, `/model/shadow/*`, `/telemetry/reset`, `/telemetry/simulate`, `/alerts/test`) plus sliding-window rate limiting (`429` + `Retry-After`) on `/tutor/ask` and `/tutor/documents`.
- **Out-of-Band Retraining (`src/worker_retrain.py`) & Artifact Store (`src/artifact_store.py`):** Decouples model retraining from the FastAPI inference thread via async background jobs and a standalone scheduled Azure Container Apps Job, uploading versioned `.pkl` artifacts to Azure Blob Storage.
- **Shadow Challenger Mode & Blue-Green Promotion:** Scores live requests silently in parallel against the `@challenger` model, tracks `shadow_disagreement_rate`, `challenger_live_f1`, and `champion_live_f1` in Prometheus, and supports one-click Blue-Green promotion syncing `@champion` in MLflow.

### Milestone 4 — RAG Observability, Relevance Floor & Adversarial Eval Gate
- Added RAG telemetry metrics (`tutor_tokens_total{token_type}`, `tutor_retrieval_top_similarity`, `tutor_chunks_filtered_total`) and minimum similarity filtering (`TUTOR_MIN_SIMILARITY=0.20`) to prevent hallucinated context grounding.
- Built the **9-check Socratic Tutor Adversarial & Citation Eval Gate (`src/evaluate_tutor.py`)**, covering jailbreaks (direct-answer requests, authority spoofing, prompt injection), password safety, off-topic redirection, citation faithfulness, relevance floor enforcement, hard HTTP 500 contract, and P95 latency SLA.
  - **Live Gemini Verification:** **9 / 9 Passed** (`p95 = 2530.28 ms`).
- Implemented **Full Demo Reset** (`include_demo_artifacts=true`), cleanly wiping Supabase demo rows, uploaded PDFs, Shadow Challenger state, local retrained artifacts, non-baseline Azure Blob `.pkl` files, and MLflow demo versions while preserving the immutable baseline champion.

### Milestone 5 — Production Cloud Cutover, Automated CD & Dual Alerting
- **Azure Deployment Script (`infra/deploy_azure.sh`):** Idempotent Bash deployment provisioning `mlops-aca-env`, `mlops-jobs-env` (`WorkloadProfiles`), `student-performance-api`, and `student-retrain-worker` with `--no-wait` polling and scale-to-zero (`minReplicas: 0`) for \$0/hr idle cost.
- **6-Job GitHub Actions CI/CD Pipeline (`.github/workflows/ci.yml`):**
  1. `Lint & Unit PyTest` (`flake8`, offline Model-Risk gate, offline Socratic Tutor Eval gate, self-contained unit tests)
  2. `DVC Pull, Model Gate & Registry Check` (DVC pull, 42-check gate, full 81+ PyTest suite against real artifacts, DAGsHub MLflow verification)
  3. `Docker Build & Smoke Test` (slim container build + 11-feature RF & offline tutor smoke tests)
  4. `Push Image to Container Registry` (GHCR `:latest` + immutable `:sha-<short>` tags)
  5. `Post PR Metrics Summary` (automated PR quality table)
  6. `Deploy to Azure Container Apps` (automated CD rollout via `AZURE_CREDENTIALS` Service Principal + live `/health` check)
- **Zero-Dependency Grafana Cloud OTLP Pusher (`src/grafana_push.py`):** Background daemon pushing all 54 Prometheus metrics every 20 seconds via OTLP/HTTP JSON (`HTTP 200`) to `steadycandy2312.grafana.net` *only while Azure is awake* (zero extra server, zero idle wake-ups).
- **Dual Alerting (`src/alerts.py` + Grafana Cloud Alerting):**
  - App-level Discord Embed + formatted HTML Gmail SMTP alerts on drift detection, quality-gate failure, and model promotion.
  - 6 Grafana Cloud Alert Rules (`APIDown`, `HighDataDriftDetected`, `ModelPerformanceDegraded`, `QualityGateFailed`, `SlowPredictions`, `TutorEndpointErrors`) routed to the combined `MLOps Alerts` Contact Point (Discord + Gmail) with `noDataState: OK`.

### Milestone 6 — Instant PDF Quizzes, Low-Latency Serving & Production Hardening
- **Upload → instant quiz → grounded tutor (`src/pdf_quiz_generator.py`):** Every uploaded course PDF gets a 4-question MCQ quiz (2 progressive Socratic hints + a concept-level bottom-out hint per item) framed by `gemini-flash-lite-latest`, available from **Practice Quiz** in the Course Library.
  - The excerpt samples **every page evenly** (not just the first 14k characters), and the prompt treats the PDF as untrusted data, which blocks embedded prompt injection.
  - Hints that quote the correct option are rejected and replaced. Options are **deterministically shuffled**, removing the LLM's tendency to put the answer in slot A.
  - Re-uploading the same PDF (same SHA-256 id) reuses its quiz with no second LLM call. Deleting a PDF or running Full Demo Reset removes its quiz items. Quiz counts survive page reloads.
  - Failures are non-fatal (the upload still succeeds) and the Gemini call has a 30 s timeout (`PDF_QUIZ_TIMEOUT_SECONDS`).
- **Latency (single-pass RF scoring, precomputed Shapley permutations, 45 s assessment-item cache, async Postgres telemetry):** `/predict` and `/predict/explain` run in 9–20 ms, down from ~2.5 s. Rolling `service_latency_ms{component,quantile}` gauges feed Grafana panels in milliseconds.
- **Persistent `psycopg` connection pool:** Removes the ~2.1 s TLS handshake per query (2.4 s → 276 ms).
  - Connections idle > 30 s get a `SELECT 1` liveness probe, and connections idle > 5 min are discarded, so Supabase dropping an idle session no longer fails the next request.
  - Aborted (`INERROR`) transactions are rolled back before a connection is reused.
  - PDF-quiz cleanup `LIKE` patterns now escape `_`, which is a SQL wildcard.
- **Read-after-write consistency for async telemetry:** Drift checks, `/telemetry/simulate`, feedback labelling, retrain triggers and Full Demo Reset flush pending background writes first. A drift check can no longer miss the batch it just scored, and a reset can no longer be repopulated by an in-flight write.
- **Smart alerting (`src/alerts.py`):**
  - Drift, gate-failure and crash alerts are **deduplicated per incident** (`ALERT_COOLDOWN_SECONDS`, default 30 min). A severity escalation (warning → critical) pages immediately and reports the suppressed repeat count, and a single **Resolved** notice goes out when drift clears (or when a promoted retrain fixes it).
  - Previously every simulator batch and every retrain re-check sent a page. Post-retrain verification checks no longer page at all.
  - Alerts are dispatched off the request path. Templates now carry a clear title, a **Next step** line, top drifted features, F1 deltas, and Grafana / console deep links (`GRAFANA_URL`, `PUBLIC_BASE_URL`).
  - Paging is now **Gmail SMTP only**: the Discord webhook was retired and removed from `.env` and from the Azure app and job secrets. The webhook code path stays as an optional, off-by-default generic channel, and its errors never echo the webhook URL.
  - `GET /alerts/status` lists active deduplicated incidents. The new `alert_notifications_total{severity,outcome}` metric and the `AlertDeliveryFailing` Prometheus rule catch a broken paging channel.
- **Retrain worker:** Async retrains are **single-flight**: a second trigger returns the in-flight job instead of racing it on the same artifacts. A crashed job (async or the scheduled Azure Job) pages a critical alert.
- **Study Room UX:**
  - Answered options and exhausted hint buttons stay disabled through busy-state toggles (previously a student could resubmit an already-wrong option).
  - Quizzes have clear empty and error states. PDF items show their filename instead of an internal skill id.
  - Deleting a PDF mid-quiz returns the quiz to setup. The "ease" label is now "typical pass rate".
- **Grafana dashboard:** New panels for alert deliveries vs. deduplicated repeats, PDF quiz questions framed, RAG median top similarity, and Gemini token usage. The Grafana pusher now logs push failures and recoveries.
- **Explainable Drift & Retraining console (`src/drift_explain.py`):**
  - A verdict card answers "is live data still like the training data?" as *Stable*, *Minor shift*, *Input drift* or *Performance drift*, with the top reasons in plain English and a next step.
  - A guided 4-step demo flow: send traffic → detect → retrain → verify or undo.
  - One card per feature, sorted by severity. Each shows the change in human units ("Students open 2.4 hints per problem on average (training: 0.4)"), a training-vs-live mini histogram, a KS bar with the 0.10 threshold tick, the p-value, and whether the shift pushes predictions toward *struggling* or *mastery*. A "How is drift measured?" explainer and a raw statistics table sit underneath.
  - Fixed a misleading metric: Evidently reports a **p-value** as `drift_score` while the SciPy fallback reports the **KS statistic**, so the old "KS Statistic" column meant opposite things in the cloud image and locally. Statistics are now always recomputed consistently with SciPy.
- **API latency, verifiable live:**
  - `RouteLatencyMiddleware` (pure ASGI, so streamed PDF uploads are not buffered) times every route by its template (`POST /predict/explain`, `GET /features/student/{student_id}`). `/latency/summary` now returns routes and internal stages with p95 targets.
  - A new **Latency** tab refreshes every 2 s and has a one-click probe that compares browser round-trip time with server time. The probe's `log_interaction=false` calls no longer move live-traffic stats.
  - A dedicated **Grafana API Latency dashboard** (`monitoring/grafana/dashboards/api_latency_dashboard.json`, uid `student-perf-latency`).
- **Faster Grafana Cloud updates:**
  - The OTLP pusher now pushes **immediately** (1 s debounce) after any state change (simulate, drift check, retrain, reload, reset), with a 10 s background interval instead of 20 s.
  - Dashboard query windows shrank from 5–10 min to 1–2 min, and the default time range is the last 30 minutes, so a demo action shows up within seconds rather than as a sliver on a 6-hour chart.
  - `scripts/publish_grafana_dashboards.py` publishes both dashboards to Grafana Cloud in one command and remaps the datasource UID.
- **Database co-located with the API:** Supabase moved from Sydney (`ap-southeast-2`) to Mumbai (`ap-south-1`), next to the Azure `uaenorth` API. Postgres-bound routes dropped from seconds to a few hundred milliseconds: `GET /tutor/documents` p95 4.97 s → p50 250 ms, `GET /telemetry/summary` 2.61 s → 250 ms, `GET /features/student/{id}` 1.84 s → 112 ms. A pooled query now takes about 55 ms.
- **Deep links:** `/tutor/#drift` and `/tutor/#latency` open a tab directly, which is useful for demos.

### Milestone 7 — MLOps Console, Evidence-Based Model Selection & Human-Approved Promotion
- **Two apps, two audiences:** `/tutor/` is now a student-only Study Room (Practice quiz, Socratic tutor, Course Library). Every operator tool moved to a new **MLOps Console** at `/console/`: Overview → Predict & explain → Monitor drift → Retrain & approve → Latency. `#page` deep links work for demos, and DagsHub links open the **Experiments** tab.
- **Model-selection evidence lives in DagsHub:** `scripts/log_model_selection_to_dagshub.py` logs a `model_selection_comparison` run with three charts built from the tracked runs (held-out metrics, 5-fold CV mean ± std, F1 across test-split sizes) plus `verdict.md`. Random Forest wins all 7 metrics: class-0 recall 0.842 vs 0.794 (SVM) / 0.827 (LogReg), ROC-AUC 0.977, Brier 0.043. `GET /models/comparison` still serves the numbers (DagsHub first, repo `reports/` fallback).
- **Retrain → compare → approve:** `retrain_cycle(require_approval=True)`, used by the console and the scheduled `--shadow` job, now only *stages* a candidate that passes the 42-check gate.
  - The candidate and the serving champion are scored on the same original held-out test set **and** on 30% of labelled live rows held out of training, so the comparison is fair.
  - `GET /models/candidate` returns both scores, shadow-traffic agreement, and a weighted recommendation. Struggling-student recall counts double, and a drop of 5 points or more triggers an explicit "trade-off: review" verdict.
  - Registry `@champion`, drift reference and live-window watermark change **only** when an operator clicks Promote (`approve_pending_candidate`). Reject (`reject_pending_candidate`) changes nothing.
  - An email reports when a candidate is ready for review.
- **Every retrain logs its comparison to DagsHub:** champion and candidate metrics (`cmp_heldout_*`, `cmp_live_*`), a `training_data` tag, and a dependency-free SVG chart (`comparison/champion_vs_candidate.svg`) go on the candidate's MLflow run. The console shows the decision table and links to DagsHub.
- **Cloud retraining now uses the real data:** `.dockerignore` had excluded `data/`, so in-cloud retrains silently trained and tested on 1,200/400 synthetic rows and failed the gate (13/39). CI now passes the DVC-pulled `train.csv`/`test.csv` into the image, and a candidate trained on synthetic data is flagged in the UI and on its run.
- **Cross-container fixes:**
  - The scheduled retrain job ran in a different container from the API, so its local `.pkl` path made shadow deploys fail with 404. The API now falls back to the Blob artifact URI.
  - An approved model is uploaded to Blob and restored on startup, so scale-to-zero restarts keep serving it. Rollback records the return to baseline v2.
- **Operator key kept, with better UX:** the console is on a public URL, so state-changing actions (simulate, retrain, promote, reset) still require `ADMIN_API_KEY`. Viewing is open; the key is asked for once, inline, only when an action returns 401, and lives only in that browser tab. The student app never asks.
- **Charts** follow the data-viz method: validated categorical slots, one axis per chart, per-mark hover and keyboard tooltips, direct labels, and a table view for every chart.

### Milestone 8 — Drift Detection Overhaul, Tool Benchmark & DagsHub Drift Runs
- **One decision engine everywhere.**
  - Evidently 0.7 was installed in CI (Python 3.11) but not in the serving image, so CI decided drift with Evidently's defaults while production used a SciPy KS fallback. The same data could be "drifted" in one environment and "clean" in the other.
  - Every drift decision now runs through `src/drift_explain.feature_drift_test`. Evidently, when installed, only renders the richer HTML report.
- **The right test per data type.** Kolmogorov–Smirnov for continuous features (effect = KS statistic) and chi-square for the 0/1 flags (`bottom_hint`, `is_rapid_guess`, `is_skill_unmapped`, effect = change in the share of 1s). KS is unreliable on binary data. A feature drifts only when p < 0.05 **and** the effect is ≥ 0.10, so very large windows can't flag trivial differences.
- **Model-weighted alarm** (`DRIFT_ALARM_SHARE`, default 0.30): drifted features are weighted by the serving model's feature importances.
  - Before, a real student answering the quiz normally tripped the alarm (4–6 of 11 features), because practice count, skill difficulty and response time differ from the ASSISTments training population. The model barely uses those features (about 5% of its weight).
  - Now normal quiz usage scores about 22% of model weight ("minor shift"), while struggling students score about 83–91% (alarm).
  - The retrain trigger, the console KPI, the new `data_drift_weighted_share` gauge, the Grafana dashboard and the `HighDataDriftDetected` rule all use the weighted share. Windows under 30 rows are flagged as indicative.
- **Every drift check is logged to DagsHub** (`student_performance_monitoring`, run `drift_<check>`), off the request path, via the thread-safe `MlflowClient`. Each run holds:
  - weighted and unweighted shares, plus per-feature effect / p-value / drifted metrics, which can be charted over time with DagsHub Compare;
  - a per-feature training-vs-live distribution chart (`drift/feature_distributions.svg`);
  - the HTML and JSON reports.
- **Drift-tool benchmark** (`scripts/compare_drift_tools.py`, run `drift_tool_comparison` with charts, `verdict.md`, raw results and one child run per tool). Our engine is compared with Evidently `DataDriftPreset()` (defaults), PSI ≥ 0.2, normed Wasserstein ≥ 0.1, Jensen-Shannon ≥ 0.1 and our own tests without weighting.
  - The setup: 5 labelled scenarios × 12 seeds against 2,000 real training rows, plus a drift-severity sweep and a sample-size sweep. Ground truth for "harmful" is whether the live model loses ≥ 5 points of F1 or struggling-student recall.

  | Tool | Right call | False alarms (benign) | Detection (real shift) | Harmful-drift recall / precision | ms/check |
  |---|---|---|---|---|---|
  | **Ours: KS/χ² + model-weighted** | **95%** | **12%** | 100% | 84% / 95% | 13 |
  | Ours, unweighted | 80% | 50% | 100% | 100% / 92% | 13 |
  | Ours + prediction drift in the alarm | 80% | 50% | 100% | 100% / 92% | 24 |
  | Evidently DataDriftPreset (defaults) | 78% | 50% | 97% | 98% / 91% | 119 |
  | PSI ≥ 0.2 | 70% | 50% | 83% | 86% / 90% | 3 |
  | Wasserstein (normed) ≥ 0.1 | 75% | 62% | 100% | 100% / 86% | 4 |
  | Jensen-Shannon ≥ 0.1 | 80% | 50% | 100% | 100% / 92% | 3 |

  - Every unweighted tool, Evidently included, wrongly alarms on "students answering normally".
  - Putting prediction drift into the alarm raises harmful-drift recall but brings back a 50% false-alarm rate, so it is reported as a separate "watch" signal instead.
  - Run it with `uv run --no-project --python 3.11 --with evidently ... python scripts/compare_drift_tools.py`, which needs no project dependency changes.

### Milestone 9 — Correct Live Labels, Fair Performance Drift, Prediction Drift & Quiz Pilot
- **Live label bug fixed.**
  - In the ASSISTments training data, `correct` means *solved on the first attempt without hints*: P(correct | any hint) = 0.0 and P(correct | ≥2 attempts) ≈ 0.01 in `train.csv`.
  - The live quiz labelled every submission by whether that click was right, so hinted or second-try successes were logged as `correct=1`. Performance monitoring and retraining therefore saw labels that contradicted training.
  - Live rows, shadow scoring and the feature store's running accuracy now use the training definition (`model_label`). The student still sees "Correct!".
  - On the simulated pilot, the champion's ROC-AUC on quiz users went from 0.52 (wrong labels) to 0.92 (correct labels).
- **Fair performance drift.**
  - F1 and accuracy swing with the share of struggling students, so an all-struggling window showed "F1 0.00".
  - The decision now uses per-class recall (struggling and on-track), each judged only with ≥ 5 labelled rows of that kind. A drop must be ≥ 5 points **and** significant (one-sided binomial test).
  - Balanced accuracy is reported and exported to Grafana (`model_drift_balanced_accuracy_drop`).
  - Too few labels gives "not measured yet" instead of a false verdict.
- **Prediction drift (label-free).** The model's P(correct) distribution and intervention rate are compared with the reference on every check. They're shown as a "watch" verdict, logged to DagsHub, and exported (`prediction_drift_detected`, `predicted_intervention_rate`).
- **Quiz-native reference.** `POST /telemetry/reference/from-window` (console: "Use this window as our reference") makes 200+ rows of real usage the drift reference and starts a fresh window, so drift means "different from our users". Reset Window restores the training reference.
- **Simulated quiz pilot** (`scripts/simulated_quiz_pilot.py`, DagsHub experiment `student_performance_quiz_pilot`, every artifact tagged `data_source=simulated_pilot`; it demonstrates the pipeline, **not** real-user validation):
  - 311 submissions from 12 simulated students, featurised by the live quiz code.
  - Champion on these users: balanced accuracy 0.88 (training 0.92), struggling recall 0.76 (flagged as significant performance drift).
  - Later users vs the ASSISTments reference: 99.6% weighted drift (alarm). The same users vs a quiz-native reference: 2.7% (quiet). Weaker later users vs the quiz-native reference: 72.5% (alarm).
  - The pilot retrain passed 42/42 and was staged for approval. On unseen pilot students it improved F1 0.756 → 0.765, struggling recall 0.677 → 0.694 and Brier 0.180 → 0.154, and it was unchanged on the 20,000-row test set.
  - Real quiz attempts replace the simulation as soon as they exist.

---

### Milestone 10 — Enforced Governance: Decision Audit Trail, Model Card, Risk Register, Privacy

- **No anonymous production changes:** `POST /model/shadow/promote` is refused (HTTP 422) without the operator's name and a reason. Approve, reject and rollback each create a decision record: who, when, why, plus the champion-vs-candidate evidence (F1 and struggling recall on new students and on the original test set, and the system's recommendation).
- **Where decisions are stored:**
  - the `model_decisions` table in Supabase (a local file offline), readable via `GET /model/decisions` and the console *Decision log*;
  - MLflow tags: `approved_by`, `approved_at` and `approval_reason` on the model version; `decision` and `decided_by` on rejected candidate runs.
  - The log survives *Reset Window* and is cleared only by *Full Demo Reset*.
- **Privacy:**
  - emails, phone numbers and long digit runs are masked before any text is sent to Gemini (`src/governance.py`), and the student app discloses that questions go to Gemini;
  - `DELETE /students/{id}` erases a profile and unlinks its attempts, which are kept anonymously so the row-position window stays valid.
- **Artefacts:**
  - `docs/MODEL_CARD.md`: intended and out-of-scope use, data, metrics, slice table, limitations, ethics;
  - `docs/RISK_REGISTER.md`: 16 risks, each with an enforced control and evidence;
  - `docs/MODEL_GOVERNANCE.md`: drift, challenger and dashboard facts corrected.
- **Verification:** `tests/test_governance.py` and new tutor tests. Suite: 161 passed; tutor eval 9/9.

## 5. Verification & Quality Summary

| Verification Suite | Scope | Result |
|---|---|---|
| **Code Quality (`flake8`)** | `app/`, `src/`, `scripts/`, `tests/` | **0 errors** |
| **Offline Unit & Integration Suite (`pytest`)** | 100+ tests (100% offline-safe, no live keys required) | **100% Passing** |
| **Model Quality Gate (`src/validate_model.py`)** | Metrics, calibration, slice fairness, latency | **42 / 42 Passed** |
| **Socratic Tutor Eval Gate (`src/evaluate_tutor.py`)** | Offline CI gate + Live Gemini adversarial run | **9 / 9 Passed** (`p95: 2.53s`) |
| **GitHub Actions CI/CD** | All 6 jobs including automated Azure CD | **Green (`success`)** |
| **Live Cloud Smoke Checks** | Azure HTTPS `/health`, `/tutor/`, `/assessment/items`, `401` on `/metrics`, Discord `204`, Gmail `sent: True`, Grafana Cloud OTLP `200` (54 metrics), Live Grafana Alert Email | **All Verified Live** |

---

## 6. Operational Runbook (Quick Reference)

- **Full end-to-end test (every platform, step by step):** see [`docs/END_TO_END_TEST_GUIDE.md`](END_TO_END_TEST_GUIDE.md).

- **Wake / Sleep Azure API:** Configured with `minReplicas: 0` (auto-sleeps after ~5 min idle at \$0/hr). To hard-stop or start manually, use Azure Portal → `mlops-platform-rg` → `student-performance-api` → **Stop / Start** (or `az containerapp stop/start`).
- **Pre-Demo Warmup (zero cold start):**
  ```bash
  az containerapp update --name student-performance-api --resource-group mlops-platform-rg --min-replicas 1
  ```
- **Restore Scale-to-Zero After Demo:**
  ```bash
  az containerapp update --name student-performance-api --resource-group mlops-platform-rg --min-replicas 0
  ```
- **Run Full Offline Verification Locally:**
  ```bash
  .venv/bin/flake8 app src scripts tests && \
  GOOGLE_API_KEY="" MLFLOW_OFFLINE="1" DATABASE_URL="" ADMIN_API_KEY="" AZURE_STORAGE_CONNECTION_STRING="" GRAFANA_OTLP_TOKEN="" .venv/bin/pytest tests/ -q
  ```
- **Publish Grafana dashboards (after any dashboard JSON change):** create a Grafana Cloud service account with the Editor role, then:
  ```bash
  GRAFANA_URL=https://steadycandy2312.grafana.net GRAFANA_SA_TOKEN=<token> .venv/bin/python scripts/publish_grafana_dashboards.py
  ```
- **Demo entry points:** Student app `/tutor/`, MLOps Console `/console/` (Overview, `#predict`, `#drift`, `#retrain`, `#latency`), model-selection charts in DagsHub Experiments → `model_selection_comparison`.
- **Alerting controls:** `ALERT_COOLDOWN_SECONDS` (default `1800`) sets the dedup window. `POST /alerts/test` (admin) sends a channel check right away, bypassing dedup. `GET /alerts/status` shows active incidents. Full Demo Reset clears the dedup state so a fresh demo pages again.
