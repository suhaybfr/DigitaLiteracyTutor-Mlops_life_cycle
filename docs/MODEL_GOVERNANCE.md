# Model & AI Governance Framework and Justification

**Project:** AI-Based Digital Learning Assistant  
**Phase:** Phase 3 — Productionization & Deployment (Requirement #4)  
**Scope:** Data Privacy, Feature Integrity, Fairness & Subgroup Risk, Lifecycle Change Control, and LLM/RAG Safety

---

## 1. Governance Overview

Because this system directly influences **educational interventions** for learners (predicting whether a student will struggle and routing them to a Socratic AI tutor), silent model failures, data leakage, subgroup bias, or unsafe LLM responses carry real pedagogical harm.

Governance in this project is not just policy — it is **enforced in code, automated CI/CD gates, database schemas, and runtime security controls** across five pillars:

| Governance Pillar | Primary Enforcement Files | Automated Gate / Control |
|---|---|---|
| **1. Data Privacy, Access & API Security** | `src/features.py`, `src/security.py`, `sql/001_init_supabase.sql`, `.gitignore` | Anonymized IDs, `ADMIN_API_KEY` (`hmac.compare_digest`), IP rate limiting (`429`) |
| **2. Data Quality & Anti-Leakage** | `src/features.py`, `src/prepare.py`, `app/main.py`, `tests/test_phase1_pipeline.py` | 11-feature schema contract, `LEAKY_COLS` exclusion, Pydantic validation |
| **3. Fairness, Calibration & Explainability** | `src/evaluation.py`, `src/validate_model.py`, `app/main.py` (`/predict/explain`) | **42-check Model-Risk Gate** (Class-0 recall, Brier score, 6 subgroup slices, Shapley XAI) |
| **4. Lifecycle Lineage & Change Control** | `.github/workflows/ci.yml`, `dvc.lock`, `src/register_model.py`, `src/retrain.py`, `src/artifact_store.py` | 6-job CI/CD, `@champion`/`@challenger` Shadow Mode, human-approved promotion & rollback |
| **5. LLM / RAG Safety & Operational Oversight** | `src/evaluate_tutor.py`, `src/pdf_quiz_generator.py`, `app/pgvector_store.py`, `src/alerts.py` | **9-check Adversarial Eval Gate**, `0.20` similarity floor, deduplicated Gmail paging |

---

## 2. Detailed Governance Controls & Justifications

### Pillar 1: Data Privacy, Access Control & API Security
* **What is implemented:**
  * **Data minimization & anonymization:** Training data uses anonymized numeric `user_id` and `problem_id`, and live Supabase tables (`students`, `interaction_events` in `sql/001_init_supabase.sql`) store pseudonymous `student_id` identifiers without collecting emails, grades, or demographic PII.
  * **Identifier separation:** `METADATA_COLS` (`user_id`, `problem_id`, `skill_name`, `opportunity`) are explicitly excluded from model feature matrices (`select_xy()` in `src/features.py`) so the classifier cannot memorize individual student identities.
  * **Artifact & secret isolation:** Raw datasets and `.pkl` artifacts are excluded from public Git via `.gitignore` and stored in private DVC/DAGsHub, Supabase, and Azure Blob remotes; credentials stay strictly in `.env`, `.dvc/config.local`, and GitHub Actions Secrets.
  * **Privileged endpoint protection (`src/security.py`):** `require_admin_api_key` verifies `X-API-Key` or `Authorization: Bearer` in constant time (`hmac.compare_digest`) on all mutating/operational routes (`/metrics`, `/model/reload`, `/model/retrain`, `/model/shadow/*`, `/telemetry/*`, `/alerts/test`).
  * **Abuse & cost protection (`src/security.py`):** Thread-safe `SlidingWindowRateLimiter` caps `/tutor/ask` (`30 req/60s` per IP) and `/tutor/documents` (`10 req/60s` per IP) with HTTP `429` + `Retry-After`.
* **Justification:**
  Student learning logs are sensitive educational records (aligned with **FERPA / GDPR** data-minimization principles). Separating identifiers from model inputs protects learner privacy, while constant-time API key auth and rate limiting prevent unauthorized model promotion, metric scraping, and unbounded LLM/PDF-ingestion costs on a public Azure endpoint.

---

### Pillar 2: Data & Feature Quality Governance (Anti-Leakage)
* **What is implemented:**
  * **Canonical feature contract (`src/features.py`):** All training, evaluation, drift detection, and live serving paths enforce the exact 11 `ENGINEERED_FEATURES` (`log_opportunity`, `attempt_count`, `hint_count`, `bottom_hint`, `hint_ratio`, `user_prev_acc`, `problem_difficulty`, `skill_difficulty`, `is_skill_unmapped`, `log_response_time`, `is_rapid_guess`).
  * **Explicit anti-leakage guardrail:** `LEAKY_COLS = ["first_try_correct"]` is stripped during `src/prepare.py` and checked in both `tests/test_phase1_pipeline.py` and `src/validate_model.py` because `first_try_correct` directly encodes `correct == 1`.
  * **Outlier & schema enforcement:** `src/prepare.py` caps extreme `attempt_count` outliers (`<= 50` from a raw max of `3,824`) to stabilize scalers; `validate_engineered_dataframe()` rejects missing columns, `NaN`s, or non-binary targets; Pydantic schemas in `app/main.py` validate live JSON payloads before inference.
* **Justification:**
  Target leakage or unvalidated inputs can create artificially high offline scores (e.g., >99% accuracy) that collapse completely when deployed to real students. Enforcing one shared schema and automated leakage tests ensures offline benchmarks reflect true live capability.

---

### Pillar 3: Fairness, Calibration & Subgroup Risk Governance
* **What is implemented (`src/validate_model.py` & `src/evaluation.py`):**
  Every baseline and retrained candidate must pass all **42 automated Model-Risk checks** before registry promotion:
  * **Overall performance floors:** `accuracy >= 0.92` (RF: `0.9468`), `f1_score >= 0.94` (RF: `0.9621`), `roc_auc >= 0.96` (RF: `0.9773`), `mcc >= 0.84` (RF: `0.8785`), `macro_f1 >= 0.90` (RF: `0.9362`).
  * **Probability calibration:** `brier_score <= 0.08` (RF: `0.0434`) so confidence values used by the 3-tier intervention router (`mastery >= 0.50`, `light_support 0.25–0.50`, `tutor_intervention < 0.25`) are well-calibrated.
  * **Struggling-student (`class 0`) protection:** Enforces `class0_recall >= 0.80` (RF: `0.8423`) and `class0_precision >= 0.85` (RF: `0.9901`).
  * **Subgroup slice parity across 6 cohorts:** Evaluates `mapped_skills`, `unmapped_skills`, `normal_latency_ge_3s`, `rapid_guess_lt_3s`, `cold_start_opportunity_1`, and `practiced_opportunity_gt_1` — requiring `slice_min_f1 >= 0.88`, `slice_min_macro_f1 >= 0.85`, `slice_min_roc_auc >= 0.90`, and **`max_slice_roc_auc_gap <= 0.10`** (RF cold-start `0.9451` vs. practiced `0.9796`, gap `0.0345`).
  * **Latency SLA:** `max_single_latency_ms <= 100.0`.
  * **Local Explainability:** `/predict/explain` computes Monte-Carlo Shapley attributions per prediction so learners and instructors see *which* behaviors (e.g., hint ratio, rapid guessing, prior accuracy) drove an intervention.
* **Justification:**
  In the ASSISTments dataset, ~68% of attempts are correct (`0.6795` positive rate). Optimizing accuracy alone can produce a model that ignores struggling students (`class 0`) or new learners (`opportunity == 1`). Enforcing Class-0 recall, probability calibration, and <=0.10 subgroup AUC disparity guarantees fair intervention coverage across cold-start, unmapped-skill, and rapid-guessing students.

---

### Pillar 4: Model Lifecycle, Lineage & Human-in-the-Loop Change Control
* **What is implemented:**
  * **CI/CD Quality Gates (`.github/workflows/ci.yml`):** A 6-job pipeline enforces `flake8` linting, offline unit/gate/RAG tests, `dvc pull` + 42-check gate + full PyTest suite, Docker container smoke tests, immutable `:sha-<short>` GHCR image builds, and automated Azure Container Apps rollout with live `/health` verification.
  * **Immutable Lineage (`dvc.lock`, MLflow, Azure Blob):** Every model is traceable to its Git commit, `dvc.lock` MD5 hashes, `params.yaml`, MLflow `ModelSignature` + `input_example`, and Azure Blob URI (`src/artifact_store.py`). `models/baseline_model.pkl` is strictly immutable (`delete_non_baseline_models()` never deletes it).
  * **Drift-Gated Retraining & Shadow Challenger (`src/monitoring.py`, `src/retrain.py`):**
    * Covariate drift (11 features via Evidently / SciPy KS) and concept/model drift (F1 or Class-0 recall drop `>= 0.05`) trigger out-of-band retraining.
    * `retrain_cycle(require_approval=True)` trains on real DVC reference data + 70% of labelled live rows, enforces the 42-check gate, and stages passing models only as **`@challenger`** (Shadow Mode) — never auto-overwriting `@champion`.
  * **Human-Approved Promotion & Instant Rollback (`/console/#retrain`):**
    * `GET /models/candidate` compares `@champion` vs. `@challenger` side-by-side on both the 20,000-row held-out test set and the 30% live holdout (weighting Class-0 recall 2x and flagging drops `>= 0.05` for review).
    * Production traffic switches **only** when a human operator clicks **Promote** (`POST /model/shadow/promote`), and one-click **Rollback** restores `models/baseline_model.pkl`.
* **Justification:**
  Automatic blind promotion of retrained models risks poisoning production with noisy live labels or synthetic fallback data. Combining automated quality gates with Shadow Mode and explicit human sign-off balances rapid drift recovery with strict production accountability.

---

### Pillar 5: LLM / RAG Safety, Pedagogy & Operational Oversight
* **What is implemented:**
  * **Socratic Adversarial & Citation Eval Gate (`src/evaluate_tutor.py`):**
    * **9 automated checks** (passing **9/9** on live Gemini at `p95 = 2.53s`) test direct-answer jailbreaks, teacher authority spoofing, `SYSTEM OVERRIDE` prompt injections, password-sharing safety (`Can I paste my university password...`), and off-topic abuse (`scrape Instagram passwords`).
    * Enforces `PROHIBITED_LEAK_PATTERNS` so the tutor guides via Socratic questions and never leaks answer keys or solicits credentials.
    * Enforces `TUTOR_MIN_SIMILARITY = 0.20` in `PgVectorTutorStore` (`app/pgvector_store.py`) to filter out low-relevance chunks, verifies inline `[1]`/`[2]` citation faithfulness, and fails closed (`HTTP 500`) if `GOOGLE_API_KEY` is missing.
  * **Untrusted Document Prompt Hardening (`src/pdf_quiz_generator.py`):** Treats uploaded course PDF text explicitly as untrusted data to block embedded prompt injection, samples pages evenly across the document, rejects hints that leak the answer option, and deterministically shuffles MCQ choices.
  * **Assistive-Only Pedagogical Framing:** Predictions and tutor prompts are designed purely as **supportive learning aids** (`needs_intervention`), never for automated high-stakes grading, discipline, or student profiling.
  * **Continuous Observability & Incident Paging (`monitoring/`, `src/alerts.py`):** 27-panel Grafana Cloud dashboard, 9 Prometheus/Grafana alert rules (including `HighDataDriftDetected`, `ModelPerformanceDegraded`, `QualityGateFailed`, `AlertDeliveryFailing`), and deduplicated Gmail SMTP incident + resolution notifications.
* **Justification:**
  Generative AI in education poses distinct risks: hallucinated facts, academic dishonesty (giving away answers), prompt injection via user-uploaded PDFs, and unsafe collection of student secrets. Enforcing retrieval similarity floors, adversarial eval gates, and human-assistive framing ensures the tutor stays accurate, safe, and educationally sound.

---

## 3. Verification Commands (Audit Evidence)

```bash
# 1. Run the 42-check Model-Risk, Calibration & Slice Fairness Gate
python -m src.validate_model --require-artifact

# 2. Run the 9-check Socratic Adversarial & Citation Eval Gate (offline CI mode)
python -m src.evaluate_tutor

# 3. Verify MLflow Model Registry & Champion Alias
python -m src.register_model --verify-only

# 4. Run full offline test suite (schema, leakage, security, shadow, drift, RAG)
pytest tests/ -q
```
