# Model Versioning — Architecture, Demonstration & Justification

**Project:** AI-Based Digital Learning Assistant  
**Phase:** Phase 3 — Productionization & Deployment (Requirement #2)  
**MLflow Registry:** `student_performance_predictor` on [DAGsHub MLflow](https://dagshub.com/suhaybfr/ML-ops.mlflow)  
**Live MLOps Console:** `/console/#retrain` (`https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/console/`)

---

## 1. How Model Versioning Is Implemented in This Project

Model versioning in this repository spans **five synchronized layers** so every prediction served to a student can be traced back to the exact code, dataset, hyperparameters, binary artifact, and container image that produced it:

| Layer | Tool / File | What Is Versioned |
|---|---|---|
| **1. Code & Hyperparameters** | Git + `params.yaml` | Feature definitions (`src/features.py`), training code (`src/train.py`, `src/train_svm.py`, `src/retrain.py`), and model hyperparameters. |
| **2. Datasets & Pipeline Artifacts** | DVC (`dvc.yaml`, `dvc.lock`, `*.dvc`) + DAGsHub DVC Remote | Exact MD5 hashes and sizes of `data/raw/skill_builder_data.csv`, `data/interim/cleaned_data.csv`, `data/processed/engineered_features.csv`, `train.csv`, `test.csv`, and baseline `.pkl` artifacts (`models/baseline_model.pkl`, `models/logreg_baseline.pkl`, `models/svm_model.pkl`). |
| **3. Experiment Runs & Model Registry** | MLflow (`src/utils.py`, `src/register_model.py`, `src/retrain.py`) on DAGsHub | Registered model **`student_performance_predictor`** with sequential numbered versions (`v1`, `v2`, ...), **`@champion`** and **`@challenger`** aliases, `ModelSignature`, `input_example`, both raw `.pkl` (`serialized_models/`) and `MLmodel` (`model/`) bundles, and side-by-side comparison charts (`comparison/champion_vs_candidate.svg`). |
| **4. Durable Cloud Artifact Storage** | Azure Blob Storage (`src/artifact_store.py`, `mlopsmodels77144b/models`) | Timestamped `.pkl` binaries (`challenger_model_<timestamp>.pkl`, `retrained_champion_<timestamp>.pkl`) separated from the immutable Phase 2 baseline (`models/baseline_model.pkl`). |
| **5. Serving Containers** | GitHub Actions + GHCR (`.github/workflows/ci.yml`) | Immutable Git-SHA container tags (`:sha-<short>`) alongside `:latest`. |

---

## 2. End-to-End Versioning & Promotion Lifecycle

```text
  [1] Baseline Champion (DVC + MLflow Registry)
       models/baseline_model.pkl (Random Forest, random_forest_baseline_v2)
       MLflow Alias: @champion  |  Served by FastAPI (/predict, /predict/explain)
                 │
                 ▼  (Drift detected or manual / scheduled trigger)
  [2] Out-of-Band Candidate Retraining (src/retrain.py / src/worker_retrain.py)
       Trains new candidate on reference + 70% of labelled live telemetry
       Enforces 42-check Model-Risk & Quality Gate (src/validate_model.py)
                 │
         ┌───────┴───────────────────────────────┐
         │ Gate FAILED                           │ Gate PASSED (42/42)
         ▼                                       ▼
   Blocked (never deployed)           [3] Staged as Shadow Challenger
   @champion keeps serving                models/challenger_model.pkl + Azure Blob URI
   Critical alert emailed                 MLflow Alias: @challenger
                                          Logs cmp_heldout_* & cmp_live_* + SVG chart
                                                 │
                                                 ▼  (GET /models/candidate + MLOps Console)
                                      [4] Human-Approved Promotion or Rejection
                                       ├─ Promote (POST /model/shadow/promote):
                                       │    • Promotes candidate -> @champion in MLflow
                                       │    • Copies to models/retrained_champion.pkl + Blob
                                       │    • Hot-reloads API (POST /model/reload)
                                       │    • Updates drift reference & live watermark
                                       ├─ Reject (POST /model/shadow/clear):
                                       │    • Clears challenger; @champion unchanged
                                       └─ Rollback (POST /model/reload or Full Demo Reset):
                                            • Restores immutable models/baseline_model.pkl
```

### Key Safeguards in the Versioning Design
* **Immutable Baseline:** `models/baseline_model.pkl` is never overwritten in place; retrained promotions are written to `models/retrained_champion.pkl` and stored as separate blobs in Azure Blob Storage (`delete_non_baseline_models()` explicitly preserves `baseline_model.pkl`).
* **Fair Side-by-Side Evaluation:** Both the current `@champion` and the new candidate are scored on the exact same original held-out test split (`20,000` rows) **and** on the remaining 30% of labelled live rows held out from retraining (`GET /models/candidate`), with struggling-student (`class 0`) recall weighted 2x in the promotion recommendation.
* **Cross-Container Persistence:** Because Azure Container Apps scales to zero (`minReplicas: 0`), promoted models are uploaded to Azure Blob Storage (`az://models/...`) and restored on API startup so restarts keep serving the approved version instead of silently reverting.

---

## 3. Why Model Versioning Is Necessary (Justification)

| Reason | Why It Matters Specifically for This Project |
|---|---|
| **1. Reproducibility & Full Lineage** | If a student or instructor asks why a prediction flagged `needs_intervention = true`, Git + `dvc.lock` + MLflow run metadata + `ModelSignature` let us reproduce the exact training split, feature schema (`ENGINEERED_FEATURES`), and hyperparameters (`params.yaml`) that created that version. |
| **2. Safe Rollbacks on Regression** | In an educational assistant, overall accuracy can hide regressions on **struggling students (`correct = 0`)**. If a newly promoted retrained version degrades Class-0 recall or misbehaves on live cohorts, we can immediately roll back to `models/baseline_model.pkl` (`v2`) via `/model/reload` without modifying or redeploying application code. |
| **3. Zero-Risk Shadow / Champion-Challenger Testing** | Because we track `@champion` and `@challenger` as distinct versioned artifacts, `app/main.py` can score live requests with both models silently in parallel (`shadow_disagreement_rate`, `challenger_live_f1`, `champion_live_f1`) and verify behavior before any student sees predictions from the new version. |
| **4. Controlled Human-in-the-Loop Governance** | Staging candidates (`awaiting_approval`) separates *training a new version* from *serving it in production*. Only after inspecting the 42-check gate and the held-out vs. live comparison table does an operator promote the candidate to `@champion`. |
| **5. Decoupling Model Updates from Code Releases** | `POST /model/reload` and Azure Blob artifact URIs allow updating the active ML model version independently of FastAPI / RAG Tutor container builds, avoiding unnecessary downtime or image rebuilds during drift recovery. |
| **6. Auditability Across Environments** | Every model version carries its `training_data` origin tag (real DVC data vs. synthetic), gate score (`42/42`), timestamp, and MLflow run ID, preventing unverified or synthetic test models from being mistaken for production champions. |

---

## 4. How to Show Model Versioning Live (Demo Walkthrough)

1. **DVC Pipeline & Artifact Hashes:**
   Show `dvc.yaml` and `dvc.lock` (MD5 hashes pinning `train.csv`, `test.csv`, `baseline_model.pkl`, `logreg_baseline.pkl`, `svm_model.pkl`).
2. **DAGsHub MLflow Model Registry & Comparison:**
   Open `https://dagshub.com/suhaybfr/ML-ops.mlflow` → **Models → `student_performance_predictor`** to show numbered versions (`v1`, `v2`, ...) and `@champion` / `@challenger` aliases, plus the `comparison/champion_vs_candidate.svg` artifact on a retrained run and the `model_selection_comparison` experiment comparing Random Forest, SVM, and Logistic Regression.
3. **API Model Metadata & Live Shadow Comparison (`/console/#retrain`):**
   * Call `GET /model/info` (or inspect Overview in `/console/`) to show the active served `model_version`, source, and hyperparameters.
   * Trigger a retrain in `/console/#retrain` (or show an `awaiting_approval` candidate), inspect `GET /models/candidate` side-by-side metrics (`cmp_heldout_*` and `cmp_live_*`), click **Promote** (`POST /model/shadow/promote`) to update `@champion`, and demonstrate **Rollback** back to `baseline_model.pkl`.
4. **Offline CLI Verification:**
   ```bash
   python -m src.register_model --verify-only
   ```
