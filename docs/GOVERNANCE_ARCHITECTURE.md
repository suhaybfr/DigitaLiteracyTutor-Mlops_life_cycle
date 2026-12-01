# MLOps Governance Architecture: 8 Steps

The project's governance follows an 8-step lifecycle; the published frameworks behind each step are cited in [`GOVERNANCE_SOURCES.md`](GOVERNANCE_SOURCES.md). For each step: **what it means**, **what we enforce in code**, and **where the evidence is**. Every step is checked automatically. `python -m src.governance --check` verifies the project against `governance_policy.yaml` and runs in CI, so a change that weakens a control fails the build.

```mermaid
flowchart LR
  S1["1 Risk tiering<br/>& policy"] --> S2["2 Data governance<br/>& lineage"] --> S3["3 Reproducible<br/>experiment tracking"] --> S4["4 Automated validation<br/>& bias testing"]
  S4 --> S5["5 Standardised<br/>model documentation"] --> S6["6 Registry &<br/>approval gates"] --> S7["7 Controlled deployment<br/>& security"] --> S8["8 Continuous monitoring<br/>& retraining"]
  S8 -- "drift → candidate" --> S4
```

| # | Step | Enforced control | Evidence |
|---|---|---|---|
| 1 | Risk tiering & policy | Risk tier **medium** + out-of-scope uses in `governance_policy.yaml`; policy checked in CI | `python -m src.governance --check` (35 checks); `docs/RISK_REGISTER.md` |
| 2 | Data governance & lineage | DVC hashes for data / models; leakage guard; `source` tag on every live row; PII masked before the LLM; right to erasure | `dvc.lock`, `src/features.py`, `src/governance.py`, `DELETE /students/{id}` |
| 3 | Reproducible experiment tracking | Every training run, drift check and candidate logged to MLflow; fixed seeds in `params.yaml` | DagsHub MLflow experiments; `model_selection_comparison` run |
| 4 | Automated validation & bias testing | 42-check gate (metrics, struggling recall, calibration, 6 subgroup slices + gap, schema, latency); tutor eval gate (9 checks) | CI job 2 log; `src/validate_model.py`; `src/evaluate_tutor.py` |
| 5 | Standardised model documentation | Model card, data dictionary, MLflow signature + input example, risk register | `docs/MODEL_CARD.md`, `reports/data_dictionary.md` |
| 6 | Model registry & approval gates | `@champion` / `@challenger` aliases; promotion **refused without a named operator and a reason**; every approve / reject / rollback logged with evidence and tagged in MLflow | console Decision log; `GET /model/decisions`; version tags `approved_by`, `approved_at`, `approval_reason` |
| 7 | Controlled deployment & security | 6-job CI/CD (tests → gate → smoke → image → deploy); shadow mode before promotion; zero-downtime revisions; admin key on every route that changes state; rate limits; secrets outside Git | `.github/workflows/ci.yml`; `src/security.py`; Azure revisions |
| 8 | Continuous monitoring & retraining | Model-weighted data drift + per-class performance drift; Grafana + 10 alert rules; deduplicated email; drift-gated 6-hourly retrain; one-click rollback | MLflow `drift_*` runs; Grafana dashboards; `drift_tool_comparison` |

---

## Step 1 · Risk tiering & policy definition
**Means:** decide how risky the model is, then write down the rules it must always meet.
- **Tier: medium.**
  - The prediction only decides whether an optional tutor prompt appears; it is never used for grades, ranking or discipline.
  - AI that steers learning is listed as high-risk under the EU AI Act (Annex III, education), so we apply high-risk-style controls where practical: human approval, logging, documentation and monitoring.
- **Policy as code:** `governance_policy.yaml` declares the tier, out-of-scope uses, required documents, minimum gate thresholds, approval rules, monitoring rules and privacy rules.
- **Enforced:** `python -m src.governance --check` fails CI if, for example, someone lowers the struggling-recall threshold, deletes the model card or removes the admin key from a route.
- **Evidence:** the policy check output in CI job 1; `docs/RISK_REGISTER.md` (16 risks, each with a control and evidence).

## Step 2 · Data governance & lineage
**Means:** know exactly which data trained which model, keep data quality and privacy under control.
- **Lineage:** data and models are versioned by hash with DVC (`dvc.lock`). `git checkout <commit>` + `dvc pull` restores the exact data and model.
- **Quality:**
  - the 11-feature schema contract (`validate_engineered_dataframe`);
  - leakage guard (`LEAKY_COLS`);
  - Pydantic validation of live inputs.
- **Provenance of live data:** every row carries a `source` (`live_assessment`, `simulator_*`, `api_*`). Real-user checks and the drift reference use only representative rows.
- **Privacy:**
  - pseudonymous IDs, no demographics;
  - emails, phone numbers and long numbers are masked before text is sent to Gemini, and the student app tells students so;
  - **right to erasure:** `DELETE /students/{id}` deletes the profile and keeps that student's attempts only anonymously.

## Step 3 · Reproducible experiment tracking
**Means:** every experiment can be found, compared and re-run.
- **Pipeline:** `dvc.yaml` stages, with hyperparameters and seeds in `params.yaml`.
- **MLflow on DagsHub records every run:**
  - training and cross-validation runs, plus the model-selection comparison (9 charts + an interactive dashboard);
  - every drift check (interactive report);
  - every retrain candidate (comparison with the champion);
  - each run's params, metrics, artifacts and model signature.

## Step 4 · Automated validation & bias testing
**Means:** no model ships unless it passes objective checks, including for subgroups.
- **42-check gate** (`src/validate_model.py`):
  - accuracy, F1, ROC-AUC, MCC, macro F1;
  - **struggling-student recall ≥ 0.80** and precision ≥ 0.85;
  - calibration (Brier ≤ 0.08);
  - **6 subgroup slices**, each F1 ≥ 0.88 and ROC-AUC ≥ 0.90, with an **ROC-AUC gap ≤ 0.10** between slices;
  - exact schema;
  - latency ≤ 100 ms.
- **Bias scope:** the data has no demographics, so bias is tested on behavioural groups (first-time learners, rapid guessers, unmapped skills). The weakest group is documented in the model card.
- **Tutor eval gate:** 9 adversarial / faithfulness / latency checks in CI.
- **Runs:** in CI, and again on every retrain.

## Step 5 · Standardised model documentation
**Means:** every model comes with the same, complete description.
- **`docs/MODEL_CARD.md`:**
  - intended and out-of-scope use;
  - data;
  - metrics and the per-slice table;
  - limitations (confident-but-wrong blind spot, cold start);
  - ethics;
  - how to verify.
- **Also:** `reports/data_dictionary.md` (features and hypotheses), the MLflow signature + input example, and `docs/RISK_REGISTER.md`.

## Step 6 · Model registry & approval gates
**Means:** a controlled catalogue of models, and a human gate before production.
- **MLflow registry** `student_performance_predictor`: `@champion` is the production model.
- **Approval gate:** a candidate runs in shadow mode. **Promotion is refused (HTTP 422) without the operator's name and a reason.**
- **Audit trail:** each approve / reject / rollback records who, when, why, the previous model, and the evidence (champion vs candidate F1 and struggling recall on new students and on the original test set, plus the system's recommendation).
  - **Stored in:**
    - the `model_decisions` table (Supabase);
    - the console *Decision log*;
    - `GET /model/decisions`;
    - MLflow tags on the approved version and the rejected run.
- **Consistency:** approval moves `@champion`; rollback moves it back. The app badge, `/health` and Grafana show the same model.

## Step 7 · Controlled deployment & security
**Means:** releases go out safely, reversibly and only by authorised people.
- **CI/CD:** lint and tests → model gate → container smoke test → image tagged by commit → Azure revision (traffic moves only when healthy).
- **Safe rollout:** shadow mode before promotion; zero-downtime swap; one-click rollback; the approved model survives restarts (Blob).
- **Security:**
  - `ADMIN_API_KEY` (constant-time check) on every route that changes state (verified by the policy check);
  - rate limits on the tutor;
  - secrets only in GitHub and Azure secret stores.

## Step 8 · Continuous monitoring & retraining
**Means:** notice when the model stops fitting reality, and fix it under control.
- **Data drift:** KS / chi-square, counted only if significant *and* large, weighted by model importance. The alarm fires at 30%; false alarms were 12% vs 50% for unweighted tools.
- **Performance drift:** per-class recall with a binomial test, using true outcomes from the quiz.
- **Retraining:** a 6-hourly drift-gated job trains a candidate, then gate → compare → shadow → **step 6 approval**.
- **Signals:** Grafana dashboards and 10 alert rules, deduplicated email alerts, and an interactive drift report in MLflow for every check.

---

## How to verify all 8 steps
```bash
python -m src.governance --check          # policy as code: all 8 steps (35 checks)
python -m src.validate_model --require-artifact   # step 4
python -m src.evaluate_tutor              # step 4 (tutor)
pytest tests/test_governance.py -q        # steps 2 and 6 (privacy, erasure, approval, audit trail)
```
