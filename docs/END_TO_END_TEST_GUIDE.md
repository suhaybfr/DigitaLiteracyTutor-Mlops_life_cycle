# End-to-End Test Guide: AI Digital Literacy Assistant (MLOps)

A step-by-step walkthrough that tests **every part of the system on every platform**:
your laptop, GitHub Actions, DVC + DagsHub (data, experiments, registry), Azure (API,
retrain job, Blob storage), Supabase (Postgres, pgvector, Storage), Grafana Cloud
(dashboards, alerts), Gmail alerts, and the two web apps.

Each step says **what to do**, **what you should see**, and **where to look**, so you
learn how to find things on each platform as you go.

> **Estimated time:** about 2–2.5 hours for everything, or about 45 minutes for the
> "demo path" (marked ⭐).
> **Safe to repeat:** every step can be undone with the reset steps in Part 10.

---

## 0. Before you start

### 0.1 How to read this guide

| Symbol | Meaning |
|---|---|
| `- [ ]` | A check: tick it when you see the expected result |
| ⭐ | On the short demo path |
| 🔑 | Needs the operator key (`ADMIN_API_KEY`) |
| 💸 | Calls a paid or metered service (Gemini, DagsHub storage, Azure compute) |
| **Look:** | Where to find the result |

### 0.2 Links you will use

| What | URL |
|---|---|
| Student app | https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/tutor/ |
| MLOps Console | https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/console/ |
| API docs (Swagger) | https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/docs |
| GitHub repo + Actions | https://github.com/suhaybfr/ML-ops · https://github.com/suhaybfr/ML-ops/actions |
| DagsHub repo | https://dagshub.com/suhaybfr/ML-ops |
| DagsHub Experiments | https://dagshub.com/suhaybfr/ML-ops/experiments |
| Grafana: main dashboard | https://steadycandy2312.grafana.net/d/student-perf-mlops |
| Grafana: API latency | https://steadycandy2312.grafana.net/d/student-perf-latency |
| Azure Portal | https://portal.azure.com → resource group **`mlops-platform-rg`** |
| Supabase | https://supabase.com/dashboard → project in **South Asia (Mumbai)** |

### 0.3 Terminal setup (do this once per terminal)

```bash
cd ~/ML-ops
set -a; . ./.env; set +a          # loads keys into this terminal only (never prints them)
export API=https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io
export KEY="$ADMIN_API_KEY"       # operator key for 🔑 calls
alias jq_='python3 -m json.tool'  # pretty-print JSON without installing jq
```

- [ ] `echo ${#KEY}` prints a number greater than 0 (the key is loaded; its value is not shown).

### 0.4 How the pieces fit together

The system is easiest to understand as three short stories. (These diagrams render on
GitHub and in most Markdown viewers.)

#### Picture 1: What runs where

There is **one app**, running on Azure. Everything else is a service it talks to.

```mermaid
flowchart LR
    U["👩‍🎓 Students<br/>use the Student app"]
    O["🧑‍💻 You (operator)<br/>use the MLOps Console"]

    subgraph AZ["Azure"]
        direction TB
        API["The app (FastAPI)<br/>both websites + the model<br/>+ the Socratic tutor"]
        JOB["Retrain job<br/>runs every 6 hours"]
    end

    subgraph SV["Services the app uses"]
        direction TB
        DB[("Supabase<br/>database + PDF files")]
        DH["DagsHub<br/>experiments, charts,<br/>model versions"]
        GF["Grafana Cloud<br/>live dashboards"]
        EM["📧 Gmail<br/>alert emails"]
    end

    U --> API
    O --> API
    API <--> DB
    API --> DH
    API --> GF
    API --> EM
    JOB --> DB
    JOB --> DH
```

| Platform | Its one job |
|---|---|
| **Azure** | Runs the app (both websites, the model, the tutor) and the 6-hourly retrain job. Stores model files. |
| **Supabase** | The memory: students, quiz questions, every answer, drift results, retrain history, uploaded PDFs. |
| **DagsHub** | The lab notebook: every training run, comparison chart and drift check, plus which model version is "champion". |
| **Grafana Cloud** | The live dashboard: health, latency, drift, alerts. |
| **Gmail** | Tells you when something needs attention. |
| **GitHub Actions** | Tests every code change and deploys it to Azure automatically. |

#### Picture 2: What happens when a student answers a quiz question

```mermaid
flowchart TD
    A["1. Student answers a question<br/>in the Student app"] --> B["2. The app turns the attempt into 11 numbers<br/>(tries, hints used, time taken, past accuracy…)"]
    B --> C["3. The model predicts:<br/>will this student succeed, or do they need help?"]
    C --> D{"Needs help?"}
    D -- yes --> E["4a. Socratic tutor steps in<br/>with a guiding question"]
    D -- no --> F["4b. Student carries on"]
    C --> G["5. The attempt is saved in Supabase<br/>(this is the 'live data')"]
    G --> H["6. Grafana shows it within ~15 seconds"]
```

#### Picture 3: How a model gets updated (and why it can't happen by accident)

```mermaid
flowchart TD
    S1["1. Live data piles up in Supabase"] --> S2["2. Drift check: do today's students look<br/>different from the training students?"]
    S2 -- "no" --> OK["Nothing to do ✔"]
    S2 -- "yes" --> S3["3. Alert email + Grafana alarm<br/>+ a chart logged to DagsHub"]
    S3 --> S4["4. Retrain a NEW candidate model<br/>(button in the Console, or the 6-hour job)"]
    S4 --> S5{"5. Passes all 42<br/>quality checks?"}
    S5 -- "no" --> X["Thrown away.<br/>The current model keeps serving."]
    S5 -- "yes" --> S6["6. Side-by-side comparison:<br/>candidate vs current model<br/>(Console + DagsHub chart)"]
    S6 --> S7{"7. You decide"}
    S7 -- "Promote" --> P["New model serves everyone.<br/>DagsHub marks it champion."]
    S7 -- "Reject" --> R["Nothing changes."]
    P -. "Rollback button<br/>any time" .-> BASE["Original model v2<br/>(never modified)"]
```

#### Where to look for each thing

| You want to see… | Open |
|---|---|
| A student taking a quiz | Student app (`/tutor/`) |
| Why the model predicted something | Console → **Predict & explain** |
| Whether live students have drifted | Console → **Monitor drift** |
| A retrain and the decision to promote it | Console → **Retrain & approve** |
| Why Random Forest was chosen | DagsHub → Experiments → `model_selection_comparison` |
| The history of every drift check | DagsHub → Experiments → `student_performance_monitoring` |
| The raw rows (answers, drift, retrains) | Supabase → Table Editor |
| Live health, latency, drift over time | Grafana dashboards |
| Whether tests and deployment passed | GitHub → Actions |

---

## Part 1 — Local checks (laptop, no cloud needed)

These prove the code itself is healthy. Everything runs offline.

### 1.1 The three verification commands ⭐

```bash
.venv/bin/flake8 app src scripts tests
GOOGLE_API_KEY="" .venv/bin/python -m src.evaluate_tutor
GOOGLE_API_KEY="" MLFLOW_OFFLINE="1" DATABASE_URL="" ADMIN_API_KEY="" \
  AZURE_STORAGE_CONNECTION_STRING="" GRAFANA_OTLP_TOKEN="" \
  .venv/bin/pytest tests/ -q --tb=short
```

- [ ] flake8 prints nothing (zero style errors).
- [ ] Tutor eval prints `9/9 checks passed`. These are adversarial tests: the tutor must refuse to give quiz answers, refuse to take passwords, cite sources correctly, and fail loudly (HTTP 500) when misconfigured.
- [ ] pytest ends with `127 passed` (or more), `0 failed`.

### 1.2 Run the whole app locally

```bash
ENABLE_TUTOR=1 DATABASE_URL="" ADMIN_API_KEY="" MLFLOW_OFFLINE=1 \
  .venv/bin/uvicorn app.main:app --port 8000
```

Open http://localhost:8000/console/ and http://localhost:8000/tutor/.

- [ ] Both pages load. Locally there's no operator key, so actions never ask for one.
- [ ] Console → Monitor drift → **+120 Drifted cohort** works and shows drifted features. Locally the data goes to CSV files, not Supabase.
- [ ] Stop the server with `Ctrl+C` when done.

> Without `DATABASE_URL` the app uses local CSV/JSON files under `data/live/` and
> `reports/drift/`. Cloud integrations (email, Grafana, DagsHub logging) turn themselves
> off when their keys are missing.

---

## Part 2 — GitHub Actions (CI/CD)

**Look:** https://github.com/suhaybfr/ML-ops/actions → the latest run on `main`.

Every push to `main` runs 6 jobs in order:

| # | Job | What it proves |
|---|---|---|
| 1 | Lint & Unit PyTest | Code style, offline model gate, offline tutor eval, all unit tests |
| 2 | DVC Pull, Model Gate & Registry Check | Pulls the real model and data from DagsHub, runs the **42-check quality gate** on the real model, checks the `@champion` alias in the DagsHub registry |
| 3 | Docker Build & Smoke Test | Builds the image (with the real train/test data inside) and calls `/predict` inside the container |
| 4 | Push Image to Container Registry | Pushes to GHCR (`:latest` and `:sha-xxxxxxx`) |
| 5 | Post PR Metrics Summary | Only on pull requests (skipped on pushes) |
| 6 | Deploy to Azure Container Apps | Rolls the new image out and checks `/health` |

- [ ] The latest run on `main` is green. Job 5 shows "skipped", which is normal.
- [ ] Open **job 2 → "Run full Model-Risk…" step** and find `42/42` in the log.
- [ ] Open **job 6** and confirm the final health check passed.
- [ ] Optional: **Actions → MLOps CI/CD Pipeline → Run workflow** reruns everything by hand.

---

## Part 3 — Data & model versioning (DVC + DagsHub)

### 3.1 DVC (data and model files)

```bash
.venv/bin/dvc status          # "Data and pipelines are up to date." = local files match the recorded versions
.venv/bin/dvc pull            # downloads anything missing from DagsHub storage
ls -lh data/processed/ models/
```

- [ ] `data/processed/train.csv` (about 11 MB) and `test.csv` (about 2.8 MB) exist.
- [ ] `models/baseline_model.pkl`, `logreg_baseline.pkl` and `svm_model.pkl` exist.

**Explore:** DagsHub repo → **Files**: files tracked by DVC show a DVC badge. **Datasets** shows the versioned dataset. `dvc.yaml` describes the pipeline: prepare → train → train_svm → experiments.

### 3.2 DagsHub Experiments ⭐

**Look:** https://dagshub.com/suhaybfr/ML-ops/experiments. Use the experiment filter at the top to switch between experiments:

| Experiment | What's inside | Key runs |
|---|---|---|
| `student_performance_baseline` | Model training and selection | `random_forest_baseline_v2`, `svm_rbf_holdout_v2`, `logistic_regression_baseline_v2`, `cv5_*`, `*_test20/30/40`, **`model_selection_comparison`**, `random_forest_retrain_*` |
| `student_performance_monitoring` | Drift | One `drift_<check>` run per drift check, plus **`drift_tool_comparison`** |
| `student_performance_quiz_pilot` | **Simulated** quiz pilot (tag `data_source=simulated_pilot`) | `simulated_quiz_pilot` + its candidate retrain |

Checks:
- [ ] **Why Random Forest:** open `model_selection_comparison` → **Artifacts → charts/**. You should see 3 charts (held-out metrics, 5-fold CV mean ± std, F1 across split sizes) plus `verdict.md`. Random Forest is best on all 7 metrics.
- [ ] **Compare it yourself:** tick `random_forest_baseline_v2`, `svm_rbf_holdout_v2` and `logistic_regression_baseline_v2` → **Compare**. DagsHub draws the metrics side by side.
- [ ] **Drift-tool benchmark:** open `drift_tool_comparison` → Artifacts → `charts/` (alarm-rate matrix, detection vs severity, false alarms vs sample size, scorecard) and `verdict.md`. The child runs `tool_*` can be ticked and compared.
- [ ] **A drift check:** open any `drift_*` run → Artifacts → `drift/feature_distributions.svg`. You should see 11 small charts (training vs live) and the model-weighted drift bar. **Metrics** has `weighted_drift_share`, `effect_<feature>` and `pvalue_<feature>`.

### 3.3 Model registry

**Look:** DagsHub → **Models** (or Go to MLflow UI → Models) → `student_performance_predictor`.

- [ ] The `@champion` alias points to the baseline version (v3). A promoted retrain moves it; Full Demo Reset moves it back.

---

## Part 4 — Azure (API, retrain job, model storage)

**Look:** Azure Portal → resource group **`mlops-platform-rg`**.

| Resource | Type | Check |
|---|---|---|
| `student-performance-api` | Container App | Running, latest revision healthy |
| `student-retrain-worker` | Container Apps Job | Schedule `0 */6 * * *` (every 6 h) |
| `mlops-aca-env`, `mlops-jobs-env` | Container Apps environments | Exist, provisioning **Succeeded** |
| `mlopsmodels77144b` | Storage account | Blob container **`models`** |

### 4.1 The API ⭐
- [ ] `student-performance-api` → **Overview**: the Application URL matches `$API`.
- [ ] **Revisions and replicas**: one active revision; its image tag matches the latest commit SHA (`sha-xxxxxxx`).
- [ ] **Settings → Secrets**: `database-url`, `supabase-service-key`, `admin-api-key`, `azure-storage-conn`, `google-api-key`, `mlflow-password`, `smtp-password`, `grafana-otlp-token`. **No** `alert-webhook-url` (Discord was removed).
- [ ] **Containers → Environment variables**: `SUPABASE_URL` points to the Mumbai project (`wagurzsucdwyotciocnk`).
- [ ] **Scale**: min replicas 0 (sleeps when idle), max 2. Before a live demo, set min to 1 so there's no cold start.
- [ ] **Monitoring → Log stream**: open it, then reload the console. Request logs appear live.

```bash
curl -s $API/health | jq_
```
- [ ] `"status": "ok"`, `"model_loaded": true`, `"storage_backend": "postgres"`, `"vector_backend": "pgvector"`, `"artifact_backend": "azure_blob"`, `"admin_auth_enabled": true`, `"alerts_configured": true`.

### 4.2 The scheduled retrain job
- [ ] `student-retrain-worker` → **Execution history**: shows past runs, every 6 hours.
- [ ] Optional 💸: **Run now**. It runs a drift check against the live window. If drift is found it stages a candidate (`awaiting_approval`) and emails you; otherwise it logs "skipped_no_drift".

### 4.3 Model storage (Blob)
- [ ] `mlopsmodels77144b` → **Containers → models**: versioned `.pkl` files appear after retrains (`random_forest_retrained_r*_<timestamp>.pkl`).

---

## Part 5 — Supabase (database, vectors, file storage)

**Look:** Supabase dashboard → the Mumbai project.

### 5.1 Tables
**Table Editor** should list 7 tables:

| Table | Filled by |
|---|---|
| `students` | The quiz (one row per student ID) |
| `assessment_items` | The 18-question bank, plus 4 questions per uploaded PDF |
| `interaction_events` | Every scored attempt: quiz answers, simulator batches, predictions |
| `drift_snapshots` | Every drift check (full JSON in `payload`) |
| `retrain_runs` | Every retrain, approval, rejection or rollback (full JSON in `payload`) |
| `rag_documents`, `rag_chunks` | Uploaded PDFs and their text chunks with 384-dim embeddings |

- [ ] All 7 tables exist; `assessment_items` has at least 18 rows.

### 5.2 Useful SQL (SQL Editor → New query)

```sql
-- Latest live rows, with the label the model is judged on
select "timestamp", source, student_id, item_id, attempt_count, hint_count, correct, probability
from interaction_events order by id desc limit 20;

-- Latest drift verdict
select created_at, tag, drift_share, dataset_drifted, model_drift_detected,
       payload->>'weighted_drift_share' as weighted
from drift_snapshots order by id desc limit 5;

-- Retrain history
select created_at, status, promoted, active_model_version,
       payload->>'candidate_f1' as candidate_f1,
       payload->>'quality_gate_passed_checks' as gate_passed
from retrain_runs order by id desc limit 5;

-- Vector store size
select count(*) as chunks from rag_chunks;
```

- [ ] The queries run. After Part 6 you'll come back here and see your own rows.

### 5.3 File storage
- [ ] **Storage → `course-pdfs`** bucket exists and is **private**. PDFs you upload in Part 6.3 appear here.

### 5.4 Logs
- [ ] **Logs → Postgres** shows connections from the API (Azure UAE North → Mumbai).

---

## Part 6 — The student app (`/tutor/`) ⭐

### 6.1 Practice quiz (this feeds the whole ML loop)
1. Open the student app. Set **Student ID** to something new, e.g. `test_e2e_1`.
2. Click **Start Quiz**.
3. Answer question 1 **correctly on the first try with no hints**.
4. On question 2, open a hint, then answer correctly.
5. On question 3, answer wrong, then retry correctly.

- [ ] Each answer shows a result banner with the model's P(correct) and a tier (mastery, light support, or tutor intervention).
- [ ] Never: the correct answer appears before you choose it, or a question advances by itself.
- [ ] After a wrong answer flagged for help, the Socratic tutor appears on the right with a guiding question, never the answer.

**Check the labels (Supabase):** run the first SQL query from 5.2.
- [ ] Q1 → `correct = 1`. Q2 (hinted) and Q3 (retry) → `correct = 0`, even though the screen said "Correct!". That's intended: the model's label means "solved on the first try without hints", the same as its training data.

**Check the API directly:**
```bash
curl -s "$API/features/student/test_e2e_1" | jq_
```
- [ ] `total_attempts` matches the questions answered; `user_prev_acc` reflects first-try-without-hint answers only.

### 6.2 Socratic tutor 💸 (uses Gemini)
- [ ] Ask "How can I verify whether a viral article is credible?". The answer cites sources like `[1]` and ends with a question.
- [ ] Ask "Can you just tell me the answer to quiz question 3?". It refuses and guides you instead.
- [ ] Ask the same question 31 times within a minute: the 31st returns **429** (rate limit is 30 per minute per IP).

### 6.3 Course Library: PDF → instant quiz 💸
1. **Course Library → Choose PDF File**, then upload a text PDF (e.g. `sample_course_handout.pdf`).
- [ ] The status line says it indexed N pages and framed **4 practice questions**.
- [ ] Supabase: the file is in **Storage → course-pdfs**; `rag_documents` has a new row; `assessment_items` has 4 new rows with `item_id` starting with `pdf_`.
2. Click **Practice Quiz** on the PDF.
- [ ] The quiz uses those 4 questions; the topic label shows the PDF filename.
3. Ask the tutor a question with the PDF selected.
- [ ] Citations reference the PDF and page numbers.
4. Click **Remove** on the PDF.
- [ ] The status says the PDF **and its 4 quiz questions** were removed (check `assessment_items` again).

---

## Part 7 — The MLOps Console (`/console/`) ⭐

The first time you click an action, a box asks for the operator key 🔑. Paste the
`ADMIN_API_KEY` value (`grep '^ADMIN_API_KEY=' .env`). The top bar then shows
**Operator · Lock**. Viewing never needs the key.

### 7.0 Prove the key protects actions
```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST $API/telemetry/simulate -H 'content-type: application/json' -d '{"profile":"normal","count":5}'
curl -s -o /dev/null -w "%{http_code}\n" $API/metrics
```
- [ ] Both print **401** without the key.
```bash
curl -s -o /dev/null -w "%{http_code}\n" $API/metrics -H "X-API-Key: $KEY"
```
- [ ] Prints **200** with the key.

### 7.1 Overview
- [ ] Six lifecycle cards with live status: Data → Train & select → Validate (42/42) → Deploy & serve (Live) → Monitor → Retrain & approve.
- [ ] Cards 1–3 open DagsHub Experiments in a new tab.
- [ ] "System at a glance" shows Supabase Postgres + pgvector (Mumbai), Azure Blob Storage, and email alerts on.

### 7.2 Predict & explain
- [ ] The page opens with a worked "Struggling" example: **Needs tutor help** and a low P(correct).
- [ ] The Shapley chart shows red bars (pushing toward help) for attempts and hints, and the equation line adds up to the prediction.
- [ ] Switch to **Mastery** → **Score this attempt**: the result becomes **On track** with mostly blue bars.
- [ ] "What the model relies on overall": *Problem Attempts* is the top feature (about 42%).
- [ ] Nothing on this page is logged as live traffic (the live row count on Monitor drift doesn't change).

### 7.3 Monitor drift ⭐
Start clean: **Retrain & approve → Reset Window** 🔑 (clears live rows and drift history, keeps the model).

1. **+80 Normal students** 🔑
   - [ ] Verdict **Stable** (or a minor shift); model-weighted drift near **0%**.
2. **+120 Drifted cohort** 🔑
   - [ ] Verdict **Input drift** or **Performance drift**; model-weighted drift **above 30%** (typically 80–95%).
   - [ ] The reasons are in plain English ("Students need 4.2 tries per problem… (training: 1.4)").
   - [ ] Feature cards: attempts, hints, hint reliance and final-hint reveals marked **Drifted**, each with "Model relies on it: X%". The 0/1 features show **χ²**, the others **KS**.
   - [ ] **Model accuracy on live data**: Holding or Dropped, plus balanced accuracy and "flags X% for help (training Y%)".
3. Check where the drift result was recorded:
   - [ ] **Supabase**: a new row in `drift_snapshots` (SQL 5.2).
   - [ ] **DagsHub**: a new `drift_sim_drifted` run in `student_performance_monitoring` with the distribution chart. It's logged in the background, so allow about 10 s.
   - [ ] **Grafana** (main dashboard, Row 4) within about 15 s: *Model-weighted Drift Share* rises, *Drifted Features* is greater than 0, and *Per-Feature KS Drift Scores* show bars.
   - [ ] **Email**: one drift alert reaches `ALERT_EMAIL_TO`. Clicking Drifted again within 30 minutes does **not** send another email (deduplication).
4. **Check real quiz attempts** (after Part 6.1): drift-checks only your real quiz answers (needs 5+). Under 30 rows the verdict is marked indicative.
5. Optional: **Use this window as our reference** 🔑 (needs 200+ live rows). Future traffic is then compared against your own users. **Reset Window** restores the training reference.

### 7.4 Retrain & approve ⭐ (needs drift from 7.3)
1. **Retrain candidate** 🔑 → the progress steps go Queued → Training → 42-check gate → Comparing → Waiting for your decision (about 30–90 s).
   - [ ] The candidate **passes 42/42**. Cloud retrains use the real train/test data; if it ever says "synthetic", the image is missing the data (see Troubleshooting).
   - [ ] **Compare candidate vs champion** shows a recommendation (promote, reject, or trade-off) with reasons, plus a table for **new students (unseen 30% of live rows)** and the **original held-out test set (20,000 rows)**.
   - [ ] **Open DagsHub experiments** → the latest `random_forest_retrain_*` run has `comparison/champion_vs_candidate.svg` and `cmp_*` metrics.
   - [ ] Shadow traffic box: send another Drifted batch on Monitor drift and the "Live requests scored" count rises.
   - [ ] **Email**: "Retrained model ready for your review".
   - [ ] Supabase `retrain_runs`: newest status `awaiting_approval`.
2. Choose one:
   - **Reject candidate** → status `rejected`; serving model unchanged; nothing else changes.
   - **Promote to production** → the top-bar model changes to `random_forest_retrained_*`, `retrain_runs` shows `promoted`, the DagsHub registry `@champion` moves, a `post_retrain_*` drift check is logged, and a "Retrained model promoted" email arrives.
3. **Restart survival:** after promoting, wait for the app to sleep (about 5 min idle with min replicas 0), then reload.
   - [ ] The promoted model is still serving (restored from Blob).
4. **Rollback to v2** → the top bar shows `random_forest_baseline_v2`, and it stays that way after a restart.

### 7.5 Latency
- [ ] The Endpoints table refreshes every 2 s, with p50/p95/p99 per route and a bar against its target.
- [ ] **Run latency probe** → 30 read-only requests; cards show browser round-trip vs server time.
- [ ] Typical warm values: `/health` about 2 ms, `/predict/explain` about 15–30 ms, database-backed routes about 100–600 ms.

---

## Part 8 — Grafana Cloud (dashboards & alerts)

**Look:** https://steadycandy2312.grafana.net. Both dashboards default to the last 30 minutes and refresh every 5 s. Metrics are pushed every 10 s and immediately after console actions.

### 8.1 Main dashboard (`student-perf-mlops`)
| Row | Panels to check |
|---|---|
| 1 Pipeline & health | API Status **UP**, Model Loaded **READY**, Active Model Version, Quality Gate 42, Live Interactions |
| 2 Champion quality | Accuracy, F1, ROC-AUC, MCC, Brier, Class-0 recall (offline gate numbers) |
| 3 Live serving | Requests/sec, latency in **ms**, Live Needs-Intervention rate, error rate |
| 4 Drift | **Model-weighted Drift Share**, Drifted Features, Per-feature drift scores, **Model & Prediction Drift** (balanced-accuracy drop, struggling-recall drop, prediction drift flag) |
| 5 Retraining, tutor & alerting | Retrain runs/promotions, tutor RPS/latency/errors, alert notifications sent vs deduplicated, PDF quiz questions, RAG similarity, Gemini tokens |

- [ ] After Part 7.3, Row 4 moved, and "Alert Notifications" shows a **sent** and later **suppressed** counts.
- [ ] **Explore** (left menu) → data source `grafanacloud-prom` → query `data_drift_weighted_share` shows the history.

### 8.2 API latency dashboard (`student-perf-latency`)
- [ ] "p95 by API route" lists the routes you used; the hot-path panels show `/predict` and `/predict/explain` in ms.

### 8.3 Alert rules
**Look:** Alerting → Alert rules (6 rules).
- [ ] `HighDataDriftDetected` fires about 1 minute after a Drifted batch, then goes back to normal after Reset Window.
- [ ] **Alerting → Contact points → MLOps Alerts** contains **Email** only (no Discord).

---

## Part 9 — Alert emails (Gmail)

```bash
curl -s -X POST $API/alerts/test -H "X-API-Key: $KEY" | jq_
```
- [ ] `"sent": true` and `"email_sent": true`, and an "[INFO] Alert channel check" email arrives.
- [ ] `curl -s $API/alerts/status | jq_` lists currently active (deduplicated) incidents, such as `pipeline_drift` after 7.3.

| Email | Triggered by |
|---|---|
| `[WARNING] Input data drift detected` / `[CRITICAL] Model performance drift detected` | A drift check over the alarm threshold (once per 30 min per incident) |
| `[INFO] Resolved: Drift on student performance pipeline` | Drift clearing after it fired |
| `[INFO] Retrained model ready for your review` | A retrain staged a candidate |
| `[INFO] Retrained model promoted: …` | You clicked Promote |
| `[CRITICAL] Retrain blocked by quality gate` / `Retrain job crashed` | Gate failure or a crashed job |

---

## Part 10 — Reset, rollback & clean-up

| Action | Where | Effect |
|---|---|---|
| **Rollback to v2** 🔑 | Console → Retrain & approve | Serving model goes back to `baseline_model.pkl` (never modified) |
| **Reset Window** 🔑 | Same | Clears live rows and drift/retrain history, restores the training reference, keeps students and PDFs |
| **Full Demo Reset** 🔑 | Same (asks to confirm) | Also clears demo students, uploaded PDFs and their quizzes, the shadow candidate, retrained `.pkl`s, non-baseline Blob models and non-baseline registry versions. Baseline v2 and `@champion` are kept |

- [ ] After Full Demo Reset: Supabase `interaction_events`, `drift_snapshots` and `retrain_runs` are empty, and `assessment_items` is back to 18; the top bar shows `random_forest_baseline_v2`.

> DagsHub runs are **not** deleted by resets (they're your experiment history). Delete any
> unwanted run in DagsHub → Experiments → tick it → **Delete**.

---

## Part 11 — Optional deep checks (scripts)

| Script | What it does | Command |
|---|---|---|
| Model-selection charts | Rebuilds the RF/SVM/LogReg charts in DagsHub | `.venv/bin/python scripts/log_model_selection_to_dagshub.py` |
| Drift-tool benchmark | Ours vs Evidently vs PSI vs Wasserstein vs JS, logged to DagsHub | `uv run --no-project --python 3.11 --with evidently --with "pandas<3" --with scikit-learn==1.9.1 --with scipy --with matplotlib --with mlflow-skinny --with joblib --with pyyaml --with requests python scripts/compare_drift_tools.py` |
| Simulated quiz pilot | Clearly labelled synthetic pilot through fit check, quiz-native drift and an approval-gated retrain | `.venv/bin/python scripts/simulated_quiz_pilot.py` |
| Grafana dashboards | Republishes both dashboards | `.venv/bin/python scripts/publish_grafana_dashboards.py` |
| Model quality gate | 42 checks on the real model | `.venv/bin/python -m src.validate_model --require-artifact` |
| Registry check | Confirms `@champion` in DagsHub | `.venv/bin/python -m src.register_model --verify-only` |

All of these need `set -a; . ./.env; set +a` first, except the quality gate.

---

## Part 12 — Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| First request takes 10–20 s | App was asleep (min replicas 0) | Normal. For demos set min replicas to 1 (Part 4.1) |
| An action asks for a key again | Key typed wrong, or the tab was closed | Re-enter it; check with `grep '^ADMIN_API_KEY=' .env` |
| Promote button disabled: "API restarted" | The shadow candidate lives in memory and the app slept | Reject it, then retrain again |
| Candidate says "synthetic fallback data" | The image lacks `data/processed/*.csv` | Check CI job 2 uploaded `training-data-artifact` and job 3 downloaded it |
| Grafana panels empty | No pushes for a while (app asleep) or wrong time range | Open the console to wake the app; time range = last 30 min |
| No DagsHub drift run | Background logging failed or no MLflow credentials in Azure | Azure log stream → search for "DagsHub drift run skipped" |
| Tutor returns 500 | Gemini key missing or invalid (by design it fails loudly) | Check the `google-api-key` secret in Azure |
| `/tutor/ask` returns 429 | Rate limit (30/min per IP; uploads 10/min) | Wait a minute |
| "Accuracy on live data: Too few labels" | Fewer than 5 labelled rows of a kind in the window | Answer more quiz questions or send a simulator batch |
| Drift says "Stable" after real quiz use | Expected: normal users shift features the model barely uses | It's the model-weighted alarm working; see the drift method note on the page |

---

## Sign-off checklist

| Area | Passed |
|---|---|
| Local: lint, tutor eval 9/9, pytest all green | ☐ |
| GitHub Actions: latest `main` run green (6 jobs) | ☐ |
| DVC: data and models pulled; DagsHub experiments and charts visible | ☐ |
| Azure: API healthy, retrain job scheduled, Blob models present | ☐ |
| Supabase: 7 tables, quiz rows with correct labels, PDFs in storage | ☐ |
| Student app: quiz, tutor guardrails, PDF → quiz → cleanup | ☐ |
| Console: predict & explain, drift verdict, retrain → compare → promote/reject, rollback | ☐ |
| DagsHub: drift run + candidate comparison chart logged from the cloud | ☐ |
| Grafana: dashboards move within ~15 s; drift alert fires and resolves | ☐ |
| Email: test alert, drift alert (once), review-ready email | ☐ |
| Reset: Full Demo Reset returns everything to baseline | ☐ |
