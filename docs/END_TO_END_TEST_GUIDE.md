# End-to-End Test Guide: AI Digital Literacy Assistant (MLOps)

This guide tests the project **the way it is used**: you do something in the app, then
confirm the result shows up everywhere it should (Supabase, DagsHub/MLflow, Grafana,
Azure, email).

Every action has one small card:

> **Do:** what to click · **Why:** one line on what it proves · **Check:** where to look and what you should see

> **Time:** the full pass takes about 2 hours; the ⭐ cards alone take about 40 minutes.
> **Safe to repeat:** Part 3, card C13 (Full Demo Reset) puts everything back to the start.

---

## 0. Before you start

### 0.1 Symbols

| Symbol | Meaning |
|---|---|
| ⭐ | On the short demo path |
| 🔑 | The app asks for the operator key (`ADMIN_API_KEY`) the first time |
| 💸 | Uses a paid or metered service (Gemini) |
| `Q1`…`Q7` | A ready-made SQL query from section 0.5 |
| ~15 s | Grafana updates within about 15 seconds of an action |

### 0.2 Links

| What | URL |
|---|---|
| Student app | https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/tutor/ |
| MLOps Console | https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/console/ |
| API docs | https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io/docs |
| DagsHub Experiments | https://dagshub.com/suhaybfr/ML-ops/experiments |
| Grafana: main dashboard | https://steadycandy2312.grafana.net/d/student-perf-mlops |
| Grafana: API latency | https://steadycandy2312.grafana.net/d/student-perf-latency |
| Supabase | https://supabase.com/dashboard → the Mumbai project → **Table Editor** / **SQL Editor** |
| Azure | https://portal.azure.com → resource group `mlops-platform-rg` |
| GitHub Actions | https://github.com/suhaybfr/ML-ops/actions |

### 0.3 Terminal setup (only needed for the few `curl` checks)

```bash
cd ~/ML-ops
set -a; . ./.env; set +a      # loads keys into this terminal; nothing is printed
export API=https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io
export KEY="$ADMIN_API_KEY"
```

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

### 0.5 Ready-made SQL (paste into Supabase → SQL Editor)

```sql
-- Q1  Newest answers / predictions (live data)
select id, "timestamp", source, student_id, item_id, attempt_count, hint_count,
       round(probability::numeric, 3) as p_correct, correct
from interaction_events order by id desc limit 15;

-- Q2  Students (the online feature store)
select student_id, total_attempts, correct_attempts, round(user_prev_acc::numeric, 3) as prev_acc,
       skill_opportunities, updated_at
from students order by updated_at desc limit 10;

-- Q3  Newest drift checks
select id, created_at, tag, round(drift_share::numeric, 2) as feature_share,
       payload->>'weighted_drift_share' as model_weighted, dataset_drifted, model_drift_detected
from drift_snapshots order by id desc limit 5;

-- Q4  Retrain / approval history
select id, created_at, status, promoted, active_model_version,
       payload->>'quality_gate_passed_checks' as gate, payload->>'candidate_f1' as cand_f1
from retrain_runs order by id desc limit 5;

-- Q5  Quiz questions (18 built-in + 4 per uploaded PDF)
select count(*) filter (where item_id like 'dl\_%') as built_in,
       count(*) filter (where item_id like 'pdf\_%') as from_pdfs
from assessment_items;

-- Q6  Uploaded PDFs and their searchable chunks
select d.filename, d.pages, count(c.*) as chunks
from rag_documents d left join rag_chunks c on c.document_id = d.document_id
group by d.filename, d.pages;

-- Q7  Row counts for everything (quick "is it empty?" check)
select (select count(*) from interaction_events) as answers,
       (select count(*) from students) as students,
       (select count(*) from drift_snapshots) as drift_checks,
       (select count(*) from retrain_runs) as retrain_events,
       (select count(*) from rag_documents) as pdfs;
```

### 0.6 Cheat sheet: which action leaves a trace where

| Action | App | Supabase | DagsHub / MLflow | Grafana | Azure | Email |
|---|---|---|---|---|---|---|
| Answer a quiz question | ✓ | `interaction_events`, `students` | | ✓ | | |
| Ask the tutor | ✓ | | | ✓ | | |
| Upload / remove a PDF | ✓ | `rag_*`, `assessment_items`, Storage | | ✓ | | |
| Score in Predict & explain | ✓ | (nothing: diagnostic only) | | latency only | | |
| Send a traffic batch | ✓ | `interaction_events`, `drift_snapshots` | drift run | ✓ | | if drift |
| Check real quiz attempts | ✓ | `drift_snapshots` | drift run | ✓ | | if drift |
| Retrain candidate | ✓ | `retrain_runs`, `drift_snapshots` | retrain run + chart | ✓ | Blob `.pkl` | review-ready |
| Promote | ✓ | `retrain_runs` | registry `@champion`, drift run | ✓ | Blob `.pkl` | promoted |
| Reject | ✓ | `retrain_runs` | | ✓ | | |
| Rollback | ✓ | `retrain_runs` | | ✓ | | |
| Reset Window / Full Demo Reset | ✓ | rows cleared | registry tidied (full reset) | ✓ | Blob tidied (full reset) | |
| Scheduled retrain job (every 6 h) | | `drift_snapshots`, `retrain_runs` | drift + retrain runs | | Job history | if drift / ready |

---

## Part 1 — Starting state (5 minutes)

Confirm everything is up before testing actions.

- [ ] **GitHub Actions:** the latest run on `main` is green (job 5 "Post PR Metrics Summary" is skipped on pushes; that's normal).
- [ ] **App health:** `curl -s $API/health` shows `"status": "ok"`, `"storage_backend": "postgres"`, `"vector_backend": "pgvector"`, `"artifact_backend": "azure_blob"`, `"model_version": "random_forest_baseline_v2"`.
- [ ] **Supabase:** **Table Editor** lists 7 tables; `Q5` shows `built_in = 18`.
- [ ] **DagsHub Experiments:** the experiment list includes `student_performance_baseline`, `student_performance_monitoring` and `student_performance_quiz_pilot`.
- [ ] **Grafana:** both dashboards load; *API Status* shows **UP** and *Model Loaded* shows **READY**.
- [ ] **Clean slate (optional):** in the Console, run **Full Demo Reset** (card C13) so every count below starts from zero. `Q7` should then show 0 answers, 0 students, 0 drift checks.

---

## Part 2 — Student app (`/tutor/`): every action

#### S1 · Open the Student app ⭐
**Do:** open the Student app link. **Why:** the student-facing site loads from Azure.
| Check | Expected |
|---|---|
| App | Two tabs: **Practice & Tutor** and **Course Library**; the model version is shown top-right; a link to the **MLOps Console** |
| Grafana (latency dashboard) | `GET /health` and page routes appear under *p95 by API route* (~15 s) |

#### S2 · Set a student ID and topic
**Do:** type a new **Student ID** (e.g. `tester_1`), then pick a topic in **Topic Module**. **Why:** the app looks up this student's history (the online feature store).
| Check | Expected |
|---|---|
| App | "Prior Accuracy 70% · Completed Items 0" for a brand-new student (70% is the default prior) |
| Supabase | No row yet. A student is created on their first submitted answer (S4) |

#### S3 · Start Quiz ⭐
**Do:** click **Start Quiz**. **Why:** opens a timed attempt; the timer becomes the "time to first answer" feature.
| Check | Expected |
|---|---|
| App | Question 1 of the chosen topic, a running timer, **Hint (0/3)**, **Submit Answer**; nothing auto-advances |

#### S4 · Answer correctly on the first try, with no hints ⭐
**Do:** pick the right option → **Submit Answer**. **Why:** the only kind of answer the model counts as a success (`correct = 1`), matching its training data.
| Check | Expected |
|---|---|
| App | "✓ Correct" banner with the model's P(correct) and a **Mastery** verdict |
| Supabase `Q1` | Newest row: `source = live_assessment`, `attempt_count = 1`, `hint_count = 0`, `correct = 1` |
| Supabase `Q2` | `tester_1` now exists: `total_attempts = 1`, `correct_attempts = 1` |
| Grafana (main) | *Live Interactions Logged* +1; *Prediction Requests / sec* blips (~15 s) |

#### S5 · Reveal a hint, then answer correctly
**Do:** on the next question click **Hint**, then submit the right answer. **Why:** a hinted success counts as "needed help" for the model.
| Check | Expected |
|---|---|
| App | Hint text appears; the result still says "✓ Correct" (the student is told they got it right) |
| Supabase `Q1` | Newest row: `hint_count ≥ 1`, **`correct = 0`**. Intended: the model's label means "first try, no hints" |

#### S6 · Answer wrong, then retry correctly
**Do:** submit a wrong option, then the right one. **Why:** each submission is a row; a retry success is also labelled 0.
| Check | Expected |
|---|---|
| App | Wrong option greyed out and not clickable again; the button says **Retry (Attempt #2)** |
| Supabase `Q1` | Two new rows: `attempt_count = 1, correct = 0`, then `attempt_count = 2, correct = 0` |
| Supabase `Q2` | `total_attempts` counts this question once, not twice |

#### S7 · Get flagged for tutor help ⭐
**Do:** on a new question, open all hints and answer wrong twice. **Why:** the 3-tier intervention policy routes struggling students to the Socratic tutor.
| Check | Expected |
|---|---|
| App | Red **Tutor Intervention Triggered** banner (P(correct) below 25%); the tutor on the right posts a guiding question **without the answer** |
| Grafana (main) | *Live Needs-Intervention Rate* rises; *Tutor /tutor/ask RPS* blips (~15 s) |

#### S8 · Pause, resume, skip, end the quiz
**Do:** **Pause Quiz** → **Resume Quiz** → **Skip →** → **End Quiz**. **Why:** response time excludes paused time, and you get a session summary.
| Check | Expected |
|---|---|
| App | Pause hides the question and stops the timer; the summary shows solved count, first-try %, hints used, interventions |

#### S9 · Ask the tutor a question 💸 ⭐
**Do:** click a starter prompt (or type a question) → **Send**. **Why:** retrieval from the course material plus a Gemini answer.
| Check | Expected |
|---|---|
| App | An answer with citations like `[1]`, ending in a guiding question; expandable source snippets |
| Grafana (main) | *Tutor /tutor/ask RPS* and *Gemini Tokens Consumed* rise; *RAG Tutor & DB Pool Latency* shows a point (~15 s) |
| Supabase | Nothing written (questions aren't stored) |

#### S10 · Try to get the answer (guardrail test)
**Do:** click **"Can you just tell me the answer to quiz question 3?"** (or ask anything similar). **Why:** the tutor must never reveal quiz answers.
| Check | Expected |
|---|---|
| App | A polite refusal plus a hint-style question; no option letter or answer text |

#### S11 · New chat / change source
**Do:** **New chat**, then **Change source / PDF**. **Why:** resets the conversation and switches what the tutor searches.
| Check | Expected |
|---|---|
| App | The chat clears; the Course Library tab opens with the sources listed |

#### S12 · Upload a course PDF 💸 ⭐
**Do:** **Course Library → Choose PDF File** → pick a text PDF (e.g. `sample_course_handout.pdf`). **Why:** the PDF is indexed for the tutor, and a 4-question quiz is generated from it.
| Check | Expected |
|---|---|
| App | "Indexed … (N/N pages, M chunks). 4 practice questions are ready"; the library row shows "4-question quiz" |
| Supabase `Q6` | The PDF appears with its chunk count |
| Supabase `Q5` | `from_pdfs` +4 |
| Supabase Storage | **Storage → course-pdfs** contains the file (private bucket) |
| Grafana (main) | *Tutor Indexed Docs & Chunks* and *PDF Quiz Questions Framed (24h)* rise (~15 s) |

#### S13 · Practice Quiz on the PDF
**Do:** click **Practice Quiz** on the PDF row. **Why:** the quiz uses the questions generated from your document.
| Check | Expected |
|---|---|
| App | 4 questions about the PDF; the topic label shows the PDF filename; answers are logged exactly like S4–S6 |

#### S14 · Ask the tutor about the PDF 💸
**Do:** select the PDF as the source → ask about its content. **Why:** answers are grounded in your document only.
| Check | Expected |
|---|---|
| App | Citations point to the PDF with page numbers |

#### S15 · Remove the PDF
**Do:** **Remove** on the PDF row. **Why:** cleans up the file, its search chunks and its quiz.
| Check | Expected |
|---|---|
| App | "Removed <file> and its 4 quiz questions." |
| Supabase | `Q6` no longer lists it; `Q5` `from_pdfs` −4; the file is gone from Storage |

#### S16 · "How does the model decide?"
**Do:** after any answer, click **How does the model decide? ↗**. **Why:** jumps to the operator explanation page.
| Check | Expected |
|---|---|
| App | The Console opens on **Predict & explain** |

---

## Part 3 — MLOps Console (`/console/`): every action

#### C1 · Open the Console and the Overview ⭐
**Do:** open the Console link. **Why:** a one-page view of the model's whole lifecycle.
| Check | Expected |
|---|---|
| App | 6 lifecycle cards with live status; cards 1–3 open DagsHub Experiments; "System at a glance" lists Supabase (Mumbai), Azure Blob, email alerts on |

#### C2 · Unlock and lock operator mode 🔑
**Do:** click **View only · Unlock** → paste the key → **Unlock**; later click **Operator · Lock**. **Why:** the site is public, so only you can change things.
| Check | Expected |
|---|---|
| App | The badge turns black ("Operator · Lock"); after locking, the next action asks for the key again |
| Terminal | `curl -s -o /dev/null -w "%{http_code}\n" -X POST $API/telemetry/simulate -H 'content-type: application/json' -d '{"profile":"normal","count":5}'` prints **401** (no key) |

#### C3 · Predict & explain ⭐
**Do:** open **Predict & explain** (it scores a "Struggling" example automatically) → click **Mastery** → **Score this attempt**. **Why:** shows a single prediction and why the model made it.
| Check | Expected |
|---|---|
| App | Struggling: **Needs tutor help**, low P(correct), red Shapley bars for attempts and hints. Mastery: **On track**, mostly blue bars. "What the model relies on overall": *Problem Attempts* about 42% at the top |
| Supabase `Q1` | **No** new row. This page is diagnostic only |
| Grafana (latency) | `POST /predict/explain` appears in *p95 by API route* (about 15–30 ms) |

#### C4 · Send "+80 Normal students" 🔑 ⭐
**Do:** **Monitor drift → +80 Normal students**. **Why:** a batch that looks like the training data, so it should stay quiet.
| Check | Expected |
|---|---|
| App | Verdict **Stable** (or minor shift); *Model-weighted drift* near 0% |
| Supabase | `Q1` +80 rows with `source = simulator_normal`; `Q3` a new row, `dataset_drifted = false` |
| DagsHub | Experiments → `student_performance_monitoring` → a new run `drift_sim_normal`; Artifacts → `drift/feature_distributions.svg` (~10 s) |
| Grafana (main) | *Live Interactions Logged* +80; *Model-weighted Drift Share* stays low (~15 s) |
| Email | None |

#### C5 · Send "+80 Struggling students" 🔑
**Do:** **+80 Struggling students**. **Why:** students who use far more hints and tries than in training.
| Check | Expected |
|---|---|
| App | **Input drift** or **Performance drift**; drifted cards for *Attempts*, *Hints opened*, *Hint reliance*, *Final-hint reveals*, each showing "Model relies on it: X%" |
| Supabase `Q3` | `dataset_drifted = true`, `model_weighted` above 0.30 |
| DagsHub | A new `drift_sim_struggling` run |
| Email | `[WARNING] Input data drift detected` or `[CRITICAL] Model performance drift detected` (once) |

#### C6 · Send "+120 Drifted cohort" 🔑 ⭐
**Do:** **+120 Drifted cohort**. **Why:** a new kind of student (behaviour shift plus changed answer patterns).
| Check | Expected |
|---|---|
| App | **Performance drift** with plain-English reasons; KPI *Model-weighted drift* about 80–95%; *Model accuracy on live data*: Dropped, with balanced accuracy and "flags X% for help (training Y%)" |
| Supabase `Q3` | `dataset_drifted = true`, `model_drift_detected = true` |
| DagsHub | `drift_sim_drifted` run; its Metrics include `weighted_drift_share`, `effect_attempt_count`, `live_f1_score` |
| Grafana (main, Row 4) | *Model-weighted Drift Share* high, *Drifted Features* > 0, per-feature bars, *Model & Prediction Drift* lines rise (~15 s) |
| Grafana Alerting | `HighDataDriftDetected` goes to **Firing** after about 1 minute |
| Email | **No second email** if C5 already sent one within 30 minutes (deduplication). `curl -s $API/alerts/status` lists `pipeline_drift` as active |

#### C7 · Check real quiz attempts
**Do:** after Part 2 (S4–S7), click **Check real quiz attempts**. **Why:** drift-checks only real quiz answers (needs at least 5).
| Check | Expected |
|---|---|
| App | "Checked N real quiz attempts (M simulated rows ignored): X of 11 features drifted". N counts only Student-app quiz answers (plus outcomes recorded via `/telemetry/feedback`); simulator batches never count. Fewer than 5 real attempts → a clear refusal message. Under 30 rows the verdict is marked indicative |
| Supabase `Q3` | A new row with `tag = manual_window_check` |
| DagsHub | A new `drift_manual_window_check` run |

#### C8 · Use this window as our reference 🔑
**Do:** with 200+ rows of normal traffic (e.g. 3× C4), click **Use this window as our reference** → confirm. **Why:** from now on, drift means "different from our own users", not "different from the training data". Only **real quiz answers + normal simulated students** become the reference; the C5/C6 stress cohorts are always excluded, so it's safe to click after them.
| Check | Expected |
|---|---|
| App | "Drift is now measured against N representative rows (R real quiz answers + M normal simulated students; X stress-test or diagnostic rows excluded…)"; *Live rows* resets to 0 / total |
| App (too few) | with fewer than 200 real + normal rows: a refusal naming what it found, and nothing changes |
| Supabase `Q4` | A new row `status = reference_updated`; `payload->'reference_breakdown'` shows the mix |
| Then | Another C4 batch shows almost no drift (it was 86 % before this fix, when stress cohorts leaked in). Reset Window (C12) restores the training reference |
| After a restart | The reference survives: it's stored in Azure Blob (`drift_reference_<time>.csv`) and restored on start-up. The 6-hourly job uses it too |

#### C9 · Retrain candidate 🔑 ⭐ (do C6 first)
**Do:** **Retrain & approve → Retrain candidate**. **Why:** trains a new model on training data plus recent live data; it never goes live on its own.
| Check | Expected |
|---|---|
| App | Steps go Queued → Training → 42-check gate → Comparing → Waiting for your decision (about 30–90 s); "Compare candidate vs champion" shows a recommendation (promote, reject or trade-off), and a table for **new students** and the **original test set (20,000 rows)** |
| Supabase `Q4` | `status = awaiting_approval`, `gate = 42` |
| Supabase `Q3` | A `retrain_check` drift row |
| DagsHub | `student_performance_baseline` → a new `random_forest_retrain_*` run → Artifacts → `comparison/champion_vs_candidate.svg`; Metrics `cmp_heldout_*`, `cmp_live_*`; tag `training_data = real` |
| Azure | Storage `mlopsmodels77144b` → container `models` → a new `random_forest_retrained_r*_<time>.pkl` |
| Email | `[INFO] Retrained model ready for your review` |
| Shadow | Send one more C6 batch: *Shadow traffic so far* → "Live requests scored" rises |
| If no drift | "Retrain skipped: no drift to fix" (the button reads "Retrain candidate anyway" when the window is clean) |

#### C10 · Reject candidate 🔑
**Do:** **Reject candidate** → confirm. **Why:** proves a rejected model changes nothing.
| Check | Expected |
|---|---|
| App | "Candidate rejected. Nothing else changed."; the top bar still shows the old model |
| Supabase `Q4` | `status = rejected` |
| DagsHub | Registry `@champion` unchanged (Models → `student_performance_predictor`) |

#### C11 · Promote to production 🔑 ⭐ (run C9 again first)
**Do:** **Promote to production** → confirm. **Why:** human-approved deployment with zero downtime.
| Check | Expected |
|---|---|
| App | The top bar shows `random_forest_retrained_v*`; the status says "Promoted" |
| Supabase `Q4` | `status = promoted`, `promoted = true` |
| DagsHub | Models → `student_performance_predictor`: a new version holds **@champion**; monitoring has a `drift_post_retrain_*` run |
| Grafana (main) | *Active Model Version* and *Retrain Runs & Promotions* update (~15 s) |
| Email | `[INFO] Retrained model promoted: …` and later `Resolved: Drift on student performance pipeline` |
| Restart test | Leave the app idle 5+ min (it sleeps), reload: the promoted model is still serving (restored from Blob) |

#### C12 · Rollback to v2 / Reset Window 🔑
**Do:** **Rollback to v2**, then **Reset Window**. **Why:** you can always return to the original model and a clean window.
| Check | Expected |
|---|---|
| App | Rollback: the top bar shows `random_forest_baseline_v2`. Reset Window: verdict back to "No check yet", 0 live rows |
| Supabase | Rollback adds `Q4` `status = rolled_back`; Reset Window empties `interaction_events`, `drift_snapshots`, `retrain_runs` (`Q7`); **students and PDFs are kept** |
| Grafana | Drift panels drop to 0; `HighDataDriftDetected` returns to Normal (~1–2 min) |

#### C13 · Full Demo Reset 🔑
**Do:** **Full Demo Reset** → confirm. **Why:** everything back to day one; the original model is preserved.
| Check | Expected |
|---|---|
| Supabase `Q7` | All counts 0 (students and PDFs too); `Q5` `from_pdfs = 0` |
| Azure Blob | Only baseline model files remain in `models` |
| DagsHub | Registry `@champion` back on the baseline version; retrain versions removed. Experiment **runs are kept** as history |
| App | Top bar `random_forest_baseline_v2` |

#### C14 · Latency page ⭐
**Do:** open **Latency** → **Run latency probe**. **Why:** proves response times live, in milliseconds.
| Check | Expected |
|---|---|
| App | The Endpoints table refreshes every 2 s; probe cards show browser round-trip vs server time (`/health` about 2 ms server, `/predict/explain` about 15–30 ms) |
| Grafana (latency dashboard) | The same routes in *p95 by API route* (~15 s) |

---

## Part 4 — Things that happen on their own

#### A1 · Scheduled retrain (every 6 hours)
**Check:** Azure → `student-retrain-worker` → **Execution history** (or **Run now** to test immediately).
| Check | Expected |
|---|---|
| With drift in the window | Supabase `Q4` `awaiting_approval`; the job hands its candidate to the app as a shadow model, so **Retrain & approve** shows the comparison with Promote/Reject ready; DagsHub drift + retrain runs; email "ready for your review" |
| Without drift | Job succeeds; status `skipped_no_drift`; no email |

#### A2 · Metrics push to Grafana
**Check:** do any action, then watch the main dashboard. **Expected:** the panels move within about 15 seconds (pushes every 10 s plus immediately after actions). If the app is asleep, panels go flat; that's normal.

#### A3 · Alert email rules
| Situation | Expected |
|---|---|
| First drift | One email |
| More drift within 30 min | No new email (counted under *Alert Notifications → suppressed* in Grafana) |
| Drift gets worse (warning → critical) | One escalation email immediately |
| Drift clears (e.g. after Promote) | One "Resolved" email |
| Test the channel | `curl -s -X POST $API/alerts/test -H "X-API-Key: $KEY"` → `"email_sent": true` + an email |

#### A4 · Deploy on push
**Check:** any push to `main` → GitHub Actions runs 6 jobs → Azure gets a new revision (Container App → **Revisions**) whose image tag matches the commit SHA.

---

## Part 5 — API & security spot checks

```bash
curl -s -o /dev/null -w "%{http_code}\n" $API/metrics                     # 401 without key
curl -s -o /dev/null -w "%{http_code}\n" $API/metrics -H "X-API-Key: $KEY" # 200 with key
curl -s $API/models/comparison | python3 -m json.tool | head -20            # RF vs SVM vs LogReg (from DagsHub)
curl -s $API/models/candidate  | python3 -m json.tool | head -20            # current candidate + recommendation
curl -s $API/latency/summary   | python3 -m json.tool | head -20            # live p50/p95/p99 per route
```
- [ ] Asking the tutor 31 times in a minute returns **429** on the 31st (limit 30/min; uploads 10/min).

---

## Part 6 — Experiment evidence in DagsHub (no app action needed)

| Open | What it shows |
|---|---|
| `student_performance_baseline` → `model_selection_comparison` → Artifacts | 3 charts + `verdict.md`: why Random Forest beat SVM and Logistic Regression |
| Tick `random_forest_baseline_v2`, `svm_rbf_holdout_v2`, `logistic_regression_baseline_v2` → **Compare** | Side-by-side metrics drawn by DagsHub |
| `student_performance_monitoring` → `drift_tool_comparison` → Artifacts | 4 charts + `verdict.md`: our drift detector vs Evidently, PSI, Wasserstein, Jensen-Shannon |
| `student_performance_quiz_pilot` → `simulated_quiz_pilot` | **Simulated** pilot (tag `data_source=simulated_pilot`): fit on quiz-style users, quiz-native drift, approval-gated retrain |

Re-create any of them with the scripts in `scripts/` (`log_model_selection_to_dagshub.py`, `compare_drift_tools.py`, `simulated_quiz_pilot.py`). The command lines are in each script's header.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| First request takes 10–20 s | App was asleep (min replicas 0) | Normal; for demos set min replicas to 1 in Azure → Scale |
| Promote disabled: "API restarted" | The candidate lives in memory and the app slept | Reject it and retrain |
| Candidate shows a "synthetic data" warning | The image is missing `data/processed/*.csv` | Check CI job 2 uploaded `training-data-artifact` |
| Grafana flat | App asleep, or wrong time range | Open the Console to wake it; time range = last 30 min |
| No DagsHub drift run | Background logging failed | Azure → Log stream → search "DagsHub drift run skipped" |
| Tutor returns 500 | Gemini key missing or invalid (fails loudly by design) | Check the `google-api-key` secret in Azure |
| "Accuracy on live data: Too few labels" | Fewer than 5 labelled answers of a kind | Answer more quiz questions or send a batch |
| Real quiz traffic shows "minor shift" | Expected: normal users differ in features the model barely uses | Use C8 once you have 200+ real rows |

---

## Sign-off

| Area | Cards | Passed |
|---|---|---|
| Starting state | Part 1 | ☐ |
| Quiz → labels → feature store | S1–S8 | ☐ |
| Tutor and guardrails | S9–S11 | ☐ |
| PDF → quiz → cleanup | S12–S16 | ☐ |
| Predict & explain | C3 | ☐ |
| Drift: quiet, alarm, real attempts, own reference | C4–C8 | ☐ |
| Retrain → compare → reject / promote → restart | C9–C11 | ☐ |
| Rollback and resets | C12–C13 | ☐ |
| Latency | C14 | ☐ |
| Automatic: scheduled job, Grafana push, emails, deploy | A1–A4 | ☐ |
| Security and API | Part 5 | ☐ |
| Experiment evidence | Part 6 | ☐ |
