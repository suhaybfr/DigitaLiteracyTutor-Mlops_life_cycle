# Risk Register

Each risk is something that has gone wrong, or could plausibly go wrong, in this system. Every control listed is **enforced in code** and has **evidence** you can open.

**Scales:** Likelihood / Impact = Low · Medium · High (after the control is in place).
**Owner:** the project team. Production model decisions are additionally signed by a named operator in the decision log.

| # | Risk | Where | Likelihood | Impact | Control (enforced) | Evidence |
|---|---|---|---|---|---|---|
| R1 | **Target leakage** inflates offline scores, then the model fails live | training | Low | High | `LEAKY_COLS` excludes `first_try_correct`; the gate checks the 11-feature schema | `src/features.py`, `tests/test_phase1_pipeline.py`, gate output in CI |
| R2 | **Train/serve label skew** (live label ≠ training label) makes the model look broken | live quiz | Low | High | the same label rule in training and in `/assessment/submit` (first try, no hints) | `tests/test_performance_and_labels.py`; ROC-AUC on quiz users 0.52 → 0.92 after the fix |
| R3 | **A weaker model is deployed** (worse overall or for struggling students) | CI / retrain | Low | High | 42-check gate in CI and in every retrain (incl. struggling recall ≥ 0.80, slices, calibration); same-data comparison; shadow mode | CI job 2; `comparison/champion_vs_candidate.svg` per retrain run |
| R4 | **Unfair errors for a subgroup** (e.g. first-time learners) | model | Medium | Medium | 6 slice floors + ROC-AUC gap ≤ 0.10 in the gate; weakest slice documented | `docs/MODEL_CARD.md` §5; `src/validate_model.py` |
| R5 | **Anonymous or unexplained production change** | approval | Low | High | promotion refused (HTTP 422) without operator name + reason; every approve / reject / rollback logged with evidence; approval tagged on the MLflow model version | `model_decisions` table / console Decision log; `tests/test_governance.py` |
| R6 | **Registry and production disagree** on the live model | registry | Low | Medium | approval is authoritative (`force_promote`); rollback / reset move `@champion`; Grafana *Active Model Version* + app badge read the live model | `tests/test_pipeline.py` (registry), `tests/test_reference_and_lifecycle_state.py` |
| R7 | **Silent decay** as students change | production | Medium | High | model-weighted data drift + per-class performance drift (binomial test); 6-hourly job; Grafana alerts; email | drift runs in MLflow (`drift_*`); `drift_tool_comparison` benchmark |
| R8 | **False drift alarms** cause alert fatigue, so real alerts get ignored | monitoring | Low | Medium | effect-size floor + importance weighting (false alarms 50% → 12%); deduplicated alerts (30-min cooldown) | benchmark run `drift_tool_comparison`; `alert_notifications_total` panel |
| R9 | **Bad drift reference** (stress-test data treated as normal) | monitoring | Low | Medium | reference built only from real + normal traffic; refuses below 200 rows | `tests/test_reference_and_lifecycle_state.py` |
| R10 | **State lost on restart** (approved model / reference revert silently) | Azure | Low | High | approved model + reference persisted in Azure Blob and restored at start-up; lifecycle state carried on every status write | same test file; `[INFO] Restored approved model` in the Azure log stream |
| R11 | **Tutor reveals answers or follows injected instructions** (incl. from uploaded PDFs) | RAG tutor | Low | Medium | Socratic system prompt, prompt-label sanitiser, PDF text treated as untrusted; 9-check adversarial eval gate in CI | `src/evaluate_tutor.py` (9/9) |
| R12 | **Hallucinated or irrelevant tutor answers** | RAG tutor | Medium | Low | similarity floor 0.20, citation-faithfulness checks, fail closed with HTTP 500 | eval gate; `tests/test_tutor.py` |
| R13 | **Personal data sent to a third-party LLM** | privacy | Low | Medium | emails / phone numbers / long digit runs masked before Gemini; notice in the student app | `src/governance.py:scrub_pii`, `tests/test_tutor.py` |
| R14 | **A student asks to be forgotten** | privacy | Low | Medium | `DELETE /students/{id}` removes the profile and unlinks attempts (kept anonymous) | `tests/test_governance.py` |
| R15 | **Unauthorised model changes or LLM cost abuse** | API | Low | High | `ADMIN_API_KEY` (constant-time compare) on all mutating / admin routes; rate limits on tutor ask (30/min) and upload (10/min) | `src/security.py`, `tests/test_security_and_shadow.py` |
| R16 | **Secrets leak** via the repository | repo | Low | High | `.env` git-ignored; secrets only in GitHub Actions secrets and Azure secret env vars | `.gitignore`, `infra/deploy_azure.sh` |

## Residual risks (accepted, documented)
- **Confident-but-wrong answers** (quick, no hints, wrong) remain the model's main blind spot. They are measured live as performance drift and documented in the model card.
- **No demographic fairness audit:** the data contains no demographics. Behavioural slices are the proxy.
- **The drift alarm misses some mild harmful shifts** (84% harmful-drift recall), in exchange for far fewer false alarms.

## Review
Re-check this register when a new data source, model family or external service is added, and after any incident (the email alerts mark the start and end of an incident).
