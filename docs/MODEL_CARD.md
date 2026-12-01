# Model Card: Student Struggle Predictor (`random_forest_baseline_v2`)

Format follows *Model Cards for Model Reporting* (Mitchell et al., 2019). Numbers are from `reports/baseline_metrics.json` (held-out test set, 20,000 attempts) and are re-checked by the 42-check gate (`src/validate_model.py`) in CI and on every retrain.

| | |
|---|---|
| **Model** | scikit-learn `RandomForestClassifier` (100 trees, max depth 10, `random_state` 42) |
| **Artifact** | `models/baseline_model.pkl` (DVC-versioned; never modified), MLflow registry `student_performance_predictor` v1 |
| **Owner** | Project team (operator decisions are recorded per person in the decision log) |
| **Version history** | MLflow registry versions + `model_decisions` audit trail (who approved, when, why, evidence) |

## 1. Intended use
- **Purpose:** estimate, for one quiz attempt, the probability that a student solves it **on the first try without hints** (label 1) vs **needs help** (label 0).
- **Use in the product:** a supportive learning aid only. The probability picks an intervention tier (`mastery ≥ 0.50`, `light support`, `tutor intervention < 0.25` or after a final hint / two wrong tries) that opens a Socratic tutor.
- **Users:** students (they see guidance, never a score) and an operator/teacher (MLOps Console).

## 2. Out-of-scope uses (must not be used for)
- Grading, ranking, admission, discipline or any high-stakes decision about a student.
- Inferring ability, personality or any protected characteristic.
- Populations or subjects far from the training data without first checking drift (§7).

## 3. Training data
- **ASSISTments** (public tutoring-platform logs): 525,534 attempts after cleaning; a 100,000-row sample split 80,000 train / 20,000 test (seed 42). Class balance about 68% "solved first try" / 32% "needed help".
- **11 behavioural features:** attempts, hints, hint ratio, final-hint flag, prior accuracy, problem and skill pass rates, practice count, response time, rapid-guess flag, unmapped-skill flag.
- **Leakage guard:** `first_try_correct` (computed from the label) is excluded (`LEAKY_COLS`).
- **No personal data:** pseudonymous numeric IDs; no names, demographics or contact details. IDs are kept only for subgroup evaluation, never as features.

## 4. Performance (held-out test set, 20,000 attempts)
| Metric | Value | Gate threshold |
|---|---|---|
| Accuracy | 0.947 | ≥ 0.92 |
| F1 (class 1) | 0.962 | ≥ 0.94 |
| ROC-AUC | 0.977 | ≥ 0.96 |
| MCC | 0.878 | ≥ 0.84 |
| Macro F1 | 0.936 | ≥ 0.90 |
| Brier score (calibration) | 0.043 | ≤ 0.08 |
| Struggling students caught (class-0 recall) | 0.842 | ≥ 0.80 |
| Struggling precision (class-0) | 0.990 | ≥ 0.85 |

Confusion matrix: 5,400 struggling attempts caught, 1,011 missed; 54 correct attempts wrongly flagged out of 13,589.

## 5. Subgroup (slice) performance
No demographic attributes exist in the data, so fairness is checked on **behavioural and data-quality subgroups** where errors would hurt different students:

| Slice | Attempts | F1 | Macro F1 | ROC-AUC |
|---|---|---|---|---|
| Mapped skills | 17,007 | 0.959 | 0.926 | 0.972 |
| Unmapped skills | 2,993 | 0.987 | 0.983 | 0.994 |
| Normal response time (≥ 3 s) | 18,424 | 0.960 | 0.929 | 0.973 |
| Rapid guesses (< 3 s) | 1,576 | 0.997 | 0.997 | 0.999 |
| **First attempt at a skill (cold start)** | 1,675 | **0.918** | **0.886** | **0.945** |
| Practised skill | 18,325 | 0.966 | 0.941 | 0.980 |

The gate requires every slice F1 ≥ 0.88, macro F1 ≥ 0.85, ROC-AUC ≥ 0.90, and an ROC-AUC gap ≤ 0.10 between slices (current gap 0.054). **Weakest group: students on their first attempt at a skill**, where the model has no history.

## 6. Limitations and known failure modes
- **Confident-but-wrong blind spot:** an attempt with 1 try, 0 hints and a wrong answer looks like success. About 95% of the model's test errors are this case.
- **It mostly detects struggle during an attempt** (tries and hints describe the attempt itself) rather than predicting it before the student starts.
- **Domain shift:** trained on maths tutoring; the live app is digital literacy. Drift monitoring and retraining exist for this reason.
- **Cold-start students** are the weakest slice (§5).
- **No demographic fairness audit is possible** without demographic data. Collecting it would itself raise privacy concerns, so the behavioural-slice gate is the proxy.

## 7. Monitoring and maintenance
- Every live attempt is stored with its true outcome.
- **Data drift:** model-importance-weighted KS / chi-square, with the alarm at ≥ 30% of the model's importance.
- **Performance drift:** per-class recall with a binomial test.
- Drift-gated retraining every 6 h. A candidate must pass the 42-check gate and be compared on the same unseen rows; it then runs in shadow mode, and **promotion requires a named operator and a reason** (decision log + MLflow tags).
- One-click rollback to this model.

## 8. Ethical considerations
- **Wrong "needs help" flags** are low-harm: the student gets an optional tutor prompt. **Missed strugglers** are the costlier error, which is why struggling recall is gated and weighted double in retrain decisions.
- **The tutor** never reveals quiz answers. Emails and phone numbers are removed before anything is sent to the external LLM (Google Gemini), and the student app says that questions are sent to Gemini.
- **A student's profile can be erased on request** (`DELETE /students/{id}`). Their attempts are kept only in anonymous form.

## 9. How to verify this card
```bash
python -m src.validate_model --require-artifact   # metrics, slices, calibration, latency (42 checks)
python -m src.register_model --verify-only        # registry @champion valid
pytest tests/ -q                                  # includes governance tests (tests/test_governance.py)
```
