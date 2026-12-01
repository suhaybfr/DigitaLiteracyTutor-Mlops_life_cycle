# Governance: Sources and Why We Chose Them

Which published frameworks our governance follows, what we took from each, and why. The 8-step lifecycle in [`GOVERNANCE_ARCHITECTURE.md`](GOVERNANCE_ARCHITECTURE.md) is not one official standard. It's a common industry way of organising MLOps governance, and **each step below is grounded in the named sources**.

**Scope note (legal):** this is a student project. We do not claim legal compliance with any regulation. GDPR and India's DPDP Act are used only as **good-practice references** for privacy design (data minimisation, erasure), not as obligations we were required to meet.

---

## Primary frameworks

| Source | What it is | What we took from it | Used in steps |
|---|---|---|---|
| **NIST AI Risk Management Framework (AI RMF 1.0)**, NIST AI 100-1, Jan 2023, [nist.gov/itl/ai-risk-management-framework](https://www.nist.gov/itl/ai-risk-management-framework) | US government voluntary framework with four functions: *Govern, Map, Measure, Manage* | **Govern:** written policy and accountability (policy file, named approvers). **Map:** context and risk tier, intended / out-of-scope use. **Measure:** metrics, subgroup testing, drift. **Manage:** approval, rollback, risk register | 1, 4, 6, 8 |
| **EU AI Act**, Regulation (EU) 2024/1689, [eur-lex.europa.eu/eli/reg/2024/1689/oj](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) | EU law classifying AI by risk; **Annex III (3)** lists AI in *education and vocational training* (e.g. evaluating learning outcomes, steering the learning process) as high-risk | Our **risk tier** reasoning. For high-risk systems the Act expects risk management, data governance, technical documentation, record-keeping (logs), human oversight and monitoring, so we built lightweight versions of each | 1, 2, 5, 6, 8 |
| **Model Cards for Model Reporting**, Mitchell et al., ACM FAT* 2019, [arxiv.org/abs/1810.03993](https://arxiv.org/abs/1810.03993) | The standard template for documenting a trained model | Structure of `MODEL_CARD.md`: intended use, out-of-scope use, data, metrics, **per-group (slice) results**, limitations, ethics | 5 |
| **Datasheets for Datasets**, Gebru et al., CACM 2021, [arxiv.org/abs/1803.09010](https://arxiv.org/abs/1803.09010) | Template for documenting datasets | `reports/data_dictionary.md` + the data section of the model card: source, collection, features, exclusions (leakage) | 2, 5 |
| **The ML Test Score: A Rubric for ML Production Readiness**, Breck et al. (Google), IEEE BigData 2017, [research.google/pubs/pub46555](https://research.google/pubs/pub46555/) | A checklist of tests for data, model, infrastructure and monitoring | Automated **model** tests in CI (quality gate), training/serving consistency (same features and label live), canary / shadow before release, monitoring of prediction quality | 4, 7, 8 |
| **Hidden Technical Debt in Machine Learning Systems**, Sculley et al. (Google), NeurIPS 2015, [papers.nips.cc/paper/5656](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems) | Classic paper on ML-specific failure modes | Why we guard against **data dependencies, leakage, and train/serve skew**, and why monitoring is mandatory | 2, 8 |

## MLOps architecture references (deployment and lifecycle)

| Source | What we took from it | Steps |
|---|---|---|
| **Google Cloud: "MLOps: Continuous delivery and automation pipelines in machine learning"**, [cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) | CI/CD/CT levels: automated pipelines, model validation before serving, **continuous training triggered by monitoring**, metadata / lineage tracking | 3, 4, 7, 8 |
| **Microsoft Azure: MLOps maturity model**, [learn.microsoft.com/azure/architecture/ai-ml/guide/mlops-maturity-model](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/mlops-maturity-model) | Target maturity: automated training and deployment, **gated release**, full traceability, monitoring-driven retraining; matches our Azure deployment | 3, 6, 7, 8 |
| **MLflow Model Registry docs**, [mlflow.org/docs/latest/model-registry.html](https://mlflow.org/docs/latest/model-registry.html) | Versioned models with **aliases** (`@champion` / `@challenger`) and tags, used for the approval metadata | 6 |
| **Google SRE book: "Monitoring Distributed Systems"**, [sre.google/sre-book/monitoring-distributed-systems](https://sre.google/sre-book/monitoring-distributed-systems/) | Alerts must be actionable; avoid **alert fatigue**. This is why our drift alarm is weighted to cut false alarms, and alerts are deduplicated | 8 |

## Statistical methods (drift detection and evaluation)

| Source | What we took from it |
|---|---|
| **Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift**, Rabanser et al., NeurIPS 2019, [arxiv.org/abs/1810.11953](https://arxiv.org/abs/1810.11953) | Univariate two-sample tests (**Kolmogorov–Smirnov per feature**) are a strong, simple baseline for detecting shift; this justifies our KS-per-feature design |
| Two-sample **KS test** and **chi-square test** (standard statistics; SciPy `ks_2samp`, `chi2_contingency`) | KS for continuous features, chi-square for 0/1 features |
| **Binomial test** (SciPy `binomtest`) | Whether a per-class recall drop is real, not chance |
| Our own benchmark (MLflow run `drift_tool_comparison`) | Empirical evidence for the final design: 95% right calls, 12% false alarms vs 50% for unweighted tools incl. Evidently defaults |

## Security and LLM safety

| Source | What we took from it | Steps |
|---|---|---|
| **OWASP Top 10 for LLM Applications (2025)**, [genai.owasp.org/llm-top-10](https://genai.owasp.org/llm-top-10/) | **LLM01 Prompt Injection** → PDF text treated as untrusted, system-prompt rules, adversarial eval gate. **LLM02 Sensitive Information Disclosure** → PII masked before Gemini, prompt labels stripped from replies | 2, 4, 7 |
| **OWASP API Security Top 10 (2023)**, [owasp.org/API-Security](https://owasp.org/API-Security/) | Authentication on state-changing endpoints (admin key) and **rate limiting** to prevent resource abuse | 7 |

## Privacy principles (good practice, not a legal claim)

| Source | Principle we applied |
|---|---|
| **GDPR**, Regulation (EU) 2016/679, Art. 5(1)(c) *data minimisation*, Art. 17 *right to erasure*, [eur-lex.europa.eu/eli/reg/2016/679/oj](https://eur-lex.europa.eu/eli/reg/2016/679/oj) | Collect only what the model needs (pseudonymous IDs, no demographics); mask personal details before sending text to a third party; let a student's profile be erased on request |
| **India: Digital Personal Data Protection Act, 2023**, Section 12 (right to correction and erasure), [meity.gov.in](https://www.meity.gov.in/data-protection-framework) | The same erasure principle under the law of the country where the project is built |

## Management-system standards (for reference only)

| Source | Relevance |
|---|---|
| **ISO/IEC 42001:2023**, AI management systems | The organisational version of the same ideas: policy, risk assessment, documented lifecycle controls. We follow its spirit at project scale; we are not certified |
| **ISO/IEC 23894:2023**, AI risk management guidance | Basis for a risk register with likelihood, impact, controls and owners (`RISK_REGISTER.md`) |

---

## Step → source map (one-line justification each)

| Step | Grounded in |
|---|---|
| 1 Risk tiering & policy | NIST AI RMF *Govern* + *Map*; EU AI Act risk classes (Annex III education); ISO/IEC 23894 |
| 2 Data governance & lineage | Datasheets for Datasets; Sculley et al. (data dependencies, skew); EU AI Act data governance; GDPR / DPDP principles; OWASP LLM02 |
| 3 Reproducible experiment tracking | Google Cloud MLOps (metadata, lineage); Azure MLOps maturity model |
| 4 Automated validation & bias testing | ML Test Score; NIST AI RMF *Measure* (incl. subgroup performance); OWASP LLM01 (adversarial tutor tests) |
| 5 Standardised documentation | Model Cards (Mitchell et al.); Datasheets (Gebru et al.); EU AI Act technical documentation |
| 6 Registry & approval gates | NIST AI RMF *Manage* (human oversight, accountability); EU AI Act human oversight + record-keeping; MLflow registry |
| 7 Controlled deployment & security | ML Test Score (canary / shadow); Google Cloud CI/CD; OWASP API Top 10 |
| 8 Continuous monitoring & retraining | Google Cloud continuous training; Rabanser et al. (shift detection); Google SRE (actionable alerts); NIST AI RMF *Manage* |

**In one sentence for the viva:**
> "Our governance is organised as an 8-step MLOps lifecycle. Each step is grounded in NIST's AI Risk Management Framework, the EU AI Act's requirements for education AI, Model Cards and Datasheets for documentation, Google's ML Test Score and MLOps architecture for validation and deployment, and OWASP for LLM and API security. We don't claim legal compliance; we used them as the design standard."
