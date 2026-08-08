# Enterprise Loan Default & Credit Risk Intelligence Platform

**An end-to-end credit risk decision-support system** — from raw applicant data to an explainable, calibrated approval recommendation, served through a production API and an interactive underwriting dashboard.
<img width="1860" height="944" alt="image" src="https://github.com/user-attachments/assets/7c53ac4c-6c29-4a2f-b16d-0be188392c61" />


Built to mirror how a retail-lending risk team actually works: multiple candidate models benchmarked on both *discrimination and calibration*, SHAP-based reason codes instead of a black-box score, an internal 300–900 credit score built with the same points-to-double-odds method behind real bureau scores, and a policy-overlay decision engine — not just a `.predict()` call.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-Model-2A9D8F">
  <img alt="SHAP" src="https://img.shields.io/badge/SHAP-Explainability-14213D">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
  <img alt="CI" src="https://github.com/YOUR_USERNAME/credit-risk-platform/actions/workflows/ci.yml/badge.svg">
</p>

![Portfolio risk heatmap](reports/figures/risk_heatmap.png)

---

## Table of Contents

1. [Business Problem](#business-problem)
2. [Results at a Glance](#results-at-a-glance)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Quick Start](#quick-start)
6. [Model Development](#model-development)
7. [Explainable AI](#explainable-ai)
8. [Credit Scoring Methodology](#credit-scoring-methodology)
9. [Approval Decision Engine](#approval-decision-engine)
10. [API Reference](#api-reference)
11. [Dashboard](#dashboard)
12. [Docker &amp; Deployment](#docker--deployment)
13. [Testing &amp; CI](#testing--ci)
14. [Responsible AI](#responsible-ai)
15. [Limitations &amp; Future Work](#limitations--future-work)
16. [Project Structure](#project-structure)

---

## Business Problem

Banks approve thousands of loan applications every day. A poor approval decision leads to loan defaults, higher capital requirements under regulatory frameworks (Basel III / IFRS 9), and customer dissatisfaction from an overly conservative policy. Credit officers need more than a raw probability — they need a **calibrated risk estimate, a plain-English explanation, and a clear recommendation** they can act on and defend to a credit committee or a regulator.

This platform builds that full decision-support stack, not just a classifier.

## Results at a Glance

Trained and evaluated on a 42,000-applicant synthetic retail-lending portfolio (see [Model Development](#model-development) for why synthetic, and how it's kept realistic):

| Metric                           | Value                                                                                                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Best model                       | **XGBoost** (AUC 0.878, Gini 0.755, KS 0.598) — beat Logistic Regression, Random Forest, and LightGBM                                            |
| Calibration                      | Brier score improved**0.141 → 0.095** via isotonic regression; mean predicted PD corrected from 37.4% → **19.1%** (true base rate: 18.9%) |
| Default rate — Approved tier    | **2.3%**                                                                                                                                          |
| Default rate — Reviewed tier    | **12.3%**                                                                                                                                         |
| Default rate — Rejected tier    | **51.9%**                                                                                                                                         |
| Approval / Review / Reject split | 40.8% / 32.1% / 27.1%                                                                                                                                   |

The 2.3% vs. 51.9% spread between the Approve and Reject tiers is the single most important number in this project — it's the empirical proof that the score + policy engine actually separates good loans from bad ones, not just that the model has a good AUC in isolation.

![Default rate validation by decision](reports/figures/default_rate_by_decision.png)

## Features

### 1. Applicant Risk Prediction

Four algorithms trained and benchmarked head-to-head: **Logistic Regression, Random Forest, XGBoost, LightGBM**. XGBoost and LightGBM were each tuned with `RandomizedSearchCV` (8 iterations × 3-fold CV on AUC).

### 2. Explainable AI (SHAP)

Every prediction ships with plain-English reason codes, not just a number:

```
High-risk applicant  ·  PD = 100.0%  ·  Score = 300  ·  Very High Risk  ·  Reject

  Debt-to-income ratio             +26.1%
  Credit utilization               +17.2%
  Credit history length            +14.0%
  Recent credit inquiries          +9.5%
  Missed payments (last 2 years)   +8.9%
```

![SHAP summary plot](reports/figures/shap_summary.png)

### 3. Internal Credit Score (300–900)

Not a linear rescaling of probability — a proper **points-to-double-the-odds (PDO)** scorecard transform, the same family of method behind FICO/CIBIL-style scores:

```
Score = offset + factor · ln(odds_of_good),   factor = PDO / ln(2)

  780  →  Very Low Risk
  650  →  Medium Risk
  520  →  High Risk
```

### 4. Approval Recommendation

Not just a PD — an **Approve / Review / Reject** recommendation, with a policy-overlay layer that can override the statistical score (e.g. an active bankruptcy forces manual Review even at a decent score), matching how real bank scorecards are governed.

### 5. What-If Simulator

Change an applicant's income or requested loan amount and watch the risk assessment update live, backed by the same `/predict` endpoint a production underwriting system would call:

| Scenario                     | Income      | Loan Amount | PD             | Decision             |
| ---------------------------- | ----------- | ----------- | -------------- | -------------------- |
| Before                       | ₹45,000/mo | ₹12,00,000 | 95.8%          | Reject               |
| After                        | ₹70,000/mo | ₹8,00,000  | 39.4%          | Reject (much closer) |
| After, more conservative ask | ₹70,000/mo | ₹4,00,000  | **9.9%** | **Review**     |

### 6. Dashboard

Portfolio overview · default distribution · ROC curve · confusion matrix · feature importance · SHAP plots · approval statistics · risk heatmap — all in one Streamlit app, plus the live What-If Simulator.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Pipeline (src/)"]
        A[Synthetic Data\nGenerator] --> B[EDA + IV\nScreening]
        A --> C[Preprocessing\nPipeline]
        C --> D["Train & Tune\n4 Models"]
        D --> E["Isotonic\nCalibration"]
        E --> F["SHAP\nExplainability"]
        E --> G["Credit Score +\nDecision Engine"]
    end

    subgraph Serving["Online Serving"]
        H["FastAPI\n/predict /predict/batch\n/model-info /health"]
    end

    subgraph UI["Presentation"]
        I["Streamlit Dashboard\nPortfolio · Models · SHAP\nRisk Heatmap · What-If"]
    end

    F -.artifacts.-> H
    G -.artifacts.-> H
    H <-->|REST| I
    H -. local fallback .-> I

    style Offline fill:#F8F9FB,stroke:#14213D
    style Serving fill:#E7F3E3,stroke:#2A9D8F
    style UI fill:#FDF3D9,stroke:#E9A23B
```

**Design choice worth calling out:** the raw (uncalibrated) model is kept alongside the calibrated one specifically because SHAP's `TreeExplainer` needs direct access to the tree structure — it can't introspect a `CalibratedClassifierCV` wrapper. Isotonic calibration is a monotonic transform, so relative feature attribution is unaffected; only the probability scale changes. This two-artifact split (`xgboost.pkl` for scoring, `xgboost_raw.pkl` for SHAP) is documented in [`api/inference.py`](api/inference.py).

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-platform.git
cd credit-risk-platform
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Runs data generation -> EDA -> train/tune/calibrate 4 models -> SHAP -> scoring report
bash scripts/run_pipeline.sh          # ~60-90 seconds

uvicorn api.main:app --reload --port 8000     # API + docs: http://localhost:8000/docs
streamlit run dashboard/app.py                 # Dashboard:  http://localhost:8501
```

Or with Docker:

```bash
bash scripts/run_pipeline.sh    # generate artifacts once, before building images
docker compose up --build
```

> **Note on repo size:** trained models and the generated dataset are `.gitignore`d by design (standard practice — binary artifacts don't belong in git history). `scripts/run_pipeline.sh` regenerates everything deterministically (fixed random seed) in under two minutes.

## Model Development

### Why synthetic data?

Real retail-lending data is confidential and regulated. `src/data_generation.py` generates a **42,000-applicant synthetic portfolio** with feature relationships (DTI, delinquency history, utilization, credit history depth) wired directly into the default-generating process using coefficients drawn from standard underwriting heuristics — plus **irreducible random noise**, so no single feature perfectly determines the outcome. Two genuine non-linear interaction effects are also built in (over-leverage × utilization, and recent delinquency × short credit history) specifically so tree ensembles have real structure to capture that a linear model can't discover automatically.

**Honesty check:** because the signal is engineered and clean, this project's Gini (0.755) and KS (0.598) run higher than typical real-world bureau-scored portfolios, where Gini of 0.4–0.6 is already considered strong. The *methodology* — model comparison, calibration, SHAP, scorecard construction, policy overlay — is what transfers to production; the absolute metrics on this dataset should be read as "clean signal, well-modeled," not as a claim about real-world performance.

### Model comparison

| Model               | AUC-ROC          | Gini             | KS               | Brier            | Precision | Recall | F1    |
| ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | --------- | ------ | ----- |
| **XGBoost**   | **0.8776** | **0.7553** | **0.5984** | 0.1413           | 0.476     | 0.795  | 0.595 |
| LightGBM            | 0.8762           | 0.7524           | 0.5965           | **0.1370** | 0.486     | 0.785  | 0.600 |
| Logistic Regression | 0.8719           | 0.7437           | 0.5826           | 0.1457           | 0.469     | 0.789  | 0.588 |
| Random Forest       | 0.8591           | 0.7182           | 0.5688           | 0.1445           | 0.485     | 0.751  | 0.590 |

![ROC curve comparison](reports/figures/roc_curve_comparison.png)

**Why XGBoost won, and why it was close:** the underlying risk relationships in this data are substantially *linear* in well-engineered ratio features (DTI, loan-to-income, EMI-to-income) — which is exactly why Logistic Regression stayed within 0.6 AUC points of the winner. XGBoost's edge comes almost entirely from the two interaction effects described above; a plain additive model structurally can't discover "DTI *and* utilization being high together is worse than the sum of each alone" without someone hand-engineering that interaction as a feature. This mirrors real banking practice: many institutions still run logistic-regression scorecards as an interpretable, regulator-friendly primary model, with gradient boosting as a **challenger model** to quantify how much performance is being left on the table for the sake of interpretability. Here, that's about 0.6 Gini points — a genuine, informative trade-off, not a rounding error.

### Calibration — the part that's easy to skip and shouldn't be

`class_weight="balanced"` (and XGBoost/LightGBM's `scale_pos_weight`) is necessary to get the model to rank a ~19%-prevalence minority class well, but it **systematically distorts the predicted probabilities** — mean predicted PD came out at 37.4% against a true base rate of 18.9%. That's invisible to AUC/Gini/KS (rank-based, unaffected by any monotonic transform) but would silently break anything downstream that consumes the probability *value*: the credit-score conversion, the decision thresholds, or IFRS 9/CECL-style expected-loss provisioning (PD × LGD × EAD). `src/train.py` fits an isotonic-regression recalibration after model selection and validates it with a reliability diagram:

![Calibration curve](reports/figures/calibration_curve.png)

### KS chart — the classic bank risk-team validation artifact

![KS chart](reports/figures/ks_chart.png)

### Information Value screening

`src/eda.py` computes IV for every feature before modeling (the standard first pass in scorecard-building). Two features — `debt_to_income_ratio` and `front_end_dti` — cross the conventional "check for leakage" threshold (IV > 0.5). This isn't real leakage (nothing here is computed from the outcome); it reflects that DTI was deliberately given the strongest weight in the synthetic generating process. Also worth noting: `bankruptcy_flag` shows almost no standalone IV (0.003) despite being a severe risk factor in the underwriting sense — because bankruptcies are rare (~2.5% prevalence), population-level IV dilutes it. That's precisely why bankruptcy is handled as a **hard policy overlay** in the decision engine rather than left for the statistical model to learn implicitly (see [Approval Decision Engine](#approval-decision-engine)).

## Explainable AI

`src/explainability.py` wraps SHAP (`TreeExplainer` for the tree models, `LinearExplainer` for logistic regression) and converts raw SHAP values into the reason-code format credit officers — and regulators, under adverse-action / right-to-explanation requirements — actually want: ranked, human-readable, percentage-of-contribution.

![SHAP global feature impact](reports/figures/shap_bar.png)

## Credit Scoring Methodology

`src/credit_score.py` implements the PDO transform described above, anchored to this model's actual PD distribution (median applicant ≈ 8.5% PD) rather than an arbitrary generic anchor — anchoring a scorecard to a population it wasn't built for is a real, easy-to-make mistake that silently collapses the approval rate toward zero even though the underlying model is fine (an earlier iteration of this project hit exactly that bug: a generic anchor produced a 2.6% approval rate on this population before recalibration — see `reports/calibration_report.json` and the commit history for the fix).

![Credit score distribution](reports/figures/credit_score_distribution.png)

| Band           | Score Range | Approx. PD |
| -------------- | ----------- | ---------- |
| Very Low Risk  | 750–900    | < 2%       |
| Low Risk       | 670–749    | 2–6%      |
| Medium Risk    | 565–669    | 6–25%     |
| High Risk      | 450–564    | 25–66%    |
| Very High Risk | 300–449    | > 66%      |

## Approval Decision Engine

`src/decision_engine.py` is a **policy overlay on top of the statistical score**, not a single threshold — deliberately, because real bank scorecards are almost always wrapped in judgmental override rules. Approve requires both a score ≥ 670 *and* no hard-policy trigger (active bankruptcy, ≥ 4 delinquencies in 2 years, or DTI ≥ 75%); a decent score with a hard trigger falls to Review rather than an automatic Approve. This split — statistical score vs. policy rule — is exactly what model-risk-governance frameworks like the UK PRA's SS1/23 or the US Fed's SR 11-7 expect to see documented separately.

## API Reference

Interactive docs at `/docs` (Swagger UI, auto-generated from Pydantic schemas). Key endpoints:

| Method   | Path               | Purpose                                                                         |
| -------- | ------------------ | ------------------------------------------------------------------------------- |
| `POST` | `/predict`       | Score one applicant → PD, credit score, risk band, decision, SHAP reason codes |
| `POST` | `/predict/batch` | Score up to 500 applicants in one call                                          |
| `GET`  | `/model-info`    | Deployed model metadata + full metric comparison table                          |
| `GET`  | `/health`        | Liveness / readiness check                                                      |

<details>
<summary><strong>Example request/response</strong></summary>

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 34, "employment_type": "Salaried", "employment_length_years": 6.5,
  "monthly_income": 65000, "home_ownership": "Owned", "residence_years": 5.0,
  "num_dependents": 1, "credit_history_length_years": 9.0, "num_open_accounts": 4,
  "num_credit_inquiries_6m": 0, "delinquencies_2yrs": 0, "public_records": 0,
  "bankruptcy_flag": 0, "credit_utilization_pct": 18.0, "savings_balance": 250000,
  "loan_purpose": "Home Improvement", "loan_amount": 250000, "loan_term_months": 36,
  "interest_rate_pct": 11.5, "existing_monthly_debt": 3000
}'
```

```json
{
  "probability_of_default": 0.002,
  "credit_score": 883,
  "risk_band": "Very Low Risk",
  "decision": "Approve",
  "hard_overlay_triggered": false,
  "overlay_reasons": [],
  "top_risk_factors": [
    {"feature": "Debt-to-income ratio", "direction": "decreased risk", "contribution_pct": -22.3, "shap_value": -0.41},
    {"feature": "Savings balance", "direction": "decreased risk", "contribution_pct": -21.9, "shap_value": -0.40}
  ],
  "model_used": "XGBoost"
}
```

</details>

## Dashboard

Five views in `dashboard/app.py`: **Portfolio Overview** (KPIs, default/score/decision distributions), **Model Performance** (ROC/PR curves, confusion matrix, calibration curve, KS chart, IV table), **Explainability** (SHAP summary + worked examples), **Risk Heatmap**, and the **What-If Simulator** (live sliders → `/predict` → gauge + SHAP breakdown, with an in-process fallback if the API isn't running).

## Docker & Deployment

```bash
docker compose up --build   # API on :8000, dashboard on :8501, wired together
```

See [`deployment/AWS_EC2_DEPLOYMENT.md`](deployment/AWS_EC2_DEPLOYMENT.md) for a full single-instance EC2 walkthrough (security groups, Docker install, Nginx + TLS reverse proxy, and notes on scaling to ECS/EKS + a model registry for a real production deployment).

## Testing & CI

23 tests (`pytest tests/ -v`): scorecard invariants (monotonicity, range bounds, the exact 780/650/520 example anchors), decision-engine policy-overlay logic, and FastAPI integration tests (input validation, batch scoring, bankruptcy overlay behavior) via `TestClient` — no running server required. `.github/workflows/ci.yml` runs the full pipeline (data → train → test) plus a headless Streamlit smoke test (`AppTest`, exercising all 5 pages) and a Docker build check on every push.

## Responsible AI

No protected or demographic attributes (gender, marital status, religion, caste, etc.) are collected or used anywhere in this project — every feature is a financial-behaviour or affordability signal a credit officer could legitimately underwrite on. This mirrors fair-lending principles such as the UK Equality Act 2010 / FCA Consumer Duty, the US ECOA, and the RBI's Fair Practices Code for lenders in India. The SHAP-based reason codes double as the artifact needed for adverse-action / right-to-explanation requirements when an application is declined.

## Limitations & Future Work

- **Synthetic data**: see the honesty check above — absolute metrics won't transfer 1:1 to a real bureau-scored portfolio.
- **No temporal validation**: a real deployment needs out-of-time testing (train on one vintage, validate on a later one), not just a random train/test split.
- **Population Stability Index (PSI) monitoring**: the data generator supports a `stress_scenario=True` flag (mild-recession shift: lower incomes, higher DTI/utilization/delinquency) for exactly this kind of drift testing; wiring it into a scheduled monitoring job is a natural next step.
- **Model registry**: models are local pickle files; a real system would use MLflow/SageMaker for versioning and staged rollout.
- **Risk-based pricing**: the "Review" tier currently maps to manual review only — a natural extension is suggesting an interest-rate adjustment instead of a binary decision.

## Project Structure

```
credit-risk-platform/
├── src/                      # Offline pipeline
│   ├── data_generation.py    #   synthetic portfolio generator
│   ├── eda.py                 #   IV table, correlations, risk heatmap
│   ├── preprocessing.py       #   shared sklearn ColumnTransformer
│   ├── train.py               #   train/tune/calibrate/evaluate 4 models
│   ├── explainability.py      #   SHAP wrapper -> reason codes
│   ├── credit_score.py        #   PDO scorecard transform
│   ├── decision_engine.py     #   policy-overlay Approve/Review/Reject
│   └── generate_scoring_report.py
├── api/                      # FastAPI service
│   ├── main.py / schemas.py / inference.py
├── dashboard/
│   └── app.py                 # Streamlit app (5 views + What-If Simulator)
├── tests/                    # 23 pytest tests
├── models/, reports/          # generated artifacts (gitignored, reproducible)
├── deployment/AWS_EC2_DEPLOYMENT.md
├── Dockerfile.api / Dockerfile.dashboard / docker-compose.yml
└── .github/workflows/ci.yml
```

~2,200 lines of Python across `src/`, `api/`, and `dashboard/`.

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**samarjeet singh** — [LinkedIn](https://www.linkedin.com/in/samarjeet-singh-1908551b7) · [GitHub]([https://github.com/YOUR_USERNAME](https://github.com/samarthakur412)) · [Email](sammarjeet.412@gmail.com)

*Built as a portfolio project demonstrating end-to-end credit risk modeling: from data generation through explainable, calibrated, policy-governed decisioning to production API + dashboard deployment.*
