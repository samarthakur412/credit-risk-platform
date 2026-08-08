# LinkedIn Post

> **Before posting:** fill in the `[bracketed]` placeholders (your background, links), and swap the GitHub URL for your real repo. Everything else reflects the project's actual, reproducible results.

---

**I built an end-to-end Credit Risk Intelligence Platform — the kind of decision-support system a retail lending risk team would actually use, not just a notebook with an accuracy score.**

The brief I set myself: don't just predict default. Build the full loop a credit officer needs — a calibrated risk estimate, a plain-English explanation, an internal credit score, and a defensible Approve/Review/Reject recommendation — then ship it behind a real API and dashboard.

**What's inside:**

\U0001F4CA **Four models, benchmarked properly** — Logistic Regression, Random Forest, XGBoost, LightGBM, tuned with RandomizedSearchCV. XGBoost won (AUC 0.878, Gini 0.755, KS 0.598), but only by ~0.6 Gini points over plain Logistic Regression — because well-engineered ratio features (DTI, loan-to-income) already carry most of the signal linearly. The gap that remains comes from real interaction effects trees capture automatically. That trade-off is exactly why banks still run interpretable scorecards alongside gradient-boosting challenger models.

\U0001F3AF **Explainability that's actually explainable** — SHAP values converted into reason codes a credit officer (or a regulator asking for an adverse-action reason) can read directly:
"Debt-to-income ratio +26%, Credit utilization +17%, Missed payments +9%" — not just a 0–1 score.

\U0001F4B3 **A real scorecard, not a rescaled probability** — a 300–900 score built with the points-to-double-the-odds method behind FICO/CIBIL-style scores, anchored to this model's actual PD distribution. (Learned this one the hard way: anchoring to a generic reference population instead of the model's own distribution silently collapsed my approval rate to 2.6% before I caught it. Recalibrating properly took it to a realistic 40.8%/32.1%/27.1% Approve/Review/Reject split.)

\u2705 **Proof the system actually works**: default rate is 2.3% among applicants the system would Approve vs. 51.9% among those it would Reject. That 23x separation is the number I'd put in front of a credit committee.

\U0001F527 **A calibration bug most tutorials skip**: class-weighting to handle the ~19% default rate fixed ranking (AUC) but skewed the actual probability values — mean predicted default probability came out at 37% against a true 19% base rate. Fixed with isotonic regression, validated with a reliability diagram and Brier score (0.141 → 0.095). Invisible if you only look at AUC; critical if that probability feeds a scorecard or loss provisioning.

\U0001F6E0\uFE0F **Shipped, not just modeled**: FastAPI service, a Streamlit dashboard with a live What-If Simulator (drag income/loan sliders, watch the risk assessment update in real time), Docker Compose, 23 automated tests, and CI on every push.

Tech: Python · scikit-learn · XGBoost · LightGBM · SHAP · FastAPI · Streamlit · Docker

Repo (code, architecture diagram, full write-up): [GitHub link]

I'm exploring credit risk / data science roles where this kind of modeling-to-production thinking is the job, not a side project — [open to opportunities at Barclays and similar / currently interviewing for X — customize this line]. Would love to hear how risk teams elsewhere are handling the calibration-vs-ranking trade-off in production.

#CreditRisk #MachineLearning #DataScience #FinTech #Python #XGBoost #ExplainableAI #RiskManagement #BankingTechnology

---

### Shorter variant (if you want something tighter)

Built an end-to-end Credit Risk Intelligence Platform: 4 models benchmarked (XGBoost won, AUC 0.878), SHAP-based reason codes instead of a black-box score, a real points-to-double-odds credit scorecard (300–900), and a policy-governed Approve/Review/Reject engine — validated by a 2.3% vs. 51.9% default-rate spread between the Approve and Reject tiers.

Shipped behind FastAPI + a Streamlit dashboard with a live What-If Simulator, Dockerized, with CI and 23 automated tests.

The most interesting bug I fixed: class-weighting for imbalance quietly skewed predicted probabilities to 37% average when the true default rate was 19% — invisible in AUC, but would've broken the credit score and loss-provisioning math downstream. Fixed with isotonic calibration.

Full write-up + code: [GitHub link]

#CreditRisk #MachineLearning #FinTech #DataScience
