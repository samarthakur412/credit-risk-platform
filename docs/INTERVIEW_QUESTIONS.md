# Interview Questions & Model Answers — Credit Risk Intelligence Platform

Organized by theme, roughly in the order a technical interview tends to move: project walkthrough → modeling → credit risk domain → explainability → productionization → ethics/regulation → behavioral. Every answer below uses the project's *actual* numbers — pull up `reports/model_comparison.csv` and `reports/calibration_report.json` if you want to re-verify anything live in the interview.

The two strongest, most memorable stories in this project — lead with these if you only remember two things:
1. **The calibration bug**: class-weighting fixed ranking but skewed probabilities to 37% average against a 19% true base rate. Fixed with isotonic regression.
2. **The scorecard anchoring bug**: an initial generic score anchor produced a 2.6% approval rate on this population; recalibrating the anchor to the model's actual PD distribution fixed it to a realistic 40.8%. Both are genuine mistakes you *caught and fixed*, which is far more convincing than a project that "just worked."

---

## 1. Project Walkthrough

**"Walk me through this project."**

> "It's an end-to-end credit risk platform, not just a classifier. The brief I set myself was: don't stop at predicting default — build what a credit officer actually needs to act on a decision. That's four parts: a calibrated probability of default, a plain-English explanation of *why*, an internal 300–900 credit score, and an Approve/Review/Reject recommendation with policy overrides. I benchmarked four algorithms, XGBoost won at 0.878 AUC. I built SHAP-based explanations, a proper points-to-double-odds scorecard, and a decision engine with hard policy overlays for things like active bankruptcy. Then I shipped it: FastAPI for serving, a Streamlit dashboard with a live what-if simulator, Docker Compose, and CI. The number I'm proudest of is the validation: applicants the system would approve default at 2.3%, applicants it would reject default at 51.9%. That's the proof the whole pipeline actually separates good loans from bad ones."

**"Why did you build this on synthetic data?"**

> "Real lending data is confidential and regulated — I couldn't use an actual bank's book, and public credit datasets like Lending Club or Give Me Some Credit are heavily picked-over and don't let me control for known ground truth. So I generated a synthetic portfolio where I control the true risk relationships: DTI, delinquency history, utilization all feed into a logistic default-generating process, plus two genuine interaction effects — DTI-times-utilization and delinquency-times-credit-history — so tree models have real non-linear structure to find, and irreducible random noise so no model can hit a suspicious 0.99 AUC. I'm upfront in the README that the resulting Gini (0.755) is higher than you'd see on real bureau-scored data — real portfolios are noisier, Gini of 0.4–0.6 is already considered strong. What I'm demonstrating is the *methodology*: model comparison, calibration, explainability, scorecard construction, policy governance. That transfers; the absolute numbers are a property of clean synthetic data."

---

## 2. Machine Learning & Modeling

**"Why did XGBoost outperform Logistic Regression, and why was the gap only ~0.6 Gini points?"**

> "Because the ground truth here is *substantially* linear in well-engineered ratio features. DTI, loan-to-income, EMI-to-income — once you've computed those ratios, a lot of the 'interaction' work is already done for the linear model. XGBoost's edge comes almost entirely from two interaction effects I built into the data that aren't exposed as explicit features: DTI-times-utilization, and delinquency-times-credit-history. A linear model literally cannot discover 'these two bad signals compound when they co-occur' unless someone hand-engineers that cross-term; a tree ensemble finds it automatically through splits. That's the textbook reason gradient boosting tends to edge out logistic regression on tabular data — but it also explains why the margin was modest, not huge: most of the signal was still additive. It's exactly why a lot of banks keep a logistic-regression scorecard as the interpretable, regulator-friendly primary model and use gradient boosting as a challenger model to quantify what's being left on the table for interpretability."

**"Why did you use AUC/Gini/KS instead of accuracy to pick the best model?"**

> "Because the target is imbalanced — about 19% positive class — and accuracy is dominated by the majority class. A model that predicts 'no default' for everyone gets 81% accuracy and is useless. AUC, Gini (2×AUC−1), and KS are all rank-based: they ask 'does the model correctly order risky applicants above safe ones,' which is what actually matters for a lending decision — you're not classifying in a vacuum, you're setting a cutoff on a ranked list. KS specifically is the standard bank risk-team metric: it's the maximum gap between the cumulative percentage of bads captured and cumulative percentage of goods captured as you move down the ranked list, decile by decile. My best model hits KS=0.598, which by industry convention (>40% is good, >60–70% is rare/excellent) is very strong — again with the caveat that this is clean synthetic data."

**"How did you handle the class imbalance, and did that cause any problems?"**

> "`class_weight='balanced'` for Logistic Regression and Random Forest, `scale_pos_weight` for XGBoost and LightGBM — reweighting the loss rather than oversampling/SMOTE, which avoids synthetic-neighbor artifacts. It worked for ranking: AUC and KS were fine. But it caused a real problem I didn't catch until I checked calibration: mean predicted probability of default came out at 37.4% when the true base rate was 18.9%. The reweighting fixes *ranking* but distorts the actual probability *values*. That's invisible if you only look at AUC — rank-based metrics are unaffected by any monotonic transform of the probabilities — but it would have silently broken my credit score conversion and decision thresholds, which both depend on the actual PD value, not just its rank. I fixed it with isotonic regression calibration after model selection, which brought mean predicted PD to 19.1%, and confirmed AUC was unchanged (0.8776 → 0.8788, the tiny residual difference is just tie-handling in the isotonic fit) — exactly as expected, since isotonic regression is monotonic and rank-preserving."

**"What is isotonic regression, and why not Platt scaling?"**

> "Isotonic regression fits a non-decreasing step function mapping raw predicted probabilities to calibrated ones, using pool-adjacent-violators — no parametric assumption about the shape of the miscalibration. Platt scaling instead fits a logistic curve, which assumes a specific sigmoidal miscalibration shape. Isotonic is more flexible but needs more data to avoid overfitting the calibration map itself; with ~34,000 training rows and 3-fold cross-fitting inside `CalibratedClassifierCV`, I had enough data that I preferred isotonic's flexibility over Platt's stronger assumption. For a much smaller dataset I'd lean Platt."

**"How did you tune hyperparameters, and why RandomizedSearchCV instead of GridSearchCV?"**

> "RandomizedSearchCV with 8 iterations, 3-fold CV, scored on AUC, for both XGBoost and LightGBM. I chose randomized search because the hyperparameter space (n_estimators, max_depth, learning_rate, subsample, colsample_bytree, plus min_child_weight/num_leaves) is large enough that a full grid would be expensive for a modest expected gain, and randomized search has been shown empirically (Bergstra & Bengio) to find comparably good regions of the space with far fewer evaluations, especially when only a few hyperparameters actually matter much. For a production system I'd follow up with Optuna/Bayesian optimization for a tighter search around the randomized search's best region, or just accept the randomized-search result if the marginal gain doesn't justify the compute."

**"What would you do differently with more time / a real dataset?"**

> "Three things. First, out-of-time validation — a real deployment needs to train on one vintage and validate on a later one, not just a random split, to catch temporal drift the random split can't see. Second, I'd build a WOE (Weight-of-Evidence) binned version of the features specifically for the logistic regression model — that's the traditional scorecard-building approach and tends to be more stable and more interpretable to a credit committee than raw/scaled continuous features, even if it costs a little AUC. Third, monitoring: I built a `stress_scenario` flag into the data generator (shifts incomes down, DTI/utilization/delinquency up, simulating a mild downturn) specifically so I could demonstrate Population Stability Index monitoring between the training population and a 'current' scoring population — I didn't fully wire that into a dashboard tab, and that's the natural next feature."

---

## 3. Credit Risk Domain Knowledge

**"What's the difference between discrimination and calibration, and why do both matter for a lending model?"**

> "Discrimination is about ranking: can the model correctly order applicants from safest to riskiest? That's what AUC, Gini, and KS measure, and none of them care about the actual probability values — only their relative order. Calibration is about whether the probability values themselves are trustworthy: if the model says 10% PD, do 10% of those applicants actually default? A model can have excellent discrimination and terrible calibration simultaneously — that's exactly what I found here. Discrimination is enough if all you're doing is rank-ordering applicants for a cutoff. It's not enough the moment you need the probability value itself for something else: converting to a credit score, setting a risk-based interest rate, or — in a real bank — IFRS 9 / CECL expected-loss provisioning, where Expected Loss = PD × LGD × EAD needs an actual, trustworthy PD, not just a good ranking."

**"Explain Gini and KS in credit risk terms."**

> "Gini = 2×AUC − 1, rescaled to [0,1] instead of [0.5,1], so a random model scores 0 and a perfect model scores 1 — it's just a more intuitive scale for a risk audience than AUC. KS (Kolmogorov-Smirnov) statistic: sort applicants by predicted risk, split into deciles, and track the cumulative percentage of actual defaults ('bads') captured versus cumulative percentage of non-defaults ('goods') captured as you move down the list. KS is the maximum gap between those two cumulative curves. In my KS chart, the top-risk decile alone captures 42% of all actual defaults while only capturing 2.5% of good loans — that's the kind of separation a risk team looks for in the gains table."

**"What is a scorecard, and how does the points-to-double-odds method work?"**

> "A scorecard maps a model's probability of default to a human-interpretable score, traditionally 300-something to 850 or 900. The points-to-double-odds method sets: pick an anchor score and the odds of 'good' (non-default) at that score, and a PDO — points-to-double-the-odds, e.g. 40 — meaning every 40-point increase halves the odds of default. Then score = offset + factor × ln(odds), where factor = PDO/ln(2) and offset is solved from the anchor point. I anchored mine at 650 with roughly 8.3% PD, close to this portfolio's median applicant, rather than an arbitrary generic anchor — and that choice mattered in practice: I initially anchored to a lower, more 'generic' PD, and it silently collapsed my approval rate to 2.6% because almost nobody in this specific population cleared the bar. Anchoring a scorecard to a population it wasn't built for is a genuinely common real-world mistake."

**"How would this connect to Basel III / IFRS 9 in a real bank?"**

> "PD is one of three ingredients Basel III capital requirements and IFRS 9 expected-loss provisioning both need — Expected Loss = PD × LGD (loss given default) × EAD (exposure at default). This project only models PD; a full implementation would need LGD and EAD models too, typically using historical recovery data. IFRS 9 specifically requires a *forward-looking* 12-month or lifetime expected loss depending on whether an exposure has significantly deteriorated (the 'staging' concept — Stage 1/2/3), which is exactly why calibrated, not just well-ranked, probabilities matter: you're plugging PD directly into a loss calculation that flows through to the balance sheet and capital ratios, not just using it to sort a queue."

**"What's Weight of Evidence (WOE) and Information Value (IV)?"**

> "WOE bins a feature and computes, per bin, ln(% of goods in that bin / % of bads in that bin) — it's a way of encoding a feature's relationship with the target that's monotonic-friendly and works well feeding into logistic regression, which is why traditional scorecards are built on WOE-transformed variables. IV sums (%good − %bad) × WOE across bins — it's a single number summarizing how well a feature separates good from bad, independent of any model. I used IV as a feature-screening step before modeling: rule of thumb is IV<0.02 not useful, 0.02–0.1 weak, 0.1–0.3 medium, 0.3–0.5 strong, and above 0.5 is flagged as 'check for leakage.' Two of my features — DTI and front-end DTI — crossed that 0.5 threshold. I didn't just accept that; I traced it to the fact that I'd deliberately given DTI the strongest weight in the synthetic generating process, so it's not real leakage, it's expected given how I built the data. The instinct to *investigate* a suspiciously high IV rather than just take the win is the actual skill being tested there."

**"Why build a hard-coded policy overlay instead of just trusting the model's score?"**

> "Two reasons, one statistical and one governance-based. Statistically: `bankruptcy_flag` showed almost zero standalone IV (0.003) in my screening, even though a bankruptcy is a severe red flag — because it's rare, only about 2.5% prevalence, so its *population-level* signal is diluted even though its *individual* effect is large. A purely statistical model can under-weight rare-but-severe risk factors relative to what a human underwriter would insist on. Governance-wise: real bank model-risk frameworks — the UK PRA's SS1/23, the US Fed's SR 11-7 — expect a documented separation between the statistical model and policy rules that override it, specifically so a rare catastrophic input can't be quietly outvoted by more common, milder risk factors inside one opaque score. My decision engine reflects that: even a 720 score doesn't auto-approve if there's an active bankruptcy on file — it drops to Review, not because the model failed, but because a policy rule fired on top of it."

---

## 4. Explainability & SHAP

**"How does SHAP actually work, and why not just use feature importance?"**

> "SHAP is built on Shapley values from cooperative game theory: for a given prediction, treat each feature as a 'player' contributing to the payout (the prediction), and fairly distribute credit across all features by averaging each feature's marginal contribution across every possible order of 'adding' features to the prediction. That gives a value per feature per *individual prediction* that sums exactly to (prediction − baseline). Native feature importance (e.g. XGBoost's gain-based importance) is global only — it tells you DTI matters a lot across the whole model, but not what it did for *this* applicant, and not the direction. SHAP gives both local, per-applicant explanations and, aggregated, a global picture — the summary plot in my dashboard is literally every test applicant's SHAP values for every feature, which is why you can see not just 'DTI matters' but 'high DTI (red) pushes risk up, low DTI (blue) pushes it down,' feature by feature."

**"Why did you use TreeExplainer for the tree models and a different explainer for logistic regression?"**

> "TreeExplainer computes exact SHAP values for tree ensembles in polynomial time by exploiting the tree structure directly — it doesn't need to approximate. It can't be used on a linear model because there's no tree to walk. For Logistic Regression I used LinearExplainer, which computes exact SHAP values in closed form for a linear model given a background distribution to estimate the expected feature values. Using a model-appropriate exact explainer instead of a generic model-agnostic one like KernelExplainer matters for speed — KernelExplainer would work for either but is dramatically slower since it has to sample and re-run the model many times per explanation."

**"Your API loads two versions of the model — why?"**

> "Because I calibrate the deployed model with `CalibratedClassifierCV`, which wraps the underlying XGBoost model in an isotonic-regression post-processing step. TreeExplainer needs direct access to the tree structure to compute exact SHAP values, and it can't introspect that wrapper. So I keep the raw, uncalibrated XGBoost model specifically for SHAP attribution, and the calibrated wrapper for the actual probability the API returns. That's safe because isotonic calibration is a monotonic transform — it changes the probability *scale*, not the relative *ranking or attribution* of features, so explaining the raw model's decision is a faithful explanation of the calibrated model's behavior too."

---

## 5. Data & Feature Engineering

**"Walk me through your feature set and why you excluded certain things."**

> "Nineteen numeric and three categorical features covering affordability (DTI, front-end DTI, EMI, loan-to-income), credit history (delinquencies, utilization, inquiries, history length, public records, bankruptcy), and application context (loan purpose, term, employment type, home ownership). I deliberately excluded any demographic or protected attribute — no gender, marital status, religion, caste — even though some of those exist in real bureau data, because they're either directly prohibited (ECOA, UK Equality Act) or proxy-correlated with prohibited attributes closely enough to create fair-lending risk. Every feature I did include is something a credit officer could point to and justify as a legitimate affordability or behavior signal."

**"How did you compute DTI, and what's front-end vs. back-end DTI?"**

> "Front-end DTI is just the new loan's EMI divided by monthly income — the burden of *this* loan alone. Back-end DTI (what I call `debt_to_income_ratio`) adds existing monthly debt obligations on top of the new EMI, divided by income — total debt burden including the new loan. That's real mortgage/lending underwriting terminology, e.g. the 28/36 rule in US mortgage lending caps front-end and back-end DTI separately. I compute EMI with the standard amortization formula, not just loan-amount/term, so it correctly reflects the interest rate too."

**"Your IV table shows raw `monthly_income` as 'not useful' (IV=0.0008) — isn't that a surprising result?"**

> "At first glance, yes, but it makes sense once you separate income from affordability. Income alone doesn't tell you about someone's obligations — a ₹40,000/month earner with no debt is safer than a ₹1,00,000/month earner over-leveraged on multiple loans. The ratios — DTI, loan-to-income, EMI-to-income — are where income's predictive power actually shows up, because they contextualize income against obligation. This is consistent with published credit-scoring literature, where raw income is often a weak standalone predictor once affordability ratios are in the model. It's actually a good sanity check that the feature engineering is doing its job: if raw income had been the top feature, I'd be more suspicious that the ratios weren't adding value."

---

## 6. System Design & Productionization

**"Walk me through your architecture and why you split it the way you did."**

> "Three layers. An offline pipeline in `src/` — data generation, EDA, training, calibration, SHAP, scoring — that writes artifacts (models, a preprocessor, metrics, figures) to disk. A FastAPI service in `api/` that loads those artifacts once at startup and serves `/predict`, `/predict/batch`, `/model-info`, `/health`. And a Streamlit dashboard that either calls the API over HTTP for live scoring, or falls back to loading the model in-process if the API isn't reachable, so the dashboard still works stand-alone for a demo. The preprocessing `ColumnTransformer` is a single shared module imported by both training and inference, specifically to avoid train/serve skew — the classic bug where the offline feature pipeline and the online one silently diverge."

**"How would you monitor this model in production?"**

> "Three tiers. Operational: request latency, error rate, `/health` uptime — standard API monitoring. Statistical: track the live scoring population's feature distributions against the training population using Population Stability Index (PSI) — I built a `stress_scenario` flag into the data generator specifically to be able to simulate and test this (a mild-downturn population shift), though I haven't wired a live PSI dashboard yet. And outcome-based: once enough scored loans have matured, compare actual default rates by decile/band against what the model predicted at origination — this is the delayed feedback loop that eventually tells you whether the model needs retraining, and it's slow by nature in lending, which is exactly why the leading indicators (PSI, score-distribution drift) matter."

**"Why FastAPI + Streamlit instead of, say, Flask + a React frontend?"**

> "FastAPI gives me Pydantic request/response validation for free — the schema in `api/schemas.py` doubles as input validation (e.g. rejecting negative income or an unrecognized loan-purpose category with a 422 before it ever reaches the model) and as auto-generated OpenAPI docs at `/docs`. Streamlit let me build a genuinely interactive, chart-heavy dashboard — five views plus a live what-if simulator with real-time sliders — fast, in Python, without a separate frontend build step, which was the right trade-off for a project where the modeling and decisioning logic is the point, not frontend engineering. For a larger production system fronting many internal users I'd reconsider React for a more customizable UI, but Streamlit is a legitimate choice for an internal risk tool, not just a prototyping shortcut."

**"What did you test, and what's still missing from your test coverage?"**

> "23 tests: scorecard invariants (monotonicity — score must strictly decrease as PD increases; range bounds always within 300–900; the exact example anchors from spec — 780/650/520 — never silently drift after a recalibration), decision-engine policy logic (bankruptcy overlay blocks auto-approval even at a good score, excessive delinquencies trigger review/reject, decisions are always one of the three valid values), and FastAPI integration tests using `TestClient` — input validation, batch scoring, the bankruptcy-overlay path end-to-end. What's missing: load/performance testing (I haven't benchmarked requests/second under concurrency), and a proper data-validation layer on the training data itself (e.g. Great Expectations) to catch a corrupted or drifted training set before it silently produces a bad model."

---

## 7. Responsible AI, Fairness & Regulation

**"How did you think about fairness in this project?"**

> "The most direct lever is feature selection: no gender, marital status, religion, or caste anywhere in the dataset or model — every feature is a financial-behavior or affordability signal, not a demographic one. That's necessary but not sufficient, because features can still be *proxies* for protected attributes even when excluded directly — postal code correlating with race is the classic example in US fair-lending literature. I didn't have a real geographic feature in this dataset to test that specifically, but in a production setting I'd run a formal disparate-impact test (e.g. the 80% rule / adverse impact ratio) on the model's approve/reject decisions across any demographic groups I'm legally allowed to monitor for fairness purposes, even though they're excluded from the model inputs themselves."

**"What regulatory frameworks are relevant here, especially for a UK bank like Barclays?"**

> "A few layers. Model risk governance: the PRA's SS1/23 in the UK (or SR 11-7 in the US) — independent validation, documented assumptions, override logic separated from the statistical model, which is exactly the shape of my decision-engine-on-top-of-a-score design. Fair lending: the Equality Act 2010 and FCA Consumer Duty in the UK, ECOA in the US, RBI's Fair Practices Code in India given this dataset's INR context — no protected attributes, and a 'right to explanation' when declined, which is what the SHAP reason codes are for. Capital/provisioning: Basel III and IFRS 9, which is where calibrated (not just well-ranked) PD becomes a hard requirement rather than a nice-to-have, since it feeds Expected Loss = PD × LGD × EAD directly."

**"If a rejected applicant asked why, what would you show them?"**

> "The top SHAP-based reason codes from `/predict` — e.g. 'debt-to-income ratio (+26%), credit utilization (+17%), missed payments in the last two years (+9%)' — translated into the plain-language reasons a bank is typically required to give under adverse-action-notice-style requirements. I'd deliberately not show the raw SHAP values or model internals to the applicant, just the ranked, human-readable factors, which is what the `humanize_feature` mapping in `explainability.py` is for."

---

## 8. Behavioral / Project Retrospective

**"What was the hardest bug you hit, and how did you find it?"**

> "The calibration issue. Everything looked fine — AUC was 0.878, comparison table looked reasonable — but when I ran the actual credit-scoring step across the portfolio, approval rate came out at 2.6%, which is obviously broken for a retail lending book. I didn't just nudge the threshold to hide it; I went back and checked the actual predicted-probability distribution against the true base rate, and found predicted PD was averaging 37% against a true 19% base rate. That's when it clicked: `scale_pos_weight`/`class_weight='balanced'` fixes ranking but distorts the probability scale, and I'd anchored my scorecard assuming realistic, well-calibrated probabilities. Two separate fixes: isotonic calibration to fix the probabilities, and then re-deriving the scorecard anchor from the corrected PD distribution rather than an arbitrary generic one. I think this is a more useful story than 'everything worked first try' — it shows I check whether outputs are *sensible*, not just whether metrics look good on paper."

**"What would you change if you had another two weeks?"**

> "Out-of-time validation instead of a random split, a WOE-based scorecard variant for comparison against the tree models, and wiring the PSI stress-test scenario into an actual monitoring dashboard tab instead of just having the data-generation flag exist. If I'm honest about priority order: out-of-time validation first, because a random split can hide temporal drift that's exactly the failure mode a real deployed model faces."

**"Why does this project make you a good fit for a credit risk role at Barclays specifically?"**

> "[Personalize this one — tie it to your actual background/interest. A strong structure: one sentence on what draws you to credit risk/banking specifically, one sentence connecting a concrete technical decision in this project (calibration, the policy overlay design, or the KS/Gini domain metrics) to how you'd approach real model risk work, and one sentence about wanting to work at the scale/rigor a systemically important bank operates at.]"
