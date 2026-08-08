"""
Trains and compares Logistic Regression, Random Forest, XGBoost and LightGBM
credit-default classifiers.

Evaluates every model on BOTH:
  * discrimination  (AUC-ROC, Gini = 2*AUC-1, KS statistic)  -> can the model
    RANK risky vs. safe applicants correctly?
  * calibration     (Brier score, reliability curve)          -> are the
    predicted probabilities themselves trustworthy enough to feed into
    expected-loss (PD x LGD x EAD) provisioning, as IFRS 9 / CECL requires?

A model can have excellent discrimination and still be poorly calibrated
(systematically over/under-confident) — that distinction is a common
Achilles' heel for tree ensembles and is exactly why both are reported here.

Persists: fitted preprocessor, all 4 models, comparison table, KS/gains
table, SHAP explainability artifacts, and every chart the dashboard/README
uses.
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    confusion_matrix, brier_score_loss, accuracy_score, precision_score,
    recall_score, f1_score,
)
import xgboost as xgb
import lightgbm as lgb

from src import config
from src.preprocessing import build_preprocessor, get_feature_names
from src import explainability as expl

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#D0D5DD"})
MODEL_COLORS = {
    "Logistic Regression": "#457B9D", "Random Forest": "#E9A23B",
    "XGBoost": "#2A9D8F", "LightGBM": "#D64550",
}


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    stat, _ = ks_2samp(y_proba[y_true == 1], y_proba[y_true == 0])
    return float(stat)


def evaluate_model(display_name: str, proba: np.ndarray, y_test: pd.Series) -> dict:
    preds = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    return {
        "model": display_name,
        "auc_roc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks_statistic": round(ks_statistic(y_test.to_numpy(), proba), 4),
        "brier_score": round(brier_score_loss(y_test, proba), 4),
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1_score": round(f1_score(y_test, preds), 4),
        "avg_precision": round(average_precision_score(y_test, proba), 4),
    }


def build_ks_table(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Classic bank-risk 'gains table': sort applicants by predicted risk
    (highest first), bucket into deciles, and track how much of the total
    bad (default) population is captured cumulatively vs. how much of the
    good population is captured. KS = max gap between the two curves."""
    order = np.argsort(-y_proba)
    y_sorted = y_true[order]
    n = len(y_sorted)
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    total_bad, total_good = y_sorted.sum(), n - y_sorted.sum()

    rows, cum_bad, cum_good = [], 0, 0
    for i in range(n_bins):
        chunk = y_sorted[edges[i]:edges[i + 1]]
        bad = int(chunk.sum())
        good = len(chunk) - bad
        cum_bad += bad
        cum_good += good
        rows.append({
            "decile": i + 1, "n": len(chunk), "bad": bad, "good": good,
            "cum_pct_bad": round(100 * cum_bad / total_bad, 2) if total_bad else 0,
            "cum_pct_good": round(100 * cum_good / total_good, 2) if total_good else 0,
        })
    df = pd.DataFrame(rows)
    df["ks"] = (df["cum_pct_bad"] - df["cum_pct_good"]).abs().round(2)
    return df


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("Loading data...")
    df = pd.read_csv(config.RAW_DATA_PATH)
    X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
    y = df[config.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,} | "
          f"Default rate — train: {y_train.mean():.2%}, test: {y_test.mean():.2%}")

    pre = build_preprocessor()
    feature_names = None
    X_train_t = pre.fit_transform(X_train)
    feature_names = get_feature_names(pre)
    X_train_t = pd.DataFrame(X_train_t, columns=feature_names, index=X_train.index)
    X_test_t = pd.DataFrame(pre.transform(X_test), columns=feature_names, index=X_test.index)
    joblib.dump(pre, config.MODELS_DIR / "preprocessor.pkl")

    neg, pos = np.bincount(y_train)
    scale_pos_weight = neg / pos
    print(f"Class balance -> negative: {neg:,}  positive: {pos:,}  scale_pos_weight: {scale_pos_weight:.2f}")

    results, proba_store, fitted_models = {}, {}, {}

    # ---------------- 1. Logistic Regression ----------------
    print("\n[1/4] Training Logistic Regression...")
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, random_state=config.RANDOM_SEED)
    lr.fit(X_train_t, y_train)
    proba = lr.predict_proba(X_test_t)[:, 1]
    results["logistic_regression"] = evaluate_model("Logistic Regression", proba, y_test)
    proba_store["logistic_regression"] = proba
    fitted_models["logistic_regression"] = lr

    # ---------------- 2. Random Forest ----------------
    print("[2/4] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=25,
        class_weight="balanced", n_jobs=-1, random_state=config.RANDOM_SEED,
    )
    rf.fit(X_train_t, y_train)
    proba = rf.predict_proba(X_test_t)[:, 1]
    results["random_forest"] = evaluate_model("Random Forest", proba, y_test)
    proba_store["random_forest"] = proba
    fitted_models["random_forest"] = rf

    # ---------------- 3. XGBoost (randomized hyperparameter search) ----------------
    print("[3/4] Training XGBoost (randomized search, this may take a few minutes)...")
    xgb_base = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="auc", scale_pos_weight=scale_pos_weight,
        random_state=config.RANDOM_SEED, n_jobs=1, tree_method="hist",
    )
    xgb_dist = {
        "n_estimators": [150, 250, 350], "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.08, 0.12], "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0], "min_child_weight": [1, 3, 5],
    }
    xgb_search = RandomizedSearchCV(xgb_base, xgb_dist, n_iter=8, scoring="roc_auc",
                                     cv=3, random_state=config.RANDOM_SEED, n_jobs=-1)
    xgb_search.fit(X_train_t, y_train)
    xgb_model = xgb_search.best_estimator_
    proba = xgb_model.predict_proba(X_test_t)[:, 1]
    results["xgboost"] = evaluate_model("XGBoost", proba, y_test)
    proba_store["xgboost"] = proba
    fitted_models["xgboost"] = xgb_model
    print(f"   Best XGBoost params: {xgb_search.best_params_}")

    # ---------------- 4. LightGBM (randomized hyperparameter search) ----------------
    print("[4/4] Training LightGBM (randomized search)...")
    lgb_base = lgb.LGBMClassifier(
        objective="binary", scale_pos_weight=scale_pos_weight,
        random_state=config.RANDOM_SEED, n_jobs=1, verbosity=-1,
    )
    lgb_dist = {
        "n_estimators": [150, 250, 350], "max_depth": [-1, 4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.08, 0.12], "num_leaves": [15, 31, 63],
        "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.7, 0.85, 1.0],
    }
    lgb_search = RandomizedSearchCV(lgb_base, lgb_dist, n_iter=8, scoring="roc_auc",
                                     cv=3, random_state=config.RANDOM_SEED, n_jobs=-1)
    lgb_search.fit(X_train_t, y_train)
    lgb_model = lgb_search.best_estimator_
    proba = lgb_model.predict_proba(X_test_t)[:, 1]
    results["lightgbm"] = evaluate_model("LightGBM", proba, y_test)
    proba_store["lightgbm"] = proba
    fitted_models["lightgbm"] = lgb_model
    print(f"   Best LightGBM params: {lgb_search.best_params_}")

    # ---------------- Persist raw (uncalibrated) models ----------------
    # Kept for SHAP explainability, which needs direct access to the tree
    # structure (TreeExplainer cannot introspect a CalibratedClassifierCV
    # wrapper). Ranking metrics (AUC/Gini/KS) are computed on these directly
    # since isotonic calibration is monotonic and does not change ranking.
    for key, mdl in fitted_models.items():
        joblib.dump(mdl, config.MODELS_DIR / f"{key}_raw.pkl")

    best_key = max(results, key=lambda k: results[k]["auc_roc"])
    print(f"\nBest model by test AUC: {config.MODEL_DISPLAY_NAMES[best_key]} "
          f"(AUC={results[best_key]['auc_roc']}, Gini={results[best_key]['gini']}, "
          f"KS={results[best_key]['ks_statistic']})")

    # ---------------- Probability calibration (isotonic regression) ----------------
    # class_weight="balanced" / scale_pos_weight fixes the RANKING of risky vs.
    # safe applicants (what AUC/Gini/KS measure) but distorts the actual
    # probability VALUES away from true frequencies -- predicted PD averaged
    # well above the true ~19% base rate before this step. That is fine for
    # ranking but unacceptable for anything that consumes the probability
    # directly: the credit-score scorecard, the decision thresholds, and (in
    # a real bank) IFRS 9 / CECL expected-loss provisioning (PD x LGD x EAD).
    # Isotonic regression is a monotonic transform, so it does NOT change
    # AUC/Gini/KS (rank order is preserved) -- it only rescales the
    # probability axis to match observed frequencies.
    print("\nCalibrating best model's probability output (isotonic regression)...")
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.base import clone as sk_clone

    if best_key == "xgboost":
        calib_base = xgb.XGBClassifier(**xgb_search.best_params_, objective="binary:logistic",
                                        eval_metric="auc", scale_pos_weight=scale_pos_weight,
                                        random_state=config.RANDOM_SEED, n_jobs=1, tree_method="hist")
    elif best_key == "lightgbm":
        calib_base = lgb.LGBMClassifier(**lgb_search.best_params_, objective="binary",
                                         scale_pos_weight=scale_pos_weight,
                                         random_state=config.RANDOM_SEED, n_jobs=1, verbosity=-1)
    else:
        calib_base = sk_clone(fitted_models[best_key])

    calibrated_model = CalibratedClassifierCV(calib_base, method="isotonic", cv=3)
    calibrated_model.fit(X_train_t, y_train)
    proba_calibrated = calibrated_model.predict_proba(X_test_t)[:, 1]

    brier_before = results[best_key]["brier_score"]
    brier_after = round(float(brier_score_loss(y_test, proba_calibrated)), 4)
    auc_after = round(float(roc_auc_score(y_test, proba_calibrated)), 4)
    mean_pd_before = round(float(proba_store[best_key].mean()), 4)
    mean_pd_after = round(float(proba_calibrated.mean()), 4)
    print(f"   Brier score  -> before: {brier_before:.4f}  after: {brier_after:.4f}")
    print(f"   Mean pred PD -> before: {mean_pd_before:.1%}  after: {mean_pd_after:.1%}  "
          f"(true base rate: {y_test.mean():.1%})")
    print(f"   AUC unchanged by calibration (rank-preserving): {results[best_key]['auc_roc']} -> {auc_after}")

    # This calibrated model is what gets deployed: it is what the API,
    # credit-score conversion, and decision engine all use for real PDs.
    joblib.dump(calibrated_model, config.MODELS_DIR / f"{best_key}.pkl")
    proba_store[best_key] = proba_calibrated  # downstream plots use the calibrated PDs

    calibration_report = {
        "model": best_key, "brier_before": brier_before, "brier_after": brier_after,
        "auc_before": results[best_key]["auc_roc"], "auc_after": auc_after,
        "mean_predicted_pd_before": mean_pd_before, "mean_predicted_pd_after": mean_pd_after,
        "true_base_rate": round(float(y_test.mean()), 4),
    }
    with open(config.REPORTS_DIR / "calibration_report.json", "w") as f:
        json.dump(calibration_report, f, indent=2)

    metadata = {
        "best_model": best_key,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "feature_names": feature_names,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "n_train": len(X_train), "n_test": len(X_test),
        "train_default_rate": round(float(y_train.mean()), 4),
        "test_default_rate": round(float(y_test.mean()), 4),
        "best_params": {
            "xgboost": xgb_search.best_params_, "lightgbm": lgb_search.best_params_,
        },
        "calibration": calibration_report,
    }
    with open(config.MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    comp_df = pd.DataFrame(results.values()).sort_values("auc_roc", ascending=False)
    comp_df.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n" + comp_df.to_string(index=False))

    # ================= PLOTS =================
    display_proba = {config.MODEL_DISPLAY_NAMES[k]: v for k, v in proba_store.items()}

    # ROC curve comparison
    plt.figure(figsize=(7.5, 6.5))
    for name, proba in display_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_ = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_:.3f})", linewidth=2.2, color=MODEL_COLORS[name])
    plt.plot([0, 1], [0, 1], "--", color="#94A3B8", alpha=0.7, label="Random classifier")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Model Comparison")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "roc_curve_comparison.png", dpi=150)
    plt.close()

    # Precision-Recall comparison
    plt.figure(figsize=(7.5, 6.5))
    for name, proba in display_proba.items():
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})", linewidth=2.2, color=MODEL_COLORS[name])
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Model Comparison")
    plt.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "pr_curve_comparison.png", dpi=150)
    plt.close()

    # Confusion matrix — best (calibrated) model.
    # NOTE: we do NOT use the naive 0.5 cutoff here. With only ~19% positive
    # class and now-calibrated probabilities, 0.5 would classify almost
    # everyone as "no default" and recall would collapse. We use the
    # empirical base rate as the operating threshold instead -- a standard
    # fix for imbalanced classification. In production, the ACTUAL lending
    # decision never thresholds the raw PD at all: it goes through the
    # credit-score conversion + policy-band decision engine below, which is
    # independently tunable to the bank's desired approve/review/reject mix.
    operating_threshold = round(float(y_train.mean()), 4)
    best_proba = proba_store[best_key]
    best_preds = (best_proba >= operating_threshold).astype(int)
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(5.5, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Default", "Default"], yticklabels=["No Default", "Default"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"Confusion Matrix \u2014 {config.MODEL_DISPLAY_NAMES[best_key]}\n"
              f"(calibrated, threshold={operating_threshold:.0%} base rate)", fontsize=11)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / f"confusion_matrix_{best_key}.png", dpi=150)
    plt.close()

    deployed_metrics = {
        "operating_threshold": operating_threshold,
        "accuracy": round(float(accuracy_score(y_test, best_preds)), 4),
        "precision": round(float(precision_score(y_test, best_preds)), 4),
        "recall": round(float(recall_score(y_test, best_preds)), 4),
        "f1_score": round(float(f1_score(y_test, best_preds)), 4),
    }
    with open(config.REPORTS_DIR / "deployed_model_operating_metrics.json", "w") as f:
        json.dump(deployed_metrics, f, indent=2)
    print(f"\nDeployed model @ {operating_threshold:.0%} operating threshold: {deployed_metrics}")

    # Feature importance — best model
    best_model_obj = fitted_models[best_key]
    if hasattr(best_model_obj, "feature_importances_"):
        importances = best_model_obj.feature_importances_
    else:
        importances = np.abs(best_model_obj.coef_[0])
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df["feature_label"] = imp_df["feature"].apply(expl.humanize_feature)
    imp_df = imp_df.sort_values("importance", ascending=False).head(15)
    imp_df.to_csv(config.REPORTS_DIR / "feature_importance.csv", index=False)
    plt.figure(figsize=(8.5, 8))
    plt.barh(imp_df["feature_label"][::-1], imp_df["importance"][::-1], color="#14213D")
    plt.title(f"Top 15 Feature Importances — {config.MODEL_DISPLAY_NAMES[best_key]}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close()

    # Calibration curve (reliability diagram)
    plt.figure(figsize=(7.5, 6.5))
    for name, proba in display_proba.items():
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=name, color=MODEL_COLORS[name], linewidth=2)
    plt.plot([0, 1], [0, 1], "--", color="#94A3B8", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability of default"); plt.ylabel("Observed default rate")
    plt.title("Calibration Curve (Reliability Diagram)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "calibration_curve.png", dpi=150)
    plt.close()

    # KS chart / gains table — best model
    ks_table = build_ks_table(y_test.to_numpy(), best_proba)
    ks_table.to_csv(config.REPORTS_DIR / "ks_table.csv", index=False)
    plt.figure(figsize=(8, 6.5))
    plt.plot(ks_table["decile"], ks_table["cum_pct_bad"], marker="o", color="#D64550",
              label="Cumulative % of defaults captured", linewidth=2.2)
    plt.plot(ks_table["decile"], ks_table["cum_pct_good"], marker="o", color="#2A9D8F",
              label="Cumulative % of good loans captured", linewidth=2.2)
    max_ks_row = ks_table.loc[ks_table["ks"].idxmax()]
    plt.vlines(max_ks_row["decile"], max_ks_row["cum_pct_good"], max_ks_row["cum_pct_bad"],
               color="#14213D", linestyle="--", linewidth=1.5)
    plt.xlabel("Decile (applicants sorted by predicted risk, highest first)")
    plt.ylabel("Cumulative % of population")
    plt.title(f"KS Chart — {config.MODEL_DISPLAY_NAMES[best_key]} "
              f"(KS={results[best_key]['ks_statistic']:.1%} at decile {int(max_ks_row['decile'])})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "ks_chart.png", dpi=150)
    plt.close()

    # ================= SHAP explainability =================
    print("\nComputing SHAP explainability artifacts for the best model...")
    model_type_for_shap = best_key
    shap_sample = X_test_t.sample(n=min(3000, len(X_test_t)), random_state=config.RANDOM_SEED)
    background = X_train_t.sample(n=min(200, len(X_train_t)), random_state=config.RANDOM_SEED)
    explainer = expl.build_explainer(best_model_obj, model_type_for_shap, background=background)
    shap_values = expl.explain_batch(explainer, shap_sample, model_type_for_shap)

    # SHAP summary (beeswarm)
    import shap as shap_lib
    plt.figure(figsize=(9, 8))
    shap_lib.summary_plot(shap_values, shap_sample, feature_names=[expl.humanize_feature(c) for c in shap_sample.columns],
                           show=False, plot_size=None, max_display=15)
    plt.title(f"SHAP Summary — {config.MODEL_DISPLAY_NAMES[best_key]}", fontsize=12)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Mean |SHAP| bar chart
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_bar_df = pd.DataFrame({
        "feature": shap_sample.columns,
        "feature_label": [expl.humanize_feature(c) for c in shap_sample.columns],
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).head(15)
    shap_bar_df.to_csv(config.REPORTS_DIR / "shap_feature_ranking.csv", index=False)
    plt.figure(figsize=(8.5, 8))
    plt.barh(shap_bar_df["feature_label"][::-1], shap_bar_df["mean_abs_shap"][::-1], color="#2A9D8F")
    plt.xlabel("Mean |SHAP value| (average impact on predicted default risk)")
    plt.title(f"Global Feature Impact (SHAP) — {config.MODEL_DISPLAY_NAMES[best_key]}")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "shap_bar.png", dpi=150)
    plt.close()

    # Worked reason-code examples: one low-risk, one medium, one high-risk applicant.
    # SHAP attribution comes from the raw tree model; the headline PD/score/decision
    # use the calibrated model, since that's what the API and dashboard actually serve.
    from src.credit_score import pd_to_score, score_to_band
    from src.decision_engine import recommend as decide

    rank_proba = best_model_obj.predict_proba(shap_sample)[:, 1]  # for picking interesting examples
    calibrated_proba_sample = calibrated_model.predict_proba(shap_sample)[:, 1]
    orig_idx = shap_sample.index

    examples = {}
    for label, idx in [
        ("low_risk", int(np.argmin(rank_proba))),
        ("high_risk", int(np.argmax(rank_proba))),
        ("median_risk", int(np.argsort(rank_proba)[len(rank_proba) // 2])),
    ]:
        reasons = expl.explain_applicant(shap_values[idx], list(shap_sample.columns), top_n=5)
        pd_calibrated = float(calibrated_proba_sample[idx])
        score = int(pd_to_score([pd_calibrated])[0])
        row = df.loc[orig_idx[idx]]
        dec = decide(credit_score=score, bankruptcy_flag=int(row["bankruptcy_flag"]),
                     delinquencies_2yrs=int(row["delinquencies_2yrs"]),
                     debt_to_income_ratio=float(row["debt_to_income_ratio"]), probability_of_default=pd_calibrated)
        examples[label] = {
            "predicted_pd": round(pd_calibrated, 4),
            "credit_score": score,
            "risk_band": dec.risk_band,
            "decision": dec.decision,
            "top_reasons": reasons,
        }
    with open(config.REPORTS_DIR / "sample_explanations.json", "w") as f:
        json.dump(examples, f, indent=2)
    print("Sample explanation (high-risk applicant):")
    print(f"   PD={examples['high_risk']['predicted_pd']:.1%}  Score={examples['high_risk']['credit_score']}  "
          f"Band={examples['high_risk']['risk_band']}  Decision={examples['high_risk']['decision']}")
    for r in examples["high_risk"]["top_reasons"]:
        sign = "+" if r["shap_value"] > 0 else ""
        print(f"   {r['feature']:<35} {sign}{r['contribution_pct']}%")

    print(f"\nPipeline complete in {time.time() - t0:.1f}s. "
          f"Artifacts saved to models/ and reports/.")


if __name__ == "__main__":
    main()
