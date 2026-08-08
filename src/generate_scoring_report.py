"""
Applies the trained model + credit scorecard + decision engine across the
full portfolio to produce the artifacts the dashboard's "Portfolio Overview"
and "Approval Statistics" tabs load directly (rather than recomputing on
every dashboard refresh).
"""
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src import config
from src.credit_score import pd_to_score, score_to_band, band_color
from src.decision_engine import recommend

sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#D0D5DD"})
BAND_ORDER = [b[2] for b in config.RISK_BANDS][::-1]
BAND_COLORS = [band_color(b) for b in BAND_ORDER]


def main():
    df = pd.read_csv(config.RAW_DATA_PATH)
    with open(config.MODELS_DIR / "metadata.json") as f:
        meta = json.load(f)
    best_key = meta["best_model"]

    model = joblib.load(config.MODELS_DIR / f"{best_key}.pkl")
    pre = joblib.load(config.MODELS_DIR / "preprocessor.pkl")

    X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
    X_t = pd.DataFrame(pre.transform(X), columns=meta["feature_names"])

    pd_pred = model.predict_proba(X_t)[:, 1]
    scores = pd_to_score(pd_pred)

    decisions, bands, overlays = [], [], []
    for i in range(len(df)):
        d = recommend(
            credit_score=int(scores[i]),
            bankruptcy_flag=int(df["bankruptcy_flag"].iloc[i]),
            delinquencies_2yrs=int(df["delinquencies_2yrs"].iloc[i]),
            debt_to_income_ratio=float(df["debt_to_income_ratio"].iloc[i]),
            probability_of_default=float(pd_pred[i]),
        )
        decisions.append(d.decision)
        bands.append(d.risk_band)
        overlays.append(d.hard_overlay_triggered)

    scored = df.copy()
    scored["predicted_pd"] = pd_pred.round(4)
    scored["credit_score"] = scores
    scored["risk_band"] = bands
    scored["decision"] = decisions
    scored["policy_overlay_triggered"] = overlays
    scored.to_csv(config.REPORTS_DIR / "scored_portfolio.csv", index=False)

    # ---------------- Portfolio summary stats (for dashboard KPI cards) ----------------
    summary = {
        "model_used": config.MODEL_DISPLAY_NAMES[best_key],
        "total_applicants": int(len(scored)),
        "total_loan_volume": float(scored["loan_amount"].sum()),
        "actual_default_rate": round(float(scored[config.TARGET].mean()), 4),
        "avg_predicted_pd": round(float(pd_pred.mean()), 4),
        "avg_credit_score": round(float(scores.mean()), 1),
        "approval_rate": round(float((scored["decision"] == "Approve").mean()), 4),
        "review_rate": round(float((scored["decision"] == "Review").mean()), 4),
        "rejection_rate": round(float((scored["decision"] == "Reject").mean()), 4),
        "decision_counts": scored["decision"].value_counts().to_dict(),
        "risk_band_counts": scored["risk_band"].value_counts().to_dict(),
        "default_rate_by_decision": scored.groupby("decision")[config.TARGET].mean().round(4).to_dict(),
        "default_rate_by_band": scored.groupby("risk_band")[config.TARGET].mean().round(4).to_dict(),
        "policy_overlay_triggered_count": int(scored["policy_overlay_triggered"].sum()),
    }
    with open(config.REPORTS_DIR / "portfolio_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Model used: {summary['model_used']}")
    print(f"Approval rate: {summary['approval_rate']:.1%} | Review: {summary['review_rate']:.1%} | "
          f"Reject: {summary['rejection_rate']:.1%}")
    print("Default rate by decision:", summary["default_rate_by_decision"])
    print("Policy overlays triggered:", summary["policy_overlay_triggered_count"])

    # ---------------- Credit score distribution ----------------
    plt.figure(figsize=(9, 6))
    for band, color in zip(BAND_ORDER, BAND_COLORS):
        subset = scored[scored["risk_band"] == band]["credit_score"]
        if len(subset):
            plt.hist(subset, bins=30, alpha=0.85, label=band, color=color)
    plt.axvline(config.APPROVE_SCORE_THRESHOLD, color="#14213D", linestyle="--", linewidth=1.3,
                label=f"Approve threshold ({config.APPROVE_SCORE_THRESHOLD})")
    plt.axvline(config.REVIEW_SCORE_THRESHOLD, color="#555", linestyle=":", linewidth=1.3,
                label=f"Review threshold ({config.REVIEW_SCORE_THRESHOLD})")
    plt.xlabel("Internal credit score (300-900)")
    plt.ylabel("Number of applicants")
    plt.title("Portfolio Credit Score Distribution")
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "credit_score_distribution.png", dpi=150)
    plt.close()

    # ---------------- Approval decision distribution ----------------
    plt.figure(figsize=(7, 6))
    order = ["Approve", "Review", "Reject"]
    colors = {"Approve": "#2A9D8F", "Review": "#E9A23B", "Reject": "#D64550"}
    counts = scored["decision"].value_counts().reindex(order)
    bars = plt.bar(order, counts.values, color=[colors[o] for o in order])
    for bar, v in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}\n({v/len(scored):.1%})",
                  ha="center", va="bottom")
    plt.ylabel("Number of applicants")
    plt.title("Approval Recommendation Distribution")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "decision_distribution.png", dpi=150)
    plt.close()

    # ---------------- Default rate by decision (validates the policy) ----------------
    plt.figure(figsize=(7, 6))
    dr = scored.groupby("decision")[config.TARGET].mean().reindex(order)
    bars = plt.bar(order, dr.values, color=[colors[o] for o in order])
    for bar, v in zip(bars, dr.values):
        plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1%}", ha="center", va="bottom")
    plt.ylabel("Actual default rate")
    plt.title("Actual Default Rate by Recommendation (policy validation)")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "default_rate_by_decision.png", dpi=150)
    plt.close()

    print("Portfolio scoring artifacts saved to reports/")


if __name__ == "__main__":
    main()
