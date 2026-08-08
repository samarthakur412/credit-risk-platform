"""
Enterprise Loan Default & Credit Risk Intelligence Platform — Dashboard.

Run locally:
    streamlit run dashboard/app.py

The "What-If Simulator" tab calls the FastAPI service (api/main.py) if it's
reachable at CREDIT_API_URL, and falls back to loading the model directly
in-process otherwise, so the dashboard still works stand-alone.
"""
import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

from src import config
from src.credit_score import score_to_band, band_color

API_URL = os.environ.get("CREDIT_API_URL", "http://localhost:8000")
FIG_DIR = config.FIGURES_DIR
REPORTS_DIR = config.REPORTS_DIR

st.set_page_config(
    page_title="Credit Risk Intelligence Platform",
    page_icon="\U0001F3E6",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling — enterprise banking palette (navy / teal), Sora + Inter type
# --------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Sora', sans-serif !important; color: #14213D; letter-spacing: -0.01em; }
.stApp { background-color: #F8F9FB; }

.kpi-card {
    background: #FFFFFF; border: 1px solid #E2E5EB; border-radius: 12px;
    padding: 18px 20px; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
}
.kpi-label { font-size: 12.5px; font-weight: 600; color: #6B7280; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-family: 'IBM Plex Mono', monospace; font-size: 28px; font-weight: 600; color: #14213D; margin-top: 4px; }
.kpi-sub { font-size: 12.5px; color: #8A93A3; margin-top: 2px; }

.band-pill {
    display: inline-block; padding: 5px 14px; border-radius: 999px;
    font-weight: 600; font-size: 14px; color: white;
}
.decision-banner {
    border-radius: 12px; padding: 20px 24px; color: white; font-family: 'Sora', sans-serif;
}
.reason-row {
    display: flex; justify-content: space-between; padding: 9px 0;
    border-bottom: 1px solid #EDEFF3; font-size: 14.5px;
}
section[data-testid="stSidebar"] { background-color: #14213D; }
section[data-testid="stSidebar"] * { color: #E5E9F0 !important; }
</style>
""", unsafe_allow_html=True)

DECISION_COLORS = {"Approve": "#2A9D8F", "Review": "#E9A23B", "Reject": "#D64550"}


# --------------------------------------------------------------------------
# Cached data loaders
# --------------------------------------------------------------------------
@st.cache_data
def load_json(path):
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


@st.cache_data
def load_csv(path):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


@st.cache_resource
def get_local_inference_service():
    """Fallback used only if the FastAPI service isn't reachable."""
    from api.inference import InferenceService
    return InferenceService()


def call_predict(payload: dict) -> dict | None:
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=3)
        if r.status_code == 200:
            return r.json()
        st.error(f"API returned {r.status_code}: {r.text}")
        return None
    except requests.exceptions.RequestException:
        service = get_local_inference_service()
        return service.predict(payload)


portfolio_summary = load_json(REPORTS_DIR / "portfolio_summary.json")
model_comparison = load_csv(REPORTS_DIR / "model_comparison.csv")
iv_table = load_csv(REPORTS_DIR / "iv_table.csv")
scored_sample = load_csv(REPORTS_DIR / "scored_portfolio.csv")
calibration_report = load_json(REPORTS_DIR / "calibration_report.json")
metadata = load_json(config.MODELS_DIR / "metadata.json")

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### \U0001F3E6 Credit Risk Intelligence")
    st.caption("Enterprise Loan Default & Credit Risk Platform")
    st.markdown("---")
    page = st.radio("Navigate", [
        "\U0001F4CA Portfolio Overview",
        "\U0001F9EA Model Performance",
        "\U0001F50E Explainability (SHAP)",
        "\U0001F5FA\uFE0F Risk Heatmap",
        "\U0001F3AF What-If Simulator",
    ], label_visibility="collapsed")
    st.markdown("---")
    if metadata:
        st.caption(f"**Deployed model:** {config.MODEL_DISPLAY_NAMES.get(metadata.get('best_model'), '—')}")
        st.caption(f"**Trained:** {metadata.get('trained_at', '—')}")
    try:
        alive = requests.get(f"{API_URL}/health", timeout=1.5).status_code == 200
    except Exception:
        alive = False
    st.caption("\U0001F7E2 API connected" if alive else "\U0001F7E1 API offline — local fallback active")


def kpi_card(label, value, sub=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


# ==========================================================================
# PAGE: Portfolio Overview
# ==========================================================================
if page.endswith("Portfolio Overview"):
    st.title("Portfolio Overview")
    st.caption("Snapshot of the applicant book scored by the deployed model.")

    if portfolio_summary:
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kpi_card("Total Applicants", f"{portfolio_summary['total_applicants']:,}")
        with c2:
            kpi_card("Total Loan Volume", f"{config.CURRENCY_SYMBOL}{portfolio_summary['total_loan_volume']/1e7:.1f} Cr")
        with c3:
            kpi_card("Actual Default Rate", f"{portfolio_summary['actual_default_rate']:.1%}")
        with c4:
            kpi_card("Avg Credit Score", f"{portfolio_summary['avg_credit_score']:.0f}")
        with c5:
            kpi_card("Approval Rate", f"{portfolio_summary['approval_rate']:.1%}")

        st.markdown("#### Approval Recommendation Mix")
        c1, c2, c3 = st.columns(3)
        dc = portfolio_summary["decision_counts"]
        drd = portfolio_summary["default_rate_by_decision"]
        for col, key in zip([c1, c2, c3], ["Approve", "Review", "Reject"]):
            with col:
                st.markdown(f"""
                <div class="decision-banner" style="background:{DECISION_COLORS[key]};">
                    <div style="font-size:13px; opacity:0.9; text-transform:uppercase; letter-spacing:0.05em;">{key}</div>
                    <div style="font-size:30px; font-weight:700;">{dc.get(key,0):,}</div>
                    <div style="font-size:13px; opacity:0.9;">{dc.get(key,0)/portfolio_summary['total_applicants']:.1%} of book &middot; {drd.get(key,0):.1%} actual default rate</div>
                </div>""", unsafe_allow_html=True)
        st.caption("Actual default rate climbing monotonically from Approve → Review → Reject is the key sanity "
                   "check that the score + policy engine is doing its job.")
    else:
        st.warning("Run `python -m src.generate_scoring_report` to populate portfolio statistics.")

    st.markdown("#### ")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Loan Outcome Distribution**")
        if (FIG_DIR / "default_distribution.png").exists():
            st.image(str(FIG_DIR / "default_distribution.png"), width='stretch')
    with c2:
        st.markdown("**Internal Credit Score Distribution**")
        if (FIG_DIR / "credit_score_distribution.png").exists():
            st.image(str(FIG_DIR / "credit_score_distribution.png"), width='stretch')

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Approval Recommendation Distribution**")
        if (FIG_DIR / "decision_distribution.png").exists():
            st.image(str(FIG_DIR / "decision_distribution.png"), width='stretch')
    with c2:
        st.markdown("**Default Rate by Recommendation (policy validation)**")
        if (FIG_DIR / "default_rate_by_decision.png").exists():
            st.image(str(FIG_DIR / "default_rate_by_decision.png"), width='stretch')

    st.markdown("**What drives default in this portfolio?**")
    if (FIG_DIR / "default_rate_drivers.png").exists():
        st.image(str(FIG_DIR / "default_rate_drivers.png"), width='stretch')


# ==========================================================================
# PAGE: Model Performance
# ==========================================================================
elif page.endswith("Model Performance"):
    st.title("Model Performance")
    st.caption("Four algorithms trained and compared on discrimination AND calibration.")

    if not model_comparison.empty:
        st.markdown("#### Model Comparison")
        display_df = model_comparison.copy()
        display_df.columns = [c.replace("_", " ").title() for c in display_df.columns]
        st.dataframe(display_df.set_index("Model").style.highlight_max(
            subset=["Auc Roc", "Gini", "Ks Statistic"], color="#D1F2EB"
        ).format(precision=4), width='stretch')
        st.caption("**AUC-ROC / Gini / KS** measure discrimination — can the model rank risky vs. safe "
                   "applicants correctly? **Brier score** measures calibration — are the probabilities "
                   "themselves trustworthy? A model can win on one and lose on the other.")

    if calibration_report:
        st.markdown("#### Why Calibration Matters")
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Mean Predicted PD (before calibration)", f"{calibration_report['mean_predicted_pd_before']:.1%}",
                      f"True base rate: {calibration_report['true_base_rate']:.1%}")
        with c2:
            kpi_card("Mean Predicted PD (after calibration)", f"{calibration_report['mean_predicted_pd_after']:.1%}",
                      "Isotonic regression, rank-preserving")
        with c3:
            kpi_card("Brier Score Improvement", f"{calibration_report['brier_before']:.4f} \u2192 {calibration_report['brier_after']:.4f}",
                      f"AUC unchanged: {calibration_report['auc_before']} \u2192 {calibration_report['auc_after']}")
        st.caption("Class-weighting to handle the ~19% default rate fixes ranking but skews the raw "
                   "probabilities. We recalibrate with isotonic regression before converting to a credit "
                   "score — critical for anything that consumes the probability value directly (the "
                   "scorecard, decision thresholds, or IFRS 9 / CECL-style expected-loss provisioning).")

    st.markdown("#### ")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**ROC Curve**")
        if (FIG_DIR / "roc_curve_comparison.png").exists():
            st.image(str(FIG_DIR / "roc_curve_comparison.png"), width='stretch')
    with c2:
        st.markdown("**Precision-Recall Curve**")
        if (FIG_DIR / "pr_curve_comparison.png").exists():
            st.image(str(FIG_DIR / "pr_curve_comparison.png"), width='stretch')

    c1, c2 = st.columns(2)
    with c1:
        best_key = metadata.get("best_model", "xgboost")
        st.markdown(f"**Confusion Matrix — {config.MODEL_DISPLAY_NAMES.get(best_key)}**")
        cm_path = FIG_DIR / f"confusion_matrix_{best_key}.png"
        if cm_path.exists():
            st.image(str(cm_path), width='stretch')
    with c2:
        st.markdown("**Calibration Curve (Reliability Diagram)**")
        if (FIG_DIR / "calibration_curve.png").exists():
            st.image(str(FIG_DIR / "calibration_curve.png"), width='stretch')

    st.markdown("**KS Chart (Gains Table)** — the classic bank risk-team validation chart")
    if (FIG_DIR / "ks_chart.png").exists():
        st.image(str(FIG_DIR / "ks_chart.png"), width='stretch')

    if not iv_table.empty:
        with st.expander("Information Value (IV) — feature screening table"):
            st.dataframe(iv_table, width='stretch', hide_index=True)
            st.caption("IV < 0.02 not useful · 0.02-0.1 weak · 0.1-0.3 medium · 0.3-0.5 strong · "
                       "> 0.5 suspiciously strong (worth checking, though here it reflects genuinely "
                       "strong engineered signal rather than leakage — see README).")


# ==========================================================================
# PAGE: Explainability (SHAP)
# ==========================================================================
elif page.endswith("Explainability (SHAP)"):
    st.title("Explainable AI (SHAP)")
    st.caption("Global and local explanations for the deployed model — why the model thinks what it thinks.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**SHAP Summary (every test applicant, every feature)**")
        if (FIG_DIR / "shap_summary.png").exists():
            st.image(str(FIG_DIR / "shap_summary.png"), width='stretch')
    with c2:
        st.markdown("**Global Feature Impact (mean |SHAP|)**")
        if (FIG_DIR / "shap_bar.png").exists():
            st.image(str(FIG_DIR / "shap_bar.png"), width='stretch')

    st.markdown("**Model Feature Importance (native)**")
    if (FIG_DIR / "feature_importance.png").exists():
        st.image(str(FIG_DIR / "feature_importance.png"), width='stretch')

    sample_expl = load_json(REPORTS_DIR / "sample_explanations.json")
    if sample_expl:
        st.markdown("#### Worked examples: from SHAP values to plain-English reason codes")
        cols = st.columns(3)
        labels = {"low_risk": "Lowest-risk applicant", "median_risk": "Median applicant", "high_risk": "Highest-risk applicant"}
        for col, key in zip(cols, ["low_risk", "median_risk", "high_risk"]):
            ex = sample_expl[key]
            with col:
                band_c = band_color(ex["risk_band"])
                rows_html = "".join([
                    f'<div class="reason-row"><span>{r["feature"]}</span>'
                    f'<span style="color:{"#D64550" if r["shap_value"]>0 else "#2A9D8F"}; font-family:IBM Plex Mono, monospace;">'
                    f'{"+" if r["shap_value"]>0 else ""}{r["contribution_pct"]}%</span></div>'
                    for r in ex["top_reasons"]
                ])
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">{labels[key]}</div>
                    <div class="kpi-value">{ex['credit_score']}</div>
                    <span class="band-pill" style="background:{band_c};">{ex['risk_band']}</span>
                    <span class="band-pill" style="background:{DECISION_COLORS[ex['decision']]}; margin-left:6px;">{ex['decision']}</span>
                    <div style="margin-top:12px;">{rows_html}</div>
                </div>""", unsafe_allow_html=True)


# ==========================================================================
# PAGE: Risk Heatmap
# ==========================================================================
elif page.endswith("Risk Heatmap"):
    st.title("Portfolio Risk Heatmap")
    st.caption("Where does default risk concentrate across the book?")

    if (FIG_DIR / "risk_heatmap.png").exists():
        st.image(str(FIG_DIR / "risk_heatmap.png"), width='stretch')
    st.caption("Default rate climbs from the low single digits (low DTI, low utilization) to well over "
               "half the book (both maxed out) — the compounding effect is exactly what the XGBoost "
               "interaction terms pick up that a plain additive scorecard would under-weight.")

    st.markdown("#### ")
    if (FIG_DIR / "correlation_heatmap.png").exists():
        st.markdown("**Feature Correlation Heatmap**")
        st.image(str(FIG_DIR / "correlation_heatmap.png"), width='stretch')


# ==========================================================================
# PAGE: What-If Simulator
# ==========================================================================
elif page.endswith("What-If Simulator"):
    st.title("What-If Simulator")
    st.caption("Adjust an applicant's profile and see the risk assessment update in real time. "
               "This calls the same `/predict` endpoint a live underwriting system would use.")

    if not scored_sample.empty and st.button("\U0001F3B2 Load a random applicant from the portfolio"):
        row = scored_sample.sample(1).iloc[0]
        for k in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES:
            if k in row:
                st.session_state[f"sim_{k}"] = row[k]

    def sv(key, default):
        return st.session_state.get(f"sim_{key}", default)

    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("##### Applicant profile")
        t1, t2, t3 = st.tabs(["Income & Employment", "Credit Profile", "Loan Details"])
        with t1:
            monthly_income = st.slider(f"Monthly income ({config.CURRENCY_SYMBOL})", 12000, 300000,
                                        int(sv("monthly_income", 45000)), step=1000)
            employment_type = st.selectbox("Employment type",
                ["Salaried", "Self-Employed", "Business Owner", "Contract/Freelance"],
                index=["Salaried", "Self-Employed", "Business Owner", "Contract/Freelance"].index(sv("employment_type", "Salaried")))
            employment_length_years = st.slider("Employment length (years)", 0.0, 40.0, float(sv("employment_length_years", 4.0)), 0.5)
            age = st.slider("Age", 21, 70, int(sv("age", 31)))
            home_ownership = st.selectbox("Home ownership", ["Rented", "Mortgaged", "Owned"],
                index=["Rented", "Mortgaged", "Owned"].index(sv("home_ownership", "Rented")))
            residence_years = st.slider("Years at current residence", 0.0, 30.0, float(sv("residence_years", 2.0)), 0.5)
            num_dependents = st.slider("Number of dependents", 0, 6, int(sv("num_dependents", 1)))

        with t2:
            credit_history_length_years = st.slider("Credit history length (years)", 0.0, 35.0, float(sv("credit_history_length_years", 6.0)), 0.5)
            credit_utilization_pct = st.slider("Credit utilization (%)", 0.0, 100.0, float(sv("credit_utilization_pct", 40.0)), 1.0)
            delinquencies_2yrs = st.slider("Missed payments (last 2 years)", 0, 10, int(sv("delinquencies_2yrs", 0)))
            num_credit_inquiries_6m = st.slider("Credit inquiries (last 6 months)", 0, 10, int(sv("num_credit_inquiries_6m", 1)))
            num_open_accounts = st.slider("Number of open accounts", 0, 20, int(sv("num_open_accounts", 4)))
            public_records = st.slider("Public derogatory records", 0, 4, int(sv("public_records", 0)))
            bankruptcy_flag = st.checkbox("Active bankruptcy on file", bool(sv("bankruptcy_flag", 0)))
            savings_balance = st.number_input(f"Savings balance ({config.CURRENCY_SYMBOL})", 0, 5_000_000, int(sv("savings_balance", 60000)), step=5000)

        with t3:
            loan_purpose = st.selectbox("Loan purpose",
                ["Debt Consolidation", "Home Improvement", "Vehicle", "Education", "Medical", "Wedding", "Business", "Personal/Other"],
                index=["Debt Consolidation", "Home Improvement", "Vehicle", "Education", "Medical", "Wedding", "Business", "Personal/Other"].index(sv("loan_purpose", "Debt Consolidation")))
            loan_amount = st.slider(f"Loan amount ({config.CURRENCY_SYMBOL})", 50000, 4000000, int(sv("loan_amount", 500000)), step=10000,
                                     format="%d")
            loan_term_months = st.select_slider("Loan term (months)", [12, 24, 36, 48, 60, 84, 120], value=int(sv("loan_term_months", 36)))
            interest_rate_pct = st.slider("Interest rate (%)", 8.0, 26.0, float(sv("interest_rate_pct", 13.0)), 0.25)
            existing_monthly_debt = st.number_input(f"Existing monthly debt ({config.CURRENCY_SYMBOL})", 0, 200000, int(sv("existing_monthly_debt", 5000)), step=500)

    payload = {
        "age": age, "employment_type": employment_type, "employment_length_years": employment_length_years,
        "monthly_income": float(monthly_income), "home_ownership": home_ownership, "residence_years": residence_years,
        "num_dependents": num_dependents, "credit_history_length_years": credit_history_length_years,
        "num_open_accounts": num_open_accounts, "num_credit_inquiries_6m": num_credit_inquiries_6m,
        "delinquencies_2yrs": delinquencies_2yrs, "public_records": public_records,
        "bankruptcy_flag": 1 if bankruptcy_flag else 0, "credit_utilization_pct": credit_utilization_pct,
        "savings_balance": float(savings_balance), "loan_purpose": loan_purpose, "loan_amount": float(loan_amount),
        "loan_term_months": loan_term_months, "interest_rate_pct": interest_rate_pct,
        "existing_monthly_debt": float(existing_monthly_debt),
    }

    with right:
        st.markdown("##### Live assessment")
        result = call_predict(payload)
        if result:
            pd_val = result["probability_of_default"]
            score = result["credit_score"]
            band = result["risk_band"]
            decision = result["decision"]

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                number={"font": {"size": 40, "family": "IBM Plex Mono"}},
                gauge={
                    "axis": {"range": [300, 900], "tickwidth": 1},
                    "bar": {"color": band_color(band), "thickness": 0.3},
                    "steps": [
                        {"range": [300, 449], "color": "#FBE4E6"},
                        {"range": [449, 564], "color": "#FCEBD9"},
                        {"range": [564, 669], "color": "#FDF3D9"},
                        {"range": [669, 749], "color": "#E7F3E3"},
                        {"range": [749, 900], "color": "#D9F0EC"},
                    ],
                },
                title={"text": f"Credit Score &nbsp;\u00b7&nbsp; {band}", "font": {"size": 15}},
            ))
            fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig, width='stretch')

            st.markdown(f"""
            <div class="decision-banner" style="background:{DECISION_COLORS[decision]}; text-align:center;">
                <div style="font-size:13px; opacity:0.9; text-transform:uppercase; letter-spacing:0.08em;">Recommendation</div>
                <div style="font-size:32px; font-weight:700;">{decision}</div>
                <div style="font-size:14px; opacity:0.95;">Probability of default: {pd_val:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

            if result.get("hard_overlay_triggered"):
                st.warning("**Policy overlay triggered:** " + "; ".join(result["overlay_reasons"]))

            st.markdown("###### Top risk factors (SHAP)")
            for r in result["top_risk_factors"]:
                color = "#D64550" if r["shap_value"] > 0 else "#2A9D8F"
                sign = "+" if r["shap_value"] > 0 else ""
                st.markdown(f"""
                <div class="reason-row"><span>{r['feature']}</span>
                <span style="color:{color}; font-family:'IBM Plex Mono', monospace; font-weight:600;">{sign}{r['contribution_pct']}%</span></div>
                """, unsafe_allow_html=True)

            st.caption(f"Model used: **{result['model_used']}**")
        else:
            st.error("Could not score this applicant.")
