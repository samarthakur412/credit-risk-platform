"""
Central configuration for the Enterprise Loan Default & Credit Risk
Intelligence Platform.

Every path, feature list, and business-rule constant used across data
generation, training, the API, and the dashboard is defined here once, so
there is a single source of truth between the offline training pipeline and
the online serving layer (a common source of train/serve skew bugs in real
ML systems).
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH = DATA_RAW_DIR / "loan_applications.csv"

# --------------------------------------------------------------------------
# Reproducibility / sampling
# --------------------------------------------------------------------------
RANDOM_SEED = 42
N_SAMPLES = 42_000
TEST_SIZE = 0.20

# --------------------------------------------------------------------------
# Feature schema
# --------------------------------------------------------------------------
# NOTE ON RESPONSIBLE AI: gender, marital status, religion, caste and other
# protected/demographic attributes are intentionally NOT collected or used
# anywhere in this project. This mirrors fair-lending expectations such as
# the UK Equality Act 2010 / FCA Consumer Duty, the US ECOA, and the RBI's
# Fair Practices Code for lenders in India. Every feature below is a
# financial-behaviour or affordability signal a credit officer could
# legitimately use.
NUMERIC_FEATURES = [
    "age",
    "employment_length_years",
    "monthly_income",
    "residence_years",
    "num_dependents",
    "credit_history_length_years",
    "num_open_accounts",
    "num_credit_inquiries_6m",
    "delinquencies_2yrs",
    "public_records",
    "bankruptcy_flag",
    "credit_utilization_pct",
    "savings_balance",
    "loan_amount",
    "loan_term_months",
    "interest_rate_pct",
    "existing_monthly_debt",
    "estimated_emi",
    "front_end_dti",
    "debt_to_income_ratio",
    "loan_to_income_ratio",
]
CATEGORICAL_FEATURES = ["employment_type", "home_ownership", "loan_purpose"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "default"
ID_COL = "applicant_id"

MODEL_KEYS = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}

# --------------------------------------------------------------------------
# Credit score scaling (industry-standard "points-to-double-the-odds"
# scorecard transform, the same method behind FICO/CIBIL-style scores).
# score = offset + factor * ln(odds_of_good)
#
# Anchor calibrated against the ACTUAL fitted model's PD distribution on this
# portfolio (median applicant PD ~8.5%, so BASE_SCORE sits near the middle
# of the population rather than an arbitrary generic anchor -- anchoring a
# scorecard to a population it wasn't built for is a classic real-world bug:
# it silently collapses the approve rate toward zero even though the model
# itself is fine). See reports/calibration_report.json for the fitted values.
# --------------------------------------------------------------------------
SCORE_MIN = 300
SCORE_MAX = 900
BASE_SCORE = 650      # anchor score, near the population median applicant
BASE_ODDS = 11         # good:bad odds at the anchor score (~8.3% PD)
PDO = 45                # points to double the odds

# Risk bands (loosely modeled on common Indian bureau conventions, e.g. CIBIL)
RISK_BANDS = [
    (750, SCORE_MAX, "Very Low Risk"),   # ~< 2% PD
    (670, 749, "Low Risk"),               # ~2-6% PD
    (565, 669, "Medium Risk"),            # ~6-25% PD
    (450, 564, "High Risk"),              # ~25-66% PD
    (SCORE_MIN, 449, "Very High Risk"),  # ~> 66% PD
]

# --------------------------------------------------------------------------
# Decision engine thresholds (policy overlay on top of the statistical score)
# Approve = Very Low + Low risk bands. Review = Medium risk band.
# Reject = High + Very High risk bands (or any hard policy overlay).
# --------------------------------------------------------------------------
APPROVE_SCORE_THRESHOLD = 670
REVIEW_SCORE_THRESHOLD = 565
HARD_DECLINE_BANKRUPTCY = True
HARD_DECLINE_DELINQUENCY_COUNT = 4
HARD_DECLINE_DTI = 0.75

CURRENCY_SYMBOL = "\u20b9"  # INR
