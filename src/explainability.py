"""
Explainability layer built on SHAP (SHapley Additive exPlanations).

Converts raw SHAP values into the human-readable reason-code format credit
officers actually want:

    High debt-to-income ratio        +25%
    Previous missed payments         +18%
    High utilization                 +15%

This is also the same shape of output regulators expect for adverse-action /
right-to-explanation requirements (ECOA in the US, GDPR Art. 22 / UK
equivalents) when a credit application is declined.
"""
import numpy as np
import shap

FEATURE_LABELS = {
    "debt_to_income_ratio": "Debt-to-income ratio",
    "front_end_dti": "Loan payment-to-income ratio",
    "delinquencies_2yrs": "Missed payments (last 2 years)",
    "credit_utilization_pct": "Credit utilization",
    "num_credit_inquiries_6m": "Recent credit inquiries",
    "credit_history_length_years": "Credit history length",
    "employment_length_years": "Employment length",
    "employment_type": "Employment type",
    "monthly_income": "Monthly income",
    "bankruptcy_flag": "Bankruptcy history",
    "public_records": "Public derogatory records",
    "savings_balance": "Savings balance",
    "loan_to_income_ratio": "Loan-to-income ratio",
    "loan_amount": "Loan amount",
    "interest_rate_pct": "Interest rate",
    "estimated_emi": "Estimated EMI",
    "existing_monthly_debt": "Existing monthly debt",
    "age": "Age",
    "residence_years": "Years at current residence",
    "num_open_accounts": "Number of open accounts",
    "num_dependents": "Number of dependents",
    "loan_term_months": "Loan term",
    "home_ownership": "Home ownership",
    "loan_purpose": "Loan purpose",
}


def humanize_feature(feat_name: str) -> str:
    """Map an (possibly one-hot-encoded) engineered feature name to a
    credit-officer-friendly label, e.g. 'loan_purpose_Business' ->
    'Loan purpose (Business)'."""
    if feat_name in FEATURE_LABELS:
        return FEATURE_LABELS[feat_name]
    for base, label in FEATURE_LABELS.items():
        prefix = base + "_"
        if feat_name.startswith(prefix):
            suffix = feat_name[len(prefix):].replace("_", " ")
            return f"{label} ({suffix})"
    return feat_name.replace("_", " ").title()


TREE_MODEL_TYPES = {"xgboost", "lightgbm", "random_forest"}


def build_explainer(model, model_type: str, background=None):
    """Return a fitted SHAP explainer appropriate to the model family.

    Tree ensembles use TreeExplainer (fast, exact). Logistic regression uses
    LinearExplainer (fast, exact for linear models) which needs a background
    sample to estimate the expected feature distribution.
    """
    if model_type in TREE_MODEL_TYPES:
        return shap.TreeExplainer(model)
    elif model_type == "logistic_regression":
        return shap.LinearExplainer(model, background)
    raise ValueError(f"Unsupported model_type: {model_type}")


def _extract_positive_class_values(raw_values, model_type: str) -> np.ndarray:
    """Normalize the many possible SHAP output shapes/types across SHAP
    versions and model families into a plain (n_samples, n_features) array
    of SHAP values for the POSITIVE (default) class."""
    values = raw_values.values if hasattr(raw_values, "values") else raw_values

    if isinstance(values, list):
        # Older SHAP: list of arrays, one per class
        values = values[1] if len(values) > 1 else values[0]

    values = np.asarray(values)

    if values.ndim == 3:
        # (n_samples, n_features, n_classes) -> take positive class
        values = values[:, :, -1]

    return values


def explain_batch(explainer, X_df, model_type: str) -> np.ndarray:
    """SHAP values for the positive (default) class, shape (n, n_features)."""
    raw = explainer(X_df) if model_type in TREE_MODEL_TYPES else explainer.shap_values(X_df)
    return _extract_positive_class_values(raw, model_type)


def explain_applicant(shap_row: np.ndarray, feature_names, top_n: int = 5) -> list[dict]:
    """Turn one applicant's SHAP value vector into ranked, human-readable
    reason codes with an approximate percentage contribution, e.g.:

        {"feature": "Debt-to-income ratio", "direction": "increased",
         "contribution_pct": 25.4, "shap_value": 0.41}
    """
    values = np.asarray(shap_row).flatten()
    total_abs = float(np.sum(np.abs(values))) + 1e-9
    order = np.argsort(-np.abs(values))[:top_n]

    reasons = []
    for idx in order:
        feat = feature_names[idx]
        val = float(values[idx])
        reasons.append({
            "feature": humanize_feature(feat),
            "raw_feature": feat,
            "shap_value": round(val, 4),
            "contribution_pct": round(100.0 * val / total_abs, 1),
            "direction": "increased risk" if val > 0 else "decreased risk",
        })
    return reasons
