"""
Inference service: loads model artifacts once at process startup and serves
scoring + explanation requests. Kept separate from api/main.py so the same
logic can be unit-tested without spinning up FastAPI, and so the Streamlit
dashboard's local fallback can reuse it directly.
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src import config
from src.credit_score import pd_to_score
from src.decision_engine import recommend
from src.explainability import build_explainer, explain_batch, explain_applicant


class InferenceService:
    def __init__(self):
        with open(config.MODELS_DIR / "metadata.json") as f:
            self.metadata = json.load(f)
        self.best_key = self.metadata["best_model"]
        self.feature_names = self.metadata["feature_names"]

        self.preprocessor = joblib.load(config.MODELS_DIR / "preprocessor.pkl")
        # Calibrated model: used for the actual PD served to the business logic.
        self.model = joblib.load(config.MODELS_DIR / f"{self.best_key}.pkl")
        # Raw (uncalibrated) model: used only for SHAP attribution (TreeExplainer
        # needs direct access to tree structure; isotonic calibration is a
        # monotonic transform so relative feature attribution is unaffected).
        raw_path = config.MODELS_DIR / f"{self.best_key}_raw.pkl"
        self.raw_model = joblib.load(raw_path) if raw_path.exists() else self.model

        background = None
        if self.best_key == "logistic_regression":
            bg_df = pd.read_csv(config.RAW_DATA_PATH).sample(n=200, random_state=config.RANDOM_SEED)
            bg_X = bg_df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
            background = pd.DataFrame(self.preprocessor.transform(bg_X), columns=self.feature_names)
        self.explainer = build_explainer(self.raw_model, self.best_key, background=background)

    def _to_frame(self, applicant: dict) -> pd.DataFrame:
        row = {**applicant}
        r = row["interest_rate_pct"] / 1200.0
        n = row["loan_term_months"]
        emi = row["loan_amount"] * r * (1 + r) ** n / ((1 + r) ** n - 1)
        row["estimated_emi"] = emi
        row["front_end_dti"] = min(emi / row["monthly_income"], 3.0)
        row["debt_to_income_ratio"] = min((row["existing_monthly_debt"] + emi) / row["monthly_income"], 3.0)
        row["loan_to_income_ratio"] = min(row["loan_amount"] / (row["monthly_income"] * 12), 20.0)
        return pd.DataFrame([row])

    def predict(self, applicant: dict) -> dict:
        raw_df = self._to_frame(applicant)
        X = raw_df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
        X_t = pd.DataFrame(self.preprocessor.transform(X), columns=self.feature_names)

        pd_value = float(self.model.predict_proba(X_t)[:, 1][0])
        score = int(pd_to_score([pd_value])[0])

        decision = recommend(
            credit_score=score,
            bankruptcy_flag=int(applicant["bankruptcy_flag"]),
            delinquencies_2yrs=int(applicant["delinquencies_2yrs"]),
            debt_to_income_ratio=float(raw_df["debt_to_income_ratio"].iloc[0]),
            probability_of_default=pd_value,
        )

        shap_vals = explain_batch(self.explainer, X_t, self.best_key)
        reasons = explain_applicant(shap_vals[0], self.feature_names, top_n=5)

        return {
            "probability_of_default": round(pd_value, 4),
            "credit_score": score,
            "risk_band": decision.risk_band,
            "decision": decision.decision,
            "hard_overlay_triggered": decision.hard_overlay_triggered,
            "overlay_reasons": decision.overlay_reasons,
            "top_risk_factors": reasons,
            "model_used": config.MODEL_DISPLAY_NAMES[self.best_key],
        }

    def model_info(self) -> dict:
        comp_path = config.REPORTS_DIR / "model_comparison.csv"
        metrics = {}
        if comp_path.exists():
            comp_df = pd.read_csv(comp_path)
            metrics = comp_df.set_index("model").to_dict(orient="index")
        return {
            "best_model": config.MODEL_DISPLAY_NAMES[self.best_key],
            "trained_at": self.metadata["trained_at"],
            "n_train": self.metadata["n_train"],
            "n_test": self.metadata["n_test"],
            "train_default_rate": self.metadata["train_default_rate"],
            "test_default_rate": self.metadata["test_default_rate"],
            "metrics": metrics,
        }
