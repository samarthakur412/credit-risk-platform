"""Pydantic request/response schemas for the Credit Risk Intelligence API."""
from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


class ApplicantFeatures(BaseModel):
    """Everything the model needs for one applicant. Field constraints
    mirror sane underwriting bounds and double as basic input validation."""
    model_config = ConfigDict(extra="forbid")

    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    employment_type: Literal["Salaried", "Self-Employed", "Business Owner", "Contract/Freelance"]
    employment_length_years: float = Field(..., ge=0, le=60)
    monthly_income: float = Field(..., gt=0, description="Monthly income in INR")
    home_ownership: Literal["Rented", "Mortgaged", "Owned"]
    residence_years: float = Field(..., ge=0, le=80)
    num_dependents: int = Field(..., ge=0, le=15)
    credit_history_length_years: float = Field(..., ge=0, le=60)
    num_open_accounts: int = Field(..., ge=0, le=50)
    num_credit_inquiries_6m: int = Field(..., ge=0, le=50)
    delinquencies_2yrs: int = Field(..., ge=0, le=50)
    public_records: int = Field(..., ge=0, le=20)
    bankruptcy_flag: Literal[0, 1]
    credit_utilization_pct: float = Field(..., ge=0, le=100)
    savings_balance: float = Field(..., ge=0)
    loan_purpose: Literal["Debt Consolidation", "Home Improvement", "Vehicle", "Education",
                           "Medical", "Wedding", "Business", "Personal/Other"]
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in INR")
    loan_term_months: int = Field(..., gt=0, le=360)
    interest_rate_pct: float = Field(..., gt=0, le=60)
    existing_monthly_debt: float = Field(..., ge=0)

    class ExampleConfig:
        json_schema_extra = {
            "example": {
                "age": 34, "employment_type": "Salaried", "employment_length_years": 6.5,
                "monthly_income": 65000, "home_ownership": "Rented", "residence_years": 3.0,
                "num_dependents": 1, "credit_history_length_years": 7.0, "num_open_accounts": 4,
                "num_credit_inquiries_6m": 1, "delinquencies_2yrs": 0, "public_records": 0,
                "bankruptcy_flag": 0, "credit_utilization_pct": 35.0, "savings_balance": 120000,
                "loan_purpose": "Debt Consolidation", "loan_amount": 800000, "loan_term_months": 36,
                "interest_rate_pct": 13.5, "existing_monthly_debt": 8000,
            }
        }


class ReasonCode(BaseModel):
    feature: str
    direction: str
    contribution_pct: float
    shap_value: float


class PredictionResponse(BaseModel):
    probability_of_default: float
    credit_score: int
    risk_band: str
    decision: Literal["Approve", "Review", "Reject"]
    hard_overlay_triggered: bool
    overlay_reasons: list[str]
    top_risk_factors: list[ReasonCode]
    model_used: str


class BatchPredictionRequest(BaseModel):
    applicants: list[ApplicantFeatures] = Field(..., max_length=500)


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]
    count: int


class ModelInfoResponse(BaseModel):
    best_model: str
    trained_at: str
    n_train: int
    n_test: int
    train_default_rate: float
    test_default_rate: float
    metrics: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
