"""
Approval recommendation engine.

Turns a credit score into an Approve / Review / Reject recommendation.
This is deliberately a *policy overlay* on top of the statistical score,
not just a threshold on the score alone — real bank scorecards are almost
always wrapped in judgmental override rules (e.g. an active bankruptcy
forces manual review even if the statistical score is otherwise decent).
Encoding that separation (statistical score vs. policy rule) is standard
model-risk-management practice and is exactly what UK PRA SS1/23 / US
SR 11-7 model governance frameworks expect to see documented.
"""
from dataclasses import dataclass, field

from src import config
from src.credit_score import score_to_band


@dataclass
class Decision:
    credit_score: int
    risk_band: str
    decision: str  # "Approve" | "Review" | "Reject"
    hard_overlay_triggered: bool
    overlay_reasons: list = field(default_factory=list)
    probability_of_default: float = None


def evaluate_overlays(bankruptcy_flag: int, delinquencies_2yrs: int, debt_to_income_ratio: float) -> list[str]:
    reasons = []
    if config.HARD_DECLINE_BANKRUPTCY and bankruptcy_flag:
        reasons.append("Active bankruptcy record on file")
    if delinquencies_2yrs >= config.HARD_DECLINE_DELINQUENCY_COUNT:
        reasons.append(f"{delinquencies_2yrs} missed payments in the last 2 years (policy limit: "
                        f"{config.HARD_DECLINE_DELINQUENCY_COUNT})")
    if debt_to_income_ratio is not None and debt_to_income_ratio >= config.HARD_DECLINE_DTI:
        reasons.append(f"Debt-to-income ratio of {debt_to_income_ratio:.0%} exceeds policy limit of "
                        f"{config.HARD_DECLINE_DTI:.0%}")
    return reasons


def recommend(credit_score: int, bankruptcy_flag: int = 0, delinquencies_2yrs: int = 0,
              debt_to_income_ratio: float = None, probability_of_default: float = None) -> Decision:
    band = score_to_band(credit_score)
    overlay_reasons = evaluate_overlays(bankruptcy_flag, delinquencies_2yrs, debt_to_income_ratio)
    hard_overlay = len(overlay_reasons) > 0

    if hard_overlay and credit_score < config.APPROVE_SCORE_THRESHOLD:
        decision = "Reject"
    elif hard_overlay:
        # Score alone looks fine, but a hard policy rule fired -> human review, not auto-reject
        decision = "Review"
    elif credit_score >= config.APPROVE_SCORE_THRESHOLD:
        decision = "Approve"
    elif credit_score >= config.REVIEW_SCORE_THRESHOLD:
        decision = "Review"
    else:
        decision = "Reject"

    return Decision(
        credit_score=int(credit_score),
        risk_band=band,
        decision=decision,
        hard_overlay_triggered=hard_overlay,
        overlay_reasons=overlay_reasons,
        probability_of_default=probability_of_default,
    )
