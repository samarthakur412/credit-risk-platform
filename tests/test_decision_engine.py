"""Unit tests for src/decision_engine.py — the policy overlay logic."""
from src.decision_engine import recommend
from src import config


def test_high_score_clean_record_approves():
    d = recommend(credit_score=780, bankruptcy_flag=0, delinquencies_2yrs=0, debt_to_income_ratio=0.25)
    assert d.decision == "Approve"
    assert d.hard_overlay_triggered is False


def test_low_score_rejects():
    d = recommend(credit_score=400, bankruptcy_flag=0, delinquencies_2yrs=0, debt_to_income_ratio=0.3)
    assert d.decision == "Reject"


def test_medium_score_reviews():
    d = recommend(credit_score=600, bankruptcy_flag=0, delinquencies_2yrs=0, debt_to_income_ratio=0.3)
    assert d.decision == "Review"


def test_bankruptcy_overlay_blocks_auto_approval_even_with_good_score():
    """A hard policy rule must be able to override a decent statistical
    score -- this is the core reason the decision engine is a separate
    layer on top of the raw score rather than a single threshold."""
    d = recommend(credit_score=720, bankruptcy_flag=1, delinquencies_2yrs=0, debt_to_income_ratio=0.2)
    assert d.decision != "Approve"
    assert d.hard_overlay_triggered is True
    assert any("bankruptcy" in r.lower() for r in d.overlay_reasons)


def test_bankruptcy_with_poor_score_is_hard_reject_not_review():
    d = recommend(credit_score=400, bankruptcy_flag=1, delinquencies_2yrs=0, debt_to_income_ratio=0.3)
    assert d.decision == "Reject"


def test_excessive_delinquencies_trigger_overlay():
    d = recommend(credit_score=700, bankruptcy_flag=0,
                   delinquencies_2yrs=config.HARD_DECLINE_DELINQUENCY_COUNT, debt_to_income_ratio=0.2)
    assert d.hard_overlay_triggered is True


def test_high_dti_triggers_overlay():
    d = recommend(credit_score=700, bankruptcy_flag=0, delinquencies_2yrs=0,
                   debt_to_income_ratio=config.HARD_DECLINE_DTI + 0.05)
    assert d.hard_overlay_triggered is True


def test_decision_never_outside_allowed_values():
    for score in range(300, 901, 25):
        d = recommend(credit_score=score, bankruptcy_flag=0, delinquencies_2yrs=0, debt_to_income_ratio=0.3)
        assert d.decision in {"Approve", "Review", "Reject"}
