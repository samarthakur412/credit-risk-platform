"""
Custom internal credit score.

Converts a model's predicted probability of default (PD) into a
300-900 score using the "points-to-double-the-odds" (PDO) log-odds
transform — the same family of technique used to build real FICO/CIBIL-style
scorecards. This is deliberately NOT just `(1 - PD) * 900`: a linear
rescaling of probability compresses the score range unrealistically at the
low-risk end. The log-odds transform is what gives real bureau scores their
familiar shape, where moving from 730 to 770 means something very different
in default-odds terms than moving from 430 to 470.

    odds_of_good = (1 - PD) / PD
    score = offset + factor * ln(odds_of_good)
    factor = PDO / ln(2)
    offset = BASE_SCORE - factor * ln(BASE_ODDS)
"""
import numpy as np

from src import config

_FACTOR = config.PDO / np.log(2)
_OFFSET = config.BASE_SCORE - _FACTOR * np.log(config.BASE_ODDS)


def pd_to_score(pd_values) -> np.ndarray:
    """Vectorized PD (array-like, values in (0,1)) -> credit score (int)."""
    pd_arr = np.clip(np.asarray(pd_values, dtype=float), 1e-6, 1 - 1e-6)
    odds_of_good = (1 - pd_arr) / pd_arr
    score = _OFFSET + _FACTOR * np.log(odds_of_good)
    score = np.clip(score, config.SCORE_MIN, config.SCORE_MAX)
    return np.round(score).astype(int)


def score_to_pd(score) -> np.ndarray:
    """Inverse transform, mainly useful for testing/documentation."""
    score_arr = np.asarray(score, dtype=float)
    log_odds = (score_arr - _OFFSET) / _FACTOR
    odds_of_good = np.exp(log_odds)
    pd_arr = 1 / (1 + odds_of_good)
    return pd_arr


def score_to_band(score: int) -> str:
    for lo, hi, label in config.RISK_BANDS:
        if lo <= score <= hi:
            return label
    return "Unknown"


def band_color(band: str) -> str:
    return {
        "Very Low Risk": "#2A9D8F",
        "Low Risk": "#8AB17D",
        "Medium Risk": "#E9A23B",
        "High Risk": "#E76F51",
        "Very High Risk": "#D64550",
    }.get(band, "#94A3B8")
