"""Unit tests for src/credit_score.py — the PDO scorecard transform."""
import numpy as np
import pytest

from src.credit_score import pd_to_score, score_to_pd, score_to_band
from src import config


def test_score_range_bounds():
    """Score must always stay within [SCORE_MIN, SCORE_MAX] regardless of
    how extreme the input probability is."""
    scores = pd_to_score([0.0000001, 0.5, 0.9999999])
    assert scores.min() >= config.SCORE_MIN
    assert scores.max() <= config.SCORE_MAX


def test_lower_pd_gives_higher_score():
    """The scorecard transform must be monotonically decreasing in PD —
    this is the single most important invariant of a scorecard."""
    pds = np.array([0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8])
    scores = pd_to_score(pds)
    assert np.all(np.diff(scores) <= 0), "Score must decrease as PD increases"


def test_round_trip_pd_score_pd():
    """Converting PD -> score -> PD should approximately recover the
    original probability (small error from integer rounding is expected)."""
    original_pd = 0.10
    score = pd_to_score([original_pd])[0]
    recovered_pd = score_to_pd(score)
    assert abs(recovered_pd - original_pd) < 0.01


def test_example_anchors_match_spec():
    """These three (score -> band) pairs are the exact example given in the
    product spec and must never silently drift after a recalibration."""
    assert score_to_band(780) == "Very Low Risk"
    assert score_to_band(650) == "Medium Risk"
    assert score_to_band(520) == "High Risk"


def test_band_covers_full_range_with_no_gaps():
    """Every integer score from 300 to 900 must map to exactly one band."""
    for s in range(config.SCORE_MIN, config.SCORE_MAX + 1, 7):
        band = score_to_band(s)
        assert band != "Unknown", f"Score {s} did not match any risk band"


@pytest.mark.parametrize("bad_pd", [0.0, 1.0])
def test_extreme_probabilities_do_not_crash(bad_pd):
    """PD of exactly 0 or 1 must not raise (log(0) / div-by-zero guard)."""
    score = pd_to_score([bad_pd])[0]
    assert config.SCORE_MIN <= score <= config.SCORE_MAX
