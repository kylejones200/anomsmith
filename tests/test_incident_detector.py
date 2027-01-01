"""Tests for IncidentDetector and its budget threshold."""

import numpy as np
import pandas as pd
import pytest

from anomsmith import IncidentDetector, PCADetector, WindowedDetector, ZScoreScorer
from anomsmith.primitives.detectors.incident import _runs, budget_threshold


@pytest.mark.parametrize("cooldown", [0, 1, 5])
@pytest.mark.parametrize("allowed", [0, 1, 3, 10])
def test_threshold_is_the_lowest_within_budget(cooldown: int, allowed: int) -> None:
    rng = np.random.default_rng(allowed * 10 + cooldown)
    scores = np.convolve(rng.normal(size=400), np.ones(4), "same")

    def incidents(threshold: float) -> int:
        return len(_runs(scores > threshold, cooldown)[0])

    t = budget_threshold(scores, allowed, cooldown)
    assert incidents(t) <= allowed
    if allowed * np.e * (cooldown + 1) > len(scores):
        return  # the count may peak below this budget, covered separately
    # Admitting the next score down breaks the budget.
    assert incidents(np.nextafter(t, -np.inf)) > allowed


def test_budget_holds_on_new_data_from_the_same_process() -> None:
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(20):
        det = IncidentDetector(ZScoreScorer(), false_alarms=5, per=1000)
        det.fit(rng.normal(size=5000))
        assert det.budget_supported_
        rates.append(len(det.incidents(rng.normal(size=20_000))) / 20)
    assert np.mean(rates) == pytest.approx(5, rel=0.2)


def test_short_training_is_flagged_and_uses_the_maximum() -> None:
    y = np.random.default_rng(1).normal(size=500)
    det = IncidentDetector(ZScoreScorer(), false_alarms=1, per=10_000).fit(y)
    assert not det.budget_supported_
    assert det.threshold_ == det.score(y).scores.max()
    assert len(det.incidents(y)) == 0


def test_hysteresis_and_cooldown_make_one_incident() -> None:
    det = IncidentDetector(ZScoreScorer(), cooldown=2)
    det.fit(np.random.default_rng(2).normal(size=1000))
    hi, lo = det.threshold_, det.release_threshold_
    mid = (hi + lo) / 2
    scores = np.array([0, mid, hi + 1, mid, 0, 0, mid, 0, 0, 0, mid, 0, hi + 1])
    starts, ends = det._spans(scores)
    # Opens at the trigger, rides through two quiet points, closes after three.
    assert starts.tolist() == [2, 12]
    assert ends.tolist() == [6, 12]


def test_time_budget_index_and_predict_agree() -> None:
    index = pd.date_range("2026-01-01", periods=5000, freq="h")
    y = pd.Series(np.random.default_rng(3).normal(size=5000), index=index)
    by_time = IncidentDetector(ZScoreScorer(), false_alarms=2, per="7D").fit(y)
    by_points = IncidentDetector(ZScoreScorer(), false_alarms=2, per=168).fit(y)
    assert by_time.threshold_ == by_points.threshold_

    y.iloc[4000:4010] = 50.0
    row = by_time.incidents(y).nlargest(1, "peak_score").iloc[0]
    assert row["start"] <= index[4000] and row["end"] >= index[4009]
    labels = by_time.predict(y)
    assert labels.labels.sum() == by_time.incidents(y)["n_points"].sum()
    assert labels.index.equals(index)


def test_wraps_windowed_detector_without_fitting_the_original() -> None:
    y = np.sin(np.arange(2000) / 8) + np.random.default_rng(4).normal(0, 0.05, 2000)
    y[1500:1550] = 0.0
    inner = WindowedDetector(PCADetector(n_components=0.99), 50)
    det = IncidentDetector(inner, cooldown=50).fit(y[:1000])
    found = det.incidents(y)
    assert ((found["start"] <= 1550) & (found["end"] >= 1500)).any()
    assert not inner.is_fitted


def test_no_incidents_and_bad_arguments() -> None:
    det = IncidentDetector(ZScoreScorer()).fit(np.random.default_rng(5).normal(size=99))
    assert det.incidents(np.zeros(10)).empty
    assert det.predict(np.zeros(10)).labels.sum() == 0
    with pytest.raises(ValueError, match="DatetimeIndex"):
        IncidentDetector(ZScoreScorer(), per="7D").fit(np.zeros(10))
    for kw in ({"false_alarms": 0}, {"per": 0}, {"cooldown": -1}):
        with pytest.raises(ValueError):
            IncidentDetector(ZScoreScorer(), **kw)  # type: ignore[arg-type]


def test_merging_does_not_collapse_the_threshold() -> None:
    # 30 incidents never fit in 300 points with this cooldown, so the count peaks
    # below the budget and then falls to one incident covering everything.
    scores = np.random.default_rng(6).normal(size=300)
    t = budget_threshold(scores, 30, cooldown=20)
    assert np.mean(scores > t) < 0.25
    assert len(_runs(scores > t, 20)[0]) > 1


def test_budget_too_loose_for_cooldown_is_rejected() -> None:
    y = np.random.default_rng(7).normal(size=2000)
    with pytest.raises(ValueError, match="cooldown"):
        IncidentDetector(ZScoreScorer(), false_alarms=2, per=168, cooldown=50).fit(y)


def test_incident_is_about_as_long_as_the_anomaly() -> None:
    index = pd.date_range("2026-01-01", periods=3000, freq="h")
    noise = np.random.default_rng(0).normal(0, 0.05, 3000)
    y = pd.Series(np.sin(np.arange(3000) / 8) + noise, index=index)
    y.iloc[2500:2550] = 0.0
    inner = WindowedDetector(PCADetector(), 50)
    det = IncidentDetector(inner, false_alarms=1, per="30D", cooldown=50)
    row = det.fit(y[:1500]).incidents(y[1500:]).nlargest(1, "peak_score").iloc[0]
    assert index[2490] <= row["start"] <= index[2550]
    assert row["n_points"] < 250
