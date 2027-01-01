"""Regressions found by running every detector on TSB-AD."""

import numpy as np
import pytest

from anomsmith import (
    ARIMADriftDetector,
    IQRScorer,
    PCADetector,
)


def _sine(n: int = 600, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sin(np.arange(n) / 8) + rng.normal(0, 0.05, n)


class TestPCADetector:
    @pytest.mark.parametrize("method", ["reconstruction", "mahalanobis", "both"])
    def test_single_channel_ranks_a_spike_first(self, method: str) -> None:
        y = _sine()
        y[400] = 10.0
        scores = PCADetector(score_method=method).fit(y[:300]).score(y).scores
        assert np.argmax(scores) == 400

    def test_mahalanobis_with_one_retained_component(self) -> None:
        base = _sine()
        rng = np.random.default_rng(1)
        x = np.column_stack([base, 2 * base + rng.normal(0, 1e-3, len(base))])
        det = PCADetector(n_components=1, score_method="mahalanobis").fit(x[:300])
        assert np.isfinite(det.score(x).scores).all()

    def test_fallback_only_when_no_residual_subspace(self) -> None:
        x = np.random.default_rng(2).normal(size=(300, 3))
        assert PCADetector(n_components=2).fit(x).score_method_ == "reconstruction"
        det = PCADetector(n_components=3).fit(x)
        assert det.score_method_ == "mahalanobis"
        assert det.score_method == "reconstruction"


class TestARIMADriftDetector:
    def test_scores_the_series_it_is_given(self) -> None:
        pytest.importorskip("statsmodels")
        rng = np.random.default_rng(3)
        y = np.cumsum(rng.normal(size=500)) + 1000
        y[400:] += 30
        det = ARIMADriftDetector(order=(1, 1, 1)).fit(y[:300])
        scores = det.score(y).scores
        assert len(scores) == len(y)
        assert np.argmax(scores) == 400
        # A start-up residual of about 1000 must not leak into the scale.
        assert det.residual_std_ == pytest.approx(1.0, abs=0.2)
        assert scores[0] == 0

    def test_length_need_not_match_training(self) -> None:
        pytest.importorskip("statsmodels")
        y = _sine()
        det = ARIMADriftDetector(order=(1, 0, 0)).fit(y[:300])
        assert len(det.score(y[300:350]).scores) == 50


def test_iqr_ranks_inliers_and_keeps_sign() -> None:
    y = np.arange(101, dtype=float)
    scores = IQRScorer().fit(y).score(np.array([50.0, 90.0, 1000.0])).scores
    assert scores[0] < scores[1] < 0 < scores[2]
