"""Regressions found by running every detector on TSB-AD."""

import numpy as np
import pandas as pd
import pytest

from anomsmith import (
    ARIMADriftDetector,
    IQRScorer,
    IsolationForestDetector,
    PCADetector,
    WindowedDetector,
    ZScoreScorer,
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


class TestWindowedDetector:
    def test_finds_shape_anomaly_that_pointwise_misses(self) -> None:
        y = _sine(1000)
        y[700:750] = 0.0  # inside the normal range, wrong shape
        mask = np.zeros(1000, bool)
        mask[700:750] = True
        det = WindowedDetector(PCADetector(n_components=0.99), 50).fit(y[:500])
        windowed = det.score(y).scores
        pointwise = ZScoreScorer().fit(y[:500]).score(y).scores
        assert windowed[mask].mean() > 5 * windowed[~mask].mean()
        assert pointwise[mask].mean() < pointwise[~mask].mean()

    @pytest.mark.parametrize("channels", [1, 3])
    def test_causal_scores_ignore_the_future(self, channels: int) -> None:
        x = np.random.default_rng(4).normal(size=(400, channels))
        det = WindowedDetector(IsolationForestDetector(random_state=0, n_jobs=1), 20)
        det.fit(x[:200])
        full, early = det.score(x).scores, det.score(x[:300]).scores
        np.testing.assert_allclose(full[:300], early)

    def test_center_alignment(self) -> None:
        y = np.zeros(101)
        y[50] = 1.0
        det = WindowedDetector(ZScoreScorer(), 11, align="center").fit(np.zeros(50))
        hit = np.flatnonzero(det.score(y).scores)
        assert (hit[0], hit[-1]) == (45, 55)

    @pytest.mark.parametrize("align", ["causal", "center"])
    @pytest.mark.parametrize("window", [1, 2, 7])
    def test_index_length_and_batching(self, align: str, window: int) -> None:
        y = pd.Series(_sine(300), index=pd.date_range("2026-01-01", periods=300))
        kw = {"window_size": window, "align": align}
        base = PCADetector(score_method="mahalanobis")
        a = WindowedDetector(base, **kw).fit(y)
        b = WindowedDetector(base, batch_size=17, **kw).fit(y)
        view = a.score(y)
        assert view.index.equals(y.index)
        np.testing.assert_allclose(view.scores, b.score(y).scores)
        assert len(a.predict(y).labels) == 300
        assert not base.is_fitted

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="fewer than"):
            WindowedDetector(ZScoreScorer(), 50).fit(np.zeros(10))
        with pytest.raises(TypeError, match="no threshold"):
            WindowedDetector(ZScoreScorer(), 5).fit(_sine()).predict(_sine())
        with pytest.raises(ValueError, match="align"):
            WindowedDetector(ZScoreScorer(), 5, align="left")  # type: ignore[arg-type]
