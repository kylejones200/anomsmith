"""Sliding-window adapter for pointwise detectors."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd

from anomsmith.objects.views import LabelView, ScoreView
from anomsmith.primitives.base import BaseDetector, BaseScorer
from anomsmith.primitives.detectors._utils import (
    extract_index_and_values,
    prepare_input_data,
)

logger = logging.getLogger(__name__)


class WindowedDetector(BaseDetector):
    """Run a detector on sliding windows so it sees shape, not just level.

    Each window of ``window_size`` consecutive points becomes one row, with all
    channels flattened, and the wrapped detector scores the rows. Scores are then
    mapped back to one value per point.

    Args:
        detector: Detector or scorer that accepts 2-D arrays. It is cloned, so the
            instance passed in is never fitted.
        window_size: Points per window. One period of the signal is a good default.
        align: Which point a window's score belongs to.
            - 'causal': the last point, so a score uses only past and present values.
              The first ``window_size - 1`` points have no full window. They get the
              median training score and the label 0.
            - 'center': the middle point. This looks ahead half a window, so it suits
              offline analysis only. The ends repeat the nearest score.
        batch_size: Windows scored at a time, which bounds memory on long series.
    """

    def __init__(
        self,
        detector: BaseDetector | BaseScorer,
        window_size: int,
        align: Literal["causal", "center"] = "causal",
        batch_size: int = 50_000,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {window_size}")
        if align not in ("causal", "center"):
            raise ValueError(f"align must be 'causal' or 'center', got {align!r}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.detector = detector
        self.window_size = window_size
        self.align = align
        self.batch_size = batch_size
        self.detector_: BaseDetector | BaseScorer | None = None
        self.warmup_score_: float = 0.0
        super().__init__(
            detector=detector,
            window_size=window_size,
            align=align,
            batch_size=batch_size,
        )
        self._fitted = False

    def _windows(self, values: np.ndarray) -> np.ndarray:
        """Return a read-only view shaped (windows, channels, window_size)."""
        data = prepare_input_data(values)
        if len(data) < self.window_size:
            raise ValueError(
                f"Series has {len(data)} points, fewer than "
                f"window_size={self.window_size}"
            )
        return np.lib.stride_tricks.sliding_window_view(data, self.window_size, axis=0)

    def _run(
        self, fn: Callable[[np.ndarray], np.ndarray], windows: np.ndarray
    ) -> np.ndarray:
        """Apply fn to flattened windows in batches."""
        parts = []
        for start in range(0, len(windows), self.batch_size):
            batch = windows[start : start + self.batch_size]
            parts.append(fn(batch.reshape(len(batch), -1)))
        return np.concatenate(parts)

    def _to_points(self, per_window: np.ndarray, warmup: float) -> np.ndarray:
        """Map one value per window to one value per point."""
        pad = self.window_size - 1
        if self.align == "causal":
            return np.concatenate([np.full(pad, warmup), per_window])
        left = self.window_size // 2
        return np.pad(per_window, (left, pad - left), mode="edge")

    def fit(
        self,
        y: np.ndarray | pd.Series,
        X: np.ndarray | pd.DataFrame | None = None,
    ) -> WindowedDetector:
        """Fit the wrapped detector on windows of the training series.

        Args:
            y: Training series, shape (n,) or (n, channels)
            X: Optional features (if None, uses y)

        Returns:
            Self for method chaining
        """
        windows = self._windows(prepare_input_data(y, X))
        detector = self.detector.clone()
        assert isinstance(detector, BaseDetector | BaseScorer)
        detector.fit(windows.reshape(len(windows), -1))
        self.detector_ = detector
        if self.align == "causal":
            train_scores = self._run(lambda w: detector.score(w).scores, windows)
            self.warmup_score_ = float(np.median(train_scores))
        self._fitted = True
        logger.debug("Fitted WindowedDetector on %d windows", len(windows))
        return self

    def score(self, y: np.ndarray | pd.Series) -> ScoreView:
        """Score each point.

        Args:
            y: Series to score

        Returns:
            ScoreView with one score per point
        """
        self._check_fitted()
        detector = self.detector_
        assert detector is not None
        index, values = extract_index_and_values(y)
        scores = self._run(lambda w: detector.score(w).scores, self._windows(values))
        return ScoreView(
            index=index, scores=self._to_points(scores, self.warmup_score_)
        )

    def predict(self, y: np.ndarray | pd.Series) -> LabelView:
        """Label each point with the wrapped detector's own threshold.

        Args:
            y: Series to detect anomalies in

        Returns:
            LabelView with binary labels (1 = anomaly, 0 = normal)
        """
        self._check_fitted()
        detector = self.detector_
        if not isinstance(detector, BaseDetector):
            raise TypeError(
                f"{type(detector).__name__} is a scorer with no threshold of its own. "
                "Use score() with a ThresholdRule."
            )
        index, values = extract_index_and_values(y)
        labels = self._run(lambda w: detector.predict(w).labels, self._windows(values))
        return LabelView(index=index, labels=self._to_points(labels, 0).astype(int))
