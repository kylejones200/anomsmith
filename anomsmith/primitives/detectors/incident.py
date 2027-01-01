"""Incident detection with a false-alarm budget."""

from __future__ import annotations

import bisect
import logging

import numpy as np
import pandas as pd

from anomsmith.objects.views import LabelView, ScoreView
from anomsmith.primitives.base import BaseDetector, BaseScorer
from anomsmith.primitives.detectors._utils import extract_index_and_values

logger = logging.getLogger(__name__)


def _runs(mask: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive starts and ends of True runs, joining runs up to gap points apart."""
    hits = np.flatnonzero(mask)
    if len(hits) == 0:
        return hits, hits
    breaks = np.flatnonzero(np.diff(hits) > gap + 1)
    return hits[np.r_[0, breaks + 1]], hits[np.r_[breaks, len(hits) - 1]]


def _splits(a: int | None, b: int | None, reach: int) -> int:
    """1 when two neighbouring hits belong to different incidents, else 0."""
    return int(a is not None and b is not None and b - a > reach)


def budget_threshold(scores: np.ndarray, max_incidents: int, cooldown: int) -> float:
    """Lowest threshold that keeps ``scores > threshold`` within max_incidents.

    Points are admitted from the highest score down. Hits no more than ``cooldown``
    points apart count as one incident. Lowering the threshold first adds incidents
    and then merges them, so a count within budget can also mean one endless incident.
    If the count never exceeds the budget, the search stops where it peaked.

    Args:
        scores: Scores on data taken to be normal
        max_incidents: Incidents allowed on those scores
        cooldown: Quiet points allowed inside one incident

    Returns:
        Threshold to use with a strict comparison
    """
    admitted: list[int] = []
    reach = cooldown + 1
    order = np.argsort(-scores, kind="stable")
    gaps = 0
    most, most_at = -1, 0
    for rank, i in enumerate(order):
        at = bisect.bisect(admitted, int(i))
        left = admitted[at - 1] if at > 0 else None
        right = admitted[at] if at < len(admitted) else None
        # Adding a point splits one gap into two. Each gap too long to bridge
        # separates two incidents.
        gaps += _splits(left, int(i), reach) + _splits(int(i), right, reach)
        gaps -= _splits(left, right, reach)
        if gaps + 1 > max_incidents:
            return float(scores[i])
        if gaps > most:
            most, most_at = gaps, rank
        admitted.insert(at, int(i))
    # Keep the points admitted up to the peak, and exclude the next one down.
    return float(scores[order[min(most_at + 1, len(order) - 1)]])


class IncidentDetector(BaseDetector):
    """Turn any detector's scores into incidents under a false-alarm budget.

    The budget replaces ``contamination``. Training data is taken to be normal, so
    every incident on it is a false alarm, and the alert threshold is the lowest one
    that stays within budget there. An incident opens above that threshold and stays
    open until the score has been below a lower release level for ``cooldown`` points.

    The budget holds on new data only while that data behaves like the training data.
    Refit after a level shift or a change of operating mode.

    Args:
        detector: Detector or scorer to wrap. It is cloned, so the instance passed in
            is never fitted.
        false_alarms: False incidents allowed in each ``per`` period.
        per: Length of the period, as a number of points or a pandas offset such as
            "7D". An offset needs a DatetimeIndex on the training series.
        cooldown: Quiet points that close an incident. One window is a good default
            with ``WindowedDetector``. Must be short next to the spacing the budget
            implies, or separate false alarms merge and cannot be counted.
        release_quantile: Training score quantile below which an incident can close.

    Attributes:
        threshold_: Score that opens an incident
        release_threshold_: Score that keeps one open
        budget_supported_: False when training is too short to hold one budgeted
            incident. The threshold is then the highest training score, and the
            false-alarm rate may exceed the budget.
    """

    def __init__(
        self,
        detector: BaseDetector | BaseScorer,
        false_alarms: float = 1.0,
        per: int | str = 10_000,
        cooldown: int = 0,
        release_quantile: float = 0.99,
    ) -> None:
        if not false_alarms > 0:
            raise ValueError(f"false_alarms must be positive, got {false_alarms}")
        if isinstance(per, int) and per < 1:
            raise ValueError(f"per must be at least 1 point, got {per}")
        if cooldown < 0:
            raise ValueError(f"cooldown must not be negative, got {cooldown}")
        if not 0 <= release_quantile <= 1:
            raise ValueError(
                f"release_quantile must be in [0, 1], got {release_quantile}"
            )
        self.detector = detector
        self.false_alarms = false_alarms
        self.per = per
        self.cooldown = cooldown
        self.release_quantile = release_quantile
        self.detector_: BaseDetector | BaseScorer | None = None
        self.threshold_: float = np.inf
        self.release_threshold_: float = np.inf
        self.budget_supported_: bool = False
        super().__init__(
            detector=detector,
            false_alarms=false_alarms,
            per=per,
            cooldown=cooldown,
            release_quantile=release_quantile,
        )
        self._fitted = False

    def _points_per_period(self, y: np.ndarray | pd.Series | pd.DataFrame) -> float:
        """Convert ``per`` to a number of points."""
        if isinstance(self.per, int):
            return float(self.per)
        index = getattr(y, "index", None)
        if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
            raise ValueError(f"per={self.per!r} needs a DatetimeIndex on y")
        step = index.to_series().diff().median()
        if not step > pd.Timedelta(0):
            raise ValueError("Cannot infer a sampling interval from the index")
        return float(pd.Timedelta(self.per) / step)

    def fit(
        self,
        y: np.ndarray | pd.Series,
        X: np.ndarray | pd.DataFrame | None = None,
    ) -> IncidentDetector:
        """Fit the wrapped detector and set thresholds from its training scores.

        Args:
            y: Training series, taken to be normal
            X: Unused. Present for API compatibility.

        Returns:
            Self for method chaining
        """
        period = self._points_per_period(y)
        # Random hits at rate r, merged over a cooldown c, form r * exp(-r * c)
        # incidents per point. That never exceeds 1 / (e * c), so a looser budget
        # than this cannot be met by any threshold.
        spacing = period / self.false_alarms
        if spacing < np.e * (self.cooldown + 1):
            raise ValueError(
                f"The budget allows an incident every {spacing:.0f} points, too close "
                f"together to count with cooldown={self.cooldown}. Use a cooldown "
                f"below {max(spacing / np.e - 1, 0):.0f} or a tighter budget."
            )
        detector = self.detector.clone()
        assert isinstance(detector, BaseDetector | BaseScorer)
        detector.fit(y)
        scores = detector.score(y).scores

        allowed = int(self.false_alarms * len(scores) / period)
        self.budget_supported_ = allowed >= 1
        if not self.budget_supported_:
            logger.warning(
                "%d training points cannot resolve %g false alarms per %s. Using the "
                "highest training score, so the realised rate may exceed the budget.",
                len(scores),
                self.false_alarms,
                self.per,
            )
        self.threshold_ = budget_threshold(scores, allowed, self.cooldown)
        self.release_threshold_ = min(
            self.threshold_, float(np.quantile(scores, self.release_quantile))
        )
        self.detector_ = detector
        self._fitted = True
        return self

    def _spans(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inclusive start and end positions of incidents."""
        starts, ends = _runs(scores > self.release_threshold_, self.cooldown)
        triggers = np.flatnonzero(scores > self.threshold_)
        if len(starts) == 0 or len(triggers) == 0:
            return starts[:0], ends[:0]
        # An incident opens at its first trigger, not when the score began to rise,
        # because only the trigger is known at the time.
        pos = np.searchsorted(triggers, starts)
        first = triggers[np.minimum(pos, len(triggers) - 1)]
        keep = (pos < len(triggers)) & (first <= ends)
        return first[keep], ends[keep]

    def score(self, y: np.ndarray | pd.Series) -> ScoreView:
        """Score each point with the wrapped detector.

        Args:
            y: Series to score

        Returns:
            ScoreView with one score per point
        """
        self._check_fitted()
        assert self.detector_ is not None
        return self.detector_.score(y)

    def predict(self, y: np.ndarray | pd.Series) -> LabelView:
        """Label the points that belong to an incident.

        Args:
            y: Series to detect incidents in

        Returns:
            LabelView with binary labels (1 = in an incident, 0 = normal)
        """
        view = self.score(y)
        starts, ends = self._spans(view.scores)
        edges: np.ndarray = np.zeros(len(view.scores) + 1, dtype=int)
        edges[starts] += 1
        edges[ends + 1] -= 1
        return LabelView(index=view.index, labels=np.cumsum(edges)[:-1])

    def incidents(self, y: np.ndarray | pd.Series) -> pd.DataFrame:
        """List incidents, one row each.

        Args:
            y: Series to detect incidents in

        Returns:
            DataFrame with start, end and peak (index labels), n_points and peak_score
        """
        view = self.score(y)
        index, _ = extract_index_and_values(y)
        starts, ends = self._spans(view.scores)
        peaks = np.array(
            [s + int(np.argmax(view.scores[s : e + 1])) for s, e in zip(starts, ends)],
            dtype=int,
        )
        return pd.DataFrame(
            {
                "start": index[starts],
                "end": index[ends],
                "n_points": ends - starts + 1,
                "peak": index[peaks],
                "peak_score": view.scores[peaks],
            }
        )
