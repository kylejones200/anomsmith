"""PCA-based anomaly detection detector.

Uses Principal Component Analysis to model healthy operation boundaries.
Anomalies are detected using either:
- Mahalanobis distance in the principal component space
- Reconstruction error (difference between original and reconstructed data)
"""

import logging
from typing import TYPE_CHECKING, Literal, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from anomsmith.constants import (
    DEFAULT_OUTLIER_CONTAMINATION,
    DEFAULT_PCA_VARIANCE_FRACTION,
    NUMERICAL_EPSILON,
)
from anomsmith.objects.views import LabelView, ScoreView
from anomsmith.primitives.base import BaseDetector

if TYPE_CHECKING:
    try:
        from timesmith.typing import SeriesLike
    except ImportError:
        SeriesLike = None

logger = logging.getLogger(__name__)


class PCADetector(BaseDetector):
    """PCA-based anomaly detector.

    Uses Principal Component Analysis to model healthy operation boundaries.
    Anomalies are detected using either:
    - Mahalanobis distance in the principal component space
    - Reconstruction error (difference between original and reconstructed data)

    Args:
        n_components: Number of components to keep. If 0 < n_components < 1,
            select the number of components such that the amount of variance
            that needs to be explained is greater than the percentage specified.
        score_method: Method for computing anomaly scores:
            - 'reconstruction': Use reconstruction error. Falls back to
              'mahalanobis' when every component is retained, which is always the
              case for a single channel. See ``score_method_`` for the one in use.
            - 'mahalanobis': Use Mahalanobis distance in PC space
            - 'both': Use both and return average
        contamination: Expected proportion of outliers in the data (used for threshold)
        random_state: Random state for reproducibility
    """

    def __init__(
        self,
        n_components: float | int = DEFAULT_PCA_VARIANCE_FRACTION,
        score_method: Literal[
            "reconstruction", "mahalanobis", "both"
        ] = "reconstruction",
        contamination: float = DEFAULT_OUTLIER_CONTAMINATION,
        random_state: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.score_method = score_method
        self.contamination = contamination
        self.random_state = random_state
        self.pca_: PCA | None = None
        self.scaler_ = StandardScaler()
        self.threshold_: float | None = None
        # Method in use after fit, which differs from score_method on fallback
        self.score_method_: str = score_method
        self.mean_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None
        # Normalization parameters for "both" method (stored during fit to avoid leakage)
        self.recon_min_: float | None = None
        self.recon_max_: float | None = None
        self.maha_min_: float | None = None
        self.maha_max_: float | None = None
        super().__init__(
            n_components=n_components,
            score_method=score_method,
            contamination=contamination,
            random_state=random_state,
        )
        self._fitted = False

    def fit(
        self,
        y: Union[np.ndarray, pd.Series, "SeriesLike"],
        X: np.ndarray | pd.DataFrame | None = None,
    ) -> "PCADetector":
        """Fit the PCA detector on healthy operation data.

        Args:
            y: Training data (target)
            X: Optional features (if None, uses y)

        Returns:
            Self for method chaining
        """
        # Use X if provided, otherwise use y
        if X is not None:
            if isinstance(X, pd.DataFrame):
                X_data = X.values
            else:
                X_data = X
            if X_data.ndim == 1:
                X_data = X_data.reshape(-1, 1)
        else:
            if isinstance(y, pd.Series):
                X_data = y.values.reshape(-1, 1)
            else:
                X_data = y.reshape(-1, 1) if y.ndim == 1 else y

        X_scaled = self.scaler_.fit_transform(X_data)

        # Fit PCA
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state)
        X_pca = self.pca_.fit_transform(X_scaled)

        # Compute statistics in PC space for Mahalanobis distance
        self.mean_ = np.mean(X_pca, axis=0)
        # np.cov returns a 0-d array for a single component
        self.cov_ = np.atleast_2d(np.cov(X_pca.T))

        # With every component retained there is no residual subspace, so the
        # reconstruction error is zero for any input and ranks nothing.
        self.score_method_ = self.score_method
        if (
            self.score_method == "reconstruction"
            and self.pca_.n_components_ >= X_scaled.shape[1]
        ):
            self.score_method_ = "mahalanobis"
            logger.warning(
                "PCADetector retained all %d components, so reconstruction error is "
                "always zero. Scoring with Mahalanobis distance instead.",
                X_scaled.shape[1],
            )

        # Compute threshold based on training data
        scores = self._compute_scores(X_scaled, X_pca)
        self.threshold_ = np.percentile(scores, 100 * (1 - self.contamination))

        # Store normalization parameters for "both" method to avoid test data leakage
        if self.score_method == "both":
            recon_scores = self._compute_scores_with_method(
                X_scaled, X_pca, "reconstruction"
            )
            maha_scores = self._compute_scores_with_method(
                X_scaled, X_pca, "mahalanobis"
            )
            self.recon_min_ = float(recon_scores.min())
            self.recon_max_ = float(recon_scores.max())
            self.maha_min_ = float(maha_scores.min())
            self.maha_max_ = float(maha_scores.max())

        self._fitted = True
        logger.debug(f"Fitted PCADetector: threshold={self.threshold_}")
        return self

    def predict(self, y: np.ndarray | pd.Series) -> LabelView:
        """Predict anomaly labels.

        Args:
            y: Time series to detect anomalies in

        Returns:
            LabelView with binary labels (1 = anomaly, 0 = normal)
        """
        score_view = self.score(y)
        if self.threshold_ is None:
            raise ValueError("Detector must be fitted before prediction.")
        labels = (score_view.scores > self.threshold_).astype(int)

        return LabelView(index=score_view.index, labels=labels)

    def score(self, y: np.ndarray | pd.Series) -> ScoreView:
        """Score anomalies.

        Args:
            y: Time series to score

        Returns:
            ScoreView with anomaly scores
        """
        self._check_fitted()

        if isinstance(y, pd.Series):
            index = y.index
            values = y.values.reshape(-1, 1)
        else:
            index = pd.RangeIndex(start=0, stop=len(y))
            values = y.reshape(-1, 1) if y.ndim == 1 else y

        X_scaled = self.scaler_.transform(values)
        X_pca = self.pca_.transform(X_scaled)  # type: ignore

        scores = self._compute_scores(X_scaled, X_pca)

        return ScoreView(index=index, scores=scores)

    def _compute_scores(self, X_scaled: np.ndarray, X_pca: np.ndarray) -> np.ndarray:
        """Compute anomaly scores using specified method.

        Args:
            X_scaled: Scaled input data
            X_pca: Data transformed to principal component space

        Returns:
            Anomaly scores
        """
        # Models pickled before score_method_ existed do not have it
        method = getattr(self, "score_method_", self.score_method)
        if method == "reconstruction":
            # Reconstruction error
            X_reconstructed = self.pca_.inverse_transform(X_pca)  # type: ignore
            reconstruction_error = np.sum((X_scaled - X_reconstructed) ** 2, axis=1)
            return reconstruction_error

        elif method == "mahalanobis":
            # Mahalanobis distance in PC space
            if self.mean_ is None or self.cov_ is None:
                raise ValueError(
                    "PCA must be fitted before computing Mahalanobis distance."
                )

            # Vectorized Mahalanobis distance: sqrt((x - mu)^T * Sigma^-1 * (x - mu))
            diff = X_pca - self.mean_  # Shape: (n_samples, n_components)

            try:
                inv_cov = np.linalg.inv(self.cov_)
            except np.linalg.LinAlgError:
                # If covariance is singular, use pseudo-inverse
                inv_cov = np.linalg.pinv(self.cov_)

            # Vectorized: compute quadratic form for all samples at once
            # (diff @ inv_cov) * diff computes element-wise product, then sum over features
            quad_form = (diff @ inv_cov) * diff  # Shape: (n_samples, n_components)
            mahalanobis_dist = np.sqrt(np.sum(quad_form, axis=1))  # Shape: (n_samples,)

            return mahalanobis_dist

        elif method == "both":
            # Average of both methods
            recon_scores = self._compute_scores_with_method(
                X_scaled, X_pca, "reconstruction"
            )
            maha_scores = self._compute_scores_with_method(
                X_scaled, X_pca, "mahalanobis"
            )
            # Normalize using training data statistics (stored during fit) to avoid leakage
            # Normalize using training data statistics (stored during fit) to avoid leakage
            if (
                hasattr(self, "recon_min_")
                and hasattr(self, "recon_max_")
                and self.recon_min_ is not None
                and self.recon_max_ is not None
            ):
                recon_norm = (recon_scores - self.recon_min_) / (
                    self.recon_max_ - self.recon_min_ + NUMERICAL_EPSILON
                )
            else:
                # Fallback: use current scores (acceptable for single-batch scoring, but warn)
                logger.warning(
                    "Normalization parameters not found. Using current score statistics. "
                    "This may cause slight data leakage if used across multiple batches. "
                    "Re-fit the model to store normalization parameters."
                )
                recon_norm = (recon_scores - recon_scores.min()) / (
                    recon_scores.max() - recon_scores.min() + NUMERICAL_EPSILON
                )

            if (
                hasattr(self, "maha_min_")
                and hasattr(self, "maha_max_")
                and self.maha_min_ is not None
                and self.maha_max_ is not None
            ):
                maha_norm = (maha_scores - self.maha_min_) / (
                    self.maha_max_ - self.maha_min_ + NUMERICAL_EPSILON
                )
            else:
                # Fallback: use current scores (acceptable for single-batch scoring, but warn)
                logger.warning(
                    "Normalization parameters not found. Using current score statistics. "
                    "This may cause slight data leakage if used across multiple batches. "
                    "Re-fit the model to store normalization parameters."
                )
                maha_norm = (maha_scores - maha_scores.min()) / (
                    maha_scores.max() - maha_scores.min() + NUMERICAL_EPSILON
                )

            return (recon_norm + maha_norm) / 2

        else:
            raise ValueError(f"Unknown score_method: {method}")

    def _compute_scores_with_method(
        self, X_scaled: np.ndarray, X_pca: np.ndarray, method: str
    ) -> np.ndarray:
        """Compute scores with a specific method."""
        if method == "reconstruction":
            X_reconstructed = self.pca_.inverse_transform(X_pca)  # type: ignore
            return np.sum((X_scaled - X_reconstructed) ** 2, axis=1)
        elif method == "mahalanobis":
            if self.mean_ is None or self.cov_ is None:
                raise ValueError(
                    "PCA must be fitted before computing Mahalanobis distance."
                )

            # Vectorized Mahalanobis distance calculation
            diff = X_pca - self.mean_  # Shape: (n_samples, n_components)

            try:
                inv_cov = np.linalg.inv(self.cov_)
            except np.linalg.LinAlgError:
                inv_cov = np.linalg.pinv(self.cov_)

            # Vectorized quadratic form computation
            quad_form = (diff @ inv_cov) * diff  # Shape: (n_samples, n_components)
            return np.sqrt(np.sum(quad_form, axis=1))  # Shape: (n_samples,)
        else:
            raise ValueError(f"Unknown method: {method}")
