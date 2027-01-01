"""Anomsmith: Anomaly detection workflows that turn time series signals into actionable decisions."""

from anomsmith.platform import (
    Alert,
    AlertLevel,
    AlertSystem,
    DashboardVisualizer,
    FailureClassifier,
    FeatureExtractor,
    PredictiveMaintenanceSystem,
    RealTimeIngestion,
    RULEstimator,
    add_degradation_rates,
    add_rolling_statistics,
    calculate_confusion_matrix_metrics,
    calculate_lead_time,
    calculate_rul,
    compare_detectors,
    create_rul_labels,
    evaluate_detector,
    plot_comparison_metrics,
    plot_pca_boundary,
    plot_reconstruction_error,
    plot_sensor_drift,
    prepare_pm_features,
)
from anomsmith.primitives.base import BaseDetector, BaseScorer
from anomsmith.primitives.detectors.autoencoders import (
    LSTMAutoencoderDetector,
    PyTorchAutoencoderDetector,
)
from anomsmith.primitives.detectors.drift import ARIMADriftDetector
from anomsmith.primitives.detectors.ensemble import (
    EnsembleDetector,
    ScoreCombiningEnsembleDetector,
    VotingEnsemble,
    VotingEnsembleDetector,
)
from anomsmith.primitives.detectors.incident import IncidentDetector
from anomsmith.primitives.detectors.ml import (
    IsolationForestDetector,
    LOFDetector,
    RobustCovarianceDetector,
)
from anomsmith.primitives.detectors.pca import PCADetector
from anomsmith.primitives.detectors.wavelet import WaveletDenoiser, WaveletDetector
from anomsmith.primitives.detectors.windowed import WindowedDetector
from anomsmith.primitives.scorers.robust_zscore import RobustZScoreScorer
from anomsmith.primitives.scorers.seasonal import SeasonalBaselineScorer
from anomsmith.primitives.scorers.statistical import IQRScorer, ZScoreScorer
from anomsmith.primitives.thresholding import ThresholdRule
from anomsmith.workflows import (
    ModelPerformanceTracker,
    aggregate_metrics_for_cloudwatch,
    apply_policy,
    assess_asset_health,
    assess_health_with_pca,
    backtest_detector,
    batch_predict,
    batch_score,
    classify_health_from_distance,
    compare_survival_models,
    compute_concordance_index,
    compute_pca_health_thresholds,
    compute_performance_metrics,
    detect_anomalies,
    detect_concept_drift,
    discretize_rul,
    evaluate_policy,
    evaluate_survival_model,
    fit_survival_model_for_maintenance,
    predict_health_states_from_survival,
    predict_rul_from_survival,
    rank_assets_by_risk,
    score_anomalies,
    sweep_thresholds,
    track_mahalanobis_distance,
)

_BASE_EXPORTS = [
    "score_anomalies",
    "detect_anomalies",
    "sweep_thresholds",
    "backtest_detector",
    "discretize_rul",
    "apply_policy",
    "evaluate_policy",
    "assess_asset_health",
    "rank_assets_by_risk",
    "batch_score",
    "batch_predict",
    "compute_performance_metrics",
    "detect_concept_drift",
    "aggregate_metrics_for_cloudwatch",
    "ModelPerformanceTracker",
    "fit_survival_model_for_maintenance",
    "predict_rul_from_survival",
    "predict_health_states_from_survival",
    "compare_survival_models",
    "compute_concordance_index",
    "evaluate_survival_model",
    "track_mahalanobis_distance",
    "classify_health_from_distance",
    "assess_health_with_pca",
    "compute_pca_health_thresholds",
    "BaseScorer",
    "BaseDetector",
    "ThresholdRule",
    "RobustZScoreScorer",
    "ZScoreScorer",
    "IQRScorer",
    "SeasonalBaselineScorer",
    "IsolationForestDetector",
    "LOFDetector",
    "RobustCovarianceDetector",
    "PCADetector",
    "WaveletDetector",
    "ARIMADriftDetector",
    "VotingEnsembleDetector",
    "VotingEnsemble",
    "ScoreCombiningEnsembleDetector",
    "EnsembleDetector",
    "WaveletDenoiser",
    "WindowedDetector",
    "IncidentDetector",
    "LSTMAutoencoderDetector",
    "PyTorchAutoencoderDetector",
    # Platform (merged Anomaly Detection Toolkit PM stack)
    "FeatureExtractor",
    "RULEstimator",
    "FailureClassifier",
    "AlertSystem",
    "Alert",
    "AlertLevel",
    "PredictiveMaintenanceSystem",
    "RealTimeIngestion",
    "DashboardVisualizer",
    "calculate_rul",
    "create_rul_labels",
    "add_rolling_statistics",
    "add_degradation_rates",
    "prepare_pm_features",
    "evaluate_detector",
    "compare_detectors",
    "calculate_lead_time",
    "calculate_confusion_matrix_metrics",
    "plot_pca_boundary",
    "plot_reconstruction_error",
    "plot_comparison_metrics",
    "plot_sensor_drift",
]

try:
    from timesmith.typing import PanelLike, SeriesLike

    __all__ = _BASE_EXPORTS + ["SeriesLike", "PanelLike"]
except ImportError:
    __all__ = _BASE_EXPORTS
