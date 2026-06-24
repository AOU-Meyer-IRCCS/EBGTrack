# Trajectories Module

The `trajectories` module is designed for the statistical analysis and modeling of brain growth trajectories.

## Key Components

### `Container` (`container.py`)
Provides data structures for organizing feature data across multiple subjects and timepoints.

### `SubjectFeatureContainer` (`subject_features.py`)
Data structure for organizing feature data for a single subject across multiple timepoints.

### Growth Models (`models.py`)
Implements various mathematical models to fit growth data, all sharing the same `fit(x, y)` /
`predict(x)` interface:
-   **Linear**: $y = ax + b$
-   **Exponential**: $y = ae^{bx}$
-   **Logistic**: $y = \frac{L}{1 + e^{-k(x-x_0)}}$
-   **Saturating Exponential**: rises then slows without plateauing, at the same parameter cost as Linear/Exponential.
-   **Biphasic**: Models with different growth rates in different phases.

`select_best_model` fits a set of candidate models and picks the one with the lowest AIC.
`fit_robust` iteratively excludes reference observations that are too influential on the fitted
curve (explicit leave-one-out refit), instead of relying on a feature-specific outlier definition.

### Anomaly Detection (`anomaly.py`)
`AnomalyDetector` fits a normative trajectory on a reference set of subjects, then flags other
subjects as anomalous using one of several interchangeable techniques (`AnomalyFlagger` subclasses):
`ResidualZScoreFlagger`, `QuantileCurveFlagger`, `MADCrossSectionalFlagger`, `DistributionShapeFlagger`.
`MultivariateAnomalyDetector` combines several features' residuals into a single anomaly score.
`reference`/`test` accept subject id lists, a `Cohort`, or a `FilterCondition` (e.g. `~has_finding(X)`),
reusing EBGTrack's existing cohort filter system instead of hand-written id lists.

### Longitudinal Prediction (`longitudinal.py`)
For subjects with two scans at different ages, `predict_next_scan` predicts the second scan's value
from the first using an already-fitted `AnomalyDetector`'s reference curve - comparing a `naive`
prediction (ignore the first scan) against an `offset_carried` one (assume a stable individual offset
from the population curve). Deliberately not a learned model: too few subjects have two scans to fit
anything new on them.

### `Hierarchy` (`hierarchy.py`)
The `FeatureAccessor` dot-notation object (e.g. `cohort.features.cerebellum.l.volume_mm3`) exposes
`fit_model`, `select_best_model`, `fit_anomaly_detector`, `flag_anomalies`, and the plotting methods
below directly, so trajectory modeling reuses the same accessors as cohort/feature inspection.

### `Visualization` (`visualization.py`)
Visualization tools for trajectory analysis and growth modeling: `plot_age_feature_scatter_with_models`,
`plot_feature_distribution_boxplots_by_age_bins`, `plot_growth_velocity`,
`plot_subject_trajectory_spaghetti`, plus dedicated plots per anomaly-detection method.

## Usage
This module allows researchers to:
1.  Extract features from processed brain data.
2.  Fit growth models to feature data across gestational ages, selecting the best-fitting curve by AIC.
3.  Compare individual subjects against normative trajectories and flag anomalies.
4.  Predict a subject's next scan from their first one, against the normative trajectory.
5.  Visualize feature trajectories, distributions, and anomaly results.

**Usage Examples:**
- `examples/04_trajectories.ipynb` for growth modeling, anomaly detection, and longitudinal prediction.
- `examples/03_cohorts.ipynb` for creating cohorts and enrolling features.
- `examples/02_pipelines.ipynb` for producing the processed data that feeds trajectory analysis.
