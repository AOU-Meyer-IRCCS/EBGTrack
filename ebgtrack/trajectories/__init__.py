"""
Trajectory analysis module for brain development tracking.

This module provides tools for cohort management, feature extraction,
and longitudinal trajectory modeling.

Note: Cohort management has been moved to the `cohorts` subpackage.
      Imports here are maintained for backward compatibility.
"""

# Import from the new cohorts subpackage for backward compatibility
from ..cohorts import (
    Cohort, 
    create_cohort, 
    load_cohort, 
    list_cohorts, 
    delete_cohort
)

# Import filter system from cohorts
from ..cohorts.filters import (
    # Core classes
    FilterCondition,
    FilterExpression,
    FilterLevel,
    LogicalOp,
    # Cohort conditions
    has_step,
    missing_step,
    scan_type,
    modality,
    ga_greater_than,
    ga_less_than,
    ga_between,
    ga_equal_to,
    ga_not_equal_to,
    pna_greater_than,
    pna_less_than,
    pna_between,
    pna_equal_to,
    pna_not_equal_to,
    aab_greater_than,
    aab_less_than,
    aab_between,
    aab_equal_to,
    aab_not_equal_to,
    has_finding,
    not_has_finding,
    has_any_findings,
    matches_custom,
    # Feature-specific conditions
    structure,
    hemisphere,
    feature,
    subject_ids,
)

# Feature and model classes remain in trajectories
from .features import CohortFeatureContainer, FeatureAccessor
from .models import (
    FittingModel, LinearModel, LogisticModel, ExponentialModel, BiphasicModel,
    SaturatingExponentialModel,
)

# Anomaly detection against a reference (normative) trajectory
from .anomaly import (
    AnomalyDetector,
    AnomalyFlagger,
    ResidualZScoreFlagger,
    QuantileCurveFlagger,
    MADCrossSectionalFlagger,
    DistributionShapeFlagger,
    MultivariateAnomalyDetector,
    fit_multivariate_anomaly_detector,
    age_matched_controls,
)

# Single-subject trajectory prediction (first scan -> second scan) for subjects
# with multiple scans, built on top of an already-fitted AnomalyDetector
from .longitudinal import (
    find_subjects_with_multiple_scans,
    predict_next_scan,
    evaluate_longitudinal_predictions,
    plot_subject_trajectory,
)

# Enums for structures, hemispheres, and morphological features
# Import from structures module for backward compatibility
from ..structures import (
    Hemisphere,
    CorticalStructure,
    SubcorticalStructure,
    MorphologicalFeature,
    structure_from_string
)

__all__ = [
    # Cohort management (from cohorts subpackage)
    'Cohort',
    'create_cohort',
    'load_cohort',
    'list_cohorts',
    'delete_cohort',
    # Filter system
    'FilterCondition',
    'FilterExpression',
    'FilterLevel',
    'LogicalOp',
    # Cohort filter functions
    'has_step',
    'missing_step',
    'scan_type',
    'modality',
    'ga_greater_than',
    'ga_less_than',
    'ga_between',
    'ga_equal_to',
    'ga_not_equal_to',
    'pna_greater_than',
    'pna_less_than',
    'pna_between',
    'pna_equal_to',
    'pna_not_equal_to',
    'aab_greater_than',
    'aab_less_than',
    'aab_between',
    'aab_equal_to',
    'aab_not_equal_to',
    'has_finding',
    'not_has_finding',
    'has_any_findings',
    'matches_custom',
    # Feature filter functions
    'structure',
    'hemisphere',
    'feature',
    'subject_ids',
    # Feature container
    'CohortFeatureContainer',
    'FeatureAccessor',
    # Models
    'FittingModel',
    'LinearModel',
    'LogisticModel',
    'ExponentialModel',
    'BiphasicModel',
    'SaturatingExponentialModel',
    # Anomaly detection
    'AnomalyDetector',
    'AnomalyFlagger',
    'ResidualZScoreFlagger',
    'QuantileCurveFlagger',
    'MADCrossSectionalFlagger',
    'DistributionShapeFlagger',
    'MultivariateAnomalyDetector',
    'fit_multivariate_anomaly_detector',
    'age_matched_controls',
    # Longitudinal (single-subject, first scan -> second scan) prediction
    'find_subjects_with_multiple_scans',
    'predict_next_scan',
    'evaluate_longitudinal_predictions',
    'plot_subject_trajectory',
    # Enums
    'Hemisphere',
    'CorticalStructure',
    'SubcorticalStructure',
    'MorphologicalFeature',
    'structure_from_string',
]
