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
    custom,
    # Feature-specific conditions
    structure,
    hemisphere,
    feature,
    subject_ids,
)

# Feature and model classes remain in trajectories
from .features import CohortFeatureContainer
from .models import FittingModel, LinearModel, LogisticModel, ExponentialModel, BiphasicModel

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
    'custom',
    # Feature filter functions
    'structure',
    'hemisphere',
    'feature',
    'subject_ids',
    # Feature container
    'CohortFeatureContainer',
    # Models
    'FittingModel',
    'LinearModel',
    'LogisticModel',
    'ExponentialModel',
    'BiphasicModel',
    # Enums
    'Hemisphere',
    'CorticalStructure',
    'SubcorticalStructure',
    'MorphologicalFeature',
    'structure_from_string',
]
