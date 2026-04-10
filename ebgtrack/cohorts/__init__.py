"""
Cohorts subpackage for EBGTrack.

This package provides cohort management functionality including:
- Cohort creation, loading, and saving
- Cohort filtering and manipulation using unified FilterCondition system
- Status reporting for cohort subjects
- Volume availability checking
- Dynamic dataset creation and management
"""

from .cohort import (
    Cohort,
    create_cohort,
    load_cohort,
    list_cohorts,
    delete_cohort
)

from .status import (
    CohortStatusReport,
    get_cohort_status_report,
    get_cohort_volume_availability,
    filter_subjects_by_volume_availability
)

# Unified filtering system
from .filters import (
    FilterCondition,
    FilterExpression,
    FilterLevel,
    LogicalOp,
    # Factory functions for creating filters
    has_step,
    has_finding,
    ga_greater_than,
    ga_less_than,
    ga_between,
    has_any_findings,
    matches_custom,
)

# Dataset creation system
from .dataset import (
    FindingExporter,
    StepOutputExporter,
    AgeExporter,
    FeaturesExporter,
    DatasetBuilder,
    DatasetMetadata,
    save_dataset,
    load_dataset,
    list_datasets
)
from ..core.domain_entities.age import AgeUnit


__all__ = [
    # Cohort management
    'Cohort',
    'create_cohort',
    'load_cohort',
    'list_cohorts',
    'delete_cohort',
    # Status reporting
    'CohortStatusReport',
    'get_cohort_status_report',
    'get_cohort_volume_availability',
    'filter_subjects_by_volume_availability',
    # Unified filtering system
    'FilterCondition',
    'FilterExpression',
    'FilterLevel',
    'LogicalOp',
    'has_step',
    'has_finding',
    'ga_greater_than',
    'ga_less_than',
    'ga_between',
    'has_any_findings',
    'matches_custom',
    # Dataset creation system
    'FindingExporter',
    'StepOutputExporter',
    'AgeExporter',
    'FeaturesExporter',
    'DatasetBuilder',
    'DatasetMetadata',
    'save_dataset',
    'load_dataset',
    'list_datasets',
    'AgeUnit',
]
