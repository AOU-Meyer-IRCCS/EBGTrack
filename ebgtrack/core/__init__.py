"""
Core module for EBGTrack brain analysis package.

This module provides the fundamental classes and utilities for brain analysis:
- Subject: Main interface for brain analysis subjects
- ScanSet, Scan: Scan management (now in domain_entities)
- Pipeline infrastructure (now in pipeline package)
- Status reporting utilities
"""

from .domain_entities.subject import Subject
from .domain_entities import Scan, ScanSet
from .domain_entities.modalities import ScanModality
from .statusreport import (
    VolumeStatus,
    VolumeInfo,
    ScanStatusReport,
    SubjectStatusReport,
    create_scan_status_report,
    create_subject_status_report,
    check_volume_availability,
    get_available_volume_names,
    print_subject_status,
    STANDARD_VOLUMES,
)

__all__ = [
    # Core classes
    'Subject',
    'Scan',
    'ScanSet',
    'ScanModality',
    # Status reporting
    'VolumeStatus',
    'VolumeInfo',
    'ScanStatusReport',
    'SubjectStatusReport',
    'create_scan_status_report',
    'create_subject_status_report',
    'check_volume_availability',
    'get_available_volume_names',
    'print_subject_status',
    'STANDARD_VOLUMES',
]
