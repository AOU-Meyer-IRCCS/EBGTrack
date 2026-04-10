"""
Domain entities module for EBGTrack brain analysis package.

This module contains core domain entities:
- Scan: Represents a single scan with its properties and metadata
- ScanSet: Manages a set of scans for a single subject
- Age: Unified age management for fetal and postnatal ages
"""

from .scan import Scan
from .scan_set import ScanSet
from .age import Age, AgeUnit

__all__ = [
    'Scan',
    'ScanSet',
    'Age',
    'AgeUnit',
]