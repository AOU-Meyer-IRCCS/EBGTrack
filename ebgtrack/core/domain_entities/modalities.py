"""Module defining scan modalities."""
from enum import Enum

class ScanModality(Enum):
    """Enumeration for scan modalities."""
    T2 = "T2"
    T1 = "T1"
    TSE = "TSE"
    BTFE = "BTFE"
