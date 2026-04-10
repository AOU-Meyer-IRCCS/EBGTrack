"""
Enums for morphological features, structures, and hemispheres.

This module defines standardized enums used throughout the codebase to refer to
brain structures, hemispheres, and morphological features. Using enums ensures
type safety and consistency across the codebase.
"""

from enum import Enum
from typing import List, Union


class Hemisphere(Enum):
    """Enum for brain hemispheres."""
    LEFT = "L"
    RIGHT = "R"
    BILATERAL = "bilateral"
    MIDLINE = "midline"  # For structures like corpus callosum
    
    @property
    def lowercase(self) -> str:
        """Get lowercase version for backward compatibility."""
        if self == Hemisphere.LEFT:
            return "l"
        elif self == Hemisphere.RIGHT:
            return "r"
        return self.value
    
    @classmethod
    def from_string(cls, value: str) -> 'Hemisphere':
        """Convert a string to a Hemisphere enum."""
        value_lower = value.lower()
        
        # Direct mapping for common variations
        mapping = {
            'l': cls.LEFT,
            'left': cls.LEFT,
            'r': cls.RIGHT,
            'right': cls.RIGHT,
            'bilateral': cls.BILATERAL,
            'midline': cls.MIDLINE
        }
        
        if value_lower in mapping:
            return mapping[value_lower]
        
        raise ValueError(f"Unknown hemisphere: {value}")


class CorticalStructure(Enum):
    """Enum for cortical surface structures."""
    WHITE = "white"
    PIAL = "pial"
    
    @classmethod
    def from_string(cls, value: str) -> 'CorticalStructure':
        """Convert a string to a CorticalStructure enum."""
        value_lower = value.lower()
        for member in cls:
            if member.value == value_lower:
                return member
        raise ValueError(f"Unknown cortical structure: {value}")


class SubcorticalStructure(Enum):
    """Enum for subcortical brain structures."""
    BASAL_GANGLIA = "basal_ganglia"
    CEREBELLUM = "cerebellum"
    CORPUS_CALLOSUM = "corpus_callosum"
    FOURTH_VENTRICLE = "fourth_ventricle"
    LATERAL_VENTRICLE = "lateral_ventricle"
    THALAMUS = "thalamus"
    THIRD_VENTRICLE = "third_ventricle"
    VERMIS = "vermis"
    
    @classmethod
    def from_string(cls, value: str) -> 'SubcorticalStructure':
        """Convert a string to a SubcorticalStructure enum."""
        value_lower = value.lower()
        for member in cls:
            if member.value == value_lower:
                return member
        raise ValueError(f"Unknown subcortical structure: {value}")
    
    @classmethod
    def list_values(cls) -> List[str]:
        """Get list of all structure values."""
        return [member.value for member in cls]


class MorphologicalFeature(Enum):
    """Enum for morphological features."""
    # Cortical features
    LGI = "lgi"
    THICKNESS = "thickness"
    CURVATURE = "curvature"
    AREA = "area"
    VOLUME = "volume"
    SULCAL_DEPTH = "sulcal_depth"
    
    # Subcortical features
    VOLUME_MM3 = "volume_mm3"
    SURFACE_MM2 = "surface_mm2"
    COMPACTNESS = "compactness"
    SURFACE_VOLUME_RATIO = "surface_volume_ratio"
    MEAN_THICKNESS_MM = "mean_thickness_mm"
    MIDSAGITTAL_AREA_CM2 = "midsagittal_area_cm2"
    ELONGATION = "elongation"
    ASYMMETRY = "asymmetry"
    
    @classmethod
    def from_string(cls, value: str) -> 'MorphologicalFeature':
        """Convert a string to a MorphologicalFeature enum."""
        value_lower = value.lower()
        for member in cls:
            if member.value == value_lower:
                return member
        raise ValueError(f"Unknown morphological feature: {value}")
    
    @classmethod
    def cortical_features(cls) -> List['MorphologicalFeature']:
        """Get list of cortical features."""
        return [
            cls.LGI,
            cls.THICKNESS,
            cls.CURVATURE,
            cls.AREA,
            cls.VOLUME,
            cls.SULCAL_DEPTH
        ]
    
    @classmethod
    def subcortical_features(cls) -> List['MorphologicalFeature']:
        """Get list of subcortical features."""
        return [
            cls.VOLUME_MM3,
            cls.SURFACE_MM2,
            cls.COMPACTNESS,
            cls.SURFACE_VOLUME_RATIO,
            cls.MEAN_THICKNESS_MM,
            cls.MIDSAGITTAL_AREA_CM2,
            cls.ELONGATION,
            cls.ASYMMETRY
        ]


# Union type for any structure
Structure = Union[CorticalStructure, SubcorticalStructure]


def structure_from_string(value: str) -> Structure:
    """Convert a string to either CorticalStructure or SubcorticalStructure."""
    try:
        return CorticalStructure.from_string(value)
    except ValueError:
        try:
            return SubcorticalStructure.from_string(value)
        except ValueError:
            raise ValueError(f"Unknown structure: {value}")
