"""
Features module for trajectory analysis.
This module re-exports classes from container.py and hierarchy.py for backward compatibility.
"""

from .container import CohortFeatureContainer
from .hierarchy import (
    FeatureAccessor,
    HierarchyBase,
    HierarchyStructureCortical,
    HierarchyStructureCorticalFiltered,
    HierarchyHemisphere,
    HierarchyHemisphereFiltered,
    HierarchyStructureSubcortical,
    HierarchyStructureSubcorticalFiltered,
    HierarchySubcorticalHemisphere,
    HierarchySubcorticalHemisphereFiltered,
    _detect_subcortical_structure
)

# Re-export everything
__all__ = [
    'CohortFeatureContainer',
    'FeatureAccessor',
    'HierarchyBase',
    'HierarchyStructureCortical',
    'HierarchyStructureCorticalFiltered',
    'HierarchyHemisphere',
    'HierarchyHemisphereFiltered',
    'HierarchyStructureSubcortical',
    'HierarchyStructureSubcorticalFiltered',
    'HierarchySubcorticalHemisphere',
    'HierarchySubcorticalHemisphereFiltered',
    '_detect_subcortical_structure'
]
