from enum import Enum, auto

class Lateralization(Enum):
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"
    MIDLINE = "midline"  # For Corpus Callosum or Vermis
    DIFFUSE = "diffuse"  # For infections or generalized issues
    UNKNOWN = "unknown"  # When laterality is not specified or unclear

from enum import Enum

class Severity(Enum):
    MILD = (1, "mild")
    MODERATE = (2, "moderate")
    SEVERE = (3, "severe")
    UNKNOWN = (99, "unknown")

    @property
    def level(self):
        return self.value[0]

    @property
    def label(self):
        return self.value[1]


class BrainRegion(Enum):
    CORPUS_CALLOSUM = "corpus_callosum"
    CEREBELLUM = "cerebellum"
    POSTERIOR_FOSSA = "posterior_fossa"
    VENTRICLES = "ventricles"
    CORTEX = "cortex"
    EXTRA_AXIAL = "extra_axial" 
    WHOLE_BRAIN = "whole_brain" 

# Finding classification marks
class FindingMark(Enum):
    """Enum for finding classification marks."""
    GENERIC = "generic"      # Base/template classes in finding.py
    SPECIFIC = "specific"    # Concrete implementations in predefined
    ABSTRACT = "abstract"    # Abstract base classes