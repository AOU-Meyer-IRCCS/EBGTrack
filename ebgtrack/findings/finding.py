from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum
from ..core.domain_entities.scan import Scan
from .enums import Lateralization, Severity, BrainRegion, FindingMark


# Decorator for marking finding classes
def mark(mark_type: FindingMark):
    """Mark a finding class with its classification type."""
    def decorator(cls):       
        cls._finding_mark = mark_type
        return cls
    return decorator

@mark(FindingMark.ABSTRACT)
@dataclass
class ClinicalFinding:
    """Base root for any finding."""
    
    description: Optional[str] = None
    first_detected : Optional[Scan] = None  
    pathological : bool = True

    @property
    def identifier(self) -> str:
        """Returns the identifier of the finding."""
        return getattr(self.__class__, 'IDENTIFIER', 'Clinical Finding')
    
    @classmethod
    def finding_mark(cls) -> FindingMark:
        """Returns the finding mark of the finding."""
        return getattr(cls, '_finding_mark', FindingMark.ABSTRACT)

    @classmethod
    def print_formatted_mro(cls) -> None:
        """
        Prints a colored, formatted MRO (Method Resolution Order) of `cls`,
        stopping before `ClinicalFinding`.
        """
        from termcolor import colored

        base = ClinicalFinding
        names: List[str] = []

        for c in cls.mro():
            if c is base:
                break
            color = "cyan" if c is cls else "white"
            attrs = ["bold"] if c is cls else None
            names.append(colored(c.__name__, color, attrs=attrs))

        print(" -> ".join(names))


# --- Category 1: Structural/Morphological Anomalies ---

@mark(FindingMark.GENERIC)
@dataclass
class StructuralFinding(ClinicalFinding):
    """
    Physical anomalies involving shape, size, or presence of structures.
    """
    region: BrainRegion = BrainRegion.WHOLE_BRAIN
    lateralization: Lateralization = Lateralization.MIDLINE
    severity: Severity = Severity.UNKNOWN
    pathological: bool = True

@mark(FindingMark.GENERIC)
@dataclass
class Cyst(StructuralFinding):
    """Specific category for any fluid-filled sac."""
    pass

@mark(FindingMark.GENERIC)
@dataclass
class Hypoplasia(StructuralFinding):
    """Specific category for underdevelopment of tissue."""
    pass

@mark(FindingMark.GENERIC)
@dataclass
class Agenesis(StructuralFinding):
    """Specific category for complete absence of tissue."""
    pass

@mark(FindingMark.GENERIC)
@dataclass
class Dilation(StructuralFinding):
    """Specific category for enlargement (e.g., Ventriculomegaly)."""
    pass

@mark(FindingMark.GENERIC)
@dataclass
class MigrationDisorder(StructuralFinding):
    """Specific category for cortical organization issues."""
    pass

# --- Category 2: Etiological/Infectious ---

@mark(FindingMark.GENERIC)
@dataclass
class InfectiousFinding(ClinicalFinding):
    """
    Viral or bacterial causes.
    """
    pathogen: str = "Unknown"
    maternal_transmission: bool = True
    pathological: bool = False


