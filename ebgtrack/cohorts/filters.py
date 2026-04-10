"""
Centralized filtering system for cohorts and features.

This module provides a filtering system that can handle any
combination of filtering criteria using logical operators, working at any level
(scan, subject, cohort, feature data).

Key classes:
- FilterCondition: Represents a single filtering criterion
- FilterExpression: Combines conditions with logical operators (AND, OR, NOT)

Dependencies:
- pandas is optional for cohort filtering but required for feature DataFrame filtering

Usage examples:
    # Simple filtering (cohorts)
    filtered = cohort.where(has_step("brain_srr"))
    
    # Simple filtering (features - requires pandas)
    filtered = cohort.features.where(scan_type("fetal"))
    
    # Complex filtering with logical operators
    filtered = cohort.where(
        has_step("brain_srr") & has_finding("Dilation") & ga_greater_than(25)
    )
    
    # Method chaining
    filtered = cohort.where(has_step("brain_srr")).where(ga_greater_than(25))
"""

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass, field
from typing import (
    List, Dict, Optional, Any, Union, Callable, TYPE_CHECKING, 
    Literal, Type, Set, Tuple
)
from enum import Enum

try:
    import pandas as pd
except ImportError:
    pd = None

from ebgtrack.findings.predefined import FindingMark
from ebgtrack.utils import print_error, print_warning

if TYPE_CHECKING:
    from ..core.domain_entities.subject import Subject
    from ..core.domain_entities import Scan
    from ..core.pipeline import PipelineStep
    from .cohort import Cohort
    from pandas import DataFrame, Series


class FilterLevel(Enum):
    """Level at which a filter operates."""
    SCAN = "scan"           # Filter operates on individual scans
    SUBJECT = "subject"     # Filter operates on subjects


class LogicalOp(Enum):
    """Logical operators for combining conditions."""
    AND = "and"
    OR = "or"
    NOT = "not"


class FilterCondition(ABC):
    """
    Abstract base class for all filter conditions.
    
    Filter conditions are the atomic units of filtering. They evaluate
    a single criterion on a scan, subject, or DataFrame row.
    """
    
    @property
    @abstractmethod
    def level(self) -> FilterLevel:
        """Return the level at which this condition operates."""
        pass
    
    @abstractmethod
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Evaluate the condition on a scan."""
        pass
    
    @abstractmethod
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Evaluate the condition on a subject."""
        pass
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """
        Evaluate the condition on a DataFrame row (for feature filtering).
        
        Default implementation returns True, meaning conditions that don't implement
        this method will pass all rows. This is by design to support cohort-level
        conditions (like has_step, has_finding) that don't make sense for feature rows.
        
        Subclasses should override this method if they support DataFrame filtering.
        
        Args:
            row: A pandas Series representing one row of feature data
            
        Returns:
            True if the row matches the condition, False otherwise
            
        Note:
            Returning True by default means that cohort-level filters will not
            filter any feature data. This is intentional - use feature-specific
            filters (structure, hemisphere, feature, etc.) for DataFrame filtering.
        """
        return True
    
    def __and__(self, other: 'FilterCondition') -> 'FilterExpression':
        """Combine with AND operator."""
        return FilterExpression(LogicalOp.AND, [self, other])
    
    def __or__(self, other: 'FilterCondition') -> 'FilterExpression':
        """Combine with OR operator."""
        return FilterExpression(LogicalOp.OR, [self, other])
    
    def __invert__(self) -> 'FilterExpression':
        """Negate with NOT operator."""
        return FilterExpression(LogicalOp.NOT, [self])
    
    @abstractmethod
    def description(self) -> str:
        """Return a human-readable description of the condition."""
        pass


class FilterExpression(FilterCondition):
    """
    Combines multiple conditions with a logical operator.
    """
    
    def __init__(self, op: LogicalOp, conditions: List[FilterCondition]):
        self.op = op
        self.conditions = conditions
    
    @property
    def level(self) -> FilterLevel:
        """Determine level based on component conditions."""
        # If any condition is subject-level, the expression is subject-level
        for cond in self.conditions:
            if cond.level == FilterLevel.SUBJECT:
                return FilterLevel.SUBJECT
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Evaluate expression on a scan."""
        if self.op == LogicalOp.AND:
            return all(c.evaluate_scan(scan) for c in self.conditions)
        elif self.op == LogicalOp.OR:
            return any(c.evaluate_scan(scan) for c in self.conditions)
        elif self.op == LogicalOp.NOT:
            return not self.conditions[0].evaluate_scan(scan)
        return False
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Evaluate expression on a subject."""
        if self.op == LogicalOp.AND:
            return all(c.evaluate_subject(subject) for c in self.conditions)
        elif self.op == LogicalOp.OR:
            return any(c.evaluate_subject(subject) for c in self.conditions)
        elif self.op == LogicalOp.NOT:
            return not self.conditions[0].evaluate_subject(subject)
        return False
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Evaluate expression on a DataFrame row."""
        if self.op == LogicalOp.AND:
            return all(c.evaluate_dataframe_row(row) for c in self.conditions)
        elif self.op == LogicalOp.OR:
            return any(c.evaluate_dataframe_row(row) for c in self.conditions)
        elif self.op == LogicalOp.NOT:
            return not self.conditions[0].evaluate_dataframe_row(row)
        return False
    
    def description(self) -> str:
        """Return description of the expression."""
        if self.op == LogicalOp.NOT:
            return f"NOT ({self.conditions[0].description()})"
        
        op_str = " AND " if self.op == LogicalOp.AND else " OR "
        return f"({op_str.join(c.description() for c in self.conditions)})"


# =============================================================================
# Scan-level filter conditions
# =============================================================================

class StepCompleteCondition(FilterCondition):
    """Filter by whether a pipeline step is complete."""
    
    def __init__(self, step: Union[str, Type['PipelineStep'], 'PipelineStep'], 
                 present: bool = True):
        self.step = step
        self.present = present
        self._step_name = self._resolve_step_name()
    
    def _resolve_step_name(self) -> str:
        """Resolve step to string name."""
        if isinstance(self.step, str):
            return self.step
        if hasattr(self.step, 'STEP_NAME'):
            return self.step.STEP_NAME
        if hasattr(self.step, 'name'):
            return self.step.name
        return str(self.step)
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Check if step is complete for this scan."""
        from ..core.statusreport import create_scan_status_report
        report = create_scan_status_report(scan, check_all=False)
        is_complete = report.is_step_complete(self._step_name)
        return is_complete if self.present else not is_complete
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Check if step is complete for any scan in subject."""
        for scan_id, scan in subject.fetal.scans.items():
            if self.evaluate_scan(scan):
                return True
        for scan_id, scan in subject.neonatal.scans.items():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def description(self) -> str:
        status = "complete" if self.present else "missing"
        return f"step '{self._step_name}' is {status}"


class ScanTypeCondition(FilterCondition):
    """Filter by scan type (fetal/neonatal)."""
    
    def __init__(self, scan_type: Literal["fetal", "neonatal"]):
        self.scan_type = scan_type
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        return scan.scan_type == self.scan_type
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Check if subject has any scan of this type."""
        if self.scan_type == "fetal":
            return len(subject.fetal.scans) > 0
        else:
            return len(subject.neonatal.scans) > 0
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Check if the DataFrame row matches the scan type."""
        if 'scan_type' not in row.index:
            return True
        return row['scan_type'] == self.scan_type
    
    def description(self) -> str:
        return f"scan_type == '{self.scan_type}'"


class ModalityCondition(FilterCondition):
    """Filter by scan modality."""
    
    def __init__(self, modality: str):
        self.modality = modality
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        scan_modality = getattr(scan, 'modality', None)
        if scan_modality is None:
            return False
        # Handle both string and enum modality
        if hasattr(scan_modality, 'value'):
            return scan_modality.value == self.modality
        return str(scan_modality) == self.modality
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        for scan in subject.fetal.scans.values():
            if self.evaluate_scan(scan):
                return True
        for scan in subject.neonatal.scans.values():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def description(self) -> str:
        return f"modality == '{self.modality}'"


_VALID_OPERATORS = ('>', '<', '>=', '<=', '==', '!=')
_VALID_AGE_UNITS = ('days', 'weeks', 'months', 'years')
def _validate_operator_and_unit(operator: str, unit: str) -> None:
    if operator not in _VALID_OPERATORS:
        raise ValueError(f"Invalid operator: {operator}")
    if unit not in _VALID_AGE_UNITS:
        raise ValueError(f"Invalid unit: {unit}. Must be one of: days, weeks, months, years")


def _weeks_to_unit(weeks_value: float, unit: str, age_obj: Optional[Any] = None) -> Optional[float]:
    """Convert a value expressed in weeks to the requested unit.

    If an Age object is available, its constants are preferred.
    Returns None if unit is unsupported.
    """
    if unit == 'weeks':
        return weeks_value

    # Prefer constants from the provided Age instance
    if age_obj is not None:
        try:
            if unit == 'days':
                return weeks_value * age_obj.DAYS_PER_WEEK
            if unit == 'months':
                return weeks_value / age_obj.WEEKS_PER_MONTH
            if unit == 'years':
                return weeks_value / (age_obj.WEEKS_PER_MONTH * age_obj.MONTHS_PER_YEAR)
        except Exception:
            return None

    # Fallback: import Age for conversion constants
    from ..core.domain_entities.age import Age

    if unit == 'days':
        return weeks_value * Age.DAYS_PER_WEEK
    if unit == 'months':
        return weeks_value / Age.WEEKS_PER_MONTH
    if unit == 'years':
        return weeks_value / (Age.WEEKS_PER_MONTH * Age.MONTHS_PER_YEAR)
    return None
class GestationalAgeCondition(FilterCondition):
    """Filter by gestational age with support for different age units."""


    
    def __init__(self, operator: str, value: float, unit: str = "weeks"):
        """
        Args:
            operator: One of '>', '<', '>=', '<=', '==', '!='
            value: Age value to compare against
            unit: Unit for the value ('days', 'weeks', 'months', 'years')
        """
        _validate_operator_and_unit(operator, unit)
        
        self.operator = operator
        self.value = value
        self.unit = unit
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        # Try to get the Age object
        age_obj = getattr(scan, 'age', None)
        if age_obj is None:
            return False
        
        # Get gestational age in the requested unit
        try:
            weeks_value = age_obj.gestational_age
            if weeks_value is None:
                return False
            age_value = _weeks_to_unit(weeks_value, self.unit, age_obj=age_obj)
            if age_value is None:
                return False
        except (AttributeError, TypeError):
            return False
        
        # Apply the operator
        if self.operator == '>':
            return age_value > self.value
        elif self.operator == '<':
            return age_value < self.value
        elif self.operator == '>=':
            return age_value >= self.value
        elif self.operator == '<=':
            return age_value <= self.value
        elif self.operator == '==':
            return age_value == self.value
        elif self.operator == '!=':
            return age_value != self.value
        return False
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        # Check if any scan in the subject matches
        for scan in subject.fetal.scans.values():
            if self.evaluate_scan(scan):
                return True
        for scan in subject.neonatal.scans.values():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Check if the DataFrame row matches the gestational age condition."""
        if 'scan_age' not in row.index:
            return True
        
        try:
            # In feature DataFrames, scan_age is already normalized (in weeks)
            weeks_value = float(row['scan_age'])
            age_value = _weeks_to_unit(weeks_value, self.unit)
            if age_value is None:
                return False
            
            # Apply the operator
            if self.operator == '>':
                return age_value > self.value
            elif self.operator == '<':
                return age_value < self.value
            elif self.operator == '>=':
                return age_value >= self.value
            elif self.operator == '<=':
                return age_value <= self.value
            elif self.operator == '==':
                return age_value == self.value
            elif self.operator == '!=':
                return age_value != self.value
        except (ValueError, TypeError, KeyError):
            return False
        
        return False
    
    def description(self) -> str:
        return f"GA {self.operator} {self.value} {self.unit}"


class PostNatalAgeCondition(FilterCondition):
    """Filter by postnatal age with support for different age units."""
    
    def __init__(self, operator: str, value: float, unit: str = "weeks"):
        """
        Args:
            operator: One of '>', '<', '>=', '<=', '==', '!='
            value: Age value to compare against
            unit: Unit for the value ('days', 'weeks', 'months', 'years')
        """
        _validate_operator_and_unit(operator, unit)
        
        self.operator = operator
        self.value = value
        self.unit = unit
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        # PostNatal age only applies to neonatal scans
        if scan.scan_type != "neonatal":
            return False
        
        # Try to get the Age object
        age_obj = getattr(scan, 'age', None)
        if age_obj is None:
            return False
        
        # Get postnatal age in the requested unit
        try:
            weeks_value = age_obj.postnatal_age
            if weeks_value is None:
                return False
            age_value = _weeks_to_unit(weeks_value, self.unit, age_obj=age_obj)
            if age_value is None:
                return False
        except (AttributeError, TypeError):
            return False
        
        # Apply the operator
        if self.operator == '>':
            return age_value > self.value
        elif self.operator == '<':
            return age_value < self.value
        elif self.operator == '>=':
            return age_value >= self.value
        elif self.operator == '<=':
            return age_value <= self.value
        elif self.operator == '==':
            return age_value == self.value
        elif self.operator == '!=':
            return age_value != self.value
        return False
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        # Only check neonatal scans for postnatal age
        for scan in subject.neonatal.scans.values():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def description(self) -> str:
        return f"Postnatal Age {self.operator} {self.value} {self.unit}"


class AgeAtBirthCondition(FilterCondition):
    """Filter by age at birth ( gestational age at birth ) - subject level filter."""
    
    def __init__(self, operator: str, value: float, unit: str = "weeks"):
        """
        Args:
            operator: One of '>', '<', '>=', '<=', '==', '!='
            value: Age value to compare against
            unit: Unit for the value ('days', 'weeks', 'months', 'years')
        """
        _validate_operator_and_unit(operator, unit)
        
        self.operator = operator
        self.value = value
        self.unit = unit
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SUBJECT
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        # Age at birth is a subject-level attribute
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        # Get age at birth from subject
        ga_at_birth = getattr(subject, 'ga_at_birth', None)
        if ga_at_birth is None:
            return False
        
        # Convert to the requested unit
        age_value = _weeks_to_unit(ga_at_birth, self.unit)
        if age_value is None:
            return False
        
        # Apply the operator
        if self.operator == '>':
            return age_value > self.value
        elif self.operator == '<':
            return age_value < self.value
        elif self.operator == '>=':
            return age_value >= self.value
        elif self.operator == '<=':
            return age_value <= self.value
        elif self.operator == '==':
            return age_value == self.value
        elif self.operator == '!=':
            return age_value != self.value
        return False
    
    def description(self) -> str:
        return f"Age at Birth {self.operator} {self.value} {self.unit}"


# =============================================================================
# Subject-level filter conditions
# =============================================================================

class FindingCondition(FilterCondition):
    """Filter by clinical finding."""
    
    def __init__(self, 
                 identifier: Optional[str] = None,
                 finding_type: Optional[Type] = None,
                 brain_region: Optional[str] = None,
                 has_any: bool = True):
        """
        Args:
            identifier: Finding identifier/name to match
            finding_type: Type/class of finding to match
            brain_region: Brain region to match
            has_any: If True, include subjects with the finding.
                    If False, exclude subjects with the finding.
        """
        self.identifier = identifier
        self.finding_type = finding_type
        self.brain_region = brain_region
        self.has_any = has_any
        
        try:
            self.validate()
        except ValueError as e:
            raise ValueError(f"Invalid FindingCondition: {str(e)}")
            
        if identifier is None and finding_type is None and brain_region is None:
            raise ValueError("At least one of identifier, finding_type, or brain_region must be provided")
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SUBJECT
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        # Findings are subject-level, so scan evaluation always returns True
        # The actual filtering happens at subject level
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        if not hasattr(subject, 'get_findings'):
            return not self.has_any  # No findings = no match
        
        findings = subject.get_findings()
        
        for finding in findings:
            match = True
            
            if self.identifier is not None:
                # Handle class with IDENTIFIER attribute
                target_id = self.identifier
                if hasattr(self.identifier, 'IDENTIFIER'):
                    target_id = self.identifier.IDENTIFIER
                match = match and (finding.identifier == target_id)
            
            if self.finding_type is not None:
                if isinstance(self.finding_type, str):
                    match = match and (finding.__class__.__name__ == self.finding_type)
                else:
                    match = match and isinstance(finding, self.finding_type)
            
            if self.brain_region is not None:
                finding_region = getattr(finding, 'region', None)
                if finding_region is None:
                    match = False
                else:
                    searching_region = self.brain_region.value if hasattr(self.brain_region, 'value') else self.brain_region
                    match = match and (finding_region.value == searching_region)
            
            if match:
                return self.has_any
        
        return not self.has_any
    
    def description(self) -> str:
        parts = []
        if self.identifier:
            id_str = self.identifier
            if hasattr(self.identifier, 'IDENTIFIER'):
                id_str = self.identifier.IDENTIFIER
            parts.append(f"identifier='{id_str}'")
        if self.finding_type:
            type_str = self.finding_type
            if hasattr(self.finding_type, '__name__'):
                type_str = self.finding_type.__name__
            parts.append(f"type={type_str}")
        if self.brain_region:
            parts.append(f"region='{self.brain_region}'")
        
        has_str = "has" if self.has_any else "does not have"
        return f"subject {has_str} finding({', '.join(parts)})"

    def validate(self) -> None:
        """Validate the condition parameters."""
        if type(self.identifier) == str and self.identifier is not None:
            print_warning("Using string identifiers is not type-safe. "
                          "Consider using finding classes from predefined.py.")
        if type(self.finding_type) == str and self.finding_type is not None:
            print_warning("Using string finding_type is not type-safe. "
                          "Consider using finding classes from predefined.py.")
        if type(self.brain_region) == str and self.brain_region is not None:
            print_warning("Using string brain_region is not type-safe. "
                          "Consider using BrainRegion enum from enums.py.")

        if hasattr(self.identifier, 'finding_mark') and self.identifier is not None:
            if self.identifier.finding_mark() != FindingMark.SPECIFIC :
                print_error(f"Identifier {self.identifier} has to be marked as SPECIFIC.")
                print_error(f"Use the parameter 'finding_type' for GENERIC or ABSTRACT findings.")
                raise ValueError("Invalid identifier type for FindingCondition.")
            if self.finding_type is not None and not issubclass(self.identifier, self.finding_type):
                print_error(f"Identifier {self.identifier} is not a subclass of finding_type {self.finding_type}.")
                print_error(f"This will result in no matches.")
                raise ValueError("Mismatched identifier and finding_type for FindingCondition.")
        if hasattr(self.finding_type, 'finding_mark') and self.finding_type.finding_mark() == FindingMark.SPECIFIC and self.finding_type is not None:
            print_error(f"Finding type {self.finding_type} has to be marked as GENERIC or ABSTRACT.")
            print_error(f"Use the parameter 'identifier' for SPECIFIC findings.")
            raise ValueError("Invalid finding_type for FindingCondition.")    

class CustomCondition(FilterCondition):
    """Custom filter using a lambda/callable."""
    
    def __init__(self, 
                 func: Callable,
                 filter_level: FilterLevel = FilterLevel.SCAN,
                 desc: str = "custom condition"):
        """
        Args:
            func: Callable that takes a scan or subject and returns bool
            filter_level: Level at which the function operates
            desc: Human-readable description
        """
        self.func = func
        self._level = filter_level
        self._desc = desc
    
    @property
    def level(self) -> FilterLevel:
        return self._level
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        if self._level == FilterLevel.SCAN:
            return self.func(scan)
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        if self._level == FilterLevel.SUBJECT:
            return self.func(subject)
        # For scan-level, check if any scan matches
        for scan in subject.fetal.scans.values():
            if self.func(scan):
                return True
        for scan in subject.neonatal.scans.values():
            if self.func(scan):
                return True
        return False
    
    def description(self) -> str:
        return self._desc


class TagCondition(FilterCondition):
    """Filter by tags - scan or subject level."""
    
    def __init__(self, 
                 tag: str,
                 filter_level: FilterLevel = FilterLevel.SCAN,
                 present: bool = True):
        """
        Args:
            tag: Tag string to check for
            filter_level: Level at which to check (SCAN or SUBJECT)
            present: If True, check for tag presence; if False, check for absence
        """
        self.tag = tag
        self._level = filter_level
        self.present = present
    
    @property
    def level(self) -> FilterLevel:
        return self._level
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        has_tag = hasattr(scan, 'tags') and self.tag in getattr(scan, 'tags', [])
        return has_tag if self.present else not has_tag
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        if self._level == FilterLevel.SUBJECT:
            has_tag = hasattr(subject, 'tags') and self.tag in getattr(subject, 'tags', [])
            return has_tag if self.present else not has_tag
        # For scan-level, check if any scan has the tag
        for scan in subject.fetal.scans.values():
            if self.evaluate_scan(scan):
                return True
        for scan in subject.neonatal.scans.values():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def description(self) -> str:
        level_str = "subject" if self._level == FilterLevel.SUBJECT else "scan"
        status = "has" if self.present else "does not have"
        return f"{level_str} {status} tag '{self.tag}'"


class AnyTagCondition(FilterCondition):
    """Filter by checking if scan/subject has any of the specified tags."""
    
    def __init__(self, 
                 tags: List[str],
                 filter_level: FilterLevel = FilterLevel.SCAN):
        """
        Args:
            tags: List of tag strings to check for
            filter_level: Level at which to check (SCAN or SUBJECT)
        """
        self.tags = tags
        self._level = filter_level
    
    @property
    def level(self) -> FilterLevel:
        return self._level
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        scan_tags = getattr(scan, 'tags', [])
        return any(tag in scan_tags for tag in self.tags)
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        if self._level == FilterLevel.SUBJECT:
            subject_tags = getattr(subject, 'tags', [])
            return any(tag in subject_tags for tag in self.tags)
        # For scan-level, check if any scan has any of the tags
        for scan in subject.fetal.scans.values():
            if self.evaluate_scan(scan):
                return True
        for scan in subject.neonatal.scans.values():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def description(self) -> str:
        level_str = "subject" if self._level == FilterLevel.SUBJECT else "scan"
        return f"{level_str} has any of tags {self.tags}"


class AllTagsCondition(FilterCondition):
    """Filter by checking if scan/subject has all of the specified tags."""
    
    def __init__(self, 
                 tags: List[str],
                 filter_level: FilterLevel = FilterLevel.SCAN):
        """
        Args:
            tags: List of tag strings to check for
            filter_level: Level at which to check (SCAN or SUBJECT)
        """
        self.tags = tags
        self._level = filter_level
    
    @property
    def level(self) -> FilterLevel:
        return self._level
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        scan_tags = getattr(scan, 'tags', [])
        return all(tag in scan_tags for tag in self.tags)
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        if self._level == FilterLevel.SUBJECT:
            subject_tags = getattr(subject, 'tags', [])
            return all(tag in subject_tags for tag in self.tags)
        # For scan-level, check if any scan has all of the tags
        for scan in subject.fetal.scans.values():
            if self.evaluate_scan(scan):
                return True
        for scan in subject.neonatal.scans.values():
            if self.evaluate_scan(scan):
                return True
        return False
    
    def description(self) -> str:
        level_str = "subject" if self._level == FilterLevel.SUBJECT else "scan"
        return f"{level_str} has all tags {self.tags}"


# =============================================================================
# Feature-specific filter conditions (for DataFrame filtering)
# =============================================================================

class StructureCondition(FilterCondition):
    """Filter by brain structure (for feature data)."""
    
    def __init__(self, structure: Union[str, Any]):
        # Convert enum to string if needed
        self.structure = structure.value if hasattr(structure, 'value') else str(structure)
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Not applicable to scan objects."""
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Not applicable to subject objects."""
        return True
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Check if the DataFrame row matches the structure."""
        if 'structure' not in row.index:
            return True
        return row['structure'] == self.structure
    
    def description(self) -> str:
        return f"structure == '{self.structure}'"


class HemisphereCondition(FilterCondition):
    """Filter by hemisphere (for feature data)."""
    
    def __init__(self, hemisphere: Union[str, Any]):
        # Convert enum to string if needed
        self.hemisphere = hemisphere.value if hasattr(hemisphere, 'value') else str(hemisphere)
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Not applicable to scan objects."""
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Not applicable to subject objects."""
        return True
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Check if the DataFrame row matches the hemisphere."""
        if 'hemisphere' not in row.index:
            return True
        return row['hemisphere'] == self.hemisphere
    
    def description(self) -> str:
        return f"hemisphere == '{self.hemisphere}'"


class FeatureCondition(FilterCondition):
    """Filter by feature name (for feature data)."""
    
    def __init__(self, feature: str):
        self.feature = feature
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SCAN
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Not applicable to scan objects."""
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Not applicable to subject objects."""
        return True
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Check if the DataFrame row matches the feature."""
        if 'feature' not in row.index:
            return True
        return row['feature'] == self.feature
    
    def description(self) -> str:
        return f"feature == '{self.feature}'"


class SubjectIDsCondition(FilterCondition):
    """Filter by list of subject IDs (for feature data)."""
    
    def __init__(self, subject_ids: List[str]):
        self.subject_ids = subject_ids
    
    @property
    def level(self) -> FilterLevel:
        return FilterLevel.SUBJECT
    
    def evaluate_scan(self, scan: 'Scan') -> bool:
        """Not applicable to scan objects."""
        return True
    
    def evaluate_subject(self, subject: 'Subject') -> bool:
        """Check if subject ID is in the list."""
        return subject.id in self.subject_ids
    
    def evaluate_dataframe_row(self, row: 'Series') -> bool:
        """Check if the DataFrame row's subject ID is in the list."""
        if 'subject_id' not in row.index:
            return True
        return row['subject_id'] in self.subject_ids
    
    def description(self) -> str:
        if len(self.subject_ids) <= 3:
            return f"subject_id in [{', '.join(self.subject_ids)}]"
        return f"subject_id in [{len(self.subject_ids)} subjects]"


# =============================================================================
# Convenience factory functions
# =============================================================================

def has_step(step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> StepCompleteCondition:
    """Create a condition that checks if a pipeline step is complete."""
    return StepCompleteCondition(step, present=True)


def missing_step(step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> StepCompleteCondition:
    """Create a condition that checks if a pipeline step is missing."""
    return StepCompleteCondition(step, present=False)


def scan_type(st: Literal["fetal", "neonatal"]) -> ScanTypeCondition:
    """Create a condition that filters by scan type."""
    return ScanTypeCondition(st)


def modality(mod: str) -> ModalityCondition:
    """Create a condition that filters by modality."""
    return ModalityCondition(mod)


# Gestational Age Helper Functions
def ga_greater_than(value: float, unit: str = "weeks") -> GestationalAgeCondition:
    """Create a condition: gestational age > value."""
    return GestationalAgeCondition('>', value, unit)


def ga_less_than(value: float, unit: str = "weeks") -> GestationalAgeCondition:
    """Create a condition: gestational age < value."""
    return GestationalAgeCondition('<', value, unit)


def ga_between(min_value: float, max_value: float, unit: str = "weeks") -> FilterExpression:
    """Create a condition: min_value <= gestational age <= max_value."""
    return GestationalAgeCondition('>=', min_value, unit) & GestationalAgeCondition('<=', max_value, unit)


def ga_equal_to(value: float, unit: str = "weeks") -> GestationalAgeCondition:
    """Create a condition: gestational age == value."""
    return GestationalAgeCondition('==', value, unit)


def ga_not_equal_to(value: float, unit: str = "weeks") -> GestationalAgeCondition:
    """Create a condition: gestational age != value."""
    return GestationalAgeCondition('!=', value, unit)

# Postnatal Age Helper Functions
def pna_greater_than(value: float, unit: str = "weeks") -> PostNatalAgeCondition:
    """Create a condition: postnatal age > value."""
    return PostNatalAgeCondition('>', value, unit)


def pna_less_than(value: float, unit: str = "weeks") -> PostNatalAgeCondition:
    """Create a condition: postnatal age < value."""
    return PostNatalAgeCondition('<', value, unit)


def pna_between(min_value: float, max_value: float, unit: str = "weeks") -> FilterExpression:
    """Create a condition: min_value <= postnatal age <= max_value."""
    return PostNatalAgeCondition('>=', min_value, unit) & PostNatalAgeCondition('<=', max_value, unit)


def pna_equal_to(value: float, unit: str = "weeks") -> PostNatalAgeCondition:
    """Create a condition: postnatal age == value."""
    return PostNatalAgeCondition('==', value, unit)


def pna_not_equal_to(value: float, unit: str = "weeks") -> PostNatalAgeCondition:
    """Create a condition: postnatal age != value."""
    return PostNatalAgeCondition('!=', value, unit)

# Age at Birth Helper Functions
def aab_greater_than(value: float, unit: str = "weeks") -> AgeAtBirthCondition:
    """Create a condition: age at birth > value."""
    return AgeAtBirthCondition('>', value, unit)


def aab_less_than(value: float, unit: str = "weeks") -> AgeAtBirthCondition:
    """Create a condition: age at birth < value."""
    return AgeAtBirthCondition('<', value, unit)


def aab_between(min_value: float, max_value: float, unit: str = "weeks") -> FilterExpression:
    """Create a condition: min_value <= age at birth <= max_value."""
    return AgeAtBirthCondition('>=', min_value, unit) & AgeAtBirthCondition('<=', max_value, unit)


def aab_equal_to(value: float, unit: str = "weeks") -> AgeAtBirthCondition:
    """Create a condition: age at birth == value."""
    return AgeAtBirthCondition('==', value, unit)


def aab_not_equal_to(value: float, unit: str = "weeks") -> AgeAtBirthCondition:
    """Create a condition: age at birth != value."""
    return AgeAtBirthCondition('!=', value, unit)


def has_finding(identifier: Optional[str] = None,
                finding_type: Optional[Type] = None,
                brain_region: Optional[str] = None) -> FindingCondition:
    """Create a condition that checks for a finding."""
    return FindingCondition(identifier=identifier, finding_type=finding_type, 
                           brain_region=brain_region, has_any=True)


def not_has_finding(identifier: Optional[str] = None,
                    finding_type: Optional[Type] = None,
                    brain_region: Optional[str] = None) -> FindingCondition:
    """Create a condition that excludes a finding."""
    return FindingCondition(identifier=identifier, finding_type=finding_type,
                           brain_region=brain_region, has_any=False)



def has_any_findings() -> FindingCondition:
    """Create a condition that selects subjects/scans with any findings."""
    return FindingCondition(identifier=None, finding_type=None, brain_region=None, has_any=True)


def matches_custom(func: Callable, 
                   level: FilterLevel = FilterLevel.SCAN,
                   description: str = "custom") -> CustomCondition:
    """Create a custom filter condition with a user-provided function."""
    return CustomCondition(func, level, description)


def custom(func: Callable, 
           level: FilterLevel = FilterLevel.SCAN,
           description: str = "custom") -> CustomCondition:
    """Create a custom filter condition."""
    return CustomCondition(func, level, description)


# Tag filtering convenience functions
def has_tag(tag: str, level: FilterLevel = FilterLevel.SCAN) -> TagCondition:
    """
    Create a condition that checks if a scan or subject has a specific tag.
    
    Args:
        tag: Tag string to check for
        level: FilterLevel.SCAN to check scans, FilterLevel.SUBJECT to check subjects
        
    Returns:
        TagCondition that evaluates to True if the tag is present
        
    Example:
        # Filter scans that have the tag "high_quality"
        filtered = cohort.where(has_tag("high_quality"))
        
        # Filter subjects that have the tag "control_group"
        filtered = cohort.where(has_tag("control_group", level=FilterLevel.SUBJECT))
    """
    return TagCondition(tag, level, present=True)


def not_has_tag(tag: str, level: FilterLevel = FilterLevel.SCAN) -> TagCondition:
    """
    Create a condition that checks if a scan or subject does NOT have a specific tag.
    
    Args:
        tag: Tag string to check for absence
        level: FilterLevel.SCAN to check scans, FilterLevel.SUBJECT to check subjects
        
    Returns:
        TagCondition that evaluates to True if the tag is absent
    """
    return TagCondition(tag, level, present=False)


def has_any_tag(tags: List[str], level: FilterLevel = FilterLevel.SCAN) -> AnyTagCondition:
    """
    Create a condition that checks if a scan or subject has any of the specified tags.
    
    Args:
        tags: List of tag strings to check for
        level: FilterLevel.SCAN to check scans, FilterLevel.SUBJECT to check subjects
        
    Returns:
        AnyTagCondition that evaluates to True if any of the tags are present
        
    Example:
        # Filter scans that have either "control" or "test" tag
        filtered = cohort.where(has_any_tag(["control", "test"]))
    """
    return AnyTagCondition(tags, level)


def has_all_tags(tags: List[str], level: FilterLevel = FilterLevel.SCAN) -> AllTagsCondition:
    """
    Create a condition that checks if a scan or subject has all of the specified tags.
    
    Args:
        tags: List of tag strings to check for
        level: FilterLevel.SCAN to check scans, FilterLevel.SUBJECT to check subjects
        
    Returns:
        AllTagsCondition that evaluates to True if all of the tags are present
        
    Example:
        # Filter scans that have both "approved" and "validated" tags
        filtered = cohort.where(has_all_tags(["approved", "validated"]))
    """
    return AllTagsCondition(tags, level)


# Feature-specific convenience functions
def structure(struct: Union[str, Any]) -> StructureCondition:
    """Create a condition that filters by brain structure."""
    return StructureCondition(struct)


def hemisphere(hem: Union[str, Any]) -> HemisphereCondition:
    """Create a condition that filters by hemisphere."""
    return HemisphereCondition(hem)


def feature(feat: str) -> FeatureCondition:
    """Create a condition that filters by feature name."""
    return FeatureCondition(feat)


def subject_ids(ids: List[str]) -> SubjectIDsCondition:
    """Create a condition that filters by subject IDs."""
    return SubjectIDsCondition(ids)


# =============================================================================
# Filter result classes
# =============================================================================

@dataclass
class FilterResult:
    """Result of applying a filter to a cohort."""
    original_count: int
    filtered_count: int
    removed_count: int
    condition_description: str
    
    @property
    def retention_rate(self) -> float:
        """Percentage of items retained."""
        if self.original_count == 0:
            return 0.0
        return (self.filtered_count / self.original_count) * 100


def _filter_subject_scans(subject: 'Subject', 
                         condition: FilterCondition,
                         scan_type_filter: Optional[Literal["fetal", "neonatal"]] = None
                         ) -> Optional['Subject']:
    """
    Create a copy of a subject with only the scans that match the condition.
    
    Args:
        subject: Subject to filter scans from
        condition: Filter condition to apply
        scan_type_filter: Optional filter for specific scan type
    
    Returns:
        Subject with only matching scans, or None if no scans match
    """
    # Create a shallow copy of the subject
    filtered_subject = copy.deepcopy(subject)
    has_any_matching_scan = False
    
    # Filter fetal scans
    if scan_type_filter is None or scan_type_filter == "fetal":
        matching_fetal_scans = {}
        for scan_id, scan in subject.fetal.scans.items():
            if condition.evaluate_scan(scan):
                matching_fetal_scans[scan_id] = scan
                has_any_matching_scan = True
        
        # Replace fetal scans with matching ones
        filtered_subject.fetal.scans = matching_fetal_scans
    
    # Filter neonatal scans
    if scan_type_filter is None or scan_type_filter == "neonatal":
        matching_neonatal_scans = {}
        for scan_id, scan in subject.neonatal.scans.items():
            if condition.evaluate_scan(scan):
                matching_neonatal_scans[scan_id] = scan
                has_any_matching_scan = True
        
        # Replace neonatal scans with matching ones
        filtered_subject.neonatal.scans = matching_neonatal_scans
    
    # Return None if no scans match
    return filtered_subject if has_any_matching_scan else None


def apply_filter_to_subjects(subjects: List['Subject'], 
                              condition: FilterCondition,
                              scan_type_filter: Optional[Literal["fetal", "neonatal"]] = None,
                              scan_level_filter: bool = False
                              ) -> Tuple[List['Subject'], FilterResult]:
    """
    Apply a filter condition to a list of subjects.
    
    Args:
        subjects: List of Subject instances
        condition: Filter condition to apply
        scan_type_filter: Optional filter for specific scan type
        scan_level_filter: If True, filter at scan level (only matching scans kept)
                          instead of subject level (subjects with any matching scan kept)
    
    Returns:
        Tuple of (filtered_subjects, FilterResult)
    """
    original_count = len(subjects)
    filtered_subjects = []
    
    for subject in subjects:
        if condition.level == FilterLevel.SUBJECT:
            # Subject-level condition: evaluate directly
            if condition.evaluate_subject(subject):
                filtered_subjects.append(subject)
        else:
            # Scan-level condition
            if scan_level_filter:
                # Create a new subject with only the matching scans
                filtered_subject = _filter_subject_scans(
                    subject, condition, scan_type_filter
                )
                if filtered_subject:
                    filtered_subjects.append(filtered_subject)
            else:
                # Original behavior: check if any matching scan passes
                has_match = False
                
                if scan_type_filter is None or scan_type_filter == "fetal":
                    for scan in subject.fetal.scans.values():
                        if condition.evaluate_scan(scan):
                            has_match = True
                            break
                
                if not has_match and (scan_type_filter is None or scan_type_filter == "neonatal"):
                    for scan in subject.neonatal.scans.values():
                        if condition.evaluate_scan(scan):
                            has_match = True
                            break
                
                if has_match:
                    filtered_subjects.append(subject)
    
    result = FilterResult(
        original_count=original_count,
        filtered_count=len(filtered_subjects),
        removed_count=original_count - len(filtered_subjects),
        condition_description=condition.description()
    )
    
    return filtered_subjects, result
