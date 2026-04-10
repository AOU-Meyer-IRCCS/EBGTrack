"""
Requirement classes for pipeline steps.

This module provides InputRequirement and OutputRequirement classes that define
what data is needed by a pipeline step and what data is expected to be produced.
These classes are used by the status reporting system to validate step execution.
"""

import os
import glob
import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union, TYPE_CHECKING, Callable
from enum import Enum
from ...utils.validation import validate_file_exists, validate_directory_exists

from ...utils.print_utils import print_error, print_file, print_warning

if TYPE_CHECKING:
    from .pipeline import PipelineStep


class RequirementStatus(Enum):
    """Status of a requirement validation."""
    SATISFIED = "satisfied"      # All required files found
    MISSING = "missing"          # No files found
    PARTIAL = "partial"          # Some files found (for multi-pattern requirements)
    OPTIONAL_MISSING = "optional_missing"  # Optional requirement not found


def resolve_pattern(pattern: str, context: Optional[Dict[str, str]] = None) -> str:
    """
    Resolve a pattern with optional context variables.
    
    Supports placeholders like {base_name}, {scan_id}, etc.
    If context is None or placeholder not found, returns pattern as-is.
    
    Args:
        pattern: Pattern string with optional {placeholder} syntax
        context: Dictionary mapping placeholder names to values
        
    Returns:
        Resolved pattern string
    """
    if not context:
        return pattern
    
    result = pattern
    for key, value in context.items():
        result = result.replace(f"{{{key}}}", str(value))
    return result


class OutputFinder:
    """
    Utility class to find output files from a step.
    
    Can work both statically (using step class) and dynamically (using step instance).
    """
    
    @staticmethod
    def find_outputs(
        step_class: type,
        output_dir: str,
        context: Optional[Dict[str, str]] = None,
        requirement_name: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """
        Find output files for a step class.
        
        Args:
            step_class: The PipelineStep class (not instance)
            output_dir: Directory to search for outputs
            context: Optional context for pattern resolution (e.g., {"base_name": "scan1"})
            requirement_name: If specified, only find files for this requirement
            
        Returns:
            Dictionary mapping requirement names to lists of found file paths
        """
        if not hasattr(step_class, 'get_output_requirements'):
            return {}
        
        # Get requirements from class method
        output_reqs = step_class.get_output_requirements()
        
        results = {}
        for req in output_reqs:
            if requirement_name and req.name != requirement_name:
                continue
                
            # Resolve pattern with context
            pattern = resolve_pattern(req.file_pattern, context)
            pattern_path = os.path.join(output_dir, pattern)
            
            found_files = glob.glob(pattern_path)
            
            # Apply exclude pattern if specified
            if req.exclude_pattern and found_files:
                exclude = resolve_pattern(req.exclude_pattern, context)
                exclude_path = os.path.join(output_dir, exclude)
                exclude_files = set(glob.glob(exclude_path))
                found_files = [f for f in found_files if f not in exclude_files]
            
            results[req.name] = found_files
        
        return results
    
    @staticmethod
    def get_primary_output(
        step_class: type,
        output_dir: str,
        context: Optional[Dict[str, str]] = None
    ) -> Optional[str]:
        """
        Get the primary output file for a step.
        
        Args:
            step_class: The PipelineStep class
            output_dir: Directory to search
            context: Optional context for pattern resolution
            
        Returns:
            Path to primary output file, or None if not found
        """
        output_reqs = step_class.get_output_requirements()
        
        # Find primary requirement
        for req in output_reqs:
            if req.is_primary:
                pattern = resolve_pattern(req.file_pattern, context)
                pattern_path = os.path.join(output_dir, pattern)
                found = glob.glob(pattern_path)
                if found:
                    return found[0]
        
        # Fallback to first found file
        for req in output_reqs:
            pattern = resolve_pattern(req.file_pattern, context)
            pattern_path = os.path.join(output_dir, pattern)
            found = glob.glob(pattern_path)
            if found:
                return found[0]
        
        return None
    
    @staticmethod
    def get_output_dir(step_class: type, base_dir: str) -> str:
        """Get the output directory for a step class."""
        return os.path.join(base_dir, step_class.STEP_NAME)


@dataclass
class InputRequirement:
    """
    Defines an input requirement for a pipeline step.
    
    Supports pattern matching with optional context variables for dynamic file names.
    """
    name: str
    file_pattern: str  # Glob pattern for expected files
    source_step: Optional[str] = None  # Which step produces this data (use STEP_NAME)
    source_folder: Optional[str] = None  # Specific folder to search (relative to scan dir)
    exclude_pattern: Optional[str] = None  # Pattern to exclude from matches
    required: bool = True  # If False, this is an optional requirement
    description: str = ""
    min_files: int = 1  # Minimum number of files required
    max_files: Optional[int] = None  # Maximum number of files allowed (None = unlimited)
    
    # Runtime state
    found: bool = False
    found_files: List[str] = field(default_factory=list)
    status: RequirementStatus = RequirementStatus.MISSING
    context: Optional[Dict[str, str]] = None  # Context for pattern resolution
    
    @property
    def pattern(self) -> str:
        """Alias for file_pattern."""
        return self.file_pattern
    
    def __post_init__(self):
        if self.found_files is None:
            self.found_files = []
    
    def validate(self, base_dir: str, step_outputs: Optional[Dict[str, str]] = None, 
                 context: Optional[Dict[str, str]] = None) -> RequirementStatus:
        """
        Validate this requirement by searching for required files.
        
        Args:
            base_dir: Base directory for the scan
            step_outputs: Dictionary mapping step names to their output directories
            context: Optional context for pattern resolution (e.g., {"base_name": "scan1"})
            
        Returns:
            RequirementStatus indicating validation result
        """
        step_outputs = step_outputs or {}
        self.context = context
        search_dirs = []
        
        # Determine search directory with fallback logic
        if self.source_step and self.source_step in step_outputs:
            search_dirs.append(step_outputs[self.source_step])
        elif self.source_step:
            # Try to construct path from source_step name
            search_dirs.append(os.path.join(base_dir, self.source_step))
        
        if self.source_folder:
            search_dirs.append(os.path.join(base_dir, self.source_folder))
        
        if not search_dirs:
            # Import here to avoid circular import
            try:
                from .pipeline_steps import InputSequencesStep
                search_dirs.append(os.path.join(base_dir, InputSequencesStep.STEP_NAME))
            except ImportError:
                search_dirs.append(os.path.join(base_dir, "input_sequences"))
        
        # Resolve pattern with context
        pattern = resolve_pattern(self.file_pattern, context)
        
        # Search for files
        self.found_files = []
        for search_dir in search_dirs:
            if validate_directory_exists(search_dir):
                pattern_path = os.path.join(search_dir, pattern)
                matching_files = glob.glob(pattern_path)
                self.found_files.extend(matching_files)
        
        # Apply exclude pattern if specified
        if self.exclude_pattern and self.found_files:
            exclude = resolve_pattern(self.exclude_pattern, context)
            exclude_files = set()
            for search_dir in search_dirs:
                if validate_directory_exists(search_dir):
                    exclude_path = os.path.join(search_dir, exclude)
                    exclude_files.update(glob.glob(exclude_path))
            self.found_files = [f for f in self.found_files if f not in exclude_files]
        
        # Remove duplicates while preserving order
        seen = set()
        unique_files = []
        for f in self.found_files:
            if f not in seen:
                seen.add(f)
                unique_files.append(f)
        self.found_files = unique_files
        
        # Determine status
        num_files = len(self.found_files)
        self.found = num_files >= self.min_files
        
        if num_files == 0:
            self.status = RequirementStatus.OPTIONAL_MISSING if not self.required else RequirementStatus.MISSING
        elif num_files < self.min_files:
            self.status = RequirementStatus.PARTIAL
        elif self.max_files and num_files > self.max_files:
            self.status = RequirementStatus.PARTIAL  # Too many files
        else:
            self.status = RequirementStatus.SATISFIED
        
        return self.status
    
    def is_satisfied(self) -> bool:
        """Check if requirement is satisfied (or optional and missing)."""
        return self.status in (RequirementStatus.SATISFIED, RequirementStatus.OPTIONAL_MISSING)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "file_pattern": self.file_pattern,
            "source_step": self.source_step,
            "source_folder": self.source_folder,
            "exclude_pattern": self.exclude_pattern,
            "required": self.required,
            "description": self.description,
            "min_files": self.min_files,
            "max_files": self.max_files,
            "found": self.found,
            "found_files": self.found_files,
            "status": self.status.value
        }


@dataclass
class OutputRequirement:
    """
    Defines an expected output for a pipeline step.
    
    Used to validate that a step has completed successfully.
    Supports pattern matching with optional context variables for dynamic file names.
    """
    name: str
    file_pattern: str  # Glob pattern for expected output files
    description: str = ""
    exclude_pattern: Optional[str] = None  # Pattern to exclude from matches
    min_files: int = 1  # Minimum number of files expected
    max_files: Optional[int] = None  # Maximum number of files expected (None = unlimited)
    critical: bool = True  # If True, step is considered failed if this output is missing
    is_primary: bool = False  # If True, this is the primary output of the step
    
    # Runtime state
    found: bool = False
    found_files: List[str] = field(default_factory=list)
    status: RequirementStatus = RequirementStatus.MISSING
    context: Optional[Dict[str, str]] = None  # Context for pattern resolution
    
    @property
    def pattern(self) -> str:
        """Alias for file_pattern."""
        return self.file_pattern
    
    def __post_init__(self):
        if self.found_files is None:
            self.found_files = []
    
    def validate(self, output_dir: str, context: Optional[Dict[str, str]] = None) -> RequirementStatus:
        """
        Validate this output requirement by checking for expected files.
        
        Args:
            output_dir: Output directory to check
            context: Optional context for pattern resolution (e.g., {"base_name": "scan1"})
            
        Returns:
            RequirementStatus indicating validation result
        """
        self.found_files = []
        self.context = context
        
        if not validate_directory_exists(output_dir):
            self.found = False
            self.status = RequirementStatus.MISSING if self.critical else RequirementStatus.OPTIONAL_MISSING
            return self.status
        
        # Resolve pattern with context
        pattern = resolve_pattern(self.file_pattern, context)
        
        # Search for output files
        pattern_path = os.path.join(output_dir, pattern)
        self.found_files = glob.glob(pattern_path)
        
        # Apply exclude pattern if specified
        if self.exclude_pattern and self.found_files:
            exclude = resolve_pattern(self.exclude_pattern, context)
            exclude_path = os.path.join(output_dir, exclude)
            exclude_files = set(glob.glob(exclude_path))
            self.found_files = [f for f in self.found_files if f not in exclude_files]
        
        # Determine status
        num_files = len(self.found_files)
        self.found = num_files >= self.min_files
        
        if num_files == 0:
            self.status = RequirementStatus.MISSING if self.critical else RequirementStatus.OPTIONAL_MISSING
        elif num_files < self.min_files:
            self.status = RequirementStatus.PARTIAL
        elif self.max_files and num_files > self.max_files:
            self.status = RequirementStatus.PARTIAL
        else:
            self.status = RequirementStatus.SATISFIED
        
        return self.status
    
    def is_satisfied(self) -> bool:
        """Check if output requirement is satisfied."""
        return self.status == RequirementStatus.SATISFIED
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "file_pattern": self.file_pattern,
            "description": self.description,
            "exclude_pattern": self.exclude_pattern,
            "min_files": self.min_files,
            "max_files": self.max_files,
            "critical": self.critical,
            "is_primary": self.is_primary,
            "found": self.found,
            "found_files": self.found_files,
            "status": self.status.value
        }


class StepStatus(Enum):
    """Status of a pipeline step execution."""
    NOT_STARTED = "not_started"      # Step has not been run
    IN_PROGRESS = "in_progress"      # Step is currently running (partial outputs)
    COMPLETED = "completed"          # Step completed successfully
    FAILED = "failed"                # Step failed (missing critical outputs)
    SKIPPED = "skipped"              # Step was skipped (e.g., conditional step)
    INPUTS_MISSING = "inputs_missing"  # Cannot run because inputs are missing


@dataclass
class StepValidationResult:
    """Result of validating a pipeline step's inputs and outputs."""
    step_name: str
    status: StepStatus
    input_validations: List[InputRequirement] = field(default_factory=list)
    output_validations: List[OutputRequirement] = field(default_factory=list)
    message: str = ""
    
    def __post_init__(self):
        if self.input_validations is None:
            self.input_validations = []
        if self.output_validations is None:
            self.output_validations = []
    
    @property
    def inputs_satisfied(self) -> bool:
        """Check if all inputs are satisfied."""
        return all(req.is_satisfied() for req in self.input_validations)
    
    @property
    def outputs_satisfied(self) -> bool:
        """Check if all critical outputs are present."""
        return all(req.is_satisfied() for req in self.output_validations if req.critical)
    
    @property
    def is_complete(self) -> bool:
        """Check if step is complete (all critical outputs present)."""
        return self.status == StepStatus.COMPLETED
    
    @property
    def can_run(self) -> bool:
        """Check if step can be run (all inputs satisfied)."""
        return self.inputs_satisfied
    
    def get_missing_inputs(self) -> List[str]:
        """Get list of missing input requirement names."""
        return [req.name for req in self.input_validations 
                if req.status == RequirementStatus.MISSING]
    
    def get_missing_outputs(self) -> List[str]:
        """Get list of missing output requirement names."""
        return [req.name for req in self.output_validations 
                if req.status == RequirementStatus.MISSING and req.critical]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "step_name": self.step_name,
            "status": self.status.value,
            "message": self.message,
            "inputs_satisfied": self.inputs_satisfied,
            "outputs_satisfied": self.outputs_satisfied,
            "input_validations": [req.to_dict() for req in self.input_validations],
            "output_validations": [req.to_dict() for req in self.output_validations],
            "missing_inputs": self.get_missing_inputs(),
            "missing_outputs": self.get_missing_outputs()
        }
    
    def __repr__(self) -> str:
        return f"StepValidationResult(step={self.step_name}, status={self.status.value})"


def validate_step(step: 'PipelineStep', base_dir: str, 
                  step_outputs: Optional[Dict[str, str]] = None) -> StepValidationResult:
    """
    Validate a pipeline step's inputs and outputs.
    
    Args:
        step: The pipeline step to validate
        base_dir: Base directory for the scan
        step_outputs: Dictionary mapping step names to their output directories
        
    Returns:
        StepValidationResult with validation details
    """
    step_outputs = step_outputs or {}
    

    input_reqs = step.get_input_requirements() if hasattr(step, 'get_input_requirements') else []
    output_reqs = step.get_output_requirements() if hasattr(step, 'get_output_requirements') else []
        
    # Validate inputs
    for req in input_reqs:
        req.validate(base_dir, step_outputs)
    

    output_dir = step.get_output_dir(base_dir) if hasattr(step, 'get_output_dir') else os.path.join(base_dir, step.name)
    
    # Validate outputs
    for req in output_reqs:
        req.validate(output_dir)
    
    # Determine overall status
    inputs_ok = all(req.is_satisfied() for req in input_reqs)
    outputs_ok = all(req.is_satisfied() for req in output_reqs if req.critical)
    some_outputs = any(req.found for req in output_reqs)
    
    if outputs_ok:
        status = StepStatus.COMPLETED
        message = "Step completed successfully"
    elif some_outputs:
        status = StepStatus.IN_PROGRESS
        message = "Step partially complete"
    elif not inputs_ok:
        status = StepStatus.INPUTS_MISSING
        message = f"Missing inputs: {', '.join(r.name for r in input_reqs if not r.is_satisfied())}"
    else:
        status = StepStatus.NOT_STARTED
        message = "Step has not been started"
    
    return StepValidationResult(
        step_name=step.name,
        status=status,
        input_validations=input_reqs,
        output_validations=output_reqs,
        message=message
    )
