from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union, TYPE_CHECKING
from dataclasses import dataclass, field
from pathlib import Path
import os
import glob
import shutil
from collections import defaultdict, deque

from ...utils.print_utils import *
from ...utils.io import ensure_dir_exists


@dataclass
class StepResult:
    """Result of a pipeline step execution."""
    success: bool
    outputs: Dict[str, str]  # output_name -> file_path
    metadata: Dict[str, Any]
    error_message: Optional[str] = None
    step_name: str = ""


# Import requirement classes
from .requirements import (
    InputRequirement, OutputRequirement, RequirementStatus,
    StepStatus, StepValidationResult, validate_step, OutputFinder, resolve_pattern
)


class PipelineStep(ABC):
    """Abstract base class for all pipeline steps."""
    
    # Class-level step name (should be overridden in subclasses)
    STEP_NAME: str = ""
    
    def __init__(self, name: str, description: str, input_folder: Optional[str] = None, output_folder: Optional[str] = None, input_from_step: Optional[str] = None):
        self.name = name 
        self.description = description
        self.input_folder = input_folder  # Override default input folder
        self.output_folder = output_folder or name  # Default to step name
        self.input_from_step = input_from_step  # Force input from specific step's output
        self.input_requirements: List[InputRequirement] = []
        self.output_requirements: List[OutputRequirement] = []
        self.pipeline: Optional['Pipeline'] = None  # Reference to parent pipeline
        self._context: Optional[Dict[str, str]] = None  # Context for pattern resolution
        
    def get_pipeline_config(self, key: str, default=None):
        """Get configuration from parent pipeline."""
        if self.pipeline:
            return self.pipeline.get_config(key, default)
        return default
    
    def set_context(self, context: Dict[str, str]):
        """Set context for pattern resolution (e.g., base_name from input files)."""
        self._context = context
    
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        """
        Return list of input requirements for this step.
        
        Override this in subclasses to define what inputs this step needs.
        This is a classmethod so it can be called without instantiation.
        """
        return []
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        """
        Return list of output requirements for this step.
        
        Override this in subclasses to define what outputs this step produces.
        This is a classmethod so it can be called without instantiation.
        """
        return []
    
    @classmethod
    def find_outputs(cls, output_dir: str, context: Optional[Dict[str, str]] = None,
                     requirement_name: Optional[str] = None) -> Dict[str, List[str]]:
        """
        Find output files for this step class.
        
        Args:
            output_dir: Directory to search for outputs
            context: Optional context for pattern resolution (e.g., {"base_name": "scan1"})
            requirement_name: If specified, only find files for this requirement
            
        Returns:
            Dictionary mapping requirement names to lists of found file paths
        """
        return OutputFinder.find_outputs(cls, output_dir, context, requirement_name)
    
    @classmethod
    def get_primary_output(cls, output_dir: str, context: Optional[Dict[str, str]] = None) -> Optional[str]:
        """
        Get the primary output file for this step.
        
        Args:
            output_dir: Directory to search
            context: Optional context for pattern resolution
            
        Returns:
            Path to primary output file, or None if not found
        """
        return OutputFinder.get_primary_output(cls, output_dir, context)
    
    @classmethod
    def get_step_output_dir(cls, base_dir: str) -> str:
        """Get the output directory for this step class."""
        return os.path.join(base_dir, cls.STEP_NAME)
        
    @abstractmethod
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute the pipeline step with found input requirements."""
        pass
    
    def validate(self, base_dir: str, step_outputs: Optional[Dict[str, str]] = None) -> StepValidationResult:
        """
        Validate this step's inputs and outputs.
        
        Args:
            base_dir: Base directory for the scan
            step_outputs: Dictionary mapping step names to their output directories
            
        Returns:
            StepValidationResult with validation details
        """
        return validate_step(self, base_dir, step_outputs)
        
    def check_prerequisites(self, base_dir: str, step_outputs: Dict[str, str]) -> bool:
        """Check if all required inputs are available using input requirements."""
        self.input_requirements = self.get_input_requirements()
        
        # If input_from_step is specified, override source_step for all requirements
        if self.input_from_step:
            # Normalize input_from_step: allow passing a PipelineStep class, an
            # instance, or a plain string. If a class/instance of PipelineStep is
            # provided, extract its STEP_NAME or name attribute.
            input_src = self.input_from_step
            if isinstance(input_src, type) and issubclass(input_src, PipelineStep):
                input_src_name = getattr(input_src, 'STEP_NAME', input_src.__name__)
            elif isinstance(input_src, PipelineStep):
                input_src_name = input_src.name
            else:
                input_src_name = input_src

            # Ensure we operate with a string key for directories/lookup
            input_src_name = str(input_src_name)

            print_progress(f"Step '{self.name}' will use inputs from '{input_src_name}'")
            for requirement in self.input_requirements:
                old_source_step = getattr(requirement, "source_step", None)
                old_source_folder = getattr(requirement, "source_folder", None)

                requirement.source_step = input_src_name

                # Only override source_folder when it looks like a simple "same-as-step" folder.
                # This avoids clobbering requirements that intentionally target a subfolder.
                if old_source_folder is None or old_source_folder == old_source_step:
                    requirement.source_folder = input_src_name
                # Also ensure the output directory is registered
                if input_src_name not in step_outputs:
                    step_outputs[input_src_name] = os.path.join(base_dir, input_src_name)
        
        all_found = True
        for requirement in self.input_requirements:
            status = requirement.validate(base_dir, step_outputs)
            if status not in [RequirementStatus.SATISFIED, RequirementStatus.OPTIONAL_MISSING]:
                all_found = False
                
        return all_found
        
    def is_completed(self, output_dir: str) -> bool:
        """Check if step has been completed successfully."""
        if not os.path.exists(output_dir) or not os.path.isdir(output_dir):
            return False
            
        output_requirements = self.get_output_requirements()
        
        for requirement in output_requirements:
            status = requirement.validate(output_dir)
            if status not in [RequirementStatus.SATISFIED, RequirementStatus.OPTIONAL_MISSING]:
                return False
                
        return True
        
    def should_execute(self) -> bool:
        """Determine if step should execute. Override for conditional execution."""
        return True
    
    def get_output_dir(self, base_dir: str) -> str:
        """Get the output directory for this step."""
        return os.path.join(base_dir, self.output_folder)
    
    def get_input_dir(self, base_dir: str) -> str:
        """Get the input directory for this step."""
        if self.input_folder:
            return os.path.join(base_dir, self.input_folder)
        # Import here to avoid circular import
        from .pipeline_steps import InputSequencesStep
        return os.path.join(base_dir, InputSequencesStep.STEP_NAME)


class ConditionalStep(PipelineStep):
    """Base class for steps that have execution conditions."""
    
    @abstractmethod
    def should_execute(self) -> bool:
        """Determine if step should execute."""
        pass

class Pipeline:
    """Pipeline orchestrator that manages step execution and dependencies."""
    
    def __init__(self, name: str = "default_pipeline"):
        self.name = name
        self.steps: List[PipelineStep] = []
        self.dependencies: Dict[str, List[str]] = {}
        self.step_outputs: Dict[str, str] = {}  # Track output directories
        
        # Pipeline configuration
        self.config = {
            "age": None,
            "scan_type": "fetal",
            "needs_reconstruction": True,
            "condition": "Neurotypical"
        }
        
    def set_config(self, **kwargs):
        """Set pipeline configuration parameters."""
        self.config.update(kwargs)
        
    def get_config(self, key: str, default=None):
        """Get a configuration parameter."""
        return self.config.get(key, default)

    def add_step(self, step: PipelineStep):
        """Add a step and auto-detect dependencies from input requirements."""
        self.steps.append(step)
        
        # Auto-detect dependencies from input requirements
        dependencies = []
        for req in step.get_input_requirements():
            # Optional inputs should not create hard dependencies.
            # Example: preprocessing can skip BFC and fall back to InputSequences.
            if not getattr(req, "required", True):
                continue
            if req.source_step and req.source_step not in dependencies:
                dependencies.append(req.source_step)
        
        self.dependencies[step.name] = dependencies

    def get_execution_order(self) -> List[PipelineStep]:
        """Return steps in the order they were added."""
        return self.steps
        
    def execute(self, 
                base_dir: str, 
                force_steps: Optional[List[str]] = None,
                start_from_step: Optional[str] = None,
                stop_on_error: bool = True,
                dry_run: bool = False) -> Dict[str, StepResult]:
        """Execute pipeline steps in correct order.
        
        Args:
            base_dir: Base directory containing input and output folders
            force_steps: List of step names to force re-execution even if outputs exist
            start_from_step: Name of the step to start execution from. All previous steps
                           will be skipped and their existing outputs will be used.
            stop_on_error: Whether to stop execution on first error
            dry_run: If True, validate without executing
            
        Returns:
            Dictionary mapping step names to their execution results
        """
        print_progress(f"Starting pipeline '{self.name}' execution...")
        
        if force_steps is None:
            force_steps = []
            
        # Validate step names
        valid_step_names = [step.name for step in self.steps]
        
        if force_steps:
            invalid_steps = [step_name for step_name in force_steps if step_name not in valid_step_names]
            if invalid_steps:
                error_msg = (
                    f"Invalid step names in force_steps: {invalid_steps}. "
                    f"Valid step names are: {valid_step_names}"
                )
                print_error(error_msg)
                return {
                    "validation_error": StepResult(
                        success=False,
                        outputs={},
                        metadata={},
                        error_message=error_msg,
                        step_name="validation"
                    )
                }
        
        if start_from_step and start_from_step not in valid_step_names:
            error_msg = (
                f"Invalid start_from_step: '{start_from_step}'. "
                f"Valid step names are: {valid_step_names}"
            )
            print_error(error_msg)
            return {
                "validation_error": StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=error_msg,
                    step_name="validation"
                )
            }
            
        results = {}
        execution_order = self.get_execution_order()
        
        # Determine which steps to skip based on start_from_step
        start_index = 0
        if start_from_step:
            try:
                start_index = [step.name for step in execution_order].index(start_from_step)
                if start_index > 0:
                    print_progress(f"Starting from step '{start_from_step}', skipping {start_index} previous steps")
                    # Mark outputs as available for skipped steps
                    for skip_step in execution_order[:start_index]:
                        step_output_dir = skip_step.get_output_dir(base_dir)
                        self.step_outputs[skip_step.name] = step_output_dir
                        print_progress(f"Using existing outputs from '{skip_step.name}': {step_output_dir}")
            except ValueError:
                # This shouldn't happen due to validation above, but handle it safely
                pass
        
        print_progress(f"Execution order: {[step.name for step in execution_order]}")
        if start_from_step:
            print_progress(f"Executing steps: {[step.name for step in execution_order[start_index:]]}")
        
        for idx, step in enumerate(execution_order):
            # Skip steps before start_from_step
            if idx < start_index:
                results[step.name] = StepResult(
                    success=True,
                    outputs={},
                    metadata={"skipped": True, "reason": "start_from_step"},
                    step_name=step.name
                )
                continue
                
            print_progress(f"Processing step: {step.name}")
            
            # Set pipeline reference on step
            step.pipeline = self
            
            # Check if step should execute based on its own conditions
            if isinstance(step, ConditionalStep) and not step.should_execute():
                print_progress(f"Skipping step {step.name} due to step conditions")
                results[step.name] = StepResult(
                    success=True,
                    outputs={},
                    metadata={"skipped": True, "reason": "condition_not_met"},
                    step_name=step.name
                )
                continue            
 
            should_force = step.name in force_steps
            step_output_dir = step.get_output_dir(base_dir)

            # If forced, remove the existing output directory to avoid stale outputs.
            if should_force and os.path.isdir(step_output_dir):
                # Safety: only delete within the pipeline base_dir.
                abs_base = os.path.abspath(base_dir)
                abs_out = os.path.abspath(step_output_dir)
                if abs_out.startswith(abs_base + os.sep) or abs_out == abs_base:
                    print_warning(f"Force enabled: removing existing output folder for '{step.name}': {step_output_dir}")
                    shutil.rmtree(step_output_dir)
                else:
                    print_error(
                        f"Refusing to delete output dir outside base_dir. base_dir={abs_base} output_dir={abs_out}"
                    )
                    results[step.name] = StepResult(
                        success=False,
                        outputs={},
                        metadata={},
                        error_message="Unsafe force-step output deletion blocked",
                        step_name=step.name,
                    )
                    if stop_on_error:
                        break
                    continue
            
            # Create output directory
            ensure_dir_exists(step_output_dir)
            self.step_outputs[step.name] = step_output_dir
            
            # Check if step is already completed
            if step.is_completed(step_output_dir) and not should_force:
                print_success(f"Step {step.name} already completed")
                results[step.name] = StepResult(
                    success=True,
                    outputs={},
                    metadata={"already_completed": True},
                    step_name=step.name
                )
                continue
            
            # Check prerequisites
            if not step.check_prerequisites(base_dir, self.step_outputs):
                error_msg = f"Prerequisites not met for step {step.name}"
                print_error(error_msg)
                results[step.name] = StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=error_msg,
                    step_name=step.name
                )
                if stop_on_error:
                    break
                continue
            
            # Execute step
            if dry_run:
                print_progress(f"DRY RUN: Would execute step {step.name}")
                results[step.name] = StepResult(
                    success=True,
                    outputs={},
                    metadata={"dry_run": True},
                    step_name=step.name
                )
                continue
                
            try:
                result = step.execute(step_output_dir, step.input_requirements)
                result.step_name = step.name
                results[step.name] = result
                
                if result.success:
                    print_success(f"Step {step.name} completed successfully")
                else:
                    print_error(f"Step {step.name} failed: {result.error_message}")
                    if stop_on_error:
                        break
                        
            except Exception as e:
                error_msg = f"Unexpected error in step {step.name}: {str(e)}"
                print_error(error_msg)
                results[step.name] = StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=error_msg,
                    step_name=step.name
                )
                if stop_on_error:
                    break
        
        return results
        

    def get_step_by_name(self, name: str) -> Optional[PipelineStep]:
        """Get a step by its name."""
        for step in self.steps:
            if step.name == name:
                return step
        return None
        
    def validate(self) -> List[str]:
        """Validate the pipeline configuration and return any issues."""
        issues = []
        
        # Check for duplicate step names
        step_names = [step.name for step in self.steps]
        if len(step_names) != len(set(step_names)):
            issues.append("Duplicate step names found")
            
        # Check that all dependencies exist
        for step_name, deps in self.dependencies.items():
            for dep in deps:
                if dep not in step_names:
                    issues.append(f"Step '{step_name}' depends on non-existent step '{dep}'")
        
        # Check for circular dependencies (this will raise if found)
        try:
            self.get_execution_order()
        except ValueError as e:
            issues.append(str(e))
            
        return issues

    def get_step_by_name(self, name: str) -> Optional[PipelineStep]:
        """Get a step by its name."""
        for step in self.steps:
            if step.name == name:
                return step
        return None
        
    def validate(self) -> List[str]:
        """Validate the pipeline configuration and return any issues."""
        issues = []
        
        # Check for duplicate step names
        step_names = [step.name for step in self.steps]
        if len(step_names) != len(set(step_names)):
            issues.append("Duplicate step names found")
            
        # Check that all dependencies exist
        for step_name, deps in self.dependencies.items():
            for dep in deps:
                if dep not in step_names:
                    issues.append(f"Step '{step_name}' depends on non-existent step '{dep}'")
        
        # Check for circular dependencies (this will raise if found)
        try:
            self.get_execution_order()
        except ValueError as e:
            issues.append(str(e))
            
        return issues

