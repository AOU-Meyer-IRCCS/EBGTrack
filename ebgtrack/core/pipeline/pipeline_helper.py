"""
Helper functions for pipeline normalization and validation.
These functions provide common functionality for pipeline parameter handling.
"""

from typing import List, Optional, Dict, Any, Union

from ...utils.print_utils import print_error, print_warning, print_progress, print_success


# -----------------------------------------------------------------------------
# External input sources for analysis pipelines
# -----------------------------------------------------------------------------
#
# These are step names (STEP_NAME strings) that are allowed as external input
# sources when running the *analysis* pipelines (quick/fetal/neonatal) via the
# `input_from_step` parameter in `ScanSet.run_pipeline`.
#
# They intentionally remain plain strings to avoid import cycles.
ALLOWED_ANALYSIS_EXTERNAL_START_STEPS = {
    "input_sequences",
    # Preprocessing step names (ebgtrack.preprocessing.pipeline_steps)
    "preprocessing_bias_field_correction",
    "preprocessing_brain_mask",
    "preprocessing_brain_extraction",
    "preprocessing_cropping",
    # Core analysis pipeline step names (ebgtrack.core.pipeline.pipeline_steps)
    "atlas_registration",
}


def is_allowed_analysis_external_start_step(step_name: Optional[str]) -> bool:
    if not step_name:
        return False
    return str(step_name) in ALLOWED_ANALYSIS_EXTERNAL_START_STEPS


def missing_required_inputs(requirements) -> List[str]:
    """Return names of missing required InputRequirements."""
    return [req.name for req in requirements if getattr(req, "required", True) and not getattr(req, "found", False)]


def requirement_files(requirements, name: str) -> List[str]:
    """Return found files for a given requirement name (empty list if none)."""
    for req in requirements:
        if getattr(req, "name", None) == name and getattr(req, "found_files", None):
            return list(req.found_files)
    return []


def first_nonempty(*lists: List[str]) -> List[str]:
    """Return the first non-empty list among the provided lists."""
    for lst in lists:
        if lst:
            return lst
    return []


def flatten_outputs(outputs_dict: Dict[str, List[str]]) -> Dict[str, str]:
    """
    Flatten output requirement dictionary to simple key->filepath mapping.
    
    Converts Dict[str, List[str]] to Dict[str, str] with consistent naming:
    - Single file: key = requirement_name
    - Multiple files: key = requirement_name_0, requirement_name_1, etc.
    
    Args:
        outputs_dict: Dictionary mapping requirement names to lists of file paths
        
    Returns:
        Flattened dictionary mapping unique keys to individual file paths
    """
    result = {}
    for req_name, files in outputs_dict.items():
        if not files:
            continue
        if len(files) == 1:
            result[req_name] = files[0]
        else:
            for i, f in enumerate(files):
                result[f"{req_name}_{i}"] = f
    return result


def normalize_force_steps(force_steps, valid_step_names=None) -> List[str]:
    """
    Normalize force_steps parameter to a list of step names.
    
    Args:
        force_steps: Either "all", a list of step names, or a list of step classes/instances
        valid_step_names: Optional list of valid step names for validation
        
    Returns:
        List of normalized step names
    """
    normalized_force_steps = []
    if force_steps:
        if force_steps == "all" or force_steps == ["all"]:      
            # If "all" is specified, use provided valid_step_names
            if valid_step_names:
                normalized_force_steps = valid_step_names.copy()
            else:
                # Without valid_step_names, return empty list (caller should provide valid names)
                normalized_force_steps = []
        else:
            for step in force_steps:
                if isinstance(step, str):
                    normalized_force_steps.append(step)
                elif hasattr(step, 'STEP_NAME'):
                    normalized_force_steps.append(step.STEP_NAME)
                else:
                    print_warning(f"Unknown step type in force_steps: {type(step)}. Using str() representation.")
                    normalized_force_steps.append(str(step))
    
    # Validate if valid_step_names is provided
    if valid_step_names:
        invalid_names = [name for name in normalized_force_steps if name not in valid_step_names]
        if invalid_names:
            error_msg = (
                f"Invalid step names in force_steps: {invalid_names}. "
                f"Valid step names are: {valid_step_names}. "
                f"Use get_valid_step_names() to get the current list."
            )
            print_error(error_msg)
    
    return normalized_force_steps


def normalize_start_from_step(start_from_step) -> Optional[str]:
    """
    Normalize start_from_step parameter to a step name.
    
    Args:
        start_from_step: Either a step name, step class, or step instance
        
    Returns:
        Normalized step name or None
    """
    normalized_start_from_step = None
    if start_from_step:
        if isinstance(start_from_step, str):
            normalized_start_from_step = start_from_step
        elif hasattr(start_from_step, 'STEP_NAME'):
            normalized_start_from_step = start_from_step.STEP_NAME
        else:
            print_warning(f"Unknown step type in start_from_step: {type(start_from_step)}. Using str() representation.")
            normalized_start_from_step = str(start_from_step)
    
    return normalized_start_from_step


def validate_force_steps(force_steps, valid_step_names) -> Dict[str, Any]:
    """
    Validate force_steps parameter against valid step names.
    
    Args:
        force_steps: Normalized list of step names
        valid_step_names: List of valid step names
        
    Returns:
        Dictionary with validation result
    """
    if not force_steps:
        return {"valid": True}
    
    invalid_names = [name for name in force_steps if name not in valid_step_names]
    if invalid_names:
        error_msg = (
            f"Invalid step names in force_steps: {invalid_names}. "
            f"Valid step names are: {valid_step_names}. "
            f"Use get_valid_step_names() to get the current list."
        )
        print_error(error_msg)
        return {
            "valid": False, 
            "error": error_msg,
            "valid_step_names": valid_step_names,
            "invalid_step_names": invalid_names
        }
    
    return {"valid": True}


def print_pipeline_summary(
    pipeline_name: str,
    description: str,
    start_from_step: Optional[str] = None,
    force_steps: Optional[List[str]] = None
) -> None:
    """
    Print a standardized summary pipeline execution information.
    
    Args:
        pipeline_name: Name of the pipeline
        description: Description of the pipeline execution
        start_from_step: Optional step to start from
        force_steps: Optional list of forced steps
    """
    print_success("-" * 40)
    print_success(f"Starting {pipeline_name}")
    print_success(description)
    if start_from_step:
        print_success(f"Starting from step: {start_from_step}")
    print_success(f"Force steps: {force_steps}")
    print_success("-" * 40)


def summarize_pipeline_results(pipeline_name: str, results) -> Dict[str, Any]:
    """
    Summarize pipeline execution results in a standardized way.
    
    Args:
        pipeline_name: Name of the pipeline
        results: Dictionary of step results
        
    Returns:
        Dictionary with summary information
    """
    successful_steps = [name for name, result in results.items() if result.success]
    failed_steps = [name for name, result in results.items() if not result.success]
    skipped_steps = [name for name, result in results.items() if result.metadata.get("skipped", False)]
    
    # Print error details if available
    if failed_steps:
        print_error(f"Failed steps: {failed_steps}")
        for step_name in failed_steps:
            if results[step_name].error_message:
                print_error(f"  {step_name}: {results[step_name].error_message}")
    
    if skipped_steps:
        print_progress(f"Skipped steps: {skipped_steps}")
    
    print_success(f"{pipeline_name} completed. Successful: {len(successful_steps)}, Failed: {len(failed_steps)}, Skipped: {len(skipped_steps)}")
    
    return {
        "success": len(failed_steps) == 0,
        "successful_steps": successful_steps,
        "failed_steps": failed_steps,
        "skipped_steps": skipped_steps
    }


def execute_pipeline_with_validation(
    pipeline,
    base_dir: str,
    pipeline_name: str,
    description: str,
    force_steps: Optional[List[str]] = None,
    start_from_step: Optional[str] = None,
    stop_on_error: bool = True,
    dry_run: bool = False,
    skip_validation: bool = False
) -> Dict[str, Any]:
    """
    Execute a pipeline with standardized validation and summary.
    
    Args:
        pipeline: Pipeline object to execute
        base_dir: Base directory for execution
        pipeline_name: Name of the pipeline for logging
        description: Description for logging
        force_steps: List of step names to force execution
        start_from_step: Step name to start from
        stop_on_error: Whether to stop on first error
        dry_run: Whether to perform a dry run
        skip_validation: Whether to skip pipeline validation
        
    Returns:
        Dictionary with execution results and summary
    """
    # Validate pipeline unless explicitly skipped
    if not skip_validation:
        issues = pipeline.validate()
        if issues:
            print_error(f"{pipeline_name} validation failed: {issues}")
            return {"success": False, "error": "Pipeline validation failed", "issues": issues}
    
    # Print execution summary
    print_pipeline_summary(pipeline_name, description, start_from_step, force_steps)
    
    try:
        # Execute the pipeline
        results = pipeline.execute(
            base_dir=base_dir,
            force_steps=force_steps or [],
            start_from_step=start_from_step,
            stop_on_error=stop_on_error,
            dry_run=dry_run
        )
        
        # Summarize results
        summary = summarize_pipeline_results(pipeline_name, results)
        
        return {
            "results": results,
            **summary
        }
        
    except Exception as e:
        error_msg = f"{pipeline_name} execution failed: {str(e)}"
        print_error(error_msg)
        import traceback
        traceback.print_exc()
        return {"success": False, "error": error_msg}