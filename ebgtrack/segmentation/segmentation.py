# segmentation.py

import os
import shutil
import subprocess
import numpy as np
import json
import time
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Union, Tuple, Any

from scipy.ndimage import binary_dilation
from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ..utils.ebgt_logging import get_log_manager, log_step
from ..configs.configuration import (
    get_twai_repository_path,
    get_data_dir,
    get_synthseg_repository_path,
    get_synthseg_conda_env,
    get_docker_image,
    CCFIX_DIR,
    DRAWEM_CC,
    EMBASE_CC
)
from ..segmentation.methods import (
    SegmentationMethod,
    TWAIMethod,
    DHCPMethod,
    SVRTKMethod,
    BIBSNetMethod,
    SynthSegMethod
)
# --- Status Checking ---

def _check_segmentation_completed(output_dir: str, method_name: str, force: bool) -> bool:
    if force:
        return False
    
    # Check EBGT log for completion status
    try:
        log_path = os.path.join(output_dir, "logs", "brain_segmentation.ebgt.log")
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                log_data = json.load(f)
                
            # Check if log is completed and successful
            if (log_data.get("ebgt_log", {}).get("status") == "completed" and 
                log_data.get("ebgt_log", {}).get("step_type") == "segmentation"):
                # Check if this specific method was logged as successful
                final_result = log_data.get("result", {})
                results = final_result.get("successful_methods", [])
                if method_name in results:
                    return True
    except Exception:
        pass
    
    return False



def _map_outputs(results: Dict[str, str], base_output_dir: str, mapping: Optional[Dict[str, str]]) -> None:
    if not mapping:
        print_progress("No output mapping provided. Skipping final file copying.")
        return

    print_progress("Mapping segmentation outputs to final filenames...")
    for target_name, method_name in mapping.items():
        if method_name not in results:
            if method_name is None:
                print_warning(f"Skipping mapping for '{target_name}': no method specified.")
                continue
            print_warning(f"Cannot map '{target_name}': method '{method_name}' did not run or failed.")
            continue
        
        source_path = results[method_name]
        if not os.path.exists(source_path):
            print_warning(f"Cannot map '{target_name}': source file '{source_path}' does not exist.")
            continue
            
        destination_path = os.path.join(base_output_dir, f"{target_name}.nii.gz")
        shutil.copy2(source_path, destination_path)
        print_file(f"Copied {os.path.basename(source_path)} from '{method_name}' to {os.path.basename(destination_path)}")

@log_step("brain_segmentation", "segmentation", "Brain tissue segmentation of MRI")
def perform_segmentation(
    input_files: Union[str, List[str]],
    output_dir: str,
    mask_files: Optional[Union[str, List[str]]] = None,
    methods: Optional[List[type]] = None,
    output_mapping: Optional[Dict[str, str]] = None,
    force_methods: Optional[List[str]] = None,
    scan_type: str = "fetal",
    age: Optional[float] = None,
    condition: Optional[str] = "Neurotypical",
    method_kwargs: Optional[Dict[Any, Dict[str, Any]]] = None,
    **kwargs
) -> bool:
    """
    Performs brain segmentation using a list of specified segmentation method classes.    
    """
    logger = get_log_manager(output_dir)

    if methods is None:
        methods = []
    if force_methods is None:
        force_methods = []
    
    if isinstance(input_files, str): 
        input_files = [input_files]
    if mask_files and isinstance(mask_files, str): 
        mask_files = [mask_files]

    os.makedirs(output_dir, exist_ok=True)
    all_successful = True
    completed_results = {}
    
    # Log initial configuration
    logger.log_message("brain_segmentation", f"Starting segmentation pipeline for scan type: {scan_type}")
    logger.update_metadata("brain_segmentation", {
        "input_files": input_files,
        "mask_files": mask_files,
        "scan_type": scan_type,
        "age": age,
        "condition": condition,
        "output_mapping": output_mapping,
        "force_methods": force_methods,
        "method_kwargs": method_kwargs,
        "additional_params": kwargs
    })
    
    if not methods:
        if scan_type == "fetal":
            methods = [TWAIMethod, DHCPMethod, SVRTKMethod]
            logger.log_message("brain_segmentation", "Auto-selected fetal segmentation methods: TWAIMethod, DHCPMethod, SVRTKMethod")
        elif scan_type == "neonatal":
            methods = [BIBSNetMethod, SynthSegMethod]
            logger.log_message("brain_segmentation", "Auto-selected neonatal segmentation methods: BIBSNetMethod, SynthSegMethod")
        else:
            error_msg = f"Unsupported scan type: {scan_type}. No segmentation methods available."
            logger.log_message("brain_segmentation", error_msg, level="error")
            return False
    
    logger.update_metadata("brain_segmentation", {
        "selected_methods": [method.__name__ for method in methods]
    })
    
    normalized_method_kwargs: Dict[str, Dict[str, Any]] = {}
    if method_kwargs:
        for key, val in method_kwargs.items():
            norm_key = key.__name__ if isinstance(key, type) else str(key)
            normalized_method_kwargs[norm_key] = val or {}

    def _resolve_kwargs_for_method(method_cls: type, method_instance: SegmentationMethod) -> Dict[str, Any]:
        """Return kwargs for a method using class name or method name as keys."""
        class_key = getattr(method_cls, "__name__", str(method_cls))
        name_key = getattr(method_instance, "name", class_key)
        return normalized_method_kwargs.get(class_key, normalized_method_kwargs.get(name_key, {}))

    for method in methods:
        seg_pipeline = method(age=age, condition=condition)
        extra_kwargs = _resolve_kwargs_for_method(method, seg_pipeline)
        if extra_kwargs:
            seg_pipeline.kwargs.update(extra_kwargs)
        start_time = time.time()
        method_output_dir = os.path.join(output_dir, seg_pipeline.output_folder_name)
        os.makedirs(method_output_dir, exist_ok=True)

        logger.log_message("brain_segmentation", f"--- Starting Segmentation: {seg_pipeline.name.upper()} ---")
        
        if _check_segmentation_completed(output_dir, seg_pipeline.name, force=seg_pipeline.name in force_methods):
            logger.log_message("brain_segmentation", 
                              f"Method '{seg_pipeline.name}' already completed. Skipping.", level="success")
            previous_output = os.path.join(method_output_dir, f"{seg_pipeline.name}_segmentation.nii.gz")
            if os.path.exists(previous_output):
                completed_results[seg_pipeline.name] = previous_output
                logger.log_message("brain_segmentation", f"Found existing output: {previous_output}")
            continue

        try:
            logger.log_message("brain_segmentation", f"Executing segmentation method: {seg_pipeline.name}")
            
            success, output_file_path = seg_pipeline.execute(
                input_files=input_files, 
                output_dir=method_output_dir,
                mask_files=mask_files, 
                age=age, 
                condition=condition, 
                **kwargs
            )
            
            run_info = {
                "method_name": seg_pipeline.name,
                "inputs": input_files,
                "ga": age, 
                "condition": condition,
                "method_output_dir": method_output_dir,
                "output_file_path": output_file_path if success else None
            }
            
            if not success: 
                run_info["error"] = "Execution failed with non-zero exit code."
                logger.log_message("brain_segmentation", 
                                  f"Method '{seg_pipeline.name}' failed with non-zero exit code", level="warning")
            
            logger.update_metadata("brain_segmentation", {
                f"{seg_pipeline.name}_run": run_info
            })

            if success:
                logger.log_message("brain_segmentation", 
                                  f"Method '{seg_pipeline.name}' completed successfully.", level="success")
                if output_file_path: 
                    completed_results[seg_pipeline.name] = output_file_path
                    logger.log_message("brain_segmentation", f"Output file: {output_file_path}")
            else:
                logger.log_message("brain_segmentation", 
                                  f"Method '{seg_pipeline.name}' failed.", level="error")
                all_successful = False

        except Exception as e:
            error_msg = f"Exception while running method '{seg_pipeline.name}': {e}"
            logger.log_message("brain_segmentation", error_msg, level="error")
            logger.log_message("brain_segmentation", traceback.format_exc(), level="debug")
            
            run_info = {
                "method_name": seg_pipeline.name,
                "inputs": input_files, 
                "error": str(e), 
                "age": age, 
                "condition": condition,
                "traceback": traceback.format_exc()
            }
            
            logger.update_metadata("brain_segmentation", {
                f"{seg_pipeline.name}_run": run_info
            })
            all_successful = False

    logger.log_message("brain_segmentation", "Mapping segmentation outputs to final filenames...")
    _map_outputs(completed_results, output_dir, output_mapping)
    
    # Log final results
    completed_method_names = set(completed_results.keys())
    final_result = {
        "all_successful": all_successful,
        "completed_methods": list(completed_results.keys()),
        "failed_methods": [
            method.__name__
            for method in methods
            if method(age=age, condition=condition).name not in completed_method_names
        ],
        "output_mapping_complete": output_mapping is not None
    }
    
    logger.update_metadata("brain_segmentation", {"final_result": final_result})

    if all_successful:
        logger.log_message("brain_segmentation", "All segmentation pipelines completed successfully.", level="success")
    else:
        logger.log_message("brain_segmentation", "One or more segmentation pipelines failed.", level="warning")
    return all_successful
