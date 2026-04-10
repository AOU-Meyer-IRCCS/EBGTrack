"""
Super Resolution Reconstruction (SRR) module for the brain analysis package.
Handles SRR of fetal and neonatal MRI data.
"""

import os
import shutil
import time
import json
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Union, Tuple
from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ..utils.ebgt_logging import get_log_manager, log_step
from ..utils.io import ensure_dir_exists
from .methods import NiftyMICMethod, NesvorMethod


# --- Status Checking ---

def _check_srr_completed(output_dir: str, method_name: str, force: bool) -> bool:
    if force:
        return False
    
    # Check EBGT log for completion status
    log_manager = get_log_manager(output_dir)
    try:
        log_path = os.path.join(output_dir, "logs", "brain_srr.ebgt.log")
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                log_data = json.load(f)
                
            # Check if log is completed and successful
            if (log_data.get("ebgt_log", {}).get("status") == "completed" and 
                log_data.get("ebgt_log", {}).get("step_type") == "srr"):
                # Check if this specific method was logged as successful
                result = log_data.get("result", {})
                if result.get("success", False):
                    return True
    except Exception:
        pass
    
    return False


@log_step("brain_srr", "srr", "Super-Resolution Reconstruction of brain MRI")
def perform_srr(
    input_files: Union[str, List[str], Dict[str, Union[str, List[str]]]],
    output_dir: str,
    reconstruction_method: str = "auto",
    scan_type: str = "auto",
    mask_files: Optional[Union[str, List[str]]] = None,
    force_methods: List[str] = [],
    **kwargs
) -> bool:
    """
    Perform super-resolution reconstruction using specified method.
    
    Args:
        input_files: Path(s) to input NIfTI file(s) or dictionary for multicontrast
        output_dir: Directory to save results
        reconstruction_method: Method to use ('niftymic', 'nesvor', or 'auto')
        scan_type: Type of scan ('fetal', 'neonatal', or 'auto')
        mask_files: Optional brain mask files
        force_methods: List of method names to force re-run
        **kwargs: Additional arguments passed to the specific method
        
    Returns:
        True if successful, False otherwise
    """
    logger = get_log_manager(output_dir)
    
    try:
        if isinstance(input_files, str):
            input_files = [input_files]
        if mask_files and isinstance(mask_files, str):
            mask_files = [mask_files]
        
        logger.log_message("brain_srr", f"Initializing SRR with reconstruction method: {reconstruction_method}")
        
        ensure_dir_exists(output_dir)
        
        # Update initial metadata
        logger.update_metadata("brain_srr", {
            "input_files": input_files,
            "reconstruction_method": reconstruction_method,
            "scan_type": scan_type,
            "mask_files": mask_files,
            "force_methods": force_methods,
            "additional_params": kwargs
        })
        
        # Determine method to use
        if reconstruction_method.lower() == "auto":
            reconstruction_method = "nesvor"  # Default choice
            logger.log_message("brain_srr", f"Auto-selected reconstruction method: {reconstruction_method}")
        
        # Get method class
        if reconstruction_method.lower() == "niftymic":
            method_class = NiftyMICMethod
        elif reconstruction_method.lower() == "nesvor":
            method_class = NesvorMethod
        else:
            error_msg = f"Unknown reconstruction method: {reconstruction_method}. Use 'niftymic' or 'nesvor'."
            logger.log_message("brain_srr", error_msg, level="error")
            return False
        
        # Execute method
        logger.log_message("brain_srr", f"Creating SRR pipeline with method class: {method_class.__name__}")
        
        srr_pipeline = method_class()
        start_time = time.time()
        method_output_dir = os.path.join(output_dir, srr_pipeline.output_folder_name)
        ensure_dir_exists(method_output_dir)
        
        logger.log_message("brain_srr", f"--- Starting SRR: {srr_pipeline.name.upper()} ---")
        logger.log_message("brain_srr", f"Output directory: {method_output_dir}")
        
        # Check if already completed (unless forced)
        force_run = srr_pipeline.name in force_methods or reconstruction_method in force_methods
        if _check_srr_completed(output_dir, srr_pipeline.name, force=force_run):
            logger.log_message("brain_srr", "SRR already completed successfully, skipping", level="success")
            return True
        
        try:
            logger.log_message("brain_srr", f"Executing SRR pipeline: {srr_pipeline.name}")
            
            success, output_file_path = srr_pipeline.execute(
                input_files=input_files,
                output_dir=method_output_dir,
                mask_files=mask_files,
                scan_type=scan_type,
                **kwargs
            )
            
            run_info = {
                "method_name": srr_pipeline.name,
                "input_files": input_files,
                "scan_type": scan_type,
                "reconstruction_method": reconstruction_method,
                "method_output_dir": method_output_dir,
                "output_file_path": output_file_path if success else None
            }
            
            if not success:
                run_info["error"] = "Execution failed"
                logger.log_message("brain_srr", f"SRR method '{srr_pipeline.name}' reported failure", level="warning")
            
            # Update EBGT log with run info
            logger.update_metadata("brain_srr", {"srr_run_info": run_info})
            
            success = success and os.path.exists(output_file_path)
            
            if success:
                final_output_path = os.path.join(output_dir, os.path.basename(output_file_path))
                shutil.copy(output_file_path, final_output_path)
                
                logger.log_message("brain_srr", f"SRR completed successfully! Output saved to: {final_output_path}", level="success")
                logger.update_metadata("brain_srr", {
                    "final_output": final_output_path,
                    "status": "completed"
                })
                return True
            else:
                logger.log_message("brain_srr", f"SRR method '{srr_pipeline.name}' failed or output file not found", level="error")
                logger.update_metadata("brain_srr", {
                    "status": "failed",
                    "error": "SRR execution failed or output missing"
                })
                return False
                
        except Exception as e:
            error_msg = f"Exception while running SRR method '{srr_pipeline.name}': {str(e)}"
            logger.log_message("brain_srr", error_msg, level="error")
            logger.log_message("brain_srr", traceback.format_exc(), level="debug")
            
            run_info = {
                "input_files": input_files,
                "error": str(e),
                "scan_type": scan_type,
                "reconstruction_method": reconstruction_method,
                "traceback": traceback.format_exc()
            }
            
            logger.update_metadata("brain_srr", {
                "status": "failed",
                "srr_run_info": run_info
            })
            return False
        
    except Exception as e:
        error_msg = f"Critical error in SRR: {str(e)}"
        logger.log_message("brain_srr", error_msg, level="error")
        logger.log_message("brain_srr", traceback.format_exc(), level="debug")
        raise
        return False
