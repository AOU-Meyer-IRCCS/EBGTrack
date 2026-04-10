"""
Super Resolution Reconstruction method classes.
Provides unified interface for different SRR methods.
"""

import os
import subprocess
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple, Union

from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress
)
from ..utils.docker_utils import build_docker_command, run_docker_command
from ..configs.configuration import get_docker_image, get_niftymic_params, get_nesvor_params


class SRRMethod(ABC):
    """Base class for Super Resolution Reconstruction methods."""
    
    def __init__(self, name: str, output_folder_name: str):
        self.name = name
        self.output_folder_name = output_folder_name
    
    @abstractmethod
    def execute(
        self,
        input_files: List[str],
        output_dir: str,
        mask_files: Optional[List[str]] = None,
        scan_type: str = "fetal",
        **kwargs
    ) -> Tuple[bool, Optional[str]]:
        """
        Execute the SRR method.
        
        Returns:
            Tuple of (success, output_file_path)
        """
        pass


class NiftyMICMethod(SRRMethod):
    """NiftyMIC Super Resolution Reconstruction method."""
    
    def __init__(self):
        super().__init__("niftymic", "niftymic_output")
    
    def execute(
        self,
        input_files: List[str],
        output_dir: str,
        mask_files: Optional[List[str]] = None,
        scan_type: str = "fetal",
        **kwargs
    ) -> Tuple[bool, Optional[str]]:
        """Execute NiftyMIC reconstruction."""
        try:
            # Prepare input directory and paths
            input_dir = os.path.dirname(os.path.dirname(input_files[0]))
            
            # Handle mask files
            if mask_files is None:
                from .extraction import extract_brain_mask
                
                mask_files = extract_brain_mask(
                    input_files=input_files,
                    output_dir=output_dir,
                    overwrite=False,
                    method="niftymic",
                )
                            
            # Prepare Docker paths
            rel_input_paths = [os.path.relpath(f, input_dir) for f in input_files]
            rel_mask_paths = [os.path.relpath(f, output_dir) for f in mask_files]
            rel_output_path = os.path.relpath(output_dir, input_dir)
            
            docker_input_paths = [f'/data/{p}' for p in rel_input_paths]
            docker_mask_paths = [f'/data/{p}' for p in rel_mask_paths]
            docker_output_path = f'/data/{rel_output_path}'
            
            # Get parameters and build command
            params = get_niftymic_params(scan_type)
            bash_command = self._build_niftymic_command(
                docker_input_paths, docker_mask_paths, docker_output_path, params
            )
            
            # Build Docker command
            docker_image = get_docker_image("niftymic")
            volumes = {input_dir: "/data"}
            command = ["bash", "-c", bash_command]
            
            docker_cmd = build_docker_command(
                image=docker_image,
                volumes=volumes,
                command=command,
                user_permissions=True
            )
            
            # Execute
            print_progress("Starting NiftyMIC pipeline via Docker")
            run_docker_command(docker_cmd, check=True)
            
            # Check outputs and handle fallback
            return self._handle_outputs(output_dir, scan_type, kwargs)
            
        except Exception as e:
            print_error(f"Error in NiftyMIC processing: {str(e)}")
            return False, None
    
    def _build_niftymic_command(
        self, 
        input_paths: List[str], 
        mask_paths: List[str], 
        output_path: str, 
        params: Dict[str, Any]
    ) -> str:
        """Build the NiftyMIC command string."""
        isotropic_resolution_cmd = (
            f'--isotropic-resolution {params["isotropic_resolution"]}'
            if params['isotropic_resolution'] != 'None'
            else ''
        )
        return (
            f"niftymic_run_reconstruction_pipeline "
            f"--filenames {' '.join(input_paths)} "
            f"--filenames-masks {' '.join(mask_paths)} "
            f"--dir-output {output_path} "
            f"--alpha {params['alpha']} "
            f"--verbose {params['verbose']} "
            f"--search-angle {params['search_angle']} "
            f"--multiresolution {params['multiresolution']} "
            f"{isotropic_resolution_cmd} "
            f"--bias-field-correction {params['bias_field_correction']} "
            f"--intensity-correction {params['intensity_correction']} "
            f"--iter-max {params['iter_max']} "
            f"--two-step-cycles {params['two_step_cycles']} "
            f"--run-diagnostics {params['run_diagnostics']} "
            f"--outlier-rejection {params['outlier_rejection']} "
            f"--threshold-first {params['threshold_first']} "
            f"--threshold {params['threshold']} "
            f"--automatic-target-stack {params['automatic_target_stack']} "
            f"--interleave {params['interleave']} "
        )
    
    def _handle_outputs(self, output_dir: str, scan_type: str, kwargs: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Handle output validation and fallback extraction."""
        srr_mask_output_path = os.path.join(output_dir, "recon_template_space", "srr_template_mask.nii.gz")
        srr_template_output_path = os.path.join(output_dir, "recon_template_space", "srr_template.nii.gz")
        
        if not os.path.exists(srr_mask_output_path):
            print_warning(f"Expected mask file not found: {srr_mask_output_path}. Attempting HD-BET extraction fallback.")
            
            if os.path.exists(srr_template_output_path):
                from .extraction import extract_brain_mask
                extraction_success = extract_brain_mask(
                    input_files=srr_template_output_path,
                    output_dir=os.path.join(output_dir, "recon_template_space"),
                    scan_type=scan_type,
                    subject_age=kwargs.get('subject_age', None),
                    use_docker=kwargs.get('use_docker_extraction', True),
                    overwrite=True
                )
                
                if not extraction_success:
                    print_error("HD-BET extraction fallback failed.")
                    return False, None
            else:
                print_error(f"Template volume not found at {srr_template_output_path}.")
                return False, None
        
        if os.path.exists(srr_mask_output_path):
            print_success("SRR completed successfully.")
            return True, srr_template_output_path
        else:
            print_error("SRR mask file is still missing after fallback.")
            return False, None


class NesvorMethod(SRRMethod):
    """Nesvor Super Resolution Reconstruction method."""
    
    def __init__(self):
        super().__init__("nesvor", "nesvor_output")
    
    def execute(
        self,
        input_files: List[str],
        output_dir: str,
        mask_files: Optional[List[str]] = None,
        scan_type: str = "fetal",
        **kwargs
    ) -> Tuple[bool, Optional[str]]:
        """Execute Nesvor reconstruction."""
        try:
            print_progress("Starting Nesvor reconstruction...")
            
            # Prepare Docker paths
            input_dir = os.path.dirname(input_files[0])
            docker_input_stacks = [f"/incoming/{os.path.basename(f)}" for f in input_files]
            docker_output_volume = "/outgoing/reconstructed_volume.nii.gz"
            
            # Get parameters and build command
            params = get_nesvor_params(scan_type)
            nesvor_command = self._build_nesvor_command(docker_input_stacks, docker_output_volume, params)
            
            # Build Docker command
            docker_image = get_docker_image("nesvor")
            volumes = {
                input_dir: "/incoming:ro",
                output_dir: "/outgoing:rw"
            }
            
            additional_args = ["--gpus", "all", "--ipc=host"]
            command = ["bash", "-c", nesvor_command]
            
            docker_cmd = build_docker_command(
                image=docker_image,
                volumes=volumes,
                command=command,
                user_permissions=True,
                additional_args=additional_args,
                remove=False
            )
            
            # Execute
            result = run_docker_command(docker_cmd, capture_output=True, check=False)
            
            if result.returncode != 0:
                print_error(f"Nesvor reconstruction failed with return code {result.returncode}")
                if result.stderr:
                    print_error(f"Error message: {result.stderr}")
                return False, None
            
            output_file = os.path.join(output_dir, "reconstructed_volume.nii.gz")
            if os.path.exists(output_file):
                print_success("Nesvor reconstruction completed successfully.")
                return True, output_file
            else:
                print_error("Nesvor output file not found.")
                return False, None
                
        except Exception as e:
            print_error(f"Error in Nesvor processing: {str(e)}")
            return False, None
    
    def _build_nesvor_command(self, input_stacks: List[str], output_volume: str, params: Dict[str, Any]) -> str:
        """Build the Nesvor command string."""
        from ..utils.docker_utils import get_user_permissions
        uid, gid = get_user_permissions()
        chown_cmd = f"&& chown {uid}:{gid} {output_volume}" if uid is not None else ""
        return (
            f"nesvor reconstruct "
            f"--input-stacks {' '.join(input_stacks)} "
            f"--output-volume {output_volume} "
            f"{params['segmentation']} "
            f"{params['bias-field-correction']} "
            f"{params['otsu-thresholding']} "
            f"{params['scanner-space']} "
            f"{params['single-precision']} "
            f"{params['img-reg-autodiff']} "
            f"{params['deformable']} "
            f"--n-iter {params['n-iter']} "
            f"--batch-size {params['batch-size']} "
            f"--inference-batch-size {params['inference-batch-size']} "
            f"--dilation-radius-seg {params['dilation-radius-seg']} "
            f"--output-resolution {params['output-resolution']} "
            f"--image-regularization {params['image-regularization']} "
            f"--weight-image {params['weight-image']} "
            # f"--metric {params['metric']} " if len(input_stacks) > 3 else ""
            # f"--filter-method {params['filter-method']} " if len(input_stacks) > 3 else ""
            # f"--cutoff {params['cutoff']} " if len(input_stacks) > 3 else ""
            # f"--depth {params['depth']} "
            # f"--width {params['width']} "
            # f"--n-features-z {params['n-features-z']} "
            # f"--n-features-slices {params['n-features-slices']} "
            f"{chown_cmd}"
        )
