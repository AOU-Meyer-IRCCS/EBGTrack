from abc import ABC, abstractmethod
import os
import subprocess
import shutil
import json
from typing import List, Optional, Tuple
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation
from ..utils.print_utils import print_progress, print_error, print_file, print_warning
from ..utils.exceptions import ValidationError, ConfigurationError, FileNotFound, ProcessingError
from ..configs.configuration import get_twai_repository_path, get_docker_image, get_synthseg_repository_path, get_synthseg_conda_env, get_synthseg_use_cpu, CCFIX_DIR
import platform

_SUBPROCESS_TEXT_KWARGS = {"text": True, "encoding": "utf-8", "errors": "replace"}

# --- Helper Functions ---

def _is_windows() -> bool:
    """Check if running on Windows"""
    return platform.system() == "Windows"

def _get_user_info() -> Tuple[Optional[str], Optional[str]]:
    """Get user UID and GID for Unix systems, return None for Windows"""
    if _is_windows():
        return None, None
    try:
        return str(os.getuid()), str(os.getgid())
    except AttributeError:
        return None, None

def _set_directory_permissions(dir_path: str, permissions: int = 0o777) -> None:
    """Set directory permissions, handling cross-platform differences"""
    if _is_windows():
        return
    try:
        os.chmod(dir_path, permissions)
    except PermissionError:
        try:
            subprocess.run(['sudo', 'chmod', str(oct(permissions))[2:], dir_path], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print_warning(f"Could not set permissions for {dir_path}")

def _remove_directory_with_permissions(dir_path: str) -> None:
    """Remove directory, handling permission issues cross-platform"""
    try:
        shutil.rmtree(dir_path)
    except PermissionError:
        if _is_windows():
            try:
                for root, dirs, files in os.walk(dir_path):
                    for d in dirs:
                        os.chmod(os.path.join(root, d), 0o777)
                    for f in files:
                        os.chmod(os.path.join(root, f), 0o777)
                shutil.rmtree(dir_path)
            except Exception as e:
                print_warning(f"Could not remove directory {dir_path}: {e}")
        else:
            try:
                subprocess.run(['sudo', 'rm', '-rf', dir_path], check=True, capture_output=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                print_warning(f"Could not remove directory {dir_path}")

def _build_docker_chown_command(uid: Optional[str], gid: Optional[str], path: str) -> str:
    """Build chown command for Docker, handling Windows case"""
    if _is_windows() or uid is None or gid is None:
        return ""
    # Ownership fixup must not fail the segmentation if chown is unavailable in the container.
    return f" && (chown -R {uid}:{gid} {path} || true)"

def _resolve_conda_env_path(env_name: str) -> Optional[str]:
    """Resolve conda environment name to path using conda env list."""
    try:
        # Run conda env list to get all environments
        result = subprocess.run(["conda", "env", "list"], capture_output=True, **_SUBPROCESS_TEXT_KWARGS)
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                # Skip comments and empty lines
                if line.strip().startswith("#") or not line.strip(): continue
                parts = line.split()
                if len(parts) >= 2:
                    # parts[0] is name, parts[-1] is path
                    # If the environment is active, there might be a '*' in between
                    name = parts[0]
                    path = parts[-1]
                    if name == env_name:
                        return path
    except Exception:
        pass
    return None

class SegmentationMethod(ABC):
    """
    Abstract base class for a segmentation method.
    All segmentation methods must inherit from this class and implement its abstract methods.
    """
    def __init__(self, age: Optional[float] = None, condition: Optional[str] = None, **kwargs):
        self.age = age
        self.condition = condition
        self.kwargs = kwargs

    @property
    @abstractmethod
    def name(self) -> str:
        """The unique identifier for the segmentation method (e.g., 'twai', 'bibsnet')."""
        pass

    @property
    def output_folder_name(self) -> str:
        return self.name + "_segmentation"
    
    @property
    def output_file_name(self) -> str:
        return f"{self.name}_segmentation.nii.gz"

    def preprocess(self, input_file: str, mask_file: str, output_dir: str) -> Tuple[str, str]:
        """
        Default preprocessing: brain-strips an image using a mask.
        Can be overridden by subclasses if different preprocessing is needed.
        """
        print_progress(f"[{self.name}] Preprocessing: Stripping brain from {os.path.basename(input_file)}")
        from ..utils.io import load_nifti, save_nifti
        data, img = load_nifti(input_file)
        mask_data, mask_img = load_nifti(mask_file)
        
        # Dilate mask to ensure it covers the outer brain boundary
        dilated_mask = binary_dilation(mask_data, iterations=5).astype(data.dtype)
        stripped_data = np.where(dilated_mask > 0, data, 0)
        
        # Define stripped_path before using it
        stripped_filename = f"{os.path.basename(input_file).split('.')[0]}_{self.name}_stripped.nii.gz"
        stripped_path = os.path.join(output_dir, stripped_filename)
        
        from ..utils.io import save_nifti
        save_nifti(stripped_data, img.affine, stripped_path)
        print_file(f"Saved stripped image to {stripped_path}")
        
        return stripped_path, stripped_path # Return stripped path for both as normalization is often pipeline-specific

    @abstractmethod
    def execute(
        self,
        input_files: List[str],
        output_dir: str,
        mask_files: Optional[List[str]] = None,
        age: Optional[float] = None,
        condition: Optional[str] = None,
        **kwargs
    ) -> Tuple[bool, Optional[str]]:
        """
        Executes the segmentation pipeline.
        Returns a tuple: (success_boolean, path_to_primary_output_file).
        """
        pass

# --- Concrete Fetal Segmentation Method Implementations ---

class TWAIMethod(SegmentationMethod):
    """Implementation of the TWAI method.
    This method uses a Docker container to run the TWAI segmentation pipeline.
    The required kwargs include:
    - `twai_repository_path`: Path to the TWAI repository.
    - `docker_image`: Docker image name for TWAI.
    - `age`: Gestational age for the segmentation.
    - `condition`: Condition for the segmentation (default is "Neurotypical").
    """
    @property
    def name(self) -> str: return "twai"    

    def preprocess(self, input_file: str, mask_file: str, output_dir: str) -> Tuple[str, str]:
        """
        Default preprocessing for TWAI: brain-strips an image using a mask and normalizes it.
        This method can be overridden by subclasses if different preprocessing is needed.
        The output is a normalized image and a mask file.
        """
        print_progress(f"[{self.name}] Preprocessing: Stripping brain from {os.path.basename(input_file)}")
        from ..utils.io import load_nifti, save_nifti
        data, img = load_nifti(input_file)
        mask_data, mask_img = load_nifti(mask_file)
        
        # Dilate mask to ensure it covers the outer brain boundary
        dilated_mask = binary_dilation(mask_data, iterations=2).astype(data.dtype)
        stripped_data = np.where(dilated_mask > 0, data, 0)
        normalized_data = stripped_data - np.mean(stripped_data) 
        normalized_data = normalized_data / np.std(normalized_data)
        
        # stripped_img = nib.Nifti1Image(stripped_data, img.affine, img.header)
        # stripped_filename = f"{os.path.basename(input_file).split('.')[0]}_{self.name}_stripped.nii.gz"
        # stripped_path = os.path.join(output_dir, stripped_filename)
        # nib.save(stripped_img, stripped_path)
        # print_file(f"Saved stripped image to {stripped_path}")

        normalized_img = nib.Nifti1Image(normalized_data, img.affine, img.header)
        normalized_filename =  f"{os.path.basename(input_file).split('.')[0]}_{self.name}_normalized.nii.gz"
        normalized_path = os.path.join(output_dir, normalized_filename)
        nib.save(normalized_img, normalized_path)
        print_file(f"Saved normalized image to {normalized_path}")        

        mask_filename = f"{os.path.basename(input_file).split('.')[0]}_mask.nii.gz"
        mask_output_path = os.path.join(output_dir, mask_filename)
        shutil.copy2(mask_file, mask_output_path)
        print_file(f"Saved mask to {mask_output_path}")
        return mask_output_path, normalized_path

    def execute(self, input_files: List[str], output_dir: str, mask_files: Optional[List[str]] = None, age: Optional[float] = None, condition: Optional[str] = None, **kwargs) -> Tuple[bool, Optional[str]]:
        # Use instance parameters if execute parameters are None
        if age is None:
            age = self.age
        if condition is None:
            condition = self.condition
            
        if mask_files is None or age is None or condition is None:
            raise ValidationError(f"[{self.name}] Missing required parameters: mask_files, age, and condition are required.")

        mask_path, normalized_path = self.preprocess(input_files[0], mask_files[0], output_dir)

        repo_path = self.kwargs.get("twai_repository_path") or get_twai_repository_path()
        docker_image = self.kwargs.get("docker_image") or get_docker_image(self.name)
        if not repo_path:
            raise ConfigurationError(f"[{self.name}] Repository path not set. Skipping.")

        uid, gid = _get_user_info()
        input_base_dir = os.path.dirname(normalized_path)
        input_filename = os.path.basename(normalized_path)
        mask_filename = os.path.basename(mask_path)
        print_file(f"[{self.name}] Using input file: {input_filename}")
        print_file(f"[{self.name}] Using mask file: {mask_filename}")

        docker_input_mount = os.path.abspath(input_base_dir)
        docker_output_mount = os.path.abspath(output_dir)
        docker_repo_mount = os.path.abspath(repo_path)
        
        # The TWAI script outputs to a hardcoded "backboneAI" subdir inside the output folder
        chown_cmd = _build_docker_chown_command(uid, gid, "/output/backboneAI")
        print_progress(f"[{self.name}] Input mounted at {docker_input_mount}, output at {docker_output_mount}, repo at {docker_repo_mount}")
        docker_command = [
            "docker", "run", "--rm", "--ipc=host", "--gpus", "all",
            "-v", f"{docker_input_mount}:/input",
            "-v", f"{docker_output_mount}:/output",
            "-v", f"{docker_repo_mount}:/workspace/twai",
            docker_image,
            "bash", "-c",
            (f"cd /workspace/twai && python run_segment.py --input /input/{input_filename} "
             f"--ga {age} --condition {condition} --output_folder /output "
             f"--mask /input/{mask_filename} --only_backbone{chown_cmd}"),
        ]
        
        print_progress(f"[{self.name}] Running Docker command...")
        result = subprocess.run(docker_command, capture_output=True, **_SUBPROCESS_TEXT_KWARGS)
        
        # Print stdout and stderr for debugging
        if result.stdout:
            print_file(f"[{self.name}] Docker stdout:\n{result.stdout}")
        if result.stderr:
            print_file(f"[{self.name}] Docker stderr:\n{result.stderr}")

        scan_dir = os.path.join(output_dir, "backboneAI")
        print_file(f"[{self.name}] Checking for output in {scan_dir}")

        if os.path.exists(scan_dir):
            for file in os.listdir(scan_dir):
                print_file(f"[{self.name}] Found output file: {file}")
                if file.endswith(".nii.gz"):
                    if result.returncode != 0:
                        print_warning(
                            f"[{self.name}] Docker exited with code {result.returncode}, "
                            "but segmentation output was found and will be used."
                        )
                    final_output_path = os.path.join(output_dir, self.output_file_name)
                    shutil.move(os.path.join(scan_dir, file), final_output_path)
                    _remove_directory_with_permissions(scan_dir)
                    return True, final_output_path

        if result.returncode != 0:
            print_error(f"[{self.name}] Docker execution failed with return code {result.returncode}")
            if result.stderr:
                tail = result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr
                print_error(f"[{self.name}] Docker stderr (tail):\n{tail}")
            return False, None
        
        # Debug: List all files in output_dir and subdirectories
        print_file(f"[{self.name}] Listing all contents in output_dir: {output_dir}")
        for root, dirs, files in os.walk(output_dir):
            for d in dirs:
                print_file(f"[{self.name}]   DIR: {os.path.join(root, d)}")
            for f in files:
                full_path = os.path.join(root, f)
                print_file(f"[{self.name}]   FILE: {full_path} ({os.path.getsize(full_path)} bytes)")

        if not os.path.exists(scan_dir):
            raise FileNotFound(scan_dir, {"message": f"[{self.name}] Directory does not exist"})
        
        raise FileNotFound(f"{scan_dir}/*.nii.gz", {"message": f"[{self.name}] Output .nii.gz file not found"})

class DHCPMethod(SegmentationMethod):
    """Implementation of the dHCP structural pipeline method.
    This method uses a Docker container to run the dHCP fetal structural pipeline.
    The required kwargs include:
    - `docker_image`: Docker image name for dHCP pipeline.
    """
    @property
    def name(self) -> str: return "dhcp"


    def execute(self, input_files: List[str], output_dir: str, mask_files: Optional[List[str]] = None, age: Optional[float] = None, condition: Optional[str] = None, **kwargs) -> Tuple[bool, Optional[str]]:
        # Use instance parameters if execute parameters are None
        if age is None:
            age = self.age
            
        if mask_files is None or age is None:
            print_error(f"[{self.name}] Missing required parameters: mask_files and age are required.")
            return False, None

        stripped_path, _ = self.preprocess(input_files[0], mask_files[0], output_dir)
        docker_image = self.kwargs.get("docker_image") or get_docker_image(self.name)
        uid, gid = _get_user_info()

        # dHCP pipeline requires mounting the parent of the input/output folders
        data_dir = os.path.abspath(os.path.join(output_dir, ".."))
        
        # Create a temp output dir for the raw dHCP output
        dhcp_temp_dir = os.path.join(output_dir, "dhcp-raw-output")
        os.makedirs(dhcp_temp_dir, exist_ok=True)
        _set_directory_permissions(dhcp_temp_dir)

        docker_stripped_path = "/data/" + os.path.relpath(stripped_path, data_dir).replace(os.sep, "/")
        docker_output_path = "/data/" + os.path.relpath(dhcp_temp_dir, data_dir).replace(os.sep, "/")
        
        chown_cmd = _build_docker_chown_command(uid, gid, docker_output_path)
        
        pipeline_cmd = (
            f"cp /ccfix/DrawEM.cc /usr/src/structural-pipeline/build/MIRTK/Packages/DrawEM/src/DrawEM.cc && "
            f"cp /ccfix/EMBase.cc /usr/src/structural-pipeline/build/MIRTK/Packages/DrawEM/src/EMBase.cc && "
            f"cd /usr/src/structural-pipeline/build/MIRTK/build/Packages/DrawEM && make -j4 && "
            f"cd /usr/src/structural-pipeline/ && "
            f"./fetal-pipeline.sh {docker_stripped_path} {age} -d {docker_output_path} -p 1 -t 8 {chown_cmd}"
        )
        
        docker_command = [
            "docker", "run", "--rm", "--entrypoint", "/bin/bash",
            "-v", f"{data_dir}:/data",
            "-v", f"{CCFIX_DIR}:/ccfix",
            docker_image,
            "-c", pipeline_cmd
        ]
        
        print_progress(f"[{self.name}] Running Docker command...")
        result = subprocess.run(docker_command, capture_output=True, **_SUBPROCESS_TEXT_KWARGS)
        if result.returncode != 0:
            print_error(f"[{self.name}] Docker execution failed. Stderr:\n{result.stderr}")
            _remove_directory_with_permissions(dhcp_temp_dir)
            return False, None
        
        segmentations_dir = os.path.join(dhcp_temp_dir, "segmentations")
        if os.path.exists(segmentations_dir):
            for file in os.listdir(segmentations_dir):
                if file.endswith("_all_labels.nii.gz"):
                    final_output_path = os.path.join(output_dir, self.output_file_name)
                    shutil.copy2(os.path.join(segmentations_dir, file), final_output_path)
                    _remove_directory_with_permissions(dhcp_temp_dir)
                    return True, final_output_path

        print_error(f"[{self.name}] Output file not found in {segmentations_dir}.")
        _remove_directory_with_permissions(dhcp_temp_dir)
        return False, None

class SVRTKMethod(SegmentationMethod):
    """Implementation of the SVRTK method.
    This method uses a Docker container to run the SVRTK auto brain segmentation pipeline.
    The required kwargs include:
    - `docker_image`: Docker image name for SVRTK.
    """
    @property
    def name(self) -> str: return "svrtk"

    def execute(self, input_files: List[str], output_dir: str, mask_files: Optional[List[str]] = None, age: Optional[float] = None, condition: Optional[str] = None, **kwargs) -> Tuple[bool, Optional[str]]:
        # Use instance parameters if execute parameters are None
        if age is None:
            age = self.age
            
        if mask_files is None or age is None:
            print_error(f"[{self.name}] Missing required parameters: mask_files and age are required.")
            return False, None
            
        stripped_path, _ = self.preprocess(input_files[0], mask_files[0], output_dir)
        docker_image = self.kwargs.get("docker_image") or get_docker_image(self.name)
        uid, gid = _get_user_info()

        data_dir = os.path.abspath(os.path.join(output_dir, ".."))
        
        # SVRTK needs input in its own directory
        svrtk_input_dir = os.path.join(output_dir, "svrtk-input")
        os.makedirs(svrtk_input_dir, exist_ok=True)
        shutil.copy2(stripped_path, svrtk_input_dir)
        
        docker_input_path = "/data/" + os.path.relpath(svrtk_input_dir, data_dir).replace(os.sep, "/")
        docker_output_path = "/data/" + os.path.relpath(output_dir, data_dir).replace(os.sep, "/")

        chown_cmd = _build_docker_chown_command(uid, gid, docker_output_path)
        
        docker_command = [
            "docker", "run", "--rm", "--gpus", "all",
            "-v", f"{data_dir}:/data",
            docker_image,
            "bash", "-c",
            (f"mkdir -p /home/tmp_proc && chmod 777 /home/tmp_proc && "
             f"bash /home/auto-proc-svrtk/scripts/auto-brain-bounti-segmentation-fetal.sh "
             f"{docker_input_path} {docker_output_path}{chown_cmd}")
        ]

        print_progress(f"[{self.name}] Running Docker command...")
        result = subprocess.run(docker_command, capture_output=True, **_SUBPROCESS_TEXT_KWARGS)
        _remove_directory_with_permissions(svrtk_input_dir) # Clean up temp input dir
        if result.returncode != 0:
            print_error(f"[{self.name}] Docker execution failed. Stderr:\n{result.stderr}")
            return False, None

        for file in os.listdir(output_dir):
            if file.endswith("-mask-brain_bounti-19.nii.gz"):
                final_output_path = os.path.join(output_dir, self.output_file_name)
                shutil.move(os.path.join(output_dir, file), final_output_path)
                return True, final_output_path
        
        print_error(f"[{self.name}] Output file not found in {output_dir}.")
        return False, None

# --- Neonatal Segmentation Method Implementations ---

class BIBSNetMethod(SegmentationMethod):
    """Implementation of the BIBSNet method.
    This method uses a Docker container to run the BIBSNet neonatal brain segmentation pipeline.
    The required kwargs include:
    - `docker_image`: Docker image name for BIBSNet.
    - `subject_label`: Subject label for BIDS structure (default: "01").
    - `session_label`: Session label for BIDS structure (default: "01").
    """
    @property
    def name(self) -> str: return "bibsnet"
    
    def preprocess(self, input_file: str, mask_file: str, output_dir: str) -> Tuple[str, str]:
        print_progress(f"[{self.name}] uses raw inputs and creates a BIDS structure internally. Skipping default preprocessing.")
        return input_file, input_file
        
    def execute(self, input_files: List[str], output_dir: str, mask_files: Optional[List[str]] = None, age: Optional[float] = None, condition: Optional[str] = None, **kwargs) -> Tuple[bool, Optional[str]]:
        docker_image = self.kwargs.get("docker_image") or get_docker_image(self.name)
        subject_label = self.kwargs.get("subject_label", "01")
        session_label = self.kwargs.get("session_label", "01")

        # Determine modality from the Scan metadata (preferred) rather than from filenames.
        # This is important because pipeline intermediates like "*_brain.nii.gz" do not
        # necessarily encode the original modality in the filename.
        scan_modality = kwargs.get("scan_modality", None)

        modality_val = getattr(scan_modality, "value", scan_modality)
        modality_val_str = str(modality_val).upper() if modality_val is not None else ""

        if "T1" in modality_val_str:
            bids_modality = "T1w"
        elif "T2" in modality_val_str:
            bids_modality = "T2w"
        else:
            # Default to T2w as it's the most common input for neonatal BIBSNet.
            bids_modality = "T2w"
            if modality_val_str:
                print_warning(f"[{self.name}] Unrecognized scan_modality '{modality_val_str}', defaulting to '{bids_modality}'.")
            else:
                print_warning(f"[{self.name}] scan_modality not provided; defaulting to '{bids_modality}'.")

        # Paths and expected output name
        bibs_output_root = os.path.join(output_dir, "bibs-raw-output")
        bibsnet_out_anat = os.path.join(
            bibs_output_root,
            "bibsnet",
            f"sub-{subject_label}",
            f"ses-{session_label}",
            "anat",
        )
        expected_file = f"sub-{subject_label}_ses-{session_label}_space-{bids_modality}_desc-aseg_dseg.nii.gz"
        cached_output = os.path.join(bibsnet_out_anat, expected_file)

        # If a previous run already produced the expected output, reuse it.
        if os.path.exists(cached_output):
            print_progress(f"[{self.name}] Found existing output, reusing: {cached_output}")
            final_output_path = os.path.join(output_dir, self.output_file_name)
            shutil.copy2(cached_output, final_output_path)
            return True, final_output_path
        bids_input_root = os.path.join(output_dir, "bibs-input")
        bids_sub_dir = os.path.join(bids_input_root, f"sub-{subject_label}", f"ses-{session_label}", "anat")
        os.makedirs(bids_sub_dir, exist_ok=True)

        for file_path in input_files:
            bids_fname = f"sub-{subject_label}_ses-{session_label}_{bids_modality}.nii.gz"
            shutil.copy2(file_path, os.path.join(bids_sub_dir, bids_fname))

        os.makedirs(bibs_output_root, exist_ok=True)
        
        docker_command = [
            "docker", "run", "--rm",
            "-v", f"{os.path.abspath(bids_input_root)}:/input",
            "-v", f"{os.path.abspath(bibs_output_root)}:/output",
            docker_image,
            "/input", "/output", "participant",
            "-participant", subject_label
        ]

        print_progress(f"[{self.name}] Running Docker command...")
        result = subprocess.run(docker_command, capture_output=True, **_SUBPROCESS_TEXT_KWARGS)
        if result.returncode != 0:
            print_error(f"[{self.name}] Docker execution failed. Stderr:\n{result.stderr}")
            _remove_directory_with_permissions(bids_input_root)
            _remove_directory_with_permissions(bibs_output_root)
            return False, None

        # Input no longer needed; safe to clean up after successful Docker run.
        _remove_directory_with_permissions(bids_input_root)

        if os.path.exists(cached_output):
            final_output_path = os.path.join(output_dir, self.output_file_name)
            shutil.copy2(cached_output, final_output_path)
            _remove_directory_with_permissions(bibs_output_root)
            return True, final_output_path

        print_error(f"[{self.name}] Output file not found: {expected_file}")
        _remove_directory_with_permissions(bibs_output_root)
        return False, None

class SynthSegMethod(SegmentationMethod):
    """Implementation of the SynthSeg method.
    This method uses a conda environment to run the SynthSeg brain segmentation pipeline.
    The required kwargs include:
    - `synthseg_repository_path`: Path to the SynthSeg repository.
    - `synthseg_conda_env_name`: Name of the conda environment for SynthSeg.
    - `fast_mode`: Whether to use fast mode (default: False).
    - `parcellation`: Whether to include parcellation (default: True).
    - `use_cpu`: Whether to enforce CPU usage (default: False).
    - `num_threads`: Number of threads to use (default: 1).
    """
    @property
    def name(self) -> str: return "synthseg"
    
    def preprocess(self, input_file: str, mask_file: str, output_dir: str) -> Tuple[str, str]:
        print_progress(f"[{self.name}] uses raw inputs. Skipping default preprocessing.")
        return input_file, input_file

    def execute(self, input_files: List[str], output_dir: str, mask_files: Optional[List[str]] = None, age: Optional[float] = None, condition: Optional[str] = None, **kwargs) -> Tuple[bool, Optional[str]]:
        repo_path = self.kwargs.get("synthseg_repository_path") or get_synthseg_repository_path()
        conda_env = self.kwargs.get("synthseg_conda_env_name") or get_synthseg_conda_env()
        
        if not repo_path or not conda_env:
            print_error(f"[{self.name}] SynthSeg repository path or conda env not set. Skipping.")
            return False, None
            
        script_path = os.path.join(repo_path, "scripts/commands/SynthSeg_predict.py")
        final_output_path = os.path.join(output_dir, self.output_file_name)

        # Determine if conda_env is a path or a name
        if os.path.sep in conda_env or "/" in conda_env:
             conda_flag = "-p"
        else:
             # Try to resolve name to path to avoid issues with multiple conda installations
             resolved_path = _resolve_conda_env_path(conda_env)
             if resolved_path:
                 print_progress(f"[{self.name}] Resolved conda environment '{conda_env}' to path: {resolved_path}")
                 conda_env = resolved_path
                 conda_flag = "-p"
             else:
                 conda_flag = "-n"

        cmd = [
            "conda", "run", conda_flag, conda_env, "python", script_path,
            "--i", os.path.abspath(input_files[0]),
            "--o", os.path.abspath(final_output_path),
            "--threads", str(self.kwargs.get("num_threads", 1))
        ]
        
        # Check for available models and fallback to v1 if necessary
        model_20 = os.path.join(repo_path, "models", "synthseg_2.0.h5")
        model_10 = os.path.join(repo_path, "models", "synthseg_1.0.h5")
        
        is_v1 = False
        if not os.path.exists(model_20) and os.path.exists(model_10):
            print_warning(f"[{self.name}] SynthSeg 2.0 model not found, falling back to SynthSeg 1.0.")
            cmd.append("--v1")
            is_v1 = True
            
        # Check global config for CPU usage if not explicitly set in kwargs
        use_cpu = self.kwargs.get('use_cpu', False) or get_synthseg_use_cpu()
        if use_cpu:
            cmd.append("--cpu")
        
        if self.kwargs.get('fast_mode', False): cmd.append("--fast")
        
        if self.kwargs.get('parcellation', True):
            if is_v1:
                 print_warning(f"[{self.name}] Parcellation is not supported with SynthSeg 1.0. Skipping parcellation.")
            else:
                 cmd.append("--parc")
        
        print_progress(f"[{self.name}] Using conda environment: {conda_env}")
        print_progress(f"[{self.name}] Running command: {' '.join(cmd)}")
        
        # Use shell=True on Windows to ensure conda works correctly
        use_shell = _is_windows()
        cmd_to_run = " ".join(cmd) if use_shell else cmd
        
        run_env = os.environ.copy()
        if use_cpu:
            # Some TensorFlow builds still attempt GPU initialization unless CUDA is hidden.
            # This avoids cuBLAS failures on systems with older TF/CUDA combos.
            run_env["CUDA_VISIBLE_DEVICES"] = "-1"

        result = subprocess.run(cmd_to_run, capture_output=True, shell=use_shell, env=run_env, **_SUBPROCESS_TEXT_KWARGS)

        if result.returncode == 0 and os.path.exists(final_output_path):
            # SynthSeg may write outputs on a different voxel grid than the input (often 2x downsampled).
            # Downstream steps assume consistent grids, so resample labels back to the input grid.
            try:
                import nibabel as nib
                from nibabel.processing import resample_from_to

                input_img = nib.load(os.path.abspath(input_files[0]))
                out_img = nib.load(os.path.abspath(final_output_path))

                if out_img.shape[:3] != input_img.shape[:3]:
                    print_warning(
                        f"[{self.name}] Output grid {out_img.shape[:3]} does not match input grid {input_img.shape[:3]}. "
                        "Resampling SynthSeg labels to input grid (nearest-neighbor)."
                    )
                    # Use nearest-neighbor for label images
                    resampled_img = resample_from_to(out_img, input_img, order=0)
                    nib.save(resampled_img, os.path.abspath(final_output_path))
            except Exception as e:
                print_warning(f"[{self.name}] Failed to resample output to input grid: {e}")

            return True, final_output_path
        
        print_error(f"[{self.name}] Execution failed. Stderr:\n{result.stderr}")
        return False, None
