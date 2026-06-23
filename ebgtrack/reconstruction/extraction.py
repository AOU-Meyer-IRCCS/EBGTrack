"""
Brain extraction module for the brain analysis package.
Handles extraction of brain from fetal and neonatal MRI data.
"""

import os
import sys
import subprocess
import shutil
from glob import glob
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_dilation, label, distance_transform_edt, center_of_mass, find_objects
from typing import Dict, List, Optional, Union, Tuple, Any
from pathlib import Path  # Import Path here for use in multiple functions

from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ..utils.io import ensure_dir_exists
from ..utils.docker_utils import (
    build_docker_command, 
    run_docker_command, 
    get_user_info, 
    build_docker_chown_command
)
from ..configs.configuration import get_docker_image
import platform

_SUBPROCESS_TEXT_KWARGS = {"text": True, "encoding": "utf-8", "errors": "replace"}
_SVRTK_BET_SCRIPT = "auto-brain-bet-segmentation-fetal.sh"
_SVRTK_BOUNTI_SCRIPT = "auto-brain-bounti-segmentation-fetal.sh"


def svrtk_strip_brain_volume(
    input_file: str,
    mask_file: str,
    output_dir: str,
    strip_dilate_iterations: int = 5,
    stripped_tag: str = "svrtk_stripped",
) -> str:
    """Skull-strip *input_file* using a dilated *mask_file* (same as SVRTKMethod.preprocess)."""
    from ..utils.io import load_nifti, save_nifti

    data, img = load_nifti(input_file)
    mask_data, _ = load_nifti(mask_file)
    dilated_mask = binary_dilation(mask_data, iterations=strip_dilate_iterations).astype(data.dtype)
    stripped_data = np.where(dilated_mask > 0, data, 0)
    input_stem = os.path.basename(input_file).split(".")[0]
    stripped_path = os.path.join(output_dir, f"{input_stem}_{stripped_tag}.nii.gz")
    save_nifti(stripped_data, img.affine, stripped_path)
    print_file(f"SVRTK strip saved to {stripped_path}")
    return stripped_path


def binarize_mask(
    input_files: Union[str, List[str]],
    output_dir: str,
    overwrite: bool = True,
    dilate_iterations: int = 5,
    **kwargs
) -> bool:
    """
    Binarize a volume to a mask.
    """
    try:
        print_progress("Starting mask binarization...")

        # Normalize input_files to list
        if isinstance(input_files, str):
            input_files = [input_files]

        # Build a safe list of files to process without mutating the original list
        to_process: List[str] = []

        for in_file in input_files or []:
            # Skip inputs that are already masks
            if in_file.endswith("_mask.nii.gz"):
                print_warning(f"Input file {in_file} is already a mask. Skipping.")
                continue

            # Determine expected output path for this input
            base = Path(Path(in_file).stem).stem  # strips .nii.gz
            expected_output = os.path.join(output_dir, f"{base}_mask.nii.gz")

            # If not overwriting and output already exists, skip this input
            if not overwrite and os.path.exists(expected_output):
                print_warning(f"Output file {expected_output} already exists. Skipping.")
                continue

            to_process.append(in_file)

        if not to_process:
            print_warning("No input files to process. Skipping.")
            return True

        # Create output directory
        ensure_dir_exists(output_dir)

        # Process each file
        for in_file in to_process:
            import nibabel as nib
            from ..utils.io import load_nifti
            f_data, img = load_nifti(in_file)

            # Binarize then optionally dilate (iterations=0 must skip dilation:
            # scipy binary_dilation with iterations=0 fills the entire volume).
            mask_data = (f_data > 0)
            if dilate_iterations > 0:
                dilated_mask_data = binary_dilation(
                    mask_data, iterations=dilate_iterations
                ).astype(np.uint8)
            else:
                dilated_mask_data = mask_data.astype(np.uint8)

            # Save with a clean uint8 header (do not reuse intensity image header).
            dilated_mask_img = nib.Nifti1Image(dilated_mask_data, img.affine)
            base = Path(Path(in_file).stem).stem
            output_file = os.path.join(output_dir, f"{base}_mask.nii.gz")
            nib.save(dilated_mask_img, output_file)
            print_file(f"Binarized mask saved to {output_file}")

        return True

    except Exception as e:
        from ..utils.exceptions import ProcessingError
        raise ProcessingError("mask_binarization", f"Error in mask binarization: {str(e)}")
                

def _check_existing_masks(input_files: List[str], output_dir: str) -> Tuple[bool, List[str]]:
    """
    Check if mask files already exist for all input files.
    
    Returns:
        Tuple of (all_exist: bool, existing_mask_paths: List[str])
    """
    if not os.path.exists(output_dir):
        return False, []
    
    existing_masks = []
    for input_file in input_files:
        base_name = os.path.splitext(os.path.splitext(os.path.basename(input_file))[0])[0]
        mask_path = os.path.join(output_dir, f"{base_name}_mask.nii.gz")
        
        if os.path.exists(mask_path):
            existing_masks.append(mask_path)
        else:
            return False, []
    
    return True, existing_masks

def extract_brain_mask(
    input_files: Union[str, List[str]],
    output_dir: str,
    method: str = "hd-bet",
    dilate_iterations: int = 5,
    dilate_selem: Optional[np.ndarray] = None,
    overwrite: bool = False,
    keep_largest_component: bool = False,
    **kwargs
) -> List[str]:
    """
    Extracts a brain mask from MRI data using different methods.

    - 'hd-bet': Runs locally for robust skull-stripping.
    - 'niftymic': Runs via Docker using a 'chown' strategy for permissions.
    - 'nesvor': Runs 'nesvor segment-stack' via Docker (requires GPU).
    - 'fetal-bet': Runs the Fetal-BET Docker image to segment fetal brain masks.
    - 'svrtk-bet': SVRTK bounti Docker (``auto-brain-bounti-segmentation-fetal.sh``), same BET
      as inside SVRTK segmentation. Writes ``{input_base}-mask-bet-1.nii.gz`` unchanged.
    
    Args:
        input_files: Input file(s) to extract brain masks from
        output_dir: Directory to save output masks
        method: Extraction method ('hd-bet', 'niftymic', 'nesvor', 'fetal-bet', or 'svrtk-bet')
        dilate_iterations: Number of dilation iterations
        dilation_selem: Custom structuring element for dilation. If None, uses standard 3x3x3 cube.
        overwrite: Whether to overwrite existing masks
        keep_largest_component: Whether to keep only the largest connected component
    
    Returns:
        List of paths to created mask files, or empty list if failed.
    """
    try:
        if isinstance(input_files, str):
            input_files = [input_files]

        # Check for existing masks before processing
        all_masks_exist, existing_masks = _check_existing_masks(input_files, output_dir)
        
        if all_masks_exist and not overwrite:
            print_warning(f"All mask files already exist in {output_dir} and overwrite=False. Skipping extraction.")
            for mask in existing_masks:
                print_file(f"Using existing mask: {mask}")
            return existing_masks

        os.makedirs(output_dir, exist_ok=True)

        if method == "hd-bet":
            print_progress("Starting brain mask extraction (HD-BET)...")
            return _run_hd_bet(input_files, output_dir, dilate_iterations, keep_largest_component, dilate_selem)
        
        elif method == "niftymic":
            print_progress("Starting brain mask extraction (NiftyMIC via Docker)...")
            return _run_niftymic_with_chown(input_files, output_dir, dilate_iterations, keep_largest_component, dilate_selem)
        
        elif method == "nesvor":
            print_progress("Starting brain mask extraction (Nesvor segment-stack via Docker)...")
            return _run_nesvor_segment_stack(input_files, output_dir, dilate_iterations, keep_largest_component, dilate_selem, **kwargs)

        elif method == "fetal-bet":
            print_progress("Starting brain mask extraction (Fetal-BET via Docker)...")
            return _run_fetal_bet(
                input_files,
                output_dir,
                dilate_iterations,
                keep_largest_component=keep_largest_component,
                dilation_selem=dilate_selem,
                **kwargs,
            )

        elif method in ("svrtk-bet", "svrtk-bounti-bet"):
            print_progress(
                "Starting brain mask extraction (SVRTK bounti BET, same Docker as segmentation)..."
            )
            return _run_svrtk_bet(
                input_files,
                output_dir,
                dilate_iterations,
                keep_largest_component=keep_largest_component,
                dilation_selem=dilate_selem,
                **kwargs,
            )

        else:
            print_error(
                f"Invalid method '{method}'. Please choose 'hd-bet', 'niftymic', 'nesvor', "
                "'fetal-bet', or 'svrtk-bet'."
            )
            return []

    except Exception as e:
        print_error(f"An unexpected error occurred in extract_brain_mask: {str(e)}")
        return []
    
def _run_hd_bet(input_files: List[str], output_dir: str, dilate_iterations: int, keep_largest_component: bool = False, dilation_selem: Optional[np.ndarray] = None) -> List[str]:
    """Helper function to run the HD-BET extraction logic locally."""
    if not shutil.which("hd-bet"):
        print_error("HD-BET executable not found. Please install it and ensure it's in your PATH.")
        return []

    def _preferred_device() -> str:
        try:
            import torch  # type: ignore

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    
    created_files = []
    try:
        for input_file in input_files:
            base_name = os.path.splitext(os.path.splitext(os.path.basename(input_file))[0])[0]
            mask_output_path = os.path.join(output_dir, f"{base_name}_mask.nii.gz")
            bet_output_path = os.path.join(output_dir, f"{base_name}.nii.gz")
            print_progress(f"Running HD-BET on file: {base_name}")

            # Normalize paths for HD-BET/SimpleITK compatibility on Windows
            # Convert backslashes to forward slashes to avoid path issues
            input_file_normalized = os.path.abspath(input_file).replace("\\", "/")
            bet_output_path_normalized = os.path.abspath(bet_output_path).replace("\\", "/")

            # NOTE: HD-BET with --save_bet_mask generates:
            # {output_name}.nii.gz (brain) and {output_name}_bet.nii.gz 
            base_cmd = [
                "hd-bet",
                "-i",
                input_file_normalized,
                "-o",
                bet_output_path_normalized,
                "--save_bet_mask",
            ]

            preferred = _preferred_device()

            def _run(device: str) -> subprocess.CompletedProcess:
                cmd = [*base_cmd, "-device", device]
                if device == "cpu":
                    cmd.append("--disable_tta")
                print_progress(f"  Executing: {' '.join(cmd)}")
                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                if result.stdout:
                    print_progress(f"  HD-BET output: {result.stdout}")
                return result

            try:
                result = _run(preferred)
                # List files generated to debug
                files_after = [f for f in os.listdir(output_dir) if base_name in f]
                print_progress(f"  Files after HD-BET execution: {files_after}")
            except subprocess.CalledProcessError as e:
                print_warning(f"HD-BET failed on device '{preferred}'. Error: {e.stderr}")
                alt_device = "cpu" if preferred == "cuda" else "cuda"
                print_progress(f"  Retrying HD-BET on alternative device: {alt_device}")
                result = _run(alt_device)
                # List files generated to debug
                files_after = [f for f in os.listdir(output_dir) if base_name in f]
                print_progress(f"  Files after HD-BET execution: {files_after}")
            generated_bet_mask_path = os.path.join(output_dir, f"{base_name}_bet.nii.gz")
            generated_original_path = os.path.join(output_dir, f"{base_name}.nii.gz")
            
            if os.path.exists(generated_bet_mask_path):
                print_progress(f"  Found HD-BET mask: {os.path.basename(generated_bet_mask_path)}")
                shutil.move(generated_bet_mask_path, mask_output_path)
                _process_and_save_mask(mask_output_path, dilate_iterations, keep_largest_component, selem=dilation_selem)
                created_files.append(mask_output_path)
            else:
                # Debug: list all files in output_dir to see what HD-BET actually created
                files_in_dir = sorted([f for f in os.listdir(output_dir) if base_name in f])
                print_error(f"HD-BET did not generate the expected mask for {base_name}")
                print_error(f"Expected: {generated_bet_mask_path}")
                print_error(f"Files containing '{base_name}' in {output_dir}: {files_in_dir}")
                return []
            
            # Clean up the original volume copy (we only need the mask)
            if os.path.exists(generated_original_path):
                os.remove(generated_original_path)
        print_success("HD-BET brain mask extraction completed successfully.")
        return created_files
    except Exception as e:
        print_error(f"An error occurred during HD-BET processing: {str(e)}")
        return []
    
def _run_niftymic_with_chown(input_files: List[str], output_dir: str, dilate_iterations: int, keep_largest_component: bool = False, dilation_selem: Optional[np.ndarray] = None) -> List[str]:
    """
    Runs NiftyMIC brain segmentation using Docker and a final 'chown' command
    to fix file ownership and prevent permission errors.
    
    Returns:
        List of paths to created mask files, or empty list if failed.
    """
    try:
        docker_image = get_docker_image("niftymic")

        # Get host user info to apply ownership later
        uid, gid = get_user_info()

        # Prepare paths - ENSURE ABSOLUTE PATHS
        abs_output_dir = os.path.abspath(output_dir)
        abs_input_files = [os.path.abspath(f) for f in input_files]
        
        output_mask_files = [
            os.path.join(abs_output_dir, f"{Path(Path(f).stem).stem}_mask.nii.gz")
            for f in abs_input_files
        ]
        
        # Determine the common base directory to mount as a Docker volume
        base_dir = os.path.commonpath([*abs_input_files, abs_output_dir])
        
        # CRITICAL: Ensure base_dir is absolute to avoid Docker volume name errors
        if not os.path.isabs(base_dir):
            base_dir = os.path.abspath(base_dir)
        
        # Translate host paths to paths inside the container (ensure forward slashes for Docker)
        docker_input_paths = [f"/data/{os.path.relpath(f, base_dir).replace(os.sep, '/')}" for f in abs_input_files]
        docker_mask_paths = [f"/data/{os.path.relpath(f, base_dir).replace(os.sep, '/')}" for f in output_mask_files]
        docker_output_dir_path = f"/data/{os.path.relpath(abs_output_dir, base_dir).replace(os.sep, '/')}"

        # Build the 'chown' command to fix permissions after the main process
        chown_cmd = build_docker_chown_command(uid, gid, docker_output_dir_path)

        # Build the full command to be executed inside the container
        internal_shell_cmd = (
            f"niftymic_segment_fetal_brains "
            f"--filenames {' '.join(docker_input_paths)} "
            f"--filenames-masks {' '.join(docker_mask_paths)}"
            f"{chown_cmd}"  # Append the ownership command
        )

        # Assemble the final 'docker run' command list
        docker_command = [
            "docker", "run", "--rm",
            "-v", f"{base_dir}:/data",            
            docker_image,
            "bash", "-c", internal_shell_cmd
        ]

        print_progress(f"Running Docker command: {' '.join(docker_command)}")
        result = subprocess.run(docker_command, capture_output=True, text=True)

        if result.returncode != 0:
            print_error(f"NiftyMIC Docker execution failed. Stderr:\n{result.stderr}")
            return []

        # Post-process the generated masks (e.g., dilate)
        created_files = []
        print_progress("Post-processing generated masks...")
        for mask_path in output_mask_files:
            if os.path.exists(mask_path):
                _process_and_save_mask(mask_path, dilate_iterations, keep_largest_component, selem=dilation_selem)
                created_files.append(mask_path)
            else:
                print_warning(f"NiftyMIC did not generate the expected mask: {mask_path}")
        
        print_success("NiftyMIC brain mask extraction completed successfully.")
        return created_files

    except Exception as e:
        print_error(f"An error occurred during NiftyMIC Docker processing: {str(e)}")
        return []

def _run_nesvor_segment_stack(
    input_files: List[str], 
    output_dir: str, 
    dilate_iterations: int,
    keep_largest_component: bool = False,
    dilation_selem: Optional[np.ndarray] = None,
    **kwargs: Any
) -> List[str]:
    """
    Runs 'nesvor segment-stack' command using Docker and 'chown' for permissions.
    
    Returns:
        List of paths to created mask files, or empty list if failed.
    """
    try:
        docker_image = get_docker_image("nesvor")
        uid, gid = get_user_info()

        # --- Path Preparation - ENSURE ABSOLUTE PATHS ---
        abs_input_stacks = [os.path.abspath(f) for f in input_files]
        abs_output_dir = os.path.abspath(output_dir)

        # Define expected output paths based on convention
        output_mask_files = [
            os.path.join(abs_output_dir, f"{Path(Path(f).stem).stem}_mask.nii.gz")
            for f in abs_input_stacks
        ]
        abs_output_mask_files = [os.path.abspath(f) for f in output_mask_files]
        
        # Collect all paths to find a common base for mounting
        all_paths = [*abs_input_stacks, abs_output_dir, *abs_output_mask_files]
        
        # Add optional paths from kwargs
        docker_stack_masks_paths = []
        if "stack_masks" in kwargs and kwargs["stack_masks"]:
            abs_stack_masks = [os.path.abspath(m) for m in kwargs["stack_masks"]]
            all_paths.extend(abs_stack_masks)

        docker_volume_mask_path = None
        if "volume_mask" in kwargs and kwargs["volume_mask"]:
            abs_volume_mask = os.path.abspath(kwargs["volume_mask"])
            all_paths.append(abs_volume_mask)
        
        docker_output_json_path = None
        if "output_json" in kwargs and kwargs["output_json"]:
            abs_output_json = os.path.abspath(kwargs["output_json"])
            all_paths.append(abs_output_json)

        base_dir = os.path.commonpath(all_paths)
        
        # CRITICAL: Ensure base_dir is absolute to avoid Docker volume name errors
        if not os.path.isabs(base_dir):
            base_dir = os.path.abspath(base_dir)
        
        docker_mount_path = "/data"

        # --- Translate Host Paths to Docker Paths (ensure forward slashes for Docker) ---
        docker_input_paths = [f"{docker_mount_path}/{os.path.relpath(f, base_dir).replace(os.sep, '/')}" for f in abs_input_stacks]
        docker_mask_paths = [f"{docker_mount_path}/{os.path.relpath(f, base_dir).replace(os.sep, '/')}" for f in abs_output_mask_files]
        docker_output_dir_path = f"{docker_mount_path}/{os.path.relpath(abs_output_dir, base_dir).replace(os.sep, '/')}"

        if "stack_masks" in kwargs and kwargs["stack_masks"]:
            docker_stack_masks_paths = [f"{docker_mount_path}/{os.path.relpath(p, base_dir).replace(os.sep, '/')}" for p in abs_stack_masks]
        if "volume_mask" in kwargs and kwargs["volume_mask"]:
            docker_volume_mask_path = f"{docker_mount_path}/{os.path.relpath(abs_volume_mask, base_dir).replace(os.sep, '/')}"
        if "output_json" in kwargs and kwargs["output_json"]:
            docker_output_json_path = f"{docker_mount_path}/{os.path.relpath(abs_output_json, base_dir).replace(os.sep, '/')}"

        # --- Build Internal Command ---
        cmd_parts = [
            "nesvor segment-stack",
            f"--input-stacks {' '.join(docker_input_paths)}",
            f"--output-stack-masks {' '.join(docker_mask_paths)}",
            f"--device {kwargs.get('device', 0)}",
            f"--verbose {kwargs.get('verbose', 1)}",
            f"--background-threshold {kwargs.get('background_threshold', 0.0)}",
            f"--batch-size-seg {kwargs.get('batch_size_seg', 16)}",
            f"--dilation-radius-seg {kwargs.get('dilation_radius_seg', 1.0)}",
            f"--threshold-small-seg {kwargs.get('threshold_small_seg', 0.1)}"
        ]

        if docker_stack_masks_paths:
            cmd_parts.append(f"--stack-masks {' '.join(docker_stack_masks_paths)}")
        if docker_volume_mask_path:
            cmd_parts.append(f"--volume-mask {docker_volume_mask_path}")
        if docker_output_json_path:
            cmd_parts.append(f"--output-json {docker_output_json_path}")

        if kwargs.get("stacks_intersection"):
            cmd_parts.append("--stacks-intersection")
        if kwargs.get("otsu_thresholding"):
            cmd_parts.append("--otsu-thresholding")
        if kwargs.get("no_augmentation_seg"):
            cmd_parts.append("--no-augmentation-seg")

        # Add chown command to fix output permissions
        chown_cmd = build_docker_chown_command(uid, gid, docker_output_dir_path)
        internal_shell_cmd = " ".join(cmd_parts) + chown_cmd
        
        # --- Build Full Docker Command ---
        docker_cmd = build_docker_command(
            image=docker_image,
            volumes={base_dir: docker_mount_path},
            command=["bash", "-c", internal_shell_cmd],
            additional_args=["--gpus", "all", "--ipc=host"],
            user_permissions=False  # We are handling chown manually
        )

        # --- Execute ---
        print_progress(f"Running Docker command: {' '.join(docker_cmd)}")
        result = run_docker_command(docker_cmd, capture_output=True, check=False)

        if result.returncode != 0:
            print_error(f"Nesvor segment-stack failed. Stderr:\n{result.stderr}")
            return []

        # --- Post-process and Verify ---
        created_files = []
        print_progress("Post-processing generated masks...")
        for mask_path in output_mask_files:
            if os.path.exists(mask_path):
                # Apply the standard post-processing (binarize/dilate) and keep largest component
                _process_and_save_mask(mask_path, dilate_iterations, keep_largest_component=keep_largest_component, selem=dilation_selem)
                created_files.append(mask_path)
            else:
                print_warning(f"Nesvor did not generate the expected mask: {mask_path}")
        
        if not created_files:
             print_error("No mask files were generated by Nesvor.")
             return []

        print_success("Nesvor brain mask extraction completed successfully.")
        return created_files

    except Exception as e:
        print_error(f"An error occurred during Nesvor segment-stack processing: {str(e)}")
        return []


def _ensure_fetal_bet_weights(docker_image: str) -> str:
    """Cache Fetal-BET weights extracted from the Docker image."""
    import ebgtrack

    cache_dir = Path(ebgtrack.__file__).parent / "resources" / "fetal_bet"
    cache_dir.mkdir(parents=True, exist_ok=True)
    weights_path = cache_dir / "AttUNet.pth"
    if weights_path.exists():
        return str(weights_path)

    print_progress("Extracting Fetal-BET weights from Docker image (one-time)...")
    with weights_path.open("wb") as handle:
        subprocess.run(
            ["docker", "run", "--rm", "--entrypoint", "cat", docker_image, "/app/src/saved_models/AttUNet.pth"],
            check=True,
            stdout=handle,
        )
    return str(weights_path)


def _docker_cuda_arch_incompatible(stderr: str) -> bool:
    return "no kernel image is available for execution on the device" in (stderr or "")


def _finalize_fetal_bet_masks(
    abs_input_files: List[str],
    abs_output_dir: str,
    dilate_iterations: int,
    keep_largest_component: bool,
    dilation_selem: Optional[np.ndarray],
) -> List[str]:
    """Rename predicted masks and reject empty or full-volume outputs."""
    from ..utils.io import load_nifti

    created_files: List[str] = []
    for src_in in abs_input_files:
        base_name = Path(Path(src_in).stem).stem
        predicted = os.path.join(abs_output_dir, f"{base_name}_predicted_mask.nii.gz")
        final_mask = os.path.join(abs_output_dir, f"{base_name}_mask.nii.gz")

        if not os.path.exists(predicted):
            matches = sorted(glob(os.path.join(abs_output_dir, f"{base_name}*predicted_mask*.nii.gz")))
            if matches:
                predicted = matches[0]

        if not os.path.exists(predicted):
            print_warning(f"Fetal-BET did not generate the expected mask for {base_name}")
            continue

        if os.path.abspath(predicted) != os.path.abspath(final_mask):
            os.replace(predicted, final_mask)
        _process_and_save_mask(
            final_mask,
            dilate_iterations,
            keep_largest_component=keep_largest_component,
            selem=dilation_selem,
        )
        mask_data, _ = load_nifti(final_mask)
        positive_voxels = int((mask_data > 0).sum())
        if positive_voxels == 0:
            print_error(f"Fetal-BET produced an empty mask for {base_name}")
            continue
        if positive_voxels == mask_data.size:
            print_error(
                f"Fetal-BET produced a full-volume mask for {base_name} "
                f"({positive_voxels} voxels). This usually indicates a failed inference run."
            )
            continue
        created_files.append(final_mask)

    return created_files


def _run_fetal_bet_native(
    input_data_path: str,
    output_dir: str,
    patched_inference_path: str,
    weights_path: str,
    threshold: Optional[float],
) -> bool:
    """Run patched Fetal-BET inference on the host GPU (no Docker)."""
    try:
        import torch
    except ImportError:
        print_error("Host GPU fallback requires PyTorch in the active Python environment.")
        return False

    if not torch.cuda.is_available():
        print_error("Host GPU fallback requested but CUDA is not available.")
        return False

    cmd = [
        sys.executable,
        patched_inference_path,
        "--saved_model_path",
        weights_path,
        "--data_path",
        input_data_path,
        "--save_path",
        output_dir,
        "--n_gpu",
        "1",
        "--device",
        "cuda",
    ]
    if threshold is not None:
        cmd.extend(["--threshold", str(threshold)])

    print_progress("Running Fetal-BET natively on host GPU...")
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print_error(f"Native Fetal-BET GPU inference failed. Stderr:\n{result.stderr}")
        return False
    return True


def _run_svrtk_bounti_docker(input_file: str, output_dir: str) -> Optional[str]:
    """Run ``auto-brain-bounti-segmentation-fetal.sh`` and return the ``*-mask-bet-1.nii.gz`` path."""
    docker_image = get_docker_image("svrtk")
    uid, gid = get_user_info()
    abs_output_dir = os.path.abspath(output_dir)
    os.makedirs(abs_output_dir, exist_ok=True)

    input_file = os.path.abspath(input_file)
    base_name = os.path.splitext(os.path.splitext(os.path.basename(input_file))[0])[0]
    expected_mask = os.path.join(abs_output_dir, f"{base_name}-mask-bet-1.nii.gz")

    svrtk_input_dir = os.path.join(abs_output_dir, f"_svrtk_bet_input_{base_name}")
    if os.path.exists(svrtk_input_dir):
        shutil.rmtree(svrtk_input_dir, ignore_errors=True)
    os.makedirs(svrtk_input_dir)
    shutil.copy2(input_file, os.path.join(svrtk_input_dir, os.path.basename(input_file)))

    data_dir = os.path.dirname(abs_output_dir)
    docker_input_path = "/data/" + os.path.relpath(svrtk_input_dir, data_dir).replace(os.sep, "/")
    docker_output_path = "/data/" + os.path.relpath(abs_output_dir, data_dir).replace(os.sep, "/")
    chown_cmd = build_docker_chown_command(uid, gid, docker_output_path)

    docker_command = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{data_dir}:/data",
        docker_image,
        "bash", "-c",
        (
            f"mkdir -p /home/tmp_proc && chmod 777 /home/tmp_proc && "
            f"bash /home/auto-proc-svrtk/scripts/{_SVRTK_BOUNTI_SCRIPT} "
            f"{docker_input_path} {docker_output_path}{chown_cmd}"
        ),
    ]

    print_progress(f"Running SVRTK bounti BET on {base_name}...")
    result = subprocess.run(docker_command, capture_output=True, **_SUBPROCESS_TEXT_KWARGS)
    shutil.rmtree(svrtk_input_dir, ignore_errors=True)

    if result.returncode != 0:
        print_error(f"SVRTK bounti BET failed for {base_name}. Stderr:\n{result.stderr}")
        return None

    if os.path.exists(expected_mask):
        return expected_mask

    for candidate in os.listdir(abs_output_dir):
        if candidate.endswith("-mask-bet-1.nii.gz") and candidate.startswith(base_name):
            return os.path.join(abs_output_dir, candidate)

    print_error(f"SVRTK bounti BET did not produce *-mask-bet-1.nii.gz for {base_name}")
    return None


def _run_svrtk_bet(
    input_files: List[str],
    output_dir: str,
    dilate_iterations: int,
    keep_largest_component: bool = False,
    dilation_selem: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> List[str]:
    """SVRTK brain mask via bounti Docker — identical BET stage to SVRTK segmentation."""
    created_files: List[str] = []
    for input_file in input_files:
        bet_mask_path = _run_svrtk_bounti_docker(input_file, output_dir)
        if not bet_mask_path:
            continue
        created_files.append(bet_mask_path)
        print_file(f"SVRTK BET mask saved to {bet_mask_path}")

    if created_files:
        print_success("SVRTK bounti BET brain mask extraction completed successfully.")
    return created_files


def _run_fetal_bet(
    input_files: List[str],
    output_dir: str,
    dilate_iterations: int,
    keep_largest_component: bool = False,
    dilation_selem: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> List[str]:
    """Run Fetal-BET via Docker and normalize outputs to '*_mask.nii.gz'.

    Notes:
        The upstream container saves outputs with postfix '_predicted_mask'.
        EBGTrack expects '*_mask.nii.gz', so we rename accordingly.
        
        If 'threshold' is provided in kwargs, uses a patched inference.py that
        applies the threshold instead of argmax for more inclusive segmentation.
    """
    try:
        docker_image = get_docker_image("fetal-bet")

        abs_output_dir = os.path.abspath(output_dir)
        os.makedirs(abs_output_dir, exist_ok=True)

        abs_input_files = [os.path.abspath(f) for f in input_files]
        input_dirs = {os.path.dirname(f) for f in abs_input_files}
        
        # Always mount patched inference.py: handles DataParallel checkpoints and optional threshold.
        threshold = kwargs.get("threshold", None)
        import ebgtrack
        ebgtrack_dir = Path(ebgtrack.__file__).parent
        patched_inference_path = os.path.join(ebgtrack_dir, "pyfix", "fetal_bet_inference_patched.py")
        use_patched_inference = os.path.exists(patched_inference_path)
        if not use_patched_inference:
            print_warning(
                f"Patched inference.py not found at {patched_inference_path}. "
                "Fetal-BET may fail to load model weights saved with DataParallel."
            )

        staging_dir = None
        native_input_data_path: Optional[str] = None
        if len(input_dirs) == 1:
            input_dir = next(iter(input_dirs))
            native_input_data_path = input_dir
            base_dir = os.path.commonpath([input_dir, abs_output_dir])
            if base_dir in ("", os.sep):
                base_dir = os.path.abspath(input_dir)
            if not os.path.isabs(base_dir):
                base_dir = os.path.abspath(base_dir)
            docker_mount_path = "/data"
            docker_data_path = f"{docker_mount_path}/{os.path.relpath(input_dir, base_dir).replace(os.sep, '/')}"
            docker_save_path = f"{docker_mount_path}/{os.path.relpath(abs_output_dir, base_dir).replace(os.sep, '/')}"
            volumes = {base_dir: docker_mount_path}
            
            if use_patched_inference:
                volumes[patched_inference_path] = "/app/src/codes/inference.py"
        else:
            # Fetal-BET takes a directory as input; stage files if they come from different folders.
            staging_dir = os.path.join(abs_output_dir, "_fetal_bet_input")
            if os.path.exists(staging_dir):
                shutil.rmtree(staging_dir)
            os.makedirs(staging_dir, exist_ok=True)

            seen_names: Dict[str, int] = {}
            staged_files: List[str] = []
            for f in abs_input_files:
                name = os.path.basename(f)
                if name in seen_names:
                    seen_names[name] += 1
                    name = f"{seen_names[name]}_{name}"
                else:
                    seen_names[name] = 0
                dst = os.path.join(staging_dir, name)
                shutil.copy2(f, dst)
                staged_files.append(dst)
            abs_input_files = staged_files
            native_input_data_path = staging_dir

            docker_mount_path = "/data"
            volumes = {abs_output_dir: docker_mount_path}
            docker_data_path = f"{docker_mount_path}/_fetal_bet_input"
            docker_save_path = docker_mount_path
            
            if use_patched_inference:
                volumes[patched_inference_path] = "/app/src/codes/inference.py"

        saved_model_path = kwargs.get("saved_model_path", "/app/src/saved_models/AttUNet.pth")

        # device is passed around EBGTrack as an int (GPU id >= 0, CPU < 0)
        device_id = kwargs.get("device", 0)
        use_gpu = isinstance(device_id, int) and device_id >= 0
        device_str = "cuda" if use_gpu else "cpu"
        # Upstream weights are stored with DataParallel prefix ('module.').
        n_gpu = int(kwargs.get("n_gpu", 2))

        def _build_cmd(_device_str: str, _use_gpu: bool) -> List[str]:
            _docker_args: List[str] = [
                "--ipc=host",
                "-e",
                "MPLCONFIGDIR=/tmp/matplotlib",
                "-e",
                "HOME=/tmp",
            ]
            if _use_gpu:
                _docker_args = ["--gpus", "all", *_docker_args]
            
            cmd = [
                "--saved_model_path",
                str(saved_model_path),
                "--data_path",
                str(docker_data_path),
                "--save_path",
                str(docker_save_path),
                "--n_gpu",
                str(n_gpu),
                "--device",
                _device_str,
            ]
            
            # Add threshold parameter if provided
            if threshold is not None:
                cmd.extend(["--threshold", str(threshold)])
            
            return build_docker_command(
                image=docker_image,
                volumes=volumes,
                command=cmd,
                additional_args=_docker_args,
                user_permissions=True,
                remove=True,
            )

        docker_cmd = _build_cmd(device_str, use_gpu)
        result = run_docker_command(docker_cmd, capture_output=True, check=False)
        docker_ok = result.returncode == 0

        if not docker_ok:
            stderr = result.stderr or ""
            print_error(f"Fetal-BET Docker execution failed (device={device_str}). Stderr:\n{stderr}")
            if (
                use_gpu
                and use_patched_inference
                and _docker_cuda_arch_incompatible(stderr)
            ):
                print_warning(
                    "Fetal-BET Docker image uses a PyTorch build incompatible with this GPU. "
                    "Retrying with native host GPU inference..."
                )
                weights_path = _ensure_fetal_bet_weights(docker_image)
                docker_ok = _run_fetal_bet_native(
                    native_input_data_path or abs_output_dir,
                    abs_output_dir,
                    patched_inference_path,
                    weights_path,
                    threshold,
                )
            else:
                return []

        created_files = _finalize_fetal_bet_masks(
            abs_input_files,
            abs_output_dir,
            dilate_iterations,
            keep_largest_component,
            dilation_selem,
        )

        if staging_dir and os.path.exists(staging_dir):
            shutil.rmtree(staging_dir)

        if not created_files:
            print_error("No mask files were generated by Fetal-BET.")
            return []

        print_success("Fetal-BET brain mask extraction completed successfully.")
        return created_files

    except Exception as e:
        print_error(f"An error occurred during Fetal-BET processing: {str(e)}")
        return []


def repair_brain_mask(mask_data, max_z_gap=20, xy_tolerance=20):
    """
    Repairs brain mask using Topological Markov Chain MRI Volumetric Reconstruction.
    1. 3D Component Mapping
    2. Sequence-Based Selection (Chain of Trust)
    3. Centroid Alignment (XY Drift Check)
    4. Multi-Block SDF Interpolation
    """
    # Ensure boolean
    mask_bool = (mask_data > 0)
    
    # 1. 3D Component Mapping
    labeled_array, num_features = label(mask_bool)
    if num_features == 0:
        return mask_bool

    components = []
    objs = find_objects(labeled_array)
    
    for i in range(num_features):
        obj_slice = objs[i]
        if obj_slice is None: continue
        
        z_slice = obj_slice[2]
        z_min = z_slice.start
        z_max = z_slice.stop - 1
        z_range = z_max - z_min
        
        components.append({
            'id': i + 1, # label IDs start at 1
            'z_min': z_min,
            'z_max': z_max,
            'z_range': z_range,
            'slice': obj_slice
        })

    if not components:
        return mask_bool

    # 2. Sequence-Based Selection
    # Anchor: largest Z-range
    anchor = max(components, key=lambda x: x['z_range'])
    
    # Build adjacency graph
    adj_matrix = {c['id']: [] for c in components}
    
    for i in range(len(components)):
        for j in range(i + 1, len(components)):
            c1 = components[i]
            c2 = components[j]
            
            # Determine vertical relationship
            if c1['z_max'] < c2['z_min']:
                lower, upper = c1, c2
                gap = c2['z_min'] - c1['z_max']
            elif c2['z_max'] < c1['z_min']:
                lower, upper = c2, c1
                gap = c1['z_min'] - c2['z_max']
            else:
                # Overlap
                gap = 0
                lower, upper = c1, c2 
            
            if gap <= max_z_gap:
                # 3. Allineamento Centroide (XY Drift Check)
                z_exit = lower['z_max']
                z_entry = upper['z_min']
                
                # Extract slices
                slice_exit = (labeled_array[:, :, z_exit] == lower['id'])
                slice_entry = (labeled_array[:, :, z_entry] == upper['id'])
                
                if not np.any(slice_exit) or not np.any(slice_entry):
                    continue
                    
                cy_l, cx_l = center_of_mass(slice_exit)
                cy_u, cx_u = center_of_mass(slice_entry)
                
                dist = np.sqrt((cx_l - cx_u)**2 + (cy_l - cy_u)**2)
                
                # Dynamic tolerance based on average radius
                area_l = np.sum(slice_exit)
                area_u = np.sum(slice_entry)
                radius_l = np.sqrt(area_l / np.pi)
                radius_u = np.sqrt(area_u / np.pi)
                avg_radius = (radius_l + radius_u) / 2
                
                dynamic_tolerance = max(xy_tolerance, avg_radius * 10.0)
                
                if dist <= dynamic_tolerance:
                    adj_matrix[c1['id']].append(c2['id'])
                    adj_matrix[c2['id']].append(c1['id'])

    # BFS to find connected chain from anchor
    queue = [anchor['id']]
    visited = {anchor['id']}
    chain_ids = {anchor['id']}
    
    while queue:
        curr = queue.pop(0)
        for neighbor in adj_matrix[curr]:
            if neighbor not in visited:
                visited.add(neighbor)
                chain_ids.add(neighbor)
                queue.append(neighbor)
    
    # 4. Interpolation SDF Multi-Block
    chain_comps = sorted([c for c in components if c['id'] in chain_ids], key=lambda x: x['z_min'])
    
    new_mask = np.zeros_like(mask_bool, dtype=bool)
    
    # Fill original components
    for c in chain_comps:
        new_mask[labeled_array == c['id']] = True
        
    # Fill gaps
    for i in range(len(chain_comps) - 1):
        lower = chain_comps[i]
        upper = chain_comps[i+1]
        
        z_start = lower['z_max']
        z_end = upper['z_min']
        
        if z_end > z_start + 1:
            # Interpolate
            slice_lower = (labeled_array[:, :, z_start] == lower['id'])
            slice_upper = (labeled_array[:, :, z_end] == upper['id'])
            
            # SDF: positive inside, negative outside
            # distance_transform_edt gives distance to 0 (background) -> positive inside
            # distance_transform_edt(~mask) gives distance to 0 (foreground) -> positive outside
            sdf_lower = distance_transform_edt(slice_lower) - distance_transform_edt(~slice_lower)
            sdf_upper = distance_transform_edt(slice_upper) - distance_transform_edt(~slice_upper)
            
            total_d = z_end - z_start
            
            for z in range(z_start + 1, z_end):
                d_lower = z - z_start
                d_upper = z_end - z
                
                # Formula: (SDF_A * d_B + SDF_B * d_A) / (d_A + d_B)
                sdf_interp = (sdf_lower * d_upper + sdf_upper * d_lower) / total_d
                
                new_mask[:, :, z] = (sdf_interp > 0)
                
    return new_mask.astype(mask_data.dtype)


def _keep_largest_connected_component(mask_data):
    """
    Keep only the largest connected component in a binary mask.
    
    Args:
        mask_data: Binary mask array
        
    Returns:
        Binary mask with only the largest connected component
    """
    from scipy.ndimage import label
    import numpy as np
    
    # Label connected components
    labeled_array, num_features = label(mask_data)
    
    if num_features == 0:
        return mask_data
    
    # Find the largest component
    component_sizes = np.bincount(labeled_array.ravel())
    # Ignore background (label 0)
    component_sizes[0] = 0
    largest_component_label = component_sizes.argmax()
    
    # Keep only the largest component
    largest_component_mask = (labeled_array == largest_component_label).astype(mask_data.dtype)
    
    return largest_component_mask


def _process_and_save_mask(mask_path: str, dilate_iterations: int, keep_largest_component: bool = False, selem: Optional[np.ndarray] = None):
    """Loads a mask, repairs it using topological markov chain logic, dilates, and saves it back to the same path.
    
    Args:
        mask_path: Path to the mask file
        dilate_iterations: Number of dilation iterations (or size of vertical dilation if selem is provided)
        keep_largest_component: Whether to keep only the largest connected component
        selem: Custom structuring element for dilation. If None, uses standard 3x3x3 cube.
    """
    from ..utils.io import load_nifti
    mask_data, mask_img = load_nifti(mask_path)
    
    # Binary mask
    mask_bool = (mask_data > 0)

    if dilate_iterations > 0 or selem is not None:
        if selem is not None:
            print_progress(f"Applying custom dilation to {os.path.basename(mask_path)}...")
            dilated = binary_dilation(mask_bool, structure=selem, iterations=1).astype(mask_data.dtype)
        else:
            print_progress(f"Applying standard dilation to {os.path.basename(mask_path)}...")
            dilated = binary_dilation(mask_bool, iterations=dilate_iterations).astype(mask_data.dtype)
    else:
        dilated = mask_bool.astype(mask_data.dtype)

    final_mask_data = dilated

    if keep_largest_component:
        print_progress(f"Keeping largest connected component for {os.path.basename(mask_path)}...")
        final_mask_data = _keep_largest_connected_component(dilated)
        
    processed_mask_img = nib.Nifti1Image(final_mask_data, mask_img.affine, mask_img.header)
    nib.save(processed_mask_img, mask_path)
    print_success(f"Processed and saved mask to {mask_path}")