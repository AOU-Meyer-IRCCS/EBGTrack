"""
Cropping module for preprocessing pipeline.

This module provides functionality to crop volumes to a centered bounding box
with user-defined dimensions.
"""

import os
import numpy as np
import traceback
from pathlib import Path
from typing import List, Tuple, Optional, Union
import nibabel as nib
from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ..utils.io import ensure_dir_exists
from ..utils.ebgt_logging import get_log_manager


def identify_highres_planes(affine: np.ndarray) -> Tuple[int, int]:
    """
    Identify the two high-resolution plane axes from the affine matrix.
    
    For fetal MRI stacks (high_res x high_res x low_res), this identifies
    which two axes have the smallest voxel size (high resolution).
    
    Args:
        affine: 4x4 affine matrix from NIfTI image
        
    Returns:
        Tuple of (axis1, axis2) representing the high-resolution plane indices (0, 1, or 2)
    """
    # Extract voxel sizes from affine matrix
    voxel_sizes = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    
    # Get the two axes with smallest voxel size (highest resolution)
    sorted_axes = np.argsort(voxel_sizes)
    highres_axis1, highres_axis2 = sorted_axes[0], sorted_axes[1]
    
    print_progress(f"  Voxel sizes: {voxel_sizes}")
    print_progress(f"  High-resolution plane axes: {highres_axis1}, {highres_axis2}")
    
    return int(highres_axis1), int(highres_axis2)


def compute_center_of_mass(data: np.ndarray) -> Tuple[int, int, int]:
    """
    Compute the center of mass of a 3D volume.
    
    Args:
        data: 3D numpy array
        
    Returns:
        Tuple of (x, y, z) coordinates of the center of mass
    """
    # Create coordinate arrays
    x, y, z = np.meshgrid(
        np.arange(data.shape[0]),
        np.arange(data.shape[1]),
        np.arange(data.shape[2]),
        indexing='ij'
    )
    
    # Compute weights (non-zero voxels)
    weights = data > 0
    total_weight = weights.sum()
    
    if total_weight == 0:
        # If all zeros, return geometric center
        return (data.shape[0] // 2, data.shape[1] // 2, data.shape[2] // 2)
    
    # Compute center of mass
    cx = int(np.sum(x * weights) / total_weight)
    cy = int(np.sum(y * weights) / total_weight)
    cz = int(np.sum(z * weights) / total_weight)
    
    return (cx, cy, cz)


def crop_volume_centered(
    data: np.ndarray,
    bbox_size: Tuple[int, int, int],
    center: Optional[Tuple[int, int, int]] = None
) -> Tuple[np.ndarray, Tuple[slice, slice, slice]]:
    """
    Crop a 3D volume to a centered bounding box of specified size.
    
    Args:
        data: 3D numpy array to crop
        bbox_size: Desired bounding box size as (x, y, z)
        center: Optional center point. If None, uses center of mass
        
    Returns:
        Tuple of (cropped_data, slices_used)
    """
    # Determine center point
    if center is None:
        center = compute_center_of_mass(data)
    
    cx, cy, cz = center
    bx, by, bz = bbox_size
    
    # Compute crop boundaries
    x_start = max(0, cx - bx // 2)
    x_end = min(data.shape[0], cx + bx // 2)
    
    y_start = max(0, cy - by // 2)
    y_end = min(data.shape[1], cy + by // 2)
    
    z_start = max(0, cz - bz // 2)
    z_end = min(data.shape[2], cz + bz // 2)
    
    # Adjust if requested size is larger than what's available
    if x_end - x_start < bx:
        if x_start == 0:
            x_end = min(data.shape[0], bx)
        elif x_end == data.shape[0]:
            x_start = max(0, data.shape[0] - bx)
    
    if y_end - y_start < by:
        if y_start == 0:
            y_end = min(data.shape[1], by)
        elif y_end == data.shape[1]:
            y_start = max(0, data.shape[1] - by)
    
    if z_end - z_start < bz:
        if z_start == 0:
            z_end = min(data.shape[2], bz)
        elif z_end == data.shape[2]:
            z_start = max(0, data.shape[2] - bz)
    
    # Create slices
    slices = (
        slice(x_start, x_end),
        slice(y_start, y_end),
        slice(z_start, z_end)
    )
    
    # Crop the data
    cropped_data = data[slices]
    
    # Pad if necessary to reach exact bbox_size
    pad_width = [
        (0, max(0, bx - cropped_data.shape[0])),
        (0, max(0, by - cropped_data.shape[1])),
        (0, max(0, bz - cropped_data.shape[2]))
    ]
    
    if any(p[1] > 0 for p in pad_width):
        cropped_data = np.pad(cropped_data, pad_width, mode='constant', constant_values=0)
    
    return (cropped_data, slices)


def crop_volume_highres_planes(
    data: np.ndarray,
    bbox_size: Tuple[int, int, int],
    affine: np.ndarray,
    center: Optional[Tuple[int, int, int]] = None
) -> Tuple[np.ndarray, Tuple[slice, slice, slice]]:
    """
    Crop a 3D volume only on the high-resolution plane axes.
    
    For fetal MRI stacks (high_res x high_res x low_res), this will crop
    only the two high-resolution axes, keeping the full extent along the
    low-resolution axis.
    
    Args:
        data: 3D numpy array to crop
        bbox_size: Desired bounding box size as (x, y, z) - only used for highres axes
        affine: 4x4 affine matrix to determine high-resolution axes
        center: Optional center point. If None, uses center of mass
        
    Returns:
        Tuple of (cropped_data, slices_used)
    """
    # Identify high-resolution plane axes
    highres_axis1, highres_axis2 = identify_highres_planes(affine)
    
    # Find the low-resolution axis (the one not in highres axes)
    all_axes = {0, 1, 2}
    lowres_axis = list(all_axes - {highres_axis1, highres_axis2})[0]
    
    print_progress(f"  Low-resolution axis: {lowres_axis} (will not be cropped)")
    
    # Determine center point
    if center is None:
        center = compute_center_of_mass(data)
    
    center_list = list(center)
    bbox_list = list(bbox_size)
    
    # Create a modified bbox_size that keeps full extent on low-res axis
    modified_bbox = bbox_list.copy()
    modified_bbox[lowres_axis] = data.shape[lowres_axis]
    
    print_progress(f"  Original bbox: {bbox_size}")
    print_progress(f"  Modified bbox (keeping full extent on axis {lowres_axis}): {modified_bbox}")
    
    # Use the standard cropping function with modified bbox
    # But force the center to be at the middle of the low-res axis
    center_list[lowres_axis] = data.shape[lowres_axis] // 2
    
    return crop_volume_centered(data, tuple(modified_bbox), tuple(center_list))


def crop_volumes(
    input_files: Union[str, List[str]],
    output_dir: str,
    bbox_size: Tuple[int, int, int] = (128, 128, 128),
    center_on_mask: bool = True,
    mask_pattern: str = "*_mask.nii.gz",
    overwrite: bool = True,
    suffix: str = "_cropped",
    highres_planes_only: bool = True
) -> List[str]:
    """
    Crop multiple volumes to a centered bounding box.
    
    Args:
        input_files: Single file path or list of file paths to crop
        output_dir: Directory to save cropped volumes
        bbox_size: Desired bounding box size as (x, y, z). Default: (128, 128, 128)
        center_on_mask: If True, center on corresponding mask file's center of mass
        mask_pattern: Pattern to find mask files (used if center_on_mask=True)
        overwrite: If True, overwrite existing output files
        suffix: Suffix to add to output filenames
        highres_planes_only: If True, crop only high-resolution plane axes (for fetal MRI stacks). Default: True
        
    Returns:
        List of paths to created cropped files
    """
    # Ensure output directory exists before creating log manager
    ensure_dir_exists(output_dir)
    
    logger = get_log_manager(output_dir)
    log_name = "volume_cropping"
    
    logger.create_log(log_name, "preprocessing", "Volume cropping to centered bounding box",
                      metadata={
                          "input_files": input_files,
                          "output_dir": output_dir,
                          "bbox_size": bbox_size,
                          "center_on_mask": center_on_mask,
                          "mask_pattern": mask_pattern,
                          "overwrite": overwrite,
                          "suffix": suffix,
                          "highres_planes_only": highres_planes_only
                      })
    
    try:
        # Normalize input to list
        if isinstance(input_files, str):
            input_files = [input_files]
        
        logger.update_metadata(log_name, {"processed_input_files": input_files})
        
        # Create output directory
        ensure_dir_exists(output_dir)
        logger.log_message(log_name, f"Created output directory: {output_dir}")
        
        cropped_files = []
        
        cropped_files = []
        
        for idx, input_file in enumerate(input_files):
            # Skip mask files
            if input_file.endswith("_mask.nii.gz"):
                logger.log_message(log_name, f"Skipping mask file: {input_file}", level="debug")
                continue
            
            # Construct output path
            base_name = Path(Path(input_file).stem).stem  # Remove .nii.gz
            
            # Remove _brain suffix if present to get the original base name
            if base_name.endswith("_brain"):
                base_name = base_name[:-6]  # Remove "_brain"
            # Remove _bfc suffix if present
            elif base_name.endswith("_bfc"):
                base_name = base_name[:-4]  # Remove "_bfc"
            
            output_file = os.path.join(output_dir, f"{base_name}{suffix}.nii.gz")
            
            file_metadata = {
                "file_index": idx,
                "input_file": input_file,
                "output_file": output_file,
                "base_name": base_name
            }
            
            # Check if already exists
            if not overwrite and os.path.exists(output_file):
                logger.log_message(log_name, f"Output file already exists, skipping: {output_file}", level="warning")
                cropped_files.append(output_file)
                file_metadata["status"] = "skipped_existing"
                logger.update_metadata(log_name, {f"file_{idx}_metadata": file_metadata})
                continue
            
            logger.log_message(log_name, f"Processing {os.path.basename(input_file)}...")
            
            try:
                # Load the input volume
                from ..utils.io import load_nifti
                data, img = load_nifti(input_file)
                
                file_metadata.update({
                    "input_shape": data.shape,
                    "loaded": True
                })
                
                # Determine center point
                center = None
                mask_used = False
                if center_on_mask:
                    logger.log_message(log_name, "  Looking for mask file for centering...", level="debug")
                    # Try to find corresponding mask file
                    input_dir = os.path.dirname(input_file)
                    parent_dir = os.path.dirname(input_dir)
                    scan_dir = os.path.dirname(parent_dir)
                    
                    # Get the correct mask directory name from the brain mask step
                    try:
                        from .pipeline_steps import PreprocessingBrainMaskExtractionStep
                        # Use the step's own output folder resolution.
                        mask_dir = PreprocessingBrainMaskExtractionStep().get_output_dir(scan_dir)
                    except ImportError:
                        # Fallback to the expected relative location
                        mask_dir = os.path.join(parent_dir, "brain_mask")
                    file_metadata["mask_search_dir"] = mask_dir
                    
                    if os.path.exists(mask_dir):
                        # Try multiple possible mask naming patterns
                        # Priority order: _bfc_mask, _mask (from original file name)
                        possible_mask_names = [
                            f"{base_name}_bfc_mask.nii.gz",  # Mask from bias-corrected file
                            f"{base_name}_mask.nii.gz",       # Mask from original file
                        ]
                        
                        mask_file = None
                        for mask_name in possible_mask_names:
                            candidate = os.path.join(mask_dir, mask_name)
                            if os.path.exists(candidate):
                                mask_file = candidate
                                break
                        
                        if mask_file:
                            logger.log_message(log_name, f"  Using mask for centering: {os.path.basename(mask_file)}")
                            from ..utils.io import load_nifti
                            mask_data, mask_img = load_nifti(mask_file)
                            center = compute_center_of_mass(mask_data)
                            mask_used = True
                            file_metadata.update({
                                "mask_file": mask_file,
                                "mask_used": True,
                                "mask_center": center
                            })
                        else:
                            logger.log_message(log_name, f"  Mask not found, tried: {possible_mask_names}", level="warning")
                            logger.log_message(log_name, f"  Using volume center of mass instead", level="warning")
                            file_metadata["mask_search_failed"] = True
                    else:
                        logger.log_message(log_name, f"  Mask directory not found: {mask_dir}, using volume center of mass", level="warning")
                        file_metadata["mask_dir_not_found"] = True
                
                # Crop the volume
                if highres_planes_only:
                    logger.log_message(log_name, "  Cropping only high-resolution plane axes (fetal MRI mode)")
                    cropped_data, slices = crop_volume_highres_planes(data, bbox_size, img.affine, center)
                else:
                    cropped_data, slices = crop_volume_centered(data, bbox_size, center)
                
                crop_metadata = {
                    "original_shape": data.shape,
                    "cropped_shape": cropped_data.shape,
                    "crop_slices": [str(s) for s in slices],
                    "bbox_size": bbox_size,
                    "center_used": center,
                    "crop_mode": "highres_planes_only" if highres_planes_only else "full_volume",
                    "mask_based_centering": mask_used
                }
                
                file_metadata.update(crop_metadata)
                
                logger.log_message(log_name, f"  Original shape: {data.shape}, Cropped shape: {cropped_data.shape}")
                logger.log_message(log_name, f"  Crop region: x={slices[0]}, y={slices[1]}, z={slices[2]}")
                
                # Create new image with cropped data
                # Note: We keep the original affine, which may need adjustment in production
                # For now, we just update the origin based on the crop
                new_affine = img.affine.copy()
                # Update origin (translation part of affine matrix)
                offset = np.array([slices[0].start, slices[1].start, slices[2].start, 0])
                new_affine[:, 3] += img.affine @ offset
                
                cropped_img = nib.Nifti1Image(cropped_data, new_affine, img.header)
                
                # Save the cropped volume
                nib.save(cropped_img, output_file)
                logger.log_message(log_name, f"Saved cropped volume to: {output_file}")
                
                cropped_files.append(output_file)
                file_metadata["status"] = "completed"
                
            except Exception as e:
                error_msg = f"Error processing {os.path.basename(input_file)}: {str(e)}"
                logger.log_message(log_name, error_msg, level="error")
                logger.log_message(log_name, traceback.format_exc(), level="debug")
                file_metadata.update({
                    "status": "failed",
                    "error": str(e),
                    "traceback": traceback.format_exc()
                })
            
            # Update metadata for this file
            logger.update_metadata(log_name, {f"file_{idx}_metadata": file_metadata})
        
        logger.log_message(log_name, f"Cropped {len(cropped_files)} volumes successfully", level="success")
        logger.update_metadata(log_name, {
            "total_files_processed": len(input_files),
            "successfully_cropped": len(cropped_files),
            "output_files": cropped_files
        })
        
        logger.finalize_log(log_name, True, {
            "cropped_files": cropped_files,
            "total_count": len(cropped_files)
        })
        
        return cropped_files
    
    except Exception as e:
        logger.log_message(log_name, f"Critical error during volume cropping: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        logger.finalize_log(log_name, False, {"exception": str(e), "traceback": traceback.format_exc()})
        return []
