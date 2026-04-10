"""
Structures division module for the brain analysis package.
Handles division of brain segmentations into different anatomical structures including left and right hemispheres.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import ndimage
import nibabel as nib
from nibabel.processing import resample_from_to
from ..labels.brain_labels import BrainLabels
from ..utils.io import (
    save_nifti,
    load_nifti,
    ensure_dir_exists
)
from ..utils.print_utils import (
    print_error,
    print_file,
    print_success,
    print_warning,
    print_progress
)
from ..configs.configuration import CORTICAL_LOBES, SUBCORTICAL_STRUCTURES

def _read_segmentation(img_path: str, source: str = "auto") -> Tuple[np.ndarray, Dict[int, str], Any]:
    """
    Read segmentation image and extract label mapping.
    
    Args:
        img_path: Path to segmentation file
        source: Source segmentation type ("twai", "dhcp", "svrtk", "auto")
        
    Returns:
        Tuple of (segmentation array, label mapping dictionary, nibabel image)
    """
    data, nifti = load_nifti(img_path)
    
    # Create label mapping from unique values
    label_map = {}
    for val in np.unique(data):
        if val == 0:  # Skip background
            continue
        label_map[int(val)] = BrainLabels.get(int(val), source)
    
    return data, label_map, nifti


def _resample_label_image_to_reference(
    src_data: np.ndarray,
    src_img: Any,
    ref_img: Any,
    name: str,
) -> np.ndarray:
    """Resample a label image to a reference image grid (nearest-neighbor).

    This is required because different tools (or different pipeline steps) may emit
    segmentations/parcellations in different voxel grids (e.g., 112^3 vs 224^3 after cropping).
    """
    if src_data.shape == ref_img.shape[:3]:
        return src_data

    try:
        print_warning(
            f"{name} shape {src_data.shape} does not match base segmentation shape {ref_img.shape[:3]}. "
            "Resampling to match (nearest-neighbor)."
        )
        src_img_fixed = nib.Nifti1Image(np.asarray(src_data), src_img.affine, src_img.header)
        resampled_img = resample_from_to(src_img_fixed, ref_img, order=0)
        # Keep labels as integers after resampling
        resampled = resampled_img.get_fdata()
        return np.rint(resampled).astype(src_data.dtype, copy=False)
    except Exception as e:
        raise RuntimeError(
            f"Failed to resample {name} from shape {src_data.shape} to {ref_img.shape[:3]}: {e}"
        )

def _get_hemisphere_seeds(seg_data: np.ndarray, source: str = "auto") -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract left and right hemisphere seed masks from segmentation.
    Seeds are created from grey and white matter regions with known hemisphere assignments.
    
    Args:
        seg_data: Segmentation array
        source: Source segmentation type
        
    Returns:
        Tuple of (left_seed, right_seed) binary masks
    """
    left_seed = np.zeros_like(seg_data, dtype=bool)
    right_seed = np.zeros_like(seg_data, dtype=bool)
    
    for val in np.unique(seg_data):
        if val == 0:  # Skip background
            continue
            
        hemisphere = BrainLabels.get_hemisphere(int(val), source)
        tissue_type = BrainLabels.get_tissue_type(int(val), source)
        
        # Include both GM and WM for the seeds
        if tissue_type == "GM" or tissue_type == "WM":
            if hemisphere == "left":
                left_seed |= (seg_data == val)
            elif hemisphere == "right":
                right_seed |= (seg_data == val)
    
    return left_seed, right_seed

def _create_midline_seeds(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create hemisphere seeds using the brain's midline.
    Used as fallback when no hemispheric information is available.
    
    Assumes anatomical orientation with left-right being the first dimension.
    Creates sparse seed points on either side of the midline.
    
    Args:
        data: Input volume array
        
    Returns:
        Tuple of (left_seed, right_seed) binary masks
    """
    brain_mask = data > 0
    indices = np.where(brain_mask)
    
    if len(indices[0]) == 0:  # Empty mask
        return np.zeros_like(data, dtype=bool), np.zeros_like(data, dtype=bool)
    
    # Find midpoint along first dimension (left-right)
    min_x, max_x = np.min(indices[0]), np.max(indices[0])
    mid_x = (min_x + max_x) // 2
    
    left_seed = np.zeros_like(data, dtype=bool)
    right_seed = np.zeros_like(data, dtype=bool)
    
    # Sample points from each hemisphere as seeds
    sample_rate = 10  # Sample every 10th point
    for i, (x, y, z) in enumerate(zip(indices[0], indices[1], indices[2])):
        if i % sample_rate == 0:
            if x < mid_x:  # Left hemisphere
                left_seed[x, y, z] = True
            elif x > mid_x:  # Right hemisphere
                right_seed[x, y, z] = True
    
    return left_seed, right_seed

def divide_hemispheres(
    merged: np.ndarray,
    seed_left: np.ndarray,
    seed_right: np.ndarray,
    exclude: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split a merged mask into left and right hemispheres.
    Uses distance-based assignment from seed regions.
    
    Args:
        merged: Combined hemisphere mask
        seed_left: Left hemisphere seed mask
        seed_right: Right hemisphere seed mask
        exclude: Optional mask of regions to exclude
        
    Returns:
        Tuple of (left_hemisphere, right_hemisphere) masks
    """
    roi = merged > 0
    left_mask = seed_left.astype(bool)
    right_mask = seed_right.astype(bool)
    
    # Calculate distance maps from seeds
    d_left = ndimage.distance_transform_edt(~left_mask)
    d_right = ndimage.distance_transform_edt(~right_mask)
    d_left[~roi] = np.inf
    d_right[~roi] = np.inf
    
    # Assign remaining voxels based on distance
    assigned = left_mask | right_mask
    rem = roi & ~assigned
    left_assign = rem & (d_left < d_right)
    right_assign = rem & ~left_assign
    
    left_mask |= left_assign
    right_mask |= right_assign
    
    # Apply exclusion mask if provided
    if exclude is not None:
        ex = exclude.astype(bool)
        left_mask &= ~ex
        right_mask &= ~ex
    
    # Ensure masks stay within ROI
    left_mask &= roi
    right_mask &= roi
    
    left_arr = (merged * left_mask).astype(np.uint8)
    right_arr = (merged * right_mask).astype(np.uint8)
    
    return left_arr, right_arr

def majority_vote_fill(arr: np.ndarray, known_labels: set, max_iter: int = 10) -> np.ndarray:
    """
    Fill unknown labels using majority voting from neighbors.
    
    Iteratively assigns labels to unknown voxels based on the most common
    valid label in their 3x3x3 neighborhood.
    
    Args:
        arr: Input label array
        known_labels: Set of valid label values
        max_iter: Maximum number of iterations
        
    Returns:
        Array with unknown labels filled
    """
    arr = arr.copy()
    mask_unknown = (arr == -1) | (arr == 255)
    
    for _ in range(max_iter):
        changed = False
        idxs = np.argwhere(mask_unknown)
        
        for idx in idxs:
            # Get 3x3x3 neighborhood
            slices = tuple(slice(max(i-1,0), i+2) for i in idx)
            window = arr[slices]
            vals = window[(window != -1) & (window != 255) & (window > 0) & np.isin(window, list(known_labels))]
            
            if vals.size:
                # Assign most frequent valid neighbor value
                bincount = np.bincount(vals.astype(int))
                arr[tuple(idx)] = np.argmax(bincount)
                changed = True
                
        mask_unknown = (arr == -1)
        if not changed:
            break
            
    arr[arr == -1] = 0
    return arr

def _build_wm2gm_map(source: str = "dhcp") -> dict:
    """
    Create mapping from white matter to grey matter label values.
    
    For each white matter label, finds the corresponding grey matter label
    in the same region and hemisphere.
    
    Args:
        source: The source of labels ("dhcp", "synthseg", etc.)
        
    Returns:
        Dictionary mapping WM values to GM values
    """
    wm2gm = {}
    
    for val in BrainLabels.get_all_values(source):
        if BrainLabels.get_tissue_type(val, source) == "WM":
            region = BrainLabels.get_region(val, source)
            hemisphere = BrainLabels.get_hemisphere(val, source)
            
            # Find matching GM label
            for gm_val in BrainLabels.get_all_values(source):
                if (BrainLabels.get_tissue_type(gm_val, source) == "GM" and
                    BrainLabels.get_region(gm_val, source) == region and
                    BrainLabels.get_hemisphere(gm_val, source) == hemisphere):
                    wm2gm[val] = gm_val
                    break
    
    return wm2gm

def replace_wm_with_gm(data: np.ndarray, source: str = "dhcp") -> np.ndarray:
    """
    Replace white matter labels with corresponding grey matter labels.
    
    Args:
        data: Input label array
        source: The source of labels
        
    Returns:
        Array with WM labels replaced by GM labels
    """
    arr = data.copy()
    wm2gm = _build_wm2gm_map(source)
    
    for wm_val, gm_val in wm2gm.items():
        arr[arr == wm_val] = gm_val
        
    return arr

def _build_gm2wm_map(source: str = "dhcp") -> dict:
    """
    Create mapping from grey matter to white matter label values.
    
    For each grey matter label, finds the corresponding white matter label
    in the same region and hemisphere.
    
    Args:
        source: The source of labels ("dhcp", "synthseg", etc.)
        
    Returns:
        Dictionary mapping GM values to WM values
    """
    gm2wm = {}
    
    for val in BrainLabels.get_all_values(source):
        if BrainLabels.get_tissue_type(val, source) == "GM":
            region = BrainLabels.get_region(val, source)
            hemisphere = BrainLabels.get_hemisphere(val, source)
            
            # Find matching WM label
            for wm_val in BrainLabels.get_all_values(source):
                if (BrainLabels.get_tissue_type(wm_val, source) == "WM" and
                    BrainLabels.get_region(wm_val, source) == region and
                    BrainLabels.get_hemisphere(wm_val, source) == hemisphere):
                    gm2wm[val] = wm_val
                    break
    
    return gm2wm

def replace_gm_with_wm(data: np.ndarray, source: str = "dhcp") -> np.ndarray:
    """
    Replace grey matter labels with corresponding white matter labels.
    
    Args:
        data: Input label array
        source: The source of labels
        
    Returns:
        Array with GM labels replaced by WM labels
    """
    arr = data.copy()
    gm2wm = _build_gm2wm_map(source)
    
    for gm_val, wm_val in gm2wm.items():
        arr[arr == gm_val] = wm_val
        
    return arr

def _define_lobe_values() -> dict:
    """
    Define integer values for cortical lobes.
    
    Returns:
        Dictionary mapping lobe names to their integer values
    """
    return CORTICAL_LOBES

def _save_mask_if_nonempty(data: np.ndarray, filename: str, affine: np.ndarray, structures_dir: str) -> None:
    """
    Save a mask to file if it contains any non-zero values.
    
    Args:
        data: Volume data to save
        filename: Output filename
        affine: Affine transformation matrix
        structures_dir: Output directory path
    """
    print_file(f"Saving {filename} to {structures_dir}")

    if np.any(data):
        if data.dtype == bool:
            data = data.astype(np.uint8)
        save_nifti(data, affine, os.path.join(structures_dir, filename))


def _get_seeds(data: dict, sources: dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Get hemisphere seeds from available data sources.
    
    Args:
        data: Dictionary containing segmentation data and metadata
        sources: Dictionary containing source types for different data
        
    Returns:
        Optional tuple of (left_seed, right_seed) binary masks
    """
    if data['have_hemispheric']:
        return _get_hemisphere_seeds(data['hemi_data'], sources['hemispheric'])
    elif data['have_parcellation']:
        print_progress("No hemispheric division found, extracting seeds from parcellation")
        return _get_hemisphere_seeds(data['parc_data'], sources['parcellation'])
    return None

def _process_parcellation(
    data: dict,
    sources: dict,
    have_parcellation: bool,
    left_pial: np.ndarray,
    right_pial: np.ndarray,
    lobe_values: dict
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Process parcellation data to create lobe assignments.
    
    Args:
        data: Dictionary containing segmentation data and metadata
        sources: Dictionary containing source types for different data
        have_parcellation: Whether parcellation data is available
        left_pial: Left hemisphere pial surface mask
        right_pial: Right hemisphere pial surface mask
        lobe_values: Dictionary mapping lobe names to values
        
    Returns:
        Tuple of (left_lobes, right_lobes) arrays
    """
    if have_parcellation:
        print_progress("Projecting parcellation labels onto hemispheric surfaces")
        return _create_parcellation_lobes(
            data['parc_data'],
            sources['parcellation'],
            left_pial,
            right_pial,
            data['left_white'],
            data['right_white'],
            lobe_values
        )
    else:
        print_warning("No parcellation available, skipping lobe division")
        return None, None

def perform_structures_division(
    input_dir: str,
    output_dir: str,
    scan_type: str = "fetal",
    segmentation_source: str = "auto",
    hemispheric_source: str = "auto",
    parcellation_source: str = "auto",
    **kwargs
) -> bool:
    """
    Divide brain segmentation into anatomical structures.
    
    Processes brain segmentation data to identify and separate various anatomical
    structures including cortical lobes, subcortical structures, and ventricles.
    Structures are divided into left and right hemispheres where appropriate.
    
    The function attempts to use three potential input sources in order of priority:
    1. Main segmentation (segmentation.nii.gz)
    2. Hemispheric division (hemispheric.nii.gz)
    3. Parcellation (parcellation.nii.gz)
    
    Args:
        input_dir: Directory containing segmentation results
        output_dir: Directory to save structures division results
        scan_type: Type of scan ('fetal' or 'neonatal')
        segmentation_source: Source of main segmentation ("twai", "svrtk", "dhcp", "synthseg", "bibsnet", "auto")
        hemispheric_source: Source of hemispheric division ("svrtk", "synthseg", "auto")
        parcellation_source: Source of parcellation ("dhcp", "synthseg", "auto")
        **kwargs: Additional arguments
        
    Returns:
        True if successful, False otherwise
    """
    try:
        print_progress(f"Performing {scan_type} structures division")
        structures_dir = output_dir
        ensure_dir_exists(structures_dir)

        # Initialize sources based on scan type
        sources = _initialize_sources(scan_type, segmentation_source, hemispheric_source, parcellation_source)
        
        # Define input paths
        seg_path = os.path.join(input_dir, "segmentation.nii.gz")
        hemispheric_path = os.path.join(input_dir, "hemispheric.nii.gz")
        parcellation_path = os.path.join(input_dir, "parcellation.nii.gz")

        # Load and process input data
        data = _load_input_data(seg_path, hemispheric_path, parcellation_path, sources)
    

        if not data:
            print_error("No segmentation, hemispheric division, or parcellation found")
            return False
            
        seg_data = data['seg_data']
        affine = data['affine']
        pial_mask = data['pial_mask']
        white_mask = data['white_mask']
        exclude_mask = data['exclude_mask']
        have_hemispheric = data['have_hemispheric']
        have_parcellation = data['have_parcellation']

        # Get hemisphere seeds
        seeds = _get_seeds(data, sources)
        if not seeds:
            print_warning("No hemispheric seeds found, dividing using brain midline")
            left_seed, right_seed = _create_midline_seeds(seg_data)
        else:
            left_seed, right_seed = seeds

        # Handle case with no tissue masks
        if not np.any(pial_mask) and not np.any(white_mask):
            print_warning("No GM or WM masks found, using whole segmentation")
            pial_mask = seg_data > 0
            white_mask = np.zeros_like(pial_mask)

        # Divide hemispheres
        left_pial, right_pial = divide_hemispheres(pial_mask, left_seed, right_seed, exclude_mask)
        if np.any(white_mask):
            left_white, right_white = divide_hemispheres(white_mask, left_seed, right_seed, exclude_mask)
        else:
            left_white = np.zeros_like(left_pial)
            right_white = np.zeros_like(right_pial)

        # Initialize lobe values
        lobe_values = _define_lobe_values()

        # Initialize lobe arrays. When parcellation is available, they will contain lobe-specific labels.
        # When parcellation is not available, they will contain simple hemisphere masks.
        if not have_parcellation:
            print_warning("No parcellation file found, creating simple hemisphere masks without lobe division.")
            # Use simple binary masks (value 1) for hemispheres when no parcellation
            left_lobes = (left_pial > 0).astype(np.int16)
            right_lobes = (right_pial > 0).astype(np.int16)
            left_wm_lobes = (left_white > 0).astype(np.int16)
            right_wm_lobes = (right_white > 0).astype(np.int16)
        else:
            # Initialize as empty arrays that will be populated with lobe-specific values
            left_lobes = np.zeros_like(left_pial, dtype=np.int16)
            right_lobes = np.zeros_like(right_pial, dtype=np.int16)
            left_wm_lobes = np.zeros_like(left_white, dtype=np.int16)
            right_wm_lobes = np.zeros_like(right_white, dtype=np.int16)
            
            # This block runs only if parcellation is available
            print_progress("Projecting parcellation labels onto hemispheric surfaces for lobe division")
            left_lobes, right_lobes, left_wm_lobes, right_wm_lobes = _create_parcellation_lobes(
                data['parc_data'],
                sources['parcellation'],
                left_pial,
                right_pial,
                left_white,
                right_white,
                lobe_values
            )

        # Process subcortical structures
        subcortical_masks = _process_subcortical_structures(
            seg_data=data['seg_data'],
            hemi_data=data['hemi_data'],
            source_seg=sources['segmentation'],
            source_hemi=sources['hemispheric'],
        )
        print_progress("Subcortical structures processed")
        print_file(f"Saving structures to {structures_dir}")
        # Save cortical structures
        _save_mask_if_nonempty(left_lobes, "pial_L.nii.gz", affine, structures_dir)
        _save_mask_if_nonempty(right_lobes, "pial_R.nii.gz", affine, structures_dir)
        _save_mask_if_nonempty(left_wm_lobes, "white_L.nii.gz", affine, structures_dir)
        _save_mask_if_nonempty(right_wm_lobes, "white_R.nii.gz", affine, structures_dir)
        _save_mask_if_nonempty(left_seed, "pial_L_seed.nii.gz", affine, structures_dir)
        _save_mask_if_nonempty(right_seed, "pial_R_seed.nii.gz", affine, structures_dir)

        # Save subcortical structures
        for name, mask in subcortical_masks.items():
            _save_mask_if_nonempty(mask, f"{name}.nii.gz", affine, structures_dir)

        return True

    except Exception as e:
        print_error(f"Error in structures division: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def _initialize_sources(
    scan_type: str,
    segmentation_source: str,
    hemispheric_source: str,
    parcellation_source: str
) -> dict:
    """Initialize data sources based on scan type."""
    if scan_type == "fetal":
        if segmentation_source == "auto":
            segmentation_source = "twai"
        if hemispheric_source == "auto":
            hemispheric_source = "svrtk"
        if parcellation_source == "auto":
            parcellation_source = "dhcp"
    else:
        if segmentation_source == "auto":
            segmentation_source = "synthseg"
        if hemispheric_source == "auto":
            hemispheric_source = "synthseg"
        if parcellation_source == "auto":
            parcellation_source = "synthseg"
            
    return {
        'segmentation': segmentation_source,
        'hemispheric': hemispheric_source,
        'parcellation': parcellation_source
    }

def _load_input_data(
    seg_path: str,
    hemispheric_path: str,
    parcellation_path: str,
    sources: dict
) -> Optional[dict]:
    """Load and process input data from available sources."""
    data = {
        'seg_data': None,
        'label_map': None,
        'affine': None,
        'pial_mask': None,
        'white_mask': None,
        'exclude_mask': None,
        'have_hemispheric': False,
        'have_parcellation': False,
        'hemi_data': None,
        'parc_data': None
    }
    
    # Try segmentation first (this defines the base grid for subsequent volumes)
    if os.path.exists(seg_path):
        print_progress("Found segmentation file, using as base")
        data['seg_data'], data['label_map'], seg_img = _read_segmentation(seg_path, sources['segmentation'])
        data['affine'] = seg_img.affine
        data['seg_img'] = seg_img
        data = _initialize_tissue_masks(data, sources['segmentation'])

    # Try hemispheric division
    if os.path.exists(hemispheric_path):
        print_progress("Found hemispheric division file, using for seeds")
        hemi_data, hemi_label_map, hemi_img = _read_segmentation(hemispheric_path, sources['hemispheric'])
        if data.get('seg_img', None) is not None:
            hemi_data = _resample_label_image_to_reference(
                hemi_data,
                hemi_img,
                data['seg_img'],
                name="Hemispheric division",
            )
        data['hemi_data'] = hemi_data
        if data['affine'] is None:
            data['affine'] = hemi_img.affine
            data['seg_img'] = hemi_img
        if data['seg_data'] is None:
            print_progress("No segmentation found, using hemispheric division as base")
            data['seg_data'] = data['hemi_data']
            data['label_map'] = hemi_label_map
            data = _initialize_tissue_masks(data, sources['hemispheric'])
        data['have_hemispheric'] = True

    # Try parcellation
    if os.path.exists(parcellation_path):
        print_progress("Found parcellation file, using for additional region information")
        parc_data, parc_label_map, parc_img = _read_segmentation(parcellation_path, sources['parcellation'])
        if data.get('seg_img', None) is not None:
            parc_data = _resample_label_image_to_reference(
                parc_data,
                parc_img,
                data['seg_img'],
                name="Parcellation",
            )
        data['parc_data'] = parc_data
        if data['affine'] is None:
            data['affine'] = parc_img.affine
            data['seg_img'] = parc_img
        if data['seg_data'] is None:
            print_progress("No segmentation or hemispheric division found, using parcellation as base")
            data['seg_data'] = data['parc_data']
            data['label_map'] = parc_label_map
            data = _initialize_tissue_masks(data, sources['parcellation'])
        data['have_parcellation'] = True

    return data if data['seg_data'] is not None else None

def _initialize_tissue_masks(data: dict, source: str) -> dict:
    """Initialize tissue type masks from segmentation data."""
    shape = data['seg_data'].shape
    data['pial_mask'] = np.zeros(shape, dtype=bool)
    data['white_mask'] = np.zeros(shape, dtype=bool)
    data['exclude_mask'] = np.zeros(shape, dtype=bool)
    
    for val in data['label_map']:
        tissue_type = BrainLabels.get_tissue_type(val, source)
        if tissue_type in ("GM", "WM"):
            data['pial_mask'] |= (data['seg_data'] == val)
        if tissue_type == "WM":
            data['white_mask'] |= (data['seg_data'] == val)
        elif tissue_type == "CSF":
            data['exclude_mask'] |= (data['seg_data'] == val)
            
    return data

def _create_parcellation_lobes(
    parc_data: np.ndarray,
    source: str,
    left_pial: np.ndarray,
    right_pial: np.ndarray,
    left_white: np.ndarray,
    right_white: np.ndarray,
    lobe_values: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create lobe assignments using parcellation data for both GM and WM."""
    if parc_data.shape != left_pial.shape:
        raise ValueError(
            "Parcellation and hemisphere masks are on different grids. "
            f"parc_data={parc_data.shape}, left_pial={left_pial.shape}. "
            "This should have been fixed by resampling during load."
        )
    # First convert WM to GM to get consistent labels
    parc_clean = replace_wm_with_gm(parc_data, source)
    left_known, right_known = set(), set()
    
    # Collect known labels for each hemisphere
    for val in np.unique(parc_clean):
        if val == 0:
            continue
        hemisphere = BrainLabels.get_hemisphere(val, source)
        tissue_type = BrainLabels.get_tissue_type(val, source)
        if tissue_type == "GM":
            if hemisphere == "left":
                left_known.add(val)
            elif hemisphere == "right":
                right_known.add(val)
                
    # Initialize and fill lobe arrays for GM
    left_parc_arr = np.zeros_like(parc_clean)
    right_parc_arr = np.zeros_like(parc_clean)
    left_parc_arr[left_pial > 0] = parc_clean[left_pial > 0]
    right_parc_arr[right_pial > 0] = parc_clean[right_pial > 0]
    
    # Mark unknown labels
    left_parc_arr[~np.isin(left_parc_arr, list(left_known)) & (left_parc_arr > 0)] = -1
    right_parc_arr[~np.isin(right_parc_arr, list(right_known)) & (right_parc_arr > 0)] = -1
    
    # Fill unknown labels
    left_parc_arr = majority_vote_fill(left_parc_arr, left_known)
    right_parc_arr = majority_vote_fill(right_parc_arr, right_known)
    
    # Convert to lobe values for GM
    left_lobes = np.zeros_like(left_parc_arr)
    right_lobes = np.zeros_like(right_parc_arr)
    
    for val in np.unique(left_parc_arr):
        if val == 0:
            continue
        lobe = BrainLabels.get_lobe(val, source)
        if lobe in lobe_values:
            left_lobes[left_parc_arr == val] = lobe_values[lobe]
            
    for val in np.unique(right_parc_arr):
        if val == 0:
            continue
        lobe = BrainLabels.get_lobe(val, source)
        if lobe in lobe_values:
            right_lobes[right_parc_arr == val] = lobe_values[lobe]
    
    # Now handle WM regions
    # Convert GM back to WM for WM regions
    parc_wm = replace_gm_with_wm(parc_data, source)
    
    # Initialize and fill lobe arrays for WM
    left_wm_arr = np.zeros_like(parc_wm)
    right_wm_arr = np.zeros_like(parc_wm)
    left_wm_arr[left_white > 0] = parc_wm[left_white > 0]
    right_wm_arr[right_white > 0] = parc_wm[right_white > 0]
    
    # Convert to lobe values for WM
    left_wm_lobes = np.zeros_like(left_wm_arr)
    right_wm_lobes = np.zeros_like(right_wm_arr)
    
    for val in np.unique(left_wm_arr):
        if val == 0:
            continue
        lobe = BrainLabels.get_lobe(val, source)
        if lobe in lobe_values:
            left_wm_lobes[left_wm_arr == val] = lobe_values[lobe]
            
    for val in np.unique(right_wm_arr):
        if val == 0:
            continue
        lobe = BrainLabels.get_lobe(val, source)
        if lobe in lobe_values:
            right_wm_lobes[right_wm_arr == val] = lobe_values[lobe]
            
    return left_lobes, right_lobes, left_wm_lobes, right_wm_lobes


def _process_subcortical_structures(
    seg_data: np.ndarray,
    hemi_data: Optional[np.ndarray],
    source_seg: str,
    source_hemi: str,
) -> dict:
    """
    Process subcortical structures from hemispheric data first, then segmentation data.
    
    Args:
        seg_data: Main segmentation volume
        hemi_data: Hemispheric segmentation volume (if available)
        source_seg: Source of segmentation labels
        source_hemi: Source of hemispheric labels
        
    Returns:
        Dictionary containing subcortical structure masks
    """
    print_progress("Processing subcortical structures")
    masks = {}
    
    # First try to get structures from hemispheric data
    if hemi_data is not None:
        print_progress(f"Processing hemispheric data with source {source_hemi}")
        
        for val in np.unique(hemi_data):
            if val == 0:
                continue
            
            hemisphere = BrainLabels.get_hemisphere(val, source_hemi)
            
            # Validate against config-defined structure names
            structure_key = None
            
            # Import enums for structure identification
            from ..structures import SubcorticalStructure, Hemisphere as HemisphereEnum
            
            # Convert hemisphere string to enum
            hemisphere_enum = HemisphereEnum.from_string(hemisphere) if hemisphere in ["left", "right"] else None
            
            # Process thalamus
            if BrainLabels.is_thalamus(val, source_hemi):
                structure_key = f"{SubcorticalStructure.THALAMUS.value}_{hemisphere_enum.value}" if hemisphere_enum else None
            
            # Process basal ganglia
            elif BrainLabels.is_basal_ganglia(val, source_hemi):
                structure_key = f"{SubcorticalStructure.BASAL_GANGLIA.value}_{hemisphere_enum.value}" if hemisphere_enum else None
            
            # Process cerebellum
            elif BrainLabels.is_cerebellum(val, source_hemi):
                structure_key = f"{SubcorticalStructure.CEREBELLUM.value}_{hemisphere_enum.value}" if hemisphere_enum else None
            
            # Process vermis
            elif BrainLabels.is_vermis(val, source_hemi):
                structure_key = SubcorticalStructure.VERMIS.value
            
            # Process brainstem
            elif BrainLabels.is_brainstem(val, source_hemi):
                structure_key = "brainstem"  # Not in SubcorticalStructure enum, keep as string
            
            elif BrainLabels.is_corpus_callosum(val, source_hemi):
                structure_key = SubcorticalStructure.CORPUS_CALLOSUM.value
            
            elif BrainLabels.is_third_ventricle(val, source_hemi):
                structure_key = SubcorticalStructure.THIRD_VENTRICLE.value
            
            elif BrainLabels.is_fourth_ventricle(val, source_hemi):
                structure_key = SubcorticalStructure.FOURTH_VENTRICLE.value
            
            elif BrainLabels.is_lateral_ventricle(val, source_hemi):
                structure_key = f"{SubcorticalStructure.LATERAL_VENTRICLE.value}_{hemisphere_enum.value}" if hemisphere_enum else None
            
            # Add mask if we have a valid structure key
            if structure_key and structure_key in SUBCORTICAL_STRUCTURES:
                masks[structure_key] = (hemi_data == val)

    print_progress(f"Found subcortical structures from hemispheric data using {source_hemi}")
    print_progress(f"Keys in masks:")
    for key in masks.keys():
        print_progress(f"  {key}")    
    old_keys = set(masks.keys())
    
    
    for val in np.unique(seg_data):
        if val == 0:
            continue
            
        hemisphere = BrainLabels.get_hemisphere(val, source_seg)
        
        # Validate against config-defined structure names
        structure_key = None
        
        # Convert hemisphere string to enum (imported at top of first block)
        hemisphere_enum = HemisphereEnum.from_string(hemisphere) if hemisphere in ["left", "right"] else None
        
        if BrainLabels.is_thalamus(val, source_seg):
            structure_key = f"{SubcorticalStructure.THALAMUS.value}_{hemisphere_enum.value}" if hemisphere_enum else None
        
        elif BrainLabels.is_basal_ganglia(val, source_seg):
            structure_key = f"{SubcorticalStructure.BASAL_GANGLIA.value}_{hemisphere_enum.value}" if hemisphere_enum else None
        
        elif BrainLabels.is_cerebellum(val, source_seg):
            structure_key = f"{SubcorticalStructure.CEREBELLUM.value}_{hemisphere_enum.value}" if hemisphere_enum else None
        
        elif BrainLabels.is_vermis(val, source_seg):
            structure_key = SubcorticalStructure.VERMIS.value
        
        elif BrainLabels.is_brainstem(val, source_seg):
            structure_key = "brainstem"  # Not in SubcorticalStructure enum, keep as string
        
        elif BrainLabels.is_corpus_callosum(val, source_seg):
            structure_key = SubcorticalStructure.CORPUS_CALLOSUM.value
        
        elif BrainLabels.is_third_ventricle(val, source_seg):
            structure_key = SubcorticalStructure.THIRD_VENTRICLE.value
        
        elif BrainLabels.is_fourth_ventricle(val, source_seg):
            structure_key = SubcorticalStructure.FOURTH_VENTRICLE.value
        
        elif BrainLabels.is_lateral_ventricle(val, source_seg):
            structure_key = f"{SubcorticalStructure.LATERAL_VENTRICLE.value}_{hemisphere_enum.value}" if hemisphere_enum else None
        
        # Add mask if we have a valid structure key and it's not already in masks
        if structure_key and structure_key in SUBCORTICAL_STRUCTURES and structure_key not in masks:
            masks[structure_key] = (seg_data == val)

    print_progress(f"Found subcortical structures from segmentation data using {source_seg}")
    print_progress(f"Added keys in masks:")
    for key in masks.keys():
        if key not in old_keys:
            print_progress(f"  {key}")
    
    return masks