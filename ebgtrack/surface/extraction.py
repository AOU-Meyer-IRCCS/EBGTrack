"""
Surface extraction module for brain analysis package.
Handles extraction of surface meshes from segmentation volumes.
"""

import os
import time
import numpy as np
import pyvista as pv
import pyacvd
import ants
import traceback
from scipy.ndimage import distance_transform_edt, binary_fill_holes
from skimage import measure, morphology
from termcolor import cprint
from typing import Dict, Optional, Tuple, Union
from ..configs.configuration import load_config
from ..utils.io import load_nifti, ensure_dir_exists
from ..utils.print_utils import print_progress, print_error, print_warning, print_success
from ..utils.ebgt_logging import get_log_manager
from ..utils.exceptions import ProcessingError

def smooth_labels_by_neighbors(mesh: pv.PolyData, label_array: str = "segmentation",
                             iterations: int = 1, exclude_bad: bool = False,
                             bad_values: Optional[Tuple[int, ...]] = None) -> pv.PolyData:
    """
    Smooth labels via topological majority voting of point labels.
    
    Args:
        mesh: Input mesh
        label_array: Name of label array in point_data
        iterations: Number of smoothing iterations
        exclude_bad: Whether to exclude bad values from voting
        bad_values: Values to exclude if exclude_bad is True
        
    Returns:
        Smoothed mesh
    """
    labels = mesh.point_data[label_array].copy()
    for _ in range(iterations):
        new = labels.copy()
        for i in range(mesh.n_points):
            neigh = mesh.point_neighbors(i)
            if not neigh:
                continue
            neigh_labels = labels[neigh]
            if exclude_bad and bad_values is not None:
                mask = np.isfinite(neigh_labels) & (~np.isin(neigh_labels, bad_values))
                neigh_labels = neigh_labels[mask]
            if neigh_labels.size == 0:
                continue
            current = labels[i]
            if not (exclude_bad and (not np.isfinite(current) or (bad_values and current in bad_values))):
                neigh_labels = np.concatenate([neigh_labels, [current]])
            vals, cnts = np.unique(neigh_labels, return_counts=True)
            new[i] = vals[np.argmax(cnts)]
        labels = new
    mesh.point_data[label_array] = labels
    return mesh

def generate_surface_from_mask(mask: np.ndarray, img: ants.ANTsImage,
                             target_vertices: int, subdivide_steps: int = 3,
                             smoothing_iterations: int = 50,
                             smoothing_passband: float = 0.1) -> pv.PolyData:
    """
    Generate surface mesh from binary mask.
    
    Args:
        mask: Binary mask array
        img: ANTs image for physical coordinates
        target_vertices: Target number of vertices for remeshing
        subdivide_steps: Number of subdivision steps for ACVD
        smoothing_iterations: Number of Taubin smoothing iterations
        smoothing_passband: Passband parameter for Taubin smoothing
        
    Returns:
        Surface mesh
    """
    # Fill holes in the mask using morphological operations
    mask = morphology.binary_closing(mask, morphology.ball(2))
    mask = binary_fill_holes(mask)
    
    # Extract surface using marching cubes with improved parameters
    verts, faces, _, _ = measure.marching_cubes(mask, level=0.5, spacing=(1, 1, 1))
    faces = np.hstack([np.full((faces.shape[0], 1), 3), faces])
    
    # Convert to physical coordinates
    origin = np.array(img.origin)
    spacing = np.array(img.spacing)
    direction = np.array(img.direction).reshape(3, 3)
    verts_phys = origin + (verts * spacing) @ direction
    
    # Create initial mesh
    mesh = pv.PolyData(verts_phys, faces)
    
    # Basic cleaning - only remove invalid points
    mesh.clean(inplace=True)
    mesh.remove_points(np.isnan(mesh.points).any(axis=1), inplace=True)
    
    # Compute normals
    mesh.compute_normals(inplace=True)
    
    # Only remove points with invalid normals
    normals = mesh.point_data["Normals"]
    mask = np.isfinite(normals).all(axis=1)
    mesh = mesh.extract_points(mask)
    
    # Convert to PolyData if needed
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    
    # Apply progressive smoothing with decreasing passband
    smoothing_steps = [
        (smoothing_iterations//3, smoothing_passband),
        (smoothing_iterations//3, smoothing_passband*0.5),
        (smoothing_iterations//3, smoothing_passband*0.25)
    ]
    
    for n_iter, pass_band in smoothing_steps:
        mesh.smooth_taubin(n_iter=n_iter, pass_band=pass_band, inplace=True)
        mesh.clean(inplace=True)
    
    # Final cleaning and normal computation
    mesh.clean(inplace=True)
    mesh.compute_normals(inplace=True)
    
    # Adaptive remeshing with improved parameters
    cl = pyacvd.Clustering(mesh)
    cl.subdivide(subdivide_steps)
    cl.cluster(target_vertices)
    mesh = cl.create_mesh()
    
    # Final mesh repair and smoothing
    mesh.clean(inplace=True)
    mesh.smooth_taubin(n_iter=10, pass_band=0.05, inplace=True)
    
    return mesh

def extract_labeled_surface(seg_path: str, output_path: str,
                          target_vertices: int, subdivide_steps: int = 3,
                          min_cluster_size: int = 20,
                          bad_values: Tuple[int, ...] = (0,)) -> Optional[pv.PolyData]:
    """
    Extract labeled surface from segmentation volume.
    
    Args:
        seg_path: Path to segmentation file
        output_path: Path to save surface file
        target_vertices: Target number of vertices
        subdivide_steps: Number of subdivision steps
        min_cluster_size: Minimum size for connected components
        bad_values: Values to treat as background
        
    Returns:
        Generated surface mesh or None if failed
    """
    try:
        img = ants.image_read(seg_path)
        seg = img.numpy().astype(np.int32)
        
        # Remove small isolated regions
        for lbl in np.unique(seg):
            if lbl in bad_values:
                continue
            cc = morphology.label(seg == lbl)
            for prop in measure.regionprops(cc):
                if prop.area < min_cluster_size:
                    seg[cc == prop.label] = bad_values[0]
        
        # Fill unwanted regions
        mask_bad = np.isin(seg, list(bad_values))
        _, idx = distance_transform_edt(mask_bad, return_indices=True)
        seg_filled = seg[tuple(idx)]
        
        # Extract binary surface
        binary = morphology.closing(~mask_bad, morphology.ball(1))
        mesh = generate_surface_from_mask(binary, img, target_vertices, subdivide_steps)
        
        # Map labels to surface points
        inv_dir = np.linalg.inv(np.array(img.direction).reshape(3, 3))
        vox = np.round((mesh.points - np.array(img.origin)) @ inv_dir / np.array(img.spacing)).astype(int)
        for i in range(3):
            vox[:, i] = np.clip(vox[:, i], 0, seg.shape[i] - 1)
        
        # Assign and smooth labels
        labels = seg_filled[vox[:, 0], vox[:, 1], vox[:, 2]]
        bad_pts = (~np.isfinite(labels)) | np.isin(labels, list(bad_values))
        mesh.point_data["segmentation"] = labels
        
        if np.any(bad_pts):
            mesh = smooth_labels_by_neighbors(mesh, label_array="segmentation",
                                           iterations=1, exclude_bad=True,
                                           bad_values=bad_values)
            lbls2 = mesh.point_data["segmentation"].copy()
            lbls2[~bad_pts] = labels[~bad_pts]
            mesh.point_data["segmentation"] = lbls2
        
        mesh = smooth_labels_by_neighbors(mesh, label_array="segmentation",
                                        iterations=2, exclude_bad=False,
                                        bad_values=bad_values)
        
        # Clean up any remaining bad labels
        final_lbls = mesh.point_data["segmentation"].copy()
        final_lbls[~np.isfinite(final_lbls)] = bad_values[0]
        mesh.point_data["segmentation"] = final_lbls
        
        # Save mesh
        mesh.save(output_path)
        return mesh
        
    except Exception as e:
        raise ProcessingError("surface_extraction", f"Error extracting surface: {str(e)}")

def perform_surface_extraction(input_dir: str, output_dir: str, scan_type: str = "fetal") -> bool:
    """
    Extract surfaces for all structures from structures division output.
    
    Args:
        input_dir: Directory containing structure masks
        output_dir: Directory to save surface files
        scan_type: Type of scan ('fetal' or 'neonatal')
        
    Returns:
        True if successful, False otherwise
    """
    logger = get_log_manager(output_dir)
    log_name = "surface_extraction"
    
    logger.create_log(log_name, "surface", "Surface extraction from segmentation volumes",
                      metadata={
                          "input_dir": input_dir,
                          "output_dir": output_dir,
                          "scan_type": scan_type
                      })
    
    try:
        logger.log_message(log_name, f"Extracting surfaces for {scan_type} structures")
        ensure_dir_exists(output_dir)
        
        # Load configuration
        config = load_config()
        logger.log_message(log_name, f"Loading configuration for {scan_type} surfaces")
        
        surf_config = config["surface_extraction"][scan_type]
        base_vertices = surf_config["base_vertices"]
        scale_factors = surf_config["scale_factors"]
        
        logger.update_metadata(log_name, {
            "config_loaded": True,
            "base_vertices": base_vertices,
            "scale_factors": scale_factors
        })
        
        from ..structures import CorticalStructure, SubcorticalStructure, Hemisphere
        
        # Define structure groups and their parameters using enums
        structure_groups = {
            CorticalStructure.PIAL.value: [
                f"{CorticalStructure.PIAL.value}_{Hemisphere.LEFT.value}",
                f"{CorticalStructure.PIAL.value}_{Hemisphere.RIGHT.value}"
            ],
            CorticalStructure.WHITE.value: [
                f"{CorticalStructure.WHITE.value}_{Hemisphere.LEFT.value}",
                f"{CorticalStructure.WHITE.value}_{Hemisphere.RIGHT.value}"
            ],
            "subcortical": [
                f"{SubcorticalStructure.THALAMUS.value}_{Hemisphere.LEFT.value}",
                f"{SubcorticalStructure.THALAMUS.value}_{Hemisphere.RIGHT.value}",
                f"{SubcorticalStructure.BASAL_GANGLIA.value}_{Hemisphere.LEFT.value}",
                f"{SubcorticalStructure.BASAL_GANGLIA.value}_{Hemisphere.RIGHT.value}"
            ],
            SubcorticalStructure.CEREBELLUM.value: [
                f"{SubcorticalStructure.CEREBELLUM.value}_{Hemisphere.LEFT.value}",
                f"{SubcorticalStructure.CEREBELLUM.value}_{Hemisphere.RIGHT.value}",
                SubcorticalStructure.VERMIS.value
            ],
            "brainstem": ["brainstem"],  # Not in SubcorticalStructure enum
            "ventricles": [
                f"{SubcorticalStructure.LATERAL_VENTRICLE.value}_{Hemisphere.LEFT.value}",
                f"{SubcorticalStructure.LATERAL_VENTRICLE.value}_{Hemisphere.RIGHT.value}",
                SubcorticalStructure.THIRD_VENTRICLE.value,
                SubcorticalStructure.FOURTH_VENTRICLE.value
            ],
            SubcorticalStructure.CORPUS_CALLOSUM.value: [SubcorticalStructure.CORPUS_CALLOSUM.value]
        }
        
        logger.update_metadata(log_name, {
            "structure_groups": structure_groups,
            "total_groups": len(structure_groups)
        })
        
        # Track processing results
        processing_results = {
            "total_structures": sum(len(structures) for structures in structure_groups.values()),
            "processed_successfully": [],
            "failed": [],
            "skipped": []
        }
        
        # Process each structure
        for group, structures in structure_groups.items():
            target_vertices = int(base_vertices * scale_factors[group])
            logger.log_message(log_name, f"Processing structure group: {group} with {len(structures)} structures")
            
            group_results = {
                "group": group,
                "target_vertices": target_vertices,
                "structures": {}
            }
            
            for struct in structures:
                input_path = os.path.join(input_dir, f"{struct}.nii.gz")
                if not os.path.exists(input_path):
                    logger.log_message(log_name, f"Structure not found: {struct}", level="warning")
                    processing_results["skipped"].append(struct)
                    group_results["structures"][struct] = {
                        "status": "skipped",
                        "reason": "input_missing",
                        "expected_path": input_path
                    }
                    continue
                    
                output_path = os.path.join(output_dir, f"{struct}.vtk")
                logger.log_message(log_name, f"Processing {struct} with {target_vertices} target vertices")
                
                struct_start_time = time.time()
                structure_result = {
                    "input_path": input_path,
                    "output_path": output_path,
                    "target_vertices": target_vertices
                }
                
                try:
                    if struct.startswith(("pial_", "white_")):
                        # Use labeled surface extraction for cortical structures
                        logger.log_message(log_name, f"  Using labeled surface extraction for {struct}", level="debug")
                        mesh = extract_labeled_surface(input_path, output_path, target_vertices)
                        structure_result["extraction_method"] = "labeled_surface_extraction"
                    else:
                        # Use simple surface extraction for other structures
                        logger.log_message(log_name, f"  Using simple surface extraction for {struct}", level="debug")
                        img = ants.image_read(input_path)
                        mask = img.numpy() > 0
                        mesh = generate_surface_from_mask(mask, img, target_vertices)
                        mesh.save(output_path)
                        structure_result["extraction_method"] = "simple_surface_extraction"
                    
                    struct_processing_time = time.time() - struct_start_time
                    
                    if mesh is not None:
                        logger.log_message(log_name, f"Saved surface: {output_path}", level="success")
                        processing_results["processed_successfully"].append(struct)
                        structure_result.update({
                            "status": "success",
                            "processing_time_seconds": struct_processing_time,
                            "output_created": True
                        })
                    else:
                        logger.log_message(log_name, f"Failed to extract surface for {struct}", level="error")
                        processing_results["failed"].append(struct)
                        structure_result.update({
                            "status": "failed",
                            "processing_time_seconds": struct_processing_time,
                            "output_created": False,
                            "error": "mesh_extraction_failed"
                        })
                
                except Exception as e:
                    struct_processing_time = time.time() - struct_start_time
                    logger.log_message(log_name, f"Error processing {struct}: {str(e)}", level="error")
                    logger.log_message(log_name, traceback.format_exc(), level="debug")
                    
                    processing_results["failed"].append(struct)
                    structure_result.update({
                        "status": "failed",
                        "processing_time_seconds": struct_processing_time,
                        "error": str(e),
                        "traceback": traceback.format_exc()
                    })
                
                group_results["structures"][struct] = structure_result
                logger.update_metadata(log_name, {f"group_{group}_results": group_results})
        
        # Final summary
        logger.update_metadata(log_name, {"processing_results": processing_results})
        
        total_success = len(processing_results["processed_successfully"])
        total_failed = len(processing_results["failed"])
        total_skipped = len(processing_results["skipped"])
        total_processed = total_success + total_failed + total_skipped
        
        logger.log_message(log_name, f"Surface extraction completed: {total_success}/{total_processed} successful, {total_failed} failed, {total_skipped} skipped", 
                          level="success" if total_failed == 0 else "warning")
        
        result_summary = {
            "total_structures": processing_results["total_structures"],
            "successful": total_success,
            "failed": total_failed,
            "skipped": total_skipped,
            "output_files": [
                os.path.join(output_dir, f"{struct}.vtk") 
                for struct in processing_results["processed_successfully"]
            ]
        }
        
        logger.finalize_log(log_name, total_failed == 0, result_summary)
        return total_failed == 0
        
    except Exception as e:
        logger.log_message(log_name, f"Critical error in surface extraction: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        logger.finalize_log(log_name, False, {"exception": str(e), "traceback": traceback.format_exc()})
        return False
