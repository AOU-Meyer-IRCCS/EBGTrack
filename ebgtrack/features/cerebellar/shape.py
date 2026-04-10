"""
Cerebellar shape analysis module.
Calculates shape metrics specific to cerebellar structures from both fetal and neonatal data.
"""

import os
import time
import traceback
from typing import Dict, List, Optional, Union
from termcolor import colored
import pyvista as pv
import numpy as np

try:
    import cupy as cp
    from cupyx.scipy import sparse as cpsp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    print(colored("Warning: CuPy not found. Using CPU-based implementation, which will be slower.", "yellow"))

from ...utils.ebgt_logging import get_log_manager


def calculate_cerebellar_shape_fetal(
    surface_files: Dict[str, str],
    output_file: str,
    metrics: List[str] = ["curvature", "compactness", "sphericity", "flatness"],
    curvature_type: str = "all",
    smoothing_iterations: int = 20,
    smoothing_lambda: float = 0.1,
    **kwargs
) -> bool:
    """
    Calculate cerebellar shape metrics for fetal brain.
    
    Args:
        surface_files: Dictionary of surface files for cerebellum parts (e.g., {"left": "cerebellum_L.vtk", "right": "cerebellum_R.vtk", "vermis": "vermis.vtk"})
        output_file: Path to save the results
        metrics: List of metrics to calculate
        curvature_type: Type of curvature to calculate ("mean", "gaussian", "principal", "all")
        smoothing_iterations: Number of iterations for smoothing
        smoothing_lambda: Relaxation factor for smoothing
        **kwargs: Additional arguments
        
    Returns:
        True if successful, False otherwise
    """
    output_dir = os.path.dirname(output_file)
    logger = get_log_manager(output_dir)
    log_name = "cerebellar_shape_analysis"
    
    logger.create_log(log_name, "features", "Cerebellar shape metrics analysis for fetal brain",
                      metadata={
                          "surface_files": surface_files,
                          "output_file": output_file,
                          "metrics": metrics,
                          "curvature_type": curvature_type,
                          "smoothing_iterations": smoothing_iterations,
                          "smoothing_lambda": smoothing_lambda,
                          "additional_params": kwargs
                      })
    
    try:
        logger.log_message(log_name, f"Calculating cerebellar shape metrics ({', '.join(metrics)}) for fetal brain")
        
        start_time = time.time()
        results = {}
        
        results = {}
        
        # Process each region separately
        for region, surface_file in surface_files.items():
            region_start_time = time.time()
            logger.log_message(log_name, f"Processing {region} cerebellar region...")
            
            try:
                # Load the surface mesh
                logger.log_message(log_name, f"Loading surface mesh for {region} from: {surface_file}")
                mesh = pv.read(surface_file)
                
                region_metadata = {
                    "mesh_file": surface_file,
                    "mesh_points": len(mesh.points),
                    "mesh_cells": mesh.n_cells if hasattr(mesh, 'n_cells') else None
                }
                
                region_results = {}
                
                # Calculate requested metrics
                if "curvature" in metrics:
                    logger.log_message(log_name, f"Computing {curvature_type} curvature for {region}...")
                    curv_results = calculate_curvature(mesh, curvature_type=curvature_type)
                    region_results["curvature"] = curv_results
                    
                    # Add curvature values to mesh
                    for curv_name, curv_data in curv_results.items():
                        if isinstance(curv_data, dict) and "values" in curv_data:
                            mesh[curv_name] = curv_data["values"]
                            
                            # Smooth the curvature values if requested
                            if smoothing_iterations > 0:
                                mesh[curv_name] = smooth_scalar_field(
                                    mesh, 
                                    curv_name, 
                                    n_iter=smoothing_iterations, 
                                    lam=smoothing_lambda
                                )
                
                if "compactness" in metrics:
                    logger.log_message(log_name, f"Computing compactness for {region}...")
                    compactness_value = calculate_compactness(mesh)
                    region_results["compactness"] = compactness_value
                
                if "sphericity" in metrics:
                    logger.log_message(log_name, f"Computing sphericity for {region}...")
                    sphericity_value = calculate_sphericity(mesh)
                    region_results["sphericity"] = sphericity_value
                
                if "flatness" in metrics:
                    logger.log_message(log_name, f"Computing flatness ratio for {region}...")
                    flatness_value = calculate_flatness(mesh)
                    region_results["flatness"] = flatness_value
                
                # Save mesh with new attributes to file
                mesh_output = os.path.splitext(output_file)[0] + f"_{region}.vtk"
                mesh.save(mesh_output)
                logger.log_message(log_name, f"Saved mesh for {region} to: {mesh_output}")
                
                region_processing_time = time.time() - region_start_time
                region_metadata.update({
                    "processing_time_seconds": region_processing_time,
                    "metrics_calculated": list(region_results.keys()),
                    "status": "success",
                    "mesh_with_attributes": mesh_output
                })
                
                results[region] = region_results
                
            except Exception as e:
                region_processing_time = time.time() - region_start_time
                logger.log_message(log_name, f"Error processing region {region}: {str(e)}", level="error")
                region_metadata = {
                    "mesh_file": surface_file,
                    "processing_time_seconds": region_processing_time,
                    "status": "failed",
                    "error": str(e)
                }
            
            # Update metadata for this region
            logger.update_metadata(log_name, {f"region_{region}": region_metadata})
        
        # Save metrics to JSON
        if output_file:
            logger.log_message(log_name, f"Saving results to: {output_file}")
            from ..utils.io import save_json
            save_json(results, output_file)
        
        total_time = time.time() - start_time
        logger.log_message(log_name, f"Fetal cerebellar shape analysis completed successfully in {total_time:.2f}s", level="success")
        
        # Final update and log finalization
        logger.update_metadata(log_name, {
            "total_processing_time_seconds": total_time,
            "processed_regions": list(results.keys()),
            "metrics_calculated_per_region": {region: list(metrics.keys()) for region, metrics in results.items()}
        })
        
        logger.finalize_log(log_name, True, {
            "output_file": output_file,
            "regions_processed": len(results),
            "metrics_results": results
        })
        
        return True
    except Exception as e:
        logger.log_message(log_name, f"Error in fetal cerebellar shape analysis: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        
        logger.finalize_log(log_name, False, {"error": str(e)})
        return False


def calculate_cerebellar_shape_neonatal(
    surface_files: Dict[str, str],
    output_file: str,
    metrics: List[str] = ["curvature", "compactness", "sphericity", "flatness"],
    curvature_type: str = "all",
    smoothing_iterations: int = 20,
    smoothing_lambda: float = 0.1,
    **kwargs
) -> bool:
    """
    Calculate cerebellar shape metrics for neonatal brain.
    
    Args:
        surface_files: Dictionary of surface files for cerebellum parts (e.g., {"left": "cerebellum_L.vtk", "right": "cerebellum_R.vtk", "vermis": "vermis.vtk"})
        output_file: Path to save the results
        metrics: List of metrics to calculate
        curvature_type: Type of curvature to calculate ("mean", "gaussian", "principal", "all")
        smoothing_iterations: Number of iterations for smoothing
        smoothing_lambda: Relaxation factor for smoothing
        **kwargs: Additional arguments
        
    Returns:
        True if successful, False otherwise
    """
    output_dir = os.path.dirname(output_file)
    logger = get_log_manager(output_dir)
    log_name = "cerebellar_shape_analysis_neonatal"
    
    logger.create_log(log_name, "features", "Cerebellar shape metrics analysis for neonatal brain",
                      metadata={
                          "surface_files": surface_files,
                          "output_file": output_file,
                          "metrics": metrics,
                          "curvature_type": curvature_type,
                          "smoothing_iterations": smoothing_iterations,
                          "smoothing_lambda": smoothing_lambda,
                          "additional_params": kwargs
                      })
    
    try:
        logger.log_message(log_name, f"Calculating cerebellar shape metrics ({', '.join(metrics)}) for neonatal brain")
        
        start_time = time.time()
        results = {}
        
        # Process each region separately
        for region, surface_file in surface_files.items():
            region_start_time = time.time()
            logger.log_message(log_name, f"Processing {region} cerebellar region...")
            
            try:
                # Load the surface mesh
                logger.log_message(log_name, f"Loading surface mesh for {region} from: {surface_file}")
                mesh = pv.read(surface_file)
                
                region_metadata = {
                    "mesh_file": surface_file,
                    "mesh_points": len(mesh.points),
                    "mesh_cells": mesh.n_cells if hasattr(mesh, 'n_cells') else None
                }
                
                region_results = {}
                
                # Calculate requested metrics
                if "curvature" in metrics:
                    logger.log_message(log_name, f"Computing {curvature_type} curvature for {region}...")
                    curv_results = calculate_curvature(mesh, curvature_type=curvature_type)
                    region_results["curvature"] = curv_results
                    
                    # Add curvature values to mesh
                    for curv_name, curv_data in curv_results.items():
                        if isinstance(curv_data, dict) and "values" in curv_data:
                            mesh[curv_name] = curv_data["values"]
                            
                            # Smooth the curvature values if requested
                            if smoothing_iterations > 0:
                                mesh[curv_name] = smooth_scalar_field(
                                    mesh, 
                                    curv_name, 
                                    n_iter=smoothing_iterations, 
                                    lam=smoothing_lambda
                                )
                
                if "compactness" in metrics:
                    logger.log_message(log_name, f"Computing compactness for {region}...")
                    compactness_value = calculate_compactness(mesh)
                    region_results["compactness"] = compactness_value
                
                if "sphericity" in metrics:
                    logger.log_message(log_name, f"Computing sphericity for {region}...")
                    sphericity_value = calculate_sphericity(mesh)
                    region_results["sphericity"] = sphericity_value
                
                if "flatness" in metrics:
                    logger.log_message(log_name, f"Computing flatness ratio for {region}...")
                    flatness_value = calculate_flatness(mesh)
                    region_results["flatness"] = flatness_value
                
                # Save mesh with new attributes to file
                mesh_output = os.path.splitext(output_file)[0] + f"_{region}.vtk"
                mesh.save(mesh_output)
                logger.log_message(log_name, f"Saved mesh for {region} to: {mesh_output}")
                
                region_processing_time = time.time() - region_start_time
                region_metadata.update({
                    "processing_time_seconds": region_processing_time,
                    "metrics_calculated": list(region_results.keys()),
                    "status": "success",
                    "mesh_with_attributes": mesh_output
                })
                
                results[region] = region_results
                
            except Exception as e:
                region_processing_time = time.time() - region_start_time
                logger.log_message(log_name, f"Error processing region {region}: {str(e)}", level="error")
                region_metadata = {
                    "mesh_file": surface_file,
                    "processing_time_seconds": region_processing_time,
                    "status": "failed",
                    "error": str(e)
                }
            
            # Update metadata for this region
            logger.update_metadata(log_name, {f"region_{region}": region_metadata})
        
        # Save metrics to JSON
        if output_file:
            logger.log_message(log_name, f"Saving results to: {output_file}")
            from ..utils.io import save_json
            save_json(results, output_file)
        
        total_time = time.time() - start_time
        logger.log_message(log_name, f"Neonatal cerebellar shape analysis completed successfully in {total_time:.2f}s", level="success")
        
        # Final update and log finalization
        logger.update_metadata(log_name, {
            "total_processing_time_seconds": total_time,
            "processed_regions": list(results.keys()),
            "metrics_calculated_per_region": {region: list(metrics.keys()) for region, metrics in results.items()}
        })
        
        logger.finalize_log(log_name, True, {
            "output_file": output_file,
            "regions_processed": len(results),
            "metrics_results": results
        })
        
        return True
    except Exception as e:
        logger.log_message(log_name, f"Error in neonatal cerebellar shape analysis: {str(e)}", level="error")
        logger.log_message(log_name, traceback.format_exc(), level="debug")
        
        logger.finalize_log(log_name, False, {"error": str(e)})
        return False


def calculate_curvature(
    mesh,
    curvature_type: str = "all"
) -> Dict[str, Dict[str, float]]:
    """
    Calculate curvature for a surface mesh.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        curvature_type: Type of curvature to calculate ("mean", "gaussian", "principal", "all")
        
    Returns:
        Dictionary with curvature metrics
    """
    results = {}
    
    if curvature_type in ["mean", "all"]:
        # Mean curvature
        curv_mean = mesh.curvature(curv_type="mean")
        results["mean_curvature"] = {
            "mean": float(np.mean(curv_mean)),
            "std": float(np.std(curv_mean)),
            "min": float(np.min(curv_mean)),
            "max": float(np.max(curv_mean)),
            "values": curv_mean
        }
    
    if curvature_type in ["gaussian", "all"]:
        # Gaussian curvature
        curv_gaussian = mesh.curvature(curv_type="gaussian")
        results["gaussian_curvature"] = {
            "mean": float(np.mean(curv_gaussian)),
            "std": float(np.std(curv_gaussian)),
            "min": float(np.min(curv_gaussian)),
            "max": float(np.max(curv_gaussian)),
            "values": curv_gaussian
        }
    
    if curvature_type in ["principal", "all"]:
        # Principal curvatures
        mesh.compute_curvature()
        k1 = mesh["Maximum_Curvature"]
        k2 = mesh["Minimum_Curvature"]
        
        results["principal_curvature_max"] = {
            "mean": float(np.mean(k1)),
            "std": float(np.std(k1)),
            "min": float(np.min(k1)),
            "max": float(np.max(k1)),
            "values": k1
        }
        
        results["principal_curvature_min"] = {
            "mean": float(np.mean(k2)),
            "std": float(np.std(k2)),
            "min": float(np.min(k2)),
            "max": float(np.max(k2)),
            "values": k2
        }
    
    return results


def calculate_compactness(mesh) -> Dict[str, float]:
    """
    Calculate compactness (normalized shape index).
    Compactness = 36π * volume² / surface_area³
    A sphere has compactness = 1, less compact shapes have lower values.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Dictionary with compactness value
    """
    volume = mesh.volume
    area = mesh.area
    
    # Avoid division by zero
    if area <= 0:
        return {"value": 0.0}
    
    # Calculate compactness (normalized shape index)
    compactness = 36 * np.pi * (volume ** 2) / (area ** 3)
    
    return {"value": float(compactness)}


def calculate_sphericity(mesh) -> Dict[str, float]:
    """
    Calculate sphericity index.
    This is the ratio of the surface area of a sphere with the same volume 
    as the given object to the surface area of the object.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Dictionary with sphericity value
    """
    volume = mesh.volume
    area = mesh.area
    
    # Avoid division by zero
    if area <= 0:
        return {"value": 0.0}
    
    # Surface area of a sphere with the same volume
    radius = (3 * volume / (4 * np.pi)) ** (1/3)
    sphere_area = 4 * np.pi * (radius ** 2)
    
    # Calculate sphericity
    sphericity = sphere_area / area
    
    return {"value": float(sphericity)}


def calculate_flatness(mesh) -> Dict[str, float]:
    """
    Calculate flatness ratio based on principal axes lengths.
    Flatness is measured as the ratio of the smallest to the largest eigenvalue
    of the covariance matrix of the mesh vertices.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        
    Returns:
        Dictionary with flatness value and principal axes
    """
    # Get mesh points
    points = np.array(mesh.points)
    
    # Calculate principal axes using PCA
    center = np.mean(points, axis=0)
    centered_points = points - center
    
    # Covariance matrix
    cov = np.cov(centered_points, rowvar=False)
    
    # Eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    # Sort eigenvalues and eigenvectors in descending order
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Calculate flatness as ratio of smallest to largest eigenvalue
    if eigenvalues[0] <= 0:
        flatness = 0.0
    else:
        flatness = eigenvalues[2] / eigenvalues[0]
    
    return {
        "value": float(flatness),
        "principal_axes": eigenvectors.tolist(),
        "principal_lengths": eigenvalues.tolist()
    }


def smooth_scalar_field(mesh, scalar_name, n_iter=20, lam=0.1):
    """
    Smooth a scalar field on the mesh using either GPU or CPU implementation.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor
        
    Returns:
        Smoothed scalar field
    """
    if HAS_CUPY:
        return smooth_scalar_field_gpu(mesh, scalar_name, n_iter, lam)
    else:
        return smooth_scalar_field_cpu(mesh, scalar_name, n_iter, lam)


def smooth_scalar_field_gpu(mesh, scalar_name, n_iter=20, lam=0.1):
    """
    GPU-accelerated smoothing of a scalar field on the mesh.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor
        
    Returns:
        Smoothed scalar field
    """
    # Get scalar field
    scalars = mesh[scalar_name]
    
    # Transfer to GPU
    scalars_gpu = cp.array(scalars)
    
    # Get mesh connectivity
    faces = mesh.faces.reshape(-1, 4)[:, 1:4] if mesh.n_faces > 0 else np.empty((0, 3))
    
    # Create sparse adjacency matrix
    edges = []
    for face in faces:
        edges.extend([[face[0], face[1]], [face[1], face[2]], [face[2], face[0]]])
    
    edges = cp.array(edges)
    if len(edges) > 0:
        row = cp.concatenate([edges[:, 0], edges[:, 1]])
        col = cp.concatenate([edges[:, 1], edges[:, 0]])
        data = cp.ones(len(row), dtype=cp.float32)
        n_vertices = mesh.n_points
        adj_matrix = cpsp.coo_matrix((data, (row, col)), shape=(n_vertices, n_vertices))
        
        # Normalize adjacency matrix by row
        row_sum = cp.array(adj_matrix.sum(axis=1)).flatten()
        row_sum_inv = 1.0 / cp.maximum(row_sum, 1e-10)
        D_inv = cpsp.diags(row_sum_inv)
        norm_adj_matrix = D_inv @ adj_matrix
        
        # Smooth the scalar field
        for _ in range(n_iter):
            new_scalars = (1 - lam) * scalars_gpu + lam * (norm_adj_matrix @ scalars_gpu)
            scalars_gpu = new_scalars
        
        # Transfer back to CPU
        return cp.asnumpy(scalars_gpu)
    else:
        return scalars


def smooth_scalar_field_cpu(mesh, scalar_name, n_iter=20, lam=0.1):
    """
    CPU implementation of scalar field smoothing.
    
    Args:
        mesh: The surface mesh (pyvista.PolyData)
        scalar_name: Name of the scalar field to smooth
        n_iter: Number of smoothing iterations
        lam: Relaxation factor
        
    Returns:
        Smoothed scalar field
    """
    # Simple Laplacian smoothing using PyVista's built-in functionality
    smoothed_mesh = mesh.copy()
    
    # Apply smoothing to the scalar field
    for _ in range(n_iter):
        smoothed_mesh = smoothed_mesh.smooth(
            n_iter=1,
            relaxation_factor=lam,
            feature_smoothing=False,
            boundary_smoothing=True,
            edge_angle=15,
            feature_angle=45,
            inplace=True
        )
    
    # Return the smoothed scalar field
    return smoothed_mesh[scalar_name] 