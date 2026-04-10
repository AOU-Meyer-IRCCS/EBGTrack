"""
Local Cortical Thickness (LCT) extraction module.
Calculates cortical thickness for brain surfaces from both fetal and neonatal data.
"""

import os
from typing import Dict, List, Optional, Union
from termcolor import colored
import pyvista as pv
import numpy as np
from tqdm import tqdm
from .commons import HAS_CUPY, cp

# Import necessary utilities
from ...utils.nearest_neighbors import get_nearest_neighbors
from ...utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ...utils.exceptions import FeatureExtractionError

def _calculate_cortical_thickness(pial_surface, white_matter_surface, use_nearest_point=False, neighbors=500):
    """
    Calculate the cortical thickness between pial and white matter surfaces.
    
    Args:
        pial_surface: The outer (pial) surface
        white_matter_surface: The inner (white matter) surface
        use_nearest_point: Whether to use nearest point method (faster, but less indicative of cortical thickness) or normal ray casting (slower, but more indicative of cortical thickness)
        neighbors: Number of neighboring points to average thickness over
        
    Returns:
        Array of thickness values for each vertex in the pial surface
    """
    if HAS_CUPY:
        return _calculate_cortical_thickness_gpu(
            pial_surface, 
            white_matter_surface, 
            use_nearest_point=use_nearest_point,
            neighbors=neighbors
        )
    else:
        return _calculate_cortical_thickness_cpu(
            pial_surface, 
            white_matter_surface, 
            use_nearest_point=use_nearest_point,
            neighbors=neighbors
        )


def _calculate_cortical_thickness_gpu(pial_surface, white_matter_surface, use_nearest_point=True, neighbors=500):
    """GPU-accelerated implementation of cortical thickness calculation."""
    pial_points = cp.array(pial_surface.points)
    pial_normals = cp.array(pial_surface.point_normals)
    wm_points = cp.array(white_matter_surface.points)
    
    thickness = cp.zeros(len(pial_points))
    
    if use_nearest_point:
        # Use nearest point method (faster)
        for i in tqdm(range(len(pial_points)), desc="Computing thickness (GPU)"):
            distances = cp.sqrt(cp.sum((wm_points - pial_points[i])**2, axis=1))
            thickness[i] = distances[cp.argmin(distances)]
    else:
        # Use normal ray casting (more accurate but slower)
        for i in tqdm(range(len(pial_points)), desc="Computing thickness (GPU)"):
            pial_point = pial_points[i]
            normal = pial_normals[i]
            ray_start = pial_point
            ray_end = pial_point + normal * 100
            intersections = white_matter_surface.ray_trace(ray_start.get(), ray_end.get(), first_point=True)
            if intersections[0] is not None:
                intersection_point = cp.array(intersections[0])
                thickness[i] = cp.sqrt(cp.sum((intersection_point - pial_point)**2))
            else:
                thickness[i] = cp.nan
    
    return thickness


def _calculate_cortical_thickness_cpu(pial_surface, white_matter_surface, use_nearest_point=True, neighbors=500):
    """CPU implementation of cortical thickness calculation."""
    pial_points = np.array(pial_surface.points)
    pial_normals = np.array(pial_surface.point_normals)
    wm_points = np.array(white_matter_surface.points)
    
    thickness = np.zeros(len(pial_points))
    
    if use_nearest_point:
        # Use nearest point method (faster)
        for i in tqdm(range(len(pial_points)), desc="Computing thickness (CPU)"):
            distances = np.sqrt(np.sum((wm_points - pial_points[i])**2, axis=1))
            thickness[i] = distances[np.argmin(distances)]
    else:
        # Use normal ray casting (more accurate but slower)
        for i in tqdm(range(len(pial_points)), desc="Computing thickness (CPU)"):
            pial_point = pial_points[i]
            normal = pial_normals[i]
            ray_start = pial_point
            ray_end = pial_point + normal * 100
            intersections = white_matter_surface.ray_trace(ray_start, ray_end, first_point=True)
            if intersections[0] is not None:
                intersection_point = np.array(intersections[0])
                thickness[i] = np.sqrt(np.sum((intersection_point - pial_point)**2))
            else:
                thickness[i] = np.nan
    
    # Average thickness over neighboring points to smooth results
    thickness_array = np.array(thickness)
    
    # Get nearest neighbors indices
    from ...utils.nearest_neighbors import get_nearest_neighbors_cpu
    nnbs = get_nearest_neighbors_cpu(pial_surface, np.arange(len(pial_points)), k_total=neighbors)
    
    # Calculate average thickness over neighbors
    nnbs_thickness = np.zeros((len(pial_points), neighbors))
    for i in tqdm(range(len(pial_points)), desc="Smoothing thickness"):
        nnbs_thickness[i, :] = thickness_array[nnbs[i]]
    final_thickness = np.nanmean(nnbs_thickness, axis=1)
    
    return final_thickness 


def compute_lct(
    pial_mesh: Union[str, pv.PolyData],
    white_mesh: Union[str, pv.PolyData],
    force_cpu: bool = False,
) -> Dict:
    """
    Calculate local cortical thickness.
    
    Args:
        pial_mesh: Pial surface mesh (path or PyVista mesh)
        white_mesh: White surface mesh (path or PyVista mesh)
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Tuple of (thickness, None) where thickness is the computed thickness values
    """
    try:
        print_progress("Calculating cortical thickness...")
        
        # Load meshes
        pial = pv.read(pial_mesh) if not isinstance(pial_mesh, pv.PolyData) else pial_mesh
        white = pv.read(white_mesh) if not isinstance(white_mesh, pv.PolyData) else white_mesh
        
        # Calculate thickness
        if HAS_CUPY and not force_cpu:
            thickness = _calculate_cortical_thickness_gpu(pial, white)
        else:
            thickness = _calculate_cortical_thickness_cpu(pial, white)
      
        print_success("Cortical thickness calculation completed.")
        return thickness, None
        
    except Exception as e:
        raise FeatureExtractionError("cortical thickness", f"Error calculating cortical thickness: {str(e)}")
        return {} 