import numpy as np
import pyvista as pv
from typing import Dict, Tuple, Optional, Any

def calculate_volume(mesh: pv.PolyData) -> float:
    """Calculate volume in mm³."""
    return mesh.volume

def calculate_surface(mesh: pv.PolyData) -> float:
    """Calculate surface area in mm²."""
    return mesh.area

def calculate_surface_volume_ratio(mesh: pv.PolyData) -> float:
    """Calculate surface to volume ratio."""
    volume = calculate_volume(mesh)
    surface = calculate_surface(mesh)
    return surface / volume if volume != 0 else 0.0

def calculate_compactness(mesh: pv.PolyData) -> float:
    """Calculate compactness C = V^(2/3)/A."""
    volume = calculate_volume(mesh)
    surface = calculate_surface(mesh)
    return (volume ** (2/3)) / surface if surface != 0 else 0.0

def calculate_mean_thickness(mesh: pv.PolyData) -> float:
    """Calculate mean thickness in mm."""
    # Using the distance from center to surface as an approximation
    center = mesh.center
    points = mesh.points
    distances = np.linalg.norm(points - center, axis=1)
    return np.mean(distances) * 2  # Multiply by 2 to get full thickness

def calculate_midsagittal_area(mesh: pv.PolyData) -> float:
    """Calculate midsagittal area in cm²."""
    # Project points onto the midsagittal plane (x=0)
    points = mesh.points
    midsagittal_points = points[abs(points[:, 0]) < 1.0]  # Points close to x=0
    if len(midsagittal_points) == 0:
        return 0.0
    
    # Create a 2D convex hull of the projected points
    from scipy.spatial import ConvexHull
    hull = ConvexHull(midsagittal_points[:, 1:])  # Use y,z coordinates
    return hull.volume / 100.0  # Convert mm² to cm²

def calculate_elongation(mesh: pv.PolyData) -> float:
    """Calculate elongation as length/width ratio of bounding box."""
    bounds = mesh.bounds
    length = bounds[1] - bounds[0]  # x dimension
    width = bounds[3] - bounds[2]   # y dimension
    return length / width if width != 0 else 0.0

def calculate_asymmetry_index(volume_left: float, volume_right: float) -> float:
    """Calculate asymmetry index between left and right volumes."""
    return abs(volume_left - volume_right) / (volume_left + volume_right) if (volume_left + volume_right) != 0 else 0.0

def process_substructure(mesh: pv.PolyData, config: Dict[str, Any]) -> Dict[str, float]:
    """Process substructure metrics based on configuration."""
    results = {}
    
    # Basic volume and surface metrics
    if config.get('volume_mm3', False):
        results['volume_mm3'] = calculate_volume(mesh)
    
    if config.get('surface_mm2', False):
        results['surface_mm2'] = calculate_surface(mesh)
    
    # Advanced morphological metrics
    if config.get('surface_volume_ratio', False):
        results['surface_volume_ratio'] = calculate_surface_volume_ratio(mesh)
    
    if config.get('compactness', False):
        results['compactness'] = calculate_compactness(mesh)
    
    if config.get('mean_thickness_mm', False):
        results['mean_thickness_mm'] = calculate_mean_thickness(mesh)
    
    if config.get('midsagittal_area_cm2', False):
        results['midsagittal_area_cm2'] = calculate_midsagittal_area(mesh)
    
    if config.get('elongation', False):
        results['elongation'] = calculate_elongation(mesh)
    
    return results 