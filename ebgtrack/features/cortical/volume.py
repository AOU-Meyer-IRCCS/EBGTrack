"""
Volume-based metrics extraction module.
Calculates cortical volume using either direct mesh computation or derived from thickness and surface area.
"""

import os
from typing import Dict, List, Optional, Union, Tuple
from termcolor import colored
import pyvista as pv
import numpy as np
from ...utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ...utils.exceptions import FeatureExtractionError
from .commons import HAS_CUPY, cp
try:
    from cupyx.scipy import sparse as cpsp
except ImportError:
    cpsp = None




def compute_cortical_volume(
    pial_mesh: Union[str, pv.PolyData],
    white_mesh: Optional[Union[str, pv.PolyData]] = None,
    thickness_field: Optional[np.ndarray] = None,
    surface_area_field: Optional[np.ndarray] = None,
    force_cpu: bool = False
) -> Tuple[float, Optional[float]]:
    """
    Calculate cortical volume for pial and white matter surfaces.
    
    Args:
        pial_mesh: The outer (pial) surface mesh or path to mesh file
        white_mesh: Optional inner (white matter) surface mesh or path to mesh file
        thickness_field: Array of thickness values per vertex
        surface_area_field: Array of surface area values per vertex
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Tuple containing (pial_volume, white_volume)
        If white_mesh is None, white_volume will be None
    """
    try:
        print_progress("Calculating cortical volumes...")
        
        if thickness_field is None:
            from .lct import compute_lct    
            thickness_field, _ = compute_lct(pial_mesh, white_mesh, force_cpu=force_cpu)
        if surface_area_field is None:
            from .surface import compute_surface_area
            surface_area_field, _ = compute_surface_area(pial_mesh, white_mesh, force_cpu=force_cpu)
       
        if HAS_CUPY and not force_cpu:
            pial_volume = cp.asarray(thickness_field) * cp.asarray(surface_area_field)
            pial_volume = cp.asnumpy(pial_volume)
        else:
            pial_volume = thickness_field * surface_area_field
            
        white_volume = None

        print_success("Cortical volume calculation completed.")
        return pial_volume, white_volume
        
    except Exception as e:
        raise FeatureExtractionError("cortical volumes", f"Error calculating cortical volumes: {str(e)}")
        return 0.0, None
