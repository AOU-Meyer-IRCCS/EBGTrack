from typing import Tuple, Union, Optional
import pyvista as pv
import numpy as np
from ...utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ...utils.exceptions import FeatureExtractionError, ValidationError
from .commons import HAS_CUPY, cp


def compute_curvature(
    pial_mesh: Union[str, pv.PolyData],
    white_mesh: Union[str, pv.PolyData],
    force_cpu: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Compute curvature for a given pial and white mesh.
    
    Args:
        pial_mesh: Pial surface mesh (path or PyVista mesh)
        white_mesh: White surface mesh (path or PyVista mesh)
        force_cpu: Force CPU computation even if GPU is available
        
    Returns:
        Tuple of (pial_curvature, white_curvature) where white_curvature is None if white_mesh is None
    """
    try:
        print_progress("Calculating curvature...")
        
        # Load meshes
        pial = pv.read(pial_mesh) if not isinstance(pial_mesh, pv.PolyData) else pial_mesh
        white = pv.read(white_mesh) if not isinstance(white_mesh, pv.PolyData) else white_mesh
        
        # Validate meshes
        if pial.n_points == 0 or pial.n_cells == 0:
            raise ValidationError("Pial mesh is empty or invalid")
        if white is not None and (white.n_points == 0 or white.n_cells == 0):
            raise ValidationError("White mesh is empty or invalid")
            
        # Ensure meshes have points and faces
        if not pial.points.size or not pial.faces.size:
            raise ValidationError("Pial mesh is missing points or faces")
        if white is not None and (not white.points.size or not white.faces.size):
            raise ValidationError("White mesh is missing points or faces")
        
        # Calculate curvature
        try:
            # Get curvature values
            pial_curvature = pial.curvature()
            if pial_curvature is None:
                raise FeatureExtractionError("curvature", "Failed to compute pial curvature")
                
            white_curvature = white.curvature() if white is not None else None
            if white is not None and white_curvature is None:
                raise FeatureExtractionError("curvature", "Failed to compute white curvature")
                
            # Convert to numpy arrays if needed
            if not isinstance(pial_curvature, np.ndarray):
                pial_curvature = np.array(pial_curvature)
            if white_curvature is not None and not isinstance(white_curvature, np.ndarray):
                white_curvature = np.array(white_curvature)
                
        except Exception as e:
            raise FeatureExtractionError("curvature", f"Error computing curvature: {str(e)}")
        
        # Convert to GPU if needed
        if HAS_CUPY and not force_cpu:
            pial_curvature = cp.asarray(pial_curvature)
            if white_curvature is not None:
                white_curvature = cp.asarray(white_curvature)
        
        print_success("Curvature calculation completed.")
        return pial_curvature, white_curvature
        
    except Exception as e:
        raise FeatureExtractionError("curvature", f"Error calculating curvature: {str(e)}")

