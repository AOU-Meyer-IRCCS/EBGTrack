from typing import Union, Dict, Optional, List
import numpy as np
import pyvista as pv
from ..base_extractor import BaseFeatureExtractor
from ...configs.configuration import get_config_value
from .metrics import (
    process_substructure,
    calculate_asymmetry_index
)

# Constants for structure names (only the ones actually used)
LEFT = "L"
RIGHT = "R"

# Define bilateral structures based on subcortical_features
subcortical_structures_config = get_config_value("subcortical_structures")
subcortical_structures_names = list(subcortical_structures_config.keys())
BILATERAL_STRUCTURES = [
    structure for structure in subcortical_structures_names
    if subcortical_structures_config[structure].get("bilateral", False)
]

# Define unique structures (not bilateral)
UNIQUE_STRUCTURES = [
    structure for structure in subcortical_structures_names
    if not subcortical_structures_config[structure].get("bilateral", False)
]

class SubcorticalFeatureExtractor(BaseFeatureExtractor):
    """Feature extractor for subcortical brain structures."""
    
    def __init__(self, config_section: str = "subcortical_features"):
        super().__init__(config_section)
    
    def _load_mesh(self, mesh_data: Union[pv.PolyData, str]) -> Optional[pv.PolyData]:
        """Load mesh from either a PolyData object or a file path."""
        if isinstance(mesh_data, pv.PolyData):
            return mesh_data
        elif isinstance(mesh_data, str):
            if self.check_file_exists(mesh_data):
                loaded_mesh = pv.read(mesh_data)
                if isinstance(loaded_mesh, pv.PolyData):
                    return loaded_mesh
                else:
                    self._log_error(f"File is not a PolyData mesh: {mesh_data}")
                    return None
            else:
                self._log_error(f"File not found: {mesh_data}")
                return None
        else:
            self._log_error(f"Invalid mesh data type: {type(mesh_data)}")
            return None

    def _process_structure(
        self,
        mesh_dict: Dict[str, Union[pv.PolyData, str]],
        structure_name: str,
        hemi: Optional[str] = None
    ) -> Optional[Dict[str, float]]:
        """Process a single structure and return its metrics."""
        key = f"{structure_name}_{hemi}" if hemi else structure_name
        if key not in mesh_dict:
            self._log_warning(f"Missing structure: {key}")
            return None

        mesh = self._load_mesh(mesh_dict[key])
        if mesh is None:
            return None

        # Get metrics configuration for this structure
        if structure_name not in subcortical_structures_names:
            self._log_warning(f"Structure {structure_name} not found in configuration")
            return None

        metrics_config = subcortical_structures_config[structure_name]

        # Process using the unified substructure processor
        return process_substructure(mesh, metrics_config)

    def _calculate_asymmetry(
        self,
        mesh_dict: Dict[str, Union[pv.PolyData, str]], 
        structure_name: str,
        volume_conversion: float = 1.0
    ) -> Optional[float]:
        """Calculate asymmetry index for bilateral structures."""
        # Check if asymmetry calculation is enabled in config
        if not subcortical_structures_config[structure_name].get("asymmetry", False):
            return None
            
        left_key = f"{structure_name}_{LEFT}"
        right_key = f"{structure_name}_{RIGHT}"
        
        if left_key not in mesh_dict or right_key not in mesh_dict:
            self._log_warning(f"Missing one or both {structure_name}")
            return None

        left_mesh = self._load_mesh(mesh_dict[left_key])
        right_mesh = self._load_mesh(mesh_dict[right_key])
        
        if left_mesh is None or right_mesh is None:
            return None

        left_volume = left_mesh.volume / volume_conversion
        right_volume = right_mesh.volume / volume_conversion
        
        return calculate_asymmetry_index(left_volume, right_volume)
    
    def extract_features(
        self,
        structures_vtk: Dict[str, Union[pv.PolyData, str]],
        output_dir: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Dict[str, float]]:
        """
        Extract subcortical features from a dictionary of VTK polydata or paths to VTK files.
        
        Args:
            structures_vtk: Dictionary of VTK polydata or paths to VTK files
            output_dir: Directory to save results
        
        Returns:
            Dict[str, Dict[str, float]]: Dictionary of features for each structure
        """
        # Initialize the logging system
        if output_dir:
            self._initialize_logger(output_dir, "subcortical")
        
        self._log_progress("Extracting subcortical features...")
        
        results = {}
        
        # Process bilateral structures
        for structure in BILATERAL_STRUCTURES:
            for hemi in [LEFT, RIGHT]:
                metrics = self._process_structure(structures_vtk, structure, hemi)
                if metrics:
                    results[f"{structure}_{hemi}"] = metrics
        
        # Process unique structures
        for structure in UNIQUE_STRUCTURES:
            metrics = self._process_structure(structures_vtk, structure)
            if metrics:
                results[structure] = metrics
        
        # Calculate asymmetry for bilateral structures that have asymmetry enabled
        for structure in BILATERAL_STRUCTURES:
            asymmetry = self._calculate_asymmetry(
                structures_vtk, 
                structure, 
                1000.0 if "ventricles" in structure else 1.0  # Convert to ml for ventricles
            )
            if asymmetry is not None:
                results[f'{structure}_asymmetry'] = {'asymmetry_index': asymmetry}
        
        if output_dir:
            self.make_output_dir(output_dir)
            output_name = self.get_output_path(output_dir, "subcortical_features.json")
            with open(output_name, 'w') as f:
                import json
                json.dump(results, f, indent=4)
            
            # Save HDF5 file
            self._log_progress("Saving HDF5 file...")
            hdf5_output_path = self.get_output_path(output_dir, "features_hdf5.ebgt.subcortical")
            from ...utils.hdf5_io import save_subcortical_features_hdf5
            save_subcortical_features_hdf5(hdf5_output_path, results)
            self._log_success(f"HDF5 saved to: {hdf5_output_path}")
            
            self._log_success("Subcortical feature extraction completed")
            
            # Finalize logging
            self.finalize_extraction(output_dir, "subcortical", {
                "output_file": output_name,
                "hdf5_output": hdf5_output_path,
                "total_structures": len(results),
                "structures": list(results.keys())
            }, success=True)
        else:
            self._log_success("Subcortical feature extraction completed")
                
        return results
    
def extract_subcortical_features(
    structures_vtk: Dict[str, Union[pv.PolyData, str]],
    output_dir: Optional[str] = None,
    **kwargs
) -> Dict[str, Dict[str, float]]:
    """
    Extract subcortical features from a dictionary of VTK polydata or paths to VTK files.
    
    Args:
        structures_vtk: Dictionary of VTK polydata or paths to VTK files
        output_dir: Directory to save results
    
    Returns:
        Dict[str, Dict[str, float]]: Dictionary of features for each structure
    """
    extractor = SubcorticalFeatureExtractor()
    return extractor.extract_features(structures_vtk, output_dir, **kwargs)
    
    