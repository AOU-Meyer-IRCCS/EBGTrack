"""
Base Feature Extractor
======================

Abstract base class for feature extraction modules.
Contains common functionality for loading, validating, and processing mesh data.
"""

import os
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any
import numpy as np
import pyvista as pv
from ..utils.exceptions import FeatureExtractionError, InvalidDataFormat, ValidationError

from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ..utils.ebgt_logging import get_log_manager
from ..utils.io import ensure_dir_exists
from ..configs.configuration import get_config_value, load_config


class BaseFeatureExtractor(ABC):
    """
    Abstract base class for feature extraction modules.
    
    This class provides common functionality for:
    - Loading and validating mesh data from files or PyVista objects
    - Handling configuration from config files
    - Managing output directories
    - Standardized error handling and progress reporting
    - Saving results to JSON files
    
    Subclasses should implement the `extract_features` method.
    """
    
    def __init__(self, config_section: Optional[str] = None, **kwargs):
        """
        Initialize the feature extractor.
        
        Args:
            config_section: Optional config section name (for subclass identification)
            **kwargs: Additional keyword arguments
        """
        self.config = load_config()
        self.config_section = config_section
        self.kwargs = kwargs
        self._logger = None
        self._log_name = None
    
    def _load_mesh(self, mesh_data: Union[pv.PolyData, str]) -> Optional[pv.PolyData]:
        """
        Load mesh from either a PolyData object or a file path.
        
        Args:
            mesh_data: Either a PyVista PolyData object or path to VTK/VTP file
            
        Returns:
            Loaded PolyData object or None if loading failed
        """
        if isinstance(mesh_data, pv.PolyData):
            return mesh_data
        elif isinstance(mesh_data, str):
            if os.path.exists(mesh_data):
                try:
                    loaded_mesh = pv.read(mesh_data)
                    if isinstance(loaded_mesh, pv.PolyData):
                        return loaded_mesh
                    else:
                        raise InvalidDataFormat(f"File is not a PolyData mesh: {mesh_data}")
                except Exception as e:
                    from ..utils.exceptions import ProcessingError
                    raise ProcessingError("load_mesh", f"Error loading mesh {mesh_data}: {str(e)}")
            else:
                from ..utils.exceptions import FileNotFound
                raise FileNotFound(str(mesh_data))
        else:
            raise InvalidDataFormat(f"Invalid mesh data type: {type(mesh_data)}")
    
    def _load_mesh_or_validate(self, mesh_data: Union[pv.PolyData, str], 
                               name: str = "mesh") -> Optional[pv.PolyData]:
        """
        Load or validate mesh data with descriptive naming.
        
        Args:
            mesh_data: Either a PyVista PolyData object or path to VTK/VTP file
            name: Human-readable name for the mesh (for error messages)
            
        Returns:
            Loaded/validated PolyData object or None if validation failed
        """
        mesh = self._load_mesh(mesh_data)
        if mesh is None:
            from ..utils.exceptions import ProcessingError
            raise ProcessingError("load_mesh", f"Failed to load {name}")
        
        # Additional validation can be added here
        if not hasattr(mesh, 'points') or len(mesh.points) == 0:
            raise ValidationError(f"{name} has no points")
            
        return mesh
    
    def _ensure_output_dir(self, output_dir: Optional[str]) -> Optional[str]:
        """
        Ensure output directory exists.
        
        Args:
            output_dir: Path to output directory (or None)
            
        Returns:
            output_dir if valid, None otherwise
        """
        if output_dir is None:
            return None
            
        try:
            ensure_dir_exists(output_dir)
            return output_dir
        except Exception as e:
            from ..utils.exceptions import ProcessingError
            raise ProcessingError("create_output_dir", f"Error creating output directory {output_dir}: {str(e)}")
    
    def _save_results_to_json(self, results: Dict[str, Any], 
                             output_dir: str, 
                             filename: str = "features.json") -> bool:
        """
        Save results dictionary to JSON file.
        
        Args:
            results: Dictionary of results to save
            output_dir: Directory where to save the file
            filename: Name of the output file
            
        Returns:
            True if saved successfully, False otherwise
        """
        if not output_dir:
            return False
            
        output_path = os.path.join(output_dir, filename)
        try:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=4, default=self._json_serializer)
            print_file(f"Results saved to: {output_path}")
            return True
        except Exception as e:
            print_error(f"Error saving results to {output_path}: {str(e)}")
            return False
    
    def _json_serializer(self, obj):
        """
        Custom JSON serializer to handle NumPy types and other non-serializable objects.
        
        Args:
            obj: Object to serialize
            
        Returns:
            Serializable version of the object
        """
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, '__dict__'):
            return obj.__dict__
        else:
            raise InvalidDataFormat(f"Object of type {type(obj)} is not JSON serializable")
    
    def _to_numpy(self, array) -> np.ndarray:
        """
        Safely convert CuPy array to NumPy array if necessary.
        
        Args:
            array: Input array (either CuPy or NumPy)
            
        Returns:
            NumPy array
        """
        # Import here to avoid dependency if not needed
        try:
            import cupy as cp
            if isinstance(array, cp.ndarray):
                return cp.asnumpy(array)
        except ImportError:
            cp = np  #
            pass
        return array
    
    def load_config(self) -> Dict[str, Any]:
        """
        Load configuration using the configuration module.
        
        Returns:
            Configuration dictionary
        """
        return load_config()
    
    def print_progress(self, message: str):
        """Print progress message."""
        print_progress(message)
    
    def print_error(self, message: str):
        """Print error message."""
        print_error(message)
    
    def print_warning(self, message: str):
        """Print warning message."""
        print_warning(message)
    
    def print_success(self, message: str):
        """Print success message."""
        print_success(message)
    
    def print_file(self, message: str):
        """Print file-related message."""
        print_file(message)
    
    def make_output_dir(self, output_dir: str) -> Optional[str]:
        """Ensure output directory exists."""
        return self._ensure_output_dir(output_dir)
    
    def check_file_exists(self, filepath: str) -> bool:
        """Check if a file exists."""
        return os.path.exists(filepath)
    
    def get_output_path(self, output_dir: str, filename: str) -> str:
        """Get full output path by joining directory and filename."""
        return os.path.join(output_dir, filename)
    
    def _initialize_logger(self, output_dir: str, feature_type: str):
        """
        Initialize the structured logger for this feature extraction.
        
        Args:
            output_dir: Directory where logs will be stored
            feature_type: Type of features being extracted
        """
        if self._logger is None:
            self._logger = get_log_manager(output_dir)
            self._log_name = f"{feature_type}_feature_extraction"
            
            self._logger.create_log(
                self._log_name, 
                "features", 
                f"Extraction of {feature_type} features from mesh data",
                metadata={
                    "extractor_class": self.__class__.__name__,
                    "feature_type": feature_type,
                    "config_keys": list(self.config.keys()) if self.config else [],
                    "kwargs": self.kwargs
                }
            )
    
    def _log_progress(self, message: str):
        """
        Log progress message with standardized formatting.
        
        Args:
            message: Message to log
        """
        print_progress(message)
        if self._logger and self._log_name:
            self._logger.log_message(self._log_name, message)
    
    def _log_error(self, message: str):
        """
        Log error message with standardized formatting.
        
        Args:
            message: Error message to log
        """
        print_error(message)
        if self._logger and self._log_name:
            self._logger.log_message(self._log_name, message, level="error")
    
    def _log_warning(self, message: str):
        """
        Log warning message with standardized formatting.
        
        Args:
            message: Warning message to log
        """
        print_warning(message)
        if self._logger and self._log_name:
            self._logger.log_message(self._log_name, message, level="warning")
    
    def _log_success(self, message: str):
        """
        Log success message with standardized formatting.
        
        Args:
            message: Success message to log
        """
        print_success(message)
        if self._logger and self._log_name:
            self._logger.log_message(self._log_name, message, level="success")
    
    def _log_mesh_info(self, mesh: pv.PolyData, name: str):
        """
        Log information about a loaded mesh.
        
        Args:
            mesh: The mesh to log info about
            name: Name/identifier for the mesh
        """
        if self._logger and self._log_name:
            mesh_info = {
                "name": name,
                "points": len(mesh.points),
                "cells": mesh.n_cells,
                "bounds": list(mesh.bounds) if hasattr(mesh, 'bounds') else None
            }
            
            if hasattr(mesh, 'point_data') and mesh.point_data:
                mesh_info["point_data_keys"] = list(mesh.point_data.keys())
            
            if hasattr(mesh, 'cell_data') and mesh.cell_data:
                mesh_info["cell_data_keys"] = list(mesh.cell_data.keys())
            
            self._logger.update_metadata(self._log_name, {f"mesh_{name}": mesh_info})
            self._log_progress(f"Mesh '{name}' loaded: {mesh_info['points']} points, {mesh_info['cells']} cells")
    
    def _log_extraction_result(self, feature_name: str, output_dir: str, 
                              extraction_time: float = None, result_count: int = None,
                              additional_metadata: Dict = None):
        """
        Log information about completed feature extraction.
        
        Args:
            feature_name: Name of the extracted feature
            output_dir: Directory where results were saved
            extraction_time: Time taken for extraction (seconds)
            result_count: Number of results/features extracted
            additional_metadata: Additional metadata to include
        """
        if self._logger and self._log_name:
            result_info = {
                "feature_name": feature_name,
                "output_dir": output_dir,
                "extraction_time_seconds": extraction_time
            }
            
            if result_count is not None:
                result_info["result_count"] = result_count
                
            if additional_metadata:
                result_info.update(additional_metadata)
            
            self._logger.update_metadata(self._log_name, {f"result_{feature_name}": result_info})
    
    @abstractmethod
    def extract_features(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Extract features from input data.
        
        This method must be implemented by subclasses.
        
        Returns:
            Dictionary containing extracted features
        """
        pass
    
    def finalize_extraction(self, output_dir: str, feature_type: str, 
                           results: Dict[str, Any], success: bool = True,
                           error_message: str = None):
        """
        Finalize the feature extraction process, saving logs and final results.
        
        Args:
            output_dir: Directory where results were saved
            feature_type: Type of features that were extracted
            results: Dictionary of extraction results
            success: Whether extraction was successful
            error_message: Error message if extraction failed
        """
        if self._logger and self._log_name:
            # Finalize the log
            self._logger.finalize_log(
                self._log_name, 
                success, 
                {
                    "feature_type": feature_type,
                    "result_keys": list(results.keys()) if isinstance(results, dict) else None,
                    "error_message": error_message
                }
            )
            
            # Reset logger to None to prevent accidental usage
            self._logger = None
            self._log_name = None