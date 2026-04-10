"""
Cortical feature extraction module.
Extracts and saves cortical features (thickness, curvature, etc.) for both pial and white matter surfaces.
"""

from typing import Dict, List, Optional, Union, Tuple
import os
import json
import pyvista as pv
import numpy as np
from .commons import HAS_CUPY, cp
from .surface import compute_surface_area
from .lgi import compute_lgi
from .lct import compute_lct
from .curvature import compute_curvature
from .sulcal import compute_sulcal_depth
from .volume import compute_cortical_volume
from .commons import smooth_scalar_field
from ...features.base_extractor import BaseFeatureExtractor

class CorticalFeatureExtractor(BaseFeatureExtractor):
    """Feature extractor for cortical brain structures."""
    
    def __init__(self, config_section: str = "cortical_features"):
        super().__init__(config_section)
    
    def _match_metrics(self, metrics: List[str]) -> Dict[str, callable]:
        """
        Try to match metrics to available functions.
        Returns a dict of metrics that are supported with their corresponding functions.
        """
        alias_dict = {
            "thickness": ["thickness", "lct"],
            "curvature": ["curvature", "gaussian_curvature", "mean_curvature", "principal_curvature", "min_curvature", "max_curvature"],
            "area": ["area", "surface_area","sa"],
            "volume": ["volume", "surface_volume","sv"],
            "lgi": ["lgi", "gi", "local_gyrification_index","gyrification_index"],
            "sulcal_depth": ["sulcal_depth", "sulcal","sul","depth"]
        }
        
        metrics_fn = {
            "thickness": compute_lct,
            "curvature": compute_curvature,
            "area": compute_surface_area,
            "volume": compute_cortical_volume,
            "lgi": compute_lgi,
            "sulcal_depth": compute_sulcal_depth
        }
        
        metrics_to_run = {}
        for metric in metrics:
            for key, value in alias_dict.items():
                if metric in value and key in metrics_fn:
                    metrics_to_run[key] = metrics_fn[key]
                    break
        return metrics_to_run
    
    def _to_numpy(self, array):
        """Convert CuPy array to NumPy if necessary."""
        if HAS_CUPY and isinstance(array, cp.ndarray):
            return cp.asnumpy(array)
        return array
    
    def extract_features(self, pial_surface_L: str, pial_surface_R: str, white_surface_L: str, white_surface_R: str, 
                output_dir: str, metrics: Optional[List[str]] = None, force_cpu: bool = False, **kwargs) -> list:
        """Extract cortical features from brain surfaces."""
        # Initialize the logging system
        self._initialize_logger(output_dir, "cortical")
        
        self._log_progress("Extracting cortical features for fetal brain")
        
        # Load configuration
        config = self.load_config()
        cortical_config = config["cortical_features"]
        
        # Update logger with configuration info
        self._logger.update_metadata(self._log_name, {
            "surface_files": {
                "pial_surface_L": pial_surface_L,
                "pial_surface_R": pial_surface_R,
                "white_surface_L": white_surface_L,
                "white_surface_R": white_surface_R
            },
            "force_cpu": force_cpu,
            "metrics_requested": metrics if metrics else list(cortical_config["metrics"].keys())
        })
        
        # Use default metrics if none provided
        if metrics is None:
            metrics = cortical_config["metrics"].keys()
        
        # Create output directory if it doesn't exist
        self.make_output_dir(output_dir)
        
        metrics_fn = {
            "thickness": compute_lct,
            "curvature": compute_curvature,
            "area": compute_surface_area,
            "volume": compute_cortical_volume,
            "lgi": compute_lgi,
            "sulcal_depth": compute_sulcal_depth
        }
        metrics_args = {
            "lgi": {
                "radius": cortical_config["geodesic_radius"],
                "lgi_smoothing_iterations": cortical_config["lgi_smoothing_iterations"],
                "lgi_smoothing_lambda": cortical_config["lgi_smoothing_lambda"]
            },
            "sulcal_depth": {
                "use_convex_hull": cortical_config["sulcal_use_convex_hull"]
            }
        }
        metrics_to_run = self._match_metrics(metrics)
        
        try:
            white_L, pial_L = pv.read(white_surface_L), pv.read(pial_surface_L)
            white_R, pial_R = pv.read(white_surface_R), pv.read(pial_surface_R)
        except Exception as e:
            self._log_error(f"Error loading surface files: {str(e)}")
            self.finalize_extraction(output_dir, "cortical", None, success=False, error_message=str(e))
            return False
        
        from ...structures import CorticalStructure, Hemisphere
        
        output_paths = {
            f"{CorticalStructure.WHITE.value}_{Hemisphere.LEFT.value}": os.path.join(output_dir, f"{CorticalStructure.WHITE.value}_{Hemisphere.LEFT.value}.vtk"),
            f"{CorticalStructure.PIAL.value}_{Hemisphere.LEFT.value}": os.path.join(output_dir, f"{CorticalStructure.PIAL.value}_{Hemisphere.LEFT.value}.vtk"),
            f"{CorticalStructure.WHITE.value}_{Hemisphere.RIGHT.value}": os.path.join(output_dir, f"{CorticalStructure.WHITE.value}_{Hemisphere.RIGHT.value}.vtk"),
            f"{CorticalStructure.PIAL.value}_{Hemisphere.RIGHT.value}": os.path.join(output_dir, f"{CorticalStructure.PIAL.value}_{Hemisphere.RIGHT.value}.vtk")
        }
        
        stats_results = []
        for metric, fn in metrics_to_run.items():
            try:
                if metric == "volume":
                    continue
                self._log_progress(f"Running {metric}...")
                self._log_progress(f"   extracting left hemisphere...")
                out_L_pial, out_L_white = fn(pial_L, white_L, **metrics_args.get(metric, {}), force_cpu=force_cpu)
                self._log_progress(f"   extracting right hemisphere...")
                out_R_pial, out_R_white = fn(pial_R, white_R, **metrics_args.get(metric, {}), force_cpu=force_cpu)
                
                # Key names using enums
                pial_l_key = f"{CorticalStructure.PIAL.value}_{Hemisphere.LEFT.value}"
                pial_r_key = f"{CorticalStructure.PIAL.value}_{Hemisphere.RIGHT.value}"
                white_l_key = f"{CorticalStructure.WHITE.value}_{Hemisphere.LEFT.value}"
                white_r_key = f"{CorticalStructure.WHITE.value}_{Hemisphere.RIGHT.value}"
                
                # Only add metrics if they are not empty
                if out_L_pial is not None and out_L_pial.size > 0:
                    arr = self._to_numpy(out_L_pial)
                    pial_L[metric] = arr
                    stats_results.append({
                        "surface": pial_l_key,
                        "surface_path": output_paths[pial_l_key],
                        "feature": metric,
                        "mean": float(np.nanmean(arr)),
                        "std": float(np.nanstd(arr)),
                        "nancount": int(np.isnan(arr).sum())
                    })
                if out_R_pial is not None and out_R_pial.size > 0:
                    arr = self._to_numpy(out_R_pial)
                    pial_R[metric] = arr
                    stats_results.append({
                        "surface": pial_r_key,
                        "surface_path": output_paths[pial_r_key],
                        "feature": metric,
                        "mean": float(np.nanmean(arr)),
                        "std": float(np.nanstd(arr)),
                        "nancount": int(np.isnan(arr).sum())
                    })
                if out_L_white is not None and out_L_white.size > 0:
                    arr = self._to_numpy(out_L_white)
                    white_L[metric] = arr
                    stats_results.append({
                        "surface": white_l_key,
                        "surface_path": output_paths[white_l_key],
                        "feature": metric,
                        "mean": float(np.nanmean(arr)),
                        "std": float(np.nanstd(arr)),
                        "nancount": int(np.isnan(arr).sum())
                    })
                if out_R_white is not None and out_R_white.size > 0:
                    arr = self._to_numpy(out_R_white)
                    white_R[metric] = arr
                    stats_results.append({
                        "surface": white_r_key,
                        "surface_path": output_paths[white_r_key],
                        "feature": metric,
                        "mean": float(np.nanmean(arr)),
                        "std": float(np.nanstd(arr)),
                        "nancount": int(np.isnan(arr).sum())
                    })
            except Exception as e:
                self._log_error(f"Error calculating {metric}: {str(e)}")
                continue
        
        if "volume" in metrics:
            try:
                self._log_progress("Running volume...")
                # Get thickness and area values using proper PyVista point data access
                thickness_L = pial_L.point_data.get("thickness") if "thickness" in pial_L.point_data else None
                area_L = pial_L.point_data.get("area") if "area" in pial_L.point_data else None
                thickness_R = pial_R.point_data.get("thickness") if "thickness" in pial_R.point_data else None
                area_R = pial_R.point_data.get("area") if "area" in pial_R.point_data else None
                
                self._log_progress(f"   extracting left hemisphere...")
                out_L_pial, out_L_white = compute_cortical_volume(
                    pial_L, white_L,
                    thickness_field=thickness_L,
                    surface_area_field=area_L,
                    force_cpu=force_cpu
                )
                self._log_progress(f"   extracting right hemisphere...")
                out_R_pial, out_R_white = compute_cortical_volume(
                    pial_R, white_R,
                    thickness_field=thickness_R,
                    surface_area_field=area_R,
                    force_cpu=force_cpu
                )
                
                pial_l_key = f"{CorticalStructure.PIAL.value}_{Hemisphere.LEFT.value}"
                pial_r_key = f"{CorticalStructure.PIAL.value}_{Hemisphere.RIGHT.value}"
                
                if out_L_pial is not None and out_L_pial.size > 0:
                    arr = self._to_numpy(out_L_pial)
                    pial_L.point_data["volume"] = arr
                    stats_results.append({
                        "surface": pial_l_key,
                        "surface_path": output_paths[pial_l_key],
                        "feature": "volume",
                        "mean": float(np.nanmean(arr)),
                        "std": float(np.nanstd(arr)),
                        "nancount": int(np.isnan(arr).sum())
                    })
                if out_R_pial is not None and out_R_pial.size > 0:
                    arr = self._to_numpy(out_R_pial)
                    pial_R.point_data["volume"] = arr
                    stats_results.append({
                        "surface": pial_r_key,
                        "surface_path": output_paths[pial_r_key],
                        "feature": "volume",
                        "mean": float(np.nanmean(arr)),
                        "std": float(np.nanstd(arr)),
                        "nancount": int(np.isnan(arr).sum())
                    })
            except Exception as e:
                self._log_error(f"Error calculating volume: {str(e)}")
        
        # Smooth metrics
        for metric in cortical_config["smooth_metrics"]:
            if metric in pial_L.point_data:
                pial_L.point_data[metric] = smooth_scalar_field(
                    pial_L, metric,
                    n_iter=cortical_config["smoothing_iterations"],
                    lam=cortical_config["smoothing_lambda"]
                )
            if metric in pial_R.point_data:
                pial_R.point_data[metric] = smooth_scalar_field(
                    pial_R, metric,
                    n_iter=cortical_config["smoothing_iterations"],
                    lam=cortical_config["smoothing_lambda"]
                )
            if metric in white_L.point_data:
                white_L.point_data[metric] = smooth_scalar_field(
                    white_L, metric,
                    n_iter=cortical_config["smoothing_iterations"],
                    lam=cortical_config["smoothing_lambda"]
                )
            if metric in white_R.point_data:
                white_R.point_data[metric] = smooth_scalar_field(
                    white_R, metric,
                    n_iter=cortical_config["smoothing_iterations"],
                    lam=cortical_config["smoothing_lambda"]
                )
        
        try:
            self._log_progress("Saving output surfaces...")
            white_l_key = f"{CorticalStructure.WHITE.value}_{Hemisphere.LEFT.value}"
            pial_l_key = f"{CorticalStructure.PIAL.value}_{Hemisphere.LEFT.value}"
            white_r_key = f"{CorticalStructure.WHITE.value}_{Hemisphere.RIGHT.value}"
            pial_r_key = f"{CorticalStructure.PIAL.value}_{Hemisphere.RIGHT.value}"
            
            white_L.save(output_paths[white_l_key])
            pial_L.save(output_paths[pial_l_key])
            white_R.save(output_paths[white_r_key])
            pial_R.save(output_paths[pial_r_key])
            
            self._log_progress("Saving statistical results...")
            # Save stats results to JSON file
            if output_dir:
                stats_output_path = os.path.join(output_dir, "cortical_features_stats.json")
                with open(stats_output_path, 'w') as f:
                    json.dump(stats_results, f, indent=4)
                self._log_success(f"Stats saved to: {stats_output_path}")
                
                # Save HDF5 file with mesh and features
                self._log_progress("Saving HDF5 file...")
                hdf5_output_path = os.path.join(output_dir, "features_hdf5.ebgt.cortical")
                
                # Prepare meshes dictionary
                meshes = {
                    white_l_key: white_L,
                    pial_l_key: pial_L,
                    white_r_key: white_R,
                    pial_r_key: pial_R
                }
                
                # Prepare features dictionary
                features_dict = {}
                for surface_key, mesh in meshes.items():
                    features_dict[surface_key] = {}
                    for metric in metrics_to_run.keys():
                        if metric in mesh.point_data:
                            features_dict[surface_key][metric] = self._to_numpy(mesh.point_data[metric])
                    # Also include volume if present
                    if "volume" in mesh.point_data:
                        features_dict[surface_key]["volume"] = self._to_numpy(mesh.point_data["volume"])
                
                from ...utils.hdf5_io import save_cortical_features_hdf5
                save_cortical_features_hdf5(hdf5_output_path, meshes, features_dict)
                self._log_success(f"HDF5 saved to: {hdf5_output_path}")
                
                # Update log with final results
                self._logger.update_metadata(self._log_name, {
                    "stats_output_path": stats_output_path,
                    "hdf5_output_path": hdf5_output_path,
                    "surfaces_saved": list(output_paths.values()),
                    "total_features_extracted": len(stats_results)
                })
            
            # Finalize logging
            self.finalize_extraction(output_dir, "cortical", {
                "stats_output": stats_output_path if output_dir else None,
                "hdf5_output": hdf5_output_path if output_dir else None,
                "total_results": len(stats_results),
                "surfaces_processed": 4
            }, success=True)
            
        except Exception as e:
            self._log_error(f"Error saving output files: {str(e)}")
            self.finalize_extraction(output_dir, "cortical", None, success=False, error_message=str(e))
            return False
        
        return stats_results

def extract_cortical_features(
    pial_surface_L: str,
    pial_surface_R: str,
    white_surface_L: str,
    white_surface_R: str,
    output_dir: str,
    metrics: Optional[List[str]] = None,
    force_cpu: bool = False,
    **kwargs
) -> list:
    """
    Extract cortical features from fetal brain surfaces.
    
    Args:
        pial_surface_L: Path to left pial surface (VTK)
        pial_surface_R: Path to right pial surface (VTK)
        white_surface_L: Path to left white surface (VTK)
        white_surface_R: Path to right white surface (VTK)
        output_dir: Directory to save results
        metrics: List of metrics to calculate (if None, uses default from config)
        force_cpu: Force CPU computation even if GPU is available
        **kwargs: Additional arguments
        
    Returns:
        A list of dictionaries with feature statistics and output paths.
    """
    extractor = CorticalFeatureExtractor()
    return extractor.extract_features(pial_surface_L, pial_surface_R, white_surface_L, white_surface_R, output_dir, metrics, force_cpu, **kwargs)
