"""
HDF5 I/O utilities for brain feature storage.

This module provides utilities for reading and writing brain features (cortical and subcortical)
to HDF5 files following the ebgt format specifications.

File Format Specifications:
---------------------------

ebgt.cortical (per subject):
    /pial/L/mesh/vertices
    /pial/L/mesh/faces
    /pial/L/features/{feature_name}
    /pial/R/mesh/vertices
    /pial/R/mesh/faces
    /pial/R/features/{feature_name}
    /white/L/mesh/vertices
    /white/L/mesh/faces
    /white/L/features/{feature_name}
    /white/R/mesh/vertices
    /white/R/mesh/faces
    /white/R/features/{feature_name}

ebgt.subcortical (per subject):
    /{structure_name}/features/{feature_name}

ebgt.cortical.cohort (cohort; default filename: <cohort>.features_hdf5.ebgt.cortical):
    /{scan_id}/subject_id (attribute)
    /{scan_id}/pial/L/mesh/vertices
    /{scan_id}/pial/L/mesh/faces
    /{scan_id}/pial/L/features/{feature_name}
    ... (same structure as per-subject, nested under scan_id)

ebgt.subcortical.cohort (cohort; default filename: <cohort>.features_hdf5.ebgt.subcortical):
    /{scan_id}/subject_id (attribute)
    /{scan_id}/{structure_name}/features/{feature_name}
"""

import h5py
import numpy as np
import pyvista as pv
from typing import Dict, Any, Optional, List, Tuple
from ..structures import CorticalStructure, Hemisphere


def save_cortical_features_hdf5(
    output_path: str,
    meshes: Dict[str, pv.PolyData],
    features: Dict[str, Dict[str, np.ndarray]],
) -> None:
    """
    Save cortical features to HDF5 file in ebgt.cortical format.
    
    Args:
        output_path: Path to output HDF5 file
        meshes: Dictionary mapping surface names to PyVista meshes
                Keys should be like "pial_L", "pial_R", "white_L", "white_R"
        features: Dictionary mapping surface names to feature dictionaries
                  e.g., {"pial_L": {"thickness": array, "curvature": array}, ...}
    """
    try:
        with h5py.File(output_path, 'w') as f:
            for surface_key, mesh in meshes.items():
                # Parse surface key (e.g., "pial_L" -> structure="pial", hemisphere="L")
                parts = surface_key.split('_')
                if len(parts) != 2:
                    continue
                structure, hemisphere = parts
                
                # Create group path
                base_path = f"/{structure}/{hemisphere}"
                
                # Save mesh data
                vertices = np.array(mesh.points)
                
                # PyVista face format: [n_points, p1, p2, ..., pn, n_points, p1, p2, ...]
                # where n_points is the number of vertices in each face, followed by vertex indices.
                # We store this format directly to preserve all face types (triangles, quads, etc.)
                faces_array = np.array(mesh.faces)
                if len(faces_array) == 0:
                    raise ValueError(f"Mesh {surface_key} has no faces")
                
                # Validate face array format by checking it can be parsed
                i = 0
                while i < len(faces_array):
                    n_verts = faces_array[i]
                    if i + n_verts + 1 > len(faces_array):
                        raise ValueError(f"Invalid face data in mesh {surface_key}: incomplete face at index {i}")
                    i += n_verts + 1
                
                f.create_dataset(f"{base_path}/mesh/vertices", data=vertices, compression="gzip")
                f.create_dataset(f"{base_path}/mesh/faces", data=faces_array, compression="gzip")
                
                # Save features for this surface
                if surface_key in features:
                    for feature_name, feature_data in features[surface_key].items():
                        f.create_dataset(
                            f"{base_path}/features/{feature_name}",
                            data=feature_data,
                            compression="gzip"
                        )
    except OSError as e:
        raise IOError(f"Failed to write HDF5 file {output_path}: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error saving cortical features to HDF5: {str(e)}")


def load_cortical_features_hdf5(
    input_path: str,
    structure: Optional[str] = None,
    hemisphere: Optional[str] = None,
    feature: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load cortical features from HDF5 file in ebgt.cortical format.
    
    Args:
        input_path: Path to input HDF5 file
        structure: Optional structure filter (e.g., "pial", "white")
        hemisphere: Optional hemisphere filter (e.g., "L", "R")
        feature: Optional feature filter (e.g., "thickness")
    
    Returns:
        Dictionary with structure like:
        {
            "pial_L": {
                "vertices": array,
                "faces": array,
                "features": {"thickness": array, ...}
            },
            ...
        }
    """
    result = {}
    
    try:
        with h5py.File(input_path, 'r') as f:
            # Iterate through structures
            for struct in f.keys():
                if structure and struct != structure:
                    continue
                    
                for hemi in f[struct].keys():
                    if hemisphere and hemi != hemisphere:
                        continue
                    
                    surface_key = f"{struct}_{hemi}"
                    result[surface_key] = {
                        "vertices": np.array(f[f"{struct}/{hemi}/mesh/vertices"]),
                        "faces": np.array(f[f"{struct}/{hemi}/mesh/faces"]),
                        "features": {}
                    }
                    
                    # Load features
                    if "features" in f[f"{struct}/{hemi}"]:
                        for feat_name in f[f"{struct}/{hemi}/features"].keys():
                            if feature and feat_name != feature:
                                continue
                            result[surface_key]["features"][feat_name] = np.array(
                                f[f"{struct}/{hemi}/features/{feat_name}"]
                            )
    except OSError as e:
        raise IOError(f"Failed to read HDF5 file {input_path}: {str(e)}")
    except KeyError as e:
        raise ValueError(f"Invalid HDF5 structure in {input_path}: missing key {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error loading cortical features from HDF5: {str(e)}")
    
    return result


def save_subcortical_features_hdf5(
    output_path: str,
    features: Dict[str, Dict[str, float]]
) -> None:
    """
    Save subcortical features to HDF5 file in ebgt.subcortical format.
    
    Args:
        output_path: Path to output HDF5 file
        features: Dictionary mapping structure names to feature dictionaries
                  e.g., {"thalamus_L": {"volume": 1234.5, "surface_area": 567.8}, ...}
    """
    try:
        with h5py.File(output_path, 'w') as f:
            for structure_name, feature_dict in features.items():
                base_path = f"/{structure_name}/features"
                for feature_name, feature_value in feature_dict.items():
                    f.create_dataset(f"{base_path}/{feature_name}", data=feature_value)
    except OSError as e:
        raise IOError(f"Failed to write HDF5 file {output_path}: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error saving subcortical features to HDF5: {str(e)}")


def load_subcortical_features_hdf5(
    input_path: str,
    structure: Optional[str] = None,
    feature: Optional[str] = None
) -> Dict[str, Dict[str, float]]:
    """
    Load subcortical features from HDF5 file in ebgt.subcortical format.
    
    Args:
        input_path: Path to input HDF5 file
        structure: Optional structure filter
        feature: Optional feature filter
    
    Returns:
        Dictionary mapping structure names to feature dictionaries
    """
    result = {}
    
    try:
        with h5py.File(input_path, 'r') as f:
            for struct_name in f.keys():
                if structure and struct_name != structure:
                    continue
                
                result[struct_name] = {}
                if "features" in f[struct_name]:
                    for feat_name in f[struct_name]["features"].keys():
                        if feature and feat_name != feature:
                            continue
                        result[struct_name][feat_name] = float(f[struct_name]["features"][feat_name][()])
    except OSError as e:
        raise IOError(f"Failed to read HDF5 file {input_path}: {str(e)}")
    except KeyError as e:
        raise ValueError(f"Invalid HDF5 structure in {input_path}: missing key {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error loading subcortical features from HDF5: {str(e)}")
    
    return result


def save_cortical_cohort_hdf5(
    output_path: str,
    cohort_data: Dict[str, Dict[str, Any]]
) -> None:
    """
    Save cohort cortical features to HDF5 file in ebgt.cortical.cohort format.
    
    Note: By convention, EBGTrack saves this as <cohort>.features_hdf5.ebgt.cortical.
    
    Args:
        output_path: Path to output HDF5 file
        cohort_data: Dictionary mapping scan_id to data:
            {
                "scan_001": {
                    "subject_id": "subj_001",
                    "meshes": {"pial_L": mesh, ...},
                    "features": {"pial_L": {"thickness": array, ...}, ...}
                },
                ...
            }
    """
    try:
        with h5py.File(output_path, 'w') as f:
            for scan_id, scan_data in cohort_data.items():
                # Store subject_id as attribute
                scan_group = f.create_group(scan_id)
                scan_group.attrs["subject_id"] = scan_data["subject_id"]
                
                # Store mesh and feature data
                meshes = scan_data["meshes"]
                features = scan_data["features"]
                
                for surface_key, mesh in meshes.items():
                    parts = surface_key.split('_')
                    if len(parts) != 2:
                        continue
                    structure, hemisphere = parts
                    
                    base_path = f"{scan_id}/{structure}/{hemisphere}"
                    
                    vertices = np.array(mesh.points)
                    # PyVista face format: [n_points, p1, p2, ..., pn, n_points, p1, p2, ...]
                    # where n_points is the number of vertices in each face, followed by vertex indices
                    faces = np.array(mesh.faces)
                    
                    f.create_dataset(f"{base_path}/mesh/vertices", data=vertices, compression="gzip")
                    f.create_dataset(f"{base_path}/mesh/faces", data=faces, compression="gzip")
                    
                    if surface_key in features:
                        for feature_name, feature_data in features[surface_key].items():
                            f.create_dataset(
                                f"{base_path}/features/{feature_name}",
                                data=feature_data,
                                compression="gzip"
                            )
    except OSError as e:
        raise IOError(f"Failed to write HDF5 file {output_path}: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error saving cohort cortical features to HDF5: {str(e)}")


def save_subcortical_cohort_hdf5(
    output_path: str,
    cohort_data: Dict[str, Dict[str, Any]]
) -> None:
    """
    Save cohort subcortical features to HDF5 file in ebgt.subcortical.cohort format.
    
    Note: By convention, EBGTrack saves this as <cohort>.features_hdf5.ebgt.subcortical.
    
    Args:
        output_path: Path to output HDF5 file
        cohort_data: Dictionary mapping scan_id to data:
            {
                "scan_001": {
                    "subject_id": "subj_001",
                    "features": {"thalamus_L": {"volume": 1234.5, ...}, ...}
                },
                ...
            }
    """
    try:
        with h5py.File(output_path, 'w') as f:
            for scan_id, scan_data in cohort_data.items():
                scan_group = f.create_group(scan_id)
                scan_group.attrs["subject_id"] = scan_data["subject_id"]
                
                features = scan_data["features"]
                for structure_name, feature_dict in features.items():
                    base_path = f"{scan_id}/{structure_name}/features"
                    for feature_name, feature_value in feature_dict.items():
                        f.create_dataset(f"{base_path}/{feature_name}", data=feature_value)
    except OSError as e:
        raise IOError(f"Failed to write HDF5 file {output_path}: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error saving cohort subcortical features to HDF5: {str(e)}")


def load_cortical_cohort_hdf5(input_path: str) -> Dict[str, Dict[str, Any]]:
    """
    Load cohort cortical features from HDF5 file.
    
    Args:
        input_path: Path to input HDF5 file
    
    Returns:
        Dictionary mapping scan_id to scan data
    """
    result = {}
    
    try:
        with h5py.File(input_path, 'r') as f:
            for scan_id in f.keys():
                scan_group = f[scan_id]
                result[scan_id] = {
                    "subject_id": scan_group.attrs["subject_id"],
                    "meshes": {},
                    "features": {}
                }
                
                # Load structures
                for struct in scan_group.keys():
                    for hemi in scan_group[struct].keys():
                        surface_key = f"{struct}_{hemi}"
                        
                        result[scan_id]["meshes"][surface_key] = {
                            "vertices": np.array(scan_group[f"{struct}/{hemi}/mesh/vertices"]),
                            "faces": np.array(scan_group[f"{struct}/{hemi}/mesh/faces"])
                        }
                        
                        result[scan_id]["features"][surface_key] = {}
                        if "features" in scan_group[f"{struct}/{hemi}"]:
                            for feat_name in scan_group[f"{struct}/{hemi}/features"].keys():
                                result[scan_id]["features"][surface_key][feat_name] = np.array(
                                    scan_group[f"{struct}/{hemi}/features/{feat_name}"]
                                )
    except OSError as e:
        raise IOError(f"Failed to read HDF5 file {input_path}: {str(e)}")
    except KeyError as e:
        raise ValueError(f"Invalid HDF5 structure in {input_path}: missing key {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error loading cohort cortical features from HDF5: {str(e)}")
    
    return result


def load_subcortical_cohort_hdf5(input_path: str) -> Dict[str, Dict[str, Any]]:
    """
    Load cohort subcortical features from HDF5 file.
    
    Args:
        input_path: Path to input HDF5 file
    
    Returns:
        Dictionary mapping scan_id to scan data
    """
    result = {}
    
    try:
        with h5py.File(input_path, 'r') as f:
            for scan_id in f.keys():
                scan_group = f[scan_id]
                result[scan_id] = {
                    "subject_id": scan_group.attrs["subject_id"],
                    "features": {}
                }
                
                for struct_name in scan_group.keys():
                    result[scan_id]["features"][struct_name] = {}
                    if "features" in scan_group[struct_name]:
                        for feat_name in scan_group[struct_name]["features"].keys():
                            result[scan_id]["features"][struct_name][feat_name] = float(
                                scan_group[struct_name]["features"][feat_name][()]
                            )
    except OSError as e:
        raise IOError(f"Failed to read HDF5 file {input_path}: {str(e)}")
    except KeyError as e:
        raise ValueError(f"Invalid HDF5 structure in {input_path}: missing key {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error loading cohort subcortical features from HDF5: {str(e)}")
    
    return result
