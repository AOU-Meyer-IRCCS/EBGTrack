"""
I/O utility module for the brain analysis package.
Handles common file operations, loading and saving data.
"""

import os
import shutil
import json
import gzip
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple
from .print_utils import (
    print_error,
    print_warning,
    print_success,
    print_file
)

def ensure_dir_exists(directory: str) -> None:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory: Directory path to ensure exists
    """
    os.makedirs(directory, exist_ok=True)

def load_nifti(file_path: str) -> Tuple[np.ndarray, Any]:
    """
    Load a NIfTI file.
    
    Args:
        file_path: Path to the NIfTI file
        
    Returns:
        Tuple of (data array, nifti object)
    """
    import nibabel as nib

    nifti = nib.load(file_path)
    data = nifti.get_fdata()
    return data, nifti

def save_nifti(data: np.ndarray, affine: np.ndarray, file_path: str) -> None:
    """
    Save data as a NIfTI file.
    
    Args:
        data: 3D or 4D numpy array
        affine: 4x4 affine transformation matrix
        file_path: Path to save the NIfTI file
    """
    ensure_dir_exists(os.path.dirname(file_path))
    import nibabel as nib

    nifti = nib.Nifti1Image(data, affine)
    nib.save(nifti, file_path)

def copy_with_logging(src: str, dst: str, overwrite: bool = False) -> bool:
    """
    Copy a file with logging.
    
    Args:
        src: Source file path
        dst: Destination file path
        overwrite: Whether to overwrite existing files
        
    Returns:
        True if successful, False otherwise
    """
    if os.path.exists(dst) and not overwrite:
        print_warning(f"File already exists: {dst}")
        return False
    
    try:
        ensure_dir_exists(os.path.dirname(dst))
        shutil.copy2(src, dst)
        print_success(f"Copied {src} -> {dst}")
        return True
    except Exception as e:
        print_error(f"Error copying {src} to {dst}: {str(e)}")
        return False

def load_json(file_path: str) -> Dict:
    """
    Load data from a JSON file.
    
    Args:
        file_path: Path to the JSON file
        
    Returns:
        Dictionary with loaded data
    """
    with open(file_path, 'r') as f:
        return json.load(f)

def save_json(data: Dict, file_path: str, indent: int = 4) -> None:
    """
    Save data to a JSON file.
    
    Args:
        data: Dictionary to save
        file_path: Path to save the JSON file
        indent: Indentation for the JSON file
    """
    ensure_dir_exists(os.path.dirname(file_path))
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=indent)

def find_files(directory: str, pattern: str) -> List[str]:
    """
    Find files matching a pattern in a directory.
    
    Args:
        directory: Directory to search
        pattern: Glob pattern to match
        
    Returns:
        List of file paths matching the pattern
    """
    return list(Path(directory).glob(pattern)) 