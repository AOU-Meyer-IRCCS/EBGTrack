"""
Validation utilities for the brain analysis package.
Centralizes common validation patterns to improve consistency and reduce code duplication.
"""

import os
from typing import List, Optional, Dict, Any, Union, Tuple
from pathlib import Path

def validate_file_exists(file_path: str) -> bool:
    """
    Validate that a file exists.
    
    Args:
        file_path: Path to the file to validate
        
    Returns:
        True if file exists, False otherwise
    """
    return os.path.isfile(file_path)

def validate_directory_exists(dir_path: str) -> bool:
    """
    Validate that a directory exists.
    
    Args:
        dir_path: Path to the directory to validate
        
    Returns:
        True if directory exists, False otherwise
    """
    return os.path.isdir(dir_path)

def validate_files_exist(file_paths: List[str]) -> Dict[str, bool]:
    """
    Validate that multiple files exist.
    
    Args:
        file_paths: List of file paths to validate
        
    Returns:
        Dictionary mapping file paths to validation results
    """
    return {path: validate_file_exists(path) for path in file_paths}

def validate_nifti_file(file_path: str) -> bool:
    """
    Validate that a file exists and has NIfTI extension.
    
    Args:
        file_path: Path to the NIfTI file to validate
        
    Returns:
        True if file exists and has valid NIfTI extension, False otherwise
    """
    return validate_file_exists(file_path) and (
        file_path.endswith('.nii') or file_path.endswith('.nii.gz')
    )

def validate_age_range(age: float, min_age: float = 18.0, max_age: float = 45.0) -> bool:
    """
    Validate that an age value falls within the expected range.
    
    Args:
        age: Age value to validate
        min_age: Minimum valid age (default: 18.0 weeks)
        max_age: Maximum valid age (default: 45.0 weeks)
        
    Returns:
        True if age is within range, False otherwise
    """
    return min_age <= age <= max_age

def validate_positive_number(value: Union[int, float]) -> bool:
    """
    Validate that a number is positive.
    
    Args:
        value: Value to validate
        
    Returns:
        True if value is positive, False otherwise
    """
    return isinstance(value, (int, float)) and value > 0

def validate_non_empty_string(value: str) -> bool:
    """
    Validate that a string is not empty.
    
    Args:
        value: String to validate
        
    Returns:
        True if string is not empty, False otherwise
    """
    return isinstance(value, str) and len(value.strip()) > 0

def validate_required_keys(data: Dict[str, Any], required_keys: List[str]) -> Dict[str, bool]:
    """
    Validate that a dictionary contains all required keys.
    
    Args:
        data: Dictionary to validate
        required_keys: List of required keys
        
    Returns:
        Dictionary mapping keys to validation results
    """
    return {key: key in data for key in required_keys}

class ValidationError(Exception):
    """Exception raised for validation errors."""
    pass

def validate_or_throw(condition: bool, message: str) -> None:
    """
    Validate a condition and raise ValidationError if it fails.
    
    Args:
        condition: Condition to validate
        message: Error message to raise if validation fails
        
    Raises:
        ValidationError: If condition is False
    """
    if not condition:
        raise ValidationError(message)