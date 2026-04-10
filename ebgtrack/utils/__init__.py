from .docker_utils import get_user_permissions, build_docker_command, run_docker_command
from .print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from .io import ensure_dir_exists, load_nifti, save_nifti
from .validation import (
    validate_file_exists,
    validate_directory_exists,
    validate_files_exist,
    validate_nifti_file,
    validate_age_range,
    validate_positive_number,
    validate_non_empty_string,
    validate_required_keys,
    ValidationError,
    validate_or_throw
)
from .optional_imports import (
    pd, HAS_PANDAS,
    pv, HAS_PYVISTA,
    nib, HAS_NIBABEL,
    cp, cp_csr_matrix, cpsp, HAS_CUPY,
    faiss, HAS_FAISS,
    Console, Table, box, Style, HAS_RICH,
    sns, HAS_SEABORN
)


__all__ = [
    # Docker utilities
    'get_user_permissions',
    'build_docker_command',
    'run_docker_command',
    
    # Print utilities
    'print_error',
    'print_warning',
    'print_success',
    'print_progress',
    'print_file',
    
    # I/O utilities
    'load_nifti',
    'save_nifti',
    'ensure_dir_exists',
    
    # Validation utilities
    'validate_file_exists',
    'validate_directory_exists',
    'validate_files_exist',
    'validate_nifti_file',
    'validate_age_range',
    'validate_positive_number',
    'validate_non_empty_string',
    'validate_required_keys',
    'ValidationError',
    'validate_or_throw',
    
    # Optional imports
    'pd', 'HAS_PANDAS',
    'pv', 'HAS_PYVISTA',
    'nib', 'HAS_NIBABEL',
    'cp', 'cp_csr_matrix', 'cpsp', 'HAS_CUPY',
    'faiss', 'HAS_FAISS',
    'Console', 'Table', 'box', 'Style', 'HAS_RICH',
    'sns', 'HAS_SEABORN',
]

