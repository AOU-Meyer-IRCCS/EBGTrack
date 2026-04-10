# Utils Module

The `utils` module provides general-purpose utility functions used throughout the package.

## Submodules

### `io.py`
Handles Input/Output operations:
- **NIfTI Operations**: `load_nifti()`, `save_nifti()`, `load_nifti_header()`
- **File System**: `ensure_dir_exists()`, `check_file_exists()`, `get_file_extension()`
- **Data Serialization**: JSON and gzip compression support
- **File Format Conversion**: Support for various medical imaging formats

### `print_utils.py`
Provides formatted console output with color coding:
- **Basic Printing**: `print_error()`, `print_warning()`, `print_success()`, `print_progress()`
- **File Operations**: `print_file()` for file status updates
- **Level-based Logging**: Optional severity levels for more granular control
- **Terminal Compatibility**: Works across different terminal environments

### `docker_utils.py`
Comprehensive Docker integration utilities:
- **Command Building**: `build_docker_command()` with proper volume mounts
- **User Permissions**: Cross-platform user permission handling
- **Container Management**: `run_docker_command()` with error handling
- **Volume Management**: `build_docker_chown_command()` for file permissions
- **Environment Support**: Special handling for Windows vs. Linux environments

### `visualization.py`
Medical imaging visualization tools:
- **Volume Visualization**: `plot_slices()` for 3D volume slice display
- **Multi-slice Layouts**: Automatic slice selection and grid layout
- **Surface Visualization**: Basic support for mesh visualization
- **Export Options**: Save figures in multiple formats

### `nearest_neighbors.py`
High-performance spatial queries with GPU acceleration:
- **Dual Implementation**: CPU and GPU versions with automatic selection
- **GPU acceleration**: Uses FAISS and CuPy when available
- **Chunking Support**: Memory-efficient processing of large meshes
- **Optimized for Meshes**: Specialized for brain surface meshes
- **Key Functions**: `get_nearest_neighbors()` with automatic fallback

## Usage Examples

### File I/O
```python
from ebgtrack.utils.io import load_nifti, save_nifti, ensure_dir_exists

# Load NIfTI file
data, nifti_obj = load_nifti("path/to/image.nii.gz")

# Save NIfTI file
save_nifti(data, nifti_obj.affine, "path/to/output.nii.gz")

# Ensure directory exists
ensure_dir_exists("path/to/new/dir")
```

### Docker Commands
```python
from ebgtrack.utils.docker_utils import build_docker_command, run_docker_command

# Build Docker command with proper volumes
cmd = build_docker_command(
    image="ubuntu:latest",
    volumes={"/host/path": "/container/path"},
    command=["ls", "-la"]
)

# Run Docker command
success = run_docker_command(cmd)
```

### Visualization
```python
from ebgtrack.utils.visualization import plot_slices

# Plot slices from 3D volume
plot_slices(
    data=volume_data,
    slices=[10, 20, 30, 40],
    title="Brain Volume",
    colormap="gray",
    save_path="output.png"
)
```

### Nearest Neighbors
```python
from ebgtrack.utils.nearest_neighbors import get_nearest_neighbors

# Find nearest neighbors (automatically uses GPU if available)
neighbors = get_nearest_neighbors(
    mesh=brain_mesh,
    vertex_ids=vertex_indices,
    k_total=3000
)
