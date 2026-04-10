# Surface Module

The `surface` module handles the generation and processing of surface meshes from volumetric segmentations. It provides tools for extracting high-quality surfaces suitable for morphological analysis and feature extraction.

## Key Components

### Surface Extraction (`extraction.py`)
Core functionality for extracting surfaces from segmentation volumes:
- **Main Function**: `extract_labeled_surface()` extracts surfaces from segmentation volumes with configurable vertex targets
- **Marching Cubes**: Converts binary masks or label maps into triangular meshes using PyVista and scikit-image
- **Label Smoothing**: `smooth_labels_by_neighbors()` applies topological majority voting for cleaner segmentation
- **Topology Correction**: Uses `pyacvd` for remeshing to ensure topologically correct surfaces
- **Advanced Smoothing**: Progressive Taubin smoothing with decreasing passband for artifact reduction
- **Quality Control**: Automatic mesh cleaning, normal computation, and removal of invalid points

### Surface Utility Functions (`utils.py`)
Helper functions for surface analysis:
- **Cortical Lobe Enumeration**: `CoricalLobeEnum` defines frontal, parietal, temporal, occipital, limbic, and insula regions
- **Lobe Identifiers**: `get_cortical_lobes_identifiers()` returns the list of cortical lobe enumerations

## Technical Implementation

### Surface Generation Process
1. **Mask Processing**: Binary morphological closing and hole filling
2. **Extraction**: Marching cubes algorithm with level=0.5
3. **Coordinate Transformation**: Converts voxel coordinates to physical space using ANTs image information
4. **Progressive Smoothing**: Taubin smoothing with decreasing passband in multiple steps
5. **Adaptive Remeshing**: PyACVD clustering with configurable subdivision steps
6. **Final Processing**: Mesh cleaning, normal computation, and final smoothing

### Configuration

Surface extraction parameters are configurable through the function parameters:
- **target_vertices**: Target number of vertices for the final mesh
- **subdivide_steps**: Number of subdivision steps for ACVD (default: 3)
- **min_cluster_size**: Minimum size for connected components to keep (default: 20)
- **smoothing_iterations**: Number of smoothing iterations (default: 50)
- **smoothing_passband**: Passband parameter for smoothing (default: 0.1)

## Usage Examples

### Basic Surface Extraction
```python
from ebgtrack.surface.extraction import extract_labeled_surface

# Extract surface from segmentation volume
surface_mesh = extract_labeled_surface(
    seg_path="path/to/segmentation.nii.gz",
    output_path="path/to/surface.ply",
    target_vertices=30000,
    subdivide_steps=3,
    min_cluster_size=20
)

if surface_mesh is not None:
    print(f"Surface extracted with {surface_mesh.n_points} vertices")
```

### Label Smoothing
```python
from ebgtrack.surface.extraction import smooth_labels_by_neighbors

# Smooth labels on an existing mesh
smoothed_mesh = smooth_labels_by_neighbors(
    mesh=mesh_with_labels,
    label_array="segmentation",
    iterations=2,
    exclude_bad=True,
    bad_values=(0,)
)
```

### Cortical Lobe Utilities
```python
from ebgtrack.surface.utils import get_cortical_lobes_identifiers, CoricalLobeEnum

# Get list of cortical lobe identifiers
lobe_identifiers = get_cortical_lobes_identifiers()
print(f"Available lobes: {[lobe.name for lobe in lobe_identifiers]}")

# Check for specific lobe
if CoricalLobeEnum.FRONTAL in lobe_identifiers:
    print("Frontal lobe is defined")
```

### Integration with Pipeline
Surface extraction is automatically performed as part of the processing pipeline:
```python
# Surface extraction is automatically invoked when running the full pipeline
subject.fetal.run_pipeline("scan-28.5w")  # Includes surface extraction step
```

This module is used to generate the white matter and pial surfaces required for cortical feature extraction in both fetal and neonatal brain analysis.
