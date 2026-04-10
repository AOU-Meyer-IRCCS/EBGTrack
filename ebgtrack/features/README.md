# Features Module

The `features` module is responsible for extracting quantitative metrics from processed brain data. It supports cortical, subcortical, and cerebellar feature extraction.

## Submodules

### `cortical`
Extracts features from cortical surfaces (pial and white matter).
-   **Metrics**: Cortical thickness, curvature, sulcal depth, gyrification index (LGI), Local Cortical Thickness (LCT), surface area, and volume.
-   **Key Files**: `features.py`, `curvature.py`, `lgi.py`, `lct.py`, `sulcal.py`, `surface.py`, `volume.py`, `commons.py`.

### Functions
- `extract_cortical_features()`: Main function to extract all configured cortical features
- `compute_cortical_volume()`: Calculates volume from surface meshes
- `compute_curvature()`: Calculates mean and Gaussian curvature
- `compute_lgi()`: Calculates Local Gyrification Index
- `compute_sulcal_depth()`: Calculates sulcal depth metrics
- `smooth_scalar_field()`: Applies smoothing to scalar fields

### `subcortical`
Extracts features from subcortical structures defined in segmentations.
-   **Metrics**: Volume, surface area, compactness, asymmetry index, surface-volume ratio, mean thickness, midsagittal area, elongation.
-   **Key Files**: `features.py`, `metrics.py`.

### Functions
- `extract_subcortical_features()`: Main function to extract all configured subcortical features
- `process_substructure()`: Processes individual subcortical structures
- `calculate_asymmetry_index()`: Calculates asymmetry between left/right structures

### Configurable Structures
The subcortical structures and their metrics are configurable through `ebgtrack` (backed by `ebgtrack.configs.configuration`):
- `basal_ganglia`: Caudate, putamen, globus pallidus, thalamus
- `ventricle_system`: Lateral, third, and fourth ventricles
- `brainstem`: Midbrain, pons, medulla
- Other configured structures

### `cerebellar`
Extracts features specific to the cerebellum.
-   **Metrics**: Volume of cerebellar hemispheres and vermis, TCD (Transverse Cerebellar Diameter) regression.
-   **Key Files**: `volume.py`, `shape.py`, `tcd_regressor.py`.

### Functions
- `calculate_cerebellar_volume_fetal()`: Calculates cerebellar volume from segmentation
- `calculate_cerebellar_volume_neonatal()`: Calculates cerebellar volume for neonatal brain
- `calculate_volume_from_segmentation()`: Generic function to calculate volume from segmentation labels
- `calculate_tcd()`: Calculates Transverse Cerebellar Diameter

## Usage
Features are typically extracted as part of the processing pipeline, but individual extraction functions can be called directly on `pyvista` meshes or NIfTI segmentation volumes.

### Example: Direct Function Usage
```python
from ebgtrack.features.cortical.features import extract_cortical_features
from ebgtrack.features.subcortical.features import extract_subcortical_features
from ebgtrack.features.cerebellar.volume import calculate_cerebellar_volume_fetal

# Extract cortical features
extract_cortical_features(
    white_surface="path/to/white_surface.ply",
    pial_surface="path/to/pial_surface.ply",
    output_dir="path/to/output"
)

# Extract subcortical features
extract_subcortical_features(
    segmentation="path/to/segmentation.nii.gz",
    output_dir="path/to/output"
)

# Calculate cerebellar volume
calculate_cerebellar_volume_fetal(
    segmentation_file="path/to/segmentation.nii.gz",
    surface_files={"left": "path/to/left_cerebellum.ply", "right": "path/to/right_cerebellum.ply"},
    output_file="path/to/cerebellar_volume.json"
)
```

### GPU Acceleration
The cortical features module supports GPU acceleration through CuPy for improved performance:
- Automatically detects and uses CuPy if available
- Falls back to CPU if CuPy is not installed
- Significant speedup for large surface meshes (10k+ vertices)
