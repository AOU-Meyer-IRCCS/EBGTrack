# Preprocessing Module

The `preprocessing` module handles the initial processing steps required to prepare MRI data for advanced analysis.

## Pipeline Steps

### 1. Bias Field Correction (`bias_field_correction`)
-   **Purpose**: Corrects intensity inhomogeneities caused by magnetic field variations.
-   **Method**: Uses ANTsPyX `ants.n4_bias_field_correction` (runs locally in Python; no Docker).
-   **Key Parameters**:
    - `n_proc_n4`: Number of threads (best-effort) for the underlying ITK/ANTs code
    - `shrink_factor`: Downsampling factor for N4 (default: 4)
    - `convergence`: Convergence dict (e.g., `{"iters": [50, 50, 50, 50], "tol": 1e-7}`)
    - `rescale_intensities`: Whether to rescale intensities before correction
    - `stack_masks` / `volume_mask`: Optional masks used as `mask` (resampled to target)
-   **Output**: `*_bfc.nii.gz` files

### 2. Brain Extraction (`brain_extraction`)
-   **Purpose**: Generates brain masks to separate brain tissue from non-brain tissue (skull stripping).
-   **Methods**: Multiple methods available with fallback options
    - Primary: NeSVoR segmentation
    - Fallback options: NiftyMIC, HD-BET
-   **Implementation**: Uses Docker containers for consistency
-   **Output**: `*_mask.nii.gz` files

### 3. Registration (`registration`)
-   **Purpose**: Registers input stacks and outputs registered slices.
-   **Method**: Uses SVRTK (Slice-to-Volume Reconstruction ToolKit) via Docker
-   **Key Parameters**: 
    - Registration type: rigid, affine, or non-linear
    - Number of iterations and convergence thresholds
-   **Output**: Registered slices and transformation matrices

### 4. Volume Cropping (`fetal_cropping`)
-   **Purpose**: Crops volumes to a centered bounding box to reduce file size and processing time.
-   **Intelligent Cropping**: 
    - Automatically identifies high-resolution planes in fetal stacks
    - Computes center of mass for precise cropping
    - Preserves brain tissue while removing surrounding empty space
-   **Key Functions**:
    - `identify_highres_planes()`: Finds high-res plane axes
    - `compute_center_of_mass()`: Calculates brain COM
    - `crop_to_center()`: Performs the actual cropping
-   **Customizable**: Supports user-defined dimensions and offsets

## Implementation Details

### Dependency Management
- Most preprocessing steps use Docker containers for consistency
- Automatic management of Docker volumes and file permissions
- Support for GPU acceleration when available

### Error Handling
- Comprehensive error handling with fallback methods
- Detailed logging and progress reporting
- Validation of input files and parameters

## Module Files
- `pipeline_steps.py`: PipelineStep implementations for each preprocessing operation
- `pipeline_configs.py`: Configuration classes for preprocessing parameters
- `bias_field.py`: Core bias field correction implementation using ANTsPyX N4
- `cropping.py`: Volume cropping utilities and intelligent cropping for fetal stacks

## Usage

These steps are typically orchestrated by the `run_preprocessing_pipeline` method available on each subject's scan set (e.g., `subject.fetal.run_preprocessing_pipeline`).

### Individual Step Usage
```python
from ebgtrack.preprocessing.pipeline_steps import BiasFieldCorrectionStep

# Direct usage of bias field correction
step = BiasFieldCorrectionStep(
    n_proc_n4=16,
    shrink_factor=4
)
result = step.execute(scan)
```

### Pipeline Integration
```python
from ebgtrack import Subject

# Run full preprocessing pipeline via the subject's scan set
subject = Subject("sub-001")
subject.fetal.run_preprocessing_pipeline(
    scan_id="scan_001",
    bias_field_correction=True,
    brain_extraction=True,
    brain_volume_extraction=True,
    cropping=False
)
```

See `examples/02_pipelines.ipynb` for broader pipeline execution context.
