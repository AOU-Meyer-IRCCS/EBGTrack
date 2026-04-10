# Reconstruction Module

The `reconstruction` module provides interfaces for Super-Resolution Reconstruction (SRR) of fetal brain MRI. SRR is crucial for reconstructing a high-quality 3D volume from multiple low-resolution 2D stacks (e.g., T2-weighted slices acquired in different orientations).

## Supported Methods

### `NiftyMIC`
Wraps the NiftyMIC reconstruction pipeline.
-   **Docker Image**: `renbem/niftymic:latest`
-   **Process**: Motion correction -> Slice-to-volume registration -> Reconstruction
-   **Strengths**: Traditional slice-to-volume registration algorithm
- **Configuration**: Configurable through `ebgtrack` (backed by `ebgtrack.configs.configuration`)

### `NeSVoR`
Wraps the NeSVoR (Neural Slice-to-Volume Reconstruction) method.
-   **Docker Image**: `junshenxu/nesvor`
-   **Process**: Deep learning-based slice-to-volume reconstruction
-   **Strengths**: Handles motion artifacts well, fast processing
-   **Configuration**: Configurable through `ebgtrack` (backed by `ebgtrack.configs.configuration`)

### `SVRTK`
Wraps the SVRTK (Slice-to-Volume Reconstruction ToolKit) method.
-   **Docker Image**: `fetalsvrtk/svrtk:general_auto_amd`
-   **Process**: Advanced slice-to-volume reconstruction with quality metrics
-   **Strengths**: Comprehensive pipeline with quality control
-   **Configuration**: Configurable through `ebgtrack` (backed by `ebgtrack.configs.configuration`)

## Implementation
Each method is implemented as a class inheriting from `SRRMethod` (in `methods.py`), which handles:
- Docker command generation and execution
- File management and path resolution
- Input validation
- Error handling and logging

## Usage
Reconstruction methods are typically invoked automatically when running a subject's pipeline:
```python
from ebgtrack import Subject

subject = Subject("sub-001")
subject.fetal.run_pipeline("scan-28.5w")  # Automatically runs SRR if needed
```

See `examples/02_pipelines.ipynb` for more details.
