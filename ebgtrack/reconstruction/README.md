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

## Atlas Registration

After reconstruction (SRR), the standard analysis pipelines first skull-strip
the reconstructed volume (`BrainMaskExtractionStep` + `BrainVolumeExtractionStep`,
real brain extraction via `fetal-bet`/`hd-bet`, with **no mask dilation**), and
only then run the atlas registration step (`AtlasRegistrationStep`, in
`core/pipeline/pipeline_steps.py`) that registers the skull-stripped volume to
an age-matched atlas template using ANTsPyX (`ants.registration`, default
transform: `SyN`).

Registering *before* skull-stripping (or with a dilated mask that still
includes some extra-cerebral tissue) would fail or badly degrade the
registration against atlases that ship already skull-stripped (e.g. CRL) —
the moving and fixed images would contain different anatomical content.
`AtlasRegistrationStep` also re-derives a binary brain mask in atlas space
(a plain threshold on the already skull-stripped, registered volume — no
second brain-extraction run needed) so that downstream steps (segmentation,
surfaces, features) have a mask consistent with the atlas-space volume.

### Atlas Directory Format
An atlas directory contains one NIfTI template per age, with the age (in weeks)
encoded anywhere in the filename, e.g.:
```text
my_fetal_atlas/
├── ga_21.nii.gz
├── ga_22.nii.gz
├── ga_23.nii.gz
└── ...
```
At registration time, `ebgtrack.reconstruction.atlas.find_nearest_atlas` selects
the template whose age is closest to the scan's gestational/postmenstrual age.
EBGTrack does not ship an atlas; we recommend the
[CRL fetal brain atlas](https://www.crl.med.harvard.edu/research/fetal_brain_atlas/)
for fetal scans, but any age-indexed, skull-stripped atlas works.

### Configuration
```python
import ebgtrack as ebgt

ebgt.config.set_atlas_dir("/path/to/my_fetal_atlas", scan_type="fetal")
ebgt.config.set_atlas_dir("/path/to/my_neonatal_atlas", scan_type="neonatal")
```
If no atlas directory is configured for a scan's type, `AtlasRegistrationStep`
fails with a clear error message; pass `skip=True` to the step to bypass atlas
registration entirely (downstream steps will need re-wiring to read from
`BrainVolumeExtractionStep`/`BrainMaskExtractionStep` in that case, e.g. via
`run_custom_pipeline`).
