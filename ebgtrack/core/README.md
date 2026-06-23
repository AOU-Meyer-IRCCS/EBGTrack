# Core Module

The `core` module provides the fundamental building blocks for the EBGTrack package. It defines the main data structures and pipeline orchestration logic.

## Key Components


**Usage Example:**
See `examples/01_subjects.ipynb` for details on creating subjects and adding scans.

### `Domain Entities` (`domain_entities/`)
Core data structures for representing scans and their properties:
-  **`subject.py`**: Defines the `Subject` class that represents a single patient/subject. It manages:
-   Subject ID and metadata.
-   Directory structures for results.
-   Collections of fetal and neonatal scans.
-   Clinical findings associated with the subject.
-   **`scan.py`**: Defines the `Scan` class representing a single MRI scan (timepoint) with information about scan type (fetal/neonatal), age, modality, and paths to various processing directories
-   **`scan_set.py`**: Defines the `ScanSet` class for managing collections of scans for a specific phase (fetal or neonatal)
-   **`modalities.py`**: Enumeration for scan modalities (T2W, T1W, DIFFUSION, OTHER)

### `Pipeline` (`pipeline/`)
Pipeline execution framework with modular design:
-   **`pipeline.py`**: Abstract base classes for pipeline execution including `PipelineStep`, `DataRequirement`, and `StepResult`
-   **`pipeline_steps.py`**: Concrete implementations of processing steps (SRR, AtlasRegistration, BrainExtraction, Segmentation, TWAI, etc.)
-   **`pipeline_configs.py`**: Configuration classes for pipeline parameters
-   **`pipeline_helper.py`**: Utility functions for pipeline execution
-   **`requirements.py`**: Data requirement definitions for pipeline steps

The standard fetal/neonatal analysis pipelines run `SRRStep` (super-resolution
reconstruction), then skull-strip the reconstructed volume (`BrainMaskExtractionStep`
+ `BrainVolumeExtractionStep`, no mask dilation), and only then run
`AtlasRegistrationStep`, which registers the skull-stripped volume to the
age-matched atlas template using ANTsPyX. Registering before skull-stripping
would fail/degrade against atlases that ship already skull-stripped (e.g. CRL).
All subsequent steps (segmentation, surfaces, features) operate on the
atlas-registered, skull-stripped volume. Atlas registration requires an atlas
directory to be configured per scan type (see `ebgtrack.set_atlas_dir`);
see [reconstruction/README.md](../reconstruction/README.md) for details.

**Usage Example:**
See `examples/02_pipelines.ipynb` for details on executing pipelines.

### `Status Report` (`statusreport.py`)
Provides comprehensive status reporting for:
-   Individual scan processing progress
-   Volume availability across pipeline steps
-   Cohort-wide processing status
-   Batch processing optimization

**Usage Example:**
See `examples/03_cohorts.ipynb` for a walkthrough that includes status checks across cohorts.

### Configuration (`../config.py`)
Handles global configuration, including:
-   Paths to external tools and repositories (TWAI, SynthSeg)
-   Docker image names for all processing tools
-   Default parameters for processing steps (surface vertices, smoothing, etc.)
-   Configuration persistence to ~/.EBGTrack/config.json

**Usage Example:**
See `examples/00_configuration.ipynb` for details on setting up the environment.
