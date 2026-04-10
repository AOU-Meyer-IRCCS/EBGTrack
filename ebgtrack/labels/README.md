# Labels Module

The `labels` module manages brain atlas labels and their mappings for different segmentation protocols.

## Key Components

### `BrainLabels` (`brain_labels.py`)
A central registry for label definitions that supports multiple segmentation methods:
-   **SynthSeg Labels**: Mappings for neonatal brain segmentation using SynthSeg.
-   **TWAI Labels**: Mappings for fetal brain segmentation using TWAI (8 labels).
-   **SVRTK Labels**: Mappings for fetal brain segmentation using SVRTK (19 labels).
-   **BIBSNet Labels**: Mappings for neonatal brain segmentation using BIBSNet.
-   **DHCP Labels**: Mappings for fetal brain segmentation using the dHCP pipeline.
-   **Custom Mappings**: Support for user-defined label sets through `register_source()`.

## Core Functionality
-   Provides lookup dictionaries for label IDs to names and vice versa
-   Categorizes labels into anatomical groups (cortical, subcortical, cerebellar, etc.)
-   Determines hemisphere (left/right/midline) for bilateral structures
-   Identifies tissue types (gray matter, white matter, CSF, etc.)
-   Provides specialized structure identification methods:
    -   `is_thalamus()`: Identify thalamus structures
    -   `is_cerebellum()`: Identify cerebellar structures
    -   `is_ventricle()`: Identify ventricular system components
    -   `is_basal_ganglia()`: Identify basal ganglia components
    -   Many more specific structure identifiers

## Usage Examples

### Basic Label Lookup
```python
from ebgtrack.labels.brain_labels import BrainLabels

# Get label name from value
label_name = BrainLabels.get(10, source="synthseg")  # Returns "Left Thalamus Proper"

# Get label value from name
label_value = BrainLabels.label_to_value("Left Thalamus Proper", source="synthseg")  # Returns 10

# Auto-detect source based on label value
label_name = BrainLabels.get(1234)  # Auto-detects as SynthSeg

# Check hemisphere
hemisphere = BrainLabels.get_hemisphere(10, source="synthseg")  # Returns "left"
```

### Structure Identification
```python
# Check if label represents specific structures
is_thalamus = BrainLabels.is_thalamus(10, source="synthseg")  # Returns True
is_cerebellum = BrainLabels.is_cerebellum(23, source="synthseg")  # Returns True
is_ventricle = BrainLabels.is_ventricle(4, source="synthseg")  # Returns True

# Get tissue type
tissue_type = BrainLabels.get_tissue_subtype(10, source="synthseg")  # Returns "subcortical_gm"
```

### Custom Label Sources
```python
# Register a custom segmentation method
custom_labels = {
    0: "background",
    1: "white_matter",
    2: "gray_matter"
}
BrainLabels.register_source(
    "my_method", 
    custom_labels, 
    scan_type="neonatal", 
    is_cortical=False
)

# Use custom labels
label_name = BrainLabels.get(1, source="my_method")  # Returns "white_matter"
```
