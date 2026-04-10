# EBGTrack Visualizations

A comprehensive visualization module for brain imaging pipeline outputs with a distinctive EBGTrack style.

## Features

- **Dark and Light Themes**: Professional styling with anthracite gray (dark) or clean white (light) backgrounds
- **Consistent Typography**: Serif fonts (Palatino/Georgia) for a medical/academic aesthetic
- **Step-Specific Visualizations**: Tailored plots for each pipeline output
- **Easy Integration**: Works seamlessly with Subject and ScanSet classes
- **Publication Ready**: High-quality figures suitable for papers and presentations

## Quick Start

### Using with Subject

```python
from ebgtrack import Subject, steps

# Create subject
subject = Subject("sub001")
subject.add_fetal_scan(
    scan_id="scan_01",
    scan_path="path/to/scan",
    scan_age={"weeks": 30, "days": 2},
    scan_regex=r".*\\.nii(\\.gz)?$",
    ...
)

# Plot specific step output
subject.fetal.plot(scan_id="scan_01", step=steps.pipeline.SRR)

# Or using string name
subject.fetal.plot(scan_id="scan_01", step="segmentation")

# Save to file
subject.fetal.plot(scan_id="scan_01", step="srr", save_path="srr_output.png")
```

### Direct Plotting

```python
from ebgtrack.visualizations import plot_srr, plot_segmentation, set_theme

# Set global theme
set_theme("dark")  # or "light"

# Plot directly from directory
plot_srr("/path/to/brain_srr/", save_path="output.png")
plot_segmentation("/path/to/brain_segmentation/")
```

### Quick Plot Function

```python
from ebgtrack.visualizations import quick_plot

# One-liner plotting
quick_plot("/path/to/step_output/", "srr", theme="dark")
```

## Available Visualizations

### Core Pipeline Steps

| Step | Function | Description |
|------|----------|-------------|
| Input Sequences | `plot_input_sequences()` | Mosaic of all input NIfTI files |
| SRR | `plot_srr()` | Three orthogonal views (sagittal, coronal, axial) |
| Mask Extraction | `plot_mask_extraction()` | Brain mask overlaid on volume |
| Segmentation | `plot_segmentation()` | Color-coded tissue segmentation |
| Structures | `plot_structures()` | Individual brain structures |
| Surface | `plot_surface()` | Surface meshes (2D projection or 3D) |
| Cortical Features | `plot_cortical_features()` | Feature maps on cortical surface |
| Subcortical Features | `plot_subcortical_features()` | Volume bar charts |

### Preprocessing Steps

| Step | Function | Description |
|------|----------|-------------|
| Bias Field Correction | `plot_bias_field_correction()` | Before/after comparison |
| Brain Extraction | `plot_brain_extraction()` | Mask generation visualization |
| Cropping | `plot_cropping()` | Cropped volume with bounding box |
| Registration | `plot_registration()` | Mosaic of registered slices |

## Theming

### Available Themes

**Dark Theme** (default):
- Anthracite gray background (#2C3E50)
- White text
- Coral (#FF6B6B) and teal (#4ECDC4) accents

**Light Theme**:
- White background
- Dark anthracite text
- Same accent colors

### Customizing Style

```python
from ebgtrack.visualizations import EBGTrackStyle, ThemeType

# Create custom style
style = EBGTrackStyle(ThemeType.DARK)

# Apply globally
style.apply_global()

# Or apply to specific figure
fig, ax = plt.subplots()
style.apply(fig, ax)

# Add EBGTrack branding
style.add_watermark(fig)
style.add_corner_accent(fig)
```

## Style Features

### Signature Elements

1. **Watermark**: Subtle "EBGTrack" text in bottom-right corner
2. **Corner Accent**: Small coral triangle in top-left corner
3. **View Labels**: Labeled anatomical views (SAGITTAL, CORONAL, AXIAL)
4. **Crosshairs**: Optional center indicators

### Brain-Specific Colors

```python
BRAIN_COLORS = {
    "csf": "#3498DB",           # Blue
    "gray_matter": "#95A5A6",   # Gray
    "white_matter": "#ECF0F1",  # Near-white
    "deep_gray": "#7F8C8D",     # Darker gray
    "cerebellum": "#E74C3C",    # Red
    "brainstem": "#9B59B6",     # Purple
    "ventricles": "#1ABC9C",    # Teal
    "corpus_callosum": "#F39C12", # Orange
}
```

## API Reference

### ScanPlotter

```python
class ScanPlotter:
    def plot(step, save_path=None, show=True, title=None, **kwargs) -> Figure
    def plot_overview(steps=None, save_path=None, show=True) -> Figure
    def available_steps() -> List[str]
```

### SubjectPlotter

```python
class SubjectPlotter:
    def plot(scan_id, step, save_path=None, show=True, **kwargs) -> Figure
    def plot_all_scans(step, save_path=None, show=True) -> Figure
    def get_scan_plotter(scan_id) -> ScanPlotter
    def list_scans() -> Dict[str, Any]
```

### Step Plot Functions

All step plot functions follow this signature:

```python
def plot_<step>(
    directory: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    **kwargs  # Step-specific options
) -> plt.Figure
```

## Examples

### Three-View SRR Output

```python
from ebgtrack.visualizations import plot_srr

fig = plot_srr(
    "/path/to/brain_srr/",
    add_crosshairs=True,
    intensity_range=(0, 1000),  # Custom intensity window
    title="Super Resolution Reconstruction"
)
```

### Segmentation with Custom Parameters

```python
from ebgtrack.visualizations import plot_segmentation

fig = plot_segmentation(
    "/path/to/brain_segmentation/",
    seg_type="hemispheric",  # or "parcellation"
    overlay_alpha=0.7
)
```

### Surface Visualization

```python
from ebgtrack.visualizations import plot_surface

# 2D projection (default)
plot_surface("/path/to/surface_extraction/")

# 3D rendering (requires pyvista)
plot_surface("/path/to/surface_extraction/", render_3d=True)
```

## Dependencies

Required:
- matplotlib
- numpy
- nibabel (for volume visualization)

Optional:
- seaborn (enhanced styling)
- pyvista (3D surface rendering)

## Tips

1. **Performance**: For large datasets, set `show=False` and use `save_path` to generate figures without displaying
2. **Batch Processing**: Use the `quick_plot()` function for scripting
3. **Custom Titles**: Override auto-generated titles with the `title` parameter
4. **Resolution**: Figures are saved at 150 DPI by default; modify via `plt.rcParams['savefig.dpi']`
