"""
EBGTrack Step-Specific Visualizations
=====================================

Provides specialized visualization functions for each pipeline step output.
Each function creates distinctive, publication-ready plots with EBGTrack styling.

Available visualizations:
    - Input sequences: Mosaic of all input sequences
    - SRR: Three orthogonal views of reconstructed volume
    - Mask extraction: Brain mask overlaid on volume
    - Segmentation: Color-coded tissue segmentation
    - Structures: Individual brain structures
    - Surface: 3D surface renderings or 2D projections
    - Cortical features: Feature maps on cortical surface
    - Subcortical features: Subcortical structure analysis
    - Preprocessing steps: Bias correction, registration, cropping
"""

import os
import glob
import fnmatch
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec

# Import style module
from .style import EBGTrackStyle, get_current_theme, ThemeType

# Import optional dependencies
from ..utils.optional_imports import nib, HAS_NIBABEL, pv, HAS_PYVISTA


def _ensure_nibabel():
    """Ensure nibabel is available."""
    if not HAS_NIBABEL:
        raise ImportError(
            "nibabel is required for volume visualization. "
            "Install it with: pip install nibabel"
        )


def _load_nifti(path: str) -> Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]:
    """
    Load a NIfTI file and return data, affine, and voxel sizes.
    
    Args:
        path: Path to NIfTI file
        
    Returns:
        Tuple of (data array, affine matrix, voxel sizes)
    """
    _ensure_nibabel()
    img = nib.load(path)
    data = img.get_fdata()
    affine = img.affine
    zooms = img.header.get_zooms()[:3]
    return data, affine, zooms


def _get_center_slices(data: np.ndarray) -> Tuple[int, int, int]:
    """Get center slice indices for each axis."""
    return (
        data.shape[0] // 2,
        data.shape[1] // 2,
        data.shape[2] // 2
    )


def _get_orthogonal_views(
    data: np.ndarray, 
    center: Optional[Tuple[int, int, int]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract orthogonal views from 3D volume.
    
    Args:
        data: 3D numpy array
        center: Optional center coordinates (x, y, z)
        
    Returns:
        Tuple of (sagittal, coronal, axial) slices
    """
    if center is None:
        center = _get_center_slices(data)
    
    x, y, z = center
    
    # Ensure indices are within bounds
    x = min(max(0, x), data.shape[0] - 1)
    y = min(max(0, y), data.shape[1] - 1)
    z = min(max(0, z), data.shape[2] - 1)
    
    sagittal = np.rot90(data[x, :, :])
    coronal = np.rot90(data[:, y, :])
    axial = np.rot90(data[:, :, z])
    
    return sagittal, coronal, axial


def _find_brain_center(data: np.ndarray, threshold: float = 0.1) -> Tuple[int, int, int]:
    """
    Find the center of mass of the brain in the volume.
    
    Args:
        data: 3D volume data
        threshold: Intensity threshold for brain detection
        
    Returns:
        Center coordinates (x, y, z)
    """
    # Normalize data
    data_norm = (data - data.min()) / (data.max() - data.min() + 1e-8)
    
    # Create binary mask
    mask = data_norm > threshold
    
    if mask.sum() == 0:
        return _get_center_slices(data)
    
    # Find center of mass
    indices = np.where(mask)
    center = tuple(int(np.mean(idx)) for idx in indices)
    
    return center


def _add_crosshairs(
    ax: plt.Axes, 
    shape: Tuple[int, int], 
    style: EBGTrackStyle,
    alpha: float = 0.3
) -> None:
    """Add crosshairs to indicate center."""
    color = style.ACCENT_CORAL
    h, w = shape
    ax.axhline(h // 2, color=color, linewidth=0.5, alpha=alpha, linestyle="--")
    ax.axvline(w // 2, color=color, linewidth=0.5, alpha=alpha, linestyle="--")


def _add_view_label(
    ax: plt.Axes, 
    label: str, 
    style: EBGTrackStyle
) -> None:
    """Add view label (e.g., 'SAGITTAL') to corner of plot."""
    ax.text(
        0.02, 0.98, label,
        transform=ax.transAxes,
        fontsize=style.FONT_SIZES["annotation"],
        fontweight="bold",
        color=style.ACCENT_TEAL,
        va="top",
        ha="left",
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor=style.colors["axes_background"],
            edgecolor=style.ACCENT_TEAL,
            alpha=0.8
        )
    )


def _style_image_axes(ax: plt.Axes, style: EBGTrackStyle) -> None:
    """Remove axes for clean image display."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")


def plot_step_gallery(
    step_dir: str,
    plot: Optional[Dict[str, Any]] = None,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
) -> plt.Figure:
    """
    Plot *all* visualizable artifacts found in a step output directory.

    This is designed for steps that generate many companion files (e.g., multiple NIfTI
    volumes inside nested folders). The function scans the step directory and creates a
    gallery figure.

    Parameters
    ----------
    step_dir:
        Path to the step output directory.

    plot:
        Optional configuration dict.

        Keys
        ~~~~
        include:
            List of glob patterns matched against the artifact path relative to step_dir.
            Example: ["**/*.nii.gz", "**/*.png"]. If omitted, all supported files are included.

        exclude:
            List of glob patterns matched against the relative artifact path.

        recursive:
            Whether to scan subfolders (default: True).

        max_files:
            Maximum number of artifacts to plot (default: None, meaning no limit).

        n_cols:
            Number of columns in the gallery grid (default: 3).

        slice_idx:
            Slice index for NIfTI volumes (axial). If omitted, uses the center slice.

    style:
        Optional EBGTrackStyle instance.

    save_path:
        Optional file path to save the resulting figure.

    show:
        Whether to display the figure.

    title:
        Optional figure title.

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    - Supported visual types: NIfTI volumes (.nii, .nii.gz) and common raster images
      (.png, .jpg, .jpeg).
    - For NIfTI volumes, the gallery shows the axial center slice by default.
    """
    style = style or EBGTrackStyle()
    plot = plot or {}

    recursive = bool(plot.get("recursive", True))
    include = plot.get("include")
    exclude = plot.get("exclude")
    max_files = plot.get("max_files")
    n_cols = int(plot.get("n_cols", 3))
    slice_idx = plot.get("slice_idx")

    if isinstance(include, str):
        include = [include]
    if isinstance(exclude, str):
        exclude = [exclude]

    supported_ext = (
        ".nii",
        ".nii.gz",
        ".png",
        ".jpg",
        ".jpeg",
    )

    step_dir_path = Path(step_dir)
    if not step_dir_path.exists():
        raise ValueError(f"Step directory not found: {step_dir}")

    files: List[Path] = []
    if recursive:
        for root, _, filenames in os.walk(step_dir):
            for name in filenames:
                p = Path(root) / name
                name_lower = name.lower()
                if name_lower.endswith(supported_ext):
                    files.append(p)
    else:
        for p in step_dir_path.iterdir():
            if p.is_file() and p.name.lower().endswith(supported_ext):
                files.append(p)

    def _rel_posix(p: Path) -> str:
        return p.relative_to(step_dir_path).as_posix()

    # Apply include/exclude filters
    if include:
        files = [
            p
            for p in files
            if any(fnmatch.fnmatch(_rel_posix(p), pat) for pat in include)
        ]
    if exclude:
        files = [
            p
            for p in files
            if not any(fnmatch.fnmatch(_rel_posix(p), pat) for pat in exclude)
        ]

    files = sorted(files, key=lambda p: _rel_posix(p))

    if max_files is not None:
        max_files_int = int(max_files)
        files = files[:max(0, max_files_int)]

    if not files:
        raise ValueError(
            f"No visualizable artifacts found in {step_dir}. "
            "Try adjusting plot['include'] / plot['exclude']."
        )

    n_files = len(files)
    n_cols = max(1, n_cols)
    n_rows = (n_files + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.5 * n_cols, 4.5 * n_rows),
        squeeze=False,
    )
    style.apply(fig, axes)

    for idx, file_path in enumerate(files):
        ax = axes[idx // n_cols][idx % n_cols]
        rel = _rel_posix(file_path)
        rel_short = rel if len(rel) <= 50 else ("..." + rel[-47:])

        suffix = file_path.name.lower()
        if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
            _ensure_nibabel()
            data, _, _ = _load_nifti(str(file_path))
            z = data.shape[2] // 2 if slice_idx is None else min(int(slice_idx), data.shape[2] - 1)
            slice_data = np.rot90(data[:, :, z])
            ax.imshow(slice_data, cmap=style.get_brain_cmap(), aspect="auto")
        else:
            img = plt.imread(str(file_path))
            ax.imshow(img, aspect="auto")

        ax.set_title(
            rel_short,
            fontsize=style.FONT_SIZES["annotation"],
            color=style.colors["text_secondary"],
        )
        _style_image_axes(ax, style)

    # Hide unused axes
    for idx in range(n_files, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis("off")

    if title is None:
        title = f"Step gallery: {Path(step_dir).name}"
    fig.suptitle(
        title,
        fontsize=style.FONT_SIZES["suptitle"],
        fontweight=style.FONT_WEIGHTS["suptitle"],
        color=style.colors["text_primary"],
    )

    style.finalize_figure(fig)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()

    return fig


# =============================================================================
# INPUT SEQUENCES VISUALIZATION
# =============================================================================

def plot_input_sequences(
    input_dir: str,
    n_cols: int = 4,
    slice_idx: Optional[int] = None,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None
) -> plt.Figure:
    """
    Create a mosaic visualization of all input sequences.
    
    Shows a middle slice from each input sequence in a grid layout.
    
    Args:
        input_dir: Directory containing input NIfTI files
        n_cols: Number of columns in the grid
        slice_idx: Optional specific slice index (default: middle slice)
        style: EBGTrackStyle instance (default: current theme)
        save_path: Optional path to save figure
        show: Whether to display the figure
        title: Optional custom title
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find all NIfTI files
    nifti_files = sorted(
        glob.glob(os.path.join(input_dir, "*.nii.gz")) +
        glob.glob(os.path.join(input_dir, "*.nii"))
    )
    
    if not nifti_files:
        raise ValueError(f"No NIfTI files found in {input_dir}")
    
    n_files = len(nifti_files)
    n_rows = (n_files + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3 * n_cols, 3 * n_rows)
    )
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    style.apply(fig, axes)
    
    for idx, nifti_file in enumerate(nifti_files):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        # Load volume
        data, _, _ = _load_nifti(nifti_file)
        
        # Get slice
        if slice_idx is None:
            z = data.shape[2] // 2
        else:
            z = min(slice_idx, data.shape[2] - 1)
        
        slice_data = np.rot90(data[:, :, z])
        
        # Plot
        ax.imshow(slice_data, cmap=style.get_brain_cmap(), aspect="auto")
        
        # Add filename as label
        filename = os.path.basename(nifti_file)
        ax.set_title(filename[:20] + "..." if len(filename) > 20 else filename,
                    fontsize=style.FONT_SIZES["annotation"],
                    color=style.colors["text_secondary"])
        
        _style_image_axes(ax, style)
    
    # Hide unused axes
    for idx in range(n_files, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis("off")
        axes[row, col].set_facecolor(style.colors["figure_background"])
    
    # Title
    title = title or "Input Sequences"
    fig.suptitle(
        title,
        fontsize=style.FONT_SIZES["suptitle"],
        fontweight=style.FONT_WEIGHTS["suptitle"],
        color=style.colors["text_primary"],
        y=1.02
    )
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# SRR (SUPER RESOLUTION RECONSTRUCTION) VISUALIZATION
# =============================================================================

def plot_srr(
    srr_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    add_crosshairs: bool = True,
    intensity_range: Optional[Tuple[float, float]] = None
) -> plt.Figure:
    """
    Create a three-view visualization of the SRR output.
    
    Shows sagittal, coronal, and axial views centered on the brain.
    
    Args:
        srr_dir: Directory containing SRR output
        style: EBGTrackStyle instance
        save_path: Optional path to save figure
        show: Whether to display the figure
        title: Optional custom title
        add_crosshairs: Whether to add crosshairs indicating center
        intensity_range: Optional (vmin, vmax) for intensity display
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find SRR output file
    srr_files = glob.glob(os.path.join(srr_dir, "*.nii.gz"))
    # Exclude mask files
    srr_files = [f for f in srr_files if "_mask" not in f]
    
    if not srr_files:
        raise ValueError(f"No SRR output found in {srr_dir}")
    
    srr_file = srr_files[0]  # Use first file
    
    # Load volume
    data, affine, zooms = _load_nifti(srr_file)
    
    # Find brain center
    center = _find_brain_center(data)
    
    # Get orthogonal views
    sagittal, coronal, axial = _get_orthogonal_views(data, center)
    
    # Create figure with three panels
    fig, axes = plt.subplots(1, 3, figsize=style.FIGURE_SIZES["three_view"])
    style.apply(fig, axes)
    
    # Determine intensity range
    if intensity_range is None:
        vmin, vmax = np.percentile(data[data > 0], [1, 99])
    else:
        vmin, vmax = intensity_range
    
    views = [
        (sagittal, "SAGITTAL"),
        (coronal, "CORONAL"),
        (axial, "AXIAL")
    ]
    
    for ax, (view_data, label) in zip(axes, views):
        im = ax.imshow(
            view_data, 
            cmap=style.get_brain_cmap(),
            vmin=vmin,
            vmax=vmax,
            aspect="equal"
        )
        
        _style_image_axes(ax, style)
        _add_view_label(ax, label, style)
        
        if add_crosshairs:
            _add_crosshairs(ax, view_data.shape, style)
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.ax.tick_params(colors=style.colors["text_secondary"])
    cbar.outline.set_edgecolor(style.colors["spine_color"])
    cbar.set_label("Intensity", color=style.colors["text_primary"])
    
    # Title
    title = title or "Super Resolution Reconstruction"
    fig.suptitle(
        title,
        fontsize=style.FONT_SIZES["suptitle"],
        fontweight=style.FONT_WEIGHTS["suptitle"],
        color=style.colors["text_primary"],
        y=0.98
    )
    
    # Add voxel size info
    voxel_info = f"Voxel: {zooms[0]:.2f} × {zooms[1]:.2f} × {zooms[2]:.2f} mm"
    fig.text(
        0.5, 0.02, voxel_info,
        ha="center",
        fontsize=style.FONT_SIZES["annotation"],
        color=style.colors["text_muted"]
    )
    
    style.finalize_figure(fig, tight_layout=False)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# MASK EXTRACTION VISUALIZATION
# =============================================================================

def plot_mask_extraction(
    mask_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    overlay_alpha: float = 0.4
) -> plt.Figure:
    """
    Visualize brain mask extraction results.
    
    Shows three views with mask overlaid on the brain volume.
    
    Args:
        mask_dir: Directory containing mask and volume files
        style: EBGTrackStyle instance
        save_path: Optional path to save figure
        show: Whether to display
        title: Optional custom title
        overlay_alpha: Opacity of mask overlay
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find files
    all_files = glob.glob(os.path.join(mask_dir, "*.nii.gz"))
    mask_files = [f for f in all_files if "_mask" in f]
    volume_files = [f for f in all_files if "_mask" not in f]
    
    if not mask_files:
        raise ValueError(f"No mask files found in {mask_dir}")
    
    mask_file = mask_files[0]
    volume_file = volume_files[0] if volume_files else None
    
    # Load data
    mask_data, _, zooms = _load_nifti(mask_file)
    
    if volume_file:
        volume_data, _, _ = _load_nifti(volume_file)
    else:
        volume_data = None
    
    # Find center
    center = _find_brain_center(mask_data, threshold=0.5)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=style.FIGURE_SIZES["three_view"])
    style.apply(fig, axes)
    
    views = ["SAGITTAL", "CORONAL", "AXIAL"]
    
    for idx, (ax, label) in enumerate(zip(axes, views)):
        # Get slice based on view
        if idx == 0:  # Sagittal
            mask_slice = np.rot90(mask_data[center[0], :, :])
            vol_slice = np.rot90(volume_data[center[0], :, :]) if volume_data is not None else None
        elif idx == 1:  # Coronal
            mask_slice = np.rot90(mask_data[:, center[1], :])
            vol_slice = np.rot90(volume_data[:, center[1], :]) if volume_data is not None else None
        else:  # Axial
            mask_slice = np.rot90(mask_data[:, :, center[2]])
            vol_slice = np.rot90(volume_data[:, :, center[2]]) if volume_data is not None else None
        
        # Plot volume if available
        if vol_slice is not None:
            vmin, vmax = np.percentile(vol_slice[vol_slice > 0], [1, 99]) if np.any(vol_slice > 0) else (0, 1)
            ax.imshow(vol_slice, cmap=style.get_brain_cmap(), vmin=vmin, vmax=vmax)
        
        # Create mask overlay
        mask_overlay = np.ma.masked_where(mask_slice < 0.5, mask_slice)
        
        # Plot mask with accent color
        ax.imshow(
            mask_overlay, 
            cmap=ListedColormap([style.ACCENT_TEAL]),
            alpha=overlay_alpha,
            vmin=0, vmax=1
        )
        
        # Add contour
        ax.contour(mask_slice, levels=[0.5], colors=[style.ACCENT_CORAL], linewidths=1.5)
        
        _style_image_axes(ax, style)
        _add_view_label(ax, label, style)
    
    # Title
    title = title or "Brain Mask Extraction"
    fig.suptitle(
        title,
        fontsize=style.FONT_SIZES["suptitle"],
        fontweight=style.FONT_WEIGHTS["suptitle"],
        color=style.colors["text_primary"],
        y=0.98
    )
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=style.ACCENT_TEAL, alpha=overlay_alpha, label="Brain Mask"),
        Patch(facecolor="none", edgecolor=style.ACCENT_CORAL, linewidth=2, label="Mask Boundary")
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=2,
        fontsize=style.FONT_SIZES["legend"],
        framealpha=0.8
    )
    
    style.finalize_figure(fig, tight_layout=False)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# SEGMENTATION VISUALIZATION
# =============================================================================

def plot_segmentation(
    seg_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    seg_type: str = "segmentation",
    overlay_alpha: float = 0.6
) -> plt.Figure:
    """
    Visualize brain segmentation results.
    
    Shows color-coded tissue segmentation in three orthogonal views.
    
    Args:
        seg_dir: Directory containing segmentation files
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        seg_type: Type of segmentation ("segmentation", "hemispheric", "parcellation")
        overlay_alpha: Opacity of segmentation overlay
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find segmentation file
    seg_file = os.path.join(seg_dir, f"{seg_type}.nii.gz")
    if not os.path.exists(seg_file):
        # Try to find any segmentation file
        candidates = glob.glob(os.path.join(seg_dir, "*.nii.gz"))
        if candidates:
            seg_file = candidates[0]
        else:
            raise ValueError(f"No segmentation file found in {seg_dir}")
    
    # Load segmentation
    seg_data, _, zooms = _load_nifti(seg_file)
    seg_data = seg_data.astype(int)
    
    # Find unique labels
    unique_labels = np.unique(seg_data)
    unique_labels = unique_labels[unique_labels > 0]  # Exclude background
    n_labels = len(unique_labels) + 1  # +1 for background
    
    # Create colormap
    seg_cmap = style.get_segmentation_cmap(n_labels)
    
    # Find center
    center = _find_brain_center(seg_data, threshold=0.5)
    
    # Create figure with extra space for colorbar/legend
    fig = plt.figure(figsize=(16, 5))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.1])
    
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cbar_ax = fig.add_subplot(gs[0, 3])
    
    style.apply(fig, axes)
    
    views = ["SAGITTAL", "CORONAL", "AXIAL"]
    
    for idx, (ax, label) in enumerate(zip(axes, views)):
        # Get slice
        if idx == 0:
            seg_slice = np.rot90(seg_data[center[0], :, :])
        elif idx == 1:
            seg_slice = np.rot90(seg_data[:, center[1], :])
        else:
            seg_slice = np.rot90(seg_data[:, :, center[2]])
        
        # Plot segmentation
        im = ax.imshow(
            seg_slice,
            cmap=seg_cmap,
            vmin=0,
            vmax=n_labels - 1,
            interpolation="nearest"
        )
        
        _style_image_axes(ax, style)
        _add_view_label(ax, label, style)
    
    # Colorbar
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.ax.tick_params(colors=style.colors["text_secondary"])
    cbar.outline.set_edgecolor(style.colors["spine_color"])
    cbar.set_label("Label", color=style.colors["text_primary"])
    
    # Title
    title = title or f"Brain Segmentation ({seg_type.capitalize()})"
    fig.suptitle(
        title,
        fontsize=style.FONT_SIZES["suptitle"],
        fontweight=style.FONT_WEIGHTS["suptitle"],
        color=style.colors["text_primary"],
        y=0.98
    )
    
    # Volume info
    total_voxels = np.sum(seg_data > 0)
    voxel_volume = np.prod(zooms)
    total_volume_ml = total_voxels * voxel_volume / 1000
    fig.text(
        0.5, 0.02,
        f"Brain Volume: {total_volume_ml:.1f} mL | {len(unique_labels)} tissue classes",
        ha="center",
        fontsize=style.FONT_SIZES["annotation"],
        color=style.colors["text_muted"]
    )
    
    style.finalize_figure(fig, tight_layout=False)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# STRUCTURES DIVISION VISUALIZATION
# =============================================================================

def plot_structures(
    structures_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    structures_to_show: Optional[List[str]] = None
) -> plt.Figure:
    """
    Visualize divided brain structures.
    
    Shows individual structures (pial, white matter) for both hemispheres.
    
    Args:
        structures_dir: Directory containing structure files
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        structures_to_show: Optional list of structure names to display
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find structure files
    struct_files = glob.glob(os.path.join(structures_dir, "*.nii.gz"))
    
    if not struct_files:
        raise ValueError(f"No structure files found in {structures_dir}")
    
    # Parse structure names
    structures = {}
    for f in struct_files:
        name = os.path.basename(f).replace(".nii.gz", "")
        if structures_to_show is None or name in structures_to_show:
            structures[name] = f
    
    if not structures:
        raise ValueError("No matching structures found")
    
    # Determine grid layout
    n_structs = len(structures)
    n_cols = min(n_structs, 4)
    n_rows = (n_structs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4 * n_cols, 4 * n_rows)
    )
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    style.apply(fig, axes)
    
    # Assign a unique color to each structure (stable across runs: sorted order)
    ordered_items = sorted(structures.items())
    n_structs = len(ordered_items)
    if n_structs <= 20:
        palette = list(plt.get_cmap("tab20").colors)
        colors = [palette[i % len(palette)] for i in range(n_structs)]
    else:
        hsv = plt.get_cmap("hsv", n_structs + 1)
        colors = [hsv(i) for i in range(n_structs)]
    
    for idx, ((name, filepath), color) in enumerate(zip(ordered_items, colors)):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        # Load structure
        data, _, _ = _load_nifti(filepath)

        # Check that the structure mask is not empty
        max_val = float(np.max(data)) if data.size else 0.0
        if max_val <= 0:
            ax.text(
                0.5,
                0.5,
                "EMPTY",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=style.FONT_SIZES["subtitle"],
                color=style.colors["text_muted"],
            )
            _style_image_axes(ax, style)
            display_name = name.replace("_", " ").upper() + " (EMPTY)"
            ax.set_title(
                display_name,
                fontsize=style.FONT_SIZES["subtitle"],
                fontweight="bold",
                color=style.colors["text_muted"],
            )
            continue
        
        # Find center
        center = _find_brain_center(data, threshold=0.5)
        
        # Get axial view
        struct_slice = np.rot90(data[:, :, center[2]])
        
        # Use a unique color for this structure
        cmap = ListedColormap(["none", color])
        
        # Plot
        ax.imshow(
            struct_slice > 0,
            cmap=cmap,
            interpolation="nearest"
        )
        
        # Add contour
        if np.any(struct_slice > 0):
            ax.contour(struct_slice, levels=[0.5], colors=["white"], linewidths=0.5)
        
        _style_image_axes(ax, style)
        
        # Structure name as title
        display_name = name.replace("_", " ").upper()
        ax.set_title(
            display_name,
            fontsize=style.FONT_SIZES["subtitle"],
            fontweight="bold",
            color=color
        )
    
    # Hide unused axes
    for idx in range(n_structs, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis("off")
        axes[row, col].set_facecolor(style.colors["figure_background"])
    
    # Title
    title = title or "Brain Structures Division"
    fig.suptitle(
        title,
        fontsize=style.FONT_SIZES["suptitle"],
        fontweight=style.FONT_WEIGHTS["suptitle"],
        color=style.colors["text_primary"],
        y=1.02
    )
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# SURFACE EXTRACTION VISUALIZATION
# =============================================================================

def plot_surface(
    surface_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    render_3d: bool = False
) -> plt.Figure:
    """
    Visualize extracted brain surfaces.
    
    Shows surface meshes as either 2D projections or 3D renders.
    
    Args:
        surface_dir: Directory containing VTK surface files
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        render_3d: If True and pyvista is available, create 3D rendering
        
    Returns:
        Matplotlib figure
    """
    style = style or EBGTrackStyle()
    
    # Find surface files
    vtk_files = glob.glob(os.path.join(surface_dir, "*.vtk"))
    
    if not vtk_files:
        raise ValueError(f"No VTK surface files found in {surface_dir}")
    
    surfaces = {}
    for f in vtk_files:
        name = os.path.basename(f).replace(".vtk", "")
        surfaces[name] = f
    
    if render_3d and HAS_PYVISTA:
        return _plot_surface_3d(surfaces, style, save_path, show, title)
    else:
        return _plot_surface_2d(surfaces, style, save_path, show, title)


def _plot_surface_2d(
    surfaces: Dict[str, str],
    style: EBGTrackStyle,
    save_path: Optional[str],
    show: bool,
    title: Optional[str]
) -> plt.Figure:
    """Create 2D projections of surfaces."""
    n_surfaces = len(surfaces)
    n_cols = min(n_surfaces, 4)
    n_rows = (n_surfaces + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    style.apply(fig, axes)
    
    surface_colors = {
        "pial_L": style.ACCENT_CORAL,
        "pial_R": style.ACCENT_CORAL,
        "white_L": style.ACCENT_TEAL,
        "white_R": style.ACCENT_TEAL,
    }
    
    for idx, (name, filepath) in enumerate(sorted(surfaces.items())):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        if HAS_PYVISTA:
            # Load mesh
            mesh = pv.read(filepath)
            points = mesh.points
            
            # Project to 2D (XY plane)
            color = surface_colors.get(name, style.ACCENT_GOLD)
            
            ax.scatter(
                points[:, 0], points[:, 1],
                c=color,
                s=0.1,
                alpha=0.5
            )
            
            ax.set_aspect("equal")
        else:
            ax.text(
                0.5, 0.5,
                f"{name}\n(PyVista required)",
                ha="center", va="center",
                transform=ax.transAxes,
                color=style.colors["text_muted"]
            )
        
        _style_image_axes(ax, style)
        
        display_name = name.replace("_", " ").upper()
        color = surface_colors.get(name, style.colors["text_primary"])
        ax.set_title(display_name, fontsize=style.FONT_SIZES["subtitle"],
                    fontweight="bold", color=color)
    
    # Hide unused axes
    for idx in range(n_surfaces, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis("off")
        axes[row, col].set_facecolor(style.colors["figure_background"])
    
    title = title or "Brain Surface Extraction"
    fig.suptitle(title, fontsize=style.FONT_SIZES["suptitle"],
                fontweight=style.FONT_WEIGHTS["suptitle"],
                color=style.colors["text_primary"], y=1.02)
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


def _plot_surface_3d(
    surfaces: Dict[str, str],
    style: EBGTrackStyle,
    save_path: Optional[str],
    show: bool,
    title: Optional[str]
) -> plt.Figure:
    """Create 3D rendering of surfaces using PyVista."""
    # This creates a PyVista rendering and saves it as an image
    # then displays in matplotlib for consistency
    
    plotter = pv.Plotter(off_screen=True)
    
    bg_color = style.colors["figure_background"]
    plotter.set_background(bg_color)
    
    surface_colors = {
        "pial_L": style.ACCENT_CORAL,
        "pial_R": style.ACCENT_CORAL,
        "white_L": style.ACCENT_TEAL,
        "white_R": style.ACCENT_TEAL,
    }
    
    for name, filepath in surfaces.items():
        mesh = pv.read(filepath)
        color = surface_colors.get(name, style.ACCENT_GOLD)
        plotter.add_mesh(mesh, color=color, opacity=0.8)
    
    # Take screenshot
    plotter.camera_position = "xy"
    screenshot = plotter.screenshot(transparent_background=False, return_img=True)
    plotter.close()
    
    # Display in matplotlib
    fig, ax = plt.subplots(figsize=style.FIGURE_SIZES["square"])
    style.apply(fig, ax)
    
    ax.imshow(screenshot)
    _style_image_axes(ax, style)
    
    title = title or "Brain Surface Extraction (3D)"
    fig.suptitle(title, fontsize=style.FONT_SIZES["suptitle"],
                fontweight=style.FONT_WEIGHTS["suptitle"],
                color=style.colors["text_primary"])
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# CORTICAL FEATURES VISUALIZATION
# =============================================================================

def plot_cortical_features(
    cortical_dir: str,
    feature_name: str = "curvature",
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None
) -> plt.Figure:
    """
    Visualize cortical surface features.
    
    Shows feature values mapped onto the cortical surface.
    
    Args:
        cortical_dir: Directory containing cortical feature files
        feature_name: Name of feature to visualize
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        
    Returns:
        Matplotlib figure
    """
    style = style or EBGTrackStyle()
    
    # Find surface files with features
    vtk_files = glob.glob(os.path.join(cortical_dir, "*.vtk"))
    
    if not vtk_files:
        raise ValueError(f"No VTK files found in {cortical_dir}")
    
    # Look for left and right surfaces
    surfaces = {}
    for f in vtk_files:
        name = os.path.basename(f).replace(".vtk", "")
        if "L" in name or "left" in name.lower():
            surfaces["left"] = f
        elif "R" in name or "right" in name.lower():
            surfaces["right"] = f
    
    if not surfaces:
        # Just use available files
        for f in vtk_files[:2]:
            name = os.path.basename(f).replace(".vtk", "")
            surfaces[name] = f
    
    fig, axes = plt.subplots(1, len(surfaces), figsize=(6 * len(surfaces), 5))
    if len(surfaces) == 1:
        axes = [axes]
    
    style.apply(fig, axes)
    
    for ax, (hemi_name, filepath) in zip(axes, sorted(surfaces.items())):
        if HAS_PYVISTA:
            mesh = pv.read(filepath)
            
            # Try to get feature data
            if feature_name in mesh.array_names:
                feature_data = mesh[feature_name]
                
                # Create 2D projection colored by feature
                points = mesh.points
                scatter = ax.scatter(
                    points[:, 0], points[:, 1],
                    c=feature_data,
                    s=0.5,
                    cmap="RdBu_r",
                    alpha=0.7
                )
                
                cbar = fig.colorbar(scatter, ax=ax, shrink=0.6)
                cbar.set_label(feature_name.capitalize(), color=style.colors["text_primary"])
                cbar.ax.tick_params(colors=style.colors["text_secondary"])
            else:
                ax.text(
                    0.5, 0.5,
                    f"Feature '{feature_name}' not found\n"
                    f"Available: {', '.join(mesh.array_names[:5])}...",
                    ha="center", va="center",
                    transform=ax.transAxes,
                    color=style.colors["text_muted"]
                )
        else:
            ax.text(
                0.5, 0.5,
                "PyVista required",
                ha="center", va="center",
                transform=ax.transAxes,
                color=style.colors["text_muted"]
            )
        
        ax.set_aspect("equal")
        _style_image_axes(ax, style)
        
        ax.set_title(
            hemi_name.upper(),
            fontsize=style.FONT_SIZES["subtitle"],
            fontweight="bold",
            color=style.colors["text_primary"]
        )
    
    title = title or f"Cortical Features: {feature_name.capitalize()}"
    fig.suptitle(title, fontsize=style.FONT_SIZES["suptitle"],
                fontweight=style.FONT_WEIGHTS["suptitle"],
                color=style.colors["text_primary"], y=1.02)
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# SUBCORTICAL FEATURES VISUALIZATION
# =============================================================================

def plot_subcortical_features(
    subcortical_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None
) -> plt.Figure:
    """
    Visualize subcortical structure features.
    
    Shows volume/shape metrics for subcortical structures as a bar chart.
    
    Args:
        subcortical_dir: Directory containing subcortical feature files
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        
    Returns:
        Matplotlib figure
    """
    import json
    
    style = style or EBGTrackStyle()
    
    # Find feature JSON file
    json_files = glob.glob(os.path.join(subcortical_dir, "*.json"))
    
    if not json_files:
        raise ValueError(f"No JSON feature files found in {subcortical_dir}")
    
    # Load features
    with open(json_files[0], "r") as f:
        features = json.load(f)
    
    # Create figure
    fig, ax = plt.subplots(figsize=style.FIGURE_SIZES["wide"])
    style.apply(fig, ax)
    
    # Extract structure names and volumes
    structures = list(features.keys())
    volumes = [features[s].get("volume_mm3", 0) for s in structures]
    
    # Sort by volume
    sorted_data = sorted(zip(structures, volumes), key=lambda x: x[1], reverse=True)
    structures, volumes = zip(*sorted_data) if sorted_data else ([], [])
    
    # Create bar chart with gradient colors
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(structures)))
    
    bars = ax.barh(structures, volumes, color=colors)
    
    # Add value labels
    for bar, vol in zip(bars, volumes):
        ax.text(
            bar.get_width() + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{vol:.1f}",
            va="center",
            fontsize=style.FONT_SIZES["annotation"],
            color=style.colors["text_secondary"]
        )
    
    ax.set_xlabel("Volume (mm³)", fontsize=style.FONT_SIZES["axis_label"])
    ax.set_ylabel("Structure", fontsize=style.FONT_SIZES["axis_label"])
    
    # Add grid only on x-axis
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.yaxis.grid(False)
    
    title = title or "Subcortical Structure Volumes"
    ax.set_title(title, fontsize=style.FONT_SIZES["title"],
                fontweight=style.FONT_WEIGHTS["title"],
                color=style.colors["text_primary"])
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


# =============================================================================
# PREPROCESSING STEP VISUALIZATIONS
# =============================================================================

def plot_bias_field_correction(
    bfc_dir: str,
    input_dir: Optional[str] = None,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None
) -> plt.Figure:
    """
    Visualize bias field correction results.
    
    Shows before/after comparison if input directory is provided.
    
    Args:
        bfc_dir: Directory containing bias-corrected files
        input_dir: Optional directory with original files for comparison
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find corrected files
    bfc_files = sorted(glob.glob(os.path.join(bfc_dir, "*_bfc.nii.gz")))
    
    if not bfc_files:
        raise ValueError(f"No bias-corrected files found in {bfc_dir}")
    
    # Use first file
    bfc_file = bfc_files[0]
    bfc_data, _, zooms = _load_nifti(bfc_file)
    
    # Try to find corresponding input file
    input_data = None
    if input_dir:
        base_name = os.path.basename(bfc_file).replace("_bfc.nii.gz", "")
        input_candidates = glob.glob(os.path.join(input_dir, f"{base_name}*.nii.gz"))
        input_candidates = [f for f in input_candidates if "_bfc" not in f]
        if input_candidates:
            input_data, _, _ = _load_nifti(input_candidates[0])
    
    # Determine layout
    n_cols = 2 if input_data is not None else 1
    
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]
    
    style.apply(fig, axes)
    
    # Get center slice
    z = bfc_data.shape[2] // 2
    
    if input_data is not None:
        # Before
        ax_before = axes[0]
        slice_before = np.rot90(input_data[:, :, z])
        vmin, vmax = np.percentile(slice_before[slice_before > 0], [1, 99])
        ax_before.imshow(slice_before, cmap=style.get_brain_cmap(), vmin=vmin, vmax=vmax)
        _style_image_axes(ax_before, style)
        _add_view_label(ax_before, "BEFORE", style)
        
        # After
        ax_after = axes[1]
        slice_after = np.rot90(bfc_data[:, :, z])
        ax_after.imshow(slice_after, cmap=style.get_brain_cmap(), vmin=vmin, vmax=vmax)
        _style_image_axes(ax_after, style)
        _add_view_label(ax_after, "AFTER", style)
    else:
        # Just show corrected
        slice_data = np.rot90(bfc_data[:, :, z])
        vmin, vmax = np.percentile(slice_data[slice_data > 0], [1, 99])
        axes[0].imshow(slice_data, cmap=style.get_brain_cmap(), vmin=vmin, vmax=vmax)
        _style_image_axes(axes[0], style)
        _add_view_label(axes[0], "CORRECTED", style)
    
    title = title or "Bias Field Correction"
    fig.suptitle(title, fontsize=style.FONT_SIZES["suptitle"],
                fontweight=style.FONT_WEIGHTS["suptitle"],
                color=style.colors["text_primary"])
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


def plot_brain_extraction(
    extraction_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None
) -> plt.Figure:
    """
    Visualize brain extraction (mask generation) results.
    
    Alias for plot_mask_extraction for preprocessing pipeline.
    """
    return plot_mask_extraction(
        extraction_dir, style=style, save_path=save_path,
        show=show, title=title or "Brain Extraction (Preprocessing)"
    )


def plot_cropping(
    crop_dir: str,
    original_dir: Optional[str] = None,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None
) -> plt.Figure:
    """
    Visualize volume cropping results.
    
    Shows the cropped volume with bounding box indicator.
    
    Args:
        crop_dir: Directory containing cropped files
        original_dir: Optional directory with original files
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find cropped files
    crop_files = sorted(glob.glob(os.path.join(crop_dir, "*_cropped.nii.gz")))
    
    if not crop_files:
        # Try any nifti file
        crop_files = sorted(glob.glob(os.path.join(crop_dir, "*.nii.gz")))
    
    if not crop_files:
        raise ValueError(f"No cropped files found in {crop_dir}")
    
    crop_file = crop_files[0]
    crop_data, _, zooms = _load_nifti(crop_file)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=style.FIGURE_SIZES["three_view"])
    style.apply(fig, axes)
    
    center = _find_brain_center(crop_data)
    views = [
        ("SAGITTAL", np.rot90(crop_data[center[0], :, :])),
        ("CORONAL", np.rot90(crop_data[:, center[1], :])),
        ("AXIAL", np.rot90(crop_data[:, :, center[2]]))
    ]
    
    for ax, (label, view_data) in zip(axes, views):
        vmin, vmax = np.percentile(view_data[view_data > 0], [1, 99]) if np.any(view_data > 0) else (0, 1)
        ax.imshow(view_data, cmap=style.get_brain_cmap(), vmin=vmin, vmax=vmax)
        
        # Add crop box indicator
        h, w = view_data.shape
        rect = Rectangle(
            (0, 0), w, h,
            linewidth=2,
            edgecolor=style.ACCENT_GOLD,
            facecolor="none",
            linestyle="--"
        )
        ax.add_patch(rect)
        
        _style_image_axes(ax, style)
        _add_view_label(ax, label, style)
    
    title = title or "Volume Cropping"
    fig.suptitle(title, fontsize=style.FONT_SIZES["suptitle"],
                fontweight=style.FONT_WEIGHTS["suptitle"],
                color=style.colors["text_primary"])
    
    # Dimension info
    dim_info = f"Cropped dimensions: {crop_data.shape[0]} × {crop_data.shape[1]} × {crop_data.shape[2]}"
    fig.text(0.5, 0.02, dim_info, ha="center",
            fontsize=style.FONT_SIZES["annotation"],
            color=style.colors["text_muted"])
    
    style.finalize_figure(fig, tight_layout=False)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig


def plot_registration(
    registration_dir: str,
    style: Optional[EBGTrackStyle] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    title: Optional[str] = None,
    max_slices: int = 16
) -> plt.Figure:
    """
    Visualize registration results.
    
    Shows a mosaic of registered slices.
    
    Args:
        registration_dir: Directory containing registered slices
        style: EBGTrackStyle instance
        save_path: Optional path to save
        show: Whether to display
        title: Optional custom title
        max_slices: Maximum number of slices to show
        
    Returns:
        Matplotlib figure
    """
    _ensure_nibabel()
    style = style or EBGTrackStyle()
    
    # Find registered files
    slice_files = sorted(glob.glob(os.path.join(registration_dir, "*.nii.gz")))
    
    if not slice_files:
        raise ValueError(f"No registered slices found in {registration_dir}")
    
    # Limit number of slices
    slice_files = slice_files[:max_slices]
    n_slices = len(slice_files)
    
    # Calculate grid
    n_cols = min(4, n_slices)
    n_rows = (n_slices + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    style.apply(fig, axes)
    
    for idx, slice_file in enumerate(slice_files):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        # Load slice
        data, _, _ = _load_nifti(slice_file)
        
        # Handle 3D or 2D data
        if data.ndim == 3:
            # Take middle slice if 3D
            slice_data = data[:, :, data.shape[2] // 2]
        else:
            slice_data = data
        
        slice_data = np.rot90(slice_data)
        
        # Plot
        vmin, vmax = np.percentile(slice_data[slice_data > 0], [1, 99]) if np.any(slice_data > 0) else (0, 1)
        ax.imshow(slice_data, cmap=style.get_brain_cmap(), vmin=vmin, vmax=vmax)
        
        _style_image_axes(ax, style)
        
        # Slice index
        ax.text(
            0.02, 0.02, f"#{idx + 1}",
            transform=ax.transAxes,
            fontsize=style.FONT_SIZES["annotation"],
            color=style.ACCENT_TEAL,
            va="bottom"
        )
    
    # Hide unused axes
    for idx in range(n_slices, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis("off")
        axes[row, col].set_facecolor(style.colors["figure_background"])
    
    title = title or f"Registered Slices ({n_slices} shown)"
    fig.suptitle(title, fontsize=style.FONT_SIZES["suptitle"],
                fontweight=style.FONT_WEIGHTS["suptitle"],
                color=style.colors["text_primary"], y=1.02)
    
    style.finalize_figure(fig)
    
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    
    if show:
        plt.show()
    
    return fig
