"""
EBGTrack Subject Plotter
========================

High-level plotting interface that integrates with Subject and ScanSet classes.
Provides the `.plot()` method for easy visualization of pipeline outputs.

Usage:
    >>> subject = Subject("sub001")
    >>> subject.fetal.plot(scan_id="scan_01", step=SRRStep)
    >>> subject.fetal.plot(scan_id="scan_01", step="segmentation")
"""

import os
from typing import Optional, Union, Type, Dict, Any, List, Mapping
import matplotlib.pyplot as plt

from .style import EBGTrackStyle, ThemeType, get_current_theme
from . import step_plots
from ..utils.exceptions import ValidationError

# Import step classes to get their STEP_NAME constants
from ..core.pipeline.pipeline_steps import (
    InputSequencesStep, SRRStep, BrainMaskExtractionStep,
    BrainVolumeExtractionStep, AtlasRegistrationStep, SegmentationStep, StructuresDivisionStep,
    SurfaceExtractionStep, CorticalFeaturesStep, SubcorticalFeaturesStep
)
from ..preprocessing.pipeline_steps import (
    BiasFieldCorrectionStep, PreprocessingBrainMaskExtractionStep,
    PreprocessingBrainVolumeExtractionStep, CroppingStep
)


# Step name to plot function mapping - using STEP_NAME constants
STEP_PLOT_MAPPING = {
    # Core pipeline steps
    InputSequencesStep.STEP_NAME: step_plots.plot_input_sequences,
    SRRStep.STEP_NAME: step_plots.plot_srr,
    BrainMaskExtractionStep.STEP_NAME: step_plots.plot_brain_extraction,
    BrainVolumeExtractionStep.STEP_NAME: step_plots.plot_mask_extraction,
    AtlasRegistrationStep.STEP_NAME: step_plots.plot_srr,
    SegmentationStep.STEP_NAME: step_plots.plot_segmentation,
    StructuresDivisionStep.STEP_NAME: step_plots.plot_structures,
    SurfaceExtractionStep.STEP_NAME: step_plots.plot_surface,
    CorticalFeaturesStep.STEP_NAME: step_plots.plot_cortical_features,
    SubcorticalFeaturesStep.STEP_NAME: step_plots.plot_subcortical_features,
    # Preprocessing steps
    BiasFieldCorrectionStep.STEP_NAME: step_plots.plot_bias_field_correction,
    PreprocessingBrainMaskExtractionStep.STEP_NAME: step_plots.plot_brain_extraction,
    PreprocessingBrainVolumeExtractionStep.STEP_NAME: step_plots.plot_mask_extraction,
    CroppingStep.STEP_NAME: step_plots.plot_cropping,
}

# Friendly aliases
STEP_ALIASES = {
    "srr": SRRStep.STEP_NAME,
    "super_resolution": SRRStep.STEP_NAME,
    "mask": BrainMaskExtractionStep.STEP_NAME,
    "mask_extraction": BrainVolumeExtractionStep.STEP_NAME,
    "atlas": AtlasRegistrationStep.STEP_NAME,
    "atlas_registration": AtlasRegistrationStep.STEP_NAME,
    "segmentation": SegmentationStep.STEP_NAME,
    "seg": SegmentationStep.STEP_NAME,
    "structures": StructuresDivisionStep.STEP_NAME,
    "surface": SurfaceExtractionStep.STEP_NAME,
    "surfaces": SurfaceExtractionStep.STEP_NAME,
    "cortical": CorticalFeaturesStep.STEP_NAME,
    "subcortical": SubcorticalFeaturesStep.STEP_NAME,
    "input": InputSequencesStep.STEP_NAME,
    "inputs": InputSequencesStep.STEP_NAME,
    "bias_field": BiasFieldCorrectionStep.STEP_NAME,
    "bfc": BiasFieldCorrectionStep.STEP_NAME,
    "crop": CroppingStep.STEP_NAME,
    "cropping": CroppingStep.STEP_NAME,
    "registration": AtlasRegistrationStep.STEP_NAME,
    "reg": AtlasRegistrationStep.STEP_NAME,
}


def _resolve_step_name(step: Union[str, Type]) -> str:
    """
    Resolve a step specification to a canonical step name.
    
    Args:
        step: Step class or string name
        
    Returns:
        Canonical step name string
    """
    if isinstance(step, type):
        # It's a class, get its STEP_NAME
        if hasattr(step, "STEP_NAME"):
            return step.STEP_NAME
        else:
            return step.__name__.lower().replace("step", "")
    
    step_str = str(step).lower().replace("-", "_")
    
    # Check aliases first
    if step_str in STEP_ALIASES:
        return STEP_ALIASES[step_str]
    
    # Check if it's a direct match
    if step_str in STEP_PLOT_MAPPING:
        return step_str
    
    # Try to find partial match
    for name in STEP_PLOT_MAPPING:
        if step_str in name or name in step_str:
            return name
    
    raise ValidationError(
        f"Unknown step: {step}. "
        f"Available steps: {list(STEP_PLOT_MAPPING.keys())}"
    )


class ScanPlotter:
    """
    Plotter for individual scans.
    
    Provides visualization methods for a single scan's pipeline outputs.
    
    Attributes:
        scan: The Scan object
        base_dir: Base directory containing scan data
        style: EBGTrackStyle instance
    """
    
    def __init__(
        self,
        scan,  # Scan object
        style: Optional[EBGTrackStyle] = None
    ):
        """
        Initialize scan plotter.
        
        Args:
            scan: Scan object
            style: Optional EBGTrackStyle instance
        """
        self.scan = scan
        self.style = style or EBGTrackStyle()
    
    def plot(
        self,
        step: Union[
            str,
            Type,
            Mapping[Union[str, Type], Optional[Dict[str, Any]]],
        ],
        save_path: Optional[str] = None,
        show: bool = True,
        title: Optional[str] = None,
        **kwargs
    ) -> Union[plt.Figure, Dict[str, plt.Figure]]:
        """
        Create visualizations for one or more pipeline steps.
        
        Args:
            step:
                - Single step (class or string): plots *all* files found in that step output
                  directory (recursively). This is the recommended default when step
                  directories contain many companion files.
                - Dict of {step: plot_config}: plot one or more steps with per-step
                  configuration. Each value is a dict.

                Supported plot_config keys:
                    - mode: "all" (default) or "classic" (use the previous step-specific plot)
                    - include: list[str] glob patterns (matched on relative path)
                    - exclude: list[str] glob patterns (matched on relative path)
                    - recursive: bool (default True)
                    - max_files: int | None
                    - n_cols: int (default 3)
                    - slice_idx: int | None (for NIfTI volumes)

            save_path:
                Optional path to save the figure. When plotting multiple steps (dict input),
                save_path must be a directory; figures are saved as "<step_name>.png".
            show: Whether to display the figure
            title: Optional custom title
            **kwargs: Additional arguments passed to the plot function
            
        Returns:
            Matplotlib figure
            
        Example:
            >>> plotter.plot(SRRStep)
            >>> plotter.plot("segmentation")
            >>> plotter.plot("srr", save_path="output.png")
        """
        if isinstance(step, Mapping):
            if save_path is not None and os.path.splitext(save_path)[1]:
                raise ValidationError(
                    "When plotting multiple steps, save_path must be a directory (not a file)."
                )
            save_dir = save_path
            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)

            figures: Dict[str, plt.Figure] = {}
            for step_item, plot_config in step.items():
                step_name = _resolve_step_name(step_item)
                fig = self._plot_single_step(
                    step_name=step_name,
                    save_path=(os.path.join(save_dir, f"{step_name}.png") if save_dir else None),
                    show=show,
                    title=title,
                    plot_config=plot_config or {},
                    **kwargs,
                )
                figures[step_name] = fig
            return figures

        step_name = _resolve_step_name(step)
        
        return self._plot_single_step(
            step_name=step_name,
            save_path=save_path,
            show=show,
            title=title,
            plot_config={},
            **kwargs,
        )

    def _plot_single_step(
        self,
        step_name: str,
        save_path: Optional[str],
        show: bool,
        title: Optional[str],
        plot_config: Dict[str, Any],
        **kwargs,
    ) -> plt.Figure:
        # Step-specific defaults
        plot_config = dict(plot_config or {})
        if "mode" not in plot_config:
            if step_name == "structures_division":
                # Structures are best represented with the dedicated plot
                plot_config["mode"] = "classic"
            else:
                plot_config["mode"] = "all"

        mode = str(plot_config.get("mode", "all")).lower()

        # Get the appropriate directory
        step_dir = self.scan.dirs.get(step_name) or self.scan.preprocessing_dirs.get(step_name)
        if step_dir is None or not os.path.exists(step_dir):
            raise ValidationError(
                f"Directory for step '{step_name}' not found. Expected: {step_dir}"
            )

        # Build title with scan info
        if title is None:
            age_str = f" (GA: {self.scan.gestational_age:.1f}w)" if self.scan.gestational_age else ""
            title = f"{step_name.replace('_', ' ').title()}{age_str}"

        if mode == "classic":
            if step_name not in STEP_PLOT_MAPPING:
                raise ValidationError(f"No classic visualization available for step: {step_name}")
            plot_func = STEP_PLOT_MAPPING[step_name]
            return plot_func(
                step_dir,
                style=self.style,
                save_path=save_path,
                show=show,
                title=title,
                **kwargs,
            )

        # Default: gallery of *all* artifacts in the step directory
        # Segmentation produces many companion files; only show the key outputs by default.
        if step_name == "brain_segmentation" and "include" not in plot_config and "exclude" not in plot_config:
            plot_config["include"] = [
                "**/segmentation.nii.gz",
                "**/segmentation.nii",
                "**/hemispheric.nii.gz",
                "**/hemispheric.nii",
                "**/parcellation.nii.gz",
                "**/parcellation.nii",
            ]
            plot_config.setdefault("max_files", 3)
            plot_config.setdefault("n_cols", 3)

        try:
            return step_plots.plot_step_gallery(
                step_dir,
                plot=plot_config,
                style=self.style,
                save_path=save_path,
                show=show,
                title=title,
            )
        except ValueError:
            # If filters were too strict (e.g., expected files missing), fall back to a full scan.
            fallback_plot = dict(plot_config)
            fallback_plot.pop("include", None)
            fallback_plot.pop("exclude", None)
            fallback_plot.pop("max_files", None)
            return step_plots.plot_step_gallery(
                step_dir,
                plot=fallback_plot,
                style=self.style,
                save_path=save_path,
                show=show,
                title=title,
            )
    
    def plot_overview(
        self,
        steps: Optional[List[Union[str, Type]]] = None,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> plt.Figure:
        """
        Create an overview figure showing multiple pipeline steps.
        
        Args:
            steps: List of steps to include (default: all available)
            save_path: Optional path to save
            show: Whether to display
            
        Returns:
            Matplotlib figure with subplots
        """
        if steps is None:
            # Find all available steps
            steps = []
            for step_name in STEP_PLOT_MAPPING:
                step_dir = self.scan.dirs.get(step_name)
                if step_dir and os.path.exists(step_dir):
                    steps.append(step_name)
                else:
                    # Check preprocessing dirs
                    step_dir = self.scan.preprocessing_dirs.get(step_name)
                    if step_dir and os.path.exists(step_dir):
                        steps.append(step_name)
        
        if not steps:
            raise ValidationError("No pipeline outputs found to visualize")
        
        # Create a summary figure
        # This is a simplified overview - each step gets one representative slice
        n_steps = len(steps)
        n_cols = min(n_steps, 3)
        n_rows = (n_steps + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5 * n_cols, 5 * n_rows)
        )
        
        if n_rows == 1 and n_cols == 1:
            axes = [[axes]]
        elif n_rows == 1:
            axes = [axes]
        elif n_cols == 1:
            axes = [[ax] for ax in axes]
        
        self.style.apply(fig, axes)
        
        for idx, step in enumerate(steps):
            row, col = idx // n_cols, idx % n_cols
            ax = axes[row][col]
            
            step_name = _resolve_step_name(step)
            
            # Add a placeholder or simple representation
            ax.text(
                0.5, 0.5,
                step_name.replace("_", "\n").upper(),
                ha="center", va="center",
                fontsize=self.style.FONT_SIZES["subtitle"],
                fontweight="bold",
                color=self.style.colors["text_primary"],
                transform=ax.transAxes
            )
            ax.set_facecolor(self.style.colors["axes_background"])
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Hide unused axes
        for idx in range(n_steps, n_rows * n_cols):
            row, col = idx // n_cols, idx % n_cols
            axes[row][col].axis("off")
        
        age_str = f" (GA: {self.scan.gestational_age:.1f}w)" if self.scan.gestational_age else ""
        fig.suptitle(
            f"Pipeline Overview - {self.scan.scan_id}{age_str}",
            fontsize=self.style.FONT_SIZES["suptitle"],
            fontweight=self.style.FONT_WEIGHTS["suptitle"],
            color=self.style.colors["text_primary"]
        )
        
        self.style.finalize_figure(fig)
        
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        
        if show:
            plt.show()
        
        return fig
    
    def available_steps(self) -> List[str]:
        """
        Get list of pipeline steps that have data available.
        
        Returns:
            List of step names with available data
        """
        available = []
        
        for step_name in STEP_PLOT_MAPPING:
            step_dir = self.scan.dirs.get(step_name)
            if step_dir and os.path.exists(step_dir):
                available.append(step_name)
            else:
                step_dir = self.scan.preprocessing_dirs.get(step_name)
                if step_dir and os.path.exists(step_dir):
                    available.append(step_name)
        
        return available


class SubjectPlotter:
    """
    Plotter for subjects with multiple scans.
    
    Provides visualization methods across all scans of a subject.
    """
    
    def __init__(
        self,
        scan_set,  # ScanSet object
        style: Optional[EBGTrackStyle] = None
    ):
        """
        Initialize subject plotter.
        
        Args:
            scan_set: ScanSet object (fetal or neonatal)
            style: Optional EBGTrackStyle instance
        """
        self.scan_set = scan_set
        self.style = style or EBGTrackStyle()
    
    def plot(
        self,
        scan_id: str,
        step: Union[
            str,
            Type,
            Mapping[Union[str, Type], Optional[Dict[str, Any]]],
        ],
        save_path: Optional[str] = None,
        show: bool = True,
        title: Optional[str] = None,
        **kwargs
    ) -> Union[plt.Figure, Dict[str, plt.Figure]]:
        """
        Create visualizations for a specific scan and one or more pipeline steps.
        
        Args:
            scan_id: ID of the scan to visualize
            step: Pipeline step class or string name
            save_path: Optional path to save the figure
            show: Whether to display the figure
            title: Optional custom title
            **kwargs: Additional arguments passed to the plot function
            
        Returns:
            Matplotlib figure (single step) or dict of {step_name: figure} (dict input)
            
        Example:
            >>> subject.fetal.plot(scan_id="scan_01", step=SRRStep)
            >>> subject.fetal.plot(scan_id="scan_01", step="segmentation")
        """
        # Get the scan
        scan = self.scan_set.scans.get(scan_id)
        if scan is None:
            available = list(self.scan_set.scans.keys())
            raise ValidationError(
                f"Scan '{scan_id}' not found. Available scans: {available}"
            )
        
        # Create a ScanPlotter for this scan
        scan_plotter = ScanPlotter(scan, style=self.style)
        
        return scan_plotter.plot(
            step=step,
            save_path=save_path,
            show=show,
            title=title,
            **kwargs
        )
    
    def plot_all_scans(
        self,
        step: Union[str, Type],
        save_path: Optional[str] = None,
        show: bool = True,
        title: Optional[str] = None,
        **kwargs
    ) -> plt.Figure:
        """
        Create a visualization comparing the same step across all scans.
        
        Args:
            step: Pipeline step to visualize
            save_path: Optional path to save
            show: Whether to display
            title: Optional custom title
            **kwargs: Additional arguments
            
        Returns:
            Matplotlib figure
        """
        scans = list(self.scan_set.scans.values())
        
        if not scans:
            raise ValidationError("No scans available to visualize")
        
        step_name = _resolve_step_name(step)
        
        n_scans = len(scans)
        n_cols = min(n_scans, 4)
        n_rows = (n_scans + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5 * n_cols, 5 * n_rows)
        )
        
        if n_rows == 1 and n_cols == 1:
            axes = [[axes]]
        elif n_rows == 1:
            axes = [axes]
        elif n_cols == 1:
            axes = [[ax] for ax in axes]
        
        self.style.apply(fig, axes)
        
        for idx, scan in enumerate(scans):
            row, col = idx // n_cols, idx % n_cols
            ax = axes[row][col]
            
            step_dir = scan.dirs.get(step_name)
            if step_dir is None:
                step_dir = scan.preprocessing_dirs.get(step_name)
            
            if step_dir and os.path.exists(step_dir):
                # Show a representative image
                # For now, just show placeholder with scan info
                age_str = f"GA: {scan.gestational_age:.1f}w" if scan.gestational_age else "Age: N/A"
                ax.text(
                    0.5, 0.5,
                    f"{scan.scan_id}\n{age_str}",
                    ha="center", va="center",
                    fontsize=self.style.FONT_SIZES["subtitle"],
                    color=self.style.colors["text_primary"],
                    transform=ax.transAxes
                )
            else:
                ax.text(
                    0.5, 0.5,
                    f"{scan.scan_id}\n(No data)",
                    ha="center", va="center",
                    fontsize=self.style.FONT_SIZES["subtitle"],
                    color=self.style.colors["text_muted"],
                    transform=ax.transAxes
                )
            
            ax.set_facecolor(self.style.colors["axes_background"])
            ax.set_xticks([])
            ax.set_yticks([])
        
        # Hide unused axes
        for idx in range(n_scans, n_rows * n_cols):
            row, col = idx // n_cols, idx % n_cols
            axes[row][col].axis("off")
        
        title = title or f"{step_name.replace('_', ' ').title()} - All Scans"
        fig.suptitle(
            title,
            fontsize=self.style.FONT_SIZES["suptitle"],
            fontweight=self.style.FONT_WEIGHTS["suptitle"],
            color=self.style.colors["text_primary"]
        )
        
        self.style.finalize_figure(fig)
        
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
        
        if show:
            plt.show()
        
        return fig
    
    def get_scan_plotter(self, scan_id: str) -> ScanPlotter:
        """
        Get a ScanPlotter for a specific scan.
        
        Args:
            scan_id: ID of the scan
            
        Returns:
            ScanPlotter instance
        """
        scan = self.scan_set.scans.get(scan_id)
        if scan is None:
            raise ValidationError(f"Scan '{scan_id}' not found")
        
        return ScanPlotter(scan, style=self.style)
    
    def list_scans(self) -> Dict[str, Any]:
        """
        List all scans with basic info.
        
        Returns:
            Dictionary mapping scan_id to scan info
        """
        info = {}
        for scan_id, scan in self.scan_set.scans.items():
            info[scan_id] = {
                "gestational_age": scan.gestational_age,
                "postnatal_age": scan.postnatal_age,
                "modality": scan.modality.value if scan.modality else None,
                "needs_reconstruction": scan.needs_reconstruction,
            }
        return info


# =============================================================================
# Convenience function for quick plotting
# =============================================================================

def quick_plot(
    directory: str,
    step: Union[str, Type],
    theme: Union[ThemeType, str] = ThemeType.DARK,
    save_path: Optional[str] = None,
    show: bool = True,
    **kwargs
) -> plt.Figure:
    """
    Quick one-liner for plotting step outputs without creating Subject objects.
    
    Args:
        directory: Directory containing step outputs
        step: Pipeline step name or class
        theme: Theme to use
        save_path: Optional path to save
        show: Whether to display
        **kwargs: Additional arguments
        
    Returns:
        Matplotlib figure
        
    Example:
        >>> quick_plot("/path/to/brain_srr", "srr")
        >>> quick_plot("/path/to/brain_segmentation", SRRStep, theme="light")
    """
    if isinstance(theme, str):
        theme = ThemeType(theme.lower())
    
    style = EBGTrackStyle(theme)
    
    step_name = _resolve_step_name(step)
    
    if step_name not in STEP_PLOT_MAPPING:
        raise ValidationError(f"Unknown step: {step_name}")
    
    plot_func = STEP_PLOT_MAPPING[step_name]
    
    return plot_func(
        directory,
        style=style,
        save_path=save_path,
        show=show,
        **kwargs
    )
