"""
EBGTrack Visualizations Package
================================

A comprehensive visualization module for brain imaging pipeline outputs.
Provides consistent, publication-ready plots with a distinctive EBGTrack style.

Features:
    - Dark and light theme support
    - Consistent styling across all plot types
    - Step-specific visualizations
    - Easy integration with Subject and ScanSet classes
    
Example:
    >>> from ebgtrack import Subject
    >>> subject = Subject("sub001")
    >>> subject.fetal.plot(scan_id="scan_01", step=SRRStep)
"""

from .style import EBGTrackStyle, set_theme, get_current_theme, ThemeType
from .plotter import SubjectPlotter, ScanPlotter, quick_plot
from .step_plots import (
    plot_srr,
    plot_segmentation,
    plot_mask_extraction,
    plot_structures,
    plot_surface,
    plot_cortical_features,
    plot_subcortical_features,
    plot_bias_field_correction,
    plot_brain_extraction,
    plot_cropping,
    plot_registration,
    plot_input_sequences,
)

__all__ = [
    # Style
    "EBGTrackStyle",
    "set_theme",
    "get_current_theme",
    "ThemeType",
    # Plotter
    "SubjectPlotter",
    "ScanPlotter",
    "quick_plot",
    # Step plots
    "plot_srr",
    "plot_segmentation",
    "plot_mask_extraction",
    "plot_structures",
    "plot_surface",
    "plot_cortical_features",
    "plot_subcortical_features",
    "plot_bias_field_correction",
    "plot_brain_extraction",
    "plot_cropping",
    "plot_registration",
    "plot_input_sequences",
]
