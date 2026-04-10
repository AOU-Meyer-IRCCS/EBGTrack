"""
EBGTrack Style Configuration
============================

Defines the distinctive EBGTrack visual style for all plots.
Supports dark and light themes with consistent typography and colors.

Style characteristics:
    - Serif fonts (Georgia/Palatino) for academic/medical aesthetic
    - Anthracite gray background with white text (dark theme)
    - Clean white background with black text (light theme)
    - Signature coral/teal accent colors
    - Subtle grid with reduced opacity
    - Rounded corners on legends and colorbars
"""

from enum import Enum
from typing import Dict, Any, Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# Import optional dependencies
from ..utils.optional_imports import sns, HAS_SEABORN


class ThemeType(Enum):
    """Available theme types."""
    DARK = "dark"
    LIGHT = "light"


# Current global theme
_CURRENT_THEME: ThemeType = ThemeType.DARK


def get_current_theme() -> ThemeType:
    """Get the current global theme."""
    return _CURRENT_THEME


def set_theme(theme: Union[ThemeType, str]) -> None:
    """
    Set the global theme for all EBGTrack plots.
    
    Args:
        theme: ThemeType enum or string ('dark' or 'light')
    """
    global _CURRENT_THEME
    
    if isinstance(theme, str):
        theme = ThemeType(theme.lower())
    
    _CURRENT_THEME = theme
    
    # Apply the theme to matplotlib
    style = EBGTrackStyle(theme)
    style.apply_global()


class EBGTrackStyle:
    """
    EBGTrack distinctive visual style configuration.
    
    This class defines all visual parameters for creating consistent,
    publication-ready plots with a unique EBGTrack identity.
    
    Attributes:
        theme: The current theme (dark or light)
        
    Example:
        >>> style = EBGTrackStyle(ThemeType.DARK)
        >>> style.apply_global()  # Apply to all plots
        >>> style.apply(fig, ax)  # Apply to specific figure
    """
    
    # =========================================================================
    # SIGNATURE COLORS - The EBGTrack identity
    # =========================================================================
    
    # Primary accent colors (used for highlights, important elements)
    ACCENT_CORAL = "#FF6B6B"       # Warm coral - primary accent
    ACCENT_TEAL = "#4ECDC4"        # Cool teal - secondary accent
    ACCENT_GOLD = "#FFD93D"        # Warm gold - tertiary accent
    ACCENT_PURPLE = "#9B59B6"      # Rich purple - quaternary accent
    
    # Brain tissue colors (consistent across all visualizations)
    BRAIN_COLORS = {
        "csf": "#3498DB",           # Blue for CSF
        "gray_matter": "#95A5A6",   # Gray for cortical gray matter
        "white_matter": "#ECF0F1",  # Near-white for white matter
        "deep_gray": "#7F8C8D",     # Darker gray for deep nuclei
        "cerebellum": "#E74C3C",    # Red for cerebellum
        "brainstem": "#9B59B6",     # Purple for brainstem
        "ventricles": "#1ABC9C",    # Teal for ventricles
        "corpus_callosum": "#F39C12", # Orange for corpus callosum
    }
    
    # Sequential colormaps for intensity images
    CMAP_BRAIN_DARK = "bone"
    CMAP_BRAIN_LIGHT = "gray"
    
    # Fonts - Using widely available serif fonts for medical/academic feel
    # Priority order ensures cross-platform compatibility
    FONT_FAMILY = ["Palatino Linotype", "Palatino", "Georgia", "Times New Roman", "serif"]
    
    # =========================================================================
    # THEME-SPECIFIC COLORS
    # =========================================================================
    
    THEMES = {
        ThemeType.DARK: {
            # Background colors
            "background": "#2C3E50",       # Anthracite/slate gray
            "figure_background": "#2C3E50",
            "axes_background": "#34495E",   # Slightly lighter for contrast
            
            # Text colors
            "text_primary": "#FFFFFF",      # White
            "text_secondary": "#BDC3C7",    # Light gray
            "text_muted": "#7F8C8D",         # Muted gray
            
            # Grid and borders
            "grid_color": "#7F8C8D",
            "grid_alpha": 0.3,
            "spine_color": "#95A5A6",
            "spine_alpha": 0.5,
            
            # Colorbar
            "cbar_outline": "#FFFFFF",
            
            # Image colormap
            "brain_cmap": "bone",
        },
        ThemeType.LIGHT: {
            # Background colors
            "background": "#FFFFFF",        # Pure white
            "figure_background": "#FAFAFA",  # Very light gray
            "axes_background": "#FFFFFF",
            
            # Text colors
            "text_primary": "#2C3E50",      # Dark anthracite
            "text_secondary": "#5D6D7E",    # Medium gray
            "text_muted": "#95A5A6",         # Light gray
            
            # Grid and borders
            "grid_color": "#BDC3C7",
            "grid_alpha": 0.5,
            "spine_color": "#5D6D7E",
            "spine_alpha": 0.7,
            
            # Colorbar
            "cbar_outline": "#2C3E50",
            
            # Image colormap
            "brain_cmap": "gray",
        }
    }
    
    # =========================================================================
    # TYPOGRAPHY SETTINGS
    # =========================================================================
    
    FONT_SIZES = {
        "title": 16,
        "subtitle": 14,
        "axis_label": 12,
        "tick_label": 10,
        "legend": 10,
        "annotation": 9,
        "suptitle": 18,
    }
    
    FONT_WEIGHTS = {
        "title": "bold",
        "subtitle": "medium",
        "axis_label": "medium",
        "tick_label": "normal",
        "legend": "normal",
        "annotation": "normal",
        "suptitle": "bold",
    }
    
    # =========================================================================
    # PLOT DIMENSIONS
    # =========================================================================
    
    FIGURE_SIZES = {
        "single_view": (8, 6),
        "three_view": (15, 5),
        "four_panel": (12, 10),
        "six_panel": (15, 10),
        "wide": (14, 6),
        "square": (8, 8),
    }
    
    # =========================================================================
    # SIGNATURE ELEMENTS - What makes EBGTrack plots distinctive
    # =========================================================================
    
    # Logo watermark position and style (subtle branding)
    WATERMARK_TEXT = "EBGTrack"
    WATERMARK_ALPHA = 0.15
    WATERMARK_POSITION = (0.98, 0.02)  # Bottom right
    
    # Corner accent - a small colored triangle in top-left corner
    CORNER_ACCENT_SIZE = 0.03  # Relative to figure size
    
    # Scale bar style
    SCALE_BAR_HEIGHT = 0.015
    SCALE_BAR_COLOR_DARK = "#FFFFFF"
    SCALE_BAR_COLOR_LIGHT = "#2C3E50"
    
    def __init__(self, theme: Optional[ThemeType] = None):
        """
        Initialize EBGTrack style with a specific theme.
        
        Args:
            theme: ThemeType to use. If None, uses the global theme.
        """
        self.theme = theme if theme is not None else get_current_theme()
        self._colors = self.THEMES[self.theme]
    
    @property
    def colors(self) -> Dict[str, Any]:
        """Get current theme colors."""
        return self._colors
    
    def get_color(self, name: str) -> str:
        """Get a specific color by name."""
        return self._colors.get(name, "#FFFFFF")
    
    def get_brain_cmap(self) -> str:
        """Get the brain colormap for current theme."""
        return self._colors["brain_cmap"]
    
    def get_segmentation_cmap(self, n_labels: int = 10) -> LinearSegmentedColormap:
        """
        Create a custom colormap for segmentation overlays.
        
        Args:
            n_labels: Number of distinct labels
            
        Returns:
            Custom colormap with EBGTrack colors
        """
        # Use brain-appropriate colors
        base_colors = [
            "#000000",  # 0: Background
            "#3498DB",  # 1: CSF
            "#95A5A6",  # 2: Cortical GM
            "#ECF0F1",  # 3: WM
            "#7F8C8D",  # 4: Deep GM
            "#E74C3C",  # 5: Cerebellum
            "#9B59B6",  # 6: Brainstem
            "#1ABC9C",  # 7: Ventricles
            "#F39C12",  # 8: CC
            "#2ECC71",  # 9: Other
        ]
        
        # Extend if needed
        while len(base_colors) < n_labels:
            base_colors.append(f"#{np.random.randint(0, 0xFFFFFF):06x}")
        
        return LinearSegmentedColormap.from_list("ebgtrack_seg", base_colors[:n_labels], N=n_labels)
    
    def get_rc_params(self) -> Dict[str, Any]:
        """
        Get matplotlib rcParams for this style.
        
        Returns:
            Dictionary of matplotlib rcParams
        """
        return {
            # Figure
            "figure.facecolor": self._colors["figure_background"],
            "figure.edgecolor": self._colors["spine_color"],
            "figure.dpi": 100,
            "figure.autolayout": False,
            
            # Axes
            "axes.facecolor": self._colors["axes_background"],
            "axes.edgecolor": self._colors["spine_color"],
            "axes.labelcolor": self._colors["text_primary"],
            "axes.titlecolor": self._colors["text_primary"],
            "axes.labelsize": self.FONT_SIZES["axis_label"],
            "axes.titlesize": self.FONT_SIZES["title"],
            "axes.titleweight": self.FONT_WEIGHTS["title"],
            "axes.labelweight": self.FONT_WEIGHTS["axis_label"],
            "axes.grid": True,
            "axes.grid.axis": "both",
            "axes.axisbelow": True,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            
            # Grid
            "grid.color": self._colors["grid_color"],
            "grid.alpha": self._colors["grid_alpha"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            
            # Text
            "text.color": self._colors["text_primary"],
            "font.family": "serif",
            "font.serif": self.FONT_FAMILY,
            "font.size": self.FONT_SIZES["tick_label"],
            
            # Ticks
            "xtick.color": self._colors["text_secondary"],
            "ytick.color": self._colors["text_secondary"],
            "xtick.labelsize": self.FONT_SIZES["tick_label"],
            "ytick.labelsize": self.FONT_SIZES["tick_label"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            
            # Legend
            "legend.facecolor": self._colors["axes_background"],
            "legend.edgecolor": self._colors["spine_color"],
            "legend.fontsize": self.FONT_SIZES["legend"],
            "legend.framealpha": 0.9,
            "legend.fancybox": True,
            "legend.shadow": False,
            
            # Image
            "image.cmap": self._colors["brain_cmap"],
            "image.interpolation": "bilinear",
            
            # Savefig
            "savefig.facecolor": self._colors["figure_background"],
            "savefig.edgecolor": "none",
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.1,
        }
    
    def apply_global(self) -> None:
        """Apply this style globally to all matplotlib plots."""
        plt.rcParams.update(self.get_rc_params())
        
        if HAS_SEABORN:
            # Apply seaborn styling that complements our theme
            if self.theme == ThemeType.DARK:
                sns.set_style("darkgrid", {
                    "axes.facecolor": self._colors["axes_background"],
                    "grid.color": self._colors["grid_color"],
                })
            else:
                sns.set_style("whitegrid", {
                    "axes.facecolor": self._colors["axes_background"],
                    "grid.color": self._colors["grid_color"],
                })
    
    def apply(self, fig: plt.Figure, axes: Optional[Union[plt.Axes, np.ndarray]] = None) -> None:
        """
        Apply this style to a specific figure and axes.
        
        Args:
            fig: Matplotlib figure
            axes: Single axes or array of axes (optional)
        """
        # Figure styling
        fig.set_facecolor(self._colors["figure_background"])
        
        # Get all axes if not provided
        if axes is None:
            axes = fig.get_axes()
        
        # Ensure axes is iterable
        if isinstance(axes, plt.Axes):
            axes = [axes]
        elif isinstance(axes, np.ndarray):
            axes = axes.flatten()
        
        for ax in axes:
            self._style_axes(ax)
    
    def _style_axes(self, ax: plt.Axes) -> None:
        """Apply styling to a single axes."""
        ax.set_facecolor(self._colors["axes_background"])
        
        # Spine styling
        for spine in ax.spines.values():
            spine.set_color(self._colors["spine_color"])
            spine.set_alpha(self._colors["spine_alpha"])
        
        # Remove top and right spines
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        
        # Tick colors
        ax.tick_params(colors=self._colors["text_secondary"])
        
        # Label colors
        ax.xaxis.label.set_color(self._colors["text_primary"])
        ax.yaxis.label.set_color(self._colors["text_primary"])
        ax.title.set_color(self._colors["text_primary"])
    
    def add_watermark(self, fig: plt.Figure, alpha: Optional[float] = None) -> None:
        """
        Add subtle EBGTrack watermark to figure.
        
        Args:
            fig: Matplotlib figure
            alpha: Opacity of watermark (default: class default)
        """
        alpha = alpha if alpha is not None else self.WATERMARK_ALPHA
        
        fig.text(
            self.WATERMARK_POSITION[0],
            self.WATERMARK_POSITION[1],
            self.WATERMARK_TEXT,
            fontsize=10,
            fontfamily="serif",
            fontweight="bold",
            color=self._colors["text_muted"],
            alpha=alpha,
            ha="right",
            va="bottom",
            transform=fig.transFigure,
        )
    
    def add_corner_accent(self, fig: plt.Figure, color: Optional[str] = None) -> None:
        """
        Add distinctive corner accent triangle to figure.
        
        Args:
            fig: Matplotlib figure
            color: Accent color (default: coral)
        """
        from matplotlib.patches import Polygon
        
        color = color if color is not None else self.ACCENT_CORAL
        
        # Create small triangle in top-left corner
        size = self.CORNER_ACCENT_SIZE
        triangle = Polygon(
            [(0, 1), (size, 1), (0, 1 - size)],
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="none",
            alpha=0.8,
            clip_on=False,
        )
        fig.patches.append(triangle)
    
    def add_scale_bar(
        self, 
        ax: plt.Axes, 
        pixel_size: float, 
        length_mm: float = 10,
        location: str = "lower right"
    ) -> None:
        """
        Add a scale bar to an image plot.
        
        Args:
            ax: Matplotlib axes
            pixel_size: Size of one pixel in mm
            length_mm: Length of scale bar in mm
            location: Position ('lower right', 'lower left', 'upper right', 'upper left')
        """
        from matplotlib.patches import Rectangle
        from matplotlib.offsetbox import AnchoredOffsetbox, AuxTransformBox
        
        scale_bar_color = (
            self.SCALE_BAR_COLOR_DARK if self.theme == ThemeType.DARK 
            else self.SCALE_BAR_COLOR_LIGHT
        )
        
        # Calculate length in pixels
        length_px = length_mm / pixel_size
        
        # Create scale bar
        scalebar = Rectangle(
            (0, 0), 
            length_px, 
            3,  # Height in pixels
            facecolor=scale_bar_color,
            edgecolor="none"
        )
        
        # Position mapping
        loc_map = {
            "lower right": 4,
            "lower left": 3,
            "upper right": 1,
            "upper left": 2,
        }
        
        # Add label
        ax.annotate(
            f"{length_mm} mm",
            xy=(0.95 if "right" in location else 0.05, 0.05),
            xycoords="axes fraction",
            fontsize=self.FONT_SIZES["annotation"],
            color=scale_bar_color,
            ha="right" if "right" in location else "left",
            va="bottom",
        )
    
    def create_figure(
        self, 
        size: Union[str, Tuple[float, float]] = "single_view",
        **kwargs
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Create a styled figure with common settings.
        
        Args:
            size: Figure size name or tuple (width, height)
            **kwargs: Additional arguments passed to plt.subplots
            
        Returns:
            Tuple of (figure, axes)
        """
        if isinstance(size, str):
            figsize = self.FIGURE_SIZES.get(size, self.FIGURE_SIZES["single_view"])
        else:
            figsize = size
        
        fig, ax = plt.subplots(figsize=figsize, **kwargs)
        self.apply(fig, ax)
        
        return fig, ax
    
    def create_multiview_figure(
        self, 
        nrows: int = 1, 
        ncols: int = 3,
        size: Union[str, Tuple[float, float]] = "three_view",
        **kwargs
    ) -> Tuple[plt.Figure, np.ndarray]:
        """
        Create a styled multi-panel figure.
        
        Args:
            nrows: Number of rows
            ncols: Number of columns
            size: Figure size name or tuple
            **kwargs: Additional arguments passed to plt.subplots
            
        Returns:
            Tuple of (figure, axes array)
        """
        if isinstance(size, str):
            figsize = self.FIGURE_SIZES.get(size, self.FIGURE_SIZES["three_view"])
        else:
            figsize = size
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
        self.apply(fig, axes)
        
        return fig, axes
    
    def finalize_figure(
        self, 
        fig: plt.Figure, 
        add_watermark: bool = True,
        add_accent: bool = True,
        tight_layout: bool = True
    ) -> plt.Figure:
        """
        Apply final touches to a figure before display/save.
        
        Args:
            fig: Matplotlib figure
            add_watermark: Whether to add EBGTrack watermark
            add_accent: Whether to add corner accent
            tight_layout: Whether to apply tight layout
            
        Returns:
            The finalized figure
        """
        if tight_layout:
            fig.tight_layout()
        
        if add_watermark:
            self.add_watermark(fig)
        
        if add_accent:
            self.add_corner_accent(fig)
        
        return fig


# =============================================================================
# Convenience functions
# =============================================================================

def get_style(theme: Optional[ThemeType] = None) -> EBGTrackStyle:
    """
    Get an EBGTrackStyle instance.
    
    Args:
        theme: Theme to use (default: current global theme)
        
    Returns:
        EBGTrackStyle instance
    """
    return EBGTrackStyle(theme)


def quick_style_figure(fig: plt.Figure, axes=None) -> None:
    """
    Quickly apply EBGTrack style to an existing figure.
    
    Args:
        fig: Matplotlib figure
        axes: Axes to style (optional, defaults to all axes in figure)
    """
    style = get_style()
    style.apply(fig, axes)
    style.finalize_figure(fig)
