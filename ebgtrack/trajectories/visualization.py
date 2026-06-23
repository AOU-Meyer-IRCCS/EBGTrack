"""
Trajectory visualization module for brain development analysis.

Provides comprehensive plotting functions for visualizing developmental trajectories,
model fits, and feature comparisons with aesthetic styling using seaborn and matplotlib.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
import warnings
from typing import Dict, Any, List, Optional, Union, Tuple, Type, TYPE_CHECKING
from scipy import stats
from ..utils.exceptions import ValidationError

from .features import CohortFeatureContainer, FeatureAccessor
from .models import FittingModel, LinearModel, LogisticModel, ExponentialModel, BiphasicModel, select_best_model
from ..utils.print_utils import print_error

if TYPE_CHECKING:
    from .anomaly import AnomalyDetector, MultivariateAnomalyDetector

# Set up aesthetic styling
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Configure Times New Roman font
try:
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.serif'] = ['Times New Roman']
except:
    # Fallback to default serif font if Times New Roman not available
    plt.rcParams['font.family'] = 'serif'

plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

# Color palette for consistent styling
TRAJECTORY_COLORS = {
    'LinearModel': '#2E86AB',
    'LogisticModel': '#A23B72', 
    'ExponentialModel': '#F18F01',
    'BiphasicModel': '#C73E1D'
}

def _prepare_feature_data(cohort: CohortFeatureContainer, 
                         structure: Optional[str] = None,
                         hemisphere: Optional[str] = None, 
                         feature: Optional[str] = None,
                         scan_type: Optional[str] = None,
                         reduction: str = 'mean') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare feature data for plotting with proper reduction for array values.
    
    Returns:
        Tuple of (ages, values, lower_bounds, upper_bounds) for plotting
    """
    # Create filter dictionary
    filters = {}
    if structure is not None:
        filters['structure'] = structure
    if hemisphere is not None:
        filters['hemisphere'] = hemisphere
    if feature is not None:
        filters['feature'] = feature
    if scan_type is not None:
        filters['scan_type'] = scan_type
    
    accessor = FeatureAccessor(cohort, filters)
    data = accessor._get_filtered_data()
    
    if data.empty:
        return np.array([]), np.array([]), np.array([]), np.array([])
    
    ages = []
    values = []
    lower_bounds = []
    upper_bounds = []
    
    for _, row in data.iterrows():
        age = row['scan_age']
        feature_values = row['values']
        
        if isinstance(feature_values, np.ndarray) and feature_values.size > 1:
            # Handle array values
            if reduction == 'mean':
                val = np.mean(feature_values)
                lb = np.percentile(feature_values, 25)
                ub = np.percentile(feature_values, 75)
            elif reduction == 'median':
                val = np.median(feature_values)
                lb = np.percentile(feature_values, 25)
                ub = np.percentile(feature_values, 75)
            elif reduction == 'std':
                val = np.std(feature_values)
                lb = val - np.std(feature_values) * 0.5
                ub = val + np.std(feature_values) * 0.5
            else:
                val = np.mean(feature_values)
                lb = np.percentile(feature_values, 25)
                ub = np.percentile(feature_values, 75)
        else:
            # Handle scalar values
            val = float(feature_values) if hasattr(feature_values, '__float__') else feature_values[0]
            lb = val
            ub = val
        
        ages.append(age)
        values.append(val)
        lower_bounds.append(lb)
        upper_bounds.append(ub)
    
    return np.array(ages), np.array(values), np.array(lower_bounds), np.array(upper_bounds)

def _add_birth_line(ax, alpha: float = 0.3) -> None:
    """
    Add a vertical dashed line at 40 weeks (birth) to indicate the transition from fetal to neonatal period.
    
    Args:
        ax: Matplotlib axis object
        alpha: Transparency level for the line
    """
    ax.axvline(x=40, color='red', linestyle='--', alpha=alpha, linewidth=1.5, 
               label='Birth (40 weeks)', zorder=1)

def plot_age_feature_scatter_with_models(cohort: CohortFeatureContainer,
                                       structure: Optional[str] = None,
                                       hemisphere: Optional[str] = None,
                                       feature: Optional[str] = None,
                                       scan_type: Optional[str] = None,
                                       reduction: str = 'mean',
                                       models_to_fit: Optional[List[Type[FittingModel]]] = None,
                                       figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Age vs Feature Value Scatter Plot with Model Fit.
    
    Plot individual data points with fitted trajectory models overlaid.
    """
    ages, values, lower_bounds, upper_bounds = _prepare_feature_data(
        cohort, structure, hemisphere, feature, scan_type, reduction)
    
    if len(ages) == 0:
        raise ValidationError("No data found for the specified filters")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add birth line first (lowest z-order) - only if not fetal data
    if scan_type != "fetal":
        _add_birth_line(ax)
    
    # Plot scatter points
    scatter = ax.scatter(ages, values, alpha=0.7, s=60, color='#34495e', 
                        edgecolors='white', linewidth=1, zorder=3)
    
    # Add error bars for array values (IQR)
    if not np.array_equal(lower_bounds, upper_bounds):
        ax.errorbar(ages, values, yerr=[values - lower_bounds, upper_bounds - values], 
                   fmt='none', alpha=0.3, color='#34495e', capsize=2, zorder=2)
    
    # Fit and plot models
    if models_to_fit is None:
        models_to_fit = [LinearModel, LogisticModel, ExponentialModel, BiphasicModel]
    
    age_range = np.linspace(ages.min(), ages.max(), 100)
    best_aic = float('inf')
    best_model_name = None
    
    for model_class in models_to_fit:
        try:
            filters = {k: v for k, v in [('structure', structure), ('hemisphere', hemisphere), 
                      ('feature', feature), ('scan_type', scan_type)] if v is not None}
            accessor = FeatureAccessor(cohort, filters)
            
            model = accessor.fit_model(model_class, reduction)
            predictions = model.predict(age_range)
            aic = model.calculate_aic(values, model.predict(ages))
            
            model_name = model_class.__name__
            color = TRAJECTORY_COLORS.get(model_name, '#2C3E50')
            
            # Highlight best model
            if aic < best_aic:
                best_aic = aic
                best_model_name = model_name
                linewidth = 3
                alpha = 1.0
            else:
                linewidth = 2
                alpha = 0.7
            
            ax.plot(age_range, predictions, color=color, linewidth=linewidth, 
                   alpha=alpha, label=f'{model_name} (AIC: {aic:.1f})', zorder=4)
                   
        except Exception as e:
            print_error(f"Could not fit {model_class.__name__}: {e}")
    
    # Styling
    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')
    
    title_parts = []
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts) if title_parts else 'Age vs Feature Trajectory'
    ax.set_title(title, fontweight='bold', pad=20)
    
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3)
    
    # Add best model annotation
    if best_model_name:
        ax.text(0.02, 0.98, f'Best Model: {best_model_name}', 
               transform=ax.transAxes, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
               verticalalignment='top')
    
    plt.tight_layout()
    return fig

def plot_multi_feature_trajectory_comparison(cohort: CohortFeatureContainer,
                                           features: List[str],
                                           structure: Optional[str] = None,
                                           hemisphere: Optional[str] = None,
                                           scan_type: Optional[str] = None,
                                           reduction: str = 'mean',
                                           figsize: Tuple[int, int] = (14, 8)) -> plt.Figure:
    """
    Multi-Feature Trajectory Comparison.
    
    Line plots showing multiple features on the same graph over age.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add birth line first - only if not fetal data
    if scan_type != "fetal":
        _add_birth_line(ax)
    
    colors = sns.color_palette("husl", len(features))
    
    for i, feature in enumerate(features):
        try:
            ages, values, _, _ = _prepare_feature_data(
                cohort, structure, hemisphere, feature, scan_type, reduction)
            
            if len(ages) == 0:
                continue
            
            # Sort by age for smooth lines
            sort_idx = np.argsort(ages)
            ages_sorted = ages[sort_idx]
            values_sorted = values[sort_idx]
            
            # Fit a smooth curve using LOWESS
            from scipy.interpolate import interp1d
            if len(ages_sorted) > 3:
                age_range = np.linspace(ages_sorted.min(), ages_sorted.max(), 50)
                f = interp1d(ages_sorted, values_sorted, kind='cubic', fill_value='extrapolate')
                smooth_values = f(age_range)
                
                ax.plot(age_range, smooth_values, color=colors[i], linewidth=3, 
                       label=feature.replace('_', ' ').title(), alpha=0.8)
            
            # Plot original points
            ax.scatter(ages, values, color=colors[i], s=40, alpha=0.6, zorder=3)
            
        except Exception as e:
            print_error(f"Could not process feature {feature}: {e}")
    
    # Styling
    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel('Normalized Feature Values', fontweight='bold')
    
    title_parts = ['Multi-Feature Trajectory Comparison']
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts)
    ax.set_title(title, fontweight='bold', pad=20)
    
    ax.legend(frameon=True, fancybox=True, shadow=True, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_hemispheric_asymmetry_trajectories(cohort: CohortFeatureContainer,
                                          structure: Optional[str] = None,
                                          feature: Optional[str] = None,
                                          scan_type: Optional[str] = None,
                                          reduction: str = 'mean',
                                          figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Hemispheric Asymmetry Trajectories.
    
    Plot showing the difference between left and right hemisphere values over age.
    """
    # Get left and right hemisphere data
    ages_l, values_l, _, _ = _prepare_feature_data(
        cohort, structure, 'l', feature, scan_type, reduction)
    ages_r, values_r, _, _ = _prepare_feature_data(
        cohort, structure, 'r', feature, scan_type, reduction)
    
    if len(ages_l) == 0 or len(ages_r) == 0:
        raise ValidationError("Insufficient bilateral data for asymmetry analysis")
    
    # Create combined dataset for matching ages
    data_l = pd.DataFrame({'age': ages_l, 'value_l': values_l})
    data_r = pd.DataFrame({'age': ages_r, 'value_r': values_r})
    
    # Find common subjects/ages (this is simplified - in reality you'd match by subject_id)
    combined = pd.merge(data_l, data_r, on='age', how='inner')
    
    if combined.empty:
        raise ValidationError("No matching ages found between hemispheres")
    
    # Calculate asymmetry index: (L - R) / (L + R) * 100
    asymmetry = (combined['value_l'] - combined['value_r']) / (combined['value_l'] + combined['value_r']) * 100
    ages = combined['age'].values
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add birth line first - only if not fetal data
    if scan_type != "fetal":
        _add_birth_line(ax)
    
    # Plot asymmetry points
    ax.scatter(ages, asymmetry, alpha=0.7, s=60, color='#E74C3C', 
              edgecolors='white', linewidth=1, zorder=3)
    
    # Add horizontal line at zero (no asymmetry)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=2)
    
    # Fit a trend line
    if len(ages) > 3:
        try:
            filters = {k: v for k, v in [('structure', structure), ('feature', feature), 
                      ('scan_type', scan_type)] if v is not None}
            
            # Create temporary accessor for asymmetry data
            temp_data = pd.DataFrame({
                'subject_id': [f'temp_{i}' for i in range(len(ages))],
                'scan_age': ages,
                'scan_type': scan_type or 'unknown',
                'feature': feature or 'asymmetry',
                'structure': structure or 'unknown',
                'hemisphere': 'bilateral',
                'values': asymmetry
            })
            
            temp_cohort = CohortFeatureContainer('temp_asymmetry')
            temp_cohort.data = temp_data
            temp_accessor = FeatureAccessor(temp_cohort, {})
            
            model = temp_accessor.fit_model(LinearModel, None)  # Asymmetry is already scalar
            age_range = np.linspace(ages.min(), ages.max(), 100)
            predictions = model.predict(age_range)
            
            ax.plot(age_range, predictions, color='#2C3E50', linewidth=3, 
                   alpha=0.8, label='Linear Trend')
                   
        except Exception as e:
            print_error(f"Could not fit trend line: {e}")
    
    # Styling
    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel('Hemispheric Asymmetry Index (%)', fontweight='bold')
    
    title_parts = ['Hemispheric Asymmetry Trajectory']
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if structure:
        title_parts.append(f"{structure.title()}")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts)
    ax.set_title(title, fontweight='bold', pad=20)
    
    if 'Linear Trend' in [line.get_label() for line in ax.lines]:
        ax.legend(frameon=True, fancybox=True, shadow=True)
    
    ax.grid(True, alpha=0.3)
    
    # Add interpretation zones
    ax.axhspan(-5, 5, alpha=0.1, color='green', label='Symmetric Range')
    ax.axhspan(5, 20, alpha=0.1, color='orange')
    ax.axhspan(-20, -5, alpha=0.1, color='orange')
    ax.axhspan(20, 100, alpha=0.1, color='red')
    ax.axhspan(-100, -20, alpha=0.1, color='red')
    
    plt.tight_layout()
    return fig

def plot_structure_specific_growth_curves(cohort: CohortFeatureContainer,
                                        structures: List[str],
                                        hemisphere: Optional[str] = None,
                                        feature: Optional[str] = None,
                                        scan_type: Optional[str] = None,
                                        reduction: str = 'mean',
                                        figsize: Tuple[int, int] = (16, 12)) -> plt.Figure:
    """
    Structure-Specific Growth Curves.
    
    Separate subplots for different brain structures showing their trajectories.
    """
    n_structures = len(structures)
    n_cols = min(3, n_structures)
    n_rows = (n_structures + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, gridspec_kw={'width_ratios': [3, 1]})
    if n_structures == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    
    colors = sns.color_palette("husl", len(structures))
    
    for i, structure in enumerate(structures):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        
        # Add birth line to each subplot - only if not fetal data
        if scan_type != "fetal":
            _add_birth_line(ax)
        
        try:
            ages, values, lower_bounds, upper_bounds = _prepare_feature_data(
                cohort, structure, hemisphere, feature, scan_type, reduction)
            
            if len(ages) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', 
                       transform=ax.transAxes, fontsize=14)
                continue
            
            # Plot data points
            ax.scatter(ages, values, alpha=0.7, s=50, color=colors[i], 
                      edgecolors='white', linewidth=1, zorder=3)
            
            # Add error bars for array values
            if not np.array_equal(lower_bounds, upper_bounds):
                ax.errorbar(ages, values, yerr=[values - lower_bounds, upper_bounds - values], 
                           fmt='none', alpha=0.3, color=colors[i], capsize=2, zorder=2)
            
            # Fit best model
            try:
                filters = {k: v for k, v in [('structure', structure), ('hemisphere', hemisphere), 
                          ('feature', feature), ('scan_type', scan_type)] if v is not None}
                accessor = FeatureAccessor(cohort, filters)
                
                best_model, best_name, aic_scores = accessor.select_best_model(reduction)
                
                if best_model is not None:
                    age_range = np.linspace(ages.min(), ages.max(), 100)
                    predictions = best_model.predict(age_range)
                    
                    ax.plot(age_range, predictions, color=colors[i], linewidth=3, 
                           alpha=0.8, label=f'{best_name}', zorder=4)
            
            except Exception as e:
                print_error(f"Could not fit model for {structure}: {e}")
            
            # Styling
            ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
            ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')
            ax.set_title(f'{structure.title()}', fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            if 'label' in [line.get_label() for line in ax.lines if line.get_label()]:
                ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=8)
            
        except Exception as e:
            print_error(f"Error plotting {structure}: {e}")
    
    # Hide empty subplots
    for i in range(n_structures, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)
    
    # Main title
    title_parts = ['Structure-Specific Growth Curves']
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts)
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

def plot_scan_type_comparison_trajectories(cohort: CohortFeatureContainer,
                                         structure: Optional[str] = None,
                                         hemisphere: Optional[str] = None,
                                         feature: Optional[str] = None,
                                         reduction: str = 'mean',
                                         figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Scan Type Comparison Trajectories.
    
    Overlaid plots comparing fetal vs neonatal developmental patterns.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add birth line first - always show for comparison plots
    _add_birth_line(ax)
    
    scan_types = ['fetal', 'neonatal']
    colors = ['#3498DB', '#E67E22']  # Blue for fetal, orange for neonatal
    
    for i, scan_type in enumerate(scan_types):
        try:
            ages, values, lower_bounds, upper_bounds = _prepare_feature_data(
                cohort, structure, hemisphere, feature, scan_type, reduction)
            
            if len(ages) == 0:
                continue
            
            # Plot data points
            ax.scatter(ages, values, alpha=0.7, s=60, color=colors[i], 
                      label=f'{scan_type.title()} Data', edgecolors='white', 
                      linewidth=1, zorder=3)
            
            # Add error bars for array values
            if not np.array_equal(lower_bounds, upper_bounds):
                ax.errorbar(ages, values, yerr=[values - lower_bounds, upper_bounds - values], 
                           fmt='none', alpha=0.3, color=colors[i], capsize=2, zorder=2)
            
            # Fit model
            try:
                filters = {k: v for k, v in [('structure', structure), ('hemisphere', hemisphere), 
                          ('feature', feature), ('scan_type', scan_type)] if v is not None}
                accessor = FeatureAccessor(cohort, filters)
                
                best_model, best_name, _ = accessor.select_best_model(reduction)
                
                if best_model is not None:
                    age_range = np.linspace(ages.min(), ages.max(), 100)
                    predictions = best_model.predict(age_range)
                    
                    ax.plot(age_range, predictions, color=colors[i], linewidth=3, 
                           alpha=0.8, label=f'{scan_type.title()} {best_name}', 
                           linestyle='-' if i == 0 else '--', zorder=4)
            
            except Exception as e:
                print_error(f"Could not fit model for {scan_type}: {e}")
        
        except Exception as e:
            print_error(f"Error processing {scan_type} data: {e}")
    
    # Styling
    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')
    
    title_parts = ['Fetal vs Neonatal Trajectory Comparison']
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    
    title = ' - '.join(title_parts)
    ax.set_title(title, fontweight='bold', pad=20)
    
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_subject_trajectory_spaghetti(cohort: CohortFeatureContainer,
                                    structure: Optional[str] = None,
                                    hemisphere: Optional[str] = None,
                                    feature: Optional[str] = None,
                                    scan_type: Optional[str] = None,
                                    reduction: str = 'mean',
                                    figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
    """
    Subject-Specific Trajectory Spaghetti Plot.
    
    Individual trajectory lines for each subject with population average.
    """
    # Get filtered data
    filters = {k: v for k, v in [('structure', structure), ('hemisphere', hemisphere), 
              ('feature', feature), ('scan_type', scan_type)] if v is not None}
    accessor = FeatureAccessor(cohort, filters)
    data = accessor._get_filtered_data()
    
    if data.empty:
        raise ValidationError("No data found for the specified filters")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add birth line first - only if not fetal data
    if scan_type != "fetal":
        _add_birth_line(ax)
    
    # Group by subject
    subjects = data.groupby('subject_id')
    
    # Plot individual trajectories
    for subject_id, subject_data in subjects:
        ages = []
        values = []
        
        for _, row in subject_data.iterrows():
            age = row['scan_age']
            feature_values = row['values']
            
            if isinstance(feature_values, np.ndarray) and feature_values.size > 1:
                if reduction == 'mean':
                    val = np.mean(feature_values)
                elif reduction == 'median':
                    val = np.median(feature_values)
                else:
                    val = np.mean(feature_values)
            else:
                val = float(feature_values) if hasattr(feature_values, '__float__') else feature_values[0]
            
            ages.append(age)
            values.append(val)
        
        if len(ages) > 1:
            # Sort by age
            sort_idx = np.argsort(ages)
            ages_sorted = np.array(ages)[sort_idx]
            values_sorted = np.array(values)[sort_idx]
            
            ax.plot(ages_sorted, values_sorted, alpha=0.3, color='gray', 
                   linewidth=1, zorder=1)
        
        # Plot individual points
        ax.scatter(ages, values, alpha=0.4, s=20, color='lightblue', zorder=2)
    
    # Calculate and plot population average
    all_ages, all_values, _, _ = _prepare_feature_data(
        cohort, structure, hemisphere, feature, scan_type, reduction)
    
    if len(all_ages) > 0:
        # Fit population model
        try:
            best_model, best_name, _ = accessor.select_best_model(reduction)
            
            if best_model is not None:
                age_range = np.linspace(all_ages.min(), all_ages.max(), 100)
                predictions = best_model.predict(age_range)
                
                ax.plot(age_range, predictions, color='#E74C3C', linewidth=4, 
                       alpha=0.9, label=f'Population Average ({best_name})', zorder=5)
        
        except Exception as e:
            print_error(f"Could not fit population model: {e}")
    
    # Styling
    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')
    
    title_parts = ['Individual Subject Trajectories']
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts)
    ax.set_title(title, fontweight='bold', pad=20)
    
    if any(line.get_label() for line in ax.lines if line.get_label() and not line.get_label().startswith('_')):
        ax.legend(frameon=True, fancybox=True, shadow=True)
    
    ax.grid(True, alpha=0.3)
    
    # Add subject count annotation
    n_subjects = len(subjects)
    ax.text(0.02, 0.98, f'N = {n_subjects} subjects', 
           transform=ax.transAxes, fontsize=10, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7),
           verticalalignment='top')
    
    plt.tight_layout()
    return fig

def plot_feature_distribution_boxplots_by_age_bins(cohort: CohortFeatureContainer,
                                                 structure: Optional[str] = None,
                                                 hemisphere: Optional[str] = None,
                                                 feature: Optional[str] = None,
                                                 scan_type: Optional[str] = None,
                                                 reduction: str = 'mean',
                                                 age_bin_width: float = 5.0,
                                                 figsize: Tuple[int, int] = (14, 8)) -> plt.Figure:
    """
    Feature Distribution Box Plots Over Age Bins.
    
    Box plots showing feature value distributions within age ranges.
    """
    ages, values, _, _ = _prepare_feature_data(
        cohort, structure, hemisphere, feature, scan_type, reduction)
    
    if len(ages) == 0:
        raise ValidationError("No data found for the specified filters")
    
    # Create age bins
    min_age = ages.min()
    max_age = ages.max()
    bin_edges = np.arange(min_age, max_age + age_bin_width, age_bin_width)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_labels = [f'{edge:.0f}-{edge+age_bin_width:.0f}' for edge in bin_edges[:-1]]
    
    # Assign data to bins
    bin_indices = np.digitize(ages, bin_edges) - 1
    
    # Prepare data for boxplot
    boxplot_data = []
    valid_labels = []
    
    for i, label in enumerate(bin_labels):
        bin_mask = bin_indices == i
        if np.any(bin_mask):
            bin_values = values[bin_mask]
            if len(bin_values) > 0:
                boxplot_data.append(bin_values)
                valid_labels.append(label)
    
    if not boxplot_data:
        raise ValidationError("No valid age bins with data")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Add birth line first (adjust for categorical x-axis) - only if not fetal data
    birth_bin_position = None
    if scan_type != "fetal":
        for i, label in enumerate(valid_labels):
            bin_start, bin_end = map(float, label.split('-'))
            if bin_start <= 40 <= bin_end:
                birth_bin_position = i + 1
                break
        
        if birth_bin_position is not None:
            ax.axvline(x=birth_bin_position, color='red', linestyle='--', alpha=0.3, 
                       linewidth=1.5, label='Birth (40 weeks)', zorder=1)
    
    # Create box plot
    bp = ax.boxplot(boxplot_data, labels=valid_labels, patch_artist=True,
                   showfliers=True, flierprops=dict(marker='o', alpha=0.5))
    
    # Color the boxes
    colors = sns.color_palette("viridis", len(boxplot_data))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Styling
    ax.set_xlabel('Normalized Age Bins (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')
    
    title_parts = ['Feature Distribution by Age Bins']
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts)
    ax.set_title(title, fontweight='bold', pad=20)
    
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add sample size annotations
    for i, (data, label) in enumerate(zip(boxplot_data, valid_labels)):
        ax.text(i + 1, ax.get_ylim()[1] * 0.95, f'n={len(data)}', 
               ha='center', va='top', fontsize=8, fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def plot_growth_velocity(cohort: CohortFeatureContainer,
                        structure: Optional[str] = None,
                        hemisphere: Optional[str] = None,
                        feature: Optional[str] = None,
                        scan_type: Optional[str] = None,
                        reduction: str = 'mean',
                        figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Growth Velocity Plots.
    
    Derivative plots showing the rate of change of features over age.
    """
    ages, values, _, _ = _prepare_feature_data(
        cohort, structure, hemisphere, feature, scan_type, reduction)
    
    if len(ages) < 3:
        raise ValidationError("Insufficient data points for velocity calculation")
    
    # Sort by age
    sort_idx = np.argsort(ages)
    ages_sorted = ages[sort_idx]
    values_sorted = values[sort_idx]
    
    # Calculate velocity using numerical differentiation
    dt = np.diff(ages_sorted)
    dv = np.diff(values_sorted)
    velocity = dv / dt
    velocity_ages = (ages_sorted[:-1] + ages_sorted[1:]) / 2
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[2, 1])
    
    # Add birth line to both subplots - only if not fetal data
    if scan_type != "fetal":
        _add_birth_line(ax1)
        _add_birth_line(ax2)
    
    # Top plot: Original trajectory
    ax1.scatter(ages, values, alpha=0.7, s=50, color='#3498DB', 
               edgecolors='white', linewidth=1, zorder=3)
    
    # Fit smooth curve for original data
    try:
        filters = {k: v for k, v in [('structure', structure), ('hemisphere', hemisphere), 
                  ('feature', feature), ('scan_type', scan_type)] if v is not None}
        accessor = FeatureAccessor(cohort, filters)
        
        best_model, best_name, _ = accessor.select_best_model(reduction)
        
        if best_model is not None:
            age_range = np.linspace(ages.min(), ages.max(), 100)
            predictions = best_model.predict(age_range)
            
            ax1.plot(age_range, predictions, color='#2C3E50', linewidth=3, 
                    alpha=0.8, label=f'{best_name}', zorder=4)
    
    except Exception as e:
        print_error(f"Could not fit model: {e}")
    
    ax1.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')
    ax1.set_title('Original Trajectory', fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, fancybox=True, shadow=True)
    
    # Bottom plot: Velocity
    ax2.plot(velocity_ages, velocity, color='#E74C3C', linewidth=2, marker='o', 
            markersize=4, alpha=0.8)
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax2.set_ylabel('Growth Velocity', fontweight='bold')
    ax2.set_title('Growth Velocity (Rate of Change)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Main title
    title_parts = ['Growth Trajectory and Velocity']
    if feature:
        title_parts.append(feature.replace('_', ' ').title())
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")
    
    title = ' - '.join(title_parts)
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

def plot_model_selection_visualization(cohort: CohortFeatureContainer,
                                     features: List[str],
                                     structure: Optional[str] = None,
                                     hemisphere: Optional[str] = None,
                                     scan_type: Optional[str] = None,
                                     reduction: str = 'mean',
                                     figsize: Tuple[int, int] = (16, 10)) -> plt.Figure:
    """
    Model Selection Visualization.
    
    Panel plots showing AIC scores for different models across features.
    """
    models_to_test = [LinearModel, LogisticModel, ExponentialModel, BiphasicModel]
    model_names = [model.__name__ for model in models_to_test]
    
    # Collect AIC scores for all features
    aic_matrix = np.full((len(features), len(model_names)), np.inf)
    valid_features = []
    
    for i, feature in enumerate(features):
        try:
            filters = {k: v for k, v in [('structure', structure), ('hemisphere', hemisphere), 
                      ('feature', feature), ('scan_type', scan_type)] if v is not None}
            accessor = FeatureAccessor(cohort, filters)
            
            _, _, aic_scores = accessor.select_best_model(reduction, models_to_test)
            
            for j, model_name in enumerate(model_names):
                if model_name in aic_scores:
                    aic_matrix[i, j] = aic_scores[model_name]
            
            valid_features.append(feature)
            
        except Exception as e:
            print_error(f"Could not process feature {feature}: {e}")
    
    if not valid_features:
        raise ValidationError("No valid features found for model selection")
    
    # Filter out features with all inf values
    valid_rows = ~np.all(np.isinf(aic_matrix), axis=1)
    aic_matrix = aic_matrix[valid_rows]
    valid_features = [f for i, f in enumerate(valid_features) if valid_rows[i]]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={'width_ratios': [3, 1]})
    
    # Left plot: Heatmap of AIC scores
    # Replace inf values with NaN for better visualization
    plot_matrix = aic_matrix.copy()
    plot_matrix[np.isinf(plot_matrix)] = np.nan
    
    im = ax1.imshow(plot_matrix, cmap='viridis_r', aspect='auto')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
    cbar.set_label('AIC Score (lower is better)', rotation=270, labelpad=20, fontweight='bold')
    
    # Set ticks and labels
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels([name.replace('Model', '') for name in model_names], rotation=45)
    ax1.set_yticks(range(len(valid_features)))
    ax1.set_yticklabels([f.replace('_', ' ').title() for f in valid_features])
    
    # Add text annotations
    for i in range(len(valid_features)):
        for j in range(len(model_names)):
            if not np.isnan(plot_matrix[i, j]):
                text = f'{plot_matrix[i, j]:.1f}'
                ax1.text(j, i, text, ha="center", va="center", 
                        color="white" if plot_matrix[i, j] > np.nanmedian(plot_matrix) else "black",
                        fontweight='bold', fontsize=8)
    
    ax1.set_title('AIC Scores by Feature and Model', fontweight='bold', pad=20)
    ax1.set_xlabel('Model Type', fontweight='bold')
    ax1.set_ylabel('Features', fontweight='bold')
    
    # Right plot: Best model frequency
    best_models = []
    for i in range(len(valid_features)):
        row = plot_matrix[i, :]
        if not np.all(np.isnan(row)):
            best_idx = np.nanargmin(row)
            best_models.append(model_names[best_idx])
    
    if best_models:
        from collections import Counter
        model_counts = Counter(best_models)
        
        models = list(model_counts.keys())
        counts = list(model_counts.values())
        colors = [TRAJECTORY_COLORS.get(model, '#2C3E50') for model in models]
        
        bars = ax2.bar(range(len(models)), counts, color=colors, alpha=0.8)
        ax2.set_xticks(range(len(models)))
        ax2.set_xticklabels([m.replace('Model', '') for m in models], rotation=45)
        ax2.set_ylabel('Frequency', fontweight='bold')
        ax2.set_title('Best Model Frequency', fontweight='bold')
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    str(count), ha='center', va='bottom', fontweight='bold')
    
    # Main title
    title_parts = ['Model Selection Analysis']
    if structure:
        title_parts.append(f"{structure.title()}")
    if hemisphere:
        title_parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        title_parts.append(f"{scan_type.title()} Scans")

    title = ' - '.join(title_parts)
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ===== ANOMALY DETECTION PLOTTING METHODS =====

def _title_parts_for(structure: Optional[str], hemisphere: Optional[str],
                      feature: Optional[str], scan_type: Optional[str]) -> List[str]:
    """Shared title-building helper for anomaly detection plots."""
    parts = []
    if feature:
        parts.append(feature.replace('_', ' ').title())
    if structure:
        parts.append(f"{structure.title()}")
    if hemisphere:
        parts.append(f"{hemisphere.upper()} Hemisphere")
    if scan_type:
        parts.append(f"{scan_type.title()} Scans")
    return parts


# Ground-truth class colors (not flagged/not-flagged): pathological positives in
# orange, negatives in light blue - independent of whether the flagger got it right.
_CLASS_POSITIVE_COLOR = '#F39C12'   # orange
_CLASS_NEGATIVE_COLOR = '#85C1E9'   # light blue ("azzurrino")
_CORRECT_MARK_COLOR = '#2ECC71'     # green tick
_INCORRECT_MARK_COLOR = '#E74C3C'   # red X


def _split_by_class(flag_result: pd.DataFrame, positive_ids: Optional[List[str]]) -> pd.DataFrame:
    """
    Annotate `flag_result` with ground-truth class info, if `positive_ids` is given:
    - is_positive: True if subject_id is in positive_ids (the pathological class).
    - correct: True if is_anomalous matches is_positive (correctly categorized).
    - point_color: class color (orange for positive, light blue for negative).

    If `positive_ids` is None, falls back to the old flagged/not-flagged scheme
    (point_color by is_anomalous, correct undefined/NaN) so callers without ground
    truth still get a sensible plot.
    """
    df = flag_result.copy()
    if positive_ids is not None:
        positive_set = set(positive_ids)
        df['is_positive'] = df['subject_id'].isin(positive_set)
        df['correct'] = df['is_anomalous'] == df['is_positive']
        df['point_color'] = np.where(df['is_positive'], _CLASS_POSITIVE_COLOR, _CLASS_NEGATIVE_COLOR)
    else:
        df['is_positive'] = None
        df['correct'] = None
        df['point_color'] = np.where(df['is_anomalous'], _CLASS_POSITIVE_COLOR, _CLASS_NEGATIVE_COLOR)
    return df


def _annotate_subject_points(
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    show_subject_labels: bool = False,
) -> None:
    """Optionally annotate scatter points with subject ids (off by default for de-identified figures)."""
    if not show_subject_labels:
        return
    for _, row in df.iterrows():
        ax.annotate(
            row['subject_id'],
            (row[x_col], row[y_col]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
            fontweight='bold',
            color=row['point_color'],
        )


def _add_correctness_marks(ax, df: pd.DataFrame, x_col: str, y_col: str, fontsize: int = 11) -> None:
    """
    Draw a small green tick (correctly categorized) or red X (mis-categorized) next
    to each point in `df`, offset from the marker. No-op for rows where `correct` is
    None (no ground truth available).
    """
    for _, row in df.iterrows():
        if row['correct'] is None:
            continue
        symbol = '✓' if row['correct'] else '✗'
        color = _CORRECT_MARK_COLOR if row['correct'] else _INCORRECT_MARK_COLOR
        ax.annotate(symbol, (row[x_col], row[y_col]), textcoords="offset points",
                    xytext=(-9, -9), fontsize=fontsize, fontweight='bold', color=color,
                    ha='center', va='center', zorder=6, family='DejaVu Sans')


def _class_legend_handles(positive_ids: Optional[List[str]]):
    """Legend handles for the class-color + correctness scheme, for plots that use it."""
    from matplotlib.lines import Line2D
    handles = []
    if positive_ids is not None:
        handles.append(Line2D([0], [0], marker='o', color='w', label='Test (pathological)',
                               markerfacecolor=_CLASS_POSITIVE_COLOR, markeredgecolor='white', markersize=9))
        handles.append(Line2D([0], [0], marker='o', color='w', label='Test (negative)',
                               markerfacecolor=_CLASS_NEGATIVE_COLOR, markeredgecolor='white', markersize=9))
        handles.append(Line2D([0], [0], marker='$\\checkmark$', color='w', label='Correctly categorized',
                               markerfacecolor=_CORRECT_MARK_COLOR, markeredgecolor=_CORRECT_MARK_COLOR, markersize=10))
        handles.append(Line2D([0], [0], marker='x', color='w', label='Mis-categorized',
                               markerfacecolor=_INCORRECT_MARK_COLOR, markeredgecolor=_INCORRECT_MARK_COLOR, markersize=10))
    else:
        handles.append(Line2D([0], [0], marker='o', color='w', label='Test (flagged)',
                               markerfacecolor=_CLASS_POSITIVE_COLOR, markeredgecolor='white', markersize=9))
        handles.append(Line2D([0], [0], marker='o', color='w', label='Test (normal)',
                               markerfacecolor=_CLASS_NEGATIVE_COLOR, markeredgecolor='white', markersize=9))
    return handles


def _legend_with_class_handles(ax, positive_ids: Optional[List[str]], **legend_kwargs) -> None:
    """Draw `ax`'s legend with the class-color/correctness handles appended to whatever
    `ax.plot`/`fill_between` labels were already set."""
    handles, labels = ax.get_legend_handles_labels()
    class_handles = _class_legend_handles(positive_ids)
    handles += class_handles
    labels += [h.get_label() for h in class_handles]
    ax.legend(handles=handles, labels=labels, **legend_kwargs)


def plot_anomaly_residual_band(cohort: CohortFeatureContainer,
                                detector: 'AnomalyDetector',
                                flag_result: pd.DataFrame,
                                structure: Optional[str] = None,
                                hemisphere: Optional[str] = None,
                                feature: Optional[str] = None,
                                scan_type: Optional[str] = None,
                                reduction: str = 'mean',
                                positive_ids: Optional[List[str]] = None,
                                show_subject_labels: bool = False,
                                figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Residual Z-Score Anomaly Plot.

    Fitted reference curve with its empirical confidence band, reference subjects
    in light gray. If `positive_ids` (ground-truth pathological subject ids) is
    given, test subjects are colored by their true class - orange for pathological,
    light blue for negative - with a green tick/red X marking whether the flagger's
    `is_anomalous` call matches that ground truth. Without `positive_ids`, falls
    back to coloring purely by `is_anomalous` (orange flagged / light blue normal).
    """
    from .anomaly import ResidualZScoreFlagger

    flagger = detector.last_method
    if not isinstance(flagger, ResidualZScoreFlagger):
        raise ValidationError("plot_anomaly_residual_band requires a ResidualZScoreFlagger result")

    fig, ax = plt.subplots(figsize=figsize)

    if scan_type != "fetal":
        _add_birth_line(ax)

    ref_ages, ref_values = detector.reference_ages, detector.reference_values
    age_min = float(np.min(np.concatenate([ref_ages, flag_result['scan_age'].to_numpy()])))
    age_max = float(np.max(np.concatenate([ref_ages, flag_result['scan_age'].to_numpy()])))
    age_grid = np.linspace(age_min, age_max, 100)

    predictions = flagger.fitted_model.predict(age_grid)
    lower, upper = flagger.get_band(age_grid)

    ax.fill_between(age_grid, lower, upper, color='#2E86AB', alpha=0.15,
                     label=f'±{flagger.z_band:.2f}σ band', zorder=1)
    ax.plot(age_grid, predictions, color='#2E86AB', linewidth=3, alpha=0.9,
            label='Reference curve', zorder=2)

    ax.scatter(ref_ages, ref_values, alpha=0.5, s=40, color='#95A5A6',
               edgecolors='white', linewidth=0.5, label='Reference subjects', zorder=3)

    data = _split_by_class(flag_result, positive_ids)
    ax.scatter(data['scan_age'], data['value'], alpha=0.85, s=80,
               color=data['point_color'], edgecolors='white', linewidth=1, zorder=4)
    _add_correctness_marks(ax, data, 'scan_age', 'value')
    _annotate_subject_points(ax, data, 'scan_age', 'value', show_subject_labels=show_subject_labels)

    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')

    title_parts = ['Residual Z-Score Anomaly Detection'] + _title_parts_for(structure, hemisphere, feature, scan_type)
    ax.set_title(' - '.join(title_parts), fontweight='bold', pad=20)

    ax.text(0.02, 0.98, f'Threshold: |z| > {flagger.threshold:g}',
            transform=ax.transAxes, fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7),
            verticalalignment='top')

    _legend_with_class_handles(ax, positive_ids, frameon=True, fancybox=True, shadow=True, loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_anomaly_quantile_bands(cohort: CohortFeatureContainer,
                                 detector: 'AnomalyDetector',
                                 flag_result: pd.DataFrame,
                                 structure: Optional[str] = None,
                                 hemisphere: Optional[str] = None,
                                 feature: Optional[str] = None,
                                 scan_type: Optional[str] = None,
                                 reduction: str = 'mean',
                                 positive_ids: Optional[List[str]] = None,
                                 show_subject_labels: bool = False,
                                 figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Growth-Chart-Style Quantile Curve Anomaly Plot.

    One fitted curve per requested quantile level (e.g. P10/P50/P90), reference
    subjects in light gray. If `positive_ids` (ground-truth pathological subject
    ids) is given, test subjects are colored by their true class - orange for
    pathological, light blue for negative - with a green tick/red X marking whether
    the flagger's `is_anomalous` call (outside the outermost quantile band) matches
    that ground truth. Without `positive_ids`, falls back to coloring purely by
    `is_anomalous`.
    """
    from .anomaly import QuantileCurveFlagger

    flagger = detector.last_method
    if not isinstance(flagger, QuantileCurveFlagger):
        raise ValidationError("plot_anomaly_quantile_bands requires a QuantileCurveFlagger result")

    fig, ax = plt.subplots(figsize=figsize)

    if scan_type != "fetal":
        _add_birth_line(ax)

    ref_ages, ref_values = detector.reference_ages, detector.reference_values
    age_min = float(np.min(np.concatenate([ref_ages, flag_result['scan_age'].to_numpy()])))
    age_max = float(np.max(np.concatenate([ref_ages, flag_result['scan_age'].to_numpy()])))
    age_grid = np.linspace(age_min, age_max, 100)

    curves = flagger.get_all_curves(age_grid)
    quantile_colors = sns.color_palette("viridis", len(curves))

    sorted_quantiles = sorted(curves.keys())
    lowest_q, highest_q = sorted_quantiles[0], sorted_quantiles[-1]
    ax.fill_between(age_grid, curves[lowest_q], curves[highest_q], color='#2E86AB',
                     alpha=0.12, label=f'P{lowest_q:g}-P{highest_q:g} band', zorder=1)

    for color, q in zip(quantile_colors, sorted_quantiles):
        ax.plot(age_grid, curves[q], color=color, linewidth=2.5, alpha=0.9,
                label=f'P{q:g}', zorder=2)

    ax.scatter(ref_ages, ref_values, alpha=0.5, s=40, color='#95A5A6',
               edgecolors='white', linewidth=0.5, label='Reference subjects', zorder=3)

    data = _split_by_class(flag_result, positive_ids)
    ax.scatter(data['scan_age'], data['value'], alpha=0.85, s=80,
               color=data['point_color'], edgecolors='white', linewidth=1, zorder=4)
    _add_correctness_marks(ax, data, 'scan_age', 'value')
    _annotate_subject_points(ax, data, 'scan_age', 'value', show_subject_labels=show_subject_labels)

    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')

    title_parts = ['Quantile Curve Anomaly Detection'] + _title_parts_for(structure, hemisphere, feature, scan_type)
    ax.set_title(' - '.join(title_parts), fontweight='bold', pad=20)

    _legend_with_class_handles(ax, positive_ids, frameon=True, fancybox=True, shadow=True, loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_anomaly_mad_comparison(cohort: CohortFeatureContainer,
                                 flag_result: pd.DataFrame,
                                 structure: Optional[str] = None,
                                 hemisphere: Optional[str] = None,
                                 feature: Optional[str] = None,
                                 scan_type: Optional[str] = None,
                                 age_bin_width: float = 8.0,
                                 positive_ids: Optional[List[str]] = None,
                                 show_subject_labels: bool = False,
                                 figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    MAD Cross-Sectional Anomaly Plot.

    Scatter of test subjects (age vs. value); vertical dashed lines mark age-bin
    edges, since the underlying technique compares each subject only to others in
    the same bin (see MADCrossSectionalFlagger) and there is no continuous fitted
    trajectory to draw. If `positive_ids` (ground-truth pathological subject ids)
    is given, points are colored by true class - orange for pathological, light
    blue for negative - with a green tick/red X marking whether `is_anomalous`
    matches that ground truth. Without `positive_ids`, falls back to coloring
    purely by `is_anomalous`.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if scan_type != "fetal":
        _add_birth_line(ax)

    data = _split_by_class(flag_result, positive_ids)
    data['_age_bin'] = (data['scan_age'] // age_bin_width) * age_bin_width
    for bin_edge in sorted(data['_age_bin'].unique())[1:]:
        ax.axvline(x=bin_edge, color='#BDC3C7', linestyle=':', alpha=0.6, linewidth=1, zorder=1)

    ax.scatter(data['scan_age'], data['value'], alpha=0.85, s=80,
               color=data['point_color'], edgecolors='white', linewidth=1, zorder=4)
    _add_correctness_marks(ax, data, 'scan_age', 'value')
    _annotate_subject_points(ax, data, 'scan_age', 'value', show_subject_labels=show_subject_labels)

    ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
    ax.set_ylabel(f'{feature or "Feature"} Value', fontweight='bold')

    title_parts = ['MAD Cross-Sectional Anomaly Detection'] + _title_parts_for(structure, hemisphere, feature, scan_type)
    ax.set_title(' - '.join(title_parts), fontweight='bold', pad=20)

    n_flagged = int(data['is_anomalous'].sum())
    ax.text(0.02, 0.98, f'{n_flagged}/{len(data)} flagged',
            transform=ax.transAxes, fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7),
            verticalalignment='top')

    _legend_with_class_handles(ax, positive_ids, frameon=True, fancybox=True, shadow=True, loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_anomaly_distribution_shape(cohort: CohortFeatureContainer,
                                     detector: 'AnomalyDetector',
                                     flag_result: pd.DataFrame,
                                     structure: Optional[str] = None,
                                     hemisphere: Optional[str] = None,
                                     feature: Optional[str] = None,
                                     scan_type: Optional[str] = None,
                                     positive_ids: Optional[List[str]] = None,
                                     show_subject_labels: bool = False,
                                     figsize: Tuple[int, int] = (14, 6)) -> plt.Figure:
    """
    Distribution-Shape Anomaly Plot.

    Two panels - skewness vs. age and robust dispersion vs. age - each with its own
    fitted reference curve and confidence band, reference subjects in light gray.
    If `positive_ids` (ground-truth pathological subject ids) is given, test
    subjects are colored by their true class - orange for pathological, light blue
    for negative - with a green tick/red X marking whether the flagger's
    `is_anomalous` call (max of the two panels' |z-scores|) matches that ground
    truth. Without `positive_ids`, falls back to coloring purely by `is_anomalous`.
    """
    from .anomaly import DistributionShapeFlagger

    flagger = detector.last_method
    if not isinstance(flagger, DistributionShapeFlagger):
        raise ValidationError("plot_anomaly_distribution_shape requires a DistributionShapeFlagger result")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ref_ages = detector.reference_ages
    age_min = float(np.min(np.concatenate([ref_ages, flag_result['scan_age'].to_numpy()])))
    age_max = float(np.max(np.concatenate([ref_ages, flag_result['scan_age'].to_numpy()])))
    age_grid = np.linspace(age_min, age_max, 100)

    data = _split_by_class(flag_result, positive_ids)

    panel_specs = [
        (ax1, 'Skewness', flagger.reference_skewness, flagger._skewness_curve, 'skewness', 'skewness_zscore'),
        (ax2, 'Dispersion (MAD/|median|)', flagger.reference_dispersion, flagger._dispersion_curve,
         'dispersion', 'dispersion_zscore'),
    ]

    for ax, label, ref_stat, curve, value_col, zscore_col in panel_specs:
        predictions = curve.fitted_model.predict(age_grid)
        lower, upper = curve.band(age_grid)

        ax.fill_between(age_grid, lower, upper, color='#2E86AB', alpha=0.15, label='±1.96σ band', zorder=1)
        ax.plot(age_grid, predictions, color='#2E86AB', linewidth=3, alpha=0.9, label='Reference curve', zorder=2)
        ax.scatter(ref_ages, ref_stat, alpha=0.5, s=40, color='#95A5A6',
                   edgecolors='white', linewidth=0.5, label='Reference subjects', zorder=3)

        ax.scatter(data['scan_age'], data[value_col], alpha=0.85, s=80,
                   color=data['point_color'], edgecolors='white', linewidth=1, zorder=4)
        _add_correctness_marks(ax, data, 'scan_age', value_col, fontsize=9)
        _annotate_subject_points(
            ax, data, 'scan_age', value_col, show_subject_labels=show_subject_labels
        )

        ax.set_xlabel('Normalized Age (weeks)', fontweight='bold')
        ax.set_ylabel(label, fontweight='bold')
        ax.set_title(label, fontweight='bold')
        ax.grid(True, alpha=0.3)

    title_parts = ['Distribution-Shape Anomaly Detection'] + _title_parts_for(structure, hemisphere, feature, scan_type)
    fig.suptitle(' - '.join(title_parts), fontweight='bold', y=1.02)

    _legend_with_class_handles(ax1, positive_ids, frameon=True, fancybox=True, shadow=True, loc='best', fontsize=8)
    plt.tight_layout()
    return fig


def plot_anomaly_mahalanobis(detector: 'MultivariateAnomalyDetector',
                              flag_result: pd.DataFrame,
                              show_subject_labels: bool = False,
                              figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
    """
    Multivariate (Mahalanobis) Anomaly Plot.

    Per-subject Mahalanobis distance (d²) against the reference covariance, sorted
    ascending, with a chi-squared-derived significance threshold line. There is no
    continuous trajectory to draw (the covariance lives in a >2D residual space), so
    this mirrors the MAD cross-sectional plot's bar/scatter style rather than a curve.
    """
    from scipy.stats import chi2

    fig, ax = plt.subplots(figsize=figsize)

    data = flag_result.sort_values('mahalanobis_d2').reset_index(drop=True)
    p = len(detector.dimension_labels)
    threshold_d2 = float(chi2.ppf(1 - 0.05, df=p))  # default chi2_p threshold for the reference line

    colors = ['#E74C3C' if anomalous else '#3498DB' for anomalous in data['is_anomalous']]
    ax.bar(range(len(data)), data['mahalanobis_d2'], color=colors, alpha=0.85,
           edgecolor='white', linewidth=1)

    ax.axhline(y=threshold_d2, color='black', linestyle='--', alpha=0.6, linewidth=1.5,
               label=f'χ² threshold (p={p}, α=0.05)')

    ax.set_xticks(range(len(data)))
    if show_subject_labels:
        ax.set_xticklabels(data['subject_id'], rotation=45, ha='right', fontsize=8)
    else:
        ax.set_xticklabels([])
    ax.set_ylabel('Mahalanobis d²', fontweight='bold')
    ax.set_xlabel('Subject', fontweight='bold')

    dims_label = ", ".join(detector.dimension_labels)
    ax.set_title(f'Multivariate Anomaly Detection (Mahalanobis)\nDimensions: {dims_label}',
                 fontweight='bold', pad=20, fontsize=10)

    n_flagged = int(data['is_anomalous'].sum())
    ax.text(0.02, 0.98, f'{n_flagged}/{len(data)} flagged',
            transform=ax.transAxes, fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7),
            verticalalignment='top')

    ax.legend(frameon=True, fancybox=True, shadow=True, loc='best')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    return fig