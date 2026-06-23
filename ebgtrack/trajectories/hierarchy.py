import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Type, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from .container import CohortFeatureContainer
    from .anomaly import AnomalyDetector, AnomalyFlagger, SubjectSelector
    from ..cohorts.cohort import Cohort
    import matplotlib.pyplot as plt

from ..utils.print_utils import *
from ..utils.exceptions import ValidationError, ProcessingError
from .models import FittingModel, select_best_model, LinearModel, LogisticModel, ExponentialModel, BiphasicModel


def _reduce_values(values: np.ndarray, reduction: str) -> float:
    """Reduce an array of raw feature values to a scalar using the given method."""
    if isinstance(values, np.ndarray) and values.size > 1:
        if reduction == 'mean':
            return float(np.mean(values))
        elif reduction == 'median':
            return float(np.median(values))
        elif reduction == 'std':
            return float(np.std(values))
        elif reduction == 'sum':
            return float(np.sum(values))
        elif reduction == 'skew':
            from scipy.stats import skew as _scipy_skew
            return float(_scipy_skew(values))
        else:
            raise ValidationError(f"Unknown reduction method: {reduction}")
    return float(values) if hasattr(values, '__float__') else float(values[0])


def _robust_zscore(value: float, others: np.ndarray) -> float:
    """MAD-based robust z-score of value against a set of reference values."""
    median = np.median(others)
    mad = np.median(np.abs(others - median))
    if mad == 0:
        return 0.0
    return (value - median) / (1.4826 * mad)


def _robust_dispersion(values: np.ndarray) -> float:
    """Robust coefficient of variation (MAD / |median|) of a raw per-vertex/per-structure array."""
    if not isinstance(values, np.ndarray) or values.size < 2:
        return 0.0
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return float(mad / abs(median)) if median != 0 else float('inf')


def _robust_age_binned_value_zscore(
    data: pd.DataFrame,
    reduction: str = 'mean',
    age_bin_width: float = 8.0,
    min_bin_size: int = 4,
) -> pd.DataFrame:
    """
    Compute a leave-one-out, MAD-based robust z-score of the reduced feature value
    for every row in `data`, comparing each observation only to others in the same
    age bin (width `age_bin_width`, same units as `scan_age`).

    `data` must contain columns: subject_id, scan_age, values (plus optionally scan_id,
    scan_type, which are passed through if present).

    Bins with fewer than `min_bin_size` observations are skipped entirely (too few
    points for a robust comparison) - rows in skipped bins are absent from the result.

    Returns a DataFrame with one row per observation: subject_id, scan_id, scan_age,
    scan_type, value, value_zscore (plus any pass-through columns present in `data`).
    """
    data = data.copy()
    data['_value'] = data['values'].apply(lambda v: _reduce_values(v, reduction))
    data['_age_bin'] = (data['scan_age'] // age_bin_width) * age_bin_width

    rows = []
    for _, bin_data in data.groupby('_age_bin'):
        if len(bin_data) < min_bin_size:
            continue

        values = bin_data['_value'].to_numpy(dtype=float)

        for i, (_, row) in enumerate(bin_data.iterrows()):
            other_values = np.delete(values, i)
            value_z = _robust_zscore(row['_value'], other_values)

            rows.append({
                'subject_id': row['subject_id'],
                'scan_id': row.get('scan_id'),
                'scan_age': row['scan_age'],
                'scan_type': row.get('scan_type'),
                'value': row['_value'],
                'value_zscore': value_z,
            })

    return pd.DataFrame(rows)


class FeatureAccessor:
    """
    Acts as an interface to filter and analyze data from the cohort's DataFrame.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', filters: Dict[str, Any]):
        self._cohort = cohort
        self._filters = filters

    def __repr__(self) -> str:
        data = self._get_filtered_data()
        num_subjects = data['subject_id'].nunique() if not data.empty else 0
        filter_desc = []
        for key, value in self._filters.items():
            if value is not None:
                filter_desc.append(f"{key}={value}")
        filter_str = ", ".join(filter_desc) if filter_desc else "no filters"
        return f"<FeatureAccessor: {filter_str} ({num_subjects} subjects, {len(data)} observations)>"

    def _get_filtered_data(self) -> pd.DataFrame:
        """
        Applies the accessor's filters to the cohort's data to get a relevant subset.
        """
        data = self._cohort.data
        for key, value in self._filters.items():
            if value is not None:
                data = data[data[key] == value]
        return data

    def _get_all_values(self) -> np.ndarray:
        """
        Extracts and concatenates all numerical values from the filtered data.
        """
        filtered_data = self._get_filtered_data()
        if filtered_data.empty:
            return np.array([])
        return np.concatenate(filtered_data['values'].tolist())

    def get_stats(self) -> Dict[str, float]:
        """
        Calculates and returns a dictionary of overall descriptive statistics.
        """
        all_values = self._get_all_values()
        if all_values.size == 0:
            return {'mean': 0.0, 'std': 0.0, 'median': 0.0, 'count': 0}
        
        return {
            'mean': float(np.mean(all_values)),
            'std': float(np.std(all_values)),
            'median': float(np.median(all_values)),
            'count': int(all_values.size)
        }

    def get_subject_stats(self) -> pd.DataFrame:
        """
        Returns a DataFrame of statistics calculated for each subject.
        """
        data = self._get_filtered_data().copy()
        if data.empty:
            return pd.DataFrame()
        
        # Calculate stats for each row (subject)
        data['mean'] = data['values'].apply(np.mean)
        data['std'] = data['values'].apply(np.std)
        data['median'] = data['values'].apply(np.median)
        data['count'] = data['values'].apply(len)
        
        return data[['subject_id', 'scan_age', 'scan_type', 'feature', 'structure', 'hemisphere', 'mean', 'std', 'median', 'count']]
    
    def fit_model(self, model_class: Type[FittingModel], reduction: Optional[str] = None, **kwargs) -> FittingModel:
        """
        Fit a specific model to the age vs feature data.

        Args:
            model_class: The model class to fit (e.g., LinearModel, LogisticModel)
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum', 'skew')
            **kwargs: Additional arguments passed to the model's fit method

        Returns:
            The fitted model instance

        Raises:
            ValueError: If feature values are arrays and no reduction is specified
            RuntimeError: If model fitting fails
        """
        data = self._get_filtered_data()
        if data.empty:
            raise ValidationError("No data available for fitting")

        # Prepare age and feature value arrays
        ages = []
        feature_values = []

        for _, row in data.iterrows():
            values = row['values']
            if isinstance(values, np.ndarray) and values.size > 1 and reduction is None:
                raise ValidationError(
                    f"Feature values are arrays with {values.size} elements. "
                    "Please specify a reduction method: 'mean', 'median', 'std', 'sum', or 'skew'"
                )
            feature_values.append(_reduce_values(values, reduction))
            ages.append(row['scan_age'])
        
        ages = np.array(ages)
        feature_values = np.array(feature_values)
        
        # Sort by age for better fitting
        sort_idx = np.argsort(ages)
        ages = ages[sort_idx]
        feature_values = feature_values[sort_idx]
        
        # Fit the model
        model = model_class()
        try:
            model.fit(ages, feature_values, **kwargs)
            return model
        except Exception as e:
            raise ProcessingError("trajectory_fitting", f"Failed to fit {model_class.__name__}: {str(e)}")
    
    def select_best_model(self, reduction: Optional[str] = None, 
                         models_to_test: Optional[List[Type[FittingModel]]] = None,
                         **kwargs) -> Tuple[Optional[FittingModel], Optional[str], Dict[str, float]]:
        """
        Select the best fitting model from a list of models based on AIC.

        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum', 'skew')
            models_to_test: List of model classes to test. If None, uses default set.
            **kwargs: Additional arguments passed to model fitting

        Returns:
            Tuple of (best_model, best_model_name, aic_scores)

        Raises:
            ValueError: If feature values are arrays and no reduction is specified
        """
        data = self._get_filtered_data()
        if data.empty:
            raise ValidationError("No data available for model selection")

        # Prepare age and feature value arrays
        ages = []
        feature_values = []

        for _, row in data.iterrows():
            values = row['values']
            if isinstance(values, np.ndarray) and values.size > 1 and reduction is None:
                raise ValidationError(
                    f"Feature values are arrays with {values.size} elements. "
                    "Please specify a reduction method: 'mean', 'median', 'std', 'sum', or 'skew'"
                )
            feature_values.append(_reduce_values(values, reduction))
            ages.append(row['scan_age'])
        
        ages = np.array(ages)
        feature_values = np.array(feature_values)
        
        # Sort by age for better fitting
        sort_idx = np.argsort(ages)
        ages = ages[sort_idx]
        feature_values = feature_values[sort_idx]
        
        # Use default models if none specified
        if models_to_test is None:
            models_to_test = [LinearModel, LogisticModel, ExponentialModel, BiphasicModel]
        
        # Create model instances
        model_instances = [model_class() for model_class in models_to_test]
        
        # Use the select_best_model function from models.py
        return select_best_model(ages, feature_values, model_instances, **kwargs)

    @property
    def data(self) -> pd.DataFrame:
        """
        Returns the sub-dataframe for this accessor (all subjects, all values).
        """
        return self._get_filtered_data()

    def flag_outlier_scans(self, reduction: str = 'mean', threshold: float = 2.5,
                            age_bin_width: float = 8.0,
                            dispersion_threshold: float = 3.5,
                            min_dispersion_ratio: float = 0.05) -> pd.DataFrame:
        """
        Flags scans whose feature values look broken, combining two signals:

        1. Cross-subject: the reduced value is compared to other subjects in the same
           age bin using a robust MAD-based z-score (no curve fitting involved, so a
           handful of broken scans can't distort a fitted trajectory and hide themselves).
        2. Within-subject: the internal dispersion of the raw vertex-level array
           (robust coefficient of variation = MAD / |median| across vertices) is compared
           to the same metric for other subjects in the same age bin. A structure that's
           far noisier than usual (broken mesh, registration failure) or suspiciously flat
           (constant/corrupted values) is flagged even if its reduced value looks normal.

        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            threshold: Absolute robust z-score on the reduced value above which an
                observation is flagged for the cross-subject signal
            age_bin_width: Width (in same units as scan_age) of the age bins used to
                group subjects before comparing them
            dispersion_threshold: Absolute robust z-score on the internal coefficient of
                variation above which an observation is flagged for the within-subject signal
            min_dispersion_ratio: Bins with fewer than this fraction of the cohort's
                subjects are skipped (too few points for a robust comparison)

        Returns:
            DataFrame with one row per scan, columns:
            subject_id, scan_id, scan_age, scan_type, value, value_zscore, value_is_outlier,
            internal_cv, internal_cv_zscore, dispersion_is_outlier, is_outlier.
            Empty if there isn't enough data.
        """
        data = self._get_filtered_data().copy()
        if data.empty or data['subject_id'].nunique() < 4:
            return pd.DataFrame(columns=[
                'subject_id', 'scan_id', 'scan_age', 'scan_type', 'value', 'value_zscore',
                'value_is_outlier', 'internal_cv', 'internal_cv_zscore',
                'dispersion_is_outlier', 'is_outlier'
            ])

        data['_value'] = data['values'].apply(lambda v: _reduce_values(v, reduction))
        data['_internal_cv'] = data['values'].apply(_robust_dispersion)
        data['_age_bin'] = (data['scan_age'] // age_bin_width) * age_bin_width

        min_bin_size = max(4, int(np.ceil(min_dispersion_ratio * data['subject_id'].nunique())))

        rows = []
        for _, bin_data in data.groupby('_age_bin'):
            if len(bin_data) < min_bin_size:
                continue

            values = bin_data['_value'].to_numpy(dtype=float)
            cvs = bin_data['_internal_cv'].to_numpy(dtype=float)

            for i, (_, row) in enumerate(bin_data.iterrows()):
                other_values = np.delete(values, i)
                other_cvs = np.delete(cvs, i)

                value_z = _robust_zscore(row['_value'], other_values)
                cv_z = _robust_zscore(row['_internal_cv'], other_cvs)

                value_is_outlier = abs(value_z) > threshold
                dispersion_is_outlier = abs(cv_z) > dispersion_threshold

                rows.append({
                    'subject_id': row['subject_id'],
                    'scan_id': row.get('scan_id'),
                    'scan_age': row['scan_age'],
                    'scan_type': row['scan_type'],
                    'value': row['_value'],
                    'value_zscore': value_z,
                    'value_is_outlier': value_is_outlier,
                    'internal_cv': row['_internal_cv'],
                    'internal_cv_zscore': cv_z,
                    'dispersion_is_outlier': dispersion_is_outlier,
                    'is_outlier': value_is_outlier or dispersion_is_outlier
                })

        return pd.DataFrame(rows)

    # ===== ANOMALY DETECTION METHODS =====

    def fit_anomaly_detector(
        self,
        reference: 'SubjectSelector',
        model_class: Type[FittingModel],
        reduction: str = 'mean',
        full_cohort: Optional['Cohort'] = None,
        robust_controls: bool = False,
        robust_threshold: float = 3.0,
        robust_min_remaining: Optional[int] = None,
        **fit_kwargs: Any,
    ) -> 'AnomalyDetector':
        """
        Fit a normative trajectory on a reference set of subjects for this accessor's
        (structure, hemisphere, feature) selection, to later flag other subjects against it.

        Args:
            reference: Subject ids, a Cohort, or a FilterCondition (e.g. ~has_finding(X))
                defining the reference/normative subjects.
            model_class: FittingModel subclass to fit on the reference (age, value) pairs.
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            full_cohort: Required only if `reference` is a FilterCondition, to resolve it.
            robust_controls: If True, iteratively excludes reference subjects who are too
                influential on the fitted curve (explicit leave-one-out refit), instead of
                requiring a separate, feature-specific outlier filter. The exclusion is
                local to this fit only - it does not remove the subject from the cohort or
                from any other feature's reference set. See AnomalyDetector.fit and
                models.fit_robust for details; excluded ids end up in `detector.excluded_reference_ids`.
            robust_threshold: Forwarded to AnomalyDetector.fit (leave-one-out studentized
                residual cutoff, default 3.0; ignored unless robust_controls=True).
            robust_min_remaining: Forwarded to AnomalyDetector.fit (ignored unless robust_controls=True).
            **fit_kwargs: Forwarded to AnomalyDetector.fit().

        Returns:
            A fitted AnomalyDetector, ready for `.flag(test, method)` and `.plot()`.

        Example:
            >>> from ebgtrack.trajectories import LinearModel
            >>> from ebgtrack.cohorts.filters import has_finding
            >>> detector = cohort.features.pial.l.lgi.fit_anomaly_detector(
            ...     reference=~has_finding(CorticalDysplasia), model_class=LinearModel,
            ...     full_cohort=cohort, robust_controls=True,
            ... )
            >>> detector.excluded_reference_ids
        """
        from .anomaly import AnomalyDetector

        detector = AnomalyDetector(
            accessor=self, reference=reference, model_class=model_class,
            reduction=reduction, full_cohort=full_cohort,
        )
        return detector.fit(
            robust_controls=robust_controls, robust_threshold=robust_threshold,
            robust_min_remaining=robust_min_remaining, **fit_kwargs,
        )

    def flag_anomalies(
        self,
        reference: 'SubjectSelector',
        test: 'SubjectSelector',
        model_class: Type[FittingModel],
        method: Union[str, 'AnomalyFlagger'] = 'residual_zscore',
        reduction: str = 'mean',
        full_cohort: Optional['Cohort'] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        One-shot shortcut for `fit_anomaly_detector(...).flag(test, method)`.

        See `fit_anomaly_detector` and `AnomalyDetector.flag` for argument details.
        """
        detector = self.fit_anomaly_detector(
            reference=reference, model_class=model_class, reduction=reduction, full_cohort=full_cohort,
        )
        return detector.flag(test=test, method=method, full_cohort=full_cohort, **kwargs)

    # ===== PLOTTING METHODS =====

    def plot_trajectory(self, reduction: str = 'mean',
                       models_to_fit: Optional[List[Type[FittingModel]]] = None,
                       figsize: Tuple[int, int] = (12, 8)) -> 'plt.Figure':
        """
        Plot age vs feature value scatter plot with model fits.
        
        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            models_to_fit: List of model classes to fit. If None, uses default set.
            figsize: Figure size tuple
            
        Returns:
            Matplotlib figure object
        """
        # Import here to avoid circular imports
        from .visualization import plot_age_feature_scatter_with_models
        
        return plot_age_feature_scatter_with_models(
            cohort=self._cohort,
            structure=self._filters.get('structure'),
            hemisphere=self._filters.get('hemisphere'),
            feature=self._filters.get('feature'),
            scan_type=self._filters.get('scan_type'),
            reduction=reduction,
            models_to_fit=models_to_fit,
            figsize=figsize
        )
    
    def plot_boxplots_by_age(self, reduction: str = 'mean',
                            age_bin_width: float = 5.0,
                            figsize: Tuple[int, int] = (14, 8)) -> 'plt.Figure':
        """
        Plot feature distribution box plots over age bins.
        
        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            age_bin_width: Width of age bins in weeks
            figsize: Figure size tuple
            
        Returns:
            Matplotlib figure object
        """
        from .visualization import plot_feature_distribution_boxplots_by_age_bins
        
        return plot_feature_distribution_boxplots_by_age_bins(
            cohort=self._cohort,
            structure=self._filters.get('structure'),
            hemisphere=self._filters.get('hemisphere'),
            feature=self._filters.get('feature'),
            scan_type=self._filters.get('scan_type'),
            reduction=reduction,
            age_bin_width=age_bin_width,
            figsize=figsize
        )
    
    def plot_growth_velocity(self, reduction: str = 'mean',
                            figsize: Tuple[int, int] = (12, 8)) -> 'plt.Figure':
        """
        Plot growth velocity (rate of change) over age.
        
        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            figsize: Figure size tuple
            
        Returns:
            Matplotlib figure object
        """
        from .visualization import plot_growth_velocity
        
        return plot_growth_velocity(
            cohort=self._cohort,
            structure=self._filters.get('structure'),
            hemisphere=self._filters.get('hemisphere'),
            feature=self._filters.get('feature'),
            scan_type=self._filters.get('scan_type'),
            reduction=reduction,
            figsize=figsize
        )
    
    def plot_spaghetti(self, reduction: str = 'mean',
                      figsize: Tuple[int, int] = (14, 10)) -> 'plt.Figure':
        """
        Plot individual subject trajectories (spaghetti plot) with population average.
        
        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            figsize: Figure size tuple
            
        Returns:
            Matplotlib figure object
        """
        from .visualization import plot_subject_trajectory_spaghetti
        
        return plot_subject_trajectory_spaghetti(
            cohort=self._cohort,
            structure=self._filters.get('structure'),
            hemisphere=self._filters.get('hemisphere'),
            feature=self._filters.get('feature'),
            scan_type=self._filters.get('scan_type'),
            reduction=reduction,
            figsize=figsize
        )

class HierarchyBase:
    """
    Base class for all hierarchy classes providing common functionality.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', accessor: FeatureAccessor):
        self._cohort = cohort
        self._accessor = accessor
    
    @property
    def data(self) -> pd.DataFrame:
        """Returns the filtered data for this hierarchy level."""
        return self._accessor._get_filtered_data()
    
    def get_stats(self) -> Dict[str, Any]:
        """Returns overall statistics for this hierarchy level."""
        return self._accessor.get_stats()

    def get_subject_stats(self) -> pd.DataFrame:
        """Returns subject-specific statistics for this hierarchy level."""
        return self._accessor.get_subject_stats()
    
    def fit_model(self, model_class: Type[FittingModel], reduction: Optional[str] = None, **kwargs) -> FittingModel:
        """Fit a specific model to the age vs feature data."""
        return self._accessor.fit_model(model_class, reduction, **kwargs)
    
    def select_best_model(self, reduction: Optional[str] = None,
                         models_to_test: Optional[List[Type[FittingModel]]] = None,
                         **kwargs) -> Tuple[Optional[FittingModel], Optional[str], Dict[str, float]]:
        """Select the best fitting model based on AIC."""
        return self._accessor.select_best_model(reduction, models_to_test, **kwargs)

    def fit_anomaly_detector(
        self, reference: 'SubjectSelector', model_class: Type[FittingModel],
        reduction: str = 'mean', full_cohort: Optional['Cohort'] = None, **fit_kwargs: Any,
    ) -> 'AnomalyDetector':
        """Fit a normative trajectory on a reference set of subjects (see FeatureAccessor.fit_anomaly_detector)."""
        return self._accessor.fit_anomaly_detector(reference, model_class, reduction, full_cohort, **fit_kwargs)

    def flag_anomalies(
        self, reference: 'SubjectSelector', test: 'SubjectSelector', model_class: Type[FittingModel],
        method: Union[str, 'AnomalyFlagger'] = 'residual_zscore', reduction: str = 'mean',
        full_cohort: Optional['Cohort'] = None, **kwargs: Any,
    ) -> pd.DataFrame:
        """One-shot anomaly flagging (see FeatureAccessor.flag_anomalies)."""
        return self._accessor.flag_anomalies(reference, test, model_class, method, reduction, full_cohort, **kwargs)

    def _get_tree_children(self) -> List[Tuple[str, str]]:
        """Get children for tree representation. Returns list of (name, type) tuples."""
        children = []
        for attr_name in sorted(dir(self)):
            if not attr_name.startswith('_') and attr_name not in [
                'get_stats', 'get_subject_stats', 'data', 'fit_model', 'select_best_model', 
                'fetal', 'neonatal', 'bilateral'
            ]:
                attr = getattr(self, attr_name)
                if isinstance(attr, (HierarchyBase, FeatureAccessor)):
                    if isinstance(attr, FeatureAccessor):
                        children.append((attr_name, 'feature'))
                    elif hasattr(attr, '_structure_name'):
                        children.append((attr_name, 'structure'))
                    elif hasattr(attr, '_hemisphere'):
                        children.append((attr_name, 'hemisphere'))
                    else:
                        children.append((attr_name, 'container'))
        return children
    
    def _format_tree(self, prefix: str = "", is_last: bool = True) -> str:
        """Format this node and its children as a tree."""
        # Get basic info
        num_subjects = self.data['subject_id'].nunique() if not self.data.empty else 0
        
        # Get node type and name
        if hasattr(self, '_structure_name') and hasattr(self, '_hemisphere'):
            node_name = f"{self._structure_name}.{self._hemisphere}"
            node_type = "hemisphere"
        elif hasattr(self, '_structure_name'):
            node_name = self._structure_name
            node_type = "structure"
        else:
            node_name = self.__class__.__name__
            node_type = "container"
        
        # Add scan type filter if present
        scan_filter = ""
        if hasattr(self, '_scan_type'):
            scan_filter = f" [{self._scan_type}]"
        
        # Current node line
        connector = "└── " if is_last else "├── "
        result = f"{prefix}{connector}{node_name}{scan_filter} ({num_subjects} subjects, {node_type})\n"
        
        # Get children
        children = self._get_tree_children()
        
        # Add children
        for i, (child_name, child_type) in enumerate(children):
            is_last_child = (i == len(children) - 1)
            child_prefix = prefix + ("    " if is_last else "│   ")
            
            attr = getattr(self, child_name)
            if isinstance(attr, HierarchyBase):
                result += attr._format_tree(child_prefix, is_last_child)
            else:  # FeatureAccessor
                connector = "└── " if is_last_child else "├── "
                child_data = attr._get_filtered_data()
                child_subjects = child_data['subject_id'].nunique() if not child_data.empty else 0
                result += f"{child_prefix}{connector}{child_name} ({child_subjects} subjects, {child_type})\n"
        
        return result

class HierarchyStructureCortical(HierarchyBase):
    """
    A container for cortical structures, organized by hemisphere and then feature.
    This creates the hierarchy: structure -> hemisphere -> feature
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, cortical_features: Dict[str, Any]):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name}))
        self._structure_name = structure_name
        self._cortical_features = cortical_features
        
        self.l = HierarchyHemisphere(cohort, structure_name, 'l', cortical_features)
        self.r = HierarchyHemisphere(cohort, structure_name, 'r', cortical_features)
    
    @property
    def fetal(self):
        """Returns a filtered version for fetal scans only."""
        return HierarchyStructureCorticalFiltered(self._cohort, self._structure_name, self._cortical_features, 'fetal')
    
    @property
    def neonatal(self):
        """Returns a filtered version for neonatal scans only."""
        return HierarchyStructureCorticalFiltered(self._cohort, self._structure_name, self._cortical_features, 'neonatal')

    def __repr__(self) -> str:
        return f"<CorticalStructure Tree>\n{self._format_tree()}"

class HierarchyStructureCorticalFiltered(HierarchyBase):
    """
    A scan_type-filtered version of HierarchyStructureCortical.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, cortical_features: Dict[str, Any], scan_type: str):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name, 'scan_type': scan_type}))
        self._structure_name = structure_name
        self._cortical_features = cortical_features
        self._scan_type = scan_type
        
        self.l = HierarchyHemisphereFiltered(cohort, structure_name, 'l', cortical_features, scan_type)
        self.r = HierarchyHemisphereFiltered(cohort, structure_name, 'r', cortical_features, scan_type)

    def __repr__(self) -> str:
        return f"<CorticalStructure Tree [{self._scan_type}]>\n{self._format_tree()}"

class HierarchyHemisphere(HierarchyBase):
    """
    A container for hemisphere-specific features within a cortical structure.
    This creates the final level: hemisphere -> feature
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, hemisphere: str, cortical_features: Dict[str, Any]):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name, 'hemisphere': hemisphere}))
        self._structure_name = structure_name
        self._hemisphere = hemisphere
        self._cortical_features = cortical_features
        
        # Dynamically create feature accessors for this structure/hemisphere combination
        for feature_name, config in cortical_features.items():
            if (structure_name == 'white' and config.get("in_white", False)) or \
               (structure_name == 'pial' and config.get("in_pial", False)):
                setattr(self, feature_name, FeatureAccessor(cohort, {
                    'structure': structure_name, 
                    'hemisphere': hemisphere, 
                    'feature': feature_name
                }))
    
    @property
    def fetal(self):
        """Returns a filtered version for fetal scans only."""
        return HierarchyHemisphereFiltered(self._cohort, self._structure_name, self._hemisphere, self._cortical_features, 'fetal')
    
    @property
    def neonatal(self):
        """Returns a filtered version for neonatal scans only."""
        return HierarchyHemisphereFiltered(self._cohort, self._structure_name, self._hemisphere, self._cortical_features, 'neonatal')

    def __repr__(self) -> str:
        return f"<Hemisphere Tree>\n{self._format_tree()}"

class HierarchyHemisphereFiltered(HierarchyBase):
    """
    A scan_type-filtered version of HierarchyHemisphere.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, hemisphere: str, cortical_features: Dict[str, Any], scan_type: str):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name, 'hemisphere': hemisphere, 'scan_type': scan_type}))
        self._structure_name = structure_name
        self._hemisphere = hemisphere
        self._cortical_features = cortical_features
        self._scan_type = scan_type
        
        # Dynamically create feature accessors for this structure/hemisphere combination
        for feature_name, config in cortical_features.items():
            if (structure_name == 'white' and config.get("in_white", False)) or \
               (structure_name == 'pial' and config.get("in_pial", False)):
                setattr(self, feature_name, FeatureAccessor(cohort, {
                    'structure': structure_name, 
                    'hemisphere': hemisphere, 
                    'feature': feature_name,
                    'scan_type': scan_type
                }))

    def __repr__(self) -> str:
        return f"<Hemisphere Tree [{self._scan_type}]>\n{self._format_tree()}"

class HierarchyStructureSubcortical(HierarchyBase):
    """
    A container for subcortical structures, organized by hemisphere and then feature.
    This creates the hierarchy: structure -> hemisphere -> feature
    Handles bilateral structures, midline structures, and asymmetry indices.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, config: Dict[str, Any]):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name}))
        self._structure_name = structure_name
        self._config = config
        
        # Create hemisphere accessors based on configuration, not data existence
        # This allows access patterns like cohort.features.cerebellum.l even before data enrollment
        if config.get('bilateral', False):
            self.l = HierarchySubcorticalHemisphere(cohort, structure_name, 'l')
            self.r = HierarchySubcorticalHemisphere(cohort, structure_name, 'r')
            # Bilateral structures may also have asymmetry indices stored as 'bilateral' hemisphere
            if config.get('asymmetry', False):
                self.bilateral = HierarchySubcorticalHemisphere(cohort, structure_name, 'bilateral')
        else:
            # Non-bilateral structures (midline structures) have bilateral hemisphere
            self.bilateral = HierarchySubcorticalHemisphere(cohort, structure_name, 'bilateral')

    @property
    def fetal(self):
        """Returns a filtered version for fetal scans only."""
        return HierarchyStructureSubcorticalFiltered(self._cohort, self._structure_name, self._config, 'fetal')
    
    @property
    def neonatal(self):
        """Returns a filtered version for neonatal scans only."""
        return HierarchyStructureSubcorticalFiltered(self._cohort, self._structure_name, self._config, 'neonatal')

    def __repr__(self) -> str:
        return f"<SubcorticalStructure Tree>\n{self._format_tree()}"

class HierarchyStructureSubcorticalFiltered(HierarchyBase):
    """
    A scan_type-filtered version of HierarchyStructureSubcortical.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, config: Dict[str, Any], scan_type: str):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name, 'scan_type': scan_type}))
        self._structure_name = structure_name
        self._config = config
        self._scan_type = scan_type
        
        # Create hemisphere accessors based on configuration, not data existence
        if config.get('bilateral', False):
            self.l = HierarchySubcorticalHemisphereFiltered(cohort, structure_name, 'l', scan_type)
            self.r = HierarchySubcorticalHemisphereFiltered(cohort, structure_name, 'r', scan_type)
            # Bilateral structures may also have asymmetry indices stored as 'bilateral' hemisphere
            if config.get('asymmetry', False):
                self.bilateral = HierarchySubcorticalHemisphereFiltered(cohort, structure_name, 'bilateral', scan_type)
        else:
            # Non-bilateral structures (midline structures) have bilateral hemisphere
            self.bilateral = HierarchySubcorticalHemisphereFiltered(cohort, structure_name, 'bilateral', scan_type)

    def __repr__(self) -> str:
        return f"<SubcorticalStructure Tree [{self._scan_type}]>\n{self._format_tree()}"

class HierarchySubcorticalHemisphere(HierarchyBase):
    """
    A container for hemisphere-specific features within a subcortical structure.
    This creates the final level: hemisphere -> feature
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, hemisphere: str):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name, 'hemisphere': hemisphere}))
        self._structure_name = structure_name
        self._hemisphere = hemisphere
        
        # Get feature configuration for this structure
        config = cohort.subcortical_structures_features.get(structure_name, {})
        
        # Create feature accessors based on configuration (which features are enabled)
        for feature_name, is_enabled in config.items():
            # Skip non-feature config keys (but we'll handle asymmetry separately)
            if feature_name == 'bilateral':
                continue
            
            # Handle asymmetry as a special case - it generates 'asymmetry_index' feature
            if feature_name == 'asymmetry' and is_enabled and hemisphere == 'bilateral':
                setattr(self, 'asymmetry_index', FeatureAccessor(cohort, {
                    'structure': structure_name, 
                    'hemisphere': hemisphere, 
                    'feature': 'asymmetry_index'
                }))
                continue
            elif feature_name == 'asymmetry':
                continue
                
            # Only create accessors for enabled features
            if is_enabled:
                # Clean feature name for attribute (replace invalid characters)
                attr_name = feature_name.replace('-', '_').replace(' ', '_')
                setattr(self, attr_name, FeatureAccessor(cohort, {
                    'structure': structure_name, 
                    'hemisphere': hemisphere, 
                    'feature': feature_name
                }))
    
    @property
    def fetal(self):
        """Returns a filtered version for fetal scans only."""
        return HierarchySubcorticalHemisphereFiltered(self._cohort, self._structure_name, self._hemisphere, 'fetal')
    
    @property
    def neonatal(self):
        """Returns a filtered version for neonatal scans only."""
        return HierarchySubcorticalHemisphereFiltered(self._cohort, self._structure_name, self._hemisphere, 'neonatal')

    def __repr__(self) -> str:
        return f"<SubcorticalHemisphere Tree>\n{self._format_tree()}"

class HierarchySubcorticalHemisphereFiltered(HierarchyBase):
    """
    A scan_type-filtered version of HierarchySubcorticalHemisphere.
    """
    def __init__(self, cohort: 'CohortFeatureContainer', structure_name: str, hemisphere: str, scan_type: str):
        super().__init__(cohort, FeatureAccessor(cohort, {'structure': structure_name, 'hemisphere': hemisphere, 'scan_type': scan_type}))
        self._structure_name = structure_name
        self._hemisphere = hemisphere
        self._scan_type = scan_type
        
        # Get feature configuration for this structure
        config = cohort.subcortical_structures_features.get(structure_name, {})
        
        # Create feature accessors based on configuration (which features are enabled)
        for feature_name, is_enabled in config.items():
            # Skip non-feature config keys (but we'll handle asymmetry separately)
            if feature_name == 'bilateral':
                continue
            
            # Handle asymmetry as a special case - it generates 'asymmetry_index' feature
            if feature_name == 'asymmetry' and is_enabled and hemisphere == 'bilateral':
                setattr(self, 'asymmetry_index', FeatureAccessor(cohort, {
                    'structure': structure_name, 
                    'hemisphere': hemisphere, 
                    'feature': 'asymmetry_index',
                    'scan_type': scan_type
                }))
                continue
            elif feature_name == 'asymmetry':
                continue
                
            # Only create accessors for enabled features
            if is_enabled:
                # Clean feature name for attribute (replace invalid characters)
                attr_name = feature_name.replace('-', '_').replace(' ', '_')
                setattr(self, attr_name, FeatureAccessor(cohort, {
                    'structure': structure_name, 
                    'hemisphere': hemisphere, 
                    'feature': feature_name,
                    'scan_type': scan_type
                }))

    def __repr__(self) -> str:
        return f"<SubcorticalHemisphere Tree [{self._scan_type}]>\n{self._format_tree()}"

def _detect_subcortical_structure(index: str, structure_names: List[str]) -> str:
    """
    Detects the subcortical structure based on the index of the DataFrame row and the structure names.
   
    
    Args:
        index (str): The index of the DataFrame row.
        structure_names (List[str]): The list of structure names.

    Returns:
        str: The detected subcortical structure name.
    """
    
    for structure in structure_names:
        if structure in index:
            return structure
    raise ValidationError(f"Could not determine subcortical structure from index: {index}. Available structures: {structure_names}")
