import pandas as pd
import numpy as np
import pyvista as pv
import json
from typing import Dict, Any, List, Optional, Type, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from ..cohorts import Cohort
    from ..cohorts.filters import FilterCondition
    import matplotlib.pyplot as plt

from ..configs.configuration import get_config_value
from ..utils.print_utils import *
from ..utils.exceptions import ValidationError
from .models import FittingModel, select_best_model, LinearModel, LogisticModel, ExponentialModel, BiphasicModel

from .hierarchy import (
    HierarchyStructureCortical, 
    HierarchyStructureSubcortical, 
    FeatureAccessor,
    _detect_subcortical_structure
)
from ..structures import CorticalStructure, Hemisphere

class CohortFeatureContainer:
    """
    Manages brain feature data for a cohort using a tidy DataFrame,
    with a nested structure for intuitive access.
    """
    def __init__(self, name: str):
        self.name = name
        self.data = pd.DataFrame(columns=['subject_id', 'scan_id', 'scan_age', 'scan_type', 'feature', 'structure', 'hemisphere', 'values', 'condition'])
        self.cortical_features = get_config_value("cortical_features")["metrics"]
        self.subcortical_structures_features = get_config_value("subcortical_structures")

        # Dynamically set up the feature hierarchy - structure first, then hemisphere, then feature
        cortical_structures = self._get_cortical_structures()
        for structure_name in cortical_structures:
            setattr(self, structure_name, HierarchyStructureCortical(self, structure_name, self.cortical_features))
        
        for structure_name, config in self.subcortical_structures_features.items():
            setattr(self, structure_name, HierarchyStructureSubcortical(self, structure_name, config))

    def _get_cortical_structures(self) -> List[str]:
        """
        Returns the list of cortical structures based on the cortical features configuration.
        """
        structures = set()
        for feature_name, config in self.cortical_features.items():
            if config.get("in_white", False):
                structures.add(CorticalStructure.WHITE.value)
            if config.get("in_pial", False):
                structures.add(CorticalStructure.PIAL.value)
        return list(structures)
            

    def __repr__(self) -> str:
        num_subjects = self.data['subject_id'].nunique() if not self.data.empty else 0
        header = f"<Cohort Features: {self.name} ({num_subjects} subjects)>"

        structure_names = self._get_cortical_structures() + list(self.subcortical_structures_features.keys())
        if not structure_names:
            return header

        lines = [header]
        for i, structure_name in enumerate(structure_names):
            structure = getattr(self, structure_name, None)
            if structure is None:
                continue
            is_last = (i == len(structure_names) - 1)
            lines.append(structure._format_tree(prefix="", is_last=is_last).rstrip("\n"))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the CohortFeatureContainer to a dictionary for serialization.
        
        Returns:
            Dictionary representation of the container
        """
        return {
            'name': self.name,
            'data': self.data.to_dict('records'),
            'cortical_features': self.cortical_features,
            'subcortical_structures_features': self.subcortical_structures_features
        }
    
    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> 'CohortFeatureContainer':
        """
        Create a CohortFeatureContainer from a dictionary.
        
        Args:
            data_dict: Dictionary representation of the container
            
        Returns:
            CohortFeatureContainer instance
        """
        container = cls(data_dict['name'])
        container.data = pd.DataFrame(data_dict['data'])
        
        # Reconstruct the hierarchy
        cortical_structures = container._get_cortical_structures()
        for structure_name in cortical_structures:
            setattr(container, structure_name, HierarchyStructureCortical(container, structure_name, container.cortical_features))
        
        for structure_name, config in container.subcortical_structures_features.items():
            setattr(container, structure_name, HierarchyStructureSubcortical(container, structure_name, config))
        
        return container
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """
        Get summary statistics for the feature data.
        
        Returns:
            Dictionary containing summary statistics
        """
        if self.data.empty:
            return {}
        
        return {
            'total_subjects': self.data['subject_id'].nunique(),
            'total_features': self.data['feature'].nunique(),
            'scan_types': self.data['scan_type'].unique().tolist(),
            'structures': self.data['structure'].unique().tolist(),
            'hemispheres': self.data['hemisphere'].unique().tolist(),
            'conditions': self.data['condition'].unique().tolist(),
            'age_range': {
                'min': float(self.data['scan_age'].min()),
                'max': float(self.data['scan_age'].max()),
                'mean': float(self.data['scan_age'].mean())
            }
        }
    
    def where(self, filter_condition: 'FilterCondition') -> 'CohortFeatureContainer':
        """
        Filter the feature data using a filter condition.
        
        This method uses the same filtering system as cohorts, allowing you to
        apply conditions to feature data using logical operators.
        
        Args:
            filter_condition: A FilterCondition or FilterExpression to apply
            
        Returns:
            A new CohortFeatureContainer with filtered data
            
        Note:
            This method uses DataFrame.apply() with axis=1 which may be slow for
            very large datasets (>100k rows). For better performance, consider
            filtering at the cohort level before enrolling features.
            
        Examples:
            >>> from ebgtrack.cohorts.filters import scan_type, structure, ga_greater_than
            >>> 
            >>> # Filter by scan type
            >>> fetal_features = features.where(scan_type("fetal"))
            >>> 
            >>> # Filter by structure and hemisphere
            >>> from ebgtrack.cohorts.filters import structure, hemisphere
            >>> white_left = features.where(structure("white") & hemisphere("l"))
            >>> 
            >>> # Filter by age
            >>> early_scans = features.where(ga_greater_than(25))
            >>> 
            >>> # Complex filtering with logical operators
            >>> filtered = features.where(
            ...     scan_type("fetal") & structure("white") & ga_greater_than(25)
            ... )
        """
        if self.data.empty:
            return self
        
        # Apply the filter condition to each row
        # Note: Using apply() for flexibility. While not as fast as vectorized operations,
        # it allows complex filter conditions with arbitrary logic.
        mask = self.data.apply(lambda row: filter_condition.evaluate_dataframe_row(row), axis=1)
        
        # Create a new container with filtered data
        filtered_container = CohortFeatureContainer(f"{self.name}_filtered")
        filtered_container.data = self.data[mask].copy()
        
        return filtered_container

    def add_feature_data(self, subject_id: str, scan_age: float, scan_type: str, feature: str,
                           structure: str, hemisphere: str, values: np.ndarray,
                           ga_at_birth: Optional[float] = None, condition: Optional[str] = None,
                           scan_id: Optional[str] = None):
        """
        Add a row of feature data to the cohort's main DataFrame with age normalization.

        Args:
            subject_id: Subject identifier
            scan_age: Age at scan
            scan_type: Type of scan ('fetal' or 'neonatal')
            feature: Feature name
            structure: Brain structure name
            hemisphere: Hemisphere ('l', 'r', or 'bilateral')
            values: Feature values array
            ga_at_birth: Gestational age at birth (required for neonatal scans)
            condition: Clinical condition of the subject
            scan_id: Unique identifier of the scan this observation comes from
        """
        # Normalize age based on scan type
        normalized_age = scan_age
        if scan_type == 'neonatal':
            if ga_at_birth is None:
                raise ValidationError("ga_at_birth is required for neonatal scans")
            # For neonatal scans: normalized_age = ga_at_birth + postnatal_age
            normalized_age = ga_at_birth + scan_age

        new_row = pd.DataFrame([{
            'subject_id': subject_id,
            'scan_id': scan_id,
            'scan_age': normalized_age,  # Use normalized age
            'original_scan_age': scan_age,  # Keep original age for reference
            'scan_type': scan_type,
            'feature': feature,
            'structure': structure,
            'hemisphere': hemisphere,
            'values': values,
            'ga_at_birth': ga_at_birth,
            'condition': condition or 'Neurotypical'  # Default to Neurotypical if not specified
        }])
        self.data = pd.concat([self.data, new_row], ignore_index=True)




    def add_cortical_features(self, features_df: pd.DataFrame, subject_id: str, scan_age: float, scan_type: str, ga_at_birth: Optional[float] = None, condition: Optional[str] = None, scan_id: Optional[str] = None):
        """
        Load cortical features from a DataFrame containing paths to mesh files.

        Args:
            cohort: The Cohort object to add data to.
            features_df: DataFrame with the columns 'surface', 'surface_path', and 'feature'.
            subject_id: The subject's ID.
            scan_age: The age at the time of the scan.
            scan_type: The type of scan (e.g., "fetal" or "neonatal").
            ga_at_birth: Gestational age at birth (required for neonatal scans).
            condition: Clinical condition of the subject.
            scan_id: Unique identifier of the scan these features come from.
        """
        print_progress(f"Loading cortical features for subject: {subject_id}...")
        for row in features_df.itertuples():
            try:
                # Extract information from the DataFrame row
                surface_str = str(row.surface)  # Ensure it's a string
                structure_name, hemisphere = surface_str.lower().split("_") # e.g., "white_l" -> "white", "l"

                # Validate structure and hemisphere using enums
                try:
                    CorticalStructure.from_string(structure_name)
                    Hemisphere.from_string(hemisphere)
                except ValueError as ve:
                    print_warning(f"Invalid structure/hemisphere in {surface_str}: {ve}")
                    continue

                mesh_path = row.surface_path
                feature_name = str(row.feature)  # Ensure it's a string

                # Load the mesh file and extract the data array
                mesh = pv.read(mesh_path)
                if mesh is None:
                    raise ValidationError(f"Failed to load mesh from {mesh_path}")
                feature_values = np.array(mesh[feature_name])

                # Add feature data to the cohort
                self.add_feature_data(
                    subject_id=subject_id,
                    scan_age=scan_age,
                    scan_type=scan_type,
                    feature=feature_name,
                    structure=structure_name,
                    hemisphere=hemisphere,
                    values=feature_values,
                    ga_at_birth=ga_at_birth,
                    condition=condition,
                    scan_id=scan_id
                )
            except Exception as e:
                print_error(f"Error processing row {row.Index}: {e}")
        print_success(f"Loading of cortical features for subject {subject_id} complete.")



    def add_subcortical_features(self, features_df: pd.DataFrame, subject_id: str, scan_age: float, scan_type: str, ga_at_birth: Optional[float] = None, condition: Optional[str] = None, scan_id: Optional[str] = None):
        """
        Helper function to load subcortical features from a DataFrame.

        Args:
            features_df: DataFrame containing subcortical features data, where the index contains
                        structure names and columns contain feature names.
            subject_id: The subject's ID.
            scan_age: The age at the time of the scan.
            scan_type: The type of scan (e.g., "fetal" or "neonatal").
            ga_at_birth: Gestational age at birth (required for neonatal scans).
            condition: Clinical condition of the subject.
            scan_id: Unique identifier of the scan these features come from.
        """
        print_progress(f"Loading subcortical features from DataFrame for subject: {subject_id}...")

        # Get available structure names from configuration
        structure_names = list(self.subcortical_structures_features.keys())

        for index, row in features_df.iterrows():
            try:
                # Detect the structure name using the _detect_subcortical_structure function
                structure_key = str(index)
                detected_structure = _detect_subcortical_structure(structure_key, structure_names)

                # Handle asymmetry indices separately
                if structure_key.endswith('_asymmetry'):
                    # Store asymmetry indices as a dedicated feature key used by the hierarchy
                    # (vector across enabled metrics, aligned to the DataFrame columns order).
                    # In practice these rows usually contain a single scalar (the asymmetry index).
                    # We store only the present numeric values to avoid polluting the vector with NaNs.
                    asym_values: List[float] = []
                    for feature_name in features_df.columns:
                        v = row[feature_name]
                        if pd.notna(v):
                            asym_values.append(float(v))

                    if asym_values:
                        self.add_feature_data(
                            subject_id=subject_id,
                            scan_age=scan_age,
                            scan_type=scan_type,
                            feature='asymmetry_index',
                            structure=detected_structure,
                            hemisphere='bilateral',
                            values=np.array(asym_values, dtype=float),
                            ga_at_birth=ga_at_birth,
                            condition=condition,
                            scan_id=scan_id
                        )
                    continue

                # Determine structure name and hemisphere
                if structure_key.endswith('_L'):
                    structure_name = detected_structure
                    hemisphere = 'l'
                elif structure_key.endswith('_R'):
                    structure_name = detected_structure
                    hemisphere = 'r'
                else:
                    # Midline structures
                    structure_name = detected_structure
                    hemisphere = 'bilateral'

                # Add each feature for this structure
                for feature_name in features_df.columns:
                    feature_value = row[feature_name]
                    if pd.notna(feature_value):  # Skip NaN values
                        self.add_feature_data(
                            subject_id=subject_id,
                            scan_age=scan_age,
                            scan_type=scan_type,
                            feature=feature_name,
                            structure=structure_name,
                            hemisphere=hemisphere,
                            values=np.array([feature_value]),
                            ga_at_birth=ga_at_birth,
                            condition=condition,
                            scan_id=scan_id
                        )

            except Exception as e:
                print_error(f"Error processing subcortical structure {index}: {e}")
                continue

        print_success(f"Loading of subcortical features from DataFrame for subject {subject_id} complete.")

    def fit_model(self, model_class: Type[FittingModel], reduction: Optional[str] = None, **kwargs) -> FittingModel:
        """
        Fit a specific model to the age vs feature data for the entire cohort.
        
        Args:
            model_class: The model class to fit (e.g., LinearModel, LogisticModel)
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            **kwargs: Additional arguments passed to the model's fit method
            
        Returns:
            The fitted model instance
        """
        accessor = FeatureAccessor(self, {})  # No filters - use all data
        return accessor.fit_model(model_class, reduction, **kwargs)
    
    def select_best_model(self, reduction: Optional[str] = None, 
                         models_to_test: Optional[List[Type[FittingModel]]] = None,
                         **kwargs) -> Tuple[Optional[FittingModel], Optional[str], Dict[str, float]]:
        """
        Select the best fitting model for the entire cohort based on AIC.
        
        Args:
            reduction: How to reduce array values to scalars ('mean', 'median', 'std', 'sum')
            models_to_test: List of model classes to test. If None, uses default set.
            **kwargs: Additional arguments passed to model fitting
            
        Returns:
            Tuple of (best_model, best_model_name, aic_scores)
        """
        accessor = FeatureAccessor(self, {})  # No filters - use all data
        return accessor.select_best_model(reduction, models_to_test, **kwargs)

    def fit_anomaly_detector(self, reference, model_class: Type[FittingModel],
                              reduction: str = 'mean', full_cohort=None, **fit_kwargs):
        """
        Fit a normative trajectory on a reference set of subjects for the entire cohort
        (no structure/hemisphere/feature filter). See FeatureAccessor.fit_anomaly_detector.
        """
        accessor = FeatureAccessor(self, {})  # No filters - use all data
        return accessor.fit_anomaly_detector(reference, model_class, reduction, full_cohort, **fit_kwargs)

    def flag_anomalies(self, reference, test, model_class: Type[FittingModel],
                        method: str = 'residual_zscore', reduction: str = 'mean',
                        full_cohort=None, **kwargs):
        """
        One-shot anomaly flagging for the entire cohort (no structure/hemisphere/feature
        filter). See FeatureAccessor.flag_anomalies.
        """
        accessor = FeatureAccessor(self, {})  # No filters - use all data
        return accessor.flag_anomalies(reference, test, model_class, method, reduction, full_cohort, **kwargs)

    def flag_outlier_scans(self, structures: Optional[List[str]] = None,
                            hemispheres: Optional[List[str]] = None,
                            features: Optional[List[str]] = None,
                            scan_type: Optional[str] = None,
                            reduction: str = 'mean', threshold: float = 2.5,
                            age_bin_width: float = 8.0,
                            dispersion_threshold: float = 3.5,
                            min_dispersion_ratio: float = 0.05) -> pd.DataFrame:
        """
        Scans cortical (structure, hemisphere, feature) combinations and flags scans
        whose values look broken, combining a cross-subject signal (value far from peers
        in the same age bin) and a within-subject signal (vertex-level dispersion far from
        peers' dispersion in the same age bin) - see FeatureAccessor.flag_outlier_scans.

        Aggregated per scan (identified by (subject_id, scan_id) - scan_id is only unique
        within a subject, e.g. it may be an acquisition protocol name shared across
        subjects), not per subject: a subject can contribute multiple scans
        (fetal/neonatal, longitudinal), and a corrupted extraction is a property of one
        specific scan, not of the subject as a whole. Scans without a scan_id (e.g. data
        loaded before scan_id propagation was added) fall back to (subject_id, scan_age,
        scan_type) as their key.

        Defaults to every cortical structure/hemisphere/feature combination, since
        that's where extraction errors (bad surfaces, mislabeled hemispheres, registration
        failures) are most likely to silently corrupt values. Pass `structures`/`features`
        to narrow the scan, or use `FeatureAccessor.flag_outlier_scans` directly for a
        single structure/hemisphere/feature.

        Args:
            structures: Cortical structures to scan (default: 'white' and 'pial')
            hemispheres: Hemispheres to scan (default: 'l' and 'r')
            features: Feature names to scan (default: all configured cortical features)
            scan_type: Optional scan type filter ('fetal' or 'neonatal')
            reduction, threshold, age_bin_width, dispersion_threshold, min_dispersion_ratio:
                forwarded to FeatureAccessor.flag_outlier_scans

        Returns:
            DataFrame with one row per scan, sorted by number of flagged
            observations (descending), with columns:
            subject_id, scan_id, scan_age, scan_type, num_flagged, num_checked,
            flagged_combinations (list of "structure.hemisphere.feature" strings that were flagged).
        """
        if structures is None:
            structures = self._get_cortical_structures()
        if hemispheres is None:
            hemispheres = ['l', 'r']
        if features is None:
            features = list(self.cortical_features.keys())

        per_scan: Dict[Any, Dict[str, Any]] = {}
        scan_info: Dict[Any, Dict[str, Any]] = {}

        for structure_name in structures:
            for hemisphere in hemispheres:
                for feature_name in features:
                    config = self.cortical_features.get(feature_name, {})
                    if structure_name == 'white' and not config.get('in_white', False):
                        continue
                    if structure_name == 'pial' and not config.get('in_pial', False):
                        continue

                    filters = {'structure': structure_name, 'hemisphere': hemisphere, 'feature': feature_name}
                    if scan_type:
                        filters['scan_type'] = scan_type
                    accessor = FeatureAccessor(self, filters)
                    result = accessor.flag_outlier_scans(
                        reduction=reduction, threshold=threshold,
                        age_bin_width=age_bin_width,
                        dispersion_threshold=dispersion_threshold,
                        min_dispersion_ratio=min_dispersion_ratio
                    )
                    if result.empty:
                        continue

                    combo_label = f"{structure_name}.{hemisphere}.{feature_name}"
                    for _, row in result.iterrows():
                        scan_key = (row['subject_id'], row['scan_id']) if pd.notna(row['scan_id']) else (
                            row['subject_id'], row['scan_age'], row['scan_type']
                        )
                        scan_info[scan_key] = {
                            'subject_id': row['subject_id'],
                            'scan_id': row['scan_id'],
                            'scan_age': row['scan_age'],
                            'scan_type': row['scan_type']
                        }
                        entry = per_scan.setdefault(scan_key, {
                            'num_flagged': 0, 'num_checked': 0, 'flagged_combinations': []
                        })
                        entry['num_checked'] += 1
                        if row['is_outlier']:
                            entry['num_flagged'] += 1
                            entry['flagged_combinations'].append(combo_label)

        if not per_scan:
            return pd.DataFrame(columns=[
                'subject_id', 'scan_id', 'scan_age', 'scan_type', 'num_flagged', 'num_checked', 'flagged_combinations'
            ])

        summary = pd.DataFrame([
            {**scan_info[scan_key], **entry}
            for scan_key, entry in per_scan.items()
        ])
        return summary.sort_values('num_flagged', ascending=False).reset_index(drop=True)

    def remove_vertex_outliers(
        self,
        method: str = 'iqr',
        iqr_multiplier: float = 1.5,
        mad_multiplier: float = 3.5,
    ) -> 'CohortFeatureContainer':
        """
        Remove outlier vertices from each raw per-vertex/per-structure array, per row
        (i.e. per subject/scan/structure/hemisphere/feature), before any reduction to
        a scalar (mean/median/etc). This is a within-row operation: each row's own
        vertices are compared only against each other, not against other subjects -
        unlike `flag_outlier_scans`, which flags whole scans by comparing reduced
        values *across* subjects.

        This is an explicit, opt-in cleaning step: nothing in this package calls it
        automatically. Call it on a CohortFeatureContainer (e.g.
        `cohort.features.remove_vertex_outliers()`) to get back a new container whose
        `values` arrays are pre-cleaned; everything downstream (AnomalyDetector,
        flag_outlier_scans, FeatureAccessor.fit_model, etc.) then works on the cleaned
        data without needing to know about this step.

        Args:
            method: 'iqr' (Tukey fences: outside [Q1 - k*IQR, Q3 + k*IQR]) or
                'mad' (robust z-score outside median ± k * 1.4826 * MAD)
            iqr_multiplier: k for the 'iqr' method (default 1.5, the standard Tukey fence)
            mad_multiplier: k for the 'mad' method (default 3.5, a conventional robust
                outlier threshold)

        Returns:
            A new CohortFeatureContainer with the same rows, but with outlier vertices
            removed from each row's `values` array. Rows with <= 3 vertices, or where
            every value would be removed, are left untouched (too little data to call
            any single vertex an outlier).
        """
        if method not in ('iqr', 'mad'):
            raise ValidationError(f"Unknown method: {method}. Must be 'iqr' or 'mad'.")

        def clean_row(values: np.ndarray) -> np.ndarray:
            if not isinstance(values, np.ndarray) or values.size <= 3:
                return values

            if method == 'iqr':
                q1, q3 = np.percentile(values, [25, 75])
                iqr = q3 - q1
                lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
                mask = (values >= lower) & (values <= upper)
            else:
                median = np.median(values)
                mad = np.median(np.abs(values - median))
                if mad == 0:
                    return values
                robust_z = (values - median) / (1.4826 * mad)
                mask = np.abs(robust_z) <= mad_multiplier

            if not mask.any():
                return values  # would remove everything - keep the row as-is
            return values[mask]

        cleaned_container = CohortFeatureContainer(f"{self.name}_vertex_cleaned")
        cleaned_container.data = self.data.copy()
        cleaned_container.data['values'] = cleaned_container.data['values'].apply(clean_row)
        return cleaned_container

    def get_available_conditions(self) -> List[str]:
        """
        Get a list of all available conditions in the cohort.
        
        Returns:
            List of unique condition values
        """
        if self.data.empty:
            return []
        return sorted(self.data['condition'].unique().tolist())
    
    def add_findings_columns(self, cohort: 'Cohort') -> None:
        """
        Add columns to the feature data containing information about subjects' findings.
        This enriches the data with clinical finding information for each subject.
        
        Args:
            cohort: The Cohort object containing the subjects with findings
            
        Note:
            This modifies the data DataFrame in-place by adding finding-related columns.
        """
        from ..findings.finding import ClinicalFinding, StructuralFinding, InfectiousFinding
        
        if self.data.empty:
            print_warning("No feature data to enrich with findings")
            return
        
        # Create a mapping of subject_id to findings info
        findings_map = {}
        for subject in cohort.subjects:
            if hasattr(subject, 'get_findings'):
                findings = subject.get_findings()
                findings_map[subject.id] = {
                    'has_findings': len(findings) > 0,
                    'num_findings': len(findings),
                    'has_pathological': subject.has_pathological_findings() if hasattr(subject, 'has_pathological_findings') else False,
                    'finding_identifiers': [f.identifier for f in findings],
                    'finding_types': [type(f).__name__ for f in findings]
                }
            else:
                findings_map[subject.id] = {
                    'has_findings': False,
                    'num_findings': 0,
                    'has_pathological': False,
                    'finding_identifiers': [],
                    'finding_types': []
                }
        
        # Add columns to the DataFrame
        self.data['has_findings'] = self.data['subject_id'].map(lambda sid: findings_map.get(sid, {}).get('has_findings', False))
        self.data['num_findings'] = self.data['subject_id'].map(lambda sid: findings_map.get(sid, {}).get('num_findings', 0))
        self.data['has_pathological'] = self.data['subject_id'].map(lambda sid: findings_map.get(sid, {}).get('has_pathological', False))
        self.data['finding_identifiers'] = self.data['subject_id'].map(lambda sid: findings_map.get(sid, {}).get('finding_identifiers', []))
        self.data['finding_types'] = self.data['subject_id'].map(lambda sid: findings_map.get(sid, {}).get('finding_types', []))
        
        print_success(f"Added findings information to {len(self.data)} feature observations")
    
   