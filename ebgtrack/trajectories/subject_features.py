"""
Subject-specific feature container that integrates with the Subject and ScanManager classes.
This provides a single subject perspective for feature management and analysis.
"""

import pandas as pd
import numpy as np
import pyvista as pv
import json
import os
from typing import Dict, Any, List, Optional, Type, Tuple, Literal, TYPE_CHECKING

from ..configs.configuration import get_config_value
from ..utils.print_utils import *
from ..utils.exceptions import ValidationError
from .models import FittingModel, select_best_model, LinearModel, LogisticModel, ExponentialModel, BiphasicModel
from .features import FeatureAccessor, HierarchyStructureCortical, HierarchyStructureSubcortical, _detect_subcortical_structure
from ..structures import CorticalStructure, Hemisphere

if TYPE_CHECKING:
    from ..core.domain_entities.subject import Subject

class SubjectFeatureContainer:
    """
    Manages brain feature data for a single subject with support for both fetal and neonatal scans.
    Provides the same hierarchical access as CohortFeatureContainer but from a single subject perspective.
    """
    
    def __init__(self, subject: "Subject"):
        """
        Initialize the subject feature container.
        
        Args:
            subject: The Subject instance this container belongs to
        """
        self.subject = subject
        self.data = pd.DataFrame(columns=[
            'scan_id', 'scan_age', 'scan_type', 'feature', 'structure', 'hemisphere',
            'values', 'original_scan_age', 'ga_at_birth'
        ])
        self.cortical_features = get_config_value("cortical_features")["metrics"]
        self.subcortical_structures_features = get_config_value("subcortical_structures")

        # Dynamically set up the feature hierarchy - structure first, then hemisphere, then feature
        cortical_structures = self._get_cortical_structures()
        for structure_name in cortical_structures:
            setattr(self, structure_name, SubjectHierarchyStructureCortical(self, structure_name, self.cortical_features))
        
        for structure_name, config in self.subcortical_structures_features.items():
            setattr(self, structure_name, SubjectHierarchyStructureSubcortical(self, structure_name, config))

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
        num_scans = len(self.data['scan_age'].unique()) if not self.data.empty else 0
        return f"<Subject Features: {self.subject.id} ({num_scans} scans)>"

    def get_summary_stats(self) -> Dict[str, Any]:
        """
        Get summary statistics for the subject's feature data.
        
        Returns:
            Dictionary containing summary statistics
        """
        if self.data.empty:
            return {
                'subject_id': self.subject.id,
                'total_scans': 0,
                'scan_types': [],
                'condition': getattr(self.subject, 'condition', 'Neurotypical')
            }
        
        return {
            'subject_id': self.subject.id,
            'total_scans': self.data['scan_age'].nunique(),
            'total_features': self.data['feature'].nunique(),
            'scan_types': self.data['scan_type'].unique().tolist(),
            'structures': self.data['structure'].unique().tolist(),
            'hemispheres': self.data['hemisphere'].unique().tolist(),
            'condition': getattr(self.subject, 'condition', 'Neurotypical'),
            'age_range': {
                'min': float(self.data['scan_age'].min()),
                'max': float(self.data['scan_age'].max()),
                'mean': float(self.data['scan_age'].mean())
            }
        }

    def add_feature_data(self, scan_age: float, scan_type: str, feature: str,
                           structure: str, hemisphere: str, values: np.ndarray,
                           ga_at_birth: Optional[float] = None, scan_id: Optional[str] = None):
        """
        Adds a new row of feature data to the subject's DataFrame with age normalization.

        Args:
            scan_age: Age at scan
            scan_type: Type of scan ('fetal' or 'neonatal')
            feature: Feature name
            structure: Brain structure name
            hemisphere: Hemisphere ('l', 'r', or 'bilateral')
            values: Feature values array
            ga_at_birth: Gestational age at birth (required for neonatal scans)
            scan_id: Unique identifier of the scan this observation comes from
        """
        # Use subject's ga_at_birth if available
        if ga_at_birth is None:
            ga_at_birth = getattr(self.subject, 'ga_at_birth', None)

        # Normalize age based on scan type
        normalized_age = scan_age
        if scan_type == 'neonatal':
            if ga_at_birth is None:
                raise ValidationError("ga_at_birth is required for neonatal scans")
            # For neonatal scans: normalized_age = ga_at_birth + postnatal_age
            normalized_age = ga_at_birth + scan_age

        new_row = pd.DataFrame([{
            'scan_id': scan_id,
            'scan_age': normalized_age,  # Use normalized age
            'original_scan_age': scan_age,  # Keep original age for reference
            'scan_type': scan_type,
            'feature': feature,
            'structure': structure,
            'hemisphere': hemisphere,
            'values': values,
            'ga_at_birth': ga_at_birth
        }])
        self.data = pd.concat([self.data, new_row], ignore_index=True)

    def load_cortical_features_from_scan(self, scan_id: str, scan_type: Literal["fetal", "neonatal"]):
        """
        Load cortical features from a specific scan using the subject's scan managers.

        Args:
            scan_id: The unique identifier of the scan
            scan_type: The type of scan ("fetal" or "neonatal")
        """
        try:
            # Get cortical features stats DataFrame from scan manager
            features_df = self.subject.get_cortical_features_stats_df(scan_id, scan_type)
            if features_df is None:
                print_warning(f"No cortical features found for {scan_type} scan {scan_id}")
                return

            # Get scan info to extract age
            scan_manager = self.subject.fetal if scan_type == "fetal" else self.subject.neonatal
            scan = scan_manager._get_scan_info(scan_id)

            # Use appropriate age based on scan type
            if scan_type == "neonatal":
                age = scan.postnatal_age if scan.postnatal_age is not None else scan.gestational_age
            else:
                age = scan.gestational_age

            self.add_cortical_features(features_df, age, scan_type, scan_id=scan_id)
            print_success(f"Loaded cortical features from {scan_type} scan {scan_id}")

        except Exception as e:
            print_error(f"Error loading cortical features from {scan_type} scan {scan_id}: {str(e)}")

    def load_subcortical_features_from_scan(self, scan_id: str, scan_type: Literal["fetal", "neonatal"]):
        """
        Load subcortical features from a specific scan using the subject's scan managers.

        Args:
            scan_id: The unique identifier of the scan
            scan_type: The type of scan ("fetal" or "neonatal")
        """
        try:
            # Get subcortical features DataFrame from scan manager
            features_df = self.subject.get_subcortical_features_df(scan_id, scan_type)
            if features_df is None:
                print_warning(f"No subcortical features found for {scan_type} scan {scan_id}")
                return

            # Get scan info to extract age
            scan_manager = self.subject.fetal if scan_type == "fetal" else self.subject.neonatal
            scan = scan_manager._get_scan_info(scan_id)

            # Use appropriate age based on scan type
            if scan_type == "neonatal":
                age = scan.postnatal_age if scan.postnatal_age is not None else scan.gestational_age
            else:
                age = scan.gestational_age

            self.add_subcortical_features(features_df, age, scan_type, scan_id=scan_id)
            print_success(f"Loaded subcortical features from {scan_type} scan {scan_id}")

        except Exception as e:
            print_error(f"Error loading subcortical features from {scan_type} scan {scan_id}: {str(e)}")

    def enroll_features(self, feature_types: Optional[List[Literal["cortical", "subcortical"]]] = None):
        """
        Load all available features from all scans for this subject.
        """
        if feature_types is None:
            feature_types = ["cortical", "subcortical"]

        print_progress(f"Loading all features for subject {self.subject.id}...")
        
        # Load fetal scan features
        for scan_id in self.subject.fetal.scans:
            print_progress(f"Loading features from fetal scan {scan_id}...")
            if "cortical" in feature_types:
                self.load_cortical_features_from_scan(scan_id, "fetal")
            if "subcortical" in feature_types:
                self.load_subcortical_features_from_scan(scan_id, "fetal")
        
        # Load neonatal scan features
        for scan_id in self.subject.neonatal.scans:
            print_progress(f"Loading features from neonatal scan {scan_id}...")
            if "cortical" in feature_types:
                self.load_cortical_features_from_scan(scan_id, "neonatal")
            if "subcortical" in feature_types:
                self.load_subcortical_features_from_scan(scan_id, "neonatal")
        
        print_success(f"Completed loading all features for subject {self.subject.id}")

    def add_cortical_features(self, features_df: pd.DataFrame, scan_age: float, scan_type: str, ga_at_birth: Optional[float] = None, scan_id: Optional[str] = None):
        """
        Helper function to load data from a DataFrame containing paths to mesh files.

        Args:
            features_df: DataFrame with the columns 'structure', 'structure_path', and 'feature'.
            scan_age: The age at the time of the scan.
            scan_type: The type of scan (e.g., "fetal" or "neonatal").
            ga_at_birth: Gestational age at birth (required for neonatal scans).
            scan_id: Unique identifier of the scan these features come from.
        """
        print_progress(f"Loading cortical features for scan at age {scan_age}...")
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
                
                # Add data to the subject's feature container
                self.add_feature_data(
                    scan_age=scan_age,
                    scan_type=scan_type,
                    feature=feature_name,
                    structure=structure_name,
                    hemisphere=hemisphere,
                    values=feature_values,
                    ga_at_birth=ga_at_birth,
                    scan_id=scan_id
                )
            except Exception as e:
                print_error(f"Error processing row {row.Index}: {e}")
        print_success(f"Loading of cortical features for scan at age {scan_age} complete.")

    def add_subcortical_features(self, features_df: pd.DataFrame, scan_age: float, scan_type: str, ga_at_birth: Optional[float] = None, scan_id: Optional[str] = None):
        """
        Helper function to load subcortical features from a DataFrame.

        Args:
            features_df: DataFrame containing subcortical features data, where the index contains
                        structure names and columns contain feature names.
            scan_age: The age at the time of the scan.
            scan_type: The type of scan (e.g., "fetal" or "neonatal").
            ga_at_birth: Gestational age at birth (required for neonatal scans).
            scan_id: Unique identifier of the scan these features come from.
        """
        print_progress(f"Loading subcortical features from DataFrame for scan at age {scan_age}...")
        
        # Get available structure names from configuration
        structure_names = list(self.subcortical_structures_features.keys())
        
        for index, row in features_df.iterrows():
            try:
                # Detect the structure name using the _detect_subcortical_structure function
                structure_key = str(index)
                detected_structure = _detect_subcortical_structure(structure_key, structure_names)
                
                # Handle asymmetry indices separately
                if structure_key.endswith('_asymmetry'):
                    # Store only present values to avoid NaN-padded vectors.
                    asym_values: List[float] = []
                    for feature_name in features_df.columns:
                        v = row[feature_name]
                        if pd.notna(v):
                            asym_values.append(float(v))

                    if asym_values:
                        self.add_feature_data(
                            scan_age=scan_age,
                            scan_type=scan_type,
                            feature='asymmetry_index',
                            structure=detected_structure,
                            hemisphere='bilateral',
                            values=np.array(asym_values, dtype=float),
                            ga_at_birth=ga_at_birth,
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
                            scan_age=scan_age,
                            scan_type=scan_type,
                            feature=feature_name,
                            structure=structure_name,
                            hemisphere=hemisphere,
                            values=np.array([feature_value]),
                            ga_at_birth=ga_at_birth,
                            scan_id=scan_id
                        )
                        
            except Exception as e:
                print_error(f"Error processing subcortical structure {index}: {e}")
                continue
        
        print_success(f"Loading of subcortical features from DataFrame for scan at age {scan_age} complete.")

    def get_trajectory_data(self, structure: str, hemisphere: str, feature: str, 
                           scan_type: Optional[str] = None) -> pd.DataFrame:
        """
        Get trajectory data for a specific feature across all scans.
        
        Args:
            structure: Brain structure name
            hemisphere: Hemisphere ('l', 'r', or 'bilateral')
            feature: Feature name
            scan_type: Optional scan type filter
            
        Returns:
            DataFrame with trajectory data
        """
        filters = {
            'structure': structure,
            'hemisphere': hemisphere,
            'feature': feature
        }
        if scan_type:
            filters['scan_type'] = scan_type
            
        return self._get_filtered_data(filters)

    def _get_filtered_data(self, filters: Dict[str, Any]) -> pd.DataFrame:
        """
        Get filtered data based on criteria.
        
        Args:
            filters: Dictionary of filter criteria
            
        Returns:
            Filtered DataFrame
        """
        filtered_data = self.data.copy()
        for key, value in filters.items():
            if key in filtered_data.columns:
                filtered_data = filtered_data[filtered_data[key] == value]
        return filtered_data

    def to_cohort_format(self) -> pd.DataFrame:
        """
        Convert subject data to cohort format for use with CohortFeatureContainer.
        
        Returns:
            DataFrame in cohort format with subject_id and condition columns added
        """
        cohort_data = self.data.copy()
        cohort_data['subject_id'] = self.subject.id
        cohort_data['condition'] = getattr(self.subject, 'condition', 'Neurotypical')
        return cohort_data

    def save_to_file(self, filepath: str):
        """
        Save subject features to a file.
        
        Args:
            filepath: Path to save the features
        """
        data_dict = {
            'subject_id': self.subject.id,
            'condition': getattr(self.subject, 'condition', 'Neurotypical'),
            'ga_at_birth': getattr(self.subject, 'ga_at_birth', None),
            'data': self.data.to_dict('records'),
            'cortical_features': self.cortical_features,
            'subcortical_structures_features': self.subcortical_structures_features
        }
        
        with open(filepath, 'w') as f:
            json.dump(data_dict, f, indent=2, default=str)
        
        print_success(f"Saved subject features to {filepath}")

    @classmethod
    def load_from_file(cls, filepath: str, subject: "Subject") -> 'SubjectFeatureContainer':
        """
        Load subject features from a file.
        
        Args:
            filepath: Path to load the features from
            subject: Subject instance to associate with
            
        Returns:
            SubjectFeatureContainer instance
        """
        with open(filepath, 'r') as f:
            data_dict = json.load(f)
        
        container = cls(subject)
        container.data = pd.DataFrame(data_dict['data'])
        
        # Convert values back to numpy arrays
        container.data['values'] = container.data['values'].apply(lambda x: np.array(x) if isinstance(x, list) else x)
        
        print_success(f"Loaded subject features from {filepath}")
        return container


class SubjectHierarchyStructureCortical:
    """
    Subject-specific cortical structure hierarchy.
    """
    def __init__(self, container: SubjectFeatureContainer, structure_name: str, cortical_features: Dict[str, Any]):
        self.container = container
        self.structure_name = structure_name
        self.cortical_features = cortical_features
        
        # Set up hemisphere accessors
        for hemisphere in ['l', 'r']:
            setattr(self, hemisphere, SubjectHierarchyHemisphere(container, structure_name, hemisphere, cortical_features))
    
    def __repr__(self) -> str:
        return f"<Subject Cortical Structure: {self.structure_name} for {self.container.subject.id}>"

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics for this structure across all hemispheres."""
        data = self.container._get_filtered_data({'structure': self.structure_name})
        if data.empty:
            return {}
        
        return {
            'structure': self.structure_name,
            'num_scans': data['scan_age'].nunique(),
            'scan_types': data['scan_type'].unique().tolist(),
            'hemispheres': data['hemisphere'].unique().tolist(),
            'features': data['feature'].unique().tolist()
        }


class SubjectHierarchyStructureSubcortical:
    """
    Subject-specific subcortical structure hierarchy.
    """
    def __init__(self, container: SubjectFeatureContainer, structure_name: str, config: Dict[str, Any]):
        self.container = container
        self.structure_name = structure_name
        self.config = config
        
        # Set up hemisphere accessors based on structure type
        if self._has_bilateral_data():
            self.l = SubjectHierarchySubcorticalHemisphere(container, structure_name, 'l')
            self.r = SubjectHierarchySubcorticalHemisphere(container, structure_name, 'r')
        
        if self._has_midline_data():
            self.bilateral = SubjectHierarchySubcorticalHemisphere(container, structure_name, 'bilateral')
        
        if self._has_asymmetry_data():
            self.asymmetry = SubjectHierarchySubcorticalHemisphere(container, structure_name, 'bilateral')
    
    def _has_bilateral_data(self) -> bool:
        """Check if this structure has bilateral data."""
        data = self.container._get_filtered_data({'structure': self.structure_name})
        return 'l' in data['hemisphere'].values or 'r' in data['hemisphere'].values
    
    def _has_midline_data(self) -> bool:
        """Check if this structure has midline data."""
        data = self.container._get_filtered_data({'structure': self.structure_name})
        return 'bilateral' in data['hemisphere'].values
    
    def _has_asymmetry_data(self) -> bool:
        """Check if this structure has asymmetry data."""
        # This would need to be implemented based on your specific asymmetry data structure
        return False
    
    def __repr__(self) -> str:
        return f"<Subject Subcortical Structure: {self.structure_name} for {self.container.subject.id}>"

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics for this structure across all hemispheres."""
        data = self.container._get_filtered_data({'structure': self.structure_name})
        if data.empty:
            return {}
        
        return {
            'structure': self.structure_name,
            'num_scans': data['scan_age'].nunique(),
            'scan_types': data['scan_type'].unique().tolist(),
            'hemispheres': data['hemisphere'].unique().tolist(),
            'features': data['feature'].unique().tolist()
        }


class SubjectHierarchyHemisphere:
    """
    Subject-specific hemisphere hierarchy for cortical structures.
    """
    def __init__(self, container: SubjectFeatureContainer, structure_name: str, hemisphere: str, cortical_features: Dict[str, Any]):
        self.container = container
        self.structure_name = structure_name
        self.hemisphere = hemisphere
        self.cortical_features = cortical_features
        
        # Set up feature accessors
        for feature_name in cortical_features.keys():
            setattr(self, feature_name, SubjectFeatureAccessor(
                container, 
                {'structure': structure_name, 'hemisphere': hemisphere, 'feature': feature_name}
            ))
    
    def __repr__(self) -> str:
        return f"<Subject Hemisphere: {self.hemisphere} of {self.structure_name} for {self.container.subject.id}>"


class SubjectHierarchySubcorticalHemisphere:
    """
    Subject-specific hemisphere hierarchy for subcortical structures.
    """
    def __init__(self, container: SubjectFeatureContainer, structure_name: str, hemisphere: str):
        self.container = container
        self.structure_name = structure_name
        self.hemisphere = hemisphere
        
        # Set up feature accessors based on available features in the data
        data = container._get_filtered_data({'structure': structure_name, 'hemisphere': hemisphere})
        if not data.empty:
            features = data['feature'].unique()
            for feature_name in features:
                setattr(self, feature_name, SubjectFeatureAccessor(
                    container, 
                    {'structure': structure_name, 'hemisphere': hemisphere, 'feature': feature_name}
                ))
    
    def __repr__(self) -> str:
        return f"<Subject Subcortical Hemisphere: {self.hemisphere} of {self.structure_name} for {self.container.subject.id}>"


class SubjectFeatureAccessor:
    """
    Subject-specific feature accessor that provides analysis methods for a single feature.
    """
    def __init__(self, container: SubjectFeatureContainer, filters: Dict[str, Any]):
        self.container = container
        self.filters = filters
    
    def __repr__(self) -> str:
        filter_str = ", ".join([f"{k}={v}" for k, v in self.filters.items()])
        return f"<Subject Feature: {filter_str} for {self.container.subject.id}>"
    
    def get_data(self) -> pd.DataFrame:
        """Get the data for this specific feature."""
        return self.container._get_filtered_data(self.filters)
    
    def get_values(self, reduction: str = 'mean') -> np.ndarray:
        """
        Get reduced feature values across all scans.
        
        Args:
            reduction: Method to reduce values ('mean', 'median', 'std', 'sum')
            
        Returns:
            Array of reduced values for each scan
        """
        data = self.get_data()
        if data.empty:
            return np.array([])
        
        values = []
        for _, row in data.iterrows():
            feature_values = row['values']
            if isinstance(feature_values, np.ndarray) and feature_values.size > 0:
                if reduction == 'mean':
                    values.append(np.mean(feature_values))
                elif reduction == 'median':
                    values.append(np.median(feature_values))
                elif reduction == 'std':
                    values.append(np.std(feature_values))
                elif reduction == 'sum':
                    values.append(np.sum(feature_values))
                else:
                    raise ValidationError(f"Unknown reduction method: {reduction}")
            else:
                values.append(feature_values)
        
        return np.array(values)
    
    def get_trajectory(self) -> pd.DataFrame:
        """
        Get trajectory data for this feature across all scans.
        
        Returns:
            DataFrame with scan_age and feature values
        """
        data = self.get_data()
        if data.empty:
            return pd.DataFrame(columns=['scan_age', 'values'])
        
        trajectory = []
        for _, row in data.iterrows():
            trajectory.append({
                'scan_age': row['scan_age'],
                'scan_type': row['scan_type'],
                'values': row['values']
            })
        
        return pd.DataFrame(trajectory).sort_values('scan_age')
    
    def get_stats(self, reduction: str = 'mean') -> Dict[str, float]:
        """
        Get basic statistics for this feature.
        
        Args:
            reduction: Method to reduce values
            
        Returns:
            Dictionary with statistics
        """
        values = self.get_values(reduction)
        if len(values) == 0:
            return {}
        
        return {
            'count': len(values),
            'mean': float(np.mean(values)),
            'median': float(np.median(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values))
        }
    
    def fit_model(self, model_class: Type[FittingModel], reduction: str = 'mean', **kwargs) -> Optional[FittingModel]:
        """
        Fit a model to this feature's trajectory.
        
        Args:
            model_class: The model class to fit
            reduction: Method to reduce values
            **kwargs: Additional arguments for model fitting
            
        Returns:
            Fitted model or None if insufficient data
        """
        data = self.get_data()
        if data.empty or len(data) < 2:
            print_warning(f"Insufficient data for model fitting (need at least 2 points, got {len(data)})")
            return None
        
        ages = data['scan_age'].values
        values = self.get_values(reduction)
        
        if len(ages) != len(values):
            print_error("Mismatch between ages and values arrays")
            return None
        
        try:
            model = model_class(**kwargs)
            model.fit(ages, values)
            return model
        except Exception as e:
            print_error(f"Error fitting model: {str(e)}")
            return None
