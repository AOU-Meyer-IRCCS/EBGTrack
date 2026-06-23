"""
Cohort management module for brain analysis package.
Handles creation, storage, and retrieval of subject cohorts.

This module is extracted from trajectories.cohorts to separate cohort management
from trajectory analysis functionality.

Refactored with:
- Centralized filtering system using FilterCondition classes
- Integrated .where() method for all filtering operations
- Integration with status reporting system
"""

import os
import pickle
import shutil
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Any, Union, Literal, Tuple, Callable, Type
from datetime import datetime
from enum import Enum
from collections import Counter

from ..configs.configuration import get_cohorts_dir
from ..core.domain_entities.subject import Subject
from ..surface.utils import get_cortical_lobes_identifiers
from ..utils.print_utils import (
    print_error, print_warning, print_success, print_progress, print_file
)
from ..utils.io import ensure_dir_exists
from ..utils.exceptions import ValidationError, FileNotFound
from ..utils.optional_imports import pd, Console, Table, box, Style, HAS_RICH

# Import filtering system
from .filters import (
    FilterCondition, FilterExpression, FilterLevel,
    StepCompleteCondition, ScanTypeCondition, ModalityCondition,
    GestationalAgeCondition, PostNatalAgeCondition, AgeAtBirthCondition, FindingCondition,
    CustomCondition, has_step, missing_step, scan_type, modality,
    ga_greater_than, ga_less_than, ga_between,
    pna_greater_than, pna_less_than, pna_between,
    aab_greater_than, aab_less_than, aab_between,
    has_finding, not_has_finding,
    matches_custom, apply_filter_to_subjects, FilterResult
)

# Rich Panel, Text, Tree, Columns need to be imported separately when needed
if HAS_RICH:
    from rich.panel import Panel
    from rich.text import Text
    from rich.tree import Tree
    from rich.columns import Columns
# Type checking imports
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from pandas import DataFrame
    from ..core.pipeline import PipelineStep


class Cohort:
    """
    Represents a cohort of brain analysis subjects.
    
    A cohort organizes subjects and their enrolled features into a structured
    format for analysis, comparison, and visualization.
    
    Cohorts work primarily in-memory for fast filtering and queries.
    Only call save() explicitly when you want to persist to disk.
    """
    
    def __init__(
        self,
        name: str,
        subjects: Optional[List[Subject]] = None,
        description: Optional[str] = None,
        is_filtered: bool = False,
        parent_cohort: Optional['Cohort'] = None
    ):
        """
        Initialize a Cohort.
        
        Args:
            name: Unique name for the cohort
            subjects: List of Subject instances (optional, can be loaded later)
            description: Optional description of the cohort
            is_filtered: True if this is a filtered subcohort (won't create directories)
            parent_cohort: Reference to parent cohort if this is filtered
        """
        self.name = name
        self.description = description or f"Brain analysis cohort: {name}"
        self.is_filtered = is_filtered
        self.parent_cohort = parent_cohort
        
        # Subject data
        self._subjects = subjects or []
        
        # Cohort metadata
        self.creation_date = datetime.now().isoformat()
        self.last_updated = None
        
        # Features container - lazy import to avoid circular dependency
        self._features = None
        
        # Directory paths (only set for non-filtered cohorts)
        self.cohorts_base_dir = None
        self.cohort_dir = None
        self.features_dir = None
        self.subjects_pickle_path = None
        self.storage_dir = None
    
    @property
    def features(self):
        """Get the features container (CohortFeatureContainer)."""
        if self._features is None:
            from ..trajectories.features import CohortFeatureContainer
            self._features = CohortFeatureContainer(self.name)
        return self._features
    
    @features.setter
    def features(self, value):
        """Set the features container."""
        self._features = value
    
    @property
    def subjects(self) -> List[Subject]:
        """Get list of subjects in the cohort."""
        return self._subjects
    
    def num_subjects(self) -> int:
        """Get the number of subjects.
        
        Returns:
            Number of subjects in the cohort
        """
        return len(self._subjects)
    
    def get_subject_ids(self) -> List[str]:
        """Get list of subject IDs.
        
        Returns:
            List of subject IDs
        """
        return [subject.id for subject in self._subjects]
    
    def get_subject(self, subject_id: str) -> Optional[Subject]:
        """Get a subject by ID.
        
        Args:
            subject_id: ID of the subject to retrieve
            
        Returns:
            Subject if found, None otherwise
        """
        for subject in self._subjects:
            if subject.id == subject_id:
                return subject
        return None
    
    def add_subject(self, subject: Subject) -> None:
        """
        Add a subject to the cohort.
        
        Args:
            subject: Subject instance to add
        """
        if not isinstance(subject, Subject):
            raise ValidationError("subject must be a Subject instance")
        
        # Check if subject already exists
        existing_ids = self.get_subject_ids()
        if subject.id in existing_ids:
            print_warning(f"Subject {subject.id} already exists in cohort {self.name}; replacing")
            self._subjects = [s for s in self._subjects if s.id != subject.id]
        
        self._subjects.append(subject)
        print_success(f"Added subject {subject.id} to cohort {self.name}")
    
    def add_subjects(self, subjects: List[Subject]) -> None:
        """
        Add multiple subjects to the cohort.
        
        Args:
            subjects: List of Subject instances to add
        """
        for subject in subjects:
            self.add_subject(subject)
    
    def remove_subject(self, subject_id: str) -> bool:
        """
        Remove a subject from the cohort.
        
        Args:
            subject_id: ID of the subject to remove
            
        Returns:
            True if subject was removed, False if not found
        """
        initial_count = len(self._subjects)
        self._subjects = [s for s in self._subjects if s.id != subject_id]
        
        if len(self._subjects) < initial_count:
            print_success(f"Removed subject {subject_id} from cohort {self.name}")
            return True
        
        print_warning(f"Subject {subject_id} not found in cohort {self.name}")
        return False
    
    def enroll_features(
        self,
        scan_types: Optional[List[Literal['fetal', 'neonatal']]] = None
    ) -> None:
        """
        Enroll features from all subjects in the cohort. 
        """
        from ..trajectories.features import CohortFeatureContainer
        
        print_progress(f"Enrolling features from {len(self.subjects)} subjects...")
        
        self._features = CohortFeatureContainer(self.name)
        
        for subject in self.subjects:
            print_progress(f"Processing subject {subject.id}...")
            fetal_scans = subject.fetal.scans
            neonatal_scans = subject.neonatal.scans
            
            # Get gestational age at birth and condition for this subject
            ga_at_birth = getattr(subject, 'ga_at_birth', None)
            condition = getattr(subject, 'condition', 'Neurotypical')
            
            # Process fetal scans
            for scan_id, scan in fetal_scans.items():
                if scan_types and 'fetal' not in scan_types:
                    continue
                scan_age = scan.gestational_age
                print_progress(f"Enrolling fetal scan {scan_id} (age {scan_age} weeks) for subject {subject.id}...")
                cortical_df = subject.fetal.get_cortical_features_stats_df(scan_id)
                self._features.add_cortical_features(cortical_df, subject.id, scan_age, "fetal", condition=condition, scan_id=scan_id)
                subcortical_df = subject.fetal.get_subcortical_features_stats_df(scan_id)
                self._features.add_subcortical_features(subcortical_df, subject.id, scan_age, "fetal", condition=condition, scan_id=scan_id)
            
            # Process neonatal scans
            for scan_id, scan in neonatal_scans.items():
                if scan_types and 'neonatal' not in scan_types:
                    continue
                scan_age = scan.postnatal_age
                print_progress(f"Enrolling neonatal scan {scan_id} (age {scan_age} weeks postnatal, GA: {scan.gestational_age}w) for subject {subject.id}...")
                cortical_df = subject.neonatal.get_cortical_features_stats_df(scan_id)
                self._features.add_cortical_features(cortical_df, subject.id, scan_age, "neonatal", ga_at_birth, condition, scan_id=scan_id)
                subcortical_df = subject.neonatal.get_subcortical_features_stats_df(scan_id)
                self._features.add_subcortical_features(subcortical_df, subject.id, scan_age, "neonatal", ga_at_birth, condition, scan_id=scan_id)
        
        # Automatically enrich with findings if any subject has them
        self._features.add_findings_columns(self)
        
        print_success(f"Enrolled features for {len(self.subjects)} subjects in cohort {self.name}")
    
    def has_features(self) -> bool:
        """Check if the cohort has enrolled features."""
        return self._features is not None and not self._features.data.empty
    
    def list_available_features(self) -> List[str]:
        """List all available features in the cohort."""
        if not self.has_features() or self._features is None:
            return []
        return self._features.data['feature'].unique().tolist()
    
    def get_features_summary(self) -> Dict[str, Any]:
        """Get a summary of the enrolled features."""
        if not self.has_features() or self._features is None:
            return {
                'num_subjects': 0,
                'num_features': 0,
                'scan_types': [],
                'structures': [],
                'hemispheres': [],
                'conditions': []
            }
        
        data = self._features.data
        return {
            'num_subjects': data['subject_id'].nunique(),
            'num_features': data['feature'].nunique(), 
            'scan_types': data['scan_type'].unique().tolist(),
            'structures': data['structure'].unique().tolist(),
            'hemispheres': data['hemisphere'].unique().tolist(),
            'conditions': data['condition'].unique().tolist(),
            'features': data['feature'].unique().tolist()
        }
    
    def get_feature_data(self, feature_name: str, structure: Optional[str] = None, 
                        hemisphere: Optional[str] = None, scan_type: Optional[str] = None,
                        condition: Optional[str] = None):
        """
        Get feature data filtered by the specified criteria.
        
        Args:
            feature_name: Name of the feature to retrieve
            structure: Optional structure filter (e.g., 'white', 'pial', 'hippocampus')
            hemisphere: Optional hemisphere filter ('l', 'r', 'bilateral')
            scan_type: Optional scan type filter ('fetal', 'neonatal')
            condition: Optional condition filter
            
        Returns:
            Filtered DataFrame containing the requested feature data
        """
        if not self.has_features() or self._features is None:
            if pd is not None:
                return pd.DataFrame()
            return None
        
        data = self._features.data
        filtered_data = data[data['feature'] == feature_name]
        
        if structure is not None:
            filtered_data = filtered_data[filtered_data['structure'] == structure]
        if hemisphere is not None:
            filtered_data = filtered_data[filtered_data['hemisphere'] == hemisphere]
        if scan_type is not None:
            filtered_data = filtered_data[filtered_data['scan_type'] == scan_type]
        if condition is not None:
            filtered_data = filtered_data[filtered_data['condition'] == condition]
        
        return filtered_data
    
    def export_features_csv(self, output_path: Optional[str] = None) -> str:
        """
        Export the features DataFrame to a CSV file.
        
        Args:
            output_path: Optional path for the output file. If not provided, 
                        saves to the cohort's features directory.
                        
        Returns:
            Path to the exported CSV file
        """
        if not self.has_features() or self._features is None:
            raise ValidationError("No features data available to export")
        
        if output_path is None:
            if self.features_dir is None:
                raise ValidationError("No features directory set. Please provide output_path or save cohort first.")
            output_path = os.path.join(self.features_dir, f"{self.name}_features_export.csv")
        
        self._features.data.to_csv(output_path, index=False)
        print_success(f"Exported features data to {output_path}")
        return output_path
    
    def to_dataset(
        self,
        include_findings: Optional[List] = None,
        include_steps: Optional[List] = None,
        include_age: Optional[Any] = None,
        include_features: Optional[Any] = None,
        store_inplace: Optional[str] = None,
        export_csv: Optional[str] = None,
        save_ebgt_dataset: bool = False,
        dataset_name: Optional[str] = None
    ) -> 'DataFrame':
        """
        Create a dynamic dataset from the cohort with flexible exporter configurations.
        
        This method supports various exporters and can save datasets in multiple formats.
        
        Args:
            include_findings: List of FindingExporter configurations
            include_steps: List of StepOutputExporter configurations
            include_age: AgeExporter configuration
            include_features: FeaturesExporter configuration or list of FeaturesExporter (one per structure)
            store_inplace: If provided, store the dataset as an attribute on this cohort
                          (e.g., store_inplace="my_data" creates cohort.my_data)
            export_csv: If provided, export the dataset to this CSV path
            save_ebgt_dataset: If True, save as .ebgt.dataset file in cohort's storage
            dataset_name: Name for the saved dataset (auto-generated if not provided)
            
        Returns:
            DataFrame with the exported data
            
        Example:
            >>> from ebgtrack.cohorts.dataset import FindingExporter, AgeExporter
            >>> df = cohort.to_dataset(
            ...     include_findings=[
            ...         FindingExporter("Ventriculomegaly", presence=True, severity=True)
            ...     ],
            ...     include_age=AgeExporter(["weeks", "days"]),
            ...     store_inplace="ventriculomegaly_data",
            ...     export_csv="ventriculomegaly.csv",
            ...     save_ebgt_dataset=True,
            ...     dataset_name="ventriculomegaly_study"
            ... )
            >>> # Access stored dataset
            >>> print(cohort.ventriculomegaly_data.head())
        """
        from .dataset import DatasetBuilder, save_dataset
        
        # Build the dataset
        builder = DatasetBuilder(self)
        df = builder.build_dataset(
            include_findings=include_findings,
            include_steps=include_steps,
            include_age=include_age,
            include_features=include_features
        )
        
        # Store in-place if requested
        if store_inplace:
            setattr(self, store_inplace, df)
            print_success(f"Stored dataset as cohort.{store_inplace}")
        
        # Export to CSV if requested
        if export_csv:
            output_dir = os.path.dirname(export_csv)
            if output_dir:
                ensure_dir_exists(output_dir)
            df.to_csv(export_csv, index=False)
            print_success(f"Exported dataset to {export_csv}")
        
        # Save as .ebgt.dataset if requested
        if save_ebgt_dataset:
            dataset_file = save_dataset(df, self, dataset_name=dataset_name)
            
            # Update cohort metadata to track this dataset
            if not hasattr(self, '_datasets'):
                self._datasets = []
            if dataset_name not in self._datasets:
                self._datasets.append(dataset_name or os.path.basename(dataset_file)[:-13])
        
        return df
    
    def list_datasets(self) -> List[str]:
        """
        List all datasets that have been created for this cohort.
        
        Returns:
            List of dataset names
            
        Example:
            >>> datasets = cohort.list_datasets()
            >>> print(f"Available datasets: {datasets}")
        """
        from .dataset import list_datasets as list_datasets_func
        return list_datasets_func(self)
    
    def load_dataset(
        self,
        name: str,
        store_inplace: Optional[str] = None
    ) -> 'DataFrame':
        """
        Load a previously saved dataset for this cohort.
        
        Args:
            name: Name of the dataset to load
            store_inplace: If provided, store the dataset as an attribute on this cohort
            
        Returns:
            Loaded DataFrame
            
        Example:
            >>> df = cohort.load_dataset("ventriculomegaly_study", store_inplace="vmeg_data")
            >>> print(cohort.vmeg_data.head())
        """
        from .dataset import load_dataset as load_dataset_func
        
        df = load_dataset_func(name, self)
        
        # Store in-place if requested
        if store_inplace:
            setattr(self, store_inplace, df)
            print_success(f"Stored dataset as cohort.{store_inplace}")
        
        return df
    
    def reload_features(self) -> bool:
        """
        Reload features from disk, useful if features were modified externally.
        
        Returns:
            True if features were successfully reloaded, False otherwise
        """
        if self.features_dir is None:
            print_warning("Cannot reload features: cohort not saved to disk")
            return False
        
        features_file = os.path.join(self.features_dir, "features_data.pkl")
        if not os.path.exists(features_file):
            print_warning(f"No features found at {features_file}")
            return False
        
        try:
            with open(features_file, 'rb') as f:
                self._features = pickle.load(f)
            print_success(f"Reloaded features for cohort {self.name}")
            return True
        except Exception as e:
            print_error(f"Error reloading features: {str(e)}")
            return False
    
    def get_available_conditions(self) -> List[str]:
        """
        Get a list of all available conditions in the cohort.
        
        Returns:
            List of unique condition values
        """
        conditions = set()
        for subject in self._subjects:
            if hasattr(subject, 'condition') and subject.condition:
                conditions.add(subject.condition)
        return sorted(list(conditions))
    
    def get_available_findings(self) -> List[str]:
        """
        Get a list of all unique finding names present in the cohort.
        
        Returns:
            List of unique finding names
        """
        finding_identifiers = set()
        for subject in self._subjects:
            if hasattr(subject, 'get_findings'):
                for finding in subject.get_findings():
                    finding_identifiers.add(finding.identifier)
        return sorted(list(finding_identifiers))
    
    # =========================================================================
    # FILTERING SYSTEM
    # =========================================================================
    def _generate_filtered_cohort(self, filtered_subjects: List[Subject], name: str) -> 'Cohort':
        """Generate a filtered subcohort.
        
        Args:
            filtered_subjects: List of subjects in the filtered cohort
            name: Name for the filtered cohort
            
        Returns:
            Cohort instance representing the filtered subcohort
        """
        filtered_cohort = Cohort(
            name=name,
            subjects=filtered_subjects,
            description=f"Filtered subcohort of {self.name}",
            is_filtered=True,
            parent_cohort=self
        )
        filtered_cohort.storage_dir = self.storage_dir
        return filtered_cohort
    
    def where(self, condition: FilterCondition, 
              filtered_cohort_name: Optional[str] = None,
              scan_type_filter: Optional[Literal["fetal", "neonatal"]] = None,
              scan_level_filter: bool = True,
              warn_on_features: bool = True) -> 'Cohort':
        """
        Filter the cohort using the filtering system.
        
        This is the recommended method for all filtering operations. It supports
        complex filter expressions with logical operators (AND, OR, NOT).
        
        Args:
            condition: A FilterCondition or FilterExpression defining the filter criteria.
                      Use helper functions like has_step(), has_finding(), ga_greater_than(), etc.
            filtered_cohort_name: Optional name for the filtered cohort
            scan_type_filter: Optional filter for specific scan type ("fetal" or "neonatal")
            scan_level_filter: If True, filter at the scan level (only matching scans are kept)
                             instead of subject level (subjects with any matching scan are kept)
            
        Returns:
            Cohort instance containing only matching subjects
            
        Examples:
            # Simple filtering by step availability
            >>> filtered = cohort.where(has_step("brain_srr"))
            
            # Filter by gestational age (default in weeks)
            >>> filtered = cohort.where(ga_greater_than(25))
            
            # Filter by gestational age using specific units
            >>> filtered = cohort.where(ga_greater_than(180, "days"))
            >>> filtered = cohort.where(ga_between(20, 25, "weeks"))
            >>> filtered = cohort.where(ga_less_than(6, "months"))
            
            # Filter by postnatal age (neonatal scans only)
            >>> filtered = cohort.where(pna_greater_than(2, "weeks"))
            >>> filtered = cohort.where(pna_between(1, 4, "months"))
            
            # Filter by age at birth (subject-level)
            >>> filtered = cohort.where(aab_less_than(35, "weeks"))
            >>> filtered = cohort.where(aab_between(32, 37, "weeks"))
            
            # Complex filtering with logical operators
            >>> filtered = cohort.where(
            ...     has_step("brain_srr") & has_finding("Dilation") & ga_greater_than(25)
            ... )
            
            # Complex age filtering with multiple age types
            >>> filtered = cohort.where(
            ...     ga_greater_than(25, "weeks") & aab_between(30, 35, "weeks") & 
            ...     pna_less_than(12, "weeks")
            ... )
            
            # Exclude subjects with certain findings
            >>> filtered = cohort.where(~has_finding("Cyst"))
            
            # Method chaining with different age units
            >>> filtered = cohort.where(has_step("brain_srr")).where(ga_between(20, 30))
            >>> filtered = cohort.where(pna_greater_than(2, "weeks")).where(ga_less_than(40))
            
            # Filter by scan type
            >>> filtered = cohort.where(has_step("segmentation"), scan_type_filter="fetal")
            
            # Filter at subject level (keep all matching subjects, not scans)
            >>> filtered = cohort.where(~has_step("brain_srr"), scan_level_filter=False)
        """
        import hashlib
        
        # Generate cohort name if not provided
        if filtered_cohort_name is None:
            desc_hash = hashlib.md5(condition.description().encode()).hexdigest()[:8]
            filtered_cohort_name = f"{self.name}_filtered_{desc_hash}"
        
        # Apply the filter
        filtered_subjects, result = apply_filter_to_subjects(
            self._subjects, condition, scan_type_filter, scan_level_filter
        )
        
        # Create filtered cohort
        filtered_cohort = self._generate_filtered_cohort(
            filtered_subjects, filtered_cohort_name
        )
        


        if warn_on_features and self.has_features():
            print_warning(
                "This cohort has enrolled features, but filtered subcohorts do not carry them over. "
                "Call enroll_features() on the filtered cohort before accessing cohort.features or exporting features."
            )
        
        print_success(
            f"Created filtered subcohort '{filtered_cohort_name}': "
            f"{result.filtered_count}/{result.original_count} subjects "
            f"({result.retention_rate:.1f}% retained)"
        )
        
        return filtered_cohort
    
    # =========================================================================
    # STATUS REPORTING
    # =========================================================================

    def save(self, cohort_file_path: Optional[str] = None, storage_dir: Optional[str] = None) -> None:
        """Save the cohort to disk.
        
        Args:
            cohort_file_path: Optional path where to save the .ebgt.cohort file
            storage_dir: Optional base directory for cohorts (defaults to config cohorts_dir)
        """
        if cohort_file_path is not None and not cohort_file_path.endswith('.ebgt.cohort'):
            if os.path.isdir(cohort_file_path):
                cohort_file_path = os.path.join(cohort_file_path, f"{self.name}.ebgt.cohort")
                print_warning(f"Cohort file path is a directory, using {cohort_file_path}")
        
        self.storage_dir = storage_dir or self.storage_dir or get_cohorts_dir()
        self.cohort_dir = os.path.join(self.storage_dir, self.name)
        self.cohort_file_path = cohort_file_path or self.cohort_file_path or os.path.join(self.cohort_dir, f"{self.name}.ebgt.cohort")
        ensure_dir_exists(self.cohort_dir)
        
        self.features_dir = os.path.join(self.cohort_dir, "features")
        ensure_dir_exists(self.features_dir)
        
        # Use save_subjects() for subjects data (more efficient and maintains consistency)
        self.subjects_pickle_path = os.path.join(self.cohort_dir, f"{self.name}.ebgt.subjects")
        self.save_subjects()
        
        # Save features if enrolled
        if self.has_features():
            features_file = os.path.join(self.features_dir, "features_data.pkl")
            features_csv = os.path.join(self.features_dir, "features_data.csv")
            
            with open(features_file, 'wb') as f:
                pickle.dump(self._features, f)
            self._features.data.to_csv(features_csv, index=False)
            print_success(f"Saved features data")
            
            # Save cohort-level HDF5 files
            print_progress("Saving cohort-level HDF5 files...")
            self._save_cohort_hdf5_files()
        
        # Save cohort metadata file
        cohort_metadata = {
            'name': self.name,
            'description': self.description,
            'cohort_dir': self.cohort_dir,
            'storage_dir': self.storage_dir,
            'subjects_pickle_path': self.subjects_pickle_path,
            'features_dir': self.features_dir,
            'creation_date': self.creation_date,
            'last_updated': datetime.now().isoformat(),
            'num_subjects': len(self._subjects),
            'subject_ids': self.get_subject_ids(),
            'version': '2.0'
        }
        
        with open(self.cohort_file_path, 'wb') as f:
            pickle.dump(cohort_metadata, f)
        
        self.last_updated = cohort_metadata['last_updated']
        print_success(f"Saved cohort '{self.name}' to {cohort_file_path}")
    
    def save_subjects(self) -> None:
        """Save only the subjects data (more efficient when only subjects are modified)."""
        if not self.subjects_pickle_path:
            print_warning("The intend use of this method is to save subjects after initial save().")
            print_error("Cannot save subjects: subjects_pickle_path not set. Call save() first.")
            return
        
        with open(self.subjects_pickle_path, 'wb') as f:
            pickle.dump(self._subjects, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        self.last_updated = datetime.now().isoformat()
        print_success(f"Saved {len(self._subjects)} subjects to {self.subjects_pickle_path}")
    
    def _save_cohort_hdf5_files(self) -> None:
        """
        Save cohort-level HDF5 files for cortical and subcortical features.
        
        This creates <cohort>.features_hdf5.ebgt.cortical and
        <cohort>.features_hdf5.ebgt.subcortical files that contain all scans
        and their features in a unified format.
        
        Note: PyVista face format is [n_points, p1, p2, ..., pn, ...] where
        n_points is the vertex count per face. This format is preserved throughout.
        """
        if not self.has_features():
            return
        
        from ..utils.hdf5_io import save_cortical_cohort_hdf5, save_subcortical_cohort_hdf5
        import pyvista as pv
        
        cortical_hdf5_path = os.path.join(self.features_dir, f"{self.name}.features_hdf5.ebgt.cortical")
        subcortical_hdf5_path = os.path.join(self.features_dir, f"{self.name}.features_hdf5.ebgt.subcortical")
        
        # Prepare cortical cohort data
        cortical_cohort_data = {}
        subcortical_cohort_data = {}
        
        for subject in self.subjects:
            # Process fetal scans
            for scan_id, scan in subject.fetal.scans.items():
                try:
                    # Get cortical features HDF5
                    cortical_hdf5 = scan.get_cortical_features_hdf5()
                    if cortical_hdf5 and os.path.exists(cortical_hdf5):
                        from ..utils.hdf5_io import load_cortical_features_hdf5
                        hdf5_data = load_cortical_features_hdf5(cortical_hdf5)
                        
                        # Convert to cohort format
                        meshes = {}
                        features = {}
                        for surface_key, data in hdf5_data.items():
                            # Create PyVista mesh from vertices and faces (see format note in docstring)
                            vertices = data["vertices"]
                            faces = data["faces"]
                            mesh = pv.PolyData(vertices, faces)
                            meshes[surface_key] = mesh
                            features[surface_key] = data["features"]
                        
                        scan_key = f"fetal_{subject.id}_{scan_id}"
                        cortical_cohort_data[scan_key] = {
                            "subject_id": subject.id,
                            "meshes": meshes,
                            "features": features
                        }
                    
                    # Get subcortical features HDF5
                    subcortical_hdf5 = scan.get_subcortical_features_hdf5()
                    if subcortical_hdf5 and os.path.exists(subcortical_hdf5):
                        from ..utils.hdf5_io import load_subcortical_features_hdf5
                        hdf5_data = load_subcortical_features_hdf5(subcortical_hdf5)
                        
                        scan_key = f"fetal_{subject.id}_{scan_id}"
                        subcortical_cohort_data[scan_key] = {
                            "subject_id": subject.id,
                            "features": hdf5_data
                        }
                except Exception as e:
                    print_warning(f"Failed to load features for fetal scan {scan_id} of subject {subject.id}: {str(e)}")
            
            # Process neonatal scans
            for scan_id, scan in subject.neonatal.scans.items():
                try:
                    # Get cortical features HDF5
                    cortical_hdf5 = scan.get_cortical_features_hdf5()
                    if cortical_hdf5 and os.path.exists(cortical_hdf5):
                        from ..utils.hdf5_io import load_cortical_features_hdf5
                        hdf5_data = load_cortical_features_hdf5(cortical_hdf5)
                        
                        # Convert to cohort format
                        meshes = {}
                        features = {}
                        for surface_key, data in hdf5_data.items():
                            vertices = data["vertices"]
                            faces = data["faces"]
                            # Create mesh (see format note in docstring)
                            mesh = pv.PolyData(vertices, faces)
                            meshes[surface_key] = mesh
                            features[surface_key] = data["features"]
                        
                        scan_key = f"neonatal_{subject.id}_{scan_id}"
                        cortical_cohort_data[scan_key] = {
                            "subject_id": subject.id,
                            "meshes": meshes,
                            "features": features
                        }
                    
                    # Get subcortical features HDF5
                    subcortical_hdf5 = scan.get_subcortical_features_hdf5()
                    if subcortical_hdf5 and os.path.exists(subcortical_hdf5):
                        from ..utils.hdf5_io import load_subcortical_features_hdf5
                        hdf5_data = load_subcortical_features_hdf5(subcortical_hdf5)
                        
                        scan_key = f"neonatal_{subject.id}_{scan_id}"
                        subcortical_cohort_data[scan_key] = {
                            "subject_id": subject.id,
                            "features": hdf5_data
                        }
                except Exception as e:
                    print_warning(f"Failed to load features for neonatal scan {scan_id} of subject {subject.id}: {str(e)}")
        
        # Save cohort HDF5 files
        if cortical_cohort_data:
            save_cortical_cohort_hdf5(cortical_hdf5_path, cortical_cohort_data)
            print_success(f"Saved cortical cohort HDF5 to {cortical_hdf5_path}")
        
        if subcortical_cohort_data:
            save_subcortical_cohort_hdf5(subcortical_hdf5_path, subcortical_cohort_data)
            print_success(f"Saved subcortical cohort HDF5 to {subcortical_hdf5_path}")
    
    # Status reporting methods
    def get_status_report(self, check_all: bool = True):
        """
        Get a comprehensive status report for this cohort.
        
        Args:
            check_all: If True, check all standard volumes for all subjects
            
        Returns:
            CohortStatusReport with status for all subjects
        """
        from .status import create_cohort_status_report
        return create_cohort_status_report(self, check_all=check_all)

    
    
    def print_status(self, volume_names: Optional[List[str]] = None) -> None:
        """
        Print a formatted status report for this cohort.
        
        Args:
            volume_names: Optional list of specific volumes to check
        """
        from .status import print_cohort_status
        print_cohort_status(self, volume_names)
    
    # =========================================================================
    # VISUALIZATION & REPRESENTATION
    # =========================================================================

    def _get_cohort_stats(self) -> Dict[str, Any]:
        """Helper to gather statistics for display."""
        n_subjects = len(self._subjects)
        fetal_scans = sum(len(s.fetal.scans) for s in self._subjects)
        neonatal_scans = sum(len(s.neonatal.scans) for s in self._subjects)
        
        # Condition distribution
        conditions = [getattr(s, 'condition', 'Unknown') for s in self._subjects]
        condition_counts = Counter(conditions)
        
        # Gather findings information
        all_findings = []
        findings_counts = Counter()
        for subject in self._subjects:
            if hasattr(subject, 'get_findings'):
                for finding in subject.get_findings():
                    all_findings.append(finding.identifier)
                    findings_counts[finding.identifier] += 1
        top_findings = findings_counts.most_common(5)
        
        # Gather age information
        fetal_ga_ages = []
        neonatal_pna_ages = []
        neonatal_ga_ages = []
        
        for subject in self._subjects:
            # Fetal scans (GA)
            for scan_id, scan in subject.fetal.scans.items():
                if hasattr(scan, 'gestational_age') and scan.gestational_age is not None:
                    fetal_ga_ages.append(scan.gestational_age)
            
            # Neonatal scans (PNA and GA)  
            for scan_id, scan in subject.neonatal.scans.items():
                if hasattr(scan, 'postnatal_age') and scan.postnatal_age is not None:
                    neonatal_pna_ages.append(scan.postnatal_age)
                if hasattr(scan, 'gestational_age') and scan.gestational_age is not None:
                    neonatal_ga_ages.append(scan.gestational_age)
        
        # Calculate age stats
        fetal_ga_stats = {
            'min': min(fetal_ga_ages) if fetal_ga_ages else None,
            'max': max(fetal_ga_ages) if fetal_ga_ages else None,
            'mean': sum(fetal_ga_ages)/len(fetal_ga_ages) if fetal_ga_ages else None
        }
        
        neonatal_pna_stats = {
            'min': min(neonatal_pna_ages) if neonatal_pna_ages else None,
            'max': max(neonatal_pna_ages) if neonatal_pna_ages else None,
            'mean': sum(neonatal_pna_ages)/len(neonatal_pna_ages) if neonatal_pna_ages else None
        }
        
        neonatal_ga_stats = {
            'min': min(neonatal_ga_ages) if neonatal_ga_ages else None,
            'max': max(neonatal_ga_ages) if neonatal_ga_ages else None,
            'mean': sum(neonatal_ga_ages)/len(neonatal_ga_ages) if neonatal_ga_ages else None
        }
        
        # Gather modality information
        modalities_counter = Counter()
        fetal_modalities = set()
        neonatal_modalities = set()
        
        for subject in self._subjects:
            # Fetal modalities
            for scan_id, scan in subject.fetal.scans.items():
                if hasattr(scan, 'modality') and scan.modality:
                    modalities_counter[f"Fetal: {scan.modality}"] += 1
                    fetal_modalities.add(scan.modality)
            
            # Neonatal modalities
            for scan_id, scan in subject.neonatal.scans.items():
                if hasattr(scan, 'modality') and scan.modality:
                    modalities_counter[f"Neonatal: {scan.modality}"] += 1
                    neonatal_modalities.add(scan.modality)
        
        return {
            'n_subjects': n_subjects,
            'fetal_scans': fetal_scans,
            'neonatal_scans': neonatal_scans,
            'conditions': condition_counts,
            'has_features': self.has_features(),
            'findings': findings_counts,
            'top_findings': top_findings,
            'fetal_ga_stats': fetal_ga_stats,
            'neonatal_pna_stats': neonatal_pna_stats,
            'neonatal_ga_stats': neonatal_ga_stats,
            'modalities': modalities_counter,
            'fetal_modalities': list(fetal_modalities),
            'neonatal_modalities': list(neonatal_modalities)
        }

    def __repr__(self) -> str:
        """Technical string representation."""
        return (f"<Cohort '{self.name}': {len(self._subjects)} subjects, "
                f"features={self.has_features()}, filtered={self.is_filtered}>")

    def __str__(self) -> str:
        """Readable fallback string representation."""
        stats = self._get_cohort_stats()
        lines = [
            f"Cohort: {self.name}",
            f"Description: {self.description}",
            "-" * 40,
            f"Subjects: {stats['n_subjects']}",
            f"Scans: Fetal ({stats['fetal_scans']}), Neonatal ({stats['neonatal_scans']})",
            f"Features Enrolled: {'Yes' if stats['has_features'] else 'No'}",
        ]
        if self.is_filtered and self.parent_cohort:
            lines.append(f"Parent Cohort: {self.parent_cohort.name}")
        
        return "\n".join(lines)

    def __rich_console__(self, console, options):
        """
        Rich console protocol implementation.
        """
        stats = self._get_cohort_stats()
        
        # 1. Header Information
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", justify="right")
        grid.add_column(style="white")
        
        grid.add_row("Description:", self.description)
        grid.add_row("Created:", self.creation_date[:10])
        if self.last_updated:
            grid.add_row("Last Updated:", self.last_updated[:16].replace('T', ' '))
        
        if self.is_filtered:
            grid.add_row("Type:", Text("Filtered Sub-cohort", style="yellow italic"))
            if self.parent_cohort:
                grid.add_row("Parent:", self.parent_cohort.name)
        
        # 2. Statistics Table
        stats_table = Table(box=box.SIMPLE_HEAD, show_edge=False, padding=(0, 2))
        stats_table.add_column("Metric", style="cyan")
        stats_table.add_column("Count", style="bold green", justify="right")
        
        stats_table.add_row("Total Subjects", str(stats['n_subjects']))
        stats_table.add_row("Fetal Scans", str(stats['fetal_scans']))
        stats_table.add_row("Neonatal Scans", str(stats['neonatal_scans']))
        
        # 3. Distribution Chart (ASCII) - Condition
        dist_table = Table(box=None, show_header=False, padding=(0, 1))
        dist_table.add_column("Condition", style="white")
        dist_table.add_column("Bar", style="magenta")
        dist_table.add_column("Pct", style="dim")
        
        total = stats['n_subjects'] or 1
        # Handle empty stats safely - Condition Distribution
        if stats['conditions']:
            for cond, count in stats['conditions'].most_common(5):
                pct = (count / total) * 100
                bar_len = int((count / total) * 15)
                bar = "█" * bar_len + "░" * (15 - bar_len)
                dist_table.add_row(str(cond), bar, f"{pct:.1f}%")
        else:
            dist_table.add_row("No data", "", "")
        
        # 3b. Findings Distribution Table
        findings_table = Table(box=None, show_header=False, padding=(0, 1))
        findings_table.add_column("Finding", style="yellow")
        findings_table.add_column("Count", style="cyan")
        
        if stats['top_findings']:
            for finding, count in stats['top_findings'][:5]:
                pct = (count / total) * 100
                findings_table.add_row(str(finding), f"{count} ({pct:.1f}%)")
        else:
            findings_table.add_row("No findings", "")
        
        # 3c. Age Statistics Table
        age_table = Table(box=box.SIMPLE_HEAD, show_edge=False, padding=(0, 1))
        age_table.add_column("Age Type", style="cyan")
        age_table.add_column("Min/Max", style="white", justify="center")
        age_table.add_column("Mean", style="bold white", justify="right")
        
        # Fetal GA stats
        if stats['fetal_ga_stats']['min'] is not None:
            age_table.add_row(
                "Fetal GA (weeks)", 
                f"{stats['fetal_ga_stats']['min']:.1f} - {stats['fetal_ga_stats']['max']:.1f}",
                f"{stats['fetal_ga_stats']['mean']:.1f}w"
            )
        else:
            age_table.add_row("Fetal GA (weeks)", "No data", "")
        
        # Neonatal PNA stats
        if stats['neonatal_pna_stats']['min'] is not None:
            age_table.add_row(
                "Neonatal PNA (weeks)", 
                f"{stats['neonatal_pna_stats']['min']:.1f} - {stats['neonatal_pna_stats']['max']:.1f}",
                f"{stats['neonatal_pna_stats']['mean']:.1f}w"
            )
        else:
            age_table.add_row("Neonatal PNA (weeks)", "No data", "")
            
        # GA at birth stats
        if stats['neonatal_ga_stats']['min'] is not None:
            age_table.add_row(
                "GA at Birth (weeks)", 
                f"{stats['neonatal_ga_stats']['min']:.1f} - {stats['neonatal_ga_stats']['max']:.1f}",
                f"{stats['neonatal_ga_stats']['mean']:.1f}w"
            )
        else:
            age_table.add_row("GA at Birth (weeks)", "No data", "")
        
        # 3d. Modalities Table
        modalities_table = Table(box=None, show_header=False, padding=(0, 1))
        modalities_table.add_column("Modality", style="magenta")
        modalities_table.add_column("Count", style="cyan")
        
        if stats['modalities']:
            for modality, count in stats['modalities'].most_common(5):
                modalities_table.add_row(str(modality), str(count))
        else:
            modalities_table.add_row("No modalities", "")
            
        # 4. Features Panel
        features_content = Text("Not enrolled", style="dim italic")
        if stats['has_features'] and self.features is not None:
            fdata = self.features.data
            f_info = [
                f"[bold]Rows:[/bold] {len(fdata)}",
                f"[bold]Unique Features:[/bold] {fdata['feature'].nunique()}",
                f"[bold]Structures:[/bold] {', '.join(list(fdata['structure'].unique())[:3])}..."
            ]
            features_content = Text.from_markup(" | ".join(f_info))

        # Create a 4-column layout grid
        layout_grid = Table.grid(expand=True, padding=(1, 1))
        layout_grid.add_column(ratio=1)
        layout_grid.add_column(ratio=1)
        layout_grid.add_column(ratio=1)
        layout_grid.add_column(ratio=1)
        
        # Top row - Header and Stats
        top_row = Table.grid(expand=True, padding=(0, 1))
        top_row.add_column(ratio=1)
        top_row.add_column(ratio=1)
        
        left_col_top = Table.grid(padding=(1, 0))
        left_col_top.add_row(grid)
        left_col_top.add_row("")
        left_col_top.add_row(stats_table)
        
        top_row.add_row(left_col_top)
        top_row.add_row(Panel(
            dist_table, 
            title="[italic]Condition Distribution[/italic]", 
            border_style="medium_purple1"
        ))
        
        # Middle row - Findings and Age
        middle_row = Table.grid(expand=True, padding=(0, 1))
        middle_row.add_column(ratio=1)
        middle_row.add_column(ratio=1)
        
        middle_row.add_row(Panel(
            findings_table,
            title="[italic]Top Findings[/italic]",
            border_style="yellow"
        ))
        middle_row.add_row(Panel(
            age_table,
            title="[italic]Age Statistics (GA/PNA in weeks)[/italic]",
            border_style="green"
        ))
        
        # Bottom row - Modalities and Features
        bottom_row = Table.grid(expand=True, padding=(0, 1))
        bottom_row.add_column(ratio=1)
        bottom_row.add_column(ratio=1)
        
        bottom_row.add_row(Panel(
            modalities_table,
            title="[italic]Scan Modalities[/italic]",
            border_style="magenta"
        ))
        bottom_row.add_row(Panel(
            features_content,
            title="[bold]Feature Matrix[/bold]",
            border_style="blue" if stats['has_features'] else "dim",
            padding=(0, 1)
        ))
        
        # Assemble final layout
        main_table = Table.grid(expand=True)
        main_table.add_row(top_row)
        main_table.add_row("")
        main_table.add_row(middle_row)
        main_table.add_row("")
        main_table.add_row(bottom_row)

        # Main wrapper panel
        yield Panel(
            main_table,
            title=f"[bold cyan]🧠 Cohort: {self.name}[/bold cyan]",
            subtitle=f"[dim]ID: {id(self)}[/dim]",
            border_style="cyan"
        )
    

    def describe(self) -> None:
        """
        Prints a beautiful summary of the cohort. 
        Falls back to standard string if Rich is not installed.
        """
        if HAS_RICH:
            console = Console()
            console.print(self)
        else:
            print(str(self))

def create_cohort(
    name: str,
    subjects: List[Subject],
    cohort_file_path: Optional[str] = None,
    description: Optional[str] = None,
    save_immediately: bool = False,
    storage_dir: Optional[str] = None
) -> Cohort:
    """
    Create a new cohort from a list of subjects.
    
    Args:
        name: Name for the cohort
        subjects: List of Subject instances
        cohort_file_path: Optional path to save the .ebgt.cohort file
        description: Optional description
        save_immediately: Whether to save to disk immediately
        storage_dir: Optional directory to save all cohort files.
        
    Returns:
        Cohort instance.
    """
    cohort = Cohort(name=name, subjects=subjects, description=description)
    
    if save_immediately or cohort_file_path is not None:  
        cohort.save(cohort_file_path=cohort_file_path, storage_dir=storage_dir)
        print_success(f"Created and saved cohort '{name}' with {len(subjects)} subjects")
    else:
        print_success(f"Created cohort '{name}' with {len(subjects)} subjects (in memory)")
    
    return cohort


def load_cohort(cohort_file_path: str) -> Optional[Cohort]:
    """
    Load an existing cohort from a .ebgt.cohort file.
    
    Args:
        cohort_file_path: Path to the .ebgt.cohort file
        
    Returns:
        Cohort instance if found, None otherwise
    """
    if not os.path.exists(cohort_file_path):
        raise FileNotFound(cohort_file_path, {"message": "Cohort file not found"})
    
    if not cohort_file_path.endswith('.ebgt.cohort'):
        raise ValidationError(f"Invalid cohort file: must end with .ebgt.cohort")
    
    try:
        with open(cohort_file_path, 'rb') as f:
            cohort_metadata = pickle.load(f)
        
        name = cohort_metadata['name']
        description = cohort_metadata.get('description')
        subjects_pickle_path = cohort_metadata.get('subjects_pickle_path')
        
        # Load subjects
        subjects = []
        if subjects_pickle_path and os.path.exists(subjects_pickle_path):
            with open(subjects_pickle_path, 'rb') as f:
                subjects = pickle.load(f)
            
            # Restore subject references in ScanManager instances
            for subject in subjects:
                for scan_id, scan_manager in subject.fetal.scans.items():
                    scan_manager.subject = subject
                for scan_id, scan_manager in subject.neonatal.scans.items():
                    scan_manager.subject = subject
            
            print_success(f"Loaded {len(subjects)} subjects from {subjects_pickle_path}")
        else:
            print_warning(f"No subjects file found at {subjects_pickle_path}")
        
        # Create cohort instance
        cohort = Cohort(name=name, subjects=subjects, description=description)
        
        # Restore metadata
        cohort.cohorts_base_dir = cohort_metadata.get('cohorts_base_dir')
        cohort.cohort_dir = cohort_metadata.get('cohort_dir')
        cohort.features_dir = cohort_metadata.get('features_dir')
        cohort.subjects_pickle_path = subjects_pickle_path
        cohort.creation_date = cohort_metadata.get('creation_date')
        cohort.last_updated = cohort_metadata.get('last_updated')
        
        # Load features if they exist
        if cohort.features_dir:
            features_file = os.path.join(cohort.features_dir, "features_data.pkl")
            if os.path.exists(features_file):
                with open(features_file, 'rb') as f:
                    cohort._features = pickle.load(f)
                print_success(f"Loaded features data")
        
        print_success(f"Loaded cohort '{name}' from {cohort_file_path}")
        return cohort
    except Exception as e:
        print_error(f"Error loading cohort from '{cohort_file_path}': {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def list_cohorts(cohorts_dir: Optional[str] = None) -> List[str]:
    """
    List all available cohorts.
    
    Args:
        cohorts_dir: Optional cohorts directory
        
    Returns:
        List of cohort names
    """
    cohorts_base_dir = cohorts_dir or get_cohorts_dir()
    
    if not os.path.exists(cohorts_base_dir):
        return []
    
    cohorts = []
    for item in os.listdir(cohorts_base_dir):
        cohort_path = os.path.join(cohorts_base_dir, item)
        if os.path.isdir(cohort_path):
            cohort_file = os.path.join(cohort_path, f"{item}.ebgt.cohort")
            if os.path.exists(cohort_file):
                cohorts.append(item)
    
    return sorted(cohorts)


def delete_cohort(name: str, cohorts_dir: Optional[str] = None, confirm: bool = True) -> bool:
    """
    Delete a cohort and all its data.
    
    Args:
        name: Name of the cohort to delete
        cohorts_dir: Optional cohorts directory
        confirm: Whether to require confirmation
        
    Returns:
        True if deleted successfully, False otherwise
    """
    cohorts_base_dir = cohorts_dir or get_cohorts_dir()
    cohort_dir = os.path.join(cohorts_base_dir, name)
    
    if not os.path.exists(cohort_dir):
        print_error(f"Cohort '{name}' not found")
        return False
    
    if confirm:
        response = input(f"Are you sure you want to delete cohort '{name}'? This action cannot be undone. (yes/no): ")
        if response.lower() != 'yes':
            print_warning("Deletion cancelled")
            return False
    
    try:
        shutil.rmtree(cohort_dir)
        print_success(f"Deleted cohort '{name}'")
        return True
    except Exception as e:
        print_error(f"Error deleting cohort '{name}': {str(e)}")
        return False
