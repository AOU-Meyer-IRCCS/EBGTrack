import os
import shutil
import traceback
import json
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple, Callable, Literal, TYPE_CHECKING
import numpy as np

from ...configs.configuration import get_data_dir, DEFAULT_DIRS, DEFAULT_PARAMS
from ...utils.optional_imports import pv, pd
from ...utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)
from ...utils.io import ensure_dir_exists
from ...utils.exceptions import InvalidDataFormat, ValidationError
from .modalities import ScanModality
from ...findings.finding import ClinicalFinding
from ...findings.enums import BrainRegion

# Use TYPE_CHECKING to avoid circular imports
if TYPE_CHECKING:
    from .scan_set import ScanSet
    from ...trajectories.subject_features import SubjectFeatureContainer

from .scan import Scan, PIPELINE_STEPS

class Subject:
    """
    Represents a brain analysis subject with support for both fetal and neonatal scans.
    This class serves as the main interface for the brain analysis pipeline.
    """

    def __init__(
        self,
        id: str,
        data_dir: Optional[str] = None,
        results_dir: Optional[str] = None
    ):
        """
        Initialize a brain analysis subject.
        To construct paths, the base data directory is combined with the subject's results directory.

        Args:
            subject_id: Unique identifier for the subject
            data_dir: Base data directory (defaults to configured default data directory)
            results_dir: Directory name for subject results (defaults to subject_id).
                            The full path will be data_dir/results_dir.
        """
        self.id = id
        self.data_dir = data_dir or get_data_dir()

        # If results_dir is not provided, default to subject_id
        self.results_dir = results_dir or id

        # Initialize findings list
        self._findings: List[ClinicalFinding] = []
        
        # Initialize tags list
        self.tags: List[str] = []

        # Full path to results directory
        self.results_path = os.path.join(self.data_dir, self.results_dir)

        # Gestational age at birth (for neonatal subjects)
        self.ga_at_birth = None  # in weeks

        # Create standard directories using config defaults
        self.base_dirs = {
            scan_type: os.path.join(self.results_path, dir_name)
            for scan_type, dir_name in DEFAULT_DIRS.items()
        }

        # Ensure results directory exists
        ensure_dir_exists(self.results_path)
        for dir_path in self.base_dirs.values():
            ensure_dir_exists(dir_path)

        # Master scan registry path
        self.scan_registry_path = os.path.join(self.results_path, f"{self.id}.ebgt.scanreg")
        
        # Initialize pipeline executors - import here to avoid circular imports
        from . import ScanSet
        self._fetal: ScanSet = ScanSet("fetal", self.base_dirs["fetal"])
        self._neonatal: ScanSet = ScanSet("neonatal", self.base_dirs["neonatal"])

        # Initialize feature container - import here to avoid circular imports
        self._features: Optional["SubjectFeatureContainer"] = None

        # Load existing scans from registry if available
        # self.load_scans_from_registry()
    
    @property
    def condition(self) -> Literal["Neurotypical", "Pathological"]:
        """
        Derived property: returns 'Pathological' if any finding is pathological,
        otherwise 'Neurotypical'.
        
        Returns:
            'Pathological' if any finding has pathological=True, otherwise 'Neurotypical'
        """
        # Check if any finding is pathological
        if self.has_pathological_findings():
            return "Pathological"
        return "Neurotypical"
    
    def add_finding(self, finding: ClinicalFinding) -> None:
        """
        Add a clinical finding to this subject.
        
        Args:
            finding: A ClinicalFinding instance (or any subclass)
            
        Example:
            from ebgtrack.findings.predefined import CCAgenesis, Ventriculomegaly
            from ebgtrack.findings.enums import Lateralization
            
            subject.add_finding(CCAgenesis(severity=Severity.SEVERE))
            subject.add_finding(Ventriculomegaly(side=Lateralization.LEFT))
        """
        if not isinstance(finding, ClinicalFinding):
            raise InvalidDataFormat(f"finding must be an instance of ClinicalFinding, got {type(finding)}")
        
        self._findings.append(finding)
        print_success(f"Added finding '{finding.identifier}' to subject {self.id}")
        self._save_scan_registry()
    
    def get_findings(   self, 
                        pathological_only: bool = False, 
                        finding_identifier: Optional[Union[str, type]] = None, 
                        finding_category: Optional[type] = None,
                        brain_region: Optional[BrainRegion] = None) -> List[ClinicalFinding]:
        """
        Get clinical findings for this subject with optional filtering.
        
        Args:
            pathological_only: If True, return only pathological findings
            finding_identifier: If provided, return only findings with this identifier. 
                Can be a string (identifier name) or a class (subclass of ClinicalFinding, uses its IDENTIFIER)
            brain_region: If provided, return only findings associated with this brain region
            
        Returns:
            List of ClinicalFinding instances matching the criteria
        """
        findings = self._findings.copy()
        
        if pathological_only:
            findings = [f for f in findings if f.pathological]
            
        if finding_identifier is not None:
            if isinstance(finding_identifier, type) and issubclass(finding_identifier, ClinicalFinding):
                # If finding_identifier is a class, use its IDENTIFIER
                identifier = finding_identifier.IDENTIFIER
            else:
                identifier = finding_identifier
            findings = [f for f in findings if f.identifier == identifier]
            
        if finding_category is not None:
            findings = [f for f in findings if isinstance(f, finding_category) or issubclass(type(f), finding_category)]
            
        if brain_region is not None:
            findings = [f for f in findings if hasattr(f, 'region') and f.region == brain_region]
            
        return findings
    
    def has_pathological_findings(self) -> bool:
        """
        Check if the subject has any pathological findings.
        
        Returns:
            True if any finding has pathological=True, False otherwise
        """
        return any(f.pathological for f in self._findings)
    

    def remove_finding(self, finding: ClinicalFinding) -> bool:
        """
        Remove a specific finding from the subject.
        
        Args:
            finding: The finding instance to remove
            
        Returns:
            True if the finding was removed, False if not found
        """
        try:
            self._findings.remove(finding)
            print_success(f"Removed finding '{finding.identifier}' from subject {self.id}")
            return True
        except ValueError:
            print_warning(f"Finding '{finding.identifier}' not found in subject {self.id}")
            return False
    
    def add_tag(self, tag: str) -> None:
        """
        Add a tag to the subject.
        
        Args:
            tag: Tag string to add
        """
        if tag not in self.tags:
            self.tags.append(tag)
            print_progress(f"Added tag '{tag}' to subject {self.id}")
        else:
            print_warning(f"Tag '{tag}' already exists for subject {self.id}")
    
    def add_tags(self, tags: List[str]) -> None:
        """
        Add multiple tags to the subject.
        
        Args:
            tags: List of tag strings to add
        """
        for tag in tags:
            if tag not in self.tags:
                self.tags.append(tag)
    
    def remove_tag(self, tag: str) -> bool:
        """
        Remove a tag from the subject.
        
        Args:
            tag: Tag string to remove
            
        Returns:
            True if the tag was removed, False if not found
        """
        try:
            self.tags.remove(tag)
            print_success(f"Removed tag '{tag}' from subject {self.id}")
            return True
        except ValueError:
            print_warning(f"Tag '{tag}' not found in subject {self.id}")
            return False
    
    def has_tag(self, tag: str) -> bool:
        """
        Check if the subject has a specific tag.
        
        Args:
            tag: Tag string to check
            
        Returns:
            True if the tag exists, False otherwise
        """
        return tag in self.tags
    
    def has_any_tag(self, tags: List[str]) -> bool:
        """
        Check if the subject has any of the specified tags.
        
        Args:
            tags: List of tag strings to check
            
        Returns:
            True if any tag exists, False otherwise
        """
        return any(tag in self.tags for tag in tags)
    
    def has_all_tags(self, tags: List[str]) -> bool:
        """
        Check if the subject has all of the specified tags.
        
        Args:
            tags: List of tag strings to check
            
        Returns:
            True if all tags exist, False otherwise
        """
        return all(tag in self.tags for tag in tags)



    def load_scanreg(self, scanreg_path: Optional[str] = None, merge: bool = False) -> None:
        """Load an EBGTrack scan registry file into this Subject.

        This repopulates:
        - `self.fetal.scans` and `self.neonatal.scans`
        - `self._findings`
        - `self.ga_at_birth` (if stored; otherwise inferred from neonatal scans when possible)

        Args:
            scanreg_path: Path to a `.ebgt.scanreg` file. If None, uses `self.scan_registry_path`.
            merge: If True, merge scans/findings into current state. If False, clears current state first.
        """
        scanreg_path = scanreg_path or self.scan_registry_path

        if not os.path.exists(scanreg_path):
            print_warning(f"Scan registry not found: {scanreg_path}")
            return

        try:
            with open(scanreg_path, "rb") as f:
                all_data = pickle.load(f)
        except Exception as e:
            print_error(f"Failed to load scan registry: {e}")
            traceback.print_exc()
            return

        if not isinstance(all_data, dict):
            print_error(f"Unsupported scan registry format: {type(all_data)}")
            return

        if not merge:
            self.fetal.scans = {}
            self.neonatal.scans = {}
            self._findings = []
            self.tags = []

        # Load findings
        if "findings" in all_data and isinstance(all_data.get("findings"), list):
            if merge:
                self._findings.extend(all_data["findings"])
            else:
                self._findings = all_data["findings"]
        
        # Load tags
        if "tags" in all_data and isinstance(all_data.get("tags"), list):
            if merge:
                # When merging, add tags that don't already exist
                for tag in all_data["tags"]:
                    if tag not in self.tags:
                        self.tags.append(tag)
            else:
                self.tags = all_data["tags"]

        # Load scans (support both new format and legacy format without 'scans' key)
        scans_block = all_data.get("scans", all_data)
        fetal_data = scans_block.get("fetal", {}) if isinstance(scans_block, dict) else {}
        neonatal_data = scans_block.get("neonatal", {}) if isinstance(scans_block, dict) else {}

        # Subject-level GA at birth (new field); otherwise infer
        subject_ga = all_data.get("ga_at_birth_weeks", all_data.get("subject_ga_at_birth_weeks", None))
        if subject_ga is not None:
            try:
                self.ga_at_birth = float(subject_ga)
            except Exception:
                print_warning(f"Could not parse ga_at_birth from registry value: {subject_ga}")

        def _infer_ga_from_scan_dict(scan_dict: Dict[str, Any]) -> Optional[float]:
            if not isinstance(scan_dict, dict):
                return None
            age_obj = scan_dict.get("age", scan_dict.get("_age", None))
            try:
                if age_obj is not None and hasattr(age_obj, "ga_at_birth"):
                    ga = age_obj.ga_at_birth
                    return float(ga) if ga is not None else None
            except Exception:
                return None
            ga_weeks = scan_dict.get("ga_at_birth_weeks", None)
            if ga_weeks is not None:
                try:
                    return float(ga_weeks)
                except Exception:
                    return None
            ga_wd = scan_dict.get("ga_at_birth_weeks_days", None)
            if isinstance(ga_wd, tuple) and len(ga_wd) == 2:
                try:
                    w, d = ga_wd
                    return float(w) + float(d) / 7.0
                except Exception:
                    return None
            return None

        # Fetal scans
        loaded_fetal = 0
        for scan_id, data in fetal_data.items():
            if not isinstance(data, dict):
                print_warning(f"Unexpected data type for fetal scan {scan_id}: {type(data)}")
                continue

            # Remove subject from data if present (legacy)
            data = dict(data)
            data.pop("subject", None)
            data["base_dir"] = self.base_dirs["fetal"]
            scan = Scan.from_dict(data)
            self.fetal.scans[scan_id] = scan
            loaded_fetal += 1

        # Neonatal scans
        loaded_neonatal = 0
        inferred_ga: Optional[float] = None
        for scan_id, data in neonatal_data.items():
            if not isinstance(data, dict):
                print_warning(f"Unexpected data type for neonatal scan {scan_id}: {type(data)}")
                continue

            data = dict(data)
            data.pop("subject", None)
            data["base_dir"] = self.base_dirs["neonatal"]

            if inferred_ga is None:
                inferred_ga = _infer_ga_from_scan_dict(data)

            scan = Scan.from_dict(data)
            self.neonatal.scans[scan_id] = scan
            loaded_neonatal += 1

        if self.ga_at_birth is None and inferred_ga is not None:
            self.ga_at_birth = inferred_ga

        print_success(
            f"Loaded scanreg '{scanreg_path}': {loaded_fetal} fetal scans, {loaded_neonatal} neonatal scans, {len(self._findings)} findings"
        )

    def _save_scan_registry(self) -> None:
        """Save the current scan registry to disk, including findings."""
        try:
            # Prepare data for pickling - remove non-serializable objects if any
            # We need to store the data required to recreate Scan objects
            
            fetal_data = {}
            for scan_id, scan in self.fetal.scans.items():
                # Create a dict of attributes
                scan_dict = scan.__dict__.copy()
                fetal_data[scan_id] = scan_dict
                
            neonatal_data = {}
            for scan_id, scan in self.neonatal.scans.items():
                scan_dict = scan.__dict__.copy()
                neonatal_data[scan_id] = scan_dict
                
            all_scans = {
                "fetal": fetal_data,
                "neonatal": neonatal_data
            }
            
            # Prepare complete data structure including findings and tags
            all_data = {
                "scans": all_scans,
                "findings": self._findings,
                # Subject-level GA at birth (for easier restore)
                "ga_at_birth_weeks": self.ga_at_birth,
                # Subject-level tags
                "tags": self.tags
            }
            
            with open(self.scan_registry_path, 'wb') as f:
                pickle.dump(all_data, f)
                
        except Exception as e:
            print_error(f"Failed to save scan registry: {e}")
            traceback.print_exc()

    @property
    def fetal(self) -> "ScanSet":
        """Get the fetal scan set manager.

        This manager is responsible for running pipelines for fetal scans.

        Example:
            subject.fetal.run_pipeline(
                age=20,
                force_steps=["segmentation"]
            )
            
            This will run the pipeline for the fetal scan with GA 20 weeks (if present), forcing the segmentation step to run even if the outputs already exist.  

        Returns:
            PipelineExecutor: The fetal pipeline executor.
        """
        return self._fetal

    @property
    def neonatal(self) -> "ScanSet":
        """Get the neonatal scan set manager.
        This manager is responsible for running pipelines for neonatal scans.

        Example:
            subject.neonatal.run_pipeline(
                age=20,
                force_steps=["segmentation"]
            )
            
            This will run the pipeline for the neonatal scan with age 20 weeks (if present), forcing the segmentation step to run even if the outputs already exist.  
       
        Returns:
            PipelineExecutor: The neonatal pipeline executor.
        """
        return self._neonatal

    @property
    def features(self) -> "SubjectFeatureContainer":
        """Get the subject's feature container for trajectory analysis.

        This container provides hierarchical access to brain features extracted from scans,
        with support for trajectory analysis and model fitting.

        Example:
            # Access cortical features
            subject.features.white.l.thickness.get_stats()
            
            # Load all features from scans
            subject.features.load_all_features()
            
            # Get trajectory data
            trajectory = subject.features.white.l.thickness.get_trajectory()

        Returns:
            SubjectFeatureContainer: The feature container for this subject.
        """
        if self._features is None:
            from ...trajectories.subject_features import SubjectFeatureContainer
            self._features = SubjectFeatureContainer(self)
        return self._features

    def set_ga_at_birth(self, age_value: float, unit: str = "weeks") -> None:
        """
        Set the gestational age at birth for neonatal subjects.
        
        Args:
            age_value: Age value
            unit: Unit of the age value ('days', 'weeks', 'months', 'years')
        """
        from .age import Age
        ga_weeks = Age.weeks_from_unit(age_value, unit)
            
        if ga_weeks < 20 or ga_weeks > 45:
            raise ValidationError(f"Invalid gestational age at birth: {ga_weeks:.1f} weeks. Must be between 20 and 45 weeks.")
        
        self.ga_at_birth = ga_weeks
        print_success(f"Set gestational age at birth to {ga_weeks:.1f} weeks")
    
    def get_ga_at_birth(self, unit: str = "weeks") -> Optional[float]:
        """
        Get the gestational age at birth in the requested unit.
        
        Args:
            unit: Unit to return the age in ('days', 'weeks', 'months', 'years')
            
        Returns:
            Age at birth in the requested unit, or None if not set
        """
        from .age import Age
        if self.ga_at_birth is None:
            return None
            
        return Age.weeks_to_unit(self.ga_at_birth, unit)
    
    def update_all_neonatal_scans_ga_at_birth(self) -> None:
        """
        Update the gestational age at birth for all neonatal scans to match the subject's ga_at_birth.
        
        This ensures consistency between the subject's ga_at_birth and all neonatal scans.
        """
        if self.ga_at_birth is None:
            raise ValidationError("Cannot update scans: subject ga_at_birth is not set")
            
        for scan in self.neonatal.scans.values():
            try:
                scan.update_ga_at_birth(self.ga_at_birth)
            except Exception as e:
                print_warning(f"Failed to update ga_at_birth for scan {scan.scan_id}: {str(e)}")
        
        print_success(f"Updated gestational age at birth for all {len(self.neonatal.scans)} neonatal scans")


    def add_fetal_scan(
        self, 
        scan_id: str,
        scan_path: str, 
        scan_age: Union[Dict[str, int], Tuple[int, int]],
        scan_regex: Optional[str] = None,
        needs_reconstruction: bool = False,
        modality: ScanModality = ScanModality.T2,
        save_registry: bool = True
    ) -> None:
        """Add a fetal scan with a unique scan ID.
        
        Args:
            scan_id: Unique identifier for this scan
            scan_path: Path to the scan directory where input sequences are stored
            scan_age: Scan age as dictionary {'weeks': 25, 'days': 3} or tuple (weeks, days)
            scan_regex: Optional regex expression applied to input filenames when scan_path is a directory.
                        Only files whose basename matches will be copied.
            needs_reconstruction: Whether the scan needs reconstruction
            modality: Scan modality (default: T2)
        """
        
        self.fetal._add_scan(
            scan_id=scan_id, 
            scan_path=scan_path, 
            scan_age=scan_age,
            scan_regex=scan_regex,
            needs_reconstruction=needs_reconstruction, 
            modality=modality
        )
        
        # Save registry
        if save_registry:
            self._save_scan_registry()

    def add_neonatal_scan(
        self, 
        scan_id: str,
        scan_path: str,
        scan_age: Union[Dict[str, int], Tuple[int, int]],
        scan_regex: Optional[str] = None,
        ga_at_birth: Optional[Union[Dict[str, int], Tuple[int, int], int]] = None,
        needs_reconstruction: bool = False,
        modality: ScanModality = ScanModality.T2,
        save_registry: bool = True,
        update_subject_ga_at_birth: bool = True
    ) -> None:
        """Add a neonatal scan with a unique scan ID.
        
        Args:
            scan_id: Unique identifier for this scan
            scan_path: Path to the scan file or directory
            scan_age: Scan age as dictionary {'months': 1, 'weeks': 2, 'days': 3} or tuple (weeks, days)
            scan_regex: Optional regex expression applied to input filenames when scan_path is a directory.
                        Only files whose basename matches will be copied.
            ga_at_birth: Optional gestational age at birth as dictionary {'weeks': 39, 'days': 2}, 
                         tuple (weeks, days), or integer weeks. If not provided, uses the subject's current ga_at_birth.
            needs_reconstruction: Whether the scan needs reconstruction
            modality: ScanModality = ScanModality.T2,
            save_registry: bool = True,
            update_subject_ga_at_birth: bool = True
        """
        from .age import Age

        ga_at_birth_value = None
        if ga_at_birth is not None:
            ga_at_birth_value = Age.parse_ga_at_birth_weeks(ga_at_birth)
            if update_subject_ga_at_birth:
                self.set_ga_at_birth(ga_at_birth_value, "weeks")
        
        # Use subject's ga_at_birth if not provided explicitly for this scan
        if ga_at_birth_value is None:
            if self.ga_at_birth is not None:
                ga_at_birth_value = self.ga_at_birth
            else:
                raise ValidationError("Gestational age at birth not provided and not set on subject. "
                               "Either provide ga_at_birth parameter or call set_ga_at_birth() first.")
        
        # Now add the scan with the subject's ga_at_birth
        self.neonatal._add_scan(
            scan_id=scan_id, 
            scan_path=scan_path, 
            scan_age=scan_age,
            scan_regex=scan_regex,
            ga_at_birth_weeks=ga_at_birth_value,  # Always use weeks for internal storage
            needs_reconstruction=needs_reconstruction, 
            modality=modality
        )
        
        # Save registry
        if save_registry:
            self._save_scan_registry()

    def get_fetal_dirs(self, scan_id: str) -> Dict[str, str]:
        """Get directories for a fetal scan by scan ID."""
        return self.fetal.get_dirs(scan_id)

    def get_neonatal_dirs(self, scan_id: str) -> Dict[str, str]:
        """Get directories for a neonatal scan by scan ID."""
        return self.neonatal.get_dirs(scan_id)

    def run_full_pipeline(self, steps: Optional[List[str]] = None, force: bool = False) -> Dict[str, Dict[str, bool]]:
        if steps is None:
            steps = PIPELINE_STEPS

        results = {
            "fetal": {},
            "neonatal": {}
        }

        force_steps = steps if force else None

        for scan_id in self.fetal.scans.keys():
            results["fetal"][scan_id] = self.fetal.run_pipeline(
                scan_id, 
                force_steps=force_steps,
                condition=self.condition
            )

        for scan_id in self.neonatal.scans.keys():
            results["neonatal"][scan_id] = self.neonatal.run_pipeline(
                scan_id, 
                force_steps=force_steps,
                condition=self.condition
            )

        return results    

    def get_cortical_features_stats_df(self, scan_id: str, scan_type: Literal["fetal", "neonatal"]) -> Optional[Any]:
        """
        Get cortical features statistics as a pandas DataFrame.

        Args:
            scan_id: The unique identifier of the scan.
            scan_type: The type of scan ("fetal" or "neonatal").

        Returns:
            A pandas DataFrame containing the cortical features statistics, or None if an error occurred.
        """
        if scan_type == "fetal":
            return self.fetal.get_cortical_features_stats_df(scan_id)
        else:
            return self.neonatal.get_cortical_features_stats_df(scan_id)

    def get_cortical_feature_paths(self, scan_id: str, scan_type: Literal["fetal", "neonatal"]) -> Dict[str, str]:
        """
        Get paths to cortical feature surfaces, grouped by surface name.

        Args:
            scan_id: The unique identifier of the scan.
            scan_type: The type of scan ("fetal" or "neonatal").

        Returns:
            A dictionary where keys are surface names (e.g., "pial_L") and values are the corresponding surface paths,
            or None if an error occurred.
        """
        if scan_type == "fetal":
            return self.fetal.get_cortical_feature_paths(scan_id)
        else:
            return self.neonatal.get_cortical_feature_paths(scan_id)

    def get_subcortical_features_df(self, scan_id: str, scan_type: Literal["fetal", "neonatal"]) -> Optional[Any]:
        """
        Get subcortical features as a pandas DataFrame.

        Args:
            scan_id: The unique identifier of the scan.
            scan_type: The type of scan ("fetal" or "neonatal").

        Returns:
            A pandas DataFrame containing the subcortical features, or None if an error occurred.
        """
        if scan_type == "fetal":
            return self.fetal.get_subcortical_features_stats_df(scan_id)
        else:
            return self.neonatal.get_subcortical_features_stats_df(scan_id)

    def load_features_from_scan(self, scan_id: str, scan_type: Literal["fetal", "neonatal"], 
                               feature_types: Optional[List[Literal["cortical", "subcortical"]]] = None):
        """
        Load features from a specific scan into the subject's feature container.

        Args:
            scan_id: The unique identifier of the scan
            scan_type: The type of scan ("fetal" or "neonatal")
            feature_types: List of feature types to load. If None, loads all available features.
        """
        if feature_types is None:
            feature_types = ["cortical", "subcortical"]

        if "cortical" in feature_types:
            self.features.load_cortical_features_from_scan(scan_id, scan_type)
        
        if "subcortical" in feature_types:
            self.features.load_subcortical_features_from_scan(scan_id, scan_type)

    def enroll_features(self, feature_types: Optional[List[Literal["cortical", "subcortical"]]] = None):
        """
        Load all features from all scans into the subject's feature container.

        Args:
            feature_types: List of feature types to load. If None, loads all available features.
        """
        self.features.enroll_features(feature_types)

    def get_feature_summary(self) -> Dict[str, Any]:
        """
        Get a summary of loaded features for this subject.

        Returns:
            Dictionary containing feature summary statistics
        """
        return self.features.get_summary_stats()

    def export_features_to_cohort_format(self) -> Optional[Any]:
        """
        Export subject's features in a format compatible with CohortFeatureContainer.

        Returns:
            DataFrame with subject features in cohort format
        """
        return self.features.to_cohort_format()

    def save_features(self, filepath: str):
        """
        Save the subject's features to a file.

        Args:
            filepath: Path to save the features
        """
        self.features.save_to_file(filepath)

    def load_features_from_file(self, filepath: str):
        """
        Load the subject's features from a file.

        Args:
            filepath: Path to load the features from
        """
        from ...trajectories.subject_features import SubjectFeatureContainer
        self._features = SubjectFeatureContainer.load_from_file(filepath, self)

    def get_scans(self, filter_type : Literal["all", "fetal", "neonatal"] = "") -> Dict[str, Scan]:
        """
        Get scans based on filter type.

        Args:
            filter_type: Type of scans to retrieve ("scan", "fetal", "neonatal")
                            Can also be a CohortFilter enum value.

        Returns:
            Dictionary of scan_id to Scan objects
        """
        from ...cohorts import CohortFilter
        from enum import Enum
        if isinstance(filter_type, Enum):
            try:
                filter_type = CohortFilter(filter_type.value)
                filter_type = filter_type.value
            except Exception:
                print_error(f"Invalid CohortFilter enum value: {filter_type}")                        
        # Normalize None/empty to 'all'
        if filter_type == "" or filter_type is None or filter_type == "all":
            filter_type = "scan"

        # Return scans based on filter_type string
        if filter_type == "scan":
            all_scans: Dict[str, Scan] = {}
            all_scans.update(self.fetal.scans)
            all_scans.update(self.neonatal.scans)
            return all_scans
        elif filter_type == "fetal":
            return self.fetal.scans
        elif filter_type == "neonatal":
            return self.neonatal.scans
        else:
            raise ValidationError(f"Invalid filter_type: {filter_type}. Must be 'all', 'fetal', or 'neonatal', or a CohortFilter enum.")

    def print_scan_registry(self, show_findings: bool = True, show_scans: bool = True, force: bool = True) -> None:
        """Read and pretty-print this subject's scan registry file.

        The registry is stored at `self.scan_registry_path` and is a pickle.
        This method is meant for debugging/inspection.
        Args:
            show_findings: Whether to print findings information
            show_scans: Whether to print scan information
            force: If True, print directly to stdout. If False, use print utilities (which may be obscured by verbosity settings, see configs.configurations).
        """
        def _emit(msg: str) -> None:
            if force:
                print(msg, flush=True)
            else:
                print_progress(msg)

        def _warn(msg: str) -> None:
            if force:
                print(f"[WARN] {msg}", flush=True)
            else:
                print_warning(msg)

        def _err(msg: str) -> None:
            if force:
                print(f"[ERROR] {msg}", flush=True)
            else:
                print_error(msg)

        if not os.path.exists(self.scan_registry_path):
            _warn(f"Scan registry not found: {self.scan_registry_path}")
            return

        try:
            with open(self.scan_registry_path, "rb") as f:
                all_data = pickle.load(f)
        except Exception as e:
            _err(f"Failed to read scan registry: {e}")
            traceback.print_exc()
            return

        _emit(f"Scan registry: {self.scan_registry_path}")

        if not isinstance(all_data, dict):
            _warn(f"Unsupported scan registry format: {type(all_data)}")
            return

        scans_block = all_data.get("scans", all_data)
        fetal_data = scans_block.get("fetal", {}) if isinstance(scans_block, dict) else {}
        neonatal_data = scans_block.get("neonatal", {}) if isinstance(scans_block, dict) else {}

        findings = all_data.get("findings", [])

        if show_findings:
            try:
                if findings:
                    identifiers = []
                    for f in findings:
                        identifier = getattr(f, "identifier", None) or getattr(f, "IDENTIFIER", None) or str(type(f))
                        pathological = getattr(f, "pathological", None)
                        if pathological is None:
                            identifiers.append(str(identifier))
                        else:
                            identifiers.append(f"{identifier} (pathological={pathological})")
                    _emit(f"Findings ({len(findings)}): {', '.join(identifiers)}")
                else:
                    _emit("Findings (0)")
            except Exception as e:
                _warn(f"Could not format findings: {e}")

        if not show_scans:
            return

        def _format_scan_entry(scan_id: str, data: Any) -> str:
            if not isinstance(data, dict):
                return f"{scan_id}: <{type(data)}>"

            modality = data.get("modality", None)
            scan_path = data.get("scan_path", None)
            needs_recon = data.get("needs_reconstruction", None)
            age_obj = data.get("_age", None)

            age_str = None
            try:
                if age_obj is not None and hasattr(age_obj, "weeks_days_format"):
                    age_str = getattr(age_obj, "weeks_days_format")
                elif age_obj is not None and hasattr(age_obj, "weeks_format"):
                    age_str = getattr(age_obj, "weeks_format")
            except Exception:
                age_str = None

            parts = [scan_id]
            if age_str:
                parts.append(f"age={age_str}")
            if modality is not None:
                parts.append(f"modality={modality}")
            if needs_recon is not None:
                parts.append(f"needs_reconstruction={needs_recon}")
            if scan_path is not None:
                parts.append(f"scan_path={scan_path}")
            return " | ".join(parts)

        _emit(f"Fetal scans ({len(fetal_data)}):")
        for scan_id, data in fetal_data.items():
            _emit(f"  - {_format_scan_entry(scan_id, data)}")

        _emit(f"Neonatal scans ({len(neonatal_data)}):")
        for scan_id, data in neonatal_data.items():
            _emit(f"  - {_format_scan_entry(scan_id, data)}")
        
    def __repr__(self) -> str:
        """Developer-friendly string representation of the Subject object."""
        repr_str = f"Subject(id='{self.id}'"
        if self.ga_at_birth is not None:
            repr_str += f", ga_at_birth={self.ga_at_birth:.1f} weeks"
        repr_str += f", fetal_scans={len(self.fetal.scans)}"
        repr_str += f", neonatal_scans={len(self.neonatal.scans)})"
        return repr_str

    def __str__(self) -> str:
        """User-friendly string representation of the Subject object."""
        return f"Subject {self.id} with {len(self.fetal.scans)} fetal scans and {len(self.neonatal.scans)} neonatal scans."