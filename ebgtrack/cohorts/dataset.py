"""
Dynamic dataset creation and management for cohorts.

This module provides a flexible system for creating datasets from cohorts with various
exporter configurations. Datasets can be persisted as .ebgt.dataset files and managed
through the cohort's dataset registry.
"""

import os
import pickle
import hashlib
import glob
from typing import Dict, List, Optional, Any, Union, Type, Literal
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

from ..utils.exceptions import ValidationError, FileNotFound
from ..utils.print_utils import print_success, print_warning, print_error, print_progress
from ..utils.io import ensure_dir_exists
from ..core.domain_entities.age import AgeUnit, Age
from ..findings.finding import ClinicalFinding
from ..findings.enums import Severity
from ..structures import (
    Hemisphere, CorticalStructure, SubcorticalStructure,
    MorphologicalFeature, structure_from_string
)

# Import filters for use in dataset building
from .filters import has_finding, has_step

# Type checking imports
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .cohort import Cohort
    from ..core.pipeline import PipelineStep


@dataclass
class FindingExporter:
    """
    Exporter for clinical findings with configurable attributes.
    
    Attributes:
        finding_identifier: Identifier of the finding to export (e.g., "Ventriculomegaly")
        presence: Include presence column (0/1)
        severity: Include severity column
        severity_missing: Value to use in severity column when finding is absent (default: empty string)
        additional_attributes: List of additional attribute names to export
    """
    finding_identifier: str
    presence: bool = True
    severity: bool = False
    severity_missing: Any = ""
    additional_attributes: List[str] = field(default_factory=list)
    
    def validate(self):
        """Validate the configuration."""
        if not self.finding_identifier:
            raise ValidationError("finding_identifier cannot be empty")


@dataclass
class StepOutputExporter:
    """
    Exporter for pipeline step outputs.
    
    Attributes:
        pipeline_step: The PipelineStep class to export outputs from
        tidy: If True, create one row per image file (repeating scan metadata)
        file_pattern: Pattern to match files (default: "*.nii.gz")
        max_files: Maximum number of files per scan (None = all)
    """
    pipeline_step: Type['PipelineStep']
    tidy: bool = True
    file_pattern: str = "*.nii.gz"
    max_files: Optional[int] = None
    
    def validate(self):
        """Validate the configuration."""
        if not hasattr(self.pipeline_step, 'STEP_NAME'):
            raise ValidationError("pipeline_step must have a STEP_NAME attribute")


@dataclass
class AgeExporter:
    """
    Exporter for age information with multiple unit support.
    
    When multiple units are specified (e.g., "months" and "days" for an age of 140 days),
    the exporter will create separate columns with decomposed values (months=4, days=20).
    
    Attributes:
        units: List of age units to export ("years", "months", "weeks", "days")
    """
    units: List[str] = field(default_factory=lambda: ["weeks"])
    
    def validate(self):
        """Validate the configuration."""
        valid_units = ["years", "months", "weeks", "days"]
        for unit in self.units:
            if unit not in valid_units:
                raise ValidationError(f"Invalid age unit: {unit}. Must be one of {valid_units}")
    
    def get_age_units(self) -> List[AgeUnit]:
        """Convert string units to AgeUnit enums."""
        unit_map = {
            "years": AgeUnit.YEARS,
            "months": AgeUnit.MONTHS,
            "weeks": AgeUnit.WEEKS,
            "days": AgeUnit.DAYS
        }
        return [unit_map[u] for u in self.units]


@dataclass
class FeaturesExporter:
    """
    Exporter for morphological features from cortical and subcortical analysis.

    A FeaturesExporter must target a single structure. Pass one FeaturesExporter per
    structure to the dataset builder.

    By default, the selected features are exported as a single concatenated vector
    (stored in a single DataFrame cell) for each scan.

    Aggregation is optional and, when provided, can compute multiple metrics.

    Attributes:
        structure: Single structure enum (CorticalStructure or SubcorticalStructure)
        hemispheres: List of Hemisphere enums to include
        features: List of MorphologicalFeature enums to export
        aggregation: Optional aggregation metric(s) ("mean", "std", "median", "min", "max", "count")
    """
    structure: Union[CorticalStructure, SubcorticalStructure]
    hemispheres: List[Hemisphere] = field(default_factory=list)
    features: List[MorphologicalFeature] = field(default_factory=list)
    aggregation: Optional[Union[str, List[str]]] = None
    
    def validate(self):
        """Validate the configuration."""
        if not self.features:
            raise ValidationError("At least one feature must be specified")
        if not self.hemispheres:
            raise ValidationError("At least one hemisphere must be specified")

        if self.aggregation is None:
            return

        valid_agg = ["mean", "std", "median", "min", "max", "count"]
        metrics = [self.aggregation] if isinstance(self.aggregation, str) else list(self.aggregation)
        for metric in metrics:
            if metric not in valid_agg:
                raise ValidationError(f"Invalid aggregation: {metric}. Must be one of {valid_agg}")


class DatasetBuilder:
    """
    Builds datasets from cohorts using various exporter configurations.
    """
    
    def __init__(self, cohort: 'Cohort'):
        """Initialize the dataset builder with a cohort."""
        self.cohort = cohort
    
    def build_dataset(
        self,
        include_findings: Optional[List[FindingExporter]] = None,
        include_steps: Optional[List[StepOutputExporter]] = None,
        include_age: Optional[AgeExporter] = None,
        include_features: Optional[Union[FeaturesExporter, List[FeaturesExporter]]] = None
    ) -> pd.DataFrame:
        """
        Build a dataset from the cohort using the specified exporters.
        
        Args:
            include_findings: List of FindingExporter configurations
            include_steps: List of StepOutputExporter configurations
            include_age: AgeExporter configuration
            include_features: FeaturesExporter configuration or list of FeaturesExporter
            
                        include_features: FeaturesExporter configuration or list of FeaturesExporter
        
                Notes on feature exporting:
                - Pass one FeaturesExporter per structure (as a list)
                - By default, selected features are exported as a single concatenated vector
                    per structure (stored in a single DataFrame cell)
                - If aggregation is provided, one column per (hemisphere, feature, metric)
                    is generated and can include multiple metrics
            DataFrame with the exported data
        """
        # Validate all configurations
        if include_findings:
            for exp in include_findings:
                exp.validate()
        if include_steps:
            for exp in include_steps:
                exp.validate()
        if include_age:
            include_age.validate()
        if include_features:
            feature_exporters = include_features if isinstance(include_features, list) else [include_features]
            for exp in feature_exporters:
                exp.validate()
        
        # Start with base scan-level data
        data_rows = []
        
        # Collect all scans from all subjects
        for subject in self.cohort.subjects:
            # Process fetal scans
            for scan_id, scan in subject.fetal.scans.items():
                row = {
                    'subject_id': subject.id,
                    'scan_id': scan_id,
                    'scan_type': 'fetal',
                    'modality': getattr(scan, 'modality', '')
                }
                data_rows.append(row)
            
            # Process neonatal scans
            for scan_id, scan in subject.neonatal.scans.items():
                row = {
                    'subject_id': subject.id,
                    'scan_id': scan_id,
                    'scan_type': 'neonatal',
                    'modality': getattr(scan, 'modality', '')
                }
                data_rows.append(row)
        
        if not data_rows:
            return pd.DataFrame()
        
        df = pd.DataFrame(data_rows)
        
        # Add age columns if requested
        if include_age:
            df = self._add_age_columns(df, include_age)
        
        # Add finding columns if requested
        if include_findings:
            df = self._add_finding_columns(df, include_findings)
        
        # Add step output columns if requested
        if include_steps:
            for step_exp in include_steps:
                df = self._add_step_columns(df, step_exp)
        
        # Add feature columns if requested
        if include_features:
            df = self._add_feature_columns(df, include_features)
        
        return df
    
    def _add_age_columns(self, df: pd.DataFrame, age_exp: AgeExporter) -> pd.DataFrame:
        """Add age columns to the dataframe."""
        age_units = age_exp.get_age_units()
        
        # Track if we have both weeks and days for special handling
        has_weeks_and_days = AgeUnit.WEEKS in age_units and AgeUnit.DAYS in age_units
        has_years_and_days = AgeUnit.YEARS in age_units and AgeUnit.DAYS in age_units
        
        for idx, row in df.iterrows():
            subject = self.cohort.get_subject(row['subject_id'])
            if not subject:
                continue
            
            scan_manager = subject.fetal if row['scan_type'] == 'fetal' else subject.neonatal
            scan = scan_manager.scans.get(row['scan_id'])
            if not scan:
                continue
            
            # Get age object for this scan
            age_obj = self._get_age_from_scan(scan, row['scan_type'] == 'fetal', subject)
            if not age_obj:
                continue
            
            # Extract values for each requested unit
            for unit in age_units:
                if unit == AgeUnit.WEEKS:
                    if has_weeks_and_days:
                        # Return integer weeks only
                        weeks, _ = age_obj.weeks_days
                        df.at[idx, 'gestational_age_weeks' if row['scan_type'] == 'fetal' else 'postnatal_age_weeks'] = weeks
                    else:
                        # Return decimal weeks
                        df.at[idx, 'gestational_age_weeks' if row['scan_type'] == 'fetal' else 'postnatal_age_weeks'] = round(age_obj.weeks, 2)
                
                elif unit == AgeUnit.DAYS:
                    if has_weeks_and_days:
                        # Return remaining days after weeks
                        _, days = age_obj.weeks_days
                        df.at[idx, 'gestational_age_days' if row['scan_type'] == 'fetal' else 'postnatal_age_days'] = days
                    elif has_years_and_days:
                        # Return remaining days after years
                        # Note: Using 365 days/year as approximation for brain age calculations
                        years_int = age_obj.years_int
                        total_days = age_obj.days_int
                        remaining_days = total_days - (years_int * 365)
                        df.at[idx, 'gestational_age_days' if row['scan_type'] == 'fetal' else 'postnatal_age_days'] = remaining_days
                    else:
                        # Return total days
                        df.at[idx, 'gestational_age_days' if row['scan_type'] == 'fetal' else 'postnatal_age_days'] = age_obj.days_int
                
                elif unit == AgeUnit.MONTHS:
                    if AgeUnit.DAYS in age_units:
                        # Return integer months
                        months_int = int(age_obj.months)
                        df.at[idx, 'gestational_age_months' if row['scan_type'] == 'fetal' else 'postnatal_age_months'] = months_int
                    else:
                        # Return decimal months
                        df.at[idx, 'gestational_age_months' if row['scan_type'] == 'fetal' else 'postnatal_age_months'] = round(age_obj.months, 2)
                
                elif unit == AgeUnit.YEARS:
                    if has_years_and_days:
                        # Return integer years
                        df.at[idx, 'gestational_age_years' if row['scan_type'] == 'fetal' else 'postnatal_age_years'] = age_obj.years_int
                    else:
                        # Return decimal years
                        df.at[idx, 'gestational_age_years' if row['scan_type'] == 'fetal' else 'postnatal_age_years'] = round(age_obj.years, 2)
            
            # Add GA at birth for subject (not per scan)
            if hasattr(subject, 'ga_at_birth') and subject.ga_at_birth is not None:
                ga_at_birth_obj = self._create_age_from_value(subject.ga_at_birth)
                for unit in age_units:
                    if unit == AgeUnit.WEEKS:
                        if has_weeks_and_days:
                            weeks, _ = ga_at_birth_obj.weeks_days
                            df.at[idx, 'ga_at_birth_weeks'] = weeks
                        else:
                            df.at[idx, 'ga_at_birth_weeks'] = round(ga_at_birth_obj.weeks, 2)
                    elif unit == AgeUnit.DAYS:
                        if has_weeks_and_days:
                            _, days = ga_at_birth_obj.weeks_days
                            df.at[idx, 'ga_at_birth_days'] = days
                        else:
                            df.at[idx, 'ga_at_birth_days'] = ga_at_birth_obj.days_int
        
        return df
    
    def _get_age_from_scan(self, scan, is_fetal: bool, subject) -> Optional[Age]:
        """Extract Age object from a scan."""
        # Try to get existing Age object
        if hasattr(scan, 'age') and isinstance(scan.age, Age):
            return scan.age
        
        # Try to create from available properties
        if is_fetal:
            if hasattr(scan, 'gestational_age'):
                if isinstance(scan.gestational_age, Age):
                    return scan.gestational_age
                elif isinstance(scan.gestational_age, (int, float)):
                    return Age(weeks=int(scan.gestational_age))
        else:
            if hasattr(scan, 'postnatal_age') and scan.postnatal_age is not None:
                ga_at_birth = getattr(subject, 'ga_at_birth', None)
                if isinstance(scan.postnatal_age, Age):
                    return scan.postnatal_age
                elif isinstance(scan.postnatal_age, (int, float)) and ga_at_birth:
                    return Age.from_postnatal_age(weeks=int(scan.postnatal_age), ga_at_birth_weeks=ga_at_birth)
        
        return None
    
    def _create_age_from_value(self, value) -> Age:
        """Create Age object from various value types."""
        if isinstance(value, Age):
            return value
        elif isinstance(value, (int, float)):
            return Age(weeks=int(value))
        else:
            return Age(weeks=value)
    
    def _add_finding_columns(self, df: pd.DataFrame, finding_exporters: List[FindingExporter]) -> pd.DataFrame:
        """Add finding columns to the dataframe using cohort.where()."""
        # Build a map of subject -> findings
        subject_findings = {}
        for subject in self.cohort.subjects:
            subject_findings[subject.id] = {}
            if hasattr(subject, 'get_findings'):
                for finding in subject.get_findings():
                    subject_findings[subject.id][finding.identifier] = finding
        
        # Add columns for each finding exporter
        for finding_exp in finding_exporters:
            finding_id = finding_exp.finding_identifier
            
            # Use where() to filter subjects with this finding
            filtered_cohort = self.cohort.where(has_finding(finding_id), scan_level_filter=False, warn_on_features=False)
            subjects_with_finding = set(filtered_cohort.get_subject_ids())
            
            # Add presence column
            if finding_exp.presence:
                col_name = f"has_{finding_id}"
                df[col_name] = df['subject_id'].apply(lambda sid: 1 if sid in subjects_with_finding else 0)
            
            # Add severity column
            if finding_exp.severity:
                col_name = f"{finding_id}_severity"
                df[col_name] = df['subject_id'].apply(
                    lambda sid: self._get_finding_severity(
                        subject_findings.get(sid, {}), 
                        finding_id,
                        finding_exp.severity_missing
                    )
                )
            
            # Add additional attributes
            for attr_name in finding_exp.additional_attributes:
                col_name = f"{finding_id}_{attr_name}"
                df[col_name] = df['subject_id'].apply(
                    lambda sid: self._get_finding_attribute(subject_findings.get(sid, {}), finding_id, attr_name)
                )
        
        return df
    
    def _get_finding_severity(self, subject_findings: Dict, finding_id: str, missing_value: Any = "") -> Any:
        """Get severity value for a finding.
        
        Args:
            subject_findings: Dictionary of findings for a subject
            finding_id: Identifier of the finding
            missing_value: Value to return when finding is absent
            
        Returns:
            Severity value or missing_value if finding is absent
        """
        if finding_id not in subject_findings:
            return missing_value
        finding = subject_findings[finding_id]
        if hasattr(finding, 'severity'):
            severity = finding.severity
            if hasattr(severity, 'level'):
                return severity.level
            return str(severity)
        return missing_value
    
    def _get_finding_attribute(self, subject_findings: Dict, finding_id: str, attr_name: str) -> Any:
        """Get a specific attribute value from a finding."""
        if finding_id not in subject_findings:
            return ""
        finding = subject_findings[finding_id]
        if hasattr(finding, attr_name):
            value = getattr(finding, attr_name)
            # If value has a 'level' property (enum), use it
            if hasattr(value, 'level'):
                return value.level
            # If value has a 'value' property (enum), use it
            if hasattr(value, 'value'):
                return value.value
            return value
        return ""
    
    def _add_step_columns(self, df: pd.DataFrame, step_exp: StepOutputExporter) -> pd.DataFrame:
        """Add pipeline step output columns to the dataframe."""
        # Use where() to filter subjects with this step completed
        filtered_cohort = self.cohort.where(has_step(step_exp.pipeline_step.STEP_NAME), warn_on_features=False)

        col_name = step_exp.pipeline_step.STEP_NAME
        if col_name not in df.columns:
            df[col_name] = ""
        
        def _resolve_output_dir(scan: Any, step_name: str) -> Optional[str]:
            """Resolve a step output directory for a scan.

            Prefer the scan's own directory mappings (they include scan_id),
            falling back to base_dir join only if needed.
            """
            try:
                step_dir = getattr(scan, "dirs", {}).get(step_name)
                if step_dir:
                    return step_dir
            except Exception:
                pass

            try:
                step_dir = getattr(scan, "preprocessing_dirs", {}).get(step_name)
                if step_dir:
                    return step_dir
            except Exception:
                pass

            # Last-resort fallback (older registries / custom scan layouts)
            try:
                scan_id = getattr(scan, "scan_id", None)
                base_dir = getattr(scan, "base_dir", None)
                if base_dir and scan_id:
                    return os.path.join(base_dir, scan_id, step_name)
            except Exception:
                pass
            return None

        if step_exp.tidy:
            # Tidy mode: one row per file, repeating all other columns
            new_rows = []
            for idx, row in df.iterrows():
                subject = self.cohort.get_subject(row['subject_id'])
                if not subject:
                    continue
                
                # Check if this subject has the step
                if subject.id not in filtered_cohort.get_subject_ids():
                    continue
                
                scan_manager = subject.fetal if row['scan_type'] == 'fetal' else subject.neonatal
                scan = scan_manager.scans.get(row['scan_id'])
                if not scan:
                    continue
                
                output_dir = _resolve_output_dir(scan, step_exp.pipeline_step.STEP_NAME)
                if not output_dir or not os.path.exists(output_dir):
                    continue
                
                # Find matching files
                files = glob.glob(os.path.join(output_dir, step_exp.file_pattern))
                if step_exp.max_files:
                    files = files[:step_exp.max_files]
                
                # Create one row per file
                for file_path in files:
                    new_row = row.to_dict()
                    new_row[col_name] = file_path
                    new_rows.append(new_row)
            
            if new_rows:
                # Ensure a clean, unique index (required for scalar .at assignments later)
                df = pd.DataFrame(new_rows).reset_index(drop=True)
        else:
            # Non-tidy mode: one column with semicolon-separated paths
            for idx, row in df.iterrows():
                subject = self.cohort.get_subject(row['subject_id'])
                if not subject:
                    continue
                
                # Check if this subject has the step
                if subject.id not in filtered_cohort.get_subject_ids():
                    continue
                
                scan_manager = subject.fetal if row['scan_type'] == 'fetal' else subject.neonatal
                scan = scan_manager.scans.get(row['scan_id'])
                if not scan:
                    continue
                
                output_dir = _resolve_output_dir(scan, step_exp.pipeline_step.STEP_NAME)
                if not output_dir or not os.path.exists(output_dir):
                    continue
                
                # Find matching files
                files = glob.glob(os.path.join(output_dir, step_exp.file_pattern))
                if step_exp.max_files:
                    files = files[:step_exp.max_files]
                
                if files:
                    df.at[idx, col_name] = ";".join(files)
        
        return df
    
    def _add_feature_columns(
        self,
        df: pd.DataFrame,
        features_exp: Union[FeaturesExporter, List[FeaturesExporter]]
    ) -> pd.DataFrame:
        """Add morphological feature columns to the dataframe."""
        if not self.cohort.has_features():
            print_warning("Cohort has no enrolled features. Skipping feature export.")
            return df
        
        feature_data = self.cohort.features.data

        feature_exporters = features_exp if isinstance(features_exp, list) else [features_exp]

        def _ensure_object_column(target_df: pd.DataFrame, col_name: str) -> None:
            """Ensure a column exists with object dtype for array-in-cell storage.

            This is intentionally lazy: callers should only create the column when
            there is at least one value to write, to avoid creating all-None columns.
            """
            if col_name not in target_df.columns:
                target_df[col_name] = pd.Series([None] * len(target_df), index=target_df.index, dtype=object)

        def _feature_key_in_container(feature: MorphologicalFeature, hemisphere_key: str) -> str:
            # Subcortical asymmetry is stored under 'asymmetry_index' in the container hierarchy.
            if feature == MorphologicalFeature.ASYMMETRY and hemisphere_key == "bilateral":
                return "asymmetry_index"
            return feature.value

        # Feature export is scan-aligned using scan_age (normalized) when possible.
        for exp in feature_exporters:
            structure = exp.structure

            requested_feature_keys: List[str] = []
            for f in exp.features:
                if f == MorphologicalFeature.ASYMMETRY:
                    requested_feature_keys.append("asymmetry_index")
                else:
                    requested_feature_keys.append(f.value)

            # Filter available data for this structure and requested features
            structure_data = feature_data[
                (feature_data['structure'] == structure.value) &
                (feature_data['feature'].isin(requested_feature_keys))
            ]

            if structure_data.empty:
                print_warning(
                    f"No feature data found for structure '{structure.value}' with the requested features."
                )
                continue

            # Warn about missing hemisphere/feature combos (and ignore them)
            available_pairs = set(zip(structure_data['hemisphere'].astype(str), structure_data['feature'].astype(str)))
            requested_pairs = set(
                (h.lowercase, _feature_key_in_container(f, h.lowercase)) for h in exp.hemispheres for f in exp.features
            )
            missing_pairs = requested_pairs - available_pairs
            if missing_pairs:
                missing_preview = ", ".join([f"({h},{ft})" for h, ft in list(missing_pairs)[:6]])
                print_warning(
                    f"Some requested feature combinations do not exist for '{structure.value}' and will be ignored: "
                    f"{missing_preview}{'...' if len(missing_pairs) > 6 else ''}"
                )

            # Special-case friendly warning for bilateral selection on mono-lateral cortical meshes
            requested_hemis = {h.lowercase for h in exp.hemispheres}
            available_hemis = set(structure_data['hemisphere'].astype(str).unique().tolist())
            ignored_hemis = requested_hemis - available_hemis
            if ignored_hemis:
                ignored_preview = ", ".join(sorted(list(ignored_hemis)))
                print_warning(
                    f"Requested hemisphere(s) {ignored_preview} are not available for '{structure.value}' "
                    f"and will be ignored."
                )

            metrics: List[str] = []
            if exp.aggregation is not None:
                metrics = [exp.aggregation] if isinstance(exp.aggregation, str) else list(exp.aggregation)

            # Always export vectors: one cell per struct_hemi_feature
            for hemisphere in exp.hemispheres:
                for feature in exp.features:
                    hemi_key = hemisphere.lowercase
                    base_col = f"{structure.value}_{hemi_key}_{feature.value}"

                    feature_key = _feature_key_in_container(feature, hemi_key)

                    filtered = structure_data[
                        (structure_data['hemisphere'] == hemi_key) &
                        (structure_data['feature'] == feature_key)
                    ]
                    if filtered.empty:
                        continue

                    for idx, row in df.iterrows():
                        subject = self.cohort.get_subject(row['subject_id'])
                        if not subject:
                            continue

                        scan_manager = subject.fetal if row['scan_type'] == 'fetal' else subject.neonatal
                        scan = scan_manager.scans.get(row['scan_id'])
                        if not scan:
                            continue

                        scan_type = row['scan_type']

                        # Determine normalized scan age (as stored in the features container)
                        target_scan_age = None
                        if scan_type == 'fetal':
                            target_scan_age = getattr(scan, 'gestational_age', None)
                        else:
                            ga_at_birth = getattr(subject, 'ga_at_birth', None)
                            postnatal_age = getattr(scan, 'postnatal_age', None)
                            if ga_at_birth is not None and postnatal_age is not None:
                                target_scan_age = ga_at_birth + postnatal_age

                        scan_data = filtered[
                            (filtered['subject_id'] == row['subject_id']) &
                            (filtered['scan_type'] == scan_type)
                        ]
                        if target_scan_age is not None and 'scan_age' in scan_data.columns:
                            try:
                                scan_data = scan_data[np.isclose(scan_data['scan_age'].astype(float), float(target_scan_age))]
                            except Exception:
                                pass

                        if scan_data.empty:
                            continue

                        values_list = scan_data['values'].tolist()
                        valid_values: List[np.ndarray] = []
                        for v in values_list:
                            if isinstance(v, np.ndarray) and len(v) > 0:
                                valid_values.append(v)
                            elif isinstance(v, list) and len(v) > 0:
                                valid_values.append(np.array(v))
                            elif v is not None and v == v:
                                valid_values.append(np.array([v]))

                        if not valid_values:
                            continue

                        vector = np.concatenate([vv.astype(float, copy=False) for vv in valid_values])

                        # Only create columns when we have something to store
                        _ensure_object_column(df, base_col)
                        df.at[idx, base_col] = vector

                        # Optional extra aggregation columns
                        if metrics:
                            for metric in metrics:
                                col_name = f"{base_col}_{metric}"
                                if metric == "mean":
                                    df.at[idx, col_name] = float(np.mean(vector))
                                elif metric == "std":
                                    df.at[idx, col_name] = float(np.std(vector))
                                elif metric == "median":
                                    df.at[idx, col_name] = float(np.median(vector))
                                elif metric == "min":
                                    df.at[idx, col_name] = float(np.min(vector))
                                elif metric == "max":
                                    df.at[idx, col_name] = float(np.max(vector))
                                elif metric == "count":
                                    df.at[idx, col_name] = int(len(vector))
        
        return df


@dataclass
class DatasetMetadata:
    """Metadata for a saved dataset."""
    name: str
    creation_date: str
    cohort_name: str
    num_rows: int
    num_columns: int
    columns: List[str]
    hash: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'name': self.name,
            'creation_date': self.creation_date,
            'cohort_name': self.cohort_name,
            'num_rows': self.num_rows,
            'num_columns': self.num_columns,
            'columns': self.columns,
            'hash': self.hash
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DatasetMetadata':
        """Create from dictionary."""
        return cls(**data)


def save_dataset(
    df: pd.DataFrame,
    cohort: 'Cohort',
    dataset_name: Optional[str] = None,
    storage_dir: Optional[str] = None
) -> str:
    """
    Save a dataset as a .ebgt.dataset file.
    
    Args:
        df: DataFrame to save
        cohort: Cohort the dataset belongs to
        dataset_name: Name for the dataset (auto-generated if not provided)
        storage_dir: Directory to save the dataset (defaults to cohort's storage_dir)
        
    Returns:
        Path to the saved dataset file
    """
    if df.empty:
        raise ValidationError("Cannot save empty dataset")
    
    # Determine storage directory
    if storage_dir is None:
        if cohort.storage_dir is None:
            raise ValidationError("Cohort has no storage_dir. Save the cohort first or provide storage_dir.")
        storage_dir = cohort.storage_dir
    
    # Generate dataset name if not provided
    if dataset_name is None:
        # Create hash from dataframe columns and shape
        # Note: MD5 used here for non-cryptographic ID generation only
        hash_input = f"{df.shape}_{','.join(df.columns)}"
        dataset_hash = hashlib.md5(hash_input.encode()).hexdigest()[:8]
        dataset_name = f"dataset_{dataset_hash}"
    
    # Create datasets directory
    datasets_dir = os.path.join(storage_dir, cohort.name, "datasets")
    ensure_dir_exists(datasets_dir)
    
    # Create dataset file path
    dataset_file = os.path.join(datasets_dir, f"{dataset_name}.ebgt.dataset")
    
    # Create metadata
    # Note: MD5 used here for non-cryptographic ID generation only
    hash_input = f"{df.shape}_{','.join(df.columns)}_{datetime.now().isoformat()}"
    dataset_hash = hashlib.md5(hash_input.encode()).hexdigest()[:8]
    
    metadata = DatasetMetadata(
        name=dataset_name,
        creation_date=datetime.now().isoformat(),
        cohort_name=cohort.name,
        num_rows=len(df),
        num_columns=len(df.columns),
        columns=df.columns.tolist(),
        hash=dataset_hash
    )
    
    # Save dataset and metadata
    dataset_data = {
        'metadata': metadata.to_dict(),
        'dataframe': df
    }
    
    with open(dataset_file, 'wb') as f:
        pickle.dump(dataset_data, f)
    
    print_success(f"Saved dataset '{dataset_name}' to {dataset_file}")
    return dataset_file


def load_dataset(
    dataset_name: str,
    cohort: 'Cohort'
) -> pd.DataFrame:
    """
    Load a dataset from a .ebgt.dataset file.
    
    Args:
        dataset_name: Name of the dataset to load
        cohort: Cohort the dataset belongs to
        
    Returns:
        Loaded DataFrame
    """
    if cohort.storage_dir is None:
        raise ValidationError("Cohort has no storage_dir. Cannot load dataset.")
    
    datasets_dir = os.path.join(cohort.storage_dir, cohort.name, "datasets")
    dataset_file = os.path.join(datasets_dir, f"{dataset_name}.ebgt.dataset")
    
    if not os.path.exists(dataset_file):
        raise FileNotFound(dataset_file, {"message": f"Dataset '{dataset_name}' not found"})
    
    try:
        with open(dataset_file, 'rb') as f:
            dataset_data = pickle.load(f)
        
        df = dataset_data['dataframe']
        metadata = DatasetMetadata.from_dict(dataset_data['metadata'])
        
        # Validate dataset against current cohort
        if 'subject_id' in df.columns:
            dataset_subjects = set(df['subject_id'].unique())
            cohort_subjects = set(cohort.get_subject_ids())
            
            missing_subjects = dataset_subjects - cohort_subjects
            if missing_subjects:
                print_warning(
                    f"Dataset contains {len(missing_subjects)} subjects not in current cohort: "
                    f"{', '.join(list(missing_subjects)[:5])}{'...' if len(missing_subjects) > 5 else ''}"
                )
        
        print_success(f"Loaded dataset '{dataset_name}' ({metadata.num_rows} rows, {metadata.num_columns} columns)")
        return df
    
    except Exception as e:
        print_error(f"Error loading dataset '{dataset_name}': {str(e)}")
        raise


def list_datasets(cohort: 'Cohort') -> List[str]:
    """
    List all datasets for a cohort.
    
    Args:
        cohort: Cohort to list datasets for
        
    Returns:
        List of dataset names
    """
    if cohort.storage_dir is None:
        return []
    
    datasets_dir = os.path.join(cohort.storage_dir, cohort.name, "datasets")
    if not os.path.exists(datasets_dir):
        return []
    
    datasets = []
    for file in os.listdir(datasets_dir):
        if file.endswith('.ebgt.dataset'):
            datasets.append(file[:-13])  # Remove .ebgt.dataset extension
    
    return sorted(datasets)
