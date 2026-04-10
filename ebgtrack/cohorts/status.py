"""
Cohort status reporting module.

This module provides cohort-level status aggregation.
All actual status checking logic is in core.statusreport.
This module only aggregates results from scan-level status reports.
"""

import os
from typing import Dict, List, Optional, Any, Literal, Union, TYPE_CHECKING, Type
from dataclasses import dataclass, field

from ..core.statusreport import (
    VolumeStatus,
    VolumeInfo,
    ScanStatusReport,
    SubjectStatusReport,
    create_scan_status_report,
    create_subject_status_report,
    check_volume_availability,
    get_available_volume_names,
    STANDARD_VOLUMES,
    _resolve_step_name
)
from ..utils.print_utils import (
    print_error, print_warning, print_success, print_progress, print_file
)

if TYPE_CHECKING:
    from .cohort import Cohort
    from ..core.domain_entities.subject import Subject
    from ..core.pipeline import PipelineStep


@dataclass
class CohortStatusReport:
    """
    Status report for an entire cohort.
    
    This class ONLY aggregates SubjectStatusReports. All actual status checking
    logic is in ScanStatusReport (core.statusreport).
    """
    cohort_name: str
    subject_reports: Dict[str, SubjectStatusReport] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.subject_reports is None:
            self.subject_reports = {}
    
    def get_subject_report(self, subject_id: str) -> Optional[SubjectStatusReport]:
        """Get status report for a specific subject."""
        return self.subject_reports.get(subject_id)
    
    def get_subjects_with_step(self, 
                               step: Union[str, Type['PipelineStep'], 'PipelineStep'], 
                               scan_type: Optional[Literal["fetal", "neonatal"]] = None,
                               require_all_scans: bool = False) -> List[str]:
        """
        Get list of subject IDs that have a specific step complete.
        
        Args:
            step: Step name, class, or instance
            scan_type: Optional filter for scan type
            require_all_scans: If True, subject must have step complete in ALL scans.
                              If False, subject is included if ANY scan has the step.
                              
        Returns:
            List of subject IDs
        """
        step_name = _resolve_step_name(step)
        subjects_with_step = []
        
        for subject_id, report in self.subject_reports.items():
            if require_all_scans:
                # Must have step in all scans
                if report.has_step_in_all_scans(step_name, scan_type):
                    subjects_with_step.append(subject_id)
            else:
                # Just need step in any scan
                if report.has_step_in_any_scan(step_name, scan_type):
                    subjects_with_step.append(subject_id)
        
        return subjects_with_step
    
    def get_subjects_missing_step(self, 
                                  step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                                  scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> List[str]:
        """
        Get list of subject IDs that are missing a specific step.
        
        Args:
            step: Step name, class, or instance
            scan_type: Optional filter for scan type
            
        Returns:
            List of subject IDs missing the step in at least one scan
        """
        step_name = _resolve_step_name(step)
        subjects_missing = []
        
        for subject_id, report in self.subject_reports.items():
            missing_scans = report.get_scans_missing_step(step_name, scan_type)
            if missing_scans:
                subjects_missing.append(subject_id)
        
        return subjects_missing
    
    def get_scans_with_step(self, 
                            step: Union[str, Type['PipelineStep'], 'PipelineStep'], 
                            scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> Dict[str, List[str]]:
        """
        Get scans with a specific step complete across all subjects.
        
        Args:
            step: Step name, class, or instance
            scan_type: Optional filter for scan type
            
        Returns:
            Dictionary mapping subject_id to list of scan IDs with the step complete
        """
        step_name = _resolve_step_name(step)
        result = {}
        
        for subject_id, report in self.subject_reports.items():
            scans_with = report.get_scans_with_step(step_name, scan_type)
            if scans_with:
                result[subject_id] = scans_with
        
        return result
    
    def get_scans_missing_step(self, 
                               step: Union[str, Type['PipelineStep'], 'PipelineStep'], 
                               scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> Dict[str, List[str]]:
        """
        Get scans with a specific step missing across all subjects.
        
        Args:
            step: Step name, class, or instance
            scan_type: Optional filter for scan type
            
        Returns:
            Dictionary mapping subject_id to list of scan IDs with the step missing
        """
        step_name = _resolve_step_name(step)
        result = {}
        
        for subject_id, report in self.subject_reports.items():
            scans_missing = report.get_scans_missing_step(step_name, scan_type)
            if scans_missing:
                result[subject_id] = scans_missing
        
        return result
    
    def get_step_availability_matrix(self, 
                                     steps: Optional[List[Union[str, Type['PipelineStep']]]] = None,
                                     scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> Dict[str, Dict[str, bool]]:
        """
        Get a matrix of step availability across all subjects.
        
        Args:
            steps: List of step names/classes to check. If None, uses all standard steps.
            scan_type: Optional filter for scan type
            
        Returns:
            Nested dict: {subject_id: {step_name: is_available}}
        """
        if steps is None:
            step_names = get_available_volume_names()
        else:
            step_names = [_resolve_step_name(s) for s in steps]
        
        matrix = {}
        for subject_id, report in self.subject_reports.items():
            matrix[subject_id] = {}
            for step_name in step_names:
                has_step = report.has_step_in_any_scan(step_name, scan_type)
                matrix[subject_id][step_name] = has_step
        
        return matrix
    
    def get_step_paths_for_subjects(self, 
                                    step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                                    subject_ids: Optional[List[str]] = None,
                                    scan_type: Optional[Literal["fetal", "neonatal"]] = None,
                                    first_scan_only: bool = True) -> Dict[str, Optional[str]]:
        """
        Get step output paths for multiple subjects.
        
        Args:
            step: Step name, class, or instance
            subject_ids: List of subject IDs. If None, uses all subjects.
            scan_type: Optional filter for scan type
            first_scan_only: If True, returns path from first available scan only.
            
        Returns:
            Dict mapping subject_id to step output path (or None if not found)
        """
        step_name = _resolve_step_name(step)
        
        if subject_ids is None:
            subject_ids = list(self.subject_reports.keys())
        
        paths = {}
        for subject_id in subject_ids:
            report = self.subject_reports.get(subject_id)
            if report is None:
                paths[subject_id] = None
                continue
            
            # Find step output path
            output_path = None
            
            if scan_type is None or scan_type == "fetal":
                for scan_id, scan_report in report.fetal_scans.items():
                    path = scan_report.get_step_path(step_name)
                    if path:
                        output_path = path
                        if first_scan_only:
                            break
            
            if output_path is None and (scan_type is None or scan_type == "neonatal"):
                for scan_id, scan_report in report.neonatal_scans.items():
                    path = scan_report.get_step_path(step_name)
                    if path:
                        output_path = path
                        if first_scan_only:
                            break
            
            paths[subject_id] = output_path
        
        return paths
    
    def summary(self) -> str:
        """Get a human-readable summary of the cohort status."""
        lines = [f"Cohort Status Report: {self.cohort_name}"]
        lines.append(f"Total subjects: {len(self.subject_reports)}")
        lines.append("")
        
        # Step availability summary
        step_names = get_available_volume_names()
        lines.append("Step availability:")
        for step_name in step_names:
            subjects_with = len(self.get_subjects_with_step(step_name))
            total = len(self.subject_reports)
            pct = (subjects_with / total * 100) if total > 0 else 0
            lines.append(f"  {step_name}: {subjects_with}/{total} subjects ({pct:.1f}%)")
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "cohort_name": self.cohort_name,
            "subject_reports": {k: v.to_dict() for k, v in self.subject_reports.items()}
        }


def create_cohort_status_report(cohort: 'Cohort', check_all: bool = True) -> CohortStatusReport:
    """
    Create a status report for an entire cohort.
    
    Args:
        cohort: Cohort object
        check_all: If True, check all standard steps for all subjects.
        
    Returns:
        CohortStatusReport aggregating all subject reports
    """
    print_progress(f"Generating status report for cohort '{cohort.name}'...")
    
    report = CohortStatusReport(cohort_name=cohort.name)
    
    for subject in cohort.subjects:
        print_progress(f"  Checking subject {subject.id}...")
        subject_report = create_subject_status_report(subject, check_all=check_all)
        report.subject_reports[subject.id] = subject_report
    
    print_success(f"Status report generated for {len(report.subject_reports)} subjects")
    return report


def get_cohort_step_availability(cohort: 'Cohort', 
                                  step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                                  scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> Dict[str, bool]:
    """
    Quick check for step availability across all subjects in a cohort.
    
    Args:
        cohort: Cohort object
        step: Step name, class, or instance
        scan_type: Optional filter for scan type
        
    Returns:
        Dictionary mapping subject_id to availability boolean
    """
    availability = {}
    
    for subject in cohort.subjects:
        subject_availability = check_volume_availability(subject, step, scan_type)
        # Subject has step if any scan has it
        availability[subject.id] = any(subject_availability.values())
    
    return availability


def filter_subjects_by_step_availability(cohort: 'Cohort', 
                                         step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                                         must_have: bool = True,
                                         scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> List['Subject']:
    """
    Filter cohort subjects by step availability.
    
    Args:
        cohort: Cohort object
        step: Step name, class, or instance
        must_have: If True, return subjects that have the step.
                   If False, return subjects that don't have the step.
        scan_type: Optional filter for scan type
        
    Returns:
        List of Subject objects matching the criteria
    """
    availability = get_cohort_step_availability(cohort, step, scan_type)
    
    filtered_subjects = []
    for subject in cohort.subjects:
        has_step = availability.get(subject.id, False)
        if must_have and has_step:
            filtered_subjects.append(subject)
        elif not must_have and not has_step:
            filtered_subjects.append(subject)
    
    return filtered_subjects


def print_cohort_status(cohort: 'Cohort', 
                        steps: Optional[List[Union[str, Type['PipelineStep']]]] = None) -> None:
    """
    Print a formatted status report for a cohort.
    
    Args:
        cohort: Cohort object
        steps: Optional list of specific steps to check
    """
    report = create_cohort_status_report(cohort)
    print_progress(report.summary())
    
    if steps:
        print_progress("\nDetailed status for selected steps:")
        for step in steps:
            step_name = _resolve_step_name(step)
            subjects_with = report.get_subjects_with_step(step_name)
            subjects_missing = report.get_subjects_missing_step(step_name)
            
            print_progress(f"\n  {step_name}:")
            if subjects_with:
                print_success(f"    Present: {', '.join(subjects_with)}")
            else:
                print_warning(f"    Present: None")
                
            if subjects_missing:
                print_error(f"    Missing: {', '.join(subjects_missing)}")
            else:
                print_success(f"    Missing: None")


# Backward compatibility aliases
get_cohort_status_report = create_cohort_status_report
get_cohort_volume_availability = get_cohort_step_availability
filter_subjects_by_volume_availability = filter_subjects_by_step_availability
