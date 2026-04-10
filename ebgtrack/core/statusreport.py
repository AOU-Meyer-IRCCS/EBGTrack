"""
Status Report module for tracking pipeline progress and volume availability.

This module provides the core status checking functionality at the SCAN level.
All status checking logic is centralized here. Higher-level entities (Subject, Cohort)
should aggregate results from scan-level status reports.

Refactored Architecture:
- ScanStatusReport: The single source of truth for all status checking
- Uses PipelineStep classes with InputRequirement/OutputRequirement for validation
- SubjectStatusReport and CohortStatusReport only aggregate scan reports
"""

import os
import glob
from pathlib import Path
from typing import Dict, List, Optional, Any, Literal, Union, TYPE_CHECKING, Type
from dataclasses import dataclass, field
from enum import Enum
from ..utils.exceptions import ValidationError

from .pipeline.pipeline_steps import InputSequencesStep
from ..utils.print_utils import (
    print_error, print_warning, print_success, print_progress, print_file
)

if TYPE_CHECKING:
    from .domain_entities.subject import Subject
    from .domain_entities import Scan, ScanSet
    from .pipeline import PipelineStep


class VolumeStatus(Enum):
    """Status of a volume/output file."""
    PRESENT = "present"
    MISSING = "missing"
    PARTIAL = "partial"  # Some expected files present, some missing


def format_size(size_bytes: int) -> str:
    """Format file size in human readable format."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


@dataclass
class VolumeInfo:
    """Information about a specific volume/output."""
    name: str
    folder: str
    patterns: List[str]
    description: str = ""
    found_files: List[str] = field(default_factory=list)
    file_sizes: Dict[str, str] = field(default_factory=dict)
    status: VolumeStatus = VolumeStatus.MISSING
    
    def __post_init__(self):
        if self.found_files is None:
            self.found_files = []
        if self.file_sizes is None:
            self.file_sizes = {}
    
    def check(self, base_dir: str) -> 'VolumeInfo':
        """Check if the volume exists in the given base directory."""
        folder_path = os.path.join(base_dir, self.folder)
        self.found_files = []
        self.file_sizes = {}
        
        if not os.path.exists(folder_path):
            self.status = VolumeStatus.MISSING
            return self
        
        # Search for files matching patterns
        found_patterns = 0
        for pattern in self.patterns:
            if "**" in pattern:
                pattern_path = os.path.join(folder_path, pattern)
                matches = glob.glob(pattern_path, recursive=True)
            else:
                pattern_path = os.path.join(folder_path, pattern)
                matches = glob.glob(pattern_path)
            
            if matches:
                found_patterns += 1
                self.found_files.extend(matches)
                for match in matches:
                    try:
                        size = os.path.getsize(match)
                        self.file_sizes[os.path.basename(match)] = format_size(size)
                    except OSError:
                        self.file_sizes[os.path.basename(match)] = "Unknown"
        
        if len(self.found_files) == 0:
            self.status = VolumeStatus.MISSING
        elif found_patterns < len(self.patterns):
            self.status = VolumeStatus.PARTIAL
        else:
            self.status = VolumeStatus.PRESENT
            
        return self
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "folder": self.folder,
            "patterns": self.patterns,
            "description": self.description,
            "status": self.status.value,
            "found_files": self.found_files,
            "file_sizes": self.file_sizes
        }


# Import step classes to use their STEP_NAME constants
from .pipeline.pipeline_steps import (
    SRRStep, BrainMaskExtractionStep, BrainVolumeExtractionStep,
    SegmentationStep, StructuresDivisionStep, SurfaceExtractionStep,
    CorticalFeaturesStep, SubcorticalFeaturesStep
)

# Define standard volumes/outputs for each pipeline step
# These map to STEP_NAME attributes of PipelineStep classes
STANDARD_VOLUMES: Dict[str, VolumeInfo] = {
    InputSequencesStep.STEP_NAME: VolumeInfo(
        name=InputSequencesStep.STEP_NAME,
        folder=InputSequencesStep.STEP_NAME,
        patterns=["*.nii.gz"],
        description="Original input sequences"
    ),
    BrainMaskExtractionStep.STEP_NAME: VolumeInfo(
        name=BrainMaskExtractionStep.STEP_NAME,
        folder=BrainMaskExtractionStep.STEP_NAME,
        patterns=["*_mask.nii.gz"],
        description="Brain mask extraction outputs"
    ),
    BrainVolumeExtractionStep.STEP_NAME: VolumeInfo(
        name=BrainVolumeExtractionStep.STEP_NAME,
        folder=BrainVolumeExtractionStep.STEP_NAME,
        patterns=["*_brain.nii.gz"],
        description="Brain volume extraction outputs"
    ),
    SRRStep.STEP_NAME: VolumeInfo(
        name=SRRStep.STEP_NAME,
        folder=SRRStep.STEP_NAME,
        patterns=["*.nii.gz"],
        description="Super-resolution reconstruction output"
    ),
    SegmentationStep.STEP_NAME: VolumeInfo(
        name=SegmentationStep.STEP_NAME,
        folder=SegmentationStep.STEP_NAME,
        patterns=["segmentation.nii.gz", "hemispheric.nii.gz", "parcellation.nii.gz"],
        description="Brain segmentation output"
    ),
    StructuresDivisionStep.STEP_NAME: VolumeInfo(
        name=StructuresDivisionStep.STEP_NAME,
        folder=StructuresDivisionStep.STEP_NAME,
        patterns=["pial_L.nii.gz", "pial_R.nii.gz"],
        description="Structure division outputs"
    ),
    SurfaceExtractionStep.STEP_NAME: VolumeInfo(
        name=SurfaceExtractionStep.STEP_NAME,
        folder=SurfaceExtractionStep.STEP_NAME,
        patterns=["pial_L.vtk", "pial_R.vtk"],
        description="Surface extraction outputs"
    ),
    CorticalFeaturesStep.STEP_NAME: VolumeInfo(
        name=CorticalFeaturesStep.STEP_NAME,
        folder=CorticalFeaturesStep.STEP_NAME,
        patterns=["pial_L.vtk", "pial_R.vtk", "white_L.vtk", "white_R.vtk", "cortical_features_stats.json"],
        description="Cortical feature extraction outputs"
    ),
    SubcorticalFeaturesStep.STEP_NAME: VolumeInfo(
        name=SubcorticalFeaturesStep.STEP_NAME,
        folder=SubcorticalFeaturesStep.STEP_NAME,
        patterns=["subcortical_features.json"],
        description="Subcortical feature extraction outputs"
    ),
    # Preprocessing outputs
    "bias_field_correction": VolumeInfo(
        name="bias_field_correction",
        folder="bias_field_correction",
        patterns=["*.nii.gz"],
        description="Bias field corrected images"
    ),
    "fetal_brain_mask": VolumeInfo(
        name="fetal_brain_mask",
        folder="fetal_brain_mask",
        patterns=["*.nii.gz"],
        description="Fetal brain masks"
    ),
    "fetal_cropping": VolumeInfo(
        name="fetal_cropping",
        folder="fetal_cropping",
        patterns=["*.nii.gz"],
        description="Cropped fetal brain images"
    ),
}


def get_available_volume_names() -> List[str]:
    """Get list of all available standard volume names."""
    return list(STANDARD_VOLUMES.keys())


def _resolve_step_name(key: Union[str, Type['PipelineStep'], 'PipelineStep']) -> str:
    """
    Resolve a key (string or PipelineStep class/instance) to a volume name.
    
    Args:
        key: String name, PipelineStep class, or PipelineStep instance
        
    Returns:
        String name of the step/volume
    """
    if isinstance(key, str):
        return key
    
    # Import here to avoid circular imports
    from .pipeline import PipelineStep
    
    # Handle PipelineStep class
    if isinstance(key, type) and issubclass(key, PipelineStep):
        if hasattr(key, "STEP_NAME"):
            return key.STEP_NAME
        return key.__name__
    
    # Handle PipelineStep instance
    if isinstance(key, PipelineStep):
        if hasattr(key, "STEP_NAME"):
            return key.STEP_NAME
        return key.name
    
    raise ValidationError(f"Cannot resolve step name from {type(key)}: {key}")


@dataclass
class ScanStatusReport:
    """
    Status report for a single scan.
    
    This is the CORE class for all status checking. All validation logic
    is centralized here. Higher-level reports simply aggregate these.
    """
    scan_id: str
    scan_type: str
    base_dir: str
    volumes: Dict[str, VolumeInfo] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.volumes is None:
            self.volumes = {}
    
    def check_step(self, step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> VolumeInfo:
        """
        Check if a pipeline step's outputs are present.
        
        Args:
            step: Step name (string), PipelineStep class, or PipelineStep instance
            
        Returns:
            VolumeInfo with status information
        """
        step_name = _resolve_step_name(step)
        
        if step_name not in STANDARD_VOLUMES:
            raise ValidationError(f"Unknown step/volume: {step_name}. "
                           f"Available: {list(STANDARD_VOLUMES.keys())}")
        
        # Create a copy of the standard volume info
        volume_info = VolumeInfo(
            name=STANDARD_VOLUMES[step_name].name,
            folder=STANDARD_VOLUMES[step_name].folder,
            patterns=STANDARD_VOLUMES[step_name].patterns.copy(),
            description=STANDARD_VOLUMES[step_name].description
        )
        
        volume_info.check(self.base_dir)
        self.volumes[step_name] = volume_info
        return volume_info
    
    def check_all_steps(self) -> Dict[str, VolumeInfo]:
        """Check all standard pipeline steps."""
        for step_name in STANDARD_VOLUMES.keys():
            self.check_step(step_name)
        return self.volumes
    
    def is_step_complete(self, step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> bool:
        """
        Check if a specific pipeline step has completed successfully.
        
        Args:
            step: Step name, class, or instance
            
        Returns:
            True if step outputs are present, False otherwise
        """
        step_name = _resolve_step_name(step)
        if step_name not in self.volumes:
            self.check_step(step_name)
        return self.volumes[step_name].status == VolumeStatus.PRESENT
    
    def get_step_status(self, step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> VolumeStatus:
        """Get the status of a specific step."""
        step_name = _resolve_step_name(step)
        if step_name not in self.volumes:
            self.check_step(step_name)
        return self.volumes[step_name].status
    
    def get_step_files(self, step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> List[str]:
        """Get the output files for a specific step."""
        step_name = _resolve_step_name(step)
        if step_name not in self.volumes:
            self.check_step(step_name)
        return self.volumes[step_name].found_files
    
    def get_step_path(self, step: Union[str, Type['PipelineStep'], 'PipelineStep']) -> Optional[str]:
        """Get the first output file path for a step, or None if not found."""
        files = self.get_step_files(step)
        return files[0] if files else None
    
    def get_complete_steps(self) -> List[str]:
        """Get list of step names that are complete."""
        return [name for name, info in self.volumes.items() 
                if info.status == VolumeStatus.PRESENT]
    
    def get_missing_steps(self) -> List[str]:
        """Get list of step names that are missing."""
        return [name for name, info in self.volumes.items() 
                if info.status == VolumeStatus.MISSING]
    
    def get_partial_steps(self) -> List[str]:
        """Get list of step names that are partially complete."""
        return [name for name, info in self.volumes.items() 
                if info.status == VolumeStatus.PARTIAL]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "scan_id": self.scan_id,
            "scan_type": self.scan_type,
            "base_dir": self.base_dir,
            "volumes": {name: info.to_dict() for name, info in self.volumes.items()},
            "complete_steps": self.get_complete_steps(),
            "missing_steps": self.get_missing_steps()
        }
    
    def summary(self) -> str:
        """Get a human-readable summary of this scan's status."""
        complete = len(self.get_complete_steps())
        total = len(self.volumes) if self.volumes else len(STANDARD_VOLUMES)
        return f"Scan {self.scan_id} ({self.scan_type}): {complete}/{total} steps complete"
    
    def __repr__(self) -> str:
        complete = len(self.get_complete_steps())
        total = len(self.volumes) if self.volumes else len(STANDARD_VOLUMES)
        return f"ScanStatusReport(scan_id='{self.scan_id}', complete={complete}/{total})"


# Alias for backward compatibility
def check_volume(scan_report: ScanStatusReport, 
                 volume_name: Union[str, Type['PipelineStep'], 'PipelineStep']) -> VolumeInfo:
    """Check a specific volume (alias for scan_report.check_step)."""
    return scan_report.check_step(volume_name)


def is_volume_present(scan_report: ScanStatusReport,
                      volume_name: Union[str, Type['PipelineStep'], 'PipelineStep']) -> bool:
    """Check if a volume is present (alias for scan_report.is_step_complete)."""
    return scan_report.is_step_complete(volume_name)


def get_volume_path(scan_report: ScanStatusReport,
                    volume_name: Union[str, Type['PipelineStep'], 'PipelineStep']) -> Optional[str]:
    """Get volume path (alias for scan_report.get_step_path)."""
    return scan_report.get_step_path(volume_name)


@dataclass 
class SubjectStatusReport:
    """
    Status report for a subject across all scans.
    
    This class ONLY aggregates ScanStatusReports. All actual status checking
    logic is in ScanStatusReport.
    """
    subject_id: str
    fetal_scans: Dict[str, ScanStatusReport] = field(default_factory=dict)
    neonatal_scans: Dict[str, ScanStatusReport] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.fetal_scans is None:
            self.fetal_scans = {}
        if self.neonatal_scans is None:
            self.neonatal_scans = {}
    
    @property
    def all_scans(self) -> Dict[str, ScanStatusReport]:
        """Get all scan reports as a single dictionary."""
        result = {}
        result.update({f"fetal_{k}": v for k, v in self.fetal_scans.items()})
        result.update({f"neonatal_{k}": v for k, v in self.neonatal_scans.items()})
        return result
    
    def get_scan_report(self, scan_id: str, 
                        scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> Optional[ScanStatusReport]:
        """Get status report for a specific scan."""
        if scan_type == "fetal" or scan_type is None:
            if scan_id in self.fetal_scans:
                return self.fetal_scans[scan_id]
        if scan_type == "neonatal" or scan_type is None:
            if scan_id in self.neonatal_scans:
                return self.neonatal_scans[scan_id]
        return None
    
    def is_step_complete_for_scan(self, scan_id: str, 
                                   step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                                   scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> bool:
        """Check if a step is complete for a specific scan."""
        report = self.get_scan_report(scan_id, scan_type)
        if report is None:
            return False
        return report.is_step_complete(step)
    
    def get_scans_with_step(self, step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                            scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> List[str]:
        """Get list of scan IDs where the step is complete."""
        result = []
        
        if scan_type is None or scan_type == "fetal":
            for scan_id, report in self.fetal_scans.items():
                if report.is_step_complete(step):
                    result.append(f"fetal_{scan_id}")
        
        if scan_type is None or scan_type == "neonatal":
            for scan_id, report in self.neonatal_scans.items():
                if report.is_step_complete(step):
                    result.append(f"neonatal_{scan_id}")
        
        return result
    
    def get_scans_missing_step(self, step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                               scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> List[str]:
        """Get list of scan IDs where the step is missing."""
        result = []
        
        if scan_type is None or scan_type == "fetal":
            for scan_id, report in self.fetal_scans.items():
                if not report.is_step_complete(step):
                    result.append(f"fetal_{scan_id}")
        
        if scan_type is None or scan_type == "neonatal":
            for scan_id, report in self.neonatal_scans.items():
                if not report.is_step_complete(step):
                    result.append(f"neonatal_{scan_id}")
        
        return result
    
    def has_step_in_any_scan(self, step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                              scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> bool:
        """Check if step is complete in any scan."""
        return len(self.get_scans_with_step(step, scan_type)) > 0
    
    def has_step_in_all_scans(self, step: Union[str, Type['PipelineStep'], 'PipelineStep'],
                               scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> bool:
        """Check if step is complete in all scans."""
        return len(self.get_scans_missing_step(step, scan_type)) == 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "subject_id": self.subject_id,
            "fetal_scans": {k: v.to_dict() for k, v in self.fetal_scans.items()},
            "neonatal_scans": {k: v.to_dict() for k, v in self.neonatal_scans.items()}
        }
    
    def summary(self) -> str:
        """Get a human-readable summary."""
        lines = [f"Subject: {self.subject_id}"]
        
        if self.fetal_scans:
            lines.append(f"  Fetal scans: {len(self.fetal_scans)}")
            for scan_id, report in self.fetal_scans.items():
                lines.append(f"    - {report.summary()}")
        
        if self.neonatal_scans:
            lines.append(f"  Neonatal scans: {len(self.neonatal_scans)}")
            for scan_id, report in self.neonatal_scans.items():
                lines.append(f"    - {report.summary()}")
        
        return "\n".join(lines)


# Factory functions for creating status reports

def create_scan_status_report(scan: 'Scan', check_all: bool = True) -> ScanStatusReport:
    """
    Create a status report for a scan.
    
    Args:
        scan: Scan object
        check_all: If True, check all standard volumes
        
    Returns:
        ScanStatusReport with status information
    """
    # Get the scan directory (parent of input_sequences)
    scan_dir = os.path.dirname(scan.dirs[InputSequencesStep.STEP_NAME])
    
    report = ScanStatusReport(
        scan_id=scan.scan_id,
        scan_type=scan.scan_type,
        base_dir=scan_dir
    )
    
    if check_all:
        report.check_all_steps()
    
    return report


def create_subject_status_report(subject: 'Subject', check_all: bool = True) -> SubjectStatusReport:
    """
    Create a status report for a subject.
    
    Args:
        subject: Subject object
        check_all: If True, check all standard volumes for all scans
        
    Returns:
        SubjectStatusReport aggregating all scan reports
    """
    report = SubjectStatusReport(subject_id=subject.id)
    
    # Process fetal scans
    for scan_id, scan in subject.fetal.scans.items():
        scan_report = create_scan_status_report(scan, check_all=check_all)
        report.fetal_scans[scan_id] = scan_report
    
    # Process neonatal scans
    for scan_id, scan in subject.neonatal.scans.items():
        scan_report = create_scan_status_report(scan, check_all=check_all)
        report.neonatal_scans[scan_id] = scan_report
    
    return report


# Backward compatibility aliases
get_scan_status_report = create_scan_status_report
get_subject_status_report = create_subject_status_report


def check_volume_availability(subject: 'Subject', 
                               volume_name: Union[str, Type['PipelineStep'], 'PipelineStep'], 
                               scan_type: Optional[Literal["fetal", "neonatal"]] = None) -> Dict[str, bool]:
    """
    Quick check for volume availability across all scans of a subject.
    
    Args:
        subject: Subject object
        volume_name: Name of the volume/step to check
        scan_type: Optional filter for scan type
        
    Returns:
        Dictionary mapping scan_id to availability boolean
    """
    report = create_subject_status_report(subject, check_all=False)
    availability = {}
    
    if scan_type is None or scan_type == "fetal":
        for scan_id, scan_report in report.fetal_scans.items():
            availability[f"fetal_{scan_id}"] = scan_report.is_step_complete(volume_name)
    
    if scan_type is None or scan_type == "neonatal":
        for scan_id, scan_report in report.neonatal_scans.items():
            availability[f"neonatal_{scan_id}"] = scan_report.is_step_complete(volume_name)
    
    return availability


def print_subject_status(subject: 'Subject') -> None:
    """Print a formatted status report for a subject."""
    report = create_subject_status_report(subject)
    print_progress(report.summary())
    
    print_progress("\nDetailed volume status:")
    for scan_key, scan_report in report.all_scans.items():
        print_progress(f"\n  {scan_key}:")
        for vol_name, vol_info in scan_report.volumes.items():
            if vol_info.status == VolumeStatus.PRESENT:
                print_success(f"    ✓ {vol_name}: {vol_info.status.value}")
            elif vol_info.status == VolumeStatus.PARTIAL:
                print_warning(f"    ! {vol_name}: {vol_info.status.value}")
            else:
                print_error(f"    ✗ {vol_name}: {vol_info.status.value}")
                
            if vol_info.found_files:
                for f in vol_info.found_files:
                    filename = os.path.basename(f)
                    size = vol_info.file_sizes.get(filename, "Unknown")
                    print_file(f"        - {filename} ({size})")
