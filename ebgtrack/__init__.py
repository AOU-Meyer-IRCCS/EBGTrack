from .core.domain_entities.subject import Subject
from .core.domain_entities import Scan, ScanSet
from .core.pipeline.pipeline_steps import InputSequencesStep, SRRStep, BrainMaskExtractionStep, BrainVolumeExtractionStep, AtlasRegistrationStep, SegmentationStep, StructuresDivisionStep, SurfaceExtractionStep, SubcorticalFeaturesStep, CorticalFeaturesStep
from .preprocessing.pipeline_steps import BiasFieldCorrectionStep, PreprocessingBrainMaskExtractionStep, CroppingStep, PreprocessingBrainVolumeExtractionStep
from .findings import predefined as _predefined_findings
from .findings import enums as _findings_enums

# Import visualization module
from . import visualizations
from .visualizations import (
    EBGTrackStyle,
    set_theme,
    get_current_theme,
    ThemeType,
    quick_plot,
    plot_srr,
    plot_segmentation,
    plot_mask_extraction,
    plot_structures,
    plot_surface,
    plot_cortical_features,
    plot_subcortical_features,
)

class filters:
    """Cohort filtering utilities."""
    from .cohorts.filters import (
        has_step,
        missing_step,
        scan_type,
        modality,
        ga_greater_than,
        ga_less_than,
        ga_between,
        has_finding,
        not_has_finding,
        has_any_findings,
        has_tag,
        not_has_tag,
        has_any_tag,
        has_all_tags,
        matches_custom,
        FilterLevel,
        LogicalOp,
        FilterCondition,
        FilterExpression,
    )

# --- Collections for easy access ---

class steps:
    """Collection of all available pipeline steps."""
    
    class preprocessing:
        """Preprocessing steps."""
        BiasFieldCorrection = BiasFieldCorrectionStep
        BrainMaskExtraction = PreprocessingBrainMaskExtractionStep
        Cropping = CroppingStep
        BrainVolumeExtraction = PreprocessingBrainVolumeExtractionStep
        
    class pipeline:
        """Main pipeline steps."""
        Input = InputSequencesStep
        SRR = SRRStep
        BrainMaskExtraction = BrainMaskExtractionStep
        BrainVolumeExtraction = BrainVolumeExtractionStep
        AtlasRegistration = AtlasRegistrationStep
        Segmentation = SegmentationStep
        StructuresDivision = StructuresDivisionStep
        SurfaceExtraction = SurfaceExtractionStep
        SubcorticalFeatures = SubcorticalFeaturesStep
        CorticalFeatures = CorticalFeaturesStep

class findings:
    """Collection of all available clinical findings."""
    # Import all findings from predefined
    CCAgenesis = _predefined_findings.CCAgenesis
    CCHypoplasia = _predefined_findings.CCHypoplasia
    Ventriculomegaly = _predefined_findings.Ventriculomegaly
    ChoroidalCyst = _predefined_findings.ChoroidalCyst
    LateralVentricleCyst = _predefined_findings.LateralVentricleCyst
    # Add others as needed or dynamically import? 
    # Explicit definition provides better IDE support.
    
    # Also expose base classes if needed
    ClinicalFinding = _predefined_findings.ClinicalFinding
    StructuralFinding = _predefined_findings.StructuralFinding
    Cyst = _predefined_findings.Cyst
    Hypoplasia = _predefined_findings.Hypoplasia
    Agenesis = _predefined_findings.Agenesis
    Dilation = _predefined_findings.Dilation
    MigrationDisorder = _predefined_findings.MigrationDisorder
    InfectiousFinding = _predefined_findings.InfectiousFinding

    Severity = _findings_enums.Severity
    Lateralization = _findings_enums.Lateralization
    BrainRegion = _findings_enums.BrainRegion

# Expose structure enums at package level
from .structures import (
    Hemisphere,
    CorticalStructure,
    SubcorticalStructure,
    MorphologicalFeature,
    structure_from_string
)

from .core.domain_entities.modalities import ScanModality
from .configs.configuration import (
    load_config,
    save_config,
    set_twai_repository_path,
    get_twai_repository_path,
    set_synthseg_repository_path,
    get_synthseg_repository_path,
    set_synthseg_conda_env,
    get_synthseg_conda_env,
    set_synthseg_use_cpu,
    get_synthseg_use_cpu,
    set_data_dir,
    get_data_dir,
    set_atlas_dir,
    get_atlas_dir,
    set_config_value,
    get_config_value,
    get_docker_image,
    set_cohorts_dir,
    get_cohorts_dir,
    restore_defaults,
    set_verbosity,
    get_verbosity,
    get_nesvor_params,
    get_niftymic_params,
    set_nesvor_params,
    set_niftymic_params,
    get_config_cortical_features,
    set_config_cortical_features,
    get_config_subcortical_structure_features,
    set_config_subcortical_structure_features,
    get_config_surface_extraction,
    set_config_surface_extraction,
    list_available_modular_config_files_paths,
    list_available_modular_config_files,
    load_default_config_json,
    DEFAULT_CONFIG_JSON_FILES,
    list_default_config_sections,   
    list_current_config_sections,
)

# Import features module for direct access
from . import features

# Import cohort functionality from the cohorts subpackage
from .cohorts import (
    Cohort,
    create_cohort,
    load_cohort,
    list_cohorts,
    delete_cohort,
)

# Import status reporting
from .core.statusreport import (
    create_subject_status_report,
    create_scan_status_report,
    get_available_volume_names,
    print_subject_status,
    SubjectStatusReport,
    ScanStatusReport,
)

from .cohorts.status import (
    create_cohort_status_report,
    get_cohort_step_availability,
    filter_subjects_by_step_availability,
    CohortStatusReport,
)

# Import main pipeline functions
from .segmentation.segmentation import perform_segmentation
from .segmentation.structures import perform_structures_division
from .reconstruction.super_resolution import perform_srr
from .reconstruction.extraction import extract_brain_mask, binarize_mask

# Import segmentation methods
from .segmentation.methods import (
    SegmentationMethod,
    TWAIMethod,
    DHCPMethod,
    SVRTKMethod,
    BIBSNetMethod,
    SynthSegMethod
)

# Import reconstruction methods
from .reconstruction.methods import (
    NiftyMICMethod,
    NesvorMethod
)

from .findings.predefined import (
    print_predefined_findings
)

__version__ = "0.0.1"
__author__ = "Francesco Correnti"
__email__ = "francesco.correnti@meyer.it"

# Make all functionality available at package level
__all__ = [
    # Core classes
    'Subject',
    'features',
    'filters',
    'visualizations',
    
    # Structure enums
    'Hemisphere',
    'CorticalStructure',
    'SubcorticalStructure',
    'MorphologicalFeature',
    'structure_from_string',
    
    # Visualization
    'EBGTrackStyle',
    'set_theme',
    'get_current_theme',
    'ThemeType',
    'quick_plot',
    'plot_srr',
    'plot_segmentation',
    'plot_mask_extraction',
    'plot_structures',
    'plot_surface',
    'plot_cortical_features',
    'plot_subcortical_features',
    
    # Configuration functions
    'load_config',
    'save_config',
    'set_twai_repository_path',
    'get_twai_repository_path',
    'set_synthseg_repository_path',
    'get_synthseg_repository_path',
    'set_synthseg_conda_env',
    'get_synthseg_conda_env',
    'set_synthseg_use_cpu',
    'get_synthseg_use_cpu',
    'set_data_dir',
    'get_data_dir',
    'set_atlas_dir',
    'get_atlas_dir',
    'set_config_value',
    'get_config_value',
    'get_docker_image',
    'set_cohorts_dir',
    'get_cohorts_dir',
    'restore_defaults',
    'set_verbosity',
    'get_verbosity',
    'get_nesvor_params',
    'get_niftymic_params',
    'set_nesvor_params',
    'set_niftymic_params',
    'get_config_cortical_features',
    'set_config_cortical_features',
    'get_config_subcortical_structure_features',
    'set_config_subcortical_structure_features',
    'get_config_surface_extraction',
    'set_config_surface_extraction',
    'list_available_modular_config_files',
    'list_available_modular_config_files_paths',
    'load_default_config_json',
    'DEFAULT_CONFIG_JSON_FILES',
    'list_default_config_sections',
    'list_current_config_sections',

    # Cohort management
    'Cohort',
    'CohortFilter',
    'create_cohort',
    'load_cohort',
    'list_cohorts',
    'delete_cohort',
    
    # Status reporting
    'create_subject_status_report',
    'create_scan_status_report',
    'get_available_volume_names',
    'print_subject_status',
    'SubjectStatusReport',
    'ScanStatusReport',
    'create_cohort_status_report',
    'get_cohort_step_availability',
    'filter_subjects_by_step_availability',
    'CohortStatusReport',
    
    # Pipeline functions
    'perform_segmentation',
    'perform_structures_division',
    'perform_srr',
    'extract_brain_mask',
    'binarize_mask',
    
    # Method classes
    'SegmentationMethod',
    'TWAIMethod',
    'DHCPMethod',
    'SVRTKMethod',
    'BIBSNetMethod',
    'SynthSegMethod',
    'NiftyMICMethod',
    'NesvorMethod',
]
