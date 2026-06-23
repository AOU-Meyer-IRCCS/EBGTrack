import os
import time
import traceback
import shutil
import json
import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Tuple, Literal, TYPE_CHECKING
if TYPE_CHECKING:
    pass

from ...utils.print_utils import *
from ...utils.io import ensure_dir_exists
from ...utils.exceptions import FileNotFound, ValidationError, PipelineError
from ...configs.configuration import AGE_PREFIX
from .modalities import ScanModality
from .scan import Scan
from .age import Age
from ..pipeline.pipeline_steps import InputSequencesStep

PIPELINE_STEPS = ["srr", "mask_binarization", "segmentation", "structures", "surface", "cortical", "subcortical"]

class ScanSet:
    """
    Manages a set of scans for a single subject (all fetal or all neonatal scans).
    Provides pipeline execution and data management methods across multiple scans.

    Args:
        scan_type: The type of scan, either "fetal" or "neonatal".
        base_dir: The base directory where scans of this type are stored.
    """

    def __init__(self, scan_type: Literal["fetal", "neonatal"], base_dir: str):
        self.scan_type = scan_type
        self.base_dir = base_dir
        self.scans: Dict[str, Scan] = {}

    def _ensure_dirs_exist(self, dirs: Dict[str, str]) -> None:
        """Ensure directories exist.

        Args:
            dirs: A dictionary mapping directory names to their paths.
        """
        for dir_path in dirs.values():
            ensure_dir_exists(dir_path)

    def set_segmentation_output_ensembling(self, scan_id: str, mapping: Dict[str, str], output_dir: Optional[str] = None) -> bool:
        """Switch/ensemble segmentation outputs by copying specific method outputs to final output files.
        
        Args:
            scan_id: The unique identifier of the scan.
            mapping: Dictionary mapping output filenames to segmentation method names.
            output_dir: Optional output directory. If None, uses the default segmentation directory.

        Returns:
            True if the output ensembling was successful, False otherwise.
        """
        try:
            from ..pipeline.pipeline_steps import SegmentationStep
            scan = self._get_scan_info(scan_id)
            target_dir = output_dir if output_dir else scan.dirs[SegmentationStep.STEP_NAME]
            
            if not os.path.exists(target_dir):
                print_error(f"Segmentation directory does not exist: {target_dir}")
                return False
                
            # Valid output file names
            valid_outputs = ["segmentation", "hemispheric", "parcellation"]
            
            # Validate mapping keys
            for output_name in mapping.keys():
                if output_name not in valid_outputs:
                    print_warning(f"Invalid output name '{output_name}'. Valid names are: {valid_outputs}")
                    return False
            
            print_progress(f"Ensembling segmentation outputs for scan {scan_id}...")
            
            # Collect available method results
            completed_results = {}
            for method_name in mapping.values():
                method_output_path = os.path.join(target_dir, f"{method_name}_segmentation", f"{method_name}_segmentation.nii.gz")
                print_progress(f"Checking for method output: {method_output_path}")
                if os.path.exists(method_output_path):
                    completed_results[method_name] = method_output_path
                    print_progress(f"Found output for method '{method_name}': {os.path.basename(method_output_path)}")

            if not completed_results:
                print_error("No segmentation method outputs found. Run segmentation first.")
                return False
                
            # Apply the mapping
            print_progress("Applying output ensembling...")
            success = True
            
            for target_name, method_name in mapping.items():
                if method_name not in completed_results:
                    print_warning(f"Cannot ensemble '{target_name}': method '{method_name}' output not found.")
                    print_warning(f"Available methods: {list(completed_results.keys())}")
                    success = False
                    continue
                
                source_path = completed_results[method_name]
                if not os.path.exists(source_path):
                    print_warning(f"Cannot ensemble '{target_name}': source file '{source_path}' does not exist.")
                    success = False
                    continue
                    
                destination_path = os.path.join(target_dir, f"{target_name}.nii.gz")
                
                # Backup existing file if it exists
                if os.path.exists(destination_path):
                    backup_path = os.path.join(target_dir, f"{target_name}_backup.nii.gz")
                    shutil.copy2(destination_path, backup_path)
                    print_progress(f"Created backup: {os.path.basename(backup_path)}")
                
                shutil.copy2(source_path, destination_path)
                print_file(f"Ensembled {os.path.basename(source_path)} from '{method_name}' to {os.path.basename(destination_path)}")
            
            if success:
                print_success(f"Successfully ensembled segmentation outputs for scan {scan_id}.")
            else:
                print_error(f"Failed to ensemble some segmentation outputs for scan {scan_id}.")
                
            return success
            
        except Exception as e:
            print_error(f"Error in segmentation output ensembling for scan {scan_id}: {str(e)}")
            traceback.print_exc()
            return False

    def _get_scan_info(self, scan_id: str) -> Scan:
        """Get scan object by scan ID."""
        if scan_id not in self.scans:
            raise ValidationError(f"Scan ID '{scan_id}' not found in {self.scan_type} scans")
        return self.scans[scan_id]
    
    def _add_scan(
        self, 
        scan_id: str,
        scan_path: str,
        scan_age: Union[Dict[str, int], Tuple[int, int]],
        scan_regex: Optional[str] = None,
        ga_at_birth_days: Optional[int] = None,
        ga_at_birth_weeks: Optional[int] = None,
        ga_at_birth_weeks_days: Optional[Tuple[int, int]] = None,
        needs_reconstruction: bool = False,
        modality: ScanModality = ScanModality.T2
    ) -> None:
        """Add a scan with unique ID and age specification.
        
        Args:
            scan_id: Unique identifier for this scan
            scan_path: Path to the scan directory where input sequences are stored
            scan_age: Scan age as dictionary {'weeks': 25, 'days': 3} or tuple (weeks, days)
            scan_regex: Optional regex expression applied to input filenames when scan_path is a directory.
                        Only files whose basename matches will be copied. If provided and no files match,
                        a ValidationError is raised.
            ga_at_birth_days: Gestational age at birth in total days (for neonatal scans)
            ga_at_birth_weeks: Gestational age at birth in weeks (for neonatal scans)
            ga_at_birth_weeks_days: Gestational age at birth as (weeks, days) tuple (for neonatal scans)
            needs_reconstruction: Whether the scan needs reconstruction
            modality: Scan modality (default: T2)
        """
        # Determine ga_at_birth based on scan type if not explicitly provided
        ga_params = [p for p in [ga_at_birth_days, ga_at_birth_weeks, ga_at_birth_weeks_days] if p is not None]
        if self.scan_type == "neonatal" and len(ga_params) == 0:
            # For neonatal scans, ga_at_birth must be provided
            raise ValidationError("ga_at_birth is required for neonatal scans. Provide one of: ga_at_birth_days, ga_at_birth_weeks, ga_at_birth_weeks_days")
        
        # Create Age object - scan_age must always be provided now
        if scan_age is None:
            raise ValidationError("scan_age is required")
            
        age = Age(
            scan_age=scan_age,
            ga_at_birth_days=ga_at_birth_days,
            ga_at_birth_weeks=ga_at_birth_weeks,
            ga_at_birth_weeks_days=ga_at_birth_weeks_days
        )
        
        # Check for duplicate scan_id
        if scan_id in self.scans:
            raise ValidationError(f"Scan ID '{scan_id}' already exists for this {self.scan_type} subject")
        
        scan_dir = os.path.join(self.base_dir, scan_id)
        os.makedirs(scan_dir, exist_ok=True)

        input_dir = os.path.join(scan_dir, InputSequencesStep.STEP_NAME)
        os.makedirs(input_dir, exist_ok=True)

        if not os.path.exists(scan_path):
            raise FileNotFound(scan_path)

        filename_pattern: Optional[re.Pattern[str]] = None
        if scan_regex is not None:
            try:
                filename_pattern = re.compile(scan_regex)
            except re.error as e:
                raise ValidationError(f"Invalid scan_regex '{scan_regex}': {str(e)}")

        # Copy scan files
        if os.path.isdir(scan_path):
            copied_files = 0
            for file in sorted(os.listdir(scan_path)):
                if filename_pattern is not None and filename_pattern.search(file) is None:
                    continue

                src_file = os.path.join(scan_path, file)
                if os.path.isfile(src_file):
                    dest_file = os.path.join(input_dir, file)
                    if os.path.exists(dest_file) and os.path.samefile(src_file, dest_file):
                        copied_files += 1
                        continue
                    shutil.copy2(src_file, dest_file)
                    copied_files += 1

            if filename_pattern is not None and copied_files == 0:
                raise ValidationError(
                    f"scan_regex '{scan_regex}' did not match any files in directory '{scan_path}'"
                )
            stored_path = input_dir
        else:
            if filename_pattern is not None and filename_pattern.search(os.path.basename(scan_path)) is None:
                raise ValidationError(
                    f"scan_regex '{scan_regex}' does not match file '{os.path.basename(scan_path)}'"
                )
            dest_file = os.path.join(input_dir, os.path.basename(scan_path))
            if not (os.path.exists(dest_file) and os.path.samefile(scan_path, dest_file)):
                shutil.copy2(scan_path, dest_file)
            stored_path = dest_file

        # Store scan info with Age object
        scan_info = {
            "scan_type": self.scan_type,
            "scan_id": scan_id,
            "base_dir": self.base_dir,
            "scan_age": scan_age,  # Store the original scan_age for reference
            "age": age,
            "modality": modality.value,
            "scan_path": stored_path,
            "original_scan_path": scan_path,
            "needs_reconstruction": needs_reconstruction
        }
        
        self.scans[scan_id] = Scan(**scan_info)

    def get_dirs(self, scan_id: str) -> Dict[str, str]:
        """Get directories for a scan by scan ID."""
        scan = self._get_scan_info(scan_id)
        return scan.dirs
    
    def get_preprocessing_dirs(self, scan_id: str) -> Dict[str, str]:
        """Get preprocessing-specific directories for a scan."""
        scan = self._get_scan_info(scan_id)
        return scan.preprocessing_dirs
    
    def get_cortical_features_stats_df(self, scan_id: str) -> Optional[Any]:
        """Get cortical features statistics as a pandas DataFrame."""
        scan = self._get_scan_info(scan_id)
        return scan.get_cortical_features_stats_df()

    def get_cortical_feature_paths(self, scan_id: str) -> Dict[str, str]:
        """Get paths to cortical feature surfaces, grouped by surface name."""
        scan = self._get_scan_info(scan_id)
        return scan.get_cortical_feature_paths()

    def get_subcortical_features_stats_df(self, scan_id: str) -> Optional[Any]:
        """Get subcortical features as a pandas DataFrame."""
        scan = self._get_scan_info(scan_id)
        return scan.get_subcortical_features_stats_df()
        
    def get_basic_segmentation_output_mapping(self) -> Dict[str, str]:
        """Get the basic segmentation output mapping.

        Returns:
            A dictionary mapping output filenames to segmentation method names.
            Example: {"segmentation": "dhcp", "hemispheric": "svrtk", "parcellation": "synthseg"}
        """
        if self.scan_type == "fetal":
            return {
                "segmentation": "twai",
                "hemispheric": "svrtk",
                "parcellation": "dhcp"
            }
        else:
            return {
                "segmentation": "bibsnet",
                "hemispheric": "bibsnet",
                "parcellation": "synthseg"
            }

    # =========================================================================
    # Pipeline execution methods
    # =========================================================================

    @staticmethod
    def get_valid_step_names() -> List[str]:
        """Get list of valid step names for forcing pipeline execution.
        
        Returns:
            List of valid step names that can be used with force_steps parameter.
        """
        from ...core.pipeline.pipeline_steps import (
            SRRStep, AtlasRegistrationStep, BrainMaskExtractionStep, BrainVolumeExtractionStep,
            SegmentationStep, StructuresDivisionStep, SurfaceExtractionStep,
            CorticalFeaturesStep, SubcorticalFeaturesStep
        )
        from ...preprocessing.pipeline_steps import (
            BiasFieldCorrectionStep,
            PreprocessingBrainMaskExtractionStep,
            PreprocessingBrainVolumeExtractionStep,
            CroppingStep,
        )

        return [
            BiasFieldCorrectionStep.STEP_NAME,
            PreprocessingBrainMaskExtractionStep.STEP_NAME,
            PreprocessingBrainVolumeExtractionStep.STEP_NAME,
            CroppingStep.STEP_NAME,
            SRRStep.STEP_NAME,
            BrainMaskExtractionStep.STEP_NAME,
            BrainVolumeExtractionStep.STEP_NAME,
            AtlasRegistrationStep.STEP_NAME,
            SegmentationStep.STEP_NAME,
            StructuresDivisionStep.STEP_NAME,
            SurfaceExtractionStep.STEP_NAME,
            CorticalFeaturesStep.STEP_NAME,
            SubcorticalFeaturesStep.STEP_NAME
        ]

    def _get_needs_reconstruction(self, scan_id: str) -> bool:
        """Get needs_reconstruction status from scan."""
        scan = self._get_scan_info(scan_id)
        return scan.needs_reconstruction

    def _get_age_from_scan_id(self, scan_id: str) -> float:
        """Get age in weeks from scan ID."""
        scan = self._get_scan_info(scan_id)
        # Use postnatal_age for neonatal scans, gestational_age for fetal scans
        if self.scan_type == "neonatal":
            return scan.postnatal_age if scan.postnatal_age is not None else scan.gestational_age
        else:
            return scan.gestational_age
            
    def create_pipeline(self, scan_id: str, pipeline_type: str = "standard", needs_reconstruction: bool = True, condition: str = "Neurotypical"):
        """Create a pipeline instance."""
        from ..pipeline.pipeline import Pipeline
        from ..pipeline.pipeline_configs import FetalPipeline, NeonatalPipeline, QuickFetalPipeline
        
        age = self._get_age_from_scan_id(scan_id)
        
        if self.scan_type == "fetal":
            if pipeline_type == "quick":
                return QuickFetalPipeline(age=age, needs_reconstruction=needs_reconstruction, condition=condition)
            else:
                return FetalPipeline(age=age, needs_reconstruction=needs_reconstruction, condition=condition)
        else:
            return NeonatalPipeline(age=age, needs_reconstruction=needs_reconstruction, condition=condition)
    
    def create_preprocessing_pipeline(
        self,
        scan_id: str,
        bias_field_correction: bool = True,
        brain_extraction: bool = True,
        brain_volume_extraction: bool = True,
        cropping: bool = False,
        bias_field_params: Optional[Dict[str, Any]] = None,
        extraction_params: Optional[Dict[str, Any]] = None,
        brain_volume_params: Optional[Dict[str, Any]] = None,
        cropping_params: Optional[Dict[str, Any]] = None,
        condition: str = "Neurotypical"
    ):
        """Create a preprocessing pipeline instance."""
        from ...preprocessing.pipeline_configs import FetalPreprocessingPipeline, NeonatalPreprocessingPipeline
        
        age = self._get_age_from_scan_id(scan_id)
        
        if self.scan_type == "fetal":
            return FetalPreprocessingPipeline(
                age=age,
                bias_field_correction=bias_field_correction,
                brain_extraction=brain_extraction,
                brain_volume_extraction=brain_volume_extraction,
                cropping=cropping,
                bias_field_params=bias_field_params,
                extraction_params=extraction_params,
                brain_volume_params=brain_volume_params,
                cropping_params=cropping_params,
                condition=condition
            )
        else:
            return NeonatalPreprocessingPipeline(
                age=age,
                bias_field_correction=bias_field_correction,
                brain_extraction=brain_extraction,
                brain_volume_extraction=brain_volume_extraction,
                cropping=cropping,
                bias_field_params=bias_field_params,
                extraction_params=extraction_params,
                brain_volume_params=brain_volume_params,
                cropping_params=cropping_params,
                condition=condition
            )
    
    def run_pipeline(self, 
                    scan_id: str,
                    pipeline_type: str = "standard",
                    force_steps: Optional[List[Union[str, Any]]] = None,
                    start_from_step: Optional[Union[str, Any]] = None,
                    input_from_step: Optional[Union[str, Any]] = None,
                    stop_on_error: bool = True,
                    dry_run: bool = False,
                    condition: str = "Neurotypical",
                    srr_kwargs: Optional[Dict[str, Any]] = None,
                    brain_mask_kwargs: Optional[Dict[str, Any]] = None,
                    brain_volume_kwargs: Optional[Dict[str, Any]] = None,
                    atlas_kwargs: Optional[Dict[str, Any]] = None,
                    segmentation_kwargs: Optional[Dict[str, Any]] = None,
                    structures_kwargs: Optional[Dict[str, Any]] = None,
                    surface_kwargs: Optional[Dict[str, Any]] = None,
                    cortical_kwargs: Optional[Dict[str, Any]] = None,
                    subcortical_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run a complete pipeline.

        Main knobs:
          - force_steps / start_from_step / input_from_step: control execution flow.
          - Per-step params (via explicit *_kwargs):
              SRR        -> srr_kwargs (e.g., {"reconstruction_method": "nesvor"})
              BrainMask  -> brain_mask_kwargs (e.g., {"method": "auto", "dilate_iterations": 0})
              BrainVolume-> brain_volume_kwargs
              Atlas      -> atlas_kwargs (e.g., {"transform_type": "SyN"})
              Segmentation -> segmentation_kwargs (e.g., {"force_methods": ["synthseg"], "synthseg_kwargs": {"num_threads": 8}})
              Structures -> structures_kwargs
              Surface    -> surface_kwargs
              Cortical   -> cortical_kwargs
              Subcortical-> subcortical_kwargs
          - segmentation_kwargs supports per-metodo: twai_kwargs, dhcp_kwargs, svrtk_kwargs, bibsnet_kwargs, synthseg_kwargs.
        
        Args:
            scan_id: Unique scan identifier.
            pipeline_type: "standard" or "quick".
            force_steps: Steps to re-run even if outputs exist.
            start_from_step: Step name/class to start execution from.
            input_from_step: Preprocessing step to source inputs for SRR.
            stop_on_error: Stop on first error if True.
            dry_run: Validate only if True.
            condition: Clinical condition label.
            *_kwargs: Per-step overrides applied to pipeline steps.
        
        Returns:
            Dictionary with execution results containing success status, step results, etc.
        """
        
        # Normalize force_steps using helper function
        from ..pipeline.pipeline_helper import normalize_force_steps, normalize_start_from_step, validate_force_steps
        valid_names = self.get_valid_step_names()
        normalized_force_steps = normalize_force_steps(force_steps, valid_names)
        
        # Normalize start_from_step using helper function
        normalized_start_from_step = normalize_start_from_step(start_from_step)

        # Validate force_steps parameter early
        validation = validate_force_steps(normalized_force_steps, valid_names)
        if not validation["valid"]:
            return {
                "success": False,
                **validation
            }
        
        # Build per-step overrides from explicit kwargs
        step_overrides: Dict[str, Any] = {}
        try:
            from ..pipeline.pipeline_steps import (
                SRRStep, BrainMaskExtractionStep, BrainVolumeExtractionStep, AtlasRegistrationStep,
                SegmentationStep, StructuresDivisionStep, SurfaceExtractionStep,
                CorticalFeaturesStep, SubcorticalFeaturesStep,
            )
            merge_map = {
                SRRStep.STEP_NAME: srr_kwargs,
                BrainMaskExtractionStep.STEP_NAME: brain_mask_kwargs,
                BrainVolumeExtractionStep.STEP_NAME: brain_volume_kwargs,
                AtlasRegistrationStep.STEP_NAME: atlas_kwargs,
                SegmentationStep.STEP_NAME: segmentation_kwargs,
                StructuresDivisionStep.STEP_NAME: structures_kwargs,
                SurfaceExtractionStep.STEP_NAME: surface_kwargs,
                CorticalFeaturesStep.STEP_NAME: cortical_kwargs,
                SubcorticalFeaturesStep.STEP_NAME: subcortical_kwargs,
            }
            for k, v in merge_map.items():
                if v:
                    step_overrides[k] = v
        except Exception:
            pass

        # Get scan and ensure directories exist
        scan = self._get_scan_info(scan_id)
        self._ensure_dirs_exist(scan.dirs)
        
        # Use appropriate age based on scan type
        if scan.scan_type == "neonatal":
            age = scan.postnatal_age if scan.postnatal_age is not None else scan.gestational_age
        else:
            age = scan.gestational_age
        
        needs_reconstruction = scan.needs_reconstruction
        pipeline = self.create_pipeline(scan_id, pipeline_type, needs_reconstruction, condition=condition)

        # Apply per-step overrides (including per-method overrides for segmentation)
        if step_overrides:
            self._apply_step_overrides(pipeline, step_overrides)

        # Make scan metadata available to all steps via pipeline config.
        try:
            pipeline.set_config(scan_modality=scan.modality)
        except Exception:
            pass

        # Pre-seed pipeline output directories with the scan's known folder map.
        # This enables `input_from_step` to point to preprocessing outputs whose
        # on-disk folder is not equal to the STEP_NAME (e.g., preprocessing/cropping).
        try:
            pipeline.step_outputs.update(scan.dirs)
        except Exception:
            pass

        # Import helpers and step classes
        from ..pipeline.pipeline_steps import SRRStep
        from ..pipeline.pipeline_helper import (
            normalize_start_from_step,
            ALLOWED_ANALYSIS_EXTERNAL_START_STEPS,
            is_allowed_analysis_external_start_step,
        )
        
        pipeline_step_names = [step.name for step in pipeline.steps]
        
        # Normalize input_from_step parameter
        normalized_input_from_step = None
        if input_from_step:
            normalized_input_from_step = normalize_start_from_step(input_from_step)

            # Validate that input_from_step is an allowed external source
            if not is_allowed_analysis_external_start_step(normalized_input_from_step):
                return {
                    "success": False,
                    "error": (
                        f"Invalid input_from_step '{normalized_input_from_step}'. "
                        f"Allowed input sources: {sorted(ALLOWED_ANALYSIS_EXTERNAL_START_STEPS)}"
                    ),
                    "valid_external_start_steps": sorted(ALLOWED_ANALYSIS_EXTERNAL_START_STEPS),
                }
            
            
            # Set SRR to consume inputs from the specified preprocessing step
            srr_step = pipeline.get_step_by_name(SRRStep.STEP_NAME)
            if srr_step is None:
                return {
                    "success": False,
                    "error": f"Analysis pipeline does not contain SRR step '{SRRStep.STEP_NAME}', cannot use input_from_step.",
                    "valid_step_names": pipeline_step_names,
                }
            srr_step.input_from_step = normalized_input_from_step
        
        # Validate start_from_step if provided
        if normalized_start_from_step and normalized_start_from_step not in pipeline_step_names:
            return {
                "success": False,
                "error": (
                    f"Invalid start_from_step '{normalized_start_from_step}'. "
                    f"Valid pipeline steps are: {pipeline_step_names}. "
                    f"To use preprocessing outputs as input, use input_from_step parameter instead."
                ),
                "valid_step_names": pipeline_step_names,
            }

        # Execute pipeline using unified pipeline function
        from ..pipeline.pipeline_helper import execute_pipeline_with_validation
        from ..pipeline.pipeline_steps import InputSequencesStep
        
        description = f"Analysis for scan {scan_id} (age {age} weeks) running {pipeline_type}"
        return execute_pipeline_with_validation(
            pipeline=pipeline,
            base_dir=os.path.dirname(scan.dirs[InputSequencesStep.STEP_NAME]),
            pipeline_name=f"analysis for {scan_id}",
            description=description,
            force_steps=normalized_force_steps,
            start_from_step=normalized_start_from_step,
            stop_on_error=stop_on_error,
            dry_run=dry_run
        )

    def run_quick_pipeline(
        self, 
        scan_id: str, 
        force_steps: Optional[Union[List[Union[str, Any]], str]] = None, 
        start_from_step: Optional[Union[str, Any]] = None,
        input_from_step: Optional[Union[str, Any]] = None,
        srr_kwargs: Optional[Dict[str, Any]] = None,
        brain_mask_kwargs: Optional[Dict[str, Any]] = None,
        brain_volume_kwargs: Optional[Dict[str, Any]] = None,
        atlas_kwargs: Optional[Dict[str, Any]] = None,
        segmentation_kwargs: Optional[Dict[str, Any]] = None,
        structures_kwargs: Optional[Dict[str, Any]] = None,
        surface_kwargs: Optional[Dict[str, Any]] = None,
        cortical_kwargs: Optional[Dict[str, Any]] = None,
        subcortical_kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Run a quick analysis pipeline.

        Per-step params match run_pipeline: use the explicit *_kwargs shorthands
        (srr_kwargs, brain_mask_kwargs, ..., subcortical_kwargs); segmentation_kwargs
        may include per-method overrides (twai_kwargs, dhcp_kwargs, svrtk_kwargs,
        bibsnet_kwargs, synthseg_kwargs).
        """
        # Normalize force_steps using helper function
        from ..pipeline.pipeline_helper import normalize_force_steps, normalize_start_from_step, validate_force_steps
        valid_names = self.get_valid_step_names()
        normalized_force_steps = normalize_force_steps(force_steps, valid_names)
        
        # Normalize start_from_step using helper function
        normalized_start_from_step = normalize_start_from_step(start_from_step)

        # Early validation for force_steps
        validation = validate_force_steps(normalized_force_steps, valid_names)
        if not validation["valid"]:
            return {
                "success": False,
                "error": validation["error"],
                "valid_step_names": validation["valid_step_names"]
            }
        
        return self.run_pipeline(
            scan_id=scan_id,
            pipeline_type="quick",
            force_steps=normalized_force_steps,
            start_from_step=normalized_start_from_step,
            input_from_step=input_from_step,
            srr_kwargs=srr_kwargs,
            brain_mask_kwargs=brain_mask_kwargs,
            brain_volume_kwargs=brain_volume_kwargs,
            atlas_kwargs=atlas_kwargs,
            segmentation_kwargs=segmentation_kwargs,
            structures_kwargs=structures_kwargs,
            surface_kwargs=surface_kwargs,
            cortical_kwargs=cortical_kwargs,
            subcortical_kwargs=subcortical_kwargs,
        )

    def run_custom_pipeline(self, scan_id: str, step_classes: List[Any], force_steps: Optional[Union[List[Union[str, Any]], str]] = None,
                          start_from_step: Optional[Union[str, Any]] = None, needs_reconstruction: bool = True, condition: str = "Neurotypical", **step_overrides) -> Dict[str, Any]:
        """Run a custom pipeline with specified step classes.

        step_overrides can be keyed by STEP_NAME, class, or instance; values are dicts
        passed to that step's constructor. For SegmentationStep, you can also provide
        per-method overrides (twai_kwargs, dhcp_kwargs, svrtk_kwargs, bibsnet_kwargs,
        synthseg_kwargs) inside its kwargs dict.
        """
        from ..pipeline import Pipeline, PipelineStep
        
        step_overrides_map: Dict[str, Any] = {}
        for key, val in (step_overrides or {}).items():
            if hasattr(key, "STEP_NAME"):
                step_overrides_map[str(getattr(key, "STEP_NAME"))] = val
            elif hasattr(key, "name"):
                step_overrides_map[str(getattr(key, "name"))] = val
            else:
                step_overrides_map[str(key)] = val

        # Get scan and ensure directories exist
        scan = self._get_scan_info(scan_id)
        self._ensure_dirs_exist(scan.dirs)

        # Get age based on scan type and build pipeline
        if scan.scan_type == "neonatal":
            age = scan.postnatal_age if scan.postnatal_age is not None else scan.gestational_age
        else:
            age = scan.gestational_age
        
        pipeline = Pipeline(name=f"custom_{self.scan_type}")
        pipeline.set_config(
            age=age,
            scan_type=self.scan_type,
            needs_reconstruction=needs_reconstruction,
            condition=condition,
            scan_modality=scan.modality,
        )

        # Add steps
        valid_step_names = []
        for step_item in step_classes:
            if isinstance(step_item, PipelineStep):
                step_instance = step_item
            elif isinstance(step_item, type) and issubclass(step_item, PipelineStep):
                step_name = getattr(step_item, "STEP_NAME", None)
                if not step_name:
                    raise PipelineError("custom", f"Step class {step_item} does not define STEP_NAME.")
                step_params_specific = step_overrides_map.get(step_name, self._get_default_step_params(step_name)) or {}
                step_params_clean, method_kwargs = self._split_segmentation_kwargs(step_params_specific)
                if method_kwargs:
                    step_params_clean["method_kwargs"] = method_kwargs
                step_instance = step_item(**step_params_clean)
            else:
                raise PipelineError("custom", f"Invalid step specification: {step_item}. Provide a PipelineStep subclass or instance.")
            pipeline.add_step(step_instance)
            valid_step_names.append(step_instance.name)

        # Normalize force_steps using helper function
        from ..pipeline.pipeline_helper import normalize_force_steps, normalize_start_from_step, execute_pipeline_with_validation
        normalized_force_steps = normalize_force_steps(force_steps, valid_step_names)
        
        # Normalize start_from_step using helper function
        normalized_start_from_step = normalize_start_from_step(start_from_step)

        # Execute pipeline using unified pipeline function
        description = f"Custom pipeline for scan {scan_id} (age {age} weeks)"
        return execute_pipeline_with_validation(
            pipeline=pipeline,
            base_dir=os.path.dirname(scan.dirs[InputSequencesStep.STEP_NAME]),
            pipeline_name=f"custom pipeline for {scan_id}",
            description=description,
            force_steps=normalized_force_steps,
            start_from_step=normalized_start_from_step,
            stop_on_error=True,
            dry_run=False
        )

    def _get_default_step_params(self, step_name: str) -> Dict[str, Any]:
        """Get default parameters for a given step name."""
        from ..pipeline.pipeline_steps import (
            SRRStep, AtlasRegistrationStep, BrainMaskExtractionStep, BrainVolumeExtractionStep,
            SegmentationStep, StructuresDivisionStep, SurfaceExtractionStep,
            CorticalFeaturesStep, SubcorticalFeaturesStep
        )
        from ...segmentation.methods import TWAIMethod
        from ...preprocessing.pipeline_steps import (
            BiasFieldCorrectionStep,
            PreprocessingBrainMaskExtractionStep,
        )

        # Default parameters for each step
        default_params = {
            BiasFieldCorrectionStep.STEP_NAME: {"n_proc_n4": 8},
            PreprocessingBrainMaskExtractionStep.STEP_NAME: {"method": "auto", "device": 0},
            SRRStep.STEP_NAME: {"reconstruction_method": "nesvor"},
            BrainMaskExtractionStep.STEP_NAME: {"method": "auto"},
            BrainVolumeExtractionStep.STEP_NAME: {},
            AtlasRegistrationStep.STEP_NAME: {"transform_type": "SyN"},
            SegmentationStep.STEP_NAME: {
                "methods": [TWAIMethod], 
                "output_mapping": {"segmentation": "twai"}
            },
            StructuresDivisionStep.STEP_NAME: {},
            SurfaceExtractionStep.STEP_NAME: {},
            CorticalFeaturesStep.STEP_NAME: {},
            SubcorticalFeaturesStep.STEP_NAME: {}
        }
        
        return default_params.get(step_name, {})

    # ------------------------------------------------------------------
    # Helpers for step kwargs application
    # ------------------------------------------------------------------
    def _split_segmentation_kwargs(self, raw_kwargs: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Separate SegmentationStep kwargs into step-level and per-method kwargs."""
        if not raw_kwargs:
            return {}, {}
        recognized_step_keys = {
            "methods", "output_mapping", "force_methods", "method_kwargs",
            "twai_kwargs", "dhcp_kwargs", "svrtk_kwargs", "bibsnet_kwargs", "synthseg_kwargs",
            "input_from_step", "output_folder", "input_folder", "description"
        }
        step_overrides = dict(raw_kwargs)
        method_kwargs_raw: Dict[Any, Dict[str, Any]] = step_overrides.pop("method_kwargs", {}) or {}

        for key in list(step_overrides.keys()):
            if key not in recognized_step_keys and (isinstance(key, type) or isinstance(key, str)):
                method_kwargs_raw[key] = step_overrides.pop(key)

        normalized_method_kwargs: Dict[str, Dict[str, Any]] = {}
        for mkey, mval in method_kwargs_raw.items():
            if isinstance(mkey, type):
                name = getattr(mkey, "__name__", str(mkey))
            else:
                name = str(mkey)
            normalized_method_kwargs[name] = mval

        return step_overrides, normalized_method_kwargs

    def _apply_step_overrides(self, pipeline, step_overrides: Dict[Any, Any]) -> None:
        """Apply per-step overrides to already-built pipeline steps."""
        if not step_overrides:
            return

        by_name: Dict[str, Any] = {}
        for key, val in step_overrides.items():
            if hasattr(key, "STEP_NAME"):
                by_name[str(getattr(key, "STEP_NAME"))] = val
            elif hasattr(key, "name"):
                by_name[str(getattr(key, "name"))] = val
            else:
                by_name[str(key)] = val

        try:
            from ..pipeline.pipeline_steps import SegmentationStep
        except Exception:
            SegmentationStep = None  # type: ignore

        for step in pipeline.steps:
            overrides = None
            for cand in (step.name, getattr(step, "STEP_NAME", None)):
                if cand is not None and cand in by_name:
                    overrides = by_name[cand]
                    break
            if overrides is None:
                continue
            if not isinstance(overrides, dict):
                print_warning(f"Skipping non-dict overrides for step '{step.name}'.")
                continue

            if SegmentationStep and isinstance(step, SegmentationStep):
                step_specific, method_kwargs = self._split_segmentation_kwargs(overrides)
                if "methods" in step_specific:
                    step.methods = step_specific.pop("methods")
                if "output_mapping" in step_specific:
                    step.output_mapping = step_specific.pop("output_mapping")
                if "force_methods" in step_specific:
                    step.force_methods = step_specific.pop("force_methods")
                if method_kwargs:
                    step.method_kwargs = method_kwargs
                for attr, val in step_specific.items():
                    if hasattr(step, attr):
                        setattr(step, attr, val)
                    else:
                        print_warning(f"Skipping unknown attribute '{attr}' for step '{step.name}'.")
                continue

            for attr, val in overrides.items():
                if hasattr(step, attr):
                    setattr(step, attr, val)
                else:
                    print_warning(f"Skipping unknown attribute '{attr}' for step '{step.name}'.")

    # =========================================================================
    # Single-step execution methods
    # =========================================================================

    def _perform_step(
        self,
        scan_id: str,
        step_class: type,
        force: bool = False,
        needs_reconstruction: Optional[bool] = None,
        **step_kwargs,
    ) -> bool:
        """Run a single pipeline step class for one scan."""
        step_instance = step_class(**step_kwargs)
        force_steps = [step_class.STEP_NAME] if force else None
        run_kwargs: Dict[str, Any] = {}
        if needs_reconstruction is not None:
            run_kwargs["needs_reconstruction"] = needs_reconstruction
        result = self.run_custom_pipeline(
            scan_id, [step_instance], force_steps, **run_kwargs
        )
        return result["success"]

    def perform_srr(self, scan_id: str, force: bool = False, input_from_step: Optional[str] = None, 
                   input_dir: Optional[str] = None, output_dir: Optional[str] = None, method="nesvor", **kwargs) -> bool:
        """SRR method using pipeline system."""
        from ..pipeline.pipeline_steps import SRRStep
        return self._perform_step(
            scan_id,
            SRRStep,
            force=force,
            needs_reconstruction=self._get_needs_reconstruction(scan_id),
            reconstruction_method=method,
            input_from_step=input_from_step,
            **kwargs,
        )
    
    def perform_surface_extraction(self, scan_id: str, force: bool = False, input_from_step: Optional[str] = None, 
                                  input_dir: Optional[str] = None, output_dir: Optional[str] = None) -> bool:
        """Surface extraction method using pipeline system."""
        from ..pipeline.pipeline_steps import SurfaceExtractionStep
        return self._perform_step(
            scan_id,
            SurfaceExtractionStep,
            force=force,
            input_from_step=input_from_step,
        )
    
    def perform_cortical_features_extraction(self, scan_id: str, force: bool = False, input_from_step: Optional[str] = None, 
                                            input_dir: Optional[str] = None, output_dir: Optional[str] = None) -> bool:
        """Cortical features method using pipeline system."""
        from ..pipeline.pipeline_steps import CorticalFeaturesStep
        return self._perform_step(
            scan_id,
            CorticalFeaturesStep,
            force=force,
            input_from_step=input_from_step,
        )

    def perform_subcortical_features_extraction(self, scan_id: str, force: bool = False, input_from_step: Optional[str] = None, 
                                               input_dir: Optional[str] = None, output_dir: Optional[str] = None) -> bool:
        """Subcortical features method using pipeline system."""
        from ..pipeline.pipeline_steps import SubcorticalFeaturesStep
        return self._perform_step(
            scan_id,
            SubcorticalFeaturesStep,
            force=force,
            input_from_step=input_from_step,
        )

    def run_preprocessing_pipeline(
        self,
        scan_id: str,
        bias_field_correction: bool = True,
        brain_extraction: bool = True,
        brain_volume_extraction: bool = True,
        cropping: bool = False,
        force_steps: Optional[Union[List[Union[str, Any]], str]] = None,
        start_from_step: Optional[Union[str, Any]] = None,
        bias_field_params: Optional[Dict[str, Any]] = None,
        extraction_params: Optional[Dict[str, Any]] = None,
        brain_volume_params: Optional[Dict[str, Any]] = None,
        cropping_params: Optional[Dict[str, Any]] = None,
        stop_on_error: bool = True,
        condition: str = "Neurotypical"
    ) -> Dict[str, Any]:
        """Run a preprocessing pipeline with configurable steps."""
        
        # Normalize force_steps using helper function
        from ...core.pipeline.pipeline_helper import normalize_force_steps, normalize_start_from_step, validate_force_steps
        valid_names = self.get_valid_step_names()
        normalized_force_steps = normalize_force_steps(force_steps, valid_names)
        
        # Normalize start_from_step using helper function
        normalized_start_from_step = normalize_start_from_step(start_from_step)

        # Validate force_steps parameter early
        validation = validate_force_steps(normalized_force_steps, valid_names)
        if not validation["valid"]:
            return {
                "success": False,
                **validation
            }
        
        # Get scan and ensure directories exist
        scan = self._get_scan_info(scan_id)
        self._ensure_dirs_exist(scan.dirs)
        
        # Create preprocessing pipeline
        pipeline = self.create_preprocessing_pipeline(
            scan_id=scan_id,
            bias_field_correction=bias_field_correction,
            brain_extraction=brain_extraction,
            brain_volume_extraction=brain_volume_extraction,
            cropping=cropping,
            bias_field_params=bias_field_params,
            extraction_params=extraction_params,
            brain_volume_params=brain_volume_params,
            cropping_params=cropping_params,
            condition=condition
        )

        # Execute pipeline using unified pipeline function
        from ...core.pipeline.pipeline_helper import execute_pipeline_with_validation
        
        # Use appropriate age description based on scan type
        if self.scan_type == "neonatal":
            age_desc = f"{scan.age.postmenstrual_age:.1f}w PMA"
        else:
            age_desc = f"{scan.age.weeks:.1f}w GA"
        description = f"Preprocessing for scan {scan_id} ({age_desc})"
        return execute_pipeline_with_validation(
            pipeline=pipeline,
            base_dir=os.path.dirname(scan.dirs[InputSequencesStep.STEP_NAME]),
            pipeline_name=f"preprocessing for {scan_id}",
            description=description,
            force_steps=normalized_force_steps,
            start_from_step=normalized_start_from_step,
            stop_on_error=stop_on_error,
            dry_run=False
        )

    # =========================================================================
    # Visualization methods
    # =========================================================================

    def plot(
        self,
        scan_id: str,
        step: Union[str, Any],
        save_path: Optional[str] = None,
        show: bool = True,
        title: Optional[str] = None,
        theme: Optional[str] = None,
        **kwargs
    ):
        """
        Create a visualization for a specific scan and pipeline step.
        
        This is the main entry point for visualizing pipeline outputs.
        
        Args:
            scan_id: ID of the scan to visualize
            step:
                - Single step (class or string): plots *all* visualizable files found in the
                  step output directory (recursively).
                - Dict of {step: plot_config}: plot one or more steps with per-step configuration.

                See `ebgtrack.visualizations.step_plots.plot_step_gallery` for supported
                plot_config keys.

            save_path:
                Optional path to save the figure. When step is a dict (multiple steps),
                save_path must be a directory; figures will be saved as "<step_name>.png".
            show: Whether to display the figure
            title: Optional custom title
            theme: Theme to use ("dark" or "light", default: "dark")
            **kwargs: Additional arguments passed to the plot function
            
        Returns:
            Matplotlib figure
            
        Example:
            >>> subject.fetal.plot(scan_id="scan_01", step=SRRStep)
            >>> subject.fetal.plot(scan_id="scan_01", step="segmentation")
            >>> subject.fetal.plot(scan_id="scan_01", step="srr", save_path="output.png", theme="light")

            Plot all artifacts for multiple steps with per-step config:
            >>> subject.fetal.plot(
            ...     scan_id="scan_01",
            ...     step={
            ...         "segmentation": {"include": ["**/*.nii.gz"], "max_files": 12},
            ...         "srr": {"mode": "classic"},
            ...     },
            ... )
            
        Available steps:
            - SRR / "srr" / "super_resolution": Three orthogonal views
            - "segmentation" / "seg": Color-coded tissue segmentation
            - "mask" / "mask_extraction": Brain mask overlay
            - "structures": Individual brain structures
            - "surface": Surface meshes
            - "cortical" / "cortical_features": Cortical feature maps
            - "subcortical" / "subcortical_features": Subcortical volumes
            - "input" / "input_sequences": Input sequence mosaic
            - "bias_field" / "bfc": Bias field correction
            - "crop" / "cropping": Cropped volumes
            - "atlas" / "atlas_registration" / "registration" / "reg": Atlas-registered volume
        """
        from ...visualizations.plotter import SubjectPlotter
        from ...visualizations.style import EBGTrackStyle, ThemeType
        
        # Create style with specified theme
        if theme:
            style = EBGTrackStyle(ThemeType(theme.lower()))
        else:
            style = EBGTrackStyle()
        
        # Create plotter and generate visualization
        plotter = SubjectPlotter(self, style=style)
        
        return plotter.plot(
            scan_id=scan_id,
            step=step,
            save_path=save_path,
            show=show,
            title=title,
            **kwargs
        )
    
    def plot_all_scans(
        self,
        step: Union[str, Any],
        save_path: Optional[str] = None,
        show: bool = True,
        title: Optional[str] = None,
        theme: Optional[str] = None,
        **kwargs
    ):
        """
        Create a comparison visualization of the same step across all scans.
        
        Args:
            step: Pipeline step class or string name
            save_path: Optional path to save the figure
            show: Whether to display the figure
            title: Optional custom title
            theme: Theme to use ("dark" or "light")
            **kwargs: Additional arguments
            
        Returns:
            Matplotlib figure
        """
        from ...visualizations.plotter import SubjectPlotter
        from ...visualizations.style import EBGTrackStyle, ThemeType
        
        if theme:
            style = EBGTrackStyle(ThemeType(theme.lower()))
        else:
            style = EBGTrackStyle()
        
        plotter = SubjectPlotter(self, style=style)
        
        return plotter.plot_all_scans(
            step=step,
            save_path=save_path,
            show=show,
            title=title,
            **kwargs
        )
    
    def get_available_visualizations(self, scan_id: str) -> List[str]:
        """
        Get list of pipeline steps that have data available for visualization.
        
        Args:
            scan_id: ID of the scan to check
            
        Returns:
            List of step names with available data for visualization
        """
        from ...visualizations.plotter import ScanPlotter
        
        scan = self._get_scan_info(scan_id)
        plotter = ScanPlotter(scan)
        
        return plotter.available_steps()