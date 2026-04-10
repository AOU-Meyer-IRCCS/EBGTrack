from typing import List, Optional, Dict, Any, Tuple
import os
import glob
from pathlib import Path
import numpy as np
from ..core.pipeline import (
    PipelineStep, 
    ConditionalStep, 
    StepResult, 
    InputRequirement, 
    OutputRequirement,
    OutputFinder,
    InputSequencesStep
)
from ..utils.print_utils import (
    print_error,
    print_warning,
    print_success,
    print_progress,
    print_file
)

from ..core.pipeline.pipeline_helper import (
    missing_required_inputs,
    requirement_files,
    first_nonempty,
    flatten_outputs,
)


class BiasFieldCorrectionStep(ConditionalStep):
    """Bias field correction preprocessing step using ANTsPyX N4."""
    
    STEP_NAME = "preprocessing_bias_field_correction"
    allowed_as_analysis_start_step = True
    
    def __init__(
        self, 
        n_proc_n4: int = 32,
        skip: bool = False,
        **kwargs
    ):
        """
        Initialize bias field correction step.
        
        Args:
            n_proc_n4: Number of threads for the underlying ITK/ANTs code (best-effort)
            skip: If True, skip this step
            **kwargs: ANTsPyX N4 parameters (e.g., shrink_factor, convergence, rescale_intensities)
        """
        super().__init__(
            self.STEP_NAME, 
            "Bias Field Correction", 
            output_folder=f"preprocessing/bias_field_correction"
        )
        self.n_proc_n4 = n_proc_n4
        self.skip = skip
        self.additional_params = kwargs
        
    def should_execute(self) -> bool:
        """Only run if not skipped."""
        return not self.skip
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="input_sequences",
                file_pattern="*.nii.gz",
                source_step=InputSequencesStep.STEP_NAME,
                description="Input fetal brain scan files"
            ),
            InputRequirement(
                name="input_sequences_alt",
                file_pattern="*.nii",
                source_step=InputSequencesStep.STEP_NAME,
                required=False,
                description="Alternative input format"
            )
        ]
        
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="bias_corrected_volumes",
                file_pattern="*_bfc.nii.gz",
                description="Bias field corrected volumes"
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute bias field correction."""
        try:
            from ..preprocessing.bias_field import correct_bias_field

            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing input files for bias field correction: {missing_files}"
                )
            
            input_gz = requirement_files(requirements, "input_sequences")
            input_nii = requirement_files(requirements, "input_sequences_alt")
            input_files = first_nonempty(input_gz, input_nii)
            
            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No input files found for bias field correction"
                )
            
            print_progress(f"Performing bias field correction on {len(input_files)} files...")
            
            # Run bias field correction
            success, output_files = correct_bias_field(
                input_stacks=input_files,
                output_dir=output_dir,
                n_proc_n4=self.n_proc_n4,
                **self.additional_params
            )
            
            if success and output_files:
                # Create outputs mapping from list of files
                outputs = flatten_outputs({"bias_corrected_volumes": output_files})
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={
                        "input_count": len(input_files),
                        "output_count": len(output_files),
                        "n_proc_n4": self.n_proc_n4
                    }
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Bias field correction failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Bias field correction error: {str(e)}"
            )


class PreprocessingBrainMaskExtractionStep(ConditionalStep):
    """Brain mask extraction step for preprocessing - scan type agnostic."""
    
    STEP_NAME = "preprocessing_brain_mask"
    
    def __init__(
        self,
        method: str = "auto",  # Auto-select based on scan_type
        dilate_iterations: int = 5,
        dilate_selem: Optional[np.ndarray] = None,
        keep_largest_component: bool = True,
        device: int = 0,
        batch_size_seg: int = 32,
        dilation_radius_seg: float = 5.0,
        threshold_small_seg: float = 0.01,
        background_threshold: float = 0.0,
        otsu_thresholding: bool = False,
        stacks_intersection: bool = False,
        no_augmentation_seg: bool = False,
        threshold: Optional[float] = None,
        skip: bool = False,
        **kwargs
    ):
        """
        Initialize brain mask extraction step.
        
        Args:
            method: Extraction method ('fetal-bet', 'nesvor', 'niftymic', 'hd-bet', or 'auto' for scan_type-based selection)
            dilate_iterations: Number of dilation iterations for post-processing
            keep_largest_component: Whether to keep only the largest connected component
            device: Device ID (GPU >= 0, CPU < 0)
            batch_size_seg: Batch size for segmentation
            dilation_radius_seg: Dilation radius for segmentation
            threshold_small_seg: Threshold for small components
            background_threshold: Background threshold value
            otsu_thresholding: Whether to apply Otsu thresholding
            stacks_intersection: Whether to use intersection of stacks
            no_augmentation_seg: Disable augmentation during segmentation
            threshold: Probability threshold for fetal-bet brain class (None=argmax, lower values like 0.3-0.4 include more voxels)
            skip: If True, skip this step
            **kwargs: Additional parameters
        """
        super().__init__(
            self.STEP_NAME,
            "Brain Mask Extraction (Preprocessing)",
            output_folder=f"preprocessing/brain_mask"
        )
        self.method = method
        self.dilate_iterations = dilate_iterations
        self.dilate_selem = dilate_selem
        self.keep_largest_component = keep_largest_component
        self.device = device
        self.batch_size_seg = batch_size_seg
        self.dilation_radius_seg = dilation_radius_seg
        self.threshold_small_seg = threshold_small_seg
        self.background_threshold = background_threshold
        self.otsu_thresholding = otsu_thresholding
        self.stacks_intersection = stacks_intersection
        self.no_augmentation_seg = no_augmentation_seg
        self.threshold = threshold
        self.skip = skip
        self.additional_params = kwargs
        
    def should_execute(self) -> bool:
        """Only run if not skipped."""
        return not self.skip
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="corrected_stacks",
                file_pattern="*_bfc.nii.gz",
                source_step=BiasFieldCorrectionStep.STEP_NAME,
                required=False,
                description="Bias-corrected input stacks"
            ),
            InputRequirement(
                name="raw_stacks",
                file_pattern="*.nii.gz",
                source_step=InputSequencesStep.STEP_NAME,
                exclude_pattern="*_mask.nii.gz",
                required=True,
                description="Raw input stacks (fallback if no bias correction)"
            )
        ]
        
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="brain_masks",
                file_pattern="*_mask.nii.gz",
                description="Brain masks for each input stack"
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute brain mask extraction."""
        try:
            from ..reconstruction.extraction import extract_brain_mask

            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing input files for brain mask extraction: {missing_files}"
                )
            
            corrected = requirement_files(requirements, "corrected_stacks")
            raw = requirement_files(requirements, "raw_stacks")
            input_files = first_nonempty(corrected, raw)
            
            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No input files found for brain mask extraction"
                )
            
            # Get scan_type from pipeline config
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            
            # Auto-select method based on scan_type if method is 'auto'
            method = self.method
            if method == "auto":
                method = "fetal-bet" if scan_type == "fetal" else "hd-bet"
            
            print_progress(f"Performing brain mask extraction on {len(input_files)} files using {method} (scan_type: {scan_type})...")
            
            # Prepare kwargs for nesvor method
            extraction_kwargs = {}
            if method == "nesvor":
                extraction_kwargs = {
                    "device": self.device,
                    "batch_size_seg": self.batch_size_seg,
                    "dilation_radius_seg": self.dilation_radius_seg,
                    "threshold_small_seg": self.threshold_small_seg,
                    "background_threshold": self.background_threshold,
                    "otsu_thresholding": self.otsu_thresholding,
                    "stacks_intersection": self.stacks_intersection,
                    "no_augmentation_seg": self.no_augmentation_seg,
                }
                extraction_kwargs.update(self.additional_params)
            elif method == "fetal-bet":
                # Fetal-BET is a Dockerized model; keep args minimal and allow overrides.
                extraction_kwargs = {
                    "device": self.device,
                    # Upstream weights are stored with DataParallel prefix ('module.'),
                    # so we need to trigger DataParallel in the container (n_gpu > 1).
                    "n_gpu": 2,
                }
                # Add threshold if provided for more inclusive segmentation
                if self.threshold is not None:
                    extraction_kwargs["threshold"] = self.threshold
                extraction_kwargs.update(self.additional_params)
            
         
            # Run brain extraction
            mask_files = extract_brain_mask(
                input_files=input_files,
                output_dir=output_dir,
                method=method,
                dilate_iterations=self.dilate_iterations,
                dilate_selem=self.dilate_selem,
                keep_largest_component=self.keep_largest_component,
                overwrite=True,
                **extraction_kwargs
            )
            
            if mask_files:
                outputs = flatten_outputs({"brain_masks": mask_files})
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={
                        "method": method,
                        "scan_type": scan_type,
                        "input_count": len(input_files),
                        "output_count": len(mask_files),
                        "dilate_iterations": self.dilate_iterations
                    }
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Brain mask extraction failed to generate masks"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Brain mask extraction error: {str(e)}"
            )


class RegistrationStep(ConditionalStep):
    """Registration step using Nesvor."""
    
    STEP_NAME = "preprocessing_registration"
    allowed_as_analysis_start_step = True

    def __init__(
        self,
        registration: str = "svort",
        svort_version: str = "v2",
        scanner_space: bool = False,
        device: int = 0,
        background_threshold: float = 0.0,
        otsu_thresholding: bool = False,
        stacks_intersection: bool = False,
        skip: bool = False,
        **kwargs
    ):
        """
        Initialize registration step.
        
        Args:
            registration: Registration method ('svort', 'stack')
            svort_version: Version of SVoRT model ('v1', 'v2')
            scanner_space: Perform registration in scanner space
            device: Device ID (GPU >= 0, CPU < 0)
            background_threshold: Background threshold value
            otsu_thresholding: Whether to apply Otsu thresholding
            stacks_intersection: Whether to use intersection of stacks
            skip: If True, skip this step
            **kwargs: Additional parameters
        """
        super().__init__(
            self.STEP_NAME,
            "Stack Registration",
            output_folder=f"preprocessing/registration"
        )
        self.registration = registration
        self.svort_version = svort_version
        self.scanner_space = scanner_space
        self.device = device
        self.background_threshold = background_threshold
        self.otsu_thresholding = otsu_thresholding
        self.stacks_intersection = stacks_intersection
        self.skip = skip
        self.additional_params = kwargs
        
    def should_execute(self) -> bool:
        """Only run if not skipped."""
        return not self.skip
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="corrected_stacks",
                file_pattern="*_bfc.nii.gz",
                source_step=BiasFieldCorrectionStep.STEP_NAME,
                required=False,
                description="Bias-corrected input stacks"
            ),
            InputRequirement(
                name="raw_stacks",
                file_pattern="*.nii.gz",
                source_step=InputSequencesStep.STEP_NAME,
                exclude_pattern="*_mask.nii.gz",
                required=True,
                description="Raw input stacks (fallback if no bias correction)"
            ),
            InputRequirement(
                name="stack_masks",
                file_pattern="*_mask.nii.gz",
                source_step=PreprocessingBrainMaskExtractionStep.STEP_NAME,
                required=False,
                description="Brain masks for stacks"
            )
        ]
        
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="registered_slices",
                file_pattern="*.nii.gz",
                description="Registered slices"
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute registration."""
        try:
            from ..reconstruction.registration import register_stacks

            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing input files for registration: {missing_files}"
                )

            corrected = requirement_files(requirements, "corrected_stacks")
            raw = requirement_files(requirements, "raw_stacks")
            input_files = first_nonempty(corrected, raw)
            
            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No input files found for registration"
                )
            
            mask_files = requirement_files(requirements, "stack_masks")
            
            # Sort both lists alphabetically to ensure proper alignment
            input_files.sort()
            if mask_files:
                mask_files.sort()

            if mask_files and len(mask_files) != len(input_files):
                print_warning(
                    f"Mismatch: {len(input_files)} stacks but {len(mask_files)} masks. "
                    "Ignoring masks for registration."
                )
                mask_files = []
            
            print_progress(f"Performing registration on {len(input_files)} stacks...")
            if mask_files:
                print_progress(f"Using {len(mask_files)} masks for registration")
            
            # Run registration
            success, output_slices_dir = register_stacks(
                input_stacks=input_files,
                output_slices_dir=output_dir,
                stack_masks=mask_files if mask_files else None,
                registration=self.registration,
                svort_version=self.svort_version,
                scanner_space=self.scanner_space,
                device=self.device,
                background_threshold=self.background_threshold,
                otsu_thresholding=self.otsu_thresholding,
                stacks_intersection=self.stacks_intersection,
                **self.additional_params
            )
            
            if success and output_slices_dir:
                # Count output slices
                output_files = glob.glob(os.path.join(output_slices_dir, "*.nii.gz"))
                outputs = flatten_outputs({"registered_slices": output_files})
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={
                        "registration_method": self.registration,
                        "svort_version": self.svort_version,
                        "input_count": len(input_files),
                        "output_count": len(output_files),
                        "scanner_space": self.scanner_space
                    }
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Registration failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Registration error: {str(e)}"
            )


class CroppingStep(ConditionalStep):
    """Cropping step to crop volumes to a centered bounding box."""
    
    STEP_NAME = "preprocessing_cropping"
    allowed_as_analysis_start_step = True

    def __init__(
        self,
        bbox_size: Tuple[int, int, int] = (224, 224, 224),
        center_on_mask: bool = True,
        highres_planes_only: bool = True,
        overwrite: bool = True,
        skip: bool = False,
        **kwargs
    ):
        """
        Initialize cropping step.
        
        Args:
            bbox_size: Desired bounding box size as (x, y, z). Default: (224, 224, 224)
            center_on_mask: If True, center crop on mask's center of mass
            highres_planes_only: If True, crop only high-resolution plane axes (for fetal MRI). Default: True
            overwrite: If True, overwrite existing cropped files
            skip: If True, skip this step
            **kwargs: Additional parameters
        """
        super().__init__(
            self.STEP_NAME,
            "Volume Cropping",
            output_folder=f"preprocessing/cropping"
        )
        self.bbox_size = bbox_size
        self.center_on_mask = center_on_mask
        self.highres_planes_only = highres_planes_only
        self.overwrite = overwrite
        self.skip = skip
        self.additional_params = kwargs
        
    def should_execute(self) -> bool:
        """Only run if not skipped."""
        return not self.skip
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="extracted_brains",
                file_pattern="*.nii.gz",
                source_step=PreprocessingBrainVolumeExtractionStep.STEP_NAME,
                required=False,
                description="Extracted brain volumes to crop (preferred)"
            ),
            InputRequirement(
                name="bias_corrected_volumes",
                file_pattern="*_bfc.nii.gz",
                source_step=BiasFieldCorrectionStep.STEP_NAME,
                required=False,
                description="Bias-corrected volumes fallback when extraction is skipped"
            ),
            InputRequirement(
                name="raw_volumes",
                file_pattern="*.nii.gz",
                source_step=None,
                source_folder=InputSequencesStep.STEP_NAME,
                exclude_pattern="*_mask.nii.gz",
                required=False,
                description="Raw input volumes fallback when no preprocessing outputs exist"
            )
        ]
        
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="cropped_volumes",
                file_pattern="*_cropped.nii.gz",
                description="Cropped brain volumes"
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute volume cropping."""
        try:
            from ..preprocessing.cropping import crop_volumes

            # Prefer extracted brains, fallback to bias-corrected, then raw inputs
            input_files = first_nonempty(
                requirement_files(requirements, "extracted_brains"),
                requirement_files(requirements, "bias_corrected_volumes"),
                requirement_files(requirements, "raw_volumes"),
            )

            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No suitable inputs found for cropping (expected brain-extracted, bias-corrected, or raw volumes)"
                )
            
            print_progress(f"Cropping {len(input_files)} extracted brain volumes to bbox {self.bbox_size}...")
            
            # Run cropping
            cropped_files = crop_volumes(
                input_files=input_files,
                output_dir=output_dir,
                bbox_size=self.bbox_size,
                center_on_mask=self.center_on_mask,
                highres_planes_only=self.highres_planes_only,
                overwrite=self.overwrite,
                **self.additional_params
            )
            
            if cropped_files:
                outputs = flatten_outputs({"cropped_volumes": cropped_files})
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={
                        "input_count": len(input_files),
                        "output_count": len(cropped_files),
                        "bbox_size": self.bbox_size,
                        "center_on_mask": self.center_on_mask
                    }
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Cropping failed to generate output files"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Cropping error: {str(e)}"
            )


class PreprocessingBrainVolumeExtractionStep(ConditionalStep):
    """Extract brain volumes by applying masks to bias-corrected volumes - scan type agnostic."""
    
    STEP_NAME = "preprocessing_brain_extraction"
    allowed_as_analysis_start_step = True

    def __init__(
        self,
        skip: bool = False,
        **kwargs
    ):
        """
        Initialize brain volume extraction step.
        
        Args:
            skip: If True, skip this step
            **kwargs: Additional parameters
        """
        super().__init__(
            self.STEP_NAME,
            "Brain Volume Extraction (Preprocessing)",
            output_folder=f"preprocessing/brain_extraction"
        )
        self.skip = skip
        self.additional_params = kwargs
        
    def should_execute(self) -> bool:
        """Only run if not skipped."""
        return not self.skip
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="corrected_stacks",
                file_pattern="*_bfc.nii.gz",
                source_step=BiasFieldCorrectionStep.STEP_NAME,
                required=False,
                description="Bias-corrected volumes to extract brains from"
            ),
            InputRequirement(
                name="raw_stacks",
                file_pattern="*.nii.gz",
                source_step=InputSequencesStep.STEP_NAME,
                exclude_pattern="*_mask.nii.gz",
                required=True,
                description="Raw input stacks (fallback if no bias correction)"
            ),
            InputRequirement(
                name="brain_masks",
                file_pattern="*_mask.nii.gz",
                source_step=PreprocessingBrainMaskExtractionStep.STEP_NAME,
                description="Brain masks to apply"
            )
        ]
        
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="extracted_brains",
                file_pattern="*_brain.nii.gz",
                description="Extracted brain volumes"
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute brain volume extraction using masks."""
        try:
            import nibabel as nib
            from ..utils.io import load_nifti

            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing inputs for brain volume extraction: {missing_files}"
                )

            corrected = requirement_files(requirements, "corrected_stacks")
            raw = requirement_files(requirements, "raw_stacks")
            input_files = first_nonempty(corrected, raw)
            mask_files = requirement_files(requirements, "brain_masks")
            
            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No input volumes found for brain extraction"
                )
            
            if not mask_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No brain masks found for extraction"
                )
            
            # Sort both lists to align volumes with masks
            input_files.sort()
            mask_files.sort()
            
            if len(input_files) != len(mask_files):
                print_warning(
                    f"Mismatch: {len(input_files)} volumes but {len(mask_files)} masks. "
                    "Will process only matching pairs."
                )
            
            print_progress(f"Extracting brains from {min(len(input_files), len(mask_files))} volumes...")
            
            # Process each volume-mask pair
            extracted_files = []
            for i, (volume_file, mask_file) in enumerate(zip(input_files, mask_files)):
                # Get base name from volume file
                base_name = Path(Path(volume_file).stem).stem  # Remove .nii.gz
                # Remove _bfc suffix if present
                if base_name.endswith("_bfc"):
                    base_name = base_name[:-4]
                
                output_file = os.path.join(output_dir, f"{base_name}_brain.nii.gz")
                
                print_progress(f"  Processing {os.path.basename(volume_file)} with mask {os.path.basename(mask_file)}")
                
                # Load volume and mask
                volume_data, volume_img = load_nifti(volume_file)
                
                mask_data, mask_img = load_nifti(mask_file)
                
                # Apply mask (element-wise multiplication)
                brain_data = volume_data * (mask_data > 0)
                
                # Create new image with extracted brain
                brain_img = nib.Nifti1Image(brain_data, volume_img.affine, volume_img.header)
                
                # Save
                nib.save(brain_img, output_file)
                print_file(f"  Saved extracted brain to: {output_file}")
                
                extracted_files.append(output_file)
            
            if extracted_files:
                outputs = flatten_outputs({"extracted_brains": extracted_files})
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={
                        "input_count": len(input_files),
                        "mask_count": len(mask_files),
                        "output_count": len(extracted_files)
                    }
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No brain volumes were extracted"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Brain volume extraction error: {str(e)}"
            )
