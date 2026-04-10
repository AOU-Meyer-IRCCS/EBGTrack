"""
Concrete pipeline step implementations for brain image processing.
"""
from typing import List, Dict, Any, Optional, TYPE_CHECKING
import os
import glob
import shutil
import traceback
from pathlib import Path


from .pipeline import PipelineStep, ConditionalStep, StepResult
from .requirements import InputRequirement, OutputRequirement, OutputFinder
from .pipeline_helper import missing_required_inputs, flatten_outputs
from ...utils.print_utils import *


def is_allowed_analysis_external_start_step(step) -> bool:
    if TYPE_CHECKING:
        from .pipeline import PipelineStep
        if not isinstance(step, PipelineStep):
            raise ValueError("step must be an instance of PipelineStep")
    return getattr(step, "allowed_as_analysis_start_step", False)

class InputSequencesStep(PipelineStep):
    """
    Input sequences step - represents the initial input data.
    
    This step has no actual processing, it just defines where
    the input sequences are located and what files are expected.
    """
    
    STEP_NAME = "input_sequences"
    allowed_as_analysis_start_step = True
    
    def __init__(self, **kwargs):
        super().__init__(self.STEP_NAME, "Input Sequences", output_folder=self.STEP_NAME, **kwargs)
    
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        """Input sequences step has no input requirements."""
        return []
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        """Define what files are expected in input_sequences."""
        return [
            OutputRequirement(
                name="input_sequences",
                file_pattern="*.nii.gz",
                description="NIfTI compressed brain scan sequences",
                is_primary=True,
                min_files=1
            ),
            OutputRequirement(
                name="input_sequences_alt",
                file_pattern="*.nii",
                description="NIfTI uncompressed brain scan sequences",
                critical=False,
                is_primary=False
            )
        ]
    
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """
        Input sequences step doesn't execute anything.
        It just validates that input files exist.
        """
        # Find available files
        outputs = self.__class__.find_outputs(output_dir)
        
        if outputs and any(outputs.values()):
            flattened = flatten_outputs(outputs)
            return StepResult(
                success=True,
                outputs=flattened,
                metadata={"file_count": len(flattened)}
            )
        else:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message="No input sequences found"
            )

class SRRStep(ConditionalStep):
    """Super Resolution Reconstruction step."""
    
    STEP_NAME = "brain_srr"
    allowed_as_analysis_start_step = False

    def __init__(self, reconstruction_method: str = "nesvor", **kwargs):
        super().__init__(self.STEP_NAME, "Super Resolution Reconstruction", output_folder=self.STEP_NAME, **kwargs)
        self.reconstruction_method = reconstruction_method

    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="input_sequences",
                file_pattern="*.nii.gz",
                source_step=InputSequencesStep.STEP_NAME,
                source_folder=InputSequencesStep.STEP_NAME,
                description="Input brain scan sequences for reconstruction",
                required=True,
                min_files=1
            ),
            InputRequirement(
                name="input_sequences_alt",
                file_pattern="*.nii",
                source_step=InputSequencesStep.STEP_NAME,
                source_folder=InputSequencesStep.STEP_NAME,
                description="Alternative input format (uncompressed NIfTI)",
                required=False
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        """Define what this step produces."""
        return [
            OutputRequirement(
                name="reconstructed_volume",
                file_pattern="*.nii.gz",
                description="Reconstructed brain volume",
                is_primary=True,
                min_files=1
            ),
            OutputRequirement(
                name="nesvor_output",
                file_pattern="nesvor_output/*.nii.gz",
                description="NeSVoR method output",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="niftymic_output",
                file_pattern="niftymic_output/**/*.nii.gz",
                description="NiftyMIC method output",
                critical=False,
                is_primary=False
            )
        ]
        
    def should_execute(self) -> bool:
        """Only run SRR if reconstruction is needed."""
        return True
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute SRR using the new method-based architecture."""
        try:
            from ...reconstruction.super_resolution import perform_srr
            
            # Get configuration from pipeline
            needs_reconstruction = self.get_pipeline_config("needs_reconstruction", True)
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            
            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing input files for SRR: {missing_files}"
                )

            input_files: List[str] = []
            for req in requirements:
                if req.found and req.found_files:
                    input_files.extend(req.found_files)

            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No input files found for SRR"
                )
            
            # Force reconstruction if we have multiple input files (stacks that need to be reconstructed into one volume)
            # Otherwise downstream steps expecting a single volume will fail
            force_reconstruction = len(input_files) > 1
            should_reconstruct = needs_reconstruction or force_reconstruction
            
            # Perform reconstruction using new method-based system
            if should_reconstruct:
                if force_reconstruction and not needs_reconstruction:
                    print_progress(f"Multiple input files detected ({len(input_files)}), forcing reconstruction to produce single volume")
                print_progress(f"Performing SRR reconstruction with method '{self.reconstruction_method}'")
                success = perform_srr(
                    input_files=input_files,
                    output_dir=output_dir,
                    reconstruction_method=self.reconstruction_method,
                    scan_type=scan_type,
                    force_methods=[self.reconstruction_method]  # Ensure method runs
                )
            else:
                print_progress(f"Single input file detected, copying without reconstruction.")
                os.makedirs(output_dir, exist_ok=True)
                for file in input_files:
                    print_file(f"Copying file {file} to {output_dir}")
                    shutil.copy(file, output_dir)                    
                success = True

            if success:
                # Find actual output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                result_outputs = flatten_outputs(outputs_dict)
                
                return StepResult(
                    success=True,
                    outputs=result_outputs,
                    metadata={"method": self.reconstruction_method, "input_count": len(input_files)}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="SRR reconstruction failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"SRR execution error: {str(e)}"
            )


class BrainMaskExtractionStep(PipelineStep):
    """Brain mask extraction step - scan type agnostic."""
    
    STEP_NAME = "brain_mask"
    allowed_as_analysis_start_step = False
    
    def __init__(self, method: str = "auto", dilate_iterations: int = 5, force: bool = False, **kwargs):
        super().__init__(self.STEP_NAME, "Brain Mask Extraction", output_folder=self.STEP_NAME, **kwargs)
        self.method = method
        self.dilate_iterations = dilate_iterations
        self.force = force
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="brain_srr",
                file_pattern="*.nii.gz",
                source_step=SRRStep.STEP_NAME,
                source_folder=SRRStep.STEP_NAME,
                description="Reconstructed brain volume from SRR",
                required=True,
                min_files=1,
                max_files=1
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        """Define outputs for brain mask extraction."""
        return [
            OutputRequirement(
                name="brain_mask",
                file_pattern="*_mask.nii.gz",
                description="Extracted brain mask",
                is_primary=True
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute brain mask extraction using existing extraction module."""
        try:
            from ...reconstruction.extraction import binarize_mask, extract_brain_mask
            
            # Get configuration from pipeline
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            needs_reconstruction = self.get_pipeline_config("needs_reconstruction", True)
            
            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing input files for brain mask extraction: {missing_files}"
                )

            input_files: List[str] = []
            for req in requirements:
                if req.found and req.name == "brain_srr" and req.found_files:
                    input_files.extend(req.found_files)

            if not input_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="No input files found for brain mask extraction"
                )
            
            # Check if preprocessing masks exist and can be reused
            if not needs_reconstruction and not self.force:
                # Try to find preprocessing masks
                preprocessing_mask_dir = output_dir.replace("/brain_mask", "/preprocessing/brain_mask")
                if os.path.exists(preprocessing_mask_dir):
                    import glob
                    preprocessing_masks = glob.glob(os.path.join(preprocessing_mask_dir, "*_mask.nii.gz"))
                    if preprocessing_masks:
                        print_progress(f"Found {len(preprocessing_masks)} preprocessing masks, copying them instead of regenerating...")
                        os.makedirs(output_dir, exist_ok=True)
                        for mask_file in preprocessing_masks:
                            shutil.copy(mask_file, output_dir)
                            print_file(f"Copied {os.path.basename(mask_file)} from preprocessing")
                        
                        outputs_dict = self.__class__.find_outputs(output_dir)
                        outputs = flatten_outputs(outputs_dict)
                        
                        return StepResult(
                            success=True,
                            outputs=outputs,
                            metadata={"method": "copied_from_preprocessing", "scan_type": scan_type}
                        )
            
            # Generate masks using scan_type-specific method
            if scan_type == "fetal":
                success = binarize_mask(
                    input_files=input_files,
                    output_dir=output_dir,
                    overwrite=self.force
                )
            else:  # neonatal
                success = extract_brain_mask(
                    input_files=input_files,
                    output_dir=output_dir,
                    method="hd-bet",
                    dilate_iterations=self.dilate_iterations,
                    overwrite=self.force
                )
            
            if success:
                # Find output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                outputs = flatten_outputs(outputs_dict)
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={"method": self.method, "scan_type": scan_type}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Brain mask extraction failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Brain mask extraction error: {str(e)}"
            )


class BrainVolumeExtractionStep(PipelineStep):
    """Brain volume extraction step - applies mask to SRR volume."""
    
    STEP_NAME = "brain_extraction"
    allowed_as_analysis_start_step = True
    
    def __init__(self, force: bool = False, **kwargs):
        super().__init__(self.STEP_NAME, "Brain Volume Extraction", output_folder=self.STEP_NAME, **kwargs)
        self.force = force
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="brain_srr",
                file_pattern="*.nii.gz",
                source_step=SRRStep.STEP_NAME,
                source_folder=SRRStep.STEP_NAME,
                description="Reconstructed brain volume from SRR",
                required=True,
                min_files=1,
                max_files=1
            ),
            InputRequirement(
                name="brain_mask",
                file_pattern="*_mask.nii.gz",
                source_step=BrainMaskExtractionStep.STEP_NAME,
                source_folder=BrainMaskExtractionStep.STEP_NAME,
                description="Brain mask to apply",
                required=True
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        """Define outputs for brain volume extraction."""
        return [
            OutputRequirement(
                name="brain_volume",
                file_pattern="*_brain.nii.gz",
                description="Extracted brain volume",
                is_primary=True
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute brain volume extraction by applying mask."""
        try:
            import nibabel as nib
            from ...utils.io import load_nifti
            
            # Get configuration from pipeline
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            needs_reconstruction = self.get_pipeline_config("needs_reconstruction", True)
            
            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing input files for brain volume extraction: {missing_files}"
                )

            input_file = None
            mask_file = None
            for req in requirements:
                if req.found and req.found_files:
                    if req.name == "brain_srr":
                        input_file = req.found_files[0]
                    elif req.name == "brain_mask":
                        mask_file = req.found_files[0]

            if not input_file or not mask_file:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Missing required brain volume or mask file"
                )
            
            # Check if preprocessing brain extraction exists and can be reused
            if not needs_reconstruction and not self.force:
                preprocessing_brain_dir = output_dir.replace("/brain_extraction", "/preprocessing/brain_extraction")
                if os.path.exists(preprocessing_brain_dir):
                    import glob
                    preprocessing_brains = glob.glob(os.path.join(preprocessing_brain_dir, "*_brain.nii.gz"))
                    if preprocessing_brains:
                        print_progress(f"Found {len(preprocessing_brains)} preprocessing brain volumes, copying them instead of regenerating...")
                        os.makedirs(output_dir, exist_ok=True)
                        for brain_file in preprocessing_brains:
                            shutil.copy(brain_file, output_dir)
                            print_file(f"Copied {os.path.basename(brain_file)} from preprocessing")
                        
                        outputs_dict = self.__class__.find_outputs(output_dir)
                        outputs = flatten_outputs(outputs_dict)
                        
                        return StepResult(
                            success=True,
                            outputs=outputs,
                            metadata={"method": "copied_from_preprocessing", "scan_type": scan_type}
                        )
            
            # Apply mask to volume
            print_progress(f"Applying mask to brain volume...")
            os.makedirs(output_dir, exist_ok=True)
            
            # Get base name from input file
            base_name = Path(Path(input_file).stem).stem  # Remove .nii.gz
            output_file = os.path.join(output_dir, f"{base_name}_brain.nii.gz")
            
            # Load volume and mask
            volume_data, volume_img = load_nifti(input_file)
            mask_data, mask_img = load_nifti(mask_file)
            
            # Apply mask (element-wise multiplication)
            brain_data = volume_data * (mask_data > 0)
            
            # Create new image with extracted brain
            brain_img = nib.Nifti1Image(brain_data, volume_img.affine, volume_img.header)
            
            # Save
            nib.save(brain_img, output_file)
            print_file(f"Saved extracted brain to: {output_file}")
            
            outputs_dict = self.__class__.find_outputs(output_dir)
            outputs = flatten_outputs(outputs_dict)
            
            return StepResult(
                success=True,
                outputs=outputs,
                metadata={"scan_type": scan_type}
            )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Brain volume extraction error: {str(e)}"
            )



class SegmentationStep(PipelineStep):
    """Brain segmentation step with multiple methods."""
    
    STEP_NAME = "brain_segmentation"
    allowed_as_analysis_start_step = False

    def __init__(self, methods: Optional[List[Any]] = None, 
                 output_mapping: Optional[Dict[str, Any]] = None, 
                 force_methods: Optional[List[Any]] = None,
                 method_kwargs: Optional[Dict[Any, Dict[str, Any]]] = None,
                 twai_kwargs: Optional[Dict[str, Any]] = None,
                 dhcp_kwargs: Optional[Dict[str, Any]] = None,
                 svrtk_kwargs: Optional[Dict[str, Any]] = None,
                 bibsnet_kwargs: Optional[Dict[str, Any]] = None,
                 synthseg_kwargs: Optional[Dict[str, Any]] = None,
                 **kwargs):
        super().__init__(self.STEP_NAME, "Brain Segmentation", output_folder=self.STEP_NAME, **kwargs)
        self.methods = methods or []       
        self.force_methods = force_methods or []
        self.output_mapping = output_mapping or {}
        self.method_kwargs = method_kwargs or {}
        self.twai_kwargs = twai_kwargs or {}
        self.dhcp_kwargs = dhcp_kwargs or {}
        self.svrtk_kwargs = svrtk_kwargs or {}
        self.bibsnet_kwargs = bibsnet_kwargs or {}
        self.synthseg_kwargs = synthseg_kwargs or {}
    
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="brain_image",
                file_pattern="*_brain.nii.gz",
                source_step=BrainVolumeExtractionStep.STEP_NAME,
                source_folder=BrainVolumeExtractionStep.STEP_NAME,
                description="Brain volume for segmentation",
                required=True
            ),
            InputRequirement(
                name="brain_mask",
                file_pattern="*_mask.nii.gz",
                source_step=BrainMaskExtractionStep.STEP_NAME,
                source_folder=BrainMaskExtractionStep.STEP_NAME,
                description="Brain mask for segmentation",
                required=True
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="segmentation",
                file_pattern="segmentation.nii.gz",
                description="Main segmentation output",
                is_primary=True
            ),
            OutputRequirement(
                name="hemispheric",
                file_pattern="hemispheric.nii.gz",
                description="Hemispheric segmentation",
                is_primary=True
            ),
            OutputRequirement(
                name="parcellation",
                file_pattern="parcellation.nii.gz",
                description="Brain parcellation",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="method_outputs",
                file_pattern="*/**/*.nii.gz",
                description="Method-specific output files",
                critical=False,
                is_primary=False
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute segmentation using existing segmentation module."""
        try:
            from ...segmentation import perform_segmentation
            
            # Get configuration from pipeline
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            age = self.get_pipeline_config("age")
            condition = self.get_pipeline_config("condition", "Neurotypical")
            
            # Get files from requirements
            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing segmentation inputs: {missing_files}"
                )

            brain_file = None
            mask_file = None
            for req in requirements:
                if req.found and req.found_files:
                    if req.name == "brain_image" and brain_file is None:
                        brain_file = req.found_files[0]
                    elif req.name == "brain_mask" and mask_file is None:
                        mask_file = req.found_files[0]

            if not brain_file or not mask_file:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Required brain image or mask not found"
                )
            
            # Run segmentation with method classes (not instances)
            print_progress(f"Performing segmentation with methods: {[method.__name__ for method in self.methods]}")
            print_progress(f"Scan type: {scan_type}, Age: {age}, Condition: {condition}")

            scan_modality = self.get_pipeline_config("scan_modality", None)
            scan_modality_value = getattr(scan_modality, "value", scan_modality)

            # Build per-method kwargs map, giving precedence to explicit attributes
            method_kwargs_map = dict(self.method_kwargs)
            if self.twai_kwargs:
                method_kwargs_map.setdefault("TWAIMethod", self.twai_kwargs)
                method_kwargs_map.setdefault("twai", self.twai_kwargs)
            if self.dhcp_kwargs:
                method_kwargs_map.setdefault("DHCPMethod", self.dhcp_kwargs)
                method_kwargs_map.setdefault("dhcp", self.dhcp_kwargs)
            if self.svrtk_kwargs:
                method_kwargs_map.setdefault("SVRTKMethod", self.svrtk_kwargs)
                method_kwargs_map.setdefault("svrtk", self.svrtk_kwargs)
            if self.bibsnet_kwargs:
                method_kwargs_map.setdefault("BIBSNetMethod", self.bibsnet_kwargs)
                method_kwargs_map.setdefault("bibsnet", self.bibsnet_kwargs)
            if self.synthseg_kwargs:
                method_kwargs_map.setdefault("SynthSegMethod", self.synthseg_kwargs)
                method_kwargs_map.setdefault("synthseg", self.synthseg_kwargs)

            success = perform_segmentation(
                input_files=[brain_file],
                mask_files=[mask_file],
                output_dir=output_dir,
                methods=self.methods,  # Pass the classes directly
                output_mapping=self.output_mapping,
                force_methods=self.force_methods,
                scan_type=scan_type,
                age=age,
                condition=condition,
                scan_modality=scan_modality_value,
                method_kwargs=method_kwargs_map,
            )
            
            if success:
                # Find output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                outputs = flatten_outputs(outputs_dict)
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={"methods": [m.__name__ for m in self.methods], "output_mapping": self.output_mapping}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Segmentation failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Segmentation error: {str(e)}"
            )


class StructuresDivisionStep(PipelineStep):
    """Structures division step."""
    
    STEP_NAME = "structures_division"
    allowed_as_analysis_start_step = False      

    def __init__(self, force: bool = False, **kwargs):
        super().__init__(self.STEP_NAME, "Structures Division", output_folder=self.STEP_NAME, **kwargs)
        self.force = force

    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="segmentation",
                file_pattern="segmentation.nii.gz",
                source_step=SegmentationStep.STEP_NAME,
                source_folder=SegmentationStep.STEP_NAME,
                description="Segmentation file",
                required=True
            ),
            InputRequirement(
                name="hemispheric",
                file_pattern="hemispheric.nii.gz",
                source_step=SegmentationStep.STEP_NAME,
                source_folder=SegmentationStep.STEP_NAME,
                description="Hemispheric segmentation",
                required=True
            ),
            InputRequirement(
                name="parcellation",
                file_pattern="parcellation.nii.gz",
                source_step=SegmentationStep.STEP_NAME,
                source_folder=SegmentationStep.STEP_NAME,
                required=False,
                description="Parcellation file"
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="pial_left",
                file_pattern="pial_L.nii.gz",
                description="Left pial structure",
                is_primary=True
            ),
            OutputRequirement(
                name="pial_right",
                file_pattern="pial_R.nii.gz",
                description="Right pial structure",
                is_primary=True
            ),
            OutputRequirement(
                name="white_left",
                file_pattern="white_L.nii.gz",
                description="Left white matter structure",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="white_right",
                file_pattern="white_R.nii.gz",
                description="Right white matter structure",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="all_structures",
                file_pattern="*.nii.gz",
                description="All structure files",
                critical=False,
                is_primary=False
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute structures division using existing module."""
        try:
            from ...segmentation.structures import perform_structures_division

            # Get configuration from pipeline (important to pick correct label source defaults)
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            
            # Get files from requirements
            missing_files = missing_required_inputs(requirements)
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing structures-division inputs: {missing_files}"
                )

            segmentation_file = None
            hemispheric_file = None
            parcellation_file = None

            for req in requirements:
                if req.found and req.found_files:
                    if req.name == "segmentation" and segmentation_file is None:
                        segmentation_file = req.found_files[0]
                    elif req.name == "hemispheric" and hemispheric_file is None:
                        hemispheric_file = req.found_files[0]
                    elif req.name == "parcellation" and parcellation_file is None:
                        parcellation_file = req.found_files[0]

            if not segmentation_file or not hemispheric_file:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Required segmentation or hemispheric files not found"
                )
            
            # Use the source step's output directory as input (where the files are located)
            structures_input_dir = os.path.dirname(segmentation_file)

            # Default label sources should match the default segmentation output mapping:
            # neonatal: segmentation/hemispheric from BIBSNet, parcellation from SynthSeg
            if scan_type == "neonatal":
                segmentation_source = "bibsnet"
                hemispheric_source = "bibsnet"
                parcellation_source = "synthseg"
            else:
                segmentation_source = "auto"
                hemispheric_source = "auto"
                parcellation_source = "auto"

            success = perform_structures_division(
                input_dir=structures_input_dir,
                output_dir=output_dir,
                scan_type=scan_type,
                segmentation_source=segmentation_source,
                hemispheric_source=hemispheric_source,
                parcellation_source=parcellation_source,
                segmentation_file=segmentation_file,
                hemispheric_file=hemispheric_file,
                parcellation_file=parcellation_file,
            )

            if success:
                # Find output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                outputs = flatten_outputs(outputs_dict)
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={"used_parcellation": parcellation_file is not None}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Structures division failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Structures division error: {str(e)}"
            )


class SurfaceExtractionStep(PipelineStep):
    """Surface extraction step."""
    
    STEP_NAME = "surface_extraction"
    allowed_as_analysis_start_step = False
    
    def __init__(self, **kwargs):
        super().__init__(self.STEP_NAME, "Surface Extraction", output_folder=self.STEP_NAME, **kwargs)
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="pial_left",
                file_pattern="pial_L.nii.gz",
                source_step=StructuresDivisionStep.STEP_NAME,
                source_folder=StructuresDivisionStep.STEP_NAME,
                description="Left pial structure",
                required=True
            ),
            InputRequirement(
                name="pial_right",
                file_pattern="pial_R.nii.gz",
                source_step=StructuresDivisionStep.STEP_NAME,
                source_folder=StructuresDivisionStep.STEP_NAME,
                description="Right pial structure",
                required=True
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="pial_left_vtk",
                file_pattern="pial_L.vtk",
                description="Left pial surface mesh",
                is_primary=True
            ),
            OutputRequirement(
                name="pial_right_vtk",
                file_pattern="pial_R.vtk",
                description="Right pial surface mesh",
                is_primary=True
            ),
            OutputRequirement(
                name="white_left_vtk",
                file_pattern="white_L.vtk",
                description="Left white matter surface mesh",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="white_right_vtk",
                file_pattern="white_R.vtk",
                description="Right white matter surface mesh",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="all_surfaces",
                file_pattern="*.vtk",
                description="All surface meshes",
                critical=False,
                is_primary=False
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute surface extraction using existing module."""
        try:
            from ...surface.extraction import perform_surface_extraction
            
            # Get configuration from pipeline
            scan_type = self.get_pipeline_config("scan_type", "fetal")
            
            # Check requirements
            missing_files = []
            for req in requirements:
                if not req.found:
                    missing_files.append(req.name)
            
            if missing_files:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message=f"Missing pial files: {missing_files}"
                )
            
            # Use the source step's output directory as input
            structures_input_dir = None
            for req in requirements:
                if req.source_step == StructuresDivisionStep.STEP_NAME and req.found_files:
                    structures_input_dir = os.path.dirname(req.found_files[0])
                    break
            
            success = perform_surface_extraction(
                input_dir=structures_input_dir,
                output_dir=output_dir,
                scan_type=scan_type,
            )

            if success:
                # Find output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                outputs = {}
                for req_name, files in outputs_dict.items():
                    for i, f in enumerate(files):
                        key = f"{req_name}_{i}" if len(files) > 1 else req_name
                        outputs[key] = f
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Surface extraction failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Surface extraction error: {str(e)}"
            )


class CorticalFeaturesStep(PipelineStep):
    """Cortical features extraction step."""
    
    STEP_NAME = "cortical_features"
    allowed_as_analysis_start_step = False
    
    def __init__(self, force: bool = False, **kwargs):
        super().__init__(self.STEP_NAME, "Cortical Features Extraction", output_folder=self.STEP_NAME, **kwargs)
        self.force = force
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="surface_left",
                file_pattern="pial_L.vtk",
                source_step=SurfaceExtractionStep.STEP_NAME,
                source_folder=SurfaceExtractionStep.STEP_NAME,
                description="Left surface mesh",
                required=True
            ),
            InputRequirement(
                name="surface_right",
                file_pattern="pial_R.vtk",
                source_step=SurfaceExtractionStep.STEP_NAME,
                source_folder=SurfaceExtractionStep.STEP_NAME,
                description="Right surface mesh",
                required=True
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="hdf5_features",
                file_pattern="*.ebgt.cortical",
                description="Cortical features in HDF5 format (primary output)",
                is_primary=True
            ),
            OutputRequirement(
                name="surface_left",
                file_pattern="pial_L.vtk",
                description="Left pial surface with features",
                is_primary=False
            ),
            OutputRequirement(
                name="surface_right",
                file_pattern="pial_R.vtk",
                description="Right pial surface with features",
                is_primary=False
            ),
            OutputRequirement(
                name="features_json",
                file_pattern="*.json",
                description="Extracted features in JSON format",
                critical=False,
                is_primary=False
            ),
            OutputRequirement(
                name="all_surfaces",
                file_pattern="*.vtk",
                description="All output surface meshes",
                critical=False,
                is_primary=False
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute cortical features extraction using existing module."""
        try:
            from ...features.cortical.features import extract_cortical_features
            
            # Get surface files from requirements
            surface_files = []
            for req in requirements:
                if req.found:
                    surface_files.extend(req.found_files)
            
            if len(surface_files) < 2:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Missing surface files"
                )
            
            from ...structures import CorticalStructure
            
            success = extract_cortical_features(
                pial_surface_L=surface_files[0],
                pial_surface_R=surface_files[1],
                white_surface_L=surface_files[0].replace(CorticalStructure.PIAL.value, CorticalStructure.WHITE.value),
                white_surface_R=surface_files[1].replace(CorticalStructure.PIAL.value, CorticalStructure.WHITE.value),
                output_dir=output_dir,
                force=self.force
            )
                
            if success:
                # Find output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                outputs = flatten_outputs(outputs_dict)
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Cortical features extraction failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Cortical features error: {str(e)}"
            )


class SubcorticalFeaturesStep(PipelineStep):
    """Subcortical features extraction step."""
    
    STEP_NAME = "subcortical_features"
    allowed_as_analysis_start_step = False

    
    def __init__(self, force: bool = False, **kwargs):
        super().__init__(self.STEP_NAME, "Subcortical Features Extraction", output_folder=self.STEP_NAME, **kwargs)
        self.force = force
        
    @classmethod
    def get_input_requirements(cls) -> List[InputRequirement]:
        return [
            InputRequirement(
                name="surface_extraction",
                file_pattern="*.vtk",
                source_step=SurfaceExtractionStep.STEP_NAME,
                source_folder=SurfaceExtractionStep.STEP_NAME,
                description="Surface extraction output",
                required=True
            )
        ]
    
    @classmethod
    def get_output_requirements(cls) -> List[OutputRequirement]:
        return [
            OutputRequirement(
                name="hdf5_features",
                file_pattern="*.ebgt.subcortical",
                description="Subcortical features in HDF5 format (primary output)",
                is_primary=True
            ),
            OutputRequirement(
                name="features",
                file_pattern="subcortical_features.json",
                description="Subcortical features data",
                is_primary=False
            ),
            OutputRequirement(
                name="all_json",
                file_pattern="*.json",
                description="All JSON output files",
                critical=False,
                is_primary=False
            )
        ]
        
    def execute(self, output_dir: str, requirements: List[InputRequirement]) -> StepResult:
        """Execute subcortical features extraction using existing module."""
        try:
            from ...features.subcortical.features import extract_subcortical_features
            
            structures_dict = {}
            for req in requirements:
                for file in req.found_files:
                    if file.endswith(".vtk"):
                        structures_dict[os.path.basename(file).replace(".vtk", "")] = file

            success = extract_subcortical_features(
                structures_vtk=structures_dict,
                output_dir=output_dir,
            )
            if success:
                # Find output files using class method
                outputs_dict = self.__class__.find_outputs(output_dir)
                outputs = flatten_outputs(outputs_dict)
                
                return StepResult(
                    success=True,
                    outputs=outputs,
                    metadata={}
                )
            else:
                return StepResult(
                    success=False,
                    outputs={},
                    metadata={},
                    error_message="Subcortical features extraction failed"
                )
                
        except Exception as e:
            return StepResult(
                success=False,
                outputs={},
                metadata={},
                error_message=f"Subcortical features error: {str(e)}"
            )

