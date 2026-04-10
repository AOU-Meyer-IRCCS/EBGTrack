"""
Class-based pipeline configurations for preprocessing.
"""
from typing import Optional, Dict, Any

from ..core.pipeline import Pipeline, InputSequencesStep
from .pipeline_steps import (
    BiasFieldCorrectionStep, PreprocessingBrainMaskExtractionStep,
    PreprocessingBrainVolumeExtractionStep, CroppingStep, RegistrationStep
)


class FetalPreprocessingPipeline(Pipeline):
    """Standard fetal brain preprocessing pipeline."""
    
    def __init__(
        self, 
        age: float, 
        condition: str = "Neurotypical",
        bias_field_correction: bool = True,
        brain_extraction: bool = True,
        brain_volume_extraction: bool = True,
        cropping: bool = False,
        bias_field_params: Optional[Dict[str, Any]] = None,
        extraction_params: Optional[Dict[str, Any]] = None,
        brain_volume_params: Optional[Dict[str, Any]] = None,
        cropping_params: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="fetal_preprocessing")
        
        # Set pipeline configuration
        self.set_config(
            age=age,
            scan_type="fetal",
            needs_reconstruction=False,
            condition=condition
        )
        
        # Add input sequences step (required for all other steps)
        self.add_step(InputSequencesStep())
        
        # Add preprocessing steps (dependencies auto-detected from data requirements)
        if bias_field_correction:
            bfc_params = bias_field_params or {}
            self.add_step(BiasFieldCorrectionStep(**bfc_params))
        
        if brain_extraction:
            ext_params = extraction_params or {}
            self.add_step(PreprocessingBrainMaskExtractionStep(**ext_params))
        
        if brain_volume_extraction:
            bv_params = brain_volume_params or {}
            self.add_step(PreprocessingBrainVolumeExtractionStep(**bv_params))
            
        if cropping:
            crop_params = cropping_params or {}
            self.add_step(CroppingStep(**crop_params))


class NeonatalPreprocessingPipeline(Pipeline):
    """Standard neonatal brain preprocessing pipeline."""
    
    def __init__(
        self, 
        age: float, 
        condition: str = "Neurotypical",
        bias_field_correction: bool = True,
        brain_extraction: bool = True,
        brain_volume_extraction: bool = True,
        cropping: bool = False,
        bias_field_params: Optional[Dict[str, Any]] = None,
        extraction_params: Optional[Dict[str, Any]] = None,
        brain_volume_params: Optional[Dict[str, Any]] = None,
        cropping_params: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="neonatal_preprocessing")
        
        # Set pipeline configuration
        self.set_config(
            age=age,
            scan_type="neonatal",
            needs_reconstruction=False,
            condition=condition
        )
        
        # Add input sequences step (required for all other steps)
        self.add_step(InputSequencesStep())
        
        # Add preprocessing steps (dependencies auto-detected from data requirements)
        if bias_field_correction:
            bfc_params = bias_field_params or {}
            self.add_step(BiasFieldCorrectionStep(**bfc_params))
        
        if brain_extraction:
            ext_params = extraction_params or {}
            self.add_step(PreprocessingBrainMaskExtractionStep(**ext_params))
        
        if brain_volume_extraction:
            bv_params = brain_volume_params or {}
            self.add_step(PreprocessingBrainVolumeExtractionStep(**bv_params))
            
        if cropping:
            crop_params = cropping_params or {}
            self.add_step(CroppingStep(**crop_params))