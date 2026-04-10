"""
Class-based pipeline configurations for different use cases.
"""
from typing import TYPE_CHECKING

from .pipeline import Pipeline
from .pipeline_steps import (
    InputSequencesStep, SRRStep, BrainMaskExtractionStep, SegmentationStep,
    StructuresDivisionStep, SurfaceExtractionStep,
    CorticalFeaturesStep, SubcorticalFeaturesStep
)

# Import segmentation methods when needed to avoid circular imports
if TYPE_CHECKING:
    from ...segmentation.methods import (
        TWAIMethod, DHCPMethod, SVRTKMethod, 
        BIBSNetMethod, SynthSegMethod
    )

class FetalPipeline(Pipeline):
    """Standard fetal brain analysis pipeline."""
    
    def __init__(self, age: float, needs_reconstruction: bool = True, condition: str = "Neurotypical"):
        super().__init__(name="fetal_brain_analysis")
        
        # Set pipeline configuration
        self.set_config(
            age=age,
            scan_type="fetal",
            needs_reconstruction=needs_reconstruction,
            condition=condition
        )
        
        # Import methods here to avoid circular imports
        from ...segmentation.methods import TWAIMethod, DHCPMethod, SVRTKMethod
        
        # Add input sequences step (required for all other steps)
        self.add_step(InputSequencesStep())
        
        # Add steps (dependencies auto-detected from data requirements)
        self.add_step(SRRStep(reconstruction_method="nesvor"))
        self.add_step(BrainMaskExtractionStep(method="binarize"))
        self.add_step(SegmentationStep(
            methods=[TWAIMethod, SVRTKMethod, DHCPMethod],
            output_mapping={"segmentation": "twai", "hemispheric": "svrtk", "parcellation": "dhcp"}
        ))
        self.add_step(StructuresDivisionStep())
        self.add_step(SurfaceExtractionStep())
        self.add_step(CorticalFeaturesStep())
        self.add_step(SubcorticalFeaturesStep())


class NeonatalPipeline(Pipeline):
    """Standard neonatal brain analysis pipeline."""
    
    def __init__(self, age: float, needs_reconstruction: bool = True, condition: str = "Neurotypical"):
        super().__init__(name="neonatal_brain_analysis")
        
        # Set pipeline configuration
        self.set_config(
            age=age,
            scan_type="neonatal",
            needs_reconstruction=needs_reconstruction,
            condition=condition
        )
        
        # Import methods here to avoid circular imports
        from ...segmentation.methods import BIBSNetMethod, SynthSegMethod
        
        # Add input sequences step (required for all other steps)
        self.add_step(InputSequencesStep())
        
        # Add steps (dependencies auto-detected from data requirements)
        self.add_step(SRRStep(reconstruction_method="nesvor"))
        self.add_step(BrainMaskExtractionStep(method="extract"))
        self.add_step(SegmentationStep(
            methods=[BIBSNetMethod, SynthSegMethod],
            output_mapping={"segmentation": "bibsnet", "hemispheric": "bibsnet", "parcellation": "synthseg"}
        ))
        self.add_step(StructuresDivisionStep())
        self.add_step(SurfaceExtractionStep())
        self.add_step(CorticalFeaturesStep())
        self.add_step(SubcorticalFeaturesStep())


class QuickFetalPipeline(Pipeline):
    """Quick fetal brain analysis pipeline (skips some computationally expensive steps)."""
    
    def __init__(self, age: float, needs_reconstruction: bool = True, condition: str = "Neurotypical"):
        super().__init__(name="quick_fetal_analysis")
        
        # Set pipeline configuration
        self.set_config(
            age=age,
            scan_type="fetal",
            needs_reconstruction=needs_reconstruction,
            condition=condition
        )
        
        # Import methods here to avoid circular imports
        from ...segmentation.methods import TWAIMethod, SVRTKMethod
        
        # Add input sequences step (required for all other steps)
        self.add_step(InputSequencesStep())

        # Add steps (dependencies auto-detected from data requirements)
        self.add_step(SRRStep(reconstruction_method="nesvor"))
        self.add_step(BrainMaskExtractionStep(method="binarize"))
        self.add_step(SegmentationStep(
            methods=[TWAIMethod, SVRTKMethod],
            output_mapping={"segmentation": "twai", "hemispheric": "svrtk", "parcellation": None}
        ))
        self.add_step(StructuresDivisionStep())
        self.add_step(SurfaceExtractionStep())
        self.add_step(CorticalFeaturesStep())
        self.add_step(SubcorticalFeaturesStep())