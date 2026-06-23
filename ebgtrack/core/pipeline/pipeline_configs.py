"""
Class-based pipeline configurations for different use cases.
"""
from typing import TYPE_CHECKING

from .pipeline import Pipeline
from .pipeline_steps import (
    InputSequencesStep, SRRStep, BrainMaskExtractionStep, BrainVolumeExtractionStep,
    AtlasRegistrationStep, SegmentationStep,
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
        
        self.set_config(
            age=age,
            scan_type="fetal",
            needs_reconstruction=needs_reconstruction,
            condition=condition
        )
        
        from ...segmentation.methods import TWAIMethod, DHCPMethod, SVRTKMethod
        
        self.add_step(InputSequencesStep())
        self.add_step(SRRStep(reconstruction_method="nesvor"))
        self.add_step(BrainMaskExtractionStep(method="svrtk-bet"))
        self.add_step(AtlasRegistrationStep(
            transform_type="Rigid",
            registration_mask_dilate_iterations=2,
        ))
        self.add_step(SegmentationStep(
            methods=[TWAIMethod, SVRTKMethod, DHCPMethod],
            output_mapping={"segmentation": "twai", "hemispheric": "svrtk", "parcellation": "dhcp"},
            segmentation_mask_dilate_iterations=5,
            segmentation_mask_repair=True,
        ))
        self.add_step(StructuresDivisionStep())
        self.add_step(SurfaceExtractionStep())
        self.add_step(CorticalFeaturesStep())
        self.add_step(SubcorticalFeaturesStep())


class NeonatalPipeline(Pipeline):
    """Standard neonatal brain analysis pipeline."""
    
    def __init__(self, age: float, needs_reconstruction: bool = True, condition: str = "Neurotypical"):
        super().__init__(name="neonatal_brain_analysis")
        
        self.set_config(
            age=age,
            scan_type="neonatal",
            needs_reconstruction=needs_reconstruction,
            condition=condition
        )
        
        from ...segmentation.methods import BIBSNetMethod, SynthSegMethod
        
        self.add_step(InputSequencesStep())
        self.add_step(SRRStep(reconstruction_method="nesvor"))
        self.add_step(BrainMaskExtractionStep(method="hd-bet"))
        self.add_step(BrainVolumeExtractionStep())
        self.add_step(AtlasRegistrationStep())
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
        
        self.set_config(
            age=age,
            scan_type="fetal",
            needs_reconstruction=needs_reconstruction,
            condition=condition
        )
        
        from ...segmentation.methods import TWAIMethod, SVRTKMethod
        
        self.add_step(InputSequencesStep())
        self.add_step(SRRStep(reconstruction_method="nesvor"))
        self.add_step(BrainMaskExtractionStep(method="svrtk-bet"))
        self.add_step(AtlasRegistrationStep(
            transform_type="Rigid",
            registration_mask_dilate_iterations=2,
        ))
        self.add_step(SegmentationStep(
            methods=[TWAIMethod, SVRTKMethod],
            output_mapping={"segmentation": "twai", "hemispheric": "svrtk", "parcellation": None},
            segmentation_mask_dilate_iterations=5,
            segmentation_mask_repair=True,
        ))
        self.add_step(StructuresDivisionStep())
        self.add_step(SurfaceExtractionStep())
        self.add_step(CorticalFeaturesStep())
        self.add_step(SubcorticalFeaturesStep())
