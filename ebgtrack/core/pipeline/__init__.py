"""
Pipeline module for EBGTrack brain analysis package.

This module contains all pipeline-related functionality including:
- Pipeline configurations
- Pipeline helper utilities
- Pipeline steps
- Pipeline execution logic
- Input/Output requirements for validation
"""

from .pipeline_configs import *
from .pipeline_helper import *
from .pipeline_steps import *
from .pipeline import *
from .requirements import (
    InputRequirement, OutputRequirement, RequirementStatus,
    StepStatus, StepValidationResult, validate_step, OutputFinder, resolve_pattern
)

__all__ = [
    # Pipeline core
    'Pipeline', 'PipelineStep', 'ConditionalStep', 'StepResult',
    # Requirements
    'InputRequirement', 'OutputRequirement', 'RequirementStatus',
    'StepStatus', 'StepValidationResult', 'validate_step',
    'OutputFinder', 'resolve_pattern',
    # Steps
    'InputSequencesStep', 'SRRStep', 'BrainMaskExtractionStep', 'BrainVolumeExtractionStep',
    'SegmentationStep', 'StructuresDivisionStep', 'SurfaceExtractionStep', 
    'CorticalFeaturesStep', 'SubcorticalFeaturesStep',
]