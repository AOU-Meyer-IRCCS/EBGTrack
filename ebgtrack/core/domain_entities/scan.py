import os
import glob
import numpy as np
from typing import List, Optional, Dict, Any, Union, Tuple

from ...utils.print_utils import *
from ...utils.exceptions import InvalidDataFormat, ValidationError
from ...utils.optional_imports import pd
from ...configs.configuration import AGE_PREFIX
from .modalities import ScanModality
from .age import Age

PIPELINE_STEPS = ["srr", "mask_binarization", "segmentation", "structures", "surface", "cortical", "subcortical"]

class Scan:
    """
    Represents a single scan with its properties, metadata, and directories.
    Each scan is self-contained with all information needed for processing.
    """
    def __init__(self, scan_type: str, scan_id: str, base_dir: str,
                 scan_path: Optional[str] = None,
                 scan_age: Optional[Union[Dict[str, int], Tuple[int, int]]] = None,
                 ga_at_birth_days: Optional[int] = None,
                 ga_at_birth_weeks: Optional[int] = None,
                 ga_at_birth_weeks_days: Optional[Tuple[int, int]] = None,
                 needs_reconstruction: bool = False,
                 modality: ScanModality = ScanModality.T2,
                 age: Optional[Age] = None,
                 **kwargs):
        self.scan_type = scan_type
        self.scan_id = scan_id
        self.base_dir = base_dir
        self.scan_path = scan_path
        self.needs_reconstruction = needs_reconstruction
        self.modality = modality
        
        # Initialize tags list
        self.tags: List[str] = []
        
        # Initialize age - use Age object if provided, otherwise create from parameters
        if age is not None:
            self._age = age
        elif scan_age is not None:
            self._age = Age(
                scan_age=scan_age,
                ga_at_birth_days=ga_at_birth_days,
                ga_at_birth_weeks=ga_at_birth_weeks,
                ga_at_birth_weeks_days=ga_at_birth_weeks_days
            )
        else:
            self._age = None
        
        # Store any additional attributes from kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scan":
        """Recreate a Scan instance from a serialized dict.

        This supports multiple registry formats used by EBGTrack:
        - Some registries store an Age object under `age`.
        - Other registries (created via `scan.__dict__`) store the Age object under `_age`.
        - `modality` can be a ScanModality, its `.value`, or its enum name.
        """
        if not isinstance(data, dict):
            raise InvalidDataFormat(f"Scan.from_dict expects dict, got {type(data)}")

        scan_data: Dict[str, Any] = dict(data)

        # Normalize internal age key
        if "age" not in scan_data and "_age" in scan_data:
            scan_data["age"] = scan_data.get("_age")
        scan_data.pop("_age", None)

        # Normalize modality
        modality_val = scan_data.get("modality", None)
        if modality_val is not None and not isinstance(modality_val, ScanModality):
            try:
                # Could be value string like 'T1'/'T2'/..., or enum name
                scan_data["modality"] = ScanModality(modality_val)
            except Exception:
                try:
                    scan_data["modality"] = ScanModality[str(modality_val)]
                except Exception:
                    # Keep as-is if unknown; Scan accepts it and will preserve.
                    scan_data["modality"] = modality_val

        return cls(**scan_data)
    

    
    @property
    def age(self) -> Optional[Age]:
        """Age object for this scan."""
        return self._age
    
    def update_ga_at_birth(self, ga_at_birth_weeks: float) -> None:
        """
        Update the gestational age at birth for neonatal scans.
        
        Args:
            ga_at_birth_weeks: Gestational age at birth in weeks
        """
        if self._age is None:
            raise ValidationError("Cannot update ga_at_birth: scan has no age information")
        
        if self.scan_type != "neonatal":
            raise ValidationError("Cannot update ga_at_birth: scan is not neonatal")
            
        # Create Age object with the updated ga_at_birth
        self._age = Age(
            days=self._age.days_int,
            ga_at_birth_weeks=ga_at_birth_weeks
        )
    
    @property
    def gestational_age(self) -> Optional[float]:
        """Gestational age in weeks."""
        return self._age.gestational_age if self._age else None
    
    @property
    def postnatal_age(self) -> Optional[float]:
        """Postnatal age in weeks (None for fetal scans)."""
        return self._age.postnatal_age if self._age else None
    
    @property
    def postmenstrual_age(self) -> Optional[float]:
        """Postmenstrual age in weeks."""
        return self._age.postmenstrual_age if self._age else None
    
    @property
    def corrected_age(self) -> Optional[float]:
        """Corrected age in weeks (None for fetal scans)."""
        return self._age.corrected_age if self._age else None
    
    @property
    def ga_at_birth(self) -> Optional[float]:
        """Gestational age at birth in weeks."""
        return self._age.ga_at_birth if self._age else None
    
    def add_tag(self, tag: str) -> None:
        """
        Add a tag to the scan.
        
        Args:
            tag: Tag string to add
        """
        if tag not in self.tags:
            self.tags.append(tag)
    
    def add_tags(self, tags: List[str]) -> None:
        """
        Add multiple tags to the scan.
        
        Args:
            tags: List of tag strings to add
        """
        for tag in tags:
            if tag not in self.tags:
                self.tags.append(tag)
    
    def remove_tag(self, tag: str) -> bool:
        """
        Remove a tag from the scan.
        
        Args:
            tag: Tag string to remove
            
        Returns:
            True if the tag was removed, False if not found
        """
        try:
            self.tags.remove(tag)
            return True
        except ValueError:
            return False
    
    def has_tag(self, tag: str) -> bool:
        """
        Check if the scan has a specific tag.
        
        Args:
            tag: Tag string to check
            
        Returns:
            True if the tag exists, False otherwise
        """
        return tag in self.tags
    
    def has_any_tag(self, tags: List[str]) -> bool:
        """
        Check if the scan has any of the specified tags.
        
        Args:
            tags: List of tag strings to check
            
        Returns:
            True if any tag exists, False otherwise
        """
        return any(tag in self.tags for tag in tags)
    
    def has_all_tags(self, tags: List[str]) -> bool:
        """
        Check if the scan has all of the specified tags.
        
        Args:
            tags: List of tag strings to check
            
        Returns:
            True if all tags exist, False otherwise
        """
        return all(tag in self.tags for tag in tags)
    
    @property
    def dirs(self) -> Dict[str, str]:
        """Get all directories for this scan."""
        from ...core.pipeline.pipeline_steps import (
            SRRStep, BrainMaskExtractionStep, BrainVolumeExtractionStep,
            SegmentationStep, StructuresDivisionStep, SurfaceExtractionStep,
            CorticalFeaturesStep, SubcorticalFeaturesStep
        )
        from ...preprocessing.pipeline_steps import (
            BiasFieldCorrectionStep, PreprocessingBrainMaskExtractionStep,
            PreprocessingBrainVolumeExtractionStep, CroppingStep, RegistrationStep
        )
        from ...core.pipeline.pipeline_steps import InputSequencesStep
        
        scan_dir = os.path.join(self.base_dir, self.scan_id)
        return {
            InputSequencesStep.STEP_NAME: os.path.join(scan_dir, InputSequencesStep.STEP_NAME),
            BrainMaskExtractionStep.STEP_NAME: os.path.join(scan_dir, BrainMaskExtractionStep.STEP_NAME),
            BrainVolumeExtractionStep.STEP_NAME: os.path.join(scan_dir, BrainVolumeExtractionStep.STEP_NAME),
            SRRStep.STEP_NAME: os.path.join(scan_dir, SRRStep.STEP_NAME),
            SegmentationStep.STEP_NAME: os.path.join(scan_dir, SegmentationStep.STEP_NAME),
            StructuresDivisionStep.STEP_NAME: os.path.join(scan_dir, StructuresDivisionStep.STEP_NAME),
            SurfaceExtractionStep.STEP_NAME: os.path.join(scan_dir, SurfaceExtractionStep.STEP_NAME),
            CorticalFeaturesStep.STEP_NAME: os.path.join(scan_dir, CorticalFeaturesStep.STEP_NAME),
            SubcorticalFeaturesStep.STEP_NAME: os.path.join(scan_dir, SubcorticalFeaturesStep.STEP_NAME),
            # Preprocessing directories (using unique STEP_NAMEs as keys)
            BiasFieldCorrectionStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "bias_field_correction"),
            PreprocessingBrainMaskExtractionStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "brain_mask"),
            PreprocessingBrainVolumeExtractionStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "brain_extraction"),
            CroppingStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "cropping"),
            RegistrationStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "registration"),
        }
    
    @property
    def preprocessing_dirs(self) -> Dict[str, str]:
        """Get preprocessing-specific directories for this scan."""
        from ...preprocessing.pipeline_steps import (
            BiasFieldCorrectionStep, PreprocessingBrainMaskExtractionStep,
            PreprocessingBrainVolumeExtractionStep, CroppingStep, RegistrationStep
        )
        
        scan_dir = os.path.join(self.base_dir, self.scan_id)
        return {
            BiasFieldCorrectionStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "bias_field_correction"),
            PreprocessingBrainMaskExtractionStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "brain_mask"),
            PreprocessingBrainVolumeExtractionStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "brain_extraction"),
            CroppingStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "cropping"),
            RegistrationStep.STEP_NAME: os.path.join(scan_dir, "preprocessing", "registration"),
        }
    
    @property
    def zooms(self) -> Optional[Tuple[float, float, float]]:
        """Get the voxel spacing (zooms) of the scan original sequences."""
        from ...core.pipeline.pipeline_steps import InputSequencesStep
        
        input_dir = self.dirs[InputSequencesStep.STEP_NAME]
        if not os.path.exists(input_dir):
            from ...utils.exceptions import DirectoryNotFound
            raise DirectoryNotFound(input_dir)
        # Find the first NIfTI file in the input directory
        zooms = []
        for file in os.listdir(input_dir):
            if file.endswith(".nii") or file.endswith(".nii.gz"):
                file_path = os.path.join(input_dir, file)
                try: 
                    from ...utils.io import load_nifti
                    data, img = load_nifti(file_path)
                    zooms.append(img.header.get_zooms()[:3])
                except Exception as e:
                    print_warning(f"Error loading NIfTI file {file_path}: {str(e)}")
        
        if zooms:
            if all(z == zooms[0] for z in zooms):
                return [zooms[0]]
            else:
                print_warning(f"Different zooms across sequences.")
                print_warning(f"Returning all.")
                return zooms

    def get_step_outputs(self, step_class: Any) -> Dict[str, List[str]]:
        """
        Get all output files for a given pipeline step using its OutputRequirements.
        
        Args:
            step_class: The pipeline step class (e.g., CorticalFeaturesStep)
            
        Returns:
            Dictionary mapping output requirement names to lists of matching file paths
            
        Example:
            >>> outputs = scan.get_step_outputs(CorticalFeaturesStep)
            >>> hdf5_files = outputs.get('hdf5_features', [])
        """
        # Get the step directory
        step_dir = self.dirs.get(step_class.STEP_NAME)
        if not step_dir or not os.path.exists(step_dir):
            return {}
        
        # Get the output requirements for this step
        output_requirements = step_class.get_output_requirements()
        
        # Find matching files for each requirement
        result = {}
        for req in output_requirements:
            pattern = os.path.join(step_dir, req.file_pattern)
            matching_files = glob.glob(pattern)
            if matching_files:
                result[req.name] = matching_files
        
        return result

    def get_cortical_features_hdf5(self) -> Optional[str]:
        """
        Get path to cortical features HDF5 file.
        
        Returns:
            Path to the HDF5 file if it exists, None otherwise
        """
        from ..pipeline.pipeline_steps import CorticalFeaturesStep
        outputs = self.get_step_outputs(CorticalFeaturesStep)
        hdf5_files = outputs.get('hdf5_features', [])
        return hdf5_files[0] if hdf5_files else None

    def get_cortical_features_stats_df(self) -> Optional[Any]:
        """Get cortical features statistics as a pandas DataFrame from HDF5 file."""
        from ..pipeline.pipeline_steps import CorticalFeaturesStep
        from ...utils.hdf5_io import load_cortical_features_hdf5
        
        cortical_dir = self.dirs[CorticalFeaturesStep.STEP_NAME]
        
        # Load from HDF5
        hdf5_path = self.get_cortical_features_hdf5()
        if not hdf5_path or not os.path.exists(hdf5_path):
            from ...utils.exceptions import FileNotFound
            raise FileNotFound(hdf5_path or "HDF5 file", {"message": "Cortical features HDF5 file not found. Please run cortical feature extraction first."})
        
        hdf5_data = load_cortical_features_hdf5(hdf5_path)
        
        # Convert to stats DataFrame format
        stats_results = []
        for surface_key, data in hdf5_data.items():
            # Check if VTK file exists, otherwise use HDF5 path
            vtk_path = os.path.join(cortical_dir, f"{surface_key}.vtk")
            surface_path = vtk_path if os.path.exists(vtk_path) else hdf5_path
            
            for feature_name, feature_data in data["features"].items():
                stats_results.append({
                    "surface": surface_key,
                    "surface_path": surface_path,
                    "feature": feature_name,
                    "mean": float(np.nanmean(feature_data)),
                    "std": float(np.nanstd(feature_data)),
                    "nancount": int(np.isnan(feature_data).sum())
                })
        
        if stats_results:
            return pd.DataFrame(stats_results)
        
        return None

    def get_cortical_feature_paths(self) -> Dict[str, str]:
        """Get paths to cortical feature surfaces, grouped by surface name."""
        stats_df = self.get_cortical_features_stats_df()
        if stats_df is None:
            return None

        try:
            paths = {}
            for index, row in stats_df.iterrows():
                paths[row['surface']] = row['surface_path']
            return paths
        except Exception as e:
            from ...utils.exceptions import ProcessingError
            raise ProcessingError("load_cortical_paths", f"Error loading cortical features paths: {str(e)}")

    def get_subcortical_features_hdf5(self) -> Optional[str]:
        """
        Get path to subcortical features HDF5 file.
        
        Returns:
            Path to the HDF5 file if it exists, None otherwise
        """
        from ..pipeline.pipeline_steps import SubcorticalFeaturesStep
        outputs = self.get_step_outputs(SubcorticalFeaturesStep)
        hdf5_files = outputs.get('hdf5_features', [])
        return hdf5_files[0] if hdf5_files else None

    def get_subcortical_features_stats_df(self) -> Optional[Any]:
        """Get subcortical features as a pandas DataFrame from HDF5 file."""
        from ..pipeline.pipeline_steps import SubcorticalFeaturesStep
        from ...utils.hdf5_io import load_subcortical_features_hdf5
        
        # Load from HDF5
        hdf5_path = self.get_subcortical_features_hdf5()
        if not hdf5_path or not os.path.exists(hdf5_path):
            from ...utils.exceptions import FileNotFound
            raise FileNotFound(hdf5_path or "HDF5 file", {"message": "Subcortical features HDF5 file not found. Please run subcortical feature extraction first."})
        
        hdf5_data = load_subcortical_features_hdf5(hdf5_path)
        
        # Convert to DataFrame format
        if hdf5_data:
            return pd.DataFrame.from_dict(hdf5_data, orient='index')
        
        return None
    
    # =========================================================================
    # Visualization methods
    # =========================================================================
    
    def plot(
        self,
        step: Union[str, Any],
        save_path: Optional[str] = None,
        show: bool = True,
        title: Optional[str] = None,
        theme: Optional[str] = None,
        **kwargs
    ):
        """
        Create visualizations for one or more pipeline step outputs.
        
        Args:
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
            >>> scan.plot(step=SRRStep)
            >>> scan.plot(step="segmentation", save_path="seg.png")

            >>> scan.plot(step={"segmentation": {"include": ["**/*.nii.gz"], "max_files": 20}})
        """
        from ...visualizations.plotter import ScanPlotter
        from ...visualizations.style import EBGTrackStyle, ThemeType
        
        if theme:
            style = EBGTrackStyle(ThemeType(theme.lower()))
        else:
            style = EBGTrackStyle()
        
        plotter = ScanPlotter(self, style=style)
        
        return plotter.plot(
            step=step,
            save_path=save_path,
            show=show,
            title=title,
            **kwargs
        )
    
    def available_visualizations(self) -> List[str]:
        """
        Get list of pipeline steps with available data for visualization.
        
        Returns:
            List of step names
        """
        from ...visualizations.plotter import ScanPlotter
        
        plotter = ScanPlotter(self)
        return plotter.available_steps()
    
    def __repr__(self):
        return f"<Scan(scan_id={self.scan_id}, scan_age='{self.age.weeks_format}', modality={self.modality})>"