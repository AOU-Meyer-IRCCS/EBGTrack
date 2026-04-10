"""
Brain labels module for the brain analysis package.
Contains definitions of brain region labels from different segmentation methods.
"""
from typing import Dict, Any, Optional, Set

class BrainLabels:
    """
    Class containing label definitions for different segmentation methods.
    Combines label information from both fetal and neonatal brain analysis pipelines.
    Supports dynamic registration of new label sources.
    """
    
    # Dictionary to store all label mappings, including built-in and custom ones
    _label_sources = {}
    
    # Dictionary to store metadata about sources (e.g., is_cortical, scan_type)
    _source_metadata = {}
    
    @classmethod
    def _load_json_labels(cls, filename: str) -> Dict[int, str]:
        """Load labels from a JSON file in the data directory."""
        import json
        import os
        
        # Get the directory of the current file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(current_dir, "data")
        file_path = os.path.join(data_dir, filename)
        
        if not os.path.exists(file_path):
            # Fallback or error?
            return {}
            
        with open(file_path, 'r') as f:
            data = json.load(f)
            # Convert keys back to integers
            return {int(k): v for k, v in data.items()}

    @classmethod
    def initialize(cls):
        """
        Initialize the label sources with the built-in label mappings.
        Should be called once at module import time.
        """
        if not cls._label_sources:  # Only initialize if not already done
            # Load built-in sources from JSON
            synthseg_labels = cls._load_json_labels("synthseg_labels.json")
            bibsnet_labels = cls._load_json_labels("bibsnet_labels.json")
            dhcp_labels = cls._load_json_labels("dhcp_labels.json")
            svrtk_labels = cls._load_json_labels("svrtk_labels.json")
            twai_labels = cls._load_json_labels("twai_labels.json")

            # Register built-in sources
            cls.register_source("synthseg", synthseg_labels, scan_type="neonatal", is_cortical=True)
            cls.register_source("bibsnet", bibsnet_labels, scan_type="neonatal", is_cortical=False)
            cls.register_source("dhcp", dhcp_labels, scan_type="fetal", is_cortical=True)
            cls.register_source("svrtk", svrtk_labels, scan_type="fetal", is_cortical=False)
            cls.register_source("twai", twai_labels, scan_type="fetal", is_cortical=False)
    
    @classmethod
    def register_source(cls, source_name: str, label_mapping: Dict[int, str], **metadata) -> None:
        """
        Register a new labeling source with its label mapping and metadata.
        
        Args:
            source_name: Name of the source (e.g., "synthseg", "dhcp", "custom_atlas")
            label_mapping: Dictionary mapping label values to region names
            **metadata: Additional metadata about the source (e.g., scan_type, is_cortical)
                        Can include custom hemisphere and tissue type mappings
        """
        cls._label_sources[source_name] = label_mapping
        cls._source_metadata[source_name] = metadata
        
        # Store custom hemisphere and tissue mappings if provided
        if "hemisphere_mapping" not in metadata:
            # Generate default hemisphere mapping based on label names
            hemisphere_mapping = {}
            for key, value in label_mapping.items():
                if key == 0:  # Skip background
                    continue
                value_lower = value.lower()
                if any(term in value_lower for term in ["_l", "_left", "left", "lh-"]):
                    hemisphere_mapping[key] = "left"
                elif any(term in value_lower for term in ["_r", "_right", "right", "rh-"]):
                    hemisphere_mapping[key] = "right"
                elif any(term in value_lower for term in ["midline", "vermis", "corpus"]):
                    hemisphere_mapping[key] = "midline"
                else:
                    hemisphere_mapping[key] = "unknown"
            
            cls._source_metadata[source_name]["hemisphere_mapping"] = hemisphere_mapping
            
        if "tissue_mapping" not in metadata:
            # Generate default tissue mapping based on label names
            tissue_mapping = {}
            for key, value in label_mapping.items():
                if key == 0:  # Skip background
                    continue
                value_lower = value.lower()
                if any(term in value_lower for term in ["white", "wm"]):
                    tissue_mapping[key] = "WM"
                elif any(term in value_lower for term in ["grey", "gray", "gm", "cortex", "ctx-"]):
                    tissue_mapping[key] = "GM"
                elif any(term in value_lower for term in ["csf", "ventricle"]):
                    tissue_mapping[key] = "CSF"
                else:
                    tissue_mapping[key] = "other"
            
            cls._source_metadata[source_name]["tissue_mapping"] = tissue_mapping
    
    @classmethod
    def get_available_sources(cls) -> Set[str]:
        """
        Get a set of all registered label sources.
        
        Returns:
            Set of source names
        """
        cls.initialize()
        return set(cls._label_sources.keys())
    
    @classmethod
    def get_source_metadata(cls, source: str) -> Dict[str, Any]:
        """
        Get metadata for a specific source.
        
        Args:
            source: Source name
            
        Returns:
            Dictionary of metadata or empty dict if not found
        """
        cls.initialize()
        return cls._source_metadata.get(source, {})
    
    @classmethod
    def get_scan_type_sources(cls, scan_type: str) -> Set[str]:
        """
        Get all sources for a specific scan type.
        
        Args:
            scan_type: Scan type ("fetal" or "neonatal")
            
        Returns:
            Set of source names
        """
        cls.initialize()
        return {
            src for src, meta in cls._source_metadata.items()
            if meta.get("scan_type") == scan_type
        }
    
    @staticmethod
    def get_color(i):
        """
        Returns the color (RGB tuple, values between 0 and 1) associated with label i,
        using the "gist_ncar" colormap of matplotlib.
        
        Args:
            i: Label index
            
        Returns:
            RGB color tuple
        """
        try:
            import matplotlib.pyplot as plt
            cmap = plt.get_cmap("gist_ncar")
            color = cmap(i % cmap.N)
            return color[:3]  # RGB values only
        except ImportError:
            # Return a default sequence of colors if matplotlib is not available
            colors = [
                (0.12, 0.47, 0.71), (0.20, 0.63, 0.17), (0.89, 0.10, 0.11),
                (0.58, 0.40, 0.74), (0.55, 0.34, 0.29), (0.94, 0.50, 0.14),
                (0.71, 0.49, 0.94), (0.40, 0.74, 0.67), (0.90, 0.73, 0.13)
            ]
            return colors[i % len(colors)]
    
    @classmethod
    def get(cls, i, source="auto"):
        """
        Returns the name of the label associated with index i.
        
        Args:
            i: Label index
            source: Source segmentation ("synthseg", "bibsnet", "dhcp", "svrtk", "twai", or "auto")
            
        Returns:
            Label name or "Unknown" if not found
        """
        cls.initialize()
        
        if source == "auto":
            # Try to determine source based on the label value
            if i >= 1000:  # SynthSeg cortical regions
                source = "synthseg"
            else:
                # Try each source until we find a match
                for src_name, src_labels in cls._label_sources.items():
                    if i in src_labels:
                        source = src_name
                        break
                else:
                    # Default to SynthSeg if still no match
                    source = "synthseg"
        
        # Get from the specified source
        if source in cls._label_sources:
            return cls._label_sources[source].get(i, "Unknown")
        
        # If source not found, return Unknown
        return "Unknown"
    
    @classmethod
    def label_to_value(cls, label, source="auto"):
        """
        Returns the value associated with the label name.
        
        Args:
            label: Label name
            source: Source segmentation ("synthseg", "bibsnet", "dhcp", "svrtk", "twai", or "auto")
            
        Returns:
            Label value or None if not found
        """
        cls.initialize()
        
        # If auto, search through all sources
        if source == "auto":
            for src_name, src_labels in cls._label_sources.items():
                for key, value in src_labels.items():
                    if value == label:
                        return key
            return None
        
        # Search in the specified source
        if source in cls._label_sources:
            for key, value in cls._label_sources[source].items():
                if value == label:
                    return key
        
        return None
    
    @classmethod
    def get_hemisphere(cls, value, source="auto"):
        """
        Determine which hemisphere a label belongs to based on its value.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            "left", "right", "midline", or "unknown"
        """
        cls.initialize()
   
        # Determine the actual source if "auto" is used
        determined_source = source
        if determined_source == "auto":
            if value >= 1000:  # SynthSeg cortical regions often start high
                determined_source = "synthseg"
            else:
                # Try each source until we find a match
                for src_name, src_labels in cls._label_sources.items():
                    if value in src_labels:
                        determined_source = src_name
                        break
                else:
                    # Default to SynthSeg if still no match
                    determined_source = "synthseg"

        # Check if the determined source has a custom hemisphere mapping
        if determined_source in cls._source_metadata:
            hemisphere_mapping = cls._source_metadata[determined_source].get("hemisphere_mapping", {})
            if value in hemisphere_mapping:
                return hemisphere_mapping[value]

        # If no specific mapping, fall back to checking label name for the determined source
        label = cls.get(value, determined_source)

        right_candidates = {"right": 3, "rh": 2, "_r": 1}
        left_candidates = {"left": 3, "lh": 2, "_l": 1}

        right_score = sum(right_candidates.get(word, 0) for word in label.lower().split())
        left_score = sum(left_candidates.get(word, 0) for word in label.lower().split())

        if right_score > left_score:
            return "right"
        elif left_score > right_score:
            return "left"
        else:
            return "midline" if cls.is_midline(value, determined_source) else "unknown"
    
    @classmethod
    def get_tissue_type(cls, value, source="auto"):
        """
        Determine the tissue type (GM, WM, CSF, other) for a given label.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            "GM", "WM", "CSF", or "other"
        """
        cls.initialize()
        
        # First check if the source has a custom tissue mapping
        if source != "auto" and source in cls._source_metadata:
            tissue_mapping = cls._source_metadata[source].get("tissue_mapping", {})
            if value in tissue_mapping:
                return tissue_mapping[value]
        
        # Otherwise, check label name
        label = cls.get(value, source).lower()
        
        # Check specific labels
        if "white matter" in label or "wm" in label:
            return "WM"
        elif "grey matter" in label or "gray matter" in label or "gm" in label or "cortex" in label:
            return "GM"
        elif "csf" in label or "ventricle" in label:
            return "CSF"
        
        # Check for subcortical structures - these are also GM
        subcortical_terms = [
            "nuclei", "nucleus", "caudate", "putamen", "pallidum", "thalamus",
            "subcortical", "basal ganglia", "lentiform", "accumbens", "amygdala",
            "hippocampus", "hypothalamus", "subthalamic"
        ]
        if any(term in label for term in subcortical_terms):
            return "GM"
        
        # SynthSeg-specific rules
        if source == "auto" or source == "synthseg":
            if "ctx" in label:
                return "GM"  # Cortical regions are GM
            elif value in [2, 41]:
                return "WM"  # Cerebral white matter
            elif value in [3, 42]:
                return "GM"  # Cerebral cortex
            elif value in [4, 5, 14, 15, 24, 43, 44]:
                return "CSF"  # Ventricles and CSF
            # Add specific subcortical values
            elif value in [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]:
                return "GM"  # Subcortical structures
        
        # DHCP-specific rules
        if source == "auto" or source == "dhcp":
            if value in [1, 2, 3, 4, 40, 41, 42, 43, 44, 45, 46, 47]:
                return "GM"  # Subcortical structures
        
        # SVRTK-specific rules
        if source == "auto" or source == "svrtk":
            if value in [14, 15, 16, 17]:  # basal_ganglia_l/r, thalamic_nuclei_l/r
                return "GM"
        
        # TWAI-specific rules
        if source == "auto" or source == "twai":
            if value == 6:  # nuclei
                return "GM"
        
        # If we can't determine, return other
        return "other"
        
    @classmethod
    def get_tissue_subtype(cls, value, source="auto"):
        """
        Determine the detailed tissue subtype for a given label value.
        Extends the basic tissue type (GM, WM, CSF, other) to more specific categories:
        - subcortical_gm: subcortical gray matter (nuclei, basal ganglia, thalamus, etc.)
        - cortical_gm: cortical gray matter
        - wm: white matter
        - csf: cerebrospinal fluid and ventricles
        - cerebellum: cerebellar structures
        - brainstem: brainstem structures
        - other: other tissue types
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            String representing the tissue subtype
        """
        cls.initialize()
        
        # Get base tissue type and label name
        base_tissue = cls.get_tissue_type(value, source)
        label = cls.get(value, source).lower()
        
        # First check if it's one of the specialized structures
        # Cerebellum
        if "cerebellum" in label or "cerebellar" in label or "vermis" in label:
            return "cerebellum"
            
        # Brainstem
        if "brainstem" in label or "brain stem" in label or "brain-stem" in label or "midbrain" in label:
            return "brainstem"
            
        # CSF and ventricles
        if base_tissue == "CSF" or "ventricle" in label or "csf" in label:
            return "csf"
            
        # White matter
        if base_tissue == "WM":
            return "wm"
            
        # Gray matter - divide into cortical and subcortical
        if base_tissue == "GM":
            # Check for cortical areas
            if "ctx" in label or "cortex" in label or "cortical" in label:
                return "cortical_gm"
                
            # Check for subcortical structures
            subcortical_terms = [
                "nuclei", "nucleus", "caudate", "putamen", "pallidum", "thalamus", 
                "subcortical", "basal ganglia", "lentiform", "accumbens", "amygdala",
                "hippocampus", "hypothalamus", "subthalamic"
            ]
            
            if any(term in label for term in subcortical_terms):
                return "subcortical_gm"
                
            # Check for source-specific subcortical values
            if source == "svrtk" or source == "auto":
                subcortical_values = [14, 15, 16, 17]  # basal_ganglia_l/r, thalamic_nuclei_l/r
                if int(value) in subcortical_values:
                    return "subcortical_gm"
                    
            if source == "synthseg" or source == "bibsnet" or source == "auto":
                subcortical_values = [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]
                if int(value) in subcortical_values:
                    return "subcortical_gm"
                    
            if source == "dhcp" or source == "auto":
                subcortical_values = [1, 2, 3, 4, 40, 41, 42, 43, 44, 45, 46, 47]
                if int(value) in subcortical_values:
                    return "subcortical_gm"
                    
            if source == "twai" or source == "auto":
                subcortical_values = [6]  # TWAI nuclei label
                if int(value) in subcortical_values:
                    return "subcortical_gm"
                
            # If no subcortical indicators found, assume cortical
            return "cortical_gm"
            
        # For tissue type "other", try to determine what it might be
        if base_tissue == "other":
            # Check cerebellum
            if source == "synthseg" or source == "bibsnet" or source == "auto":
                if int(value) in [7, 8, 16, 46, 47, 172]:  # Cerebellum and brainstem values
                    if int(value) == 16:
                        return "brainstem"
                    else:
                        return "cerebellum"
                        
            if source == "dhcp" or source == "auto":
                if int(value) in [17, 18, 19]:  # Cerebellum and brainstem
                    if int(value) == 19:
                        return "brainstem"
                    else:
                        return "cerebellum"
                        
            if source == "svrtk" or source == "auto":
                if int(value) in [10, 11, 12, 13]:  # brainstem, cerebellum_l/r, vermis
                    if int(value) == 10:
                        return "brainstem"
                    else:
                        return "cerebellum"
        
        # Default to the base tissue type if no specialization found
        return base_tissue
    
    @classmethod
    def get_cortical_regions(cls, hemisphere="both", source="auto"):
        """
        Get all cortical region labels for a given hemisphere.
        
        Args:
            hemisphere: "left", "right", or "both"
            source: Source segmentation
            
        Returns:
            Dictionary mapping label values to names
        """
        cls.initialize()
        result = {}
        
        # If source is specified, only search that source
        if source != "auto":
            if source not in cls._label_sources:
                return result
                
            for key, value in cls._label_sources[source].items():
                # Check if it's a cortical region
                is_cortical = False
                if "cortical" in cls._source_metadata.get(source, {}):
                    # Use metadata if available
                    is_cortical = key in cls._source_metadata[source].get("cortical", [])
                else:
                    # Otherwise guess based on name
                    if "ctx" in value.lower() or "cortex" in value.lower() or "gm" in value.lower():
                        is_cortical = True
                
                if is_cortical:
                    hemi = cls.get_hemisphere(key, source)
                    if hemisphere == "both" or hemisphere == hemi:
                        result[key] = value
            
            return result
        
        # If auto, start with SynthSeg which has well-defined cortical regions
        if source == "auto" or source == "synthseg":
            for key, value in cls._label_sources.get("synthseg", {}).items():
                if "ctx" in value.lower():
                    if hemisphere == "both" or \
                       (hemisphere == "left" and "lh" in value.lower()) or \
                       (hemisphere == "right" and "rh" in value.lower()):
                        result[key] = value
        
        # Check other sources with cortical regions
        for src_name, meta in cls._source_metadata.items():
            if meta.get("is_cortical", False) and src_name != "synthseg":
                for key, value in cls._label_sources[src_name].items():
                    if cls.get_tissue_type(key, src_name) == "GM":
                        hemi = cls.get_hemisphere(key, src_name)
                        if hemisphere == "both" or hemisphere == hemi:
                            result[key] = value
        
        return result
        
    @classmethod
    def is_valid_label(cls, value, source="auto"):
        """
        Check if a label value is valid for the given segmentation.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if valid, False otherwise
        """
        cls.initialize()
        return cls.get(value, source) != "Unknown"
    
    @classmethod
    def get_all_values(cls, source="auto") -> set:
        """
        Get all label values for the given source.
        
        Args:
            source: Source segmentation
            
        Returns:
            Set of all label values
        """
        cls.initialize()
        
        if source == "auto":
            # Return values from all sources
            result = set()
            for src in cls._label_sources.values():
                result.update(src.keys())
            return result
        
        if source in cls._label_sources:
            return set(cls._label_sources[source].keys())
        
        return set()
        
    @classmethod
    def get_region(cls, value, source="auto"):
        """
        Get the anatomical region for a label value.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            Anatomical region name
        """
        # Get label name
        label = cls.get(value, source)
        
        # Extract region name by removing hemisphere and tissue type indicators
        for prefix in ["left ", "right ", "ctx-lh-", "ctx-rh-", "gm", "wm", "_l", "_r"]:
            label = label.replace(prefix, "")
        
        return label.strip()
        
    @classmethod
    def get_lobe(cls, value, source="auto"):
        """
        Get the lobe that a label belongs to.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            "frontal", "temporal", "parietal", "occipital", "limbic", "insula", or "other"
        """
        # Get label name
        label = cls.get(value, source).lower()
        region = cls.get_region(value, source).lower()
        
        # Check for frontal lobe regions
        if any(term in region for term in ["frontal", "precentral", "caudalmiddlefrontal", "rostralmiddlefrontal", 
                                          "parsopercularis", "parsorbitalis", "parstriangularis", "superiorfrontal", 
                                          "frontalpole", "orbitofrontal", "paracentral"]):
            return "frontal"
            
        # Check for temporal lobe regions
        elif any(term in region for term in ["temporal", "bankssts", "entorhinal", "fusiform", "superiortemporal", 
                                           "middletemporal", "inferiortemporal", "temporalpole", 
                                           "transversetemporal", "anterior temporal"]):
            return "temporal"
            
        # Check for parietal lobe regions
        elif any(term in region for term in ["parietal", "postcentral", "precuneus", "supramarginal", 
                                           "inferiorparietal", "superiorparietal"]):
            return "parietal"
            
        # Check for occipital lobe regions
        elif any(term in region for term in ["occipital", "cuneus", "pericalcarine", "lingual", "lateraloccipital"]):
            return "occipital"
            
        # Check for limbic regions
        elif any(term in region for term in ["cingulate", "isthmus", "parahippocampal", "hippocampus", "amygdala", 
                                           "rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate"]):
            return "limbic"
            
        # Check for insula region
        elif "insula" in region:
            return "insula"
            
        # If we can't determine, return other
        return "other"
        
    @classmethod
    def is_nuclei(cls, value, source="auto"):
        """
        Determine if a label represents brain nuclei (subcortical gray matter structures).
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is a nuclei structure, False otherwise
        """
        # Get label name and tissue type
        label = cls.get(value, source).lower()
        tissue = cls.get_tissue_type(value, source)
        
        # If tissue type is already known to not be GM, it's not nuclei
        if tissue != "GM" and tissue != "other":
            return False
            
        # Check common nuclei terms in the label
        nuclei_terms = [
            "nuclei", "nucleus", "caudate", "putamen", "pallidum", "thalamus", 
            "subthalamic", "basal ganglia", "lentiform", "accumbens", "amygdala",
            "subcortical", "hypothalamus"
        ]
        
        if any(term in label for term in nuclei_terms):
            return True
            
        # Check specific label values based on segmentation source
        if source == "svrtk" or source == "auto":
            # SVRTK has specific labels for basal ganglia and thalamic nuclei
            nuclei_values = [14, 15, 16, 17]  # basal_ganglia_l/r, thalamic_nuclei_l/r
            if int(value) in nuclei_values:
                return True
                
        if source == "synthseg" or source == "bibsnet" or source == "auto":
            nuclei_values = [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]
            if int(value) in nuclei_values:
                return True
                
        if source == "dhcp" or source == "auto":
            nuclei_values = [1, 2, 3, 4, 40, 41, 42, 43, 44, 45, 46, 47]
            if int(value) in nuclei_values:
                return True
                
        if source == "twai" or source == "auto":
            if int(value) == 6:  # TWAI nuclei label
                return True
                
        return False
    
    @classmethod
    def is_basal_ganglia(cls, value, source="auto"):
        """
        Determine if a label specifically represents basal ganglia.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is a basal ganglia structure, False otherwise
        """
        # Get label name, tissue subtype, and hemisphere
        label = cls.get(value, source).lower()
        tissue_subtype = cls.get_tissue_subtype(value, source)
        
        # If not subcortical gray matter, it's not basal ganglia
        if tissue_subtype != "subcortical_gm" and tissue_subtype != "GM" and tissue_subtype != "other":
            return False
            
        # Check for basal ganglia specific terms
        if "basal ganglia" in label or "basal_ganglia" in label:
            return True
            
        # Check for specific nuclei that are part of basal ganglia
        basal_ganglia_terms = [
            "caudate", "putamen", "pallidum", "striatum", "lentiform", 
            "accumbens", "globus pallidus", "substantia nigra"
        ]
        
        if any(term in label for term in basal_ganglia_terms):
            return True
            
        # Check specific label values based on segmentation source
        if source == "svrtk" or source == "auto":
            # SVRTK has specific labels for basal ganglia
            basal_ganglia_values = [14, 15]  # basal_ganglia_l, basal_ganglia_r
            if int(value) in basal_ganglia_values:
                return True
                
        if source == "synthseg" or source == "bibsnet" or source == "auto":
            # SynthSeg basal ganglia values (caudate, putamen, pallidum, accumbens)
            basal_ganglia_values = [11, 12, 13, 26, 50, 51, 52, 58]
            if int(value) in basal_ganglia_values:
                return True
                
        if source == "dhcp" or source == "auto":
            # DHCP basal ganglia values
            basal_ganglia_values = [40, 41, 46, 47]  # caudate nucleus, lentiform nucleus
            if int(value) in basal_ganglia_values:
                return True
                
        if source == "twai" or source == "auto":
            # TWAI may have values for basal ganglia in newer versions
            if int(value) == 6:  # nuclei label
                # If the label mentions any basal ganglia structure, return true
                return any(term in label for term in basal_ganglia_terms)
                
        return False
    
    @classmethod
    def is_thalamus(cls, value, source="auto"):
        """
        Determine if a label specifically represents thalamus.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is a thalamus structure, False otherwise
        """
        # Get label name, tissue subtype, and hemisphere
        label = cls.get(value, source).lower()
        tissue_subtype = cls.get_tissue_subtype(value, source)
        
        # If not subcortical gray matter, it's not thalamus
        if tissue_subtype != "subcortical_gm" and tissue_subtype != "GM" and tissue_subtype != "other":
            return False
            
        # Check for thalamus specific terms
        if "thalamus" in label or "thalamic" in label or "diencephalon" in label:
            return True
            
        # Check specific label values based on segmentation source
        if source == "svrtk" or source == "auto":
            # SVRTK has specific labels for thalamic nuclei
            thalamus_values = [16, 17]  # thalamic_nuclei_l, thalamic_nuclei_r
            if int(value) in thalamus_values:
                return True
                
        if source == "synthseg" or source == "bibsnet" or source == "auto":
            # SynthSeg/BIBSnet thalamus values
            thalamus_values = [10, 28, 49, 60]  # Left/Right Thalamus Proper, Left/Right Ventral Diencephalon
            if int(value) in thalamus_values:
                return True
                
        if source == "dhcp" or source == "auto":
            # DHCP thalamus values (high/low intensity parts in T2)
            thalamus_values = [42, 43, 86, 87]
            if int(value) in thalamus_values:
                return True
                
        if source == "twai" or source == "auto":
            if int(value) == 6:  # nuclei label
                # If the label mentions thalamus, return true
                return "thalamus" in label or "thalamic" in label
                
        return False
    
    @classmethod
    def is_lateral_ventricle(cls, value, source="auto", hemisphere="both"):
        """
        Determine if a label represents a lateral ventricle.
        
        Args:
            value: Label value
            source: Source segmentation
            hemisphere: Which hemisphere to check ("left", "right", or "both")
            
        Returns:
            True if the label is a lateral ventricle, False otherwise
        """
        # Get label name, hemisphere, and tissue type
        label = cls.get(value, source).lower()

        if "lateral ventricle" in label or "lateral_ventricle" in label:
            return True
       
        if "ventricle" in label and "lateral" in label:
            return not cls.is_third_ventricle(value, source) and not cls.is_fourth_ventricle(value, source)
        
        return False
    
    @classmethod
    def is_third_ventricle(cls, value, source="auto"):
        """
        Determine if a label represents the third ventricle.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is the third ventricle, False otherwise
        """
        # Get label name and tissue subtype
        label = cls.get(value, source).lower()   

        # Check for third ventricle in label (most reliable indicator)
        if "third ventricle" in label or "3rd ventricle" in label or "third_ventricle" in label:
            return True       
                
        return False
    
    @classmethod
    def is_fourth_ventricle(cls, value, source="auto"):
        """
        Determine if a label represents the fourth ventricle.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is the fourth ventricle, False otherwise
        """
        # Get label name and tissue subtype
        label = cls.get(value, source).lower()

        if "fourth ventricle" in label or "4th ventricle" in label or "fourth_ventricle" in label:
            return True       
                
        return False
    
    @classmethod
    def is_corpus_callosum(cls, value, source="auto"):
        """
        Determine if a label represents the corpus callosum.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is corpus callosum, False otherwise
        """
        # Get label name and tissue type
        label = cls.get(value, source).lower()
        
        # Check for corpus callosum in label (most reliable indicator)
        if "corpus callosum" in label or "corpus_callosum" in label or "cc_" in label:
            return True   
        return False
        
    @classmethod
    def is_csf(cls, value, source="auto"):
        """
        Determine if a label represents CSF spaces.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is CSF, False otherwise
        """
        # Get label name
        label = cls.get(value, source).lower()
        tissue = cls.get_tissue_type(value, source)
        
        # If a specific ventricle, return False (handled by specific ventricle methods)
        if (cls.is_lateral_ventricle(value, source) or 
            cls.is_third_ventricle(value, source) or 
            cls.is_fourth_ventricle(value, source)):
            return False
        
        # If tissue type is already known to be CSF
        if tissue == "CSF":
            return True
            
        # Check common CSF terms in the label
        csf_terms = [
            "csf", "cerebrospinal", "fluid", "liquor"
        ]
        
        if any(term in label for term in csf_terms):
            return True
            
        # Check specific label values based on segmentation source
        if source == "synthseg" or source == "bibsnet" or source == "auto":
            csf_values = [24]  # Just CSF, not ventricles
            if int(value) in csf_values:
                return True
                
        if source == "dhcp" or source == "auto":
            csf_values = [83]  # Just CSF, not ventricles
            if int(value) in csf_values:
                return True
                
        if source == "twai" or source == "auto":
            if int(value) in [2, 4]:  # TWAI CSF labels (intra and extra axial)
                return True
                
        if source == "svrtk" or source == "auto":
            if int(value) in [1, 2]:  # SVRTK CSF labels (extra_axial_csf_l/r)
                return True
                
        return False

    @classmethod
    def is_cerebellum(cls, value: int, source: str) -> bool:
        """
        Determine if a label represents the cerebellum.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is cerebellum, False otherwise
        """
        # Get label name
        label = cls.get(value, source).lower()

        if "cerebellum" in label or "cerebellum_" in label:
            return True
        
        return False
    

    @classmethod
    def is_vermis(cls, value: int, source: str) -> bool:
        """
        Determine if a label represents the vermis.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is vermis, False otherwise
        """
        label = cls.get(value, source).lower()

        if "vermis" in label or "vermis_" in label:
            return True

        return False
    
    @classmethod
    def is_brainstem(cls, value: int, source: str) -> bool:
        """
        Determine if a label represents the brainstem.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is brainstem, False otherwise
        """
        label = cls.get(value, source).lower()  

        if "brainstem" in label or "brainstem_" in label:
            return True

        return False
    
    @classmethod
    def is_midline(cls, value, source):
        """
        Determine if a label represents a midline structure.
        
        Args:
            value: Label value
            source: Source segmentation
            
        Returns:
            True if the label is midline, False otherwise
        """
        label = cls.get(value, source).lower()
        return cls.is_vermis(value, source) or cls.is_brainstem(value, source) or cls.is_corpus_callosum(value, source) \
                or cls.is_third_ventricle(value, source) or cls.is_fourth_ventricle(value, source)  
        
    
# Initialize the label sources when the module is imported
BrainLabels.initialize() 