"""
Age-indexed atlas discovery for atlas registration.

An atlas directory is expected to contain one intensity template volume per
age, with the age (in weeks, integer or decimal) encoded somewhere in the
filename (e.g. ``ga_21.nii.gz``, ``21.5.nii.gz``, ``STA21.nii.gz``). No fixed
naming convention is enforced: the first number found in each filename is
taken as that template's age in weeks. Files that look like auxiliary
segmentation/parcellation volumes shipped alongside the intensity template
(matching ``_mask``, ``_tissue``, ``_regional``, ``_seg``, ``_label`` /
``_labels``, ``_parcellation`` anywhere in the name) are skipped, since they
share the same age but are not the registration target.
"""

import glob
import os
import re
from typing import Dict, Optional, Tuple

from ..utils.exceptions import DirectoryNotFound, ConfigurationError

_AGE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")

_NIFTI_EXTENSIONS = (".nii.gz", ".nii")

_AUXILIARY_PATTERN = re.compile(
    r"(_mask|_tissue|_regional|_seg|_labels?|_parcellation)(\.|$)", re.IGNORECASE
)


def _strip_nifti_extension(filename: str) -> str:
    for ext in _NIFTI_EXTENSIONS:
        if filename.endswith(ext):
            return filename[: -len(ext)]
    return filename


def list_atlas_ages(atlas_dir: str) -> Dict[float, str]:
    """List available atlas intensity templates in a directory, indexed by age in weeks.

    Args:
        atlas_dir: Directory containing one NIfTI atlas template per age.

    Returns:
        Dictionary mapping age (weeks, float) to the atlas file path.

    Raises:
        DirectoryNotFound: If atlas_dir does not exist.
        ConfigurationError: If no parsable atlas files are found in atlas_dir.
    """
    if not os.path.isdir(atlas_dir):
        raise DirectoryNotFound(atlas_dir)

    candidates = sorted(
        glob.glob(os.path.join(atlas_dir, "*.nii.gz"))
        + glob.glob(os.path.join(atlas_dir, "*.nii"))
    )

    ages: Dict[float, str] = {}
    for path in candidates:
        filename = os.path.basename(path)
        if _AUXILIARY_PATTERN.search(filename):
            continue
        stem = _strip_nifti_extension(filename)
        match = _AGE_PATTERN.search(stem)
        if not match:
            continue
        age = float(match.group(1))
        ages[age] = path

    if not ages:
        raise ConfigurationError(
            f"No atlas templates with a parsable age found in '{atlas_dir}'. "
            "Expected NIfTI files with the age (in weeks) encoded in the filename, "
            "e.g. 'ga_21.nii.gz'."
        )

    return ages


def find_nearest_atlas(atlas_dir: str, target_age_weeks: float) -> Tuple[str, float]:
    """Find the atlas template whose age is closest to the target age.

    Args:
        atlas_dir: Directory containing one NIfTI atlas template per age.
        target_age_weeks: Age (in weeks) of the scan being registered.

    Returns:
        Tuple of (atlas_file_path, atlas_age_weeks) for the closest match.
    """
    ages = list_atlas_ages(atlas_dir)
    nearest_age = min(ages.keys(), key=lambda age: abs(age - target_age_weeks))
    return ages[nearest_age], nearest_age
