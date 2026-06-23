"""Configuration module for EBGTrack.

This module provides the configuration API and moves hard-coded defaults into
JSON files stored in :mod:`ebgtrack.configs`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from ..utils.io import ensure_dir_exists
from ..utils.exceptions import ConfigurationError, DirectoryNotFound


# --- Package-level paths (relative to ebgtrack package root) ---
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = str(PACKAGE_ROOT)

CCFIX_DIR = str(PACKAGE_ROOT / "ccfix")
DRAWEM_CC = str(PACKAGE_ROOT / "ccfix" / "DrawEM.cc")
EMBASE_CC = str(PACKAGE_ROOT / "ccfix" / "EMBase.cc")


# --- User config location (~/.EBGTrack/config.json) ---
CONFIG_DIR = os.path.expanduser("~/.EBGTrack")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")

# Cohort storage directory - default to ~/.EBGTrack/cohorts
COHORTS_DIR = os.path.join(CONFIG_DIR, "cohorts")


# --- Defaults are stored as JSON in this package ---
DEFAULT_CONFIGS_DIR = Path(__file__).resolve().parent

DEFAULT_CONFIG_JSON_FILES: Dict[str, str] = {
    "base": "default_config.base.json",
    "docker_images": "docker_images.json",
    "surface_extraction": "surface_extraction.json",
    "cortical_features": "cortical_features.json",
    "subcortical_structures_features": "subcortical_structures_features.json",
    "nesvor": "nesvor.json",
    "niftymic": "niftymic.json",
    "default_dirs": "default_dirs.json",
    "age_prefix": "age_prefix.json",
    "default_params": "default_params.json",
    "cortical_lobes": "cortical_lobes.json",
    "subcortical_structures": "subcortical_structures.json",
}


def _read_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_available_modular_config_files() -> List[str]:
    """List all available modular JSON configuration files shipped with EBGTrack."""
    return sorted(DEFAULT_CONFIG_JSON_FILES.keys())


def list_available_modular_config_files_paths() -> Dict[str, str]:
    """Return a mapping name -> absolute path of the shipped JSON configs."""
    return {
        name: str(DEFAULT_CONFIGS_DIR / filename)
        for name, filename in DEFAULT_CONFIG_JSON_FILES.items()
    }


def load_default_config_json(name: str) -> Any:
    """Load one of the shipped default JSON config blobs by name."""
    if name not in DEFAULT_CONFIG_JSON_FILES:
        raise ConfigurationError(
            f"Unknown default config '{name}'. Available: {list_available_modular_config_files()}"
        )
    return _read_json_file(DEFAULT_CONFIGS_DIR / DEFAULT_CONFIG_JSON_FILES[name])


def list_current_config_sections() -> List[str]:
    """List the top-level sections present in the *current* user config."""
    return sorted(load_config().keys())


def list_default_config_sections() -> List[str]:
    """List the top-level sections present in the assembled DEFAULT_CONFIG."""
    return sorted(DEFAULT_CONFIG.keys())


# --- Load shipped defaults ---
_DEFAULT_BASE = load_default_config_json("base")
_DEFAULT_DOCKER_IMAGES = load_default_config_json("docker_images")
_DEFAULT_SURFACE_EXTRACTION = load_default_config_json("surface_extraction")
_DEFAULT_CORTICAL_FEATURES = load_default_config_json("cortical_features")
_DEFAULT_SUBCORTICAL_STRUCTURES_FEATURES = load_default_config_json(
    "subcortical_structures_features"
)
_DEFAULT_NESVOR = load_default_config_json("nesvor")
_DEFAULT_NIFTYMIC = load_default_config_json("niftymic")

DEFAULT_DIRS: Dict[str, str] = load_default_config_json("default_dirs")
AGE_PREFIX: Dict[str, str] = load_default_config_json("age_prefix")
DEFAULT_PARAMS: Dict[str, Any] = load_default_config_json("default_params")
CORTICAL_LOBES: Dict[str, int] = load_default_config_json("cortical_lobes")
SUBCORTICAL_STRUCTURES: List[str] = load_default_config_json("subcortical_structures")


# Default configuration (same structure as before)
DEFAULT_CONFIG: Dict[str, Any] = {
    **_DEFAULT_BASE,
    "docker_images": _DEFAULT_DOCKER_IMAGES,
    "surface_extraction": _DEFAULT_SURFACE_EXTRACTION,
    "cortical_features": _DEFAULT_CORTICAL_FEATURES,
    "subcortical_structures": _DEFAULT_SUBCORTICAL_STRUCTURES_FEATURES,
    "nesvor": _DEFAULT_NESVOR,
    "niftymic": _DEFAULT_NIFTYMIC,
}


def ensure_config_dir() -> None:
    """Ensure configuration directory exists."""
    ensure_dir_exists(CONFIG_DIR)


def load_config() -> Dict[str, Any]:
    """Load configuration from file, creating default if it doesn't exist."""
    ensure_config_dir()

    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()

    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
            # Update with any new default keys (top-level only; preserved behavior)
            updated = False
            for key, value in DEFAULT_CONFIG.items():
                if key not in config:
                    config[key] = value
                    updated = True
            if updated:
                save_config(config)
            return config
    except Exception as e:
        from ..utils.print_utils import print_error
        print_error(f"Error loading config, using defaults: {str(e)}")
        return DEFAULT_CONFIG.copy()


def save_config(config: Dict[str, Any]) -> None:
    """Save configuration to file."""
    ensure_config_dir()
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def get_config_value(key: str) -> Any:
    """Get a specific configuration value."""
    config = load_config()
    return config.get(key)


def set_config_value(key: str, value: Any) -> None:
    """Set a specific configuration value."""
    config = load_config()
    config[key] = value
    save_config(config)


def set_config_cortical_features(key: str, value: Any) -> None:
    """Set a specific configuration value for cortical features."""
    config = load_config()
    config["cortical_features"][key] = value
    save_config(config)


def get_config_cortical_features(key: str) -> Any:
    """Get a specific configuration value for cortical features."""
    config = load_config()
    return config["cortical_features"][key]


def set_config_subcortical_structure_features(key: str, value: Any) -> None:
    """Set a specific configuration value for subcortical structures."""
    config = load_config()
    config["subcortical_structures"][key] = value
    save_config(config)


def get_config_subcortical_structure_features(key: str) -> Any:
    """Get a specific configuration value for subcortical structures."""
    config = load_config()
    return config["subcortical_structures"][key]


def set_config_surface_extraction(key: str, value: Any) -> None:
    """Set a specific configuration value for surface extraction."""
    config = load_config()
    config["surface_extraction"][key] = value
    save_config(config)


def get_config_surface_extraction(key: str) -> Any:
    """Get a specific configuration value for surface extraction."""
    config = load_config()
    return config["surface_extraction"][key]


def list_config_surface_extraction() -> List[str]:
    """List all configuration values for surface extraction."""
    config = load_config()
    return list(config["surface_extraction"].keys())


def list_config_cortical_features() -> List[str]:
    """List all configuration values for cortical features."""
    config = load_config()
    return list(config["cortical_features"].keys())


def set_twai_repository_path(path: str) -> None:
    """Set the default TWAI repository path."""
    if not os.path.exists(path):
        raise DirectoryNotFound(path)
    set_config_value("twai_repository_path", path)


def set_synthseg_conda_env(env: str) -> None:
    """Set the default SynthSeg conda environment."""
    set_config_value("synthseg_conda_env", env)


def get_synthseg_conda_env() -> Optional[str]:
    """Get the default SynthSeg conda environment."""
    return get_config_value("synthseg_conda_env")


def set_synthseg_repository_path(path: str) -> None:
    """Set the default SynthSeg repository path."""
    if not os.path.exists(path):
        raise DirectoryNotFound(path)
    set_config_value("synthseg_repository_path", path)


def set_data_dir(path: str) -> None:
    """Set the default data directory."""
    if not os.path.exists(path):
        raise DirectoryNotFound(path)
    set_config_value("data_dir", path)


def get_twai_repository_path() -> Optional[str]:
    """Get the default TWAI repository path."""
    return get_config_value("twai_repository_path")


def get_synthseg_repository_path() -> Optional[str]:
    """Get the default SynthSeg repository path."""
    return get_config_value("synthseg_repository_path")


def set_atlas_dir(path: str, scan_type: str) -> None:
    """Set the atlas directory for a scan type ('fetal' or 'neonatal').

    The directory is expected to contain one atlas template file per age
    (e.g. ``ga_21.nii.gz``, ``ga_22.nii.gz``, ...); the closest age to the
    scan being processed is selected automatically at registration time.
    """
    if scan_type not in ("fetal", "neonatal"):
        raise ConfigurationError("scan_type must be 'fetal' or 'neonatal'")
    if not os.path.exists(path):
        raise DirectoryNotFound(path)
    current = get_config_value("atlas_dir") or {}
    current[scan_type] = path
    set_config_value("atlas_dir", current)


def get_atlas_dir(scan_type: str = None) -> Optional[Any]:
    """Get the atlas directory for a scan type, or the full mapping if scan_type is None."""
    current = get_config_value("atlas_dir") or {}
    return current.get(scan_type) if scan_type else current


def set_synthseg_use_cpu(use_cpu: bool) -> None:
    """Set whether to use CPU for SynthSeg."""
    set_config_value("synthseg_use_cpu", use_cpu)


def get_synthseg_use_cpu() -> bool:
    """Get whether to use CPU for SynthSeg."""
    return get_config_value("synthseg_use_cpu") or False


def get_data_dir() -> Optional[str]:
    """Get the default data directory."""
    return get_config_value("data_dir")


def get_nesvor_params(scan_type: str = None) -> Dict[str, Any]:
    """Get the default Nesvor parameters."""
    return get_config_value("nesvor")[scan_type] if scan_type else get_config_value("nesvor")


def get_niftymic_params(scan_type: str = None) -> Dict[str, Any]:
    """Get the default NiftyMIC parameters."""
    return (
        get_config_value("niftymic")[scan_type]
        if scan_type
        else get_config_value("niftymic")
    )


def set_nesvor_params(params: Dict[str, Any], scan_type: str) -> None:
    """Set the default Nesvor parameters (merge into existing)."""
    if scan_type not in ("fetal", "neonatal"):
        raise ConfigurationError("scan_type must be 'fetal' or 'neonatal'")
    if not isinstance(params, dict):
        raise ConfigurationError("params must be a dictionary")

    current = get_nesvor_params()  # returns the whole 'nesvor' dict
    existing = current.get(scan_type, {})
    updated = {**existing, **params}
    current[scan_type] = updated
    set_config_value("nesvor", current)


def set_niftymic_params(params: Dict[str, Any], scan_type: str) -> None:
    """Set the default NiftyMIC parameters (merge into existing)."""
    if scan_type not in ("fetal", "neonatal"):
        raise ConfigurationError("scan_type must be 'fetal' or 'neonatal'")
    if not isinstance(params, dict):
        raise ConfigurationError("params must be a dictionary")

    current = get_niftymic_params()  # returns the whole 'niftymic' dict
    existing = current.get(scan_type, {})
    updated = {**existing, **params}
    current[scan_type] = updated
    set_config_value("niftymic", current)


def get_docker_image(pipeline: str) -> str:
    """Get the docker image for a specific pipeline."""
    config = load_config()
    return config["docker_images"].get(pipeline, DEFAULT_CONFIG["docker_images"][pipeline])


def restore_defaults(key: Optional[str] = None) -> None:
    """Restore configuration to default values.
    
    Args:
        key: Optional specific configuration key to restore. If None, restores all configuration.
             If provided, only restores that specific key to its default value.
    """
    if key is None:
        # Restore all configuration
        save_config(DEFAULT_CONFIG.copy())
    else:
        # Restore only specific key
        if key not in DEFAULT_CONFIG:
            raise ConfigurationError(
                f"Unknown configuration key '{key}'. Available keys: {list(DEFAULT_CONFIG.keys())}"
            )
        config = load_config()
        config[key] = DEFAULT_CONFIG[key]
        save_config(config)


def set_cohorts_dir(path: str) -> None:
    """Set the cohorts directory."""
    if not os.path.exists(path):
        ensure_dir_exists(path)
    set_config_value("cohorts_dir", path)


def get_cohorts_dir() -> str:
    """Get the cohorts directory, creating default if not set."""
    cohorts_dir = get_config_value("cohorts_dir")
    if cohorts_dir is None:
        cohorts_dir = COHORTS_DIR
        ensure_dir_exists(cohorts_dir)
        set_config_value("cohorts_dir", cohorts_dir)
    return cohorts_dir


def get_verbosity() -> int:
    """Get the current verbosity level."""
    return get_config_value("verbosity")


def set_verbosity(level: int) -> None:
    """Set the verbosity level."""
    if not isinstance(level, int) or level < 0:
        raise ConfigurationError("Verbosity level must be a non-negative integer.")
    set_config_value("verbosity", level)
