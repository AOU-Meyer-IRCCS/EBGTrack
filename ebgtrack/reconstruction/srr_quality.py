"""
SRR reconstruction quality scoring utilities.

Provides lightweight image-based metrics to rank multiple SRR outputs
(e.g. btfe vs tse for the same ris session) and pick the best candidate.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

try:
    import nibabel as nib
except ImportError:  # pragma: no cover
    nib = None


@dataclass
class SRRQualityReport:
    """Quality report for a single SRR volume."""
    path: str
    score: float
    success: bool
    nonzero_fraction: float
    mean_intensity: float
    std_intensity: float
    sharpness: float
    metadata_success: Optional[bool] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _load_nifti(path: Union[str, Path]) -> np.ndarray:
    if nib is None:
        raise ImportError("nibabel is required for SRR quality scoring")
    return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32))


def _metadata_last_success(metadata_path: Path) -> Optional[bool]:
    if not metadata_path.is_file():
        return None
    try:
        payload = json.loads(metadata_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    runs: List[Dict[str, Any]] = []
    if isinstance(payload, dict):
        for method_runs in payload.values():
            if isinstance(method_runs, list):
                runs.extend(method_runs)
    if not runs:
        return None
    last = runs[-1]
    return bool(last.get("success", False))


def score_srr_reconstruction(
    srr_path: Union[str, Path],
    metadata_path: Optional[Union[str, Path]] = None,
) -> SRRQualityReport:
    """
    Score an SRR reconstruction volume.

    Higher scores indicate better candidates. Failed metadata or empty volumes
    receive strongly negative scores.
    """
    srr_path = Path(srr_path)
    if metadata_path is None:
        metadata_path = srr_path.parent / "srr_metadata.json"
    else:
        metadata_path = Path(metadata_path)

    if not srr_path.is_file():
        return SRRQualityReport(
            path=str(srr_path),
            score=-1e9,
            success=False,
            nonzero_fraction=0.0,
            mean_intensity=0.0,
            std_intensity=0.0,
            sharpness=0.0,
            metadata_success=_metadata_last_success(metadata_path),
            error="missing_srr_file",
        )

    metadata_success = _metadata_last_success(metadata_path)
    if metadata_success is False:
        return SRRQualityReport(
            path=str(srr_path),
            score=-1e8,
            success=False,
            nonzero_fraction=0.0,
            mean_intensity=0.0,
            std_intensity=0.0,
            sharpness=0.0,
            metadata_success=False,
            error="metadata_reported_failure",
        )

    try:
        data = _load_nifti(srr_path)
    except Exception as exc:
        return SRRQualityReport(
            path=str(srr_path),
            score=-1e7,
            success=False,
            nonzero_fraction=0.0,
            mean_intensity=0.0,
            std_intensity=0.0,
            sharpness=0.0,
            metadata_success=metadata_success,
            error=f"load_error: {exc}",
        )

    mask = data > 0
    if not mask.any():
        return SRRQualityReport(
            path=str(srr_path),
            score=-1e6,
            success=False,
            nonzero_fraction=0.0,
            mean_intensity=0.0,
            std_intensity=0.0,
            sharpness=0.0,
            metadata_success=metadata_success,
            error="empty_volume",
        )

    vals = data[mask]
    mean_intensity = float(vals.mean())
    std_intensity = float(vals.std())
    nonzero_fraction = float(mask.mean())

    gx, gy, gz = np.gradient(data)
    grad = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    sharpness = float(grad[mask].mean())

    # Contrast-to-noise proxy combined with edge sharpness and brain coverage.
    cnr_proxy = mean_intensity / (std_intensity + 1e-6)
    score = float(cnr_proxy * sharpness * nonzero_fraction)

    if metadata_success:
        score *= 1.1

    file_bonus = min(os.path.getsize(srr_path) / (5 * 1024 * 1024), 1.0)
    score *= 0.9 + 0.1 * file_bonus

    return SRRQualityReport(
        path=str(srr_path),
        score=score,
        success=True,
        nonzero_fraction=nonzero_fraction,
        mean_intensity=mean_intensity,
        std_intensity=std_intensity,
        sharpness=sharpness,
        metadata_success=metadata_success,
    )


def pick_best_srr(candidates: List[Union[str, Path]]) -> SRRQualityReport:
    """Return the quality report for the best candidate path."""
    reports = [score_srr_reconstruction(path) for path in candidates]
    return max(reports, key=lambda report: report.score)
