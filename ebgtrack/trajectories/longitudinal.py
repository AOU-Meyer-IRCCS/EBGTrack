"""
Single-subject trajectory prediction for subjects with multiple scans.

Unlike the cross-sectional AnomalyFlagger techniques in `anomaly.py` (which score
each scan independently against the reference curve), this module asks a different
question: given a subject's *first* scan, how well does the reference curve predict
their *second* scan?

Two predictions are compared:
- "naive": the reference curve's value at the second scan's age, ignoring the first
  scan entirely (equivalent to assuming the subject sits exactly on the population
  curve).
- "offset_carried": the reference curve's value at the second age, shifted by the
  subject's own residual observed at the first scan (assuming the subject keeps a
  stable individual offset from the population curve rather than converging to it).

This is deliberately not a learned model: with only a handful of subjects having two
scans at genuinely different ages, fitting anything new on them would overfit. Both
predictions reuse the already-fitted reference curve from an AnomalyDetector; only the
single observed offset at the first scan is subject-specific.
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .anomaly import AnomalyDetector, _BinnedSigmaCurve
from .hierarchy import _reduce_values


def find_subjects_with_multiple_scans(
    accessor: 'FeatureAccessor', min_age_gap: float = 1.0,
) -> pd.DataFrame:
    """
    Find subjects with at least two scans at genuinely different ages, from the same
    data an AnomalyDetector/FeatureAccessor already draws on - not a separate CSV
    parse. A subject scanned once but with multiple acquisition sequences (e.g. tse
    + btfe) at the same visit shares one `scan_age`, so grouping on the distinct
    `scan_age` values per subject (rather than counting rows) excludes those.

    Args:
        accessor: FeatureAccessor already filtered to a single
            (structure, hemisphere, feature) combination - the same one whose
            AnomalyDetector will be used for prediction.
        min_age_gap: Minimum age difference between two scans to count them as two
            distinct timepoints rather than repeat acquisitions of the same visit.

    Returns:
        DataFrame with one row per subject with >=2 distinct scan ages, columns
        subject_id, ages (sorted list), n_scans.
    """
    data = accessor._get_filtered_data()
    rows = []
    for subject_id, group in data.groupby('subject_id'):
        ages = sorted(group['scan_age'].unique())
        distinct_ages: List[float] = []
        for age in ages:
            if not distinct_ages or age - distinct_ages[-1] >= min_age_gap:
                distinct_ages.append(float(age))
        if len(distinct_ages) >= 2:
            rows.append({'subject_id': subject_id, 'ages': distinct_ages, 'n_scans': len(distinct_ages)})
    return pd.DataFrame(rows)


def _value_at_age(accessor: 'FeatureAccessor', subject_id: str, age: float, reduction: str,
                   tolerance: float = 0.5) -> Optional[float]:
    """Reduced feature value for `subject_id`'s scan closest to `age`, within `tolerance`."""
    data = accessor._get_filtered_data()
    subject_rows = data[data['subject_id'] == subject_id]
    if subject_rows.empty:
        return None
    diffs = (subject_rows['scan_age'] - age).abs()
    closest_idx = diffs.idxmin()
    if diffs.loc[closest_idx] > tolerance:
        return None
    return _reduce_values(subject_rows.loc[closest_idx, 'values'], reduction)


def predict_next_scan(
    detector: AnomalyDetector,
    subject_id: str,
    t1: float,
    t2: float,
    y1: float,
    sigma_curve: Optional[_BinnedSigmaCurve] = None,
) -> dict:
    """
    Predict a subject's second-scan value from their first, using `detector`'s
    already-fitted reference curve (no new fitting on the subject or on patient data).

    Args:
        detector: A fitted AnomalyDetector (fit() already called, or flag() called at
            least once) - supplies the reference curve f(t).
        subject_id: For bookkeeping in the returned dict only.
        t1, t2: Ages of the first and second scan.
        y1: Observed (reduced) feature value at the first scan.
        sigma_curve: Optional `_BinnedSigmaCurve` (e.g. from a `residual_zscore`
            detector's `last_method._curve`) used to size the confidence band on the
            prediction. If None, a fresh one is fit from the detector's own reference
            ages/values/model, so this works even if the detector was last flagged
            with a different method.

    Returns:
        dict with t1, t2, y1, f_t1 (curve value at t1), f_t2 (curve value at t2),
        offset (y1 - f_t1, the subject's residual carried forward), y2_naive
        (= f_t2), y2_offset_carried (= f_t2 + offset), and sigma_t2 (reference
        residual spread at t2, for sizing a band around either prediction).
    """
    if detector.fitted_model is None:
        detector.fit()

    f_t1 = float(detector.fitted_model.predict(np.array([t1]))[0])
    f_t2 = float(detector.fitted_model.predict(np.array([t2]))[0])
    offset = y1 - f_t1

    if sigma_curve is None:
        sigma_curve = _BinnedSigmaCurve().fit(
            detector.reference_ages, detector.reference_values, detector.model_class,
        )
    sigma_t2 = sigma_curve.sigma_for_age(t2)

    return {
        'subject_id': subject_id,
        't1': t1, 't2': t2, 'y1': y1,
        'f_t1': f_t1, 'f_t2': f_t2,
        'offset': offset,
        'y2_naive': f_t2,
        'y2_offset_carried': f_t2 + offset,
        'sigma_t2': sigma_t2,
    }


def evaluate_longitudinal_predictions(
    detector: AnomalyDetector,
    accessor: 'FeatureAccessor',
    subject_ids: List[str],
    reduction: str = 'mean',
    positive_ids: Optional[List[str]] = None,
    min_age_gap: float = 1.0,
) -> pd.DataFrame:
    """
    Run `predict_next_scan` for every subject in `subject_ids` that has two distinct
    scan ages, comparing the naive and offset-carried predictions against the actually
    observed second scan.

    Args:
        detector: Fitted AnomalyDetector for this (structure, hemisphere, feature),
            providing the reference curve both predictions are built from.
        accessor: The same FeatureAccessor (structure/hemisphere/feature-filtered)
            the detector was built from - used to look up each subject's raw
            (age, value) pairs.
        subject_ids: Candidate subject ids to check (e.g. reference + positive ids
            for this finding); subjects with only one distinct scan age are skipped.
        reduction: Per-vertex/per-structure summary statistic to read at each age
            (must match the reduction the detector itself was fit with).
        positive_ids: Optional ground-truth pathological subject ids, attached as an
            `is_pathological` column for plotting/inspection - this function does not
            compute sensitivity/specificity, since the number of subjects with two
            scans is too small for that to be meaningful (see module docstring).
        min_age_gap: Forwarded to `find_subjects_with_multiple_scans`.

    Returns:
        DataFrame with one row per subject with >=2 scans (using their earliest two),
        columns: subject_id, t1, t2, y1, y2_observed, f_t1, f_t2, offset, y2_naive,
        y2_offset_carried, err_naive, err_offset, sigma_t2, is_pathological.
    """
    multi_scan = find_subjects_with_multiple_scans(accessor, min_age_gap=min_age_gap)
    multi_scan = multi_scan[multi_scan['subject_id'].isin(subject_ids)]

    positive_set = set(positive_ids) if positive_ids is not None else set()
    sigma_curve = _BinnedSigmaCurve().fit(
        detector.reference_ages, detector.reference_values, detector.model_class,
    )

    rows = []
    for _, row in multi_scan.iterrows():
        subject_id = row['subject_id']
        t1, t2 = row['ages'][0], row['ages'][1]

        y1 = _value_at_age(accessor, subject_id, t1, reduction)
        y2_observed = _value_at_age(accessor, subject_id, t2, reduction)
        if y1 is None or y2_observed is None:
            continue

        prediction = predict_next_scan(detector, subject_id, t1, t2, y1, sigma_curve=sigma_curve)
        prediction['y2_observed'] = y2_observed
        prediction['err_naive'] = y2_observed - prediction['y2_naive']
        prediction['err_offset'] = y2_observed - prediction['y2_offset_carried']
        prediction['is_pathological'] = subject_id in positive_set
        rows.append(prediction)

    cols = ['subject_id', 't1', 't2', 'y1', 'y2_observed', 'f_t1', 'f_t2', 'offset',
            'y2_naive', 'y2_offset_carried', 'err_naive', 'err_offset', 'sigma_t2',
            'is_pathological']
    return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)


def plot_subject_trajectory(
    detector: AnomalyDetector,
    prediction: dict,
    age_grid: Optional[np.ndarray] = None,
    z_band: float = 1.96,
    figsize: Tuple[int, int] = (8, 5),
    show_subject_label: bool = False,
):
    """
    Plot the reference curve and band, the subject's first scan, and both the
    naive and offset-carried predictions for the second scan against what was
    actually observed.

    Args:
        detector: The fitted AnomalyDetector the predictions in `prediction` came from.
        prediction: A single row (as a dict) from `evaluate_longitudinal_predictions`'s
            output, or the dict returned directly by `predict_next_scan` (in which case
            it must also carry a 'y2_observed' key for the observed point to be drawn).
        age_grid: Ages to draw the reference curve/band over; defaults to a 100-point
            grid spanning the reference ages plus the subject's two scan ages.
        z_band: Half-width of the plotted band, in reference-residual standard
            deviations (passed to `_BinnedSigmaCurve.band`).
        show_subject_label: If True, include `subject_id` in the plot title. Off by
            default so figures are safe to share or publish.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    if age_grid is None:
        lo = min(detector.reference_ages.min(), prediction['t1'])
        hi = max(detector.reference_ages.max(), prediction['t2'])
        age_grid = np.linspace(lo, hi, 100)

    sigma_curve = _BinnedSigmaCurve().fit(
        detector.reference_ages, detector.reference_values, detector.model_class,
    )
    lower, upper = sigma_curve.band(age_grid, z_band=z_band)
    curve = detector.fitted_model.predict(age_grid)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(age_grid, curve, color='black', label='reference curve')
    ax.fill_between(age_grid, lower, upper, color='gray', alpha=0.2, label=f'±{z_band}σ band')

    ax.scatter([prediction['t1']], [prediction['y1']], color='tab:blue', zorder=5, label='scan 1 (observed)')
    if 'y2_observed' in prediction and prediction['y2_observed'] is not None:
        ax.scatter([prediction['t2']], [prediction['y2_observed']], color='tab:orange', zorder=5, label='scan 2 (observed)')
    ax.scatter([prediction['t2']], [prediction['y2_naive']], color='tab:green', marker='x', zorder=5, label='scan 2 (naive prediction)')
    ax.scatter([prediction['t2']], [prediction['y2_offset_carried']], color='tab:red', marker='x', zorder=5, label='scan 2 (offset-carried prediction)')
    ax.plot([prediction['t1'], prediction['t2']], [prediction['y1'], prediction['y2_offset_carried']],
            color='tab:red', linestyle='--', alpha=0.5)

    ax.set_xlabel('scan age')
    ax.set_ylabel('value')
    title = (
        f"{prediction.get('subject_id', '')} - trajectory prediction"
        if show_subject_label
        else "Longitudinal trajectory prediction"
    )
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig
