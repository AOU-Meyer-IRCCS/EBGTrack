"""
Anomaly detection against a reference (normative) trajectory.

This module lets you fit a growth curve (any FittingModel) on a chosen reference
set of subjects, then flag other subjects as anomalous if they deviate from that
curve using one of several interchangeable techniques (AnomalyFlagger subclasses).

Reference and test sets are deliberately decoupled from any cohort-wide notion of
"pathological" - what counts as reference depends on the structure/feature being
analyzed (e.g. a subject with ventriculomegaly is a legitimate cortical-feature
reference). `reference`/`test` accept plain subject id lists, a Cohort, or a
FilterCondition resolved against a `full_cohort`, so callers can compose EBGTrack's
existing filter system (has_finding, ~, &, |) instead of hand-writing id lists.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Type, Union, TYPE_CHECKING

from scipy.stats import skew as _scipy_skew

from ..utils.exceptions import ValidationError
from ..utils.print_utils import print_warning
from .models import FittingModel, LinearModel
from .hierarchy import _reduce_values, _robust_age_binned_value_zscore, _robust_dispersion

if TYPE_CHECKING:
    from .hierarchy import FeatureAccessor
    from ..cohorts.cohort import Cohort
    from ..cohorts.filters import FilterCondition
    import matplotlib.pyplot as plt

SubjectSelector = Union[List[str], 'Cohort', 'FilterCondition']


def _resolve_subject_ids(value: SubjectSelector, full_cohort: Optional['Cohort']) -> List[str]:
    """
    Resolve a SubjectSelector to a plain list of subject ids.

    - list: returned as-is.
    - Cohort: `.get_subject_ids()`.
    - FilterCondition: `full_cohort.where(value).get_subject_ids()` - requires full_cohort.
    """
    from ..cohorts.cohort import Cohort
    from ..cohorts.filters import FilterCondition

    if isinstance(value, list):
        return value
    if isinstance(value, Cohort):
        return value.get_subject_ids()
    if isinstance(value, FilterCondition):
        if full_cohort is None:
            raise ValidationError(
                "full_cohort is required to resolve a FilterCondition passed as "
                "reference/test (e.g. has_finding(...))."
            )
        return full_cohort.where(value).get_subject_ids()
    raise ValidationError(f"Unsupported subject selector type: {type(value)}")


def age_matched_controls(
    candidate_ages: Dict[str, float],
    target_ages: Dict[str, float],
    n_per_target: int = 1,
    max_age_diff: Optional[float] = None,
    allow_reuse: bool = False,
) -> Dict[str, List[str]]:
    """
    Greedy nearest-neighbor age matching between a pool of candidates and a set of targets.

    Args:
        candidate_ages: {subject_id: scan_age} pool to match against (e.g. reference subjects).
        target_ages: {subject_id: scan_age} subjects to find matches for (e.g. positives).
        n_per_target: Number of matched candidates to find for each target.
        max_age_diff: If set, candidates farther than this from a target are not eligible;
            a target with no eligible candidate left gets an empty match list (with a warning).
        allow_reuse: If False (default), each candidate is matched to at most one target.

    Returns:
        {target_subject_id: [matched_subject_ids]}, closest-first. A target may have fewer
        than n_per_target matches (or none) if the candidate pool is exhausted or too far.
    """
    remaining = dict(candidate_ages)
    result: Dict[str, List[str]] = {}

    for target_id, target_age in sorted(target_ages.items(), key=lambda kv: kv[1]):
        if not remaining:
            result[target_id] = []
            print_warning(f"No candidates left to match target '{target_id}'.")
            continue

        candidate_ids = np.array(list(remaining.keys()))
        candidate_age_values = np.array([remaining[cid] for cid in candidate_ids])
        diffs = np.abs(candidate_age_values - target_age)

        if max_age_diff is not None:
            eligible_mask = diffs <= max_age_diff
        else:
            eligible_mask = np.ones_like(diffs, dtype=bool)

        eligible_ids = candidate_ids[eligible_mask]
        eligible_diffs = diffs[eligible_mask]

        if eligible_ids.size == 0:
            result[target_id] = []
            print_warning(
                f"No candidate within max_age_diff={max_age_diff} for target '{target_id}' "
                f"(age={target_age})."
            )
            continue

        order = np.argsort(eligible_diffs)
        chosen = list(eligible_ids[order][:n_per_target])

        if len(chosen) < n_per_target:
            print_warning(
                f"Only found {len(chosen)}/{n_per_target} matches for target '{target_id}'."
            )

        result[target_id] = chosen
        if not allow_reuse:
            for cid in chosen:
                remaining.pop(cid, None)

    return result


class AnomalyFlagger(ABC):
    """
    Abstract base class for interchangeable anomaly-flagging techniques.

    A flagger is fit on a reference set (`fit_reference`) and then evaluates other
    subjects against that reference (`flag`). Mirrors the FittingModel pattern used
    elsewhere in this package (abstract core method + concrete subclasses).
    """

    def __init__(self) -> None:
        self.reference_ages: Optional[np.ndarray] = None
        self.reference_values: Optional[np.ndarray] = None
        self.fitted_model: Optional[FittingModel] = None

    @abstractmethod
    def fit_reference(
        self,
        ages: np.ndarray,
        values: np.ndarray,
        fitted_model: Optional[FittingModel] = None,
        **kwargs: Any,
    ) -> 'AnomalyFlagger':
        """Fit/store whatever this technique needs from the reference set."""
        raise NotImplementedError

    @abstractmethod
    def flag(
        self,
        test_ages: np.ndarray,
        test_values: np.ndarray,
        test_subject_ids: List[str],
    ) -> pd.DataFrame:
        """
        Evaluate test observations against the fitted reference.

        Returns a DataFrame with at least: subject_id, scan_age, value, score,
        is_anomalous, method.
        """
        raise NotImplementedError

    def get_band(self, age_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(lower, upper) bounds over `age_grid`. Not all techniques support this."""
        raise NotImplementedError(f"{type(self).__name__} does not provide a continuous band.")


class _BinnedSigmaCurve:
    """
    Shared building block: fits `model_class` on (ages, values), then estimates the
    empirical spread of the residuals (optionally age-binned, to account for
    heteroscedasticity instead of assuming a single global variance). Used by
    ResidualZScoreFlagger directly, and twice (once per statistic) by
    DistributionShapeFlagger.

    The per-bin sigma estimates are themselves noisy (each is a std over as few as
    `min_bin_size` points) and, taken raw, give a step function of age - a band that
    jumps discontinuously at every bin edge instead of widening/narrowing gradually.
    To avoid that, a smooth curve (log sigma ~ linear in age, so sigma stays positive)
    is fit through the bin-center/bin-sigma points, and `sigma_for_age` queries that
    curve rather than the raw per-bin value. Falls back to the raw step (or the global
    sigma) when there are too few valid bins to fit a trend.
    """

    _MIN_BINS_FOR_SMOOTHING = 3

    def __init__(self, age_bin_width: Optional[float] = 8.0, min_bin_size: int = 4) -> None:
        self.age_bin_width = age_bin_width
        self.min_bin_size = min_bin_size
        self.fitted_model: Optional[FittingModel] = None
        self._bin_sigma: Optional[pd.Series] = None
        self._global_sigma: Optional[float] = None
        self._sigma_trend: Optional[LinearModel] = None

    def _set_bin_sigma(self, ages: np.ndarray, residuals: np.ndarray) -> None:
        """Computes per-age-bin residual std (raw step function) and, when enough
        bins are valid, a smooth log-linear trend through the bin centers - see the
        class docstring for why the raw step isn't used directly."""
        if self.age_bin_width is None:
            self._bin_sigma = None
            self._sigma_trend = None
            return

        bins = (np.asarray(ages, dtype=float) // self.age_bin_width) * self.age_bin_width
        df = pd.DataFrame({'_bin': bins, '_age': ages, '_residual': residuals})
        counts = df.groupby('_bin')['_residual'].size()
        valid_bins = counts[counts >= self.min_bin_size].index
        valid = df[df['_bin'].isin(valid_bins)]
        self._bin_sigma = valid.groupby('_bin')['_residual'].std()

        self._sigma_trend = None
        if len(self._bin_sigma) >= self._MIN_BINS_FOR_SMOOTHING:
            bin_centers = valid.groupby('_bin')['_age'].mean().reindex(self._bin_sigma.index).to_numpy()
            bin_sigmas = self._bin_sigma.to_numpy()
            positive = bin_sigmas > 0
            if positive.sum() >= self._MIN_BINS_FOR_SMOOTHING:
                trend = LinearModel()
                try:
                    trend.fit(bin_centers[positive], np.log(bin_sigmas[positive]))
                    self._sigma_trend = trend
                except RuntimeError:
                    self._sigma_trend = None

    def fit(self, ages: np.ndarray, values: np.ndarray, model_class: Type[FittingModel], **fit_kwargs: Any) -> '_BinnedSigmaCurve':
        model = model_class()
        model.fit(ages, values, **fit_kwargs)
        self.fitted_model = model

        residuals = values - model.predict(ages)
        self._global_sigma = float(np.std(residuals)) if residuals.size > 0 else 0.0
        self._set_bin_sigma(ages, residuals)

        return self

    def sigma_for_age(self, age: float) -> float:
        if self._sigma_trend is not None:
            log_sigma = float(self._sigma_trend.predict(np.array([age]))[0])
            return float(np.exp(log_sigma))
        if self._bin_sigma is not None and not self._bin_sigma.empty:
            bin_key = (age // self.age_bin_width) * self.age_bin_width
            if bin_key in self._bin_sigma.index and self._bin_sigma.loc[bin_key] > 0:
                return float(self._bin_sigma.loc[bin_key])
        return self._global_sigma if self._global_sigma and self._global_sigma > 0 else float('inf')

    def residual_zscore(self, age: float, value: float) -> float:
        predicted = float(self.fitted_model.predict(np.array([age]))[0])
        sigma = self.sigma_for_age(age)
        return (value - predicted) / sigma if sigma not in (0, float('inf')) else 0.0

    def band(self, age_grid: np.ndarray, z_band: float = 1.96) -> Tuple[np.ndarray, np.ndarray]:
        age_grid = np.asarray(age_grid, dtype=float)
        predictions = self.fitted_model.predict(age_grid)
        sigmas = np.array([self.sigma_for_age(age) for age in age_grid])
        sigmas = np.where(np.isfinite(sigmas), sigmas, self._global_sigma or 0.0)
        return predictions - z_band * sigmas, predictions + z_band * sigmas


class ResidualZScoreFlagger(AnomalyFlagger):
    """
    Flags subjects whose residual from a fitted reference curve is large relative to
    the empirical spread of reference residuals (optionally age-binned, to account for
    heteroscedasticity rather than assuming a single global variance).
    """

    def __init__(
        self,
        threshold: float = 2.0,
        age_bin_width: Optional[float] = 8.0,
        z_band: float = 1.96,
        min_bin_size: int = 4,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.age_bin_width = age_bin_width
        self.z_band = z_band
        self.min_bin_size = min_bin_size
        self._curve: Optional[_BinnedSigmaCurve] = None

    def fit_reference(
        self,
        ages: np.ndarray,
        values: np.ndarray,
        fitted_model: Optional[FittingModel] = None,
        **kwargs: Any,
    ) -> 'ResidualZScoreFlagger':
        if fitted_model is None:
            raise ValidationError("ResidualZScoreFlagger requires a fitted FittingModel.")

        self.fitted_model = fitted_model
        self.reference_ages = np.asarray(ages, dtype=float)
        self.reference_values = np.asarray(values, dtype=float)

        residuals = self.reference_values - fitted_model.predict(self.reference_ages)
        self._curve = _BinnedSigmaCurve(self.age_bin_width, self.min_bin_size)
        self._curve.fitted_model = fitted_model
        self._curve._global_sigma = float(np.std(residuals)) if residuals.size > 0 else 0.0
        self._curve._set_bin_sigma(self.reference_ages, residuals)

        return self

    def flag(
        self,
        test_ages: np.ndarray,
        test_values: np.ndarray,
        test_subject_ids: List[str],
    ) -> pd.DataFrame:
        if self.fitted_model is None:
            raise ValidationError("Call fit_reference() before flag().")

        test_ages = np.asarray(test_ages, dtype=float)
        test_values = np.asarray(test_values, dtype=float)

        rows = []
        for sid, age, value in zip(test_subject_ids, test_ages, test_values):
            score = self._curve.residual_zscore(age, value)
            rows.append({
                'subject_id': sid,
                'scan_age': age,
                'value': value,
                'score': float(score),
                'is_anomalous': bool(abs(score) > self.threshold),
                'method': 'residual_zscore',
            })
        return pd.DataFrame(rows)

    def get_band(self, age_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.fitted_model is None:
            raise ValidationError("Call fit_reference() before get_band().")
        return self._curve.band(age_grid, self.z_band)


class DistributionShapeFlagger(AnomalyFlagger):
    """
    Flags subjects whose raw per-vertex/per-structure distribution shape - not just
    its reduced (mean/median) value - looks abnormal: skewness and robust dispersion
    (MAD / |median|, the same metric `flag_outlier_scans` uses to catch corrupted
    scans) are each fitted as their own age-dependent normative curve on the
    reference set, and a test subject is flagged if either statistic's residual
    z-score exceeds the threshold.

    Requires raw per-vertex/per-structure arrays (not just the reduced scalar), which
    AnomalyDetector.flag() supplies automatically when this technique is selected.
    """

    def __init__(
        self,
        threshold: float = 2.0,
        age_bin_width: Optional[float] = 8.0,
        min_bin_size: int = 4,
        model_class: Optional[Type[FittingModel]] = None,
    ) -> None:
        super().__init__()
        if model_class is None:
            from .models import LinearModel
            model_class = LinearModel
        self.threshold = threshold
        self.age_bin_width = age_bin_width
        self.min_bin_size = min_bin_size
        self.model_class = model_class
        self._skewness_curve: Optional[_BinnedSigmaCurve] = None
        self._dispersion_curve: Optional[_BinnedSigmaCurve] = None
        self.reference_skewness: Optional[np.ndarray] = None
        self.reference_dispersion: Optional[np.ndarray] = None

    def fit_reference(
        self,
        ages: np.ndarray,
        values: np.ndarray,
        fitted_model: Optional[FittingModel] = None,
        raw_values: Optional[List[np.ndarray]] = None,
        **kwargs: Any,
    ) -> 'DistributionShapeFlagger':
        if raw_values is None:
            raise ValidationError(
                "DistributionShapeFlagger requires raw per-vertex/per-structure arrays "
                "(raw_values), not just the reduced scalar value."
            )

        ages = np.asarray(ages, dtype=float)
        self.reference_ages = ages
        self.reference_values = np.asarray(values, dtype=float)
        self.reference_skewness = np.array([
            float(_scipy_skew(v)) if isinstance(v, np.ndarray) and v.size > 2 else 0.0 for v in raw_values
        ])
        self.reference_dispersion = np.array([_robust_dispersion(v) for v in raw_values])

        self._skewness_curve = _BinnedSigmaCurve(self.age_bin_width, self.min_bin_size).fit(
            ages, self.reference_skewness, self.model_class, **kwargs
        )
        self._dispersion_curve = _BinnedSigmaCurve(self.age_bin_width, self.min_bin_size).fit(
            ages, self.reference_dispersion, self.model_class, **kwargs
        )
        return self

    def flag(
        self,
        test_ages: np.ndarray,
        test_values: np.ndarray,
        test_subject_ids: List[str],
        raw_values: Optional[List[np.ndarray]] = None,
    ) -> pd.DataFrame:
        if self._skewness_curve is None or self._dispersion_curve is None:
            raise ValidationError("Call fit_reference() before flag().")
        if raw_values is None:
            raise ValidationError("DistributionShapeFlagger.flag() requires raw_values for the test subjects.")

        test_ages = np.asarray(test_ages, dtype=float)
        test_values = np.asarray(test_values, dtype=float)

        rows = []
        for sid, age, value, raw in zip(test_subject_ids, test_ages, test_values, raw_values):
            skewness = float(_scipy_skew(raw)) if isinstance(raw, np.ndarray) and raw.size > 2 else 0.0
            dispersion = _robust_dispersion(raw)

            skew_z = self._skewness_curve.residual_zscore(age, skewness)
            disp_z = self._dispersion_curve.residual_zscore(age, dispersion) if np.isfinite(dispersion) else 0.0

            score = max(abs(skew_z), abs(disp_z))
            rows.append({
                'subject_id': sid,
                'scan_age': age,
                'value': value,
                'score': float(score),
                'is_anomalous': bool(score > self.threshold),
                'method': 'distribution_shape',
                'skewness': skewness,
                'skewness_zscore': float(skew_z),
                'dispersion': dispersion,
                'dispersion_zscore': float(disp_z),
            })
        return pd.DataFrame(rows)

    def get_band(self, age_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Band for the skewness curve (the primary statistic); see get_dispersion_band for the other."""
        if self._skewness_curve is None:
            raise ValidationError("Call fit_reference() before get_band().")
        return self._skewness_curve.band(age_grid)

    def get_dispersion_band(self, age_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._dispersion_curve is None:
            raise ValidationError("Call fit_reference() before get_dispersion_band().")
        return self._dispersion_curve.band(age_grid)


class QuantileCurveFlagger(AnomalyFlagger):
    """
    Growth-chart-style flagger: fits one age-dependent curve per quantile level
    (e.g. P10/P50/P90) instead of a single mean/median trend with a symmetric band.

    For each age bin (width `age_bin_width`) of the reference set, computes the
    requested quantiles of the (reduced) feature value across reference subjects in
    that bin, then fits an independent `model_class` curve through the bin-center/
    quantile-value pairs for each quantile level. This captures skewed or
    heteroscedastic distributions that a single mean+sigma band would misrepresent,
    while still working with as few as ~15-20 reference subjects (each bin
    contributes one point per quantile, and the curve itself is smoothed by
    `model_class` rather than the raw per-bin quantiles).

    A test subject is scored by which pair of fitted quantile curves it falls
    between at its age (e.g. between P50 and P90, or below the lowest quantile
    curve, or above the highest); `is_anomalous` flags subjects outside the
    outermost requested quantile band.
    """

    def __init__(
        self,
        quantiles: List[float] = [10, 50, 90],
        age_bin_width: float = 8.0,
        model_class: Type[FittingModel] = None,
        min_bin_size: int = 4,
    ) -> None:
        super().__init__()
        if model_class is None:
            from .models import LinearModel
            model_class = LinearModel
        self.quantiles = sorted(quantiles)
        self.age_bin_width = age_bin_width
        self.model_class = model_class
        self.min_bin_size = min_bin_size
        self.quantile_models: Dict[float, FittingModel] = {}

    def fit_reference(
        self,
        ages: np.ndarray,
        values: np.ndarray,
        fitted_model: Optional[FittingModel] = None,
        **kwargs: Any,
    ) -> 'QuantileCurveFlagger':
        ages = np.asarray(ages, dtype=float)
        values = np.asarray(values, dtype=float)
        self.reference_ages = ages
        self.reference_values = values

        bins = (ages // self.age_bin_width) * self.age_bin_width
        df = pd.DataFrame({'_bin': bins, '_age': ages, '_value': values})
        bin_groups = df.groupby('_bin')
        valid_bins = bin_groups.filter(lambda g: len(g) >= self.min_bin_size).groupby('_bin')

        if len(valid_bins) < 2:
            raise ValidationError(
                f"Not enough reference age bins with >= {self.min_bin_size} subjects "
                f"to fit quantile curves (need at least 2, got {len(valid_bins)}). "
                "Try a wider age_bin_width or a larger reference set."
            )

        bin_centers = valid_bins['_age'].mean().to_numpy()

        self.quantile_models = {}
        for q in self.quantiles:
            bin_quantile_values = valid_bins['_value'].quantile(q / 100.0).to_numpy()
            model = self.model_class()
            model.fit(bin_centers, bin_quantile_values, **kwargs)
            self.quantile_models[q] = model

        return self

    def _quantile_values_at(self, age: float) -> Dict[float, float]:
        return {q: float(model.predict(np.array([age]))[0]) for q, model in self.quantile_models.items()}

    def flag(
        self,
        test_ages: np.ndarray,
        test_values: np.ndarray,
        test_subject_ids: List[str],
    ) -> pd.DataFrame:
        if not self.quantile_models:
            raise ValidationError("Call fit_reference() before flag().")

        test_ages = np.asarray(test_ages, dtype=float)
        test_values = np.asarray(test_values, dtype=float)
        lowest_q, highest_q = self.quantiles[0], self.quantiles[-1]

        rows = []
        for sid, age, value in zip(test_subject_ids, test_ages, test_values):
            q_values = self._quantile_values_at(age)
            lowest_value, highest_value = q_values[lowest_q], q_values[highest_q]

            # Score: 0 inside the outermost band; otherwise signed distance (in
            # quantile-band widths) past the nearest edge - comparable across
            # features/structures regardless of the curve's absolute scale.
            band_width = highest_value - lowest_value
            if value < lowest_value:
                score = (value - lowest_value) / band_width if band_width else -np.inf
            elif value > highest_value:
                score = (value - highest_value) / band_width if band_width else np.inf
            else:
                score = 0.0

            # Severity band the value actually falls in (e.g. "below_p10", "p10_p50", ...).
            sorted_q = self.quantiles
            band_label = f"below_p{sorted_q[0]:g}"
            for lo, hi in zip(sorted_q[:-1], sorted_q[1:]):
                if q_values[lo] <= value <= q_values[hi]:
                    band_label = f"p{lo:g}_p{hi:g}"
                    break
            else:
                if value > q_values[sorted_q[-1]]:
                    band_label = f"above_p{sorted_q[-1]:g}"

            rows.append({
                'subject_id': sid,
                'scan_age': age,
                'value': value,
                'score': float(score),
                'is_anomalous': bool(value < lowest_value or value > highest_value),
                'band': band_label,
                'method': 'quantile_curve',
            })
        return pd.DataFrame(rows)

    def get_band(self, age_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Lower/upper bounds from the outermost two requested quantile curves."""
        if not self.quantile_models:
            raise ValidationError("Call fit_reference() before get_band().")
        age_grid = np.asarray(age_grid, dtype=float)
        lowest_q, highest_q = self.quantiles[0], self.quantiles[-1]
        lower = self.quantile_models[lowest_q].predict(age_grid)
        upper = self.quantile_models[highest_q].predict(age_grid)
        return lower, upper

    def get_all_curves(self, age_grid: np.ndarray) -> Dict[float, np.ndarray]:
        """Predicted value for every fitted quantile level over `age_grid` (for plotting)."""
        if not self.quantile_models:
            raise ValidationError("Call fit_reference() before get_all_curves().")
        age_grid = np.asarray(age_grid, dtype=float)
        return {q: model.predict(age_grid) for q, model in self.quantile_models.items()}


class MADCrossSectionalFlagger(AnomalyFlagger):
    """
    Adapter around the MAD-based, age-binned cross-subject z-score already used by
    `FeatureAccessor.flag_outlier_scans`, restricted to the reference+test subjects only
    (instead of the whole cohort). Does not require/perform any curve fitting, so it has
    no continuous confidence band (`get_band` is not supported).
    """

    def __init__(self, threshold: float = 2.5, age_bin_width: float = 8.0, min_bin_size: int = 4) -> None:
        super().__init__()
        self.threshold = threshold
        self.age_bin_width = age_bin_width
        self.min_bin_size = min_bin_size

    def fit_reference(
        self,
        ages: np.ndarray,
        values: np.ndarray,
        fitted_model: Optional[FittingModel] = None,
        **kwargs: Any,
    ) -> 'MADCrossSectionalFlagger':
        self.reference_ages = np.asarray(ages, dtype=float)
        self.reference_values = np.asarray(values, dtype=float)
        return self

    def flag(
        self,
        test_ages: np.ndarray,
        test_values: np.ndarray,
        test_subject_ids: List[str],
    ) -> pd.DataFrame:
        if self.reference_ages is None:
            raise ValidationError("Call fit_reference() before flag().")

        test_ages = np.asarray(test_ages, dtype=float)
        test_values = np.asarray(test_values, dtype=float)

        combined = pd.DataFrame({
            'subject_id': (
                [f'__reference_{i}' for i in range(len(self.reference_ages))] + list(test_subject_ids)
            ),
            'scan_age': np.concatenate([self.reference_ages, test_ages]),
            'values': list(self.reference_values) + list(test_values),
        })

        scored = _robust_age_binned_value_zscore(
            combined, reduction='mean', age_bin_width=self.age_bin_width, min_bin_size=self.min_bin_size,
        )

        test_id_set = set(test_subject_ids)
        scored = scored[scored['subject_id'].isin(test_id_set)].copy()
        scored['score'] = scored['value_zscore']
        scored['is_anomalous'] = scored['score'].abs() > self.threshold
        scored['method'] = 'mad_cross_sectional'

        result = scored[['subject_id', 'scan_age', 'value', 'score', 'is_anomalous', 'method']]

        # Subjects whose age bin had too few observations are silently dropped by
        # _robust_age_binned_value_zscore; surface them with a null score instead of
        # disappearing, so callers always get one row per requested test subject.
        missing_ids = test_id_set - set(result['subject_id'])
        if missing_ids:
            missing_ages = dict(zip(test_subject_ids, test_ages))
            missing_values = dict(zip(test_subject_ids, test_values))
            missing_rows = pd.DataFrame([{
                'subject_id': sid,
                'scan_age': missing_ages[sid],
                'value': missing_values[sid],
                'score': np.nan,
                'is_anomalous': False,
                'method': 'mad_cross_sectional',
            } for sid in missing_ids])
            result = pd.concat([result, missing_rows], ignore_index=True)

        return result.reset_index(drop=True)


_FLAGGER_REGISTRY: Dict[str, Type[AnomalyFlagger]] = {
    'residual_zscore': ResidualZScoreFlagger,
    'quantile_curve': QuantileCurveFlagger,
    'mad': MADCrossSectionalFlagger,
    'distribution_shape': DistributionShapeFlagger,
}

# Flaggers that need raw per-vertex/per-structure arrays, not just the reduced scalar.
_RAW_VALUES_FLAGGERS: Tuple[Type[AnomalyFlagger], ...] = (DistributionShapeFlagger,)


def _resolve_flagger(method: Union[str, AnomalyFlagger], **method_kwargs: Any) -> AnomalyFlagger:
    if isinstance(method, AnomalyFlagger):
        return method
    flagger_cls = _FLAGGER_REGISTRY.get(method)
    if flagger_cls is None:
        raise ValidationError(
            f"Unknown anomaly flagging method: '{method}'. "
            f"Available: {list(_FLAGGER_REGISTRY.keys())}, or pass an AnomalyFlagger instance."
        )
    return flagger_cls(**method_kwargs)


class AnomalyDetector:
    """
    Fits a normative trajectory on a reference set of subjects, then flags other
    subjects against it using one of several interchangeable AnomalyFlagger techniques.

    Typical usage (see FeatureAccessor.fit_anomaly_detector for the ergonomic entry point):
        detector = accessor.fit_anomaly_detector(reference=~has_finding(X), model_class=LinearModel,
                                                  full_cohort=cohort)
        result = detector.flag(test=has_finding(X), method='residual_zscore', full_cohort=cohort)
        fig = detector.plot()
    """

    def __init__(
        self,
        accessor: 'FeatureAccessor',
        reference: SubjectSelector,
        model_class: Type[FittingModel],
        reduction: str = 'mean',
        full_cohort: Optional['Cohort'] = None,
    ) -> None:
        self.accessor = accessor
        self.reference_subject_ids = _resolve_subject_ids(reference, full_cohort)
        self.model_class = model_class
        self.reduction = reduction
        self.full_cohort = full_cohort

        self.fitted_model: Optional[FittingModel] = None
        self.reference_ages: Optional[np.ndarray] = None
        self.reference_values: Optional[np.ndarray] = None
        self.reference_raw_values: Optional[List[np.ndarray]] = None
        self.reference_subject_ids_fitted: Optional[List[str]] = None
        self.excluded_reference_ids: List[str] = []

        self.test_subject_ids: Optional[List[str]] = None
        self.last_method: Optional[AnomalyFlagger] = None
        self.last_result: Optional[pd.DataFrame] = None

    def _extract_ages_values(self, subject_ids: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Extract (age, reduced value) pairs for the given subjects from the accessor's data."""
        ages, values, raw_values, ids = self._extract_ages_values_raw(subject_ids)
        return ages, values, ids

    def _extract_ages_values_raw(
        self, subject_ids: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[str]]:
        """Extract (age, reduced value, raw array) triples for the given subjects."""
        data = self.accessor.data
        subset = data[data['subject_id'].isin(subject_ids)]

        ages: List[float] = []
        values: List[float] = []
        raw_values: List[np.ndarray] = []
        ids: List[str] = []
        for _, row in subset.iterrows():
            ages.append(float(row['scan_age']))
            values.append(_reduce_values(row['values'], self.reduction))
            raw_values.append(row['values'])
            ids.append(row['subject_id'])

        missing = set(subject_ids) - set(ids)
        if missing:
            print_warning(f"No feature data found for subjects: {sorted(missing)}")

        return np.array(ages), np.array(values), raw_values, ids

    def fit(
        self,
        robust_controls: bool = False,
        robust_threshold: float = 3.0,
        robust_min_remaining: Optional[int] = None,
        **fit_kwargs: Any,
    ) -> 'AnomalyDetector':
        """
        Fit `model_class` on the reference subjects' (age, value) pairs.

        Args:
            robust_controls: If True, iteratively exclude reference subjects who are
                too influential on the fitted curve itself (explicit leave-one-out refit,
                see `models.fit_robust`), instead of trusting any feature-specific outlier
                definition. Works identically regardless of structure/feature - a subject
                is excluded only from *this* reference fit, not from the cohort or from
                other features' reference sets. Excluded ids are recorded in
                `self.excluded_reference_ids`.
            robust_threshold: Forwarded to `fit_robust` (leave-one-out studentized residual
                cutoff, default 3.0). Ignored if `robust_controls` is False.
            robust_min_remaining: Forwarded to `fit_robust` (floor on remaining reference
                subjects). Ignored if `robust_controls` is False.
            **fit_kwargs: Forwarded to the model's `fit()` (or to `fit_robust`, which
                forwards them onward).
        """
        ages, values, raw_values, ids = self._extract_ages_values_raw(self.reference_subject_ids)
        if ages.size == 0:
            raise ValidationError("No reference data available to fit the anomaly detector.")

        sort_idx = np.argsort(ages)
        sorted_ages = ages[sort_idx]
        sorted_values = values[sort_idx]
        sorted_raw_values = [raw_values[i] for i in sort_idx]
        sorted_ids = [ids[i] for i in sort_idx]

        if robust_controls:
            from .models import fit_robust
            model, excluded_ids, kept_mask = fit_robust(
                self.model_class, sorted_ages, sorted_values, ids=sorted_ids,
                threshold=robust_threshold, min_remaining=robust_min_remaining, **fit_kwargs,
            )
            self.reference_ages = sorted_ages[kept_mask]
            self.reference_values = sorted_values[kept_mask]
            self.reference_raw_values = [v for v, keep in zip(sorted_raw_values, kept_mask) if keep]
            self.reference_subject_ids_fitted = [sid for sid, keep in zip(sorted_ids, kept_mask) if keep]
            self.excluded_reference_ids = excluded_ids
            self.fitted_model = model
        else:
            self.reference_ages = sorted_ages
            self.reference_values = sorted_values
            self.reference_raw_values = sorted_raw_values
            self.reference_subject_ids_fitted = sorted_ids
            self.excluded_reference_ids = []

            model = self.model_class()
            model.fit(self.reference_ages, self.reference_values, **fit_kwargs)
            self.fitted_model = model

        return self

    def flag(
        self,
        test: SubjectSelector,
        method: Union[str, AnomalyFlagger] = 'residual_zscore',
        full_cohort: Optional['Cohort'] = None,
        **method_kwargs: Any,
    ) -> pd.DataFrame:
        """Flag the resolved `test` subjects against the fitted reference curve."""
        if self.fitted_model is None:
            self.fit()

        test_subject_ids = _resolve_subject_ids(test, full_cohort or self.full_cohort)
        test_ages, test_values, test_raw_values, resolved_ids = self._extract_ages_values_raw(test_subject_ids)

        flagger = _resolve_flagger(method, **method_kwargs)
        needs_raw = isinstance(flagger, _RAW_VALUES_FLAGGERS)

        fit_kwargs = {'raw_values': self.reference_raw_values} if needs_raw else {}
        flagger.fit_reference(self.reference_ages, self.reference_values, fitted_model=self.fitted_model, **fit_kwargs)

        flag_kwargs = {'raw_values': test_raw_values} if needs_raw else {}
        result = flagger.flag(test_ages, test_values, resolved_ids, **flag_kwargs)

        self.test_subject_ids = resolved_ids
        self.last_method = flagger
        self.last_result = result
        return result

    def plot(
        self,
        positive_ids: Optional[List[str]] = None,
        show_subject_labels: bool = False,
        figsize: Tuple[int, int] = (12, 8),
    ) -> 'plt.Figure':
        """
        Plot the result of the last `flag()` call, dispatching by flagger type.

        Args:
            positive_ids: Ground-truth pathological subject ids (the class actually
                being tested for, e.g. CorticalDysplasia positives). When given, test
                subjects are colored by this true class (orange=pathological,
                light blue=negative) instead of just by `is_anomalous`, and each
                point gets a green tick/red X marking whether `is_anomalous` agrees
                with the ground truth (true/false positive/negative at a glance).
            show_subject_labels: If True, annotate points with subject ids. Off by
                default so figures are safe to share or publish.
        """
        if self.last_result is None or self.last_method is None:
            raise ValidationError("Call flag() before plot().")

        from .visualization import (
            plot_anomaly_residual_band, plot_anomaly_mad_comparison, plot_anomaly_quantile_bands,
            plot_anomaly_distribution_shape,
        )

        if isinstance(self.last_method, DistributionShapeFlagger):
            return plot_anomaly_distribution_shape(
                cohort=self.accessor._cohort,
                detector=self,
                flag_result=self.last_result,
                structure=self.accessor._filters.get('structure'),
                hemisphere=self.accessor._filters.get('hemisphere'),
                feature=self.accessor._filters.get('feature'),
                scan_type=self.accessor._filters.get('scan_type'),
                positive_ids=positive_ids,
                show_subject_labels=show_subject_labels,
                figsize=figsize,
            )
        if isinstance(self.last_method, ResidualZScoreFlagger):
            return plot_anomaly_residual_band(
                cohort=self.accessor._cohort,
                detector=self,
                flag_result=self.last_result,
                structure=self.accessor._filters.get('structure'),
                hemisphere=self.accessor._filters.get('hemisphere'),
                feature=self.accessor._filters.get('feature'),
                scan_type=self.accessor._filters.get('scan_type'),
                reduction=self.reduction,
                positive_ids=positive_ids,
                show_subject_labels=show_subject_labels,
                figsize=figsize,
            )
        if isinstance(self.last_method, QuantileCurveFlagger):
            return plot_anomaly_quantile_bands(
                cohort=self.accessor._cohort,
                detector=self,
                flag_result=self.last_result,
                structure=self.accessor._filters.get('structure'),
                hemisphere=self.accessor._filters.get('hemisphere'),
                feature=self.accessor._filters.get('feature'),
                scan_type=self.accessor._filters.get('scan_type'),
                reduction=self.reduction,
                positive_ids=positive_ids,
                show_subject_labels=show_subject_labels,
                figsize=figsize,
            )
        if isinstance(self.last_method, MADCrossSectionalFlagger):
            return plot_anomaly_mad_comparison(
                cohort=self.accessor._cohort,
                flag_result=self.last_result,
                structure=self.accessor._filters.get('structure'),
                hemisphere=self.accessor._filters.get('hemisphere'),
                feature=self.accessor._filters.get('feature'),
                scan_type=self.accessor._filters.get('scan_type'),
                age_bin_width=self.last_method.age_bin_width,
                positive_ids=positive_ids,
                show_subject_labels=show_subject_labels,
                figsize=figsize,
            )
        raise ValidationError(f"No plotting support for flagger type: {type(self.last_method).__name__}")


def _dimension_label(accessor: 'FeatureAccessor') -> str:
    f = accessor._filters
    return ".".join(str(f[k]) for k in ('structure', 'hemisphere', 'feature') if k in f)


class MultivariateAnomalyDetector:
    """
    Fits an independent normative trajectory per dimension (one FeatureAccessor each,
    e.g. pial.r.curvature + pial.l.curvature + pial.r.lgi) on a reference set, then
    flags test subjects using the Mahalanobis distance of their multivariate age-adjusted
    residual vector, with a Ledoit-Wolf shrinkage covariance estimate (robust when the
    number of reference subjects is comparable to the number of dimensions).

    Unlike AnomalyDetector/AnomalyFlagger (one FeatureAccessor, interchangeable 1D
    techniques), this is a separate class because the multivariate covariance structure
    cannot live inside a single FeatureAccessor or the 1D AnomalyFlagger interface.
    """

    def __init__(
        self,
        accessors: List['FeatureAccessor'],
        model_class: Type[FittingModel],
        reduction: str = 'mean',
    ) -> None:
        if len(accessors) < 2:
            raise ValidationError("MultivariateAnomalyDetector requires at least 2 accessors (dimensions).")
        self.accessors = accessors
        self.dimension_labels = [_dimension_label(a) for a in accessors]
        self.model_class = model_class
        self.reduction = reduction

        self.reference_subject_ids: Optional[List[str]] = None
        self.fitted_models: Optional[List[FittingModel]] = None
        self.reference_residuals: Optional[np.ndarray] = None  # (n_subjects, n_dims)
        self.covariance_: Optional[np.ndarray] = None
        self.precision_: Optional[np.ndarray] = None
        self.full_cohort: Optional['Cohort'] = None

        self.test_subject_ids: Optional[List[str]] = None
        self.last_result: Optional[pd.DataFrame] = None

    def _residuals_per_subject(
        self, subject_ids: List[str], fitted_models: Optional[List[FittingModel]] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Build an (n_subjects, n_dims) residual matrix, keeping only subjects with data
        on every dimension (no silent imputation for missing dimensions).
        """
        per_dim_age: Dict[str, List[float]] = {sid: [] for sid in subject_ids}
        per_dim_value: List[Dict[str, float]] = []

        for accessor in self.accessors:
            data = accessor.data
            subset = data[data['subject_id'].isin(subject_ids)]
            dim_values: Dict[str, float] = {}
            for _, row in subset.iterrows():
                dim_values[row['subject_id']] = (
                    float(row['scan_age']), _reduce_values(row['values'], self.reduction)
                )
            per_dim_value.append(dim_values)

        complete_ids = [sid for sid in subject_ids if all(sid in dv for dv in per_dim_value)]
        incomplete = set(subject_ids) - set(complete_ids)
        if incomplete:
            print_warning(
                f"Subjects missing data on at least one dimension, excluded from the "
                f"multivariate analysis: {sorted(incomplete)}"
            )

        if fitted_models is None:
            fitted_models = []
            for i, accessor in enumerate(self.accessors):
                ages = np.array([per_dim_value[i][sid][0] for sid in complete_ids])
                values = np.array([per_dim_value[i][sid][1] for sid in complete_ids])
                model = self.model_class()
                model.fit(ages, values)
                fitted_models.append(model)
            self.fitted_models = fitted_models

        residuals = np.zeros((len(complete_ids), len(self.accessors)))
        for i, model in enumerate(fitted_models):
            ages = np.array([per_dim_value[i][sid][0] for sid in complete_ids])
            values = np.array([per_dim_value[i][sid][1] for sid in complete_ids])
            residuals[:, i] = values - model.predict(ages)

        return residuals, complete_ids

    def fit(
        self,
        reference: SubjectSelector,
        full_cohort: Optional['Cohort'] = None,
        shrinkage: bool = True,
    ) -> 'MultivariateAnomalyDetector':
        """Fit one curve per dimension on the reference set and estimate the residual covariance."""
        self.full_cohort = full_cohort
        reference_ids = _resolve_subject_ids(reference, full_cohort)

        residuals, complete_ids = self._residuals_per_subject(reference_ids, fitted_models=None)
        if residuals.shape[0] < 2:
            raise ValidationError("Not enough reference subjects with complete data on all dimensions.")

        n, p = residuals.shape
        if n < 2 * p:
            print_warning(
                f"Only {n} reference subjects for {p} dimensions - the covariance estimate "
                "may be unstable even with shrinkage. Consider fewer dimensions or more reference subjects."
            )

        self.reference_subject_ids = complete_ids
        self.reference_residuals = residuals

        if shrinkage:
            from sklearn.covariance import LedoitWolf
            self.covariance_ = LedoitWolf().fit(residuals).covariance_
        else:
            self.covariance_ = np.cov(residuals, rowvar=False)

        self.precision_ = np.linalg.pinv(self.covariance_)
        return self

    def flag(
        self,
        test: SubjectSelector,
        threshold_chi2_p: float = 0.05,
        full_cohort: Optional['Cohort'] = None,
    ) -> pd.DataFrame:
        """Flag test subjects by the Mahalanobis distance of their residual vector."""
        if self.fitted_models is None or self.precision_ is None:
            raise ValidationError("Call fit() before flag().")

        from scipy.stats import chi2

        test_subject_ids = _resolve_subject_ids(test, full_cohort or self.full_cohort)
        residuals, complete_ids = self._residuals_per_subject(test_subject_ids, fitted_models=self.fitted_models)

        p = residuals.shape[1]
        rows = []
        for sid, r in zip(complete_ids, residuals):
            d2 = float(r @ self.precision_ @ r)
            p_value = float(1 - chi2.cdf(d2, df=p))
            row = {
                'subject_id': sid,
                'mahalanobis_d2': d2,
                'score': d2,
                'p_value': p_value,
                'is_anomalous': bool(p_value < threshold_chi2_p),
                'method': 'mahalanobis',
            }
            for label, value, sigma_ii in zip(self.dimension_labels, r, np.diag(self.covariance_)):
                row[f'residual_{label}'] = float(value)
                row[f'zscore_{label}'] = float(value / np.sqrt(sigma_ii)) if sigma_ii > 0 else 0.0
            rows.append(row)

        result = pd.DataFrame(rows)
        self.test_subject_ids = complete_ids
        self.last_result = result
        return result

    def plot(
        self,
        show_subject_labels: bool = False,
        figsize: Tuple[int, int] = (12, 8),
    ) -> 'plt.Figure':
        """Plot the result of the last `flag()` call: per-subject Mahalanobis distance, sorted."""
        if self.last_result is None:
            raise ValidationError("Call flag() before plot().")

        from .visualization import plot_anomaly_mahalanobis
        return plot_anomaly_mahalanobis(
            detector=self, flag_result=self.last_result,
            show_subject_labels=show_subject_labels, figsize=figsize,
        )


def fit_multivariate_anomaly_detector(
    accessors: List['FeatureAccessor'],
    reference: SubjectSelector,
    model_class: Type[FittingModel],
    reduction: str = 'mean',
    full_cohort: Optional['Cohort'] = None,
    shrinkage: bool = True,
) -> MultivariateAnomalyDetector:
    """Convenience factory, symmetric to FeatureAccessor.fit_anomaly_detector."""
    detector = MultivariateAnomalyDetector(accessors=accessors, model_class=model_class, reduction=reduction)
    return detector.fit(reference=reference, full_cohort=full_cohort, shrinkage=shrinkage)
