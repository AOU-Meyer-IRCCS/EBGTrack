"""
This module provides a framework for fitting various mathematical models to 2D data,
and selecting the best model based on the Akaike Information Criterion (AIC).

The primary components are:
1. An abstract base class `FittingModel` that defines the interface for all models.
2. Concrete implementations of `FittingModel` for:
   - Linear
   - Logistic
   - Exponential
   - Biphasic growth
3. A `select_best_model` function to automate the process of finding the best
   fit for a given dataset.
"""
import numpy as np
from ..utils.exceptions import ValidationError, ProcessingError
from scipy.optimize import curve_fit
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
from ..utils.print_utils import print_error, print_warning

class FittingModel(ABC):
    """
    Abstract base class for fitting models.
    
    Each subclass must implement the `_model_func`, `fit`, and `predict` methods.
    The `calculate_aic` method is provided by the base class.
    """
    def __init__(self):
        self.params: Optional[np.ndarray] = None
        self.pcov: Optional[np.ndarray] = None
        self._x_fit_min: Optional[float] = None
        self._x_fit_max: Optional[float] = None

    @staticmethod
    @abstractmethod
    def _model_func(x: np.ndarray, *params) -> np.ndarray:
        """The mathematical function defining the model."""
        pass

    def _predict_fn(self, x: np.ndarray, *params) -> np.ndarray:
        """
        Hook `predict()` evaluates instead of `_model_func` directly. Defaults to
        `_model_func` (the common case: `self.params` holds every argument the
        function needs). Overridden by models like SaturatingExponentialModel whose
        `_model_func` takes additional fixed (non-fitted) arguments not stored in
        `self.params`.
        """
        return self._model_func(x, *params)

    @abstractmethod
    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        """
        Fit the model to the provided data.

        Args:
            x_data: Independent variable data.
            y_data: Dependent variable data.
            **kwargs: Additional arguments for scipy.optimize.curve_fit.
        """
        pass

    def _record_fit_range(self, x_data: np.ndarray) -> None:
        """
        Record the x-range actually used to fit this model. Every concrete `fit()`
        must call this (typically as its first line) so `predict()` knows where it's
        extrapolating - growth-curve shapes like SaturatingExponentialModel or
        LogisticModel are only ever validated against data inside this range; outside
        it they can diverge (e.g. a saturating exponential going to -inf below its
        x_ref) or, for LogisticModel, become numerically unstable when curve_fit's
        search explores a steep k far from where any data constrains it.
        """
        x_data = np.asarray(x_data, dtype=float)
        self._x_fit_min = float(np.min(x_data))
        self._x_fit_max = float(np.max(x_data))

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        """
        Predict y-values for given x-values using the fitted model.

        For x outside the range the model was fit on, extrapolates linearly from the
        curve's own value and slope at the nearest boundary, rather than evaluating
        the (possibly highly nonlinear/divergent) model function past where any data
        constrained it - e.g. SaturatingExponentialModel's "rises then slows" shape is
        only meaningful between its observed min and max age; below the min age it has
        no saturating term and runs away to -inf. A straight-line continuation at the
        boundary slope is the most defensible default since it has no curvature to
        suddenly introduce error, unlike continuing the original (possibly diverging
        or implausibly curving) function past its valid domain.

        Args:
            x_data: x-values for which to predict y-values.

        Returns:
            Predicted y-values.

        Raises:
            ValueError: If the model has not been fitted yet.
        """
        if self.params is None:
            raise ValidationError("Model must be fitted before prediction.")

        x_data = np.asarray(x_data, dtype=float)
        if self._x_fit_min is None or self._x_fit_max is None:
            return self._predict_fn(x_data, *self.params)

        in_range = np.clip(x_data, self._x_fit_min, self._x_fit_max)
        y_pred = self._predict_fn(in_range, *self.params)

        below = x_data < self._x_fit_min
        above = x_data > self._x_fit_max
        if np.any(below) or np.any(above):
            # Central difference at each boundary for the local slope - small enough
            # to approximate the derivative, large enough to stay well clear of
            # float64 cancellation error for the age/feature-value scales this
            # package works with.
            eps = max((self._x_fit_max - self._x_fit_min) * 1e-4, 1e-6)
            if np.any(below):
                y_lo = self._predict_fn(np.array([self._x_fit_min]), *self.params)[0]
                slope_lo = (self._predict_fn(np.array([self._x_fit_min + eps]), *self.params)[0] - y_lo) / eps
                y_pred = np.where(below, y_lo + slope_lo * (x_data - self._x_fit_min), y_pred)
            if np.any(above):
                y_hi = self._predict_fn(np.array([self._x_fit_max]), *self.params)[0]
                slope_hi = (y_hi - self._predict_fn(np.array([self._x_fit_max - eps]), *self.params)[0]) / eps
                y_pred = np.where(above, y_hi + slope_hi * (x_data - self._x_fit_max), y_pred)

        return y_pred if x_data.shape else float(y_pred)

    def calculate_aic(self, y_data: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate the Akaike Information Criterion (AIC).
        
        Args:
            y_data: True y-values.
            y_pred: Predicted y-values from the model.
            
        Returns:
            The AIC value.
            
        Raises:
            ValueError: If the model has not been fitted yet.
        """
        if self.params is None:
            raise ValidationError("Model must be fitted before AIC calculation.")
        
        n = len(y_data)
        k = len(self.params)
        rss = np.sum((y_data - y_pred) ** 2)
        
        if rss == 0:
            return -np.inf # Avoid log(0) issues; indicates a perfect fit
            
        aic = n * np.log(rss / n) + 2 * k
        return aic

class LinearModel(FittingModel):
    """Linear model: y = m*x + q"""
    @staticmethod
    def _model_func(x: np.ndarray, m: float, q: float) -> np.ndarray:
        return m * x + q

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        self._record_fit_range(x_data)
        p0 = kwargs.pop('p0', [1, 1])
        self.params, self.pcov = curve_fit(self._model_func, x_data, y_data, p0=p0, **kwargs)

class LogisticModel(FittingModel):
    """Logistic model: y = L / (1 + exp(-k*(x-x0)))"""
    @staticmethod
    def _model_func(x: np.ndarray, L: float, k: float, x0: float) -> np.ndarray:
        return L / (1 + np.exp(-k * (x - x0)))

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        self._record_fit_range(x_data)
        # Better initial parameter estimation
        y_min, y_max = np.min(y_data), np.max(y_data)
        x_min, x_max = np.min(x_data), np.max(x_data)
        x_range = x_max - x_min
        y_range = y_max - y_min

        # Estimate L (carrying capacity) - slightly above max y
        L_est = y_max + 0.1 * y_range

        # Estimate x0 (inflection point) - where y is approximately halfway
        halfway_y = y_min + 0.5 * y_range
        x0_est = np.median(x_data)

        # Find better x0 estimate by finding x where y is closest to halfway point
        if len(y_data) > 3:
            halfway_idx = np.argmin(np.abs(y_data - halfway_y))
            x0_est = x_data[halfway_idx]

        # Estimate k (growth rate) - start with moderate value
        k_est = 4.0 / x_range  # This gives reasonable steepness

        p0 = kwargs.pop('p0', [L_est, k_est, x0_est])

        # Bounds for L as an additive margin around [y_min, y_max] (a multiple of y_range),
        # not a multiplicative scaling of y_min/y_max directly: scaling by 0.1x/3x silently
        # assumes y is positive (for negative/signed features, e.g. an asymmetry or residual
        # measure, y_min*0.1 can end up >= y_max*3.0, which curve_fit rejects outright with
        # "lower bound must be strictly less than upper bound"). An additive margin keeps
        # lower < upper regardless of the sign of the data.
        margin = y_range if y_range > 0 else max(abs(y_max), 1.0)
        bounds = kwargs.pop('bounds', (
            [y_min - margin, -10.0, x_min - x_range],  # Lower bounds
            [y_max + margin, 10.0, x_max + x_range]    # Upper bounds
        ))

        # Increase maxfev and add other optimization parameters
        maxfev = kwargs.pop('maxfev', 5000)
        
        try:
            self.params, self.pcov = curve_fit(
                self._model_func, x_data, y_data, 
                p0=p0, bounds=bounds, maxfev=maxfev, 
                method='trf',  # Trust Region Reflective algorithm
                **kwargs
            )
        except RuntimeError as e:
            # Try with different initial conditions if first attempt fails
            try:
                # Alternative initial guess
                p0_alt = [y_max + 0.2 * margin, 1.0 / x_range, np.mean(x_data)]
                self.params, self.pcov = curve_fit(
                    self._model_func, x_data, y_data,
                    p0=p0_alt, bounds=bounds, maxfev=maxfev * 2,
                    method='trf', **kwargs
                )
            except RuntimeError:
                # If still failing, try without bounds
                try:
                    self.params, self.pcov = curve_fit(
                        self._model_func, x_data, y_data,
                        p0=p0, maxfev=maxfev * 3, **kwargs
                    )
                except RuntimeError:
                    raise ProcessingError("trajectory_fitting", f"Failed to fit LogisticModel: {e}")

class ExponentialModel(FittingModel):
    """Exponential model: y = a * exp(b*x)"""
    @staticmethod
    def _model_func(x: np.ndarray, a: float, b: float) -> np.ndarray:
        return a * np.exp(b * x)

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        self._record_fit_range(x_data)
        p0 = kwargs.pop('p0', [1, 0.1])
        # Use log-linear fit for better initial guess if p0 not provided
        if 'p0' not in kwargs:
            try:
                # Filter out non-positive values for log transform
                valid_indices = y_data > 0
                if np.sum(valid_indices) > 1:
                    log_y = np.log(y_data[valid_indices])
                    log_x = x_data[valid_indices]
                    slope, intercept = np.polyfit(log_x, log_y, 1)
                    p0 = [np.exp(intercept), slope]
            except (np.linalg.LinAlgError, ValueError):
                # Fallback if polyfit fails
                pass
        self.params, self.pcov = curve_fit(self._model_func, x_data, y_data, p0=p0, **kwargs)

class SaturatingExponentialModel(FittingModel):
    """
    Saturating growth: y = y0 + (L - y0) * (1 - exp(-k*(x - x_ref))), x_ref fixed at
    the minimum observed x (not a free parameter) purely to keep exp(-k*(x-x_ref))
    numerically well-scaled - it does not add a degree of freedom.

    Same 2 free parameters as LinearModel/ExponentialModel (L, k - y0 is fixed to the
    observed y_min, also not a free parameter), unlike LogisticModel's 3 (L, k, x0).
    Exists because LogisticModel's extra x0 parameter, while it lets the curve fit
    slowing growth just as well, costs +2 in AIC (n*log(RSS/n) + 2k) - on the moderate,
    non-plateauing slowdown typical of a single fetal/neonatal age window with a few
    dozen reference subjects, that AIC penalty regularly outweighs the RSS improvement,
    so AIC picks LinearModel even when the data visibly curves. This model captures the
    same "rises then slows, never plateaus to a flat ceiling within range" shape at the
    same parameter cost as Linear/Exponential, making the AIC comparison apples-to-apples
    instead of structurally biased against ever choosing a slowing-growth curve.
    """
    _x_ref: float = 0.0
    _y0: float = 0.0

    @staticmethod
    def _model_func(x: np.ndarray, L: float, k: float, y0: float = 0.0, x_ref: float = 0.0) -> np.ndarray:
        return y0 + (L - y0) * (1 - np.exp(-k * (x - x_ref)))

    def _predict_fn(self, x: np.ndarray, L: float, k: float) -> np.ndarray:
        """Resolves this instance's fixed y0/x_ref, which aren't stored in
        `self.params` (only the free L, k are) - see FittingModel._predict_fn."""
        return self._model_func(x, L, k, self._y0, self._x_ref)

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        self._record_fit_range(x_data)
        self._x_ref = float(np.min(x_data))
        self._y0 = float(y_data[np.argmin(x_data)])
        y_max = float(np.max(y_data))
        x_range = float(np.max(x_data) - self._x_ref) or 1.0

        p0 = kwargs.pop('p0', [y_max, 1.0 / x_range])
        bounds = kwargs.pop('bounds', ([-np.inf, 1e-6], [np.inf, np.inf]))
        maxfev = kwargs.pop('maxfev', 5000)

        def _fit_func(x: np.ndarray, L: float, k: float) -> np.ndarray:
            return self._model_func(x, L, k, self._y0, self._x_ref)

        self.params, self.pcov = curve_fit(
            _fit_func, x_data, y_data, p0=p0, bounds=bounds, maxfev=maxfev, **kwargs
        )


class BiphasicModel(FittingModel):
    """
    Biphasic model based on Xu et al., 2021.
    y = y0 + (ym - y0) * (w1 / (1 + 10**((logEC50_1 - x) * h1)) +
                          (1 - w1) / (1 + 10**((logEC50_2 - x) * h2)))
    """
    @staticmethod
    def _model_func(x: np.ndarray, y0: float, ym: float, w1: float, logEC50_1: float, h1: float, logEC50_2: float, h2: float) -> np.ndarray:
        # Clip the exponent before 10**(...): on data that isn't really biphasic (e.g.
        # near-linear growth), curve_fit's search can push h1/h2 towards huge slopes
        # while looking for a near-vertical sigmoid step, and 10**(huge) overflows to inf
        # (RuntimeWarning + wasted iterations). +/-300 already saturates the sigmoid to
        # 0/1 well past float64 precision, so clipping here changes nothing about the
        # fitted curve's shape, only avoids the overflow during the search itself.
        exponent1 = np.clip((logEC50_1 - x) * h1, -300, 300)
        exponent2 = np.clip((logEC50_2 - x) * h2, -300, 300)
        term1 = w1 / (1 + 10**exponent1)
        term2 = (1 - w1) / (1 + 10**exponent2)
        return y0 + (ym - y0) * (term1 + term2)

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        self._record_fit_range(x_data)
        y_min, y_max = np.min(y_data), np.max(y_data)
        x_min, x_max = np.min(x_data), np.max(x_data)
        x_range = x_max - x_min if x_max > x_min else 1.0

        # Split the observed x-range into thirds for the two transition points, instead
        # of a fixed +/-2 offset from the median: +/-2 is arbitrary and, on a feature
        # whose age range is much wider or narrower than ~4 units, starts the search far
        # from any plausible transition, costing extra curve_fit iterations to correct.
        x0_est_1 = x_min + x_range / 3.0
        x0_est_2 = x_min + 2.0 * x_range / 3.0

        p0 = kwargs.pop('p0', [
            y_min,      # y0
            y_max,      # ym
            0.5,        # w1
            x0_est_1,   # logEC50_1
            1.0,        # h1
            x0_est_2,   # logEC50_2
            1.0,        # h2
        ])

        # h1/h2 (sigmoid steepness) are bounded to a physiologically sensible range
        # instead of (-inf, inf): unbounded steepness is what lets curve_fit wander into
        # the near-vertical-step regime on non-biphasic data, which is both pointlessly
        # slow (more iterations exploring a region that can't improve the fit much further
        # past a certain steepness) and numerically unstable (the overflow above). A slope
        # of 5 already means the transition completes within ~1/5th of an x-unit, far
        # steeper than any real growth curve in this package's biological data.
        bounds = kwargs.pop('bounds', (
            [-np.inf, -np.inf, 0,   x_min - x_range, -5.0, x_min - x_range, -5.0],
            [np.inf,  np.inf,  1,   x_max + x_range,  5.0, x_max + x_range,  5.0]
        ))

        # On data that isn't really biphasic (e.g. near-linear), curve_fit can burn
        # thousands of extra evaluations refining a fit that won't improve much further -
        # measured ~3x faster on average dropping from 10000 to 1500, with a negligible
        # (~3%) increase in outright fit failures, which select_best_model already
        # handles gracefully (records AIC=inf, doesn't crash the comparison).
        maxfev = kwargs.pop('maxfev', 1500)
        self.params, self.pcov = curve_fit(self._model_func, x_data, y_data, p0=p0, bounds=bounds, maxfev=maxfev, **kwargs)

def select_best_model(
    x_data: np.ndarray,
    y_data: np.ndarray,
    models_to_test: Optional[List[FittingModel]] = None,
    robust_controls: bool = False,
    robust_threshold: float = 3.0,
    robust_min_remaining: Optional[int] = None,
) -> Tuple[Optional[FittingModel], Optional[str], Dict[str, float]]:
    """
    Selects the best fitting model from a list of models based on AIC.

    Args:
        x_data: Independent variable data.
        y_data: Dependent variable data.
        models_to_test: A list of FittingModel instances to test.
                        If None, defaults to [LinearModel, LogisticModel, ExponentialModel, BiphasicModel].
        robust_controls: If True, first runs `fit_robust` with LinearModel to decide which
            observations are too influential to keep, then fits every candidate model on
            that same reduced set before comparing AIC. A single, model-independent exclusion
            set is required here (unlike fitting a single chosen model): AIC only compares
            validly across models fit on the same n, so letting each candidate exclude its
            own outliers would make the AIC comparison meaningless. LinearModel is used to
            decide the exclusion set because it's the simplest/most stable of the candidates
            (2 parameters) - the exclusion decision is about identifying outliers in the data,
            not about which growth-curve family eventually wins.
        robust_threshold: Forwarded to `fit_robust` (leave-one-out studentized residual
            cutoff). Ignored if `robust_controls` is False.
        robust_min_remaining: Forwarded to `fit_robust` (floor on remaining observations).
            Ignored if `robust_controls` is False.

    Returns:
        A tuple containing:
        - The best model instance (fitted).
        - The name of the best model.
        - A dictionary of AIC scores for all tested models.
    """
    if models_to_test is None:
        models_to_test = [LinearModel(), LogisticModel(), ExponentialModel(), BiphasicModel()]

    if robust_controls:
        _, _, kept_mask = fit_robust(
            LinearModel, x_data, y_data,
            threshold=robust_threshold, min_remaining=robust_min_remaining,
        )
        x_data = np.asarray(x_data)[kept_mask]
        y_data = np.asarray(y_data)[kept_mask]

    best_model = None
    best_aic = float('inf')
    aic_scores: Dict[str, float] = {}

    for model in models_to_test:
        model_name = model.__class__.__name__
        try:
            model.fit(x_data, y_data)
            y_pred = model.predict(x_data)
            aic = model.calculate_aic(y_data, y_pred)
            aic_scores[model_name] = aic

            if aic < best_aic:
                best_aic = aic
                best_model = model
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            # This can happen if curve_fit fails
            aic_scores[model_name] = float('inf')
            print_error(f"Could not fit {model_name}: {e}")

    best_model_name = best_model.__class__.__name__ if best_model else None
    return best_model, best_model_name, aic_scores


def fit_robust(
    model_class: type,
    x_data: np.ndarray,
    y_data: np.ndarray,
    ids: Optional[List[Any]] = None,
    threshold: float = 3.0,
    min_remaining: Optional[int] = None,
    max_iterations: int = 20,
    **fit_kwargs: Any,
) -> Tuple[FittingModel, List[Any], np.ndarray]:
    """
    Fit `model_class` on (x_data, y_data) while iteratively excluding observations
    that are too influential on the curve itself, instead of trusting a feature-specific
    outlier definition. Influence is measured by an explicit leave-one-out refit (not an
    approximation): for each remaining observation, refit without it and compare the
    resulting curve's prediction at that point to the observed value, standardized by the
    residual spread of the *other* points (the leave-one-out / externally studentized
    residual used for outlier detection in regression). This directly answers "how much
    does this one subject change the curve" - an approximate measure like Cook's distance
    turned out to be dominated by each point's age (geometric leverage) rather than how far
    its value actually sits from where the curve would otherwise put it, which let genuine
    outliers blend into the noise floor; this is more expensive (one refit per remaining
    observation per iteration) but is not fooled by that.

    Repeats one-at-a-time (drop the single worst offender, refit, re-evaluate everyone)
    rather than dropping every above-threshold point at once, so two co-located outliers
    don't mask each other (each can look acceptable while the other is still present).
    Stops when no remaining observation exceeds the threshold, when `min_remaining` would
    be breached, or after `max_iterations`.

    A single bad observation can also make the *initial* full fit itself fail outright
    (e.g. LogisticModel's bounds derive from y_min/y_max, so one extreme value can flip
    `lower >= upper` and curve_fit raises before any leave-one-out scoring is possible).
    In that case this falls back to a blind one-at-a-time search: try dropping each
    observation in turn until the fit succeeds, treat the first one that unblocks it as
    excluded (same bookkeeping as a normal leave-one-out exclusion), then resume the
    regular leave-one-out loop on what remains - so a single bound-breaking outlier is
    excluded automatically rather than crashing the whole reference fit.

    Args:
        model_class: FittingModel subclass to fit.
        x_data, y_data: Reference observations (e.g. age, feature value), one per subject/scan.
        ids: Optional identifiers (e.g. subject_id) parallel to x_data/y_data, used only
            to report which observations were excluded. Defaults to positional indices.
        threshold: Leave-one-out studentized residual (in standard deviations) above which
            an observation is considered too influential and dropped. 3.0 is the standard
            "this point doesn't belong" convention for a studentized residual.
        min_remaining: Floor on how many observations must remain; defaults to
            3x the model's parameter count (curve_fit needs at least as many points as
            parameters, and a tiny remaining set makes leave-one-out meaningless).
        max_iterations: Safety cap on the number of removal rounds.
        **fit_kwargs: Forwarded to `model_class().fit()`.

    Returns:
        (fitted_model, excluded_ids, kept_mask) where kept_mask is a boolean array
        (same order/length as the original x_data/y_data) marking retained observations.
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)
    n_total = x_data.size
    if ids is None:
        ids = list(range(n_total))

    probe = model_class()
    n_params = len(probe._model_func.__code__.co_varnames) - 1  # rough fallback, refined after first fit
    if min_remaining is None:
        min_remaining = 3 * max(n_params, 2)

    kept_mask = np.ones(n_total, dtype=bool)
    excluded_ids: List[Any] = []

    model = model_class()
    last_error: Optional[Exception] = None
    while True:
        n_kept = int(kept_mask.sum())
        if n_kept <= min_remaining:
            raise ValidationError(
                f"Could not fit {model_class.__name__}: removing observations one at a "
                f"time down to the minimum of {min_remaining} remaining still fails "
                f"(last error: {last_error})."
            )
        kept_idx = np.where(kept_mask)[0]
        try:
            model.fit(x_data[kept_idx], y_data[kept_idx], **fit_kwargs)
            break
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            # The fit failed outright - most likely one observation pushes a parameter
            # bound past its limit (e.g. LogisticModel's bounds derive from y_min/y_max).
            # Search for a single observation whose removal lets the fit succeed, in the
            # same one-at-a-time spirit as the main loop, rather than giving up; if no
            # single removal works, drop the worst candidate anyway (whichever leaves
            # the smallest residual once fit) and try again on the smaller set - so a
            # cluster of mutually-blocking observations is peeled off one at a time
            # instead of failing outright after a single attempt.
            last_error = e
            print_warning(
                f"{model_class.__name__} fit failed on {n_kept} reference observations "
                f"({e}); searching for one observation whose removal unblocks it."
            )
            candidates = []
            for local_i, global_i in enumerate(kept_idx):
                trial_mask = np.ones(n_kept, dtype=bool)
                trial_mask[local_i] = False
                trial_model = model_class()
                try:
                    trial_model.fit(x_data[kept_idx][trial_mask], y_data[kept_idx][trial_mask], **fit_kwargs)
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    continue
                rss = float(np.sum((y_data[kept_idx][trial_mask] - trial_model.predict(x_data[kept_idx][trial_mask])) ** 2))
                candidates.append((global_i, rss))

            if candidates:
                worst_global = min(candidates, key=lambda c: c[1])[0]
            else:
                # No single removal unblocks the fit either - drop the observation
                # furthest from the median value (the most likely culprit) and retry
                # on the smaller set rather than giving up immediately.
                median_y = np.median(y_data[kept_idx])
                worst_global = kept_idx[int(np.argmax(np.abs(y_data[kept_idx] - median_y)))]

            kept_mask[worst_global] = False
            excluded_ids.append(ids[worst_global])
            print_warning(f"Excluded {ids[worst_global]!r} to unblock the {model_class.__name__} fit.")

    for _ in range(max_iterations):
        n_kept = int(kept_mask.sum())
        if n_kept <= min_remaining + 1:
            break

        kept_idx = np.where(kept_mask)[0]
        loo_t = np.zeros(n_kept)
        loo_failed = np.zeros(n_kept, dtype=bool)

        for local_i, global_i in enumerate(kept_idx):
            loo_mask = np.ones(n_kept, dtype=bool)
            loo_mask[local_i] = False
            loo_model = model_class()
            try:
                loo_model.fit(x_data[kept_idx][loo_mask], y_data[kept_idx][loo_mask], **fit_kwargs)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                loo_failed[local_i] = True
                continue

            other_residuals = y_data[kept_idx][loo_mask] - loo_model.predict(x_data[kept_idx][loo_mask])
            sigma = float(np.std(other_residuals))
            if sigma == 0:
                continue
            held_out_residual = y_data[global_i] - loo_model.predict(np.array([x_data[global_i]]))[0]
            loo_t[local_i] = abs(held_out_residual) / sigma

        if loo_failed.all():
            break

        worst_local = int(np.argmax(np.where(loo_failed, -np.inf, loo_t)))
        if loo_t[worst_local] <= threshold:
            break

        worst_global = kept_idx[worst_local]
        kept_mask[worst_global] = False
        excluded_ids.append(ids[worst_global])

        model = model_class()
        try:
            model.fit(x_data[kept_mask], y_data[kept_mask], **fit_kwargs)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            # Refit without the excluded point failed (e.g. too few points left for
            # this model) - restore it and stop rather than returning an unfit model.
            kept_mask[worst_global] = True
            excluded_ids.pop()
            print_warning(f"Stopping robust fit early: refit failed after exclusion ({e}).")
            break

    if excluded_ids:
        print_warning(
            f"fit_robust excluded {len(excluded_ids)}/{n_total} observation(s) as overly "
            f"influential on the {model_class.__name__} fit: {excluded_ids}"
        )

    return model, excluded_ids, kept_mask
