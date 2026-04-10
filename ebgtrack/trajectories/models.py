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
from ..utils.print_utils import print_error

class FittingModel(ABC):
    """
    Abstract base class for fitting models.
    
    Each subclass must implement the `_model_func`, `fit`, and `predict` methods.
    The `calculate_aic` method is provided by the base class.
    """
    def __init__(self):
        self.params: Optional[np.ndarray] = None
        self.pcov: Optional[np.ndarray] = None

    @staticmethod
    @abstractmethod
    def _model_func(x: np.ndarray, *params) -> np.ndarray:
        """The mathematical function defining the model."""
        pass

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

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        """
        Predict y-values for given x-values using the fitted model.
        
        Args:
            x_data: x-values for which to predict y-values.
            
        Returns:
            Predicted y-values.
            
        Raises:
            ValueError: If the model has not been fitted yet.
        """
        if self.params is None:
            raise ValidationError("Model must be fitted before prediction.")
        return self._model_func(x_data, *self.params)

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
        p0 = kwargs.pop('p0', [1, 1])
        self.params, self.pcov = curve_fit(self._model_func, x_data, y_data, p0=p0, **kwargs)

class LogisticModel(FittingModel):
    """Logistic model: y = L / (1 + exp(-k*(x-x0)))"""
    @staticmethod
    def _model_func(x: np.ndarray, L: float, k: float, x0: float) -> np.ndarray:
        return L / (1 + np.exp(-k * (x - x0)))

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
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
        
        # Add bounds to prevent unrealistic parameter values
        bounds = kwargs.pop('bounds', (
            [y_min * 0.1, -10.0, x_min - x_range],  # Lower bounds
            [y_max * 3.0, 10.0, x_max + x_range]    # Upper bounds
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
                p0_alt = [y_max * 1.2, 1.0 / x_range, np.mean(x_data)]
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

class BiphasicModel(FittingModel):
    """
    Biphasic model based on Xu et al., 2021.
    y = y0 + (ym - y0) * (w1 / (1 + 10**((logEC50_1 - x) * h1)) + 
                          (1 - w1) / (1 + 10**((logEC50_2 - x) * h2)))
    """
    @staticmethod
    def _model_func(x: np.ndarray, y0: float, ym: float, w1: float, logEC50_1: float, h1: float, logEC50_2: float, h2: float) -> np.ndarray:
        term1 = w1 / (1 + 10**((logEC50_1 - x) * h1))
        term2 = (1 - w1) / (1 + 10**((logEC50_2 - x) * h2))
        return y0 + (ym - y0) * (term1 + term2)

    def fit(self, x_data: np.ndarray, y_data: np.ndarray, **kwargs) -> None:
        y_min, y_max = np.min(y_data), np.max(y_data)
        x_median = np.median(x_data)
        
        p0 = kwargs.pop('p0', [
            y_min,          # y0
            y_max,          # ym
            0.5,            # w1
            x_median - 2,   # logEC50_1
            1,              # h1
            x_median + 2,   # logEC50_2
            1               # h2
        ])
        
        bounds = kwargs.pop('bounds', (
            [-np.inf, -np.inf, 0,   -np.inf, -np.inf, -np.inf, -np.inf],
            [np.inf,  np.inf,  1,   np.inf,  np.inf,  np.inf,  np.inf]
        ))

        self.params, self.pcov = curve_fit(self._model_func, x_data, y_data, p0=p0, bounds=bounds, maxfev=10000, **kwargs)

def select_best_model(
    x_data: np.ndarray, 
    y_data: np.ndarray,
    models_to_test: Optional[List[FittingModel]] = None
) -> Tuple[Optional[FittingModel], Optional[str], Dict[str, float]]:
    """
    Selects the best fitting model from a list of models based on AIC.

    Args:
        x_data: Independent variable data.
        y_data: Dependent variable data.
        models_to_test: A list of FittingModel instances to test. 
                        If None, defaults to [LinearModel, LogisticModel, ExponentialModel, BiphasicModel].

    Returns:
        A tuple containing:
        - The best model instance (fitted).
        - The name of the best model.
        - A dictionary of AIC scores for all tested models.
    """
    if models_to_test is None:
        models_to_test = [LinearModel(), LogisticModel(), ExponentialModel(), BiphasicModel()]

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
