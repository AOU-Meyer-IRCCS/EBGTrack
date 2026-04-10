"""
Age management module for EBGTrack brain analysis package.

This module provides a unified Age class that can handle:
- Fetal and postnatal ages
- Multiple time units (days, weeks, months, years)
- Gestational age, postnatal age, and postmenstrual age
- Corrected age calculations
"""

from typing import Optional, Tuple, Union, Dict, Any
from enum import Enum
from ...utils.exceptions import ValidationError, InvalidDataFormat


class AgeUnit(Enum):
    """Enumeration of supported age units."""
    DAYS = "days"
    WEEKS = "weeks"
    MONTHS = "months"
    YEARS = "years"


class Age:
    """
    Unified age class for managing fetal and postnatal ages.
    
    This class handles age conversions between different units and provides
    properties for gestational age, postnatal age, and postmenstrual age.
    
    Attributes:
        days: Age in days (float)
        ga_at_birth: Gestational age at birth in weeks (optional, for neonates)
    """
    
    # Conversion constants
    DAYS_PER_WEEK = 7.0
    WEEKS_PER_MONTH = 4.34524  # Average weeks per month (365.25 days / 12 months / 7 days)
    MONTHS_PER_YEAR = 12.0
    DAYS_PER_YEAR = 365.25  # Accounting for leap years

    _SCAN_AGE_ALLOWED_KEYS = {"years", "months", "weeks", "days"}
    
    def __init__(self, 
                 scan_age: Optional[Union[Dict[str, int], Tuple[int, int]]] = None,
                 days: Optional[int] = None,
                 weeks: Optional[int] = None,
                 months: Optional[int] = None,
                 years: Optional[int] = None,
                 weeks_days: Optional[Tuple[int, int]] = None,
                 ga_at_birth_days: Optional[int] = None,
                 ga_at_birth_weeks: Optional[int] = None,
                 ga_at_birth_weeks_days: Optional[Tuple[int, int]] = None):
        """
        Initialize an Age object.
        
        Args:
            scan_age: Scan age as dictionary with unit keys (e.g., {'weeks': 25, 'days': 3})
                     or tuple (weeks, days)
            days: Age in days (integer only)
            weeks: Age in weeks (integer only)
            months: Age in months (integer only)
            years: Age in years (integer only)
            weeks_days: Age as (weeks, days) tuple
            ga_at_birth_days: Gestational age at birth in total days
            ga_at_birth_weeks: Gestational age at birth in weeks
            ga_at_birth_weeks_days: Gestational age at birth as (weeks, days) tuple
            
        Note: Only one age parameter should be provided (scan_age, days, weeks, months, years, or weeks_days).
              If scan_age is provided, it takes precedence over individual parameters.
              Only one ga_at_birth parameter can be provided.
        """
        computed_days: Optional[float] = None

        explicit_age_params_provided = any(p is not None for p in [days, weeks, months, years, weeks_days])
        if scan_age is not None and explicit_age_params_provided:
            raise ValidationError("Provide either scan_age or one of days/weeks/months/years/weeks_days (not both)")

        # Handle scan_age parameter (can be dict or tuple)
        if scan_age is not None:
            if isinstance(scan_age, dict):
                computed_days = self._scan_age_dict_to_days(scan_age)
            elif isinstance(scan_age, tuple) and len(scan_age) == 2:
                # Parse from (weeks, days) tuple
                weeks_days = scan_age
            else:
                raise ValidationError("scan_age must be a dictionary or (weeks, days) tuple")
        
        # Check that exactly one age parameter is provided (unless scan_age dict was used)
        if computed_days is None:
            age_params = [p for p in [days, weeks, months, years, weeks_days] if p is not None]
            if len(age_params) != 1:
                raise ValidationError(f"Exactly one age parameter must be provided, got {len(age_params)}")
        
        # Check that at most one ga_at_birth parameter is provided
        ga_params = [p for p in [ga_at_birth_days, ga_at_birth_weeks, ga_at_birth_weeks_days] if p is not None]
        if len(ga_params) > 1:
            raise ValidationError(f"At most one ga_at_birth parameter can be provided, got {len(ga_params)}")
        
        # Store gestational age at birth in weeks
        ga_at_birth_in_weeks = None
        if ga_at_birth_days is not None:
            ga_at_birth_in_weeks = ga_at_birth_days / self.DAYS_PER_WEEK
        elif ga_at_birth_weeks is not None:
            ga_at_birth_in_weeks = ga_at_birth_weeks
        elif ga_at_birth_weeks_days is not None:
            weeks, days = ga_at_birth_weeks_days
            if not (0 <= days <= 6):
                raise ValidationError(f"Days for ga_at_birth must be between 0 and 6, got {days}")
            ga_at_birth_in_weeks = weeks + (days / self.DAYS_PER_WEEK)
        
        # Validate gestational age at birth
        if ga_at_birth_in_weeks is not None:
            if ga_at_birth_in_weeks < 20 or ga_at_birth_in_weeks > 45:
                raise ValidationError(f"Gestational age at birth must be between 20 and 45 weeks, got {ga_at_birth_in_weeks:.2f}")
        
        self._ga_at_birth_weeks = ga_at_birth_in_weeks
        
        # Convert input to days (base unit)
        if days is not None:
            if not isinstance(days, int):
                raise ValidationError(f"Days must be an integer, got {type(days)}")
            self._days = float(days)
        elif weeks is not None:
            if not isinstance(weeks, int):
                raise ValidationError(f"Weeks must be an integer, got {type(weeks)}")
            self._days = weeks * self.DAYS_PER_WEEK
        elif months is not None:
            if not isinstance(months, int):
                raise ValidationError(f"Months must be an integer, got {type(months)}")
            self._days = months * self.WEEKS_PER_MONTH * self.DAYS_PER_WEEK
        elif years is not None:
            if not isinstance(years, int):
                raise ValidationError(f"Years must be an integer, got {type(years)}")
            self._days = years * self.DAYS_PER_YEAR
        elif weeks_days is not None:
            weeks_int, days_int = weeks_days
            if not isinstance(weeks_int, int) or not isinstance(days_int, int):
                raise ValidationError(f"Weeks and days must be integers, got {type(weeks_int)}, {type(days_int)}")
            if not (0 <= days_int <= 6):
                raise ValidationError(f"Days must be between 0 and 6, got {days_int}")
            self._days = weeks_int * self.DAYS_PER_WEEK + days_int
        elif computed_days is not None:
            self._days = float(computed_days)
        else:
            raise ValidationError("No valid age parameter provided")

    @classmethod
    def parse_ga_at_birth_weeks(cls, ga_at_birth: Union[Dict[str, int], Tuple[int, int], int, float]) -> float:
        """Parse gestational age at birth and return it in weeks (float).

        Accepts:
        - dict: {'weeks': int, 'days': int} (days optional)
        - tuple: (weeks:int, days:int)
        - int/float: weeks
        """
        ga_weeks: float

        if isinstance(ga_at_birth, dict):
            unknown_keys = set(ga_at_birth.keys()) - cls._SCAN_AGE_ALLOWED_KEYS
            if unknown_keys:
                raise ValidationError(f"ga_at_birth dict contains unsupported keys: {sorted(unknown_keys)}")

            weeks_val = ga_at_birth.get("weeks", 0)
            days_val = ga_at_birth.get("days", 0)
            if not isinstance(weeks_val, int) or not isinstance(days_val, int):
                raise ValidationError("ga_at_birth dict values for 'weeks'/'days' must be integers")
            if weeks_val < 0 or days_val < 0:
                raise ValidationError("ga_at_birth values must be non-negative")
            ga_weeks = float(weeks_val) + (float(days_val) / cls.DAYS_PER_WEEK)
        elif isinstance(ga_at_birth, tuple) and len(ga_at_birth) == 2:
            weeks_val, days_val = ga_at_birth
            if not isinstance(weeks_val, int) or not isinstance(days_val, int):
                raise ValidationError("ga_at_birth tuple must be (int weeks, int days)")
            if weeks_val < 0 or days_val < 0:
                raise ValidationError("ga_at_birth values must be non-negative")
            ga_weeks = float(weeks_val) + (float(days_val) / cls.DAYS_PER_WEEK)
        elif isinstance(ga_at_birth, (int, float)):
            ga_weeks = float(ga_at_birth)
        else:
            raise InvalidDataFormat(f"Unsupported ga_at_birth type: {type(ga_at_birth)}")

        if ga_weeks < 20 or ga_weeks > 45:
            raise ValidationError(f"Gestational age at birth must be between 20 and 45 weeks, got {ga_weeks:.2f}")
        return ga_weeks

    @classmethod
    def weeks_from_unit(cls, age_value: float, unit: str = "weeks") -> float:
        """Convert an age value from a unit to weeks."""
        unit_norm = str(unit).strip().lower()
        if unit_norm in {"week", "weeks"}:
            return float(age_value)
        if unit_norm in {"day", "days"}:
            return float(age_value) / cls.DAYS_PER_WEEK
        if unit_norm in {"month", "months"}:
            return float(age_value) * cls.WEEKS_PER_MONTH
        if unit_norm in {"year", "years"}:
            return float(age_value) * (cls.DAYS_PER_YEAR / cls.DAYS_PER_WEEK)
        raise ValidationError(f"Unknown unit: {unit}")

    @classmethod
    def weeks_to_unit(cls, weeks_value: float, unit: str = "weeks") -> float:
        """Convert an age value in weeks to a target unit."""
        unit_norm = str(unit).strip().lower()
        if unit_norm in {"week", "weeks"}:
            return float(weeks_value)
        if unit_norm in {"day", "days"}:
            return float(weeks_value) * cls.DAYS_PER_WEEK
        if unit_norm in {"month", "months"}:
            return float(weeks_value) / cls.WEEKS_PER_MONTH
        if unit_norm in {"year", "years"}:
            return float(weeks_value) / (cls.DAYS_PER_YEAR / cls.DAYS_PER_WEEK)
        raise ValidationError(f"Unknown unit: {unit}")

    @classmethod
    def _scan_age_dict_to_days(cls, scan_age: Dict[str, int]) -> float:
        """Convert a scan_age dict to total days.

        Supports a dict containing any combination of: years, months, weeks, days.
        Values are interpreted additively, applying larger units first (years → months → weeks → days).
        """
        if not scan_age:
            raise ValidationError("scan_age dictionary is empty")

        unknown_keys = set(scan_age.keys()) - cls._SCAN_AGE_ALLOWED_KEYS
        if unknown_keys:
            raise ValidationError(f"scan_age dictionary contains unsupported keys: {sorted(unknown_keys)}")

        total_days = 0.0
        for key in ("years", "months", "weeks", "days"):
            if key not in scan_age:
                continue
            value = scan_age[key]
            if not isinstance(value, int):
                raise ValidationError(f"scan_age['{key}'] must be an integer, got {type(value)}")
            if value < 0:
                raise ValidationError(f"scan_age['{key}'] must be non-negative, got {value}")

            if key == "years":
                total_days += value * cls.DAYS_PER_YEAR
            elif key == "months":
                total_days += value * cls.WEEKS_PER_MONTH * cls.DAYS_PER_WEEK
            elif key == "weeks":
                total_days += value * cls.DAYS_PER_WEEK
            elif key == "days":
                total_days += value

        return total_days
    
    @classmethod
    def from_gestational_age(cls, weeks: int, ga_at_birth_days: Optional[int] = None, ga_at_birth_weeks: Optional[int] = None, ga_at_birth_weeks_days: Optional[Tuple[int, int]] = None):
        """Create an Age object from gestational age in weeks.
        
        Args:
            weeks: Gestational age in weeks (integer)
            ga_at_birth_days: Gestational age at birth in total days
            ga_at_birth_weeks: Gestational age at birth in weeks
            ga_at_birth_weeks_days: Gestational age at birth as (weeks, days) tuple
        """
        return cls(weeks=weeks, ga_at_birth_days=ga_at_birth_days, ga_at_birth_weeks=ga_at_birth_weeks, ga_at_birth_weeks_days=ga_at_birth_weeks_days)
    
    @classmethod
    def from_postnatal_age(cls, weeks: int, ga_at_birth_days: Optional[int] = None, ga_at_birth_weeks: Optional[int] = None, ga_at_birth_weeks_days: Optional[Tuple[int, int]] = None):
        """Create an Age object from postnatal age in weeks.
        
        Args:
            weeks: Postnatal age in weeks (integer)
            ga_at_birth_days: Gestational age at birth in total days
            ga_at_birth_weeks: Gestational age at birth in weeks
            ga_at_birth_weeks_days: Gestational age at birth as (weeks, days) tuple
        """
        ga_params = [p for p in [ga_at_birth_days, ga_at_birth_weeks, ga_at_birth_weeks_days] if p is not None]
        if len(ga_params) != 1:
            raise ValidationError("Exactly one ga_at_birth parameter is required for postnatal age")
        return cls(weeks=weeks, ga_at_birth_days=ga_at_birth_days, ga_at_birth_weeks=ga_at_birth_weeks, ga_at_birth_weeks_days=ga_at_birth_weeks_days)
    
    # Core properties - get age in various units
    @property
    def days(self) -> float:
        """Age in days."""
        return self._days
    
    @property
    def weeks(self) -> float:
        """Age in weeks."""
        return self._days / self.DAYS_PER_WEEK
    
    @property
    def months(self) -> float:
        """Age in months."""
        return self._days / (self.WEEKS_PER_MONTH * self.DAYS_PER_WEEK)
    
    @property
    def years(self) -> float:
        """Age in years."""
        return self._days / self.DAYS_PER_YEAR
    
    # Integer versions
    @property
    def days_int(self) -> int:
        """Age in days (rounded to nearest integer)."""
        return int(round(self._days))
    
    @property
    def weeks_int(self) -> int:
        """Age in weeks (rounded down)."""
        return int(self.weeks)
    
    @property
    def months_int(self) -> int:
        """Age in months (rounded down)."""
        return int(self.months)
    
    @property
    def years_int(self) -> int:
        """Age in years (rounded down)."""
        return int(self.years)
    
    # Weeks and days format
    @property
    def weeks_days(self) -> Tuple[int, int]:
        """Age as (weeks, days) tuple."""
        weeks = int(self.weeks)
        days = int(round((self.weeks - weeks) * self.DAYS_PER_WEEK))
        if days == 7:
            weeks += 1
            days = 0
        return weeks, days
    
    # Formatted string properties
    @property
    def weeks_format(self) -> str:
        """Age formatted as 'XX.XXw'."""
        return f"{self.weeks:.2f}w"
    
    @property
    def weeks_days_format(self) -> str:
        """Age formatted as 'XXwXd'."""
        weeks, days = self.weeks_days
        return f"{weeks}w{days}d"
    
    # Fetal/neonatal specific properties
    @property
    def ga_at_birth(self) -> Optional[float]:
        """Gestational age at birth in weeks (if set)."""
        return self._ga_at_birth_weeks
    
    @property
    def gestational_age(self) -> float:
        """
        Gestational age in weeks.
        
        For fetal scans: this is the age at scan.
        For postnatal scans: this is ga_at_birth + postnatal_age.
        """
        if self._ga_at_birth_weeks is None:
            # Fetal scan - age is gestational age
            return self.weeks
        else:
            # Postnatal scan - gestational age = ga_at_birth + postnatal_age
            return self._ga_at_birth_weeks + self.weeks
    
    @property
    def postnatal_age(self) -> Optional[float]:
        """
        Postnatal age in weeks.
        
        Returns None for fetal scans (not yet born).
        """
        if self._ga_at_birth_weeks is None:
            return None
        return self.weeks
    
    @property
    def postmenstrual_age(self) -> float:
        """
        Postmenstrual age (PMA) in weeks.
        
        Synonym for gestational_age, used in neonatal literature.
        """
        return self.gestational_age
    
    @property
    def corrected_age(self) -> Optional[float]:
        """
        Corrected age (age corretto) in weeks.
        
        For preterm infants: corrected_age = postnatal_age - (40 - ga_at_birth)
        For term infants: same as postnatal_age
        Returns None for fetal scans.
        """
        if self._ga_at_birth_weeks is None:
            return None
        
        # Standard term is 40 weeks
        term_weeks = 40.0
        correction = term_weeks - self._ga_at_birth_weeks
        return self.weeks - correction
    
    # Helper methods
    def get_age_in(self, unit: Union[str, AgeUnit]) -> float:
        """
        Get age in the specified unit.
        
        Args:
            unit: Unit to convert to ('days', 'weeks', 'months', 'years')
            
        Returns:
            Age in the requested unit
        """
        if isinstance(unit, str):
            unit = AgeUnit(unit.lower())
        
        if unit == AgeUnit.DAYS:
            return self.days
        elif unit == AgeUnit.WEEKS:
            return self.weeks
        elif unit == AgeUnit.MONTHS:
            return self.months
        elif unit == AgeUnit.YEARS:
            return self.years
        else:
            raise ValidationError(f"Unknown age unit: {unit}")
    
    def to_dict(self) -> dict:
        """Convert age to dictionary representation."""
        return {
            "days": self.days,
            "weeks": self.weeks,
            "months": self.months,
            "years": self.years,
            "weeks_int": self.weeks_int,
            "days_int": self.weeks_days[1],
            "weeks_days": self.weeks_days,
            "weeks_format": self.weeks_format,
            "weeks_days_format": self.weeks_days_format,
            "gestational_age": self.gestational_age,
            "postnatal_age": self.postnatal_age,
            "postmenstrual_age": self.postmenstrual_age,
            "corrected_age": self.corrected_age,
            "ga_at_birth": self.ga_at_birth,
        }
    
    # Comparison methods
    def __eq__(self, other) -> bool:
        """Check if two Age objects represent the same age."""
        if not isinstance(other, Age):
            return False
        return self.days == other.days and self.ga_at_birth == other.ga_at_birth
    
    def __lt__(self, other: 'Age') -> bool:
        """Compare ages (gestational age for fetal, postnatal for neonatal)."""
        if not isinstance(other, Age):
            raise InvalidDataFormat(f"Cannot compare Age with {type(other)}")
        return self.weeks < other.weeks
    
    def __le__(self, other: 'Age') -> bool:
        return self < other or self == other
    
    def __gt__(self, other: 'Age') -> bool:
        return not self <= other
    
    def __ge__(self, other: 'Age') -> bool:
        return not self < other
    
    # String representation
    def __repr__(self) -> str:
        """String representation showing gestational age."""
        return f"Age(gestational_age={self.gestational_age:.2f}w, postnatal_age={self.postnatal_age}, ga_at_birth={self.ga_at_birth})"
    
    def __str__(self) -> str:
        """User-friendly string representation."""
        if self._ga_at_birth_weeks is None:
            return f"{self.weeks_format} GA (fetal)"
        else:
            return f"{self.weeks_format} postnatal (GA: {self.gestational_age:.1f}w, born at {self.ga_at_birth:.1f}w)"