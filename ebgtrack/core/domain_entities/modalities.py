"""Module defining scan modalities.

ScanModality is a registry of named modalities rather than a fixed Enum.
New modalities are created automatically on first attribute access::

    ScanModality.FLAIR  # creates and returns it, no import-time edit needed

A typo close to an existing name (e.g. `T22` vs `T2`) raises instead of
silently creating a near-duplicate; use `ScanModality.register(...)`
explicitly if you really mean a new, similarly-named modality.
"""
import difflib
from typing import Dict

_TYPO_SIMILARITY_THRESHOLD = 0.8


class _ScanModalityMeta(type):
    """Auto-creates unknown `ScanModality.<NAME>` attributes on access."""

    def __getattr__(cls, name: str) -> "ScanModality":
        if name.startswith("_"):
            raise AttributeError(name)

        existing_names = list(cls._by_name.keys())
        close_matches = difflib.get_close_matches(
            name.upper(), existing_names, n=1, cutoff=_TYPO_SIMILARITY_THRESHOLD
        )
        if close_matches:
            raise AttributeError(
                f"ScanModality.{name} does not exist and looks like a typo of "
                f"ScanModality.{close_matches[0]}. If you really mean a new, "
                f"distinct modality, create it explicitly with "
                f"ScanModality.register({name!r})."
            )

        return cls.register(name)


class ScanModality(metaclass=_ScanModalityMeta):
    """A scan modality (e.g. T2, T1, TSE, BTFE).

    Behaves like an Enum member: supports `==`, hashing, `.name`, `.value`,
    `ScanModality(value)` and `ScanModality[name]` lookups, and iteration
    via `ScanModality.members()`. Accessing an unknown `ScanModality.<NAME>`
    auto-registers it (see module docstring for the typo-guard behavior).
    """

    _by_name: Dict[str, "ScanModality"] = {}
    _by_value: Dict[str, "ScanModality"] = {}

    name: str
    value: str

    def __repr__(self) -> str:
        return f"<ScanModality.{self.name}: {self.value!r}>"

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other) -> bool:
        return self is other

    @classmethod
    def register(cls, name: str, value: str = None) -> "ScanModality":
        """Register a new modality and expose it as `ScanModality.<NAME>`.

        If already registered, returns the existing instance instead of
        creating a duplicate.
        """
        name = name.upper()
        if name in cls._by_name:
            return cls._by_name[name]

        member = cls.__new__(cls)
        member.name = name
        member.value = value if value is not None else name
        cls._by_name[name] = member
        cls._by_value[member.value] = member
        type.__setattr__(cls, name, member)
        return member

    @classmethod
    def members(cls):
        """Return all registered modalities."""
        return list(cls._by_name.values())

    @classmethod
    def from_string(cls, value: str) -> "ScanModality":
        """Convert a string (value or name) to a ScanModality."""
        return cls(value)

    def __new__(cls, value=None):
        """Allow `ScanModality(value)` lookup by value, mirroring Enum's call syntax."""
        if value is None:
            return object.__new__(cls)
        if isinstance(value, ScanModality):
            return value
        if value in cls._by_value:
            return cls._by_value[value]
        raise ValueError(f"Unknown scan modality: {value!r}")

    @classmethod
    def __class_getitem__(cls, name: str) -> "ScanModality":
        """Allow `ScanModality[name]` lookup by name, mirroring Enum's subscript syntax."""
        try:
            return cls._by_name[name.upper()]
        except KeyError:
            raise KeyError(name)


for _name in ("T2", "T1", "TSE", "BTFE"):
    ScanModality.register(_name)
del _name
