"""The methods that core asks a country package to define."""

from __future__ import annotations

from fnmatch import fnmatchcase

# Core's class, and the methods that a class based on it may define. A package
# configures the rest of a tax-benefit system with class attributes and the tables
# that core's class declares, so preprocess_situation is the system's only one.
EXTENSION_POINTS = {
    "TaxBenefitSystem": ("preprocess_situation",),
    "Variable": ("formula", "formula_*"),
    "Reform": ("apply",),
    "Dataset": ("generate",),
}


def is_extension_point(core_class: str, method: str) -> bool:
    """Whether a class based on one of core's classes may define this method."""
    return any(
        fnmatchcase(method, allowed) for allowed in EXTENSION_POINTS.get(core_class, ())
    )
