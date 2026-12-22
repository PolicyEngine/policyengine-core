"""Check that the public members of core's four main classes have docstrings.

Ruff's D100 to D107 skip everything defined in a module whose name starts
with an underscore, and the splits of ``simulation.py``,
``simulation_builder.py``, ``holder.py`` and ``tax_benefit_system.py`` moved
many public methods into such modules, as private base classes. This test
reads every class in each class's method resolution order, so a public
method keeps needing a docstring whichever module defines it.
"""

import inspect

import pytest

from policyengine_core.holders import Holder
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

SPLIT_CLASSES = [Simulation, Holder, SimulationBuilder, TaxBenefitSystem]


def documented_object(member: object) -> object | None:
    """Return the object whose docstring documents a class member.

    A property is documented by its getter, and a class or static method by
    the function it wraps. Any other member returns None and isn't checked.
    For the classes tested here those are data attributes, which can't hold a
    docstring of their own, but a nested class or a ``functools.cached_property``
    would be skipped too.
    """
    if isinstance(member, property):
        return member.fget
    if isinstance(member, (classmethod, staticmethod)):
        return member.__func__
    if inspect.isfunction(member):
        return member
    return None


def undocumented_public_members(klass: type) -> list[str]:
    """List the public members without a docstring that core defines for a class.

    Each name is given as ``<module>.<defining class>.<member>``, for every
    class in the class's method resolution order that a ``policyengine_core``
    module defines.
    """
    missing = []
    for owner in klass.__mro__:
        if not owner.__module__.startswith("policyengine_core"):
            continue
        for name, member in vars(owner).items():
            if name.startswith("_"):
                continue
            documented = documented_object(member)
            if documented is None:
                continue
            docstring = documented.__doc__
            if not isinstance(docstring, str) or not docstring.strip():
                missing.append(f"{owner.__module__}.{owner.__qualname__}.{name}")
    return missing


@pytest.mark.parametrize(
    "klass", SPLIT_CLASSES, ids=[klass.__name__ for klass in SPLIT_CLASSES]
)
def test_split_classes_document_every_public_member(klass):
    """Every public member core defines for the class has a docstring."""
    assert undocumented_public_members(klass) == []
