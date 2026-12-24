"""Country template: a small example country model built on policyengine-core.

The package defines a tax-benefit system from its own ``variables`` and
``parameters`` folders, ``Simulation`` and ``Microsimulation`` classes that use
it by default, and one example dataset.

``system``, ``Simulation``, ``Microsimulation`` and ``DATASETS`` are built in
``_first_use.py`` when one of them is first read, not when this package is
imported: building them builds a tax-benefit system and a dataset, and the
dataset creates its storage folder in the installed package. Read them by
name: ``from policyengine_core.country_template import *`` doesn't give them.
"""

import importlib
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Type

from policyengine_core import simulations as _core_simulations
from policyengine_core.country_template import entities
from policyengine_core.country_template.data.datasets.country_template_dataset import (
    CountryTemplateDataset as CountryTemplateDataset,
)
from policyengine_core.country_template.situation_examples import couple
from policyengine_core.data.dataset import Dataset
from policyengine_core.populations.population import Population
from policyengine_core.reforms.structural_reform_report import (
    StructuralReformReport,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

from .constants import COUNTRY_DIR

if TYPE_CHECKING:
    from policyengine_core.country_template._first_use import DATASETS as DATASETS
    from policyengine_core.country_template._first_use import (
        Microsimulation as Microsimulation,
    )
    from policyengine_core.country_template._first_use import (
        Simulation as Simulation,
    )
    from policyengine_core.country_template._first_use import system as system

#: Core's two simulation classes, which the template held before its own
#: classes moved to ``_first_use.py``.
CoreSimulation = _core_simulations.Simulation
CoreMicrosimulation = _core_simulations.Microsimulation

#: The names ``_first_use.py`` defines, which ``__getattr__`` reads from it.
_BUILT_ON_FIRST_USE = ("DATASETS", "Microsimulation", "Simulation", "system")


class CountryTaxBenefitSystem(TaxBenefitSystem):
    """Tax-benefit system of the country template.

    It uses the template's entities, loads its variables and parameters from the
    package's ``variables`` and ``parameters`` folders, reads its modelled
    policies from ``modelled_policies.yaml``, and does not carry input values
    over to other periods.
    """

    entities = entities.entities
    variables_dir = COUNTRY_DIR / "variables"
    parameters_dir = COUNTRY_DIR / "parameters"
    auto_carry_over_input_variables = False
    modelled_policies = COUNTRY_DIR / "modelled_policies.yaml"

    def structural_reform_report(self) -> StructuralReformReport:
        """Return an empty report: the country template has no structural reforms."""
        return StructuralReformReport()


def __dir__() -> list[str]:
    """List the package's names, with the four built on first use."""
    return sorted({*globals(), *_BUILT_ON_FIRST_USE})


# Pyright reads the four names from the TYPE_CHECKING imports above. Hiding
# __getattr__ from it keeps any other name an error there, as before.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        """Build the template's system, simulation classes and datasets on first use.

        Python calls this for a name the package doesn't hold. For one of
        ``_BUILT_ON_FIRST_USE`` it imports ``_first_use.py``, once, and returns
        its attribute.
        """
        if name in _BUILT_ON_FIRST_USE:
            return getattr(importlib.import_module(f"{__name__}._first_use"), name)
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)
