"""Country template: a small example country model built on policyengine-core.

The package defines a tax-benefit system from its own ``variables`` and
``parameters`` folders, ``Simulation`` and ``Microsimulation`` classes that use
it by default, and one example dataset.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Type

from policyengine_core.country_template import entities
from policyengine_core.country_template.data.datasets.country_template_dataset import (
    CountryTemplateDataset,
)
from policyengine_core.country_template.situation_examples import couple
from policyengine_core.data.dataset import Dataset
from policyengine_core.populations.population import Population
from policyengine_core.reforms.structural_reform_report import (
    StructuralReformReport,
)
from policyengine_core.simulations import (
    Microsimulation as CoreMicrosimulation,
)
from policyengine_core.simulations import Simulation as CoreSimulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

from .constants import COUNTRY_DIR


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


system = CountryTaxBenefitSystem()


class Simulation(CoreSimulation):
    """Simulation of the country template.

    By default it uses the template's tax-benefit system (the shared ``system``
    instance), gives people the ``parent`` role when a dataset names no roles,
    and calculates for the month 2022-01. The same month is the default period
    of a situation's values. For a dataset it is only a fallback: the
    ``time_period`` of a dataset read from a data frame or from a file that
    stores no time periods, and the period of a column named without one when
    the dataset has no ``time_period``.
    """

    default_tax_benefit_system = CountryTaxBenefitSystem
    default_tax_benefit_system_instance = system
    default_role = "parent"
    default_calculation_period = "2022-01"
    default_input_period = "2022-01"


class Microsimulation(CoreMicrosimulation):
    """Microsimulation of the country template.

    By default it uses the template's tax-benefit system (the shared ``system``
    instance), reads ``CountryTemplateDataset``, and calculates for the month
    2022-01.
    """

    default_tax_benefit_system = CountryTaxBenefitSystem
    default_dataset = CountryTemplateDataset
    default_tax_benefit_system_instance = system
    default_calculation_period = "2022-01"


DATASETS = [CountryTemplateDataset()]
