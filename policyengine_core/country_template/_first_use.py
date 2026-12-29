"""The country template's system, simulation classes and datasets.

Importing this module builds the template's tax-benefit system and its
dataset, which creates the dataset's storage folder. The package's
``__getattr__`` imports it when one of ``system``, ``Simulation``,
``Microsimulation`` or ``DATASETS`` is first read from
``policyengine_core.country_template``, so importing the package builds
nothing. Python imports a module once, so every read shares one system.
"""

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template.data.datasets.country_template_dataset import (
    CountryTemplateDataset,
)
from policyengine_core.simulations import (
    Microsimulation as CoreMicrosimulation,
)
from policyengine_core.simulations import Simulation as CoreSimulation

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
