"""Formula code that builds simulations and tax-benefit systems."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable


class CountryTaxBenefitSystem(TaxBenefitSystem):
    pass


class CountrySimulation(Simulation):
    pass


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        system = CountryTaxBenefitSystem()
        single = Simulation(tax_benefit_system=system, populations={})
        return CountrySimulation(system, single.populations)
