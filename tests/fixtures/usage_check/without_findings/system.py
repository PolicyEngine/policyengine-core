"""Defines the methods that core asks a country package for, and names of its own."""

from policyengine_core import country_api
from policyengine_core.country_api import Dataset, Reform, TaxBenefitSystem
from policyengine_core.model_api import YEAR, Variable


class CountryTaxBenefitSystem(TaxBenefitSystem):
    """Sets class attributes and defines the one method core allows."""

    entities = []
    modelled_policies = "modelled_policies.yaml"

    def preprocess_situation(self, situation, default_period=None):
        """Return the situation that core builds the simulation from."""
        self._situations_read = 1
        return situation

    def first_year(self):
        """Return a value that core has no method for."""
        return self._situations_read


class income_tax(Variable):
    """Has one formula for every year, and one from 2027."""

    value_type = float
    definition_period = YEAR

    def formula(person, period, parameters):
        """Return the tax before 2027."""
        return parameters(period).tax.amount

    def formula_2027(person, period, parameters):
        """Return the tax from 2027."""
        return parameters(period).tax.new_amount


class higher_rate(Reform):
    """Changes one parameter."""

    def apply(self):
        """Apply the reform."""
        self.modify_parameters(lambda parameters: parameters)


class CountryDataset(Dataset):
    """Generates its own file."""

    name = "country_dataset"

    def generate(self):
        """Save the dataset's values."""
        self.save_dataset({})


class Cache:
    """Holds a private attribute, which core has none like."""

    def __init__(self):
        """Start empty."""
        self._latest_rows = {}


def simulate(situation):
    """Build a simulation and calculate one variable."""
    simulation = country_api.SimulationBuilder().build_from_dict(
        CountryTaxBenefitSystem(), situation
    )
    simulation.trace = True
    return simulation.calculate("income_tax", 2027), Cache()._latest_rows
