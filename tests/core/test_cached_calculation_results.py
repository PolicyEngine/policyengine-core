"""Results of ``Simulation.check_macro_cache``.

These tests fix whether ``check_macro_cache`` lets a variable use the macro
cache, and the errors it raises, for a simulation that reaches each of its
checks, so that splitting it into smaller functions keeps every result.
"""

import types
from typing import cast

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.data.dataset import Dataset

VARIABLE = "income_tax"
RATE = "taxes.income_tax_rate"
SITUATION = {"persons": {"a": {}}, "households": {"h": {"parents": ["a"]}}}


def dataset_in(data_format):
    """Make a stand-in for a dataset stored in ``data_format``."""
    return cast("Dataset", types.SimpleNamespace(data_format=data_format))


def cacheable_simulation(dependencies=(RATE,)):
    """Build a simulation that passes every check of ``check_macro_cache``.

    It runs over a dataset in tables and reads the macro cache, and its
    ``income_tax`` lists ``dependencies`` as its parameters.
    """
    simulation = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    simulation.macro_cache_read = True
    simulation.dataset = dataset_in(Dataset.TABLES)
    simulation.is_over_dataset = True
    variable = simulation.tax_benefit_system.get_variable(VARIABLE)
    variable.exhaustive_parameter_dependencies = list(dependencies)
    return simulation


def without_macro_cache_reads(simulation):
    simulation.macro_cache_read = False


def without_dataset_attribute(simulation):
    del simulation.dataset


def with_no_dataset(simulation):
    simulation.dataset = None


def with_flat_file_dataset(simulation):
    simulation.dataset = dataset_in(Dataset.FLAT_FILE)


def not_over_the_dataset(simulation):
    simulation.is_over_dataset = False


def without_listed_parameters(simulation):
    simulation.tax_benefit_system.get_variable(
        VARIABLE
    ).exhaustive_parameter_dependencies = None


def with_a_modified_parameter(simulation):
    simulation.tax_benefit_system.parameters.taxes.income_tax_rate.modified = True


def with_another_parameter_modified(simulation):
    simulation.tax_benefit_system.parameters.taxes.housing_tax.rate.modified = True


def with_arrays_dataset(simulation):
    simulation.dataset = dataset_in(Dataset.ARRAYS)


def unchanged(simulation):
    pass


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (without_macro_cache_reads, False),
        (without_dataset_attribute, False),
        (with_no_dataset, False),
        (with_flat_file_dataset, False),
        (not_over_the_dataset, False),
        (without_listed_parameters, False),
        (with_a_modified_parameter, False),
        (with_another_parameter_modified, True),
        (with_arrays_dataset, True),
        (unchanged, True),
    ],
)
def test_whether_a_variable_may_use_the_macro_cache(change, expected):
    simulation = cacheable_simulation()
    change(simulation)
    assert simulation.check_macro_cache(VARIABLE, "2022") is expected


def test_a_variable_with_no_listed_parameters_may_use_the_macro_cache():
    simulation = cacheable_simulation(dependencies=())
    assert simulation.check_macro_cache(VARIABLE, "2022") is True


def test_the_first_modified_parameter_decides_before_a_missing_one():
    simulation = cacheable_simulation(dependencies=(RATE, "taxes.missing"))
    with_a_modified_parameter(simulation)
    assert simulation.check_macro_cache(VARIABLE, "2022") is False


def test_a_listed_parameter_the_tree_lacks_raises():
    simulation = cacheable_simulation(dependencies=("taxes.missing",))
    with pytest.raises(
        ValueError,
        match=r"^Could not find the parameter taxes\.missing \(failed at missing\)\.$",
    ):
        simulation.check_macro_cache(VARIABLE, "2022")


def test_an_unknown_variable_raises_once_every_dataset_check_passes():
    simulation = cacheable_simulation()
    with pytest.raises(AttributeError, match="exhaustive_parameter_dependencies"):
        simulation.check_macro_cache("no_such_variable", "2022")
    not_over_the_dataset(simulation)
    assert simulation.check_macro_cache("no_such_variable", "2022") is False
