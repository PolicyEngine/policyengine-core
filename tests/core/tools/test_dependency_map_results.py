"""Results of ``iter_output_variables``, recorded before it was split.

The dependency map reads a YAML test's ``output`` block as core's YAML runner
does; these tests record each form of the block it reads.
"""

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.tools.dependency_map import iter_output_variables

OUTPUT = {
    "income_tax": 10,
    "salary": {"2022-01": 1, "2022-02": {"nested": 2}},
    "person": {"age": 3, "rent": {"2022": 4}},
    "household": 5,
    "persons": {"a": {"salary": 6}, "b": 7, "c": {"age": {"2022-03": 8}}},
    "households": [9],
    "no_such_variable": 11,
}


def test_each_form_of_an_output_block_is_read_with_a_system():
    system = CountryTaxBenefitSystem()
    assert list(iter_output_variables(OUTPUT, system)) == [
        ("income_tax", None),
        ("salary", "2022-01"),
        ("salary", "nested"),
        ("age", None),
        ("rent", "2022"),
        ("salary", None),
        ("age", "2022-03"),
    ]


def test_without_a_system_every_key_is_a_variable():
    assert list(iter_output_variables(OUTPUT)) == [
        ("income_tax", None),
        ("salary", "2022-01"),
        ("salary", "nested"),
        ("person", "age"),
        ("person", "2022"),
        ("household", None),
        ("persons", "salary"),
        ("persons", "b"),
        ("persons", "2022-03"),
        ("households", None),
        ("no_such_variable", None),
    ]


def test_an_entity_key_with_a_value_that_is_not_a_mapping_is_skipped():
    system = CountryTaxBenefitSystem()
    output = {"person": [1], "persons": "text", "households": {"h": [2]}}
    assert list(iter_output_variables(output, system)) == []


def test_an_empty_entity_block_reads_nothing():
    system = CountryTaxBenefitSystem()
    output = {"person": {}, "households": {}, "persons": {"a": {}}}
    assert list(iter_output_variables(output, system)) == []


@pytest.mark.parametrize("output", [None, 3, "income_tax", ["income_tax"]])
def test_an_output_that_is_not_a_mapping_reads_nothing(output):
    system = CountryTaxBenefitSystem()
    assert list(iter_output_variables(output, system)) == []
    assert list(iter_output_variables(output)) == []


def test_the_output_is_read_lazily():
    system = CountryTaxBenefitSystem()
    variables = iter_output_variables({"income_tax": 1, "salary": 2}, system)
    assert next(variables) == ("income_tax", None)
    assert list(variables) == [("salary", None)]
