from unittest.mock import PropertyMock

import pytest

from policyengine_core.country_template.reforms.add_new_tax import has_car
from policyengine_core.country_template.variables.housing import (
    housing_occupancy_status,
)
from policyengine_core.variables import Variable


def test_parameter_homogenization():
    import numpy as np

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "value_by_country_and_region": {
                "ENGLAND": {
                    "NORTH_EAST": {
                        1: {
                            "2021-01-01": 1,
                        }
                    }
                },
                "metadata": {
                    "breakdown": ["country", "region", "range(1, 4)"],
                },
            }
        }
    )

    from policyengine_core.entities import Entity
    from policyengine_core.model_api import ETERNITY, Enum, Variable

    person_entity = Entity("person", "people", "Person", "A person")

    class Country(Enum):
        ENGLAND = "England"
        SCOTLAND = "Scotland"
        WALES = "Wales"
        NORTHERN_IRELAND = "Northern Ireland"

    class country(Variable):
        value_type = Enum
        entity = person_entity
        definition_period = ETERNITY
        possible_values = Country
        default_value = Country.ENGLAND
        label = "country"

    class Region(Enum):
        NORTH_EAST = "North East"
        NORTH_WEST = "North West"
        SOUTH_EAST = "South East"
        SOUTH_WEST = "South West"
        LONDON = "London"
        EAST_OF_ENGLAND = "East of England"
        WALES = "Wales"
        SCOTLAND = "Scotland"
        WEST_MIDLANDS = "West Midlands"
        NORTHERN_IRELAND = "Northern Ireland"
        EAST_MIDLANDS = "East Midlands"
        YORKSHIRE = "Yorkshire and The Humber"

    class region(Variable):
        value_type = Enum
        entity = person_entity
        definition_period = ETERNITY
        possible_values = Region
        default_value = Region.NORTH_EAST
        label = "region"

    class family_size(Variable):
        value_type = int
        entity = person_entity
        definition_period = ETERNITY
        label = "family size"

    from policyengine_core.parameters import homogenize_parameter_structures
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    system = TaxBenefitSystem([person_entity])
    system.add_variables(country, region, family_size)
    system.parameters = root

    system.parameters = homogenize_parameter_structures(
        system.parameters, system.variables, default_value=0
    )

    countries = np.array(["ENGLAND", "ENGLAND", "SCOTLAND"])
    regions = np.array(["NORTH_EAST", "LONDON", "SCOTLAND"])
    family_sizes = np.array([1, 2, 3])

    assert (
        system.parameters("2021-01-01").value_by_country_and_region[countries][regions][
            family_sizes
        ]
        == [1, 0, 0]
    ).all()


def test_breakdown_mismatch_raises_error():
    """Extra parameter keys not in the breakdown enum should raise ValueError."""
    from policyengine_core.entities import Entity
    from policyengine_core.model_api import ETERNITY, Enum, Variable
    from policyengine_core.parameters import (
        ParameterNode,
        homogenize_parameter_structures,
    )
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    person_entity = Entity("person", "people", "Person", "A person")

    class Color(Enum):
        RED = "Red"
        BLUE = "Blue"

    class color(Variable):
        value_type = Enum
        entity = person_entity
        definition_period = ETERNITY
        possible_values = Color
        default_value = Color.RED
        label = "color"

    # "GREEN" is not in the Color enum — should raise ValueError
    root = ParameterNode(
        data={
            "value_by_color": {
                "RED": {"2021-01-01": 1},
                "GREEN": {"2021-01-01": 2},
                "metadata": {
                    "breakdown": ["color"],
                },
            }
        }
    )

    system = TaxBenefitSystem([person_entity])
    system.add_variables(color)
    system.parameters = root

    with pytest.raises(ValueError, match="GREEN"):
        homogenize_parameter_structures(
            system.parameters, system.variables, default_value=0
        )


def test_breakdown_partial_coverage_is_ok():
    """Missing enum values in parameter YAML should NOT raise an error."""
    from policyengine_core.entities import Entity
    from policyengine_core.model_api import ETERNITY, Enum, Variable
    from policyengine_core.parameters import (
        ParameterNode,
        homogenize_parameter_structures,
    )
    from policyengine_core.periods import Instant
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    person_entity = Entity("person", "people", "Person", "A person")

    class Color(Enum):
        RED = "Red"
        BLUE = "Blue"
        GREEN = "Green"

    class color(Variable):
        value_type = Enum
        entity = person_entity
        definition_period = ETERNITY
        possible_values = Color
        default_value = Color.RED
        label = "color"

    # Only RED is present — BLUE and GREEN are missing but that's fine
    root = ParameterNode(
        data={
            "value_by_color": {
                "RED": {"2021-01-01": 1},
                "metadata": {
                    "breakdown": ["color"],
                },
            }
        }
    )

    system = TaxBenefitSystem([person_entity])
    system.add_variables(color)
    system.parameters = root

    # Partial coverage is allowed: the missing values get the default.
    parameters = homogenize_parameter_structures(
        system.parameters, system.variables, default_value=0
    )

    instant = Instant((2021, 1, 1))
    assert {
        name: parameters.get_child(f"value_by_color.{name}")(instant)
        for name in ("RED", "BLUE", "GREEN")
    } == {"RED": 1, "BLUE": 0, "GREEN": 0}


@pytest.mark.parametrize("variable_class", [has_car, housing_occupancy_status])
def test_breakdown_reads_variable_type_once(
    variable_class: type[Variable], monkeypatch: pytest.MonkeyPatch
) -> None:
    from policyengine_core.parameters import (
        ParameterNode,
        homogenize_parameter_structures,
    )

    variable = variable_class()
    root = ParameterNode(data={"amount": {"metadata": {"breakdown": [variable.name]}}})
    value_type = PropertyMock(return_value=variable.value_type)
    monkeypatch.setattr(variable_class, "value_type", value_type)

    homogenize_parameter_structures(root, {variable.name: variable})

    value_type.assert_called_once_with()


@pytest.mark.parametrize("kind", [int, float, str])
def test_breakdown_rejects_unsupported_variable_type(kind: type) -> None:
    from policyengine_core.entities import Entity
    from policyengine_core.model_api import ETERNITY, Variable
    from policyengine_core.parameters import (
        ParameterNode,
        homogenize_parameter_structures,
    )
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    person = Entity("person", "people", "Person", "A person")

    class HouseholdSize(Variable):
        value_type = kind
        entity = person
        definition_period = ETERNITY
        label = "Household size"

    system = TaxBenefitSystem([person])
    system.add_variables(HouseholdSize)
    system.parameters = ParameterNode(
        data={"value_by_size": {"metadata": {"breakdown": ["HouseholdSize"]}}}
    )

    with pytest.raises(
        ValueError, match=rf"value_by_size.*HouseholdSize.*{kind.__name__}"
    ):
        homogenize_parameter_structures(system.parameters, system.variables)


def test_bool_breakdown_adds_both_children() -> None:
    from policyengine_core.entities import Entity
    from policyengine_core.model_api import ETERNITY, Variable
    from policyengine_core.parameters import (
        ParameterNode,
        homogenize_parameter_structures,
    )
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    person = Entity("person", "people", "Person", "A person")

    class Eligible(Variable):
        value_type = bool
        entity = person
        definition_period = ETERNITY
        label = "Eligible"

    system = TaxBenefitSystem([person])
    system.add_variables(Eligible)
    system.parameters = ParameterNode(
        data={"value_by_eligibility": {"metadata": {"breakdown": ["Eligible"]}}}
    )

    homogenize_parameter_structures(system.parameters, system.variables)

    node = system.parameters.get_child("value_by_eligibility")
    assert set(node.children) == {"True", "False"}
