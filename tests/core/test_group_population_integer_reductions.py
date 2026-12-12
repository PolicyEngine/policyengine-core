import numpy as np
import pytest

from policyengine_core.entities import build_entity
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

PERSON = build_entity("person", "persons", "Person", is_person=True)
HOUSEHOLD = build_entity(
    "household",
    "households",
    "Household",
    roles=[
        {
            "key": "parent",
            "plural": "parents",
            "subroles": ["first_parent", "second_parent"],
        },
        {"key": "child", "plural": "children"},
    ],
)


def _build_households(person_ids, households):
    return (
        SimulationBuilder()
        .build_from_entities(
            TaxBenefitSystem([PERSON, HOUSEHOLD]),
            {"persons": dict.fromkeys(person_ids, {}), "households": households},
        )
        .household
    )


@pytest.mark.parametrize(
    ("dtype", "exact"),
    [(np.int64, 2**53 + 1), (np.int64, -(2**53 + 1)), (np.uint64, 2**64 - 1)],
)
@pytest.mark.parametrize(
    ("operation", "empty"), [("sum", 0), ("max", -np.inf), ("min", np.inf)]
)
def test_integer_reductions_preserve_large_values(dtype, exact, operation, empty):
    households = _build_households(
        ["p", "c"],
        {"h": {"parents": ["p"]}, "other": {"children": ["c"]}},
    )
    values = np.array([exact, 2], dtype=dtype)
    reduce = getattr(households, operation)

    # Compare Python scalars so NumPy's promotion rules cannot mask rounding.
    assert reduce(values).tolist() == [exact, 2]
    assert reduce(values, HOUSEHOLD.PARENT).tolist() == [exact, empty]


@pytest.mark.parametrize(("first", "second"), [(2**53, 1), (2**63 - 1, 2)])
def test_integer_sum_preserves_large_totals(first, second):
    households = _build_households(["p", "q"], {"h": {"parents": ["p", "q"]}})
    values = np.array([first, second], dtype=np.int64)

    assert households.sum(values).tolist() == [first + second]
    assert households.sum(values, HOUSEHOLD.PARENT).tolist() == [first + second]
