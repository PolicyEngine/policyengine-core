from typing import TYPE_CHECKING, cast
from unittest import mock

import numpy as np
import pytest

from policyengine_core.entities import GroupEntity, build_entity
from policyengine_core.populations import GroupPopulation
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.taxscales import MarginalRateTaxScale

if TYPE_CHECKING:
    from collections.abc import Callable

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
assert isinstance(HOUSEHOLD, GroupEntity)
PARENT = next(role for role in HOUSEHOLD.roles if role.key == "parent")


def _build_households(person_ids, households):
    simulation = SimulationBuilder().build_from_entities(
        TaxBenefitSystem([PERSON, HOUSEHOLD]),
        {
            "persons": {person_id: {} for person_id in person_ids},
            "households": households,
        },
    )
    population = simulation.populations["household"]
    assert isinstance(population, GroupPopulation)
    return population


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
    reduction = getattr(households, operation)

    # Compare Python scalars so NumPy's promotion rules cannot mask rounding.
    assert reduction(values).tolist() == [exact, 2]
    assert reduction(values, PARENT).tolist() == [exact, empty]


@pytest.mark.parametrize(("first", "second"), [(2**53, 1), (2**63 - 1, 2)])
def test_integer_sum_preserves_large_totals(first, second):
    households = _build_households(["p", "q"], {"h": {"parents": ["p", "q"]}})
    values = np.array([first, second], dtype=np.int64)

    assert np.asarray(households.sum(values)).tolist() == [first + second]
    assert np.asarray(households.sum(values, PARENT)).tolist() == [first + second]


@pytest.mark.parametrize("exact", [2**53 + 2, 2**53 + 1])
@pytest.mark.parametrize("inner", ["sum", "min", "max"])
@pytest.mark.parametrize("outer", ["sum", "min", "max"])
def test_projected_integer_reductions_compose(exact, inner, outer):
    households = _build_households(["p"], {"h": {"parents": ["p"]}})
    values = np.array([exact], dtype=np.int64)

    projected = getattr(households.members.household, inner)(values)
    reduced = getattr(households, outer)(projected)

    assert reduced.tolist() == [exact]
    assert reduced.dtype == np.dtype(np.int64)
    assert projected.dtype == np.dtype(np.int64)


def test_map_result_through_person_shares():
    tax_unit = build_entity(
        "tax_unit",
        "tax_units",
        "Tax unit",
        roles=[{"key": "member", "plural": "members"}],
    )
    simulation = SimulationBuilder().build_from_entities(
        TaxBenefitSystem([PERSON, HOUSEHOLD, tax_unit]),
        {
            "persons": {"p": {}, "q": {}},
            "households": {"h": {"parents": ["p", "q"]}},
            "tax_units": {"t": {"members": ["p", "q"]}},
        },
    )
    values = np.array([2**53, 0], dtype=np.int64)

    aggregated = simulation.map_result(values, "person", "tax_unit")
    assert aggregated is not None
    assert np.asarray(aggregated).tolist() == [2**53]
    remapped = simulation.map_result(aggregated, "tax_unit", "household")
    assert np.asarray(remapped).tolist() == [2**53]


@pytest.mark.parametrize(
    ("exact", "threshold", "decimals", "expected"),
    [
        (2**53 + 2, 0, 0, 2**52 + 1),
        (2**53 + 1, 0, 0, 2**52),
        (2**53 + 1, 2, 0, 2**52),
        (2**53 + 1, 2, 1, 2**52 - 0.5),
        (2**53 + 1, 2, None, 2**52 - 0.5),
    ],
)
def test_marginal_rate_scale_on_integer_sums(exact, threshold, decimals, expected):
    households = _build_households(["p"], {"h": {"parents": ["p"]}})
    scale = MarginalRateTaxScale()
    scale.add_bracket(threshold, 0.5)
    calc = cast("Callable[[np.ndarray, float, int | None], np.ndarray]", scale.calc)

    base = np.asarray(households.sum(np.array([exact], dtype=np.int64)))
    result = calc(base, 1.0, decimals)

    assert base.tolist() == [exact]
    assert result.tolist() == [expected]
    assert result.dtype == np.dtype(np.float64)


def test_rounded_marginal_rate_scale_accepts_boxed_extrema():
    households = _build_households(
        ["p", "c"],
        {"h": {"parents": ["p"]}, "other": {"children": ["c"]}},
    )
    scale = MarginalRateTaxScale()
    scale.add_bracket(2, 0.5)
    calc = cast("Callable[[np.ndarray, float, int | None], np.ndarray]", scale.calc)
    values = np.array([2**53 + 1, 1], dtype=np.int64)
    base = np.asarray(households.min(values, PARENT))

    assert base.tolist() == [2**53 + 1, np.inf]
    assert base.dtype == np.dtype(object)
    assert calc(base, 1.0, 1).tolist() == [2**52 - 0.5, np.inf]


def test_native_integer_sum_uses_only_weighted_bincount():
    households = _build_households(
        ["p", "q", "r"],
        {"h": {"parents": ["p"]}, "other": {"parents": ["q", "r"]}},
    )
    values = np.array([2**52, 1, 1], dtype=np.int64)

    with mock.patch.object(np, "bincount", wraps=np.bincount) as bincount:
        result = np.asarray(households.sum(values))

    assert result.tolist() == [2**52, 2]
    assert result.dtype == np.dtype(np.float64)
    bincount.assert_called_once()


def test_integer_sum_at_float64_boundary_in_separate_groups():
    households = _build_households(
        ["p", "q", "r"],
        {"h": {"parents": ["p"]}, "other": {"parents": ["q", "r"]}},
    )
    values = np.array([2**53, 1, 1], dtype=np.int64)

    result = np.asarray(households.sum(values))

    assert result.tolist() == [2**53, 2]
    assert result.dtype == np.dtype(np.float64)


def test_integer_reductions_with_cancellation_subroles_and_empty_groups():
    households = _build_households(
        ["a", "b", "c", "d", "e"],
        {
            "h0": {"parents": ["b", "d"], "children": ["e"]},
            "h1": {},
            "h2": {"parents": ["c"], "children": ["a"]},
            "h3": {},
        },
    )
    values = np.array([2**53 + 1, 2**53, -(2**63), 1, -(2**53)], dtype=np.int64)

    assert np.asarray(households.sum(values)).tolist() == [
        1,
        0,
        -(2**63) + 2**53 + 1,
        0,
    ]
    assert np.asarray(households.sum(values, PARENT)).tolist() == [
        2**53 + 1,
        0,
        -(2**63),
        0,
    ]
    assert np.asarray(households.max(values, PARENT)).tolist() == [
        2**53,
        -np.inf,
        -(2**63),
        -np.inf,
    ]
    assert np.asarray(households.min(values, PARENT)).tolist() == [
        1,
        np.inf,
        -(2**63),
        np.inf,
    ]
    second_parent = households.get_role("second_parent")
    for operation, empty in [("sum", 0), ("max", -np.inf), ("min", np.inf)]:
        result = getattr(households, operation)(values, second_parent)
        assert result.tolist() == [1, empty, empty, empty]
        assert result.dtype == np.dtype(np.float64)


@pytest.mark.parametrize(("operation", "empty"), [("max", -np.inf), ("min", np.inf)])
def test_projected_integer_extrema_with_infinity_sentinels(operation, empty):
    households = _build_households(
        ["p", "q", "r"],
        {"h": {"parents": ["p"], "children": ["q"]}, "other": {"children": ["r"]}},
    )
    exact = 2**53 + 1
    values = np.array([exact, 1, 2], dtype=np.int64)

    projected = getattr(households.members.household, operation)(values, PARENT)
    assert projected.tolist() == [exact, exact, empty]
    assert projected.dtype == np.dtype(object)
    assert np.asarray(households.sum(projected)).tolist() == [2 * exact, empty]
    assert getattr(households, operation)(projected).tolist() == [exact, empty]


def test_signed_sum_below_native_minimum():
    households = _build_households(["p", "q"], {"h": {"parents": ["p", "q"]}})
    values = np.array([-(2**63), -1], dtype=np.int64)

    result = np.asarray(households.sum(values))

    assert result.tolist() == [-(2**63) - 1]
    assert result.dtype == np.dtype(object)


def test_unsigned_extrema_and_projected_sum_above_native_maximum():
    households = _build_households(["p", "q"], {"h": {"parents": ["p", "q"]}})
    smaller, larger = 2**64 - 2, 2**64 - 1
    values = np.array([smaller, larger], dtype=np.uint64)

    minimum = np.asarray(households.min(values))
    maximum = np.asarray(households.max(values))
    total = np.asarray(households.sum(values))
    assert minimum.tolist() == [smaller]
    assert minimum.dtype == np.dtype(np.uint64)
    assert maximum.tolist() == [larger]
    assert maximum.dtype == np.dtype(np.uint64)
    assert total.tolist() == [smaller + larger]
    assert total.dtype == np.dtype(object)

    projected = households.project(total)
    assert np.asarray(households.sum(projected)).tolist() == [2 * (smaller + larger)]
    assert np.asarray(households.min(projected)).tolist() == [smaller + larger]
    assert np.asarray(households.max(projected)).tolist() == [smaller + larger]


def test_boxed_signed_and_unsigned_integers_keep_a_common_exact_dtype():
    households = _build_households(
        ["p", "q"], {"h": {"parents": ["p"]}, "other": {"parents": ["q"]}}
    )
    largest = 2**64 - 1
    values = np.array([np.int64(-1), np.uint64(largest)], dtype=object)

    for operation in ("sum", "min", "max"):
        result = getattr(households, operation)(values)
        assert result.tolist() == [-1, largest]
        assert result.dtype == np.dtype(object)


@pytest.mark.parametrize(
    ("operation", "empty"), [("sum", 0), ("min", np.inf), ("max", -np.inf)]
)
def test_float_nan_and_unmatched_roles(operation, empty):
    households = _build_households(
        ["c", "p"], {"h": {"parents": ["p"], "children": ["c"]}}
    )
    values = np.array([np.nan, 7.0], dtype=np.float64)
    reduction = getattr(households, operation)

    np.testing.assert_array_equal(reduction(values), [np.nan])
    assert reduction(values, households.get_role("first_parent")).tolist() == [7.0]
    assert reduction(values, households.get_role("second_parent")).tolist() == [empty]


def test_masked_integer_reductions_use_backing_values():
    households = _build_households(["p", "q"], {"h": {"parents": ["p", "q"]}})
    values = np.ma.array([2**53 + 1, 1], mask=[True, False], dtype=np.int64)

    total = np.asarray(households.sum(values))
    assert total.tolist() == [2**53 + 2]
    assert total.dtype == np.dtype(np.int64)
    assert np.asarray(households.min(values)).tolist() == [1]
    assert np.asarray(households.max(values)).tolist() == [2**53 + 1]
