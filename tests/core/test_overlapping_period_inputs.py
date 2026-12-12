from fractions import Fraction
from math import fsum

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.holders.helpers import get_stored_input
from policyengine_core.simulations import (
    Simulation,
    SimulationBuilder,
    period_input_allocation,
)
from policyengine_core.variables import Variable


def build_households(tax_benefit_system, inputs, variable="rent"):
    return SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {person: {} for person in inputs},
            "households": {
                person: {"parents": [person], variable: dict(values)}
                for person, values in inputs.items()
            },
        },
    )


def as_period(value: str | periods.Period) -> periods.Period:
    period = periods.period(value)
    assert period is not None
    return period


def calculated_values(
    simulation: Simulation, variable: str, when: str | periods.Period
) -> np.ndarray:
    return np.asarray(simulation.calculate(variable, as_period(when)))


def rent_total(simulation, span, household=0):
    return fsum(
        calculated_values(simulation, "rent", month)[household]
        for month in as_period(span).get_subperiods(periods.MONTH)
    )


def stored_amount(simulation, variable, month, household=0):
    holder = simulation.get_holder(variable)
    values = get_stored_input(holder, as_period(month), "default")
    assert isinstance(values, np.ndarray)
    return values[household].item()


def stored_total(simulation, variable, months, household=0):
    return sum(
        Fraction(stored_amount(simulation, variable, month, household))
        for month in months
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_yearly_totals_for_monthly_rent(tax_benefit_system, reverse):
    inputs = [("year:2022:2", 48), ("year:2022:10", 144)]
    if reverse:
        inputs.reverse()
    simulation = build_households(tax_benefit_system, {"A": inputs})

    assert calculated_values(simulation, "rent", "2022-01").item() == 2
    assert calculated_values(simulation, "rent", "2024-01").item() == 1
    for span, amount in inputs:
        assert rent_total(simulation, span) == pytest.approx(amount)


def test_joint_allocation_conserves_three_overlapping_totals(tax_benefit_system):
    inputs = [
        ("year:2022:2", 24),
        ("year:2022:10", 120),
        ("year:2024:9", 216),
    ]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    for span, amount in inputs:
        assert rent_total(simulation, span) == pytest.approx(amount)


def test_households_allocate_their_own_totals(tax_benefit_system):
    inputs_a = [("year:2022:2", 48), ("year:2022:10", 144)]
    inputs_b = [("year:2022:10", 120)]
    both = build_households(tax_benefit_system, {"A": inputs_a, "B": inputs_b})
    solo = build_households(tax_benefit_system, {"B": inputs_b})

    np.testing.assert_array_equal(calculated_values(both, "rent", "2022-01"), [2, 1])
    np.testing.assert_array_equal(calculated_values(both, "rent", "2024-01"), [1, 1])
    for month in as_period("year:2022:10").get_subperiods(periods.MONTH):
        assert (
            calculated_values(both, "rent", month)[1]
            == calculated_values(solo, "rent", month).item()
        )
    for span, amount in inputs_a:
        assert rent_total(both, span) == pytest.approx(amount)
    assert rent_total(both, "year:2022:10", household=1) == pytest.approx(120)


def test_explicit_zero_and_omitted_month_are_distinct(tax_benefit_system):
    simulation = build_households(
        tax_benefit_system,
        {"A": [("2022-01", 0), ("2022", 120)], "B": [("2022", 120)]},
    )

    np.testing.assert_array_equal(
        calculated_values(simulation, "rent", "2022-01"), [0, 10]
    )
    assert rent_total(simulation, "2022") == pytest.approx(120)
    assert rent_total(simulation, "2022", household=1) == pytest.approx(120)


def test_exact_uniform_split_revisits_year_boundaries(tax_benefit_system, monkeypatch):
    def unexpected_approximation(*args):
        pytest.fail("An exact uniform split is available for both years")

    monkeypatch.setattr(
        period_input_allocation, "_balanced_offsets", unexpected_approximation
    )
    inputs = [
        ("2022", 11),
        ("2023", 11),
        ("year:2022:2", 22),
        ("2022-03", 0),
        ("2023-03", 0),
    ]
    simulation = build_households(tax_benefit_system, {"A": inputs})
    months = as_period("year:2022:2").get_subperiods(periods.MONTH)
    expected_year = [1, 1, 0, *([1] * 9)]
    stored = [stored_amount(simulation, "rent", month) for month in months]
    assert stored == expected_year * 2


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stock", [False, True], ids=["flow", "stock"])
def test_overlapping_month_spans_for_yearly_housing_tax(
    tax_benefit_system, monkeypatch, reverse, stock
):
    inputs = [("month:2022-01:18", 12), ("month:2022-01:6", 4)]
    if reverse:
        inputs.reverse()
    if stock:
        monkeypatch.setattr(
            tax_benefit_system.get_variable("housing_tax"),
            "set_input",
            set_input_dispatch_by_period,
        )
    simulation = build_households(tax_benefit_system, {"A": inputs}, "housing_tax")

    assert [
        calculated_values(simulation, "housing_tax", year).item()
        for year in ("2022", "2023")
    ] == ([12, 12] if stock else [4, 8])


def test_crossing_rent_totals_are_independent_of_input_order(tax_benefit_system):
    inputs = [("year:2022:2", 48), ("year:2023:2", 96)]
    forward = build_households(tax_benefit_system, {"A": inputs})
    backward = build_households(tax_benefit_system, {"A": reversed(inputs)})

    for month in as_period("year:2022:3").get_subperiods(periods.MONTH):
        np.testing.assert_array_equal(
            calculated_values(forward, "rent", month),
            calculated_values(backward, "rent", month),
        )
    for span, amount in inputs:
        assert rent_total(forward, span) == pytest.approx(amount)


def test_inconsistent_totals_raise(tax_benefit_system):
    inputs = [("2022", 12), ("2023", 12), ("year:2022:2", 25)]

    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*rent"):
        build_households(tax_benefit_system, {"A": inputs})


def test_one_float32_step_between_supplied_totals_is_inconsistent(tax_benefit_system):
    year = as_period("2022")
    months = year.get_subperiods(periods.MONTH)
    inputs = [(month, float(index == 0)) for index, month in enumerate(months)]
    inputs.append((year, 1 + 2**-23))

    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*rent"):
        build_households(tax_benefit_system, {"A": inputs})


def test_joint_allocation_keeps_small_explicit_totals(tax_benefit_system):
    inputs = [
        ("2022-01", 2**60),
        ("2022-02", 1),
        ("2022-03", -(2**60)),
        ("2022", 1),
    ]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    for month, amount in inputs[:3]:
        assert calculated_values(simulation, "rent", month).item() == amount
    assert rent_total(simulation, "2022") == 1


@pytest.mark.parametrize(
    "explicit_months",
    [
        [2**60, 0, 0, 0],
        [2**100, 2**-149, 0, 0],
        [-2],
    ],
    ids=["wide-cancellation", "subnormal-cancellation", "rounded-equal-shares"],
)
def test_joint_float_allocation_conserves_the_stored_values(
    tax_benefit_system, explicit_months
):
    months = as_period("2022").get_subperiods(periods.MONTH)
    inputs = list(zip(months, explicit_months, strict=False))
    simulation = build_households(tax_benefit_system, {"A": [*inputs, ("2022", 1)]})

    for month, amount in inputs:
        assert stored_amount(simulation, "rent", month) == amount
    assert stored_total(simulation, "rent", months) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_crossing_float_totals_can_require_a_nonzero_shared_month(
    tax_benefit_system, reverse
):
    large = 2**60
    inputs = [("2022-01", large), ("day:2022-01-01:90", 1), ("day:2022-03-01:61", 1)]
    if reverse:
        inputs.reverse()
    simulation = build_households(tax_benefit_system, {"A": inputs})

    # With March at zero, February would have to be the unrepresentable 1 - large.
    # January through April can instead be [large, -large, 1, 0].
    assert stored_amount(simulation, "rent", "2022-01") == large
    assert stored_amount(simulation, "rent", "2022-03") != 0
    assert stored_total(simulation, "rent", ("2022-01", "2022-02", "2022-03")) == 1
    assert stored_total(simulation, "rent", ("2022-03", "2022-04")) == 1


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        (
            "housing_tax",
            ("month:2022-01:18", "month:2023-01:18"),
            ("2022", "2023", "2024"),
        ),
        (
            "rent",
            ("day:2022-01-01:59", "day:2022-02-01:59"),
            ("2022-01", "2022-02", "2022-03"),
        ),
    ],
    ids=["yearly", "monthly"],
)
def test_crossing_float_totals_do_not_search_each_float32_step(
    tax_benefit_system, monkeypatch, reverse, case
):
    variable, spans, buckets = case
    bounded_offsets = period_input_allocation._bounded_offsets
    search_nodes = 0

    def count_search_node(changes, bounds, offsets):
        nonlocal search_nodes
        search_nodes += 1
        assert search_nodes <= 32
        return bounded_offsets(changes, bounds, offsets)

    monkeypatch.setattr(period_input_allocation, "_bounded_offsets", count_search_node)
    tiny = 2**-25
    inputs = [(spans[0], 1), (spans[1], tiny)]
    if reverse:
        inputs.reverse()
    simulation = build_households(tax_benefit_system, {"A": inputs}, variable)

    assert stored_total(simulation, variable, buckets[:2]) == 1
    assert stored_total(simulation, variable, buckets[1:]) == Fraction(tiny)


@pytest.mark.parametrize(
    ("first_months", "annual"),
    [
        ([-(2**-24), -(2**-100)], 1),
        ([float(np.finfo(np.float32).max)], -np.finfo(np.float32).max),
    ],
    ids=["between-float32-values", "outside-float32-range"],
)
def test_forced_float_remainder_must_be_representable(
    tax_benefit_system, first_months, annual
):
    months = as_period("2022").get_subperiods(periods.MONTH)
    fixed = first_months + [0] * (11 - len(first_months))
    inputs = list(zip(months[:-1], fixed, strict=True))

    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*rent"):
        build_households(tax_benefit_system, {"A": [*inputs, ("2022", annual)]})


def test_crossing_totals_can_have_no_representable_float_assignment(tax_benefit_system):
    limit = float(np.finfo(np.float32).max)
    inputs = [
        ("day:2022-01-01:59", limit),
        ("day:2022-02-01:59", 1),
        ("day:2022-03-01:61", limit),
    ]

    # February and March must be nonnegative or January or April would exceed
    # the limit. Neither of them can absorb any of the 1: the corresponding
    # January or April amount would fall between consecutive float32 values.
    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*rent"):
        build_households(tax_benefit_system, {"A": inputs})


def test_two_free_months_can_require_opposite_signs(tax_benefit_system):
    months = as_period("2022").get_subperiods(periods.MONTH)
    fixed = [2**60] + [0] * 9
    inputs = list(zip(months[:-2], fixed, strict=True))
    tiny = 2**-149
    simulation = build_households(tax_benefit_system, {"A": [*inputs, ("2022", tiny)]})

    # The residual is tiny - 2**60, which is attainable as two opposite-signed
    # terms but cannot be obtained by rounding two nearly equal shares.
    november, december = (
        stored_amount(simulation, "rent", month) for month in months[-2:]
    )
    assert min(november, december) < 0 < max(november, december)
    assert stored_total(simulation, "rent", months) == Fraction(tiny)


def test_two_free_months_cannot_always_hold_an_exact_residual(tax_benefit_system):
    months = as_period("2022").get_subperiods(periods.MONTH)
    fixed = [-(2**-50), -(2**-100)] + [0] * 8
    inputs = list(zip(months[:-2], fixed, strict=True))

    # The residual 1 + 2**-50 + 2**-100 requires one term of magnitude at
    # least 1/2, a multiple of 2**-24. The other term must then encode both
    # small bits, which are farther apart than a float32 significand permits.
    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*rent"):
        build_households(tax_benefit_system, {"A": [*inputs, ("2022", 1)]})


def test_crossing_totals_avoid_rounding_away_a_small_total(tax_benefit_system):
    inputs = [("year:2022:2", 1e8), ("year:2023:2", 0.01)]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    for span, amount in inputs:
        months = as_period(span).get_subperiods(periods.MONTH)
        assert stored_total(simulation, "rent", months) == Fraction(
            np.float32(amount).item()
        )


@pytest.fixture
def integer_rent_system(isolated_tax_benefit_system):
    class IntegerRent(Variable):
        value_type = int
        entity = isolated_tax_benefit_system.get_variable("rent").entity
        definition_period = periods.MONTH
        label = "Integer rent"
        set_input = set_input_divide_by_period

    isolated_tax_benefit_system.add_variable(IntegerRent)
    return isolated_tax_benefit_system


def test_joint_allocation_preserves_integer_totals(integer_rent_system):
    inputs = [("2022-01", 1), ("2022", 29)]
    simulation = build_households(
        integer_rent_system,
        {"A": inputs, "B": [("2022", 29)]},
        variable="IntegerRent",
    )
    months = as_period("2022").get_subperiods(periods.MONTH)
    values = [stored_amount(simulation, "IntegerRent", month) for month in months]
    assert values[0] == 1
    assert max(values[1:]) - min(values[1:]) == 1
    assert sum(values) == 29
    assert stored_total(simulation, "IntegerRent", months, household=1) == 29


@pytest.mark.parametrize(
    ("annual_amount", "expected"),
    [(29, [3] * 5 + [2] * 7), (-29, [-2] * 7 + [-3] * 5)],
)
def test_incremental_divide_preserves_partial_integer_totals(
    integer_rent_system, annual_amount, expected
):
    simulation = build_households(
        integer_rent_system,
        {"A": [("2022-01", 1), ("2022", 29)], "B": []},
        variable="IntegerRent",
    )
    year = as_period("2022")
    months = year.get_subperiods(periods.MONTH)
    original = [stored_amount(simulation, "IntegerRent", month) for month in months]

    with pytest.raises(ValueError, match=r"Inconsistent input: variable IntegerRent"):
        simulation.set_input("IntegerRent", year, [30, annual_amount])
    holder = simulation.get_holder("IntegerRent")
    for month, value in zip(months, original, strict=True):
        stored = get_stored_input(holder, month, "default")
        assert isinstance(stored, np.ma.MaskedArray)
        np.testing.assert_array_equal(np.ma.getmaskarray(stored), [False, True])
        assert stored_amount(simulation, "IntegerRent", month) == value

    simulation.set_input("IntegerRent", year, [29, annual_amount])
    for month, a, b in zip(months, original, expected, strict=True):
        np.testing.assert_array_equal(holder.get_array(month), [a, b])
    assert stored_total(simulation, "IntegerRent", months) == 29
    assert stored_total(simulation, "IntegerRent", months, household=1) == annual_amount


def test_incremental_partial_integer_remainder_must_fit_storage(integer_rent_system):
    year = as_period("2022")
    months = year.get_subperiods(periods.MONTH)
    simulation = build_households(
        integer_rent_system,
        {
            "A": [("2022-01", 1), ("2022", 29)],
            "B": list(zip(months[:-1], [-1] + [0] * 10, strict=True)),
        },
        variable="IntegerRent",
    )
    holder = simulation.get_holder("IntegerRent")
    before = holder.get_array(months[-1])
    assert isinstance(before, np.ma.MaskedArray)
    with pytest.raises(ValueError, match="cannot store the remaining amounts"):
        simulation.set_input("IntegerRent", year, [29, np.iinfo(np.int32).max])
    assert holder.get_array(months[-1]) is before
    np.testing.assert_array_equal(np.ma.getmaskarray(before), [False, True])


def test_crossing_integer_totals_respect_storage_bounds(integer_rent_system):
    limits = np.iinfo(np.int32)
    inputs = [("day:2022-01-01:59", 0), ("day:2022-02-01:89", limits.min)]
    inputs.append(("2022-04", limits.max - 2))
    simulation = build_households(
        integer_rent_system, {"A": inputs}, variable="IntegerRent"
    )

    january, february, march, april = [
        stored_amount(simulation, "IntegerRent", f"2022-0{month}")
        for month in range(1, 5)
    ]
    assert january + february == 0
    assert february + march + april == limits.min
    assert april == limits.max - 2


def test_forced_integer_remainder_must_fit_storage(integer_rent_system):
    year = as_period("2022")
    months = year.get_subperiods(periods.MONTH)
    inputs = list(zip(months[:-1], [-1] + [0] * 10, strict=True))
    inputs.append((year, np.iinfo(np.int32).max))

    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*IntegerRent"):
        build_households(integer_rent_system, {"A": inputs}, variable="IntegerRent")


def test_automatic_households_do_not_receive_declared_inputs(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {person: {} for person in "ABCDE"},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022-01": 2, "2022": 24}},
                "B": {"parents": ["B"]},
            },
        },
    )

    np.testing.assert_array_equal(
        calculated_values(simulation, "rent", "2022-01"), [2, 0, 0, 0, 0]
    )


def test_axis_cells_pad_automatic_households_before_replication(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {person: {} for person in "ABCDE"},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022-01": 2, "2022": 24}},
                "B": {"parents": ["B"], "rent": {"2022": 36}},
            },
            "axes": [
                [
                    {
                        "name": "rent",
                        "period": "2022-01",
                        "index": 0,
                        "count": 2,
                        "min": 0,
                        "max": 20,
                    }
                ],
                [
                    {
                        "name": "rent",
                        "period": "2022-01",
                        "index": 1,
                        "count": 2,
                        "min": 5,
                        "max": 15,
                    }
                ],
            ],
        },
    )

    np.testing.assert_array_equal(
        calculated_values(simulation, "rent", "2022-01").reshape(4, 5),
        [[0, 5, 0, 0, 0], [20, 5, 0, 0, 0], [0, 15, 0, 0, 0], [20, 15, 0, 0, 0]],
    )
    months = as_period("2022").get_subperiods(periods.MONTH)
    for cell in range(4):
        assert stored_total(simulation, "rent", months, household=5 * cell) == 24
        assert stored_total(simulation, "rent", months, household=5 * cell + 1) == 36


def test_joint_allocation_preserves_explicit_negative_zero(tax_benefit_system):
    inputs = [("2022-01", -0.0), ("2022", 12)]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    assert np.signbit(stored_amount(simulation, "rent", "2022-01"))


@pytest.mark.parametrize("annual", [float("inf"), -float("inf")])
def test_joint_allocation_preserves_the_legacy_infinite_remainder(
    tax_benefit_system, annual
):
    inputs = [("2022-01", 1), ("2022", annual)]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    assert stored_amount(simulation, "rent", "2022-01") == 1
    for month in as_period("2022").get_subperiods(periods.MONTH)[1:]:
        assert stored_amount(simulation, "rent", month) == annual


def test_axis_inputs_apply_only_to_selected_entities(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022": 120}},
                "B": {"parents": ["B"], "rent": {"2022": 120}},
            },
            "axes": [
                [
                    {
                        "name": "rent",
                        "period": "2022-01",
                        "index": 0,
                        "count": 2,
                        "min": 0,
                        "max": 20,
                    }
                ]
            ],
        },
    )

    np.testing.assert_array_equal(
        calculated_values(simulation, "rent", "2022-01"), [0, 10, 20, 10]
    )
    for household in range(4):
        assert rent_total(simulation, "2022", household) == pytest.approx(120)


def test_single_rent_total_keeps_its_equal_shares(tax_benefit_system):
    simulation = build_households(tax_benefit_system, {"A": [("year:2022:2", 36)]})

    for month in as_period("year:2022:2").get_subperiods(periods.MONTH):
        assert calculated_values(simulation, "rent", month).item() == 1.5


def test_permuted_satisfiable_rent_totals_are_conserved(tax_benefit_system):
    hypothesis = pytest.importorskip("hypothesis")
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=25, deadline=None, database=None)
    @hypothesis.given(
        annual_amounts=st.tuples(*(st.integers(-300, 300),) * 3),
        order=st.permutations((0, 1, 2)),
    )
    def check(annual_amounts, order):
        first, middle, last = annual_amounts
        inputs = [
            ("year:2022:2", first + middle),
            ("year:2023:2", middle + last),
            ("year:2022:3", first + middle + last),
        ]
        original = build_households(tax_benefit_system, {"A": inputs})
        permuted = build_households(
            tax_benefit_system, {"A": [inputs[i] for i in order]}
        )

        for month in as_period("year:2022:3").get_subperiods(periods.MONTH):
            np.testing.assert_array_equal(
                calculated_values(original, "rent", month),
                calculated_values(permuted, "rent", month),
            )
        for span, amount in inputs:
            months = as_period(span).get_subperiods(periods.MONTH)
            assert stored_total(original, "rent", months) == amount

    check()
