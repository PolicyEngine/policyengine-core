from collections.abc import Callable
from unittest.mock import MagicMock

import numpy
import pytest
from numpy.testing import assert_array_equal

from policyengine_core import commons, periods
from policyengine_core.commons import formulas
from policyengine_core.entities import build_entity
from policyengine_core.enums import Enum
from policyengine_core.parameters import ParameterNode
from policyengine_core.populations import ADD, DIVIDE, Population
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import QuantityType, Variable


def test_apply_thresholds_when_several_inputs():
    """Makes a choice for any given input."""
    input_ = numpy.array([4, 5, 6, 7, 8, 9, 10])
    thresholds = [5, 7, 9]
    choices = [10, 15, 20, 25]

    result = commons.apply_thresholds(input_, thresholds, choices)

    assert_array_equal(result, [10, 10, 15, 15, 20, 20, 25])


def test_apply_thresholds_when_too_many_thresholds():
    """Raises an AssertionError when thresholds > choices."""
    input_ = numpy.array([6])
    thresholds = [5, 7, 9, 11]
    choices = [10, 15, 20]

    with pytest.raises(AssertionError):
        assert commons.apply_thresholds(input_, thresholds, choices)


def test_apply_thresholds_when_too_many_choices():
    """Raises an AssertionError when thresholds < choices - 1."""
    input_ = numpy.array([6])
    thresholds = [5, 7]
    choices = [10, 15, 20, 25]

    with pytest.raises(AssertionError):
        assert commons.apply_thresholds(input_, thresholds, choices)


def test_concat_when_this_is_array_not_str():
    """Casts ``this`` to ``str`` when it is a numpy array other than string."""
    this = numpy.array([1, 2])
    that = numpy.array(["la", "o"])

    result = commons.concat(this, that)

    assert_array_equal(result, ["1la", "2o"])


def test_concat_when_that_is_array_not_str():
    """Casts ``that`` to ``str`` when it is a numpy array other than string."""
    this = numpy.array(["ho", "cha"])
    that = numpy.array([1, 2])

    result = commons.concat(this, that)

    assert_array_equal(result, ["ho1", "cha2"])


def test_concat_when_args_not_str_array_like():
    """Raises a TypeError when args are not a string array-like object."""
    this = (1, 2)
    that = (3, 4)

    with pytest.raises(TypeError):
        commons.concat(this, that)


def test_switch_when_values_are_empty():
    """Raises an AssertionError when the values are empty."""
    conditions = [1, 1, 1, 2]
    value_by_condition = {}

    with pytest.raises(AssertionError):
        assert commons.switch(conditions, value_by_condition)


def test_concat_tuple_inputs():
    with pytest.raises(TypeError, match="First argument must not be a tuple."):
        commons.concat(("a", "b"), numpy.array(["c", "d"]))

    with pytest.raises(TypeError, match="Second argument must not be a tuple."):
        commons.concat(numpy.array(["a", "b"]), ("c", "d"))


class _NoShapeDispatch(numpy.ndarray):
    def __array_function__(self, func, types, args, kwargs):
        if func is numpy.shape:
            return NotImplemented
        return super().__array_function__(func, types, args, kwargs)


@pytest.mark.parametrize("shape", [(2,), (2, 2), (0,), (2, 0, 3)])
def test_constant_threshold_schedule(shape):
    values = numpy.empty(shape, dtype=float)
    result = commons.apply_thresholds(values, [], [5])
    assert_array_equal(result, numpy.full(shape, 5), strict=True)


def test_threshold_schedule_respects_choice_shape():
    for scalar in (2, numpy.array(2)):
        result = commons.apply_thresholds(scalar, [], [5.0])
        assert isinstance(result, numpy.ndarray)
        assert_array_equal(result, numpy.array(5.0), strict=True)
    vector = numpy.array([10, 20, 30])
    for values in (numpy.array([1, 2]), numpy.array([[1], [2]])):
        assert_array_equal(
            commons.apply_thresholds(values, [], [vector]), vector, strict=True
        )
    masked = numpy.ma.array([1, 2], mask=[False, True])
    result = commons.apply_thresholds(masked, [], [5.0])
    assert type(result) is numpy.ndarray
    assert_array_equal(result, [5.0, 5.0], strict=True)


def test_threshold_fallback_preserves_first_match_and_subclass_support():
    values = numpy.array([4, 5, 8]).view(_NoShapeDispatch)
    assert_array_equal(
        commons.apply_thresholds(values, [5, 5], [10, 15, 20]), [10, 10, 20]
    )
    assert_array_equal(commons.apply_thresholds(values, [5], [10]), [10, 10, 0])
    with_nan = numpy.array([4, 5, 6, 7, 8, numpy.nan])
    assert_array_equal(
        commons.apply_thresholds(with_nan, [5, 7], [10, 15, 20]),
        [10, 10, 15, 15, 20, 20],
    )
    with pytest.raises(ValueError, match="empty"):
        commons.apply_thresholds(values, [], [])
    assert_array_equal(
        commons.apply_thresholds(values, [], [10]), [10, 10, 10], strict=True
    )


class _OneShotChoice:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __array__(self, dtype=None, copy=None):
        self.calls += 1
        return numpy.asarray([self.value], dtype=dtype)


def test_switch_converts_each_choice_once():
    conditions = numpy.array([1, 9])
    number = _OneShotChoice(7)
    text = _OneShotChoice("猫")
    assert_array_equal(commons.switch(conditions, {1: number}), [7, 0], strict=True)
    assert_array_equal(commons.switch(conditions, {1: text}), ["猫", "0"], strict=True)
    assert number.calls == text.calls == 1


def test_switch_broadcasts_unicode_choices():
    labels = numpy.array(["é", "猫"], dtype="U4")
    conditions = numpy.array([[1], [2], [9]])
    expected = numpy.array([["é", "猫"], ["B", "B"], ["0", "0"]], dtype="U4")
    assert_array_equal(
        commons.switch(conditions, {1: labels, 2: "B"}), expected, strict=True
    )
    with pytest.raises(ValueError, match="shape"):
        commons.switch(numpy.array([1, 9, 9]), {1: labels})


def test_switch_preserves_numeric_and_object_defaults():
    conditions = numpy.array([1, 2, 9])
    rules: dict[float, None] = {1.0: None}
    assert_array_equal(
        commons.switch(conditions, rules),
        numpy.array([None, 0, 0], dtype=object),
        strict=True,
    )
    mixed = commons.switch(conditions, {1: "A", 2: numpy.array(7, dtype=object)})
    assert_array_equal(mixed, numpy.array(["A", 7, 0], dtype=object), strict=True)
    numeric = commons.switch(conditions, {1: numpy.float32(0.25), 2: 1})
    assert_array_equal(
        numeric, numpy.array([0.25, 1, 0], dtype=numpy.float32), strict=True
    )
    empty = commons.switch(numpy.array([], dtype=int), {1: "A"})
    assert_array_equal(empty, numpy.array([], dtype="U1"), strict=True)


@pytest.mark.parametrize("value", [1, 9])
def test_switch_requires_compatible_choice_types(value):
    conditions = numpy.array([value])
    for mapping in ({1: b"A"}, {1: "A", 2: 7}, {1: "A", 2: b"B"}):
        with pytest.raises(TypeError):
            commons.switch(conditions, mapping)
    expected = numpy.array(["A" if value == 1 else "0"], dtype="U1")
    assert_array_equal(commons.switch(conditions, {1: "A"}), expected, strict=True)


class _FilingStatus(Enum):
    SINGLE = "Single"
    JOINT = "Joint"


def _population(**variables):
    population = MagicMock()
    population.entity.is_person = True
    population.entity.get_variable.return_value.entity = population.entity
    population.side_effect = lambda name, period, options: variables[name]
    return population


@pytest.fixture
def month():
    return periods.period("2026-01")


@pytest.mark.parametrize(
    "helper", [formulas.add, formulas.multiply, formulas.or_, formulas.and_]
)
def test_helpers_reject_enum_operands(
    helper: Callable[[Population, periods.Period, list[str]], numpy.ndarray | None],
    month: periods.Period,
) -> None:
    status = _FilingStatus.encode(numpy.array(["JOINT"]))
    entity = _population(status=status, amount=numpy.array([1]))
    for first in ("status", "amount"):
        with pytest.raises(TypeError, match="EnumArray"):
            helper(entity, month, [first, "status"])


@pytest.mark.parametrize("helper", [formulas.add, formulas.for_each_variable])
def test_flag_counts_and_masks(helper, month):
    a = numpy.array([False, False, True, True])
    b = numpy.array([False, True, False, True])
    entity = _population(a=a, b=b, flag=numpy.array([True]))
    assert helper(entity, month, []) is None
    assert_array_equal(helper(entity, month, ["a"]), a, strict=True)
    assert_array_equal(helper(entity, month, ["a", "b"]), [0, 1, 1, 2], strict=True)
    assert_array_equal(helper(entity, month, ["a", "a"]), [0, 0, 2, 2], strict=True)
    assert_array_equal(helper(entity, month, ["a", "flag"]), [1, 1, 2, 2], strict=True)


@pytest.mark.parametrize("reducer", ["all", "min", "max"])
def test_same_entity_flags_count_with_any_group_reducer(
    reducer: str, month: periods.Period
) -> None:
    entity = _population(a=numpy.array([True, False]), b=numpy.array([True, True]))
    counts = formulas.for_each_variable(
        entity, month, ["a", "b"], group_agg_func=reducer
    )
    assert counts is not None
    assert_array_equal(counts, [2, 1], strict=True)


@pytest.mark.parametrize("names", [["a", "a", "x"], ["x", "a", "a"], ["a", "x", "a"]])
def test_mixed_sum_keeps_both_flags(names, month):
    x = numpy.array([16777216], dtype=numpy.float32)
    entity = _population(a=numpy.array([True]), x=x)
    assert_array_equal(formulas.add(entity, month, ["x"]), x, strict=True)
    assert_array_equal(formulas.add(entity, month, names), [16777218.0], strict=True)


@pytest.mark.parametrize(
    ("helper", "expected"),
    [
        (formulas.or_, [True, True, True]),
        (formulas.any_, [True, True, True]),
        (formulas.and_, [True, True, False]),
    ],
    ids=["or", "any", "and"],
)
def test_logical_helpers_use_truth_after_aggregation(helper, expected, month):
    entity = _population(a=numpy.array([1, 2, 0]), b=numpy.array([-1, 3, 1]))
    names = ["a", "b"]
    assert helper(entity, month, []) is None
    assert_array_equal(formulas.multiply(entity, month, names), [-1, 6, 0], strict=True)
    assert_array_equal(formulas.add(entity, month, names), [0, 5, 1], strict=True)
    assert_array_equal(
        helper(entity, month, ["a", "a"]), [True, True, False], strict=True
    )
    assert_array_equal(helper(entity, month, names), expected, strict=True)
    assert_array_equal(helper(entity, month, ["a"]), [True, True, False], strict=True)
    flags = _population(a=numpy.array([True, False]), b=numpy.array([True]))
    assert_array_equal(helper(flags, month, names), [True, expected[-1]], strict=True)


def test_deprecated_any_mask_inverts_and_sum_counts(month):
    entity = _population(a=numpy.array([True, False]), b=numpy.array([True]))
    with pytest.warns(UserWarning, match="deprecated"):
        either = formulas.any_of_variables(["a", "b"])
    with pytest.warns(UserWarning, match="deprecated"):
        total = formulas.sum_of_variables(["a", "b"])
    with pytest.warns(UserWarning, match="deprecated"):
        from_path = formulas.any_of_variables("policy.flags")
    parameters = MagicMock()
    parameters.return_value.policy.flags = ["a", "b"]
    flags = _population(a=numpy.array([False, True]), b=numpy.array([False, True]))
    assert_array_equal(~either(flags, month, None), [True, False], strict=True)
    assert_array_equal(total(entity, month, None), [2, 1], strict=True)
    signed = _population(a=numpy.array([1]), b=numpy.array([-1]))
    assert_array_equal(either(signed, month, None), [True], strict=True)
    assert_array_equal(~from_path(signed, month, parameters), [False], strict=True)


def test_household_logic_uses_member_totals(month):
    household = MagicMock()
    household.entity.is_person = False
    person = household.entity.get_variable.return_value.entity
    person.key = "person"
    person.is_person = True
    household.members.side_effect = [
        numpy.array([1, -1]),
        numpy.array([True, False]),
        numpy.array([True, False]),
    ]
    household.sum.side_effect = lambda values: values.sum(keepdims=True)
    household.all.side_effect = lambda values: values.all(keepdims=True)
    assert_array_equal(formulas.or_(household, month, ["amount"]), [False], strict=True)
    assert_array_equal(formulas.and_(household, month, ["flag"]), [True], strict=True)
    mask = formulas.for_each_variable(household, month, ["flag"], group_agg_func="all")
    assert_array_equal(mask, [False], strict=True)


def test_amount_between_scalar_and_open_upper_bound():
    amounts = numpy.array([-1.0, 0.5, 2.0])
    assert_array_equal(
        formulas.amount_between(amounts, 0, None), [0.0, 0.5, 2.0], strict=True
    )
    assert_array_equal(
        formulas.amount_between(amounts, 0, 1), [0.0, 0.5, 1.0], strict=True
    )
    assert formulas.amount_between(3, 1, 1) == 0
    with pytest.raises(ValueError, match="lower threshold"):
        formulas.amount_between(0, 1, 0)


def test_amount_between_broadcast_checks_every_pair():
    amounts = numpy.array([[0.5], [2.0]])
    lower = numpy.array([[0.0], [1.0]])
    result = formulas.amount_between(amounts, lower, [1.0, 3.0])
    assert_array_equal(result, [[0.5, 0.5], [0.0, 1.0]], strict=True)
    with pytest.raises(ValueError, match="shape"):
        formulas.amount_between(numpy.arange(3), [0, 1], 3)
    with pytest.raises(ValueError, match="lower threshold"):
        formulas.amount_between(amounts, lower, [0.5, 3.0])


def test_amount_between_nan_propagates_without_hiding_reversed_bounds():
    amounts = numpy.array([numpy.nan, 0.5, 0.5])
    lower = numpy.array([0, numpy.nan, 0])
    upper = numpy.array([1, 1, numpy.nan])
    assert_array_equal(
        formulas.amount_between(amounts, lower, upper), [numpy.nan] * 3, strict=True
    )
    lower[0] = 2
    with pytest.raises(ValueError, match="lower threshold"):
        formulas.amount_between(amounts, lower, upper)


def test_amount_between_only_masked_bounds_skip_validation():
    amounts = numpy.array([0.5, 0.5])
    lower = numpy.ma.array([0.0, 2.0], mask=[False, True])
    result = formulas.amount_between(amounts, lower, 1)
    assert isinstance(result, numpy.ma.MaskedArray)
    assert_array_equal(numpy.ma.getmaskarray(result), [False, True])
    assert result[0] == 0.5
    masked = numpy.ma.array(amounts, mask=[False, True])
    with pytest.raises(ValueError, match="lower threshold"):
        formulas.amount_between(masked, [0, 2], 1)


def test_amount_between_checks_bounds_even_without_amounts():
    amounts = numpy.empty((0, 2))
    assert numpy.shape(formulas.amount_between(amounts, [0, 1], 1)) == (0, 2)
    with pytest.raises(ValueError, match="lower threshold"):
        formulas.amount_between(amounts, [0, 2], 1)


@pytest.fixture
def split_family():
    person = build_entity("person", "persons", "Person", is_person=True)
    roles = [{"key": "member", "plural": "members"}]
    family = build_entity("family", "families", "Family", roles=roles)
    household = build_entity("household", "households", "Household", roles=roles)

    class Balance(Variable):
        entity = family
        definition_period = periods.YEAR
        value_type = float
        quantity_type = QuantityType.STOCK
        label = "Family balance"

    class MonthlyBalance(Balance):
        definition_period = periods.MONTH
        quantity_type = QuantityType.STOCK

    class Eligible(Variable):
        entity = family
        definition_period = periods.YEAR
        value_type = bool
        label = "Eligible family"

    class Insured(Eligible):
        label = "Insured family"

    class Resident(Eligible):
        entity = household
        label = "Resident household"

    def flat_rate(person, period):
        return commons.apply_thresholds(person("Earnings", period), [], [5.0])

    class Earnings(Variable):
        entity = person
        definition_period = periods.YEAR
        value_type = float
        label = "Personal earnings"

    class Rate(Earnings):
        formula = flat_rate

    system = TaxBenefitSystem([person, family, household])
    system.add_variables(
        Balance, MonthlyBalance, Eligible, Insured, Resident, Earnings, Rate
    )
    return SimulationBuilder().build_from_entities(
        system,
        {
            "persons": {
                "a": {"Earnings": {"2026": 1}},
                "b": {"Earnings": {"2026": 2}},
                "c": {},
            },
            "families": {
                "one": {
                    "members": ["a", "b"],
                    "Balance": {"2026": 120},
                    "MonthlyBalance": {"2026-01": 100, "2026-12": 20},
                    "Eligible": {"2026": True},
                    "Insured": {"2026": True},
                },
                "two": {
                    "members": ["c"],
                    "Balance": {"2026": 24},
                    "MonthlyBalance": {"2026-01": 50, "2026-12": 4},
                    "Eligible": {"2026": False},
                    "Insured": {"2026": True},
                },
            },
            "households": {
                "first": {"members": ["a", "c"], "Resident": {"2026": True}},
                "second": {"members": ["b"], "Resident": {"2026": True}},
            },
        },
    )


def test_constant_schedule_stores_one_rate_per_person(split_family, month):
    assert_array_equal(split_family.calculate("Rate", month.this_year), [5, 5, 5])


@pytest.mark.parametrize(
    ("reducer", "expected"), [("max", [120, 120]), ("min", [24, 120])]
)
def test_only_sums_share_the_family_balance(split_family, month, reducer, expected):
    households = split_family.populations["household"]
    year = month.this_year
    assert_array_equal(formulas.add(households, year, ["Balance"]), [84, 60])
    result = formulas.for_each_variable(
        households, year, ["Balance"], group_agg_func=reducer
    )
    assert_array_equal(result, expected)


def test_cross_group_all_keeps_single_masks_and_counts_multiple_flags(
    split_family, month
):
    households = split_family.populations["household"]

    def count(*names):
        return formulas.for_each_variable(
            households, month.this_year, list(names), group_agg_func="all"
        )

    mask = count("Eligible")
    assert isinstance(mask, numpy.ndarray)
    assert_array_equal(mask, [False, True], strict=True)
    assert_array_equal(~mask, [True, False], strict=True)
    assert_array_equal(count("Eligible", "Insured"), [1, 2], strict=True)
    assert_array_equal(count("Resident", "Resident"), [2, 2], strict=True)
    for names in (
        ["Resident", "Resident", "Eligible", "Insured"],
        ["Eligible", "Insured", "Resident", "Resident"],
    ):
        assert_array_equal(count(*names), [3, 4], strict=True)


def test_cross_group_annual_add_sums_both_months(split_family, month):
    amounts = formulas.add(
        split_family.populations["household"],
        month.this_year,
        ["MonthlyBalance"],
        options=[ADD],
    )
    assert_array_equal(amounts, [114, 60])


def test_cross_group_divide_applies_before_sharing(split_family, month):
    amounts = formulas.add(
        split_family.populations["household"], month, ["Balance"], options=[DIVIDE]
    )
    assert_array_equal(amounts, [7, 5])


@pytest.mark.parametrize("sequential", [False, True])
def test_integer_indices_preserve_rates_and_inactive_fill(sequential):
    rates = numpy.array([0.0525, 0.125])
    keys = numpy.array([0, 1, 9])
    indices = [keys, numpy.array([1, 0, 9])] if sequential else keys
    active = numpy.array([True, True, False])
    expected = [0.125, 0.0525, 0.25] if sequential else [0.0525, 0.125, 0.25]
    result = formulas.index_(rates, indices, active, fill=0.25)
    assert type(result) is numpy.ndarray
    assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize("active", [True, False])
def test_enum_indices_keep_rate_dtype(*, active: bool) -> None:
    rates = numpy.array([0.125, 0.25], dtype=numpy.float32)
    keys = _FilingStatus.encode(numpy.array(["JOINT", "SINGLE"]))
    result = formulas.index_(rates, keys, numpy.array([active, False]), fill=0.5)
    assert type(result) is numpy.ndarray
    assert result.dtype == rates.dtype
    assert_array_equal(result * 100, [25 if active else 50, 50])


def test_enum_indices_select_parameter_values_by_name() -> None:
    rates = ParameterNode(
        "rates", data={"JOINT": {"2026-01-01": 0.125}, "SINGLE": {"2026-01-01": 0.25}}
    )
    keys = _FilingStatus.encode(numpy.array(["JOINT", "SINGLE"]))
    result = formulas.index_(
        rates(periods.Instant((2026, 1, 1))), keys, numpy.array([True, True])
    )
    assert type(result) is numpy.ndarray
    assert_array_equal(result * 100, [12.5, 25.0], strict=True)


def test_parameter_lookup_follows_both_keys():
    rates = ParameterNode(
        "rates",
        data={
            "A": {"x": {"2026-01-01": 0.0525}, "y": {"2026-01-01": 0.5}},
            "B": {"x": {"2026-01-01": 0.5}, "y": {"2026-01-01": 0.125}},
        },
    )
    keys = [numpy.array(["A", "B", "?"]), numpy.array(["x", "y", "?"])]
    result = formulas.index_(
        rates(periods.Instant((2026, 1, 1))),
        keys,
        numpy.array([True, True, False]),
        fill=0.25,
    )
    assert_array_equal(result, [0.0525, 0.125, 0.25], strict=True)


@pytest.mark.parametrize("sequential", [False, True])
def test_first_index_controls_mask_for_active_lookups(sequential):
    rates = numpy.ma.array([7.0], mask=[True])
    keys = numpy.array([0, 9])
    active = numpy.array([True, False])
    masked = numpy.ma.array(keys)
    indices = [masked, keys] if sequential else masked
    inactive = formulas.index_(rates, indices, numpy.array([False, False]), fill=2.5)
    assert type(inactive) is numpy.ndarray
    assert_array_equal(inactive, [2.5, 2.5], strict=True)
    result = formulas.index_(rates, indices, active, fill=2.5)
    assert isinstance(result, numpy.ma.MaskedArray)
    assert_array_equal(numpy.ma.getmaskarray(result), [True, False], strict=True)
    assert_array_equal(result.compressed(), [2.5], strict=True)
    plain = formulas.index_(
        rates, [keys, keys] if sequential else keys, active, fill=2.5
    )
    assert type(plain) is numpy.ndarray
    assert_array_equal(plain, [7.0, 2.5], strict=True)


def test_second_index_reorders_masked_rates():
    rates = numpy.ma.array([0.0525, 0.75, 0.125], mask=[False, True, False])
    keys = [numpy.ma.array([2, 1, 9]), numpy.array([1, 0, 9])]
    result = formulas.index_(rates, keys, numpy.array([True, True, False]), fill=0.25)
    assert isinstance(result, numpy.ma.MaskedArray)
    assert_array_equal(numpy.ma.getmaskarray(result), [True, False, False], strict=True)
    assert_array_equal(result.compressed(), [0.125, 0.25], strict=True)
