import warnings

import pytest

from policyengine_core.country_template.entities import Household, Person
from policyengine_core.errors import ParameterParsingError
from policyengine_core.model_api import *
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import Instant
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools import assert_near


class goes_to_school(Variable):
    value_type = bool
    default_value = True
    entity = Person
    label = "The person goes to school (only relevant for children)"
    definition_period = MONTH


class WithBasicIncomeNeutralized(Reform):
    def apply(self):
        self.neutralize_variable("basic_income")


@pytest.fixture(scope="module", autouse=True)
def add_variables_to_tax_benefit_system(tax_benefit_system):
    tax_benefit_system.add_variables(goes_to_school)


def test_formula_neutralization(make_simulation, tax_benefit_system):
    reform = WithBasicIncomeNeutralized(tax_benefit_system)

    period = "2017-01"
    simulation = make_simulation(reform.base_tax_benefit_system, {}, period)
    simulation.debug = True

    basic_income = simulation.calculate("basic_income", period=period)
    assert_near(basic_income, 600)
    disposable_income = simulation.calculate("disposable_income", period=period)
    assert disposable_income > 0

    reform_simulation = make_simulation(reform, {}, period)
    reform_simulation.debug = True

    basic_income_reform = reform_simulation.calculate("basic_income", period="2013-01")
    assert_near(basic_income_reform, 0, absolute_error_margin=0)
    disposable_income_reform = reform_simulation.calculate(
        "disposable_income", period=period
    )
    assert_near(disposable_income_reform, 0)


def test_neutralization_variable_with_default_value(
    make_simulation, tax_benefit_system
):
    class test_goes_to_school_neutralization(Reform):
        def apply(self):
            self.neutralize_variable("goes_to_school")

    reform = test_goes_to_school_neutralization(tax_benefit_system)

    period = "2017-01"
    simulation = make_simulation(reform.base_tax_benefit_system, {}, period)

    goes_to_school = simulation.calculate("goes_to_school", period)
    assert_near(goes_to_school, [True], absolute_error_margin=0)


def test_input_variable_neutralization(make_simulation, tax_benefit_system):
    class test_salary_neutralization(Reform):
        def apply(self):
            self.neutralize_variable("salary")

    reform = test_salary_neutralization(tax_benefit_system)

    period = "2017-01"

    reform = test_salary_neutralization(tax_benefit_system)

    with warnings.catch_warnings(record=True) as raised_warnings:
        reform_simulation = make_simulation(reform, {"salary": [1200, 1000]}, period)
        assert (
            "You cannot set a value for the variable"
            in raised_warnings[0].message.args[0]
        )
    salary = reform_simulation.calculate("salary", period)
    assert_near(
        salary,
        [0, 0],
    )
    disposable_income_reform = reform_simulation.calculate(
        "disposable_income", period=period
    )
    assert_near(disposable_income_reform, [600, 600])


def test_permanent_variable_neutralization(make_simulation, tax_benefit_system):
    class test_date_naissance_neutralization(Reform):
        def apply(self):
            self.neutralize_variable("birth")

    reform = test_date_naissance_neutralization(tax_benefit_system)

    period = "2017-01"
    simulation = make_simulation(
        reform.base_tax_benefit_system, {"birth": "1980-01-01"}, period
    )
    with warnings.catch_warnings(record=True) as raised_warnings:
        reform_simulation = make_simulation(reform, {"birth": "1980-01-01"}, period)
        assert (
            "You cannot set a value for the variable"
            in raised_warnings[0].message.args[0]
        )
    assert str(simulation.calculate("birth", None)[0]) == "1980-01-01"
    assert str(reform_simulation.calculate("birth", None)[0]) == "1970-01-01"


def test_add_variable(make_simulation, tax_benefit_system):
    class new_variable(Variable):
        value_type = int
        label = "Nouvelle variable introduite par la réforme"
        entity = Household
        definition_period = MONTH

        def formula(household, period):
            return household.empty_array() + 10

    class test_add_variable(Reform):
        def apply(self):
            self.add_variable(new_variable)

    reform = test_add_variable(tax_benefit_system)

    assert tax_benefit_system.get_variable("new_variable") is None
    reform_simulation = make_simulation(reform, {}, 2013)
    reform_simulation.debug = True
    new_variable1 = reform_simulation.calculate("new_variable", period="2013-01")
    assert_near(new_variable1, 10, absolute_error_margin=0)


def test_add_dated_variable(make_simulation, tax_benefit_system):
    class new_dated_variable(Variable):
        value_type = int
        label = "Nouvelle variable introduite par la réforme"
        entity = Household
        definition_period = MONTH

        def formula_2010_01_01(household, period):
            return household.empty_array() + 10

        def formula_2011_01_01(household, period):
            return household.empty_array() + 15

    class test_add_variable(Reform):
        def apply(self):
            self.add_variable(new_dated_variable)

    reform = test_add_variable(tax_benefit_system)

    reform_simulation = make_simulation(reform, {}, "2013-01")
    reform_simulation.debug = True
    new_dated_variable1 = reform_simulation.calculate(
        "new_dated_variable", period="2013-01"
    )
    assert_near(new_dated_variable1, 15, absolute_error_margin=0)


def test_update_variable(make_simulation, tax_benefit_system):
    class disposable_income(Variable):
        definition_period = MONTH

        def formula_2018(household, period):
            return household.empty_array() + 10

    class test_update_variable(Reform):
        def apply(self):
            self.update_variable(disposable_income)

    reform = test_update_variable(tax_benefit_system)

    disposable_income_reform = reform.get_variable("disposable_income")
    disposable_income_baseline = tax_benefit_system.get_variable("disposable_income")

    assert disposable_income_reform is not None
    assert (
        disposable_income_reform.entity.plural
        == disposable_income_baseline.entity.plural
    )
    assert disposable_income_reform.name == disposable_income_baseline.name
    assert disposable_income_reform.label == disposable_income_baseline.label

    reform_simulation = make_simulation(reform, {}, 2018)
    disposable_income1 = reform_simulation.calculate(
        "disposable_income", period="2018-01"
    )
    assert_near(disposable_income1, 10, absolute_error_margin=0)

    disposable_income2 = reform_simulation.calculate(
        "disposable_income", period="2017-01"
    )
    # Before 2018, the former formula is used
    assert disposable_income2 > 100


def test_update_variable_from_formula_to_adds(tax_benefit_system):
    """Updating a formula variable with an adds declaration is not a
    mixed-mode authoring error: the baseline formulas are inherited and
    keep their runtime precedence.
    """

    class disposable_income(Variable):
        adds = ["salary"]

    class reform(Reform):
        def apply(self):
            self.update_variable(disposable_income)

    reformed = reform(tax_benefit_system)
    updated = reformed.get_variable("disposable_income")

    assert updated.adds == ["salary"]
    # Baseline formulas are kept for periods before the update.
    assert len(updated.formulas) > 0
    assert updated.get_explicit_computation_modes() == ["adds/subtracts"]


def test_update_variable_with_explicit_mixed_modes_raises(tax_benefit_system):
    class disposable_income(Variable):
        adds = ["salary"]

        def formula(person, period):
            return person.empty_array()

    class reform(Reform):
        def apply(self):
            self.update_variable(disposable_income)

    with pytest.raises(ValueError, match="mixes computation modes"):
        reform(tax_benefit_system)


def test_replace_variable(tax_benefit_system):
    class disposable_income(Variable):
        definition_period = MONTH
        entity = Person
        label = "Disposable income"
        value_type = float

        def formula_2018(household, period):
            return household.empty_array() + 10

    class test_update_variable(Reform):
        def apply(self):
            self.replace_variable(disposable_income)

    reform = test_update_variable(tax_benefit_system)

    disposable_income_reform = reform.get_variable("disposable_income")
    assert disposable_income_reform.get_formula("2017") is None


def test_wrong_reform(tax_benefit_system):
    class wrong_reform(Reform):
        # A Reform must implement an `apply` method
        pass

    with pytest.raises(Exception):
        wrong_reform(tax_benefit_system)


def test_modify_parameters(tax_benefit_system):
    def modify_parameters(reference_parameters):
        reform_parameters_subtree = ParameterNode(
            "new_node",
            data={
                "new_param": {
                    "values": {
                        "2000-01-01": {"value": True},
                        "2015-01-01": {"value": None},
                    }
                },
            },
        )
        reference_parameters.children["new_node"] = reform_parameters_subtree
        reference_parameters._at_instant_cache.clear()
        return reference_parameters

    class test_modify_parameters(Reform):
        def apply(self):
            self.modify_parameters(modifier_function=modify_parameters)

    reform = test_modify_parameters(tax_benefit_system)

    parameters_new_node = reform.parameters.children["new_node"]
    assert parameters_new_node is not None

    instant = Instant((2013, 1, 1))
    parameters_at_instant = reform.get_parameters_at_instant(instant)
    assert parameters_at_instant.new_node.new_param is True


def _income_tax_rate(reform, year):
    return reform.get_parameters_at_instant(Instant((year, 1, 1))).taxes.income_tax_rate


def test_from_dict_bare_date_applies_onward(tax_benefit_system):
    # Regression for #509: a bare date must propagate forward, not apply to a
    # single day. Guards footgun #1 (silent single-instant reforms).
    reform = Reform.from_dict({"taxes.income_tax_rate": {"2026-01-01": 0.25}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)  # baseline
    for year in (2026, 2027, 2030, 2035):
        assert _income_tax_rate(reform, year) == pytest.approx(0.25)


def test_from_dict_bare_year_applies_onward(tax_benefit_system):
    # Bare year keys are uniform with bare dates: from that year onward.
    reform = Reform.from_dict({"taxes.income_tax_rate": {"2026": 0.4}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.4)
    assert _income_tax_rate(reform, 2030) == pytest.approx(0.4)


def test_from_dict_multi_entry_piecewise_out_of_order(tax_benefit_system):
    # Chronological sort must stop a later-starting key being clobbered by an
    # earlier one applied afterwards (keys given out of order on purpose).
    reform = Reform.from_dict(
        {"taxes.income_tax_rate": {"2028-01-01": 0.30, "2026-01-01": 0.20}}
    )(tax_benefit_system)
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.20)
    assert _income_tax_rate(reform, 2027) == pytest.approx(0.20)
    assert _income_tax_rate(reform, 2028) == pytest.approx(0.30)
    assert _income_tax_rate(reform, 2035) == pytest.approx(0.30)


def test_from_dict_range_is_bounded(tax_benefit_system):
    # Explicit start.stop stays bounded (inclusive stop); not via a bare except.
    reform = Reform.from_dict(
        {"taxes.income_tax_rate": {"2026-01-01.2027-12-31": 0.5}}
    )(tax_benefit_system)
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.5)
    assert _income_tax_rate(reform, 2027) == pytest.approx(0.5)
    assert _income_tax_rate(reform, 2028) == pytest.approx(0.15)  # restored


def test_from_dict_compound_period_is_bounded(tax_benefit_system):
    # Compound "year:2026:3" stays bounded to 3 years; baseline restored after.
    reform = Reform.from_dict({"taxes.income_tax_rate": {"year:2026:3": 0.5}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)
    for year in (2026, 2027, 2028):
        assert _income_tax_rate(reform, year) == pytest.approx(0.5)
    assert _income_tax_rate(reform, 2029) == pytest.approx(0.15)  # restored


def test_from_dict_none_removes_value(tax_benefit_system):
    # value=None removes the parameter from that instant onward (the
    # documented removal semantic): it is absent afterwards, not None.
    from policyengine_core.errors.parameter_not_found_error import (
        ParameterNotFoundError,
    )

    reform = Reform.from_dict({"taxes.income_tax_rate": {"2026-01-01": None}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)
    with pytest.raises(ParameterNotFoundError):
        _income_tax_rate(reform, 2030)


def test_from_dict_invalid_key_raises(tax_benefit_system):
    # Malformed period keys must raise, not be swallowed/misrouted.
    # Guards footgun #2 (bare except).
    with pytest.raises(ValueError):
        Reform.from_dict({"taxes.income_tax_rate": {"not-a-period": 0.5}})(
            tax_benefit_system
        )


def test_from_dict_eternity(tax_benefit_system):
    reform = Reform.from_dict({"taxes.income_tax_rate": {"ETERNITY": 0.9}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2013) == pytest.approx(0.9)
    assert _income_tax_rate(reform, 2030) == pytest.approx(0.9)


def test_from_dict_eternity_then_dated_override(tax_benefit_system):
    # ETERNITY is the all-time base; a later dated key overrides from its date.
    reform = Reform.from_dict(
        {"taxes.income_tax_rate": {"ETERNITY": 0.9, "2026-01-01": 0.3}}
    )(tax_benefit_system)
    assert _income_tax_rate(reform, 2013) == pytest.approx(0.9)
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.3)
    assert _income_tax_rate(reform, 2030) == pytest.approx(0.3)


def test_from_dict_scalar_shorthand(tax_benefit_system):
    # {path: scalar} applies across the default year:2000:100 window.
    reform = Reform.from_dict({"taxes.income_tax_rate": 0.42})(tax_benefit_system)
    assert _income_tax_rate(reform, 2013) == pytest.approx(0.42)
    assert _income_tax_rate(reform, 2099) == pytest.approx(0.42)


def test_from_dict_int_key_coerced(tax_benefit_system):
    # Non-string keys are coerced to str (from-onward), not raise TypeError.
    reform = Reform.from_dict({"taxes.income_tax_rate": {2026: 0.3}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.3)
    assert _income_tax_rate(reform, 2030) == pytest.approx(0.3)


def test_from_dict_bracket_indexed_path(tax_benefit_system):
    # Bracket-indexed scale paths get the same from-onward behavior.
    reform = Reform.from_dict(
        {"taxes.social_security_contribution[1].rate": {"2026-01-01": 0.5}}
    )(tax_benefit_system)
    rate = reform.parameters.get_child("taxes.social_security_contribution[1].rate")
    assert rate("2020-01-01") == pytest.approx(0.06)  # baseline before
    assert rate("2026-01-01") == pytest.approx(0.5)
    assert rate("2030-01-01") == pytest.approx(0.5)  # from onward


def test_from_dict_mixed_range_and_bare(tax_benefit_system):
    # A bounded range and a later from-onward key compose piecewise.
    reform = Reform.from_dict(
        {
            "taxes.income_tax_rate": {
                "2030-01-01": 0.7,
                "2026-01-01.2028-12-31": 0.5,
            }
        }
    )(tax_benefit_system)
    observed = [
        _income_tax_rate(reform, y) for y in (2025, 2026, 2028, 2029, 2030, 2031)
    ]
    assert observed == [pytest.approx(v) for v in (0.15, 0.5, 0.5, 0.15, 0.7, 0.7)]


def test_from_dict_mid_year_date_is_literal(tax_benefit_system):
    # Intended: a bare date is literal, so a mid-year start does not back-fill
    # the whole year. Use "2026-01-01" for a full-year-onward change.
    reform = Reform.from_dict({"taxes.income_tax_rate": {"2026-06-01": 0.3}})(
        tax_benefit_system
    )
    assert _income_tax_rate(reform, 2025) == pytest.approx(0.15)
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.15)  # read at Jan 1
    assert _income_tax_rate(reform, 2027) == pytest.approx(0.3)


def test_from_dict_same_start_last_wins(tax_benefit_system):
    # Intended: entries sharing a start instant apply in dict order; the last
    # one wins. Here "2026" and "2026-01-01" both start 2026-01-01.
    reform = Reform.from_dict(
        {"taxes.income_tax_rate": {"2026": 0.2, "2026-01-01": 0.5}}
    )(tax_benefit_system)
    assert _income_tax_rate(reform, 2026) == pytest.approx(0.5)
    assert _income_tax_rate(reform, 2030) == pytest.approx(0.5)


def test_from_dict_bad_key_is_atomic(tax_benefit_system):
    # Intended: a malformed key raises during construction (all update kwargs
    # are built before any parameter is mutated), so the caller never receives
    # a partially-applied reform.
    with pytest.raises(ValueError):
        Reform.from_dict(
            {"taxes.income_tax_rate": {"2026-01-01": 0.9, "not-a-period": 0.5}}
        )(tax_benefit_system)


@pytest.fixture
def dict_reform_system():
    system = TaxBenefitSystem([Person])
    system.parameters = ParameterNode(
        "",
        data={
            "policy": {
                "rate": {"2000-01-01": 0},
                "other": {"2000-01-01": 0},
            }
        },
    )
    return system


@pytest.mark.parametrize(
    ("second_path", "bad_entry", "error", "message"),
    [
        ("policy.other", {"not-a-period": 2}, ValueError, "not a valid instant"),
        (
            "policy.other",
            {"2030-01-01": {"bad": 2}},
            ParameterParsingError,
            "which is not one of the allowed types",
        ),
        ("policy.missing", 2, ValueError, "Could not find the parameter"),
    ],
    ids=["invalid-period", "invalid-value", "missing-path"],
)
def test_rejected_in_place_dict_reform_preserves_parameters(
    dict_reform_system, second_path, bad_entry, error, message
):
    root = dict_reform_system.parameters
    rate = root.policy.rate
    day = Instant((2030, 1, 1))
    before_history = rate.values_list
    before_view = root(day)
    before_count = root._change_count

    with pytest.raises(error, match=message):
        dict_reform_system.apply_reform_set(
            {"policy.rate": {"2030-01-01": 1}, second_path: bad_entry}
        )

    assert rate(day) == 0
    assert rate.values_list is before_history
    assert dict_reform_system.parameters is root
    assert root.policy.rate is rate
    assert root(day) is before_view
    assert root._change_count == before_count
    assert not rate.modified


def test_successful_in_place_dict_reform_updates_existing_parameters(
    dict_reform_system,
):
    root = dict_reform_system.parameters
    rate = root.policy.rate
    day = Instant((2030, 1, 1))
    assert root(day).policy.rate == 0
    before_count = root._change_count
    baseline_entry = rate.values_list[-1]

    dict_reform_system.apply_reform_set(
        {
            "policy.rate": {"2031-01-01.2032-12-31": 2, "2030-01-01": 1},
            "policy.other": 3,
        }
    )

    assert [rate(Instant((year, 1, 1))) for year in (2030, 2031, 2033)] == [1, 2, 1]
    assert rate.values_list[-1] is baseline_entry
    assert dict_reform_system.parameters is root
    assert root.policy.rate is rate
    assert root(day).policy.rate == 1
    assert root(day).policy.other == 3
    assert root._change_count == before_count + 3
    assert rate.modified


def test_attributes_conservation(tax_benefit_system):
    class some_variable(Variable):
        value_type = int
        entity = Person
        label = "Variable with many attributes"
        definition_period = MONTH
        set_input = set_input_divide_by_period
        calculate_output = calculate_output_add

    tax_benefit_system.add_variable(some_variable)

    class reform(Reform):
        class some_variable(Variable):
            default_value = 10

        def apply(self):
            self.update_variable(some_variable)

    reformed_tbs = reform(tax_benefit_system)
    reform_variable = reformed_tbs.get_variable("some_variable")
    baseline_variable = tax_benefit_system.get_variable("some_variable")
    assert reform_variable.value_type == baseline_variable.value_type
    assert reform_variable.entity == baseline_variable.entity
    assert reform_variable.label == baseline_variable.label
    assert reform_variable.definition_period == baseline_variable.definition_period
    assert reform_variable.set_input == baseline_variable.set_input
    assert reform_variable.calculate_output == baseline_variable.calculate_output


def test_formulas_removal(tax_benefit_system):
    class reform(Reform):
        def apply(self):
            class basic_income(Variable):
                pass

            self.update_variable(basic_income)
            self.variables["basic_income"].formulas.clear()

    reformed_tbs = reform(tax_benefit_system)
    reform_variable = reformed_tbs.get_variable("basic_income")
    baseline_variable = tax_benefit_system.get_variable("basic_income")
    assert len(reform_variable.formulas) == 0
    assert len(baseline_variable.formulas) > 0
