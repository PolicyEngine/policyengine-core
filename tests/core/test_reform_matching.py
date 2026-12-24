"""Tests for reusing baseline values in a reform run and the structural-reform report.

They cover working out which values a recorded baseline run lets a reform run
reuse (``policyengine_core.simulations.reform_matching``), and the
structural-reform report country packages give through
``TaxBenefitSystem.structural_reform_report``.
"""

import functools
import gc

import numpy as np

from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Simulation,
)
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.periods import MONTH, instant
from policyengine_core.reforms import Reform
from policyengine_core.reforms.structural_reform_report import (
    StructuralReformReport,
)
from policyengine_core.simulations.dependency_record import (
    NO_VALUE,
    UNKNOWN_SOURCES,
    CurrentLawCallRecord,
    DependencyKey,
    DependencyRecord,
    KeyRecord,
    StoreMark,
    SystemChange,
)
from policyengine_core.simulations.reform_matching import (
    ParameterChanges,
    _garbage_collection_paused,
    classify_keys,
    compare_parameter_trees,
    parameter_tree_digest,
    path_components,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable

PERIOD = "2022-01"
ROOT = ("default",)
INCOME_TAX_RATE = "taxes.income_tax_rate"
SOCIAL_SECURITY_SCALE = "taxes.social_security_contribution"


# ----- Variables the country template lacks ----- #


class region(Variable):
    value_type = int
    entity = Household
    definition_period = MONTH
    label = "Region the household lives in"


class regional_income_tax(Variable):
    value_type = float
    entity = Household
    definition_period = MONTH
    label = "Income tax paid by all households in the household's region"

    def formula(household, period, parameters):
        household_tax = household.sum(household.members("income_tax", period))
        region_numbers = household("region", period)
        totals_by_region = np.bincount(region_numbers, weights=household_tax)
        return totals_by_region[region_numbers]


class household_income_decile(Variable):
    value_type = int
    entity = Household
    definition_period = MONTH
    label = "Decile of the household's disposable income among all households"

    def formula(household, period, parameters):
        income = household.sum(household.members("disposable_income", period))
        ranks = np.argsort(np.argsort(income))
        return 1 + (ranks * 10) // len(income)


class extra_benefit(Variable):
    value_type = float
    entity = Person
    definition_period = MONTH
    label = "A benefit current law does not have"


def flat_income_tax_class():
    class income_tax(Variable):
        value_type = float
        entity = Person
        definition_period = MONTH
        label = "Income tax at a flat rate"

        def formula(person, period, parameters):
            return person("salary", period) * 0.2

    return income_tax


# ----- Systems and simulations ----- #


class SystemWithStatistics(CountryTaxBenefitSystem):
    """The country template with a sum by region and an income decile."""

    def __init__(self, reform=None):
        super().__init__(reform=reform)
        self.add_variables(region, regional_income_tax, household_income_decile)


class SystemWithAbolitions(CountryTaxBenefitSystem):
    """The country template with a ``gov`` node added to its parameter tree.

    With that node, core adds a ``gov.abolitions`` boolean parameter for each
    calculated numeric variable.
    """

    def load_parameters(self, path_to_yaml_dir):
        super().load_parameters(path_to_yaml_dir)
        self.parameters.add_child("gov", ParameterNode("gov", data={}))


class ReportingSystem(CountryTaxBenefitSystem):
    """The country template, reporting whatever ``report`` holds."""

    report = StructuralReformReport()

    def structural_reform_report(self):
        return self.report


class SilentSystem(CountryTaxBenefitSystem):
    """A country package that does not report its structural reforms."""

    def structural_reform_report(self):
        return None


class NoChangeReform(Reform):
    def apply(self):
        pass


class AddsParameterReform(Reform):
    def apply(self):
        def add_rate(parameters):
            parameters.taxes.add_child(
                "new_rate",
                Parameter("taxes.new_rate", data={"values": {"2000-01-01": 0.1}}),
            )
            return parameters

        self.modify_parameters(add_rate)


def simulation_class(current_law_system):
    """Return a simulation class whose current law is ``current_law_system``."""
    return type(
        "SimulationUnderTest",
        (Simulation,),
        {
            "default_tax_benefit_system": type(current_law_system),
            "default_tax_benefit_system_instance": current_law_system,
        },
    )


@functools.cache
def statistics_simulation_class():
    return simulation_class(SystemWithStatistics())


def situation(salaries, regions=None):
    """One household per salary, each with one adult earning it."""
    persons = {}
    households = {}
    for index, salary in enumerate(salaries):
        person_name = f"person_{index}"
        persons[person_name] = {
            "birth": {"ETERNITY": "1980-01-01"},
            "salary": {PERIOD: salary},
        }
        household = {"parents": [person_name]}
        if regions is not None:
            household["region"] = {PERIOD: regions[index]}
        households[f"household_{index}"] = household
    return {"persons": persons, "households": households}


STATISTICS_SITUATION = situation([1000, 3000, 2000, 5000], regions=[1, 2, 1, 2])
STATISTICS_OUTPUTS = (
    "disposable_income",
    "total_taxes",
    "regional_income_tax",
    "household_income_decile",
)


def recorded_baseline(simulation_type, situation_data, outputs):
    simulation = simulation_type(situation=situation_data)
    with simulation.record_dependencies() as recorder:
        for output in outputs:
            simulation.calculate(output, PERIOD)
    return recorder.record()


@functools.cache
def statistics_record():
    return recorded_baseline(
        statistics_simulation_class(), STATISTICS_SITUATION, STATISTICS_OUTPUTS
    )


def statistics_reform_simulation(parameter_values):
    return statistics_simulation_class()(
        situation=STATISTICS_SITUATION, reform=Reform.from_dict(parameter_values)
    )


def key(variable, branch_path=ROOT):
    return DependencyKey.of(branch_path, variable, PERIOD)


def template_simulation(tax_benefit_system=None, simulation_type=Simulation):
    if tax_benefit_system is None:
        return simulation_type(situation=situation([2000]))
    return simulation_type(
        tax_benefit_system=tax_benefit_system, situation=situation([2000])
    )


EMPTY_RECORD = DependencyRecord(keys={})


# ----- Paths ----- #


def test_path_components_split_bracket_indices():
    assert path_components("gov.states.ca.tax.income.rates.single[9].rate") == (
        "gov",
        "states",
        "ca",
        "tax",
        "income",
        "rates",
        "single",
        "[9]",
        "rate",
    )
    assert path_components("taxes.income_tax_rate") == ("taxes", "income_tax_rate")


# ----- Comparing parameter trees ----- #


def test_unchanged_reform_reuses_every_key():
    reform_simulation = statistics_reform_simulation({})
    current_law = statistics_simulation_class().default_tax_benefit_system_instance
    assert (
        compare_parameter_trees(
            reform_simulation.tax_benefit_system.parameters,
            current_law.parameters,
        )
        == ParameterChanges()
    )

    record = statistics_record()
    classification = classify_keys(record, reform_simulation)

    assert classification.refusal is None
    assert classification.recomputed == frozenset()
    assert classification.reusable == frozenset(record.keys)


def test_value_change_at_any_date():
    current_law = CountryTaxBenefitSystem()
    # The rate has been 0.15 since 2015; setting it again from 2020 adds a
    # dated entry with the same value, which changes no value at any date.
    same_value = CountryTaxBenefitSystem(
        reform=Reform.from_dict({INCOME_TAX_RATE: {"2020-01-01": 0.15}})
    )
    assert (
        compare_parameter_trees(same_value.parameters, current_law.parameters)
        == ParameterChanges()
    )

    for dated_values in (
        {"2010-01-01.2010-12-31": 0.5},
        {"2040-01-01": 0.3},
    ):
        reform_system = CountryTaxBenefitSystem(
            reform=Reform.from_dict({INCOME_TAX_RATE: dated_values})
        )
        changes = compare_parameter_trees(
            reform_system.parameters, current_law.parameters
        )
        assert changes.changed_paths == {INCOME_TAX_RATE}, dated_values
        assert changes.added_paths == frozenset()

    # A value calculated for 2022 read the path, so it is recomputed even
    # though the reform changes only 2010.
    classification = classify_keys(
        statistics_record(),
        statistics_reform_simulation({INCOME_TAX_RATE: {"2010-01-01.2010-12-31": 0.5}}),
    )
    assert key("income_tax") in classification.recomputed


def one_parameter_tree(set_value):
    """Return a tree holding one parameter, ``rate``, changed by ``set_value``.

    ``rate`` has the values 0.1 from 2010 and 0.2 from 2020 before
    ``set_value`` is called with its ``values_list``.
    """
    tree = ParameterNode(
        "", data={"rate": {"values": {"2010-01-01": 0.1, "2020-01-01": 0.2}}}
    )
    set_value(tree.rate.values_list)
    return tree


def test_values_compared_as_core_reads_them():
    def latest(value):
        def set_latest(values_list):
            values_list[0].value = value

        return set_latest

    def change_of(first, second):
        return compare_parameter_trees(
            one_parameter_tree(first), one_parameter_tree(second)
        ).changed_paths

    # Equal values of different types are one value; a bool is not a number.
    assert change_of(latest(1), latest(1.0)) == frozenset()
    assert change_of(latest(np.float64(0.5)), latest(0.5)) == frozenset()
    assert change_of(latest(np.array(0.5)), latest(0.5)) == frozenset()
    assert change_of(latest(float("nan")), latest(float("nan"))) == frozenset()
    assert change_of(latest(value=True), latest(1)) == {"rate"}
    assert change_of(latest({1: 0.5}), latest({"1": 0.5})) == {"rate"}
    assert change_of(latest([True, False]), latest([1, 0])) == {"rate"}
    assert change_of(latest([1, 2]), latest([1.0, 2.0])) == frozenset()

    class ListOfValues(list):
        pass

    assert change_of(latest(ListOfValues([True])), latest(ListOfValues([1]))) == {
        "rate"
    }

    # Core reads a value as the first entry in the list that starts on or
    # before the date: with the list in date order, 2010's value hides
    # 2020's.
    assert change_of(lambda values_list: values_list.reverse(), latest(0.2)) == {"rate"}


def test_scale_bracket_change_is_under_scale_read():
    bracket_rate = SOCIAL_SECURITY_SCALE + "[1].rate"
    reform_simulation = statistics_reform_simulation(
        {bracket_rate: {"2022-01-01": 0.08}}
    )
    current_law = statistics_simulation_class().default_tax_benefit_system_instance
    changes = compare_parameter_trees(
        reform_simulation.tax_benefit_system.parameters, current_law.parameters
    )
    assert changes.changed_paths == {bracket_rate}

    record = statistics_record()
    # The formula's read of the scale is recorded at the scale's own path.
    assert (
        SOCIAL_SECURITY_SCALE
        in record.keys[key("social_security_contribution")].parameter_paths
    )
    classification = classify_keys(record, reform_simulation)

    assert key("social_security_contribution") in classification.recomputed
    assert key("disposable_income") in classification.recomputed
    assert key("income_tax") in classification.reusable
    assert key("regional_income_tax") in classification.reusable


def test_added_parameter_path_refuses():
    current_law = CountryTaxBenefitSystem()
    reform_system = AddsParameterReform(current_law)
    changes = compare_parameter_trees(reform_system.parameters, current_law.parameters)
    assert changes.added_paths == {"taxes.new_rate"}
    assert "taxes.new_rate" in changes.changed_paths

    classification = classify_keys(
        EMPTY_RECORD,
        template_simulation(reform_system, simulation_class(current_law)),
    )
    assert classification.refusal is not None
    assert "taxes.new_rate" in classification.refusal
    assert classification.reusable == frozenset()


# ----- Abolitions ----- #


def test_abolition_affects_every_key_of_its_variable():
    current_law = SystemWithAbolitions()
    simulation_type = simulation_class(current_law)
    situation_data = situation([1000, 3000])
    record = recorded_baseline(
        simulation_type, situation_data, ("disposable_income", "total_taxes")
    )
    # The recorder notes the switch each calculated key's formula is checked
    # against.
    assert "gov.abolitions.income_tax" in record.keys[key("income_tax")].parameter_paths
    # A key whose record lacks the switch's path is still recomputed: the
    # abolition affects every key of its variable.
    income_tax_on_a_branch = DependencyKey.of(
        (*ROOT, "itemizing"), "income_tax", PERIOD
    )
    record = DependencyRecord(
        keys={
            **record.keys,
            income_tax_on_a_branch: KeyRecord(),
        }
    )

    reform_system = SystemWithAbolitions()
    reform_system.parameters.gov.abolitions.income_tax.update(
        start=instant("2000-01-01"), value=True
    )
    changes = compare_parameter_trees(reform_system.parameters, current_law.parameters)
    assert changes.abolished_variables == {"income_tax"}
    assert "gov.abolitions.income_tax" in changes.changed_paths

    classification = classify_keys(
        record,
        simulation_type(tax_benefit_system=reform_system, situation=situation_data),
    )
    assert classification.refusal is None
    assert key("income_tax") in classification.recomputed
    assert income_tax_on_a_branch in classification.recomputed
    assert key("disposable_income") in classification.recomputed
    assert key("basic_income") in classification.reusable


# ----- Keys that depend on recomputed keys ----- #


def test_recomputed_includes_dependents():
    classification = classify_keys(
        statistics_record(),
        statistics_reform_simulation({INCOME_TAX_RATE: {"2022-01-01": 0.25}}),
    )
    assert classification.refusal is None
    assert {
        key("income_tax"),
        key("disposable_income"),
        key("total_taxes"),
        key("regional_income_tax"),
        key("household_income_decile"),
    } <= classification.recomputed
    assert key("salary") not in classification.recomputed
    assert key("basic_income") in classification.reusable
    assert key("social_security_contribution") in classification.reusable


def test_state_sum_recomputed_for_all():
    # One key holds the sum for every household, so a change to any
    # household's income tax recomputes it for all of them.
    record = statistics_record()
    income_tax_change = classify_keys(
        record, statistics_reform_simulation({INCOME_TAX_RATE: {"2022-01-01": 0.25}})
    )
    assert key("regional_income_tax") in income_tax_change.recomputed

    scale_change = classify_keys(
        record,
        statistics_reform_simulation(
            {SOCIAL_SECURITY_SCALE + "[0].rate": {"2022-01-01": 0.05}}
        ),
    )
    assert key("regional_income_tax") in scale_change.reusable


def test_decile_recomputed_when_income_changes():
    record = statistics_record()
    income_change = classify_keys(
        record, statistics_reform_simulation({INCOME_TAX_RATE: {"2022-01-01": 0.25}})
    )
    assert key("household_income_decile") in income_change.recomputed

    # No formula the decile depends on reads the retirement age.
    unrelated_change = classify_keys(
        record,
        statistics_reform_simulation({"general.age_of_retirement": {"2022-01-01": 70}}),
    )
    assert unrelated_change.refusal is None
    assert key("household_income_decile") in unrelated_change.reusable


# ----- Flagged keys ----- #


def flagged_record(flagged_parameter_paths=()):
    flagged_key = key("income_tax")
    reader = key("disposable_income")
    indirect_reader = key("total_taxes")
    return (
        DependencyRecord(
            keys={
                flagged_key: KeyRecord(
                    parameter_paths=tuple(flagged_parameter_paths),
                    current_law_calls=(
                        CurrentLawCallRecord("compares_with_current_law"),
                    ),
                ),
                reader: KeyRecord(reads=(flagged_key,)),
                indirect_reader: KeyRecord(reads=(reader,)),
            }
        ),
        flagged_key,
        reader,
        indirect_reader,
    )


def test_flagged_never_reusable_and_conditional_readers():
    record, flagged_key, reader, indirect_reader = flagged_record()
    classification = classify_keys(record, template_simulation())

    assert classification.refusal is None
    assert classification.flagged == {flagged_key}
    assert flagged_key not in classification.reusable
    assert classification.reusable == {reader, indirect_reader}
    assert dict(classification.conditional) == {
        reader: {flagged_key},
        indirect_reader: {flagged_key},
    }

    # A flagged key the reform also recomputes sends its readers to
    # recalculation instead.
    record, flagged_key, reader, indirect_reader = flagged_record(
        flagged_parameter_paths=(INCOME_TAX_RATE,)
    )
    classification = classify_keys(
        record,
        Simulation(
            situation=situation([2000]),
            reform=Reform.from_dict({INCOME_TAX_RATE: {"2022-01-01": 0.25}}),
        ),
    )
    assert classification.flagged == {flagged_key}
    assert classification.recomputed == {flagged_key, reader, indirect_reader}
    assert classification.reusable == frozenset()
    assert dict(classification.conditional) == {}


# ----- Structural reforms and paths without seeds ----- #


def reporting_system(report, parameter_values=None):
    system = ReportingSystem(
        reform=None if parameter_values is None else Reform.from_dict(parameter_values)
    )
    system.report = report
    return system


def classify_against(current_law_system, reform_system, record=EMPTY_RECORD):
    return classify_keys(
        record,
        template_simulation(reform_system, simulation_class(current_law_system)),
    )


def test_structural_reform_not_reported_refuses():
    classification = classify_against(SilentSystem(), SilentSystem())
    assert classification.refusal is not None
    assert "structural reforms" in classification.refusal

    # Either system not reporting is enough.
    classification = classify_against(CountryTaxBenefitSystem(), SilentSystem())
    assert classification.refusal is not None


def test_structural_reform_applied_set_differs_refuses():
    classification = classify_against(
        reporting_system(StructuralReformReport(applied={"flat_tax"})),
        reporting_system(StructuralReformReport(applied={"flat_tax", "new_credit"})),
    )
    assert classification.refusal is not None
    assert "new_credit" in classification.refusal

    same = StructuralReformReport(applied={"flat_tax"})
    assert (
        classify_against(reporting_system(same), reporting_system(same)).refusal is None
    )


def test_detection_path_change_refuses():
    for detection_path in (
        INCOME_TAX_RATE,  # the changed path itself
        "taxes",  # a node above it
    ):
        report = StructuralReformReport(detection_paths={detection_path})
        classification = classify_against(
            reporting_system(report),
            reporting_system(report, {INCOME_TAX_RATE: {"2022-01-01": 0.25}}),
        )
        assert classification.refusal is not None, detection_path
        assert INCOME_TAX_RATE in classification.refusal

    # A change to a path under a detection path that is a bracket, and any
    # change when the detection path is the root's.
    for detection_path in (SOCIAL_SECURITY_SCALE + "[1]", ""):
        report = StructuralReformReport(detection_paths={detection_path})
        classification = classify_against(
            reporting_system(report),
            reporting_system(
                report, {SOCIAL_SECURITY_SCALE + "[1].rate": {"2022-01-01": 0.08}}
            ),
        )
        assert classification.refusal is not None, repr(detection_path)

    # A changed path above a detection path: the reform adds the node the
    # detection path lies under. The detection refusal comes first.
    report = StructuralReformReport(detection_paths={"taxes.new_rate.part"})
    current_law = reporting_system(report)
    reform_system = AddsParameterReform(reporting_system(report))
    classification = classify_against(current_law, reform_system)
    assert classification.refusal is not None
    assert "structural reforms apply" in classification.refusal

    # A change elsewhere is classified as usual.
    report = StructuralReformReport(detection_paths={"benefits"})
    classification = classify_against(
        reporting_system(report),
        reporting_system(report, {INCOME_TAX_RATE: {"2022-01-01": 0.25}}),
    )
    assert classification.refusal is None


def test_paths_without_seeds_refuses():
    report = StructuralReformReport(paths_without_seeds={"benefits"})
    classification = classify_against(
        reporting_system(report),
        reporting_system(report, {"benefits.basic_income": {"2022-01-01": 700}}),
    )
    assert classification.refusal is not None
    assert "benefits.basic_income" in classification.refusal

    classification = classify_against(
        reporting_system(report),
        reporting_system(report, {INCOME_TAX_RATE: {"2022-01-01": 0.25}}),
    )
    assert classification.refusal is None


def test_template_reports_no_structural_reforms():
    template = CountryTaxBenefitSystem()
    assert template.structural_reform_report() == StructuralReformReport()

    class PackageWithoutReport(TaxBenefitSystem):
        entities = template.entities

    assert PackageWithoutReport().structural_reform_report() is None

    # A reform built on a system reports what that system applied.
    assert NoChangeReform(template).structural_reform_report() == (
        StructuralReformReport()
    )


# ----- Variables ----- #


def test_variable_added_replaced_or_neutralised_refuses():
    current_law = CountryTaxBenefitSystem()

    added = CountryTaxBenefitSystem()
    added.add_variable(extra_benefit)
    replaced = CountryTaxBenefitSystem()
    replaced.update_variable(flat_income_tax_class())
    neutralised = CountryTaxBenefitSystem()
    neutralised.neutralize_variable("basic_income")

    for reform_system, variable_name in (
        (added, "extra_benefit"),
        (replaced, "income_tax"),
        (neutralised, "basic_income"),
    ):
        classification = classify_against(current_law, reform_system)
        assert classification.refusal is not None, variable_name
        assert variable_name in classification.refusal

    # Another build of the same system loads every variable file as a new
    # module, so its variable classes are new objects: it is not a change.
    assert classify_against(current_law, CountryTaxBenefitSystem()).refusal is None


def test_simulation_without_current_law_system_refuses():
    no_current_law = type(
        "SimulationWithoutCurrentLaw",
        (Simulation,),
        {"default_tax_benefit_system_instance": None},
    )
    classification = classify_keys(
        EMPTY_RECORD,
        no_current_law(
            tax_benefit_system=CountryTaxBenefitSystem(),
            situation=situation([2000]),
        ),
    )
    assert classification.refusal is not None
    assert "current law" in classification.refusal


# ----- What the record says about a key ----- #


def test_branch_created_twice_and_stored_twice_not_reusable():
    recreated = (*ROOT, "itemizing")
    on_recreated_branch = DependencyKey.of(recreated, "income_tax", PERIOD)
    below_recreated_branch = DependencyKey.of(
        (*recreated, "inner"), "income_tax", PERIOD
    )
    stored_twice = key("salary")
    without_value = key("social_security_contribution")
    reader = key("disposable_income")
    record = DependencyRecord(
        keys={
            on_recreated_branch: KeyRecord(),
            below_recreated_branch: KeyRecord(),
            stored_twice: KeyRecord(stored_twice=True),
            without_value: KeyRecord(store_marks=(StoreMark(NO_VALUE),)),
            reader: KeyRecord(reads=(on_recreated_branch, stored_twice, without_value)),
        },
        branch_creations={recreated: 2, (*recreated, "inner"): 1},
    )
    classification = classify_keys(record, template_simulation())

    assert classification.refusal is None
    assert classification.recomputed == frozenset()
    assert classification.reusable == {reader}


def test_system_change_keys_not_reusable_and_follow_its_reads():
    changed_branch = (*ROOT, "flat")
    on_changed_branch = DependencyKey.of(changed_branch, "income_tax", PERIOD)
    below_changed_branch = DependencyKey.of(
        (*changed_branch, "inner"), "income_tax", PERIOD
    )
    changing_formula = key("disposable_income")
    read_before_the_change = key("basic_income")

    def record_with_change(change):
        return DependencyRecord(
            keys={
                on_changed_branch: KeyRecord(),
                below_changed_branch: KeyRecord(),
                read_before_the_change: KeyRecord(),
                changing_formula: KeyRecord(reads=(on_changed_branch,)),
            },
            system_changes={changed_branch: change},
        )

    unrelated_change = classify_keys(
        record_with_change(SystemChange(changed_by=(changing_formula,))),
        template_simulation(),
    )
    assert unrelated_change.refusal is None
    assert unrelated_change.recomputed == frozenset()
    assert unrelated_change.reusable == {changing_formula, read_before_the_change}

    reform_simulation = Simulation(
        situation=situation([2000]),
        reform=Reform.from_dict({INCOME_TAX_RATE: {"2022-01-01": 0.25}}),
    )
    # The formula read a changed path before it changed the branch's system.
    by_parameter = classify_keys(
        record_with_change(
            SystemChange(
                changed_by=(changing_formula,), parameter_paths=(INCOME_TAX_RATE,)
            )
        ),
        reform_simulation,
    )
    assert by_parameter.recomputed == {
        on_changed_branch,
        below_changed_branch,
        changing_formula,
    }

    # The formula read a recomputed key before it changed the branch's system.
    record = record_with_change(
        SystemChange(changed_by=(changing_formula,), reads=(read_before_the_change,))
    )
    record = DependencyRecord(
        keys={
            **record.keys,
            read_before_the_change: KeyRecord(parameter_paths=(INCOME_TAX_RATE,)),
        },
        system_changes=record.system_changes,
    )
    by_read = classify_keys(record, reform_simulation)
    assert by_read.recomputed == {
        read_before_the_change,
        on_changed_branch,
        below_changed_branch,
        changing_formula,
    }


def test_key_from_an_unknown_source_recomputed_on_any_change():
    # A macro-cache read stores values whose sources the record cannot list.
    from_unknown_source = key("income_tax")
    reader = key("disposable_income")
    record = DependencyRecord(
        keys={
            from_unknown_source: KeyRecord(store_marks=(StoreMark(UNKNOWN_SOURCES),)),
            reader: KeyRecord(reads=(from_unknown_source,)),
        }
    )
    unchanged = classify_keys(record, template_simulation())
    assert unchanged.refusal is None
    assert unchanged.reusable == {from_unknown_source, reader}

    changed = classify_keys(
        record,
        Simulation(
            situation=situation([2000]),
            reform=Reform.from_dict({"general.age_of_retirement": {"2022-01-01": 70}}),
        ),
    )
    assert changed.refusal is None
    assert changed.recomputed == {from_unknown_source, reader}
    assert changed.reusable == frozenset()


def test_simulation_created_by_a_formula_refuses():
    record = DependencyRecord(
        keys={key("income_tax"): KeyRecord(created_simulation=True)}
    )
    classification = classify_keys(record, template_simulation())
    assert classification.refusal is not None
    assert "income_tax" in classification.refusal


# ----- The parameter tree's digest ----- #


def test_parameter_tree_digest_stable_and_sensitive():
    digest = parameter_tree_digest(CountryTaxBenefitSystem().parameters)
    assert digest == parameter_tree_digest(CountryTaxBenefitSystem().parameters)
    # Setting a value a parameter already has changes nothing, as in the
    # comparison.
    assert digest == parameter_tree_digest(
        CountryTaxBenefitSystem(
            reform=Reform.from_dict({INCOME_TAX_RATE: {"2020-01-01": 0.15}})
        ).parameters
    )
    for parameter_values in (
        {INCOME_TAX_RATE: {"2010-01-01.2010-12-31": 0.5}},
        {SOCIAL_SECURITY_SCALE + "[2].threshold": {"2022-01-01": 13000}},
    ):
        changed = CountryTaxBenefitSystem(reform=Reform.from_dict(parameter_values))
        assert parameter_tree_digest(changed.parameters) != digest, parameter_values

    added = AddsParameterReform(CountryTaxBenefitSystem())
    assert parameter_tree_digest(added.parameters) != digest


def test_parameter_tree_digest_reads_values_as_core_does():
    def tree_digest(values, arrange=lambda values_list: None):
        tree = ParameterNode("", data={"rate": {"values": values}})
        arrange(tree.rate.values_list)
        return parameter_tree_digest(tree)

    # Stricter than the comparison: 1 and 1.0 differ, alone or in a list.
    assert tree_digest({"2020-01-01": 1}) != tree_digest({"2020-01-01": 1.0})
    assert tree_digest({"2020-01-01": [1, 2]}) != tree_digest(
        {"2020-01-01": [1.0, 2.0]}
    )

    # In list order 2020, 2010, 2015, core reads 0.1 from 2010; without the
    # 2010 entry, nothing before 2015.
    def put_2010_second(values_list):
        values_list.sort(key=lambda entry: entry.instant_str != "2010-01-01")
        values_list.sort(key=lambda entry: entry.instant_str != "2020-01-01")

    assert tree_digest(
        {"2010-01-01": 0.1, "2015-01-01": 0.1, "2020-01-01": 0.2}, put_2010_second
    ) != tree_digest({"2015-01-01": 0.1, "2020-01-01": 0.2})

    # A list of booleans followed by an equal list of numbers is a change.
    def set_values(first, second):
        def arrange(values_list):
            values_list[0].value = second
            values_list[1].value = first

        return arrange

    assert tree_digest(
        {"2015-01-01": 0, "2020-01-01": 0}, set_values([True], [1])
    ) != tree_digest({"2015-01-01": 0, "2020-01-01": 0}, set_values([True], [True]))

    # Setting NaN again, like any value a parameter already has, is no change.
    nan_tree = ParameterNode("", data={"rate": {"values": {"2020-01-01": 0.0}}})
    nan_tree.rate.values_list[0].value = float("nan")
    nan_digest = parameter_tree_digest(nan_tree)
    nan_tree.rate.update(start=instant("2022-01-01"), value=float("nan"))
    assert len(nan_tree.rate.values_list) == 2
    assert parameter_tree_digest(nan_tree) == nan_digest


def test_garbage_collection_pauses_overlap():
    if not gc.isenabled():
        gc.enable()
    try:
        # Two pauses that overlap without nesting, as two threads' would.
        first = _garbage_collection_paused()
        second = _garbage_collection_paused()
        first.__enter__()
        second.__enter__()
        try:
            first.__exit__(None, None, None)
            first = None
            assert not gc.isenabled()
        finally:
            for pause in (first, second):
                if pause is not None:
                    pause.__exit__(None, None, None)
        assert gc.isenabled()

        # A collector the caller disabled stays disabled.
        gc.disable()
        with _garbage_collection_paused():
            pass
        assert not gc.isenabled()
    finally:
        gc.enable()
