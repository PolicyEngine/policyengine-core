"""Seeded reform runs: a baseline run's saved values seed a paired reform run.

A simulation without a reform records what each stored value read while it
calculates (``record_for_seeds``), and ``export_seeds`` collects every value it
calculated, with that record, each entity's ID and membership arrays and the
digest of its parameter tree, into a ``Seeds``, which saves to one HDF5 file
and loads back. A reform simulation over the same population takes them with
``attach_seeds``: from then on, ``_calculate`` stores the saved array of every
key the reform cannot change instead of running its formula, recalculating
first each flagged key (one whose formula made a declared current-law call)
that the key depends on, and keeping the seed only when that key is unchanged.
Results are identical to a full reform run.
"""

# The test variables below follow core's convention for variables: each
# class's name is the variable's name, and each formula takes the entity
# first, not ``self``.
# ruff: noqa: N801, N805

from __future__ import annotations

import dataclasses
import datetime
import functools
import gc
import importlib
import json
import warnings
import weakref
from copy import copy as shallow_copy

import h5py
import numpy as np
import pytest

from policyengine_core import errors
from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.country_template.entities import Person
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.periods import ETERNITY, MONTH, YEAR
from policyengine_core.reforms import Reform
from policyengine_core.variables import Variable

YEAR_PERIOD = "2022"
MONTH_PERIOD = "2022-01"
REFORM = {"taxes.income_tax_rate": {"2022-01-01": 0.42}}
SOURCE_RUN_ID = "baseline-run-1"
SEEDS_LOGGER = "policyengine_core.simulations.seeds"


def _situation(salaries=None, roles=None):
    salaries = salaries or {"a": 48000.0, "b": 30000.0, "c": 6000.0}
    roles = roles or {
        "h1": {"parents": ["a"], "children": ["b"]},
        "h2": {"parents": ["c"]},
    }
    return {
        "persons": {
            name: {"salary": {YEAR_PERIOD: salary}} for name, salary in salaries.items()
        },
        "households": roles,
    }


SITUATION = _situation()


class ContributionBand(Enum):
    LOW = "Low"
    HIGH = "High"


# Variables the reform cannot change: they read the social security
# contribution, which reads the salary and its own scale.


class seed_contribution_doubled(Variable):
    label = "Twice the month's social security contribution"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("social_security_contribution", period) * 2


class seed_contribution_tripled(Variable):
    label = "Three times the month's social security contribution"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("social_security_contribution", period) * 3


class seed_yearly_contribution(Variable):
    label = "Twice the year's social security contribution"
    value_type = float
    entity = Person
    definition_period = YEAR

    def formula(person, period, parameters):
        return person("seed_contribution_doubled", period, options=["add"])


class seed_contribution_hundreds(Variable):
    label = "Whole hundreds of the year's social security contribution"
    value_type = int
    entity = Person
    definition_period = YEAR

    def formula(person, period, parameters):
        return person("social_security_contribution", period, options=["add"]) // 100


class seed_contribution_label(Variable):
    label = "A label naming the year's contribution in hundreds"
    value_type = str
    entity = Person
    definition_period = YEAR

    def formula(person, period, parameters):
        hundreds = person("seed_contribution_hundreds", period)
        return np.array([f"hundreds-{number}" for number in hundreds], dtype=object)


class seed_contribution_code(Variable):
    label = "A code for the year's contribution, holding a NUL character"
    value_type = str
    entity = Person
    definition_period = YEAR

    def formula(person, period, parameters):
        hundreds = person("seed_contribution_hundreds", period)
        return np.array([f"code\x00{number}" for number in hundreds], dtype=object)


class seed_contribution_due(Variable):
    label = "The day the year's contribution is due"
    value_type = datetime.date
    entity = Person
    definition_period = YEAR

    def formula(person, period, parameters):
        hundreds = person("seed_contribution_hundreds", period)
        return np.datetime64("2023-01-31") + hundreds.astype("timedelta64[D]")


class seed_has_contribution(Variable):
    label = "Whether the month's contribution is positive"
    value_type = bool
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("social_security_contribution", period) > 0


class seed_contribution_band(Variable):
    label = "Band of the month's contribution"
    value_type = Enum
    possible_values = ContributionBand
    default_value = ContributionBand.LOW
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        contribution = person("social_security_contribution", period)
        return np.where(contribution >= 40, ContributionBand.HIGH, ContributionBand.LOW)


# Variables the reform changes: they read the income tax.


class seed_tax_and_contribution(Variable):
    label = "The month's income tax plus twice its contribution"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("income_tax", period) + person(
            "seed_contribution_doubled",
            period,
        )


class seed_branch_contribution(Variable):
    label = "Contribution and income tax in January with the salary doubled"
    value_type = float
    entity = Person
    definition_period = YEAR

    def formula(person, period, parameters):
        month = period.first_month
        branch = person.simulation.get_branch("seed_raise")
        branch.set_input("salary", month, person("salary", month) * 2)
        return branch.calculate(
            "social_security_contribution",
            month,
        ) + branch.calculate("income_tax", month)


# Declared current-law calls: the formulas are flagged.


class seed_flagged_unchanged(Variable):
    label = "The month's contribution, asking whether the run has a reform"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        _ = person.simulation.compares_with_current_law
        return person("social_security_contribution", period)


class seed_reads_flagged_unchanged(Variable):
    label = "One more than the flagged contribution"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("seed_flagged_unchanged", period) + 1


class seed_flagged_changed(Variable):
    label = "One when the run has a reform, zero otherwise"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        if person.simulation.compares_with_current_law:
            return person.filled_array(1.0)
        return person.filled_array(0.0)


class seed_reads_flagged_changed(Variable):
    label = "One more than the flagged reform indicator"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("seed_flagged_changed", period) + 1


class seed_flagged_reads_doubled(Variable):
    label = "Twice the contribution, asking whether the run has a reform"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        _ = person.simulation.compares_with_current_law
        return person("seed_contribution_doubled", period)


class seed_reads_flagged_reads_doubled(Variable):
    label = "One more than the flagged doubled contribution"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("seed_flagged_reads_doubled", period) + 1


# ``requires_computation_after``: the prerequisite is read inside a value the
# reform cannot change, so a seeded run never calculates it.


class seed_prerequisite(Variable):
    label = "A constant three"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person.filled_array(3.0)


class seed_reads_prerequisite(Variable):
    label = "Twice the constant"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("seed_prerequisite", period) * 2


class seed_requires_prerequisite(Variable):
    label = "One more than the income tax, once the constant is requested"
    value_type = float
    entity = Person
    definition_period = MONTH
    requires_computation_after = "seed_prerequisite"

    def formula(person, period, parameters):
        return person("income_tax", period) + 1


class seed_prerequisite_output(Variable):
    label = "The constant's double plus the income tax"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("seed_reads_prerequisite", period) + person(
            "seed_requires_prerequisite",
            period,
        )


class seed_person_position(Variable):
    label = "Each person's position, for all time"
    value_type = int
    entity = Person
    definition_period = ETERNITY

    def formula(person, period, parameters):
        return np.arange(person.count)


class seed_writes_in_place(Variable):
    label = "Twice the contribution, written into the array it read"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        values = person("seed_contribution_doubled", period)
        values[0] = -1.0
        return values * 1


# Formulas that do more than return a value: they set inputs, on their own
# simulation or on a branch, that other formulas may read.


class seed_set_by_a_formula(Variable):
    label = "A value a formula sets as an input; zero when calculated"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person.filled_array(0.0)


class seed_sets_an_input(Variable):
    label = "The month's contribution, setting two more than it as an input"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        contribution = person("social_security_contribution", period)
        person.simulation.set_input("seed_set_by_a_formula", period, contribution + 2)
        return contribution


class seed_reads_the_set_input(Variable):
    label = "The month's income tax plus the input a formula set"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("income_tax", period) + person("seed_set_by_a_formula", period)


class seed_makes_a_shared_branch(Variable):
    label = "The month's contribution, doubling the salary on a branch others read"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        branch = person.simulation.get_branch("seed_shared")
        branch.set_input("salary", period, person("salary", period) * 2)
        return person("social_security_contribution", period)


class seed_reads_the_shared_branch(Variable):
    label = "The month's income tax on a branch another formula set inputs on"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        branch = person.simulation.get_branch("seed_shared")
        return branch.calculate("income_tax", period)


class seed_private_branch(Variable):
    label = (
        "The month's contribution with the salary doubled, on a branch only "
        "this formula uses"
    )
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        branch = person.simulation.get_branch("seed_private")
        branch.set_input("salary", period, person("salary", period) * 2)
        return branch.calculate("social_security_contribution", period)


class seed_spiral(Variable):
    label = "The month's income tax plus the previous month's value of this variable"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("income_tax", period) + person("seed_spiral", period.last_month)


SEED_VARIABLES = (
    seed_contribution_doubled,
    seed_contribution_tripled,
    seed_yearly_contribution,
    seed_contribution_hundreds,
    seed_contribution_label,
    seed_contribution_code,
    seed_contribution_due,
    seed_has_contribution,
    seed_contribution_band,
    seed_tax_and_contribution,
    seed_branch_contribution,
    seed_flagged_unchanged,
    seed_reads_flagged_unchanged,
    seed_flagged_changed,
    seed_reads_flagged_changed,
    seed_flagged_reads_doubled,
    seed_reads_flagged_reads_doubled,
    seed_prerequisite,
    seed_reads_prerequisite,
    seed_requires_prerequisite,
    seed_prerequisite_output,
    seed_person_position,
    seed_writes_in_place,
    seed_set_by_a_formula,
    seed_sets_an_input,
    seed_reads_the_set_input,
    seed_makes_a_shared_branch,
    seed_reads_the_shared_branch,
    seed_private_branch,
    seed_spiral,
)

OUTPUTS = (
    ("seed_tax_and_contribution", MONTH_PERIOD),
    ("seed_yearly_contribution", YEAR_PERIOD),
    ("seed_branch_contribution", YEAR_PERIOD),
    ("seed_contribution_label", YEAR_PERIOD),
    ("seed_contribution_due", YEAR_PERIOD),
    ("seed_has_contribution", MONTH_PERIOD),
    ("seed_contribution_band", MONTH_PERIOD),
    ("seed_reads_flagged_unchanged", MONTH_PERIOD),
    ("seed_reads_flagged_changed", MONTH_PERIOD),
    ("seed_prerequisite_output", MONTH_PERIOD),
    ("disposable_income", MONTH_PERIOD),
    ("housing_tax", YEAR_PERIOD),
)


class SeedsSystem(CountryTaxBenefitSystem):
    def __init__(self, reform=None):
        super().__init__(reform=reform)
        for variable in SEED_VARIABLES:
            self.add_variable(variable)


@functools.cache
def _simulation_class():
    current_law_system = SeedsSystem()

    class SeedsSimulation(Simulation):
        default_tax_benefit_system = SeedsSystem
        default_tax_benefit_system_instance = current_law_system

    return SeedsSimulation


def _simulation(reform=REFORM, situation=SITUATION):
    return _simulation_class()(situation=situation, reform=reform)


def _seeds_module():
    """Import the new module; fail on an assertion, not an error, if it is missing."""
    try:
        module = importlib.import_module("policyengine_core.simulations.seeds")
    except ModuleNotFoundError:
        module = None
    assert module is not None, "policyengine_core.simulations.seeds"
    assert hasattr(errors, "SeedsMismatchError")
    assert hasattr(Simulation, "attach_seeds")
    return module


def _record_module():
    return importlib.import_module("policyengine_core.simulations.dependency_record")


def _recorded(outputs=OUTPUTS, situation=SITUATION, also=None):
    """Record a baseline run while calculating ``outputs``, and export its seeds."""
    seeds_module = _seeds_module()
    baseline = _simulation(reform=None, situation=situation)
    with seeds_module.record_for_seeds(baseline) as recorder:
        for variable, period in outputs:
            baseline.calculate(variable, period)
        if also is not None:
            also(baseline)
    seeds = seeds_module.export_seeds(
        baseline,
        recorder.record(),
        source_run_id=SOURCE_RUN_ID,
    )
    return seeds, baseline


def _seeded(seeds, reform=REFORM, situation=SITUATION):
    simulation = _simulation(reform=reform, situation=situation)
    outcome = simulation.attach_seeds(seeds)
    return simulation, outcome


def _key(variable, period, branch_path=("default",)):
    from policyengine_core.simulations.current_law_values import PeriodKey

    return _record_module().DependencyKey(
        tuple(branch_path),
        variable,
        PeriodKey.from_period(period),
    )


def _formula_runs(counts, variable, branch="default"):
    return sum(
        record["formula_runs"]
        for record in counts.to_dict()["formulas"]
        if record["variable"] == variable and record["branch"] == branch
    )


def _total_formula_runs(counts):
    return sum(record["formula_runs"] for record in counts.to_dict()["formulas"])


def _assert_identical(actual, expected, label=""):
    assert type(actual) is type(expected), label
    assert actual.dtype == expected.dtype, label
    assert actual.shape == expected.shape, label
    if isinstance(expected, EnumArray):
        assert actual.possible_values is expected.possible_values, label
    if expected.dtype.kind == "O":
        assert list(actual) == list(expected), label
    else:
        assert actual.tobytes() == expected.tobytes(), label


def _with_key_record(recorded, key, **changes):
    """Return ``recorded`` with ``changes`` made to the record of ``key``.

    Records are frozen, so this makes a new record and new seeds.
    """
    return _with_key_records(recorded, {key: changes})


def _with_key_records(recorded, changes_by_key, **record_changes):
    """Return ``recorded`` with each key's record changed by ``changes_by_key``.

    ``record_changes`` are made to the dependency record itself.
    """
    seeds_module = _seeds_module()
    record = recorded.record
    keys = dict(record.keys)
    for key, changes in changes_by_key.items():
        keys[key] = dataclasses.replace(keys[key], **changes)
    return seeds_module.Seeds(
        recorded.arrays,
        dataclasses.replace(record, keys=keys, **record_changes),
        entity_ids=recorded.entity_ids,
        memberships=recorded.memberships,
        parameter_tree_digest=recorded.parameter_tree_digest,
        enum_members=recorded.enum_members,
        input_keys=recorded.input_keys,
    )


def _stored_values(simulation):
    """Return the values the simulation and its registered branches store.

    Each simulation's values are those stored under its own branch name.
    """
    values = {}
    stack = [(simulation, (simulation.branch_name,))]
    while stack:
        current, path = stack.pop()
        for population in current.populations.values():
            for holder in population._holders.values():
                for stored_branch, period in holder.get_known_branch_periods():
                    if stored_branch != current.branch_name:
                        continue
                    values[(path, holder.variable.name, str(period))] = (
                        holder._get_array_from_storage(period, stored_branch)
                    )
        for name, branch in current.branches.items():
            if name != "baseline":
                stack.append((branch, (*path, name)))
    return values


# The seeds file.


def _synthetic_seeds():
    seeds_module = _seeds_module()
    record_module = _record_module()
    arrays = {
        _key("float32_values", MONTH_PERIOD): np.array(
            [1.5, -0.0, np.nan],
            dtype=np.float32,
        ),
        _key("float64_values", YEAR_PERIOD): np.array([np.inf, 2.25, -7.0]),
        _key("int32_values", YEAR_PERIOD, ("default", "branch")): np.array(
            [1, -2, 3],
            dtype=np.int32,
        ),
        _key("int64_values", "eternity"): np.array([10**12, 0, -1], dtype=np.int64),
        _key("bool_values", MONTH_PERIOD): np.array([True, False, True]),
        _key("enum_values", MONTH_PERIOD): EnumArray(
            np.array([1, 0, 1], dtype=np.int16),
            ContributionBand,
        ),
        _key("object_strings", YEAR_PERIOD): np.array(["a", "bé", ""], dtype=object),
        _key("unicode_strings", YEAR_PERIOD): np.array(["x", "yy", "zzz"]),
        _key("dates", YEAR_PERIOD): np.array(
            ["2022-01-31", "2023-02-28", "1999-12-31"],
            dtype="datetime64[D]",
        ),
    }
    key_record = record_module.KeyRecord(
        reads=(_key("bool_values", MONTH_PERIOD),),
        parameter_paths=("taxes.income_tax_rate",),
    )
    record = record_module.DependencyRecord(
        {_key("float32_values", MONTH_PERIOD): key_record},
    )
    membership = seeds_module.Membership(
        group_index=np.array([0, 0, 1]),
        roles=np.array(["parent", "child", "parent"], dtype=object),
    )
    return seeds_module.Seeds(
        arrays,
        record,
        entity_ids={
            "person": np.array(["a", "b", "c"], dtype=object),
            "household": np.array([7, 8]),
        },
        memberships={"household": membership},
        parameter_tree_digest="digest-1",
        input_keys={_key("int32_values", YEAR_PERIOD, ("default", "branch"))},
        source_run_id=SOURCE_RUN_ID,
    )


def test_seeds_round_trip_keeps_types(tmp_path):
    seeds_module = _seeds_module()
    seeds = _synthetic_seeds()
    path = tmp_path / "seeds.h5"
    seeds.save(path)
    loaded = seeds_module.Seeds.load(path)

    assert set(loaded.arrays) == set(seeds.arrays)
    for key, array in seeds.arrays.items():
        loaded_array = loaded.arrays[key]
        assert loaded_array.dtype == array.dtype, key
        assert not loaded_array.flags.writeable, key
        if array.dtype.kind == "O":
            assert list(loaded_array) == list(array), key
        else:
            assert loaded_array.tobytes() == array.tobytes(), key
    # Enum values are positions, with the member names saved for the variable.
    assert loaded.enum_members == {"enum_values": ("LOW", "HIGH")}
    assert loaded.input_keys == seeds.input_keys
    assert loaded.record.to_json() == seeds.record.to_json()
    assert list(loaded.entity_ids["person"]) == ["a", "b", "c"]
    np.testing.assert_array_equal(loaded.entity_ids["household"], [7, 8])
    np.testing.assert_array_equal(
        loaded.memberships["household"].group_index,
        [0, 0, 1],
    )
    assert list(loaded.memberships["household"].roles) == ["parent", "child", "parent"]
    assert loaded.parameter_tree_digest == "digest-1"
    assert loaded.source_run_id == SOURCE_RUN_ID


def test_seeds_file_packs_one_dataset_per_dtype(tmp_path):
    seeds_module = _seeds_module()
    seeds = _synthetic_seeds()
    path = tmp_path / "seeds.h5"
    seeds.save(path)
    with h5py.File(path, "r") as file:
        manifest = json.loads(file.attrs["manifest"])
        packed_datasets = list(file["packed"])
    assert manifest["format"] == seeds_module.FORMAT_NAME
    assert manifest["format_version"] == seeds_module.FORMAT_VERSION
    stored_dtypes = {np.asarray(array).dtype.str for array in seeds.arrays.values()}
    assert len(packed_datasets) == len(stored_dtypes)
    assert len(manifest["arrays"]) == len(seeds.arrays)


def test_load_refuses_another_format_or_a_newer_version(tmp_path):
    seeds_module = _seeds_module()
    path = tmp_path / "seeds.h5"
    _synthetic_seeds().save(path)
    with h5py.File(path, "r+") as file:
        manifest = json.loads(file.attrs["manifest"])
        manifest["format_version"] = seeds_module.FORMAT_VERSION + 1
        file.attrs["manifest"] = json.dumps(manifest)
    with pytest.raises(ValueError, match="format version"):
        seeds_module.Seeds.load(path)
    with h5py.File(path, "r+") as file:
        manifest["format"] = "something else"
        file.attrs["manifest"] = json.dumps(manifest)
    with pytest.raises(ValueError, match="something else"):
        seeds_module.Seeds.load(path)


# Export and recording.


def test_export_leaves_out_root_inputs_and_keeps_branch_inputs():
    seeds, _ = _recorded(outputs=(("seed_branch_contribution", YEAR_PERIOD),))
    assert _key("salary", MONTH_PERIOD) not in seeds.arrays
    branch_input = _key("salary", MONTH_PERIOD, ("default", "seed_raise"))
    assert branch_input in seeds.arrays
    assert branch_input in seeds.input_keys
    assert _key("seed_branch_contribution", YEAR_PERIOD) in seeds.arrays
    assert _key("seed_branch_contribution", YEAR_PERIOD) not in seeds.input_keys
    branch_value = _key(
        "social_security_contribution",
        MONTH_PERIOD,
        ("default", "seed_raise"),
    )
    assert branch_value in seeds.arrays
    assert seeds.source_run_id == SOURCE_RUN_ID


def test_export_refuses_a_simulation_that_compares_with_current_law():
    seeds_module = _seeds_module()
    reform_simulation = _simulation()
    with seeds_module.record_for_seeds(reform_simulation) as recorder:
        reform_simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
    with pytest.raises(ValueError, match="current law"):
        seeds_module.export_seeds(reform_simulation, recorder.record())


def test_recording_for_seeds_stores_non_writable():
    seeds_module = _seeds_module()
    # Without recording, the formula writes into the stored array it read.
    plain = _simulation(reform=None)
    plain.calculate("seed_writes_in_place", MONTH_PERIOD)
    baseline = _simulation(reform=None)
    with (
        seeds_module.record_for_seeds(baseline),
        pytest.raises(ValueError, match="read-only"),
    ):
        baseline.calculate("seed_writes_in_place", MONTH_PERIOD)
    stored = baseline.get_holder("seed_contribution_doubled").get_array(MONTH_PERIOD)
    assert not stored.flags.writeable
    assert (stored != -1.0).all()


# Attaching.


def test_attach_after_calculation_refused():
    seeds, _ = _recorded()
    simulation = _simulation()
    simulation.calculate("income_tax", MONTH_PERIOD)
    with pytest.raises(ValueError, match="before"):
        simulation.attach_seeds(seeds)


def test_attach_refused_on_a_branch_or_a_read_only_simulation():
    seeds, _ = _recorded()
    simulation = _simulation()
    branch = simulation.get_branch("seed_other")
    with pytest.raises(ValueError, match="branch"):
        branch.attach_seeds(seeds)
    read_only = _simulation()
    read_only.make_read_only()
    with pytest.raises(errors.ReadOnlySimulationError):
        read_only.attach_seeds(seeds)


def test_attach_id_mismatch_raises():
    seeds, _ = _recorded()
    other_people = _situation(
        salaries={"a": 48000.0, "b": 30000.0, "d": 6000.0},
        roles={"h1": {"parents": ["a"], "children": ["b"]}, "h2": {"parents": ["d"]}},
    )
    simulation = _simulation(situation=other_people)
    with pytest.raises(errors.SeedsMismatchError) as raised:
        simulation.attach_seeds(seeds)
    assert raised.value.entity == "person"
    assert simulation._seed_source is None


def test_attach_membership_mismatch_raises():
    seeds, _ = _recorded()
    swapped_roles = _situation(
        roles={"h1": {"parents": ["b"], "children": ["a"]}, "h2": {"parents": ["c"]}},
    )
    simulation = _simulation(situation=swapped_roles)
    with pytest.raises(errors.SeedsMismatchError) as raised:
        simulation.attach_seeds(seeds)
    assert raised.value.entity == "household"
    assert simulation._seed_source is None


def test_attach_parameter_digest_mismatch_raises():
    seeds_module = _seeds_module()
    seeds, _ = _recorded()
    other_digest = seeds_module.Seeds(
        seeds.arrays,
        seeds.record,
        entity_ids=seeds.entity_ids,
        memberships=seeds.memberships,
        parameter_tree_digest="not the digest of current law",
        enum_members=seeds.enum_members,
        input_keys=seeds.input_keys,
    )
    simulation = _simulation()
    with pytest.raises(errors.SeedsMismatchError, match="parameter"):
        simulation.attach_seeds(other_digest)
    assert simulation._seed_source is None


class NeutralizeBasicIncome(Reform):
    def apply(self):
        self.neutralize_variable("basic_income")


def test_attach_refused_reform_returns_reason(caplog):
    seeds, _ = _recorded()
    simulation = _simulation(reform=NeutralizeBasicIncome)
    with caplog.at_level("INFO", logger=SEEDS_LOGGER):
        outcome = simulation.attach_seeds(seeds)
    assert outcome.used is False
    assert outcome.reason
    assert outcome.reason in caplog.text
    assert simulation._seed_source is None
    with simulation.count_calculations() as counts:
        simulation.calculate("seed_yearly_contribution", YEAR_PERIOD)
    assert _formula_runs(counts, "seed_yearly_contribution") == 1


# Seeded runs.


def test_seeded_run_equals_full_run(tmp_path):
    seeds_module = _seeds_module()
    recorded, _ = _recorded()
    path = tmp_path / "seeds.h5"
    recorded.save(path)
    seeds = seeds_module.Seeds.load(path)

    seeded, outcome = _seeded(seeds)
    assert outcome.used is True
    assert outcome.reason is None
    assert outcome.reusable > 0
    assert outcome.recomputed > 0
    assert outcome.flagged >= 2
    full = _simulation()

    with seeded.count_calculations() as seeded_counts:
        seeded_outputs = [
            seeded.calculate(variable, period) for variable, period in OUTPUTS
        ]
    with full.count_calculations() as full_counts:
        full_outputs = [
            full.calculate(variable, period) for variable, period in OUTPUTS
        ]

    for (variable, period), actual, expected in zip(
        OUTPUTS,
        seeded_outputs,
        full_outputs,
        strict=True,
    ):
        _assert_identical(actual, expected, f"{variable} {period}")
    seeded_values = _stored_values(seeded)
    full_values = _stored_values(full)
    assert set(seeded_values) <= set(full_values)
    for key, array in seeded_values.items():
        _assert_identical(array, full_values[key], str(key))
    assert _total_formula_runs(seeded_counts) < _total_formula_runs(full_counts)
    assert _formula_runs(seeded_counts, "seed_yearly_contribution") == 0
    assert _formula_runs(seeded_counts, "seed_contribution_doubled") == 0
    assert _formula_runs(seeded_counts, "seed_tax_and_contribution") == 1
    # The branch the recomputed formula makes holds an input that formula
    # set, so what reads it there may be calculated (2.4 · 1's recorder
    # records the formula's key as a read of the input); the income tax
    # there is calculated in any case.
    assert _formula_runs(seeded_counts, "income_tax", "seed_raise") == 1


def test_seed_stored_as_calculated_not_input():
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    value = simulation.calculate("seed_yearly_contribution", YEAR_PERIOD)
    holder = simulation.get_holder("seed_yearly_contribution")
    assert holder.is_derived(YEAR_PERIOD)
    assert YEAR_PERIOD not in [str(period) for period in holder.get_input_periods()]
    assert not any(
        variable == "seed_yearly_contribution"
        for variable, _, _ in getattr(simulation, "_user_input_keys", set())
    )
    assert not value.flags.writeable
    assert not holder.get_array(YEAR_PERIOD).flags.writeable


def _also_on_other_branches(baseline):
    # Values the root never calculated, so each branch stores its own (a
    # value a branch reads from its parent has no array under its path).
    baseline.get_branch("seed_other").calculate(
        "seed_contribution_tripled",
        MONTH_PERIOD,
    )
    baseline.get_branch("baseline").calculate("seed_contribution_tripled", MONTH_PERIOD)


def test_branch_looks_up_seeds_clone_does_not():
    seeds, _ = _recorded(also=_also_on_other_branches)
    assert (
        _key("seed_contribution_tripled", MONTH_PERIOD, ("default", "baseline"))
        in seeds.arrays
    )
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        simulation.get_branch("seed_other").calculate(
            "seed_contribution_tripled",
            MONTH_PERIOD,
        )
        copy = simulation.current_law_simulation()
        copy.calculate("seed_contribution_tripled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_contribution_tripled", "seed_other") == 0
    # The current-law copy is the branch named baseline, and takes no seeds.
    assert _formula_runs(counts, "seed_contribution_tripled", "baseline") == 1
    # A direct clone keeps the branch name but takes no seeds: its own inputs count.
    clone = simulation.clone()
    clone.set_input("salary", MONTH_PERIOD, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        clone.calculate("seed_contribution_doubled", MONTH_PERIOD),
        [0.0, 0.0, 0.0],
    )


def test_branch_created_twice_not_seeded():
    seeds, _ = _recorded(also=_also_on_other_branches)
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        simulation.get_branch("seed_other").calculate(
            "seed_contribution_tripled",
            MONTH_PERIOD,
        )
        del simulation.branches["seed_other"]
        simulation.get_branch("seed_other").calculate(
            "seed_contribution_tripled",
            MONTH_PERIOD,
        )
    assert _formula_runs(counts, "seed_contribution_tripled", "seed_other") == 1


@functools.cache
def _system_copying_simulation_class(copy_top_node):
    """Return a simulation class whose clones get shallow copies of the system.

    Its ``clone`` gives each copy made without ``clone_tax_benefit_system``
    (a branch, say) a shallow copy of the tax-benefit system, as
    policyengine-us's ``SPMSimulationMixin.clone`` does. With
    ``copy_top_node``, the copy also gets a shallow copy of the parameter
    tree's top node, with the same children, as policyengine-us gives each
    traced simulation (``isolate_parameter_tracing``).
    """

    class SystemCopyingSimulation(_simulation_class()):
        # The same signature as core's Simulation.clone.
        def clone(self, debug=False, trace=False, clone_tax_benefit_system=True):  # noqa: FBT002
            cloned = super().clone(
                debug=debug,
                trace=trace,
                clone_tax_benefit_system=clone_tax_benefit_system,
            )
            if not clone_tax_benefit_system:
                system = shallow_copy(cloned.tax_benefit_system)
                if copy_top_node:
                    system.parameters = shallow_copy(system.parameters)
                cloned.tax_benefit_system = system
            return cloned

    return SystemCopyingSimulation


@pytest.mark.parametrize("copy_top_node", [False, True])
def test_a_branch_given_a_shallow_copy_of_the_system_takes_seeds(copy_top_node):
    seeds, _ = _recorded(also=_also_on_other_branches)
    simulation_class = _system_copying_simulation_class(copy_top_node)
    simulation = simulation_class(situation=SITUATION, reform=REFORM)
    assert simulation.attach_seeds(seeds).used
    branch = simulation.get_branch("seed_other")
    assert branch.tax_benefit_system is not simulation.tax_benefit_system
    with simulation.count_calculations() as counts:
        value = branch.calculate("seed_contribution_tripled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_contribution_tripled", "seed_other") == 0
    full = simulation_class(situation=SITUATION, reform=REFORM)
    _assert_identical(
        value,
        full.get_branch("seed_other").calculate(
            "seed_contribution_tripled",
            MONTH_PERIOD,
        ),
    )


@pytest.mark.parametrize("change", ["parameter_tree", "variables"])
def test_a_branch_given_a_copy_with_its_own_tree_or_variables_takes_no_seeds(
    change,
):
    """Passes before the change too, as a guard.

    A copy of the system with a parameter tree of its own, or a mapping of
    variables of its own (which can hold other formulas), is not the system
    the seeds were attached with.
    """
    seeds, _ = _recorded(also=_also_on_other_branches)
    simulation, _ = _seeded(seeds)
    branch = simulation.get_branch("seed_other")
    system = shallow_copy(branch.tax_benefit_system)
    if change == "parameter_tree":
        system.parameters = system.parameters.clone()
    else:
        system.variables = dict(system.variables)
    branch.tax_benefit_system = system
    with simulation.count_calculations() as counts:
        branch.calculate("seed_contribution_tripled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_contribution_tripled", "seed_other") == 1


def test_replacing_a_branch_system_leaves_the_rest_of_the_run_seeded(caplog):
    seeds, _ = _recorded(also=_also_on_other_branches)
    simulation, _ = _seeded(seeds)
    branch = simulation.get_branch("seed_other")
    with caplog.at_level("WARNING", logger=SEEDS_LOGGER):
        # A formula may do this to calculate under other parameters
        # (policyengine-us's New York formulas for the earlier CTC do).
        branch.tax_benefit_system = branch.tax_benefit_system.clone()
    assert "Stopped storing" not in caplog.text
    with simulation.count_calculations() as counts:
        simulation.calculate("seed_yearly_contribution", YEAR_PERIOD)
        branch.calculate("seed_contribution_tripled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_yearly_contribution") == 0
    # The branch's own system is another system: the branch stores no seeds.
    assert _formula_runs(counts, "seed_contribution_tripled", "seed_other") == 1


def test_replacing_the_root_system_stops_the_seeded_run(caplog):
    """Passes before the change too."""
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    with caplog.at_level("WARNING", logger=SEEDS_LOGGER):
        simulation.tax_benefit_system = simulation.tax_benefit_system.clone()
    assert "its tax-benefit system was replaced" in caplog.text
    with simulation.count_calculations() as counts:
        simulation.calculate("seed_yearly_contribution", YEAR_PERIOD)
    assert _formula_runs(counts, "seed_yearly_contribution") == 1


def test_flagged_unchanged_keeps_reader_seeds():
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        value = simulation.calculate("seed_reads_flagged_unchanged", MONTH_PERIOD)
    # The flagged formula is recalculated and compared; its reader keeps its seed.
    assert _formula_runs(counts, "seed_flagged_unchanged") == 1
    assert _formula_runs(counts, "seed_reads_flagged_unchanged") == 0
    _assert_identical(
        value,
        _simulation().calculate("seed_reads_flagged_unchanged", MONTH_PERIOD),
    )


def test_flagged_changed_recalculates_readers():
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        value = simulation.calculate("seed_reads_flagged_changed", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_flagged_changed") == 1
    assert _formula_runs(counts, "seed_reads_flagged_changed") == 1
    np.testing.assert_array_equal(value, [2.0, 2.0, 2.0])


def test_comparison_in_progress_calculates_by_formula():
    recorded, _ = _recorded(
        outputs=(("seed_reads_flagged_reads_doubled", MONTH_PERIOD),),
    )
    flagged_key = _key("seed_flagged_reads_doubled", MONTH_PERIOD)
    doubled_key = _key("seed_contribution_doubled", MONTH_PERIOD)
    # A record in which the doubled contribution also depends on the flagged
    # value that reads it. Looking up the flagged value's reader starts the
    # flagged value's comparison, whose formula looks the doubled
    # contribution up while that comparison runs.
    seeds = _with_key_record(
        recorded,
        doubled_key,
        reads=(*recorded.record.keys[doubled_key].reads, flagged_key),
    )
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        value = simulation.calculate("seed_reads_flagged_reads_doubled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_flagged_reads_doubled") == 1
    assert _formula_runs(counts, "seed_contribution_doubled") == 1
    assert _formula_runs(counts, "seed_reads_flagged_reads_doubled") == 0
    _assert_identical(
        value,
        _simulation().calculate("seed_reads_flagged_reads_doubled", MONTH_PERIOD),
    )


def test_branch_input_after_seed_drops_dependent_seed():
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
    branch = simulation.get_branch("seed_override")
    # The contribution itself was never calculated in the seeded run: only the
    # seed's recorded dependencies say the doubled value read it.
    branch.set_input("social_security_contribution", MONTH_PERIOD, [5.0, 6.0, 7.0])
    np.testing.assert_array_equal(
        branch.calculate("seed_contribution_doubled", MONTH_PERIOD),
        [10.0, 12.0, 14.0],
    )


def test_requires_computation_after_with_seed():
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    value = simulation.calculate("seed_prerequisite_output", MONTH_PERIOD)
    _assert_identical(
        value,
        _simulation().calculate("seed_prerequisite_output", MONTH_PERIOD),
    )


def test_a_seed_counts_as_requested_only_what_it_read_on_its_own_branch():
    """A seed counts as requested only what it read on its own branch.

    A full run counts a variable as requested on the simulation that
    calculated it, so a variable a seed's formula read on another branch
    is not requested where the seed is stored.
    """
    recorded, _ = _recorded(outputs=(("seed_contribution_doubled", MONTH_PERIOD),))
    doubled_key = _key("seed_contribution_doubled", MONTH_PERIOD)
    read_elsewhere = _key("seed_prerequisite", MONTH_PERIOD, ("default", "seed_other"))
    seeds = _with_key_record(
        recorded,
        doubled_key,
        reads=(*recorded.record.keys[doubled_key].reads, read_elsewhere),
    )
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_contribution_doubled") == 0
    with pytest.raises(ValueError, match="requires seed_prerequisite"):
        simulation.calculate("seed_requires_prerequisite", MONTH_PERIOD)


def test_input_set_after_attaching_stops_seeding(caplog):
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    with caplog.at_level("WARNING", logger=SEEDS_LOGGER):
        simulation.set_input("salary", MONTH_PERIOD, [0.0, 0.0, 0.0])
    assert "input" in caplog.text
    np.testing.assert_array_equal(
        simulation.calculate("seed_contribution_doubled", MONTH_PERIOD),
        [0.0, 0.0, 0.0],
    )


def test_an_eternal_value_is_seeded_whatever_period_is_asked():
    seeds, _ = _recorded(outputs=(("seed_person_position", YEAR_PERIOD),))
    assert _key("seed_person_position", ETERNITY) in seeds.arrays
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        value = simulation.calculate("seed_person_position", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_person_position") == 0
    np.testing.assert_array_equal(value, [0, 1, 2])


# Found in review round 1.


def test_core_methods_run_without_the_seeding_attributes(monkeypatch):
    """Core's methods run on a simulation without the seeding attributes.

    policyengine-us's tests run core's method bodies on a simulation class
    of their own, which has none of the attributes seeds add.
    """
    _seeds_module()
    from policyengine_core.simulations import simulation as simulation_module

    for name in ("_seed_source", "_non_writable_stores", "_drop_seeds"):
        monkeypatch.delattr(simulation_module.Simulation, name, raising=False)
    simulation = _simulation()
    simulation.set_input("salary", MONTH_PERIOD, [4000.0, 2500.0, 500.0])
    simulation.calculate("seed_prerequisite_output", MONTH_PERIOD)
    branch = simulation.get_branch("seed_other")
    branch.calculate("seed_contribution_doubled", MONTH_PERIOD)
    simulation.clone()
    simulation.delete_arrays("salary", MONTH_PERIOD)
    simulation.apply_reform(NeutralizeBasicIncome)


@pytest.mark.parametrize("rebuilt", [False, True])
def test_attach_after_the_current_law_copy_was_made(rebuilt):
    """Seeds attach after the current-law copy was made, and made again.

    policyengine-us's constructors read ``baseline``, which makes the
    current-law copy, and then make it again with ``get_branch``.
    """
    seeds, _ = _recorded()
    simulation = _simulation()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        copy = simulation.baseline
    if rebuilt:
        simulation.branches.pop("baseline")
        simulation.baseline = None
        copy_again = simulation.get_branch("baseline")
        copy_again.tax_benefit_system = copy.tax_benefit_system
        simulation.baseline = copy_again
        copy = copy_again
    assert list(simulation.branches) == ["baseline"]
    outcome = simulation.attach_seeds(seeds)
    assert outcome.used
    with simulation.count_calculations() as counts:
        value = simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
        copy.calculate("seed_contribution_doubled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_contribution_doubled") == 0
    # The current-law copy takes no seeds.
    assert _formula_runs(counts, "seed_contribution_doubled", "baseline") == 1
    _assert_identical(
        value,
        _simulation().calculate("seed_contribution_doubled", MONTH_PERIOD),
    )


def test_a_branch_input_drops_only_seeds_whose_records_name_it():
    """A branch input drops only the seeds whose records name it.

    A derived-value mark writes a derived-value record for its variable,
    and a known-periods read writes a derived-value record for the variable
    whose periods were listed. (A key with a no-value mark is not reusable,
    so it is never stored from its seed.)
    """
    record_module = _record_module()
    recorded, _ = _recorded(outputs=(("seed_contribution_doubled", MONTH_PERIOD),))
    doubled_key = _key("seed_contribution_doubled", MONTH_PERIOD)
    seeds = _with_key_record(
        recorded,
        doubled_key,
        store_marks=(record_module.StoreMark(record_module.DERIVED, "salary"),),
        known_periods_reads=(record_module.KnownPeriodsRead(("default",), "rent"),),
    )
    simulation, _ = _seeded(seeds)
    seeded_value = simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
    unrelated = simulation.get_branch("seed_unrelated_input")
    unrelated.set_input("basic_income", MONTH_PERIOD, [1.0, 1.0, 1.0])
    listed = simulation.get_branch("seed_listed_input")
    listed.set_input("rent", MONTH_PERIOD, [1.0, 1.0])
    with simulation.count_calculations() as counts:
        unrelated_value = unrelated.calculate("seed_contribution_doubled", MONTH_PERIOD)
        listed.calculate("seed_contribution_doubled", MONTH_PERIOD)
    assert (
        _formula_runs(counts, "seed_contribution_doubled", "seed_unrelated_input") == 0
    )
    _assert_identical(unrelated_value, seeded_value)
    assert _formula_runs(counts, "seed_contribution_doubled", "seed_listed_input") == 1


def test_a_store_record_mark_drops_a_seed_only_for_an_input_at_its_key():
    """A store-record mark drops a seed only for an input set at its key.

    A store-record mark (the formula wrote a store-history record for
    another key without storing a value there, as policyengine-us's SSI
    input helpers do) writes that record again for the seed: an input a
    branch sets at that key drops the seed, and one set elsewhere does not.
    """
    record_module = _record_module()
    recorded, _ = _recorded(outputs=(("seed_contribution_doubled", MONTH_PERIOD),))
    doubled_key = _key("seed_contribution_doubled", MONTH_PERIOD)
    seeds = _with_key_record(
        recorded,
        doubled_key,
        store_marks=(
            record_module.StoreMark(
                record_module.STORE_RECORD,
                key=_key("basic_income", MONTH_PERIOD),
            ),
        ),
    )
    simulation, _ = _seeded(seeds)
    with simulation.count_calculations() as counts:
        seeded_value = simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_contribution_doubled") == 0
    elsewhere = simulation.get_branch("seed_input_elsewhere")
    elsewhere.set_input("rent", MONTH_PERIOD, [1.0, 1.0])
    at_the_key = simulation.get_branch("seed_input_at_the_recorded_key")
    at_the_key.set_input("basic_income", MONTH_PERIOD, [1.0, 1.0, 1.0])
    with simulation.count_calculations() as counts:
        elsewhere_value = elsewhere.calculate("seed_contribution_doubled", MONTH_PERIOD)
        at_the_key.calculate("seed_contribution_doubled", MONTH_PERIOD)
    assert (
        _formula_runs(counts, "seed_contribution_doubled", "seed_input_elsewhere") == 0
    )
    _assert_identical(elsewhere_value, seeded_value)
    assert (
        _formula_runs(
            counts,
            "seed_contribution_doubled",
            "seed_input_at_the_recorded_key",
        )
        == 1
    )


def test_holder_input_change_stops_seeding(caplog):
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    with caplog.at_level("WARNING", logger=SEEDS_LOGGER):
        simulation.get_holder("salary").set_input(MONTH_PERIOD, [0.0, 0.0, 0.0])
    assert "salary" in caplog.text
    np.testing.assert_array_equal(
        simulation.calculate("seed_contribution_doubled", MONTH_PERIOD),
        [0.0, 0.0, 0.0],
    )


def _raise_contribution_rates(simulation):
    scale = simulation.tax_benefit_system.parameters.taxes.social_security_contribution
    for bracket in scale.brackets:
        bracket.rate.update(period=f"year:{YEAR_PERIOD}:1", value=0.5)


def test_parameter_update_stops_seeding():
    seeds, _ = _recorded()
    simulation, _ = _seeded(seeds)
    branch = simulation.get_branch("seed_other")
    _raise_contribution_rates(simulation)
    full = _simulation()
    _raise_contribution_rates(full)
    expected = full.calculate("seed_contribution_tripled", MONTH_PERIOD)
    _assert_identical(
        simulation.calculate("seed_contribution_doubled", MONTH_PERIOD),
        full.calculate("seed_contribution_doubled", MONTH_PERIOD),
    )
    # Branches made before the update stop too.
    _assert_identical(
        branch.calculate("seed_contribution_tripled", MONTH_PERIOD),
        expected,
    )


def test_recording_for_seeds_keeps_no_removed_branch_alive():
    seeds_module = _seeds_module()
    baseline = _simulation(reform=None)
    with seeds_module.record_for_seeds(baseline):
        branch = baseline.get_branch("seed_temporary")
        branch.calculate("seed_contribution_doubled", MONTH_PERIOD)
        branch_reference = weakref.ref(branch)
        del baseline.branches["seed_temporary"]
        del branch
        gc.collect()
        assert branch_reference() is None


def test_export_leaves_out_strings_holding_nul(tmp_path, caplog):
    with caplog.at_level("WARNING", logger=SEEDS_LOGGER):
        seeds, _ = _recorded(outputs=(("seed_contribution_code", YEAR_PERIOD),))
    assert _key("seed_contribution_code", YEAR_PERIOD) not in seeds.arrays
    assert "seed_contribution_code" in caplog.text
    seeds.save(tmp_path / "seeds.h5")


# Found in review round 2.

SIDE_EFFECTS = ("input_on_its_own_simulation", "inputs_on_a_shared_branch")


def _seeds_with_side_effects(side_effect):
    """Return seeds of a run in which one formula sets an input another reads.

    The formula, which the reform cannot change, sets the input on its own
    simulation, or on a branch another formula calculates on. The record
    says so as the dependency recorder does: an input a formula set read
    what the formula had read, and the formula's own key; an input set on a
    branch is listed in the formula's ``branch_inputs``.
    """
    if side_effect == "input_on_its_own_simulation":
        outputs = (
            ("seed_sets_an_input", MONTH_PERIOD),
            ("seed_reads_the_set_input", MONTH_PERIOD),
        )
        recorded, _ = _recorded(outputs=outputs)
        setter = _key("seed_sets_an_input", MONTH_PERIOD)
        changes = {
            _key("seed_set_by_a_formula", MONTH_PERIOD): {
                "is_input": True,
                "reads": (_key("social_security_contribution", MONTH_PERIOD), setter),
            },
        }
    else:
        outputs = (
            ("seed_makes_a_shared_branch", MONTH_PERIOD),
            ("seed_reads_the_shared_branch", MONTH_PERIOD),
        )
        recorded, _ = _recorded(outputs=outputs)
        setter = _key("seed_makes_a_shared_branch", MONTH_PERIOD)
        branch_salary = _key("salary", MONTH_PERIOD, ("default", "seed_shared"))
        changes = {
            setter: {"branch_inputs": (branch_salary,)},
            branch_salary: {
                "is_input": True,
                "reads": (_key("salary", MONTH_PERIOD), setter),
            },
        }
    return _with_key_records(recorded, changes), outputs, setter


@pytest.mark.parametrize("side_effect", SIDE_EFFECTS)
def test_a_formula_whose_inputs_other_formulas_read_is_calculated(side_effect):
    seeds, outputs, setter = _seeds_with_side_effects(side_effect)
    seeded, outcome = _seeded(seeds)
    assert outcome.used
    with seeded.count_calculations() as counts:
        seeded_values = [
            seeded.calculate(variable, period) for variable, period in outputs
        ]
    full = _simulation()
    for (variable, period), actual in zip(outputs, seeded_values, strict=True):
        _assert_identical(actual, full.calculate(variable, period), variable)
    assert _formula_runs(counts, setter.variable) >= 1


def test_a_formula_that_replaced_a_shared_branch_system_is_calculated():
    record_module = _record_module()
    outputs = (
        ("seed_makes_a_shared_branch", MONTH_PERIOD),
        ("seed_reads_the_shared_branch", MONTH_PERIOD),
    )
    recorded, _ = _recorded(outputs=outputs)
    setter = _key("seed_makes_a_shared_branch", MONTH_PERIOD)
    # The record says the formula replaced the branch's tax-benefit system;
    # the inputs it set are what the other formula's values differ by.
    seeds = _with_key_records(
        recorded,
        {},
        system_changes={
            ("default", "seed_shared"): record_module.SystemChange(
                changed_by=(setter,)
            ),
        },
    )
    seeded, _ = _seeded(seeds)
    with seeded.count_calculations() as counts:
        seeded_values = [
            seeded.calculate(variable, period) for variable, period in outputs
        ]
    full = _simulation()
    for (variable, period), actual in zip(outputs, seeded_values, strict=True):
        _assert_identical(actual, full.calculate(variable, period), variable)
    assert _formula_runs(counts, "seed_makes_a_shared_branch") == 1


def test_a_formula_with_a_branch_only_it_uses_is_seeded():
    """Passes before the change too, as a guard.

    It checks that the rule above leaves a formula seeded when nothing else
    reads the branch it sets inputs on.
    """
    recorded, _ = _recorded(outputs=(("seed_private_branch", MONTH_PERIOD),))
    setter = _key("seed_private_branch", MONTH_PERIOD)
    branch_salary = _key("salary", MONTH_PERIOD, ("default", "seed_private"))
    seeds = _with_key_records(
        recorded,
        {
            setter: {"branch_inputs": (branch_salary,)},
            branch_salary: {
                "is_input": True,
                "reads": (_key("salary", MONTH_PERIOD), setter),
            },
        },
    )
    seeded, _ = _seeded(seeds)
    with seeded.count_calculations() as counts:
        value = seeded.calculate("seed_private_branch", MONTH_PERIOD)
    assert _formula_runs(counts, "seed_private_branch") == 0
    _assert_identical(
        value,
        _simulation().calculate("seed_private_branch", MONTH_PERIOD),
    )


@pytest.mark.parametrize("where", ["on_a_branch", "after_seeding_stopped"])
def test_a_prerequisite_a_seed_read_counts_as_requested(where):
    seeds, _ = _recorded()

    def calculate_requiring_the_prerequisite(simulation):
        simulation.calculate("seed_reads_prerequisite", MONTH_PERIOD)
        if where == "on_a_branch":
            target = simulation.get_branch("seed_other")
        else:
            # An input the caller sets on the root stops the seeding.
            simulation.set_input("rent", MONTH_PERIOD, [1.0, 1.0])
            target = simulation
        return target.calculate("seed_requires_prerequisite", MONTH_PERIOD)

    seeded, _ = _seeded(seeds)
    try:
        value = calculate_requiring_the_prerequisite(seeded)
    except ValueError as error:
        pytest.fail(f"The seeded run raised where a full run does not: {error}")
    _assert_identical(value, calculate_requiring_the_prerequisite(_simulation()))


def _raised_contribution_rates(parameters):
    for bracket in parameters.taxes.social_security_contribution.brackets:
        bracket.rate.update(period=f"year:{YEAR_PERIOD}:1", value=0.5)
    return parameters


class RaiseContributionRates(Reform):
    def apply(self):
        self.modify_parameters(_raised_contribution_rates)


def _also_on_branches_with_systems_of_their_own(baseline):
    baseline.get_branch("seed_own_system", clone_system=True).calculate(
        "seed_contribution_tripled",
        MONTH_PERIOD,
    )
    reformed = baseline.get_branch("seed_reformed", clone_system=True)
    reformed.get_branch("seed_inner").calculate(
        "seed_contribution_tripled",
        MONTH_PERIOD,
    )


@pytest.mark.parametrize(
    "change",
    ["tree_replaced", "branch_system_updated", "branch_reformed"],
)
def test_parameter_changes_after_attaching_stop_seeds(change):
    seeds, _ = _recorded(also=_also_on_branches_with_systems_of_their_own)

    def calculate_after_the_change(simulation):
        if change == "tree_replaced":
            system = simulation.tax_benefit_system
            system.parameters = _raised_contribution_rates(system.parameters.clone())
            return simulation.calculate("seed_contribution_doubled", MONTH_PERIOD)
        if change == "branch_system_updated":
            branch = simulation.get_branch("seed_own_system", clone_system=True)
            _raised_contribution_rates(branch.tax_benefit_system.parameters)
            branch.drop_computed_arrays()
            return branch.calculate("seed_contribution_tripled", MONTH_PERIOD)
        reformed = simulation.get_branch("seed_reformed", clone_system=True)
        inner = reformed.get_branch("seed_inner")
        reformed.apply_reform(RaiseContributionRates)
        return inner.calculate("seed_contribution_tripled", MONTH_PERIOD)

    seeded, _ = _seeded(seeds)
    _assert_identical(
        calculate_after_the_change(seeded),
        calculate_after_the_change(_simulation()),
    )


def test_a_spiral_in_a_seeded_run_does_not_stop_seeding(caplog):
    seeds, _ = _recorded(
        outputs=(
            ("seed_spiral", MONTH_PERIOD),
            ("seed_contribution_doubled", MONTH_PERIOD),
        ),
    )
    seeded, _ = _seeded(seeds)
    with (
        caplog.at_level("WARNING", logger=SEEDS_LOGGER),
        seeded.count_calculations() as counts,
    ):
        spiral = seeded.calculate("seed_spiral", MONTH_PERIOD)
        doubled = seeded.calculate("seed_contribution_doubled", MONTH_PERIOD)
    assert "Stopped storing" not in caplog.text
    assert _formula_runs(counts, "seed_contribution_doubled") == 0
    full = _simulation()
    _assert_identical(spiral, full.calculate("seed_spiral", MONTH_PERIOD))
    _assert_identical(
        doubled,
        full.calculate("seed_contribution_doubled", MONTH_PERIOD),
    )
