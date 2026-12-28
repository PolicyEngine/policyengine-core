"""Old parameter paths a country package declares, and paths it removed.

A country's system class lists the old paths of renamed parameters in
``parameter_aliases`` and the paths that are gone in ``removed_parameters``.
Every read and write of an old path reaches the current parameter, and a removed
path raises an error with the country's message. Neither is in the tree's
``children``, so nothing that walks the tree meets them.

The system here has the three shapes policyengine-uk declares: a single value
that moved into a scale's bracket, whose old folder now holds only a README; a
folder that was renamed; and a removed parameter whose path is now a folder.
"""

import copy
import multiprocessing
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from policyengine_core import parameters
from policyengine_core._public_names.deprecation import CoreDeprecationWarning
from policyengine_core.country_template import entities as template_entities
from policyengine_core.errors import ParameterNotFoundError
from policyengine_core.parameters import (
    Parameter,
    ParameterChange,
    ParameterNode,
    UpratingRule,
    get_parameter,
    uprate_parameters,
)
from policyengine_core.reforms import Reform, set_parameter
from policyengine_core.taxbenefitsystems import ParameterStep, TaxBenefitSystem
from policyengine_core.tracers import (
    FullTracer,
    TracingParameterNode,
    TracingParameterNodeAtInstant,
)
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE

# Read when a test runs, so that each test fails on its own without the change.
core_parameters: Any = parameters

INSTANT = "2020-01-01"

RATE = "gov.insurance.class_1.employee_scale[1].rate"
OLD_RATE = "gov.insurance.class_1.rates.employee.main"
RESPONSES = "gov.simulation.labour_supply_responses"
OLD_RESPONSES = "gov.simulation.labor_supply_responses"
INCOME_ELASTICITY = f"{RESPONSES}.elasticities.income"
OLD_INCOME_ELASTICITY = f"{OLD_RESPONSES}.elasticities.income"
SCALE = "gov.insurance.class_1.employee_scale"
OLD_SCALE = "gov.insurance.employee_scale"

ALIASES = {OLD_RATE: RATE, OLD_RESPONSES: RESPONSES, OLD_SCALE: SCALE}

REMOVED_SWITCH = f"{RESPONSES}.published_elasticities"
REMOVED_AGE = "gov.pension.age.male"
REMOVED = {
    REMOVED_SWITCH: "Nothing read it.",
    REMOVED_AGE: "Change gov.pension.age.by_birth_date instead.",
}

FILES = {
    "gov/insurance/class_1/employee_scale.yaml": """
brackets:
  - threshold: {values: {2015-01-01: 0}}
    rate: {values: {2015-01-01: 0}}
  - threshold: {values: {2015-01-01: 100}}
    rate: {values: {2015-01-01: 0.12}}
  - threshold: {values: {2015-01-01: 900}}
    rate: {values: {2015-01-01: 0.02}}
""",
    "gov/insurance/class_1/rates/README.md": "# Rates\n",
    "gov/insurance/class_1/rates/employee/README.md": "# Employee rates\n",
    "gov/simulation/labour_supply_responses/elasticities/income.yaml": (
        "values: {2015-01-01: 0.5}\n"
    ),
    "gov/pension/age/by_birth_date.yaml": "values: {2015-01-01: 66}\n",
    "gov/pension/age/male/before_1953.yaml": "values: {2015-01-01: 65}\n",
}


def keep_a_copy(system) -> None:
    system.parameters.add_child("current_law", system.parameters.clone())


KEEPS_A_COPY = (ParameterStep("keep_a_copy", keep_a_copy, after="load"),)


def build_system(directory, files=(), reform=None, **declared) -> Any:
    """Return a system whose files are ``FILES``, with ``files`` added."""
    for file_name, text in {**FILES, **dict(files)}.items():
        file_path = directory / file_name
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(text)

    class System(TaxBenefitSystem):
        entities = template_entities.entities
        parameters_dir = str(directory)
        parameter_aliases = declared.get("aliases", {})
        removed_parameters = declared.get("removed", {})
        parameter_steps = declared.get("steps", ())
        skipped_parameter_steps = declared.get("skipped", ())
        preprocess_parameters = declared.get(
            "preprocess", TaxBenefitSystem.preprocess_parameters
        )

    return System(reform=reform)


@pytest.fixture
def system(tmp_path) -> Any:
    return build_system(tmp_path, aliases=ALIASES, removed=REMOVED)


def pickled_copy(value) -> Any:
    """Return ``value`` as a worker process would get it: pickled and read back."""
    pickled = pickle.dumps(value)
    received, sent = multiprocessing.Pipe(duplex=False)
    # Sent from another thread, because a pipe can hold as little as 8 KiB: with
    # nothing reading it yet, sending more than that would never end.
    with received, sent, ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(sent.send_bytes, pickled)
        return received.recv()


def read_attributes(node, path) -> Any:
    """Return what reading each part of ``path`` as an attribute gives."""
    for name in path.split("."):
        node = getattr(node, name)
    return node


def read_items(node, path) -> Any:
    """Return what reading each part of ``path`` as an item gives."""
    for name in path.split("."):
        node = node[name]
    return node


READS = {
    "get_child": lambda system, path: system.parameters.get_child(path)(INSTANT),
    "get_child of a folder": lambda system, path: system.parameters.gov.get_child(
        path.removeprefix("gov.")
    )(INSTANT),
    "get_parameter": lambda system, path: get_parameter(system.parameters, path)(
        INSTANT
    ),
    "attribute": lambda system, path: read_attributes(system.parameters, path)(INSTANT),
    "attribute at an instant": lambda system, path: read_attributes(
        system.parameters(INSTANT), path
    ),
    "item at an instant": lambda system, path: read_items(
        system.parameters(INSTANT), path
    ),
    "parameters of the system at an instant": lambda system, path: read_attributes(
        system.get_parameters_at_instant(INSTANT), path
    ),
}


class ListingTracer(FullTracer):
    """Lists each parameter read's path and value, in ``reads``."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[tuple[str, Any]] = []

    def record_parameter_access(self, parameter, period, branch_name, value):
        self.reads.append((parameter, value))


def reformed(system, reform: Any) -> Any:
    """Return ``system`` changed by a reform class, or a dictionary of changes."""
    if isinstance(reform, dict):
        reform = Reform.from_dict(reform)
    return reform(system)


def reform_that_updates(path, value):
    class Update(Reform):
        def apply(self):
            read_attributes(self.parameters, path).update(
                start="2020-01-01", value=value
            )

    return Update


def updated_in_place(system, path, value):
    read_attributes(system.parameters, path).update(start="2020-01-01", value=value)
    return system


def modified_by_dictionary(system, path, value):
    return system.modify_parameters({path: {"2020": value}})


WRITES = {
    "update": updated_in_place,
    "update in a reform": lambda system, path, value: reformed(
        system, reform_that_updates(path, value)
    ),
    "reform dictionary": lambda system, path, value: reformed(
        system, {path: {"2020-01-01": value}}
    ),
    "set_parameter": lambda system, path, value: reformed(
        system, set_parameter(path, value, start="2020-01-01")
    ),
    "modify_parameters with a dictionary": modified_by_dictionary,
}


@pytest.mark.parametrize("way", [*READS, *WRITES])
def test_alias_reads_and_writes_the_target(system, way):
    if way in READS:
        assert READS[way](system, OLD_RATE) == 0.12
        assert READS[way](system, OLD_INCOME_ELASTICITY) == 0.5
        return

    for old_path, path in (
        (OLD_RATE, RATE),
        (OLD_INCOME_ELASTICITY, INCOME_ELASTICITY),
    ):
        changed = WRITES[way](system, old_path, 0.25)

        assert changed.parameters.get_child(path)(INSTANT) == 0.25
        for read in READS.values():
            assert read(changed, old_path) == 0.25


@pytest.mark.parametrize("way", READS)
def test_an_old_path_follows_a_write_to_the_current_one(system, way):
    """A folder's cached node at an instant must not keep the old path's value.

    A write clears the caches above the current parameter, and the folder that
    held the old path is not above it.
    """
    changed = reformed(system, {RATE: {"2020-01-01": 0.2}})
    assert READS[way](changed, OLD_RATE) == 0.2

    changed.parameters.get_child(RATE).update(start="2020-01-01", value=0.3)
    changed._parameters_at_instant_cache.clear()

    for read in READS.values():
        assert read(changed, OLD_RATE) == 0.3
        assert read(system, OLD_RATE) == 0.12


def test_an_alias_of_a_scale_reaches_its_brackets(system):
    tree = system.parameters

    assert tree.get_child(OLD_SCALE) is tree.get_child(SCALE)
    assert tree.get_child(f"{OLD_SCALE}[2].threshold") is tree.get_child(
        f"{SCALE}[2].threshold"
    )
    assert tree(INSTANT).gov.insurance.employee_scale.thresholds == [0, 100, 900]


def test_a_missing_name_gives_the_error_it_gave_before(system, tmp_path):
    undeclared = build_system(tmp_path)

    for tree in (system.parameters, undeclared.parameters):
        with pytest.raises(AttributeError) as error:
            _ = tree.gov.missing
        assert str(error.value) == "'ParameterNode' object has no attribute 'missing'"
        with pytest.raises(
            ValueError,
            match=r"^Could not find the parameter gov.missing.a \(failed at missing\)",
        ):
            tree.get_child("gov.missing.a")
        with pytest.raises(ParameterNotFoundError, match=r"'gov\[missing\]' was not"):
            _ = tree(INSTANT).gov.missing
        with pytest.raises(KeyError, match="missing"):
            _ = tree(INSTANT).gov["missing"]
        assert not hasattr(tree, "missing")


def test_a_name_missing_below_an_old_path_names_the_current_folder(system):
    with pytest.raises(ValueError, match=r"failed at missing"):
        system.parameters.get_child(f"{OLD_RESPONSES}.missing")
    with pytest.raises(ParameterNotFoundError, match=r"labour_supply_responses\["):
        read_attributes(system.parameters(INSTANT), f"{OLD_RESPONSES}.missing")


def test_an_old_path_has_no_value_before_the_target_starts(system):
    early = system.parameters("2000-01-01").gov.insurance.class_1.rates.employee

    with pytest.raises(ParameterNotFoundError):
        _ = early.main
    with pytest.raises(KeyError):
        _ = early["main"]


REMOVED_READS = {
    "get_child": lambda system, path: system.parameters.get_child(path),
    "get_parameter": lambda system, path: get_parameter(system.parameters, path),
    "attribute": lambda system, path: read_attributes(system.parameters, path),
    "attribute at an instant": READS["attribute at an instant"],
    "item at an instant": READS["item at an instant"],
    "reform dictionary": lambda system, path: reformed(
        system, {path: {"2020-01-01": True}}
    ),
}


@pytest.mark.parametrize("caught", [ValueError, AttributeError])
@pytest.mark.parametrize("way", REMOVED_READS)
def test_removed_path_gives_the_declared_message(system, way, caught):
    old_folder_path = REMOVED_SWITCH.replace(RESPONSES, OLD_RESPONSES)
    for path in (REMOVED_SWITCH, old_folder_path, f"{REMOVED_SWITCH}.below"):
        with pytest.raises(caught) as error:
            REMOVED_READS[way](system, path)

        assert type(error.value) is core_parameters.RemovedParameterError
        assert str(error.value) == (
            f"The parameter {REMOVED_SWITCH} has been removed. Nothing read it."
        )


def test_a_removed_folder_keeps_its_children(system):
    tree = system.parameters
    child = f"{REMOVED_AGE}.before_1953"

    assert tree.get_child(child)(INSTANT) == 65
    assert read_attributes(tree, child)(INSTANT) == 65
    assert read_attributes(tree(INSTANT), child) == 65
    assert core_parameters.resolve_parameter_path(system, child) == child
    for read in (
        lambda: tree.get_child(REMOVED_AGE),
        lambda: get_parameter(tree, REMOVED_AGE),
        lambda: tree.gov.pension.age.male.update(start="2020-01-01", value=66),
        lambda: tree.gov.pension.age.male.values_list,
        lambda: core_parameters.resolve_parameter_path(system, REMOVED_AGE),
    ):
        with pytest.raises(ValueError, match="by_birth_date instead"):
            read()


def test_a_removed_parameter_error_survives_pickling(system):
    with pytest.raises(ValueError, match="Nothing read it") as error:
        system.parameters.get_child(REMOVED_SWITCH)

    copied = pickled_copy(error.value)

    assert type(copied) is core_parameters.RemovedParameterError
    assert str(copied) == str(error.value)
    assert copied.name == REMOVED_SWITCH


def test_descendants_skip_aliases(system, tmp_path):
    undeclared = build_system(tmp_path)

    def names(tree):
        return [descendant.name for descendant in tree.get_descendants()]

    assert names(system.parameters) == names(undeclared.parameters)
    for tree in (system.parameters, system.parameters.clone()):
        employee = tree.gov.insurance.class_1.rates.employee
        assert employee.main(INSTANT) == 0.12
        assert employee.children == {}
        assert "labor_supply_responses" not in tree.gov.simulation.children
        at_instant = tree(INSTANT).gov
        assert at_instant.simulation.labor_supply_responses is not None
        assert list(at_instant.simulation) == ["labour_supply_responses"]
        assert "labor_supply_responses" not in dir(at_instant.simulation)


def test_alias_below_an_empty_folder(system):
    folder: Any = system.parameters.gov.insurance.class_1.rates.employee

    assert folder.children == {}
    assert folder.main is system.parameters.get_child(RATE)
    assert system.parameters(INSTANT).gov.insurance.class_1.rates.employee.main == 0.12


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        ({"aliases": {"gov.old": "gov.missing"}}, "gov.missing, which isn't"),
        ({"aliases": {"gov.pension.age": "gov.simulation"}}, "gov.pension.age is in"),
        (
            {"aliases": {"gov.older": "gov.old", "gov.old": "gov.pension"}},
            "gov.old, which is itself an old path",
        ),
        (
            {"aliases": {"gov.older": "gov.old.age", "gov.old": "gov.pension"}},
            "gov.old.age, which is itself below an old path",
        ),
        ({"aliases": {"gov.lost.old": "gov.pension"}}, "folder gov.lost, which isn't"),
        (
            {"aliases": {f"{SCALE}.old": "gov.pension"}},
            f"folder {SCALE}, which isn't",
        ),
        (
            {"aliases": {"gov.old[1]": f"{SCALE}[1]"}},
            "gov.old[1] names a scale's bracket",
        ),
        (
            {"aliases": {"gov.old[0": "gov.pension"}},
            "gov.old[0 names a scale's bracket",
        ),
        (
            {"removed": {f"{SCALE}[7].rate": "The top band has gone."}},
            f"{SCALE}[7].rate names a scale's bracket",
        ),
        (
            {"aliases": {**ALIASES, f"{OLD_RESPONSES}.old": RATE}},
            f"declares as an old path. Declare {RESPONSES}.old instead",
        ),
        (
            {"aliases": ALIASES, "removed": {f"{OLD_RESPONSES}.elasticities.old": ""}},
            f"declares as an old path. Declare {RESPONSES}.elasticities.old instead",
        ),
        (
            {"aliases": {"gov.old": "gov.pension"}, "removed": {"gov.old": "Gone."}},
            "gov.old is declared both",
        ),
        (
            {"aliases": {"gov.old": REMOVED_AGE}, "removed": REMOVED},
            f"{REMOVED_AGE}, which is declared removed",
        ),
        (
            {"removed": {"gov.pension.age.by_birth_date": "Gone."}},
            "gov.pension.age.by_birth_date is declared removed, but it is still",
        ),
        (
            {"removed": {SCALE: "Gone."}},
            f"{SCALE} is declared removed, but it is still",
        ),
        # A read by either is recorded as written, and a change to the bracket
        # under its own path would not match it.
        (
            {"aliases": {"gov.old": f"{SCALE}[-2].rate"}},
            f"{SCALE}[-2].rate, which isn't written",
        ),
        (
            {"aliases": {"gov.old": f"{SCALE}[1.rate"}},
            f"{SCALE}[1.rate, which isn't written",
        ),
        ({"aliases": {".old": "gov.pension"}}, ".old has an empty name"),
        ({"removed": {"": "Gone."}}, "has an empty name"),
        (
            {"aliases": {"current_law.gov.old": "gov.pension"}, "steps": KEEPS_A_COPY},
            "current_law.gov.old is in current_law, a copy",
        ),
        (
            {"removed": {"current_law.gov.pension.age": ""}, "steps": KEEPS_A_COPY},
            "current_law.gov.pension.age is in current_law, a copy",
        ),
    ],
)
def test_a_wrong_declaration_is_refused(tmp_path, declared, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        build_system(tmp_path, **declared)


def test_a_wrong_declaration_is_refused_when_a_reform_is_given(tmp_path):
    with pytest.raises(ValueError, match=r"gov\.missing, which isn't"):
        build_system(
            tmp_path,
            aliases={"gov.old": "gov.missing"},
            reform={RATE: {"2020-01-01": 0.2}},
        )


def test_an_old_path_can_stand_for_what_the_last_step_adds(tmp_path):
    def add_forecasts(system):
        forecasts = ParameterNode("forecasts", data={"prices": {"2015-01-01": 3}})
        system.parameters.add_child("forecasts", forecasts)

    system = build_system(
        tmp_path,
        aliases={"gov.prices": "forecasts.prices"},
        steps=(ParameterStep("add", add_forecasts, after="add_abolition_switches"),),
    )

    assert system.parameters.gov.prices(INSTANT) == 3


def test_a_step_that_returns_another_tree_keeps_the_old_paths(tmp_path):
    def load_again(system):
        system.parameters = ParameterNode("", directory_path=str(tmp_path))

    system = build_system(
        tmp_path,
        aliases=ALIASES,
        removed=REMOVED,
        steps=(ParameterStep("load_again", load_again, after="load"),),
    )

    assert system.parameters.get_child(OLD_RATE)(INSTANT) == 0.12
    with pytest.raises(ValueError, match="Nothing read it"):
        system.parameters.get_child(REMOVED_SWITCH)


def with_another_top_node(tree) -> ParameterNode:
    """Return a new tree that holds the members of ``tree``."""
    top_node = ParameterNode("", data={})
    for name, member in tree.children.items():
        top_node.add_child(name, member)
    return top_node


def raise_prices(tree) -> ParameterNode:
    tree.gov.prices.update(start="2016-01-01", value=3)
    return with_another_top_node(tree)


class ReturnsAnotherTree(Reform):
    def apply(self):
        self.modify_parameters(raise_prices)


class ReturnsAnotherTreeFirst(Reform):
    def apply(self):
        self.modify_parameters(with_another_top_node)
        cast("Any", self.parameters).gov.old_prices.update(start="2016-01-01", value=3)


class SetsAnotherTree(Reform):
    def apply(self):
        self.parameters = raise_prices(self.parameters)


@pytest.mark.parametrize(
    "reform",
    [
        ReturnsAnotherTree,
        ReturnsAnotherTreeFirst,
        SetsAnotherTree,
        (ReturnsAnotherTree, {"gov.old_prices": {"2016-01-01": 3}}),
        (SetsAnotherTree, {"gov.old_prices": {"2016-01-01": 3}}),
    ],
)
def test_a_reform_that_puts_another_tree_in_place_keeps_the_old_paths(tmp_path, reform):
    removed = {"gov.gone": "Nothing read it."}

    system = build_growing_system(tmp_path, reform, removed=removed)

    assert in_three_years(system, "gov.old_prices") == [1, 3, 3]
    assert in_three_years(system, "gov.a_grown") == [100, 300, 300]
    assert in_three_years(system, "gov.a_calculated") == [2, 6, 6]
    with pytest.raises(core_parameters.RemovedParameterError, match="Nothing read it"):
        system.parameters.get_child("gov.gone")


@pytest.mark.parametrize("reform", [ReturnsAnotherTree, SetsAnotherTree])
def test_a_reform_of_a_built_system_that_puts_another_tree_in_place(tmp_path, reform):
    system = reformed(build_growing_system(tmp_path), reform)

    assert in_three_years(system, "gov.old_prices") == [1, 3, 3]


def test_a_step_that_runs_again_and_replaces_the_tree_keeps_the_old_paths(tmp_path):
    def replace_tree(system, changed_paths):
        system.parameters = with_another_top_node(system.parameters)

    system = build_system(
        tmp_path,
        aliases=ALIASES,
        steps=(
            ParameterStep(
                "replace_tree",
                replace_tree,
                after="backdate",
                runs_again_after_changes=True,
            ),
        ),
        reform={OLD_RATE: {"2020-01-01": 0.3}},
    )

    assert system.parameters.get_child(OLD_RATE)(INSTANT) == 0.3


def test_a_country_can_load_its_parameters_in_a_later_step(tmp_path):
    def prepare(system):
        assert system.parameters is None

    def load(system):
        system.load_parameters(system.parameters_dir)

    system = build_system(
        tmp_path,
        skipped=("load",),
        steps=(
            ParameterStep("prepare", prepare, after="load"),
            ParameterStep("load_later", load, after="prepare"),
        ),
    )

    assert system.parameters.get_child(RATE)(INSTANT) == 0.12


def test_every_wrong_declaration_is_named(tmp_path):
    with pytest.raises(ValueError, match=r"gov\.first") as error:
        build_system(
            tmp_path,
            aliases={"gov.first": "gov.missing", "gov.second": "gov.missing"},
        )

    assert "gov.second" in str(error.value)


def test_a_system_that_loads_its_own_parameters_can_check_them(tmp_path):
    build_system(tmp_path)

    def load(**declared):
        class System(TaxBenefitSystem):
            entities = template_entities.entities
            parameter_aliases = declared.get("aliases", {})

            def __init__(self):
                super().__init__()
                self.load_parameters(str(tmp_path))

        return System()

    core_parameters.check_parameter_paths(load())
    core_parameters.check_parameter_paths(load(aliases=ALIASES))
    with pytest.raises(ValueError, match=r"gov\.missing, which isn't"):
        core_parameters.check_parameter_paths(load(aliases={"gov.old": "gov.missing"}))


def test_declarations_that_the_parameters_do_not_have_are_refused(system):
    """Parameters set without ``load_parameters`` have no old paths."""
    system.parameters = ParameterNode("", data={"gov": {"new": {"2015-01-01": 1}}})

    with pytest.raises(ValueError, match="load_parameters"):
        core_parameters.check_parameter_paths(system)


def test_a_reform_that_loads_the_parameters_again_keeps_the_old_paths(system):
    class Reload(Reform):
        def apply(self):
            self.load_parameters(system.parameters_dir)

    reloaded = reformed(system, Reload)

    assert reloaded.parameters.get_child(OLD_RATE)(INSTANT) == 0.12
    assert reloaded.parameter_aliases == ALIASES
    assert reloaded.removed_parameters == REMOVED


@pytest.mark.parametrize(
    "copied", [copy.deepcopy, pickled_copy], ids=["deepcopy", "pickle"]
)
def test_a_reforms_declarations_can_be_copied(tmp_path, copied):
    """A country can declare its paths in a mapping that can't be copied."""
    system = build_system(
        tmp_path,
        aliases=MappingProxyType(ALIASES),
        removed=MappingProxyType(REMOVED),
    )
    reform = reformed(system, {RATE: {"2020": 0.3}})

    assert copied(reform.parameter_aliases) == ALIASES
    assert copied(reform.removed_parameters) == REMOVED


def test_a_reform_of_a_system_without_declarations_has_none(system):
    """A reform's baseline can be any object with what a reform reads of it."""
    baseline = SimpleNamespace(
        entities=system.entities,
        parameters=ParameterNode("", data={"gov": {"new": {"2015-01-01": 1}}}),
        variables=system.variables,
        decomposition_file_path=None,
        index_reading_day=(1, 1),
    )

    reform = reformed(baseline, reform_that_updates("gov.new", 2))

    assert reform.parameters.gov.new(INSTANT) == 2
    assert reform.parameter_aliases == {}
    assert reform.removed_parameters == {}


@pytest.mark.parametrize("replaced", [False, True])
def test_old_paths_are_read_at_a_date_the_preprocessing_step_read(tmp_path, replaced):
    """A node at an instant is kept, and so is what it found declared."""

    def preprocess(_system, tree):
        assert read_attributes(tree(INSTANT), OLD_RATE) == 0.12
        if replaced:
            return ParameterNode("", directory_path=str(tmp_path))
        return tree

    system = build_system(
        tmp_path, aliases=ALIASES, removed=REMOVED, preprocess=preprocess
    )

    assert read_attributes(system.parameters(INSTANT), OLD_RATE) == 0.12
    with pytest.raises(ValueError, match="Nothing read it"):
        read_attributes(system.parameters(INSTANT), REMOVED_SWITCH)


def test_a_reform_given_to_the_constructor_can_use_an_old_path(tmp_path):
    """The declarations are the country's, so a reform can't make them wrong."""

    class AddsAtOldPath(Reform):
        def apply(self):
            added = Parameter(OLD_RATE, data={"values": {"2015-01-01": 0.4}})
            tree: Any = self.parameters
            tree.gov.insurance.class_1.rates.employee.add_child("main", added)

    system = build_system(tmp_path, reform=AddsAtOldPath, aliases=ALIASES)

    assert system.parameters.get_child(OLD_RATE)(INSTANT) == 0.4
    assert system.parameters.get_child(RATE)(INSTANT) == 0.12


def test_an_old_path_in_a_copy_kept_in_the_tree_reaches_the_copy(system):
    """policyengine-uk keeps its current-law parameters in the tree it reforms."""
    tree = system.parameters
    tree.add_child("current_law", tree.clone())
    tree.get_child(RATE).update(start="2015-01-01", value=0.2)
    old_path, path = f"current_law.{OLD_RATE}", f"current_law.{RATE}"

    for read in READS.values():
        if read is not READS["get_child of a folder"]:
            assert read(system, old_path) == 0.12
            assert read(system, OLD_RATE) == 0.2
    assert core_parameters.resolve_parameter_path(system, old_path) == path
    with pytest.raises(ValueError, match="Nothing read it"):
        tree.get_child(f"current_law.{REMOVED_SWITCH}")

    changed = reformed(system, {old_path: {"2020-01-01": 0.9}})
    assert changed.parameters.get_child(path)(INSTANT) == 0.9
    assert changed.parameters.get_child(RATE)(INSTANT) == 0.2


def test_an_old_name_below_an_alias_of_a_copy_reaches_the_copy(tmp_path):
    before = "gov.before"
    system = build_system(
        tmp_path, aliases={**ALIASES, before: "current_law.gov"}, steps=KEEPS_A_COPY
    )
    old_path = OLD_RATE.replace("gov", before, 1)
    changed = reformed(system, {RATE: {"2015-01-01": 0.2}})

    for read in READS.values():
        assert read(changed, old_path) == 0.12
        assert read(changed, OLD_RATE) == 0.2
    assert core_parameters.resolve_parameter_path(changed, old_path) == (
        f"current_law.{RATE}"
    )
    changed.parameters.get_child(old_path).update(start="2015-01-01", value=0.9)
    assert changed.parameters.get_child(f"current_law.{RATE}")(INSTANT) == 0.9
    assert changed.parameters.get_child(RATE)(INSTANT) == 0.2


def test_the_deprecated_baseline_has_the_old_paths(system):
    changed = reformed(system, {RATE: {"2015-01-01": 0.2}})

    with pytest.warns(CoreDeprecationWarning):
        law = changed.parameters.baseline
    with pytest.warns(CoreDeprecationWarning):
        law_at_instant = changed.parameters(INSTANT).baseline

    assert read_attributes(law, OLD_RATE)(INSTANT) == 0.12
    assert read_attributes(law_at_instant, OLD_RATE) == 0.12
    assert read_attributes(changed.parameters(INSTANT), OLD_RATE) == 0.2
    with pytest.raises(ValueError, match="Nothing read it"):
        law.get_child(REMOVED_SWITCH)


def test_a_parameter_in_a_copy_grows_with_the_copys_index():
    tree: Any = ParameterNode(
        "",
        data={
            "gov": {
                "prices": {"values": {"2015-01-01": 1, "2020-01-01": 2}},
                "benefit": {
                    "values": {"2015-01-01": 100},
                    "metadata": {"uprating": "gov.old_prices"},
                },
            }
        },
    )
    tree.parameter_aliases = core_parameters.ParameterAliases(
        {"gov.old_prices": "gov.prices"}, {}
    )
    tree.add_child("current_law", tree.clone())
    tree.gov.prices.update(start="2020-01-01", value=5)

    uprate_parameters(tree)

    assert tree.gov.benefit(INSTANT) == 500
    assert tree.current_law.gov.benefit(INSTANT) == 200


def test_a_child_added_at_an_old_path_is_read_in_its_place(system):
    tree = system.parameters
    added = Parameter(OLD_RATE, data={"values": {"2015-01-01": 0.4}})

    tree.gov.insurance.class_1.rates.employee.add_child("main", added)

    assert tree.get_child(OLD_RATE) is added
    assert core_parameters.resolve_parameter_path(system, OLD_RATE) == OLD_RATE
    for way in ("attribute", "attribute at an instant", "item at an instant"):
        assert READS[way](system, OLD_RATE) == 0.4


def test_resolve_parameter_path_gives_the_current_path(system, tmp_path):
    for path, current in (
        (OLD_RATE, RATE),
        (OLD_RESPONSES, RESPONSES),
        (OLD_INCOME_ELASTICITY, INCOME_ELASTICITY),
        (f"{OLD_SCALE}[2].threshold", f"{SCALE}[2].threshold"),
        (RATE, RATE),
        # Left as given, for the caller to report.
        ("gov.missing", "gov.missing"),
        (f"{OLD_RESPONSES}.missing", f"{OLD_RESPONSES}.missing"),
        (f"{SCALE}[7].rate", f"{SCALE}[7].rate"),
    ):
        assert core_parameters.resolve_parameter_path(system, path) == current

    undeclared = build_system(tmp_path)
    assert core_parameters.resolve_parameter_path(undeclared, OLD_RATE) == OLD_RATE
    reform = reformed(system, {RATE: {"2020-01-01": 0.2}})
    assert core_parameters.resolve_parameter_path(reform, OLD_RATE) == RATE


@pytest.mark.parametrize("paths", [(OLD_RATE, RATE), (RATE, OLD_RATE)])
def test_changes_through_two_paths_apply_in_the_order_given(system, paths):
    first, second = paths

    same_start = {first: {"2020-01-01": 0.2}, second: {"2020-01-01": 0.3}}
    two_starts = {first: {"2022-01-01": 0.2}, second: {"2020-01-01": 0.3}}
    no_date = {first: {"2022-01-01": 0.2}, second: 0.3}

    rate = reformed(system, same_start).parameters.get_child(RATE)
    assert rate("2020-01-01") == 0.3
    # As for two dates of one path, a later start is never overwritten.
    rate = reformed(system, two_starts).parameters.get_child(RATE)
    assert (rate("2020-01-01"), rate("2022-01-01")) == (0.3, 0.2)
    rate = reformed(system, no_date).parameters.get_child(RATE)
    assert (rate("2020-01-01"), rate("2022-01-01")) == (0.3, 0.3)


def test_a_change_that_another_path_replaces_is_checked(system):
    changes = {OLD_RATE: {"year:2022:0": 0.2}, RATE: 0.3}

    with pytest.raises(ValueError, match="must be positive"):
        reformed(system, changes)


def test_every_period_is_read_before_any_value_is_checked(system):
    changes = {
        RATE: {"2022-01-01": {"not": "a value"}},
        OLD_INCOME_ELASTICITY: {"x": 1},
    }

    with pytest.raises(ValueError, match="'x'"):
        reformed(system, changes)


def test_parameter_changes_can_name_an_old_path(system):
    reform = Reform.from_changes(
        [
            ParameterChange(OLD_RATE, "2022-01-01", value=0.2),
            ParameterChange(RATE, "2020-01-01", "2022-12-31", value=0.3),
            ParameterChange(OLD_INCOME_ELASTICITY, "2020-01-01", value=0.7),
        ]
    )

    tree = reformed(system, reform).parameters

    rate = tree.get_child(RATE)
    # In the order given, whichever path each change names.
    assert [rate(f"{year}-01-01") for year in (2019, 2020, 2022, 2023)] == [
        0.12,
        0.3,
        0.3,
        0.2,
    ]
    assert {change.path for change in rate.reform_values} == {RATE}
    assert tree.get_child(INCOME_ELASTICITY)(INSTANT) == 0.7
    removed = Reform.from_changes([ParameterChange(REMOVED_SWITCH, INSTANT, value=1)])
    with pytest.raises(ValueError, match="Nothing read it"):
        reformed(system, removed)


def test_two_spellings_of_a_bracket_apply_in_turn_without_aliases(tmp_path):
    undeclared = build_system(tmp_path)
    changes = {
        f"{SCALE}[1].rate": {"2022-01-01": 0.5},
        f"{SCALE}[-2].rate": {"2020-01-01": 0.6},
    }

    rate = reformed(undeclared, changes).parameters.get_child(RATE)

    assert (rate("2020-01-01"), rate("2022-01-01")) == (0.6, 0.6)


GROWTH_FILES = {
    # Named so that the parameter is reached before both indexes.
    "gov/a_benefit.yaml": (
        "values: {2015-01-01: 100}\nmetadata: {uprating: gov.old_index}\n"
    ),
    "gov/index.yaml": "description: Government\n",
    "gov/prices.yaml": "values: {2015-01-01: 1}\nmetadata: {uprating: gov.wages}\n",
    "gov/wages.yaml": "values: {2015-01-01: 1, 2016-01-01: 2}\n",
}


def test_a_parameter_grows_with_an_index_named_by_its_old_path(tmp_path):
    system = build_system(
        tmp_path, files=GROWTH_FILES, aliases={"gov.old_index": "gov.prices"}
    )

    assert system.parameters.gov.prices("2016-01-01") == 2
    assert system.parameters.gov.a_benefit("2016-01-01") == 200


@pytest.mark.parametrize("changed_path", ["gov.wages", "gov.prices", "gov.old_index"])
def test_a_parameter_grows_again_when_that_index_changes(tmp_path, changed_path):
    system = build_system(
        tmp_path,
        files=GROWTH_FILES,
        aliases={"gov.old_index": "gov.prices"},
        reform={changed_path: {"2016-01-01": 5}},
    )

    assert system.parameters.gov.prices("2016-01-01") == 5
    assert system.parameters.gov.a_benefit("2016-01-01") == 500


def add_calculated(system) -> None:
    calculated = {
        "function": "tests.core.test_growth_in_reforms:double",
        "inputs": ["gov.old_prices"],
    }
    data = {
        "values": {"2015-01-01": None},
        "metadata": {"calculated": calculated},
    }
    # Its file is this one, because a function has to be in the file's package.
    system.parameters.gov.add_child(
        "a_calculated", Parameter("gov.a_calculated", data, file_path=__file__)
    )


def build_growing_system(directory, reform=None, **declared) -> Any:
    """Return a system in which three parameters name ``gov.prices`` by its old path.

    Two grow with it, and a function calculates the third from it.
    """
    return build_system(
        directory,
        files={
            "gov/a_grown.yaml": """
values: {2015-01-01: 100}
metadata:
  uprating:
    index:
      parameter: gov.old_prices
      read: {month: 1, day: 1}
    rounding: {type: nearest, interval: 1}
""",
            "gov/a_grown_in_an_older_form.yaml": (
                "values: {2015-01-01: 7}\nmetadata: {uprating: gov.old_prices}\n"
            ),
            "gov/a_credit.yaml": "values: {2015-01-01: 10}\n",
            "gov/prices.yaml": (
                "values: {2015-01-01: 1, 2016-01-01: 2, 2017-01-01: 4}\n"
            ),
            "gov/wages.yaml": "values: {2015-01-01: 1, 2017-01-01: 2}\n",
        },
        aliases={"gov.old_prices": "gov.prices", "gov.old_credit": "gov.a_credit"},
        steps=(ParameterStep("add_calculated", add_calculated, after="load"),),
        reform=reform,
        **declared,
    )


def in_three_years(system, path) -> list:
    parameter = system.parameters.get_child(path)
    return [parameter(f"{year}-01-01") for year in (2015, 2016, 2017)]


@pytest.mark.parametrize("prices_path", ["gov.prices", "gov.old_prices"])
@pytest.mark.parametrize("credit_path", ["gov.a_credit", "gov.old_credit"])
@pytest.mark.parametrize("given_as", ["dictionary", "class", "changes"])
def test_what_grows_with_an_index_follows_a_reform_to_its_old_path(
    tmp_path, prices_path, credit_path, given_as
):
    """The credit is indexed with prices, which the reform indexes with wages."""
    credit_rule = {"index": {"parameter": "gov.old_prices"}}
    prices_rule = {"index": {"parameter": "gov.wages"}}
    changes = {
        credit_path: {"2015-01-01": {"value": 50, "indexing": credit_rule}},
        prices_path: {"2016-01-01": {"value": 3, "indexing": prices_rule}},
    }
    reform: Any = {
        "dictionary": changes,
        "class": Reform.from_dict(changes),
        "changes": Reform.from_changes(
            ParameterChange(
                path, start, value=value, indexing=UpratingRule.from_dict(rule)
            )
            for path, start, value, rule in (
                (credit_path, "2015-01-01", 50, credit_rule),
                (prices_path, "2016-01-01", 3, prices_rule),
            )
        ),
    }[given_as]

    law = build_growing_system(tmp_path)
    built_with = build_growing_system(tmp_path, reform)

    assert in_three_years(law, "gov.a_grown") == [100, 200, 400]
    assert in_three_years(law, "gov.a_grown_in_an_older_form") == [7, 14, 28]
    assert in_three_years(law, "gov.a_calculated") == [2, 4, 8]
    assert in_three_years(built_with, "gov.prices") == [1, 3, 6]
    assert in_three_years(built_with, "gov.a_grown") == [100, 300, 600]
    assert in_three_years(built_with, "gov.a_grown_in_an_older_form") == [7, 21, 42]
    assert in_three_years(built_with, "gov.a_calculated") == [2, 6, 12]
    # On a system that is built already, only the reform's own values grow.
    applied_to_law = reformed(law, reform)
    assert in_three_years(applied_to_law, "gov.a_grown") == [100, 200, 400]
    for system in (built_with, applied_to_law):
        assert in_three_years(system, "gov.a_credit") == [50, 150, 300]
        (change,) = system.parameters.gov.a_credit.reform_values
        assert change.path == "gov.a_credit"


def test_a_parameter_added_at_an_old_path_has_a_law_of_its_own(tmp_path):
    """Not the law of the parameter that the old path stood for."""

    class AddsAtOldPath(Reform):
        def apply(self):
            added = Parameter("gov.old_prices", data={"values": {"2015-01-01": 1}})
            cast("Any", self.parameters).gov.add_child("old_prices", added)

    indexed = {"gov.old_prices": {"2015-01-01": {"value": 5, "indexing": {}}}}

    system = build_growing_system(tmp_path, (AddsAtOldPath, indexed))

    assert in_three_years(system, "gov.old_prices") == [5, 5, 5]
    assert in_three_years(system, "gov.prices") == [1, 2, 4]


@pytest.mark.parametrize("removed", [{}, {REMOVED_AGE: "Gone."}])
def test_a_reform_can_end_the_growth_of_a_removed_folders_children(tmp_path, removed):
    class NoGrowth(Reform):
        def apply(self):
            tree: Any = self.parameters
            del tree.gov.pension.age.male.metadata["uprating"]

    system = build_system(
        tmp_path,
        files={
            "gov/pension/age/male/index.yaml": (
                "metadata:\n"
                "  propagate_metadata_to_children: true\n"
                "  uprating: gov.wages\n"
            ),
            "gov/wages.yaml": "values: {2015-01-01: 1, 2016-01-01: 2}\n",
        },
        removed=removed,
        reform=NoGrowth,
    )

    assert system.parameters.gov.pension.age.male.before_1953("2016-01-01") == 65


@pytest.mark.parametrize("read", [read_attributes, read_items])
def test_a_traced_old_path_is_recorded_as_the_current_one(system, read):
    tracer = ListingTracer()
    recorded = tracer.reads

    def traced(instant=INSTANT):
        return TracingParameterNodeAtInstant(
            system.parameters(instant), tracer, "default"
        )

    assert read(traced(), OLD_RATE) == 0.12
    assert read(traced(), OLD_INCOME_ELASTICITY) == 0.5
    assert read(traced(), OLD_SCALE).thresholds == [0, 100, 900]
    assert [path for path, _ in recorded] == [RATE, INCOME_ELASTICITY, SCALE]

    recorded.clear()
    with pytest.raises((AttributeError, KeyError)):
        read(traced("2000-01-01"), OLD_RATE)
    with pytest.raises(ValueError, match="Nothing read it"):
        read(traced(), REMOVED_SWITCH)
    assert recorded == [(RATE, None), (REMOVED_SWITCH, None)]


def test_get_parameter_on_a_traced_formulas_parameters_reads_an_old_path(system):
    tracer = ListingTracer()
    traced: Any = TracingParameterNode(system.parameters, tracer, "default")

    assert get_parameter(traced, OLD_RATE)(INSTANT) == 0.12
    assert (RATE, 0.12) in tracer.reads
    # Started in a folder that the current parameter is not in.
    tracer.reads.clear()
    rates = traced.gov.insurance.class_1.rates
    assert get_parameter(rates, "employee.main")(INSTANT) == 0.12
    assert (RATE, 0.12) in tracer.reads
    with pytest.raises(ValueError, match="Nothing read it"):
        get_parameter(traced, REMOVED_SWITCH)


def test_get_parameter_on_a_traced_folder_records_only_that_folder(tmp_path):
    """Recording the whole tree would mark every parameter as read."""
    tracer = ListingTracer()
    traced: Any = TracingParameterNode(
        build_system(tmp_path).parameters, tracer, "default"
    )

    assert get_parameter(traced.gov.pension, "age.by_birth_date")(INSTANT) == 66
    assert {path for path, _ in tracer.reads} == {"gov.pension"}


def test_get_parameter_on_a_traced_node_at_an_instant_records_what_it_did(tmp_path):
    """It isn't supported there, but a formula can catch the error."""
    tracer = ListingTracer()
    tree: Any = ParameterNode(
        "", data={"gov": {"new": {"2015-01-01": 1}, "parent": {"2015-01-01": 2}}}
    )
    traced: Any = TracingParameterNodeAtInstant(tree(INSTANT).gov, tracer, "default")

    with pytest.raises(ValueError, match="Could not find the parameter new"):
        get_parameter(traced, "new")

    assert [path for path, _ in tracer.reads if path == "gov.parent"] == []


def test_a_traced_node_around_a_traced_node_reads_its_children(system):
    system.parameters.trace = True
    system.parameters.tracer = ListingTracer()

    traced: Any = TracingParameterNodeAtInstant(
        system.parameters(INSTANT), ListingTracer(), "default"
    )

    # The tree gives its own view of the node, and this is a view of that one.
    own_view = traced.parameter_node_at_instant
    assert isinstance(own_view, TracingParameterNodeAtInstant)
    assert read_attributes(traced, RATE.partition("[")[0]).thresholds == [0, 100, 900]
    assert traced.gov.pension.age.by_birth_date == 66


@pytest.mark.parametrize(
    "copied",
    [copy.copy, copy.deepcopy, pickled_copy],
    ids=["copy", "deepcopy", "pickle"],
)
@pytest.mark.parametrize("whole_tree", [True, False])
def test_copies_read_old_and_removed_paths(system, copied, whole_tree):
    system.parameters(INSTANT)
    if whole_tree:
        tree = copied(system.parameters)
        assert tree.get_child(OLD_RATE)(INSTANT) == 0.12
        at_instant = tree(INSTANT)
    else:
        at_instant = copied(system.parameters(INSTANT))

    for read in (read_attributes, read_items):
        assert read(at_instant, OLD_RATE) == 0.12
        assert read(at_instant, OLD_INCOME_ELASTICITY) == 0.5
        with pytest.raises(ValueError, match="Nothing read it"):
            read(at_instant, REMOVED_SWITCH)
    assert at_instant.gov.simulation._children.keys() == {"labour_supply_responses"}


@pytest.mark.parametrize(
    "copied",
    [copy.deepcopy, pickled_copy],
    ids=["deepcopy", "pickle"],
)
def test_a_copied_tree_reads_its_own_writes_through_an_old_path(system, copied):
    assert read_attributes(system.parameters(INSTANT), OLD_RATE) == 0.12
    tree = copied(system.parameters)

    tree.get_child(RATE).update(start="2020-01-01", value=0.3)

    assert read_attributes(tree(INSTANT), OLD_RATE) == 0.3
    assert read_attributes(system.parameters(INSTANT), OLD_RATE) == 0.12


def test_a_copied_node_at_an_instant_leaves_the_parameter_tree_behind(system):
    insurance = system.parameters(INSTANT).gov.insurance

    # The name of a parameter elsewhere in the tree, which no declaration has.
    assert b"before_1953" not in pickle.dumps(insurance)
    assert pickled_copy(insurance).class_1.rates.employee.main == 0.12


@pytest.mark.parametrize("copied", [copy.copy, copy.deepcopy, pickled_copy])
def test_a_child_with_no_value_yet_is_not_reported_as_removed(system, copied):
    """The path of the removed parameter is now the folder that holds the child."""
    removed_folder = system.parameters("2000-01-01").gov.pension.age.male

    with pytest.raises(KeyError, match="before_1953"):
        copied(removed_folder)["before_1953"]


def test_a_tree_read_with_no_date_can_be_copied():
    tree: Any = ParameterNode("", data={"gov": {"new": {"2015-01-01": 1}}})
    tree.parameter_aliases = core_parameters.ParameterAliases(
        {"gov.old": "gov.new"}, {}
    )
    assert tree(None).gov.new == 1

    assert copy.deepcopy(tree).get_child("gov.old")(INSTANT) == 1


def test_a_node_read_by_an_array_leaves_old_names_out(system):
    responses = system.parameters(INSTANT).gov.simulation

    with pytest.raises(ParameterNotFoundError):
        responses[np.array(["labor_supply_responses"])]


def test_scale_at_instant_keeps_declared_brackets(system):
    scale = system.parameters.get_child(SCALE)
    declared = [(0, 0), (100, 0.12), (900, 0.02)]

    def brackets():
        at_instant = scale(INSTANT)
        return [(b.threshold, b.rate) for b in at_instant.brackets], at_instant

    assert brackets()[0] == declared

    # A closed band: the third bracket starts where the second does.
    scale[2].threshold.update(start="2020-01-01", value=100)
    declared[2] = (100, 0.02)
    assert brackets()[0] == declared

    # Bracket 1 now starts above bracket 2: the tax scale sorts them, and the
    # declared brackets keep their places.
    scale[1].threshold.update(start="2020-01-01", value=500)
    declared[1] = (500, 0.12)
    found, at_instant = brackets()
    assert found == declared
    assert at_instant.thresholds == [0, 100, 500]
    assert at_instant.rates == [0, 0.02, 0.12]

    # Two brackets retired at infinity: the tax scale merges them into one.
    for position in (1, 2):
        scale[position].threshold.update(start="2020-01-01", value=np.inf)
        declared[position] = (np.inf, declared[position][1])
    found, at_instant = brackets()
    assert found == declared
    assert at_instant.thresholds == [0, np.inf]


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
def test_a_bracket_with_no_value_keeps_its_place():
    tree: Any = ParameterNode(
        "",
        data={
            "amounts": {
                "metadata": {"type": "single_amount"},
                "brackets": [
                    {"threshold": {"2015-01-01": 0}, "amount": {"2015-01-01": 5}},
                    {"threshold": {"2018-01-01": 10}, "amount": {"2018-01-01": 7}},
                    {"threshold": {"2015-01-01": 20}, "amount": {"2015-01-01": 9}},
                ],
            },
            "averages": {
                "brackets": [
                    {
                        "threshold": {"2015-01-01": 0},
                        "average_rate": {"2015-01-01": 0.1},
                        "base": {"2015-01-01": 2},
                    },
                ],
            },
        },
    )

    amounts = tree.amounts("2016-01-01")
    assert amounts.thresholds == [0, 20]
    assert [(b.threshold, b.amount) for b in amounts.brackets] == [
        (0, 5),
        (None, None),
        (20, 9),
    ]
    (average,) = tree.averages("2016-01-01").brackets
    assert (average.threshold, average.average_rate, average.base) == (0, 0.1, 2)
    assert (average.rate, average.amount) == (None, None)
