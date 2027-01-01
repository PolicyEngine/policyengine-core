"""The steps that build a system's parameters, and the ones a reform repeats.

``TaxBenefitSystem.__init__`` calls :func:`build_parameters` for the law's
parameters, then :func:`apply_parameter_changes` when it was given a reform. A
reform given to a system that is already built applies inside
:func:`working_out_changes`.

A country package adds its own steps with ``TaxBenefitSystem.parameter_steps``,
and leaves out steps of core's with ``TaxBenefitSystem.skipped_parameter_steps``.
Core's step ``convert_to_tax_year`` is there only for a system that declares
``TaxBenefitSystem.tax_year``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from policyengine_core._public_names.deprecation import warn_deprecated
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    _direct_edits,
    _reform_record,
    homogenize_parameter_structures,
    interpolate_parameters,
    propagate_parameter_metadata,
    uprate_parameters,
)
from policyengine_core.parameters._dated_values import (
    as_written,
    same_values,
    without_copied_values,
)
from policyengine_core.parameters._tree_state import raise_tree_version, tree_state
from policyengine_core.parameters.operations._parameter_paths import (
    parameters_by_path,
)
from policyengine_core.parameters.operations._regrowth import (
    grow_again,
    growing_parameters_reached,
)
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.parameter_node import LAW_TREE
from policyengine_core.parameters.parameter_paths import (
    check_parameter_paths,
    declare_parameter_paths,
    find_in_tree,
)
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods import instant
from policyengine_core.taxbenefitsystems._applied_reforms import (
    TREES_WRITTEN_TO,
    forgotten_after_an_error,
    mark_tree_reforms_write_to,
    note_tree_written_to,
    recorded_application,
)
from policyengine_core.taxbenefitsystems._reform_effects import (
    BeforeReform,
)
from policyengine_core.taxbenefitsystems.tax_year import convert_parameters

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from policyengine_core.reforms import Reform
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )
    from policyengine_core.variables import Variable

PARAMETER_BUILD_SETTINGS = (
    "index_reading_day",
    "tax_year",
    "first_parameter_instant",
    "parameter_steps",
    "skipped_parameter_steps",
    "recalculates_after_reforms",
)
"""The class attributes of a system that these functions read. A ``Reform`` made from
a system takes them from it."""


@dataclass(frozen=True)
class ParameterStep:
    """One step of building a system's parameters.

    Attributes:
        name: The step's name, which no other step of the system has.
        function: What the step does. It is called with the system, and
            changes ``system.parameters`` or replaces it.
        after: The name of the step this one follows: one of core's, or a
            country step declared earlier. Steps that follow the same one run
            in the order they are declared.
        runs_again_after_changes: Whether the step runs again after a reform's
            changes. Such a step follows ``backdate`` or a later step. Its
            function is called with the system and the list of the paths whose
            values changed, or ``None`` when the system is built. The build
            keeps each parameter's values from before the step (see
            ``Parameter.values_before_steps``), and the changes apply to those.
            No step that runs once may change those parameters after it.

    """

    name: str
    function: Callable[..., object]
    after: str | None
    runs_again_after_changes: bool = False


def _tree(system: TaxBenefitSystem) -> ParameterNode:
    """Return the system's parameters, which every step after ``load`` has."""
    return cast("ParameterNode", system.parameters)


# ----- Core's steps ----- #


def _load(system: TaxBenefitSystem) -> None:
    system.load_parameters(system.parameters_dir)


def _match_variable_structure(system: TaxBenefitSystem) -> None:
    system.parameters = homogenize_parameter_structures(_tree(system), system.variables)


def _propagate_metadata(system: TaxBenefitSystem) -> None:
    system.parameters = propagate_parameter_metadata(_tree(system))


def _interpolate(system: TaxBenefitSystem) -> None:
    system.parameters = interpolate_parameters(_tree(system))


def _grow(system: TaxBenefitSystem) -> None:
    system.parameters = uprate_parameters(_tree(system), system)


def _backdate(system: TaxBenefitSystem) -> None:
    _copy_first_values_back(
        system,
        (
            parameter
            for parameter in _tree(system).get_descendants()
            if isinstance(parameter, Parameter)
        ),
    )


def _add_abolition_switches(system: TaxBenefitSystem) -> None:
    system.add_abolition_parameters()


PARAMETER_BUILD_STEPS = (
    ParameterStep("load", _load, after=None),
    ParameterStep("match_variable_structure", _match_variable_structure, after="load"),
    ParameterStep(
        "propagate_metadata", _propagate_metadata, after="match_variable_structure"
    ),
    ParameterStep("interpolate", _interpolate, after="propagate_metadata"),
    ParameterStep("grow", _grow, after="interpolate"),
    ParameterStep("propagate_metadata_again", _propagate_metadata, after="grow"),
    ParameterStep("backdate", _backdate, after="propagate_metadata_again"),
    ParameterStep(
        "convert_to_tax_year",
        convert_parameters,
        after="backdate",
        runs_again_after_changes=True,
    ),
    ParameterStep("add_abolition_switches", _add_abolition_switches, after="backdate"),
)
"""Core's steps, in the order they run. A system that declares no ``tax_year`` has
all but ``convert_to_tax_year``."""


def parameter_steps_of(system: TaxBenefitSystem) -> list[ParameterStep]:
    """Return the steps that build ``system``'s parameters, in order.

    A country step that follows ``backdate`` runs before ``convert_to_tax_year``.
    Raises ``ValueError`` for a country step with another step's name, one that
    follows a step that doesn't exist or is declared later, one that would run
    again after changes but comes before ``backdate``, and for a skipped step
    that isn't one of core's.
    """
    core_names = [step.name for step in PARAMETER_BUILD_STEPS]
    for name in system.skipped_parameter_steps:
        if name not in core_names:
            message = (
                f"'{name}' in skipped_parameter_steps is not a step of core's. "
                f"Core's steps are: {', '.join(core_names)}."
            )
            raise ValueError(message)
    # A test can use a system of a class of its own that hasn't the attribute.
    has_tax_year = getattr(system, "tax_year", None) is not None
    steps = [
        step
        for step in PARAMETER_BUILD_STEPS
        if has_tax_year or step.name != "convert_to_tax_year"
    ]
    for step in system.parameter_steps:
        names = [placed.name for placed in steps]
        if step.name in names:
            message = f"Two parameter steps are named '{step.name}'."
            raise ValueError(message)
        if step.after not in names:
            message = (
                f"Parameter step '{step.name}' follows '{step.after}', which is "
                f"neither a step of core's nor one declared earlier. Those are: "
                f"{', '.join(names)}."
            )
            raise ValueError(message)
        position = _position_after(steps, step.after)
        if step.runs_again_after_changes and position <= names.index("backdate"):
            message = (
                f"Parameter step '{step.name}' runs again after changes, so it "
                "has to follow 'backdate' or a later step."
            )
            raise ValueError(message)
        steps.insert(position, step)
    return [step for step in steps if step.name not in system.skipped_parameter_steps]


def _position_after(steps: list[ParameterStep], name: str) -> int:
    """Return the place after a step and the country steps that already follow it."""
    followers = {name}
    position = [step.name for step in steps].index(name) + 1
    for step in steps[position:]:
        if step in PARAMETER_BUILD_STEPS or step.after not in followers:
            break
        followers.add(step.name)
        position += 1
    return position


# ----- Building the law's parameters ----- #


def build_parameters(system: TaxBenefitSystem) -> None:
    """Build ``system.parameters`` from the law's parameter files.

    No reform is applied here: see :func:`apply_parameter_changes`. Raises
    ``ValueError`` if the built parameters don't fit the system's
    ``parameter_aliases`` or ``removed_parameters``.
    """
    may_undo_a_step = False
    for step in parameter_steps_of(system):
        if step.runs_again_after_changes:
            _run_repeated_step(system, step, None)
            may_undo_a_step = True
        elif may_undo_a_step:
            _run_step_after_repeated_ones(system, step)
        else:
            step.function(system)
        # A step can put another tree in place.
        declare_parameter_paths(system, system.parameters)
        # A step can read the tree through its caches before a later one writes.
        raise_tree_version(_tree(system))
    # Last, since any step can add a parameter that an old path stands for.
    check_parameter_paths(system)


def _run_repeated_step(
    system: TaxBenefitSystem, step: ParameterStep, changed_paths: list[str] | None
) -> None:
    """Run a country's step, and keep what each parameter held before it.

    What the step writes counts as calculated, whichever way it writes it. A
    reform's changes, and the values from before the first such step, stay as
    they are.
    """
    before = {
        path: _reform_record.recorded_values(parameter)
        for path, parameter in parameters_by_path(_tree(system)).items()
    }
    # Only ``Reform`` has it.
    as_country_system = getattr(type(system), "_as_country_system", None)
    country_system = system if as_country_system is None else as_country_system(system)
    tree = _tree(system)
    # A reform that the step applies would otherwise run the step again.
    with without_working_out(country_system):
        step.function(country_system, changed_paths)
    if country_system is not system:
        system.parameters = country_system.parameters
    _pass_on_the_law(tree, _tree(system))
    for path, parameter in parameters_by_path(_tree(system)).items():
        if path in before:
            _reform_record.record_step_values(parameter, before[path])
            _reform_record.forget_assignment(parameter)


def _run_step_after_repeated_ones(
    system: TaxBenefitSystem, step: ParameterStep
) -> None:
    """Run a step once, and refuse a change that a reform would take back.

    A reform's changes apply to the values from before the steps that run again,
    which don't have what a later step wrote.
    """
    written = {
        path: as_written(_reform_record.held_values(parameter))
        for path, parameter in parameters_by_path(_tree(system)).items()
        if _reform_record.is_changed_by_steps(parameter)
    }
    step.function(system)
    parameters = parameters_by_path(_tree(system))
    for path, earlier in written.items():
        if path in parameters and earlier != as_written(
            _reform_record.held_values(parameters[path])
        ):
            message = (
                f"Parameter step '{step.name}' changes '{path}' after a step that "
                "runs again after changes did, so a reform would take its change "
                "back. Declare it before that step, or with "
                "runs_again_after_changes=True."
            )
            raise ValueError(message)


def _copy_first_values_back(
    system: TaxBenefitSystem, parameters: Iterable[Parameter]
) -> None:
    """Copy each parameter's first law value to the system's first instant.

    A copy made before is replaced. A parameter with no law value, which only
    a reform gives values, gets the reform's first value there.
    """
    if system.first_parameter_instant is None:
        return
    first_date = str(instant(system.first_parameter_instant))
    for parameter in parameters:
        reform_values = parameter.reform_values
        with _reform_record.leaving_out_reform_values(parameter):
            earlier_values = _reform_record.held_values(parameter)
            values = without_copied_values(earlier_values)
            copies: list[tuple[str, object]] = []
            if values:
                if first_date < values[-1].instant_str:
                    copies = [(first_date, values[-1].value)]
            elif reform_values:
                first_change = min(reform_values, key=lambda change: change.start)
                if first_date < first_change.start:
                    # The null value ends the copy where the reform's value starts,
                    # so nothing applies once a value with an end date has ended.
                    copies = [
                        (first_change.start, None),
                        (first_date, first_change.value),
                    ]
            if copies or len(values) < len(earlier_values):
                copied_values = [_copied_value(parameter, *copy) for copy in copies]
                _reform_record.set_values(parameter, [*values, *copied_values])


def _copied_value(parameter: Parameter, date: str, value: object) -> ParameterAtInstant:
    copied = ParameterAtInstant(parameter.name, date, {"value": value})
    copied.source = ValueSource.BACKDATED
    return copied


# ----- Applying a reform ----- #


def take_returned_tree(system: TaxBenefitSystem, returned: object) -> None:
    """Give ``system`` the tree that a function given its parameters returned.

    ``TaxBenefitSystem.modify_parameters`` calls this. A function that returns no
    tree has still changed the system's own, which stays. That is deprecated.
    """
    if isinstance(returned, ParameterNode):
        declare_parameter_paths(system, returned)
        # A system that keeps its tree elsewhere can't tell core of this one.
        note_tree_written_to(system, returned)
        system.parameters = returned
        return
    # Name the reform's own file: three functions of core's are between it and
    # this one, modify_parameters and the two that _timed_step puts around it.
    warn_deprecated(
        "policyengine_core.TaxBenefitSystem.modify_parameters with a function that "
        "returns no parameter tree",
        stacklevel=5,
    )


def apply_parameter_changes(
    system: TaxBenefitSystem, reform: Reform | dict | tuple
) -> None:
    """Apply ``reform`` to a built system, and work out what follows from it.

    The system gets a clone of its parameters, so another system that reads
    the same tree keeps its own. The clone shares the dated values until something
    reads or changes them. The reform is applied once. The steps before growth run
    again if it changed what they read. Parameters grow again where the values they
    grow from changed, and the country's steps declared with
    ``runs_again_after_changes`` run again for the changed paths.
    """
    law = system.parameters
    if law is None:
        system.apply_reform_set(reform)
        return
    with _reform_record.sharing_dated_values():
        tree = law.clone()
    vars(tree)[LAW_TREE] = law.__dict__.get(LAW_TREE, law)
    before = BeforeReform(law, tree)
    system.parameters = tree
    # The work is done below, where the law's parameters are there to compare with.
    with without_working_out(system):
        system.apply_reform_set(reform)
    reformed_tree = _tree(system)
    if reformed_tree is not tree:
        # A modifier can return another tree than the one it was given.
        _pass_on_the_law(tree, reformed_tree)
        _reform_record.record_writes_as_reform(reformed_tree)
    steps = {step.name: step for step in parameter_steps_of(system)}
    came_from = _LawParameters(before.law_parameters, before.clones)
    edited = before.edited_parameters(system, steps)
    if edited is None:
        _record_edits(parameters_by_path(reformed_tree), came_from)
        _match_and_propagate_again(system, law, steps)
        parameters = compared = parameters_by_path(_tree(system))
    else:
        parameters, compared = before.clones, edited
        _record_edits(edited, came_from)
        # Every member has the metadata that the law's member was given.
        steps.pop("propagate_metadata_again", None)
    changed_paths = _changed_paths(compared, came_from)
    if edited is not None and not changed_paths[0]:
        # The law's own values are the ones it was interpolated from.
        steps.pop("interpolate", None)
    _work_out_changed_values(system, parameters, changed_paths, came_from, steps)
    if "add_abolition_switches" in steps:
        _add_missing_abolition_switches(system)
    raise_tree_version(system.parameters)


def _pass_on_the_law(tree: ParameterNode, next_tree: ParameterNode) -> None:
    """Keep the law's tree with the one that takes the place of ``tree``."""
    if LAW_TREE in vars(tree):
        vars(next_tree).setdefault(LAW_TREE, vars(tree)[LAW_TREE])


class _LawParameters:
    """The law's parameters, by which each reformed one can be compared.

    A reform can move a parameter to another path, as when it removes a scale's
    first bracket. Such a parameter is still compared with the one it came from.
    """

    def __init__(
        self, by_path: dict[str, Parameter], clones: dict[str, Parameter]
    ) -> None:
        """Keep the law's parameters, and the clones that a reform is applied to."""
        self.by_path = by_path
        # The clones are kept with the ids, so no other object can get their ids.
        self._clones = clones
        self._path_of_clone = {id(clone): path for path, clone in clones.items()}

    def of(self, path: str, parameter: Parameter) -> Parameter | None:
        """Return the law's parameter that a reformed one came from, if any."""
        law_path = self._path_of_clone.get(id(parameter), path)
        return self.by_path.get(law_path)


def _record_edits(parameters: dict[str, Parameter], came_from: _LawParameters) -> None:
    """Record what a reform wrote other than with ``Parameter.update``."""
    for path, parameter in parameters.items():
        assignment = _reform_record.forget_assignment(parameter)
        if assignment is not None and _reform_record.record_assigned_list(
            parameter, assignment, keeps_the_law=False
        ):
            continue
        law_parameter = came_from.of(path, parameter)
        if law_parameter is not None:
            _direct_edits.record_edits(parameter, law_parameter)


def _match_and_propagate_again(
    system: TaxBenefitSystem, law: ParameterNode, steps: dict[str, ParameterStep]
) -> None:
    """Give the members that a reform added or changed their children and metadata."""
    if "match_variable_structure" in steps:
        steps["match_variable_structure"].function(system)
    if "propagate_metadata" in steps:
        _take_back_growth_settings(law, _tree(system))
        steps["propagate_metadata"].function(system)


def _take_back_growth_settings(law: ParameterNode, reformed: ParameterNode) -> None:
    """Take the settings that a node no longer passes on from its members.

    The build gave them to the members. Propagating the metadata again only
    adds and replaces settings.
    """
    for node in law.get_descendants():
        if not node.metadata.get("propagate_metadata_to_children"):
            continue
        reformed_node = find_in_tree(reformed, node.name)
        if reformed_node is None:
            continue
        metadata = reformed_node.metadata
        passes_on = metadata.get("propagate_metadata_to_children")
        for setting in _direct_edits.GROWTH_SETTINGS:
            if setting not in node.metadata or (passes_on and setting in metadata):
                continue
            for member in reformed_node.get_descendants():
                _direct_edits.take_back_setting(
                    member, setting, passed_on=node.metadata[setting]
                )


def _work_out_changed_values(
    system: TaxBenefitSystem,
    parameters: dict[str, Parameter],
    changed_paths: tuple[set[str], set[str]],
    came_from: _LawParameters,
    steps: dict[str, ParameterStep],
) -> None:
    """Work out the values that follow from a reform's changes.

    Those are the interpolated and grown values, the copies of first values, and
    what the country's steps that run again write.

    :param system: The system.
    :param parameters: All of its parameters, by path.
    :param changed_paths: What :func:`_changed_paths` returns.
    :param came_from: The law's parameters.
    :param steps: The system's steps that may have something to do, by name.
    """
    law_edited, value_changed = changed_paths
    values_after_steps = {
        path: values
        for path, parameter in parameters.items()
        if (values := _reform_record.go_back_before_steps(parameter)) is not None
    }
    _interpolate_again(system, parameters, law_edited, came_from, steps)
    # An index's own values can have changed with its metadata only now.
    value_changed |= law_edited
    to_copy_back = set(law_edited)
    if "grow" in steps:
        grown, copies_dropped = grow_again(
            _tree(system),
            law_edited,
            value_changed,
            system,
            passes_on_covered_growth=_recalculates(system),
        )
        value_changed |= grown
        # One that isn't the law's has no copy yet, when a reform added it to a
        # system that was already built.
        to_copy_back |= copies_dropped | {
            path for path in grown if came_from.of(path, parameters[path]) is None
        }
    if "propagate_metadata_again" in steps:
        steps["propagate_metadata_again"].function(system)
    if "backdate" in steps:
        _copy_first_values_back(
            system, (parameters[path] for path in sorted(to_copy_back))
        )
    for path, values in values_after_steps.items():
        if path not in value_changed:
            _reform_record.go_forward_after_steps(parameters[path], values)
    # Before the steps that run again, which can put a copy of the tree in place.
    _reform_record.note_worked_out_from(parameters[path] for path in value_changed)
    if value_changed:
        for step in steps.values():
            if step.runs_again_after_changes:
                raise_tree_version(_tree(system))
                _run_repeated_step(system, step, sorted(value_changed))
                declare_parameter_paths(system, system.parameters)


def _interpolate_again(
    system: TaxBenefitSystem,
    parameters: dict[str, Parameter],
    law_edited: set[str],
    came_from: _LawParameters,
    steps: dict[str, ParameterStep],
) -> None:
    """Interpolate the edited parameters again, without their outdated values.

    Those are taken out only where core's own steps can add them again.
    """
    if law_edited and "grow" in steps:
        for path in law_edited:
            law_parameter = came_from.of(path, parameters[path])
            if law_parameter is not None:
                _direct_edits.drop_outdated_values(parameters[path], law_parameter)
    if "interpolate" in steps:
        steps["interpolate"].function(system)


def _changed_paths(
    parameters: dict[str, Parameter], came_from: _LawParameters
) -> tuple[set[str], set[str]]:
    """Return the paths whose law values, and whose values, a reform changed.

    A parameter's growth and interpolation metadata count as part of its law
    values. A parameter that moved to another path changed the values there.
    """
    law_edited: set[str] = set()
    value_changed: set[str] = set()
    for path, parameter in parameters.items():
        earlier = came_from.of(path, parameter)
        if earlier is None:
            law_edited.add(path)
            value_changed.add(path)
            continue
        if came_from.by_path.get(path) is not earlier or not same_values(
            _reform_record.held_values(parameter), _reform_record.held_values(earlier)
        ):
            value_changed.add(path)
        if not same_values(
            _reform_record.values_without_reform(parameter),
            _reform_record.values_without_reform(earlier),
        ) or _direct_edits.settings_differ(parameter, earlier):
            law_edited.add(path)
    return law_edited, value_changed


# ----- A reform applied to a system that is already built ----- #


def _recalculates(system: TaxBenefitSystem) -> bool:
    # A test can use a system of a class of its own that hasn't the attribute.
    return getattr(system, "recalculates_after_reforms", False)


@contextlib.contextmanager
def without_working_out(
    system: TaxBenefitSystem,
) -> Iterator[list[tuple[ParameterNode, int]]]:
    """Work out nothing from the reforms that the block applies to ``system``.

    The block is given the list of the trees that they can write to, which
    ``record_reform_writes`` fills: each with its version from before they do.
    """
    attributes = vars(system)
    if TREES_WRITTEN_TO in attributes:
        yield attributes[TREES_WRITTEN_TO]
        return
    trees = attributes[TREES_WRITTEN_TO] = []
    try:
        yield trees
    finally:
        del attributes[TREES_WRITTEN_TO]


@contextlib.contextmanager
def working_out_changes(system: TaxBenefitSystem) -> Iterator[set[str]]:
    """Work out what follows from the reforms that the block applies to ``system``.

    Only a system that declares ``recalculates_after_reforms`` does. The work is
    done once, after the outermost such block, if a reform wrote a parameter. The
    block is given a set, which then gets the paths of the parameters that other
    values were worked out from. After an error, in the block or in the work, the
    system applies the block's reforms when it is given them again.
    """
    worked_out_from: set[str] = set()
    if not _recalculates(system) or TREES_WRITTEN_TO in vars(system):
        yield worked_out_from
        return
    with forgotten_after_an_error(system):
        with without_working_out(system) as trees:
            yield worked_out_from
        # ``parameters`` is read only now, as a variable reform mustn't read it.
        if len(trees) > 1 or any(
            tree_state(tree).version != version_before for tree, version_before in trees
        ):
            current_tree = _tree(system)
            for tree, _ in trees:
                # A modifier can have put a new top node in place, as at a build.
                _pass_on_the_law(tree, current_tree)
            worked_out_from |= _work_out_later_changes(system, current_tree)


@contextlib.contextmanager
def applying_reform(system: TaxBenefitSystem, reform: object) -> Iterator[None]:
    """Do what goes before and after the block that applies ``reform`` to ``system``.

    What the block writes counts as a reform's, the system records that it applied
    ``reform``, and :func:`working_out_changes` works out what follows.
    """
    with working_out_changes(system):
        mark_tree_reforms_write_to(system)
        with recorded_application(system, reform):
            yield
        # A modifier can have replaced the tree.
        mark_tree_reforms_write_to(system)
        declare_parameter_paths(system, vars(system).get("parameters"))


def _work_out_later_changes(system: TaxBenefitSystem, tree: ParameterNode) -> set[str]:
    """Work out what follows from the changes that nothing was worked out from yet.

    ``tree`` is the system's. The paths of the parameters that other values were
    worked out from are returned. After an error, every parameter holds the values
    that it had before the work, so ``tree`` has what the reform wrote.
    """
    parameters = parameters_by_path(tree)
    keeps_the_law = LAW_TREE not in vars(tree)
    assignments = {
        path: assignment
        for path, parameter in parameters.items()
        if (assignment := _reform_record.forget_assignment(parameter)) is not None
    }
    held_before = {
        path: _reform_record.recorded_values(parameters[path]) for path in assignments
    }
    assigned_lists = {
        path
        for path, assignment in assignments.items()
        if _reform_record.record_assigned_list(
            parameters[path], assignment, keeps_the_law=keeps_the_law
        )
    }
    changed = assigned_lists | {
        path
        for path, parameter in parameters.items()
        if _reform_record.has_new_changes(parameter)
    }
    if not changed:
        return set()
    steps = {step.name: step for step in parameter_steps_of(system)}
    paths = {id(parameter): path for path, parameter in parameters.items()}
    growing = growing_parameters_reached(
        parameters.values(), assigned_lists, changed, paths
    )
    runs_steps_again = any(step.runs_again_after_changes for step in steps.values())
    if not (growing or assigned_lists or runs_steps_again):
        return set()
    held_before = {
        path: _reform_record.recorded_values(parameter)
        for path, parameter in parameters.items()
    } | held_before
    if keeps_the_law:
        # The build was given no reform, so it kept no copy of the law's tree. A
        # country's step can write to any parameter.
        followers = parameters.values() if runs_steps_again else growing
        for parameter in followers:
            _reform_record.keep_law_values(parameter, held_before[paths[id(parameter)]])
    try:
        # Nothing says which parameters the reform added.
        came_from = _LawParameters({}, {})
        _work_out_changed_values(
            system, parameters, (assigned_lists, changed), came_from, steps
        )
    except BaseException:
        system.parameters = tree
        for path, recorded in held_before.items():
            _reform_record.put_back(parameters[path], recorded, assignments.get(path))
        raise_tree_version(tree)
        raise
    raise_tree_version(_tree(system))
    return changed


# ----- Abolition switches ----- #


def abolition_switches(variables: Iterable[Variable]) -> dict[str, dict]:
    """Return the data of a switch for each calculated numeric variable, by name."""
    return {
        variable.name: {
            "description": f"Set all values of {variable.label} to zero.",
            "values": {
                "0000-01-01": False,
            },
            "metadata": {
                "label": f"Abolish {variable.label}",
                "unit": "bool",
            },
        }
        for variable in variables
        if not variable.is_input_variable()
        and variable.value_type in (bool, float, int)
    }


def _add_missing_abolition_switches(system: TaxBenefitSystem) -> None:
    """Add a switch for each variable a reform added, where core made the switches."""
    system.add_abolition_parameters()
    government = _tree(system).children.get("gov")
    if not isinstance(government, ParameterNode):
        return
    switches = government.children.get("abolitions")
    # A country package's own switches come from its files.
    if not isinstance(switches, ParameterNode) or switches.file_path is not None:
        return
    missing = abolition_switches(
        variable
        for name, variable in system.variables.items()
        if name not in switches.children
    )
    if missing:
        switches.merge(ParameterNode(name="gov.abolitions", data=missing))
