"""The steps that build a system's parameters, and the ones a reform repeats.

``TaxBenefitSystem.__init__`` calls :func:`build_parameters` for the law's
parameters, then :func:`apply_parameter_changes` when it was given a reform.

A country package adds its own steps with ``TaxBenefitSystem.parameter_steps``,
and leaves out steps of core's with ``TaxBenefitSystem.skipped_parameter_steps``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    _reform_record,
    homogenize_parameter_structures,
    interpolate_parameters,
    propagate_parameter_metadata,
    uprate_parameters,
)
from policyengine_core.parameters._dated_values import same_values
from policyengine_core.parameters._tree_state import raise_tree_version
from policyengine_core.parameters.operations._regrowth import grow_again
from policyengine_core.parameters.operations.uprate_parameters import (
    get_parameter_paths,
)
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.parameter_node import LAW_TREE
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods import instant

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from policyengine_core.reforms import Reform
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )
    from policyengine_core.variables import Variable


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
            changes. Its function is then called with the system and the list
            of the paths whose values changed, or ``None`` when the system is
            built. The build keeps each parameter's values from before the
            step (see ``Parameter.values_before_steps``), and the changes apply
            to those.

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
    system.parameters = uprate_parameters(_tree(system))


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
    ParameterStep("add_abolition_switches", _add_abolition_switches, after="backdate"),
)
"""Core's steps, in the order they run."""


def parameter_steps_of(system: TaxBenefitSystem) -> list[ParameterStep]:
    """Return the steps that build ``system``'s parameters, in order.

    Raises ``ValueError`` for a country step with another step's name, one that
    follows a step that doesn't exist or is declared later, one that would run
    again after changes but comes before ``grow``, and for a skipped step that
    isn't one of core's.
    """
    core_names = [step.name for step in PARAMETER_BUILD_STEPS]
    for name in system.skipped_parameter_steps:
        if name not in core_names:
            message = (
                f"'{name}' in skipped_parameter_steps is not a step of core's. "
                f"Core's steps are: {', '.join(core_names)}."
            )
            raise ValueError(message)
    steps = list(PARAMETER_BUILD_STEPS)
    # The step in ``steps`` that each step follows, itself for core's steps.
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
        if step.runs_again_after_changes and position <= names.index("grow"):
            message = (
                f"Parameter step '{step.name}' runs again after changes, so it "
                "has to follow 'grow' or a later step."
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

    No reform is applied here: see :func:`apply_parameter_changes`.
    """
    values_before_steps: dict[str, list[ParameterAtInstant]] | None = None
    for step in parameter_steps_of(system):
        if not step.runs_again_after_changes:
            step.function(system)
            continue
        if values_before_steps is None:
            values_before_steps = {
                path: list(parameter.values_list)
                for path, parameter in _parameters_by_path(_tree(system)).items()
            }
        step.function(system, None)
    if values_before_steps is not None:
        for path, parameter in _parameters_by_path(_tree(system)).items():
            earlier_values = values_before_steps.get(path)
            if earlier_values is not None and not same_values(
                earlier_values, parameter.values_list
            ):
                _reform_record.keep_values_before_steps(parameter, earlier_values)


def _parameters_by_path(root: ParameterNode) -> dict[str, Parameter]:
    paths = get_parameter_paths(root)
    return {
        paths[id(parameter)]: parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter) and id(parameter) in paths
    }


def _copy_first_values_back(
    system: TaxBenefitSystem, parameters: Iterable[Parameter]
) -> None:
    """Copy each parameter's first law value to the system's first instant.

    A parameter with no law value, which only a reform gives values, gets the
    reform's first value there.
    """
    if system.first_parameter_instant is None:
        return
    first_date = str(instant(system.first_parameter_instant))
    for parameter in parameters:
        reform_values = parameter.reform_values
        with _reform_record.leaving_out_reform_values(parameter):
            values = parameter.values_list
            if values:
                first_law_date, value = values[-1].instant_str, values[-1].value
            elif reform_values:
                first_change = min(reform_values, key=lambda change: change.start)
                first_law_date, value = first_change.start, first_change.value
            else:
                continue
            if first_date >= first_law_date:
                continue
            copied = ParameterAtInstant(parameter.name, first_date, {"value": value})
            copied.source = ValueSource.BACKDATED
            parameter.values_list = [*values, copied]


# ----- Applying a reform ----- #


def apply_parameter_changes(
    system: TaxBenefitSystem, reform: Reform | dict | tuple
) -> None:
    """Apply ``reform`` to a built system, and work out what follows from it.

    The system gets a clone of its parameters, so another system that reads
    the same tree keeps its own. The reform is applied once. Parameters grow
    again where the values they grow from changed, and the country's steps
    declared with ``runs_again_after_changes`` run again for the changed paths.
    """
    law = system.parameters
    if law is None:
        system.apply_reform_set(reform)
        return
    tree = law.clone()
    vars(tree)[LAW_TREE] = law.__dict__.get(LAW_TREE, law)
    system.parameters = tree
    system.apply_reform_set(reform)
    reformed_tree = _tree(system)
    if reformed_tree is not tree:
        # A modifier can return another tree than the one it was given.
        vars(reformed_tree).setdefault(LAW_TREE, vars(tree)[LAW_TREE])
        _reform_record.record_writes_as_reform(reformed_tree)
    steps = {step.name: step for step in parameter_steps_of(system)}
    for name in ("match_variable_structure", "propagate_metadata", "interpolate"):
        if name in steps:
            steps[name].function(system)
    _work_out_changed_values(system, _parameters_by_path(law), steps)
    if "add_abolition_switches" in steps:
        _add_missing_abolition_switches(system)
    raise_tree_version(system.parameters)


def _work_out_changed_values(
    system: TaxBenefitSystem,
    earlier_parameters: dict[str, Parameter],
    steps: dict[str, ParameterStep],
) -> None:
    """Grow, copy back and convert the values that follow from a reform's changes."""
    parameters = _parameters_by_path(_tree(system))
    law_edited, value_changed = _changed_paths(parameters, earlier_parameters)
    values_after_steps = {
        path: values
        for path, parameter in parameters.items()
        if (values := _reform_record.go_back_before_steps(parameter)) is not None
    }
    if "grow" in steps:
        value_changed |= grow_again(_tree(system), law_edited, value_changed)
    if "propagate_metadata_again" in steps:
        steps["propagate_metadata_again"].function(system)
    if "backdate" in steps:
        _copy_first_values_back(
            system, (parameters[path] for path in sorted(law_edited))
        )
    changed_paths = value_changed | law_edited
    for path, values in values_after_steps.items():
        if path not in changed_paths:
            _reform_record.go_forward_after_steps(parameters[path], values)
    steps_to_run_again = [
        step for step in steps.values() if step.runs_again_after_changes
    ]
    if steps_to_run_again and changed_paths:
        _run_steps_again(system, steps_to_run_again, sorted(changed_paths))


def _changed_paths(
    parameters: dict[str, Parameter], earlier_parameters: dict[str, Parameter]
) -> tuple[set[str], set[str]]:
    """Return the paths whose law values, and whose values, a reform changed.

    A parameter's growth metadata counts as part of its law values.
    """
    law_edited: set[str] = set()
    value_changed: set[str] = set()
    for path, parameter in parameters.items():
        earlier = earlier_parameters.get(path)
        if earlier is None:
            law_edited.add(path)
            value_changed.add(path)
            continue
        if not same_values(parameter.values_list, earlier.values_list):
            value_changed.add(path)
        if not same_values(
            _reform_record.values_without_reform(parameter),
            _reform_record.values_without_reform(earlier),
        ) or parameter.metadata.get("uprating") != earlier.metadata.get("uprating"):
            law_edited.add(path)
    return law_edited, value_changed


def _run_steps_again(
    system: TaxBenefitSystem, steps: list[ParameterStep], changed_paths: list[str]
) -> None:
    """Run a country's steps for the changed paths.

    What they write is calculated from the reform's changes, so it leaves the
    changes themselves, and the values from before the steps, as they are.
    """
    before = {
        path: _reform_record.recorded_values(parameter)
        for path, parameter in _parameters_by_path(_tree(system)).items()
    }
    for step in steps:
        step.function(system, changed_paths)
    for path, parameter in _parameters_by_path(_tree(system)).items():
        if path in before:
            _reform_record.record_step_values(parameter, before[path])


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


# ----- Applied reforms ----- #


def reform_was_applied(system: object, reform: object) -> bool:
    """Whether ``system`` has applied ``reform``, or each member of a tuple of them.

    Reforms are the same when they are one object: two reforms with the same
    values are two reforms.
    """
    applied_reforms = getattr(system, "_applied_reforms", ())
    if any(applied is reform for applied in applied_reforms):
        return True
    return isinstance(reform, tuple) and all(
        reform_was_applied(system, member) for member in reform
    )
