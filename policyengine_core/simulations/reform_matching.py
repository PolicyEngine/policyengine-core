"""Which values recorded in a baseline run a reform run may reuse.

A baseline run records, for every value it stores, the keys and parameter
paths the value was calculated from (a :class:`DependencyRecord`, made by
:meth:`Simulation.record_dependencies`). :func:`classify_keys` compares a
reform simulation's tax-benefit system with current law's and sorts the
recorded keys into:

- **recomputed:** the key read a parameter path the reform changes, at any
  date, or depends, directly or through other keys, on a key that did;
- **flagged:** the key's formula made a declared current-law call
  (``current_law_simulation``, ``compares_with_current_law``,
  ``current_law_system`` or the deprecated ``baseline``), or a read of
  current law's parameters that can give something else in a reform run
  (``CURRENT_LAW_PARAMETERS`` in ``dependency_record``), so its value may
  differ in a run that compares with current law even when nothing it read
  changed; so may a key on a branch whose tax-benefit system was replaced by
  a formula that made such a call;
- **reusable:** a key the reform cannot change, whose value a seeded reform
  run may take from the baseline run;
- **conditional:** the reusable keys that depend on flagged keys, each with
  those flagged keys: reusable only if the flagged keys' values turn out
  unchanged. A key that depends on a flagged key without exactly one value
  (never stored, stored twice, or on a branch made more than once) is not
  reusable: there is no value to compare, or comparing the last one says
  nothing of the others.

When it cannot compare the reform this way, it refuses: every set is empty
and ``refusal`` says why. The reform then runs without seeds.

The record must come from a run under the current-law system the reform is
compared with: nothing in the record says which system it was made under,
so the caller checks it (for example, by saving the current-law tree's
:func:`parameter_tree_digest` with the record and comparing it before
reusing values).

Parameter paths are compared by components (:func:`path_components`), with
bracket indices as components, so a change to ``scale[2].rate`` matches a
read recorded at the scale's own path. A recorded path matches a changed
path when it is the same path, lies above it (a read of a node or scale
stands for everything below it) or lies under it. Paths read in current law's
parameters (``parameters.current_law(period)``) are recorded apart, and are not
compared with the changed paths when the reform run compares with current law.
"""

from __future__ import annotations

import dataclasses
import types
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

from policyengine_core.simulations._parameter_trees import (
    ParameterChanges,
    _garbage_collection_paused,
    compare_parameter_trees,
    parameter_tree_digest,
    path_components,
)
from policyengine_core.simulations.dependency_record import (
    UNKNOWN_SOURCES,
    BranchPath,
    DependencyKey,
    DependencyRecord,
    KeyRecord,
    SystemChange,
)
from policyengine_core.taxbenefitsystems.index_parameters import (
    index_parameter_changes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from policyengine_core.reforms.structural_reform_report import (
        StructuralReformReport,
    )
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable

__all__ = [
    "KeyClassification",
    "ParameterChanges",
    "_garbage_collection_paused",
    "classify_keys",
    "compare_parameter_trees",
    "parameter_tree_digest",
    "path_components",
]


_LISTED_IN_A_REASON = 10
"""How many paths, variables or keys a refusal's reason lists by name."""


class _PathMatcher:
    """A test of whether a path is one of a set of paths, or above or under one.

    A path matches if it is one of the set's paths, lies above one or lies
    under one, by components. Every path lies under the root's path, ``""``.
    """

    def __init__(self, paths: Iterable[str]) -> None:
        self._paths = {path_components(path) for path in paths}
        self._above = {
            components[:length]
            for components in self._paths
            for length in range(len(components))
        }
        self._found: dict[str, bool] = {}

    def __bool__(self) -> bool:
        return bool(self._paths)

    def matches(self, path: str) -> bool:
        found = self._found.get(path)
        if found is None:
            components = path_components(path)
            found = (
                components in self._paths
                or components in self._above
                or any(
                    components[:length] in self._paths
                    for length in range(len(components))
                )
            )
            self._found[path] = found
        return found

    def matching(self, paths: Iterable[str]) -> list[str]:
        return sorted(path for path in paths if self.matches(path))


# ----- Classifying recorded keys ----- #


@dataclasses.dataclass(frozen=True)
class KeyClassification:
    """Which recorded keys a reform run recomputes or reuses, or why it reuses none.

    The classification says which recorded keys a reform run recomputes, which
    it may take from the baseline run, and why it may take none (see the
    module's documentation). ``flagged`` keys may also be ``recomputed``;
    neither is ever ``reusable``. Each ``conditional`` key is ``reusable``.
    With a ``refusal``, every set is empty.
    """

    recomputed: frozenset[DependencyKey] = frozenset()
    flagged: frozenset[DependencyKey] = frozenset()
    reusable: frozenset[DependencyKey] = frozenset()
    conditional: Mapping[DependencyKey, frozenset[DependencyKey]] = dataclasses.field(
        default_factory=lambda: types.MappingProxyType({})
    )
    refusal: str | None = None


def _listed(items: Iterable[Any]) -> str:
    names = sorted(str(item) for item in items)
    shown = ", ".join(names[:_LISTED_IN_A_REASON])
    if len(names) > _LISTED_IN_A_REASON:
        shown += f" and {len(names) - _LISTED_IN_A_REASON} more"
    return shown


def _refuse(reason: str) -> KeyClassification:
    return KeyClassification(refusal=reason)


def _current_law_system_of(simulation, *, compares: bool):
    """Return the system that current law's values come from.

    That is the one the simulation ``compares`` with, or, for a simulation
    that does not compare with current law, its class's
    ``default_tax_benefit_system_instance``. Read without a declared
    current-law call, and without building the current-law copy.
    """
    if compares:
        return simulation._current_law_system()
    return getattr(simulation, "default_tax_benefit_system_instance", None)


def _index_parameter_refusal(simulation: Simulation) -> str | None:
    """Return why the reform's changes to index parameters stop a comparison.

    A run takes its own values of these parameters to its current-law side
    (``Simulation.current_law_system``), so the current law it compares with
    isn't the one the record was made under. Returns ``None`` when the reform
    changes none.
    """
    shared_system = getattr(simulation, "default_tax_benefit_system_instance", None)
    if shared_system is None:
        return None
    changes = index_parameter_changes(simulation.tax_benefit_system, shared_system)
    if not changes:
        return None
    return (
        "The reform changes parameters marked index_parameter: true, whose values "
        "the run's current law takes too: "
        f"{_listed({index_change.change.path for index_change in changes})}."
    )


def _definition_origin(variable: Variable) -> tuple[str, ...]:
    """Return where a variable's class was defined.

    Each system build loads every file of a country package's variables folder
    as a new module, so a class from that folder is named by the file's path
    in the folder (``module_name``, which the loader sets on the class) and
    its qualified name; any other class by its module and qualified name.
    """
    variable_class = type(variable)
    file_in_variables_folder = variable_class.__dict__.get("module_name")
    if isinstance(file_in_variables_folder, str):
        return (
            "variables folder",
            file_in_variables_folder,
            variable_class.__qualname__,
        )
    return ("module", variable_class.__module__, variable_class.__qualname__)


def _variable_differences(
    reform_system: TaxBenefitSystem, current_law_system: TaxBenefitSystem
) -> list[str]:
    """Return how the reform's variables differ from current law's.

    The variables are compared by name, neutralisation and where each class
    was defined. Each difference is a text such as ``"adds <names>"``.
    """

    def definitions(
        system: TaxBenefitSystem,
    ) -> dict[str, tuple[bool, tuple[str, ...]]]:
        return {
            name: (
                bool(getattr(variable, "is_neutralized", False)),
                _definition_origin(variable),
            )
            for name, variable in system.variables.items()
        }

    reform_variables = definitions(reform_system)
    current_law_variables = definitions(current_law_system)
    added = reform_variables.keys() - current_law_variables.keys()
    removed = current_law_variables.keys() - reform_variables.keys()
    neutralised = set()
    replaced = set()
    for name in reform_variables.keys() & current_law_variables.keys():
        reform_neutralised, reform_origin = reform_variables[name]
        current_law_neutralised, current_law_origin = current_law_variables[name]
        if reform_neutralised != current_law_neutralised:
            neutralised.add(name)
        elif reform_origin != current_law_origin:
            replaced.add(name)
    differences = []
    for kind, names in (
        ("adds", added),
        ("removes", removed),
        ("replaces", replaced),
        ("neutralises or restores", neutralised),
    ):
        if names:
            differences.append(f"{kind} {_listed(names)}")
    return differences


def _branch_paths_and_ancestors(branch_path: BranchPath) -> Iterable[BranchPath]:
    return (branch_path[:length] for length in range(1, len(branch_path) + 1))


def classify_keys(record: DependencyRecord, reform_simulation) -> KeyClassification:
    """Sort a baseline run's recorded keys into recomputed, flagged and reusable.

    The keys are sorted into those a reform run must recompute, those
    flagged for a current-law call and those it may reuse (see the
    module's documentation); or the classification refuses, with the reason.

    ``reform_simulation`` is the reform run's simulation; current law's
    system is the one it compares with, or, if it does not compare with
    current law, its class's ``default_tax_benefit_system_instance``.

    It refuses when:

    - the reform changes a parameter marked ``index_parameter: true``, whose
      value the run's current-law side takes too;
    - there is no current-law system to compare with;
    - either system's ``structural_reform_report()`` is ``None``: the
      country package does not report its structural reforms;
    - the two systems applied different structural reforms;
    - the reform changes a parameter path that is, lies above or lies under
      a path a country package reports as deciding which structural reforms
      apply (``detection_paths``) or as needing a run without seeds
      (``paths_without_seeds``), in either system's report;
    - the reform adds a parameter path current law lacks;
    - the reform adds, removes, replaces, neutralises or restores a
      variable;
    - a recorded formula built or calculated a simulation not recorded
      with it.

    Besides the recomputed and flagged keys, these keys are never reusable:
    keys on a branch path created more than once while recording, or under
    one; keys stored twice; keys on a branch path whose tax-benefit system
    a formula replaced, or under one; keys with no stored value; and keys
    that depend on a flagged key without exactly one value. A key
    whose calculation read values from an unknown source (a macro-cache
    read) is recomputed whenever the reform changes any parameter path.

    What it cannot see: ``record`` must come from a run under the
    current-law system it compares with (see the module's documentation);
    a variable changed in place (its object's attributes set by a reform)
    is the same variable, since variables are compared by name,
    neutralisation and where their class was defined; and a ``Reform``
    reports the structural reforms of the system it was built on, so a
    country package whose structural reforms follow parameter values must
    apply them to a reform's system and report them there.
    """
    # Asked first: it needs no current-law system, which the next step would
    # build for such a reform.
    refusal = _index_parameter_refusal(reform_simulation)
    if refusal is not None:
        return _refuse(refusal)
    compares = reform_simulation._current_law_source().compares
    current_law_system = _current_law_system_of(reform_simulation, compares=compares)
    if current_law_system is None:
        return _refuse(
            "There is no current-law system to compare the reform with: the "
            "simulation does not compare with current law and its class has "
            "no default_tax_benefit_system_instance."
        )
    reform_system = reform_simulation.tax_benefit_system

    # Structural reforms, as the country package reports them.
    reform_report = reform_system.structural_reform_report()
    current_law_report = current_law_system.structural_reform_report()
    refusal = _structural_reform_refusal(reform_report, current_law_report)
    if refusal is not None:
        return _refuse(refusal)

    # Parameters, variables and what the record says.
    changes = compare_parameter_trees(
        reform_system.parameters, current_law_system.parameters
    )
    refusal = _reported_path_refusal(changes, reform_report, current_law_report)
    if refusal is None:
        refusal = _comparison_refusal(
            changes, record, reform_system, current_law_system
        )
    if refusal is not None:
        return _refuse(refusal)

    changed = _PathMatcher(changes.changed_paths)
    systems = _system_change_effects(record, changed, compares=compares)
    affected = systems.affected | _affected_keys(
        record, changes, changed, compares=compares
    )
    dependents = record.dependents()

    def readers(key: DependencyKey) -> Iterable[DependencyKey]:
        yield from dependents.get(key, ())
        yield from systems.edges.get(key, ())

    recomputed = _recomputed_keys(affected, readers)
    flagged = record.flagged_keys() | systems.flagged
    without_one_value = _keys_without_one_value(record)
    not_comparable = _recomputed_keys(
        (without_one_value & flagged) - recomputed, readers
    )
    reusable = record.keys.keys() - (
        recomputed
        | flagged
        | systems.under_changed_systems
        | without_one_value
        | not_comparable
    )
    conditional = _conditional_keys(flagged, recomputed, reusable, readers)

    return KeyClassification(
        recomputed=frozenset(recomputed),
        flagged=frozenset(flagged),
        reusable=frozenset(reusable),
        conditional=types.MappingProxyType(conditional),
    )


def _structural_reform_refusal(
    reform_report: StructuralReformReport | None,
    current_law_report: StructuralReformReport | None,
) -> str | None:
    """Return why the two systems' structural reforms stop a comparison.

    Returns ``None`` when the country package reports both systems'
    structural reforms and they applied the same ones.
    """
    if reform_report is None or current_law_report is None:
        unreported = [
            which
            for which, report in (
                ("the reform's", reform_report),
                ("current law's", current_law_report),
            )
            if report is None
        ]
        return (
            "The country package does not report its structural reforms "
            f"(structural_reform_report() returns None for {' and '.join(unreported)} "
            "system), so the reform cannot be compared with current law."
        )
    if reform_report.applied == current_law_report.applied:
        return None
    differences = []
    if reform_report.applied - current_law_report.applied:
        differences.append(
            "adds " + _listed(reform_report.applied - current_law_report.applied)
        )
    if current_law_report.applied - reform_report.applied:
        differences.append(
            "drops " + _listed(current_law_report.applied - reform_report.applied)
        )
    return (
        "The reform applies different structural reforms from current law: "
        f"it {' and '.join(differences)}."
    )


def _reported_path_refusal(
    changes: ParameterChanges,
    reform_report: StructuralReformReport,
    current_law_report: StructuralReformReport,
) -> str | None:
    """Return why a changed path near a reported path stops a comparison.

    The reported paths are those either system's report says decide which
    structural reforms apply, then those it says need a run without seeds.
    Returns ``None`` when no changed path is, lies above or lies under one.
    """
    for description, reported_paths in (
        (
            "decide which structural reforms apply",
            reform_report.detection_paths | current_law_report.detection_paths,
        ),
        (
            "the country package reports as needing a run without seeds",
            reform_report.paths_without_seeds | current_law_report.paths_without_seeds,
        ),
    ):
        reported = _PathMatcher(reported_paths)
        if reported:
            matched = reported.matching(changes.changed_paths)
            if matched:
                shown = (path or '"" (the root)' for path in reported_paths)
                return (
                    f"The reform changes {_listed(matched)}, at or near paths "
                    f"that {description} ({_listed(shown)})."
                )
    return None


def _comparison_refusal(
    changes: ParameterChanges,
    record: DependencyRecord,
    reform_system: TaxBenefitSystem,
    current_law_system: TaxBenefitSystem,
) -> str | None:
    """Return why added paths, changed variables or the record stop a comparison.

    Returns ``None`` when the reform adds no parameter path, its variables
    are current law's, and no recorded formula created a simulation.
    """
    if changes.added_paths:
        return (
            "The reform adds parameter paths current law lacks: "
            f"{_listed(changes.added_paths)}."
        )
    variable_differences = _variable_differences(reform_system, current_law_system)
    if variable_differences:
        return (
            "The reform's variables differ from current law's: it "
            f"{'; '.join(variable_differences)}."
        )
    creators = [
        key for key, key_record in record.keys.items() if key_record.created_simulation
    ]
    if creators:
        return (
            "A recorded formula built or calculated a simulation that is not "
            f"recorded with it, while calculating {_listed(creators)}."
        )
    return None


def _paths_to_match(
    read: KeyRecord | SystemChange, *, compares: bool
) -> tuple[str, ...]:
    """Return the parameter paths of ``read`` that a reform's changes can reach.

    Paths read in current law's parameters (``current_law_parameter_paths``)
    are left out for a reform run that ``compares`` with current law: the
    reform leaves current law's values as they are. In a run that does not
    compare with it, those are the run's own parameters.
    """
    if compares:
        return read.parameter_paths
    return read.parameter_paths + read.current_law_parameter_paths


def _affected_keys(
    record: DependencyRecord,
    changes: ParameterChanges,
    changed: _PathMatcher,
    *,
    compares: bool,
) -> set[DependencyKey]:
    """Return the recorded keys the reform's changes reach directly.

    A key is reached when its variable's abolition switch changed, it read
    a changed parameter path (see ``_paths_to_match``), or, when any path
    changed, its calculation read values from an unknown source.
    """
    return {
        key
        for key, key_record in record.keys.items()
        if (
            key.variable in changes.abolished_variables
            or any(
                changed.matches(path)
                for path in _paths_to_match(key_record, compares=compares)
            )
            or (
                changed
                and any(mark.kind == UNKNOWN_SOURCES for mark in key_record.store_marks)
            )
        )
    }


class _SystemChangeEffects(NamedTuple):
    """What the replaced tax-benefit systems of branches change.

    ``under_changed_systems`` are the keys on such branches. ``edges`` gives,
    for each key a formula that replaced a system had read, or that replaced
    one, the keys on the branch. ``affected`` are the keys on a branch whose
    system was built from a changed parameter path, and ``flagged`` those on
    a branch whose system was replaced by a formula that made a current-law
    call.
    """

    under_changed_systems: set[DependencyKey]
    edges: dict[DependencyKey, set[DependencyKey]]
    affected: set[DependencyKey]
    flagged: set[DependencyKey]


def _system_change_effects(
    record: DependencyRecord, changed: _PathMatcher, *, compares: bool
) -> _SystemChangeEffects:
    """Return what the replaced tax-benefit systems of branches change.

    A formula that replaced a branch's system built it from what it had
    read then: when any of that changes, every key on the branch, or on a
    branch under it, may change.
    """
    keys_by_branch_path: dict[BranchPath, list[DependencyKey]] = {}
    for key in record.keys:
        keys_by_branch_path.setdefault(key.branch_path, []).append(key)
    effects = _SystemChangeEffects(set(), {}, set(), set())
    for changed_branch_path, change in record.system_changes.items():
        keys_on_branch = [
            key
            for branch_path, keys in keys_by_branch_path.items()
            if branch_path[: len(changed_branch_path)] == changed_branch_path
            for key in keys
        ]
        effects.under_changed_systems.update(keys_on_branch)
        for source in (*change.reads, *change.changed_by):
            effects.edges.setdefault(source, set()).update(keys_on_branch)
        if any(
            changed.matches(path) for path in _paths_to_match(change, compares=compares)
        ):
            effects.affected.update(keys_on_branch)
        if change.current_law_calls:
            effects.flagged.update(keys_on_branch)
    return effects


def _recomputed_keys(
    affected: set[DependencyKey],
    readers: Callable[[DependencyKey], Iterable[DependencyKey]],
) -> set[DependencyKey]:
    """Return ``affected`` and every key that reads one, at any remove."""
    recomputed = set(affected)
    pending = list(affected)
    while pending:
        for reader in readers(pending.pop()):
            if reader not in recomputed:
                recomputed.add(reader)
                pending.append(reader)
    return recomputed


def _keys_without_one_value(record: DependencyRecord) -> set[DependencyKey]:
    """Return the keys that didn't have exactly one value while recording.

    They are the keys that were never stored, those stored twice, and those on
    a branch path created more than once, or under one.
    """
    recreated_branch_paths = {
        branch_path
        for branch_path, creations in record.branch_creations.items()
        if creations > 1
    }
    return {
        key
        for key, key_record in record.keys.items()
        if not key_record.stored
        or key_record.stored_twice
        or any(
            branch_path in recreated_branch_paths
            for branch_path in _branch_paths_and_ancestors(key.branch_path)
        )
    }


def _conditional_keys(
    flagged: frozenset[DependencyKey],
    recomputed: set[DependencyKey],
    reusable: set[DependencyKey],
    readers: Callable[[DependencyKey], Iterable[DependencyKey]],
) -> dict[DependencyKey, frozenset[DependencyKey]]:
    """Return the flagged keys each reusable key depends on, if any.

    Dependencies are followed through keys not recomputed (a recomputed
    key's readers are recomputed whatever it read).
    """
    flagged_sources = sorted((key for key in flagged if key not in recomputed), key=str)
    depends_on: dict[DependencyKey, int] = {}
    for index, key in enumerate(flagged_sources):
        depends_on[key] = depends_on.get(key, 0) | (1 << index)
    pending = list(flagged_sources)
    while pending:
        key = pending.pop()
        sources = depends_on[key]
        for reader in readers(key):
            if reader in recomputed:
                continue
            reader_sources = depends_on.get(reader, 0)
            if reader_sources | sources != reader_sources:
                depends_on[reader] = reader_sources | sources
                pending.append(reader)
    return {
        key: frozenset(
            source
            for index, source in enumerate(flagged_sources)
            if sources >> index & 1
        )
        for key, sources in depends_on.items()
        if key in reusable
    }
