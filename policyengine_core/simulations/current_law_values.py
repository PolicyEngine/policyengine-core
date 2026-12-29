"""Stored current-law values: export, save, load and the stored form.

A simulation without a reform calculates the current-law values that a reform
simulation over the same population would otherwise calculate again on its
current-law copy. :func:`export_current_law_values` calculates the value of
every variable that declares ``current_law_read = True``, for the calculation
year, its twelve months for monthly variables, or eternity for eternal ones,
and returns them with each entity's ID array as a :class:`CurrentLawValues`.
:meth:`CurrentLawValues.save` writes them to one HDF5 file whose JSON manifest
names the format and its version; :meth:`CurrentLawValues.load` reads it back.

A reform simulation takes them with ``Simulation(..., current_law_values=...)``
or ``Simulation.supply_current_law_values``. It checks only that each entity's
ID array equals the supplied one (and maps Enum values to its own Enum
classes by member name); every other check on where the values came from
belongs to the caller. Every supplied array is a calculated value: never an
input, so uprating and carry-over never start from one.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import uuid
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import numpy as np

from policyengine_core import periods
from policyengine_core.enums import ENUM_ARRAY_DTYPE, Enum, EnumArray
from policyengine_core.errors import CurrentLawValuesMismatchError
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from collections.abc import Mapping

    import h5py

    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable

LOGGER = logging.getLogger(__name__)
"""Logs what happens to supplied values, such as a subsample dropping them."""

FORMAT_NAME = "policyengine-core current-law values"
"""The ``format`` a saved file's manifest names."""

FORMAT_VERSION = 1
"""The version of the format this core writes, and the newest it reads.

A later format that extends this one (a seeds file, for instance) adds groups
and raises the version; this core ignores groups its manifest does not list,
and refuses a version newer than its own.
"""

MANIFEST_ATTRIBUTE = "manifest"
"""The root attribute of a saved file that holds its JSON manifest."""

STRING_DTYPE_LABEL = "str"
"""The dtype a manifest names for strings, saved as UTF-8."""


@dataclasses.dataclass(frozen=True)
class PeriodKey:
    """A period as stored values are keyed by: unit, first day, and size.

    Not ``str(period)``, which does not always give back the period it came
    from. ``size`` is ``None`` for eternity.
    """

    unit: str
    start: str
    size: int | None

    @classmethod
    def from_period(cls, period: Period | str) -> PeriodKey:
        """Return the key of ``period``, a ``Period`` or a string naming one."""
        period = periods.period(period)
        if period.unit == periods.ETERNITY:
            return cls(periods.ETERNITY, str(period.start), None)
        return cls(period.unit, str(period.start), int(period.size))

    def to_period(self) -> Period:
        """Return the period this key stands for."""
        if self.unit == periods.ETERNITY:
            return periods.period(periods.ETERNITY)
        return Period((self.unit, periods.instant(self.start), self.size))

    def to_json(self) -> dict:
        """Return the key as a dictionary with ``unit``, ``start`` and ``size``."""
        return {"unit": self.unit, "start": self.start, "size": self.size}

    @classmethod
    def from_json(cls, data: Mapping) -> PeriodKey:
        """Return the key that :meth:`to_json` gave as ``data``."""
        size = data["size"]
        return cls(
            str(data["unit"]), str(data["start"]), None if size is None else int(size)
        )


ValueKey = tuple[str, PeriodKey]
"""A stored value's key: the variable's name and its period."""


def _enum_member_names(enum_class: type[Enum]) -> tuple[str, ...]:
    """Return an Enum class's member names, in position order."""
    return tuple(item.name for item in enum_class)


def _read_only(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def _sort_key(item: tuple[ValueKey, np.ndarray]) -> tuple:
    (variable, key), _array = item
    return (variable, key.unit, key.start, -1 if key.size is None else key.size)


class CurrentLawValues:
    """Current-law values calculated by a simulation run without a reform.

    ``arrays`` maps ``(variable name, PeriodKey)`` to the value, one element
    per member of the variable's entity, in the order of that entity's ID
    array in ``entity_ids`` (entity key to ID array). Enum values are kept as
    positions, with the member names in position order in ``enum_members``
    (variable name to names); an ``EnumArray`` given without them gives its
    own class's names. ``source_run_id`` names the simulation run they came
    from, for the caller's logs and checks; core does not read it.

    Every array is copied when the object is made and is not writable. Every
    array is a calculated value (``calculated_values``), never an input.
    """

    calculated_values = True

    def __init__(
        self,
        arrays: Mapping[ValueKey, np.ndarray],
        entity_ids: Mapping[str, np.ndarray],
        source_run_id: str | None = None,
        enum_members: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        """Copy and check the arrays and the entities' ID arrays.

        An array of a variable with member names (in ``enum_members``, or
        taken from an ``EnumArray``'s class) is stored as Enum positions.
        A key is unpacked into two items first: one of another length raises
        ``ValueError``, and one that can't be unpacked raises ``TypeError``.
        Raise ``TypeError`` if a pair isn't ``(variable name, PeriodKey)``,
        and ``ValueError`` if an array isn't one-dimensional, if an
        ``EnumArray`` without an Enum class has no names in ``enum_members``,
        or if ``enum_members`` names a variable with no array.
        """
        members = {name: tuple(names) for name, names in (enum_members or {}).items()}
        stored = {}
        for key, array in arrays.items():
            variable, period_key = key
            if not isinstance(variable, str) or not isinstance(period_key, PeriodKey):
                msg = (
                    "CurrentLawValues keys are (variable name, PeriodKey) pairs; "
                    f"got {key!r}."
                )
                raise TypeError(msg)
            if isinstance(array, EnumArray) and variable not in members:
                if array.possible_values is None:
                    msg = (
                        f'The Enum value of "{variable}" has no Enum class, so its '
                        "member names are unknown; give them in enum_members."
                    )
                    raise ValueError(msg)
                members[variable] = _enum_member_names(array.possible_values)
            if variable in members:
                copied = np.asarray(array).astype(ENUM_ARRAY_DTYPE, copy=True)
            else:
                copied = np.array(array, copy=True)
            if copied.ndim != 1:
                msg = (
                    f'The value of "{variable}" for {period_key} is not a '
                    "one-dimensional array."
                )
                raise ValueError(msg)
            stored[(variable, period_key)] = _read_only(copied)
        unused = set(members) - {variable for variable, _ in stored}
        if unused:
            msg = f"enum_members names variables with no value: {sorted(unused)}."
            raise ValueError(msg)
        # Plain dictionaries, so the object pickles and deep-copies; the
        # properties hand out read-only views of them.
        self._arrays = stored
        self._entity_ids = {
            key: _read_only(np.array(ids, copy=True)) for key, ids in entity_ids.items()
        }
        self._enum_members = members
        self.source_run_id = source_run_id

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled or deep-copied object, with its arrays read-only."""
        # Unpickled and deep-copied arrays come back writable.
        self.__dict__.update(state)
        for array in list(self._arrays.values()) + list(self._entity_ids.values()):
            _read_only(array)

    @property
    def arrays(self) -> Mapping[ValueKey, np.ndarray]:
        """The arrays by ``(variable name, PeriodKey)``, as a read-only mapping."""
        return MappingProxyType(self._arrays)

    @property
    def entity_ids(self) -> Mapping[str, np.ndarray]:
        """Each entity's ID array, by entity key, as a read-only mapping."""
        return MappingProxyType(self._entity_ids)

    @property
    def enum_members(self) -> Mapping[str, tuple[str, ...]]:
        """Each Enum variable's member names in position order, read-only."""
        return MappingProxyType(self._enum_members)

    def get(self, variable: str, period: Period | str) -> np.ndarray | None:
        """Return the stored array for ``variable`` and ``period``, or ``None``.

        An Enum value is given as positions (see ``enum_members``). An eternal
        variable's value is stored under the eternity period, so ask for it
        with ``"eternity"``.
        """
        return self._arrays.get((variable, PeriodKey.from_period(period)))

    def __repr__(self) -> str:
        """Return text giving the array count, entity keys and ``source_run_id``."""
        return (
            f"CurrentLawValues({len(self._arrays)} arrays, entities "
            f"{sorted(self._entity_ids)}, source_run_id={self.source_run_id!r})"
        )

    def save(self, path: str | os.PathLike) -> None:
        """Write the values to one HDF5 file at ``path``.

        The file holds each entity's ID array under ``entity_ids/<entity>``,
        each value under ``arrays/<n>``, and, in its root attribute
        ``manifest``, a JSON manifest: the format and its version, the
        policyengine-core version that wrote it, ``source_run_id``,
        ``calculated_values``, and for each array its dataset, dtype,
        variable, period and (for an Enum value) member names. The file is
        written beside ``path`` first and then moved into place, so a reader
        never sees a part-written file.
        """
        import h5py

        path = Path(path)
        # A file of its own beside ``path``, so writers to one path do not
        # collide, and the move into place stays on one file system. Created
        # with mode 0o666, so the process umask gives it the mode any new file
        # gets; HDF5 keeps that mode when it writes the file.
        temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.partial")
        os.close(os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        try:
            with h5py.File(temporary_path, "w") as file:
                entities = []
                for entity_key, ids in sorted(self._entity_ids.items()):
                    dataset = f"entity_ids/{entity_key}"
                    entities.append(
                        {
                            "key": entity_key,
                            "dataset": dataset,
                            "dtype": _write_array(file, dataset, ids, entity_key),
                        }
                    )
                entries = []
                for index, ((variable, key), array) in enumerate(
                    sorted(self._arrays.items(), key=_sort_key)
                ):
                    dataset = f"arrays/{index}"
                    entry = {
                        "variable": variable,
                        "period": key.to_json(),
                        "dataset": dataset,
                        "dtype": _write_array(file, dataset, array, variable),
                    }
                    if variable in self._enum_members:
                        entry["enum_members"] = list(self._enum_members[variable])
                    entries.append(entry)
                manifest = {
                    "format": FORMAT_NAME,
                    "format_version": FORMAT_VERSION,
                    "policyengine_core_version": _core_version(),
                    "source_run_id": self.source_run_id,
                    "calculated_values": self.calculated_values,
                    "entities": entities,
                    "arrays": entries,
                }
                file.attrs[MANIFEST_ATTRIBUTE] = json.dumps(manifest, sort_keys=True)
            temporary_path.replace(path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    @classmethod
    def load(cls, path: str | os.PathLike) -> CurrentLawValues:
        """Read values :meth:`save` wrote.

        Refuses a file whose manifest names another format, or a version of
        this format newer than this core's (``FORMAT_VERSION``). Groups and
        datasets the manifest does not list are ignored.
        """
        import h5py

        with h5py.File(path, "r") as file:
            raw_manifest = file.attrs.get(MANIFEST_ATTRIBUTE)
            if raw_manifest is None:
                msg = (
                    f"{path} has no '{MANIFEST_ATTRIBUTE}' attribute, so it is not a "
                    f"file of the format '{FORMAT_NAME}'."
                )
                raise ValueError(msg)
            manifest = json.loads(raw_manifest)
            if manifest.get("format") != FORMAT_NAME:
                msg = (
                    f"{path} is a file of the format {manifest.get('format')!r}, "
                    f"not '{FORMAT_NAME}'."
                )
                raise ValueError(msg)
            version = manifest.get("format_version")
            if (
                not isinstance(version, int)
                or isinstance(version, bool)
                or not 1 <= version <= FORMAT_VERSION
            ):
                msg = (
                    f"{path} has format version {version!r}; this policyengine-core "
                    f"reads versions 1 to {FORMAT_VERSION}."
                )
                raise ValueError(msg)
            entity_ids = {
                entity["key"]: _read_array(file, entity["dataset"], entity["dtype"])
                for entity in manifest["entities"]
            }
            arrays = {}
            enum_members: dict[str, tuple[str, ...]] = {}
            for entry in manifest["arrays"]:
                variable = entry["variable"]
                key = (variable, PeriodKey.from_json(entry["period"]))
                arrays[key] = _read_array(file, entry["dataset"], entry["dtype"])
                if "enum_members" in entry:
                    names = tuple(entry["enum_members"])
                    if enum_members.setdefault(variable, names) != names:
                        msg = (
                            f'{path} lists different Enum members for "{variable}" '
                            "in different periods."
                        )
                        raise ValueError(msg)
        return cls(
            arrays,
            entity_ids,
            source_run_id=manifest.get("source_run_id"),
            enum_members=enum_members,
        )


def _write_array(file: h5py.File, dataset: str, array: np.ndarray, name: str) -> str:
    """Write ``array`` and return the dtype label the manifest records."""
    import h5py

    kind = array.dtype.kind
    if kind in "biuf":
        file.create_dataset(dataset, data=array)
        return str(array.dtype)
    if kind == "M":
        file.create_dataset(dataset, data=array.view(np.int64))
        return str(array.dtype)
    if kind in "USO":
        strings = []
        for value in array:
            text = value.decode("utf-8") if isinstance(value, bytes) else value
            if not isinstance(text, str):
                msg = (
                    f'The array for "{name}" holds {type(text).__name__} '
                    "values; stored current-law values hold numbers, booleans, "
                    "dates, strings and Enum values."
                )
                raise TypeError(msg)
            strings.append(text)
        file.create_dataset(
            dataset,
            data=np.array(strings, dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )
        return STRING_DTYPE_LABEL
    msg = (
        f'The array for "{name}" has dtype {array.dtype}; stored current-law '
        "values hold numbers, booleans, dates, strings and Enum values."
    )
    raise TypeError(msg)


def _read_array(file: h5py.File, dataset: str, dtype_label: str) -> np.ndarray:
    data = file[dataset]
    if dtype_label == STRING_DTYPE_LABEL:
        return np.array(data.asstr()[()], dtype=object)
    if dtype_label.startswith("datetime64"):
        return np.asarray(data[()], dtype=np.int64).view(dtype_label)
    return np.asarray(data[()], dtype=np.dtype(dtype_label))


def _core_version() -> str | None:
    try:
        return metadata.version("policyengine-core")
    except metadata.PackageNotFoundError:
        return None


def _requested_period(
    simulation: Simulation, period: Period | str | None
) -> Period | str:
    """Return the period an export asked for, by default the simulation's.

    Raises ``ValueError`` for a simulation that compares with current law,
    or when neither gives a period.
    """
    if simulation._current_law_source().compares:
        msg = (
            "export_current_law_values needs a simulation without a reform: this "
            "one compares with current law, so its own values are not current "
            "law's."
        )
        raise ValueError(msg)
    if period is None:
        period = simulation.default_calculation_period
    if period is None:
        msg = (
            "export_current_law_values needs the calculation year: pass period, "
            "or give the simulation a default_calculation_period."
        )
        raise ValueError(msg)
    return period


def export_current_law_values(
    simulation: Simulation,
    period: Period | str | None = None,
    source_run_id: str | None = None,
) -> CurrentLawValues:
    """Calculate and return a simulation's registered current-law values.

    For every variable of the simulation's tax-benefit system that declares
    ``current_law_read = True``: a yearly variable's value for ``period``, a
    monthly variable's for each of its twelve months, and an eternal
    variable's once. A variable defined for another unit (days) is left out,
    with a warning on this module's logger, and a reform simulation reading
    it calculates it. Each entity's ID array is saved with them.

    ``period`` is the calculation year, by default the simulation's
    ``default_calculation_period``. The simulation must not compare with
    current law (built with a reform, or given a ``baseline``): its own values
    are what is exported. ``source_run_id`` is kept with the values.
    """
    year = periods.period(_requested_period(simulation, period))
    if year.unit != periods.YEAR or year.size != 1:
        msg = f"export_current_law_values saves one calculation year; got {year}."
        raise ValueError(msg)
    arrays: dict[ValueKey, np.ndarray] = {}
    enum_members: dict[str, tuple[str, ...]] = {}
    variables = simulation.tax_benefit_system.variables
    for name in sorted(variables):
        variable = variables[name]
        if not variable.current_law_read:
            continue
        if variable.definition_period == periods.YEAR:
            variable_periods = [year]
        elif variable.definition_period == periods.MONTH:
            variable_periods = year.get_subperiods(periods.MONTH)
        elif variable.definition_period == periods.ETERNITY:
            variable_periods = [periods.period(periods.ETERNITY)]
        else:
            LOGGER.warning(
                'Current-law values leave out "%s": values defined for each %s '
                "are not saved, so a reform simulation calculates them.",
                name,
                variable.definition_period,
            )
            continue
        is_enum = variable.value_type == Enum
        population = simulation.populations[variable.entity.key]
        for variable_period in variable_periods:
            values = population(name, variable_period)
            if is_enum and not isinstance(values, EnumArray):
                values = variable.possible_values.encode(np.asarray(values))
            arrays[(name, PeriodKey.from_period(variable_period))] = values
        if is_enum:
            enum_members[name] = _enum_member_names(variable.possible_values)
    entity_ids = {
        key: np.asarray(population.ids)
        for key, population in simulation.populations.items()
    }
    return CurrentLawValues(
        arrays,
        entity_ids,
        source_run_id=source_run_id,
        enum_members=enum_members,
    )


class SuppliedCurrentLawValues:
    """Values supplied to a simulation, ready for its reads.

    ``values`` is the ``CurrentLawValues`` given; ``arrays`` holds its arrays
    keyed the same way, with each Enum value mapped to the variable's Enum
    class in the simulation's current-law system by member name (see
    :func:`prepare_supplied_values`).
    """

    def __init__(
        self, values: CurrentLawValues, arrays: Mapping[ValueKey, np.ndarray]
    ) -> None:
        """Keep ``values``, and ``arrays`` copied into a plain dictionary."""
        self.values = values
        # A plain dictionary, so a simulation holding it pickles and
        # deep-copies.
        self.arrays = dict(arrays)

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled or deep-copied object, with its arrays read-only."""
        # Unpickled and deep-copied arrays come back writable.
        self.__dict__.update(state)
        for array in self.arrays.values():
            _read_only(array)

    def get(self, variable: Variable, period: Period | str | None) -> np.ndarray | None:
        """Return the supplied array for ``variable`` and ``period``, or ``None``.

        An eternal variable's array is looked up under the eternity period,
        whatever ``period`` is.
        """
        if variable.definition_period == periods.ETERNITY:
            key = PeriodKey.from_period(periods.ETERNITY)
        else:
            key = PeriodKey.from_period(period)
        return self.arrays.get((variable.name, key))


def _comparable_ids(ids: np.ndarray) -> np.ndarray:
    """``ids`` with byte strings decoded, so they compare with text.

    A saved file holds string IDs as UTF-8 text, and loads them as ``str``;
    a population may hold them as bytes (as h5py reads fixed-length strings).
    """
    if ids.dtype.kind == "S":
        return np.char.decode(ids, "utf-8")
    if ids.dtype.kind == "O" and any(isinstance(value, bytes) for value in ids):
        return np.array(
            [
                value.decode("utf-8") if isinstance(value, bytes) else value
                for value in ids
            ],
            dtype=object,
        )
    return ids


def _arrays_equal(first: np.ndarray, second: np.ndarray) -> bool:
    try:
        return bool(np.array_equal(first, second))
    except (TypeError, ValueError):
        return False


def check_population(simulation: Simulation, values: CurrentLawValues) -> None:
    """Raise unless each entity's ID array equals the one in ``values``.

    The same entities must be on both sides, and each pair of ID arrays must
    be equal element by element. Raises ``CurrentLawValuesMismatchError``
    naming the first entity that differs.
    """
    populations = simulation.populations
    supplied_ids = values.entity_ids
    entity_keys = list(populations) + [
        key for key in supplied_ids if key not in populations
    ]
    for entity_key in entity_keys:
        if entity_key not in supplied_ids:
            msg = (
                "The supplied current-law values have no ID array for the entity "
                f'"{entity_key}", which this simulation has.'
            )
            raise CurrentLawValuesMismatchError(
                msg,
                entity=entity_key,
            )
        if entity_key not in populations:
            msg = (
                "The supplied current-law values have an ID array for the entity "
                f'"{entity_key}", which this simulation does not have.'
            )
            raise CurrentLawValuesMismatchError(
                msg,
                entity=entity_key,
            )
        ids = _comparable_ids(np.asarray(populations[entity_key].ids))
        expected = _comparable_ids(supplied_ids[entity_key])
        if ids.shape == expected.shape and _arrays_equal(ids, expected):
            continue
        if ids.shape == expected.shape:
            different = np.flatnonzero(
                np.array(
                    [left != right for left, right in zip(ids, expected, strict=False)]
                )
            )
            detail = (
                f"the {len(ids)} IDs differ, first at position {int(different[0])} "
                f"({ids[different[0]]!r} here, {expected[different[0]]!r} "
                "in the values)"
            )
        else:
            detail = f"it has {len(ids)} IDs here and {len(expected)} in the values"
        msg = (
            "The supplied current-law values were calculated for another "
            f'population: the entity "{entity_key}" does not match ({detail}).'
        )
        raise CurrentLawValuesMismatchError(
            msg,
            entity=entity_key,
        )


def prepare_supplied_values(
    values: CurrentLawValues, system: TaxBenefitSystem
) -> SuppliedCurrentLawValues:
    """Ready ``values`` for a simulation whose current-law system is ``system``.

    Each Enum value becomes an ``EnumArray`` of the variable's Enum class in
    ``system``, mapped by member name, not writable. Raises
    ``CurrentLawValuesMismatchError`` naming the variable when an array's
    length differs from its variable's entity's ID array (the variable moved
    to another entity, for instance), when a saved member name is not in the
    Enum class or a saved position is outside the saved names, or when the
    variable is an Enum in one and not the other. A variable ``system`` does
    not have is kept as it is: no declared read can reach it. Call it after
    :func:`check_population`.
    """
    lookups = {}
    arrays = {}
    for (variable_name, key), array in values.arrays.items():
        variable = system.variables.get(variable_name)
        saved_members = values.enum_members.get(variable_name)
        if variable is None:
            arrays[(variable_name, key)] = array
            continue
        entity_ids = values.entity_ids.get(variable.entity.key)
        if entity_ids is None or len(array) != len(entity_ids):
            msg = (
                f'The supplied value of "{variable_name}" for {key.unit} '
                f"{key.start} has {len(array)} elements, but its entity "
                f'"{variable.entity.key}" has '
                f"{'no ID array' if entity_ids is None else f'{len(entity_ids)} IDs'} "
                "in the values."
            )
            raise CurrentLawValuesMismatchError(
                msg,
                variable=variable_name,
            )
        is_enum = variable.value_type == Enum
        if is_enum != (saved_members is not None):
            msg = (
                f'"{variable_name}" is {"an" if is_enum else "not an"} Enum '
                "variable in the current-law system, but its supplied value is "
                f"{'not an' if is_enum else 'an'} Enum value."
            )
            raise CurrentLawValuesMismatchError(
                msg,
                variable=variable_name,
            )
        if is_enum:
            if variable_name not in lookups:
                enum_class = variable.possible_values
                positions = {item.name: item.index for item in enum_class}
                missing = [name for name in saved_members if name not in positions]
                if missing:
                    msg = (
                        f'The supplied values of "{variable_name}" name Enum '
                        f"members {missing} that its Enum class in the current-law "
                        "system does not have."
                    )
                    raise CurrentLawValuesMismatchError(
                        msg,
                        variable=variable_name,
                    )
                lookup = np.array(
                    [positions[name] for name in saved_members], dtype=ENUM_ARRAY_DTYPE
                )
                lookups[variable_name] = (lookup, enum_class)
            lookup, enum_class = lookups[variable_name]
            if array.size and (array.min() < 0 or array.max() >= len(lookup)):
                msg = (
                    f'The supplied values of "{variable_name}" hold Enum positions '
                    f"from {int(array.min())} to {int(array.max())}, outside the "
                    f"{len(lookup)} member names saved with them."
                )
                raise CurrentLawValuesMismatchError(
                    msg,
                    variable=variable_name,
                )
            prepared = _read_only(EnumArray(lookup[array], enum_class))
        else:
            prepared = array
        arrays[(variable_name, key)] = prepared
    return SuppliedCurrentLawValues(values, arrays)
