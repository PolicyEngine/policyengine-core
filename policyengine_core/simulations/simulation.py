"""The ``Simulation`` class, which calculates a country model's variables."""

from __future__ import annotations

import errno
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Set, Tuple, Type, Union

import numpy as np
import pandas as pd

from policyengine_core.simulations._simulation_branches import (
    _branch_clone,
    _BranchClone,
)

# First, as in simulations/__init__.py: _simulation_branches imports commons,
# which must load before the holders and parameters that the imports below load.
# isort: split
from policyengine_core._step_timings import _call_step, _timed_step
from policyengine_core.data.dataset import Dataset
from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.storage_directory import (
    TemporaryStorageDirectory,
    directory_containing,
)
from policyengine_core.data_storage.storage_keys import check_branch_name
from policyengine_core.data_storage.store_history import StoreHistory
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders.holder import Holder
from policyengine_core.parameters import get_parameter
from policyengine_core.periods.helpers import period
from policyengine_core.simulations._frames import (
    _RERUNS_AFTER_INPUT_CHANGE,
    _calculation_frames,
    _dependency_recordings_open,
    _formula_simulation,
    _Frame,
    _frame_for,
    _note_input_change,
    _note_unobserved_activity,
    _note_unrecorded_simulation,
    _restricted_frames,
    _taint_waiting_frames,
)
from policyengine_core.simulations._input_periods import (
    _end_order,
    _latest_input_key,
    _uprating_index_value,
)
from policyengine_core.simulations._simulation_cached_calculation import _untraced
from policyengine_core.simulations._simulation_current_law import _CurrentLawSource
from policyengine_core.simulations._simulation_dataset_inputs import _prepare_inputs
from policyengine_core.simulations._simulation_reforms import PreservedUserInput
from policyengine_core.simulations._simulation_samples import NpEncoder, _Samples
from policyengine_core.tools.google_cloud import download_gcs_file, parse_gs_url
from policyengine_core.tools.hugging_face import *
from policyengine_core.tools.hugging_face import (
    download_huggingface_dataset,
    parse_hf_url,
)
from policyengine_core.tracers import FullTracer, SimpleTracer

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core._calculation_counts import CalculationCounts
    from policyengine_core.experimental import MemoryConfig
    from policyengine_core.periods import Instant, Period
    from policyengine_core.populations import Population
    from policyengine_core.reforms.reform import Reform
    from policyengine_core.simulations.current_law_values import (
        CurrentLawValues,
        SuppliedCurrentLawValues,
    )
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.tracers.dependency_recorder import DependencyRecorder

# Names other code imports from this module, most now defined in its parts.
__all__ = [
    "_RERUNS_AFTER_INPUT_CHANGE",
    "Holder",
    "NpEncoder",
    "PreservedUserInput",
    "Simulation",
    "_BranchClone",
    "_CurrentLawSource",
    "_Frame",
    "_branch_clone",
    "_calculation_frames",
    "_end_order",
    "_formula_simulation",
    "_frame_for",
    "_latest_input_key",
    "_note_input_change",
    "_note_unobserved_activity",
    "_note_unrecorded_simulation",
    "_prepare_inputs",
    "_restricted_frames",
    "_stable_hash_to_seed",
    "_taint_waiting_frames",
    "_untraced",
    "_uprating_index_value",
    "get_parameter",
    "make_non_writable",
    "refuse_on_read_only",
]


def _make_folders(path: str) -> None:
    """Make ``path`` and its parents, as ``os.makedirs(path, exist_ok=True)`` does.

    ``Path("")`` names the current folder, so an empty path is refused
    here with the error ``os.makedirs`` gives for it.
    """
    if path == "":
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    Path(path).mkdir(parents=True, exist_ok=True)


def _stable_hash_to_seed(value: str) -> int:
    """Deterministically hash a string to an int suitable for numpy.random.seed.

    Python's built-in ``hash()`` is randomized per process (PYTHONHASHSEED) for
    strings, which makes seeds derived from it non-reproducible across runs.
    Use a stable cryptographic hash truncated to the seed range instead.
    """
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 1000000


class Simulation(_Samples):
    """Represents a simulation, and handles the calculation logic."""

    default_tax_benefit_system: type[TaxBenefitSystem] = None
    """The default tax-benefit system class to use if none is provided."""

    # Counters read on every calculation (see ``set_input``). Class defaults,
    # so a subclass that skips ``__init__`` reads them too; incrementing one
    # gives the simulation its own.
    _input_epoch: int = 0  # drops on this simulation
    _inputs_set: int = 0  # inputs stored through ``Holder.set_input``
    _calculations_in_flight: int = 0  # ``calculate``/``calculate_add`` running
    _calculations_started: int = 0  # ``_calculate`` calls begun
    _requested_variables: set | None = None
    _store_history: StoreHistory | None = None  # see ``_get_store_history``
    _open_frames: set | None = None  # the ``_Frame``s open here, any thread
    # Set while ``count_calculations`` runs; see ``_calculation_counts.py``.
    _calculation_counts: CalculationCounts | None = None
    # Set while ``record_dependencies`` runs; see ``tracers.dependency_recorder``.
    _dependency_recorder: DependencyRecorder | None = None

    default_tax_benefit_system_instance: TaxBenefitSystem = None
    """The default tax-benefit system instance to use if none is provided. This requires
    that the tax-benefit system is built before the class is defined: a country package
    builds it when imported, which slows down the import but may speed up individual
    simulations, and the country template builds it when the class is first read.
    """

    default_dataset: str | type[Dataset] | Dataset | None = None
    """The default dataset to use if none is provided: a dataset class, a
    dataset, or the text address of one."""

    default_role: str = "member"
    """The default role to assign people to groups if none is provided."""

    default_input_period: str = None
    """The default period to use when inputting variables."""

    default_calculation_period: str = None
    """The default period to calculate for if none is provided."""

    datasets: ClassVar[list[Dataset]] = []
    """The list of datasets available for this simulation."""

    _supplied_current_law: SuppliedCurrentLawValues | None = None
    """Stored current-law values supplied to this simulation, ready for its
    reads (see :meth:`supply_current_law_values`)."""

    is_over_dataset: bool = False
    """Whether this simulation is built over a dataset."""

    macro_cache_read: bool = False
    """Whether to read from the macro cache."""

    macro_cache_write: bool = False
    """Whether to write to the macro cache."""

    start_instant: Instant | None = None
    """The earliest data input instant of the simulation."""

    # Set by ``make_read_only``; see ``read_only``.
    _read_only: bool = False

    # The parameter tree's top node's ``children`` mapping, and the nodes
    # counting changes to the tree (see ``change_counting_nodes``) with their
    # counts, when ``make_read_only`` ran.
    _read_only_parameters: (
        tuple[dict[str, Any] | None, tuple[tuple[Any, int], ...]] | None
    ) = None

    @property
    def read_only(self) -> bool:
        """Whether the simulation refuses changes (see :meth:`make_read_only`).

        A read-only simulation refuses changes to its inputs, stored values and
        tax-benefit system. Only :meth:`make_read_only` sets it, and it is copied to
        nothing else: a clone or branch of a read-only simulation is not read-only.
        """
        return self._read_only

    # The temporary folder this simulation made for the values it stores on
    # disk, if it made one (see ``data_storage_dir``).
    _storage_directory: TemporaryStorageDirectory = None
    # The folder that one is made in; ``None`` for the default temporary
    # folder (see ``clone``).
    _storage_dir_parent: str = None
    # The process ``_data_storage_dir`` is for: the one that made the
    # simulation or the folder, or first stored a value on disk in it.
    _storage_dir_pid: int = None
    # The live temporary folder a simulation made that is or contains this
    # simulation's folder, or, until this one makes its folder, the folder
    # it will make it in: kept alive while this simulation is, since
    # removing it would remove this simulation's folder (see
    # ``_data_storage_dir``).
    _storage_dir_keeper: TemporaryStorageDirectory = None

    @property
    def _data_storage_dir(self) -> str | None:
        """The folder this simulation stores values on disk in, once it has one.

        Set it to choose the folder (see ``data_storage_dir``).
        """
        # Kept in the instance's ``__dict__`` under the same name, which
        # this property takes precedence over.
        return self.__dict__.get("_data_storage_dir")

    @_data_storage_dir.setter
    def _data_storage_dir(self, path: str | None) -> None:
        self.__dict__["_data_storage_dir"] = path
        # A folder in a temporary folder a simulation made (another
        # simulation's, given to this one, say) goes when that one is
        # removed, so this simulation keeps that one alive.
        self._storage_dir_keeper = (
            None if path is None else directory_containing(os.fspath(path))
        )

    @property
    def tax_benefit_system(self) -> TaxBenefitSystem:
        """The tax-benefit system the simulation calculates with.

        Kept in the instance's ``__dict__`` under the same name, which this
        property takes precedence over, so ``clone`` copies it with the rest
        of the instance. Assigning it on a read-only simulation raises
        ``ReadOnlySimulationError`` (see :meth:`make_read_only`).
        """
        try:
            return self.__dict__["tax_benefit_system"]
        except KeyError:
            msg = (
                f"{type(self).__name__!r} object has no attribute 'tax_benefit_system'"
            )
            raise AttributeError(msg) from None

    @tax_benefit_system.setter
    def tax_benefit_system(self, system: TaxBenefitSystem) -> None:
        refuse_on_read_only(self, "Assigning tax_benefit_system")
        self.__dict__["tax_benefit_system"] = system
        recorder = self.__dict__.get("_dependency_recorder")
        if recorder is not None:
            recorder._system_assigned(self)

    @tax_benefit_system.deleter
    def tax_benefit_system(self) -> None:
        refuse_on_read_only(self, "Deleting tax_benefit_system")
        try:
            del self.__dict__["tax_benefit_system"]
        except KeyError:
            msg = "tax_benefit_system"
            raise AttributeError(msg) from None

    def __init__(
        self,
        tax_benefit_system: TaxBenefitSystem = None,
        populations: dict[str, Population] | None = None,
        situation: dict | None = None,
        dataset: str | type[Dataset] | Dataset | pd.DataFrame | None = None,
        reform: Reform = None,
        trace: bool = False,
        default_input_period: str | None = None,
        default_calculation_period: str | None = None,
        current_law_values: CurrentLawValues | None = None,
    ) -> None:
        """Build a simulation from a situation, populations or a dataset.

        Without ``tax_benefit_system``, the class's
        ``default_tax_benefit_system_instance`` is used if it is set and there is no
        ``reform``; otherwise a new ``default_tax_benefit_system`` is built with
        ``reform``. ``situation`` is a situation dictionary, read by
        ``SimulationBuilder``. ``populations`` are populations already built.
        ``dataset`` is a ``Dataset`` class or instance, a data frame, or a dataset name,
        file path, ``hf://`` URL or ``gs://`` URL; without one, the class's
        ``default_dataset`` is used. A situation together with a dataset (given, or the
        class's default) raises ``ValueError``. ``reform`` is applied to the system
        (``apply_reform_set``) and makes the simulation compare with current law.
        ``trace`` turns on a ``FullTracer``, ``default_input_period`` and
        ``default_calculation_period`` replace the class's defaults, and
        ``current_law_values`` are supplied with :meth:`supply_current_law_values`.
        """
        self.default_input_period = default_input_period or self.default_input_period
        self.default_calculation_period = (
            default_calculation_period or self.default_calculation_period
        )
        if tax_benefit_system is None:
            if self.default_tax_benefit_system_instance is not None and reform is None:
                tax_benefit_system = self.default_tax_benefit_system_instance
            else:
                tax_benefit_system = _call_step(
                    "Simulation.default_tax_benefit_system",
                    lambda: self.default_tax_benefit_system(reform=reform),
                )
            self.tax_benefit_system = tax_benefit_system

        self.reform = reform
        self.tax_benefit_system = tax_benefit_system
        self.branch_name = "default"
        self.dataset = dataset

        if dataset is None and self.default_dataset is not None:
            dataset = self.default_dataset
        self.is_over_dataset = dataset is not None

        self.invalidated_caches = set()
        self._fast_cache: dict = {}
        # ``set_input`` records each (variable_name, branch_name, period) it
        # populates so ``_invalidate_all_caches`` can tell user-provided
        # source data apart from formula-computed caches. Without this the
        # post-``apply_reform`` cache wipe would also wipe the dataset the
        # simulation was loaded from. The record follows this simulation's
        # storage: each entry names one stored value (the period is the one
        # storage keys it under), ``delete_arrays`` drops the entries for the
        # values it deletes, and ``clone`` (so also ``get_branch``) gives the
        # copy its own record.
        self._user_input_keys: set[tuple[str, str, Period]] = set()
        # What this simulation's values may have been calculated from; each
        # branch starts with a copy (see ``set_input``).
        self._store_history = StoreHistory()
        self.debug: bool = False
        self.trace: bool = trace
        self.tracer: SimpleTracer = SimpleTracer() if not trace else FullTracer()
        self.opt_out_cache: bool = False
        # controls the spirals detection; check for performance impact if > 1
        self.max_spiral_loops: int = 10
        self.memory_config: MemoryConfig = None
        self._data_storage_dir: str = None
        self._storage_dir_pid = os.getpid()

        self.branches: dict[str, Simulation] = {}
        self.has_axes = False

        np.random.seed(0)  # noqa: NPY002  # formulas draw from numpy's global generator

        if situation is not None:
            if dataset is not None:
                msg = (
                    "You provided both a situation and a dataset. Only one "
                    "input method is allowed."
                )
                raise ValueError(msg)
            self.build_from_populations(self.tax_benefit_system.instantiate_entities())
            from policyengine_core.simulations.simulation_builder import (
                SimulationBuilder,
            )  # Import here to avoid circular dependency

            builder = SimulationBuilder()
            builder.default_period = self.default_input_period
            builder.build_from_dict(self.tax_benefit_system, situation, self)
            self.has_axes = builder.has_axes

        if populations is not None:
            self.build_from_populations(populations)

        if dataset is not None:
            if isinstance(dataset, str):
                if "hf://" in dataset:
                    owner, repo, filename, version = parse_hf_url(dataset)
                    dataset = download_huggingface_dataset(
                        repo=f"{owner}/{repo}",
                        repo_filename=filename,
                        version=version,
                    )
                elif "gs://" in dataset:
                    bucket, file_path, version = parse_gs_url(dataset)
                    dataset = download_gcs_file(
                        bucket=bucket,
                        file_path=file_path,
                        version=version,
                    )
                datasets_by_name = {dataset.name: dataset for dataset in self.datasets}
                if dataset in datasets_by_name:
                    dataset = datasets_by_name.get(dataset)
                elif Path(dataset).exists():
                    dataset = Dataset.from_file(dataset, self.default_input_period)
            if isinstance(dataset, type):
                self.dataset: Dataset = dataset(require=True)
            elif isinstance(dataset, pd.DataFrame):
                self.dataset = Dataset.from_dataframe(
                    dataset, self.default_input_period
                )
            else:
                self.dataset = dataset
            self.build_from_dataset()

        self.tax_benefit_system.simulation = self

        if self.reform is not None:
            self.tax_benefit_system.apply_reform_set(self.reform)

        # Backwards compatibility methods
        self.calc = self.calculate
        self.df = self.calculate_dataframe

        recorded_input_names = {
            name for name, _branch_name, _period in self._user_input_keys
        }
        if populations is not None:
            # Populations passed in may already hold values this simulation
            # did not record.
            recorded_input_names.update(
                name
                for population in self.populations.values()
                for name, holder in population._holders.items()
                if len(holder.get_known_periods()) > 0
            )
        # A reform may have moved a recorded variable to another entity, leaving
        # its value in a holder this simulation no longer reads.
        self.input_variables = [
            name
            for name, variable in self.tax_benefit_system.variables.items()
            if name in recorded_input_names
            and name in self.populations[variable.entity.key]._holders
        ]

        self.situation_input = situation
        if self.situation_input is not None:
            original_input = json.loads(json.dumps(self.situation_input))
            if original_input.get("axes") is not None:
                original_input["axes"] = {}
            # Hash the situation input to a random number, so situations with axes
            # behave the same ways as the same situations without axes.
            # ``sort_keys=True`` keeps the hash stable across equivalent inputs built
            # from differently ordered dicts, and ``_stable_hash_to_seed`` keeps it
            # stable across Python processes (built-in ``hash`` is randomized per
            # process).
            hashed_input = _stable_hash_to_seed(
                json.dumps(original_input, sort_keys=True)
            )
            np.random.seed(hashed_input)  # noqa: NPY002  # formulas draw from numpy's global generator

        # A reform simulation compares with current law. The simulation that
        # calculates its current-law values is built when first needed (see
        # ``current_law_simulation``), from the inputs held then.
        self._current_law = _CurrentLawSource(self, compares=reform is not None)

        self.parent_branch = None

        # Stored current-law values, checked against the population just
        # built (see ``supply_current_law_values``).
        if current_law_values is not None:
            self.supply_current_law_values(current_law_values)

        if _dependency_recordings_open():
            _note_unrecorded_simulation(self)

    @_timed_step()
    def _build_current_law_simulation(self) -> Simulation:
        """Build the simulation that calculates this one's current-law values.

        Called the first time a simulation that compares with current law needs
        current-law values (see :meth:`current_law_simulation`), which may be in the
        middle of a calculation, and by :meth:`subsample` to build a copy it built again
        from the new sample. Country packages may override it to give the copy their own
        state; an override must not read current-law values or ``baseline`` itself.

        The copy is a branch of this simulation named ``baseline``, traced in this
        simulation, under the class's ``default_tax_benefit_system_instance``. It keeps
        the inputs this simulation holds now and none of the values it has calculated,
        which were calculated under the reform: so an input set on this simulation
        before the copy is built reaches the copy, and one set afterwards does not.
        """
        # A branch registered under the name, by code that ran before the copy
        # was needed, may hold the reform's values; the copy replaces it.
        self.branches.pop("baseline", None)
        copy = self._make_current_law_branch(self.default_tax_benefit_system_instance)
        # The branch started from everything this simulation holds, including
        # what it calculated under the reform. Keep only the inputs, and read
        # macro-cache files as this simulation does.
        macro_cache_read = self.macro_cache_read
        copy.drop_computed_arrays()
        copy.macro_cache_read = macro_cache_read
        # Nor has the copy requested what this simulation requested, which
        # ``requires_computation_after`` reads, or anything to delete once a
        # calculation ends, as a spiral in this simulation queues.
        copy._requested_variables = set()
        copy.invalidated_caches = set()
        return copy

    @property
    def trace(self) -> bool:
        """Whether the simulation traces its calculations.

        Assigning it replaces ``tracer``: with a new ``FullTracer`` when true, a new
        ``SimpleTracer`` when false. While :meth:`record_dependencies` runs, the
        simulation stays traced and keeps its recording tracer, whatever is assigned.
        """
        return self._trace

    @trace.setter
    def trace(self, trace: SimpleTracer) -> None:
        recorder = self.__dict__.get("_dependency_recorder")
        if recorder is not None:
            # Recording needs tracing: while ``record_dependencies`` runs, the
            # simulation keeps its recording tracer whatever is assigned (see
            # there).
            self._trace = True
            self.tracer = recorder._tracer_for(self)
            return
        self._trace = trace
        if trace:
            self.tracer = FullTracer()
        else:
            self.tracer = SimpleTracer()

    def create_shortcuts(self) -> None:
        """Make each population an attribute named by its entity's key (``person``)."""
        for population in self.populations.values():
            # create shortcut simulation.person and simulation.household (for instance)
            setattr(self, population.entity.key, population)

    @property
    def data_storage_dir(self) -> str:
        """The folder this simulation stores values on disk in when memory is short.

        See ``MemoryConfig``. Set ``_data_storage_dir`` to choose the folder: it is
        created on first use if it does not exist. Nothing removes it, unless it is in a
        temporary folder a simulation made, which this simulation then keeps alive, and
        which removes it with everything else in it once nothing keeps it. Otherwise
        this is a new temporary folder, removed once this simulation, every disk storage
        in the folder (those its clones and branches copied included), every simulation
        given a folder in it and every temporary folder made in it are garbage-collected
        in this process, or at interpreter exit, except the subfolders of disk storages
        that preserve theirs. In a process forked from the one the folder is for, this
        is a new folder for that process, made inside that one. See the
        ``storage_directory`` module for what this guarantees.
        """
        pid = os.getpid()
        if self._data_storage_dir is not None and self._storage_dir_pid not in (
            None,
            pid,
        ):
            # Forked from the process the folder is for. Disk storages each
            # process made for a variable in one folder would write the same
            # files, and each would remove the other's when collected, so
            # this process stores new values in a folder of its own. It goes
            # inside the folder it inherited, so if the other process made
            # that one, it removes this one with it, however this process
            # ends. The disk storages this process has copies of still read
            # the other's files (see ``OnDiskStorage._path_to_write``).
            inherited = self._data_storage_dir
            self._data_storage_dir = None
            self._storage_directory = None
            if inherited != "" and Path(inherited).is_dir():
                self._storage_dir_parent = inherited
        if self._data_storage_dir is None:
            if self._storage_dir_parent is not None:
                _make_folders(self._storage_dir_parent)
            self._storage_directory = TemporaryStorageDirectory(
                self._storage_dir_parent
            )
            self._data_storage_dir = self._storage_directory.path
        elif not self._made_data_storage_dir():
            _make_folders(self._data_storage_dir)
        self._storage_dir_pid = pid
        return self._data_storage_dir

    def _made_data_storage_dir(self) -> bool:
        """Whether this simulation made the folder it stores values on disk in."""
        return (
            self._storage_directory is not None
            and self._storage_directory.path == self._data_storage_dir
        )

    def get_branch(
        self, name: str = "branch", clone_system: bool = False
    ) -> Simulation:
        """Create a clone of this simulation whose calculations the original traces.

        The branch starts from the values this simulation has cached when the
        branch is created. It does not copy them up front: each of the
        branch's holders gets its own index of this simulation's arrays, and
        copies an array the first time the branch reads it. A numpy array the
        branch never reads is never copied (masked arrays, and values that
        are not numpy arrays, are copied when the branch is created).

        What the branch stores (``set_input``, calculations, deletions) goes
        into its own index only, and what it reads is its own copy, so
        nothing done through the branch changes this simulation's values.
        What this simulation stores after branching stays out of the branch.

        The one difference from copying every array up front: code that writes in place
        into one of this simulation's cached arrays (``array[mask] = 0`` or
        ``array += 1``, instead of storing a new array with ``set_input``) after
        branching also changes the value the branch reads, if the branch has not read
        that array yet.

        As with the rest of a simulation, a branch is not safe to read from several
        threads at once: two first reads of the same array can each make a copy.

        A new branch starts with the values this simulation holds; asked for
        a name it already has, this returns that branch as it is. An input
        set on the branch drops those that may have been calculated from the
        value it replaces (see :meth:`set_input`). A branch whose
        tax-benefit system or parameters are changed should call
        :meth:`drop_computed_arrays` before calculating.

        On a read-only simulation (see :meth:`make_read_only`), a name it has not
        registered gives a new branch every time, which is not kept in ``branches``:
        nothing done through it stays in this simulation. The branch is not read-only. A
        name registered before ``make_read_only`` gives that branch, as it is.

        On a simulation built with a reform (not on its branches, which get a
        new branch under the name), ``"baseline"`` gives its current-law copy
        while that copy is not built yet, building it (see
        :meth:`current_law_simulation`). A built copy is registered under the
        name, on a read-only simulation too, so the name gives it as any
        registered branch; code that removed it from ``branches`` gets a new
        branch.

        Args:
            name (str, optional): Name of the branch. Defaults to "branch".
            clone_system (bool, optional): Whether to clone the tax-benefit system. Use
                this if you're changing policy parameters. Defaults to False.

        Returns:
            Simulation: The cloned simulation.

        Raises:
            ValueError: A new branch name contains ``:``.

        """
        if name == self.branch_name:
            return self
        if name == "baseline" and name not in self.branches:
            current_law = self._current_law_source()
            if (
                current_law.owner is self
                and current_law.compares
                and current_law.simulation is None
                and not current_law.building
            ):
                # Construction used to register the current-law copy under
                # this name, and code reached it here. Code that removed a
                # registered copy gets a new branch, as before.
                return current_law.get(make_read_only=False)
        if name in self.branches:
            branch = self.branches[name]
            frames = _calculation_frames.get()
            if frames:
                # The lookup name can differ from the branch object's own
                # name, so retain the registration actually resolved.
                frames[-1].registrations.add((self, name, branch))
            return branch
        check_branch_name(name)
        request = _BranchClone(self)
        token = _branch_clone.set(request)
        try:
            branch = self.clone(clone_tax_benefit_system=clone_system)
        finally:
            request.pending = False
            _branch_clone.reset(token)
        # The branch reads this simulation's current-law copy (see ``clone``),
        # and the values supplied for it.
        branch.__dict__["_current_law"] = self._current_law_source()
        branch.__dict__["_supplied_current_law"] = self._supplied_current_law
        if not self.read_only:
            self.branches[name] = branch
        branch.branch_name = name
        branch.parent_branch = self
        branch._fixed_point_branch = True
        frames = _calculation_frames.get()
        if not frames:
            _note_unobserved_activity()
        for frame in frames:
            frame.attempt_cache.clear()
            frame.created_branches[branch] = (self, name)
        recorder = getattr(self, "_dependency_recorder", None)
        if recorder is not None:
            # Before ``trace``, whose setter then keeps the recorder.
            branch.__dict__["_dependency_recorder"] = recorder
        if self.trace:
            branch.trace = True
            branch.tracer = self.tracer
        if recorder is not None:
            current_law = self.__dict__.get("_current_law")
            recorder._branch_created(
                self,
                branch,
                clone_system,
                current_law_copy=name == "baseline"
                and getattr(current_law, "building", False),
            )
        counts = getattr(self, "_calculation_counts", None)
        if counts is not None:
            branch.__dict__["_calculation_counts"] = counts
        return branch

    @contextmanager
    def temporary_branch(
        self, name: str = "branch", clone_system: bool = False
    ) -> Iterator[Simulation]:
        """Give a new branch for the length of a ``with`` block.

        For a formula that needs a changed copy of this simulation (raised
        inputs, for example) and should leave nothing behind::

            with simulation.temporary_branch("raised_earnings") as branch:
                branch.set_input("earnings", period, raised_earnings)
                raised = branch.calculate("net_income", period)

        The branch is made by :meth:`get_branch`, so it is part of this simulation as
        any other branch is. A simulation that keeps its branches holds it in
        ``branches`` only while the block runs: when the block ends, normally or by
        raising, the branch is removed, unless the block already removed it or put
        another branch under its name, which then stays. If making the branch fails,
        nothing is left under its name. A read-only simulation (see
        :meth:`make_read_only`) never keeps it, so there is nothing to remove, and each
        block gets a new branch.

        Without ``clone_system`` the branch shares this simulation's
        tax-benefit system, so a change to the system or its parameters made
        through the branch (``neutralize_variable``, a parameter update)
        changes this simulation too, and stays after the block. Pass
        ``clone_system=True`` for such changes, and call
        :meth:`drop_computed_arrays` on the branch before calculating, as
        with :meth:`get_branch`.

        A name this simulation already holds in ``branches``, or its own
        ``branch_name``, raises ``ValueError`` before anything changes:
        :meth:`get_branch` would return that branch, or this simulation
        itself, which the block would then change and remove. As with
        :meth:`get_branch`, a new branch name cannot contain a colon (``:``).
        You can use an ancestor's name if it meets these conditions.

        Args:
            name (str, optional): Name of the branch. Defaults to "branch".
            clone_system (bool, optional): Whether the branch gets its own
                copy of the tax-benefit system, as in :meth:`get_branch`.
                Defaults to False.

        Yields:
            Simulation: The new branch.

        Raises:
            ValueError: ``name`` contains a colon, matches this simulation's
                branch name, or names a branch this simulation holds.

        """
        if name == self.branch_name:
            msg = (
                f"A temporary branch can't be named {name!r}: that is this "
                "simulation's own branch name, so get_branch would return "
                "the simulation itself."
            )
            raise ValueError(msg)
        if name in self.branches:
            msg = (
                f"A temporary branch can't be named {name!r}: this simulation "
                "already holds a branch with that name, which the block would "
                "change and remove."
            )
            raise ValueError(msg)
        try:
            branch = self.get_branch(name, clone_system=clone_system)
        except BaseException:
            # The name was free before this call, so a branch now under it
            # was registered by this call (by core, before an override of
            # get_branch raised).
            self.branches.pop(name, None)
            raise
        try:
            yield branch
        finally:
            # Remove only the branch this block was given: the block may have
            # replaced it, and a read-only simulation never kept it.
            if self.branches.get(name) is branch:
                del self.branches[name]
