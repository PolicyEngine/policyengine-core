"""The ``TaxBenefitSystem`` class, which holds a country model's legislation."""

from __future__ import annotations

import contextlib
import copy
import glob
import importlib
import inspect
import logging
import os
import traceback
import typing
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Type,
    Union,
    cast,
)

import yaml

from policyengine_core import _calculation_counts, commons, periods, variables
from policyengine_core._public_names.internal import internal
from policyengine_core._step_timings import _system_tree, _timed_step
from policyengine_core.data_structures.reference import Reference
from policyengine_core.errors import VariableNotFoundError
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterNodeAtInstant,
)
from policyengine_core.parameters._tree_state import raise_every_version
from policyengine_core.parameters.parameter_node import holds_instant
from policyengine_core.parameters.parameter_paths import declare_parameter_paths
from policyengine_core.periods import Instant, Period
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.taxbenefitsystems._abolition_switches import abolition_switches
from policyengine_core.taxbenefitsystems._applied_reforms import (
    WHILE_APPLYING,
    _ReformWrites,
    note_simulation_read,
)
from policyengine_core.taxbenefitsystems._variable_loading import _VariableLoading
from policyengine_core.taxbenefitsystems.parameter_build import (
    ParameterStep,
    apply_parameter_changes,
    applying_reform,
    build_parameters,
    take_returned_tree,
    working_out_changes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from policyengine_core.entities import Entity, GroupEntity
    from policyengine_core.reforms.structural_reform_report import (
        StructuralReformReport,
    )
    from policyengine_core.simulations import Simulation
    from policyengine_core.taxbenefitsystems.tax_year import TaxYear
    from policyengine_core.variables import Variable

log = logging.getLogger(__name__)


class TaxBenefitSystem(_VariableLoading, _ReformWrites):
    """Represents the legislation.

    It stores parameters (values defined for everyone) and variables (values defined for
    some given entity e.g. a person).

    Attributes:
        parameters: Directory containing the YAML parameter files.

    Args:
        entities: Entities used by the tax benefit system.

    """

    _base_tax_benefit_system: TaxBenefitSystem = None
    _parameters_at_instant_cache: dict[Any, Any] | None = None
    person_key_plural: str = None
    preprocess_parameters: str = None
    # Baseline tax-benefit system. Used only by reforms. Note: Reforms can be chained.
    baseline: TaxBenefitSystem = None
    cache_blacklist = None
    decomposition_file_path = None
    variable_module_metadata: dict = None

    # The following properties should be specified by country packages.

    entities: list[Entity] = None
    """The entities of the tax and benefit system."""
    variables_dir: str = None
    """Directory containing the Python files defining the system's variables."""
    parameters_dir: str = None
    """Directory containing the YAML parameter tree."""
    parameter_aliases: Mapping[str, str] = {}
    """Each renamed parameter's or folder's old path, with its current path. Every
    read and write of an old path reaches the current parameter."""
    removed_parameters: Mapping[str, str] = {}
    """Each removed parameter's path, with a message, such as what to use instead.
    Reading or changing the path raises ``RemovedParameterError`` with it."""
    auto_carry_over_input_variables: bool = False
    """Whether a variable with no formula result for a period (and no
    ``uprating`` path from an earlier period) takes an input from another
    period. If so, the period takes the input stored for the latest-starting
    period that starts no later than it (on a tie, the one that ends last),
    preferring inputs at the variable's own definition-period unit, masked by
    the variable's ``defined_for``; with no such input, the default. An input
    stored for the period itself is read back as stored. An input never carries
    backwards, and values the simulation calculated never carry (see
    ``Holder.is_derived``), so the result does not depend on which periods were
    calculated first."""
    parameter_steps: tuple[ParameterStep, ...] = ()
    """The country's own steps of building the parameters, each placed after one
    of core's (see :class:`.ParameterStep`)."""
    skipped_parameter_steps: tuple[str, ...] = ()
    """The names of core's steps of building the parameters that are left out."""
    first_parameter_instant: str | None = None
    """The first date the parameters have values for: the ``backdate`` step
    copies each parameter's first value to it. ``None`` copies nothing."""
    basic_inputs: list[str] = None
    """Short list of basic inputs to get medium accuracy."""
    index_reading_day: tuple[int, int] = (1, 1)
    """The month and day of each year on which a parameter's index is read when the
    ``index.read`` of its ``uprating`` metadata leaves them out, and on which an
    indexed reform value reads its index."""
    tax_year: TaxYear | None = None
    """The country's tax year (:class:`.TaxYear`), or ``None`` for the calendar year."""
    recalculates_after_reforms: bool = False
    """Whether a reform applied to a system that is already built also moves the
    amounts that follow from what it changes, as a reform given when the system is
    built does. Core 4.0.0 moves them in every system, and doesn't read this."""
    modelled_policies: str = None
    """A YAML filepath containing metadata describing the modelled policies."""
    _defined_for_checks_deferred: bool = False
    """Whether ``load_variable`` leaves ``defined_for`` checks to a later pass over
    every variable."""

    def preprocess_situation(
        self, situation: dict, default_period: str | int | Period | None = None
    ) -> dict:
        """Normalize entity-form input before the builder creates populations.

        Country models can override this to fill missing entity definitions.
        ``SimulationBuilder.build_from_entities`` passes a deep copy of the
        caller's situation, with any ``axes`` still present, and its default
        period as set (None, a string, an integer or a ``Period``). Through
        ``build_from_dict`` and ``Simulation(situation=...)``, singular entity
        aliases are already expanded; a direct ``build_from_entities`` call
        passes the caller's keys as given. The hook runs before the builder
        validates entities, so it may receive a situation with no persons.
        Return a dict holding an entity-form situation for the builder's usual
        validation. A ``Reform`` runs its country system's hook with the
        reform as the system, so the hook sees reformed parameters and
        variables. Only the country system's hook runs: a ``Reform`` subclass
        that overrides this method is skipped when another reform wraps it,
        and a hook set on the country system instance itself stays bound to
        that instance, so it reads the baseline's values. Dataset and
        variable-only inputs do not use this hook.
        """
        return situation

    def structural_reform_report(self) -> StructuralReformReport | None:
        """Return the structural reforms this system applied when built, or ``None``.

        ``None`` means the country package does not report them. A country
        package that turns parameter values into structural reforms while it
        builds a system (new or replaced variables chosen by reading
        parameters before any formula runs) overrides this method to return a
        :class:`~policyengine_core.reforms.structural_reform_report.StructuralReformReport`:
        the structural reforms applied, the parameter paths read to decide
        them, and the parameter paths whose change must make a reform run
        without seeds. A package with no structural reforms returns an empty
        report. Seeded reform runs (see
        :func:`policyengine_core.simulations.reform_matching.classify_keys`)
        reuse no value when either system returns ``None``, which is core's
        default.
        """
        return None

    @_timed_step()
    def __init__(self, entities: Sequence[Entity] | None = None, reform=None) -> None:
        """Build the system from its entities, variables folder and parameters.

        ``entities`` defaults to the class's ``entities``; each is copied and
        linked to this system. Variables are loaded from ``variables_dir``,
        and parameters from ``parameters_dir``, by the steps in
        ``parameter_build.py`` and the class's ``parameter_steps``. ``reform``
        is then applied to a clone of the built parameters
        (``apply_parameter_changes``). Last, the modelled-policies metadata is
        loaded. Raise ``ValueError`` if there are no entities or the parameters
        don't fit the declared paths, and ``Exception`` if ``entities`` is empty.
        """
        if entities is None:
            entities = self.entities

        if entities is None:
            msg = "TaxBenefitSystems must have entities defined."
            raise ValueError(msg)

        # A plain dict, not a weakref.WeakValueDictionary: Paste (at least) clears
        # weak references at each call.
        self.parameters: ParameterNode | None = None
        self._parameters_at_instant_cache = {}  # weakref.WeakValueDictionary()
        self.variables: dict[Any, Any] = {}
        # Tax benefit systems are mutable, so entities (which need to know about our
        # variables) can't be shared among them
        if entities is None or len(entities) == 0:
            msg = "A tax and benefit sytem must have at least an entity."
            raise Exception(msg)  # noqa: TRY002  # another type changes the error's type name or what except clauses catch
        self.entities = [copy.copy(entity) for entity in entities]
        person_entities = [entity for entity in self.entities if entity.is_person]
        self.person_entity = person_entities[0]
        self.group_entities = [
            entity for entity in self.entities if not entity.is_person
        ]
        self.group_entity_keys = [entity.key for entity in self.group_entities]
        for entity in self.entities:
            entity.set_tax_benefit_system(self)

        self.variable_module_metadata = {}

        if self.variables_dir is not None:
            # Check every variable once, after the whole directory is loaded,
            # instead of scanning the variables loaded so far each time a
            # non-numeric one is added.
            self._defined_for_checks_deferred = True
            try:
                self.add_variables_from_directory(self.variables_dir)
            finally:
                self._defined_for_checks_deferred = False
            self._check_defined_for_variables()
        self.data_modified = False

        if self.parameters_dir is not None:
            build_parameters(self)
            if reform:
                apply_parameter_changes(self, reform)

        self.add_modelled_policy_metadata()

    @_timed_step(counted_tree=_system_tree)
    def apply_reform_set(self, reform) -> None:
        """Apply ``reform`` to this system, in place.

        ``reform`` is a ``Reform`` subclass (the class, not an instance), a
        dictionary of parameter changes (read with ``Reform.from_dict``), or a
        tuple of reforms, applied in order. The system keeps a record of each,
        so that a simulation given the system and the reform doesn't apply it
        again, unless the reform reads ``simulation``. From here on,
        ``Parameter.update`` records what it writes to this system's parameters
        as a reform's. If ``recalculates_after_reforms`` is true, the amounts that
        follow from a changed parameter move too, once the whole reform or tuple
        has applied.
        """
        if isinstance(reform, tuple):
            with working_out_changes(self):
                for subreform in reform:
                    self.apply_reform_set(subreform)
        else:
            given_reform = reform
            if isinstance(reform, dict):
                from policyengine_core.reforms import (  # noqa: PLC0415  # policyengine_core.reforms imports this module, so a top-level import is circular
                    Reform,
                )

                reform = Reform.from_dict(reform)
            with applying_reform(self, given_reform):
                reform.apply(self)

    @property
    def simulation(self) -> Simulation:
        """The simulation that last used this system.

        Raises ``AttributeError`` while there is none, as when a reform is
        applied in the system's constructor. A reform that reads it is applied
        again to each simulation that is given the system and the reform.
        """
        note_simulation_read(self)
        try:
            return self.__dict__["simulation"]
        except KeyError:
            message = f"{type(self).__name__!r} object has no attribute 'simulation'"
            raise AttributeError(message, name="simulation", obj=self) from None

    @simulation.setter
    def simulation(self, simulation: Simulation) -> None:
        self.__dict__["simulation"] = simulation

    @simulation.deleter
    def simulation(self) -> None:
        if "simulation" not in self.__dict__:
            message = f"{type(self).__name__!r} object has no attribute 'simulation'"
            raise AttributeError(message, name="simulation", obj=self)
        del self.__dict__["simulation"]

    @_timed_step(counted_tree=_system_tree)
    def add_abolition_parameters(self) -> None:
        """Add a ``gov.abolitions`` switch for each calculated numeric variable.

        Each switch, ``gov.abolitions.<variable>``, is a boolean parameter,
        false from 0000-01-01, for each variable that isn't an input variable
        and whose value type is bool, float or int. Nothing is added if the
        tree has no ``gov`` node, or already has ``gov.abolitions``.
        """
        if self.parameters is None or "gov" not in self.parameters.children:
            return
        government = self.parameters.children["gov"]
        if (
            isinstance(government, ParameterNode)
            and "abolitions" not in government.children
        ):
            abolition_folder_data = {
                "metadata": {"label": "Abolitions"},
                **abolition_switches(self.variables.values()),
            }
            government.add_child(
                "abolitions",
                ParameterNode(name="gov.abolitions", data=abolition_folder_data),
            )

    @property
    def base_tax_benefit_system(self) -> TaxBenefitSystem:
        """The system at the end of this system's chain of ``baseline`` systems.

        A system with no ``baseline`` is its own base. The result is cached.
        """
        base_tax_benefit_system = self._base_tax_benefit_system
        if base_tax_benefit_system is None:
            baseline = self.baseline
            if baseline is None:
                return self
            self._base_tax_benefit_system = base_tax_benefit_system = (
                baseline.base_tax_benefit_system
            )
        return base_tax_benefit_system

    def instantiate_entities(self) -> dict[str, Population]:
        """Return new populations of the system's entities, by entity key.

        The persons population, and a ``GroupPopulation`` of each group
        entity over it.
        """
        person = self.person_entity
        members = Population(person)
        entities: dict[Entity.key, Entity] = {person.key: members}

        for entity in self.group_entities:
            # Every entity that isn't the person entity is a GroupEntity.
            entities[entity.key] = GroupPopulation(cast("GroupEntity", entity), members)

        return entities

    @_timed_step()
    def _check_defined_for_variables(self) -> None:
        """Check every registered variable's ``defined_for`` variable."""
        for variable in self.variables.values():
            if variable.defined_for is None:
                continue
            defined_for_variable = self.variables.get(variable.defined_for)
            if defined_for_variable is not None:
                variable.check_defined_for_variable(defined_for_variable)

    @_timed_step()
    def add_variables_from_directory(self, directory: str) -> None:
        """Recursively explores a directory and adds the variables found there.

        Each variable is added to the tax and benefit system.
        """
        py_files = glob.glob(os.path.join(directory, "*.py"))  # noqa: PTH118, PTH207  # each path becomes a variable module's file name
        # Try to get the __init__.py file. The __init__.py file may contain metadata
        # about the directory.
        init_module = os.path.join(directory, "__init__.py")  # noqa: PTH118  # compared with the paths glob lists
        if init_module in py_files:
            # Extract the label and description from the __init__.py file
            py_files.remove(init_module)
            self.add_variable_metadata_from_folder(init_module)
        if any(child.name == "README.md" for child in Path(directory).iterdir()):
            self.add_variable_metadata_from_folder(os.path.join(directory, "README.md"))  # noqa: PTH118  # the path is shown in the error log
        for py_file in py_files:
            self.add_variables_from_file(py_file)
        subdirectories = glob.glob(os.path.join(directory, "*/"))  # noqa: PTH118, PTH207  # each folder's path becomes its modules' file names
        for subdirectory in subdirectories:
            self.add_variables_from_directory(subdirectory)

    @_timed_step()
    def add_variables(self, *variables: type[Variable]) -> None:
        """Add OpenFisca Variable classes to the `TaxBenefitSystem`.

        See also :any:`add_variable`
        """
        for variable in variables:
            self.add_variable(variable)

    def load_extension(self, extension: str) -> None:
        """Load an extension to the tax and benefit system.

        :param str extension: The extension to load. Can be an absolute path pointing to
            an extension directory, or the name of an OpenFisca extension installed as a
            pip package.

        """
        # Load extension from installed pip package
        try:
            package = importlib.import_module(extension)
            extension_directory = package.__path__[0]
        except ImportError as error:
            message = os.linesep.join(
                [
                    traceback.format_exc(),
                    (
                        f"Error loading extension: `{extension}` is neither a "
                        "directory, nor a package."
                    ),
                    (
                        "Are you sure it is installed in your environment? If "
                        "so, look at the stack trace above to determine the "
                        "origin of this error."
                    ),
                    "See more at <https://github.com/openfisca/openfisca-extension-template#installing>.",
                ]
            )
            raise ValueError(message) from error

        self.add_variables_from_directory(extension_directory)
        param_dir = os.path.join(extension_directory, "parameters")  # noqa: PTH118  # stored as the extension's ParameterNode.file_path
        if Path(param_dir).is_dir():
            extension_parameters = ParameterNode(directory_path=param_dir)
            self.parameters.merge(extension_parameters)

    def apply_reform(self, reform_path: str) -> TaxBenefitSystem:
        """Return a new tax and benefit system with a reform applied to this one.

        The current tax and benefit system is **not** mutated.

        Args:
            reform_path: The reform to apply. Must respect the format
                *installed_package.sub_module.reform*

        Returns:
            TaxBenefitSystem: A reformed tax and benefit system.

        Example:
            >>> self.apply_reform('openfisca_france.reforms.inversion_revenus')

        """
        from policyengine_core.reforms import (  # noqa: PLC0415  # policyengine_core.reforms imports this module, so a top-level import is circular
            Reform,
        )

        try:
            reform_package, reform_name = reform_path.rsplit(".", 1)
        except ValueError as error:
            msg = (
                f"`{reform_path}` does not seem to be a path pointing to a "
                "reform. A path looks like "
                "`some_country_package.reforms.some_reform.`"
            )
            raise ValueError(msg) from error
        try:
            reform_module = importlib.import_module(reform_package)
        except ImportError as error:
            message = os.linesep.join(
                [
                    traceback.format_exc(),
                    f"Could not import `{reform_package}`.",
                    (
                        "Are you sure of this reform module name? If so, look "
                        "at the stack trace above to determine the origin of "
                        "this error."
                    ),
                ]
            )
            raise ValueError(message) from error
        reform = getattr(reform_module, reform_name, None)
        if reform is None:
            msg = f"{reform_package} has no attribute {reform_name}"
            raise ValueError(msg)
        if not issubclass(reform, Reform):
            msg = f"`{reform_path}` does not seem to be a valid Openfisca reform."
            raise ValueError(msg)  # noqa: TRY004  # TypeError would change what except ValueError clauses catch

        return reform(self)

    def get_variable(
        self, variable_name: str, check_existence: bool = False
    ) -> Variable:
        """Get a variable from the tax and benefit system.

        :param variable_name: Name of the requested variable.
        :param check_existence: If True, raise an error if the requested variable does
            not exist.
        """
        variables = self.variables
        found = variables.get(variable_name)
        if not found and check_existence:
            raise VariableNotFoundError(variable_name, self)
        return found

    def neutralize_variable(self, variable_name: str) -> None:
        """Neutralizes an OpenFisca variable existing in the tax and benefit system.

        A neutralized variable always returns its default value when computed.

        Trying to set inputs for a neutralized variable has no effect except raising a
        warning.
        """
        self.variables[variable_name] = variables.get_neutralized_variable(
            self.get_variable(variable_name)
        )
        self.data_modified = True

    def annualize_variable(
        self, variable_name: str, period: Period | None = None
    ) -> None:
        """Replace ``variable_name`` with an annualized clone of it.

        The clone's formulas return the January value for a period that
        starts in any other month (see ``get_annualized_variable``).
        ``period`` is passed to :meth:`get_variable` as ``check_existence``,
        not as the annualization period, so the clone is annualized for every
        period, and a missing variable raises ``VariableNotFoundError`` only
        when ``period`` is given.
        """
        self.variables[variable_name] = variables.get_annualized_variable(
            self.get_variable(variable_name, period)
        )

    @_timed_step(counted_tree=_system_tree)
    def load_parameters(
        self,
        path_to_yaml_dir: str,
    ) -> None:
        """Load a directory of YAML parameter files, and declare the old paths.

        :param path_to_yaml_dir: Absolute path towards the YAML parameter directory.

        Example:
        >>> self.load_parameters('/path/to/yaml/parameters/dir')

        """
        parameters = ParameterNode("", directory_path=path_to_yaml_dir)
        declare_parameter_paths(self, parameters)
        if self.preprocess_parameters is not None:
            parameters = self.preprocess_parameters(parameters)
            declare_parameter_paths(self, parameters)
        self.parameters = parameters

    def _get_baseline_parameters_at_instant(
        self, instant: Instant
    ) -> ParameterNodeAtInstant:
        baseline = self.baseline
        if baseline is None:
            return self.get_parameters_at_instant(instant)
        return baseline._get_baseline_parameters_at_instant(instant)

    def get_parameters_at_instant(self, instant: Instant) -> ParameterNodeAtInstant:
        """Get the parameters of the legislation at a given instant.

        This is the node the top node of ``parameters`` holds for the instant.

        :param instant: :obj:`str` of the format 'YYYY-MM-DD' or :class:`.Instant`
            instance.
        :returns: The parameters of the legislation at a given instant.
        :rtype: :class:`.ParameterNodeAtInstant`
        """
        if isinstance(instant, Period):
            instant = instant.start
        elif isinstance(instant, (str, int)):
            instant = periods.instant(instant)
        elif not isinstance(instant, Instant):
            msg = f"Expected an Instant (e.g. Instant((2017, 1, 1)) ). Got: {instant}."
            raise AssertionError(msg)  # noqa: TRY004  # keeps the AssertionError the assert raised

        # Only an object a country package put here holds anything, and is filled.
        country_cache = self._parameters_at_instant_cache
        parameters_at_instant = (
            None if country_cache is None else country_cache.get(instant)
        )
        parameters = self.parameters
        if _calculation_counts.calculation_count_state.open_blocks:
            _calculation_counts.count_parameter_cache(
                _calculation_counts.SYSTEM_PARAMETERS_AT_DATE,
                hit=parameters_at_instant is not None
                or (parameters is not None and holds_instant(parameters, instant)),
            )
        if parameters_at_instant is None and parameters is not None:
            parameters_at_instant = parameters.get_at_instant(instant)
            if country_cache is not None and type(country_cache) is not dict:
                country_cache[instant] = parameters_at_instant
        return parameters_at_instant

    @internal
    def get_package_metadata(self) -> dict:
        """Get metadata about the country package this system is built from.

        :returns: Country package metadata
        :rtype: dict

        Example:
        >>> tax_benefit_system.get_package_metadata()
        >>> {
        >>>    'location': '/path/to/dir/containing/package',
        >>>    'name': 'openfisca-france',
        >>>    'repository_url': 'https://github.com/openfisca/openfisca-france',
        >>>    'version': '17.2.0'
        >>>    }

        """
        # Handle reforms
        if self.baseline:
            return self.baseline.get_package_metadata()

        fallback_metadata = {
            "name": self.__class__.__name__,
            # For testing purposes
            "version": "0.0.0",
            "repository_url": "",
            "location": "",
        }

        module = inspect.getmodule(self)
        if not module.__package__:
            return fallback_metadata
        package_name = module.__package__.split(".")[0]
        try:
            distribution = importlib.metadata.distribution(package_name)
        except importlib.metadata.PackageNotFoundError:
            return fallback_metadata

        location = inspect.getsourcefile(module).split(package_name)[0].rstrip("/")
        home_page_metadatas = None
        with contextlib.suppress(Exception):
            home_page_metadatas = [
                metadata.split(":", 1)[1].strip(" ")
                for metadata in distribution._get_metadata(distribution.PKG_INFO)
                if "Home-page" in metadata
            ]
        repository_url = home_page_metadatas[0] if home_page_metadatas else ""
        with contextlib.suppress(Exception):
            return {
                "name": distribution.key,
                "version": distribution.version,
                "repository_url": repository_url,
                "location": location,
            }
        return fallback_metadata

    def get_variables(self, entity: Entity = None) -> dict:
        """Get all variables contained in a tax and benefit system.

        :param Entity entity: If set, returns only the variable defined for the given
            entity.

        :returns: A dictionary, indexed by variable names.
        :rtype: dict

        """
        if not entity:
            return self.variables
        return {
            variable_name: variable
            for variable_name, variable in self.variables.items()
            # Entities are copied (see the constructor), so they are compared by key.
            if variable.entity.key == entity.key
        }

    @_timed_step()
    def clone(self) -> TaxBenefitSystem:
        """Return a copy of this system with its own parameters and variables.

        The parameter tree and every variable are cloned, the entities are
        shallow copies linked to the new system, the parameter cache starts
        empty, and every other attribute is shared with this system.
        """
        new = commons.empty_clone(self)
        new_dict = new.__dict__

        for key, value in self.__dict__.items():
            if key not in (
                "parameters",
                "_parameters_at_instant_cache",
                "variables",
                "entities",
                "person_entity",
                "group_entities",
                *WHILE_APPLYING,
            ):
                new_dict[key] = value

        new_dict["parameters"] = self.parameters.clone()
        new_dict["_parameters_at_instant_cache"] = {}
        new_dict["variables"] = {
            variable_name: variable.clone()
            for variable_name, variable in self.variables.items()
        }

        # Apply shallow copies to all relevant entities
        new_dict["entities"] = [copy.copy(entity) for entity in self.entities]
        new_dict["person_entity"] = copy.copy(self.person_entity)
        new_dict["group_entities"] = [
            copy.copy(entity) for entity in self.group_entities
        ]

        # For all shallow-copied entities, set entity._tax_benefit_system to the new
        # system
        for entity in new_dict["entities"]:
            entity.set_tax_benefit_system(new)
        for entity in new_dict["group_entities"]:
            entity.set_tax_benefit_system(new)
        new_dict["person_entity"].set_tax_benefit_system(new)

        return new

    def entities_plural(self) -> dict:
        """Return the set of the entities' plural names."""
        return {entity.plural for entity in self.entities}

    def entities_by_singular(self) -> dict:
        """Return each entity by its key, its singular name."""
        return {entity.key: entity for entity in self.entities}

    def test(self, paths: str, verbose: bool = False) -> None:
        """Run the YAML tests in ``paths`` on this system.

        ``paths`` is a file or folder, or a list of them. pytest reports the
        results; the exit code is not returned.
        """
        from policyengine_core.tools.test_runner import (  # noqa: PLC0415  # loads pytest, which importing policyengine_core does not, and policyengine_core.reforms, which imports this module
            run_tests,
        )

        run_tests(self, paths, options={"verbose": verbose})

    def _clear_parameter_caches(self, *roots: ParameterNode | None) -> None:
        """Discard reads that a modifier's edits to ``roots`` can leave stale.

        A modifier can change a list or a dictionary in a tree directly, which
        raises no version.
        """
        self._parameters_at_instant_cache = {}
        raise_every_version(roots)

    @_timed_step(counted_tree=_system_tree)
    def modify_parameters(
        self, modifier_function: Callable[[ParameterNode], ParameterNode]
    ) -> None:
        """Make modifications on the parameters of the legislation.

        Call this function in `apply()` if the reform asks for legislation parameter
        modifications.

        Args:
            modifier_function: A function that takes a :obj:`.ParameterNode` and
                returns it with the changes. It is given this system's own
                parameters, so what it changes stays changed when it returns
                nothing; that is deprecated, and core 4.0.0 raises an error.

        """
        if isinstance(modifier_function, dict):
            for parameter in modifier_function:
                for time_period in modifier_function[parameter]:
                    param: Parameter = self.parameters.get_child(parameter)
                    param.update(
                        value=modifier_function[parameter][time_period],
                        period=periods.period(time_period),
                    )
            self._parameters_at_instant_cache = {}
        else:
            parameters = self.parameters
            reform_parameters = None
            try:
                reform_parameters = modifier_function(parameters)
            finally:
                self._clear_parameter_caches(parameters, reform_parameters)
            take_returned_tree(self, reform_parameters)
        return self

    @_timed_step()
    def add_modelled_policy_metadata(self) -> None:
        """Load the metadata on modelled policies from its YAML file.

        The file is the one ``modelled_policies`` names, and its content
        replaces the path there. Nothing happens if ``modelled_policies`` is
        ``None``.
        """
        if self.modelled_policies is None:
            return
        with Path(self.modelled_policies).open() as f:
            modelled_policies = yaml.safe_load(f)
        self.modelled_policies = modelled_policies
