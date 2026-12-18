from __future__ import annotations

import copy
import glob
import hashlib
import importlib
import inspect
import logging
import os
import sys
import threading
import traceback
import types
import typing
from collections.abc import Callable, Sequence
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Type,
    Union,
)

import yaml

from policyengine_core import _calculation_counts, commons, periods, variables
from policyengine_core._step_timings import _system_tree, _timed_step
from policyengine_core.data_structures.reference import Reference
from policyengine_core.entities import Entity
from policyengine_core.errors import (
    VariableNameConflictError,
    VariableNotFoundError,
)
from policyengine_core.parameters import (
    AtInstantLike,
    Parameter,
    ParameterNode,
    ParameterNodeAtInstant,
    ParameterScale,
)
from policyengine_core.parameters.operations.homogenize_parameters import (
    homogenize_parameter_structures,
)
from policyengine_core.parameters.operations.interpolate_parameters import (
    interpolate_parameters,
)
from policyengine_core.parameters.operations.propagate_parameter_metadata import (
    propagate_parameter_metadata,
)
from policyengine_core.parameters.operations.uprate_parameters import (
    uprate_parameters,
)
from policyengine_core.parameters.parameter_node import change_counting_nodes
from policyengine_core.periods import Instant, Period
from policyengine_core.populations import GroupPopulation, Population, RootPopulation
from policyengine_core.variables import Variable
from policyengine_core.variables.variable import NUMERIC_VALUE_TYPES

if TYPE_CHECKING:
    from policyengine_core.reforms.structural_reform_report import (
        StructuralReformReport,
    )

log = logging.getLogger(__name__)

# Code compiled from each variable file, by its absolute loader path, with the
# SHA-256 of the source it was compiled from. A file's code object does not
# depend on the system that runs it, so every system loaded from the same
# source runs the same code object, in a module of its own. Compiling again for
# each system would make new code objects every time, and tools that keep code
# objects alive, such as coverage's sys.monitoring core, would then hold a copy
# of every variable file's code for each system built. Only the latest version
# of each file is kept, for the life of the process (entries for files deleted
# since are not removed). For source loaders, .pyc files are not used: the code
# is compiled from the bytes that were hashed, once per process.
_variable_file_code: dict[str, tuple[bytes, types.CodeType]] = {}
_variable_file_code_lock = threading.Lock()


def _reset_variable_file_code_lock() -> None:
    # A child forked while another thread held the lock would otherwise
    # deadlock on its first variable file.
    global _variable_file_code_lock
    _variable_file_code_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_variable_file_code_lock)


def _compiled_variable_file(loader) -> types.CodeType:
    """The code object for the loader's file's current source, compiled once."""
    # Read the loader's exact filename so the OS resolves it as for an import.
    # POSIX follows symlinks before '..'; Windows normally collapses '..' first.
    # Preserve the loader's spelling in the absolute cache key and co_filename
    # too, so files that the OS opens differently cannot collide.
    filename = loader.get_filename()
    path = filename if os.path.isabs(filename) else os.path.join(os.getcwd(), filename)
    source = loader.get_data(filename)
    digest = hashlib.sha256(source).digest()
    with _variable_file_code_lock:
        cached = _variable_file_code.get(path)
        if cached is None or cached[0] != digest:
            cached = (digest, loader.source_to_code(source, path))
            _variable_file_code[path] = cached
    return cached[1]


class TaxBenefitSystem:
    """Represents the legislation.

    It stores parameters (values defined for everyone) and variables (values defined for some given entity e.g. a person).

    Attributes:
        parameters: Directory containing the YAML parameter files.

    Args:
        entities: Entities used by the tax benefit system.

    """

    _base_tax_benefit_system: TaxBenefitSystem = None
    _parameters_at_instant_cache: dict[Any, Any] | None = None
    person_key_plural: str = None
    preprocess_parameters: str = None
    baseline: TaxBenefitSystem = None  # Baseline tax-benefit system. Used only by reforms. Note: Reforms can be chained.
    cache_blacklist = None
    decomposition_file_path = None
    variable_module_metadata: dict = None

    # The following properties should be specified by country packages.

    entities: list[Entity] = None
    """The entities of the tax and benefit system."""
    variables_dir: str = None
    """Directory containing the Python files defining the variables of the tax and benefit system."""
    parameters_dir: str = None
    """Directory containing the YAML parameter tree."""
    auto_carry_over_input_variables: bool = False
    """Whether a variable with no formula result for a period (and no
    ``uprating`` path from an earlier period) takes an input from another
    period. If so, the period takes the input stored for the latest-starting
    period that starts no later than it (on a tie, the one that ends last),
    preferring inputs at the variable's own definition-period unit, masked by
    the variable's ``defined_for``; with no such input, the default. An input
    stored for the period itself is read back as stored. An input never carries backwards, and values the simulation
    calculated never carry (see ``Holder.is_derived``), so the result does
    not depend on which periods were calculated first."""
    basic_inputs: list[str] = None
    """Short list of basic inputs to get medium accuracy."""
    modelled_policies: str = None
    """A YAML filepath containing metadata describing the modelled policies."""
    _defined_for_checks_deferred: bool = False
    """Whether ``load_variable`` leaves ``defined_for`` checks to a later pass over every variable."""

    def preprocess_situation(self, situation: dict, default_period=None) -> dict:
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
        """The structural reforms this system applied when it was built, or
        ``None`` if the country package does not report them.

        A country package that turns parameter values into structural reforms
        while it builds a system (new or replaced variables chosen by reading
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
    def __init__(self, entities: Sequence[Entity] = None, reform=None) -> None:
        if entities is None:
            entities = self.entities

        if entities is None:
            raise ValueError("TaxBenefitSystems must have entities defined.")

        # TODO: Currently: Don't use a weakref, because they are cleared by Paste (at least) at each call.
        self.parameters: ParameterNode | None = None
        self._parameters_at_instant_cache = {}  # weakref.WeakValueDictionary()
        self.variables: dict[Any, Any] = {}
        # Tax benefit systems are mutable, so entities (which need to know about our variables) can't be shared among them
        if entities is None or len(entities) == 0:
            raise Exception("A tax and benefit sytem must have at least an entity.")
        self.entities = [copy.copy(entity) for entity in entities]
        persons = [entity for entity in self.entities if entity.is_person]
        if len(persons) != 1:
            names = ", ".join(entity.key for entity in persons) or "none"
            message = (
                f"A tax-benefit system has exactly one person entity, but "
                f"{len(persons)} are declared ({names}). Declare a group of "
                "persons with roles, and a population without members (firms, "
                "say) as a root entity: build_entity(..., is_root=True)."
            )
            raise ValueError(message)
        self.person_entity = persons[0]
        # Root entities (see ``RootEntity``) are populations of their own,
        # with no members: neither the person entity nor groups of persons.
        self.root_entities = [
            entity for entity in self.entities if getattr(entity, "is_root", False)
        ]
        self.root_entity_keys = [entity.key for entity in self.root_entities]
        self.group_entities = [
            entity
            for entity in self.entities
            if not entity.is_person and not getattr(entity, "is_root", False)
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
            self.load_parameters(self.parameters_dir)
            self.parameters.add_child("baseline", self.parameters.clone())
            if reform:
                self.apply_reform_set(reform)
            self.parameters = homogenize_parameter_structures(
                self.parameters, self.variables
            )
            self.parameters = propagate_parameter_metadata(self.parameters)
            self.parameters = interpolate_parameters(self.parameters)
            self.parameters = uprate_parameters(self.parameters)
            self.parameters = propagate_parameter_metadata(self.parameters)
            self.add_abolition_parameters()

        self.add_modelled_policy_metadata()

    @_timed_step(counted_tree=_system_tree)
    def apply_reform_set(self, reform):
        if isinstance(reform, tuple):
            for subreform in reform:
                self.apply_reform_set(subreform)
        else:
            if isinstance(reform, dict):
                from policyengine_core.reforms import Reform

                reform = Reform.from_dict(reform)
            reform.apply(self)

    @_timed_step(counted_tree=_system_tree)
    def add_abolition_parameters(self):
        if self.parameters is None or "gov" not in self.parameters.children:
            return
        abolition_folder_data = {
            "metadata": {
                "label": "Abolitions",
            }
        }
        for variable in self.variables.values():
            if variable.is_input_variable() or variable.value_type not in (
                bool,
                float,
                int,
            ):
                continue
            abolition_folder_data[variable.name] = {
                "description": f"Set all values of {variable.label} to zero.",
                "values": {
                    "0000-01-01": False,
                },
                "metadata": {
                    "label": f"Abolish {variable.label}",
                    "unit": "bool",
                },
            }
        if "abolitions" not in self.parameters.gov.children:
            self.parameters.gov.add_child(
                "abolitions",
                ParameterNode(name="gov.abolitions", data=abolition_folder_data),
            )

    @property
    def base_tax_benefit_system(self) -> TaxBenefitSystem:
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
        person = self.person_entity
        members = Population(person)
        entities: dict[str, Population] = {person.key: members}

        for entity in self.group_entities:
            entities[entity.key] = GroupPopulation(entity, members)

        # Each root entity's population has no records until a situation or
        # dataset gives it some.
        for entity in getattr(self, "root_entities", ()):
            entities[entity.key] = RootPopulation(entity)

        return entities

    def load_variable(
        self, variable_class: type[Variable], update: bool = False
    ) -> Variable:
        name = variable_class.__name__

        # Check if a Variable with the same name is already registered.
        baseline_variable = self.get_variable(name)
        if baseline_variable and not update:
            raise VariableNameConflictError(
                f"You've already defined {name} in {baseline_variable.module_name}. You tried to define it again in {variable_class.module_name}."
            )

        variable = variable_class(baseline_variable=baseline_variable)
        if not self._defined_for_checks_deferred:
            self._check_defined_for(variable)
        self.variables[variable.name] = variable

        return variable

    def _check_defined_for(self, variable: Variable) -> None:
        """Check the ``defined_for`` links that ``variable`` takes part in.

        Both directions: the variable ``variable`` is defined for, if it is
        registered, and, when ``variable`` cannot be compared with zero, every
        registered variable defined for it. See
        :meth:`Variable.check_defined_for_variable`.
        """
        defined_for = variable.defined_for
        if defined_for is not None:
            defined_for_variable = (
                variable
                if defined_for == variable.name
                else self.variables.get(defined_for)
            )
            if defined_for_variable is not None:
                variable.check_defined_for_variable(defined_for_variable)
        if variable.value_type in NUMERIC_VALUE_TYPES:
            return
        for other in self.variables.values():
            if other.defined_for == variable.name and other.name != variable.name:
                other.check_defined_for_variable(variable)

    @_timed_step()
    def _check_defined_for_variables(self) -> None:
        """Check every registered variable's ``defined_for`` variable."""
        for variable in self.variables.values():
            if variable.defined_for is None:
                continue
            defined_for_variable = self.variables.get(variable.defined_for)
            if defined_for_variable is not None:
                variable.check_defined_for_variable(defined_for_variable)

    def add_variable(self, variable: type[Variable]) -> Variable:
        """Adds an OpenFisca variable to the tax and benefit system.

        Args:
            variable: The variable class to add. Must be a subclass of Variable.

        Raises:
            policyengine_core.errors.VariableNameConflictError: if a variable with the same name have previously been added to the tax and benefit system.

        """
        self.data_modified = True
        return self.load_variable(variable, update=False)

    def replace_variable(self, variable: type[Variable]) -> None:
        """Replaces an existing OpenFisca variable in the tax and benefit system by a new one.

        The new variable must have the same name than the replaced one.

        If no variable with the given name exists in the tax and benefit system, no error will be raised and the new variable will be simply added.

        :param Variable variable: New variable class to add. Must be a subclass of Variable.
        """
        name = variable.__name__
        replaced = self.variables.pop(name, None)
        try:
            self.load_variable(variable, update=False)
        except Exception:
            # A rejected replacement leaves the system as it was.
            if replaced is not None:
                self.variables[name] = replaced
            raise
        self.data_modified = True

    def update_variable(self, variable: type[Variable]) -> Variable:
        """Updates an existing OpenFisca variable in the tax and benefit system.

        All attributes of the updated variable that are not explicitely overridden by the new ``variable`` will stay unchanged.

        The new variable must have the same name than the updated one.

        If no variable with the given name exists in the tax and benefit system, no error will be raised and the new variable will be simply added.

        :param Variable variable: Variable class to add. Must be a subclass of Variable.
        """
        self.data_modified = True
        return self.load_variable(variable, update=True)

    def add_variables_from_file(self, file_path: str) -> None:
        """Adds all OpenFisca variables contained in a given file to the tax and benefit system."""
        try:
            file_name = os.path.splitext(os.path.basename(file_path))[0]

            path = Path(file_path)

            # Get the relative location, e.g. policyengine_uk/variables/gov/child_benefit.py -> gov.child_benefit
            try:
                relative_file_path = (
                    str(path.relative_to(self.variables_dir))
                    .replace("/", ".")
                    .replace(".py", "")
                )
            except:
                relative_file_path = ""

            #  As Python remembers loaded modules by name, in order to prevent collisions, we need to make sure that:
            #  - Files with the same name, but located in different directories, have a different module names. Hence the file path hash in the module name.
            #  - The same file, loaded by different tax and benefit systems, has distinct module names. Hence the `id(self)` in the module name.
            module_name = f"{id(self)}_{hash(os.path.abspath(file_path))}_{file_name}"

            try:
                spec = importlib.util.spec_from_file_location(module_name, file_path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                if isinstance(spec.loader, SourceFileLoader):
                    code = _compiled_variable_file(spec.loader)
                    exec(code, module.__dict__)
                else:
                    spec.loader.exec_module(module)
            except NameError as e:
                logging.exception(
                    str(e)
                    + ": if this code used to work, this error might be due to a major change in OpenFisca-Core. Checkout the changelog to learn more: <https://github.com/openfisca/openfisca-core/blob/master/CHANGELOG.md>"
                )
                raise
            potential_variables = [
                getattr(module, item)
                for item in module.__dict__
                if not item.startswith("__")
            ]

            metadata = {}
            metadata["label"] = module.__dict__.get("label", relative_file_path)
            metadata["description"] = module.__dict__.get("description", None)
            metadata["index"] = module.__dict__.get("index", 0)
            self.variable_module_metadata[relative_file_path] = metadata

            i = 0
            for pot_variable in potential_variables:
                # We only want to get the module classes defined in this module (not imported)
                if (
                    inspect.isclass(pot_variable)
                    and issubclass(pot_variable, Variable)
                    and pot_variable.__module__ == module_name
                ):
                    pot_variable.module_name = relative_file_path
                    pot_variable.index_in_module = i
                    i += 1
                    self.add_variable(pot_variable)
        except Exception:
            log.error(f'Unable to load OpenFisca variables from file "{file_path}"')
            raise

    def add_variable_metadata_from_folder(self, file_path: str) -> None:
        """Adds metadata from a given README.md file to the tax and benefit system."""
        try:
            path = Path(file_path)

            # Get the relative location, e.g. policyengine_uk/variables/gov/child_benefit.py -> gov.child_benefit
            try:
                relative_file_path = str(
                    path.parent.relative_to(self.variables_dir)
                ).replace("/", ".")
            except:
                relative_file_path = ""

            metadata = {}

            with open(file_path) as f:
                # Get the header as the label (making sure to remove the leading hash), and the rest as the description
                lines = f.readlines()
                metadata["label"] = lines[0].replace("# ", "").strip()
                metadata["description"] = "".join(lines[1:]).strip()

            self.variable_module_metadata[relative_file_path] = metadata
        except Exception:
            log.error(f'Unable to load OpenFisca metadata from file "{file_path}"')
            raise

    @_timed_step()
    def add_variables_from_directory(self, directory: str) -> None:
        """Recursively explores a directory, and adds all OpenFisca variables found there to the tax and benefit system."""
        py_files = glob.glob(os.path.join(directory, "*.py"))
        # Try to get the __init__.py file. The __init__.py file may contain metadata about the directory.
        init_module = os.path.join(directory, "__init__.py")
        if init_module in py_files:
            # Extract the label and description from the __init__.py file
            py_files.remove(init_module)
            self.add_variable_metadata_from_folder(init_module)
        if "README.md" in os.listdir(directory):
            self.add_variable_metadata_from_folder(os.path.join(directory, "README.md"))
        for py_file in py_files:
            self.add_variables_from_file(py_file)
        subdirectories = glob.glob(os.path.join(directory, "*/"))
        for subdirectory in subdirectories:
            self.add_variables_from_directory(subdirectory)

    @_timed_step()
    def add_variables(self, *variables: type[Variable]) -> None:
        """Adds OpenFisca Variable classes to the `TaxBenefitSystem`.

        See also :any:`add_variable`
        """
        for variable in variables:
            self.add_variable(variable)

    def load_extension(self, extension: str) -> None:
        """Loads an extension to the tax and benefit system.

        :param str extension: The extension to load. Can be an absolute path pointing to an extension directory, or the name of an OpenFisca extension installed as a pip package.

        """
        # Load extension from installed pip package
        try:
            package = importlib.import_module(extension)
            extension_directory = package.__path__[0]
        except ImportError:
            message = os.linesep.join(
                [
                    traceback.format_exc(),
                    f"Error loading extension: `{extension}` is neither a directory, nor a package.",
                    "Are you sure it is installed in your environment? If so, look at the stack trace above to determine the origin of this error.",
                    "See more at <https://github.com/openfisca/openfisca-extension-template#installing>.",
                ]
            )
            raise ValueError(message)

        self.add_variables_from_directory(extension_directory)
        param_dir = os.path.join(extension_directory, "parameters")
        if os.path.isdir(param_dir):
            extension_parameters = ParameterNode(directory_path=param_dir)
            self.parameters.merge(extension_parameters)

    def apply_reform(self, reform_path: str) -> TaxBenefitSystem:
        """Generates a new tax and benefit system applying a reform to the tax and benefit system.

        The current tax and benefit system is **not** mutated.

        Args:
            reform_path: The reform to apply. Must respect the format *installed_package.sub_module.reform*

        Returns:
            TaxBenefitSystem: A reformed tax and benefit system.

        Example:
            >>> self.apply_reform('openfisca_france.reforms.inversion_revenus')

        """
        from policyengine_core.reforms import Reform

        try:
            reform_package, reform_name = reform_path.rsplit(".", 1)
        except ValueError:
            raise ValueError(
                f"`{reform_path}` does not seem to be a path pointing to a reform. A path looks like `some_country_package.reforms.some_reform.`"
            )
        try:
            reform_module = importlib.import_module(reform_package)
        except ImportError:
            message = os.linesep.join(
                [
                    traceback.format_exc(),
                    f"Could not import `{reform_package}`.",
                    "Are you sure of this reform module name? If so, look at the stack trace above to determine the origin of this error.",
                ]
            )
            raise ValueError(message)
        reform = getattr(reform_module, reform_name, None)
        if reform is None:
            raise ValueError(f"{reform_package} has no attribute {reform_name}")
        if not issubclass(reform, Reform):
            raise ValueError(
                f"`{reform_path}` does not seem to be a valid Openfisca reform."
            )

        return reform(self)

    def get_variable(
        self, variable_name: str, check_existence: bool = False
    ) -> Variable:
        """Get a variable from the tax and benefit system.

        :param variable_name: Name of the requested variable.
        :param check_existence: If True, raise an error if the requested variable does not exist.
        """
        variables = self.variables
        found = variables.get(variable_name)
        if not found and check_existence:
            raise VariableNotFoundError(variable_name, self)
        return found

    def neutralize_variable(self, variable_name: str) -> None:
        """Neutralizes an OpenFisca variable existing in the tax and benefit system.

        A neutralized variable always returns its default value when computed.

        Trying to set inputs for a neutralized variable has no effect except raising a warning.
        """
        self.variables[variable_name] = variables.get_neutralized_variable(
            self.get_variable(variable_name)
        )
        self.data_modified = True

    def annualize_variable(self, variable_name: str, period: Period | None = None):
        self.variables[variable_name] = variables.get_annualized_variable(
            self.get_variable(variable_name, period)
        )

    @_timed_step(counted_tree=_system_tree)
    def load_parameters(
        self,
        path_to_yaml_dir: str,
    ) -> None:
        """Loads the legislation parameter for a directory containing YAML parameters files.

        :param path_to_yaml_dir: Absolute path towards the YAML parameter directory.

        Example:
        >>> self.load_parameters('/path/to/yaml/parameters/dir')

        """
        parameters = ParameterNode(
            "",
            directory_path=path_to_yaml_dir,
        )

        if self.preprocess_parameters is not None:
            parameters = self.preprocess_parameters(parameters)

        self.parameters = parameters

    def _get_baseline_parameters_at_instant(
        self, instant: Instant
    ) -> ParameterNodeAtInstant:
        baseline = self.baseline
        if baseline is None:
            return self.get_parameters_at_instant(instant)
        return baseline._get_baseline_parameters_at_instant(instant)

    def get_parameters_at_instant(self, instant: Instant) -> ParameterNodeAtInstant:
        """Get the parameters of the legislation at a given instant

        :param instant: :obj:`str` of the format 'YYYY-MM-DD' or :class:`.Instant` instance.
        :returns: The parameters of the legislation at a given instant.
        :rtype: :class:`.ParameterNodeAtInstant`
        """
        if isinstance(instant, Period):
            instant = instant.start
        elif isinstance(instant, (str, int)):
            instant = periods.instant(instant)
        else:
            assert isinstance(instant, Instant), (
                f"Expected an Instant (e.g. Instant((2017, 1, 1)) ). Got: {instant}."
            )

        parameters_at_instant = self._parameters_at_instant_cache.get(instant)
        if _calculation_counts.open_blocks:
            _calculation_counts.count_parameter_cache(
                _calculation_counts.SYSTEM_PARAMETERS_AT_DATE,
                parameters_at_instant is not None,
            )
        if parameters_at_instant is None and self.parameters is not None:
            parameters_at_instant = self.parameters.get_at_instant(str(instant))
            self._parameters_at_instant_cache[instant] = parameters_at_instant
        return parameters_at_instant

    def get_package_metadata(self) -> dict:
        """Gets metatada relative to the country package the tax and benefit system is built from.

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
        try:
            home_page_metadatas = [
                metadata.split(":", 1)[1].strip(" ")
                for metadata in distribution._get_metadata(distribution.PKG_INFO)
                if "Home-page" in metadata
            ]
        except:
            home_page_metadatas = None
        repository_url = home_page_metadatas[0] if home_page_metadatas else ""
        try:
            return {
                "name": distribution.key,
                "version": distribution.version,
                "repository_url": repository_url,
                "location": location,
            }
        except:
            return fallback_metadata

    def get_variables(self, entity: Entity = None) -> dict:
        """Gets all variables contained in a tax and benefit system.

        :param Entity entity: If set, returns only the variable defined for the given entity.

        :returns: A dictionary, indexed by variable names.
        :rtype: dict

        """
        if not entity:
            return self.variables
        return {
            variable_name: variable
            for variable_name, variable in self.variables.items()
            # TODO - because entities are copied (see constructor) they can't be compared
            if variable.entity.key == entity.key
        }

    @_timed_step()
    def clone(self) -> TaxBenefitSystem:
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
                "root_entities",
                "root_entity_keys",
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

        # For all shallow-copied entities, set entity._tax_benefit_system to the new system
        for entity in new_dict["entities"]:
            entity.set_tax_benefit_system(new)
        for entity in new_dict["group_entities"]:
            entity.set_tax_benefit_system(new)
        new_dict["person_entity"].set_tax_benefit_system(new)

        # The clone's root entities are its own copies in ``entities``, bound
        # to it. A system pickled by an earlier core has no root entities.
        if "root_entities" in self.__dict__:
            new_dict["root_entities"] = [
                entity
                for entity in new_dict["entities"]
                if getattr(entity, "is_root", False)
            ]
            new_dict["root_entity_keys"] = [
                entity.key for entity in new_dict["root_entities"]
            ]

        return new

    def entities_plural(self) -> dict:
        return {entity.plural for entity in self.entities}

    def entities_by_singular(self) -> dict:
        return {entity.key: entity for entity in self.entities}

    def test(self, paths: str, verbose: bool = False) -> None:
        from policyengine_core.tools.test_runner import (
            run_tests,
        )  # Import here to avoid circular dependency.

        run_tests(self, paths, options=dict(verbose=verbose))

    def _clear_parameter_caches(self, *roots: ParameterNode | None) -> None:
        """Discard reads that direct edits to children or brackets can leave stale."""
        self._parameters_at_instant_cache = {}
        pending: list[AtInstantLike | None] = list(roots)
        seen: set[int] = set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, ParameterNode):
                node.__dict__["_at_instant_cache"].clear()
                pending.extend(node.children.values())
            elif isinstance(node, ParameterScale):
                pending.extend(node.brackets)

    @_timed_step(counted_tree=_system_tree)
    def modify_parameters(
        self, modifier_function: Callable[[ParameterNode], ParameterNode]
    ) -> None:
        """Make modifications on the parameters of the legislation.

        Call this function in `apply()` if the reform asks for legislation parameter modifications.

        Args:
            modifier_function: A function that takes a :obj:`.ParameterNode` and should return an object of the same type.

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
                # The modifier may have changed the tree in place without
                # ``update`` (assigning ``values_list``, say), so count a
                # change where ``mark_as_modified`` would (see
                # ``ParameterNode._change_count``).
                for counting_node in change_counting_nodes(parameters):
                    counting_node._change_count = (
                        getattr(counting_node, "_change_count", 0) + 1
                    )
            if not isinstance(reform_parameters, ParameterNode):
                return ValueError(
                    f"modifier_function {modifier_function.__name__} in module {modifier_function.__module__} must return a ParameterNode"
                )
            self.parameters = reform_parameters
        return self

    @_timed_step()
    def add_modelled_policy_metadata(self):
        """Adds metadata to variables that are modelled by PolicyEngine."""
        if self.modelled_policies is None:
            return
        with open(self.modelled_policies) as f:
            modelled_policies = yaml.load(f, Loader=yaml.FullLoader)
        self.modelled_policies = modelled_policies
