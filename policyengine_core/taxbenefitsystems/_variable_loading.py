"""The part of ``TaxBenefitSystem`` that loads variables from classes and files."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import TYPE_CHECKING, Any

from policyengine_core.errors import VariableNameConflictError
from policyengine_core.variables import Variable
from policyengine_core.variables.variable import NUMERIC_VALUE_TYPES

if TYPE_CHECKING:
    import types

# The logger tax_benefit_system.py used for these methods before they moved.
log = logging.getLogger("policyengine_core.taxbenefitsystems.tax_benefit_system")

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


@dataclass
class _VariableFileCodeState:
    """The lock that guards ``_variable_file_code``.

    A forked process gets a new one.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)


variable_file_code_state = _VariableFileCodeState()


def _reset_variable_file_code_lock() -> None:
    # A child forked while another thread held the lock would otherwise
    # deadlock on its first variable file.
    variable_file_code_state.lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_variable_file_code_lock)


def _compiled_variable_file(loader: SourceFileLoader) -> types.CodeType:
    """Return the code object for the loader's file's current source, compiled once."""
    # Read the loader's exact filename so the OS resolves it as for an import.
    # POSIX follows symlinks before '..'; Windows normally collapses '..' first.
    # Preserve the loader's spelling in the absolute cache key and co_filename
    # too, so files that the OS opens differently cannot collide.
    filename = loader.get_filename()
    path = filename if os.path.isabs(filename) else os.path.join(os.getcwd(), filename)  # noqa: PTH109, PTH117, PTH118  # keeps the loader's spelling, which the code cache key and co_filename store
    source = loader.get_data(filename)
    digest = hashlib.sha256(source).digest()
    with variable_file_code_state.lock:
        cached = _variable_file_code.get(path)
        if cached is None or cached[0] != digest:
            cached = (digest, loader.source_to_code(source, path))
            _variable_file_code[path] = cached
    return cached[1]


class _SystemState:
    """Declare the attributes and the method of ``TaxBenefitSystem`` its part uses."""

    _defined_for_checks_deferred: bool
    data_modified: bool
    variable_module_metadata: dict[Any, Any]
    variables: dict[Any, Any]
    variables_dir: str

    if TYPE_CHECKING:

        def get_variable(self, variable_name: str) -> Variable: ...


class _VariableLoading(_SystemState):
    """Add, replace and update variables, and load them and their metadata."""

    def load_variable(
        self, variable_class: type[Variable], update: bool = False
    ) -> Variable:
        """Make an instance of ``variable_class``, register it and return it.

        With ``update``, it replaces the variable already registered under the
        class's name, which it is given as its ``baseline_variable``; without
        ``update``, such a variable raises ``VariableNameConflictError``. The
        new variable's ``defined_for`` links are checked, unless those checks
        are deferred.
        """
        name = variable_class.__name__

        # Check if a Variable with the same name is already registered.
        baseline_variable = self.get_variable(name)
        if baseline_variable and not update:
            msg = (
                f"You've already defined {name} in "
                f"{baseline_variable.module_name}. You tried to define it "
                f"again in {variable_class.module_name}."
            )
            raise VariableNameConflictError(msg)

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

    def add_variable(self, variable: type[Variable]) -> Variable:
        """Add an OpenFisca variable to the tax and benefit system.

        Args:
            variable: The variable class to add. Must be a subclass of Variable.

        Raises:
            policyengine_core.errors.VariableNameConflictError: if a variable with the
                same name have previously been added to the tax and benefit system.

        """
        self.data_modified = True
        return self.load_variable(variable, update=False)

    def replace_variable(self, variable: type[Variable]) -> None:
        """Replace an OpenFisca variable in the tax and benefit system by a new one.

        The new variable must have the same name than the replaced one.

        If no variable with the given name exists in the tax and benefit system, no
        error will be raised and the new variable will be simply added.

        :param Variable variable: New variable class to add. Must be a subclass of
            Variable.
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
        """Update an existing OpenFisca variable in the tax and benefit system.

        All attributes of the updated variable that are not explicitely overridden by
        the new ``variable`` will stay unchanged.

        The new variable must have the same name than the updated one.

        If no variable with the given name exists in the tax and benefit system, no
        error will be raised and the new variable will be simply added.

        :param Variable variable: Variable class to add. Must be a subclass of Variable.
        """
        self.data_modified = True
        return self.load_variable(variable, update=True)

    def add_variables_from_file(self, file_path: str) -> None:
        """Add all OpenFisca variables defined in a file to the tax and benefit system.

        The file at ``file_path`` is run as a new module, and each ``Variable``
        subclass it defines is added (see :meth:`add_variable`), with the
        file's path in the variables folder as its ``module_name``. The
        module's ``label``, ``description`` and ``index`` are kept as the
        file's metadata in ``variable_module_metadata``.
        """
        try:
            file_name = os.path.splitext(os.path.basename(file_path))[0]  # noqa: PTH119, PTH122  # os.path.splitext splits names such as '..py', which Path.stem doesn't before Python 3.14, and os.path.basename gives '' for a path ending in a separator, where Path.name gives the last part

            path = Path(file_path)

            # Get the relative location, e.g.
            # policyengine_uk/variables/gov/child_benefit.py -> gov.child_benefit
            relative_file_path = ""
            with contextlib.suppress(Exception):
                relative_file_path = (
                    str(path.relative_to(self.variables_dir))
                    .replace("/", ".")
                    .replace(".py", "")
                )

            # As Python remembers loaded modules by name, in order to prevent
            # collisions, we need to make sure that:
            # - Files with the same name, but located in different directories,
            #   have different module names. Hence the file path hash in the
            #   module name.
            # - The same file, loaded by different tax and benefit systems, has
            #   distinct module names. Hence the `id(self)` in the module name.
            module_name = f"{id(self)}_{hash(os.path.abspath(file_path))}_{file_name}"  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps

            try:
                spec = importlib.util.spec_from_file_location(module_name, file_path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                if isinstance(spec.loader, SourceFileLoader):
                    code = _compiled_variable_file(spec.loader)
                    exec(code, module.__dict__)  # noqa: S102  # runs the country package's own variable file, as importing it does
                else:
                    spec.loader.exec_module(module)
            except NameError as e:
                log.exception(
                    "%s: if this code used to work, this error might be due "
                    "to a major change in OpenFisca-Core. Checkout the "
                    "changelog to learn more: "
                    "<https://github.com/openfisca/openfisca-core/blob/master/CHANGELOG.md>",
                    e,  # noqa: TRY401  # dropping the error from the message changes the logged text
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
                # We only want to get the module classes defined in this module (not
                # imported)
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
            log.error('Unable to load OpenFisca variables from file "%s"', file_path)  # noqa: TRY400  # logging.exception would add a traceback to this log record
            raise

    def add_variable_metadata_from_folder(self, file_path: str) -> None:
        """Add metadata from a given README.md file to the tax and benefit system.

        The file's first text line, with ``"# "`` removed, is the label of the
        folder that holds the file, and the rest is its description; both are
        kept in ``variable_module_metadata``. ``add_variables_from_directory``
        also passes it a folder's ``__init__.py``, before the folder's
        ``README.md``; when both exist, the ``README.md`` metadata replaces the
        other. An empty file raises ``IndexError``.
        """
        try:
            path = Path(file_path)

            # Get the relative location, e.g.
            # policyengine_uk/variables/gov/child_benefit.py -> gov.child_benefit
            relative_file_path = ""
            with contextlib.suppress(Exception):
                relative_file_path = str(
                    path.parent.relative_to(self.variables_dir)
                ).replace("/", ".")

            metadata = {}

            with path.open() as f:
                # Get the header as the label (making sure to remove the leading hash),
                # and the rest as the description
                lines = f.readlines()
                metadata["label"] = lines[0].replace("# ", "").strip()
                metadata["description"] = "".join(lines[1:]).strip()

            self.variable_module_metadata[relative_file_path] = metadata
        except Exception:
            log.error('Unable to load OpenFisca metadata from file "%s"', file_path)  # noqa: TRY400  # logging.exception would add a traceback to this log record
            raise
