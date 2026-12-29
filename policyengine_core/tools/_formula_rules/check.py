"""Check a country package's formula code against the shared formula rules."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules import growth, rules
from policyengine_core.tools._formula_rules.expressions import Kinds
from policyengine_core.tools._formula_rules.function_code import FunctionCode
from policyengine_core.tools._formula_rules.modules import (
    PackageError,
    formula_code,
    load_package,
    naming_the_function,
    package_import_name,
)
from policyengine_core.tools._rules.include import (
    base_files,
    changed_files,
    compare_with_base,
)
from policyengine_core.tools._rules.load import REGISTRY_PATH, load_registry
from policyengine_core.tools._rules.model import normalized_package

if TYPE_CHECKING:
    from pathlib import Path

    from policyengine_core.tools._formula_rules.modules import FormulaCode
    from policyengine_core.tools._rules.include import Finding
    from policyengine_core.tools._rules.model import Include, Violation

CHECK = "check-formulas"

# Each kind of access that a rule refuses, and the function that finds it.
FINDERS = {
    "current-law": rules.find_current_law,
    "population-calls": rules.find_population_calls,
    "branches": rules.find_branches,
    "builds-simulations": rules.find_builds_simulations,
    "stored-values": rules.find_stored_values,
    "calculation-order": rules.find_calculation_order,
    "state-outside-values": rules.find_state_outside_values,
    "parameters-argument": rules.find_parameters_argument,
    "dated-parameters": rules.find_dated_parameters,
    "formula-functions": rules.find_formula_functions,
    "variable-definitions": rules.find_variable_definitions,
    "system-comparison": rules.find_system_comparison,
    "system-objects": rules.find_system_objects,
    "dataset": rules.find_dataset,
    "data-files": rules.find_data_files,
    "stores-values": rules.find_stores_values,
    "growth": growth.find_growth,
    "supplied-inputs": rules.find_supplied_inputs,
    "survey-data": rules.find_survey_data,
}


def check_package(
    folder: Path, path: str | None = None, import_name: str | None = None
) -> list[Finding]:
    """Return every finding of the shared formula rules in a package's folder.

    ``path`` starts each finding's path, and is the folder's name when left out.
    ``import_name`` is what the package's own imports call it, read from the folders
    around it when left out.
    """
    try:
        found = _findings(formula_code(load_package(folder, path, import_name)))
    except RecursionError as error:
        message = f"following the names in {folder} passes Python's recursion limit"
        raise PackageError(message) from error
    return sorted(
        found,
        key=lambda each: (each.rule, each.path, each.function, each.expression),
    )


def _findings(code: FormulaCode) -> list[Finding]:
    kinds = Kinds(code)
    found = [
        *rules.find_own_system_imports(code),
        *rules.find_declared_calculation_order(code),
    ]
    for scope in code.functions:
        function = FunctionCode(code, kinds, scope)
        with naming_the_function(scope):
            for find in FINDERS.values():
                found.extend(find(function))
    found.extend(rules.find_helper_calls(code, tuple(found)))
    return found


def check_against_base(
    root: Path, include: Include, base_ref: str
) -> tuple[list[Violation], list[str]]:
    """Return the violations that a change adds to a package, and notes for its reader.

    The package is scanned as it is and as it was where the change left ``base_ref``,
    unless the change touches neither its Python files nor the registry. Nothing is
    compared when a file doesn't parse there, so that a change can repair it.
    """
    package = normalized_package(include.package)
    if not (root / package).is_dir():
        message = f"{REGISTRY_PATH} includes {package}, but {package} isn't a folder"
        raise PackageError(message)
    python_files = f":(glob){package}/**/*.py"
    if not changed_files(root, base_ref, python_files, str(REGISTRY_PATH)):
        note = f"no Python file of {package} and no exception has changed"
        return [], [f"{note} since {base_ref}, so nothing was scanned"]
    import_name = package_import_name(root / package)
    findings = _included(root, include, import_name)
    # The first scan's syntax trees refer to each other: free them before the second.
    gc.collect()
    with base_files(root, base_ref, package) as base_folder:
        base_registry, _ = load_registry(base_folder)
        base_include = next(
            (
                each
                for each in (base_registry.includes if base_registry else ())
                if each.check == CHECK and normalized_package(each.package) == package
            ),
            None,
        )
        try:
            base_findings = _included(base_folder, include, import_name)
        except PackageError as error:
            return [], [f"{error} in the base branch, so nothing was compared"]
    return compare_with_base(include, findings, base_include, base_findings)


def _included(root: Path, include: Include, import_name: str) -> list[Finding]:
    """Return the findings of the included rules in a repository's copy of a package."""
    package = normalized_package(include.package)
    if not (root / package).is_dir():
        return []
    return [
        finding
        for finding in check_package(root / package, package, import_name)
        if finding.rule in include.rules
    ]
