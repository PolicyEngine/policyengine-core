"""Check a country package's formula code against the shared formula rules."""

from __future__ import annotations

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
from policyengine_core.tools._rules.include import PackageScan, scan_against_base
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
    """Return the violations that a change adds to a package, and the counts."""
    package = normalized_package(include.package)
    import_name = package_import_name(root / package)

    def scan_package(repository: Path, folder: str) -> list[Finding]:
        # The copy of a package that stayed in place lacks what is around it.
        is_in_place = folder == package
        name = import_name if is_in_place else package_import_name(repository / folder)
        return check_package(repository / folder, folder, name)

    return scan_against_base(root, include, base_ref, PackageScan(scan_package))
