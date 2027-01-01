"""Tests of the names core's three public modules export.

Formula files star-import ``policyengine_core.model_api``, country packages
import ``policyengine_core.country_api``, and applications import the
top-level package. Each declares ``__all__``; a name two of them export is
one object.
"""

import importlib
import inspect
import itertools
import json
import runpy
import subprocess
import sys
import textwrap

import pytest

ERROR_CLASS_NAMES = (
    "CurrentLawValuesMismatchError",
    "CycleError",
    "EmptyArgumentError",
    "NaNCreationError",
    "NonDeterministicFormulaError",
    "ParameterNotFoundError",
    "ParameterParsingError",
    "PeriodMismatchError",
    "ReadOnlySimulationError",
    "SituationParsingError",
    "SpiralError",
    "UndeclaredCurrentLawReadError",
    "VariableNameConflictError",
    "VariableNotFoundError",
)

PERIOD_NAMES = (
    "Period",
    "Instant",
    "period",
    "instant",
    "DAY",
    "MONTH",
    "YEAR",
    "ETERNITY",
)

COUNTRY_MODULE_NAMES = (
    # Systems and simulations.
    "TaxBenefitSystem",
    "Simulation",
    "Microsimulation",
    "SimulationBuilder",
    "FormulaParameters",
    "Dataset",
    # Declarations.
    "Variable",
    "Reform",
    "QuantityType",
    "Enum",
    "EnumArray",
    "build_entity",
    # Formula arguments.
    "Population",
    "GroupPopulation",
    "Holder",
    "Projector",
    "ArrayLike",
    *PERIOD_NAMES,
    # Parameters.
    "Parameter",
    "ParameterNode",
    "ParameterScale",
    "ParameterScaleBracket",
    "ParameterAtInstant",
    "ParameterChange",
    "ParameterStep",
    "TaxYear",
    "ValueSource",
    "get_parameter",
    "load_parameter_file",
    "resolve_parameter_path",
    # Reform dictionaries.
    "ReformDictionaryError",
    "parameter_changes_from_dict",
    "read_period_key",
    "separate_overlapping_changes",
    # Run information and downloads.
    "get_runtime_metadata",
    "download_huggingface_dataset",
    "download_gcs_file",
    *ERROR_CLASS_NAMES,
    "RemovedParameterError",
    # Warnings.
    "CoreDeprecationWarning",
    "CoreInternalUseWarning",
    "LibYAMLWarning",
    "ParameterKeyWarning",
    "TempfileWarning",
)

TOP_LEVEL_NAMES = (
    "Simulation",
    "Microsimulation",
    "TaxBenefitSystem",
    "SimulationBuilder",
    "Dataset",
    "Reform",
    "Variable",
    "Enum",
    "Population",
    "ArrayLike",
    *PERIOD_NAMES,
    "Parameter",
    "ParameterNode",
    "ParameterScale",
    "ParameterScaleBracket",
    "get_parameter",
    "load_parameter_file",
    "ReformDictionaryError",
    "parameter_changes_from_dict",
    "read_period_key",
    "separate_overlapping_changes",
    *ERROR_CLASS_NAMES,
    "StepTiming",
    "StepTimings",
    "record_step_timings",
    "get_runtime_metadata",
    "download_gcs_file",
    "download_huggingface_dataset",
    "CoreDeprecationWarning",
    "CoreInternalUseWarning",
)

# The names `from policyengine_core.model_api import *` handed over before
# model_api declared __all__, at core 7e1b70c9.
MODEL_API_STAR_NAMES = (
    "ADD",
    "Any",
    "ArrayLike",
    "ArrayType",
    "BENEFIT",
    "CONSUMPTION",
    "Callable",
    "DAY",
    "DEMOGRAPHIC",
    "DIVIDE",
    "Dict",
    "ETERNITY",
    "Enum",
    "FLOW",
    "INCOME",
    "List",
    "MONTH",
    "MONTHS_IN_YEAR",
    "Parameter",
    "ParameterNode",
    "ParameterScale",
    "ParameterScaleBracket",
    "Period",
    "Population",
    "Projector",
    "QuantityType",
    "Reform",
    "STOCK",
    "Sequence",
    "T",
    "TAX",
    "Type",
    "TypeVar",
    "Union",
    "Variable",
    "VariableCategory",
    "WEALTH",
    "WEEKS_IN_YEAR",
    "YEAR",
    "add",
    "amount_between",
    "amount_over",
    "and_",
    "any_",
    "any_of_variables",
    "apply_thresholds",
    "between",
    "calculate_output_add",
    "calculate_output_divide",
    "carried_over",
    "cast",
    "clip",
    "concat",
    "date",
    "for_each_variable",
    "index_",
    "inf",
    "is_in",
    "json",
    "load_parameter_file",
    "logging",
    "max_",
    "min_",
    "multiply",
    "not_",
    "np",
    "numpy",
    "or_",
    "pd",
    "period",
    "random",
    "round_",
    "select",
    "set_input_dispatch_by_period",
    "set_input_divide_by_period",
    "sum_of_variables",
    "switch",
    "uprated",
    "warn",
    "where",
)

# The core module each name the country-package module or the top-level
# package exports is taken from.
NAME_SOURCES = {
    "policyengine_core._public_names.deprecation": ("CoreDeprecationWarning",),
    "policyengine_core._public_names.internal": ("CoreInternalUseWarning",),
    "policyengine_core._step_timings": (
        "StepTiming",
        "StepTimings",
        "record_step_timings",
    ),
    "policyengine_core.build_metadata": ("get_runtime_metadata",),
    "policyengine_core.data": ("Dataset",),
    "policyengine_core.entities": ("build_entity",),
    "policyengine_core.enums": ("Enum", "EnumArray"),
    "policyengine_core.errors": ERROR_CLASS_NAMES,
    "policyengine_core.holders": ("Holder",),
    "policyengine_core.parameters": (
        "Parameter",
        "ParameterNode",
        "ParameterScale",
        "ParameterScaleBracket",
        "ParameterAtInstant",
        "ParameterChange",
        "RemovedParameterError",
        "ValueSource",
        "get_parameter",
        "load_parameter_file",
        "resolve_parameter_path",
    ),
    "policyengine_core.periods": PERIOD_NAMES,
    "policyengine_core.populations": ("Population", "GroupPopulation"),
    "policyengine_core.projectors": ("Projector",),
    "policyengine_core.reforms": (
        "Reform",
        "ReformDictionaryError",
        "parameter_changes_from_dict",
        "read_period_key",
        "separate_overlapping_changes",
    ),
    "policyengine_core.simulations": (
        "Simulation",
        "Microsimulation",
        "SimulationBuilder",
        "FormulaParameters",
    ),
    "policyengine_core.taxbenefitsystems": (
        "TaxBenefitSystem",
        "ParameterStep",
        "TaxYear",
    ),
    "policyengine_core.tools.google_cloud": ("download_gcs_file",),
    "policyengine_core.tools.hugging_face": ("download_huggingface_dataset",),
    "policyengine_core.types": ("ArrayLike",),
    "policyengine_core.variables": ("Variable", "QuantityType"),
    "policyengine_core.warnings": (
        "LibYAMLWarning",
        "ParameterKeyWarning",
        "TempfileWarning",
    ),
}

PUBLIC_MODULE_NAMES = (
    "policyengine_core",
    "policyengine_core.country_api",
    "policyengine_core.model_api",
)

# The modules policyengine_core/__init__.py imported before it declared
# __all__, at core 7e1b70c9.
TOP_LEVEL_IMPORTS_BEFORE_ALL = (
    "policyengine_core._step_timings",
    "policyengine_core.build_metadata",
    "policyengine_core.simulations",
    "policyengine_core.taxbenefitsystems",
)

# Prints the modules loaded after importing the modules named on the command
# line. With --without-package-init, policyengine_core's __init__.py doesn't
# run: the package is made from its import spec alone, so each named
# submodule loads only what it imports itself.
LOADED_MODULES_SCRIPT = textwrap.dedent(
    """
    import importlib
    import importlib.util
    import json
    import sys

    arguments = sys.argv[1:]
    if arguments[0] == "--without-package-init":
        arguments = arguments[1:]
        package_spec = importlib.util.find_spec("policyengine_core")
        sys.modules["policyengine_core"] = importlib.util.module_from_spec(
            package_spec
        )
    for module_name in arguments:
        importlib.import_module(module_name)
    print(json.dumps(sorted(sys.modules)))
    """
)


def star_import_names(module_name, tmp_path):
    """Return the names ``from <module_name> import *`` binds."""
    importing_file = tmp_path / "star_import.py"
    importing_file.write_text(f"from {module_name} import *\n")
    empty_file = tmp_path / "empty.py"
    empty_file.write_text("")
    star_globals = runpy.run_path(str(importing_file))
    empty_globals = runpy.run_path(str(empty_file))
    return set(star_globals) - set(empty_globals)


def loaded_modules(*arguments):
    """Return the modules a new Python process holds after the imports."""
    completed = subprocess.run(
        [sys.executable, "-c", LOADED_MODULES_SCRIPT, *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return set(json.loads(completed.stdout.strip().splitlines()[-1]))


def assert_module_exports(module, expected_names, tmp_path):
    assert len(set(expected_names)) == len(expected_names)
    assert sorted(module.__all__) == sorted(expected_names)
    assert star_import_names(module.__name__, tmp_path) == set(expected_names)


def test_country_module_exports_the_listed_names(tmp_path):
    country_api = importlib.import_module("policyengine_core.country_api")
    errors = importlib.import_module("policyengine_core.errors")
    error_classes_core_defines = {
        name
        for name, value in vars(errors).items()
        if inspect.isclass(value) and issubclass(value, BaseException)
    }

    assert len(COUNTRY_MODULE_NAMES) == 64
    assert error_classes_core_defines == set(ERROR_CLASS_NAMES)
    assert_module_exports(country_api, COUNTRY_MODULE_NAMES, tmp_path)


def test_top_level_package_exports_the_listed_names(tmp_path):
    policyengine_core = importlib.import_module("policyengine_core")

    assert len(TOP_LEVEL_NAMES) == 50
    assert_module_exports(policyengine_core, TOP_LEVEL_NAMES, tmp_path)


def test_star_import_of_model_api_is_unchanged(tmp_path):
    model_api = importlib.import_module("policyengine_core.model_api")

    assert len(MODEL_API_STAR_NAMES) == 80
    assert_module_exports(model_api, MODEL_API_STAR_NAMES, tmp_path)


@pytest.mark.parametrize(
    "public_module_name", ["policyengine_core", "policyengine_core.country_api"]
)
def test_exported_names_are_the_objects_their_core_modules_bind(public_module_name):
    public_module = importlib.import_module(public_module_name)
    source_of_name = {
        name: source_module_name
        for source_module_name, names in NAME_SOURCES.items()
        for name in names
    }
    different_objects = sorted(
        name
        for name in public_module.__all__
        if getattr(public_module, name)
        is not getattr(importlib.import_module(source_of_name[name]), name)
    )

    assert set(source_of_name) == set(COUNTRY_MODULE_NAMES) | set(TOP_LEVEL_NAMES)
    assert different_objects == []


def test_model_api_binds_the_objects_commons_formulas_binds():
    # model_api used to star-import commons.formulas, so each of its 80 names
    # that formulas binds was formulas' object in model_api. A name formulas
    # imports later, such as typing's Never in 3.49.48, stays out of model_api.
    model_api = importlib.import_module("policyengine_core.model_api")
    formulas = importlib.import_module("policyengine_core.commons.formulas")
    names_both_bind = [name for name in MODEL_API_STAR_NAMES if hasattr(formulas, name)]
    different_objects = sorted(
        name
        for name in names_both_bind
        if getattr(model_api, name) is not getattr(formulas, name)
    )

    # The 25 names in formulas' own __all__, and the 16 both modules import.
    assert len(names_both_bind) == 41
    assert different_objects == []


def test_the_snapshot_lists_each_public_modules_names():
    snapshot = importlib.import_module("policyengine_core._public_names")
    recorded_modules = snapshot.read_public_names()["modules"]

    assert snapshot.PUBLIC_MODULES == PUBLIC_MODULE_NAMES
    assert recorded_modules == {
        "policyengine_core": sorted(TOP_LEVEL_NAMES),
        "policyengine_core.country_api": sorted(COUNTRY_MODULE_NAMES),
        "policyengine_core.model_api": sorted(MODEL_API_STAR_NAMES),
    }


def test_top_level_import_loads_no_further_module():
    modules_before_all = loaded_modules(
        "--without-package-init", *TOP_LEVEL_IMPORTS_BEFORE_ALL
    )
    modules_of_top_level_import = loaded_modules("policyengine_core")

    assert modules_of_top_level_import - modules_before_all == set()


@pytest.mark.parametrize(
    ("first_module_name", "second_module_name"),
    list(itertools.combinations(PUBLIC_MODULE_NAMES, 2)),
)
def test_shared_names_are_the_same_object(first_module_name, second_module_name):
    first_module = importlib.import_module(first_module_name)
    second_module = importlib.import_module(second_module_name)
    shared_names = set(first_module.__all__) & set(second_module.__all__)
    different_objects = sorted(
        name
        for name in shared_names
        if getattr(first_module, name) is not getattr(second_module, name)
    )

    assert shared_names
    assert different_objects == []
