"""Names other code imports from a split module still import from its old path.

A long module split into private parts keeps importing the names it held, so
every import path other code uses keeps working (rule
``core.quality.python-file-length``). Each row names the old module, a name
and the module that defines the name now; the test imports the name from both
and checks that they are the same object.

A class whose methods move into private base classes keeps every member:
each method, class method, static method and property it had, under the same
name and of the same kind. ``tests/fixtures/split_class_members.json`` lists
them as they were before the split, written by
:func:`write_split_class_members`.
"""

import importlib
import importlib.util
import inspect
import json
from pathlib import Path

import pytest

UPRATING = "policyengine_core.parameters.operations.uprate_parameters"
BASE_MODE_UPRATING = "policyengine_core.parameters.operations._base_mode_uprating"
CADENCE_UPRATING = "policyengine_core.parameters.operations._cadence_uprating"
PARAMETER_PATHS = "policyengine_core.parameters.operations._parameter_paths"
GROWTH = "policyengine_core.parameters.growth"
RECORDER = "policyengine_core.tools._version_comparison.recorder"
RECORDER_VALUES = "policyengine_core.tools._version_comparison._recorder_values"
RECORDER_SIMULATIONS = (
    "policyengine_core.tools._version_comparison._recorder_simulations"
)
RECORDER_SYSTEMS = "policyengine_core.tools._version_comparison._recorder_systems"
RECORDER_POPULATION = "policyengine_core.tools._version_comparison._recorder_population"
RECORDER_TEST_CASES = "policyengine_core.tools._version_comparison._recorder_test_cases"
REFORM_MATCHING = "policyengine_core.simulations.reform_matching"
PARAMETER_TREES = "policyengine_core.simulations._parameter_trees"

HOLDER = "policyengine_core.holders.holder"
HOLDER_INPUT_CHECKS = "policyengine_core.holders._input_checks"
SIMULATION_BUILDER = "policyengine_core.simulations.simulation_builder"
BUILDER_ENTITIES = "policyengine_core.simulations._builder_entities"
TAX_BENEFIT_SYSTEM = "policyengine_core.taxbenefitsystems.tax_benefit_system"

SIMULATIONS = "policyengine_core.simulations"
SIMULATION = f"{SIMULATIONS}.simulation"
INPUT_PERIODS = f"{SIMULATIONS}._input_periods"
FRAMES = f"{SIMULATIONS}._frames"
CURRENT_LAW = f"{SIMULATIONS}._simulation_current_law"
REFORMS = f"{SIMULATIONS}._simulation_reforms"
CACHED_CALCULATION = f"{SIMULATIONS}._simulation_cached_calculation"
DATASET_INPUTS = f"{SIMULATIONS}._simulation_dataset_inputs"
BRANCHES = f"{SIMULATIONS}._simulation_branches"
SAMPLES = f"{SIMULATIONS}._simulation_samples"

TOOLS = "policyengine_core.tools"
TEXT_HELPERS = "policyengine_core._text_helpers"

#: (old module, name, module that defines the name now).
NAMES_KEPT = [
    # Every name without an underscore that uprate_parameters.py defined
    # before its split; policyengine-us, policyengine-uk, microcosm and core's
    # tests import some of them.
    (UPRATING, "BASE_MODE_UPRATING_KEYS", BASE_MODE_UPRATING),
    (UPRATING, "INCREASE_ROUNDING_FUNCTIONS", BASE_MODE_UPRATING),
    (UPRATING, "ROUNDING_KEYS", BASE_MODE_UPRATING),
    (UPRATING, "UPRATING_BASE_KEYS", BASE_MODE_UPRATING),
    (UPRATING, "base_mode_error", BASE_MODE_UPRATING),
    (UPRATING, "construct_cadence_options", CADENCE_UPRATING),
    (UPRATING, "construct_uprater_self", CADENCE_UPRATING),
    (UPRATING, "exact_decimal", BASE_MODE_UPRATING),
    (UPRATING, "find_cadence_first", CADENCE_UPRATING),
    (UPRATING, "find_cadence_last", CADENCE_UPRATING),
    (UPRATING, "get_base_mode_index_value", BASE_MODE_UPRATING),
    (UPRATING, "get_base_value", BASE_MODE_UPRATING),
    (UPRATING, "get_parameter_lookup_names", PARAMETER_PATHS),
    (UPRATING, "get_parameter_paths", PARAMETER_PATHS),
    (UPRATING, "get_parameter_scope_prefixes", PARAMETER_PATHS),
    (UPRATING, "get_scoped_uprating_dependency_names", PARAMETER_PATHS),
    (UPRATING, "get_uprating_dependency_name", GROWTH),
    (UPRATING, "get_uprating_parameter", PARAMETER_PATHS),
    (UPRATING, "is_number", BASE_MODE_UPRATING),
    (UPRATING, "is_real_number", BASE_MODE_UPRATING),
    (UPRATING, "join_parameter_path", PARAMETER_PATHS),
    (UPRATING, "map_original_parameter_path", PARAMETER_PATHS),
    (UPRATING, "normalize_uprating_metadata", UPRATING),
    (UPRATING, "parse_increase_rounding", BASE_MODE_UPRATING),
    (UPRATING, "parse_uprating_base", BASE_MODE_UPRATING),
    (UPRATING, "project_from_base", BASE_MODE_UPRATING),
    (UPRATING, "round_half_up", BASE_MODE_UPRATING),
    (UPRATING, "round_uprated_value", BASE_MODE_UPRATING),
    (UPRATING, "sort_parameters_by_uprating_dependencies", GROWTH),
    (UPRATING, "uprate_by_cadence", CADENCE_UPRATING),
    (UPRATING, "uprate_parameter", UPRATING),
    (UPRATING, "uprate_parameter_from_base", UPRATING),
    (UPRATING, "uprate_parameters", UPRATING),
    # The names of recorder.py that its own code, compare.py, command.py and
    # core's tests read.
    (RECORDER, "CURRENT_LAW", RECORDER_VALUES),
    (RECORDER, "RECORD_FORMAT", RECORDER_VALUES),
    (RECORDER, "canonical", RECORDER_VALUES),
    (RECORDER, "canonical_text", RECORDER_VALUES),
    (RECORDER, "describe_array", RECORDER_VALUES),
    (RECORDER, "write_record", RECORDER_VALUES),
    (RECORDER, "_parameter_at_path", RECORDER_SIMULATIONS),
    (RECORDER, "_run_households", RECORDER_SIMULATIONS),
    (RECORDER, "record_simulation_arrays", RECORDER_SIMULATIONS),
    (RECORDER, "reform_changes", RECORDER_SIMULATIONS),
    (RECORDER, "situation_for_year", RECORDER_SIMULATIONS),
    (RECORDER, "situation_for_years", RECORDER_SIMULATIONS),
    (RECORDER, "_boolean_leaves", RECORDER_SYSTEMS),
    (RECORDER, "_run_systems", RECORDER_SYSTEMS),
    (RECORDER, "record_parameters", RECORDER_SYSTEMS),
    (RECORDER, "record_systems", RECORDER_SYSTEMS),
    (RECORDER, "record_variables", RECORDER_SYSTEMS),
    (RECORDER, "_household_order_key", RECORDER_POPULATION),
    (RECORDER, "_run_population", RECORDER_POPULATION),
    (RECORDER, "describe_export", RECORDER_POPULATION),
    (RECORDER, "household_id_column", RECORDER_POPULATION),
    (RECORDER, "select_households", RECORDER_POPULATION),
    (RECORDER, "weighted_total", RECORDER_POPULATION),
    (RECORDER, "_entity_keys", RECORDER_TEST_CASES),
    (RECORDER, "_tests_root", RECORDER_TEST_CASES),
    (RECORDER, "find_test_cases", RECORDER_TEST_CASES),
    (RECORDER, "run_test_cases", RECORDER_TEST_CASES),
    # The names of reform_matching.py that core's tests import.
    (REFORM_MATCHING, "ParameterChanges", PARAMETER_TREES),
    (REFORM_MATCHING, "_garbage_collection_paused", PARAMETER_TREES),
    (REFORM_MATCHING, "compare_parameter_trees", PARAMETER_TREES),
    (REFORM_MATCHING, "parameter_tree_digest", PARAMETER_TREES),
    (REFORM_MATCHING, "path_components", PARAMETER_TREES),
    # policyengine-us, policyengine-uk, .py and core's own modules and tests
    # import these from simulation_builder.py, holder.py and the
    # policyengine_core.taxbenefitsystems package, which imports
    # TaxBenefitSystem from tax_benefit_system.py.
    (SIMULATION_BUILDER, "SimulationBuilder", SIMULATION_BUILDER),
    (SIMULATION_BUILDER, "group_positions", BUILDER_ENTITIES),
    (HOLDER, "Holder", HOLDER),
    (HOLDER, "_check_input_length", HOLDER_INPUT_CHECKS),
    (HOLDER, "_input_period", HOLDER_INPUT_CHECKS),
    (HOLDER, "_selected_input_period", HOLDER_INPUT_CHECKS),
    (HOLDER, "boolean_from_text", HOLDER_INPUT_CHECKS),
    (HOLDER, "parse_boolean_input", HOLDER_INPUT_CHECKS),
    (TAX_BENEFIT_SYSTEM, "TaxBenefitSystem", TAX_BENEFIT_SYSTEM),
    # The packages most outside code imports the three classes from.
    ("policyengine_core.holders", "Holder", HOLDER),
    ("policyengine_core.simulations", "SimulationBuilder", SIMULATION_BUILDER),
    ("policyengine_core.taxbenefitsystems", "TaxBenefitSystem", TAX_BENEFIT_SYSTEM),
    # policyengine-us, policyengine-uk, microcosm, .py and core's own modules
    # and tests import these from simulation.py, or read them from it with
    # getattr (policyengine-us's Social Security state-machine test helper).
    (SIMULATION, "Holder", "policyengine_core.holders.holder"),
    (SIMULATION, "NpEncoder", SAMPLES),
    (SIMULATION, "PreservedUserInput", REFORMS),
    (SIMULATION, "Simulation", SIMULATION),
    (SIMULATION, "_BranchClone", BRANCHES),
    (SIMULATION, "_CurrentLawSource", CURRENT_LAW),
    (SIMULATION, "_Frame", FRAMES),
    (SIMULATION, "_RERUNS_AFTER_INPUT_CHANGE", FRAMES),
    (SIMULATION, "_branch_clone", BRANCHES),
    (SIMULATION, "_calculation_frames", FRAMES),
    (SIMULATION, "_end_order", INPUT_PERIODS),
    (SIMULATION, "_formula_simulation", FRAMES),
    (SIMULATION, "_frame_for", FRAMES),
    (SIMULATION, "_latest_input_key", INPUT_PERIODS),
    (SIMULATION, "_note_input_change", FRAMES),
    (SIMULATION, "_note_unobserved_activity", FRAMES),
    (SIMULATION, "_note_unrecorded_simulation", FRAMES),
    (SIMULATION, "_prepare_inputs", DATASET_INPUTS),
    (SIMULATION, "_restricted_frames", FRAMES),
    (SIMULATION, "_stable_hash_to_seed", SIMULATION),
    (SIMULATION, "_taint_waiting_frames", FRAMES),
    (SIMULATION, "_untraced", CACHED_CALCULATION),
    (SIMULATION, "_uprating_index_value", INPUT_PERIODS),
    (
        SIMULATION,
        "get_parameter",
        "policyengine_core.parameters.operations.get_parameter",
    ),
    (SIMULATION, "make_non_writable", "policyengine_core.data_storage.non_writable"),
    (
        SIMULATION,
        "refuse_on_read_only",
        "policyengine_core.errors.read_only_simulation_error",
    ),
    # policyengine-us imports eval_expression from policyengine_core.tools;
    # core's own modules read both from the private module.
    (TOOLS, "eval_expression", TEXT_HELPERS),
    (TOOLS, "indent", TEXT_HELPERS),
]

VARIABLE = "policyengine_core.variables.variable.Variable"

#: The classes split into private base classes, as ``module.ClassName``.
CLASSES_KEPT = [
    f"{HOLDER}.Holder",
    f"{SIMULATION_BUILDER}.SimulationBuilder",
    f"{TAX_BENEFIT_SYSTEM}.TaxBenefitSystem",
    f"{SIMULATION}.Simulation",
    VARIABLE,
]

SPLIT_CLASS_MEMBERS = (
    Path(__file__).resolve().parents[1] / "fixtures" / "split_class_members.json"
)

#: Functions Python 3.14 adds to a class with annotations, and earlier
#: versions don't.
VERSION_DEPENDENT_NAMES = {"__annotate__", "__annotate_func__"}

#: Each class attribute ``Variable`` gives a value, with that value, as they
#: were before part of the class moved into a private base class. Country
#: packages' variables, and core, read them from the class when a variable
#: leaves them unset. ``uprating`` is left out: a property replaces it.
VARIABLE_ATTRIBUTE_DEFAULTS = {
    "adds": None,
    "current_law_read": False,
    "defined_for": None,
    "exhaustive_parameter_dependencies": None,
    "hidden_input": False,
    "index_in_module": None,
    "max_value": None,
    "metadata": None,
    "min_value": None,
    "module_name": None,
    "requires_computation_after": None,
    "subtracts": None,
}

#: The class attributes ``Variable`` declares without a value.
VARIABLE_ATTRIBUTES_WITHOUT_DEFAULT = [
    "baseline_variable",
    "default_value",
    "definition_period",
    "documentation",
    "dtype",
    "end",
    "entity",
    "formulas",
    "is_neutralized",
    "json_type",
    "label",
    "max_length",
    "name",
    "possible_values",
    "quantity_type",
    "reference",
    "set_input",
    "unit",
    "value_type",
]


@pytest.mark.parametrize(
    ("old_module", "name", "new_module"),
    NAMES_KEPT,
    ids=[
        f"{old_module.rsplit('.', 1)[1]}.{name}" for old_module, name, _ in NAMES_KEPT
    ],
)
def test_names_other_code_imports_stay_importable(old_module, name, new_module):
    assert importlib.util.find_spec(new_module) is not None, (
        f"{new_module} does not exist"
    )
    defined = vars(importlib.import_module(new_module))
    assert name in defined, f"{new_module} does not define {name}"
    kept = vars(importlib.import_module(old_module))
    assert name in kept, f"{old_module} no longer holds {name}"
    assert kept[name] is defined[name]


def split_class(qualified_name: str) -> type:
    """Import the class ``qualified_name`` (``module.ClassName``) names."""
    module_name, class_name = qualified_name.rsplit(".", 1)
    return vars(importlib.import_module(module_name))[class_name]


def members_of(cls: type) -> dict[str, str]:
    """List the kind of each method and property of ``cls``, by name.

    Its bases' members count, and the names come in name order. The kind is
    ``function``, ``classmethod``, ``staticmethod`` or ``property``. What
    ``object`` provides is left out, as it isn't a Python function.
    """
    members = {}
    for name in dir(cls):
        if name in VERSION_DEPENDENT_NAMES:
            continue
        member = inspect.getattr_static(cls, name)
        if inspect.isfunction(member):
            members[name] = "function"
        elif isinstance(member, (classmethod, staticmethod, property)):
            members[name] = type(member).__name__
    return members


def write_split_class_members() -> None:
    """Write each class's members, before its split, to the fixture file."""
    members = {
        qualified_name: members_of(split_class(qualified_name))
        for qualified_name in CLASSES_KEPT
    }
    SPLIT_CLASS_MEMBERS.write_text(json.dumps(members, indent=2) + "\n")


@pytest.mark.parametrize(
    "qualified_name",
    CLASSES_KEPT,
    ids=[qualified_name.rsplit(".", 1)[1] for qualified_name in CLASSES_KEPT],
)
def test_split_classes_keep_their_members(qualified_name):
    expected = json.loads(SPLIT_CLASS_MEMBERS.read_text())[qualified_name]
    assert members_of(split_class(qualified_name)) == expected


def test_variable_keeps_its_attribute_defaults():
    variable_class = split_class(VARIABLE)
    changed = {
        name: getattr(variable_class, name, "missing")
        for name, default in VARIABLE_ATTRIBUTE_DEFAULTS.items()
        if getattr(variable_class, name, "missing") is not default
    }
    assert changed == {}
    gained = [
        name
        for name in VARIABLE_ATTRIBUTES_WITHOUT_DEFAULT
        if hasattr(variable_class, name)
    ]
    assert gained == []
