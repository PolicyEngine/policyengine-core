"""Names other code imports from a split module still import from its old path.

A long module split into private parts keeps importing the names it held, so
every import path other code uses keeps working (rule
``core.quality.python-file-length``). Each row names the old module, a name
and the module that defines the name now; the test imports the name from both
and checks that they are the same object.
"""

import importlib
import importlib.util

import pytest

UPRATING = "policyengine_core.parameters.operations.uprate_parameters"
BASE_MODE_UPRATING = "policyengine_core.parameters.operations._base_mode_uprating"
CADENCE_UPRATING = "policyengine_core.parameters.operations._cadence_uprating"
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
    (UPRATING, "get_parameter_lookup_names", UPRATING),
    (UPRATING, "get_parameter_paths", UPRATING),
    (UPRATING, "get_parameter_scope_prefixes", UPRATING),
    (UPRATING, "get_scoped_uprating_dependency_names", UPRATING),
    (UPRATING, "get_uprating_dependency_name", UPRATING),
    (UPRATING, "get_uprating_parameter", UPRATING),
    (UPRATING, "is_number", BASE_MODE_UPRATING),
    (UPRATING, "is_real_number", BASE_MODE_UPRATING),
    (UPRATING, "join_parameter_path", UPRATING),
    (UPRATING, "map_original_parameter_path", UPRATING),
    (UPRATING, "normalize_uprating_metadata", UPRATING),
    (UPRATING, "parse_increase_rounding", BASE_MODE_UPRATING),
    (UPRATING, "parse_uprating_base", BASE_MODE_UPRATING),
    (UPRATING, "project_from_base", BASE_MODE_UPRATING),
    (UPRATING, "round_half_up", BASE_MODE_UPRATING),
    (UPRATING, "round_uprated_value", BASE_MODE_UPRATING),
    (UPRATING, "sort_parameters_by_uprating_dependencies", UPRATING),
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
