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

#: (old module, name, module that defines the name now).
NAMES_KEPT = [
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
]

#: The classes split into private base classes, as ``module.ClassName``.
CLASSES_KEPT = [
    f"{SIMULATION}.Simulation",
]

SPLIT_CLASS_MEMBERS = (
    Path(__file__).resolve().parents[1] / "fixtures" / "split_class_members.json"
)

#: Functions Python 3.14 adds to a class with annotations, and earlier
#: versions don't.
VERSION_DEPENDENT_NAMES = {"__annotate__", "__annotate_func__"}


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
