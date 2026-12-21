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

HOLDER = "policyengine_core.holders.holder"
SIMULATION_BUILDER = "policyengine_core.simulations.simulation_builder"
BUILDER_ENTITIES = "policyengine_core.simulations._builder_entities"
TAX_BENEFIT_SYSTEM = "policyengine_core.taxbenefitsystems.tax_benefit_system"

#: (old module, name, module that defines the name now).
NAMES_KEPT = [
    # policyengine-us, policyengine-uk, .py and core's own modules and tests
    # import these from simulation_builder.py, holder.py and the
    # policyengine_core.taxbenefitsystems package, which imports
    # TaxBenefitSystem from tax_benefit_system.py.
    (SIMULATION_BUILDER, "SimulationBuilder", SIMULATION_BUILDER),
    (SIMULATION_BUILDER, "group_positions", BUILDER_ENTITIES),
    (HOLDER, "Holder", HOLDER),
    (HOLDER, "_check_input_length", HOLDER),
    (HOLDER, "_input_period", HOLDER),
    (HOLDER, "_selected_input_period", HOLDER),
    (HOLDER, "boolean_from_text", HOLDER),
    (HOLDER, "parse_boolean_input", HOLDER),
    (TAX_BENEFIT_SYSTEM, "TaxBenefitSystem", TAX_BENEFIT_SYSTEM),
    # The packages most outside code imports the three classes from.
    ("policyengine_core.holders", "Holder", HOLDER),
    ("policyengine_core.simulations", "SimulationBuilder", SIMULATION_BUILDER),
    ("policyengine_core.taxbenefitsystems", "TaxBenefitSystem", TAX_BENEFIT_SYSTEM),
]

#: The classes split into private base classes, as ``module.ClassName``.
CLASSES_KEPT = [
    f"{HOLDER}.Holder",
    f"{SIMULATION_BUILDER}.SimulationBuilder",
    f"{TAX_BENEFIT_SYSTEM}.TaxBenefitSystem",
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
