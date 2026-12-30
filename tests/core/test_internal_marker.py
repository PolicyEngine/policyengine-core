"""``@internal``, the mark of the methods that only core's own code should call.

``policyengine_core/_public_names/internal.py`` holds the marker. Core reads the
setting ``POLICYENGINE_CORE_WARN_INTERNAL_USE`` once, when it is imported, so the
tests about it run their code in a new Python process each. The snapshot's list of
marked names is tested in ``test_public_names.py``, and what ``check-usage`` reports
in ``tools/test_check_usage.py``.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core._public_names import read_public_names

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
SETTING = "POLICYENGINE_CORE_WARN_INTERNAL_USE"

# The methods that this marker was added for, with the classes that have them.
MARKED = {
    "GroupPopulation": (
        "check_array_compatible_with_entity",
        "check_period_validity",
        "has_stored_values",
        "stored_definition",
    ),
    "Holder": ("fits_definition",),
    "ParameterScaleBracket": ("allowed_unit_keys",),
    "Population": (
        "check_array_compatible_with_entity",
        "check_period_validity",
        "has_stored_values",
        "stored_definition",
    ),
    "Reform": ("get_package_metadata",),
    "TaxBenefitSystem": ("get_package_metadata",),
    "Variable": ("parse_boolean_input",),
}


def load_marker() -> ModuleType:
    """Import the marker's module."""
    name = "policyengine_core._public_names.internal"
    assert importlib.util.find_spec(name) is not None, "core has no marker"
    return importlib.import_module(name)


def run_in_new_process(folder: Path, code: str, setting: str | None) -> Any:
    """Run a file of another package with the setting, and return what it prints.

    The file prints JSON. ``None`` leaves the setting out of the environment.
    """
    file = folder / "country_code.py"
    file.write_text(textwrap.dedent(code), encoding="utf-8")
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    environment.pop(SETTING, None)
    if setting is not None:
        environment[SETTING] = setting
    finished = subprocess.run(
        [sys.executable, str(file)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert finished.returncode == 0, finished.stderr
    return json.loads(finished.stdout)


def test_marked_names_are_listed():
    names = read_public_names()

    listed = names.get("core_internal", {})

    for class_name, methods in MARKED.items():
        assert set(methods) <= set(listed.get(class_name, [])), class_name
        assert set(methods).isdisjoint(names["classes"][class_name]), class_name


CALLS = """
    import json
    import warnings

    from policyengine_core.country_api import (
        ParameterScaleBracket,
        SimulationBuilder,
        TaxBenefitSystem,
    )
    from policyengine_core.country_template import CountryTaxBenefitSystem


    class System(CountryTaxBenefitSystem):
        def name_of_package(self):
            return super().get_package_metadata()["name"]


    def shown(call):
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            call()
        return [
            [each.category.__name__, str(each.message), each.filename, each.lineno]
            for each in given
        ]


    def calculate_in_core():
        # Core's own classes call all but one of the marked methods here.
        simulation = SimulationBuilder().build_from_dict(
            system, {"persons": {"Ada": {"salary": {"2026-01": 1000}}}}
        )
        simulation.calculate("income_tax", "2026-01")


    system = System()
    population = SimulationBuilder().build_default_simulation(system).persons
    print(
        json.dumps(
            {
                "core": shown(calculate_in_core),
                "method": shown(population.has_stored_values),
                "static method": shown(ParameterScaleBracket.allowed_unit_keys),
                "super()": shown(system.name_of_package),
            }
        )
    )
"""


def test_calls_from_outside_warn_when_the_setting_is_on(tmp_path):
    given = run_in_new_process(tmp_path, CALLS, "1")

    assert given.pop("core") == []
    qualified_names = {
        "method": "Population.has_stored_values",
        "static method": "ParameterScaleBracket.allowed_unit_keys",
        "super()": "TaxBenefitSystem.get_package_metadata",
    }
    assert given.keys() == qualified_names.keys()
    for call, name in qualified_names.items():
        # Each points at the code that made the call, so that a test job can turn
        # its own package's warnings into errors.
        assert [warning[0] for warning in given[call]] == ["CoreInternalUseWarning"]
        ((_category, message, file, _line),) = given[call]
        assert name in message
        assert Path(file).name == "country_code.py"


def test_each_kind_of_member_warns_at_the_code_that_uses_it(tmp_path):
    """Core's own use gives no warning, whatever Python code runs in between."""
    code = """
        import functools
        import json
        import warnings

        from policyengine_core._public_names.internal import internal


        class Members:
            @internal
            def method(self):
                return 1

            @property
            @internal
            def fact(self):
                return 1

            @functools.cached_property
            @internal
            def kept_fact(self):
                return 1

            @staticmethod
            @internal
            def helper():
                return 1

            @classmethod
            @internal
            def build(cls):
                return 1


        USES = {
            "method": "Members().method()",
            "property": "Members().fact",
            "cached property": "Members().kept_fact",
            "static method": "Members().helper()",
            "class method": "Members.build()",
        }


        def modules_warned_at(use, module):
            with warnings.catch_warnings(record=True) as given:
                warnings.simplefilter("always")
                file = f"{module}.py"
                names = {"__name__": module, "Members": Members}
                assert eval(compile(use, file, "eval"), names) == 1
            return [each.filename for each in given]


        print(
            json.dumps(
                [
                    {kind: modules_warned_at(use, module) for kind, use in USES.items()}
                    for module in ("policyengine_core.example", "country.example")
                ]
            )
        )
    """

    in_core, outside_core = run_in_new_process(tmp_path, code, "1")

    assert len(in_core) == 5
    assert in_core == {kind: [] for kind in in_core}
    assert outside_core == {kind: ["country.example.py"] for kind in in_core}


def test_a_warning_keeps_nothing_of_its_caller(tmp_path):
    """A formula's arrays go when it ends, without Python's garbage collector."""
    code = """
        import gc
        import json
        import warnings
        import weakref

        from policyengine_core.country_api import SimulationBuilder
        from policyengine_core.country_template import CountryTaxBenefitSystem


        class Values:
            pass


        def formula(population):
            values = Values()
            population.has_stored_values()
            return weakref.ref(values)


        population = (
            SimulationBuilder()
            .build_default_simulation(CountryTaxBenefitSystem())
            .persons
        )
        warnings.simplefilter("ignore")
        gc.disable()
        print(json.dumps(formula(population)() is None))
    """

    assert run_in_new_process(tmp_path, code, "1") is True


@pytest.mark.parametrize("setting", [None, "0"], ids=["left-out", "zero"])
def test_marker_returns_the_same_function_when_off(tmp_path, setting):
    code = """
        import json
        import warnings

        from policyengine_core._public_names.internal import internal


        class Population:
            def count(self):
                return 3


        before = Population.count
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            marked = internal(before)
            count = marked(Population())
        print(
            json.dumps(
                {
                    "same": marked is before,
                    "mark": before.__core_internal__,
                    "count": count,
                    "warnings": len(given),
                }
            )
        )
    """

    assert run_in_new_process(tmp_path, code, setting) == {
        "same": True,
        "mark": True,
        "count": 3,
        "warnings": 0,
    }


@pytest.mark.parametrize("setting", [None, "1"], ids=["off", "on"])
def test_a_missing_period_names_the_formula_whatever_the_setting(tmp_path, setting):
    """Turning the warnings on adds a function call around each marked method.

    ``check_period_validity`` finds the code that left the period out by its place
    among the calls, and the added one must not move it.
    """
    code = """
        import json

        from policyengine_core.country_api import SimulationBuilder
        from policyengine_core.country_template import CountryTaxBenefitSystem

        simulation = SimulationBuilder().build_default_simulation(
            CountryTaxBenefitSystem()
        )
        try:
            simulation.persons("salary", None)
        except ValueError as error:
            print(json.dumps(str(error)))
    """

    message = run_in_new_process(tmp_path, code, setting)

    assert "did not specify" in message
    assert "country_code.py" in message


def test_the_warning_is_public():
    warning = load_marker().CoreInternalUseWarning

    assert issubclass(warning, UserWarning)
    for name in ("policyengine_core", "policyengine_core.country_api"):
        module = importlib.import_module(name)
        assert module.CoreInternalUseWarning is warning
        assert "CoreInternalUseWarning" in module.__all__


def module_level_function() -> None:
    """Stand in for a function that core's modules share."""


@pytest.mark.parametrize(
    ("unsuitable", "message"),
    [
        pytest.param(module_level_function, "not exported", id="module-level"),
        pytest.param(property(lambda _self: 1), "under @property", id="property"),
        pytest.param(staticmethod(lambda: 1), "under @staticmethod", id="static"),
        pytest.param(ValueError, "method", id="class"),
    ],
)
def test_the_marker_refuses_what_is_not_a_method(unsuitable, message):
    with pytest.raises(TypeError, match=message):
        load_marker().internal(unsuitable)


class Members:
    """One marked member of each kind, and one that isn't marked."""

    def method(self):
        """Do nothing."""

    @property
    def fact(self):
        """Return a number."""
        return 1

    @functools.cached_property
    def kept_fact(self):
        """Return a number."""
        return 1

    @staticmethod
    def helper():
        """Do nothing."""

    @classmethod
    def build(cls):
        """Do nothing."""

    def unmarked(self):
        """Do nothing."""


def test_the_api_reference_leaves_marked_members_out():
    """Sphinx asks ``docs/skip_internal_names.py`` about each member that it finds."""
    location = ROOT / "docs" / "skip_internal_names.py"
    assert location.exists()
    spec = importlib.util.spec_from_file_location("skip_internal_names", location)
    assert spec is not None
    assert spec.loader is not None
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    internal = load_marker().internal
    members = vars(Members)
    marked = {
        "method": internal(members["method"]),
        "fact": property(internal(members["fact"].fget)),
        "kept_fact": functools.cached_property(internal(members["kept_fact"].func)),
        "helper": staticmethod(internal(members["helper"].__func__)),
        "build": classmethod(internal(members["build"].__func__)),
    }

    answers = {
        name: extension.skip_internal(*(None, "class", name, member, False, None))
        for name, member in {**marked, "unmarked": members["unmarked"]}.items()
    }

    # None leaves the choice to Sphinx.
    assert answers == {**dict.fromkeys(marked, True), "unmarked": None}
