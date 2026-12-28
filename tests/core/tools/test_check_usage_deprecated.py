"""Tests for the ``deprecated`` rows of ``policyengine-core check-usage``.

They are the uses of the names in core's record of deprecated names, each with what
to use instead, and the imports from another module than core's public ones. Most
tests of the record write one of their own, with the name that they need.
"""

import ast
import sys

import pytest

from policyengine_core._public_names import deprecated_names
from policyengine_core.tools._usage_check.core_names import CoreNames
from policyengine_core.tools._usage_check.follow import Place, Sources
from policyengine_core.tools._usage_check.parameter_files import ENTRIES_BY_FORM
from policyengine_core.tools._usage_check.source import read_module
from tests.fixtures.check_usage_command import (
    SIMULATION_IMPORT,
    check_usage,
    deprecated,
    entries,
    write_package,
    write_record,
)

SYSTEM = (
    "from policyengine_core.country_api import TaxBenefitSystem\n"
    "class CountryTaxBenefitSystem(TaxBenefitSystem):\n"
    "    entities = []\n"
)
MODEL_API = "from policyengine_core.model_api import *\n"
STAR = "from country.model_api import *\n"


# --- ways of reaching a name of the record ----------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "from policyengine_core.commons.formulas import switch as choose\n",
            [
                (
                    "<module> :: "
                    "from policyengine_core.commons.formulas import switch as choose"
                )
            ],
            id="another-path-to-the-same-function",
        ),
        pytest.param(
            "from country.model_api import switch\n",
            ["<module> :: from country.model_api import switch"],
            id="passed-on-by-the-package",
        ),
        pytest.param(
            "from country import model_api\n"
            "def formula():\n"
            "    return model_api.switch()\n",
            ["formula :: model_api.switch"],
            id="read-from-the-packages-module",
        ),
        pytest.param(
            "from policyengine_core import model_api\n"
            "def formula():\n"
            "    helpers = model_api\n"
            "    return helpers.switch()\n",
            ["formula :: helpers.switch"],
            id="read-through-another-name-of-the-module",
        ),
        pytest.param(
            "from policyengine_core import model_api\n"
            "def pick(helpers=model_api):\n"
            "    return helpers.switch()\n",
            ["pick :: helpers.switch"],
            id="read-from-a-parameters-default",
        ),
        pytest.param(
            "from policyengine_core import model_api\n"
            "helpers = model_api if True else None\n"
            "helpers.switch()\n",
            ["<module> :: helpers.switch"],
            id="read-from-one-of-two-values",
        ),
        pytest.param(
            "from policyengine_core import model_api\n"
            "def pick(helpers):\n"
            "    return helpers.switch()\n"
            "pick(model_api)\n",
            ["pick :: helpers.switch"],
            id="read-from-what-a-call-passes",
        ),
        pytest.param(
            "from policyengine_core import model_api\n"
            "def load():\n"
            "    global helpers\n"
            "    helpers = model_api\n"
            "def pick():\n"
            "    return helpers.switch()\n",
            ["pick :: helpers.switch"],
            id="read-from-a-global-name",
        ),
        pytest.param(
            STAR + "def formula():\n    return [switch() for _ in range(2)]\n",
            ["formula :: switch"],
            id="star-import-of-the-packages-module",
        ),
        pytest.param(
            MODEL_API + "table = {'rate': switch}\ndefault = switch\n",
            ["<module> :: switch"],
            id="star-import-of-cores-module",
        ),
        pytest.param(
            STAR + "from country.own import switch\nswitch()\n",
            [],
            id="star-import-and-a-function-of-the-package",
        ),
        pytest.param(
            STAR + "def formula(switch):\n    return switch\n",
            [],
            id="star-import-and-a-parameter",
        ),
        pytest.param(
            "from country.own import *\nswitch()\n",
            [],
            id="star-import-of-another-module",
        ),
        pytest.param(
            STAR + "from country.reader import *\nhelpers = switch\n",
            ["<module> :: switch"],
            id="star-import-of-a-module-that-keeps-the-name",
        ),
        pytest.param(
            STAR + "from country.lazy import *\nhelpers = switch\n",
            ["<module> :: switch"],
            id="star-import-of-a-module-with-getattr",
        ),
        pytest.param(
            STAR + "from country.listing import *\nhelpers = switch\n",
            ["<module> :: switch"],
            id="star-import-of-a-module-that-reads-its-list",
        ),
        pytest.param(
            "from country.growing import *\nhelpers = switch\n",
            ["<module> :: switch"],
            id="star-import-of-a-module-whose-list-grows",
        ),
        pytest.param(
            STAR + "def formula(values):\n"
            "    match values:\n"
            "        case [first, *switch]:\n"
            "            return switch\n"
            "        case {'first': 1, **switch}:\n"
            "            return switch\n",
            [],
            id="star-import-and-a-pattern",
        ),
    ],
)
def test_a_function_is_followed_to_where_core_defines_it(tmp_path, source, expected):
    files = {
        "model_api.py": MODEL_API,
        "own.py": "def switch():\n    return 1\n",
        "reader.py": "__all__ = ['read']\nswitch = None\ndef read():\n    pass\n",
        "lazy.py": "def __getattr__(name):\n    raise AttributeError(name)\n",
        "listing.py": (
            "__all__: list[str] = ['go']\n"
            "switch = None\n"
            "def __dir__():\n"
            "    return sorted(__all__)\n"
        ),
        "growing.py": MODEL_API + "__all__ = ['go']\n__all__.extend(['switch'])\n",
        "module.py": source,
    }

    assert deprecated(tmp_path, files) == [
        f"module.py :: {row} :: use policyengine_core.model_api.select"
        for row in expected
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            STAR + "def read(text):\n    return json.loads(text)\n",
            ["read :: json :: use Python's json module"],
            id="librarys-name-given-by-core",
        ),
        pytest.param(
            "import json\ndef read(text):\n    return json.loads(text)\n",
            [],
            id="librarys-name-from-the-library",
        ),
        pytest.param(
            STAR + "def formula(person, period):\n    return period\n",
            [],
            id="name-of-a-parameter",
        ),
        pytest.param(
            "from policyengine_core.model_api import period\n",
            [
                (
                    "<module> :: from policyengine_core.model_api import period :: "
                    "use policyengine_core.country_api.period"
                )
            ],
            id="public-in-another-module",
        ),
        pytest.param(
            "from policyengine_core.country_api import period\n",
            [],
            id="public-path",
        ),
    ],
)
def test_a_name_that_only_model_api_deprecates_is_reported_through_it(
    tmp_path, source, expected
):
    files = {"model_api.py": MODEL_API, "module.py": source}

    assert deprecated(tmp_path, files) == [f"module.py :: {row}" for row in expected]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "def adjust(system):\n    system.parameters.baseline = None\n",
            ["adjust :: system.parameters.baseline"],
            id="assigned",
        ),
        pytest.param(
            "def adjust(parameters):\n    return getattr(parameters, 'baseline')\n",
            ["adjust :: getattr(parameters, 'baseline')"],
            id="name-as-text",
        ),
        pytest.param(
            "from policyengine_core import ParameterNode\n"
            "def adjust(tree: ParameterNode):\n"
            "    return tree.baseline\n",
            ["adjust :: tree.baseline"],
            id="annotated",
        ),
        pytest.param(
            "def adjust(simulation):\n    return simulation.baseline\n",
            [],
            id="another-classes-attribute",
        ),
        pytest.param(
            "def adjust(settings):\n    return settings.baseline\n",
            [],
            id="unknown-object",
        ),
        pytest.param(
            "def adjust(policy):\n"
            "    parameters = policy\n"
            "    return parameters.baseline\n",
            [],
            id="name-given-to-another-object",
        ),
        pytest.param(
            "def adjust(parameters, period):\n"
            "    values = parameters(period)\n"
            "    return values.baseline\n",
            ["adjust :: values.baseline"],
            id="another-name-for-the-object",
        ),
        pytest.param(
            "import argparse\n"
            "def adjust(parameters: argparse.Namespace):\n"
            "    return parameters.baseline\n",
            [],
            id="annotated-with-another-librarys-class",
        ),
        pytest.param(
            "def adjust(parameters: 'dict'):\n    return parameters.baseline\n",
            [],
            id="annotated-with-a-builtin",
        ),
        pytest.param(
            "import argparse\n"
            "from typing import Optional\n"
            "def adjust(parameters: argparse.Namespace | None):\n"
            "    return parameters.baseline\n"
            "def change(parameters: 'Optional[argparse.Namespace]'):\n"
            "    return parameters.baseline\n"
            "def read(parameters: dict[str, int]):\n"
            "    return parameters.baseline\n",
            [],
            id="annotated-with-more-than-a-class",
        ),
        pytest.param(
            "from collections.abc import Callable\n"
            "from policyengine_us.model_api import ParameterNode\n"
            "def adjust(parameters: ParameterNode | None):\n"
            "    return parameters.baseline\n"
            "def change(parameters: Callable):\n"
            "    return parameters.baseline\n",
            ["adjust :: parameters.baseline", "change :: parameters.baseline"],
            id="annotated-with-what-can-be-cores",
        ),
        pytest.param(
            "from typing import Any\n"
            "def adjust(parameters: Any):\n"
            "    return parameters.baseline\n"
            "def change(parameters: object):\n"
            "    return parameters.baseline\n",
            ["adjust :: parameters.baseline", "change :: parameters.baseline"],
            id="annotated-as-anything",
        ),
        pytest.param(
            "def adjust(reformed):\n    return reformed.baseline\n",
            [],
            id="name-that-only-private-functions-of-core-use",
        ),
        pytest.param(
            "from policyengine_core import ParameterNode\n"
            "class Tree(ParameterNode):\n"
            "    baseline = None\n"
            "def adjust(tree: Tree):\n"
            "    return tree.baseline\n",
            ["Tree :: baseline"],
            id="the-packages-own-attribute",
        ),
    ],
)
def test_an_attribute_is_told_by_its_object(tmp_path, source, expected):
    replacement = "the parameters of the current-law tax-benefit system"

    assert deprecated(tmp_path, {"module.py": source}) == [
        f"module.py :: {row} :: use {replacement}" for row in expected
    ]


def test_an_attribute_that_a_subclass_sets_on_its_objects_is_reported(
    tmp_path, monkeypatch
):
    name = "policyengine_core.Simulation.max_spiral_loops"
    write_record(tmp_path, monkeypatch, name, "attribute")
    source = (
        "from policyengine_core import Simulation\n"
        "class CountrySimulation(Simulation):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.max_spiral_loops = 20\n"
        "simulation = CountrySimulation()\n"
        "simulation.max_spiral_loops\n"
        "def read(sim):\n"
        "    return sim.max_spiral_loops\n"
    )

    assert deprecated(tmp_path, {"module.py": source}) == [
        f"module.py :: {row} :: use the new form"
        for row in (
            "<module> :: simulation.max_spiral_loops",
            "CountrySimulation.__init__ :: self.max_spiral_loops",
            "read :: sim.max_spiral_loops",
        )
    ]


def test_an_attribute_that_a_class_body_sets_is_reported(tmp_path, monkeypatch):
    write_record(tmp_path, monkeypatch, "policyengine_core.Variable.unit", "attribute")
    source = (
        "from policyengine_core.model_api import Variable\n"
        "class rent(Variable):\n"
        "    unit = 'currency-USD'\n"
        "class wage(rent):\n"
        "    unit: str\n"
        "    def formula(person, period):\n"
        "        unit = 1\n"
        "class Other:\n"
        "    unit = 1\n"
    )

    assert deprecated(tmp_path, {"module.py": source}) == [
        "module.py :: rent :: unit :: use the new form"
    ]


def test_an_attribute_that_only_one_class_has_is_told_by_its_name(
    tmp_path, monkeypatch
):
    write_record(
        tmp_path, monkeypatch, "policyengine_core.Simulation.derivative", "method"
    )
    source = "def read(anything):\n    return anything.derivative('tax')\n"
    own = "class Reader:\n    def derivative(self, name):\n        return name\n"

    assert deprecated(tmp_path / "one", {"module.py": source}) == [
        "module.py :: read :: anything.derivative :: use the new form"
    ]
    assert deprecated(tmp_path / "two", {"module.py": source, "own.py": own}) == []


@pytest.mark.parametrize(
    ("name", "source", "expected"),
    [
        pytest.param(
            "policyengine_core.Simulation.calculate.map_to",
            "def total(simulation):\n"
            "    simulation.calculate('tax', 2026, None)\n"
            "    simulation.calculate(*names)\n",
            ["total :: simulation.calculate(map_to=...)"],
            id="method-by-position",
        ),
        pytest.param(
            "policyengine_core.Simulation.calculate.map_to",
            "from policyengine_core import Simulation\n"
            "def total(each):\n"
            "    Simulation.calculate(each, 'tax', 2026)\n"
            "    Simulation.calculate(each, 'tax', 2026, None)\n",
            ["total :: Simulation.calculate(map_to=...)"],
            id="method-of-the-class",
        ),
        pytest.param(
            "policyengine_core.Simulation.calculate.map_to",
            "from policyengine_core import Microsimulation\n"
            "class CountrySimulation(Microsimulation):\n"
            "    def total(self):\n"
            "        return super().calculate('tax', 2026, map_to='household')\n",
            ["CountrySimulation.total :: super().calculate(map_to=...)"],
            id="method-that-a-core-class-passes-on",
        ),
        pytest.param(
            "policyengine_core.Simulation.calculate.map_to",
            "from policyengine_core import Simulation\n"
            "class CountrySimulation(Simulation):\n"
            "    def calculate(self, name, map_to=None):\n"
            "        return super().calculate(name, map_to=map_to)\n",
            ["CountrySimulation.calculate :: super().calculate(map_to=...)"],
            id="from-the-method-that-replaces-it",
        ),
        pytest.param(
            "policyengine_core.Simulation.trace",
            "from policyengine_core import Simulation\n"
            "class CountrySimulation(Simulation):\n"
            "    def __init__(self, system, people):\n"
            "        super().__init__(system, people, trace=True)\n"
            "class Traced(Simulation):\n"
            "    def __init__(self, *values):\n"
            "        Simulation.__init__(self, None, None, None, None, None, True)\n",
            [
                "CountrySimulation.__init__ :: super().__init__(trace=...)",
                "Traced.__init__ :: Simulation.__init__(trace=...)",
            ],
            id="constructor-of-the-base",
        ),
        pytest.param(
            "policyengine_core.period.value",
            "from country.names import to_period\nto_period(2026)\n",
            ["<module> :: to_period(value=...)"],
            id="function-under-another-name",
        ),
        pytest.param(
            "policyengine_core.Simulation.trace",
            "from policyengine_core import Simulation\n"
            "class CountrySimulation(Simulation):\n"
            "    pass\n"
            "CountrySimulation(None, None, None, None, None, True)\n",
            ["<module> :: CountrySimulation(trace=...)"],
            id="subclass-by-position",
        ),
        pytest.param(
            "policyengine_core.period.value",
            "from policyengine_core import period\n"
            "as_period = period\n"
            "as_period(2026)\n",
            ["<module> :: as_period(value=...)"],
            id="function-given-to-a-name",
        ),
        pytest.param(
            "policyengine_core.period.value",
            "from policyengine_core import period\n"
            "as_period = period\n"
            "def read(period):\n"
            "    make = as_period\n"
            "    return make(2026)\n",
            ["read :: make(value=...)"],
            id="function-given-to-two-names",
        ),
        pytest.param(
            "policyengine_core.Simulation.calculate.map_to",
            "def total(simulation):\n"
            "    calculate = simulation.calculate\n"
            "    return calculate('tax', 2026, 'household')\n",
            ["total :: calculate(map_to=...)"],
            id="method-given-to-a-name",
        ),
        pytest.param(
            "policyengine_core.Simulation.trace",
            "from policyengine_core import Simulation\n"
            "class CountrySimulation(Simulation):\n"
            "    pass\n"
            "def build():\n"
            "    return CountrySimulation(situation={}, trace=True)\n",
            ["build :: CountrySimulation(trace=...)"],
            id="constructor",
        ),
        pytest.param(
            "policyengine_core.periods.period.value",
            "from policyengine_core import period as to_period\n"
            "from country import other\n"
            "to_period(value=2026)\n"
            "other.period(value=2026)\n",
            ["<module> :: to_period(value=...)"],
            id="function",
        ),
    ],
)
def test_an_argument_is_found_in_each_way_of_calling(
    tmp_path, monkeypatch, name, source, expected
):
    write_record(tmp_path, monkeypatch, name, "call")
    files = {
        "module.py": source,
        "names.py": "from policyengine_core import period as to_period\n",
        "other.py": "def period(value):\n    return value\n",
    }

    assert deprecated(tmp_path, files) == [
        f"module.py :: {row} :: use the new form" for row in expected
    ]


# --- a call that the record describes in words --------------------------------

MODIFY = (
    "TaxBenefitSystem.modify_parameters with a function that returns no parameter tree"
)
RETURNS_NONE = "def modify(parameters):\n    parameters.rate.update(value=1)\n"
IN_A_REFORM = (
    "class Change(Reform):\n"
    "    def apply(self):\n"
    "        self.modify_parameters(modify)\n"
)
ALWAYS_RAISE = {
    "raises-in-each-branch": (
        "    if parameters:\n"
        "        raise ValueError(1)\n"
        "    else:\n"
        "        raise ValueError(2)\n"
    ),
    "raises-in-a-with-block": (
        "    with parameters.open():\n        raise ValueError(1)\n"
    ),
    "raises-in-each-handler": (
        "    try:\n"
        "        parameters.close()\n"
        "        raise ValueError(1)\n"
        "    except KeyError:\n"
        "        raise ValueError(2)\n"
    ),
    "raises-in-a-finally-block": (
        "    try:\n"
        "        parameters.close()\n"
        "    finally:\n"
        "        raise ValueError(1)\n"
    ),
    "raises-in-a-loop": (
        "    while True:\n"
        "        for name in parameters:\n"
        "            break\n"
        "        raise ValueError(1)\n"
    ),
    "raises-in-each-case": (
        "    match parameters:\n"
        "        case None:\n"
        "            raise ValueError(1)\n"
        "        case _:\n"
        "            raise ValueError(2)\n"
    ),
}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            RETURNS_NONE + IN_A_REFORM,
            ["Change.apply :: self.modify_parameters(modify)"],
            id="no-return",
        ),
        pytest.param(
            RETURNS_NONE + "    return\n" + IN_A_REFORM,
            ["Change.apply :: self.modify_parameters(modify)"],
            id="a-return-without-a-value",
        ),
        pytest.param(
            RETURNS_NONE
            + "    for name in parameters:\n"
            + "        if name:\n"
            + "            return None\n"
            + "    def change():\n"
            + "        return parameters\n"
            + IN_A_REFORM,
            ["Change.apply :: self.modify_parameters(modify)"],
            id="another-functions-return",
        ),
        pytest.param(
            "class Change(Reform):\n"
            "    def apply(self):\n"
            "        def modify(parameters):\n"
            "            parameters.rate.update(value=1)\n"
            "        self.modify_parameters(modifier_function=modify)\n",
            ["Change.apply :: self.modify_parameters(modifier_function=modify)"],
            id="a-function-inside-the-method",
        ),
        pytest.param(
            "class System(TaxBenefitSystem):\n"
            "    def __init__(self):\n"
            "        self.modify_parameters(self.modify)\n"
            "    def modify(self, parameters):\n"
            "        parameters.rate.update(value=1)\n",
            ["System.__init__ :: self.modify_parameters(self.modify)"],
            id="the-systems-own-method",
        ),
        pytest.param(
            "class Change(Reform):\n"
            "    @staticmethod\n"
            "    def modify(parameters):\n"
            "        parameters.rate.update(value=1)\n"
            "    def apply(self):\n"
            "        self.modify_parameters(Change.modify)\n",
            ["Change.apply :: self.modify_parameters(Change.modify)"],
            id="a-static-method",
        ),
        pytest.param(
            RETURNS_NONE + RETURNS_NONE + IN_A_REFORM,
            ["Change.apply :: self.modify_parameters(modify)"],
            id="two-functions-without-a-return",
        ),
        pytest.param(
            "def modify(parameters):\n"
            "    if parameters:\n"
            "        return\n"
            "    raise ValueError(parameters)\n" + IN_A_REFORM,
            ["Change.apply :: self.modify_parameters(modify)"],
            id="a-return-without-a-value-before-an-error",
        ),
        pytest.param(
            "def modify(parameters):\n"
            "    while True:\n"
            "        if parameters:\n"
            "            break\n"
            "        raise ValueError(parameters)\n" + IN_A_REFORM,
            ["Change.apply :: self.modify_parameters(modify)"],
            id="a-loop-that-ends",
        ),
        pytest.param(
            RETURNS_NONE
            + "class System(TaxBenefitSystem):\n"
            + "    def modify_parameters(self, function):\n"
            + "        return super().modify_parameters(function)\n"
            + "System().modify_parameters(modify)\n",
            ["<module> :: System().modify_parameters(modify)"],
            id="a-system-that-passes-the-function-on",
        ),
        pytest.param(
            "from country import changes\n"
            "from country.changes import modify\n"
            "system = TaxBenefitSystem([])\n"
            "system.modify_parameters(modify)\n"
            "system.modify_parameters(changes.modify)\n",
            [
                "<module> :: system.modify_parameters(changes.modify)",
                "<module> :: system.modify_parameters(modify)",
            ],
            id="another-files-function",
        ),
        pytest.param(
            RETURNS_NONE + "    return parameters\n" + IN_A_REFORM,
            [],
            id="returns-the-tree",
        ),
        pytest.param(
            "def modify(parameters):\n"
            "    with parameters.open() as tree:\n"
            "        try:\n"
            "            return tree\n"
            "        finally:\n"
            "            tree.close()\n" + IN_A_REFORM,
            [],
            id="returns-the-tree-inside-a-block",
        ),
        pytest.param(
            RETURNS_NONE + "    raise ValueError(parameters)\n" + IN_A_REFORM,
            [],
            id="always-raises",
        ),
        *(
            pytest.param(
                "def modify(parameters):\n" + body + IN_A_REFORM,
                [],
                id=f"always-{name}",
            )
            for name, body in ALWAYS_RAISE.items()
        ),
        pytest.param(
            "@returns_its_tree\n" + RETURNS_NONE + IN_A_REFORM,
            [],
            id="a-decorated-function",
        ),
        pytest.param(
            RETURNS_NONE + "modify = returns_its_tree(modify)\n" + IN_A_REFORM,
            [],
            id="a-name-that-is-given-another-value",
        ),
        pytest.param(
            RETURNS_NONE + RETURNS_NONE + "    return parameters\n" + IN_A_REFORM,
            [],
            id="two-functions-one-with-a-return",
        ),
        pytest.param(
            "if TYPE_CHECKING:\n"
            "    def modify(parameters):\n"
            "        parameters.rate.update(value=1)\n"
            "else:\n"
            "    from country.returning import modify\n" + IN_A_REFORM,
            [],
            id="a-function-or-an-import",
        ),
        *(
            pytest.param(
                "class Change:\n"
                "    def modify(self, parameters):\n"
                f"        {body}\n"
                "def enact(system: TaxBenefitSystem, change: Change):\n"
                "    system.modify_parameters(change.modify)\n",
                [],
                id=f"a-method-with-only-{name}",
            )
            for name, body in {
                "an-ellipsis": "...",
                "pass": "pass",
                "a-docstring": "'Return the changed parameters.'",
            }.items()
        ),
        pytest.param(
            RETURNS_NONE
            + "class System(TaxBenefitSystem):\n"
            + "    def modify_parameters(self, function):\n"
            + "        return function(self.parameters)\n"
            + "System().modify_parameters(modify)\n",
            [],
            id="a-system-that-keeps-the-function",
        ),
        *(
            pytest.param(
                RETURNS_NONE
                + "class System(TaxBenefitSystem):\n"
                + "    def modify_parameters(self, function):\n"
                + passed
                + "System().modify_parameters(modify)\n",
                [],
                id=f"a-system-that-wraps-the-function-{name}",
            )
            for name, passed in {
                "in-the-call": (
                    "        super().modify_parameters(returns_its_tree(function))\n"
                ),
                "under-the-same-name": (
                    "        function = returns_its_tree(function)\n"
                    "        super().modify_parameters(function)\n"
                ),
                "in-one-of-two-calls": (
                    "        if self.parameters:\n"
                    "            return super().modify_parameters(function)\n"
                    "        super().modify_parameters(returns_its_tree(function))\n"
                ),
            }.items()
        ),
        pytest.param(
            RETURNS_NONE
            + "def rename(values):\n    return modify\n"
            + "class Change(Reform):\n"
            + "    def apply(self):\n"
            + "        self.modify_parameters(rename(modify))\n"
            + "        self.modify_parameters({'rate': {'2026': 1}})\n",
            [],
            id="something-else-than-a-function",
        ),
        pytest.param(
            RETURNS_NONE
            + "class Table:\n"
            + "    def modify_parameters(self, function):\n"
            + "        return function(self)\n"
            + "Table().modify_parameters(modify)\n",
            [],
            id="another-objects-method",
        ),
    ],
)
def test_a_function_that_returns_no_parameter_tree_is_reported(
    tmp_path, source, expected
):
    files = {
        "module.py": (
            "from policyengine_core.country_api import Reform, TaxBenefitSystem\n"
            + source
        ),
        "changes.py": RETURNS_NONE,
        "returning.py": RETURNS_NONE + "    return parameters\n",
    }
    entry = deprecated_names.read_record(
        deprecated_names.RECORD_FILE.read_text(encoding="utf-8")
    )[f"policyengine_core.{MODIFY}"]

    assert deprecated(tmp_path, files) == [
        f"module.py :: {row} :: use {entry.replacement}" for row in expected
    ]


def test_only_calls_that_can_have_an_entry_are_kept(tmp_path, monkeypatch):
    write_record(tmp_path, monkeypatch, f"policyengine_core.{MODIFY}", "call")
    source = RETURNS_NONE + IN_A_REFORM + "print(modify)\nround(1, 2)\n"
    folder = write_package(tmp_path / "country", {"module.py": source})
    core = CoreNames.installed()

    module = read_module(
        "country.module", folder / "module.py", "module.py", core.sources.watched
    )

    assert [ast.unparse(call) for call, _ in module.watched_calls] == [
        "self.modify_parameters(modify)"
    ]


def test_an_entry_in_words_and_one_of_an_argument_are_both_found(tmp_path, monkeypatch):
    argument = "policyengine_core.TaxBenefitSystem.modify_parameters.modifier_function"
    records = []
    for name in (argument, f"policyengine_core.{MODIFY}"):
        write_record(tmp_path, monkeypatch, name, "call")
        records.append(deprecated_names.RECORD_FILE.read_text(encoding="utf-8"))
    deprecated_names.RECORD_FILE.write_text("\n".join(records), encoding="utf-8")
    source = (
        "from policyengine_core.country_api import Reform\n"
        + RETURNS_NONE
        + IN_A_REFORM
    )

    assert deprecated(tmp_path, {"module.py": source}) == [
        f"module.py :: Change.apply :: self.modify_parameters({passed}) :: "
        "use the new form"
        for passed in ("modifier_function=...", "modify")
    ]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs type parameters")
def test_a_type_parameter_isnt_cores_name(tmp_path):
    source = (
        MODEL_API + "def first[T](values: list[T]) -> T:\n"
        "    kept: T = values[0]\n"
        "    return kept\n"
        "class Box[T](list[T]):\n"
        "    kept: T\n"
        "    def first(self):\n"
        "        found: T | None = None\n"
        "        return found\n"
        "type Pair[T] = tuple[T, T]\n"
        "last = T\n"
    )

    assert deprecated(tmp_path, {"module.py": source}) == [
        "module.py :: <module> :: T :: use a typing.TypeVar of your own"
    ]


def test_star_imports_in_a_circle_are_followed_once(tmp_path, monkeypatch):
    names = [f"part_{number}" for number in range(12)]
    circle = {
        f"{name}.py": "".join(
            f"from country.{other} import *\n" for other in names if other != name
        )
        + "def count(values):\n    return len(values)\n"
        for name in names
    }
    circle["part_0.py"] += "from policyengine_core.simulations import *\n"
    read_module, asked = Sources.module, []

    def counted(self, name):
        asked.append(name)
        assert len(asked) < 1_000_000, "each way through the circle is followed"
        return read_module(self, name)

    monkeypatch.setattr(Sources, "module", counted)

    assert len(deprecated(tmp_path, circle)) == 1


def test_a_name_that_nothing_replaces_has_no_replacement(tmp_path):
    source = (
        "from policyengine_core import taxscales\n"
        "from policyengine_core.tools import get_trace_tool_link\n"
        "def combined(node):\n"
        "    return taxscales.combine_tax_scales(node)\n"
    )

    assert deprecated(tmp_path, {"module.py": source}) == [
        (
            "module.py :: <module> :: from policyengine_core import taxscales :: "
            "no public path for combine_tax_scales: no replacement"
        ),
        (
            "module.py :: <module> :: from policyengine_core.tools import "
            "get_trace_tool_link :: no replacement"
        ),
        "module.py :: combined :: taxscales.combine_tax_scales :: no replacement",
    ]


def test_each_entry_of_the_record_can_be_found():
    """An entry whose name isn't a path in core gives no row, and no error."""
    names = CoreNames.installed().deprecated
    record = deprecated_names.read_record(
        deprecated_names.RECORD_FILE.read_text(encoding="utf-8")
    )
    found = {
        *(entry.name for entries in names.members.values() for _, entry in entries),
        *(argument.entry.name for argument in names.arguments),
        *ENTRIES_BY_FORM,
        *(entry.name for _, entry in names.calls_by_form),
    }

    missing = [
        name
        for name, entry in record.items()
        if name not in found
        and names.entry(Place(*name.rpartition(".")[::2])) != entry
        and not (entry.kind == "parameter key" and " " not in name)
    ]

    assert missing == []


# --- parameter files --------------------------------------------------------


def test_older_forms_of_uprating_metadata_are_reported(tmp_path):
    files = {
        "parameters/older.yaml": (
            "brackets:\n"
            "  - threshold: {values: {2026-01-01: 1}}\n"
            "    metadata:\n"
            "      threshold_uprating: self\n"
            "      amount: {uprating: {parameter: gov.index}}\n"
            "uprating: {parameter: not metadata}\n"
        ),
        "parameters/new.yaml": (
            "values: {2026-01-01: 1}\nmetadata: {uprating: gov.index, unit: currency}\n"
        ),
        "tests/older.yaml": "metadata: {uprating: self}\n",
        "module.py": "",
    }

    rows = deprecated(tmp_path, files)

    assert [row.partition(" :: use ")[0] for row in rows] == [
        "parameters/older.yaml :: brackets.0.metadata :: threshold_uprating",
        "parameters/older.yaml :: brackets.0.metadata.amount :: uprating",
    ]
    assert all("the four parts `index`, `grow_from`" in row for row in rows)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("data: {uprating: self}\n---\nkind: Service\n", id="documents"),
        pytest.param("uprating: {{ rate }}\n", id="template"),
        pytest.param("uprating: !secret rate\n", id="unknown-tag"),
        pytest.param("metadata: &loop {uprating: self, again: *loop}\n", id="loop"),
        pytest.param("uprating: !!bool maybe\n", id="not-a-boolean"),
        pytest.param("uprating: !!int ''\n", id="not-a-number"),
    ],
)
def test_a_file_that_core_cant_load_holds_no_parameter(tmp_path, text):
    files = {"deploy.yaml": text, "module.py": SIMULATION_IMPORT}

    assert len(deprecated(tmp_path, files)) == 1


def test_a_link_to_no_file_holds_no_parameter(tmp_path):
    package = write_package(tmp_path / "country", {"module.py": ""})
    (package / "rates.yaml").symlink_to(package / "gone.yaml")

    assert check_usage(package).exit_code == 0


def test_a_key_inside_a_bracket_is_reported(tmp_path, monkeypatch):
    name = "brackets.average_rate"
    write_record(tmp_path, monkeypatch, name, "parameter key")
    files = {"rates.yaml": "brackets:\n  - average_rate: {2026-01-01: 0.1}\n"}

    assert deprecated(tmp_path, files) == [
        "rates.yaml :: brackets.0 :: average_rate :: use the new form"
    ]


def test_the_average_rate_of_a_bracket_is_reported(tmp_path):
    files = {
        "brackets.yaml": "brackets:\n  - average_rate: {2026-01-01: 0.1}\n",
        "folder.yaml": "average_rate: {values: {2026-01-01: 0.1}}\n",
        "module.py": "",
    }

    assert deprecated(tmp_path, files) == [
        "brackets.yaml :: brackets.0 :: average_rate :: no replacement"
    ]


def test_a_folder_of_parameter_files_is_checked(tmp_path):
    files = {"rates/older.yaml": "metadata: {uprating: self}\n"}
    folder = write_package(tmp_path / "country", files) / "rates"

    result = check_usage(folder)

    (row,) = result.entries["deprecated"]
    assert row.startswith("rates/older.yaml :: metadata :: uprating :: use ")


# --- imports from another module than the public ones -----------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "from policyengine_core.periods import instant\n",
            ["from policyengine_core.periods import instant :: use {0}.instant"],
            id="name",
        ),
        pytest.param(
            "from policyengine_core.periods import instant as at, period\n",
            [
                (
                    "from policyengine_core.periods import instant as at"
                    " :: use {0}.instant"
                ),
                "from policyengine_core.periods import period :: use {0}.period",
            ],
            id="several-names",
        ),
        pytest.param(
            "import policyengine_core.periods\n"
            "policyengine_core.periods.instant(policyengine_core.periods.YEAR)\n",
            ["import policyengine_core.periods :: use {0}.YEAR, {0}.instant"],
            id="module",
        ),
        pytest.param(
            "from policyengine_core import periods as dates\n"
            "dates.instant(dates.key_period_size)\n",
            [
                (
                    "from policyengine_core import periods as dates :: "
                    "use {0}.instant; no public path for key_period_size: "
                    "sort the periods with a key of your own"
                )
            ],
            id="module-from-the-package",
        ),
        pytest.param(
            "from policyengine_core.simulations import *\nMicrosimulation()\n",
            ["from policyengine_core.simulations import * :: use {0}.Microsimulation"],
            id="star-import",
        ),
        pytest.param(
            "from policyengine_core.simulations import *\n",
            [
                (
                    "from policyengine_core.simulations import * :: "
                    "no public path: import each name you use from a public module"
                )
            ],
            id="star-import-without-a-use",
        ),
        pytest.param(
            "from policyengine_core import tools\n"
            "tools.hugging_face.download_huggingface_dataset()\n",
            [
                (
                    "from policyengine_core import tools :: "
                    "use {0}.download_huggingface_dataset"
                )
            ],
            id="name-of-a-module-inside-it",
        ),
        pytest.param(
            "import policyengine_core.simulations.simulation\n"
            "policyengine_core.simulations.Microsimulation()\n",
            [
                (
                    "import policyengine_core.simulations.simulation :: "
                    "use {0}.Microsimulation"
                )
            ],
            id="name-of-the-module-above-it",
        ),
        pytest.param(
            "from policyengine_core import periods\n"
            "dates = periods\n"
            "dates.instant(2026)\n",
            ["from policyengine_core import periods :: use {0}.instant"],
            id="module-under-another-name",
        ),
        pytest.param(
            "from policyengine_core import periods\n"
            "def start(dates=periods):\n"
            "    return getattr(dates, 'instant')(2026)\n",
            ["from policyengine_core import periods :: use {0}.instant"],
            id="name-of-a-module-as-text",
        ),
        pytest.param(
            "from policyengine_core.holders import helpers\n"
            "helpers.set_input_divide_by_period()\n",
            [
                (
                    "from policyengine_core.holders import helpers :: "
                    "use policyengine_core.model_api.set_input_divide_by_period"
                )
            ],
            id="public-name-of-a-listed-module",
        ),
        pytest.param(
            "import policyengine_core\n"
            "from policyengine_core.simulations import Simulation\n"
            "policyengine_core.simulations.SimulationBuilder()\n",
            [
                (
                    "from policyengine_core.simulations import Simulation :: "
                    "use {0}.Simulation"
                ),
                "policyengine_core.simulations :: use {0}.SimulationBuilder",
            ],
            id="module-beside-a-name-of-it",
        ),
        pytest.param(
            "import policyengine_core\n"
            "from policyengine_core.simulations import helpers\n"
            "policyengine_core.simulations.Microsimulation()\n",
            [
                (
                    "from policyengine_core.simulations import helpers :: "
                    "no public path: import each name you use from a public module"
                ),
                "policyengine_core.simulations :: use {0}.Microsimulation",
            ],
            id="module-beside-one-inside-it",
        ),
        pytest.param(
            "import policyengine_core.simulations.helpers\n"
            "policyengine_core.simulations.Microsimulation()\n",
            [
                (
                    "import policyengine_core.simulations.helpers :: "
                    "use {0}.Microsimulation"
                )
            ],
            id="module-that-an-import-inside-it-gives",
        ),
        pytest.param(
            "from policyengine_core import simulations\nprint(simulations.__file__)\n",
            [
                (
                    "from policyengine_core import simulations :: "
                    "no public path: import each name you use from a public module"
                )
            ],
            id="name-that-every-module-has",
        ),
        pytest.param(
            "import policyengine_core.tracers.full_tracer\n"
            "policyengine_core.tracers.full_tracer.FullTracer()\n"
            "policyengine_core.tracers.FullTracer()\n",
            [
                (
                    "import policyengine_core.tracers.full_tracer :: "
                    "no public path for FullTracer: "
                    "set simulation.trace = True, which gives the simulation one"
                )
            ],
            id="name-read-from-two-modules",
        ),
        pytest.param(
            "from policyengine_core.tracers import *\nFullTracer()\nprint(len([1]))\n",
            [
                (
                    "from policyengine_core.tracers import * :: "
                    "no public path for FullTracer: "
                    "set simulation.trace = True, which gives the simulation one"
                )
            ],
            id="star-import-of-a-module-of-core-with-getattr",
        ),
        pytest.param(
            "import policyengine_core\npolicyengine_core.periods.instant(2026)\n",
            ["policyengine_core.periods :: use {0}.instant"],
            id="module-that-another-import-loads",
        ),
        pytest.param(
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from policyengine_core.simulations import Simulation\n",
            [
                (
                    "from policyengine_core.simulations import Simulation :: "
                    "use {0}.Simulation"
                )
            ],
            id="for-annotations",
        ),
        pytest.param(
            "from policyengine_core.commons.formulas import np\n",
            ["from policyengine_core.commons.formulas import np :: use {1}.np"],
            id="public-in-model-api-only",
        ),
        pytest.param(
            "from policyengine_core.periods import key_period_size\n",
            [
                (
                    "from policyengine_core.periods import key_period_size :: "
                    "no public path: sort the periods with a key of your own"
                )
            ],
            id="listed-without-a-public-path",
        ),
        pytest.param(
            "from policyengine_core.periods.helpers import unit_weight\n",
            [
                (
                    "from policyengine_core.periods.helpers import unit_weight :: "
                    "no public path: ask for a public name in core"
                )
            ],
            id="not-listed",
        ),
        pytest.param(
            "from policyengine_core.simulations.simulation import _latest_input_key\n",
            [
                (
                    "from policyengine_core.simulations.simulation import "
                    "_latest_input_key :: no public path: it is private to core"
                )
            ],
            id="private",
        ),
        pytest.param(
            "from policyengine_core.periods import never_there\n",
            [
                (
                    "from policyengine_core.periods import never_there :: "
                    "no public path: this core doesn't have it"
                )
            ],
            id="not-in-this-core",
        ),
        pytest.param(
            "from policyengine_core.removed_module import helper\n"
            "import policyengine_core.removed_module\n",
            [
                (
                    "from policyengine_core.removed_module import helper :: "
                    "no public path: this core doesn't have it"
                ),
                (
                    "import policyengine_core.removed_module :: "
                    "no public path: this core doesn't have it"
                ),
            ],
            id="module-not-in-this-core",
        ),
        pytest.param(
            "from policyengine_core.tracers import RecordingTracer\n",
            [
                (
                    "from policyengine_core.tracers import RecordingTracer :: "
                    "no public path: ask for a public name in core"
                )
            ],
            id="name-that-getattr-gives",
        ),
        pytest.param(
            "from policyengine_core.parameters.config import Loader\n",
            [
                (
                    "from policyengine_core.parameters.config import Loader :: "
                    "no public path: read the file with load_parameter_file, "
                    "which is public"
                )
            ],
            id="another-librarys-name-in-a-listed-module",
        ),
        pytest.param(
            "from policyengine_core.types import ArrayType\n",
            [
                (
                    "from policyengine_core.types import ArrayType :: "
                    "no public path: it is numpy.typing.NDArray"
                )
            ],
            id="another-librarys-name-under-a-new-one",
        ),
        pytest.param(
            "from policyengine_core.commons.formulas import select\n",
            [
                (
                    "from policyengine_core.commons.formulas import select :: "
                    "use policyengine_core.model_api.select"
                )
            ],
            id="another-librarys-name-given-twice",
        ),
        pytest.param(
            "from policyengine_core.tools.google_cloud import Path\n",
            [
                (
                    "from policyengine_core.tools.google_cloud import Path :: "
                    "no public path: it is pathlib.Path"
                )
            ],
            id="another-librarys-name",
        ),
        pytest.param(
            "from policyengine_core.model_api import APPROVED_NAMES\n",
            [
                (
                    "from policyengine_core.model_api import APPROVED_NAMES :: "
                    "no public path: ask for a public name in core"
                )
            ],
            id="public-module-that-does-not-export-it",
        ),
        pytest.param(
            "import policyengine_core.model_api\n"
            "from policyengine_core import Simulation, country_api, model_api\n"
            "from policyengine_core.country_api import Holder\n"
            "from policyengine_core.model_api import *\n",
            [],
            id="public-modules",
        ),
    ],
)
def test_each_way_of_importing_is_reported(tmp_path, source, expected):
    """A package that defines a system is given the country-package module's path."""
    paths = ("policyengine_core.country_api", "policyengine_core.model_api")
    files = {"system.py": SYSTEM, "module.py": source}

    assert deprecated(tmp_path, files) == [
        f"module.py :: <module> :: {row.format(*paths)}" for row in expected
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param("Simulation", "policyengine_core.Simulation", id="top-level"),
        pytest.param("Holder", "policyengine_core.country_api.Holder", id="only-one"),
    ],
)
def test_an_application_is_given_the_top_levels_path(tmp_path, name, expected):
    package = "holders" if name == "Holder" else "simulations"
    source = f"from policyengine_core.{package} import {name}\n"

    assert deprecated(tmp_path, {"module.py": source}) == [
        f"module.py :: <module> :: {source.strip()} :: use {expected}"
    ]


def test_an_application_with_a_reform_is_given_the_top_levels_path(tmp_path):
    """Core's ``Reform`` is a system too, but doesn't define a country's."""
    source = (
        SIMULATION_IMPORT + "from policyengine_core import Reform\n"
        "class HigherRate(Reform):\n"
        "    def apply(self):\n"
        "        pass\n"
    )

    assert deprecated(tmp_path, {"module.py": source}) == [
        (
            f"module.py :: <module> :: {SIMULATION_IMPORT.strip()} :: "
            "use policyengine_core.Simulation"
        )
    ]


def test_a_name_that_a_deprecated_module_gives_when_asked(tmp_path, monkeypatch):
    """The module at the old path binds no name: its ``__getattr__`` gives them."""
    write_record(tmp_path, monkeypatch, "policyengine_core.tracers", "module")
    source = "from policyengine_core.tracers import RecordingTracer\n"

    assert deprecated(tmp_path, {"module.py": source}) == [
        f"module.py :: <module> :: {source.strip()} :: use the new form"
    ]


def test_an_import_has_one_row(tmp_path):
    """The record's own entry tells more than the rule on import paths."""
    source = "from policyengine_core.taxscales import AbstractTaxScale\n"

    assert deprecated(tmp_path, {"module.py": source}) == [
        (
            f"module.py :: <module> :: {source.strip()} :: "
            "use policyengine_core.taxscales.TaxScaleLike"
        )
    ]


def test_the_example_country_is_not_reported(tmp_path):
    source = (
        "import policyengine_core.country_template.entities\n"
        "from policyengine_core import country_template\n"
        "from policyengine_core.country_template import Microsimulation\n"
        "from policyengine_core.country_template.entities import *\n"
    )

    assert deprecated(tmp_path, {"module.py": source}) == []


def test_an_override_of_a_deprecated_path_keeps_its_other_rows(tmp_path):
    """The rows under the other headings don't change."""
    files = {"module.py": SIMULATION_IMPORT + "Simulation.trace = True\n"}

    assert entries(tmp_path / "one", "assignments", files) == [
        "country/module.py :: <module> :: Simulation.trace"
    ]
    assert deprecated(tmp_path / "two", files) == [
        (
            "module.py :: <module> :: "
            "from policyengine_core.simulations import Simulation :: "
            "use policyengine_core.Simulation"
        )
    ]
