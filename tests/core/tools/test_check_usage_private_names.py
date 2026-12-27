"""Tests for the private names of core that ``check-usage`` reports."""

import pytest

from tests.fixtures.check_usage_command import SIMULATION_IMPORT, entries


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "import policyengine_core._public_names",
            ["<module> :: import policyengine_core._public_names"],
            id="import-of-private-module",
        ),
        pytest.param(
            "from policyengine_core._public_names import read_public_names",
            [
                (
                    "<module> :: "
                    "from policyengine_core._public_names import read_public_names"
                )
            ],
            id="import-from-private-module",
        ),
        pytest.param(
            "import policyengine_core.simulations.simulation as core\n"
            "def latest(holder):\n"
            "    return core._latest_input_key(holder)\n",
            ["latest :: core._latest_input_key"],
            id="private-function-of-renamed-module",
        ),
        pytest.param(
            "def saved(simulation):\n"
            "    return getattr(simulation, '_fast_cache', None)\n",
            ["saved :: getattr(simulation, '_fast_cache', None)"],
            id="getattr",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    setattr(simulation, '_fast_cache', {'a long': 'value'})\n",
            ["empty :: setattr(simulation, '_fast_cache', ...)"],
            id="setattr-without-its-value",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    for name in ('_fast_cache', 'step_timings'):\n"
            "        delattr(simulation, name)\n",
            ["empty :: delattr(simulation, name)"],
            id="names-from-a-loop",
        ),
        pytest.param(
            "NAMES = ['_fast_cache']\n"
            "def saved(simulation):\n"
            "    return [getattr(simulation, name) for name in NAMES]\n",
            ["saved :: getattr(simulation, name)"],
            id="names-from-a-module-constant",
        ),
        pytest.param(
            "def empty(simulation):\n"
            "    simulation.__dict__['_fast_cache'] = {}\n"
            "    vars(simulation).pop('_fast_cache')\n"
            "    return '_fast_cache' in vars(simulation)\n",
            [
                "empty :: '_fast_cache' in vars(simulation)",
                "empty :: simulation.__dict__['_fast_cache']",
                "empty :: vars(simulation).pop('_fast_cache')",
            ],
            id="attributes-by-name",
        ),
        pytest.param(
            "class Reader:\n"
            "    class Inner:\n"
            "        def read(self, simulation):\n"
            "            return (lambda: simulation._fast_cache)()\n",
            ["Reader.Inner.read :: simulation._fast_cache"],
            id="function-around-a-lambda",
        ),
        pytest.param(
            "import numpy as np\nrows = np._fast_cache\ntext = 'a'._fast_cache\n",
            [],
            id="another-library",
        ),
        pytest.param(
            "class Table:\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "def saved(table):\n"
            "    return table._fast_cache\n",
            [],
            id="name-the-package-defines",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class Table:\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "def saved(simulation: Simulation | None):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache"],
            id="annotation-tells-it-is-cores",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    def __init__(self):\n"
            "        self._fast_cache = {}\n"
            "        self._country_rows = {}\n",
            ["CountrySimulation.__init__ :: self._fast_cache"],
            id="attribute-that-a-subclass-sets",
        ),
        pytest.param(
            "from typing import Optional\n" + SIMULATION_IMPORT + "class Table:\n"
            "    _fast_cache = {}\n"
            "def saved(simulation: Optional['Simulation']):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache"],
            id="quoted-inside-an-annotation",
        ),
        pytest.param(
            "class Table:\n"
            "    def _calculate(self):\n"
            "        return 1\n"
            "class LongTable(Table):\n"
            "    def _calculate(self):\n"
            "        return super()._calculate()\n",
            [],
            id="method-of-the-packages-own-base",
        ),
        pytest.param(
            "def contexts(simulation):\n    return simulation._user_input_contexts\n",
            ["contexts :: simulation._user_input_contexts"],
            id="attribute-that-core-sets-from-another-class",
        ),
        pytest.param(
            "from policyengine_core.model_api import Variable\n"
            "class income(Variable):\n"
            "    def formula(person, period, parameters):\n"
            "        person._holders = {}\n"
            "def saved(population):\n"
            "    return population._holders\n",
            ["income.formula :: person._holders", "saved :: population._holders"],
            id="population-that-a-formula-is-given",
        ),
        pytest.param(
            "def layers(model):\n    return model._modules, model._lookup_orders\n",
            [],
            id="attribute-of-the-commands-own-code",
        ),
        pytest.param(
            "import typing\n" + SIMULATION_IMPORT + "class Table:\n"
            "    _fast_cache = {}\n"
            "def optional(simulation: typing.Optional[Simulation]):\n"
            "    return simulation._fast_cache\n"
            "def union(simulation: 'typing.Union[Simulation, None]'):\n"
            "    return simulation._fast_cache\n"
            "def variable(make):\n"
            "    simulation: Simulation = make()\n"
            "    return simulation._fast_cache\n",
            [
                "optional :: simulation._fast_cache",
                "union :: simulation._fast_cache",
                "variable :: simulation._fast_cache",
            ],
            id="other-annotations",
        ),
        pytest.param(
            "def cached(build):\n"
            "    simulation = None\n"
            "    def load():\n"
            "        nonlocal simulation\n"
            "        simulation = build()\n"
            "    return lambda: simulation._fast_cache\n",
            ["cached :: simulation._fast_cache"],
            id="name-set-by-an-inner-function",
        ),
        pytest.param(
            "NAMES = {'_fast_cache'}\n"
            "def empty(simulation):\n"
            "    for name in (*NAMES, 'trace'):\n"
            "        delattr(simulation, name)\n"
            "def reset(simulation):\n"
            "    for name, value in (('trace', 1), ('_fast_cache', {})):\n"
            "        setattr(simulation, name, value)\n"
            "def fill(simulation):\n"
            "    for name, value in {'_fast_cache': {}}.items():\n"
            "        setattr(simulation, name, value)\n",
            [
                "empty :: delattr(simulation, name)",
                "fill :: setattr(simulation, name, ...)",
                "reset :: setattr(simulation, name, ...)",
            ],
            id="names-from-sets-pairs-and-dictionaries",
        ),
        pytest.param(
            "class Mixin:\n"
            "    def _calculate(self, name):\n"
            "        return super()._calculate(name)\n"
            "def value(simulation):\n"
            "    return simulation._calculate('income')\n",
            [
                "Mixin._calculate :: super()._calculate",
                "value :: simulation._calculate",
            ],
            id="method-that-calls-cores-next",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    @classmethod\n"
            "    def start(cls):\n"
            "        return cls._calculate\n"
            "    @staticmethod\n"
            "    def first(rows):\n"
            "        return rows._first_row\n",
            ["CountrySimulation.start :: cls._calculate"],
            id="class-method",
        ),
        pytest.param(
            "def last(simulations):\n"
            "    simulation = None\n"
            "    for simulation in simulations:\n"
            "        simulation.calculate('income')\n"
            "    return simulation._fast_cache\n"
            "def values(simulation):\n"
            "    return simulation._fast_cache\n"
            "values(None)\n",
            ["last :: simulation._fast_cache", "values :: simulation._fast_cache"],
            id="name-that-is-also-none",
        ),
        pytest.param(
            "EMPTY = {'_fast_cache': {}}\n"
            "def drop(simulation, names=('_fast_cache',)):\n"
            "    for name in names:\n"
            "        delattr(simulation, name)\n"
            "def read(simulation, name):\n"
            "    return getattr(simulation, name)\n"
            "def reset(simulation):\n"
            "    read(simulation, '_fast_cache')\n"
            "    for name, value in EMPTY.items():\n"
            "        setattr(simulation, name, value)\n",
            [
                "drop :: delattr(simulation, name)",
                "read :: getattr(simulation, name)",
                "reset :: setattr(simulation, name, ...)",
            ],
            id="names-from-a-named-dictionary-a-default-and-a-call",
        ),
        pytest.param(
            "class Rule:\n"
            "    def formula(self):\n"
            "        self._files = []\n"
            "        return self._files\n"
            "class Node:\n"
            "    pass\n"
            "def build():\n"
            "    node = Node()\n"
            "    node._children = []\n"
            "    return node\n",
            [],
            id="attributes-of-the-packages-own-objects",
        ),
        pytest.param(
            "simulation = 'income'\n"
            "def cached(build):\n"
            "    def load():\n"
            "        nonlocal simulation\n"
            "        simulation = build()\n"
            "    simulation = 'tax'\n"
            "    load()\n"
            "    return simulation._fast_cache\n",
            ["cached :: simulation._fast_cache"],
            id="inner-function-before-the-name-that-it-sets",
        ),
        pytest.param(
            "from unittest.mock import patch\n"
            "def replace(monkeypatch, simulation):\n"
            "    monkeypatch.setattr(simulation, '_fast_cache', {})\n"
            "    object.__setattr__(simulation, '_fast_cache', {})\n"
            "    patch.object(simulation, '_calculate')\n",
            [
                "replace :: monkeypatch.setattr(simulation, '_fast_cache', ...)",
                "replace :: object.__setattr__(simulation, '_fast_cache', ...)",
                "replace :: patch.object(simulation, '_calculate')",
            ],
            id="other-functions-that-take-a-name",
        ),
        pytest.param(
            "from policyengine_core.simulations import simulation as core\n"
            "def read():\n"
            "    return core._latest_input_key, core._no_such_name\n",
            ["read :: core._latest_input_key"],
            id="name-that-cores-module-lacks",
        ),
        pytest.param(
            "class Table:\n"
            "    pass\n"
            "def split(simulation):\n"
            "    class Branch(type(simulation)):\n"
            "        def reset(self):\n"
            "            self._holders = {}\n"
            "    branch = Branch()\n"
            "    branch._fast_cache = {}\n"
            "    return branch\n"
            "def saved(simulation):\n"
            "    return simulation._fast_cache, simulation._holders\n",
            [
                "saved :: simulation._fast_cache",
                "saved :: simulation._holders",
                "split :: branch._fast_cache",
                "split.Branch.reset :: self._holders",
            ],
            id="object-of-a-class-with-an-unknown-base",
        ),
        pytest.param(
            "from policyengine_us import Microsimulation\n"
            "class CountrySimulation(Microsimulation):\n"
            "    pass\n"
            "def start():\n"
            "    simulation = CountrySimulation()\n"
            "    simulation._fast_cache = {}\n"
            "def saved(simulation):\n"
            "    return simulation._fast_cache\n",
            ["saved :: simulation._fast_cache", "start :: simulation._fast_cache"],
            id="object-of-a-class-based-on-another-packages",
        ),
        pytest.param(
            SIMULATION_IMPORT + "class CountrySimulation(Simulation):\n"
            "    def reset(self):\n"
            "        self._user_input_contexts = []\n"
            "def saved(simulation):\n"
            "    return simulation._user_input_contexts\n",
            [
                "CountrySimulation.reset :: self._user_input_contexts",
                "saved :: simulation._user_input_contexts",
            ],
            id="attribute-that-core-sets-outside-its-class",
        ),
        pytest.param(
            "import threading\n"
            "class Rate(float):\n"
            "    def label(self):\n"
            "        return self._name\n"
            "class Worker(threading.Thread):\n"
            "    def label(self):\n"
            "        return self._name\n",
            [],
            id="class-based-on-the-standard-librarys",
        ),
        pytest.param(
            "EMPTY = {'_fast_cache': {}}\n"
            "def clear(simulation):\n"
            "    for name in EMPTY.keys():\n"
            "        delattr(simulation, name)\n"
            "def either(simulation, long):\n"
            "    return getattr(simulation, '_fast_cache' if long else '_holders')\n"
            "def store(simulation):\n"
            "    simulation.__setattr__('_fast_cache', {})\n",
            [
                "clear :: delattr(simulation, name)",
                "either :: getattr(simulation, '_fast_cache' if long else '_holders')",
                "store :: simulation.__setattr__('_fast_cache', ...)",
            ],
            id="other-ways-to-give-a-name",
        ),
        pytest.param(
            "from unittest.mock import patch\n"
            "def replace():\n"
            "    patch('policyengine_core.simulations._fast_cache')\n"
            "    patch('policyengine_core.simulations.simulation._latest_input_key')\n"
            "    patch('requests.sessions._latest_input_key')\n",
            [
                (
                    "replace :: patch("
                    "'policyengine_core.simulations.simulation._latest_input_key')"
                )
            ],
            id="dotted-name-as-text",
        ),
    ],
)
def test_private_names(tmp_path, source, expected):
    found = entries(tmp_path, "private-names", {"module.py": source})

    assert found == [f"country/module.py :: {entry}" for entry in expected]


def test_name_that_another_file_sets(tmp_path):
    found = entries(
        tmp_path,
        "private-names",
        {
            "state.py": "simulation = None\n",
            "start.py": "from country import state\n"
            "def start(build):\n"
            "    state.simulation = build()\n",
            "views.py": "from country import state\n"
            "def show():\n"
            "    return state.simulation._fast_cache\n",
        },
    )

    assert found == ["country/views.py :: show :: state.simulation._fast_cache"]


def test_core_class_is_followed_across_files(tmp_path):
    found = entries(
        tmp_path,
        "private-names",
        {
            "base.py": "from policyengine_core.simulations import Simulation as Core\n"
            "class Base(Core):\n    pass\n",
            "__init__.py": "from .base import *\n",
            "table.py": "class Table:\n    _fast_cache = {}\n",
            "model.py": "from country import Base\n"
            "class Model(Base):\n"
            "    def saved(self):\n"
            "        return self._fast_cache\n",
        },
    )

    assert found == ["country/model.py :: Model.saved :: self._fast_cache"]
