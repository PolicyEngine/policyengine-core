"""Core's retired subsystems warn when they are used, and an ordinary run doesn't.

Each test uses one name that core 4.0.0 removes and checks its
CoreDeprecationWarning: the message says what to use instead, or that there is
no replacement, and the warning points at the code outside core that uses the
name. test_deprecation.py checks that each name is in the record of deprecated
names (rule core.compatibility.deprecated-names-recorded).
"""

import contextlib
import functools
import sys
import types
import warnings
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from microdf import MicroSeries
from typing_extensions import deprecated

from policyengine_core import CoreDeprecationWarning, charts, periods, taxscales
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Microsimulation,
    entities,
)
from policyengine_core.country_template.situation_examples import single
from policyengine_core.experimental import MemoryConfig
from policyengine_core.parameters import ParameterNode, ParameterScale
from policyengine_core.scripts.simulation_generator import make_simulation
from policyengine_core.simulations import (
    IndividualSim,
    Simulation,
    SimulationBuilder,
)
from policyengine_core.tools import get_trace_tool_link
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from policyengine_core.variables import Variable
from policyengine_core.warnings import MemoryConfigWarning

NO_REPLACEMENT = "It has no replacement."
DEPRECATED = "is deprecated and will be removed in a later release"
PLOTTING = "policyengine.utils.plotting.format_fig instead."


@contextlib.contextmanager
def recorded_deprecations():
    """Yield a list that holds, after the block, each CoreDeprecationWarning in it."""
    deprecations: list[warnings.WarningMessage] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield deprecations
    deprecations.extend(
        warning for warning in caught if warning.category is CoreDeprecationWarning
    )


def assert_warns_once(deprecations, name, ending):
    """Check that one warning names ``name``, ends in ``ending`` and points here."""
    messages = [str(warning.message) for warning in deprecations]
    assert len(messages) == 1, messages
    assert messages[0].startswith(f"{name} {DEPRECATED}"), messages
    assert messages[0].endswith(ending), messages
    assert deprecations[0].filename == __file__


def one_person_simulation() -> Any:
    """Build a simulation of one person under the country template's rules."""
    return SimulationBuilder().build_default_simulation(CountryTaxBenefitSystem())


def test_an_ordinary_run_warns_nothing():
    """Building, branching and running a plain simulation gives no deprecation."""
    with recorded_deprecations() as deprecations:
        simulation: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=single
        )
        # Core and the country packages turn the two settings off.
        simulation.macro_cache_read = False
        simulation.macro_cache_write = False
        simulation.set_input("salary", "2017-01", np.array([1000.0]))
        income_tax = simulation.calculate("income_tax", "2017-01")
        branch = simulation.get_branch("copy")
        branch.set_input("salary", "2017-01", np.array([0.0]))
        branch_tax = branch.calculate("income_tax", "2017-01")
        benefits = Microsimulation().calculate("basic_income", "2022-01")

    assert income_tax[0] > 0
    assert branch_tax.tolist() == [0.0]
    assert len(benefits) > 0
    assert [str(warning.message) for warning in deprecations] == []


def test_memory_config_warns_beside_its_own_warning():
    """Tests of country packages still expect the MemoryConfigWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = MemoryConfig(max_memory_occupation=0.5)

    assert config.max_memory_occupation == 0.5
    deprecations = [
        warning for warning in caught if warning.category is CoreDeprecationWarning
    ]
    assert_warns_once(
        deprecations, "policyengine_core.experimental.MemoryConfig", NO_REPLACEMENT
    )
    others = [warning.category for warning in caught if warning not in deprecations]
    assert others == [MemoryConfigWarning]


@pytest.mark.parametrize("setting", ["macro_cache_read", "macro_cache_write"])
def test_a_macro_cache_setting_warns_once_when_it_is_on(setting):
    """The first calculation warns, and a later one or a branch's doesn't."""
    simulation = one_person_simulation()
    setattr(simulation, setting, True)

    with recorded_deprecations() as deprecations:
        simulation.calculate("salary", "2017-01")
        simulation.calculate("income_tax", "2017-01")
        simulation.get_branch("copy").calculate("income_tax", "2017-02")

    assert_warns_once(
        deprecations, f"policyengine_core.Simulation.{setting}", NO_REPLACEMENT
    )


def test_a_macro_cache_setting_turned_on_after_the_other_warns():
    simulation = one_person_simulation()
    simulation.macro_cache_read = True
    with recorded_deprecations():
        simulation.calculate("income_tax", "2017-01")

    simulation.macro_cache_write = True
    with recorded_deprecations() as deprecations:
        simulation.calculate("income_tax", "2017-02")

    assert_warns_once(
        deprecations, "policyengine_core.Simulation.macro_cache_write", NO_REPLACEMENT
    )


def test_a_macro_cache_warning_raised_as_an_error_is_raised_again():
    """Until it has been given once, each calculation gives it."""
    simulation = one_person_simulation()
    simulation.macro_cache_read = True

    with warnings.catch_warnings():
        warnings.simplefilter("error", CoreDeprecationWarning)
        for _ in range(2):
            with pytest.raises(CoreDeprecationWarning, match="macro_cache_read"):
                simulation.calculate("income_tax", "2017-01")


def as_a_function_of_a_country_package(function) -> Any:
    """Return ``function`` as if a country package's module had defined it."""
    return types.FunctionType(
        function.__code__.replace(co_filename="country_package.py"),
        {"__name__": "country_package"},
        closure=function.__closure__,
    )


def test_a_macro_cache_warning_points_past_a_country_package(monkeypatch):
    """As policyengine-us's and -uk's functions around core's calculations do.

    Both override ``calculate``, and policyengine-us puts a function of its own
    in place of core's ``_calculate`` too.
    """
    calculate_in_core: Any = Simulation.calculate
    calculate_once_in_core: Any = Simulation._calculate

    def calculate(self, *args, **kwargs):
        return calculate_in_core(self, *args, **kwargs)

    def _calculate(self, *args, **kwargs):
        return calculate_once_in_core(self, *args, **kwargs)

    for function in (calculate, _calculate):
        monkeypatch.setattr(
            Simulation, function.__name__, as_a_function_of_a_country_package(function)
        )
    simulation = one_person_simulation()
    simulation.macro_cache_read = True

    with recorded_deprecations() as deprecations:
        simulation.calculate("income_tax", "2017-01")

    assert_warns_once(
        deprecations, "policyengine_core.Simulation.macro_cache_read", NO_REPLACEMENT
    )


def test_a_macro_cache_setting_of_a_subclass_warns_for_each_simulation():
    """A country package can set it on its class, and skip core's __init__."""

    class CachedSimulation(Simulation):
        macro_cache_read = True

    system = CountryTaxBenefitSystem()
    simulations = [
        CachedSimulation(tax_benefit_system=system, situation=single) for _ in range(2)
    ]

    for simulation in simulations:
        with recorded_deprecations() as deprecations:
            simulation.calculate("income_tax", "2017-01")
        assert_warns_once(
            deprecations,
            "policyengine_core.Simulation.macro_cache_read",
            NO_REPLACEMENT,
        )


def test_a_variable_that_declares_its_parameter_dependencies_warns():
    """Only the macro cache reads the attribute."""

    class cached_amount(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "An amount that lists the parameters it reads"
        exhaustive_parameter_dependencies = "taxes.income_tax_rate"

    system = CountryTaxBenefitSystem()
    with recorded_deprecations() as deprecations:
        variable = system.add_variable(cached_amount)

    assert variable.exhaustive_parameter_dependencies == ["taxes.income_tax_rate"]
    assert_warns_once(
        deprecations,
        "policyengine_core.Variable.exhaustive_parameter_dependencies",
        NO_REPLACEMENT,
    )


def test_a_reform_variable_that_inherits_its_dependencies_does_not_warn():
    """The variable it updates warned already, where the package declares it."""

    class cached_amount(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "An amount that lists the parameters it reads"
        exhaustive_parameter_dependencies = ["taxes.income_tax_rate"]

    class relabelled(Variable):
        label = "The same amount, with another label"

    relabelled.__name__ = "cached_amount"
    system = CountryTaxBenefitSystem()
    with recorded_deprecations():
        system.add_variable(cached_amount)
    with recorded_deprecations() as deprecations:
        variable = system.update_variable(relabelled)

    assert variable.exhaustive_parameter_dependencies == ["taxes.income_tax_rate"]
    assert [str(warning.message) for warning in deprecations] == []


def test_dumping_and_restoring_a_simulation_each_warn(tmp_path):
    simulation = one_person_simulation()
    simulation.set_input("salary", "2017-01", np.array([1000.0]))
    folder = str(tmp_path / "dump")

    with recorded_deprecations() as from_the_dump:
        dump_simulation(simulation, folder)
    with recorded_deprecations() as from_the_restore:
        restored: Any = restore_simulation(folder, simulation.tax_benefit_system)

    assert restored.calculate("salary", "2017-01").tolist() == [1000.0]
    module = "policyengine_core.tools.simulation_dumper"
    assert_warns_once(from_the_dump, f"{module}.dump_simulation", NO_REPLACEMENT)
    assert_warns_once(from_the_restore, f"{module}.restore_simulation", NO_REPLACEMENT)


class ExampleScenario:
    """A scenario that gives its JSON form, as get_trace_tool_link reads it."""

    def to_json(self) -> dict:
        return {"persons": {"you": {}}}


def test_trace_tool_link_warns():
    """get_trace_tool_link warns, and then builds the link as before."""
    with recorded_deprecations() as deprecations:
        link = get_trace_tool_link(
            ExampleScenario(),
            ["income_tax"],
            "https://api.example.org",
            "https://trace.example.org/",
        )

    assert urlsplit(link).netloc == "trace.example.org"
    assert_warns_once(
        deprecations, "policyengine_core.tools.get_trace_tool_link", NO_REPLACEMENT
    )


def test_a_subclass_of_individual_sim_warns_only_when_built():
    """policyengine-us declares a subclass when it is imported."""
    with recorded_deprecations() as from_the_declaration:

        class CountryIndividualSim(IndividualSim):
            """A country package's IndividualSim."""

    assert [str(warning.message) for warning in from_the_declaration] == []

    with recorded_deprecations() as from_the_build:
        simulation = CountryIndividualSim(
            tax_benefit_system=CountryTaxBenefitSystem(), year=2022
        )

    assert simulation.year == 2022
    assert_warns_once(
        from_the_build,
        "policyengine_core.simulations.IndividualSim.__init__",
        "use policyengine_core.Simulation(situation=...) instead.",
    )


@pytest.mark.parametrize(
    ("function_name", "use_function", "ending"),
    [
        pytest.param(
            "bar_chart",
            lambda: charts.bar_chart(pd.Series([0.1, -0.2], index=["a", "b"])),
            PLOTTING,
            id="bar_chart",
        ),
        pytest.param(
            "cross_section_bar_chart",
            lambda: charts.cross_section_bar_chart(
                MicroSeries([0.1, -0.2]), MicroSeries([1, 2])
            ),
            PLOTTING,
            id="cross_section_bar_chart",
        ),
        pytest.param(
            "format_fig",
            lambda: charts.format_fig(go.Figure()),
            PLOTTING,
            id="format_fig",
        ),
        pytest.param(
            "display_fig",
            lambda: charts.display_fig(go.Figure()),
            PLOTTING,
            id="display_fig",
        ),
        pytest.param(
            "cardinal",
            lambda: charts.cardinal(1),
            NO_REPLACEMENT,
            id="cardinal",
        ),
    ],
)
def test_each_chart_function_warns_once(function_name, use_function, ending):
    """One call gives one warning, though core's chart functions format the figure."""
    # cross_section_bar_chart calls DataFrame.append, which pandas 2 removed.
    with (
        recorded_deprecations() as deprecations,
        contextlib.suppress(AttributeError),
    ):
        use_function()

    assert_warns_once(deprecations, f"policyengine_core.charts.{function_name}", ending)


def marginal_rate_scale() -> Any:
    """Return a scale of 0% from 0 and 10% from 100."""
    scale = taxscales.MarginalRateTaxScale()
    scale.add_bracket(0, 0)
    scale.add_bracket(100, 0.1)
    return scale


def node_of(scale) -> Any:
    """Return a parameter node at a date, as formulas read it, that holds ``scale``."""
    return {"scale": scale}


@pytest.mark.parametrize(
    ("name", "use_name"),
    [
        pytest.param(
            "LinearAverageRateTaxScale",
            lambda scale: taxscales.LinearAverageRateTaxScale(),
            id="LinearAverageRateTaxScale",
        ),
        pytest.param(
            "combine_tax_scales",
            lambda scale: taxscales.combine_tax_scales(node_of(scale)),
            id="combine_tax_scales",
        ),
        pytest.param(
            "MarginalRateTaxScale.marginal_rates",
            lambda scale: scale.marginal_rates(np.array([150])),
            id="marginal_rates",
        ),
        pytest.param(
            "MarginalRateTaxScale.rate_from_tax_base",
            lambda scale: scale.rate_from_tax_base(np.array([150])),
            id="rate_from_tax_base",
        ),
        pytest.param(
            "MarginalRateTaxScale.inverse",
            lambda scale: scale.inverse(),
            id="inverse",
        ),
        pytest.param(
            "MarginalRateTaxScale.scale_tax_scales",
            lambda scale: scale.scale_tax_scales(2),
            id="scale_tax_scales",
        ),
        pytest.param(
            "RateTaxScaleLike.multiply_rates",
            lambda scale: scale.multiply_rates(2),
            id="multiply_rates",
        ),
        pytest.param(
            "RateTaxScaleLike.threshold_from_tax_base",
            lambda scale: scale.threshold_from_tax_base(np.array([150])),
            id="threshold_from_tax_base",
        ),
    ],
)
def test_each_retired_tax_scale_name_warns(name, use_name):
    scale = marginal_rate_scale()
    with recorded_deprecations() as deprecations:
        use_name(scale)

    assert_warns_once(
        deprecations, f"policyengine_core.taxscales.{name}", NO_REPLACEMENT
    )


def test_to_average_warns_at_its_caller():
    """The scale it builds is of a retired class too, so core's own use warns."""
    scale = marginal_rate_scale()
    with recorded_deprecations() as deprecations:
        average_scale = scale.to_average()

    assert average_scale.rates == [0, 0, 0.1]
    assert_warns_once(
        [warning for warning in deprecations if warning.filename == __file__],
        "policyengine_core.taxscales.MarginalRateTaxScale.to_average",
        NO_REPLACEMENT,
    )


AVERAGE_RATE_SCALE = {
    "brackets": [
        {
            "threshold": {"2017-01-01": threshold},
            "average_rate": {"2017-01-01": rate},
        }
        for threshold, rate in ((0, 0), (100, 0.1))
    ]
}


def test_a_scale_with_average_rates_warns_once_when_it_is_built():
    """One scale gives one warning, however many of its brackets have the key."""
    with recorded_deprecations() as deprecations:
        ParameterScale("scale", AVERAGE_RATE_SCALE, "")

    assert_warns_once(
        deprecations, "The key `average_rate` in a parameter file", NO_REPLACEMENT
    )


def test_a_deprecated_function_that_calls_core_is_no_caller():
    """The decorator's own function runs between it and its caller.

    ``IndividualSim``'s constructor is one, and can build a system.
    """
    build = deprecated("Old.", category=DeprecationWarning)(
        functools.partial(ParameterScale, "scale", AVERAGE_RATE_SCALE, "")
    )
    with recorded_deprecations() as deprecations:
        build()

    assert_warns_once(
        deprecations, "The key `average_rate` in a parameter file", NO_REPLACEMENT
    )


def test_code_without_a_module_name_is_warned_too():
    """As code that ``exec`` runs with an empty dictionary of names is."""
    code = compile("build()", "without_a_name.py", "exec")
    names = {
        "build": functools.partial(ParameterScale, "scale", AVERAGE_RATE_SCALE, "")
    }
    with recorded_deprecations() as deprecations:
        types.FunctionType(code, names)()

    assert [warning.filename for warning in deprecations] == ["without_a_name.py"]


def test_a_parameter_folder_with_average_rates_warns_at_the_code_that_loads_it(
    tmp_path,
):
    """Core reads the file, so the warning points at core's caller."""
    (tmp_path / "scale.yaml").write_text(
        "brackets:\n"
        "  - threshold:\n"
        "      2017-01-01: 0\n"
        "    average_rate:\n"
        "      2017-01-01: 0.1\n",
        encoding="utf-8",
    )
    with recorded_deprecations() as deprecations:
        parameters = ParameterNode("", directory_path=str(tmp_path))

    assert "scale" in parameters.children
    assert_warns_once(
        deprecations, "The key `average_rate` in a parameter file", NO_REPLACEMENT
    )


def test_make_simulation_warns():
    # It then fails, as its module's docstring says.
    with (
        recorded_deprecations() as deprecations,
        contextlib.suppress(AttributeError),
    ):
        make_simulation(CountryTaxBenefitSystem(), 4, 2)

    assert_warns_once(
        deprecations,
        "policyengine_core.scripts.simulation_generator.make_simulation",
        NO_REPLACEMENT,
    )


def test_importing_the_extension_template_warns(monkeypatch):
    """Nothing in core's package imports it, so only an outside use warns."""
    monkeypatch.delitem(
        sys.modules, "policyengine_core.extension_template", raising=False
    )
    with recorded_deprecations() as deprecations:
        import policyengine_core.extension_template

    assert policyengine_core.extension_template.__doc__
    assert_warns_once(
        deprecations, "policyengine_core.extension_template", NO_REPLACEMENT
    )


def test_loading_the_extension_template_points_at_the_caller(monkeypatch):
    """load_extension imports it through importlib, in core's own function."""
    monkeypatch.delitem(
        sys.modules, "policyengine_core.extension_template", raising=False
    )
    system = CountryTaxBenefitSystem()
    with recorded_deprecations() as deprecations:
        system.load_extension("policyengine_core.extension_template")

    assert_warns_once(
        deprecations, "policyengine_core.extension_template", NO_REPLACEMENT
    )
