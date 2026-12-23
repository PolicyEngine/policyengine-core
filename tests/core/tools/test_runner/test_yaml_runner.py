import csv
import gc
import subprocess
import sys
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from policyengine_core.country_template.entities import Person
from policyengine_core.entities import Entity
from policyengine_core.enums import Enum
from policyengine_core.errors import SituationParsingError, VariableNotFoundError
from policyengine_core.periods import ETERNITY, MONTH
from policyengine_core.populations import Population
from policyengine_core.tools.test_runner import (
    YamlFile,
    YamlItem,
    _get_tax_benefit_system,
    assert_near,
)
from policyengine_core.variables import Variable

if TYPE_CHECKING:
    from policyengine_core.country_template import CountryTaxBenefitSystem
    from policyengine_core.taxbenefitsystems import (
        TaxBenefitSystem as CoreTaxBenefitSystem,
    )


class TaxBenefitSystem:
    def __init__(self):
        salary = TestVariable()
        salary.name = "salary"
        self.variables = {"salary": salary}
        self.person_entity = Entity("person", "persons", None, "")
        self.person_entity.set_tax_benefit_system(cast("CoreTaxBenefitSystem", self))

    def get_package_metadata(self):
        return {"name": "Test", "version": "Test"}

    def apply_reform(self, path):
        return Reform(self)

    def load_extension(self, extension):
        pass

    def entities_by_singular(self):
        return {}

    def entities_plural(self):
        return {}

    def instantiate_entities(self):
        return {"person": Population(self.person_entity)}

    def get_variable(self, variable_name, check_existence=True):
        return self.variables.get(variable_name)

    def clone(self):
        return TaxBenefitSystem()


class Reform(TaxBenefitSystem):
    def __init__(self, baseline):
        self.baseline = baseline


class Simulation:
    def __init__(self):
        self.populations = {"person": None}

    def get_population(self, plural=None):
        return None


# Build nodes through pytest's public `from_parent` constructor, under the
# running session, as `OpenFiscaPlugin` does. Setting pytest's private node-id
# attribute by hand broke when pytest 9.2.0 renamed it.
def make_yaml_file(pytest_session, path):
    return YamlFile.from_parent(
        pytest_session,
        path=path,
        tax_benefit_system=TaxBenefitSystem(),
        options={},
    )


def make_yaml_item(pytest_session, test):
    yaml_item = YamlItem.from_parent(
        make_yaml_file(pytest_session, Path(__file__)),
        name="",
        baseline_tax_benefit_system=TaxBenefitSystem(),
        test=test,
        options={},
    )
    yaml_item.tax_benefit_system = yaml_item.baseline_tax_benefit_system
    yaml_item.simulation = Simulation()
    return yaml_item


class TestVariable(Variable):
    default_value = 0
    definition_period = ETERNITY
    value_type = float

    def __init__(self):
        self.end = None
        self.entity = Entity("person", "persons", None, "")
        self.is_neutralized = False
        self.set_input = None
        self.dtype = np.float32


def test_variable_not_found(request):
    test = {"output": {"unknown_variable": 0}}
    test_item = make_yaml_item(request.session, test)
    with pytest.raises(VariableNotFoundError) as excinfo:
        test_item.check_output()
    assert excinfo.value.variable_name == "unknown_variable"


def write_entity_output_test(yaml_path, output):
    yaml_path.write_text(
        "name: entity output\n"
        "period: 2017-01\n"
        "input:\n"
        "  persons:\n"
        "    A: {salary: {2017-01: 123, 2017-02: 321}}\n"
        "    B: {salary: 234}\n"
        "  households:\n"
        "    H: {parents: [B], household_weight: {2017: 10}}\n"
        "    J: {parents: [A], household_weight: {2017: 20}}\n"
        f"output: {{{output}}}\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("output", "expected_error"),
    [
        pytest.param(
            "households: {H: {salary: 123}}",
            (ValueError, "defined for 'persons'"),
            id="named-household",
        ),
        pytest.param(
            "household: {salary: [123, 234]}",
            (
                ValueError,
                r"(?s)output\.household\.salary: .*defined for 'persons'",
            ),
            id="singular-household",
        ),
        pytest.param(
            "households: {H: {salary: 123}, J: {salary: 234}}",
            (ValueError, r"output\.households\.H\.salary:"),
            id="named-first-h",
        ),
        pytest.param(
            "households: {J: {salary: 234}, H: {salary: 123}}",
            (ValueError, r"output\.households\.J\.salary:"),
            id="named-first-j",
        ),
        pytest.param(
            "households: {H: {salary: [123, 123]}}",
            (ValueError, r"output\.households\.H\.salary:"),
            id="ownership-before-shape",
        ),
        pytest.param(
            "households: {H: {salary: {not-a-period: 123}}}",
            (ValueError, r"output\.households\.H\.salary:"),
            id="ownership-before-period",
        ),
        pytest.param(
            "persons: {A: &salary_assertion {salary: 123}}, "
            "households: {H: *salary_assertion}",
            (ValueError, r"output\.households\.H\.salary:"),
            id="aliased-assertion",
        ),
        pytest.param(
            "households: {H: {nonexistent_variable: 0}}",
            (VariableNotFoundError, "nonexistent_variable"),
            id="unknown-variable",
        ),
        pytest.param(
            "households: {nonexistent_id: {salary: 0}}",
            # Population.get_index delegates to list.index. Python 3.14
            # reports the failed lookup without including the missing ID.
            (
                ValueError,
                r"^(?:'nonexistent_id' is|list\.index\(x\): x) not in list$",
            ),
            id="unknown-id",
        ),
        pytest.param("persons: {A: {salary: 123}}", None, id="named-person"),
        pytest.param(
            "salary: [123, 234], "
            "households: {H: {household_income: 234}, J: {household_income: 123}}, "
            "household: {household_income: [234, 123]}, "
            "persons: {A: {salary: {2017-02: 321}, person_weight: {2017: 20}}}, "
            "person: {person_weight: {2017: [20, 10]}}",
            None,
            id="periods-and-projections",
        ),
    ],
)
def test_entity_scoped_output_checks_variable_ownership(
    request, tmp_path, tax_benefit_system, output, expected_error
):
    yaml_path = tmp_path / "entity_output.yaml"
    write_entity_output_test(yaml_path, output)
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=tax_benefit_system,
        options={},
    )
    (test_item,) = yaml_file.collect()

    if expected_error is None:
        # Each variable belongs to its entity, so the item's own comparisons
        # of the output's values decide the result, and they match.
        test_item.runtest()
    else:
        error_type, message_pattern = expected_error
        with pytest.raises(error_type, match=message_pattern):
            test_item.runtest()


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"ignore_variables": ["salary"]}, id="ignore-salary"),
        pytest.param({"only_variables": ["household_income"]}, id="only-income"),
    ],
)
def test_variable_filters_skip_ownership_check(
    request, tmp_path, tax_benefit_system, options
):
    yaml_path = tmp_path / "entity_output.yaml"
    write_entity_output_test(
        yaml_path,
        "households: {H: {salary: {not-a-period: 123}, household_income: 234}}",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=tax_benefit_system,
        options=options,
    )
    (test_item,) = yaml_file.collect()
    test_item.runtest()

    # The filter skips salary, whose output is malformed, and still checks
    # household_income.
    assert test_item.should_ignore_variable("salary")
    assert not test_item.should_ignore_variable("household_income")


@pytest.mark.parametrize(
    ("output", "performance_tables", "exit_code"),
    [
        pytest.param("households: {H: {salary: 123}}", True, 1, id="empty-trace"),
        pytest.param("households: {H: {salary: 123}}", False, 1, id="no-trace"),
        pytest.param("persons: {A: {salary: 123}}", True, 0, id="named-control"),
        pytest.param("person: {salary: [123, 234]}", True, 0, id="singular-control"),
    ],
)
def test_entity_scoped_output_with_performance_tables(
    tmp_path, output, performance_tables, exit_code
):
    yaml_path = tmp_path / "entity_output.yaml"
    write_entity_output_test(yaml_path, output)
    command = [
        sys.executable,
        "-m",
        "policyengine_core.scripts.policyengine_command",
        "test",
        "--country-package",
        "policyengine_core.country_template",
        str(yaml_path),
    ]
    if performance_tables:
        command.append("--performance-tables")
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    diagnostic = result.stdout + result.stderr
    assert result.returncode == exit_code, diagnostic
    if exit_code:
        assert "entity_output.yaml:" in diagnostic
        assert "Test 'entity output':" in diagnostic
        assert "output.households.H.salary:" in diagnostic
        assert "entity 'households'" in diagnostic
        assert "defined for 'persons'" in diagnostic
        assert "IndexError" not in diagnostic

    detail_path = tmp_path / "performance_table.csv"
    aggregate_path = tmp_path / "aggregated_performance_table.csv"
    if not performance_tables:
        assert not detail_path.exists()
        assert not aggregate_path.exists()
        return

    with detail_path.open(newline="") as detail_file:
        detail_rows = list(csv.DictReader(detail_file))
    with aggregate_path.open(newline="") as aggregate_file:
        aggregate_rows = list(csv.DictReader(aggregate_file))
    if exit_code:
        assert detail_rows == []
        assert aggregate_rows == []
    else:
        assert [row["name"] for row in detail_rows] == ["salary<2017-01, (default)>"]
        assert [(row["name"], row["branch"]) for row in aggregate_rows] == [
            ("salary", "default")
        ]
        assert aggregate_rows[0]["calculation_count"] == "1"


@pytest.mark.parametrize(
    ("inputs", "expected", "error"),
    [
        pytest.param({"salary": 123}, 123, None, id="pass"),
        pytest.param(
            {"salary": 123, "taxes.income_tax_rate": 0.2},
            456,
            AssertionError,
            id="failed-assertion",
        ),
        pytest.param({"persons": {}}, 123, SituationParsingError, id="failed-build"),
    ],
)
def test_teardown_releases_simulation(
    request: pytest.FixtureRequest,
    tax_benefit_system: "CountryTaxBenefitSystem",
    inputs: dict[str, object],
    expected: int,
    error: type[Exception] | None,
) -> None:
    item = YamlItem.from_parent(
        make_yaml_file(request.session, Path(__file__)),
        name="",
        baseline_tax_benefit_system=tax_benefit_system,
        test={
            "period": "2017-01",
            "input": inputs,
            "output": {"salary": expected},
        },
        options={},
    )
    if error is None:
        item.runtest()
    else:
        with pytest.raises(error):
            item.runtest()

    # Even a failed build can register a simulation before returning to the item.
    system = item.tax_benefit_system
    assert system is not None
    simulation = weakref.ref(system.simulation)
    item.teardown()
    gc.collect()
    assert simulation() is None
    assert item.simulation is None
    assert item.tax_benefit_system is None


def test_tax_benefit_systems_with_reform_cache():
    baseline = TaxBenefitSystem()

    ab_tax_benefit_system = _get_tax_benefit_system(baseline, "ab", [])
    ba_tax_benefit_system = _get_tax_benefit_system(baseline, "ba", [])
    assert ab_tax_benefit_system != ba_tax_benefit_system


def test_reforms_formats():
    baseline = TaxBenefitSystem()

    lonely_reform_tbs = _get_tax_benefit_system(baseline, "lonely_reform", [])
    list_lonely_reform_tbs = _get_tax_benefit_system(baseline, ["lonely_reform"], [])
    assert lonely_reform_tbs == list_lonely_reform_tbs


def test_reforms_order():
    baseline = TaxBenefitSystem()

    abba_tax_benefit_system = _get_tax_benefit_system(baseline, ["ab", "ba"], [])
    baab_tax_benefit_system = _get_tax_benefit_system(baseline, ["ba", "ab"], [])
    assert (
        abba_tax_benefit_system != baab_tax_benefit_system
    )  # keep reforms order in cache


def test_tax_benefit_systems_with_extensions_cache():
    baseline = TaxBenefitSystem()

    xy_tax_benefit_system = _get_tax_benefit_system(baseline, [], "xy")
    yx_tax_benefit_system = _get_tax_benefit_system(baseline, [], "yx")
    assert xy_tax_benefit_system != yx_tax_benefit_system


def test_extensions_formats():
    baseline = TaxBenefitSystem()

    lonely_extension_tbs = _get_tax_benefit_system(baseline, [], "lonely_extension")
    list_lonely_extension_tbs = _get_tax_benefit_system(
        baseline, [], ["lonely_extension"]
    )
    assert lonely_extension_tbs == list_lonely_extension_tbs


def test_extensions_order():
    baseline = TaxBenefitSystem()

    xy_tax_benefit_system = _get_tax_benefit_system(baseline, [], ["x", "y"])
    yx_tax_benefit_system = _get_tax_benefit_system(baseline, [], ["y", "x"])
    assert (
        xy_tax_benefit_system == yx_tax_benefit_system
    )  # extensions order is ignored in cache


def test_performance_graph_option_output(request):
    test = {
        "input": {"salary": {"2017-01": 2000}},
        "output": {"salary": {"2017-01": 2000}},
    }
    test_item = make_yaml_item(request.session, test)
    test_item.options = {"performance_graph": True}

    paths = ["./performance_graph.html"]

    clean_performance_files(paths)

    test_item.runtest()

    assert test_item.simulation.trace
    for path in paths:
        assert Path(path).is_file()

    clean_performance_files(paths)


def test_performance_tables_option_output(request, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    test = {
        "input": {"salary": {"2017-01": 2000}},
        "output": {"salary": {"2017-01": 2000}},
    }
    test_item = make_yaml_item(request.session, test)
    test_item.options = {"performance_tables": True}

    paths = ["performance_table.csv", "aggregated_performance_table.csv"]

    clean_performance_files(paths)

    test_item.runtest()

    assert test_item.simulation.trace
    for path in paths:
        assert Path(path).is_file()

    clean_performance_files(paths)


def test_yaml_runner_rejects_python_object_tags(tmp_path, monkeypatch):
    calls = []
    yaml_path = tmp_path / "malicious.yaml"
    yaml_path.write_text(
        '!!python/object/apply:os.system ["echo pwned"]\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "os.system",
        lambda command: calls.append(command) or 0,
    )

    malicious_yaml_file = object.__new__(YamlFile)
    malicious_yaml_file.path = yaml_path
    malicious_yaml_file.options = {}
    malicious_yaml_file.tax_benefit_system = cast(
        "CoreTaxBenefitSystem", TaxBenefitSystem()
    )

    with pytest.raises(ValueError, match="is not a valid YAML file"):
        list(malicious_yaml_file.collect())

    assert calls == []


def test_yaml_runner_wraps_composer_errors(tmp_path):
    yaml_path = tmp_path / "invalid-anchor.yaml"
    yaml_path.write_text("value: *missing_anchor\n", encoding="utf-8")

    invalid_yaml_file = object.__new__(YamlFile)
    invalid_yaml_file.path = yaml_path
    invalid_yaml_file.options = {}
    invalid_yaml_file.tax_benefit_system = cast(
        "CoreTaxBenefitSystem", TaxBenefitSystem()
    )

    with pytest.raises(ValueError, match="not a valid YAML file"):
        list(invalid_yaml_file.collect())


def test_yaml_runner_rejects_scalar_roots(tmp_path):
    yaml_path = tmp_path / "scalar.yaml"
    yaml_path.write_text("foo\n", encoding="utf-8")

    scalar_yaml_file = object.__new__(YamlFile)
    scalar_yaml_file.path = yaml_path
    scalar_yaml_file.options = {}
    scalar_yaml_file.tax_benefit_system = cast(
        "CoreTaxBenefitSystem", TaxBenefitSystem()
    )

    with pytest.raises(ValueError, match="list of mappings"):
        list(scalar_yaml_file.collect())


def test_yaml_runner_rejects_scalar_keywords(tmp_path):
    yaml_path = tmp_path / "invalid-keywords.yaml"
    yaml_path.write_text(
        "name: Example\nkeywords: 0\noutput: {}\n",
        encoding="utf-8",
    )

    invalid_yaml_file = object.__new__(YamlFile)
    invalid_yaml_file.path = yaml_path
    invalid_yaml_file.options = {"name_filter": "missing"}
    invalid_yaml_file.tax_benefit_system = cast(
        "CoreTaxBenefitSystem", TaxBenefitSystem()
    )

    with pytest.raises(ValueError, match="'keywords' must be a list"):
        list(invalid_yaml_file.collect())


@pytest.mark.parametrize("filter_key", ["ignore_variables", "only_variables"])
@pytest.mark.parametrize("filter_value", ["[salary]", "[]", "null"])
def test_yaml_runner_rejects_per_case_filters(
    tmp_path, request, filter_key, filter_value
):
    yaml_path = tmp_path / "per-case-filter.yaml"
    yaml_path.write_text(
        f"period: 2017-01\ninput: {{salary: 12}}\noutput: {{salary: 12}}\n"
        f"{filter_key}: {filter_value}\n",
        encoding="utf-8",
    )
    yaml_file = make_yaml_file(request.session, yaml_path)
    (test_item,) = yaml_file.collect()

    with pytest.raises(ValueError, match=rf"Unexpected keys .*{filter_key}"):
        test_item.runtest()


def test_yaml_runner_allows_yaml_merge_anchors(tmp_path, request):
    yaml_path = tmp_path / "anchors.yaml"
    yaml_path.write_text(
        """
- name: define anchor
  input:
    persons: &persons
      Alicia:
        salary: 4000
    households:
      household:
        parents: [Alicia]
  output:
    salary: 4000

- name: merge anchor
  input:
    persons:
      <<: *persons
    households:
      household:
        parents: [Alicia]
  output:
    salary: 4000
""".strip(),
        encoding="utf-8",
    )

    yaml_file = make_yaml_file(request.session, yaml_path)

    collected = list(yaml_file.collect())

    assert len(collected) == 2


@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        pytest.param(
            "input: {salary: 123}\noutput: {salary: []}",
            (AssertionError, r"expected shape \(0,\), got \(1,\)"),
            id="empty-list",
        ),
        pytest.param(
            "input: {salary: []}\noutput: {salary: []}",
            (AssertionError, "salary@2017-01: no actual values"),
            id="empty-result",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {}",
            (ValueError, "Missing key 'output'"),
            id="empty-root",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: [123, 123]}",
            (AssertionError, "expected shape"),
            id="list-too-long",
        ),
        pytest.param(
            "input: {salary: [123, 123]}\noutput: {salary: [123]}",
            (AssertionError, "expected shape"),
            id="list-too-short",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: {}}",
            (ValueError, "non-empty mapping"),
            id="empty-period-mapping",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {person: {}}",
            (ValueError, "non-empty mapping"),
            id="empty-singular-entity",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {persons: {}}",
            (ValueError, "non-empty mapping"),
            id="empty-plural-entity",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {persons: {nobody: {}}}",
            (ValueError, "non-empty mapping"),
            id="empty-named-entity",
        ),
        pytest.param(
            "input: {salary: [123, 123]}\noutput: {salary: [123, 123]}",
            None,
            id="matching-list",
        ),
        pytest.param(
            "input: {salary: [123, 123]}\noutput: {salary: 123}",
            None,
            id="scalar-broadcast",
        ),
        pytest.param(
            "input: {persons: {A: {salary: 123}}}\n"
            "output: {persons: {A: {salary: [123]}}}",
            None,
            id="named-entity-singleton-list",
        ),
        pytest.param(
            "input:\n"
            "  persons: {unused_z: {salary: 123}, unused_a: {salary: 456}}\n"
            "  households: {unused_h: {parents: [unused_z, unused_a], rent: 300}}\n"
            "output:\n"
            "  person: {salary: [123, 456]}\n"
            "  household: {rent: [300]}\n"
            "  households: {unused_h: {rent: [300]}}\n"
            "  persons: {unused_a: {salary: {2017-01: [456], 2017-02: 0}}}",
            None,
            id="two-ordered-people-one-household",
        ),
        pytest.param(
            "input:\n"
            "  persons: {unused_z: {salary: 123}, unused_a: {salary: 456}}\n"
            "  households: {unused_h: {parents: [unused_z, unused_a], rent: 300}}\n"
            "output: {household: {rent: [300, 300]}}",
            (AssertionError, r"expected shape \(2,\), got \(1,\)"),
            id="household-expectation-uses-person-count",
        ),
    ],
)
def test_yaml_output_assertion_shapes(
    tmp_path, request, tax_benefit_system, case, expected_error
):
    path = tmp_path / "assertions.yaml"
    path.write_text(f"period: 2017-01\n{case}\n", encoding="utf-8")
    yaml_file = YamlFile.from_parent(
        request.session, path=path, tax_benefit_system=tax_benefit_system, options={}
    )

    test_item = next(yaml_file.collect())
    if expected_error is None:
        # The item's own comparisons of the output's values decide the result,
        # and they match.
        test_item.runtest()
    else:
        error_type, message_pattern = expected_error
        with pytest.raises(error_type, match=message_pattern):
            test_item.runtest()


@pytest.mark.parametrize(
    ("case", "options", "exit_code", "diagnostic"),
    [
        pytest.param(
            "input: {salary: [[123, 456]]}\noutput: {salary: [[123, 456]]}",
            [],
            1,
            "salary@2017-01: expected result shape (1,) for the person population, "
            "got (1, 2)",
            id="matching-nested-salaries",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: {}}",
            [],
            1,
            "salary must be a non-empty mapping",
            id="unfiltered-empty-period-map",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: {}}",
            ["--ignore-variables", "salary"],
            0,
            "1 passed",
            id="ignored-empty-period-map",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: {}}",
            ["--only-variables", "unused_variable"],
            0,
            "1 passed",
            id="unselected-empty-period-map",
        ),
    ],
)
def test_yaml_output_cli(tmp_path, case, options, exit_code, diagnostic):
    path = tmp_path / "assertions.yaml"
    path.write_text(f"period: 2017-01\n{case}\n", encoding="utf-8")
    result = subprocess.run(
        [
            "policyengine-core",
            "test",
            str(path),
            "-c",
            "policyengine_core.country_template",
            *options,
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert diagnostic in result.stdout


def array_output_formula(person, period, _parameters):
    salary = person("salary", period)
    return np.stack((salary, salary + np.float32(1)), axis=1)


def array_output_default(count):
    return np.zeros((count, 2), dtype=np.float32)


def population_sized_default(count):
    return np.zeros((count, count), dtype=np.float32)


class UnusedArrayOutput(Variable):
    """Synthetic variable with a two-value result per person."""

    definition_period = MONTH
    entity = Person
    label = "Synthetic pair per person"
    value_type = float
    formula = array_output_formula


@pytest.mark.parametrize(
    ("default_array", "expected_error"),
    [
        pytest.param(
            None,
            (
                AssertionError,
                (
                    r"UnusedArrayOutput@2017-01: expected result shape \(2,\) "
                    r"for the person population, got \(2, 2\)"
                ),
            ),
            id="reject-scalar-result-before-named-selection",
        ),
        pytest.param(array_output_default, None, id="preserve-one-array-per-person"),
        pytest.param(population_sized_default, None, id="population-dependent-width"),
    ],
)
def test_yaml_named_array_output(
    tmp_path, request, isolated_tax_benefit_system, default_array, expected_error
):
    variable = isolated_tax_benefit_system.add_variable(UnusedArrayOutput)
    if default_array is not None:
        variable.default_array = default_array

    path = tmp_path / "named-array.yaml"
    path.write_text(
        "period: 2017-01\n"
        "input: {persons: {unused_z: {salary: 123}, unused_a: {salary: 456}}}\n"
        "output:\n"
        "  persons: {unused_a: {UnusedArrayOutput: {2017-01: [456, 457]}}}\n"
        "  UnusedArrayOutput: [[123, 124], [456, 457]]\n",
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=path,
        tax_benefit_system=isolated_tax_benefit_system,
        options={},
    )

    test_item = next(yaml_file.collect())
    if expected_error is None:
        # The item's own comparisons of the output's values decide the result,
        # and they match.
        test_item.runtest()
    else:
        error_type, message_pattern = expected_error
        with pytest.raises(error_type, match=message_pattern):
            test_item.runtest()


def test_assert_near_checks_enum_shape_before_comparing_names():
    class Status(Enum):
        ACTIVE = "Active"

    values = Status.encode(np.array(["ACTIVE", "ACTIVE"]))
    assert_near(values, "ACTIVE")
    assert_near(values, ["ACTIVE", "ACTIVE"])
    with pytest.raises(AssertionError, match=r"expected shape \(1,\), got \(2,\)"):
        assert_near(values, ["ACTIVE"])


def test_assert_near_reports_empty_actual_values():
    with pytest.raises(AssertionError, match="no actual values to compare"):
        assert_near(np.empty((1, 0)), [[]])


def test_assert_near_accepts_matching_multidimensional_arrays():
    assert_near(np.array([[123, 456]]), [[123, 456]])


def test_inline_parameter_override_applies_at_all_output_periods(
    tmp_path, request, isolated_tax_benefit_system
):
    yaml_path = tmp_path / "inline_override.yaml"
    yaml_path.write_text(
        """
period: 2017-01
input:
  birth: 1980-01-01
  general.age_of_retirement: 1
output:
  pension:
    1999-12: 1
    2000-01: 1
    2039-12: 1
    2040-01: 1
""".strip(),
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=isolated_tax_benefit_system,
        options={},
    )
    (item,) = yaml_file.collect()
    item.runtest()

    assert item.tax_benefit_system is not None
    age_of_retirement = item.tax_benefit_system.parameters.general.age_of_retirement
    output_instants = ("1999-12-01", "2000-01-01", "2039-12-01", "2040-01-01")
    assert [age_of_retirement(instant) for instant in output_instants] == [1] * 4


def clean_performance_files(paths: list[str]):
    for path in paths:
        if Path(path).is_file():
            Path(path).unlink()


def test_yaml_runner_name_filter_reads_the_file_name_as_os_path_splitext_splits_it(
    tmp_path,
):
    # Path("..yaml").stem is "." on Python 3.11 to 3.13; splitext keeps "..yaml".
    yaml_path = tmp_path / "..yaml"
    yaml_path.write_text("name: Example\noutput: {}\n", encoding="utf-8")

    yaml_file = object.__new__(YamlFile)
    yaml_file.path = yaml_path
    yaml_file.options = {"name_filter": ".."}
    yaml_file.tax_benefit_system = cast("CoreTaxBenefitSystem", TaxBenefitSystem())

    assert not yaml_file.should_ignore({"name": "Example"})
