import os
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from policyengine_core.country_template.entities import Person
from policyengine_core.entities import Entity
from policyengine_core.enums import Enum
from policyengine_core.errors import VariableNotFoundError
from policyengine_core.periods import ETERNITY, MONTH
from policyengine_core.populations import Population
from policyengine_core.tools.test_runner import (
    YamlFile,
    YamlItem,
    _get_tax_benefit_system,
    assert_near,
)
from policyengine_core.variables import Variable


class TaxBenefitSystem:
    def __init__(self):
        salary = TestVariable()
        salary.name = "salary"
        self.variables = {"salary": salary}
        self.person_entity = Entity("person", "persons", None, "")
        self.person_entity.set_tax_benefit_system(self)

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
    with pytest.raises(VariableNotFoundError) as excinfo:
        test_item = make_yaml_item(request.session, test)
        test_item.check_output()
    assert excinfo.value.variable_name == "unknown_variable"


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
        assert os.path.isfile(path)

    clean_performance_files(paths)


def test_performance_tables_option_output(request):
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
        assert os.path.isfile(path)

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
    malicious_yaml_file.tax_benefit_system = TaxBenefitSystem()

    with pytest.raises(ValueError):
        list(malicious_yaml_file.collect())

    assert calls == []


def test_yaml_runner_wraps_composer_errors(tmp_path):
    yaml_path = tmp_path / "invalid-anchor.yaml"
    yaml_path.write_text("value: *missing_anchor\n", encoding="utf-8")

    invalid_yaml_file = object.__new__(YamlFile)
    invalid_yaml_file.path = yaml_path
    invalid_yaml_file.options = {}
    invalid_yaml_file.tax_benefit_system = TaxBenefitSystem()

    with pytest.raises(ValueError, match="not a valid YAML file"):
        list(invalid_yaml_file.collect())


def test_yaml_runner_rejects_scalar_roots(tmp_path):
    yaml_path = tmp_path / "scalar.yaml"
    yaml_path.write_text("foo\n", encoding="utf-8")

    scalar_yaml_file = object.__new__(YamlFile)
    scalar_yaml_file.path = yaml_path
    scalar_yaml_file.options = {}
    scalar_yaml_file.tax_benefit_system = TaxBenefitSystem()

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
    invalid_yaml_file.tax_benefit_system = TaxBenefitSystem()

    with pytest.raises(ValueError, match="'keywords' must be a list"):
        list(invalid_yaml_file.collect())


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
    ("case", "expectation"),
    [
        pytest.param(
            "input: {salary: 123}\noutput: {salary: []}",
            pytest.raises(AssertionError, match=r"expected shape \(0,\), got \(1,\)"),
            id="empty-list",
        ),
        pytest.param(
            "input: {salary: []}\noutput: {salary: []}",
            pytest.raises(AssertionError, match="salary@2017-01: no actual values"),
            id="empty-result",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {}",
            pytest.raises(ValueError, match="Missing key 'output'"),
            id="empty-root",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: [123, 123]}",
            pytest.raises(AssertionError, match="expected shape"),
            id="list-too-long",
        ),
        pytest.param(
            "input: {salary: [123, 123]}\noutput: {salary: [123]}",
            pytest.raises(AssertionError, match="expected shape"),
            id="list-too-short",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {salary: {}}",
            pytest.raises(ValueError, match="non-empty mapping"),
            id="empty-period-mapping",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {person: {}}",
            pytest.raises(ValueError, match="non-empty mapping"),
            id="empty-singular-entity",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {persons: {}}",
            pytest.raises(ValueError, match="non-empty mapping"),
            id="empty-plural-entity",
        ),
        pytest.param(
            "input: {salary: 123}\noutput: {persons: {nobody: {}}}",
            pytest.raises(ValueError, match="non-empty mapping"),
            id="empty-named-entity",
        ),
        pytest.param(
            "input: {salary: [123, 123]}\noutput: {salary: [123, 123]}",
            nullcontext(),
            id="matching-list",
        ),
        pytest.param(
            "input: {salary: [123, 123]}\noutput: {salary: 123}",
            nullcontext(),
            id="scalar-broadcast",
        ),
        pytest.param(
            "input: {persons: {A: {salary: 123}}}\n"
            "output: {persons: {A: {salary: [123]}}}",
            nullcontext(),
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
            nullcontext(),
            id="two-ordered-people-one-household",
        ),
        pytest.param(
            "input:\n"
            "  persons: {unused_z: {salary: 123}, unused_a: {salary: 456}}\n"
            "  households: {unused_h: {parents: [unused_z, unused_a], rent: 300}}\n"
            "output: {household: {rent: [300, 300]}}",
            pytest.raises(AssertionError, match=r"expected shape \(2,\), got \(1,\)"),
            id="household-expectation-uses-person-count",
        ),
    ],
)
def test_yaml_output_assertion_shapes(
    tmp_path, request, tax_benefit_system, case, expectation
):
    path = tmp_path / "assertions.yaml"
    path.write_text(f"period: 2017-01\n{case}\n", encoding="utf-8")
    yaml_file = YamlFile.from_parent(
        request.session, path=path, tax_benefit_system=tax_benefit_system, options={}
    )

    with expectation:
        next(yaml_file.collect()).runtest()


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
    ("default_array", "expectation"),
    [
        pytest.param(
            None,
            pytest.raises(
                AssertionError,
                match=(
                    r"UnusedArrayOutput@2017-01: expected result shape \(2,\) "
                    r"for the person population, got \(2, 2\)"
                ),
            ),
            id="reject-scalar-result-before-named-selection",
        ),
        pytest.param(
            array_output_default, nullcontext(), id="preserve-one-array-per-person"
        ),
        pytest.param(
            population_sized_default, nullcontext(), id="population-dependent-width"
        ),
    ],
)
def test_yaml_named_array_output(
    tmp_path, request, isolated_tax_benefit_system, default_array, expectation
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

    with expectation:
        next(yaml_file.collect()).runtest()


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


def clean_performance_files(paths: list[str]):
    for path in paths:
        if os.path.isfile(path):
            os.remove(path)
