import os
from typing import List

import numpy as np
import pytest
from pathlib import Path

from policyengine_core.entities import Entity
from policyengine_core.errors import VariableNotFoundError
from policyengine_core.periods import ETERNITY
from policyengine_core.populations import Population
from policyengine_core.tools.test_runner import (
    YamlFile,
    YamlItem,
    _get_tax_benefit_system,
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


@pytest.mark.parametrize(
    ("salary", "expected", "margins", "passes"),
    [
        (16777216, 16777217, "absolute_error_margin: 0", False),
        (16777216, 16777217.0, "relative_error_margin: 0", False),
        (1000, 1000.001005, "", False),
        (1000, 1000.000995, "", True),
        (1000, 1000.001005, "relative_error_margin: 1.0e-6", False),
        (8.91, 8.91, "absolute_error_margin: 0", True),
        (8.91, 8.91, "relative_error_margin: 0", True),
        (
            8.91,
            8.91,
            "absolute_error_margin: 1.0e-8\nrelative_error_margin: 0",
            False,
        ),
        (
            8.91,
            8.91,
            "absolute_error_margin: 0\nrelative_error_margin: 1.0e-9",
            False,
        ),
    ],
)
def test_yaml_float32_comparison_precision(
    tmp_path, request, isolated_tax_benefit_system, salary, expected, margins, passes
):
    yaml_path = tmp_path / "salary.yaml"
    yaml_path.write_text(
        f"period: 2017-01\ninput: {{salary: {salary}}}\n"
        f"output: {{salary: {expected}}}\n{margins}\n",
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=isolated_tax_benefit_system,
        options={},
    )
    (item,) = yaml_file.collect()
    if passes:
        item.runtest()
    else:
        with pytest.raises(AssertionError, match="salary@2017-01:"):
            item.runtest()


@pytest.mark.parametrize("margin", ["absolute_error_margin", "relative_error_margin"])
@pytest.mark.parametrize(
    "actual, expected",
    [("true", "false"), ("false", "true"), ("true", "true"), ("false", "false")],
)
def test_yaml_runner_boolean_assertions_ignore_numeric_margins(
    request, tmp_path, isolated_tax_benefit_system, margin, actual, expected
):
    yaml_path = tmp_path / "boolean_margin.yaml"
    yaml_path.write_text(
        f"""
period: 2017-01
reforms: policyengine_core.country_template.reforms.add_dynamic_variable.add_dynamic_variable
{margin}: 1
input:
  salary: 100
  goes_to_school: {actual}
output:
  salary: 101
  goes_to_school: {expected}
""",
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=isolated_tax_benefit_system,
        options={},
    )
    (item,) = yaml_file.collect()
    if actual == expected:
        item.runtest()
    else:
        with pytest.raises(AssertionError, match="goes_to_school@2017-01:"):
            item.runtest()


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
    "inputs, outputs, matches",
    [
        ("{postal_code: '00001'}", "{postal_code: '1'}", False),
        ("{postal_code: '00001'}", "{postal_code: '00001'}", True),
        ("{postal_code: 'ABC12'}", "{postal_code: 'ABC12'}", True),
        ("{postal_code: 'def'}", "{postal_code: 'def'}", True),
        (
            "{person_household_role: [parent, child]}",
            "{person_household_role: [parent, child]}",
            True,
        ),
        (
            "{person_household_role: [parent, child]}",
            "{person_household_role: [parent, visitor]}",
            False,
        ),
        ("{salary: 6}", "{salary: '2*3'}", True),
    ],
)
def test_yaml_runner_text_comparison(
    tmp_path, request, tax_benefit_system, inputs, outputs, matches
):
    yaml_path = tmp_path / "text.yaml"
    yaml_path.write_text(
        f"period: 2017-01\ninput: {inputs}\noutput: {outputs}\n",
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=tax_benefit_system,
        options={},
    )
    (item,) = yaml_file.collect()

    if matches:
        item.runtest()
    else:
        with pytest.raises(AssertionError, match="Arrays are not equal"):
            item.runtest()


def clean_performance_files(paths: List[str]):
    for path in paths:
        if os.path.isfile(path):
            os.remove(path)
