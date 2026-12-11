import os
from typing import List

import numpy as np
import pytest
from pathlib import Path

from policyengine_core.country_template.entities import Person
from policyengine_core.entities import Entity
from policyengine_core.errors import VariableNotFoundError
from policyengine_core.periods import ETERNITY, MONTH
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


class salary_as_masked_array(Variable):
    label = "Salary as a masked array"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period):
        salary = person("salary", period)
        return np.ma.masked_array(salary, mask=salary == 20)


@pytest.mark.parametrize(
    "inputs, outputs, margins, expected_error",
    [
        pytest.param(
            "{salary: [10, 20]}",
            "{salary_as_masked_array: [10, 21]}",
            "",
            "salary_as_masked_array@2017-01:",
            id="masked-array-mismatch",
        ),
        pytest.param(
            "{persons: {A: {salary: 20}}, households: {H: {parents: [A]}}}",
            "{persons: {A: {salary_as_masked_array: 20}}}",
            "",
            None,
            id="named-masked-value-matches-underlying-data",
        ),
        pytest.param(
            "{salary: 9007199254740992}",
            "{salary: 9007199254740993}",
            "absolute_error_margin: 0",
            "salary@2017-01:",
            id="whole-number-above-float64-integer-range",
        ),
        pytest.param(
            "{salary: 9007199254740992}",
            "{salary: 9007199254740993}",
            "absolute_error_margin: 0.5",
            "salary@2017-01:",
            id="whole-number-difference-exceeds-positive-margin",
        ),
        pytest.param(
            "{salary: [9007199254740992, 0.5]}",
            "{salary: [9007199254740993, 0.5]}",
            "absolute_error_margin: 0",
            "salary@2017-01:",
            id="mixed-list-preserves-large-integer",
        ),
        pytest.param(
            "{salary: 0}",
            "{salary: 9007199254740993}",
            "relative_error_margin: 1.0",
            None,
            id="large-integer-difference-equals-relative-threshold",
        ),
        pytest.param(
            "{salary: 0.99999994}",
            "{salary: 9007199254740993}",
            "relative_error_margin: 0.9999999999999999",
            "salary@2017-01:",
            id="fractional-actual-against-large-integer",
        ),
        pytest.param(
            "{salary: 25000}",
            "{salary: 25000.00099}",
            "",
            None,
            id="fractional-literal-within-default-margin",
        ),
        pytest.param(
            "{salary: 8.91}",
            "{salary: 8.91}",
            "absolute_error_margin: 0",
            None,
            id="fractional-literal-matches-float32-encoding",
        ),
        pytest.param(
            "{salary: [6, 6], person_id: [6, 6]}",
            "{salary: '2*3', person_id: 6}",
            "absolute_error_margin: 0",
            None,
            id="numeric-scalar-expectations-broadcast",
        ),
        pytest.param(
            "{salary: [6, 6]}",
            "{salary: [6]}",
            "",
            "salary@2017-01:",
            id="singleton-list-does-not-broadcast",
        ),
        pytest.param(
            "{goes_to_school: [true, false]}",
            "{goes_to_school: [true, true]}",
            "absolute_error_margin: 1",
            "goes_to_school@2017-01:",
            id="boolean-vector-mismatch-with-margin",
        ),
        pytest.param(
            "{persons: {A: {goes_to_school: true}}, households: {H: {parents: [A]}}}",
            "{persons: {A: {goes_to_school: {2017-01: false}}}}",
            "absolute_error_margin: 1",
            "goes_to_school@2017-01:",
            id="named-boolean-mismatch-in-period-map",
        ),
        pytest.param(
            "{goes_to_school: true}",
            "{goes_to_school: ['1']}",
            "absolute_error_margin: 0",
            None,
            id="quoted-boolean-list",
        ),
        pytest.param(
            "{goes_to_school: false}",
            "{goes_to_school: ['1']}",
            "absolute_error_margin: 1",
            "goes_to_school@2017-01:",
            id="quoted-boolean-list-mismatch-with-margin",
        ),
        pytest.param(
            "{goes_to_school: [false, false]}",
            "{goes_to_school: '0'}",
            "absolute_error_margin: 0",
            None,
            id="quoted-boolean-scalar-broadcasts",
        ),
        pytest.param(
            "{goes_to_school: [true, false]}",
            "{goes_to_school: [1, 0]}",
            "absolute_error_margin: 0",
            None,
            id="unquoted-boolean-codes",
        ),
        pytest.param(
            "{goes_to_school: true}",
            "{goes_to_school: []}",
            "",
            "goes_to_school@2017-01:",
            id="empty-list-does-not-match-one-boolean",
        ),
        pytest.param("{salary: []}", "{salary: []}", "", None, id="empty-list-matches"),
        pytest.param(
            "{postal_code: ABC12}",
            "{postal_code: !!binary QUJDMTI=}",
            "",
            None,
            id="matching-utf8-byte-expectation",
        ),
        pytest.param(
            "{postal_code: [!!binary /w==]}",
            "{postal_code: !!binary /w==}",
            "",
            None,
            id="matching-non-utf8-byte-expectation",
        ),
        pytest.param(
            "{postal_code: [abc, def]}",
            "{postal_code: [!!binary YWJj, !!binary ZGVm]}",
            "",
            None,
            id="matching-nonnumeric-byte-vector",
        ),
        pytest.param(
            "{postal_code: [!!binary /w==]}",
            "{postal_code: 'ÿ'}",
            "",
            "postal_code@2017-01:",
            id="non-utf8-bytes-do-not-match-text",
        ),
        pytest.param(
            "{postal_code: ['00001', ABC12]}",
            "{postal_code: ['00001', ABC12]}",
            "",
            None,
            id="fixed-width-text-vector",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: !!binary MTIz}}, "
            "households: {H: {parents: [A]}}}",
            "{person_household_role: '123', "
            "persons: {A: {person_household_role: '123'}}}",
            "",
            None,
            id="object-bytes-match-text-in-both-output-scopes",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: !!binary YWJj}}, "
            "households: {H: {parents: [A]}}}",
            "{person_household_role: 'abc', "
            "persons: {A: {person_household_role: 'abc'}}}",
            "",
            None,
            id="nonnumeric-object-bytes-match-text-in-both-output-scopes",
        ),
        pytest.param(
            "{person_household_role: [1.0]}",
            "{person_household_role: 1.0005}",
            "",
            None,
            id="object-numeric-value-keeps-tolerance",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: true}}, "
            "households: {H: {parents: [A]}}}",
            "{person_household_role: 1.0005, "
            "persons: {A: {person_household_role: 1.0005}}}",
            "",
            None,
            id="named-object-boolean-keeps-whole-array-tolerance",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: !!binary /wA=}}, "
            "households: {H: {parents: [A]}}}",
            "{person_household_role: !!binary /wA=, "
            "persons: {A: {person_household_role: !!binary /wA=}}}",
            "",
            None,
            id="named-object-bytes-keep-trailing-nul",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: !!binary /wA=}}, "
            "households: {H: {parents: [A]}}}",
            "{persons: {A: {person_household_role: !!binary /w==}}}",
            "",
            "person_household_role@2017-01:",
            id="named-object-bytes-reject-missing-trailing-nul",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '00501'}, "
            "B: {person_household_role: 2}}, "
            "households: {H: {parents: [A, B]}}}",
            "{person_household_role: ['501', 2], "
            "persons: {A: {person_household_role: '501'}}}",
            "",
            None,
            id="named-object-cell-keeps-mixed-array-comparison",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '00501'}, "
            "B: {person_household_role: 2}}, "
            "households: {H: {parents: [A, B]}}}",
            "{person_household_role: ['00501', 2], "
            "persons: {A: {person_household_role: '00501'}}}",
            "",
            None,
            id="named-mixed-object-leading-zero-expectation-is-data",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '2*3'}, "
            "B: {person_household_role: 2}}, "
            "households: {H: {parents: [A, B]}}}",
            "{persons: {A: {person_household_role: '2*3'}}}",
            "",
            None,
            id="named-mixed-object-expression-like-expectation-is-data",
        ),
        pytest.param(
            '{persons: {A: {person_household_role: "2*3"}, B: {person_household_role: 2}}, households: {H: {parents: [A, B]}}}',
            '{persons: {A: {person_household_role: "2*3\\0"}}}',
            "",
            "person_household_role@2017-01:",
            id="named-mixed-object-rejects-different-trailing-nul",
        ),
        pytest.param(
            '{persons: {A: {person_household_role: "2*3\\0"}, B: {person_household_role: 2}}, households: {H: {parents: [A, B]}}}',
            '{persons: {A: {person_household_role: "2*3\\0"}}}',
            "",
            None,
            id="named-mixed-object-preserves-equal-trailing-nul",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: [first, second]}}, "
            "households: {H: {parents: [A]}}}",
            "{persons: {A: {person_household_role: [first, second]}}}",
            "",
            None,
            id="named-object-array-matches-list",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: [first, second]}}, "
            "households: {H: {parents: [A]}}}",
            "{persons: {A: {person_household_role: [first]}}}",
            "",
            r"person_household_role@2017-01: expected shape \(1,\) "
            r"does not match actual shape \(2,\)",
            id="named-object-array-rejects-wrong-list-length",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: [first, second]}}, "
            "households: {H: {parents: [A]}}}",
            "{person_household_role: [first, second]}",
            "",
            r"person_household_role@2017-01: expected shape \(2,\) "
            r"does not match actual shape \(1,\)",
            id="whole-object-array-keeps-outer-shape",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '00501'}, "
            "B: {person_household_role: 2}}, "
            "households: {H: {parents: [A, B]}}}",
            "{persons: {B: {person_household_role: "
            "{2017-01: 2.0005, 2017-02: [2.0005]}}}}",
            "absolute_error_margin: 0.001",
            None,
            id="named-mixed-object-number-keeps-scalar-and-list-margins",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '00501'}}, "
            "households: {H: {parents: [A]}}}",
            "{person_household_role: '00501', "
            "persons: {A: {person_household_role: ['00501']}}}",
            "",
            None,
            id="named-object-text-matches-singleton-list-literally",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '00501'}}, "
            "households: {H: {parents: [A]}}}",
            "{persons: {A: {person_household_role: '501'}}}",
            "",
            "person_household_role@2017-01:",
            id="named-object-text-rejects-different-leading-zeros",
        ),
        pytest.param(
            "{persons: {A: {person_household_role: '00501'}}, "
            "households: {H: {parents: [A]}}}",
            "{persons: {A: {person_household_role: []}}}",
            "",
            "person_household_role@2017-01: expected shape",
            id="named-object-text-rejects-empty-list",
        ),
        pytest.param(
            "{person_household_role: ['00501']}",
            "{person_household_role: '00501'}",
            "",
            None,
            id="object-text-preserves-leading-zeros",
        ),
        pytest.param(
            "{person_household_role: ['00501']}",
            "{person_household_role: '501'}",
            "",
            "person_household_role@2017-01:",
            id="object-text-rejects-different-leading-zeros",
        ),
        pytest.param(
            "{birth: [1980-02-15, 1980-02-15]}",
            "{birth: 1980-02-15}",
            "",
            None,
            id="date-scalar-expectation-broadcasts",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: 99}}}",
            "{households: {H: {housing_occupancy_status: unknown}}}",
            "",
            "housing_occupancy_status@2017-01: invalid enum code",
            id="invalid-enum-code-cannot-match-unknown",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: tenant}}}",
            "{households: {H: {housing_occupancy_status: [tenant, tenant]}}}",
            "",
            "housing_occupancy_status@2017-01: expected shape",
            id="duplicate-names-cannot-match-one-entity",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: tenant}}}",
            "{households: {H: {housing_occupancy_status: 2}}}",
            "relative_error_margin: 1",
            "housing_occupancy_status@2017-01:",
            id="named-enum-code-ignores-relative-margin",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: tenant}}}",
            "{households: {H: {housing_occupancy_status: '1'}}}",
            "",
            "housing_occupancy_status@2017-01:",
            id="named-enum-quoted-code-is-a-member-name",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: tenant}}}",
            "{households: {H: {housing_occupancy_status: ['1']}}}",
            "",
            "housing_occupancy_status@2017-01:",
            id="named-enum-quoted-code-in-list-is-a-member-name",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: tenant}}}",
            "{households: {H: {housing_occupancy_status: '2 - 1'}}}",
            "",
            "housing_occupancy_status@2017-01:",
            id="named-enum-does-not-evaluate-expressions",
        ),
        pytest.param(
            "{persons: {A: {}}, "
            "households: {H: {parents: [A], housing_occupancy_status: tenant}}}",
            "{households: {H: {housing_occupancy_status: true}}}",
            "",
            "housing_occupancy_status@2017-01:",
            id="named-enum-does-not-treat-boolean-as-code",
        ),
        pytest.param(
            "{persons: {A: {}, B: {}}, households: "
            "{H0: {parents: [A], housing_occupancy_status: owner}, "
            "H1: {parents: [B], housing_occupancy_status: "
            "{2017-01: tenant, 2017-02: tenant}}}}",
            "{households: {H0: {housing_occupancy_status: owner}, "
            "H1: {housing_occupancy_status: {2017-01: tenant, 2017-02: [1]}}}}",
            "",
            None,
            id="named-enum-at-second-index-in-period-map",
        ),
    ],
)
def test_yaml_runner_comparison_types_and_shapes(
    request,
    tmp_path,
    isolated_tax_benefit_system,
    inputs,
    outputs,
    margins,
    expected_error,
):
    isolated_tax_benefit_system.add_variable(salary_as_masked_array)
    yaml_path = tmp_path / "comparison.yaml"
    yaml_path.write_text(
        "period: 2017-01\n"
        "reforms: policyengine_core.country_template.reforms."
        "add_dynamic_variable.add_dynamic_variable\n"
        f"input: {inputs}\noutput: {outputs}\n{margins}\n",
        encoding="utf-8",
    )
    yaml_file = YamlFile.from_parent(
        request.session,
        path=yaml_path,
        tax_benefit_system=isolated_tax_benefit_system,
        options={},
    )
    (item,) = yaml_file.collect()
    if expected_error is None:
        item.runtest()
    else:
        with pytest.raises(AssertionError, match=expected_error):
            item.runtest()


def clean_performance_files(paths: List[str]):
    for path in paths:
        if os.path.isfile(path):
            os.remove(path)
