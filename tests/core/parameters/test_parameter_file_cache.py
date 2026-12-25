"""Repeated system builds reuse parsed YAML and own their parameter data."""

import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import Parameter, config, helpers
from policyengine_core.parameters.helpers import _load_yaml_file


def _histories(system):
    return {
        node.name: [(entry.instant_str, entry.value) for entry in node.values_list]
        for node in system.parameters.get_descendants()
        if isinstance(node, Parameter)
    }


def test_template_parses_each_parameter_file_once(tmp_path, monkeypatch):
    # Use fresh paths even if another test has already built the template.
    root = shutil.copytree(CountryTaxBenefitSystem.parameters_dir, tmp_path / "params")
    monkeypatch.setattr(CountryTaxBenefitSystem, "parameters_dir", root)
    with patch.object(config.yaml, "load", wraps=config.yaml.load) as load:
        first = CountryTaxBenefitSystem()
        second = CountryTaxBenefitSystem()

    parsed = Counter(
        call.args[0].name
        for call in load.call_args_list
        if call.kwargs.get("Loader") is config.Loader
    )
    assert parsed == Counter(str(path) for path in root.rglob("*.yaml"))
    assert _histories(first) == _histories(second)


def _amount(system: CountryTaxBenefitSystem) -> Parameter:
    assert system.parameters is not None
    amount = system.parameters.children["amount"]
    assert isinstance(amount, Parameter)
    return amount


def test_changed_file_with_same_size_and_timestamp(tmp_path, monkeypatch):
    path = tmp_path / "amount.yaml"
    path.write_text("values: {2020-01-01: 100}\n")
    original = path.stat()
    monkeypatch.setattr(CountryTaxBenefitSystem, "parameters_dir", tmp_path)
    first = CountryTaxBenefitSystem()
    path.write_text("values: {2020-01-01: 200}\n")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    second = CountryTaxBenefitSystem()

    assert _amount(first)("2020-01-01") == 100
    assert _amount(second)("2020-01-01") == 200


def test_nested_metadata_is_private_on_first_load_and_reuse(tmp_path, monkeypatch):
    (tmp_path / "amount.yaml").write_text(
        "metadata: {reference: [{title: Original}]}\nvalues: {2020-01-01: 100}\n"
    )
    monkeypatch.setattr(CountryTaxBenefitSystem, "parameters_dir", tmp_path)
    first = CountryTaxBenefitSystem()
    _amount(first).metadata["reference"].append({"title": "Added"})
    second = CountryTaxBenefitSystem()
    references = _amount(second).metadata["reference"]
    assert references == [{"title": "Original"}]
    references[0]["title"] = "Edited"
    third = CountryTaxBenefitSystem()
    assert _amount(third).metadata["reference"] == [{"title": "Original"}]
    assert _amount(first).metadata["reference"][0]["title"] == "Original"


def test_invalid_yaml_is_parsed_and_reported_each_time(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("values: [")
    errors = []
    with patch.object(config.yaml, "load", wraps=config.yaml.load) as load:
        for _ in range(2):
            with pytest.raises(ParameterParsingError, match="Invalid YAML") as error:
                _load_yaml_file(str(path))
            errors.append(str(error.value))
    assert load.call_count == 2
    assert errors[0] == errors[1]
    assert str(path) in errors[0]


def test_concurrent_loads_parse_once_and_return_private_lists(tmp_path):
    path = tmp_path / "amount.yaml"
    path.write_text("amounts: [1, 2]")
    with (
        patch.object(config.yaml, "load", wraps=config.yaml.load) as load,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        results = list(pool.map(_load_yaml_file, [str(path)] * 4))
    assert load.call_count == 1
    assert len({id(result["amounts"]) for result in results}) == 4


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_forked_child_gets_an_unlocked_parameter_cache():
    state = helpers._parameter_file_state
    with state.lock:
        pid = os.fork()
        if pid == 0:
            os._exit(int(state.lock.locked()))
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
