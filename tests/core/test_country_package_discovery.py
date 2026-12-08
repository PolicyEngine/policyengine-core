import json
import pkgutil
import sys
from types import ModuleType, SimpleNamespace

import pytest

from policyengine_core import country_template
from policyengine_core.scripts import policyengine_command, run_data
from policyengine_core.tools import dependency_map


@pytest.fixture
def installed_countries(monkeypatch):
    countries = (
        ModuleType("policyengine_first"),
        ModuleType("policyengine_second"),
    )
    for country in countries:
        country.CountryTaxBenefitSystem = object
        monkeypatch.setitem(sys.modules, country.__name__, country)
    monkeypatch.setattr(
        pkgutil,
        "iter_modules",
        lambda: [
            pkgutil.ModuleInfo(None, country.__name__, True) for country in countries
        ],
    )
    return countries


def run_command(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["policyengine-core", *arguments])
    with pytest.raises(SystemExit) as command_exit:
        policyengine_command.main()
    return command_exit.value.code


@pytest.mark.parametrize("has_datasets", [True, False], ids=["installed", "fallback"])
def test_data_discovers_country_with_datasets(
    monkeypatch, capsys, installed_countries, has_datasets
):
    first, second = installed_countries
    first.Microsimulation = object
    if has_datasets:
        second.DATASETS = [SimpleNamespace(name="installed_dataset")]
    expected = (
        "installed_dataset" if has_datasets else country_template.DATASETS[0].name
    )
    monkeypatch.setattr(run_data, "dataset_summary", lambda datasets: datasets[0].name)

    assert run_command(monkeypatch, "data", "datasets", "list") is None
    assert capsys.readouterr().out.strip() == expected


@pytest.mark.parametrize(
    ("population_args", "expected_package"),
    [
        ((), "policyengine_first"),
        (("--population", "microdata"), "policyengine_second"),
        (("--population", "both"), "policyengine_second"),
    ],
    ids=["default-tests", "microdata", "both"],
)
def test_dependency_map_discovers_country_for_population(
    monkeypatch, tmp_path, installed_countries, population_args, expected_package
):
    first, second = installed_countries
    first.DATASETS = []
    second.Microsimulation = object

    def build_map(country_package_name, **kwargs):
        return {
            "model": {"package": country_package_name},
            "populations": {},
            "readers": {},
            "consumers": {},
            "tracingSeconds": 0,
        }

    monkeypatch.setattr(dependency_map, "build_dependency_map", build_map)
    output = tmp_path / "map.json"

    assert (
        run_command(
            monkeypatch, "dependency-map", *population_args, "--output", str(output)
        )
        == 0
    )
    assert json.loads(output.read_text())["model"]["package"] == expected_package
