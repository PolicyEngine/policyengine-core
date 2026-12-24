"""What ``Simulation.__init__`` builds, on each of its paths.

Written before ``__init__`` was split into smaller methods: each test reaches
one path (the tax-benefit system it picks, the inputs it loads from a
situation, populations or a dataset, the seeds it gives numpy's global
generator, the record of inputs it keeps) and checks the simulation it
leaves, the errors it raises and the functions it calls.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Simulation,
)
from policyengine_core.country_template.entities import Household
from policyengine_core.data import Dataset
from policyengine_core.data_storage.store_history import StoreHistory
from policyengine_core.periods import MONTH, period
from policyengine_core.reforms import Reform
from policyengine_core.simulations import simulation as simulation_module
from policyengine_core.simulations.simulation import _stable_hash_to_seed
from policyengine_core.tracers import FullTracer, SimpleTracer
from policyengine_core.variables import Variable

INPUT_PERIOD = "2022-01"
REFORM: Any = {"taxes.income_tax_rate": {"2022-01-01": 0.42}}
SITUATION = {
    "persons": {
        "a": {"salary": {INPUT_PERIOD: 4000.0}},
        "b": {"salary": {INPUT_PERIOD: 2500.0}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}
AXES = [[{"name": "salary", "count": 3, "min": 0, "max": 100, "period": "2022-01"}]]


def calculated(simulation: Any, variable: str, period: str) -> list[Any]:
    """Return the values ``simulation`` calculates for ``variable`` in ``period``."""
    return np.asarray(simulation.calculate(variable, period)).tolist()


def as_list(values: Any) -> list[Any]:
    """Return an array's values as a list of Python values."""
    return np.asarray(values).tolist()


def _parameters(system: Any) -> Any:
    """Return the parameter tree of ``system``."""
    return system.parameters


class _NewSystemSimulation(Simulation):
    """Builds a new system for each simulation: it has no shared instance."""

    default_tax_benefit_system_instance: Any = None


class _RecordingSystem(CountryTaxBenefitSystem):
    """Notes the reform each new system is built with."""

    reforms: list[Any] = []

    def __init__(self, reform: Any = None) -> None:
        self.reforms.append(reform)
        super().__init__(reform=reform)


class _RecordingSystemSimulation(Simulation):
    default_tax_benefit_system: Any = _RecordingSystem


class _NamedDataset(Dataset):
    name = "named_dataset"
    label = "Named dataset"
    data_format = Dataset.FLAT_FILE
    file_path = Path("named_dataset")


class _DatasetClass:
    """Stands in for a dataset class: notes how it was built."""

    def __init__(self, *, require: bool = False) -> None:
        self.require = require


def _template_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id__ETERNITY": [1, 2],
            "household_id__ETERNITY": [1, 1],
            "person_household_id__ETERNITY": [1, 1],
            "salary__2022-01": [1000.0, 2000.0],
        }
    )


@pytest.fixture
def loaded_datasets():
    """Replace ``build_from_dataset``: list the dataset each call finds."""
    loaded: list[Any] = []

    def build_from_dataset(simulation: Any) -> None:
        loaded.append(simulation.dataset)

    with patch.object(Simulation, "build_from_dataset", build_from_dataset):
        yield loaded


# ----- The tax-benefit system ----- #


def test_init_uses_the_shared_system_without_a_reform():
    simulation = Simulation(situation=SITUATION)

    assert (
        simulation.tax_benefit_system is Simulation.default_tax_benefit_system_instance
    )
    system: Any = simulation.tax_benefit_system
    assert system.simulation is simulation
    assert simulation.reform is None


def test_init_builds_a_system_for_a_reform():
    _RecordingSystem.reforms = []

    simulation = _RecordingSystemSimulation(situation=SITUATION, reform=REFORM)

    assert _RecordingSystem.reforms == [REFORM]
    assert isinstance(simulation.tax_benefit_system, _RecordingSystem)
    assert simulation.reform is REFORM
    assert (
        _parameters(simulation.tax_benefit_system).taxes.income_tax_rate("2022-01-01")
        == 0.42
    )
    assert calculated(simulation, "income_tax", INPUT_PERIOD) == [
        1680.0,
        1050.0,
    ]


def test_init_builds_a_system_when_there_is_no_shared_one():
    simulation = _NewSystemSimulation(situation=SITUATION)

    assert isinstance(simulation.tax_benefit_system, CountryTaxBenefitSystem)
    assert (
        simulation.tax_benefit_system
        is not Simulation.default_tax_benefit_system_instance
    )


def test_init_keeps_the_system_given_and_applies_the_reform_to_it():
    system = CountryTaxBenefitSystem()

    simulation = Simulation(
        tax_benefit_system=system, situation=SITUATION, reform=REFORM
    )

    assert simulation.tax_benefit_system is system
    assert _parameters(system).taxes.income_tax_rate("2022-01-01") == 0.42


# ----- The state a new simulation starts with ----- #


def test_init_sets_up_a_simulation_with_no_inputs():
    simulation = Simulation()

    assert simulation.default_input_period == "2022-01"
    assert simulation.default_calculation_period == "2022-01"
    assert simulation.branch_name == "default"
    assert simulation.dataset is None
    assert not simulation.is_over_dataset
    assert simulation.invalidated_caches == set()
    assert simulation._fast_cache == {}
    assert simulation._user_input_keys == set()
    assert isinstance(simulation._store_history, StoreHistory)
    assert simulation.debug is False
    assert simulation.trace is False
    assert type(simulation.tracer) is SimpleTracer
    assert simulation.opt_out_cache is False
    assert simulation.max_spiral_loops == 10
    assert simulation.memory_config is None
    assert simulation._data_storage_dir is None
    assert simulation._storage_dir_pid == os.getpid()
    assert simulation.branches == {}
    assert simulation.has_axes is False
    assert simulation.situation_input is None
    assert simulation.parent_branch is None
    assert simulation.input_variables == []
    assert simulation.calc == simulation.calculate
    assert simulation.df == simulation.calculate_dataframe
    assert not hasattr(simulation, "persons")
    record = simulation._current_law_source()
    assert record.owner is simulation
    assert not record.compares


def test_init_takes_periods_and_tracing_from_its_arguments():
    simulation = Simulation(
        trace=True, default_input_period="2023-02", default_calculation_period="2024"
    )

    assert simulation.default_input_period == "2023-02"
    assert simulation.default_calculation_period == "2024"
    assert simulation.trace is True
    assert type(simulation.tracer) is FullTracer


def test_a_reform_simulation_compares_with_current_law():
    simulation = Simulation(situation=SITUATION, reform=REFORM)

    record = simulation._current_law_source()
    assert record.owner is simulation
    assert record.compares
    assert record.simulation is None
    assert "baseline" not in simulation.branches


# ----- A situation ----- #


def test_init_builds_the_situation():
    simulation = Simulation(situation=SITUATION)

    assert simulation.situation_input is SITUATION
    assert simulation.has_axes is False
    assert list(simulation.persons.ids) == ["a", "b"]
    assert calculated(simulation, "salary", INPUT_PERIOD) == [4000.0, 2500.0]
    assert simulation.input_variables == ["salary"]
    assert simulation._user_input_keys == {("salary", "default", period(INPUT_PERIOD))}


def test_init_reads_a_situation_value_without_a_period_for_the_input_period():
    situation = {
        "persons": {"a": {"salary": 3000.0}},
        "households": {"h": {"parents": ["a"]}},
    }

    simulation = Simulation(situation=situation, default_input_period="2022-03")

    assert calculated(simulation, "salary", "2022-03") == [3000.0]


def test_init_builds_a_situation_with_axes():
    simulation = Simulation(situation=dict(SITUATION, axes=AXES))

    assert simulation.has_axes is True
    assert simulation.persons.count == 6
    assert calculated(simulation, "salary", INPUT_PERIOD) == [
        0.0,
        2500.0,
        50.0,
        2500.0,
        100.0,
        2500.0,
    ]


def test_init_refuses_a_situation_with_a_dataset():
    with pytest.raises(
        ValueError,
        match=(
            r"^You provided both a situation and a dataset\. "
            r"Only one input method is allowed\.$"
        ),
    ):
        Simulation(situation=SITUATION, dataset=_template_frame())


def test_init_seeds_numpys_generator_from_the_situation():
    seeds: list[int] = []
    with patch("numpy.random.seed", seeds.append):
        Simulation()
        Simulation(situation=SITUATION)
        Simulation(situation=dict(SITUATION, axes=AXES))

    assert seeds == [
        0,
        0,
        _stable_hash_to_seed(json.dumps(SITUATION, sort_keys=True)),
        0,
        # Axes are left out, so a situation seeds as it does without them.
        _stable_hash_to_seed(json.dumps(dict(SITUATION, axes={}), sort_keys=True)),
    ]
    assert seeds[2] == 524169
    assert seeds[4] == 835417


# ----- Populations ----- #


def test_init_lists_the_inputs_of_populations_given():
    source = Simulation(situation=SITUATION)

    simulation = Simulation(populations=source.populations)

    assert simulation.populations is source.populations
    assert simulation.persons is source.persons
    assert simulation._user_input_keys == set()
    assert simulation.input_variables == ["salary"]
    assert calculated(simulation, "salary", INPUT_PERIOD) == [4000.0, 2500.0]


class _MoveSalaryToHouseholds(Reform):
    def apply(self) -> None:
        household_salary = type(
            "salary",
            (Variable,),
            {
                "value_type": float,
                "entity": Household,
                "definition_period": MONTH,
                "label": "Salary",
            },
        )
        self.update_variable(household_salary)


MOVE_SALARY_TO_HOUSEHOLDS: Any = _MoveSalaryToHouseholds


def test_init_leaves_out_inputs_a_reform_moved_to_another_entity():
    simulation = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(),
        situation=SITUATION,
        reform=MOVE_SALARY_TO_HOUSEHOLDS,
    )

    assert simulation._user_input_keys == {("salary", "default", period(INPUT_PERIOD))}
    assert simulation.input_variables == []


# ----- A dataset ----- #


def test_init_loads_a_dataframe(loaded_datasets):
    frame = _template_frame()

    simulation = Simulation(dataset=frame, default_input_period="2022-02")

    assert loaded_datasets == [simulation.dataset]
    assert isinstance(simulation.dataset, Dataset)
    dataset: Any = simulation.dataset
    assert dataset.load() is frame
    assert simulation.dataset.time_period == "2022-02"
    assert simulation.is_over_dataset


def test_init_loads_a_dataset_given():
    dataset = Dataset.from_dataframe(_template_frame(), "2022")

    simulation = Simulation(dataset=dataset)

    assert simulation.dataset is dataset
    assert simulation.is_over_dataset
    assert as_list(simulation.persons.ids) == [1, 2]
    assert calculated(simulation, "salary", INPUT_PERIOD) == [1000.0, 2000.0]
    # Listed in the order the system loaded its variable files, which
    # depends on the platform.
    assert sorted(simulation.input_variables) == [
        "household_id",
        "person_household_id",
        "person_id",
        "salary",
    ]


def test_init_builds_a_dataset_class(loaded_datasets):
    dataset_class: Any = _DatasetClass

    simulation = Simulation(dataset=dataset_class)

    dataset: Any = simulation.dataset
    assert isinstance(dataset, _DatasetClass)
    assert dataset.require is True
    assert loaded_datasets == [dataset]


def test_init_finds_a_dataset_by_name(loaded_datasets):
    named = _NamedDataset()

    class NamedSimulation(Simulation):
        datasets: Any = [named]

    simulation = NamedSimulation(dataset="named_dataset")

    assert simulation.dataset is named
    assert loaded_datasets == [named]


def test_init_loads_a_dataset_file(loaded_datasets, tmp_path):
    path = tmp_path / "inputs.h5"
    path.write_bytes(b"")
    from_file = Dataset.from_dataframe(_template_frame(), "2022")

    with patch.object(Dataset, "from_file", return_value=from_file) as read:
        simulation = Simulation(dataset=str(path), default_input_period="2022-05")

    read.assert_called_once_with(str(path), "2022-05")
    assert simulation.dataset is from_file
    assert loaded_datasets == [from_file]


def test_init_keeps_a_name_it_cannot_find(loaded_datasets):
    simulation = Simulation(dataset="no_such_dataset")

    assert simulation.dataset == "no_such_dataset"
    assert loaded_datasets == ["no_such_dataset"]


def test_init_downloads_a_hugging_face_dataset(loaded_datasets, tmp_path):
    path = tmp_path / "downloaded.h5"
    path.write_bytes(b"")
    from_file = Dataset.from_dataframe(_template_frame(), "2022")

    with (
        patch.object(
            simulation_module,
            "parse_hf_url",
            return_value=("owner", "repo", "file.h5", "v1"),
        ) as parse,
        patch.object(
            simulation_module, "download_huggingface_dataset", return_value=str(path)
        ) as download,
        patch.object(Dataset, "from_file", return_value=from_file) as read,
    ):
        simulation = Simulation(dataset="hf://owner/repo/file.h5@v1")

    parse.assert_called_once_with("hf://owner/repo/file.h5@v1")
    download.assert_called_once_with(
        repo="owner/repo", repo_filename="file.h5", version="v1"
    )
    read.assert_called_once_with(str(path), "2022-01")
    assert simulation.dataset is from_file
    assert loaded_datasets == [from_file]


def test_init_downloads_a_cloud_storage_dataset(loaded_datasets, tmp_path):
    path = tmp_path / "downloaded.h5"
    path.write_bytes(b"")
    from_file = Dataset.from_dataframe(_template_frame(), "2022")

    with (
        patch.object(
            simulation_module,
            "parse_gs_url",
            return_value=("bucket", "folder/file.h5", None),
        ) as parse,
        patch.object(
            simulation_module, "download_gcs_file", return_value=str(path)
        ) as download,
        patch.object(Dataset, "from_file", return_value=from_file) as read,
    ):
        simulation = Simulation(dataset="gs://bucket/folder/file.h5")

    parse.assert_called_once_with("gs://bucket/folder/file.h5")
    download.assert_called_once_with(
        bucket="bucket", file_path="folder/file.h5", version=None
    )
    read.assert_called_once_with(str(path), "2022-01")
    assert simulation.dataset is from_file
    assert loaded_datasets == [from_file]


def test_init_loads_the_default_dataset_when_given_none(loaded_datasets):
    default = Dataset.from_dataframe(_template_frame(), "2022")

    class DefaultDatasetSimulation(Simulation):
        default_dataset: Any = default

    simulation = DefaultDatasetSimulation()

    assert simulation.dataset is default
    assert simulation.is_over_dataset
    assert loaded_datasets == [default]


def test_init_refuses_a_situation_with_a_default_dataset():
    class DefaultDatasetSimulation(Simulation):
        default_dataset: Any = Dataset.from_dataframe(_template_frame(), "2022")

    with pytest.raises(ValueError, match=r"^You provided both a situation"):
        DefaultDatasetSimulation(situation=SITUATION)


# ----- Stored current-law values and dependency recording ----- #


def test_init_supplies_current_law_values_given():
    values: Any = object()

    with patch.object(Simulation, "supply_current_law_values") as supply:
        Simulation(situation=SITUATION)
        supply.assert_not_called()
        simulation = Simulation(situation=SITUATION, current_law_values=values)

    supply.assert_called_once_with(values)
    assert supply.call_count == 1
    assert simulation.input_variables == ["salary"]


def test_init_tells_an_open_recording_of_the_new_simulation():
    with (
        patch.object(
            simulation_module, "_dependency_recordings_open", return_value=False
        ),
        patch.object(simulation_module, "_note_unrecorded_simulation") as note,
    ):
        Simulation(situation=SITUATION)
    note.assert_not_called()

    with (
        patch.object(
            simulation_module, "_dependency_recordings_open", return_value=True
        ),
        patch.object(simulation_module, "_note_unrecorded_simulation") as note,
    ):
        simulation = Simulation(situation=SITUATION)
    note.assert_called_once_with(simulation)
