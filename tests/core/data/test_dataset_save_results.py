"""Results of ``Dataset.save_dataset`` for each data format.

These tests record what ``save_dataset`` writes for each data format, which
file it writes to, how it changes ``file_path``, and the exception type and
message of each failure, so that a change to how the method is organised can
be checked against today's results.
"""

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest

from policyengine_core.data import Dataset


class Unstorable:
    def __repr__(self) -> str:
        return "unstorable"


def make_dataset(data_format: str, file_path: Path) -> Dataset:
    dataset_class = type(
        "ExampleDataset",
        (Dataset,),
        {
            "name": "example",
            "label": "Example",
            "data_format": data_format,
            "file_path": file_path,
        },
    )
    return dataset_class()


def stored_arrays(file_path: Path) -> dict[str, list]:
    stored = {}
    with h5py.File(file_path, "r") as file:

        def read(name: str, item: object) -> None:
            if isinstance(item, h5py.Dataset):
                stored[name] = item[()].tolist()

        file.visititems(read)
    return stored


def test_time_period_arrays_replace_the_whole_file(tmp_path: Path):
    dataset = make_dataset(Dataset.TIME_PERIOD_ARRAYS, tmp_path / "data.h5")
    dataset.save_dataset({"old": {"2021": [9]}})

    dataset.save_dataset(
        {"x": {"2022": np.array([1, 2]), 2023: [3, 4]}, "y": {}, "z": {"2022": [5]}}
    )

    assert stored_arrays(tmp_path / "data.h5") == {
        "x/2022": [1, 2],
        "x/2023": [3, 4],
        "z/2022": [5],
    }


def test_time_period_arrays_keep_the_last_value_for_a_repeated_key(tmp_path: Path):
    dataset = make_dataset(Dataset.TIME_PERIOD_ARRAYS, tmp_path / "data.h5")

    dataset.save_dataset({"x": {"2022": [1], 2022: [2]}})

    assert stored_arrays(tmp_path / "data.h5") == {"x/2022": [2]}


def test_time_period_array_that_cannot_be_stored_raises(tmp_path: Path):
    file_path = tmp_path / "data.h5"
    dataset = make_dataset(Dataset.TIME_PERIOD_ARRAYS, file_path)
    message = f"Could not save x/2022 to {file_path}. The value is unstorable."

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as raised:
        dataset.save_dataset({"w": {"2021": [1]}, "x": {"2022": Unstorable()}})

    assert isinstance(raised.value.__cause__, TypeError)
    assert stored_arrays(file_path) == {"w/2021": [1]}


def test_arrays_add_to_an_existing_file_and_replace_repeated_keys(tmp_path: Path):
    file_path = tmp_path / "data.h5"
    dataset = make_dataset(Dataset.ARRAYS, file_path)
    dataset.save_dataset({"x": np.array([1, 2])})

    dataset.save_dataset({"y": np.array([3]), "x": np.array([5, 6, 7])})

    assert stored_arrays(file_path) == {"x": [5, 6, 7], "y": [3]}


def test_array_that_cannot_be_stored_raises_after_earlier_arrays_are_saved(
    tmp_path: Path,
):
    file_path = tmp_path / "data.h5"
    dataset = make_dataset(Dataset.ARRAYS, file_path)
    message = f"Could not save q to {file_path}. The value is unstorable."

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$") as raised:
        dataset.save_dataset({"w": np.array([1]), "q": Unstorable()})

    assert isinstance(raised.value.__cause__, TypeError)
    assert stored_arrays(file_path) == {"w": [1]}


def test_tables_are_saved_one_by_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dataset = make_dataset(Dataset.TABLES, tmp_path / "data.h5")
    saved = []
    monkeypatch.setattr(
        dataset, "save", lambda key, values: saved.append((key, values))
    )
    people = pd.DataFrame({"a": [1, 2]})
    homes = pd.DataFrame({"b": [3]})

    dataset.save_dataset({"people": people, "homes": homes})

    assert saved == [("people", people), ("homes", homes)]
    assert not (tmp_path / "data.h5").exists()


def test_flat_file_is_written_as_csv(tmp_path: Path):
    dataset = make_dataset(Dataset.FLAT_FILE, tmp_path / "data.csv")

    dataset.save_dataset(pd.DataFrame({"a": [1, 2]}))

    assert (tmp_path / "data.csv").read_text() == "a\n1\n2\n"


def test_unknown_format_writes_nothing(tmp_path: Path):
    dataset = make_dataset(Dataset.ARRAYS, tmp_path / "data.h5")
    dataset.data_format = "other"

    result = dataset.save_dataset({"x": [1]})

    assert result is None
    assert not (tmp_path / "data.h5").exists()


def test_file_path_argument_is_ignored(tmp_path: Path):
    dataset = make_dataset(Dataset.ARRAYS, tmp_path / "data.h5")

    dataset.save_dataset({"x": [1]}, file_path=str(tmp_path / "elsewhere.h5"))

    assert stored_arrays(tmp_path / "data.h5") == {"x": [1]}
    assert not (tmp_path / "elsewhere.h5").exists()


def test_text_file_path_becomes_a_path_without_a_file_path_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dataset = make_dataset(Dataset.ARRAYS, tmp_path / "data.h5")
    monkeypatch.setattr(dataset, "file_path", str(tmp_path / "data.h5"))

    dataset.save_dataset({"x": [1]})

    assert dataset.file_path == tmp_path / "data.h5"
    assert isinstance(dataset.file_path, Path)
    assert stored_arrays(tmp_path / "data.h5") == {"x": [1]}


def test_text_file_path_stays_text_with_a_file_path_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    time_period_dataset = make_dataset(
        Dataset.TIME_PERIOD_ARRAYS, tmp_path / "periods.h5"
    )
    monkeypatch.setattr(time_period_dataset, "file_path", str(tmp_path / "periods.h5"))
    arrays_dataset = make_dataset(Dataset.ARRAYS, tmp_path / "arrays.h5")
    monkeypatch.setattr(arrays_dataset, "file_path", str(tmp_path / "arrays.h5"))

    time_period_dataset.save_dataset({"x": {"2022": [1]}}, file_path="elsewhere.h5")
    with pytest.raises(
        AttributeError, match=re.escape("'str' object has no attribute 'exists'")
    ):
        arrays_dataset.save_dataset({"x": [1]}, file_path="elsewhere.h5")

    assert time_period_dataset.file_path == str(tmp_path / "periods.h5")
    assert stored_arrays(tmp_path / "periods.h5") == {"x/2022": [1]}
    assert arrays_dataset.file_path == str(tmp_path / "arrays.h5")
    assert not (tmp_path / "arrays.h5").exists()


def test_file_path_argument_that_is_no_path_raises(tmp_path: Path):
    dataset = make_dataset(Dataset.TIME_PERIOD_ARRAYS, tmp_path / "data.h5")
    not_a_path: Any = 5

    # The message differs between Python versions.
    with pytest.raises(TypeError):
        dataset.save_dataset({"x": {"2022": [1]}}, file_path=not_a_path)

    assert not (tmp_path / "data.h5").exists()


@pytest.mark.parametrize(
    "format_name",
    [Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS, Dataset.FLAT_FILE, Dataset.TABLES],
)
def test_alternate_destination(tmp_path: Path, format_name: str):
    own = tmp_path / "own"
    other = tmp_path / "other"
    dataset = make_dataset(format_name, own)
    frame = pd.DataFrame({"x": [1, 2]})
    if format_name == Dataset.TABLES:
        # PyTables is optional. Record the actual destination of each put.
        from unittest.mock import patch

        own.write_bytes(b"original")
        with patch.object(pd, "HDFStore") as store:
            dataset.save_dataset({"people": frame}, str(other))
            assert store.call_args.args[0] == other
            store.return_value.__enter__.return_value.put.assert_called_once_with(
                "people", frame
            )
            assert own.read_bytes() == b"original"
        return
    if format_name == Dataset.FLAT_FILE:
        dataset.save_dataset(pd.DataFrame({"x": [0]}))
        data = frame
    elif format_name == Dataset.ARRAYS:
        dataset.save_dataset({"x": [0]})
        data = {"x": [1, 2]}
    else:
        dataset.save_dataset({"x": {"2022": [0]}})
        data = {"x": {"2022": [1, 2]}}
    original = own.read_bytes()
    dataset.save_dataset(data, str(other))
    assert own.read_bytes() == original
    assert dataset.file_path == own
    if format_name == Dataset.FLAT_FILE:
        pd.testing.assert_frame_equal(pd.read_csv(other), frame)
    else:
        key = "x" if format_name == Dataset.ARRAYS else "x/2022"
        assert stored_arrays(other) == {key: [1, 2]}
