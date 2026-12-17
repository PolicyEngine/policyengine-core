"""Reading a table store must never run code that the file carries."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tables

from policyengine_core.data import hdf_store
from policyengine_core.data.hdf_store import open_hdf_store

PEOPLE = pd.DataFrame(
    {
        "person_id": [1, 2],
        "age": [30.0, np.nan],
        "state": ["CA", "NY"],
        "is_disabled": [True, False],
    }
)


class Payload:
    """An object whose pickle prints when it is loaded."""

    def __reduce__(self) -> tuple:
        return print, ("payload",)


def _with_attribute(path: Path) -> Path:
    with tables.open_file(str(path), "a") as file:
        file.get_node("/person")._v_attrs.pandas_note = Payload()
    return path


def _with_array(path: Path) -> Path:
    with tables.open_file(str(path), "a") as file:
        array = file.create_vlarray("/person", "note", tables.ObjectAtom())
        array.append(Payload())
    return path


@pytest.fixture(params=["fixed", "table"])
def path(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    path = tmp_path / f"{request.param}.h5"
    with open_hdf_store(path, "w") as store:
        store.put("person", PEOPLE, format=request.param)
    return path


def test_stores_give_back_the_same_tables(path: Path) -> None:
    with open_hdf_store(path, "r") as store:
        pd.testing.assert_frame_equal(pd.DataFrame(store["person"]), PEOPLE)


def test_numpy_text_in_metadata_still_loads(path: Path) -> None:
    names = [np.str_("person_id"), np.str_("age")]
    with tables.open_file(str(path), "a") as file:
        file.get_node("/person")._v_attrs.names = names
    with open_hdf_store(path, "r") as store:
        node = store.get_node("person")
        assert node is not None
        assert node._v_attrs.names == names


def test_bytes_load_in_one_encoding_only() -> None:
    stored = pickle.dumps(b"caf\xe9", protocol=0)
    assert hdf_store._load_data(stored) == b"caf\xe9"
    with pytest.raises(pickle.UnpicklingError, match="not latin1"):
        hdf_store._load_data(stored.replace(b"latin1", b"zip"))


def test_a_payload_in_an_attribute_does_not_run(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open_hdf_store(_with_attribute(path), "r") as store:
        with pytest.warns(RuntimeWarning, match=r"asks to load \S*builtin\S*\.print"):
            note = store.get_node("person")._v_attrs.pandas_note
        assert isinstance(note, bytes)
        pd.testing.assert_frame_equal(pd.DataFrame(store["person"]), PEOPLE)
    assert capsys.readouterr().out == ""


def test_a_payload_in_an_array_is_refused(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        open_hdf_store(_with_array(path), "r") as store,
        pytest.warns(RuntimeWarning, match="asks to load"),
        pytest.raises(pickle.UnpicklingError, match=r"builtins\.print"),
    ):
        _ = store.get_node("person/note")[0]
    assert capsys.readouterr().out == ""


def test_text_columns_with_a_payload_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "text.h5"
    with open_hdf_store(path, "w") as store:
        store.put("person", PEOPLE[["state"]].astype(object), format="fixed")
        node = store.get_node("person/block0_values")
        assert node is not None
        attributes = {key: node._v_attrs[key] for key in node._v_attrs._v_attrnamesuser}
        node._f_remove()
        array = store._handle.create_vlarray(
            "/person", "block0_values", tables.ObjectAtom()
        )
        array.append(Payload())
        for key, value in attributes.items():
            array._v_attrs[key] = value
    with (
        open_hdf_store(path, "r") as store,
        pytest.warns(RuntimeWarning, match="asks to load"),
        pytest.raises(pickle.UnpicklingError),
    ):
        _ = store["person"]
    assert capsys.readouterr().out == ""


def test_core_datasets_use_the_guard(path: Path) -> None:
    # A fresh process shows that Dataset itself puts the guard in place.
    code = """
import pathlib, sys, warnings
from policyengine_core.data import Dataset

class People(Dataset):
    name = label = "people"
    data_format = Dataset.TABLES
    file_path = pathlib.Path(sys.argv[1])

warnings.simplefilter("ignore")
with People().load() as store:
    assert isinstance(store.get_node("person")._v_attrs.pandas_note, bytes)
print(len(People().load("person")), list(People().load_dataset()))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(_with_attribute(path))],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "2 ['/person']\n"


def test_a_pytables_that_still_runs_code_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A later PyTables could load pickles from somewhere the guard doesn't reach.
    for name in ("tables.attributeset", "tables.atom"):
        module = sys.modules[name]
        monkeypatch.setattr(module, "pickle", vars(module)["pickle"])
    monkeypatch.setattr(
        hdf_store._DataUnpickler, "find_class", pickle.Unpickler.find_class
    )
    hdf_store._guard_pickles.cache_clear()
    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"attribute and array.*won't open"):
            open_hdf_store(tmp_path / "new.h5", "w")
    assert not (tmp_path / "new.h5").exists()


def test_every_table_store_in_core_goes_through_the_guard() -> None:
    package = Path(hdf_store.__file__).parents[1]
    callers = [
        file.relative_to(package).as_posix()
        for file in package.rglob("*.py")
        if any(
            call in file.read_text(encoding="utf-8")
            for call in ("HDFStore(", "read_hdf(", ".to_hdf(", "tables.open_file(")
        )
    ]
    assert callers == ["data/hdf_store.py"]
