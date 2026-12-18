"""Reading a table store must never run code that the file carries."""

import pickle
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import tables

from policyengine_core.data import Dataset, hdf_store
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


PAYLOAD = Payload()


def _with_attribute(path: Path, value: object = PAYLOAD) -> Path:
    with tables.open_file(str(path), "a") as file:
        file.set_node_attr("/person", "note", value)
    return path


def _with_array(path: Path, name: str = "note") -> Path:
    """Store a payload the way pandas stores a text column."""
    with tables.open_file(str(path), "a") as file:
        attributes = {}
        if f"/person/{name}" in file:
            old = file.get_node("/person", name)
            attributes = {key: old._v_attrs[key] for key in old._v_attrs._v_attrnames}
            file.remove_node("/person", name)
        array = file.create_vlarray("/person", name, cast("Any", tables.ObjectAtom()))
        array.append(cast("Any", PAYLOAD))
        for key in set(attributes) - set(array._v_attrs._v_attrnames):
            array._v_attrs[key] = attributes[key]
    return path


def _attribute(store: pd.HDFStore) -> object:
    return vars(store)["_handle"].get_node_attr("/person", "note")


@pytest.fixture(params=["fixed", "table"])
def path(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    path = tmp_path / f"{request.param}.h5"
    with open_hdf_store(path, "w") as store:
        store.put("person", PEOPLE, format=request.param)
    return path


def test_stores_give_back_the_same_tables(path: Path) -> None:
    with open_hdf_store(path, "r") as store:
        pd.testing.assert_frame_equal(pd.DataFrame(store["person"]), PEOPLE)
        pd.testing.assert_frame_equal(store.select("person"), PEOPLE)


def test_dataset_round_trip(path: Path) -> None:
    class People(Dataset):
        name = label = "people"
        data_format = Dataset.TABLES
        file_path = path

    dataset = People()
    assert dataset.variables == ["/person"]
    pd.testing.assert_frame_equal(dataset.load("person"), PEOPLE)
    pd.testing.assert_frame_equal(dataset.load_dataset()["/person"], PEOPLE)


def test_named_axes_and_text_cells_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "named.h5"
    frame = PEOPLE.rename_axis(index="row", columns="field")
    frame["pair"] = [("CA", 1), ("NY", 2)]
    with open_hdf_store(path, "w") as store:
        with pytest.warns(pd.errors.PerformanceWarning, match="pickle"):
            store.put("person", frame, format="fixed")
    with open_hdf_store(path, "r") as store:
        pd.testing.assert_frame_equal(store["person"], frame)


def test_timestamp_series_name_is_not_returned_as_bytes(tmp_path: Path) -> None:
    path = tmp_path / "name.h5"
    series = pd.Series([1, 2], name=pd.Timestamp("2024-01-01"))
    with open_hdf_store(path, "w") as store:
        store.put("bad", series, format="fixed")
        store.put("good", PEOPLE, format="fixed")

    with open_hdf_store(path, "r") as store, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # A second read must not pick up a raw value cached by PyTables.
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
            store["bad"]
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
            store.get("bad")
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
            store.info()
        pd.testing.assert_frame_equal(store["good"], PEOPLE)


def test_root_attribute_refusal_closes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "root.h5"
    with tables.open_file(str(path), "w") as file:
        file.set_node_attr("/", "when", pd.Timestamp("2024-01-01"))
    with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
        open_hdf_store(path, "r")
    # PyTables won't overwrite a file that is still open.
    with open_hdf_store(path, "w") as store:
        assert store.keys() == []


def test_daily_datetime_index_does_not_lose_frequency(tmp_path: Path) -> None:
    class People(Dataset):
        name = label = "people"
        data_format = Dataset.TABLES
        file_path = tmp_path / "daily.h5"

    dataset = People()
    frame = PEOPLE.set_axis(pd.date_range("2024-01-01", periods=2, freq="D"))
    dataset.save("person", frame)
    with dataset.load() as store, warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
                store.select("person")
    with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
        dataset.load("person")
    assert dataset._table_cache == {}


def test_deferred_index_read_refuses_interval_name(tmp_path: Path) -> None:
    path = tmp_path / "interval.h5"
    frame = PEOPLE.rename_axis(index=pd.Interval(1, 2))
    with open_hdf_store(path, "w") as store:
        store.put("person", frame, format="fixed")
    with open_hdf_store(path, "r") as store:
        storer = store.get_storer("person")
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*Interval"):
            storer.read()


def test_table_metadata_refusal_precedes_pandas_errors(tmp_path: Path) -> None:
    path = tmp_path / "table.h5"
    frame = PEOPLE.set_axis(pd.date_range("2024-01-01", periods=2, freq="D"))
    with open_hdf_store(path, "w") as store:
        store.put("person", frame, format="table")
    with open_hdf_store(path, "r") as store:
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
            store.select("person", chunksize=1)


def test_numpy_text_in_metadata_still_loads(path: Path) -> None:
    names = [np.str_("person_id"), np.str_("age")]
    with open_hdf_store(_with_attribute(path, names), "r") as store:
        assert _attribute(store) == names


def test_bytes_load_in_one_encoding_only() -> None:
    stored = pickle.dumps(b"caf\xe9", protocol=0)
    assert hdf_store._load_data(stored) == b"caf\xe9"
    with pytest.raises(pickle.UnpicklingError, match="not latin1"):
        hdf_store._load_data(stored.replace(b"latin1", b"zip"))


def test_attribute_encoding_refusal_survives_pytables(path: Path) -> None:
    stored = pickle.dumps(b"caf\xe9", protocol=0).replace(b"latin1", b"zip")
    with open_hdf_store(_with_attribute(path, stored), "r") as store:
        with pytest.raises(pickle.UnpicklingError, match="not latin1"):
            store.get("person")


def test_plain_bytes_ending_in_a_period_are_not_a_refusal(path: Path) -> None:
    with open_hdf_store(_with_attribute(path, b"plain bytes."), "r") as store:
        assert _attribute(store) == b"plain bytes."
        pd.testing.assert_frame_equal(store["person"], PEOPLE)


def test_a_payload_in_an_attribute_does_not_run(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open_hdf_store(_with_attribute(path), "r") as store:
        with pytest.raises(pickle.UnpicklingError, match=r"\S*builtin\S*\.print"):
            store.keys()
        with pytest.raises(pickle.UnpicklingError, match=r"\S*builtin\S*\.print"):
            store.get("person")
    assert capsys.readouterr().out == ""


def test_a_payload_in_an_array_is_refused(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        open_hdf_store(_with_array(path), "r") as store,
        pytest.warns(RuntimeWarning, match="asks to load"),
        pytest.raises(pickle.UnpicklingError, match=r"builtins\.print"),
    ):
        vars(store)["_handle"].get_node("/person/note").read()
    assert capsys.readouterr().out == ""


def test_a_text_column_with_a_payload_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "text.h5"
    with open_hdf_store(path, "w") as store:
        store.put("person", PEOPLE[["state"]].astype(object), format="fixed")
    with (
        open_hdf_store(_with_array(path, "block0_values"), "r") as store,
        pytest.warns(RuntimeWarning, match="asks to load"),
        pytest.raises(pickle.UnpicklingError),
    ):
        store.get("person")
    assert capsys.readouterr().out == ""


def test_core_datasets_use_the_guard(path: Path) -> None:
    # A fresh process shows that Dataset itself puts the guard in place.
    code = """
import pathlib, pickle, sys, warnings
from policyengine_core.data import Dataset

class People(Dataset):
    name = label = "people"
    data_format = Dataset.TABLES
    file_path = pathlib.Path(sys.argv[1])

warnings.simplefilter("ignore")
people = People()
with people.load() as store:
    for read in (lambda: store["person"], lambda: people.load("person"), people.load_dataset):
        try:
            read()
        except pickle.UnpicklingError as exc:
            assert ".print" in str(exc)
        else:
            raise AssertionError("Dataset accepted the payload")
assert people._table_cache == {}
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(_with_attribute(path))],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("modules", "routes"),
    [
        (["tables.attributeset"], "attribute"),
        (["tables.atom"], "array"),
        (["tables.attributeset", "tables.atom"], "attribute and array"),
    ],
)
def test_probe_detects_each_unguarded_route(
    monkeypatch: pytest.MonkeyPatch, modules: list[str], routes: str
) -> None:
    hdf_store._guard_pickles()
    monkeypatch.setattr(hdf_store, "_probe_runs", [])
    # Restore only the chosen route(s), and read only the probe's own image.
    for name in modules:
        monkeypatch.setattr(
            sys.modules[name], "pickle", getattr(tables, "ptpickle", pickle)
        )
    with pytest.raises(RuntimeError, match=rf"\({routes}\).*won't open"):
        hdf_store._check_guard(tables)


def test_failed_check_restores_namespaces_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    modules = [sys.modules[name] for name in ("tables.attributeset", "tables.atom")]
    originals = [vars(module)["pickle"] for module in modules]
    monkeypatch.setattr(hdf_store, "_guarded", False)

    def fail_check(_tables: ModuleType) -> None:
        for module, original in zip(modules, originals, strict=True):
            assert vars(module)["pickle"] is not original
        raise RuntimeError("probe failed")

    monkeypatch.setattr(hdf_store, "_check_guard", fail_check)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="probe failed"):
            open_hdf_store(tmp_path / "new.h5", "w")
        for module, original in zip(modules, originals, strict=True):
            assert vars(module)["pickle"] is original
    assert not (tmp_path / "new.h5").exists()


def test_concurrent_initialization_checks_once(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("tables.attributeset", "tables.atom"):
        module = sys.modules[name]
        monkeypatch.setattr(module, "pickle", vars(module)["pickle"])
    monkeypatch.setattr(hdf_store, "_guarded", False)
    lock = hdf_store._guard_lock
    checking = Event()
    contended = Event()
    checks = []

    def check(_tables: ModuleType) -> None:
        checks.append(True)
        checking.set()
        assert contended.wait(timeout=5)

    # Observe attempts to acquire the real lock without relying on sleeps.
    class ObservedLock:
        def __enter__(self) -> None:
            if lock.locked():
                contended.set()
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            lock.release()

    monkeypatch.setattr(hdf_store, "_guard_lock", ObservedLock())
    monkeypatch.setattr(hdf_store, "_check_guard", check)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(hdf_store._guard_pickles)
        assert checking.wait(timeout=5)
        second = pool.submit(hdf_store._guard_pickles)
        first.result()
        second.result()
    assert len(checks) == 1


def test_four_direct_hdf_call_spellings_are_confined_to_the_guard() -> None:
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
