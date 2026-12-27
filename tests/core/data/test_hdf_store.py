"""Reading a table store must never run code that the file carries."""

import operator
import pickle
import subprocess
import sys
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import tables
import tables.attributeset
import tables.link
import tables.parameters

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


STAMP = pd.Timestamp("2024-01-01")


def _write_plain(
    path: Path, key: str, value: pd.DataFrame | pd.Series, **options: Any
) -> None:
    """Build fixtures independently of the guarded reader."""
    with pd.HDFStore(path, "a") as plain:
        plain.put(key, value, track_times=False, **options)


def _reopen(path: Path, **options: Any) -> pd.HDFStore:
    store = open_hdf_store(path, "r")
    store.close()
    store.open("r", **options)
    return store


@pytest.fixture(params=["fixed", "table"])
def path(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    path = tmp_path / f"{request.param}.h5"
    _write_plain(path, "person", PEOPLE, format=request.param)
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
    with pytest.warns(pd.errors.PerformanceWarning, match="pickle"):
        _write_plain(path, "person", frame, format="fixed")
    with open_hdf_store(path, "r") as store:
        pd.testing.assert_frame_equal(store["person"], frame)


def test_timestamp_series_name_is_not_returned_as_bytes(tmp_path: Path) -> None:
    path = tmp_path / "name.h5"
    _write_plain(path, "bad", pd.Series([1, 2], name=STAMP), format="fixed")
    _write_plain(path, "good", PEOPLE, format="fixed")

    with open_hdf_store(path, "r") as store, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # A second read must not pick up a raw value cached by PyTables.
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
            store["bad"]
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
            store.get("bad")
        # PyTables may have cached a placeholder, so nothing more is read.
        with pytest.raises(pickle.UnpicklingError, match="until it is reopened"):
            store["good"]
    with open_hdf_store(path, "r") as store:
        pd.testing.assert_frame_equal(store["good"], PEOPLE)


def _write_people(path: Path, refused_at: str | None) -> None:
    with pd.HDFStore(path, "w") as plain:
        for key in ("person", "household"):
            plain.put(key, PEOPLE, format="table", track_times=False)
    if refused_at is not None:
        with tables.open_file(str(path), "a") as file:
            file.set_node_attr(refused_at, "when", pd.Timestamp("2024-01-01"))


def test_transposed_append_is_read_only(tmp_path: Path) -> None:
    path = tmp_path / "transposed.h5"
    _write_plain(path, "person", PEOPLE)
    before = sha256(path.read_bytes()).digest()
    frame = pd.DataFrame({"x": [1, 2]}, index=["total", STAMP])
    with open_hdf_store(path) as store, pytest.raises(ValueError, match="read-only"):
        store.append("survey", frame, axes=[1], index=False)
    assert sha256(path.read_bytes()).digest() == before


def test_append_to_multiple_cannot_replace_first_table(tmp_path: Path) -> None:
    path = tmp_path / "multiple.h5"
    _write_plain(path, "ids", pd.DataFrame({"id": [1]}), format="table")
    _write_plain(path, "facts", pd.DataFrame({"income": [100]}), format="table")
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store, pytest.raises(ValueError, match="read-only"):
        store.append_to_multiple(
            {"ids": ["id"], "facts": [STAMP]},
            pd.DataFrame({"id": [2], STAMP: [200]}),
            selector="ids",
            append=False,
        )
    assert sha256(path.read_bytes()).digest() == before


def test_storer_write_hits_read_only_file(tmp_path: Path) -> None:
    path = tmp_path / "storer.h5"
    _write_plain(path, "survey", pd.Series([1]))
    _write_plain(path, "survey/year/person", PEOPLE)
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store:
        storer = store.get_storer("survey")
        with pytest.raises(tables.exceptions.FileModeError, match="not writable"):
            storer.write(pd.Series([2], name=STAMP))
    assert sha256(path.read_bytes()).digest() == before


def test_direct_attribute_write_hits_read_only_file(path: Path) -> None:
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store:
        attrs = store.root.person._v_attrs
        with pytest.raises(tables.exceptions.FileModeError, match="not writable"):
            attrs.when = STAMP
    assert sha256(path.read_bytes()).digest() == before


def test_append_does_not_consume_axes(tmp_path: Path) -> None:
    path = tmp_path / "iterator.h5"
    _write_plain(path, "person", PEOPLE, format="table")
    before = sha256(path.read_bytes()).digest()
    axes = iter([0])
    with open_hdf_store(path) as store, pytest.raises(ValueError, match="read-only"):
        store.append("person", pd.DataFrame({"id": [2]}), append=False, axes=axes)
    assert list(axes) == [0]
    assert sha256(path.read_bytes()).digest() == before


@pytest.mark.parametrize(
    "rows",
    [
        {"start": 0, "stop": 1},
        {"where": "index > 0"},
        {"where": "index > 0", "stop": 1},
    ],
    ids=["bounds", "where", "both"],
)
def test_row_removal_is_refused_before_it_reads(
    tmp_path: Path, rows: dict[str, Any]
) -> None:
    path = tmp_path / "rows.h5"
    _write_people(path, None)
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store, pytest.raises(ValueError, match="read-only"):
        store.remove("person", **rows)
    assert sha256(path.read_bytes()).digest() == before


@pytest.mark.parametrize(
    "write",
    [
        lambda store: store.put("person", PEOPLE.head(1)),
        lambda store: store.remove("person"),
        lambda store: store.create_table_index("person"),
        lambda store: store.flush(fsync=True),
        lambda store: operator.setitem(store, "person", PEOPLE.head(1)),
        lambda store: operator.delitem(store, "person"),
    ],
    ids=["put", "remove", "create_table_index", "flush", "assign", "delete"],
)
def test_mutators_leave_nested_tables_unchanged(
    tmp_path: Path, write: Callable[[pd.HDFStore], object]
) -> None:
    path = tmp_path / "key.h5"
    _write_people(path, None)
    _write_plain(path, "person/history", PEOPLE)
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store, pytest.raises(ValueError, match="read-only"):
        write(store)
    assert sha256(path.read_bytes()).digest() == before


@pytest.mark.parametrize("mode", ["a", "r+", "w", "x", "invalid"])
def test_only_read_mode_can_open_or_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    path = tmp_path / "existing.h5"
    _write_plain(path, "person", PEOPLE)
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store:
        monkeypatch.setattr(
            tables, "open_file", lambda *_a, **_kw: pytest.fail("opened")
        )
        with pytest.raises(ValueError, match="read-only"):
            open_hdf_store(path, mode)
        with pytest.raises(ValueError, match="read-only"):
            store.open(mode)
        assert store.is_open
        pd.testing.assert_frame_equal(store.get("person"), PEOPLE)
    assert sha256(path.read_bytes()).digest() == before


@pytest.mark.parametrize("refused_at", ["/person", "/person/table", "/person/_i_table"])
def test_save_refuses_existing_metadata_before_put(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused_at: str
) -> None:
    class People(Dataset):
        name = label = "people"
        data_format = Dataset.TABLES
        file_path = tmp_path / "people.h5"

    dataset = People()
    path = dataset.file_path
    _write_people(path, refused_at)
    before = sha256(path.read_bytes()).digest()
    monkeypatch.setattr(pd.HDFStore, "put", lambda *_a, **_kw: pytest.fail("wrote"))
    with pytest.raises(pickle.UnpicklingError, match="timestamp"):
        dataset.save("person", PEOPLE.head(1))
    assert sha256(path.read_bytes()).digest() == before
    assert list(tmp_path.iterdir()) == [path]
    with pd.HDFStore(path, "r") as plain:
        for key in ("person", "household"):
            pd.testing.assert_frame_equal(plain[key], PEOPLE)


def test_nothing_is_written_after_a_refusal(tmp_path: Path) -> None:
    path = tmp_path / "refused.h5"
    _write_plain(path, "person", pd.Series([1], name=STAMP))
    _write_plain(path, "person/history", PEOPLE)
    before = sha256(path.read_bytes()).digest()
    with open_hdf_store(path) as store:
        with pytest.raises(pickle.UnpicklingError, match="timestamp"):
            store.get("person")
        with pytest.raises(ValueError, match="read-only"):
            store.put("person", PEOPLE)
        with pytest.raises(ValueError, match="read-only"):
            store.remove("person")
    assert sha256(path.read_bytes()).digest() == before


def test_refused_index_container_is_not_an_empty_inventory(tmp_path: Path) -> None:
    path = tmp_path / "index.h5"
    _write_people(path, "/person/_i_table")
    # Without system attributes, PyTables reads every attribute of the
    # index container while building the table.
    store = _reopen(path, pytables_sys_attrs=False)
    with store:
        with pytest.raises(pickle.UnpicklingError, match="timestamp"):
            store.select("person")
        for _ in range(2):
            with pytest.raises(pickle.UnpicklingError, match="timestamp"):
                store.keys(include="native")


def test_copy_is_refused_before_it_touches_the_destination(tmp_path: Path) -> None:
    # pandas removes a destination key before it reads the source key.
    source, target = tmp_path / "source.h5", tmp_path / "target.h5"
    _write_people(source, None)
    _write_plain(target, "person", PEOPLE.head(1), format="table")
    before = [sha256(path.read_bytes()).digest() for path in (source, target)]
    with open_hdf_store(source) as store, pytest.raises(ValueError, match="read-only"):
        store.copy(str(target), mode="a")
    assert [sha256(path.read_bytes()).digest() for path in (source, target)] == before
    with pd.HDFStore(target, "r") as plain:
        pd.testing.assert_frame_equal(plain["person"], PEOPLE.head(1))


def test_root_attribute_refusal_closes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "root.h5"
    with tables.open_file(str(path), "w") as file:
        file.set_node_attr("/", "when", pd.Timestamp("2024-01-01"))
    with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
        open_hdf_store(path, "r")
    # PyTables won't overwrite a file that is still open.
    with pd.HDFStore(path, "w") as store:
        assert store.keys() == []


def test_daily_datetime_index_does_not_lose_frequency(tmp_path: Path) -> None:
    class People(Dataset):
        name = label = "people"
        data_format = Dataset.TABLES
        file_path = tmp_path / "daily.h5"

    dataset = People()
    frame = PEOPLE.set_axis(pd.date_range("2024-01-01", periods=2, freq="D"))
    with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
        dataset.save("person", frame)
    assert not dataset.file_path.exists()
    assert not list(tmp_path.iterdir())
    _write_plain(dataset.file_path, "person", frame)
    store = dataset.load()
    assert isinstance(store, pd.HDFStore)
    assert store._mode == "r"
    with store, warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
                store.select("person")
    with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
        dataset.load("person")
    assert dataset._table_cache == {}


def test_deferred_index_read_refuses_interval_name(tmp_path: Path) -> None:
    path = tmp_path / "interval.h5"
    _write_plain(path, "person", PEOPLE.rename_axis(index=pd.Interval(1, 2)))
    with open_hdf_store(path, "r") as store:
        storer = store.get_storer("person")
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*Interval"):
            storer.read()


def test_table_metadata_refusal_precedes_pandas_errors(tmp_path: Path) -> None:
    path = tmp_path / "table.h5"
    frame = PEOPLE.set_axis(pd.date_range("2024-01-01", periods=2, freq="D"))
    _write_plain(path, "person", frame, format="table")
    with (
        open_hdf_store(path, "r") as store,
        pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"),
    ):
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
    with (
        open_hdf_store(_with_attribute(path, stored), "r") as store,
        pytest.raises(pickle.UnpicklingError, match="not latin1"),
    ):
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
    with open_hdf_store(_with_array(path), "r") as store:
        array = vars(store)["_handle"].get_node("/person/note")
        for read in (array.read, lambda: next(iter(array))):
            with pytest.raises(pickle.UnpicklingError, match=r"builtins\.print"):
                read()
    assert capsys.readouterr().out == ""


def test_a_text_column_with_a_payload_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "text.h5"
    _write_plain(path, "person", PEOPLE[["state"]].astype(object), format="fixed")
    with open_hdf_store(_with_array(path, "block0_values"), "r") as store:
        for read in (store.get, store.select):
            with pytest.raises(pickle.UnpicklingError, match=r"builtins\.print"):
                read("person")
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
    for read in (
        lambda: store["person"],
        lambda: people.load("person"),
        people.load_dataset,
    ):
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
        (["tables.attributeset"], "root and attribute"),
        (["tables.atom"], "array"),
        (["tables.attributeset", "tables.atom"], "root and attribute and array"),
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
    assert hdf_store._probe_runs == routes.split(" and ")


@pytest.fixture
def uninstalled(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, str, Any]]:
    # Restore even the class methods after a successful test installation.
    hooks = [
        (tables.File, "__init__"),
        (tables.File, "_get_node"),
        (tables.link.ExternalLink, "__call__"),
        (tables.attributeset.AttributeSet, "__getattr__"),
        (tables.VLArray, "read"),
        (tables.attributeset, "pickle"),
        (tables.atom, "pickle"),
    ]
    originals = []
    for owner, name in hooks:
        current = getattr(owner, name)
        if name == "pickle":
            original = getattr(tables, "ptpickle", pickle)
        else:
            original = getattr(current, "__wrapped__", current)
        monkeypatch.setattr(owner, name, original)
        originals.append((owner, name, original))
    monkeypatch.setattr(hdf_store._Hooks, "installed", False)
    return originals


def test_failed_check_restores_hooks_and_retries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    uninstalled: list[tuple[Any, str, Any]],
) -> None:
    path = tmp_path / "new.h5"

    def fail_check(_tables: ModuleType) -> None:
        for owner, name, original in uninstalled:
            assert getattr(owner, name) is not original
        message = "probe failed"
        raise RuntimeError(message)

    with monkeypatch.context() as patch:
        patch.setattr(hdf_store, "_check_guard", fail_check)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="probe failed"):
                open_hdf_store(path)
            for owner, name, original in uninstalled:
                assert getattr(owner, name) is original
            assert not path.exists()
    _write_plain(path, "person", PEOPLE)
    with open_hdf_store(path) as store:
        assert store.is_open
    assert not hdf_store._probe_runs


@pytest.mark.usefixtures("uninstalled")
def test_concurrent_initialization_checks_once(monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_info_refuses_during_shape_formatting(tmp_path: Path) -> None:
    path = tmp_path / "info.h5"
    _write_plain(path, "person", PEOPLE.rename_axis(columns=STAMP), format="fixed")
    with open_hdf_store(path, "r") as store:
        assert store.keys() == ["/person"]
        with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*timestamp"):
            store.info()


@pytest.mark.parametrize("setting", ["global", "keyword"])
@pytest.mark.parametrize(
    ("index", "refused"),
    [
        (pd.Index([1, 2], name=pd.Interval(1, 2)), "Interval"),
        (pd.timedelta_range("1D", periods=2, freq="D"), "Day"),
    ],
)
def test_lazy_index_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    index: pd.Index,
    refused: str,
) -> None:
    path = tmp_path / "index.h5"
    _write_plain(path, "frame", pd.DataFrame({"x": [1, 2]}, index=index))
    options = {}
    if setting == "global":
        monkeypatch.setattr(tables.parameters, "PYTABLES_SYS_ATTRS", False)
    else:
        options["pytables_sys_attrs"] = False
    store = _reopen(path, **options)
    with store, pytest.raises(pickle.UnpicklingError, match=refused):
        store["frame"]


def test_first_leaf_attribute_access_after_lookup(tmp_path: Path) -> None:
    path = tmp_path / "leaf.h5"
    _write_plain(path, "frame", PEOPLE.rename_axis(index=pd.Interval(1, 2)))
    store = _reopen(path, pytables_sys_attrs=False)
    with store:
        node = store.get_node("frame/axis1")
        assert node is not None
        assert "_v_attrs" not in vars(node)
        for _ in range(2):
            with pytest.raises(pickle.UnpicklingError, match="Interval"):
                _ = node._v_attrs


def _defer_attribute(patch: pytest.MonkeyPatch, name: str) -> None:
    """Leave one real on-disk attribute uncached until after the patch."""
    hdf_store._guard_pickles()
    cls = tables.attributeset.AttributeSet
    original = cls.__getattr__

    def read(attrs: tables.attributeset.AttributeSet, key: str) -> object:
        if key == name:
            return None
        return original(attrs, key)

    patch.setattr(cls, "__getattr__", read)


def test_refused_attribute_is_evicted_on_each_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "attr.h5"
    with tables.open_file(str(path), "w") as file:
        file.root._v_attrs.when = STAMP
    with monkeypatch.context() as patch:
        _defer_attribute(patch, "when")
        store = open_hdf_store(path)
    with store:
        attrs = store.root._v_attrs
        for _ in range(2):
            with pytest.raises(pickle.UnpicklingError, match="timestamp"):
                _ = attrs.when
            assert "when" not in vars(attrs)


def test_chunk_iteration_refuses_deferred_column_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "chunks.h5"
    frame = PEOPLE[["age"]]
    _write_plain(path, "person", frame, format="table")
    with tables.open_file(str(path), "a") as file:
        file.set_node_attr("/person/table", "age_meta", STAMP)
    with open_hdf_store(path) as store:
        with monkeypatch.context() as patch:
            # pandas checks <column>_meta on every chunk. Force an on-disk
            # lookup on the second chunk, after select() and axis inference.
            _defer_attribute(patch, "age_meta")
            chunks = iter(store.select("person", chunksize=1))
            pd.testing.assert_frame_equal(next(chunks), frame.iloc[:1])
        with pytest.raises(pickle.UnpicklingError, match="timestamp"):
            next(chunks)


@pytest.mark.parametrize("reader", ["read_hdf", "store"])
@pytest.mark.parametrize("metadata", ["name", "freq"])
def test_plain_pandas_preserves_metadata(
    tmp_path: Path,
    reader: str,
    metadata: str,
) -> None:
    path = tmp_path / "plain.h5"
    if metadata == "name":
        series = pd.Series([1, 2], name=pd.Timestamp("2024-01-01"))
    else:
        series = pd.Series(
            [1, 2], index=pd.date_range("2024-01-01", periods=2, freq="D")
        )
    source = tmp_path / "source.h5"
    _write_plain(source, "other", PEOPLE)
    with open_hdf_store(source):
        series.to_hdf(path, key="series", format="fixed")
        if reader == "read_hdf":
            actual = pd.read_hdf(path, "series")
        else:
            with pd.HDFStore(path, "r") as plain:
                actual = plain["series"]
    pd.testing.assert_series_equal(actual, series, check_freq=True)


def test_plain_and_guarded_object_array(tmp_path: Path) -> None:
    stamp = pd.Timestamp("2024-01-01")
    path = tmp_path / "objects.h5"
    hdf_store._guard_pickles()
    with tables.open_file(str(path), "w") as file:
        atom = cast("tables.Atom", tables.ObjectAtom())
        array = file.create_vlarray("/", "objects", atom)
        array.append(cast("Any", stamp))
    with tables.open_file(str(path), "r") as file:
        assert file.root.objects.read() == [stamp]
    with (
        open_hdf_store(path, "r") as store,
        pytest.raises(pickle.UnpicklingError, match="timestamp"),
    ):
        store.root.objects[0]


@pytest.mark.parametrize("module", [tables.atom, tables.attributeset])
def test_unscoped_loads_fail_closed(module: ModuleType) -> None:
    hdf_store._guard_pickles()
    with pytest.raises(pickle.UnpicklingError, match="timestamp"):
        module.pickle.loads(pickle.dumps(pd.Timestamp("2024-01-01")))


def test_overlapping_guarded_and_plain_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamp = pd.Timestamp("2024-01-01")
    path = tmp_path / "guarded.h5"
    with tables.open_file(str(path), "w") as file:
        file.root._v_attrs.when = stamp
    with monkeypatch.context() as patch:
        _defer_attribute(patch, "when")
        store = open_hdf_store(path)
    with store, tables.open_file(str(tmp_path / "plain.h5"), "w") as plain:
        guarded_attrs = store.root._v_attrs
        plain_attrs = plain.root._v_attrs
        plain_attrs.when = stamp
        vars(plain_attrs).pop("when")
        # Overlap the Python reads without concurrent native HDF5 calls.
        loading = Event()
        done = Event()
        loads = tables.attributeset.pickle.loads

        def pause_first_load(data: bytes, **kwargs: Any) -> Any:
            if not loading.is_set():
                loading.set()
                assert done.wait(timeout=5)
            return loads(data, **kwargs)

        monkeypatch.setattr(tables.attributeset.pickle, "loads", pause_first_load)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(getattr, guarded_attrs, "when")
            try:
                assert loading.wait(timeout=5)
                assert plain_attrs.when == stamp
            finally:
                done.set()
            with pytest.raises(pickle.UnpicklingError, match="timestamp"):
                future.result()


def test_disabled_pickle_cannot_truncate(tmp_path: Path) -> None:
    path = tmp_path / "existing.h5"
    _write_plain(path, "person", PEOPLE)
    original = path.read_bytes()
    store = open_hdf_store(path)
    store.close()
    with pytest.raises(ValueError, match="read-only"):
        store.open("w", allow_pickle=False)
    with pytest.raises(pickle.UnpicklingError, match="allow_pickle=False"):
        store.open("r", allow_pickle=False)
    assert not store.is_open
    assert path.read_bytes() == original


def test_root_payload_is_refused_at_open(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "root.h5"
    with tables.open_file(str(path), "w") as file:
        file.set_node_attr("/", "note", PAYLOAD)
    with pytest.raises(pickle.UnpicklingError, match=r"\.print"):
        open_hdf_store(path, "r")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("during_read", [True, False])
def test_external_link_refuses_target_attribute(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_read: bool,
) -> None:
    path = tmp_path / "source.h5"
    with tables.open_file(str(tmp_path / "target.h5"), "w") as file:
        node = file.create_group("/", "child")
        node._v_attrs.note = PAYLOAD
    _write_plain(path, "person", PEOPLE)
    with tables.open_file(str(path), "a") as file:
        file.create_external_link("/", "link", "target.h5:/child")
    with open_hdf_store(path, "r") as store:
        link = store.get_node("link")
        assert isinstance(link, tables.link.ExternalLink)
        if during_read:
            # pandas skips links during enumeration. Dereference while
            # reading an actual group, before the read returns.
            monkeypatch.setattr(store, "_read_group", lambda _group: link())
            with pytest.raises(pickle.UnpicklingError, match=r"\.print"):
                store["person"]
        else:
            for _ in range(2):
                with pytest.raises(pickle.UnpicklingError, match=r"\.print"):
                    link()
    assert capsys.readouterr().out == ""


def test_external_target_stays_guarded_after_dereference(tmp_path: Path) -> None:
    with tables.open_file(str(tmp_path / "target.h5"), "w") as file:
        atom = cast("tables.Atom", tables.ObjectAtom())
        array = file.create_vlarray("/", "objects", atom)
        array.append(cast("Any", pd.Timestamp("2024-01-01")))
    path = tmp_path / "source.h5"
    with tables.open_file(str(path), "w") as file:
        file.create_external_link("/", "link", "target.h5:/objects")
    with open_hdf_store(path) as store:
        link = store.root.link
        target = link()
        with pytest.raises(pickle.UnpicklingError, match="timestamp"):
            target.read()


def test_lookup_preserves_refusal_when_leaf_warning_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "leaf.h5"
    with tables.open_file(str(path), "w") as file:
        leaf = file.create_array("/", "leaf", np.array([1]))
        leaf.attrs.when = pd.Timestamp("2024-01-01")
    with open_hdf_store(path, "r") as store, warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(pickle.UnpicklingError, match="timestamp"):
            store.get_node("leaf")


def test_disabled_global_pickle_does_not_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "new.h5"
    hdf_store._guard_pickles()
    monkeypatch.setattr(tables.parameters, "ALLOW_PICKLE", False, raising=False)
    monkeypatch.setattr(tables, "open_file", lambda *_a, **_kw: pytest.fail("opened"))
    with pytest.raises(pickle.UnpicklingError, match="allow_pickle=False"):
        open_hdf_store(path)
    assert not path.exists()


def test_link_rejects_disabled_pickle_before_truncation(tmp_path: Path) -> None:
    target = tmp_path / "target.h5"
    with tables.open_file(str(target), "w") as file:
        file.create_group("/", "child")
    original = target.read_bytes()
    source = tmp_path / "source.h5"
    with tables.open_file(str(source), "w") as file:
        file.create_external_link("/", "link", "target.h5:/child")
    with open_hdf_store(source) as store:
        link = store.root.link
        with pytest.raises(pickle.UnpicklingError, match="allow_pickle=False"):
            link(mode="w", allow_pickle=False)
    assert target.read_bytes() == original


@pytest.mark.parametrize("module", [tables.attributeset, tables.atom])
def test_probe_rejects_globally_restricted_loads(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType
) -> None:
    hdf_store._guard_pickles()
    monkeypatch.setattr(module.pickle, "loads", hdf_store._load_data)
    with pytest.raises(RuntimeError, match="plain"):
        hdf_store._check_guard(tables)
    assert not hdf_store._probe_runs


@pytest.mark.parametrize(
    ("module", "route"),
    [(tables.attributeset, "root and attribute"), (tables.atom, "array")],
)
def test_probe_requires_an_exception_for_each_route(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, route: str
) -> None:
    hdf_store._guard_pickles()
    loads = module.pickle.loads

    def silent_fallback(data: bytes, **kwargs: Any) -> Any:
        if b"_record_probe" in bytes(data):
            return bytes(data)
        return loads(data, **kwargs)

    monkeypatch.setattr(module.pickle, "loads", silent_fallback)
    with pytest.raises(RuntimeError, match=rf"\({route}\)"):
        hdf_store._check_guard(tables)
    assert not hdf_store._probe_runs


def test_plain_link_and_guarded_link_to_same_file(tmp_path: Path) -> None:
    target = tmp_path / "target.h5"
    source = tmp_path / "links.h5"
    stamp = pd.Timestamp("2024-01-01")
    with tables.open_file(str(target), "w") as file:
        file.create_group("/", "child")._v_attrs.when = stamp
    with tables.open_file(str(source), "w") as file:
        file.create_external_link("/", "link", "target.h5:/child")
    with (
        open_hdf_store(source, "r") as store,
        pytest.raises(pickle.UnpicklingError, match="timestamp"),
    ):
        store.root.link()
    with tables.open_file(str(source), "r") as file:
        assert file.root.link()._v_attrs.when == stamp


def test_guarded_walk_requires_a_path_in_the_store(tmp_path: Path) -> None:
    source, target = tmp_path / "source.h5", tmp_path / "target.h5"
    _write_plain(source, "person", PEOPLE)
    _write_plain(target, "other", pd.Series([1], name=STAMP))
    with open_hdf_store(source) as store, pd.HDFStore(target, "r") as plain:
        assert list(store.walk()) == [("", [], ["person"])]
        with pytest.raises(TypeError, match="path"):
            list(store.walk(cast("Any", plain.root)))
        assert plain.get("other").name == STAMP


def test_link_cannot_borrow_a_plain_handle_or_truncate_it(tmp_path: Path) -> None:
    source, target = tmp_path / "source.h5", tmp_path / "target.h5"
    _write_plain(target, "person", pd.Series([1], name=STAMP))
    with tables.open_file(str(source), "w") as file:
        file.create_external_link("/", "link", "target.h5:/person")
    before = sha256(target.read_bytes()).digest()
    with open_hdf_store(source) as store:
        link = store.root.link
        with pytest.raises(ValueError, match="read-only"):
            link(mode="w")
        with tables.open_file(str(target), "r") as plain:
            link.extfile = plain
            with pytest.raises(pickle.UnpicklingError, match="unguarded file"):
                link()
            assert plain.root.person._v_attrs.name == STAMP
    assert sha256(target.read_bytes()).digest() == before
