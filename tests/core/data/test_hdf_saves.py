"""Table saves publish an entire readable file or leave the old one intact."""

import os
import pickle
import stat
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import tables

from policyengine_core.data import Dataset


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    class Survey(Dataset):
        name = label = "survey"
        data_format = Dataset.TABLES
        file_path = tmp_path / "survey.h5"

    return Survey()


def _store(dataset: Dataset, mode: str = "r") -> pd.HDFStore:
    store = dataset.load(mode=mode)
    assert isinstance(store, pd.HDFStore)
    return store


def _digest(path: Path) -> bytes:
    return sha256(path.read_bytes()).digest()


def _assert_unchanged(path: Path, before: bytes) -> None:
    assert _digest(path) == before
    assert set(path.parent.iterdir()) == {path}


def test_save_refuses_fixed_object_labels(dataset: Dataset) -> None:
    original = pd.DataFrame({"id": [1]})
    dataset.save("person", original)
    before = _digest(dataset.file_path)
    # Both labels are stored in object arrays. Reading attributes misses them.
    replacement = pd.DataFrame([[1, 2]], columns=["id", pd.Timestamp("2024-01-01")])
    with (
        pytest.warns(pd.errors.PerformanceWarning, match="pickle"),
        pytest.raises(pickle.UnpicklingError, match="timestamp"),
    ):
        dataset.save("person", replacement)
    _assert_unchanged(dataset.file_path, before)
    pd.testing.assert_frame_equal(dataset.load("person"), original)


def test_save_dataset_rolls_back_refused_second_frame(dataset: Dataset) -> None:
    people = pd.DataFrame({"id": [1]})
    households = pd.DataFrame({"income": [100]})
    dataset.save_dataset({"person": people, "household": households})
    before = _digest(dataset.file_path)
    daily = pd.date_range("2024-01-01", periods=2, freq="D")
    with pytest.raises(pickle.UnpicklingError, match=r"pandas\..*\.Day"):
        dataset.save_dataset(
            {
                "person": pd.DataFrame({"id": [2]}),
                "household": pd.DataFrame({"income": [200, 300]}, index=daily),
            }
        )
    _assert_unchanged(dataset.file_path, before)
    saved = dataset.load_dataset()
    assert set(saved) == {"/person", "/household"}
    pd.testing.assert_frame_equal(saved["/person"], people)
    pd.testing.assert_frame_equal(saved["/household"], households)


def test_load_rejects_truncation_with_cached_frame(dataset: Dataset) -> None:
    people = pd.DataFrame({"id": [1]})
    dataset.save("person", people)
    pd.testing.assert_frame_equal(dataset.load("person"), people)
    before = _digest(dataset.file_path)
    with pytest.raises(ValueError, match="read-only"):
        _store(dataset, "w").close()
    with pytest.raises(ValueError, match="read-only"):
        dataset.load("person", mode="w")
    _assert_unchanged(dataset.file_path, before)
    assert dataset.variables == ["/person"]
    pd.testing.assert_frame_equal(dataset.load("person"), people)


def test_save_replaces_file_with_consistent_hard_links(dataset: Dataset) -> None:
    path = dataset.file_path
    with pd.HDFStore(path, "w") as plain:
        plain.put("survey/person", pd.Series([1]), format="fixed", track_times=False)
    with tables.open_file(str(path), "a") as file:
        file.create_hard_link("/", "latest", "/survey")
    before = path.stat()
    dataset.save("survey/person", pd.Series([2]))
    assert not os.path.samestat(before, path.stat())
    with _store(dataset) as fresh:
        for key in ("survey/person", "latest/person"):
            pd.testing.assert_series_equal(fresh.get(key), pd.Series([2]))


def test_load_rejects_append_and_preserves_snapshots(dataset: Dataset) -> None:
    with pd.HDFStore(dataset.file_path, "w") as plain:
        assert plain.keys() == []
    before = _digest(dataset.file_path)
    with pytest.raises(ValueError, match="read-only"):
        _store(dataset, "a").close()
    _assert_unchanged(dataset.file_path, before)
    people = pd.DataFrame({"id": [1]})
    with _store(dataset) as first:
        assert first.keys() == []
        if sys.platform != "win32":
            dataset.save("person", people)
            assert first.keys() == []
    # Windows requires all handles to the target to close before replacement.
    if sys.platform == "win32":
        dataset.save("person", people)
    with _store(dataset) as second:
        assert second.keys() == ["/person"]
        pd.testing.assert_frame_equal(second.get("person"), people)


def test_save_preserves_nested_key_under_refused_ancestor(dataset: Dataset) -> None:
    key = "survey/year/person"
    original = pd.Series([1])
    with pd.HDFStore(dataset.file_path, "a") as plain:
        plain.put(
            "survey", pd.Series([1], name=pd.Timestamp("2024-01-01")), track_times=False
        )
        plain.put(key, original, track_times=False)
    before = _digest(dataset.file_path)
    with pytest.raises(pickle.UnpicklingError, match="timestamp"):
        dataset.save(key, pd.Series([2]))
    _assert_unchanged(dataset.file_path, before)
    # Core refuses the ancestor, so check the nested data through ordinary pandas.
    with pd.HDFStore(dataset.file_path, "r") as plain:
        pd.testing.assert_series_equal(plain.get(key), original)


def test_save_follows_symlink(dataset: Dataset) -> None:
    target = dataset.file_path.parent / "storage" / "real.h5"
    target.parent.mkdir()
    with pd.HDFStore(target, "w") as plain:
        plain.put("person", pd.DataFrame({"id": [1]}), track_times=False)
    try:
        dataset.file_path.symlink_to(target.relative_to(dataset.file_path.parent))
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip(
                "Creating symlinks requires Windows developer mode or privilege"
            )
        raise
    dataset.load("person")
    new = pd.DataFrame({"id": [2]})
    dataset.save("person", new)
    assert dataset._table_cache == {}
    assert dataset.file_path.is_symlink()
    with pd.HDFStore(target, "r") as plain:
        pd.testing.assert_frame_equal(plain.get("person"), new)


def test_save_dataset_swaps_once(dataset: Dataset) -> None:
    dataset.save("obsolete", pd.DataFrame({"id": [0]}))
    dataset.load("obsolete")
    people = pd.DataFrame({"id": [1]})
    households = pd.DataFrame({"income": [100]})
    with patch.object(os, "replace", wraps=os.replace) as replace:
        dataset.save_dataset({"person": people, "household": households})
    replace.assert_called_once()
    assert replace.call_args is not None
    source, target = map(Path, replace.call_args.args)
    assert source.parent == target.parent
    assert target == dataset.file_path.resolve()
    assert dataset._table_cache == {}
    saved = dataset.load_dataset()
    assert set(saved) == {"/person", "/household"}
    pd.testing.assert_frame_equal(saved["/person"], people)
    pd.testing.assert_frame_equal(saved["/household"], households)


def test_failed_replace_leaves_original_and_no_copy(dataset: Dataset) -> None:
    people = pd.DataFrame({"id": [1]})
    dataset.save("person", people)
    before = _digest(dataset.file_path)
    # Simulate Windows denying replacement while a reader has the target open.
    failure = PermissionError("target is in use")
    with (
        patch.object(os, "replace", side_effect=failure),
        pytest.raises(PermissionError, match="in use") as error,
    ):
        dataset.save("person", pd.DataFrame({"id": [2]}))
    assert error.value is failure
    _assert_unchanged(dataset.file_path, before)
    pd.testing.assert_frame_equal(dataset.load("person"), people)


def test_cache_expires_on_replacement_with_same_size_and_time(dataset: Dataset) -> None:
    path = dataset.file_path
    replacement = path.with_suffix(".new")
    for file, person in ((path, 1), (replacement, 2)):
        with pd.HDFStore(file, "w") as plain:
            plain.put("person", pd.DataFrame({"id": [person]}), track_times=False)
    old = path.stat()
    assert replacement.stat().st_size == old.st_size
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    pd.testing.assert_frame_equal(dataset.load("person"), pd.DataFrame({"id": [1]}))
    replacement.replace(path)
    assert path.stat().st_mtime_ns == old.st_mtime_ns
    pd.testing.assert_frame_equal(dataset.load("person"), pd.DataFrame({"id": [2]}))


def test_cache_expires_on_external_edit_and_deletion(dataset: Dataset) -> None:
    path = dataset.file_path
    dataset.save("person", pd.DataFrame({"id": [1]}))
    dataset.load("person")
    old = path.stat()
    new = pd.DataFrame({"id": [2]})
    with pd.HDFStore(path, "a") as plain:
        plain.put("person", new, track_times=False)
    # Force a distinct timestamp even on filesystems with coarse timestamps.
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 2_000_000_000))
    pd.testing.assert_frame_equal(dataset.load("person"), new)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        dataset.load("person")
    assert dataset._table_cache == {}


def test_save_keeps_other_tables_categories_options_and_mode(dataset: Dataset) -> None:
    path = dataset.file_path
    labels = pd.DataFrame({"state": pd.Categorical(["CA", "NY"])})
    with pd.HDFStore(path, "w") as plain:
        plain.put(
            "labels",
            labels,
            format="table",
            complib="zlib",
            complevel=3,
            track_times=False,
        )
        keys = set(plain.keys())
    if sys.platform != "win32":
        path.chmod(0o640)
    mode = path.stat().st_mode
    dataset.save("/person", pd.DataFrame({"id": [1]}))
    assert path.stat().st_mode == mode
    with _store(dataset) as saved:
        assert set(saved.keys()) == keys | {"/person"}
        pd.testing.assert_frame_equal(saved.get("labels"), labels)
        filters = saved.root.labels.table.filters
        assert filters.complib == "zlib"
        assert filters.complevel == 3


def test_missing_result_key_prevents_replacement(dataset: Dataset) -> None:
    people = pd.DataFrame({"id": [1]})
    dataset.save("person", people)
    before = _digest(dataset.file_path)
    # Simulate pandas silently skipping a key.
    with (
        patch.object(pd.HDFStore, "put", return_value=None),
        pytest.raises(ValueError, match="Unexpected HDF5 keys"),
    ):
        dataset.save("household", pd.DataFrame({"income": [200]}))
    _assert_unchanged(dataset.file_path, before)
    pd.testing.assert_frame_equal(dataset.load("person"), people)


def test_hidden_attribute_in_finished_copy_prevents_replacement(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    people = pd.DataFrame({"id": [1]})
    dataset.save("person", people)
    before = _digest(dataset.file_path)
    put = pd.HDFStore.put

    def put_with_hidden_attribute(
        writer: pd.HDFStore, key: str, frame: pd.DataFrame
    ) -> None:
        put(writer, key, frame, format="table", track_times=False)
        # Reading the frame does not need this leaf of the hidden index.
        bounds = writer.root.person._i_table.index.mbounds
        bounds._v_attrs.when = pd.Timestamp("2024-01-01")

    monkeypatch.setattr(pd.HDFStore, "put", put_with_hidden_attribute)
    with pytest.raises(pickle.UnpicklingError, match="timestamp"):
        dataset.save("person", pd.DataFrame({"id": [2]}))
    _assert_unchanged(dataset.file_path, before)
    pd.testing.assert_frame_equal(dataset.load("person"), people)


def test_failed_fsync_prevents_replacement(dataset: Dataset) -> None:
    people = pd.DataFrame({"id": [1]})
    dataset.save("person", people)
    before = _digest(dataset.file_path)
    error = OSError("sync failed")
    with (
        patch.object(os, "fsync", side_effect=error),
        patch.object(os, "replace") as replace,
        pytest.raises(OSError, match="sync failed") as exc,
    ):
        dataset.save("person", pd.DataFrame({"id": [2]}))
    assert exc.value is error
    replace.assert_not_called()
    _assert_unchanged(dataset.file_path, before)
    pd.testing.assert_frame_equal(dataset.load("person"), people)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX modes")
def test_save_dataset_keeps_the_existing_mode(dataset: Dataset) -> None:
    path = dataset.file_path
    dataset.save("person", pd.DataFrame({"id": [1]}))
    path.chmod(0o640)
    dataset.save_dataset({"household": pd.DataFrame({"id": [1]})})
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX modes")
def test_a_new_dataset_gets_a_new_files_mode(dataset: Dataset) -> None:
    probe = dataset.file_path.with_name("probe")
    probe.touch()
    dataset.save("person", pd.DataFrame({"id": [1]}))
    expected = stat.S_IMODE(probe.stat().st_mode)
    assert stat.S_IMODE(dataset.file_path.stat().st_mode) == expected
