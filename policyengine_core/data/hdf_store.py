"""Open pandas table stores without running code that a file carries.

PyTables unpickles attributes and object arrays as it reads them, and a pickle
can run code (GHSA-3r7g-mq96-7hhc). pandas keeps column lists and index names
in pickles, so a store can't be read with pickles turned off. Plain values and
NumPy arrays are all that those pickles need.
"""

import contextlib
import importlib
import io
import pickle
import warnings
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pandas as pd

_ARRAY_NAMES = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    # Written by NumPy 1.
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
}
_probe_runs: list[str] = []


def _to_bytes(text: str, encoding: str) -> bytes:
    """Stand in for ``_codecs.encode``, which old pickles use to store bytes."""
    if encoding != "latin1":
        message = f"An HDF5 file stores bytes as {encoding}, not latin1."
        raise pickle.UnpicklingError(message)
    return text.encode("latin1")


class _DataUnpickler(pickle.Unpickler):
    def find_class(self, module_name: str, global_name: str, /) -> object:
        if (module_name, global_name) == ("_codecs", "encode"):
            return _to_bytes
        if (module_name, global_name) not in _ARRAY_NAMES:
            message = (
                f"An HDF5 file asks to load {module_name}.{global_name}. Only "
                "plain values and NumPy arrays are loaded from HDF5 files."
            )
            # PyTables hides errors from attributes, so warn as well.
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            raise pickle.UnpicklingError(message)
        return super().find_class(module_name, global_name)


def _load_data(
    data: bytes, /, *, encoding: str = "ASCII", allow_pickle: bool = True
) -> object:
    """Stand in for the ``pickle.loads`` that PyTables calls."""
    if not allow_pickle:
        message = "This HDF5 file was opened with allow_pickle=False."
        raise pickle.UnpicklingError(message)
    return _DataUnpickler(io.BytesIO(data), encoding=encoding).load()


def _record_probe(source: str) -> None:
    _probe_runs.append(source)


class _Probe:
    """An object whose pickle records that it ran."""

    def __init__(self, source: str) -> None:
        self.source = source

    def __reduce__(self) -> tuple:
        return _record_probe, (self.source,)


def _check_guard(tables: ModuleType) -> None:
    """Read a file in memory that holds both kinds of pickle; neither may run."""
    options = {"driver": "H5FD_CORE", "driver_core_backing_store": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tables.open_file("probe.h5", "w", **options) as file:
            file.set_node_attr("/", "probe", _Probe("attribute"))
            array = file.create_vlarray("/", "probe", tables.ObjectAtom())
            array.append(_Probe("array"))
            image = file.get_file_image()
        _probe_runs.clear()
        with tables.open_file(
            "probe.h5", "r", driver_core_image=image, **options
        ) as file:
            file.get_node_attr("/", "probe")
            with contextlib.suppress(pickle.UnpicklingError):
                file.get_node("/probe").read()
    if _probe_runs:
        message = (
            f"PyTables {tables.__version__} would run code from an HDF5 file "
            f"({' and '.join(_probe_runs)}), so Core won't open one."
        )
        raise RuntimeError(message)


@cache
def _guard_pickles() -> None:
    """Make PyTables load only plain values and arrays, for the whole process.

    A failed check isn't cached, so every later call checks again.
    """
    for name in ("tables.attributeset", "tables.atom"):
        names = vars(importlib.import_module(name))
        names["pickle"] = SimpleNamespace(**vars(names["pickle"]))
        names["pickle"].loads = _load_data
    _check_guard(importlib.import_module("tables"))


def open_hdf_store(path: str | Path, mode: str = "a") -> pd.HDFStore:
    """Open a pandas table store; use this instead of ``pd.HDFStore``.

    The first call also changes how PyTables loads pickles everywhere in the
    process: a pickle that asks for anything but plain values or NumPy arrays
    isn't loaded. An attribute then comes back as bytes with a warning, and an
    array raises ``pickle.UnpicklingError``.
    """
    _guard_pickles()
    return pd.HDFStore(str(path), mode=mode)
