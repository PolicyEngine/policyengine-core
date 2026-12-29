"""The ``Dataset`` base class: input data for simulations, kept in a local file.

A dataset's file holds arrays (HDF5, by variable, or by variable and time
period), tables (an HDF5 store of DataFrames) or one CSV table. ``Dataset``
reads and writes that file, downloads it (from a GitHub release, Hugging Face,
Google Cloud Storage or any HTTP address) and uploads it (to Hugging Face or
Google Cloud Storage).
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Union

import numpy as np
import pandas as pd

from policyengine_core.data.hdf_store import (
    _replace_tables,
    _require_read_only,
    open_hdf_store,
)
from policyengine_core.tools.google_cloud import (
    download_gcs_file,
    parse_gs_url,
    upload_gcs_file,
)
from policyengine_core.tools.hugging_face import *
from policyengine_core.tools.hugging_face import (
    download_huggingface_dataset,
    get_or_prompt_hf_token,
    parse_hf_url,
)
from policyengine_core.tools.win_file_manager import WindowsAtomicFileManager

if TYPE_CHECKING:
    import h5py

# The HTTP status code of a successful request.
_HTTP_STATUS_OK = 200


def atomic_write(file: Path, content: bytes) -> None:
    """Atomically update the target file with the content.

    Any existing file will be unlinked rather than overritten.

    Implemented by
    1. Downloading the file to a temporary file with a unique name
    2. renaming (not copying) the file to the target name so that the operation is
       atomic (either the file is there or it's not, no partial file)

    If a process is reading the original file when a new file is renamed, that should
    relink the file, not clear and overwrite the old one so
    both processes should continue happily.
    """
    if sys.platform == "win32":
        manager = WindowsAtomicFileManager(file)
        manager.write(content)
    else:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=file.parent.absolute().as_posix(),
            prefix=file.name + ".download.",
            delete=False,
        ) as f:
            try:
                f.write(content)
                f.close()
                Path(f.name).rename(file.absolute().as_posix())
            except:
                f.delete = True
                f.close()
                raise


_FileIdentity = tuple[int, int, int, int]


def _store_array(h5_file: "h5py.File", key: str, value: object, file: Path) -> None:
    """Write one array at ``key``, replacing any array already there."""
    if key in h5_file:
        del h5_file[key]
    try:
        h5_file.create_dataset(key, data=value)
    except Exception as error:
        msg = f"Could not save {key} to {file}. The value is {value}."
        raise ValueError(msg) from error


def _write_time_period_arrays(data: dict, file: Path) -> None:
    """Replace ``file`` with one array for each variable and time period."""
    import h5py

    with h5py.File(file, "w") as h5_file:
        for variable, values in data.items():
            for time_period, value in values.items():
                _store_array(h5_file, f"{variable}/{time_period}", value, file)


def _write_arrays(data: dict, file: Path) -> None:
    """Write one array for each variable to ``file``, keeping its other arrays."""
    import h5py

    with h5py.File(file, "a" if file.exists() else "w") as h5_file:
        for variable, value in data.items():
            _store_array(h5_file, variable, value, file)


class Dataset:
    """Base class for datasets used directly or indirectly by microsimulation models.

    A dataset defines a generation function to create it from other data, and
    this class provides common features like storage, metadata and loading.
    """

    name: str = None
    """The name of the dataset. This is used to generate filenames and is used as the
    key in the `datasets` dictionary.
    """
    label: str = None
    """The label of the dataset. This is used for logging and is used as the key in the
    `datasets` dictionary.
    """
    data_format: str = None
    """The format of the dataset. This can be either `Dataset.ARRAYS`,
    `Dataset.TIME_PERIOD_ARRAYS`, `Dataset.TABLES` or `Dataset.FLAT_FILE`. If
    `Dataset.ARRAYS`, the dataset is stored as a collection of arrays. If
    `Dataset.TIME_PERIOD_ARRAYS`, the dataset is stored as a collection of arrays, with
    one array per time period. If `Dataset.TABLES`, the dataset is stored as a
    collection of tables (DataFrames). If `Dataset.FLAT_FILE`, the dataset is stored as
    a single CSV file (DataFrame).
    """
    file_path: Path = None
    """The path to the dataset file. This is used to load the dataset from a file."""
    time_period: str = None
    """The time period of the dataset. This is used to automatically enter the values in
    the correct time period if the data type is `Dataset.ARRAYS`.
    """
    url: str = None
    """The URL to download the dataset from. This is used to download the dataset if it
    does not exist.
    """
    root_tables: dict[str, pd.DataFrame] | None = None
    """For a `Dataset.FLAT_FILE` dataset, a table for each root entity.

    Keyed by entity key (see `RootEntity`): one row per record, with an
    optional `<key>_id` column. A flat file has one row per person, so it
    holds no root entity's values itself.
    """
    missing: str = "error"
    """What a missing value (`NaN`) in a root entity's data means.

    `"error"` (the default) refuses it, as a fault in the data.
    `"not_supplied"` marks the record as not supplying the variable, which its
    formula then calculates, or which takes its default without one (see
    `Simulation.set_inputs_from_table`).
    """

    # Data formats
    TABLES = "tables"
    ARRAYS = "arrays"
    TIME_PERIOD_ARRAYS = "time_period_arrays"
    FLAT_FILE = "flat_file"

    def __init__(self, require: bool = False) -> None:
        """Check the class attributes and create the folder that holds the file.

        Raises ``ValueError`` if ``file_path`` is not set, and
        ``AssertionError`` if ``name`` or ``label`` is empty or ``data_format``
        is not one of the four formats. A string ``file_path`` is converted to
        a ``Path``. With ``require``, a dataset whose file does not exist is
        downloaded from ``url``, or made with ``generate`` if it has no
        ``url``.
        """
        # Setup dataset
        if self.file_path is None:
            msg = "Dataset file_path must be specified in the dataset class definition."
            raise ValueError(msg)
        if isinstance(self.file_path, str):
            self.file_path = Path(self.file_path)

        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.name:
            msg = (
                "You tried to instantiate a Dataset object, "
                "but no name has been provided."
            )
            raise AssertionError(msg)
        if not self.label:
            msg = (
                "You tried to instantiate a Dataset object, "
                "but no label has been provided."
            )
            raise AssertionError(msg)

        if self.data_format not in [
            Dataset.TABLES,
            Dataset.ARRAYS,
            Dataset.TIME_PERIOD_ARRAYS,
            Dataset.FLAT_FILE,
        ]:
            msg = (
                "You tried to instantiate a Dataset object, but your "
                f"data_format attribute is invalid ({self.data_format})."
            )
            raise AssertionError(msg)

        self._table_cache: dict[
            str, tuple[_FileIdentity, pd.Series | pd.DataFrame]
        ] = {}

        if not self.exists and require:
            if self.url is not None:
                self.download()
            else:
                self.generate()

    def load(
        self, key: str | None = None, mode: str = "r"
    ) -> "h5py.File | np.ndarray | pd.DataFrame | pd.HDFStore":
        """Open the dataset's file, or read the value stored under ``key``.

        With no ``key``, return a reader for the whole file, which can be
        accessed like a dictionary (for example
        ``dataset.load()["variable"]``): an open ``h5py.File`` for the array
        formats, a read-only ``pd.HDFStore`` for tables, or the CSV file read into a
        DataFrame for a flat file. With ``key``, return the HDF5 entry at that
        path read into a numpy array, or that table; a table read is cached
        until the file changes, so a change made to the returned table in place
        shows up in the next ``load(key)``. In the ``TIME_PERIOD_ARRAYS`` format a
        variable's key holds a group of arrays, one per time period, so
        ``load("salary")`` returns the group's time period names (such as
        ``2022-01``), and ``load("salary/2022-01")`` returns that period's
        values. A flat file raises ``ValueError`` when given a key.

        Args:
            key (str, optional): The key to load. Defaults to None.
            mode (str, optional): The mode to open the file with. Table datasets
                accept only "r" and return a read-only store when key is omitted.

        Returns:
            Union[h5py.File, np.array, pd.DataFrame, pd.HDFStore]: The dataset.

        """
        file = self.file_path
        if self.data_format in (Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS):
            import h5py

            if key is None:
                # If no key provided, return the basic H5 reader.
                return h5py.File(file, mode=mode)
            # If key provided, return only the values requested.
            with h5py.File(file, mode=mode) as f:
                return np.array(f[key])
        if self.data_format == Dataset.TABLES:
            _require_read_only(mode)
            if key is None:
                return open_hdf_store(file)
            return self._load_table(key)
        if self.data_format == Dataset.FLAT_FILE:
            if key is None:
                return pd.read_csv(file)
            msg = (
                "You tried to load a key from a flat file dataset, but "
                "flat file datasets do not support keys."
            )
            raise ValueError(msg)
        msg = f"Invalid data format {self.data_format} for dataset {self.label}."
        raise ValueError(msg)

    def _load_table(self, key: str) -> pd.Series | pd.DataFrame:
        try:
            stat = Path(self.file_path).stat()
        except FileNotFoundError:
            self._table_cache.clear()
            raise
        identity = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        cached = self._table_cache.get(key)
        if cached is not None:
            if cached[0] == identity:
                return cached[1]
            del self._table_cache[key]
        with open_hdf_store(self.file_path) as store:
            frame = store.get(key)
        self._table_cache[key] = (identity, frame)
        return frame

    def save(self, key: str, values: np.ndarray | pd.DataFrame | pd.Series) -> None:
        """Overwrite the values for ``key`` with ``values``.

        A table is saved to a copy of the file in the same folder, which then
        replaces the file. The folder must be writable, and only one save may
        run at a time: when two overlap, one of the tables can be lost without
        an error.

        Args:
            key (str): The key to save.
            values (Union[np.array, pd.DataFrame, pd.Series]): The values to save.

        """
        file = self.file_path
        if self.data_format in (Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS):
            import h5py

            with h5py.File(file, "a") as f:
                # Overwrite if existing
                if key in f:
                    del f[key]
                f.create_dataset(key, data=values)
        elif self.data_format == Dataset.TABLES:
            if not isinstance(values, pd.DataFrame | pd.Series):
                message = "Table datasets require a pandas DataFrame or Series."
                raise TypeError(message)
            _replace_tables(file, {key: values}, keep_existing=True)
            self._table_cache.clear()
        elif self.data_format == Dataset.FLAT_FILE:
            values.to_csv(file, index=False)
        else:
            msg = f"Invalid data format {self.data_format} for dataset {self.label}."
            raise ValueError(msg)

    def save_dataset(self, data, file_path: str | None = None) -> None:
        """Write a complete dataset to disk.

        Args:
            data: The data to save.
            file_path: Not used: the data is always written to the dataset's
                own ``file_path``.

        >>> example_data: Dict[str, Dict[str, Sequence]] = {
        ...     "employment_income": {
        ...         "2022": np.array([25000, 25000, 30000, 30000]),
        ...     },
        ... }
        >>> example_data["employment_income"]["2022"] = [25000, 25000, 30000, 30000]

        """
        if file_path is not None:
            file = Path(file_path)
        elif not isinstance(self.file_path, Path):
            self.file_path = Path(self.file_path)
        file = self.file_path
        if self.data_format == Dataset.TABLES:
            _replace_tables(file, data, keep_existing=False)
            self._table_cache.clear()
        elif self.data_format == Dataset.TIME_PERIOD_ARRAYS:
            _write_time_period_arrays(data, file)
        elif self.data_format == Dataset.ARRAYS:
            _write_arrays(data, file)
        elif self.data_format == Dataset.FLAT_FILE:
            data.to_csv(file, index=False)

    def load_dataset(
        self,
    ) -> dict:
        """Load a complete dataset from disk.

        Returns:
            dict: The dataset. Its shape depends on the format: for
            ``TIME_PERIOD_ARRAYS``, a dict of variable names to dicts of time
            periods to numpy arrays; for ``ARRAYS``, variable names to numpy
            arrays; for ``TABLES``, table keys to DataFrames. A ``FLAT_FILE``
            dataset raises ``UnboundLocalError``, as the method has no case for
            that format.

        """
        file = self.file_path
        if self.data_format == Dataset.TABLES:
            with open_hdf_store(file, "r") as f:
                data = {table_name: f[table_name] for table_name in f}
        elif self.data_format == Dataset.TIME_PERIOD_ARRAYS:
            import h5py

            with h5py.File(file, "r") as f:
                data = {}
                for variable in f:
                    data[variable] = {}
                    for time_period in f[variable]:
                        key = f"{variable}/{time_period}"
                        data[variable][time_period] = np.array(f[key])
        elif self.data_format == Dataset.ARRAYS:
            import h5py

            with h5py.File(file, "r") as f:
                data = {variable: np.array(f[variable]) for variable in f}
        return data

    def generate(self) -> None:
        """Generate the dataset (all datasets should implement this method).

        Raises:
            NotImplementedError: If the function has not been overriden.

        """
        msg = (
            f"You tried to generate the dataset for {self.label}, but no "
            "dataset generation implementation has been provided for "
            f"{self.label}."
        )
        raise NotImplementedError(msg)

    @property
    def exists(self) -> bool:
        """Checks whether the dataset exists.

        Returns:
            bool: Whether the dataset exists.

        """
        return self.file_path.exists()

    @property
    def variables(self) -> list[str]:
        """Returns the variables in the dataset.

        Returns:
            List[str]: The variables in the dataset.

        """
        if self.data_format == Dataset.TABLES:
            with open_hdf_store(self.file_path, "r") as f:
                return list(f.keys())
        elif self.data_format in (Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS):
            import h5py

            with h5py.File(self.file_path, "r") as f:
                return list(f.keys())
        elif self.data_format == Dataset.FLAT_FILE:
            return pd.read_csv(self.file_path, nrows=0).columns.tolist()
        else:
            msg = f"Invalid data format {self.data_format} for dataset {self.label}."
            raise ValueError(msg)

    def __getattr__(
        self, name: str
    ) -> "h5py.File | np.ndarray | pd.DataFrame | pd.HDFStore":
        """Load the key ``name``, so that a dataset's keys can be read as attributes.

        This returns ``self.load(name)``. In the ``TIME_PERIOD_ARRAYS`` format a
        variable's key holds a group of arrays, one per time period, so
        ``dataset.salary`` returns the group's time period names, not the
        variable's values. A name that starts with an underscore raises
        ``AttributeError`` instead.

        Args:
            name (str): The key to access.

        Returns:
            Union[np.array, pd.DataFrame]: The dataset.

        """
        # Refuse to interpret introspection/dunder attribute lookups as
        # dataset-key loads. Without this guard, a typo or a debugger
        # ``hasattr(ds, ...)`` / ``repr(ds)`` / ``copy.deepcopy(ds)`` /
        # ``pickle.dumps(ds)`` probe triggers a real H5 / CSV load (and
        # in the ``FLAT_FILE`` + ``url`` pipeline, a network download)
        # and can leak an open ``h5py.File`` — see bug H8.
        if name.startswith(("_", "__")):
            msg = f"{type(self).__name__!s} has no attribute {name!r}"
            raise AttributeError(msg)
        return self.load(name)

    def store_file(self, file_path: str) -> None:
        """Move a file to the dataset's file path.

        Args:
            file_path (str): The file path to move.

        Raises:
            FileNotFoundError: If no file exists at ``file_path``.

        """
        file_path = Path(file_path)
        if not file_path.exists():
            msg = f"File {file_path} does not exist."
            raise FileNotFoundError(msg)
        shutil.move(file_path, self.file_path)

    def download(self, url: str | None = None, version: str | None = None) -> None:
        """Download the dataset's file from a URL.

        A ``release://``, ``gs://`` or HTTP URL's file is saved at the dataset's
        file path. An ``hf://`` URL's file is saved at its path in the
        repository, inside the folder of the dataset's file: unless that path
        is the dataset file's own name, the dataset's file is not written.

        Args:
            url (str): The url to download. Defaults to the dataset's ``url``.
            version (str): The revision (Hugging Face) or generation (Google
                Cloud Storage) to download when ``url`` names none. Not used
                for other URLs.

        """
        import requests

        if url is None:
            url = self.url

        if "POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN" not in os.environ:
            auth_headers = {}
        else:
            auth_headers = {
                "Authorization": "token "
                f"{os.environ['POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN']}",
            }

        # "release://" is a special protocol for downloading from GitHub releases
        # e.g. release://policyengine/policyengine-us/cps-2023/cps_2023.h5
        # release://org/repo/release_tag/file_path
        # Use the GitHub API to get the download URL for the release asset

        if url.startswith("release://"):
            # ``release://org/repo/tag/file-with/possibly/slashes`` —
            # only split out the first 4 segments; everything after the
            # tag is the (possibly-nested) file path (bug M10).
            org, repo, release_tag, file_path = url[len("release://") :].split("/", 3)
            url = (
                f"https://api.github.com/repos/{org}/{repo}/releases/tags/{release_tag}"
            )
            response = requests.get(url, headers=auth_headers, timeout=60)
            if response.status_code != _HTTP_STATUS_OK:
                msg = f"Invalid response code {response.status_code} for url {url}."
                raise ValueError(msg)
            assets = response.json()["assets"]
            for asset in assets:
                if asset["name"] == file_path:
                    url = asset["url"]
                    break
            else:
                msg = (
                    f"File {file_path} not found in release {release_tag} "
                    f"of {org}/{repo}."
                )
                raise ValueError(msg)
        elif url.startswith("hf://"):
            owner_name, model_name, file_name, hf_version = parse_hf_url(url)
            self.download_from_huggingface(
                owner_name, model_name, file_name, hf_version or version
            )
            return
        elif url.startswith("gs://"):
            bucket, file_path, gs_version = parse_gs_url(url)
            print(  # noqa: T201  # transfer progress on standard error, which users read
                f"Downloading from GCS gs://{bucket}/{file_path}",
                file=sys.stderr,
            )
            download_gcs_file(
                bucket=bucket,
                file_path=file_path,
                version=gs_version or version,
                local_path=str(self.file_path),
            )
            return

        response = requests.get(
            url,
            headers={
                "Accept": "application/octet-stream",
                **auth_headers,
            },
            # Add a generous timeout so a stalled remote endpoint can't
            # hang the caller indefinitely (bug M11).
            timeout=300,
        )

        if response.status_code != _HTTP_STATUS_OK:
            msg = f"Invalid response code {response.status_code} for url {url}."
            raise ValueError(msg)

        atomic_write(self.file_path, response.content)

    def upload(self, url: str | None = None) -> None:
        """Upload the dataset to a URL.

        Only ``hf://`` and ``gs://`` URLs upload anything: any other URL does
        nothing.

        Args:
            url (str): The url to upload.

        """
        if url is None:
            url = self.url

        if url.startswith("hf://"):
            owner_name, model_name, file_name, _ = parse_hf_url(url)
            self.upload_to_huggingface(owner_name, model_name, file_name)
        elif url.startswith("gs://"):
            bucket, file_path, _ = parse_gs_url(url)
            print(  # noqa: T201  # transfer progress on standard error, which users read
                f"Uploading to GCS gs://{bucket}/{file_path}",
                file=sys.stderr,
            )
            upload_gcs_file(
                bucket=bucket,
                file_path=file_path,
                local_path=str(self.file_path),
            )

    def remove(self) -> None:
        """Remove the dataset's file from disk, if it exists."""
        if self.exists:
            self.file_path.unlink()

    @staticmethod
    def from_file(file_path: str, time_period: str | None = None) -> "Dataset":
        """Create a dataset from a file.

        Args:
            file_path (str): The file path to create the dataset from.
            time_period (str): The dataset's time period. For an HDF5 file of
                arrays by time period, the first time period stored under the
                file's first key replaces it.

        Returns:
            Dataset: The dataset.

        """
        file_path = Path(file_path)

        # If it's a h5 file, check the first key

        if file_path.suffix == ".h5":
            import h5py

            with h5py.File(file_path, "r") as f:
                keys = list(f.keys())
                first_key = keys[0]
                first_value = f[first_key]
                if isinstance(first_value, h5py.Dataset):
                    data_format = Dataset.ARRAYS
                else:
                    data_format = Dataset.TIME_PERIOD_ARRAYS
                    subkeys = list(first_value.keys())
                    if len(subkeys) > 0:
                        time_period = subkeys[0]
        else:
            data_format = Dataset.FLAT_FILE
        return type(
            "Dataset",
            (Dataset,),
            {
                "name": file_path.stem,
                "label": file_path.stem,
                "data_format": data_format,
                "file_path": file_path,
                "time_period": time_period,
            },
        )()

    @staticmethod
    def from_dataframe(
        dataframe: pd.DataFrame,
        time_period: str | None = None,
        root_tables: dict[str, pd.DataFrame] | None = None,
        missing: str = "error",
    ) -> "Dataset":
        """Create a dataset from a DataFrame.

        Args:
            dataframe: One row per person.
            time_period: The period of columns that name none.
            root_tables: A table for each root entity, by entity key (see
                `Dataset.root_tables`).
            missing: What a missing value in a root table means (see
                `Dataset.missing`).

        Returns:
            Dataset: The dataset.

        """
        return type(
            "Dataset",
            (Dataset,),
            {
                "name": "dataframe",
                "label": "DataFrame",
                "data_format": Dataset.FLAT_FILE,
                "file_path": "dataframe",
                "time_period": time_period,
                "root_tables": root_tables,
                "missing": missing,
                "load": lambda _self: dataframe,
            },
        )()

    def upload_to_huggingface(
        self, owner_name: str, model_name: str, file_name: str
    ) -> None:
        """Upload the dataset to HuggingFace.

        Args:
            owner_name (str): The owner name.
            model_name (str): The model name.
            file_name (str): The path of the file in the repository.

        """
        from huggingface_hub import HfApi

        print(  # noqa: T201  # transfer progress on standard error, which users read
            f"Uploading to HuggingFace {owner_name}/{model_name}/{file_name}",
            file=sys.stderr,
        )

        token = get_or_prompt_hf_token()
        api = HfApi()

        api.upload_file(
            path_or_fileobj=self.file_path,
            path_in_repo=file_name,
            repo_id=f"{owner_name}/{model_name}",
            repo_type="model",
            token=token,
        )

    def download_from_huggingface(
        self,
        owner_name: str,
        model_name: str,
        file_name: str,
        version: str | None = None,
    ) -> None:
        """Download the dataset from HuggingFace.

        Args:
            owner_name (str): The owner name.
            model_name (str): The model name.
            file_name (str): The path of the file in the repository. The file
                is saved at that path in the folder of the dataset's file.
            version (str): The revision to download (a branch, tag or commit
                hash). Defaults to the repository's default revision.

        """
        print(  # noqa: T201  # transfer progress on standard error, which users read
            f"Downloading from HuggingFace {owner_name}/{model_name}/{file_name}",
            file=sys.stderr,
        )

        download_huggingface_dataset(
            repo=f"{owner_name}/{model_name}",
            repo_filename=file_name,
            version=version,
            local_dir=self.file_path.parent,
        )
