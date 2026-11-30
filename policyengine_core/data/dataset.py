from pathlib import Path
from typing import Dict, Union, List
import h5py
import numpy as np
import pandas as pd
import shutil
import requests
import os
import tempfile
from policyengine_core.tools.hugging_face import *
from policyengine_core.tools.google_cloud import (
    parse_gs_url,
    download_gcs_file,
    upload_gcs_file,
)
import sys
from policyengine_core.tools.win_file_manager import WindowsAtomicFileManager


def atomic_write(file: Path, content: bytes) -> None:
    """
    Atomically update the target file with the content. Any existing file will be unlinked rather than overritten.

    Implemented by
    1. Downloading the file to a temporary file with a unique name
    2. renaming (not copying) the file to the target name so that the operation is atomic (either the file is there or it's not, no partial file)

    If a process is reading the original file when a new file is renamed, that should relink the file, not clear and overwrite the old one so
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
                os.rename(f.name, file.absolute().as_posix())
            except:
                f.delete = True
                f.close()
                raise


class Dataset:
    """The `Dataset` class is a base class for datasets used directly or indirectly for microsimulation models.
    A dataset defines a generation function to create it from other data, and this class provides common features
    like storage, metadata and loading."""

    name: str = None
    """The name of the dataset. This is used to generate filenames and is used as the key in the `datasets` dictionary."""
    label: str = None
    """The label of the dataset. This is used for logging and is used as the key in the `datasets` dictionary."""
    data_format: str = None
    """The format of the dataset. This can be either `Dataset.ARRAYS`, `Dataset.TIME_PERIOD_ARRAYS`, `Dataset.TABLES` or `Dataset.FLAT_FILE`. If `Dataset.ARRAYS`, the dataset is stored as a collection of arrays. If `Dataset.TIME_PERIOD_ARRAYS`, the dataset is stored as a collection of arrays, with one array per time period. If `Dataset.TABLES`, the dataset is stored as a collection of tables (DataFrames). If `Dataset.FLAT_FILE`, the dataset is stored as a single CSV file (DataFrame)."""
    file_path: Path = None
    """The path to the dataset file. This is used to load the dataset from a file."""
    time_period: str = None
    """The time period of the dataset. This is used to automatically enter the values in the correct time period if the data type is `Dataset.ARRAYS`."""
    url: str = None
    """The URL to download the dataset from. This is used to download the dataset if it does not exist."""

    # Data formats
    TABLES = "tables"
    ARRAYS = "arrays"
    TIME_PERIOD_ARRAYS = "time_period_arrays"
    FLAT_FILE = "flat_file"

    _table_cache: Dict[str, pd.DataFrame] = None

    def __init__(self, require: bool = False):
        # Setup dataset
        if self.file_path is None:
            raise ValueError(
                "Dataset file_path must be specified in the dataset class definition."
            )
        elif isinstance(self.file_path, str):
            self.file_path = Path(self.file_path)

        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        assert self.name, (
            "You tried to instantiate a Dataset object, but no name has been provided."
        )
        assert self.label, (
            "You tried to instantiate a Dataset object, but no label has been provided."
        )

        assert self.data_format in [
            Dataset.TABLES,
            Dataset.ARRAYS,
            Dataset.TIME_PERIOD_ARRAYS,
            Dataset.FLAT_FILE,
        ], (
            f"You tried to instantiate a Dataset object, but your data_format attribute is invalid ({self.data_format})."
        )

        self._table_cache = {}

        if not self.exists and require:
            if self.url is not None:
                self.download()
            else:
                self.generate()

    def load(
        self, key: str = None, mode: str = "r"
    ) -> Union[h5py.File, np.array, pd.DataFrame, pd.HDFStore]:
        """Loads the dataset for a given year, returning a H5 file reader. You can then access the
        dataset like a dictionary (e.g.e Dataset.load(2022)["variable"]).

        Args:
            key (str, optional): The key to load. Defaults to None.
            mode (str, optional): The mode to open the file with. Defaults to "r".

        Returns:
            Union[h5py.File, np.array, pd.DataFrame, pd.HDFStore]: The dataset.
        """
        file = self.file_path
        if self.data_format in (Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS):
            if key is None:
                # If no key provided, return the basic H5 reader.
                return h5py.File(file, mode=mode)
            else:
                # If key provided, return only the values requested.
                with h5py.File(file, mode=mode) as f:
                    values = np.array(f[key])
                return values
        elif self.data_format == Dataset.TABLES:
            if key is None:
                # Non-openfisca datasets are assumed to be of the format (table name: [table], ...).
                return pd.HDFStore(file)
            else:
                if key in self._table_cache:
                    return self._table_cache[key]
                # If a table name is provided, return that table.
                with pd.HDFStore(file) as f:
                    values = f[key]
                self._table_cache[key] = values
                return values
        elif self.data_format == Dataset.FLAT_FILE:
            if key is None:
                return pd.read_csv(file)
            else:
                raise ValueError(
                    "You tried to load a key from a flat file dataset, but flat file datasets do not support keys."
                )
        else:
            raise ValueError(
                f"Invalid data format {self.data_format} for dataset {self.label}."
            )

    def save(self, key: str, values: Union[np.array, pd.DataFrame]):
        """Overwrites the values for `key` with `values`.

        Args:
            key (str): The key to save.
            values (Union[np.array, pd.DataFrame]): The values to save.
        """
        file = self.file_path
        if self.data_format in (Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS):
            with h5py.File(file, "a") as f:
                # Overwrite if existing
                if key in f:
                    del f[key]
                f.create_dataset(key, data=values)
        elif self.data_format == Dataset.TABLES:
            with pd.HDFStore(file, "a") as f:
                f.put(key, values)
            self._table_cache = {}
        elif self.data_format == Dataset.FLAT_FILE:
            values.to_csv(file, index=False)
        else:
            raise ValueError(
                f"Invalid data format {self.data_format} for dataset {self.label}."
            )

    def save_dataset(self, data, file_path: str = None) -> None:
        """Writes a complete dataset to disk.

        Args:
            data: The data to save.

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
            for table_name, dataframe in data.items():
                self.save(table_name, dataframe)
        elif self.data_format == Dataset.TIME_PERIOD_ARRAYS:
            with h5py.File(file, "w") as f:
                for variable, values in data.items():
                    for time_period, value in values.items():
                        key = f"{variable}/{time_period}"
                        # Overwrite if existing
                        if key in f:
                            del f[key]
                        try:
                            f.create_dataset(key, data=value)
                        except:
                            raise ValueError(
                                f"Could not save {key} to {file}. The value is {value}."
                            )
        elif self.data_format == Dataset.ARRAYS:
            with h5py.File(file, "a" if file.exists() else "w") as f:
                for variable, value in data.items():
                    # Overwrite if existing
                    if variable in f:
                        del f[variable]
                    try:
                        f.create_dataset(variable, data=value)
                    except:
                        raise ValueError(
                            f"Could not save {variable} to {file}. The value is {value}."
                        )
        elif self.data_format == Dataset.FLAT_FILE:
            data.to_csv(file, index=False)

    def load_dataset(
        self,
    ):
        """Loads a complete dataset from disk.

        Returns:
            Dict[str, Dict[str, Sequence]]: The dataset.
        """
        file = self.file_path
        if self.data_format == Dataset.TABLES:
            with pd.HDFStore(file) as f:
                data = {table_name: f[table_name] for table_name in f.keys()}
        elif self.data_format == Dataset.TIME_PERIOD_ARRAYS:
            with h5py.File(file, "r") as f:
                data = {}
                for variable in f.keys():
                    data[variable] = {}
                    for time_period in f[variable].keys():
                        key = f"{variable}/{time_period}"
                        data[variable][time_period] = np.array(f[key])
        elif self.data_format == Dataset.ARRAYS:
            with h5py.File(file, "r") as f:
                data = {variable: np.array(f[variable]) for variable in f.keys()}
        return data

    def generate(self):
        """Generates the dataset for a given year (all datasets should implement this method).

        Raises:
            NotImplementedError: If the function has not been overriden.
        """
        raise NotImplementedError(
            f"You tried to generate the dataset for {self.label}, but no dataset generation implementation has been provided for {self.label}."
        )

    @property
    def exists(self) -> bool:
        """Checks whether the dataset exists.

        Returns:
            bool: Whether the dataset exists.
        """
        return self.file_path.exists()

    @property
    def variables(self) -> List[str]:
        """Returns the variables in the dataset.

        Returns:
            List[str]: The variables in the dataset.
        """
        if self.data_format == Dataset.TABLES:
            with pd.HDFStore(self.file_path) as f:
                return list(f.keys())
        elif self.data_format in (Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS):
            with h5py.File(self.file_path, "r") as f:
                return list(f.keys())
        elif self.data_format == Dataset.FLAT_FILE:
            return pd.read_csv(self.file_path, nrows=0).columns.tolist()
        else:
            raise ValueError(
                f"Invalid data format {self.data_format} for dataset {self.label}."
            )

    def __getattr__(self, name):
        """Allows the dataset to be accessed like a dictionary.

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
        if name.startswith("_") or name.startswith("__"):
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
        return self.load(name)

    def store_file(self, file_path: str):
        """Moves a file to the dataset's file path.

        Args:
            file_path (str): The file path to move.
        """

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} does not exist.")
        shutil.move(file_path, self.file_path)

    def download(self, url: str = None, version: str = None) -> None:
        """Downloads a file to the dataset's file path.

        Args:
            url (str): The url to download.
        """

        if url is None:
            url = self.url

        if "POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN" not in os.environ:
            auth_headers = {}
        else:
            auth_headers = {
                "Authorization": f"token {os.environ['POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN']}",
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
            if response.status_code != 200:
                raise ValueError(
                    f"Invalid response code {response.status_code} for url {url}."
                )
            assets = response.json()["assets"]
            for asset in assets:
                if asset["name"] == file_path:
                    url = asset["url"]
                    break
            else:
                raise ValueError(
                    f"File {file_path} not found in release {release_tag} of {org}/{repo}."
                )
        elif url.startswith("hf://"):
            owner_name, model_name, file_name, hf_version = parse_hf_url(url)
            self.download_from_huggingface(
                owner_name, model_name, file_name, hf_version or version
            )
            return
        elif url.startswith("gs://"):
            bucket, file_path, gs_version = parse_gs_url(url)
            print(
                f"Downloading from GCS gs://{bucket}/{file_path}",
                file=sys.stderr,
            )
            downloaded_path = download_gcs_file(
                bucket=bucket,
                file_path=file_path,
                version=gs_version or version,
                local_path=str(self.file_path),
            )
            return
        else:
            url = url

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

        if response.status_code != 200:
            raise ValueError(
                f"Invalid response code {response.status_code} for url {url}."
            )

        atomic_write(self.file_path, response.content)

    def upload(self, url: str = None):
        """Uploads the dataset to a URL.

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
            print(
                f"Uploading to GCS gs://{bucket}/{file_path}",
                file=sys.stderr,
            )
            upload_gcs_file(
                bucket=bucket,
                file_path=file_path,
                local_path=str(self.file_path),
            )

    def remove(self):
        """Removes the dataset from disk."""
        if self.exists:
            self.file_path.unlink()

    @staticmethod
    def from_file(file_path: str, time_period: str = None):
        """Creates a dataset from a file.

        Args:
            file_path (str): The file path to create the dataset from.

        Returns:
            Dataset: The dataset.
        """
        file_path = Path(file_path)

        # If it's a h5 file, check the first key

        if file_path.suffix == ".h5":
            with h5py.File(file_path, "r") as f:
                first_key = list(f.keys())[0]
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
        dataset = type(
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

        return dataset

    @staticmethod
    def from_dataframe(dataframe: pd.DataFrame, time_period: str = None):
        """Creates a dataset from a person-level DataFrame.

        Each row is one person. A column named ``variable__period`` holds that
        variable for that period, and a column named ``variable`` holds it for
        ``time_period``. An exact registered name takes precedence over splitting
        at the last ``__``. Variables defined for all time accept any period,
        and ``Simulation.to_input_dataframe`` spells theirs ``ETERNITY``.

        Each row also says which group the person belongs to, through a
        ``person_{entity}_id`` or ``{entity}_id`` column for every group entity.
        A ``person_id`` column is optional, and rows number people without one.
        A group variable reads its value from the first member's row.

        Period exports reserve ``person_id__STRUCTURE`` for person labels and
        ``person_{entity}_id__STRUCTURE`` for group positions. They repeat the
        group label in ``{entity}_id__STRUCTURE`` and give each person's role key
        in ``person_{entity}_role__STRUCTURE``. These columns take precedence
        when building the population. Their values never become variable inputs.
        A group needs a member row to appear in the file.

        Args:
            dataframe (pd.DataFrame): The person-level data.
            time_period (str, optional): The period of unsuffixed columns.

        Returns:
            Dataset: The dataset.
        """
        dataset = type(
            "Dataset",
            (Dataset,),
            {
                "name": "dataframe",
                "label": "DataFrame",
                "data_format": Dataset.FLAT_FILE,
                "file_path": "dataframe",
                "time_period": time_period,
                "load": lambda self: dataframe,
            },
        )()

        return dataset

    def upload_to_huggingface(self, owner_name: str, model_name: str, file_name: str):
        """Uploads the dataset to HuggingFace.

        Args:
            owner_name (str): The owner name.
            model_name (str): The model name.
        """

        print(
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
        version: str = None,
    ):
        """Downloads the dataset from HuggingFace.

        Args:
            owner_name (str): The owner name.
            model_name (str): The model name.
        """

        print(
            f"Downloading from HuggingFace {owner_name}/{model_name}/{file_name}",
            file=sys.stderr,
        )

        download_huggingface_dataset(
            repo=f"{owner_name}/{model_name}",
            repo_filename=file_name,
            version=version,
            local_dir=self.file_path.parent,
        )
