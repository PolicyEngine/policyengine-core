import pkgutil
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import ModuleType

import huggingface_hub
import numpy as np
import pandas as pd
import pytest
import requests

from policyengine_core import country_template
from policyengine_core.country_template.data import CountryTemplateDataset
from policyengine_core.data import Dataset
from policyengine_core.data import dataset as dataset_module
from policyengine_core.scripts import policyengine_command
from policyengine_core.tools.win_file_manager import WindowsAtomicFileManager


def run_data(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["policyengine-core", "data", *args])
    with pytest.raises(SystemExit) as result:
        policyengine_command.main()
    assert result.value.code is None


@pytest.mark.parametrize("has_datasets", [True, False], ids=["installed", "fallback"])
def test_data_selects_a_country_with_datasets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    has_datasets: bool,
) -> None:
    monkeypatch.setattr(CountryTemplateDataset, "file_path", tmp_path / "data.h5")
    first = ModuleType("policyengine_first")
    vars(first).update(CountryTaxBenefitSystem=object, Microsimulation=object)
    countries = [first]
    if has_datasets:
        second = ModuleType("policyengine_second")
        dataset = CountryTemplateDataset()
        dataset.name = "installed_dataset"
        vars(second).update(CountryTaxBenefitSystem=object, DATASETS=[dataset])
        countries.append(second)
    for country in countries:
        monkeypatch.setitem(sys.modules, country.__name__, country)
    modules = [(None, country.__name__, True) for country in countries]
    monkeypatch.setattr(pkgutil, "iter_modules", lambda: modules)

    run_data(monkeypatch, "datasets", "list")
    expected = "installed_dataset" if has_datasets else "country_template_dataset"
    output = capsys.readouterr().out
    assert expected in output
    assert "✓" not in output
    if has_datasets:
        run_data(monkeypatch, "datasets", "list", "-c", country_template.__name__)
        assert "country_template_dataset" in capsys.readouterr().out


def test_template_dataset_storage_tracks_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "template.h5"
    monkeypatch.setattr(CountryTemplateDataset, "file_path", path)
    monkeypatch.setattr(pkgutil, "iter_modules", list)

    run_data(monkeypatch, "country_template_dataset", "generate")
    assert path.is_file()
    run_data(monkeypatch, "datasets", "list")
    assert "✓" in capsys.readouterr().out
    assert country_template.Microsimulation.default_dataset is CountryTemplateDataset


def test_data_lists_one_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "template.h5"
    monkeypatch.setattr(CountryTemplateDataset, "file_path", path)
    monkeypatch.setattr(pkgutil, "iter_modules", list)

    run_data(monkeypatch, "country_template_dataset", "list")
    assert capsys.readouterr().out == "No saved datasets.\n"
    run_data(monkeypatch, "country_template_dataset", "generate")
    capsys.readouterr()
    run_data(monkeypatch, "country_template_dataset", "list")
    assert capsys.readouterr().out == (
        f"Saved datasets:\n  * template.h5  | {path.absolute()}\n"
    )


def test_upload_to_huggingface_sends_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploads: list[dict[str, object]] = []

    class RecordingHfApi:
        def upload_file(self, **arguments: object) -> None:
            uploads.append(arguments)

    monkeypatch.setattr(huggingface_hub, "HfApi", RecordingHfApi)
    monkeypatch.setattr(
        dataset_module, "get_or_prompt_hf_token", lambda: "made-up-token"
    )
    path = tmp_path / "template.h5"
    monkeypatch.setattr(CountryTemplateDataset, "file_path", path)

    CountryTemplateDataset().upload_to_huggingface("owner", "model", "data.h5")

    assert uploads == [
        {
            "path_or_fileobj": path,
            "path_in_repo": "data.h5",
            "repo_id": "owner/model",
            "repo_type": "model",
            "token": "made-up-token",
        }
    ]


def test_download_writes_the_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requested: list[tuple[str, dict[str, object]]] = []

    class Response:
        status_code = 200
        content = b"dataset bytes"

    def get(url: str, **arguments: object) -> Response:
        requested.append((url, arguments))
        return Response()

    monkeypatch.setattr(requests, "get", get)
    path = tmp_path / "template.h5"
    monkeypatch.setattr(CountryTemplateDataset, "file_path", path)

    CountryTemplateDataset().download("https://example.com/data.h5")

    assert path.read_bytes() == b"dataset bytes"
    assert requested == [
        (
            "https://example.com/data.h5",
            {"headers": {"Accept": "application/octet-stream"}, "timeout": 300},
        )
    ]


def test_dataset_class():
    from policyengine_core.data.dataset import Dataset
    from policyengine_core.periods import period

    tmp_folder_path = Path(__file__).parent / "tmp"
    tmp_folder_path.mkdir(exist_ok=True)

    class TestDataset(Dataset):
        name = "test_dataset"
        label = "Test dataset"
        file_path = tmp_folder_path / "test_dataset.h5"
        data_format = Dataset.TIME_PERIOD_ARRAYS

        def generate(self) -> None:
            input_period = period("2022-01")
            self.save_dataset({"salary": {input_period: [100, 200, 300]}})

    test_dataset = TestDataset()
    test_dataset.remove()
    test_dataset.generate()
    assert test_dataset.exists
    test_dataset.remove()
    assert not test_dataset.exists


def test_atomic_write():
    if sys.platform != "win32":
        from policyengine_core.data.dataset import atomic_write

        with NamedTemporaryFile(mode="w") as file:
            file.write("Hello, world\n")
            file.flush()
            # Open the file before overwriting
            with Path(file.name).open() as file_original:
                atomic_write(Path(file.name), b"NOPE\n")

                # Open file descriptor still points to the old node
                assert file_original.readline() == "Hello, world\n"
                # But if I open it again it has the new content
                with Path(file.name).open() as file_updated:
                    assert file_updated.readline() == "NOPE\n"


def test_atomic_write_windows():
    if sys.platform == "win32":
        temp_dir = Path(tempfile.gettempdir())
        temp_files = [temp_dir / f"tempfile_{uuid.uuid4().hex}.tmp" for _ in range(5)]

        managers = [WindowsAtomicFileManager(path) for path in temp_files]

        contents_list = [
            [f"Content_{i}_{j}".encode() for j in range(5)] for i in range(5)
        ]

        check_results = [[] for _ in range(5)]

        threads = []
        for i in range(5):
            thread = threading.Thread(
                target=file_task,
                args=(managers[i], contents_list[i], check_results[i]),
            )
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        for i, results in enumerate(check_results):
            for expected, actual in results:
                assert expected == actual, (
                    f"Mismatch in file {i}: expected {expected}, got {actual}"
                )

        for temp_file in temp_files:
            if temp_file.exists():
                temp_file.unlink()


def file_task(manager, contents, check_results):
    for content in contents:
        manager.write(content)
        actual_content = manager.read().decode()
        expected_content = content.decode()
        check_results.append((expected_content, actual_content))


#: For each format, a small dataset whose names are in alphabetical order,
#: the order h5py and PyTables list a file's names in, whatever order they
#: were written in. ``Dataset.TABLES`` names start with ``/``, as
#: ``pd.HDFStore.keys()`` gives them.
WRITTEN_DATASETS = {
    Dataset.ARRAYS: {
        "age": np.array([30, 40, 50]),
        "income": np.array([1_000.0, 2_500.0, 0.0]),
    },
    Dataset.TIME_PERIOD_ARRAYS: {
        "age": {"2023": np.array([30, 40]), "2024": np.array([31, 41])},
        "income": {"2023": np.array([1_000.0, 0.0]), "2024": np.array([1_100.0, 5.0])},
    },
    Dataset.TABLES: {
        "/household": pd.DataFrame({"household_id": [1, 2], "rent": [500.0, 0.0]}),
        "/person": pd.DataFrame({"person_id": [1, 2, 3], "age": [30, 40, 50]}),
    },
}


def assert_same_names_and_values(loaded: dict, written: dict) -> None:
    """Check that ``loaded`` has ``written``'s names, in its order, and values."""
    assert list(loaded) == list(written)
    for name, value in written.items():
        if isinstance(value, dict):
            assert_same_names_and_values(loaded[name], value)
        elif isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(loaded[name], value)
        else:
            np.testing.assert_array_equal(loaded[name], value)


@pytest.mark.parametrize(
    "data_format",
    list(WRITTEN_DATASETS),
    ids=list(WRITTEN_DATASETS),
)
def test_load_dataset_reads_each_format_in_written_order(
    tmp_path: Path, data_format: str
) -> None:
    if data_format == Dataset.TABLES:
        # pd.HDFStore needs PyTables, which core doesn't depend on.
        pytest.importorskip("tables")

    class WrittenDataset(Dataset):
        name = f"written_{data_format}"
        label = f"Written {data_format}"
        file_path = tmp_path / f"{data_format}.h5"

    WrittenDataset.data_format = data_format
    dataset = WrittenDataset()
    dataset.save_dataset(WRITTEN_DATASETS[data_format])

    loaded = dataset.load_dataset()
    assert isinstance(loaded, dict)
    assert_same_names_and_values(loaded, WRITTEN_DATASETS[data_format])


def test_load_flat_csv(tmp_path: Path):
    path = tmp_path / "people.csv"
    path.write_text("age,salary\n37,1000\n36,500\n")
    dataset = Dataset.from_file(str(path))
    pd.testing.assert_frame_equal(
        dataset.load_dataset(), pd.DataFrame({"age": [37, 36], "salary": [1000, 500]})
    )
