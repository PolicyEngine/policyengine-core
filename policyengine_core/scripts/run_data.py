import importlib
from argparse import ArgumentParser
from typing import List

import pandas as pd

from policyengine_core.data.dataset import Dataset
from policyengine_core.scripts import detect_country_package


def dataset_summary(datasets: list[Dataset]) -> str:
    df = pd.DataFrame(
        {
            "Label": [ds.label for ds in datasets],
            "Stored": ["✓" if ds.exists else "" for ds in datasets],
        },
        index=[ds.name for ds in datasets],
    )
    df = df.sort_values(by=list(df.columns[::-1]), ascending=False)
    try:
        return df.to_markdown(tablefmt="pretty")
    except ImportError:  # pandas uses the optional tabulate package for Markdown
        return df.to_string()


def main(parser: ArgumentParser) -> None:
    # Get arguments as well as kwargs
    args, extra_args = parser.parse_known_args()

    country_package = args.country_package

    if country_package is None:
        country_package = detect_country_package("DATASETS")

    datasets: list[Dataset] = importlib.import_module(country_package).DATASETS

    if args.dataset == "datasets" and args.action == "list":
        print(dataset_summary(datasets))  # noqa: T201  # the data command's output, which users read
        return
    dataset_by_name = {dataset.name: dataset for dataset in datasets}
    dataset = dataset_by_name[args.dataset]

    if args.action == "generate":
        dataset.generate(*extra_args)
    elif args.action == "download":
        dataset.download(*extra_args)
    elif args.action == "upload":
        dataset.upload(*extra_args)
    elif args.action == "remove":
        dataset.remove(*extra_args)
    elif args.action == "list":
        years = dataset.years
        if len(years) == 0:
            print("No saved datasets.")  # noqa: T201  # the data command's output, which users read
        else:
            print("Saved datasets:")  # noqa: T201  # the data command's output, which users read
            for year in years:
                filepath = dataset.file(year).absolute()
                print("  * " + filepath.name + "  | " + str(filepath.absolute()))  # noqa: T201  # the data command's output, which users read
    else:
        msg = f"Action {args.action} not recognised."
        raise ValueError(msg)
