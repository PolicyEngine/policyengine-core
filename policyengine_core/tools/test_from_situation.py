"""Write a YAML test file whose input is a given situation."""

import json
from pathlib import Path

import numpy as np
import yaml


def generate_test_from_situation(situation: dict, file_path: str) -> None:
    """Generate a test from a situation.

    The test is written as YAML to ``file_path``, replacing any file there: a
    list holding one test, with ``situation`` as its ``input`` and an empty
    ``output``.

    Args:
        situation (dict): The situation to generate the test from.
        file_path (str): The path of the YAML file to write.

    """
    yaml_contents = [
        {
            "input": situation,
            "output": {},
        }
    ]

    with Path(file_path).open("w+") as f:
        yaml.dump(yaml_contents, f)
