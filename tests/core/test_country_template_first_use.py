"""Importing the country template builds nothing until a name needs it.

``policyengine_core.country_template`` provides ``system``, ``Simulation``,
``Microsimulation`` and ``DATASETS``. Building them builds a tax-benefit system
and a dataset, and a dataset creates its storage folder in the installed
package, so they are built when one of the four is first read, not when the
package is imported. Each test runs its program in a new Python process,
because pytest's own process has already imported the template.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path


def run_in_new_python(program: str, working_directory: Path) -> dict:
    """Run ``program`` in a new Python process and read the JSON it prints last."""
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        capture_output=True,
        check=False,
        cwd=working_directory,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.splitlines()[-1])


def test_import_builds_nothing(tmp_path):
    result = run_in_new_python(
        """
        import json

        from policyengine_core.data.dataset import Dataset
        from policyengine_core.taxbenefitsystems import TaxBenefitSystem

        built = {"systems": 0, "datasets": 0}
        build_system = TaxBenefitSystem.__init__
        build_dataset = Dataset.__init__

        def count_system(self, *args, **kwargs):
            built["systems"] += 1
            build_system(self, *args, **kwargs)

        def count_dataset(self, *args, **kwargs):
            built["datasets"] += 1
            build_dataset(self, *args, **kwargs)

        TaxBenefitSystem.__init__ = count_system
        Dataset.__init__ = count_dataset

        import policyengine_core.country_template as template

        after_import = dict(built)
        template.Simulation
        print(json.dumps({"after_import": after_import, "after_first_use": built}))
        """,
        tmp_path,
    )

    assert result["after_import"] == {"systems": 0, "datasets": 0}
    assert result["after_first_use"]["systems"] >= 1


def test_import_creates_no_folder(tmp_path):
    result = run_in_new_python(
        """
        import json
        import os
        import pathlib

        import policyengine_core

        def refuse_to_create(folder, *args, **kwargs):
            raise PermissionError(f"The test refuses to create {folder}")

        # Path.mkdir and os.makedirs both call os.mkdir.
        os.mkdir = refuse_to_create
        pathlib.Path.mkdir = refuse_to_create

        import policyengine_core.country_template

        print(json.dumps({"imported": True}))
        """,
        tmp_path,
    )

    assert result == {"imported": True}


def test_the_names_share_one_system(tmp_path):
    result = run_in_new_python(
        """
        import json

        import policyengine_core.country_template as template
        import policyengine_core.simulations as core_simulations
        from policyengine_core.country_template import (
            DATASETS,
            Microsimulation,
            Simulation,
            system,
        )

        names = ("DATASETS", "Microsimulation", "Simulation", "system")
        imported = dict(
            DATASETS=DATASETS,
            Microsimulation=Microsimulation,
            Simulation=Simulation,
            system=system,
        )
        try:
            template.not_a_template_name
        except AttributeError as error:
            unknown_name_error = str(error)
            unknown_name = error.name
            unknown_name_module = error.obj is template
        else:
            unknown_name_error = unknown_name = unknown_name_module = None
        print(
            json.dumps(
                {
                    "same_object_each_read": {
                        name: getattr(template, name) is imported[name]
                        for name in names
                    },
                    "system_is_the_template_system": isinstance(
                        system, template.CountryTaxBenefitSystem
                    ),
                    "simulation_uses_system": (
                        Simulation.default_tax_benefit_system_instance is system
                    ),
                    "microsimulation_uses_system": (
                        Microsimulation.default_tax_benefit_system_instance
                        is system
                    ),
                    "listed_by_dir": {name: name in dir(template) for name in names},
                    "core_classes_kept": [
                        template.CoreSimulation is core_simulations.Simulation,
                        template.CoreMicrosimulation
                        is core_simulations.Microsimulation,
                    ],
                    "unknown_name_error": unknown_name_error,
                    "unknown_name": unknown_name,
                    "unknown_name_module": unknown_name_module,
                }
            )
        )
        """,
        tmp_path,
    )

    assert result == {
        "same_object_each_read": {
            "DATASETS": True,
            "Microsimulation": True,
            "Simulation": True,
            "system": True,
        },
        "system_is_the_template_system": True,
        "simulation_uses_system": True,
        "microsimulation_uses_system": True,
        "listed_by_dir": {
            "DATASETS": True,
            "Microsimulation": True,
            "Simulation": True,
            "system": True,
        },
        "core_classes_kept": [True, True],
        "unknown_name_error": (
            "module 'policyengine_core.country_template' has no attribute"
            " 'not_a_template_name'"
        ),
        # Python's "Did you mean" hint reads these two.
        "unknown_name": "not_a_template_name",
        "unknown_name_module": True,
    }
