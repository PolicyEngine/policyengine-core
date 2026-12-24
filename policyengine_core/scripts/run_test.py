"""The ``test`` subcommand: run YAML tests on a country package's tax-benefit system."""

import argparse
import logging
import os
import sys

from policyengine_core.scripts import build_tax_benefit_system
from policyengine_core.tools.test_runner import run_tests


def main(parser: argparse.ArgumentParser) -> None:
    """Run the YAML tests at the given paths, and exit with the tests' result.

    The tax-benefit system is built from the command's country package,
    extensions and reforms. Logging goes to standard output, at the ``DEBUG``
    level with ``--verbose`` and the ``WARNING`` level without it.
    """
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        stream=sys.stdout,
    )

    tax_benefit_system = build_tax_benefit_system(
        args.country_package, args.extensions, args.reforms
    )

    options = {
        "pdb": args.pdb,
        "performance_graph": args.performance_graph,
        "performance_tables": args.performance_tables,
        "verbose": args.verbose,
        "aggregate": args.aggregate,
        "max_depth": args.max_depth,
        "name_filter": args.name_filter,
        "only_variables": args.only_variables,
        "ignore_variables": args.ignore_variables,
        "visualize": args.visualize,
    }

    paths = [os.path.abspath(path) for path in args.path]  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps
    sys.exit(run_tests(tax_benefit_system, paths, options))
