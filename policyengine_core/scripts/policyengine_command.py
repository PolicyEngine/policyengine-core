"""The ``policyengine-core`` command-line program.

Its subcommands are ``test`` (run YAML tests), ``data`` (manage a country
package's datasets), ``dependency-map`` (trace which variables read each
parameter and which variables feed which), ``compare-versions`` (compare a
country package's parameters, variables and calculated values under two
environments), ``rules`` (check a repository's ``rules/registry.toml``),
``check-formulas`` (check what a country package's formulas read and change) and
``check-usage`` (list where a package uses core in a way that core doesn't support).
"""

import argparse
import sys
import warnings

from policyengine_core.scripts import add_tax_benefit_system_arguments
from policyengine_core.tools._formula_rules import command as check_formulas
from policyengine_core.tools._rules import command as rules_command
from policyengine_core.tools._usage_check import command as check_usage

"""
    Define the `openfisca` command line interface.
"""


def get_parser() -> argparse.ArgumentParser:
    """Build the command's argument parser, with a subparser for each subcommand."""
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(help="Available commands", dest="command")
    subparsers.required = (
        True  # Can be added as an argument of add_subparsers in Python 3
    )

    def build_test_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser.add_argument(
            "path",
            help="paths (files or directories) of tests to execute",
            nargs="+",
        )
        parser = add_tax_benefit_system_arguments(parser)
        parser.add_argument(
            "-n",
            "--name_filter",
            default=None,
            help="partial name of tests to execute. Only tests with the given "
            "name_filter in their name, file name, or keywords will be run.",
        )
        parser.add_argument(
            "-p",
            "--pdb",
            action="store_true",
            default=False,
            help="drop into debugger on failures or errors",
        )
        parser.add_argument(
            "--performance-graph",
            "--performance",
            action="store_true",
            default=False,
            help="output a performance graph in a 'performance_graph.html' file",
        )
        parser.add_argument(
            "--performance-tables",
            action="store_true",
            default=False,
            help="output performance CSV tables",
        )
        parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            default=False,
            help="increase output verbosity. If specified, output the entire "
            "calculation trace.",
        )
        parser.add_argument(
            "--visualize",
            action="store_true",
            default=False,
            help="output a relationship graph of the variables being tested",
        )
        parser.add_argument(
            "-a",
            "--aggregate",
            action="store_true",
            default=False,
            help="increase output verbosity to aggregate. If specified, output "
            "the avg, max, and min values of the calculation trace. This "
            "flag has no effect without --verbose.",
        )
        parser.add_argument(
            "-d",
            "--max-depth",
            type=int,
            default=None,
            help="set maximal verbosity depth. If specified, output the "
            "calculation trace up to the provided depth. This flag has no "
            "effect without --verbose.",
        )
        parser.add_argument(
            "-o",
            "--only-variables",
            nargs="*",
            default=None,
            help="variables to test. If specified, only test the given variables.",
        )
        parser.add_argument(
            "-i",
            "--ignore-variables",
            nargs="*",
            default=None,
            help="variables to ignore. If specified, do not test the given variables.",
        )

        return parser

    def build_data_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser.add_argument("dataset", help="The dataset to focus on.")
        parser = add_tax_benefit_system_arguments(parser, country_only=True)
        parser.add_argument(
            "action",
            choices=["generate", "download", "upload", "remove", "list"],
            help="The action to perform. Pass any additional options as keyword "
            "arguments.",
        )

        return parser

    def build_dependency_map_parser(
        parser: argparse.ArgumentParser,
    ) -> argparse.ArgumentParser:
        parser = add_tax_benefit_system_arguments(parser, country_only=True)
        parser.add_argument(
            "--population",
            choices=["tests", "microdata", "both"],
            default="tests",
            help="what to trace: the package's YAML tests (default), a "
            "microdata subsample, or both",
        )
        parser.add_argument(
            "--tests-root",
            default=None,
            help="directory of YAML tests to trace (default: <package>/tests)",
        )
        parser.add_argument(
            "--every-test",
            action="store_true",
            help="trace every test, including tests whose output formulas have "
            "already run earlier in their file",
        )
        parser.add_argument(
            "--households", type=int, default=2000, help="microdata subsample size"
        )
        parser.add_argument("--year", type=int, default=2026, help="microdata year")
        parser.add_argument("--output", default="dependency-map.json")
        return parser

    parser_test = subparsers.add_parser("test", help="Run OpenFisca YAML tests")
    parser_test = build_test_parser(parser_test)

    parser_data = subparsers.add_parser("data", help="Manage OpenFisca data")
    parser_data = build_data_parser(parser_data)

    parser_dependency_map = subparsers.add_parser(
        "dependency-map",
        help="Trace which variables read each parameter and which variables feed which",
    )
    parser_dependency_map = build_dependency_map_parser(parser_dependency_map)

    from policyengine_core.tools._version_comparison.command import (  # noqa: PLC0415  # not loaded by import policyengine_core
        add_arguments as add_compare_versions_arguments,
    )

    parser_compare_versions = subparsers.add_parser(
        "compare-versions",
        help="Compare a country package's parameters, variables and calculated "
        "values under two environments",
    )
    add_compare_versions_arguments(parser_compare_versions)

    parser_rules = subparsers.add_parser(
        "rules",
        help="Check, render or guard a repository's rules/registry.toml",
    )
    rules_command.add_arguments(parser_rules)

    parser_check_formulas = subparsers.add_parser(
        "check-formulas",
        help="Check a country package's formulas against core's shared formula rules",
    )
    check_formulas.add_arguments(parser_check_formulas)

    parser_check_usage = subparsers.add_parser(
        "check-usage",
        help="List where a package uses core in a way that core doesn't support",
    )
    check_usage.add_arguments(parser_check_usage)

    return parser


def main() -> None:
    """Run the subcommand named in the command's arguments, and exit with its result."""
    parser = get_parser()

    args, _ = parser.parse_known_args()

    if args.command == "test":
        from policyengine_core.scripts.run_test import (  # noqa: PLC0415  # not loaded by import policyengine_core
            main,
        )

        return sys.exit(main(parser))

    if args.command == "data":
        from policyengine_core.scripts.run_data import (  # noqa: PLC0415  # not loaded by import policyengine_core
            main,
        )

        return sys.exit(main(parser))

    if args.command == "dependency-map":
        from policyengine_core.tools.dependency_map import (  # noqa: PLC0415  # not loaded by import policyengine_core
            main,
        )

        return sys.exit(main(parser))

    if args.command == "compare-versions":
        from policyengine_core.tools._version_comparison.command import (  # noqa: PLC0415  # not loaded by import policyengine_core
            main,
        )

        return sys.exit(main(parser))

    if args.command == "rules":
        # Unlike the other commands, it refuses an argument it doesn't know.
        return sys.exit(rules_command.main(parser.parse_args()))

    if args.command == "check-formulas":
        sys.exit(check_formulas.main(parser.parse_args()))

    if args.command == "check-usage":
        sys.exit(check_usage.main(parser.parse_args()))

    return None


if __name__ == "__main__":
    sys.exit(main())
