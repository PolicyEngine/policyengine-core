"""The quality checks that only core runs.

Each enforces rules of core's ``rules/registry.toml``. They read the registry
with the rules tool in ``policyengine_core/tools/_rules``, which checks the
registry itself and which other repositories run from the installed package.
Apart from it, they import only the standard library.

These checks and the rules tool started as a copy of the tool in
PolicyEngine/microcosm-emitter at bde3ff03360d7844b1471b3795f9847500c3b9d8 and
are no longer kept in step with it. Until then core's copy differed in three
places: tests/test_pr_description.py reads the expected rule id's prefix from
this repository's registry instead of naming the emitter's; noqa_comments.py
also counts type checkers' ignore comments (its docstring lists the changes);
and a ``[rule.downgrade]`` may record ``max_count``, the highest count a pull
request may raise the rule's count to, which the rules tool reads from the
base branch. Anthony approved that difference on 2026-12-16, so that
policyengine-core's Ruff fix pull requests can add the explained suppressions
he approved.

suppressions.py and its tests come from PolicyEngine/policyengine-api at
7dfc9029923a. Core's changes to them are listed in the module's docstring.

declared_dependencies.py and its tests come from PolicyEngine/policyengine-api
at 0a2e518. Core's changes to them are listed in the module's docstring.

asserting_tests.py, the modules it uses (check_index.py, check_modules.py and
check_bodies.py) and its tests come from PolicyEngine/policyengine-api at
0a2e518. Core's changes to them are listed in asserting_tests.py's docstring.
"""
