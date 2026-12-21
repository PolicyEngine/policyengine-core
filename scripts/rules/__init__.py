"""Rules registry tooling.

The registry in ``rules/registry.toml`` is the single list of rules that govern
this repository. This package validates it, checks that every rule is really
enforced where it claims to be, and renders the human- and agent-facing views.

It must stay standard-library only so it can run in CI jobs that install no
dependencies.

Copied from PolicyEngine/microcosm-emitter at
bde3ff03360d7844b1471b3795f9847500c3b9d8; change it there first. The copy
differs in two places: tests/test_pr_description.py reads the expected rule
id's prefix from this repository's registry instead of naming the emitter's,
and noqa_comments.py also counts type checkers' ignore comments (its docstring
lists the changes).

suppressions.py and its tests come from PolicyEngine/policyengine-api at
7dfc9029923a. Core's changes to them are listed in the module's docstring.

declared_dependencies.py and its tests come from PolicyEngine/policyengine-api
at 0a2e518. Core's changes to them are listed in the module's docstring.

asserting_tests.py, the modules it uses (check_index.py, check_modules.py and
check_bodies.py) and its tests come from PolicyEngine/policyengine-api at
0a2e518. Core's changes to them are listed in asserting_tests.py's docstring.
"""
