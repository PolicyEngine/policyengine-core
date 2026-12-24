"""Rules registry tooling.

The registry in ``rules/registry.toml`` is the single list of rules that govern
this repository. This package validates it, checks that every rule is really
enforced where it claims to be, and renders the human- and agent-facing views.

It must stay standard-library only so it can run in CI jobs that install no
dependencies.

Copied from PolicyEngine/microcosm-emitter at
bde3ff03360d7844b1471b3795f9847500c3b9d8; change it there first. The copy
differs in three places: tests/test_pr_description.py reads the expected rule
id's prefix from this repository's registry instead of naming the emitter's;
noqa_comments.py also counts type checkers' ignore comments (its docstring
lists the changes); and a ``[rule.downgrade]`` may record ``max_count``, the
highest count a pull request may raise the rule's count to, which baseline.py
reads from the base branch (model.py's ``Downgrade``, load.py's
``_read_max_count`` and baseline.py's ``check_baselines``). Anthony approved
that difference on 2026-12-16, without changing the emitter first, so that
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
