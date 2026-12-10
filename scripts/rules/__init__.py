"""Rules registry tooling.

The registry in ``rules/registry.toml`` is the single list of rules that govern
this repository. This package validates it, checks that every rule is really
enforced where it claims to be, and renders the human- and agent-facing views.

It must stay standard-library only so it can run in CI jobs that install no
dependencies.

``suppressions.py`` and its tests come from PolicyEngine/policyengine-api at
7dfc9029923a. Core's changes to them, and to ``noqa_comments.py``, are listed
in each module's docstring.
"""
