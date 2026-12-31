# Engineering Skills

This directory holds the AI-facing engineering skills: guidance on how to work
in this repository. The rules, each with the check that enforces it, live in
`rules/registry.toml`; `rules-registry.md` explains them.

`AGENTS.md` points here instead of duplicating implementation-specific
guidance. Tool-specific instruction files such as `CLAUDE.md` only point to
`AGENTS.md` (rule `core.agents.adapters-point-to-agents-md`). When guidance
changes, update the skill here; when a rule changes, change the registry and
run `policyengine-core rules render`.

Current skills:

- `deprecations.md`: how to deprecate a name with the deprecation helper and
  the record of deprecated names, and when a deprecated public name may be
  removed.
- `documentation_review.md`: model-neutral review checklist for public API,
  architecture, documentation, and generated artifact changes.
- `formula-rules.md`: what a formula may read and change, the 14 shared rules
  that `policyengine-core check-formulas` checks, and how to accept a finding.
- `github-prs.md`: canonical PR workflow, required changelog fragments, PR head
  verification, title conventions, and the policyengine-us and
  policyengine-uk compatibility comments to wait for.
- `parameter_caches.md`: who fills, clears, copies and shares each cache of
  parameter values, and what a new way to write to a parameter has to do.
- `public-names.md`: when a name of core's is public, core-internal or private,
  and the marker `@internal` for a method that only core's own code calls.
- `rules-registry.md`: the rules registry (`rules/registry.toml`), the rules
  tool that checks it, and how to add or change a rule.
- `testing.md`: test placement, fixture scope, command, and environment
  expectations.
- `type-checking.md`: the Pyright check in pull-request CI, its pinned version
  and settings, and how its baseline of tolerated errors only shrinks.
- `usage-rules.md`: which uses of core a package built on it may not add, the
  shared rules that `policyengine-core check-usage` checks, and what to declare
  instead of replacing one of core's methods.
