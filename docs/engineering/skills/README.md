# Engineering Skills

This directory is the canonical source for AI-facing engineering rules.

`AGENTS.md` points here instead of duplicating implementation-specific
guidance. Tool-specific instruction files such as `CLAUDE.md` only point to
`AGENTS.md` (rule `core.agents.adapters-point-to-agents-md`). When a rule
changes, update the skill here first.

Current skills:

- `documentation_review.md`: model-neutral review checklist for public API,
  architecture, documentation, and generated artifact changes.
- `github-prs.md`: canonical PR workflow, required changelog fragments, PR head
  verification, title conventions, and the policyengine-us compatibility
  comment to wait for.
- `rules-registry.md`: the rules registry (`rules/registry.toml`), the rules
  tool that checks it, and how to add or change a rule.
- `testing.md`: test placement, fixture scope, command, and environment
  expectations.
