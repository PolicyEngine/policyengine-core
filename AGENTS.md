# Agent Instructions

These instructions apply repository-wide. The Rules section at the end is
generated from `rules/registry.toml`. Change a rule in the registry, never in
this file.

## Skills system

Canonical AI-facing engineering skills live under `docs/engineering/skills/`.
Use those files as the source of truth across Codex, Claude, Copilot, and other
AI tools.

When adding, moving, or reviewing tests, read
`docs/engineering/skills/testing.md`.

When writing or reviewing a formula, read
`docs/engineering/skills/formula-rules.md`.

Before a package built on core replaces one of core's methods, assigns onto one of
its classes or uses one of its private or core-internal names, read
`docs/engineering/skills/usage-rules.md`.

When reviewing changes to public APIs, architecture, documentation, or generated
artifacts, read `docs/engineering/skills/documentation_review.md`.

Before adding, changing, relaxing or removing a rule, a checker's
configuration, or a CI job that enforces one, read
`docs/engineering/skills/rules-registry.md`.

Before changing how parameters are read, written, copied or cached, read
`docs/engineering/skills/parameter_caches.md`.

When the Pyright check fails, or before changing the Pyright settings, its
baseline or its pinned version, read `docs/engineering/skills/type-checking.md`.

Before deprecating or removing a name that code outside core may use, read
`docs/engineering/skills/deprecations.md`.

Before adding a method or property to a public class, calling a method of one core
class from another, or marking a method `@internal`, read
`docs/engineering/skills/public-names.md`.

## GitHub PRs

Read `docs/engineering/skills/github-prs.md` before opening, replacing, or
sharing any pull request.

Before creating or sharing any PR, all developers and agents must:

1. Confirm the target remote is the canonical repository:
   `gh repo view PolicyEngine/policyengine-core --json nameWithOwner`.
2. Add a towncrier changelog fragment in `changelog.d/` using the format
   documented in `docs/engineering/skills/github-prs.md`.
3. Push the branch to `PolicyEngine/policyengine-core`.
4. Create the PR against `master`.
5. Verify the PR head repository before reporting it.

If you cannot push to the canonical repository, stop and ask for access. Do not
open a fork PR as a fallback unless the user explicitly asks for one.

Every PR's description starts with `Fixes #ISSUE_NUMBER`, naming an open issue
in this repository; the `PR description` job fails otherwise, except for a PR
Dependabot opens. Never name an issue that a `[rule.downgrade]` in
`rules/registry.toml` names: see `docs/engineering/skills/github-prs.md`.
Agents never bypass branch rules (for example with `gh pr merge --admin`).

Run `make install` once per clone, and in each new worktree: it turns on the
git hooks in `.githooks`, which run `make quality` before each commit and each
merge commit. Stage everything the commit needs first, since the hook stops a
commit while the working tree holds unstaged changes or untracked files. See
"make quality" in `docs/engineering/skills/rules-registry.md`.

After opening a PR, wait for the bot comments that say whether the PR breaks
any policyengine-us or policyengine-uk tests, and include their results when
you report the PR. See the country package compatibility section of
`docs/engineering/skills/github-prs.md`.

## Rules

<!-- BEGIN GENERATED: rules (policyengine-core rules render) -->

Every rule for this repository lives in `rules/registry.toml` and is rendered,
with its enforcement and gaps, in `docs/generated/rules.md`. Blocking rules
fail CI. Doc-only rules are not checked automatically, so follow them yourself.
To add or change a rule, read `docs/engineering/skills/rules-registry.md`.

### Code quality

- Checked: `core.quality.ci-cd-scripts-ruff-exemptions`, `core.quality.command-line-scripts-ruff-exemptions`, `core.quality.diff-coverage`, `core.quality.every-package-type-checked`, `core.quality.inline-suppressions-only-shrink`, `core.quality.make-quality`, `core.quality.no-class-name-tests`, `core.quality.no-country-names`, `core.quality.no-network-at-import`, `core.quality.no-returned-exceptions`, `core.quality.package-imports`, `core.quality.pre-commit-hook`, `core.quality.public-names-snapshot`, `core.quality.pyright`, `core.quality.python-file-length`, `core.quality.ruff-baseline-flake8-annotations`, `core.quality.ruff-baseline-flake8-bandit`, `core.quality.ruff-baseline-flake8-boolean-trap`, `core.quality.ruff-baseline-flake8-bugbear`, `core.quality.ruff-baseline-flake8-builtins`, `core.quality.ruff-baseline-flake8-comprehensions`, `core.quality.ruff-baseline-flake8-errmsg`, `core.quality.ruff-baseline-flake8-import-conventions`, `core.quality.ruff-baseline-flake8-logging-format`, `core.quality.ruff-baseline-flake8-pytest-style`, `core.quality.ruff-baseline-flake8-return`, `core.quality.ruff-baseline-flake8-self`, `core.quality.ruff-baseline-flake8-simplify`, `core.quality.ruff-baseline-flake8-unused-arguments`, `core.quality.ruff-baseline-flake8-use-pathlib`, `core.quality.ruff-baseline-mccabe`, `core.quality.ruff-baseline-pandas-vet`, `core.quality.ruff-baseline-pep8-naming`, `core.quality.ruff-baseline-pycodestyle-errors`, `core.quality.ruff-baseline-pydocstyle`, `core.quality.ruff-baseline-pyflakes`, `core.quality.ruff-baseline-pylint`, `core.quality.ruff-baseline-pyupgrade`, `core.quality.ruff-baseline-ruff-specific-rules`, `core.quality.ruff-baseline-tryceratops`, `core.quality.ruff-baselines-tests-pass`, `core.quality.ruff-format`, `core.quality.ruff-lint`, `core.quality.rules-engine-ruff-exemptions`, `core.quality.rules-engine-tests-ruff-exemptions`, `core.quality.rules-tool-tests-pass`, `core.quality.suppressions-explained`, `core.quality.tests-assert`, `core.quality.tests-country-package-conventions`, `core.quality.tests-pass`, `core.quality.tests-ruff-exemptions`, `core.quality.tests-stay-off-the-network`, `core.quality.unittest-ruff-exemptions`

### CI workflows and scripts

- Checked: `core.ci.composite-action-run-is-one-command`, `core.ci.multiline-run-is-script`, `core.ci.python-workflow-scripts-tested`, `core.ci.required-checks`, `core.ci.shell-scripts-pass-shellcheck`, `core.ci.test-failures-fail-the-test-job`, `core.ci.test-job-runs-each-python`, `core.ci.workflow-scripts-tested`, `core.ci.workflows-pass-actionlint`

### Process and repository hygiene

- Checked: `core.agents.adapters-point-to-agents-md`, `core.process.changelog-fragment`, `core.process.pr-tracking-issue`, `core.process.rules-registry`
- `core.process.agents-never-bypass`: Agents never bypass branch rules, even with admin credentials: no gh pr merge --admin and no bypass option; a blocked merge is reported to a person. (doc-only, not checked: follow it yourself)
- `core.process.agents-suppress-as-last-resort`: Agents add an inline suppression (noqa, type: ignore or pyright: ignore) only when neither a code change nor a checker setting removes the finding, and a pull request lists every inline suppression it adds, with the reason. That each suppression names its codes and gives its reason is the mechanical rule core.quality.suppressions-explained, and that their number never grows, except up to a maximum a person recorded on the base branch, is core.quality.inline-suppressions-only-shrink. (doc-only, not checked: follow it yourself)

### Dependencies

- Checked: `core.dependencies.declared-and-used`, `core.dependencies.dependabot-relock`, `core.dependencies.install-from-lock`, `core.dependencies.lock-committed`, `core.dependencies.test-from-lock`, `core.dependencies.uv-version-pinned`

### Distributions and releases

- Checked: `core.distributions.archive-holds-only-the-package`, `core.distributions.install-check-outside-the-checkout`, `core.distributions.lock-only-merges-release-nothing`, `core.distributions.package-builds`, `core.distributions.release-credentials`, `core.distributions.release-order`, `core.distributions.version-from-fragments`

### Documentation

- Checked: `core.docs.documentation-builds`

### Country package compatibility

- Checked: `core.compatibility.country-smoke-tests`, `core.compatibility.deprecated-names-recorded`, `core.compatibility.policyengine-uk-main-python-tests`, `core.compatibility.policyengine-us-main-python-tests`, `core.compatibility.removed-names-waited`

### Rules included from policyengine-core

- `core.formulas.current-law`: A formula reads current law in one way. A variable's value: `<entity>.current_law(variable, period)`. A parameter's value: `parameters.current_law(period)`. Whether there is a reform to compare with: `simulation.compares_with_current_law`. Only a shared helper function that the package's rules registry names may use `simulation.current_law_simulation()` or `simulation.current_law_system`, to recalculate current law with some inputs held fixed or to compare the two systems' variable definitions. No formula uses `simulation.baseline`, `parameters.baseline`, a system's `.baseline` or an import of the package's own system. Tests use the same calls. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#current-law))
- `core.formulas.population-calls`: A formula, or a function it calls, gets another variable's value from the population it is given, as in `person(variable, period)`. It doesn't call `calculate`, `calculate_add`, `calculate_divide`, `calculate_dataframe` or `map_result` on a simulation, or their short names `calc` and `df`. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#population-calls))
- `core.formulas.branches`: A formula, or a function it calls, doesn't make, read or change a branch of the simulation, and doesn't build, copy or change a simulation or a tax-benefit system. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#branches))
- `core.formulas.stored-values`: A formula, or a function it calls, doesn't read the arrays or the periods that a holder has stored, and a variable doesn't depend on another having been calculated first through `requires_computation_after`. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#stored-values))
- `core.formulas.state-outside-values`: A formula, or a function it calls, doesn't write an attribute on a simulation or a tax-benefit system, or change a variable of its own module. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#state-outside-values))
- `core.formulas.parameters-argument`: A formula reads parameters through its `parameters` argument, and passes it to the functions it calls, instead of through a tax-benefit system. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#parameters-argument))
- `core.formulas.dated-parameters`: A formula, or a function it calls, gives a parameter a date before it reads it. It doesn't read `values_list` or `children`, or go through a parameter node's parts. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#dated-parameters))
- `core.formulas.formula-functions`: A formula, or a function it calls, doesn't take or run another variable's formula as a function. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#formula-functions))
- `core.formulas.variable-definitions`: A formula, or a function it calls, doesn't read a variable's definition, such as whether it is neutralised, and doesn't compare two tax-benefit systems. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#variable-definitions))
- `core.formulas.outside-data`: A formula, or a function it calls, takes its data only from variables and parameters: not from another object attached to the tax-benefit system, from the simulation's dataset, or from a data file. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#outside-data))
- `core.formulas.stores-values`: A formula, or a function it calls, doesn't store or delete a variable's values. It returns its result, and core stores it. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#stores-values))
- `core.formulas.growth`: A formula, or a function it calls, doesn't grow a value by dividing one parameter's values at two dates, or by core's private growth functions. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#growth))
- `core.formulas.supplied-inputs`: A formula, or a function it calls, doesn't ask whether a value was supplied, and doesn't call another function that asks, itself or through its own module's functions. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#supplied-inputs))
- `core.formulas.survey-data`: A formula, or a function it calls, doesn't ask whether the simulation was built from survey data, and doesn't call another function that asks, itself or through its own module's functions. (blocking: check-formulas on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/formula-rules.md#survey-data))
- `core.usage.replaced-methods`: A package's class doesn't define a method or a property in place of a method or a private name of core's class, except a variable's `formula` methods, `TaxBenefitSystem.preprocess_situation`, `Reform.apply` and `Dataset.generate`. It declares what it needs in class attributes instead. (blocking: check-usage on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/usage-rules.md#replaced-methods))
- `core.usage.swapped-functions`: A package doesn't assign onto core's classes, modules or functions, which changes core for every package in the process. (blocking: check-usage on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/usage-rules.md#swapped-functions))
- `core.usage.private-names`: A package doesn't import, read, set or call a name of core's that starts with an underscore. (blocking: check-usage on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/usage-rules.md#private-names))
- `core.usage.core-internal-names`: A package doesn't read, set or call a method or property of core's classes that core marks `@internal`: it is for core's own use, and core may change or remove it in any release. (blocking: check-usage on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/usage-rules.md#core-internal-names))
- `core.usage.deprecated-names`: A package doesn't use what core has deprecated, such as a name, an argument or a parameter key, and imports core's names from its public modules. (blocking: check-usage on `policyengine_core/country_template`, `pr.yaml:quality`; [guide](https://github.com/PolicyEngine/policyengine-core/blob/master/docs/engineering/skills/usage-rules.md#deprecated-names))

<!-- END GENERATED: rules -->
