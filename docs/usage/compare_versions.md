# Comparing two versions

`policyengine-core compare-versions` runs one country package in two Python
environments, a *baseline* and a *candidate*, and reports every difference in
what the package defines and calculates. Use it to check that a change to core
or to a country package changes no value it should not, or to list exactly
which values it changes.

It runs on your own machine. Each side runs in its own Python process, so the
two sides can hold different versions of core and of the country package.

## Running it

Give the country package and, for each side, either an existing environment
or the packages to install into a new one (built with
[uv](https://docs.astral.sh/uv/), which must be installed):

```bash
policyengine-core compare-versions \
  --country-package policyengine_uk \
  --baseline-install policyengine-core==3.43.0 policyengine-uk==2.182.0 \
  --candidate-python ../policyengine-uk/.venv/bin/python
```

The command writes `report.md` and `report.json` into `--output`
(`version-comparison` by default), with each side's records and logs, and
removes an earlier run's records and reports from that folder first. It
marks the folder as its own with a `.compare-versions` file, and refuses a
folder without that file that holds anything with a name it writes
(`baseline`, `candidate`, `environments`, `plan-*.json`, `report.json` or
`report.md`). It exits with 0 when no counted value differs, 1 when one does,
2 when its arguments cannot be used, 3 when a side could not be set up or
failed and 4 when the command itself failed. Arguments the parser rejects
exit with 2 before the folder is touched.

## What it compares

Choose the parts with `--parts` (all four by default):

`systems`
: Every parameter's dated values and uprating, and every variable's
  definition (entity, period, value type, default, possible values, unit,
  how inputs are split over periods and the like). For each `--reform`, and
  for each true/false parameter at or under a `--switch-on` path, the
  reformed system's parameters and variable definitions wherever either
  side's reform changes them. A `--switch-on` path with no true/false
  parameter at or under it is listed as failed on both sides. Reformed
  systems are built the way the country package's `Simulation(reform=...)`
  builds them, so a package whose system takes no reform
  (policyengine-canada) lists every reform as failed on both sides.

`households`
: The fixed households in a households file, in each of `--years` (2025,
  2026, 2030 and 2035 by default), under current law and each `--reform`.
  Each household is one simulation holding its values for every compared
  year. Every array stored in the simulation, its branches, its current-law
  copy and any clones is compared, with its values kept in the record. A
  branch or clone starts as a copy of the simulation it was made from, so
  its arrays equal to the first simulation's are not recorded again; their
  names are, as one list per simulation, so a difference in which arrays it
  stores is reported for that simulation, without naming the array.

`population`
: A sample of `--population-size` households (1,000 by default) from the
  country package's default dataset, chosen by a hash of `--population-seed`
  and each household ID so both sides choose the same households. The
  exported input records, every stored array and the weighted total of each
  population variable are compared. `--dataset` names the dataset, as the
  package's `Microsimulation(dataset=...)` reads it (policyengine-uk needs
  one); without it, a package with no default dataset skips this part, and
  the report names it as skipped.

`tests`
: The baseline's YAML test cases whose outputs check a variable whose values
  differ in the households or population parts (at most `--max-test-cases`),
  run on both sides from the baseline's test files. Each side applies inline
  parameter overrides as its installed Core release does. The report lists
  which cases calculate different values. The comparison uses calculated
  values and requires the households or population part.

Arrays are equal when they have the same data type, shape and bytes. Enum
arrays are compared by member name and text arrays element by element. A
change of data type alone is reported on its own line but still counts.
Changes to labels, documentation, references, parameter metadata other than
uprating and formula source code are listed but not counted.

A household, variable, reformed system, test case or parameter that raises
an error of the same type on both sides cannot be compared. It does not count,
but the report lists it under "Failed on both sides" beside its summary, so a
mistake in a households or reform file does not read as "No differences". An
error on one side only, or errors of different types, count.

## Households files

Core ships a households file for policyengine-us, policyengine-uk,
policyengine-canada, policyengine-il and policyengine-ng. Pass `--households`
to use another:

```yaml
household_variables: [household_net_income, income_tax]
population_variables: [household_net_income]
households:
  - name: single_earner
    situation:
      people:
        adult: {age: 40, employment_income: 30000}
      households:
        household: {members: [adult]}
```

A value without a period is set for each compared year. `--variables` adds
variables to both lists.

The policyengine-us file gives Social Security as
`social_security_retirement_reported` and `social_security_disability_reported`,
which policyengine-us defines from 2.72.0. A comparison that runs an older
policyengine-us on either side needs its own file, given with `--households`.

## Reform files

A reform file is YAML or JSON. It is either a mapping of parameter paths to
values, as `Simulation(reform=...)` reads, named after the file, or a list
of named reforms, each with `parameters` and `scale` (factors that multiply
each compared year's current-law value):

```yaml
reforms:
  - id: basic_rate_plus_1pp
    parameters:
      gov.hmrc.income_tax.rates.uk[0].rate: 0.21
  - id: state_pension_plus_10pc
    scale:
      gov.dwp.state_pension.new_state_pension.amount: 1.1
```

Other keys are ignored, so policyengine-uk's
`policyengine_uk/utils/aggregate_impact/standard_reforms.yaml` reads as it is.

## Run time

Each side runs its jobs one after another in `--workers` processes. The
population part loads the country package's full dataset once in each
process, so it is the slowest part and uses the most memory; leave it out
with `--parts` for a quick check.

In the `systems` part, each reform and each true/false parameter that a
`--switch-on` path reaches builds one more tax-benefit system, one at a time:
about 12 to 14 seconds each for policyengine-uk. A `--switch-on` path high in
the tree, such as `gov`, can reach over a hundred parameters.
