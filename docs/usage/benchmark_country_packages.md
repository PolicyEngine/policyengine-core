# Benchmarking a country package under two versions

`scripts/benchmark_country_packages.py` measures how long a country package
takes, and how much memory it uses, to import, build its tax-benefit system,
build a reformed simulation, calculate one household and calculate a sample of
households. It runs the package in two Python environments, a *baseline* and a
*candidate*, side by side on one machine, so that a change to core or to the
country package shows what it costs. Timings taken at different times or on
different machines differ by more than most changes do, so compare two
versions in one run rather than with figures from an earlier one.

The script is in the repository, not in the published package. Run it from
the repository root, after `make install`, which creates `.venv` with this
working tree's core:

```bash
make benchmark-country-packages ARGS="--country-package policyengine_us \
  --baseline-install policyengine-core==3.47.0 policyengine-us==2.193.1 \
  --candidate-python ../policyengine-us/.venv/bin/python"
```

or `uv run --frozen --all-extras python scripts/benchmark_country_packages.py run`
with the same arguments. Give each side either an existing environment
(`--baseline-python`, `--candidate-python`: the Python interpreter inside it)
or the requirement specifiers to install into a new one with
[uv](https://docs.astral.sh/uv/) (`--baseline-install`, `--candidate-install`;
`--python-version` sets the new environments' Python, by default the one
running the command).

## What it measures

`--stages` chooses the stages (all five by default):

`import`
: `import <package>`. policyengine-us and policyengine-uk build their
  tax-benefit system when imported, so this stage includes one system build.
  Core's country template builds its system when `Simulation` or
  `Microsimulation` is first read, so its import includes none. Before every
  other stage's timed part, the script reads the package's `Simulation` and
  `Microsimulation`, so no stage is timed building that system.

`system_build`
: Building another `CountryTaxBenefitSystem()` after the import.
  policyengine-uk keeps its processed parameters from the first build, so
  its later builds copy them rather than load them again.

`reform`
: Building `Simulation(situation=..., reform=...)` for one household with a
  parameter reform, after the import. This is where the country package
  derives or builds the reformed system. policyengine-uk also builds a
  current-law simulation of the household here, as its baseline.

`household`
: Building `Simulation(situation=...)` for one household (`construct`), then
  calculating one variable (`calculate`).

`population`
: Building `Microsimulation(dataset=...)` from a sample of households
  (`construct`), then calculating the same variable (`calculate`).

For each, it records the wall time and the CPU time of each timed part, the
process's highest resident memory since it started (which, for every stage
after `import`, includes the import), and the change in resident memory over
the stage, read while what the stage built is still held. For the household
and population it also records the unweighted sum of the calculated values
that are numbers, and how many are not, so the report shows whether both sides
calculated the same thing.

## How it measures

Every measurement runs in a new process, so nothing an earlier measurement
loaded, cached or allocated carries over. Each side's processes run with
`python -I`, so `PYTHONPATH` and user site-packages don't reach them, and
before the timed runs each side imports the package once, untimed, which also
writes its bytecode. In each repeat (`--repeats`, 5 by
default) every stage runs on both sides back to back, and the side that goes
first alternates between repeats, so a machine that grows busier or quieter
during the run affects both sides alike. Python's garbage collector runs
before each timed part: otherwise where its full collections fall can change
a timing by a quarter. The report gives the median of the repeats, with the
minimum for times, and `report.json` keeps every value.

After the timed runs, one more run per stage and side records core's own
measurements, which take time themselves and so stay out of the timings:

- the time of each step of building a system and deriving a reform
  ([step timings](../python_api/step_timings.md)), for the import, system
  build and reform stages (core itself is imported before the recording
  starts, so for the import they cover the country package's own import);
- cache hits and misses, and each formula's time and number of runs
  (`Simulation.count_calculations`), for the household and population;
- the memory the simulation keeps (`Simulation.get_memory_usage`), for the
  household and population.

An environment whose core is too old for one of them records it as
unavailable, and the rest of the run goes on.

## Households, reforms and data

Core has a household, a reform, a variable and a period for policyengine-us,
policyengine-uk and its own country template
(`policyengine_core.country_template`):

| Package | Variable | Period | Household | Reform |
|---|---|---|---|---|
| policyengine_us | `household_net_income` | 2026 | a couple with one child in Los Angeles County, California | the Child Tax Credit's base amount set to $3,000 |
| policyengine_uk | `household_net_income` | 2026 | a couple with one child renting privately in London | the basic rate of income tax set to 21% |
| policyengine_core.country_template | `disposable_income` | 2022-01 | two earners in one household | the income tax rate set to 20% |

For another package, or to change them, pass `--situation` (a YAML or JSON
file holding a situation, as `Simulation(situation=...)` reads it),
`--reform` (a YAML or JSON mapping of parameter paths to values, as
`Simulation(reform=...)` reads it), `--variable` and `--period`. Both files
are read as UTF-8, and the report is written as UTF-8, on every platform.

The population sample is chosen on each side in a process that is not timed:
`--population-size` households (1,000 by default) of the package's dataset,
chosen by a hash of `--population-seed` and each household ID, as
`policyengine-core compare-versions` chooses them. `--dataset` names the
dataset, as `Microsimulation(dataset=...)` reads it; without it, each side
uses its own version's default dataset, which two versions of a package may
not share. Both sides choose the same households when they read the same
data, and the report says whether they did, by comparing a hash of the
chosen household IDs. policyengine-uk has no
default, so pass its dataset or leave the population stage out. A private
Hugging Face dataset is read with the token in `HUGGING_FACE_TOKEN`, or the
one `hf auth login` stored.

## Output

The command writes `report.md` and `report.json` into `--output`
(`benchmark-results` by default, which git ignores), with each measurement's
record and each side's population sample in a folder per side. It marks the
folder as its own, clears an earlier run's reports, records and samples from
it, and refuses a folder without its mark that is not empty. Environments
made with `--baseline-install` or `--candidate-install` stay in it, and are
made again when a later run installs that side again; the command refuses a
`--baseline-python` or `--candidate-python` inside an environment it is about
to make again. It exits with 0
when every measurement completed, 2 when its arguments cannot be used, 3 when
a side could not be set up or a measurement failed (the report lists each
failure), and 4 when the command itself failed.

## Run time

Each measurement imports the country package again: about 15 seconds for
policyengine-us on a recent laptop. With five stages, two sides and five
repeats, plus one counted run per stage and side, that is 60 measurement
processes, besides the one per side that imports the package before them and,
for the population stage, the one per side that loads the package's full
dataset to choose the sample. A run with the defaults takes about 20 minutes
for policyengine-us; choose fewer `--stages` or `--repeats` for a quicker look.
