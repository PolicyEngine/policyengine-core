## [3.65.0] - 2027-01-01

### Added

- Let a country's system declare `recalculates_after_reforms = True`, so that a reform applied to a system or simulation that is already built also moves the amounts that grow, are calculated or are indexed from what it changes, as a reform given at the build does. A `Reform` made from a system now takes all of its settings for building parameters, not only `index_reading_day`.

### Changed

- Count a `values_list` that a reform assigns, and that lacks a date the parameter had, as the reform's: each value applies until the next one, and growth and interpolation no longer replace them.
- Raise an error that names the index and the year where an index of 0 meets an amount that grows with it, in every year that growth reads. Core refused only an index of 0 on the date growth starts from, and a later 0 made the amounts 0.


## [3.64.1] - 2026-12-31

### Changed

- A system built with a reform copies only the dated parameter values that the reform or other code reads or changes, and repeats only the build steps whose input the reform changed.


## [3.64.0] - 2026-12-30

### Added

- Added the `@internal` marker for methods that only core's own code should call, and marked eight: `TaxBenefitSystem.get_package_metadata`, `Holder.fits_definition`, `Population.has_stored_values`, `Population.stored_definition`, `Population.check_array_compatible_with_entity`, `Population.check_period_validity`, `Variable.parse_boolean_input` and `ParameterScaleBracket.allowed_unit_keys`. They still work, but are no longer public: core may change or remove them in any release. `policyengine-core check-usage` reports another package's use of one as `core-internal`, by the shared rule `core.usage.core-internal-names`, and a call from outside core gives a `CoreInternalUseWarning` when the environment variable `POLICYENGINE_CORE_WARN_INTERNAL_USE` is `1`.


## [3.63.1] - 2026-12-30

### Fixed

- A `Microsimulation` that a plain `Simulation`'s formula builds or calls now returns a plain array, with enums as codes, from `calculate`, `calculate_add` and `calculate_divide`, as it already did inside a `Microsimulation`'s formula; pass `use_weights=True` for a weighted series, and `decode_enums=True` for enum names. `Simulation`'s own methods called on a `Microsimulation`, as in `Simulation.calculate_divide(microsimulation, ...)`, now give plain arrays too, also to the formulas they run.


## [3.63.0] - 2026-12-28

### Added

- Added shared rules for `policyengine-core check-usage`, whose lists of replaced core methods and swapped core functions only shrink, its `--base-ref` option, and `dtype = np.float64` as a variable's own declaration.


## [3.62.0] - 2026-12-28

### Added

- Add `parameter_changes_from_dict`, the conversion of a reform dictionary into `ParameterChange` records that `Reform.from_dict` now uses, with `read_period_key`, `separate_overlapping_changes`, `ReformDictionaryError` and `Reform.parameter_changes`; `Reform.from_dict(None)` now raises an error, and one for an unreadable date key names the parameter and the two forms to use.

### Fixed

- A calculated parameter's function can read an input, and return a value, on `0000-01-01`, the date of a value for all time, such as one that a reform dictionary's `ETERNITY` key gives.


## [3.61.0] - 2026-12-28

### Added

- Add `parameters.current_law(period)`, with which a formula reads current law's parameter values through its `parameters` argument, now a `FormulaParameters` (exported from `policyengine_core.country_api`).
- Read `index_parameter: true` in a parameter's metadata: the current-law side of a run whose reform sets such a parameter, such as a price index, has the run's values of it, and grows amounts from them where the run did.
- `TaxBenefitSystem.record_reform_writes(tree=None)` says which parameter tree a reform writes to, for a country package whose system keeps its tree elsewhere than in `parameters`, or shares it.

### Fixed

- Let a deep copy or pickle of a read-only simulation with a reform calculate, instead of raising `ReadOnlySimulationError`.


## [3.60.1] - 2026-12-28

### Changed

- Give a `CoreDeprecationWarning` when a subsystem that core 4.0.0 removes is used: `MemoryConfig`, the macro cache, `IndividualSim`, `dump_simulation` and `restore_simulation`, `get_trace_tool_link`, the charts, `extension_template`, `make_simulation`, and the linear average rate and other unused tax-scale functions. Each still works, and each warning names what to use instead or says that nothing replaces it.


## [3.60.0] - 2026-12-28

### Added

- Added a `deprecated` heading to `policyengine-core check-usage`, which lists each use of a name that core has deprecated, with its replacement, and each import from a module of core's that isn't public, with the name's public path.

### Changed

- Deprecated importing core's names from any module other than `policyengine_core`, `policyengine_core.country_api` and `policyengine_core.model_api`, except its example country, `policyengine_core.country_template`. These imports still work and don't warn yet; `docs/usage/public_modules.md` gives each name's public path. A module of core is now removed only 90 days after a release that warns about it.


## [3.59.0] - 2026-12-27

### Added

- List in `rules/public-names.toml` which public names of `Simulation`, `TaxBenefitSystem`, `Holder`, `Population`, `GroupPopulation` and `Variable` stay, which leave and which will be added.


## [3.58.0] - 2026-12-27

### Added

- Added `policyengine-core check-usage <folder>`, which lists where a package uses core in a way that core doesn't support: its private names, assignments onto its classes, modules and functions, and methods that replace core's where core doesn't ask a package for one.


## [3.57.1] - 2026-12-27

### Changed

- `Reform.modify_parameters` raises a `ValueError` when the function it is given returns no parameter tree, where it used to return the error and drop the change; `TaxBenefitSystem.modify_parameters`, which applies a reform given to a simulation, still applies the change, and now warns with `CoreDeprecationWarning` that the function has to end with `return parameters`, without which core 4.0.0 will raise an error.


## [3.57.0] - 2026-12-27

### Added

- Country packages can declare a renamed parameter's old path in `parameter_aliases` and a removed one, with a message, in `removed_parameters`. Every read and write of an old path reaches the current parameter, and a removed path raises `RemovedParameterError`. `resolve_parameter_path` gives an old path's current one. A country package that calls `load_parameters` itself calls `check_parameter_paths` after building its parameters, to refuse declarations that can't work. A scale read at an instant lists its declared brackets, in order, in `brackets`.


## [3.56.0] - 2026-12-27

### Added

- Added one four-part structure for `uprating` metadata, with a deprecation warning for its older forms, `calculated` metadata that names a function for a parameter's values, and an `indexing` rule in the same four parts for a value that a reform sets.


## [3.55.0] - 2026-12-27

### Added

- Build a system's parameters in one named sequence of steps, which a country package can add to, leave steps out of and set the first date of (`parameter_steps`, `skipped_parameter_steps` and `first_parameter_instant` on `TaxBenefitSystem`). Each dated value says whether the law, a reform or a calculation gave it (`ValueSource`), `Parameter.stated_values`, `reform_values` and `values_before_steps` read them apart, `Reform.from_changes` makes a reform from `ParameterChange` records, and a reform dictionary accepts `<start>.onward` for a value with no end date.

### Changed

- Deprecate `parameters.baseline`, which core now copies only when it is read, refuse a reform dictionary's date that isn't written with two-digit months and days, and read a reform dictionary's end on or after 2100-12-31 as no end date.

### Fixed

- A reform given to a system's constructor no longer stops the years before its value from growing, is applied once instead of twice when a simulation builds its system, and has no effect after its range. A reform value with no end date holds on every later day instead of growing, and dates before a reform's value keep current law's values, in interpolated years too. Reading a parameter after `values_list` or `brackets` was replaced, or a child was added, gives the new value, wherever the `parent` links lead.


## [3.54.3] - 2026-12-26

### Changed

- The 2.23.1 changelog now lists the test visualization option as a single bullet.


## [3.54.2] - 2026-12-26

### Fixed

- Fixed `np.equal.outer` and `np.not_equal.outer` to compare enum members by name and reject matches from unrelated enums with the same integer codes.


## [3.54.1] - 2026-12-26

### Changed

- Listed which of core's packages import which others in an Import Linter contract in `pyproject.toml`: `make quality-check` now fails on a new import between two packages until the pull request adds an entry for it with its reason, and on an entry that matches no import.


## [3.54.0] - 2026-12-25

### Added

- Add `policyengine-core check-formulas`, which reads a country package's formulas without importing it and finds what core's 14 shared formula rules refuse, such as `simulation.baseline` or a branch, and fails a change that adds a finding.


## [3.53.1] - 2026-12-25

### Changed

- Deprecate the 37 names of `policyengine_core.model_api` that no country package uses, such as `switch`, `uprated` and `json`: a star import still hands them over until 4.0.0, the 15 formula helpers among them warn with `CoreDeprecationWarning` when called, and `APPROVED_NAMES` lists the 43 names that stay. A star import of `policyengine_core.commons.formulas` now hands over only the names that module defines, and 11 names of other libraries can no longer be imported from it (`where`, `not_`, `round_`, `numpy`, `List`, `Type`, `Dict`, `Union`, `json`, `logging` and `warn`): import the first six from `model_api`, and the others from their own library.


## [3.53.0] - 2026-12-25

### Added

- Add `policyengine-core rules validate`, `render` and `guard`, which check a repository's `rules/registry.toml`, and an `[[include]]` table there for rules that core declares.


## [3.52.0] - 2026-12-25

### Added

- Added `CoreDeprecationWarning`, importable from `policyengine_core` and `policyengine_core.country_api`, and one way for core to deprecate a name: a record of deprecated names in the wheel, from which each warning takes its message, used by the two retired tax-scale classes. A pull request that removes a public name now fails until 90 days after the release that first warned about it, and without a breaking changelog fragment; one that writes a release into the record fails too, since the release writes its version there.


## [3.51.0] - 2026-12-25

### Added

- Added `policyengine_core.country_api`, the module country packages import core's names from; the top-level package now also exports `SimulationBuilder`, `Dataset`, `Reform`, `Variable`, `Enum`, `Population`, `ArrayLike`, the period and parameter names, the two download functions and core's error classes; and the top-level package, `country_api` and `policyengine_core.model_api` declare `__all__`, `model_api`'s with the 80 names its star import handed over up to 3.49.47. The snapshot of public names, `policyengine_core/_public_names/public_names.json`, lists `country_api` as a third public module, and takes each public module's names from its `__all__`, which `make public-names` now requires.

### Changed

- `from policyengine_core.model_api import *` no longer binds `Never`, which it has passed on since 3.49.48 because `commons.formulas` imports it for a type annotation.
- `from policyengine_core import *` now binds only the 44 names in the top-level package's new `__all__`, and no longer core's subpackages, such as `periods` and `simulations`, which stay importable by name.


## [3.50.3] - 2026-12-25

### Changed

- For table datasets, `Dataset.load()` now returns a read-only store. It previously ignored `mode` and returned a writable store. Any mode other than `"r"` now raises `ValueError`, even when loading a single key. Missing files raise `FileNotFoundError`, and cached tables are reloaded when the file changes.

  Use `Dataset.save()` to update one key or `Dataset.save_dataset()` to replace the complete set of tables. Core checks all keys, data and metadata in a temporary file before replacing the original. On Windows, close open readers before saving. On systems that allow replacement with an open reader, reopen it to see the new data.

### Fixed

- Open .h5 table stores without running code that the file carries (CVE-2026-134019).


## [3.50.2] - 2026-12-25

### Changed

- The policyengine-us households file that `policyengine-core compare-versions` uses by default now gives Social Security as `social_security_retirement_reported` and `social_security_disability_reported`. A comparison that runs policyengine-us older than 2.72 on either side needs its own file, given with `--households`.


## [3.50.1] - 2026-12-25

### Changed

- Corrected the type annotations of commons, enums, periods, entities, populations and projectors.

### Fixed

- A group population given its members as a list keeps them as an array, so `sum` with a role no longer fails, and a group population called with an unknown variable raises `VariableNotFoundError` naming it instead of `AttributeError`.


## [3.50.0] - 2026-12-24

### Added

- Add `make public-names`, which writes a snapshot of core's public names to `policyengine_core/_public_names/public_names.json`, and a test that fails when a pull request changes a public name without regenerating it.


## [3.49.54] - 2026-12-24

### Changed

- Importing `policyengine_core` no longer loads h5py, huggingface_hub, psutil, pyvis or requests: each loads inside the function that needs it.

### Fixed

- `policyengine-core data <dataset> list` lists the dataset's file instead of failing.


## [3.49.53] - 2026-12-24

### Changed

- Pull requests that aren't drafts now run policyengine-uk main's Python and YAML policy tests with the pull request's Core and report each test it breaks in a check and a comment of their own, as the policyengine-us jobs do; the result doesn't stop a merge.


## [3.49.52] - 2026-12-24

### Changed

- Importing policyengine_core.country_template no longer builds its system and dataset, or creates a folder; both happen when `system`, `Simulation`, `Microsimulation` or `DATASETS` is first read. Read them by name: `from policyengine_core.country_template import *` no longer gives them. Moved `eval_expression` and `indent` into a private module; `policyengine_core.tools` still provides both.


## [3.49.51] - 2026-12-24

### Changed

- Pull requests now fail when fewer than 80% of the lines they change in policyengine_core are run by the tests; coverage now measures every module in policyengine_core.


## [3.49.50] - 2026-12-24

### Changed

- Renamed private names and made private boolean parameters keyword-only, keeping every public name and signature.


## [3.49.49] - 2026-12-23

### Changed

- Split long functions into smaller private helpers, replaced module-level `global` statements with module state objects, and fixed Ruff's other Pylint findings, without changing calculated values.


## [3.49.48] - 2026-12-23

### Changed

- Added type annotations to core's functions and scripts; ten private parameters are now keyword-only.


## [3.49.47] - 2026-12-23

### Fixed

- Applying a reform no longer copies the parameter dates already read from current law, which took more time and memory with each date.


## [3.49.46] - 2026-12-23

### Changed

- Document every module, class and function Ruff's docstring rules check, and every public member of `Simulation`, `Holder`, `SimulationBuilder` and `TaxBenefitSystem`.


## [3.49.45] - 2026-12-23

### Changed

- Fix Ruff's exception-catching, bug-risk, path, time-zone and security findings in core, keeping behaviour.


## [3.49.44] - 2026-12-23

### Fixed

- Fix monthly inputs so that one person's yearly amount or flag is unaffected by another person's monthly input. The same fix applies to households and other groups.


## [3.49.43] - 2026-12-23

### Fixed

- Fixed reforms that close a tax band, such as setting the UK basic rate limit to £0. The next rate now applies from that threshold, and the scale keeps every bracket in its place. `combine_bracket` now treats an upper limit of 0 as a limit; before, 0 meant no limit.


## [3.49.42] - 2026-12-22

### Changed

- Build each exception message before raising it, and pass log values to logging as arguments, so that a record's values are formatted only when it is emitted; the text of every message and log record is unchanged. Ruff now reports print calls (its T20 rules).


## [3.49.41] - 2026-12-22

### Changed

- Fix Ruff's style findings in core, keeping every name country packages import. Behaviour changes: bare `except:` blocks that turned any error into a `ValueError` or a fallback value now catch only `Exception`, so `KeyboardInterrupt` and `SystemExit` pass through (`IndividualSim`'s blocks are unchanged); log calls in library code that used the root logger now use module loggers, so they no longer run `logging.basicConfig` on the root logger; and `Period`, `Instant`, `UpratingIndex`, `VariableBreakdown` and `DynamicBreakdown` have empty `__slots__`, so their objects no longer accept new attributes.


## [3.49.40] - 2026-12-22

### Fixed

- Core now restores computed text values and string population IDs from simulation dumps without using pickle.


## [3.49.39] - 2026-12-22

### Changed

- Move imports that only type annotations use under TYPE_CHECKING and enforce Ruff's TC rules, and let a person allow a rules registry count to rise up to a recorded maximum (`max_count`).


## [3.49.38] - 2026-12-22

### Changed

- Split `simulation.py` into private base classes, keeping every member and import path, and enforce the 800-line limit on every Python file.


## [3.49.37] - 2026-12-21

### Changed

- Split `simulation_builder.py`, `tax_benefit_system.py` and `holder.py` into private base classes, keeping every class member, import path and step name.


## [3.49.36] - 2026-12-21

### Changed

- Split three long files (two package modules and the benchmark script) and two long test files into private parts, keeping every name other code reads importable from its old module.


## [3.49.35] - 2026-12-21

### Changed

- Ran Ruff, Pyright, the lock check and the quality guards through one command, `make quality-check`, in one Quality checks job that replaces the Lint, Pyright and Rules registry jobs; `make install` now turns on a pre-commit hook that runs `make quality`; added a Required checks job that passes only when every other pull-request job but the policyengine-us ones succeeded, a PR description check that the first line is `Fixes #N` naming an open issue, and the written rules on bypassing branch rules, on adding inline suppressions and on the one way a formula reads current law.


## [3.49.34] - 2026-12-21

### Changed

- Each pull request now builds the source archive and the wheel once and checks them with twine check --strict, a check that the archive holds only the package and its build files, and an install outside the checkout; the source archive leaves out tests, CI files and the rules register; and the changelog check and the release now read changelog fragments through one definition, so a misnamed fragment or one in a folder fails the check and stops the release.


## [3.49.33] - 2026-12-21

### Changed

- Every test must now check its outcome (rule core.quality.tests-assert, copied from API v1's asserting-tests check). A pytest test under tests/ without the smoke mark now runs with the credential variables removed, and fails if it looks up or connects to a host other than this machine (rule core.quality.tests-stay-off-the-network).


## [3.49.32] - 2026-12-20

### Changed

- Added `CITATION.cff` and a README citation note referencing the PolicyEngine JOSS paper (DOI `10.21105/joss.11115`).


## [3.49.31] - 2026-12-20

### Fixed

- The simulation macro cache now returns an `EnumArray` with the variable's possible values when it reads an Enum variable.


## [3.49.30] - 2026-12-20

### Fixed

- Raise a `ValueError` that names the parameter, variable and value type when a breakdown refers to a variable other than an `Enum` or `bool`.


## [3.49.29] - 2026-12-19

### Fixed

- Fix `ADD` and `DIVIDE` population reads in UK-style microsimulations that raised a `TypeError` for the `unweighted` keyword.


## [3.49.28] - 2026-12-19

### Fixed

- Core now checks abolition switches for each source period and consistently applies the requested period’s switch to inputs that formulas supply during conversion.


## [3.49.27] - 2026-12-19

### Changed

- Core now uses a float64 running total for ADD and annual flow calculations on plain float32 arrays and rounds once to float32 at the end.

### Fixed

- Core now sums masked months incrementally, accepts its own float32 totals, checks both rounding limits, refreshes stale months, keeps role limits for the people it assigns, rejects partial periods before clearing caches and applies enum checks to NumPy equality.
- Apply each axis in a group to its own entity, and keep every person in their own role when axes repeat a household.
- Core now reads `true`, `false`, `1` and `0` in Boolean strings and bytes regardless of case or surrounding whitespace and reports the variable, period and value for other text.
- Comparing an `EnumArray` with an enum member now matches only if the two enums have the same class name and the same member names.
- `download_huggingface_dataset` now accepts `repo_type="dataset"`, uses existing logins without prompting and offers one interactive retry if the Hub denies access.
- Core now warns at load time when a scale bracket never has both a threshold and an amount, rate or average rate, except for positive-infinity end markers.
- Put everyone in the only group a situation gives for an entity when that group lists nobody, as when it gives no group, instead of leaving it empty beside a new group for each person.
- Core normalizes parameter dates, validates every dictionary reform entry before applying changes, and refreshes cached values after successful updates.
- Core now subtracts known inputs in float64 before splitting totals across whole periods, rejects integer or Boolean shares that cannot represent the balance, and lets a span of months select a rolling year.
- Fix `get_rank` to rank only eligible group members, preserve large integer order, and reject multidimensional criteria or conditions.
- `GroupPopulation.value_from_person` now raises a descriptive `ValueError` when given a nonunique role.
- Fix partner lookup when `value_from_partner` receives a raw group population.
- `Simulation.derivative` now raises `TypeError` for Boolean and Enum targets even when aggregation produces a number, so use a numeric count variable to differentiate a yearly count of monthly flags.
- Reject new simulation branch names containing a colon before cloning or registering the branch.
- Reject empty YAML assertion mappings and check included variables for empty results and incompatible result or expected-list shapes.
- Reject bitwise inversion, unary negation, and subtraction on `EnumArray` category codes, including NumPy writes through identifiable aliases, while preserving inversion and mixed integer subtraction on Boolean comparison masks.


## [3.49.26] - 2026-12-19

### Fixed

- Core now raises `ValueError` when two brackets in one parameter scale share a finite threshold on the same date.
- The YAML test runner now releases each case's simulation and caches only the three most recently used reform systems alongside the plain system for each baseline.


## [3.49.25] - 2026-12-18

### Changed

- Keep every workflow and composite-action run step to one command by moving longer steps into tested shell scripts under .github, check those scripts with shellcheck, and require a test for every script a workflow calls and every Python script under .github.


## [3.49.24] - 2026-12-18

### Changed

- Core now declares PyYAML and python-dateutil, which it imports, and no longer installs wheel, standard-imghdr or dpath, which it doesn't; users who read gs:// dataset URLs install `policyengine-core[gcs]`, which adds google-cloud-storage and google-auth. A new quality check runs deptry to keep core's declared dependencies matching its imports.


## [3.49.23] - 2026-12-18

### Changed

- Install and test core from `uv.lock` with one pinned uv release (0.13.6): `make install` creates the project's `.venv` with `uv sync --frozen --all-extras` (it no longer installs into an activated virtual environment, as it did from 3.49.14), the Makefile and CI run their Python commands through `uv run --frozen`, pull requests check the lock with `uv lock --check`, the release job relocks after each version bump, and Dependabot proposes weekly lock updates that need no changelog fragment and release nothing.


## [3.49.22] - 2026-12-18

### Fixed

- True/false inputs to a group listed without members again reach the groups Core creates for its people, as numbers do and as they did in 3.49.18.


## [3.49.21] - 2026-12-17

### Fixed

- Test a Core release against policyengine-us even when policyengine-us holds Core below that version, in its uv settings or its dependencies.


## [3.49.20] - 2026-12-17

### Fixed

- Flat situations and datasets pass each input's period to `set_input` as written again, so a country's `set_input` override can read the caller's text. 3.49.19 passed the parsed period.


## [3.49.19] - 2026-12-17

### Fixed

- Core now parses `true`, `false`, `1` and `0` as boolean inputs, rejects missing or invalid flags and incompatible periods before writing, preserves defaults for households it creates and applies axis overrides across equivalent period spellings.


## [3.49.18] - 2026-12-16

### Fixed

- Skip `__pycache__` and hidden subdirectories when loading a parameter directory, so the parameter tree no longer depends on whether Python has written bytecode caches.


## [3.49.17] - 2026-12-16

### Changed

- Pull-request CI now fails on a tracked Python file over 800 lines, or a test file over 1,500, apart from the 9 files listed in `rules/baselines/long-files.txt`, a list that may only shrink.


## [3.49.16] - 2026-12-16

### Fixed

- Fixed currency amounts in the parameter and simulation documentation so they render as written, and corrected the income tax example to €4,500.


## [3.49.15] - 2026-12-16

### Fixed

- `add()` over an empty list of variables now returns zeros for the entity instead of `None`, and `and_()` returns ones; `for_each_variable()` raises `ValueError` for empty lists with `max` or `min`.


## [3.49.14] - 2026-12-16

### Fixed

- Fixed the changelog check to count only fragments directly in changelog.d/, reject fragments in subdirectories, and suggest a slug without a slash.
- `make install` now installs into the active virtual environment instead of passing `--system` when one is activated.


## [3.49.13] - 2026-12-16

### Fixed

- Situation errors keep years, numeric IDs and names with slashes as dictionary keys, where 2025 used to print 2,025 empty list entries. A value given for a period its variable doesn't use is now looked for in the right group's input.


## [3.49.12] - 2026-12-15

### Fixed

- Deep calculations can again run without hitting Python's recursion limit early when dependency recording is off.


## [3.49.11] - 2026-12-15

### Fixed

- When a calculation reaches the spiral limit and returns a default, Core stops writing to the macro cache for the rest of the process. While a variable has a pending invalidation, Core doesn't write that variable to the macro cache for any period.


## [3.49.10] - 2026-12-15

### Fixed

- Create the macro-cache folder again before writing to it, so the first calculation after a version upgrade no longer fails with `FileNotFoundError`.


## [3.49.9] - 2026-12-14

### Fixed

- `SimulationBuilder` now rejects changes to person or group counts in simulations with inputs or results and restores its own state after a failed build.


## [3.49.8] - 2026-12-14

### Fixed

- Parameter uprating now preserves recorded values and end dates, respects self-projection limits on repeat runs, finds leap-day index values, and rounds fractional amounts exactly.


## [3.49.7] - 2026-12-14

### Fixed

- `Simulation.subsample` now keeps person IDs, group IDs and roles with distinct keys even without matching variables, and text and byte IDs survive a dump and restore.


## [3.49.6] - 2026-12-14

### Fixed

- The `data` and `dependency-map` commands now select a country package with the exports they need, and the template dataset reports its storage status correctly and supports generation.


## [3.49.5] - 2026-12-14

### Fixed

- Core now rejects axes that set the same variable for the same entity index and period before either axis can overwrite the other.
- Fixed stale parameter reads after a reform adds or removes scale brackets in `modify_parameters`.


## [3.49.4] - 2026-12-13

### Fixed

- - Report arithmetic errors in entity-based numeric input expressions as situation parsing errors with the input's location.
- Reject fractional steps for integer-valued inputs in `Simulation.derivative`, including steps represented at extended NumPy precision.
- Reject unsupported `ignore_variables` and `only_variables` keys in YAML test cases.
- Apply inline YAML test parameter overrides in all periods and have version comparisons follow each installed Core release’s YAML override behavior.
- Fix equality and inequality comparisons with raw codes when an `EnumArray` has lost its enum metadata.
- Support NumPy variable-length string arrays in `concat`.
- Report the YAML assertion path when a variable is used outside its owning entity's output block, and write header-only performance CSVs when no calculations ran.


## [3.49.3] - 2026-12-12

### Changed

- Replaced the mypy setup, which no CI job ran, with a Pyright check in pull-request CI on `policyengine_core` and `tests`, whose list of tolerated errors may only shrink. The `dev` extra no longer installs mypy or the `types-PyYAML`, `types-requests`, `types-setuptools` and `types-urllib3` stubs.


## [3.49.2] - 2026-12-11

### Changed

- CI counts inline suppressions (`noqa`, `type: ignore` and `pyright: ignore`), fails when their total rises, and requires each new one to name its codes and give a reason.


## [3.49.1] - 2026-12-11

### Changed

- Run `ruff check` in PR CI with every Ruff rule selected, API v1's ignores and test exemptions, and Ruff pinned to 0.16.10. The rule families core doesn't meet yet are listed under `rules/baselines/ruff/`, one file per family, each with a ratcheted rule in `rules/registry.toml`, and the `ruff-baselines` quality guard (`python -m scripts.ruff_baselines`) fails on a finding a file doesn't list or a listed finding that is gone, so each family's findings can only fall. Ruff's safe fixes are applied across the package and tests, with no change to calculated values.


## [3.49.0] - 2026-12-11

### Added

- Add `classify_keys()` and `compare_parameter_trees()` in `policyengine_core.simulations.reform_matching`, which work out which values recorded in a baseline run a reform run may reuse, and the `TaxBenefitSystem.structural_reform_report()` hook through which a country package reports its structural reforms.


## [3.48.2] - 2026-12-11

### Changed

- Added `scripts/benchmark_country_packages.py` (`make benchmark-country-packages`), which measures a country package's import, system build, reformed simulation, one household and a population sample in two Python environments side by side, with core's step timings, calculation counters and memory figures.


## [3.48.1] - 2026-12-11

### Changed

- Added a rules registry, `rules/registry.toml`, with the rules tool that checks it in a new Rules registry job of pull-request CI; CI now also runs `ruff check`, and `CLAUDE.md` only points to `AGENTS.md`.


## [3.48.0] - 2026-12-11

### Added

- Add `Simulation.record_dependencies()`, which records what each value a simulation and its branches store was calculated from, for seeded reform runs.


## [3.47.1] - 2026-12-11

### Fixed

- Parameter interpolation now fills each gap only up to the next value, and skips the gaps on either side of a null value instead of failing.


## [3.47.0] - 2026-12-10

### Added

- Add `record_step_timings`, a `with` block that records how long each step of building a tax-benefit system, deriving a reform system and loading and processing parameters takes, with the size of the parameter tree after each step that produces one.


## [3.46.0] - 2026-12-10

### Added

- Added `Simulation.count_calculations()`, which counts calculations, formula runs and their times per variable, period and branch, and hits and misses of the calculation, parameter and period caches, without tracing and without keeping arrays; peak memory per formula is optional.


## [3.45.0] - 2026-12-09

### Added

- Added to `get_memory_usage`: `shared_nb_bytes` (memory a holder refers to that an earlier holder's `total_nb_bytes` includes) and `fast_cache_nb_bytes` (memory only the fast cache holds) for each holder (and `shared_nb_bytes` for each in-memory storage), and `by_branch` on simulations, reporting each branch, the current-law copy included, with its memory in the simulation's `total_nb_bytes`.

### Fixed

- `get_memory_usage` on simulations, populations, holders and in-memory storages now reports in `total_nb_bytes` the memory the stored arrays occupy, counting each block of memory once: an array stored for several periods (a year's input divided into months was counted 12 times), the whole array a view keeps in memory, the distinct objects of `object` arrays, and arrays a branch shares with its parent, instead of the first array's size times the number of arrays.


## [3.44.2] - 2026-12-09

### Fixed

- The aggregated performance table adds up each variable's calculations in each branch again, counting time spent inside another calculation of the same variable and branch once, and tracer timings use a monotonic clock.


## [3.44.1] - 2026-12-09

### Changed

- Added `make compare-template-values`, a local command that calculates a fixed set of variables on the country template under a base version of core and the working tree, and lists every value that differs.


## [3.44.0] - 2026-12-09

### Added

- Added the `policyengine-core compare-versions` command, which runs a country package in two Python environments (such as two versions of core or of the package) and reports every difference in its parameter values, variable definitions, calculated values for fixed households and a population sample, and the YAML test cases that check a changed variable.


## [3.43.0] - 2026-12-04

### Added

- Add a cadence rounding option that publishes rounded amounts and carries unrounded amounts forward.


## [3.42.1] - 2026-12-04

### Changed

- Run all of policyengine-us main's Python tests, not a list of 13 files, against the Core under test on PRs marked ready, compare them with policyengine-us's latest successful release run, post the result as one bot comment whether or not anything breaks, and tell agents to wait for that comment.


## [3.42.0] - 2026-12-03

### Added

- Added stored current-law values: `export_current_law_values` saves a simulation's registered current-law values with each entity's ID array as a `CurrentLawValues` (one versioned HDF5 file through `save` and `load`), and a reform simulation given them through `current_law_values=` or `supply_current_law_values` checks each ID array, raising `CurrentLawValuesMismatchError` naming the entity on a mismatch, then returns them for declared reads, and through `supplied_current_law_value`, without building its current-law copy; `subsample` and `build_from_populations` drop them with a logged warning.


## [3.41.0] - 2026-12-03

### Added

- Added declared current-law reads: `Population.current_law` for variables that set `current_law_read = True`, `Simulation.compares_with_current_law`, `Simulation.current_law_system` and `Simulation.current_law_simulation()`, each reported to the tracer through `record_current_law_call`.

### Changed

- A reform simulation no longer branches its current-law copy while it is constructed: the copy is built from the inputs held when first needed, without calculated values, and the first declared current-law call makes it read-only; `Simulation.baseline` is deprecated and assigning it replaces the copy.


## [3.40.1] - 2026-12-02

### Changed

- Add a PR job that runs policyengine-us main's Core-facing tests with the Core release and then with the Core under test. Tests the change breaks appear as a neutral check and a PR comment; the job fails only when a run is incomplete.


## [3.40.0] - 2026-12-02

### Added

- Added `Simulation.temporary_branch`, a context manager that gives a new branch for one `with` block and removes it from `branches` when the block ends or raises; a read-only simulation never keeps it.


## [3.39.0] - 2026-12-01

### Added

- Added `Simulation.make_read_only()`: a read-only simulation still calculates and keeps new values, refuses changes to its inputs, stored arrays and tax-benefit system with `ReadOnlySimulationError`, raises on its next calculation after a parameter change, stores only non-writable arrays, and makes private branches that are never kept in its `branches`.

### Changed

- `clone()` of a parameter node, scale or parameter now returns a copy with no parent, so changes made in a cloned part of a parameter tree no longer mark the tree it was cloned from as modified or clear that tree's caches.


## [3.38.0] - 2026-11-27

### Added

- `policyengine-core dependency-map -c <country package>` traces which variables read each parameter and which variables feed which, over the package's YAML tests and optionally its microdata, and writes the map with the package's version and a fingerprint of the model and traced tests.

### Fixed

- `FullTracer` now records tax-scale reads with their schedule, reads of a parameter node's children and look-ups by name that find no child on a node at an instant, parameters read before an instant is chosen (`parameters.gov.rate(period)`), and the parameters core reads for `adds`, `subtracts` and uprating; each trace node also records whether its formula ran. Core's abolition check no longer appears in a trace when a country package traces its own parameter root.


## [3.37.2] - 2026-11-24

### Changed

- Resolve `ParameterNodeAtInstant` children on first read instead of building the whole parameter tree for every instant, which cost policyengine-us 16 to 33 MB and several seconds per instant on every tax-benefit system, so a node at instant held across an in-place parameter change, such as one returned by `TaxBenefitSystem.get_parameters_at_instant`, now reads the changed value for each child it has not read yet, while the children it has read keep their values, where before every child kept the value from when the node was built.

### Fixed

- Clear the nodes at instant cached by a parameter node and every node above it when `ParameterNode.add_child` adds a child, so that a node at instant requested afterwards includes the new child.


## [3.37.1] - 2026-11-19

### Fixed

- Loaded parameter trees now link every scale bracket and every node built by breakdown homogenization to the node that holds it, as a cloned tree already did, so updating one clears cached ancestor values and marks ancestors as modified. The bracket that the country template reform appends is linked to its scale too. A child whose name matches a node's own attribute or method (such as `parent`, `children` or `modified`) is no longer set as an attribute, so it can no longer replace the node's own state. Reading a homogenized breakdown position as an attribute, such as `amount.B`, now returns the `ParameterNode` that homogenization built there instead of the placeholder `Parameter` it replaced, so calling it returns a node at that instant and calling `update` on it raises, while lookups at an instant, such as `amount("2021-01-01").B`, are unchanged.


## [3.37.0] - 2026-11-19

### Added

- `use_weights=None` and `decode_enums=None`, now the defaults of `Microsimulation.calculate`, `calculate_add` and `calculate_divide`, choose by caller instead of meaning `False`: weights (and, in `calculate`, enum names) outside a calculation, neither inside one.

### Changed

- `Microsimulation.calculate`, `calculate_add` and `calculate_divide` no longer build weights for core's internal reads. Formula code that calls these methods directly now gets a NumPy array with enum codes instead of a weighted `MicroSeries`; calls from outside a calculation stay weighted, and `calculate_dataframe` returns the same frame everywhere, building weights once.

### Fixed

- In a `Microsimulation`, enum reads with ADD or DIVIDE now match a `Simulation`, so a top-level `calculate_divide` of an Enum over a year returns codes unless `decode_enums=True` (#658), and `use_weights=False` without `map_to` now returns a plain array from `calculate_add`, `calculate_divide` and a `calculate` of a FLOW variable over a period of another length, which returned a weighted `MicroSeries` before.


## [3.36.2] - 2026-11-19

### Fixed

- `Simulation.__init__` and `SimulationBuilder.build_from_dict` now build `input_variables` from recorded inputs without eagerly allocating empty `Holder` objects for every variable in the system, so `memory_config` set after setup applies to holders created afterwards (values can go to disk, and `variables_to_drop` variables are no longer stored).


## [3.36.1] - 2026-11-15

### Fixed

- `Microsimulation.calculate_add` and `calculate_divide` now take `decode_enums`, so a formula that reads a variable with `options=[ADD]` or `options=[DIVIDE]` gets a writable NumPy array in a `Microsimulation`, as in a `Simulation`, instead of a `TypeError`.


## [3.36.0] - 2026-11-13

### Added

- Uprating metadata can name a statutory base: with `base: {period, value}`, uprating computes each projected value as the base amount plus the increase the index implies over the base period, rounding that increase rather than the uprated amount. Base mode computes the increase exactly on the decimals the inputs print as, rounds an exact half up, and treats every recorded decimal as exact, including a computed float's printed value, so a higher index never projects a lower amount from a positive base. `base.floor: true` keeps the index ratio at or above 1, for statutes that add the percentage (if any) by which an index exceeds its base-year level.


## [3.35.0] - 2026-11-13

### Added

- Add a `TaxBenefitSystem.preprocess_situation` hook so country models can fill missing groups in an entity-form situation before it is built.


## [3.34.10] - 2026-11-08

### Fixed

- Scope known periods and dumps to the branch's readable values while preserving derived marks, leave root uprating and carry-over fallback defaults uncached through period conversions and even after branch mutations converge so later inputs take effect, return inputs supplied during conversion on the first call, parse underscore-containing disk branch names safely, delete contained disk periods consistently with memory, reject ambiguous or unparseable storage keys before writing, and warn and skip malformed restored filenames.


## [3.34.9] - 2026-11-07

### Fixed

- Holders now follow their system's current variable definitions whenever a simulation looks them up, so a reform can set an input for a variable it restores, and `apply_reform` keeps `input_variables` unless it drops a name.


## [3.34.8] - 2026-11-06

### Fixed

- Simulation.apply_reform now rebinds existing holders to each branch's system before clearing cached calculations.


## [3.34.7] - 2026-11-05

### Changed

- The release tests now pin each line break their Makefile parser refuses (vertical tab, `\x1c` to `\x1e`, `\x85`, U+2028 and U+2029), and check that it reads a CRLF copy of the root `Makefile` the same as the LF one.


## [3.34.6] - 2026-11-05

### Changed

- The release tests now also fail if the root `Makefile` mentions `.IGNORE`, `.ONESHELL`, `MAKEFLAGS` (also inside a longer name such as `GNUMAKEFLAGS`) or `PYTEST_ADDOPTS`, or assigns `SHELL` or `.SHELLFLAGS` (with any assignment operator, also target-specific). They fail if it holds a conditional (`ifeq` … `endif`), a `define` block, `.RECIPEPREFIX`, a line that ends in `\` or a line break other than a newline (such as a form feed), which their recipe parser can't follow. They fail if a target on any of its rule lines, or a prerequisite that `make test` runs at any depth, lacks exactly one single-colon rule line that starts in the first column with no `;` recipe on it. They fail if a recipe line of `make test` or of a prerequisite it runs at any depth (order-only included) contains `||` or ends in `; true`, `; exit 0` or `; :`. The parser reads past comment-only lines inside a recipe, as make does. The tests also fail if the workflow, the Test job or the push workflow's test step sets `MAKEFLAGS` in `env`. They fail if any workflow job other than `push.yaml`'s Publish declares `environment: pypi` or gets `id-token: write` (from its own `permissions`, the workflow's, or `write-all`). A missing test step's failure message now says how to update the locator.


## [3.34.5] - 2026-11-03

### Changed

- The release tests now also recognise `poetry`, `flit`, `hatch`, `pdm` and `maturin publish` as PyPI uploads alongside the PyPI publish action, `twine upload` and `uv publish`, and fail if a recipe in the root `Makefile` or a step of a composite action under `.github/actions/` runs one of those commands or the action, if a workflow job calls a reusable workflow from another repository, if the push workflow's test step runs under a `shell` set on the step or in the Test job's or the workflow's `defaults.run`, if the workflow, the Test job or its test step sets `PYTEST_ADDOPTS` in `env`, or if a recipe line of `make test` or of its prerequisites has a `-` prefix.


## [3.34.4] - 2026-11-03

### Changed

- The release tests now fail if `push.yaml`'s Test job or one of its steps sets `continue-on-error`, or if its `make test` step has an `if:` condition or runs more than that command. They also fail if any job other than `push.yaml`'s Publish uploads to PyPI with `pypa/gh-action-pypi-publish`, `twine upload` or `uv publish`. The actionlint config drops two ignores for a step that no longer exists.


## [3.34.3] - 2026-11-03

### Fixed

- The release workflow now publishes to PyPI only after the Test job passes, instead of running Publish beside Test.


## [3.34.2] - 2026-10-31

### Changed

- Pause automatic garbage collection while the YAML test runner builds the system for a reform combination, run one full collection when the build returns while the cache holds fewer than three systems, and restore the caller's setting, so a cache-miss build no longer spends most of its time in repeated full collections that free almost nothing.


## [3.34.1] - 2026-10-31

### Changed

- Parameter clones copy each metadata dict without deep-copying the values in it, which makes cloning a large tax-benefit system faster and smaller. `interpolate_parameters` now records its work in `Parameter.interpolated` instead of writing `completed` into the `interpolation` metadata, so it interpolates every parameter a node propagates `interpolation` to, not only the first.


## [3.34.0] - 2026-10-30

### Removed

- Removed `Reform.from_api`, `Reform.api_id` and `policyengine_core.charts.api` (with the chart functions `get_api_chart_data`, `intra_decile_chart` and `decile_chart` that `policyengine_core.charts` exported from it), which sent HTTP requests to the PolicyEngine Public API; build reforms with `Reform.from_dict` instead.


## [3.33.15] - 2026-10-30

### Changed

- Upgraded certifi to 2026.10.23 and hf-xet to 1.8.0 in `uv.lock`, so development environments installed from the lock no longer trust the compromised eMudhra CA certificates.


## [3.33.14] - 2026-10-30

### Fixed

- Build the YAML test runner's unit-test nodes with pytest's public `from_parent` constructor, so the test suite passes with pytest 9.2.0.


## [3.33.13] - 2026-10-27

### Fixed

- Restore dumped simulations that have no persons, or groups with no members, by recording each population's count in the dump; `build_default_simulation` again refuses a count that is not an integer when building.


## [3.33.12] - 2026-10-19

### Fixed

- `set_input` for one of a variable's own periods (one month, or one year) now drops the sums and twelfths the simulation calculated for that variable over overlapping periods, so a later `calculate` adds up or divides the new input instead of returning the old result (#579).
- Compile each variable source file once per process for each source version, reusing that code object in each system's own module so tools such as coverage's sys.monitoring core retain fewer copies (#607), while keeping variable modules in sys.modules (#520) and preserving the original execution path for bytecode-only and other loaders.


## [3.33.11] - 2026-10-19

### Fixed

- Reject implicit dataset defaults that exceed their recognized role's capacity per group and role arrays that are not one dimensional or do not match the membership count.


## [3.33.10] - 2026-10-18

### Fixed

- Group `all`, `max` and `min`, `members_position` and `Population.get_rank` now work when a simulation has no persons, giving the neutral element (True, -inf, inf) for each group instead of raising "zero-size array to reduction"; empty memberships and default simulation IDs (including for NumPy unsigned counts) are kept as integers so ranks and projections work.


## [3.33.9] - 2026-10-18

### Fixed

- `MarginalRateTaxScale.to_average` now keeps a first threshold other than 0, so the average scale levies the marginal tax at every threshold and `to_marginal` gives the scale back; it raises `ValueError`, instead of returning a wrong scale or raising `ZeroDivisionError`, when no average rate scale can levy the tax, and it converts one bracket with surplus rates as it converts the paired bracket.


## [3.33.8] - 2026-10-18

### Fixed

- Looking up parameters with empty key arrays now returns an empty array at every level of a chained lookup, instead of raising `IndexError` once a level holds numeric values; after such a selection a one-element key gives no rows if it names a child and raises `ParameterNotFoundError` if it does not.


## [3.33.7] - 2026-10-18

### Fixed

- Correct dataset group identity and membership validation, and load flat-file memberships and group values in group order while preserving empty datasets.


## [3.33.6] - 2026-10-18

### Fixed

- `LinearAverageRateTaxScale.calc` now taxes a base at or above the last threshold at the last average rate. It used to return 0 for such bases unless the last threshold was infinity, as `MarginalRateTaxScale.to_average` sets it.


## [3.33.5] - 2026-10-18

### Fixed

- Converting a one-bracket rate scale no longer raises `UnboundLocalError`, zero-origin marginal singletons preserve their tax calculations, and converting an empty linear-average scale gives an empty marginal scale.


## [3.33.4] - 2026-10-15

### Changed

- Core's country smoke CI installs policyengine-us 2.42.13 with spm-calculator 1.0.0.post1, since the pinned policyengine-us 1.824.1 is no longer on PyPI.


## [3.33.3] - 2026-10-12

### Changed

- - Publish to PyPI with trusted publishing instead of the organisation-wide PyPI token.


## [3.33.2] - 2026-10-10

### Changed

- Add regression coverage for reform and baseline fidelity when subsampling simulations after calculations.


## [3.33.1] - 2026-10-10

### Fixed

- Rebuild subsamples from current source inputs and loaded memberships, preserve each input weight column's entity total, select with available requested-period or dataset-period weights, and discard pre-sample calculation branches, including caller-created branches.


## [3.33.0] - 2026-10-10

### Added

- Simulation.drop_computed_arrays() deletes every value a simulation holds except inputs, for branches whose policy changes after they are created.

### Changed

- Branch input changes prevent caching stale calculations and rerun outermost `calculate` and `calculate_add` calls up to ten times, with exact repeated input transitions and results in other branches able to settle under the usual cache restrictions; unchanged direct inputs skip invalidation, branch input stores disable macro-cache reads, `apply_reform` preserves surviving supplied input tiers, branch input helpers share overlapping-cache cleanup with ordinary input helpers, and restored calculated values are invalidated conservatively.

### Fixed

- Branch input changes invalidate derived values while preserving supplied inputs, independent caches, guarded retry effects, fixed-point settlement, branch dumps and disk invalidation order, with read-only foreign calculations reused within each attempt only while their captured input and branch-registration dependencies remain current.


## [3.32.29] - 2026-10-09

### Fixed

- Period-splitting input helpers now preserve supplied inputs in memory or on disk, replace calculated sub-period values, and invalidate overlapping caches consistently with the supplied-input tier record.


## [3.32.28] - 2026-10-09

### Fixed

- Cache `calculate_add` and `calculate_divide` results as derived only where a plain read returns them without changing dtype, preserving visible inputs and allowing explicit aggregate refresh after an input changes or is deleted.


## [3.32.27] - 2026-10-09

### Fixed

- Fix compound period disk storage on Windows while preserving legacy filename restores and clone isolation.
- Keep input records aligned with memory/disk storage across deletion, copies, handlers, subsampling, period aliases, and early years; custom handlers must use `holder._set` or `holder.set_input` for inputs, since `put_in_cache` values are excluded from input export and reform replay and no longer redirected to the input's branch.


## [3.32.26] - 2026-10-09

### Fixed

- Give independently created temporary holder storages distinct directories, create caller-supplied storage directories on first use, and clear stale enum metadata when replacing enum values with plain arrays.


## [3.32.25] - 2026-10-09

### Changed

- Cancel superseded pull request CI runs and give every test and lint job a timeout, so hung or outdated jobs free shared GitHub Actions runners.


## [3.32.24] - 2026-10-08

### Changed

- Restore non-derived dumped values as recorded inputs using derived-period marks and an explicit format marker, warn for ambiguous legacy dumps, evict affected fast-cache entries on holder writes and deletes, reject non-numeric uprating and defined_for conditions, and preserve existing variables when a replacement is rejected.


## [3.32.23] - 2026-10-08

### Fixed

- Fix simulation copying and same-process unpickling, preserve `EnumArray` subclasses and enum metadata through pickling, and allow legacy enum arrays to be re-pickled.


## [3.32.22] - 2026-10-08

### Changed

- The release workflow deploys the documentation site again, from a Docs job that runs once the tests pass and the release reaches PyPI; the deploy step had been skipped on every release since September 2024 because it checked a matrix the Test job no longer has.


## [3.32.21] - 2026-10-07

### Changed

- Pull requests now run actionlint on the GitHub Actions workflows, and the release workflow quotes the version it passes to towncrier and uses the `skip-existing` input of the PyPI publish action.

### Fixed

- A reform simulation's baseline branch now uses the baseline system's entities and variables (a variable the reform neutralized or redefined was neutralized or redefined in the baseline too), including after `subsample`, which also keeps the rebuilt branch traced in the reform simulation, as `__init__` does, and no longer leaves it holding the branch it replaced; a clone of a reform simulation gets a copy of the baseline branch as its own instead of sharing its source's; and each clone and branch records its own cache invalidations, so a spiral in one no longer deletes the other's cached values or inputs.


## [3.32.20] - 2026-10-06

### Fixed

- A cloned simulation or branch now calculates on itself through `calc` and `df`: `Simulation.clone` binds every method alias it copies (`calc`, `df`, and any a subclass keeps on the instance) to the copy, where before they stayed bound to the source, so `clone.calc(...)` returned the source's values and kept the source alive. A clone given its own copy of the tax-benefit system (the default for `clone`, and `get_branch(clone_system=True)`) now names the clone as that copy's simulation, and the clone's populations look variables up in the copy, so a clone can calculate a variable a reform added to its own system (it raised `VariableNotFoundError`). Holders the clone copied from its source keep the source's variable definitions, as holders do after `apply_reform`. A clone of a plain simulation given its own copy of the system no longer keeps its source alive. One sharing the system still does, through the system's `simulation`; so does a clone of a branch, through the branch's parent (`parent_branch`), and a clone of a reform simulation, through the `baseline` branch it shares.


## [3.32.19] - 2026-10-06

### Fixed

- A simulation's temporary on-disk storage folder (`openfisca_*`) is now removed, instead of being left behind, once the simulation and everything in the same process that reads files in it or stores values in a folder inside it have been garbage-collected, or at interpreter exit, except the subfolders of disk storages that preserve theirs (`preserve_storage_dir`). Clones, and processes forked from the one that made the folder, make the disk storages they need themselves in folders of their own, and disk storages cloned, copied, pickled or forked from one another write a new file rather than over a file another of them reads, including files one of them read back with `restore` before they were cloned, copied or forked (a later `restore` reads whatever files are there). A disk storage no longer removes the folder containing its own, such as a folder the caller chose as `_data_storage_dir`. Between processes the folder still belongs to the process that made it: removing it there removes everything in it, including a folder a forked process made inside it, even while that process reads it.


## [3.32.18] - 2026-10-06

### Fixed

- When two earlier inputs in a variable's own unit start on the same day (such as `2012` and `year:2012:2` for a yearly variable), uprating now starts from the one that ends last, the input auto-carry-over would carry, so the uprated value no longer depends on which input was stored first or on whether it is in memory or on disk.


## [3.32.17] - 2026-10-05

### Fixed

- Simulations and storages cloned from one another no longer write over each other's values in on-disk storage: a value stored for a key whose file a clone also reads goes to a new file of its own. Each cloned simulation also keeps its own record of user inputs, so `apply_reform` on one no longer keeps, as an input, a value it calculated for a period the other was given as input.
- Uprating now starts from the latest earlier input in the variable's own unit and skips periods the simulation calculated, and a yearly input given through a `set_input` helper now replaces months already calculated instead of keeping them, so calculating intermediate periods first no longer compounds rounding or truncation, or carries an eligibility mask, a default or a calculated month into later uprated values.


## [3.32.16] - 2026-10-03

### Fixed

- Auto-carry-over now carries only inputs, taking the latest one stored for a period that starts no later than the requested period, so a carried value no longer depends on which periods were calculated first or on a later input.


## [3.32.15] - 2026-10-03

### Fixed

- Let vectorial parameter nodes be copied, deep-copied and pickled, so a reform that calls `modify_parameters` keeps a cached fancy-indexing node as a node, and stop reading a child node by name (`node.owner`) from raising `TypeError`.


## [3.32.14] - 2026-10-03

### Changed

- The dev dependency on pytest-rerunfailures now requires 16.2 or later, whose reruns no longer leave a module-scoped fixture cached for later test modules.

### Fixed

- Tracing a simulation no longer switches tracing on in the parameter tree of its tax-benefit system, so other simulations, branches and clones of the system stay untraced, every traced simulation and branch records the parameters its formulas read under its own tracer and branch name, and traced parameter nodes can be copied, deep-copied, pickled, iterated and converted to arrays like untraced ones.


## [3.32.13] - 2026-10-03

### Fixed

- Stop giving every holder's in-memory storage an empty set of shared keys: a storage now has one only while it shares an array with the storage it was cloned from, which removes about 1.3 MB per simulation for a country with 6,000 variables (the 3.32.12 increase that pushed policyengine-us YAML test batches past their CI runners' memory).


## [3.32.12] - 2026-10-02

### Changed

- `Simulation.get_branch` no longer copies every cached array into the new branch: the branch shares the simulation's numpy arrays (other than masked arrays) and copies each one only when it first reads it, so arrays a branch never reads are not copied, while an ordinary `Simulation.clone()` still copies every array; results are unchanged unless code writes in place into a simulation's cached array after branching, which a branch that has not yet read that array now sees.


## [3.32.11] - 2026-09-30

### Changed

- Warn when a Hugging Face repo that requires authentication (private or gated) is downloaded with no HUGGING_FACE_TOKEN available, so that a 401 from a missing token, or a 403 from a cached token that is not approved for a gated repo, is easy to trace.


## [3.32.10] - 2026-09-29

### Changed

- Allow downstream packages to use pytest 9 while retaining pytest 8 compatibility.


## [3.32.9] - 2026-09-29

### Fixed

- Send the HUGGING_FACE_TOKEN when downloading from public but gated Hugging Face repos, not only private ones, so gated dataset downloads no longer fail with a 401 gated-repo error.


## [3.32.8] - 2026-09-27

### Fixed

- Uprating an input variable no longer raises `TypeError` when its uprating parameter has no value at the start of the known or the requested period (the parameter is held flat where it has no value), and it now always uprates from the latest known earlier period rather than one picked by list position.


## [3.32.7] - 2026-09-25

### Fixed

- Fix `test_download_private_repo_no_token`, which passed only because `hf_hub_download` was called and its `assert_not_called()` raised inside `pytest.raises(Exception)`, so it now asserts that a private repo with no token available non-interactively passes `token=None` to `hf_hub_download` without prompting or raising.


## [3.32.6] - 2026-09-16

### Fixed

- `Variable.clone()` now preserves attributes inherited from a baseline variable via a reform's `update_variable` (using `empty_clone` + a `__dict__` copy instead of re-running `__init__`), so cloning a reformed tax-benefit system — as the YAML test runner and branch calculations do for every variable — no longer raises `Missing attribute 'value_type'`.


## [3.32.5] - 2026-09-10

### Fixed

- Resolve CI country smoke tests with exact compatible legacy US, UK, and SPM versions alongside the Core checkout.


## [3.32.4] - 2026-09-08

### Changed

- Document the Hugging Face dataset download inputs and returned local file path, and correct its optional argument annotations.


## [3.32.3] - 2026-09-04

### Fixed

- Correct the public type annotations for methods that add, replace, and update variables.


## [3.32.2] - 2026-09-04

### Fixed

- Parameter loading now rejects uprating rounding rules placed where they would be silently ignored.


## [3.32.1] - 2026-09-02

### Changed

- Documented the `Dataset.FLAT_FILE` option alongside the other `Dataset.data_format` values.


## [3.32.0] - 2026-09-02

### Fixed

- Made release tagging use the version in `pyproject.toml`, run only after successful PyPI publication, and report tag-push failures or an existing version tag that identifies a different commit.

### Removed

- Removed support for Python 3.9 and 3.10; PolicyEngine Core now requires Python 3.11 or later.


## [3.31.1] - 2026-08-28

### Changed

- Removed a stray scratch notebook (test.ipynb) that was accidentally committed to the repository root.


## [3.31.0] - 2026-08-14

### Added

- Warn when a dataset contains columns that do not match any variable in the tax-benefit system, instead of silently ignoring them.


## [3.30.4] - 2026-08-04

### Fixed

- Fix `Microsimulation.calculate_add` and `calculate_divide` to honor `map_to` for both values and weights.


## [3.30.3] - 2026-07-21

### Fixed

- Fix InMemoryStorage period-key parsing so anchored year periods (e.g. a year-defined input set at a non-January month), whose string form contains colons, no longer crash get_known_periods and get_known_branch_periods; reject colon branch names and mid-month-anchored periods loudly at put time (their keys cannot round-trip; see #526).


## [3.30.2] - 2026-07-20

### Fixed

- Fixed subsample so the rebuilt baseline branch keeps the baseline tax-benefit system instead of the reform system, with canonical branch wiring and no stray branches key.


## [3.30.1] - 2026-07-19

### Fixed

- Fixed nested simulation cache deletion so perturbation branches recompute inherited values without mutating parent storage.


## [3.30.0] - 2026-07-09

### Fixed

- Formula-time randomness is now rejected by a static check when a variable is registered, instead of a runtime guard that mutated the process-global `numpy.random`. This fixes intermittent, misattributed `NonDeterministicFormulaError`s raised under concurrent simulations, where one thread's running formula collided with another thread's legitimate setup seeding in `Simulation.__init__` (policyengine-core#518). The check fails fast at load, names the offending variable, and additionally catches `from numpy.random import ...` drawing functions and module-scope generators that the runtime guard could not.

### Removed

- The internal `policyengine_core.simulations.randomness_guard` module (the `forbid_randomness` runtime guard added in 3.27.0) has been removed. Formula-time randomness is now rejected statically at variable registration, and `NonDeterministicFormulaError` now lives in `policyengine_core.errors` (also re-exported from `policyengine_core.variables.formula_randomness`).


## [3.29.2] - 2026-07-08

### Changed

- `Reform.from_dict` now applies bare date keys (e.g. `"2026-01-01"`) from that instant onward instead of for a single day, detects period formats explicitly instead of via a bare `try/except`, sorts entries chronologically so multi-entry reforms are order-independent, and propagates parameter-update errors instead of silently swallowing them. Explicit ranges (`"start.stop"`) and compound periods (`"year:2026:5"`) remain bounded, and `from_api` now emits explicit ranges so single-year API policies stay bounded.


## [3.29.1] - 2026-07-06

### Fixed

- `SingleAmountTaxScale.calc()` now preserves the bracket amounts' dtype, so boolean `single_amount` brackets (`amount_unit: bool`) return a boolean array instead of an int64 `0`/`1` array; this restores logical NOT (`~`) on the result, which previously performed a bitwise negation and silently produced wrong values.


## [3.29.0] - 2026-07-06

### Added

- Support scale threshold uprating via bracket-level `metadata.uprating` (value side), bracket per-component `metadata.threshold.uprating`/`metadata.amount.uprating`, bracket `metadata.uprate_thresholds`, and scale-level `metadata.threshold_uprating`, without changing the working per-leaf `threshold.metadata.uprating` form.


## [3.28.1] - 2026-07-06

### Fixed

- Warn when a parameter YAML node carries an unknown key beside `values:` (for example an `uprating:` block misplaced outside `metadata:`), which was previously dropped silently.


## [3.28.0] - 2026-06-26

### Removed

- Removed the policyengine-bundles metadata contract check from core pull-request CI.


## [3.27.1] - 2026-06-11

### Fixed

- Exempt attributes inherited from a baseline variable (via reform `update_variable`) from the exclusive computation-mode check. The check now applies only to modes a variable class declares itself, so reforms may redeclare a formula variable with `adds`/`subtracts` while inherited baseline formulas keep their runtime precedence. Runtime `uprating` assignments still count as explicit declarations.


## [3.27.0] - 2026-06-04

### Added

- Forbid random number generation inside variable formulas. A rules-engine formula must be a pure, deterministic function of its inputs, so any call to `numpy.random` or the standard library `random` module while a formula runs now raises `NonDeterministicFormulaError`. Stochastic inputs must be precomputed deterministically when building the dataset. Removes the per-variable `np.random.seed` previously applied before each calculation, which existed only to make formula-level randomness reproducible.


## [3.26.11] - 2026-05-21

### Fixed

- Preserve computed structural dataset variables when subsampling simulations.


## [3.26.10] - 2026-05-17

### Changed

- Derive microsimulation weights from household weights instead of entity-specific weight variables.


## [3.26.9] - 2026-05-17

### Changed

- Exclude pseudo-inputs and calculated values from simulation input exports by default.


## [3.26.8] - 2026-05-17

### Changed

- Disallow variable definitions that combine formula, adds/subtracts, and uprating computation modes.


## [3.26.7] - 2026-05-17

### Changed

- Disallowed formula-time randomness through `random()`, directing model authors to use input seed or draw variables instead.


## [3.26.6] - 2026-05-17

### Fixed

- Raised a clear error when numeric simulation inputs contain NaN values.


## [3.26.5] - 2026-05-14

### Fixed

- Fixed uprating dependency sorting for cloned parameter subtrees with duplicate parameter names.


## [3.26.4] - 2026-05-14

### Fixed

- Use safe YAML loaders and remove dynamic eval from parameter breakdown handling.


## [3.26.3] - 2026-05-14

### Fixed

- Preserve values passed through dispatched `set_input` handlers across cache invalidation.
- Apply chained parameter uprating dependencies in deterministic dependency order.


## [3.26.2] - 2026-05-14

### Fixed

- Avoid constructing macro-cache metadata during calculations when macro-cache reads are disabled.


## [3.26.1] - 2026-05-07

### Changed

- Added provider-neutral AI engineering guidance for tests, documentation review, pull requests, and changelog fragments.

### Fixed

- Fixed enum encoding for HDF5-style UTF-8 byte-string arrays containing non-ASCII enum member names.


## [3.26.0] - 2026-05-04

### Added

- Added dependency-free runtime metadata for bundle validation.


## [3.25.4] - 2026-04-30

### Fixed

- Preserve user-provided ETERNITY inputs across cache invalidation when they were set for an ordinary period.


## [3.25.3] - 2026-04-28

### Changed

- Updated GitHub Actions workflows for Node 24-compatible action runtimes.


## [3.25.2] - 2026-04-21

### Fixed

- `Simulation.subsample` now invalidates `_fast_cache`. Previously, entries populated by `to_input_dataframe` held pre-subsample arrays that survived `build_from_dataset` and were returned by the fast-path short-circuit in `Simulation.calculate` whenever a caller passed `decode_enums=False`, triggering "size X != Y = count" projection errors in downstream code (e.g. `person.household("household_weight", period)` inside `person_weight`).


## [3.25.1] - 2026-04-18

### Fixed

- Iterate only existing holders in `_invalidate_all_caches`. The 3.24.4-era implementation walked every variable in the tax-benefit system and lazy-created a `Holder` for each one, inflating `apply_reform` from milliseconds to seconds in downstream packages with thousands of variables (policyengine-us YAML full-suite went from ~17 min to ~51 min per job and started timing out at the 1-hour GitHub Actions limit). Untouched variables have no holder and therefore nothing to wipe, so iterating `population._holders.values()` on each population recovers the original performance while keeping the set_input preservation behaviour introduced in #475.


## [3.25.0] - 2026-04-18

### Added

- Add a downstream preflight smoke test (`tests/smoke/test_country_init.py`) that instantiates `CountryTaxBenefitSystem()` from the currently-published `policyengine-us` and `policyengine-uk` against the core under test. Catches the class of cross-repo regressions that the existing `RUN_SMOKE_TESTS`-gated microsimulation smoke test misses — breakdown-validator errors at parameter load, `_fast_cache`-init assumptions, and any other init-time changes that happen to break downstream country models. Also extends the smoke job in `.github/workflows/pr.yaml` to install `policyengine-uk` alongside `policyengine-us`.

### Fixed

- Guard `invalidated_caches` mutation sites in `Simulation` against the attribute being missing, matching the pattern used for `_fast_cache` in #474. Country-package subclasses that override `__init__` without calling `super().__init__` can skip initialising this private attribute, so `purge_cache_of_invalid_values` and `invalidate_cache_entry` now fall back gracefully instead of raising `AttributeError`.


## [3.24.4] - 2026-04-18

### Fixed

- Preserve `set_input` values across `apply_reform`. The H3 cache invalidation wiped every variable's `_memory_storage._arrays`, which also wiped user-provided dataset inputs loaded via `set_input`. Country-package subclasses calling `set_input` during construction and then applying a structural reform (the `policyengine-uk` pattern) silently lost their datasets. Now tracks `set_input` provenance and replays those values after the invalidation wipe; formula-output caches are still invalidated as before.
- Restore nested-branch input inheritance and cover situation-dict `set_input`. Three follow-ups on top of the `Simulation.set_input` preservation: (1) `Holder.set_input` also records `_user_input_keys` so situation-dict inputs routed through `SimulationBuilder.finalize_variables_init` survive `apply_reform`, not only inputs set via `Simulation.set_input`; (2) `Holder.get_array` walks up `simulation.parent_branch` before falling back to `default`, so a sub-branch (e.g. `no_salt` cloned from `itemizing`) still sees inputs set on its ancestor — the C1 fallback-to-`default`-only broke the country-package nested-branch pattern; (3) `GroupPopulation.clone` now passes the cloned population (not the source) to `holder.clone`, so group-entity holders on a `get_branch` clone point at the cloned simulation and branch-aware lookups resolve correctly. Unblocks `PolicyEngine/policyengine-us#8066` (the `tax_unit_itemizes` integration test crashing with `TypeError: int() argument ... not 'NoneType'` under core 3.24.x because `state_fips` got wiped, plus a follow-up infinite recursion in `tax_liability_if_itemizing` once the state_fips wipe was resolved).


## [3.24.3] - 2026-04-17

### Changed

- Update `CONTRIBUTING.md` and `README.md` to document the towncrier `changelog.d/` workflow. The old `changelog_entry.yaml` + `make changelog` flow was deprecated some time ago; the contributor docs still instructed new contributors to use it, so PRs kept adding `changelog_entry.yaml` that the PR CI's "Check changelog fragment" step rejects.


## [3.24.2] - 2026-04-17

### Fixed

- Guard all `_fast_cache` mutation sites in `Simulation` against the attribute being missing. `Simulation.__init__` initialises `self._fast_cache = {}`, but country-package subclasses (e.g. `policyengine_uk.Simulation`) legitimately override `__init__` without calling `super().__init__`, so `set_input`, `delete_arrays`, and `purge_cache_of_invalid_values` were raising `AttributeError` on those subclasses.
- Compare `assert_near` operands at float32 when one operand is already float32, otherwise at float64. Keeps the H6 fix that catches dollar-level differences on multi-million-dollar float64 values, without surfacing float32 storage rounding (e.g. `8.91` stored as float32 vs the Python literal `8.91`) as spurious test failures in YAML tests against float-typed Variables.


## [3.24.1] - 2026-04-17

### Fixed

- Add `clear_parent_cache` and `mark_as_modified` to `ParameterScale` so `Parameter.update()` no longer raises `AttributeError` when backdating parameters that live inside a scale bracket. Regression surfaced by `policyengine_uk.backdate_parameters(... "2015-01-01")` after the `_fast_cache` work in #448/#436.


## [3.24.0] - 2026-04-17

### Added

- Added ruff check linting configuration with E and F rules to catch common Python errors.
- Support Python 3.9 and 3.10 (in addition to 3.11–3.14). On Python 3.9, NumPy is pinned to `<2.1`.
- Support for Python 3.14.

### Changed

- Upgrade breakdown enum mismatch from WARNING to ValueError for early detection of parameter key errors.
- Migrated from changelog_entry.yaml to towncrier fragments to eliminate merge conflicts.
- Migrate from pip to uv for dependency management in Makefile and CI workflows.
- Optimize simulation calculate with fast cache and vectorial parameter lookups.
- Switched code formatter from black to ruff format.

### Fixed

- ``Simulation.apply_reform`` now invalidates every cached value (``_fast_cache``, in-memory holder storage, on-disk holder storage, ``invalidated_caches``) and cascades the invalidation into every branch. Previously those caches still contained pre-reform values, so subsequent ``calculate`` calls returned stale values even though the tax-benefit system had been mutated.
- Compare values in ``float64`` instead of ``float32`` inside ``assert_near`` and ``tools.assert_near``. Previously both operands were downcast to ``float32`` before the diff, so values above ~16M silently lost precision and tests expecting, e.g., 25_000_001 happily passed on 25_000_000. Note: one existing tax-scale test relied on the 0.3-is-representable-in-float32 accident and has been updated to request a tolerance of 1e-10.
- Pass ``minlength=self.count`` to ``numpy.bincount`` in ``GroupPopulation.sum`` (no-role branch) and ``GroupPopulation.nb_persons`` (no-role branch) so the result always has one cell per entity. Previously, when the highest-indexed entity had zero members, ``bincount`` returned a shorter array that silently misaligned downstream broadcasting.
- Fix clone() to update parent references and clear_parent_cache to invalidate root node cache.
- Refuse to interpret introspection / dunder attribute lookups as dataset-key loads in ``Dataset.__getattr__``. Previously any missing attribute (``hasattr``, ``copy.deepcopy``, ``pickle.dumps``, debugger ``repr``) triggered a real H5 / CSV load — leaking file handles, triggering network downloads for ``FLAT_FILE`` + ``url`` pipelines, and crashing during serialization with cryptic errors. ``__getattr__`` now raises ``AttributeError`` for names starting with ``_``.
- Raise a descriptive ``ValueError`` when calling ``Period.get_subperiods`` on an ``ETERNITY`` period. Previously the call crashed with ``TypeError: 'float' object cannot be interpreted as an integer`` because ``size`` is ``float("inf")`` for ETERNITY periods, and the YEAR subperiod branch passed it straight to ``range(...)``.
- Fix _fast_cache invalidation bug in set_input and add cache tests.
- Use a stable hash (SHA-256) when seeding ``numpy.random`` from situation inputs and variable names, so ``random()`` produces reproducible results across Python processes regardless of ``PYTHONHASHSEED``. Also sort keys when hashing situation inputs so equivalent situations built in different dict orders produce the same seed.
- Stop ``Holder.get_array`` from silently returning values stored under an arbitrary branch when the requested branch has no value for the period. The fallback now only returns the ``default`` branch's value (or ``None`` if that is also empty), preventing reform vs. baseline cross-contamination. Also pass ``branch_name`` through the auto-carry-over path and sort known periods temporally (by ``period.start``) instead of lexicographically.
- Drop the ``Singleton`` metaclass from ``SimulationMacroCache``. Each simulation now constructs a fresh cache instance instead of mutating a process-wide one, so ``cache_folder_path`` / ``cache_file_path`` from one simulation can no longer overwrite another's, and ``country_version`` is read from the actual ``TaxBenefitSystem`` currently being cached (instead of whichever one constructed the singleton first).
- Fix invalid YAML in push workflow (`with:` and `token:` on the same line) that was causing all post-merge runs to fail with zero jobs, blocking version bumps and PyPI publishes.
- Isolate reform parameters from the baseline by cloning the parameter tree and resetting ``_parameters_at_instant_cache`` when a ``Reform`` is constructed. Previously both were shared by reference, so any direct ``self.parameters.path.update(...)`` in ``Reform.apply()`` mutated the baseline in place and stale cached ``ParameterNodeAtInstant`` objects kept returning the baseline's pre-reform view.
- Fix several surgical Medium-severity bugs: ``@uprated`` now uses ``numpy.all(old == 0)`` instead of Python ``all(old)`` when deciding whether to fall back to the previous formula (bug M1); single-point axes in ``SimulationBuilder`` no longer divide by zero (bug M8); ``Dataset.download(release://org/repo/tag/file-with/slashes)`` parses file paths containing slashes correctly (bug M10); every ``requests.get/post`` in the core now has an explicit timeout (bug M11); and the default ``datetime.date`` variable value is a fixed ``datetime.date(1970, 1, 1)`` instead of the timezone-dependent ``datetime.date.fromtimestamp(0)`` (bug M13).
- Respect ``branch_name`` in ``InMemoryStorage.delete`` and ``OnDiskStorage.delete``. Previously these wiped every branch's data regardless of the requested ``branch_name`` (either entirely when ``period`` was ``None``, or by period containment only when ``period`` was set), so reform cache invalidation also cleared the baseline's cache.
- Correctly subtract parameter values when a ``subtracts`` list element refers to a parameter (previously the parameter value was added instead of subtracted, making the formula off by 2x the parameter value).
- Key ``_tax_benefit_system_cache`` in ``policyengine_core.tools.test_runner`` on the baseline object itself (via ``weakref.WeakKeyDictionary``) instead of ``id(baseline)``. CPython reuses object ids after GC, so a collected baseline could hit a stale cache entry belonging to a completely different TBS, silently sharing test setup across unrelated baselines.
- Migrate push workflow to use GitHub App token (APP_ID / APP_PRIVATE_KEY) instead of the expired `POLICYENGINE_GITHUB` PAT, so the `versioning` job can push the "Update PolicyEngine Core" commit that triggers Test + Publish. Matches the pattern already used by policyengine-us, policyengine-api, and several other PolicyEngine repos.

### Removed

- Support for Python 3.10 (following SPEC 0 policy).


# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.23.6] - 2026-01-25 14:03:25

### Fixed

- Fixed pandas 3.0 compatibility in ParameterNodeAtInstant.__getitem__() by converting pandas StringArray to numpy array before using for fancy indexing (fixes

## [3.23.5] - 2026-01-25 04:19:17

### Fixed

- Fixed pandas 3.0 compatibility in Enum.encode() by using positional access (.iloc[0]) for pandas Series instead of label-based access (array[0]), which fails with KeyError when Series has a non-integer index (fixes

## [3.23.4] - 2026-01-24 15:41:39

### Fixed

- Fixed pandas 3.0 compatibility issues with StringDtype and StringArray

## [3.23.3] - 2026-01-17 18:14:48

### Fixed

- Handle empty HUGGING_FACE_TOKEN gracefully in CI environments. Empty strings are now treated the same as None, and non-interactive environments (like CI) return None instead of hanging on getpass prompt.

## [3.23.2] - 2026-01-15 22:17:08

### Added

- Documentation for Reform.from_dict() method with examples covering basic reforms, multiple parameters, bracket syntax, period formats, and Microsimulation integration.

## [3.23.1] - 2025-12-14 23:36:30

### Fixed

- Optimisation improvements for loading tax-benefit systems (caching).

## [3.23.0] - 2025-12-03 22:11:27

### Changed

- Invalid enum values now raise ValueError instead of logging a warning and returning index 0. This prevents silent data corruption when incorrect enum strings are passed to simulations.

## [3.22.2] - 2025-12-03 01:03:13

### Fixed

- Allow NumPy 2.3+ for Python 3.14 compatibility (fixes temporary elision bug causing incorrect microsimulation results)

## [3.22.1] - 2025-12-02 15:43:09

### Fixed

- Issue of running on windows because of not having UTF-8 encoding.

## [3.22.0] - 2025-12-01 15:19:17

### Changed

- Optimised enum encoding using searchsorted instead of np.select.
- Optimised empty_clone using object.__new__() instead of dynamic type creation.
- Added lru_cache to period and instant string parsing.
- Vectorised random() function using PCG hash instead of per-entity RNG instantiation. Note that this changes random value sequences - simulations using random() will produce different (but still deterministic) values.
- Added warning logging for invalid enum string values during encoding.

## [3.21.0] - 2025-11-27 16:18:36

### Added

- Subdirectory support for hf:// URLs (e.g., hf://owner/repo/path/to/file.h5).
- Google Cloud Storage support with gs:// URL scheme (e.g., gs://bucket/path/to/file.h5).

## [3.20.1] - 2025-10-01 17:01:19

### Fixed

- NumPy 2.x structured array dtype compatibility when using axes with parameters that have different field subsets (e.g., ACA rating areas)

## [3.20.0] - 2025-08-12 15:53:31

### Added

- Easy way to update parameters with uprating behaviour.

## [3.19.4] - 2025-07-28 09:17:29

### Fixed

- UK microsimulation class handling.

## [3.19.3] - 2025-07-24 18:10:45

### Added

- regression test ensuring base Projector.transform raises

### Fixed

- Projector.transform now raises NotImplementedError

## [3.19.2] - 2025-07-24 17:03:30

### Fixed

- Fix NumPy 2.1.0 random seed overflow issue by ensuring seeds are always non-negative

## [3.19.1] - 2025-07-24 14:00:15

### Fixed

- Add test retry mechanism to handle intermittent CI failures

## [3.19.0] - 2025-07-23 00:48:51

### Changed

- added support for python 3.13.0
- upgraded dependency to numpy 2.1.0

## [3.18.0] - 2025-07-22 20:16:08

### Changed

- Update microdf_python dependency to >=1.0.0.

## [3.17.1] - 2025-07-12 14:22:53

### Fixed

- Bug causing to_input_dataframe to include bad time periods.

## [3.17.0] - 2025-06-05 20:14:47

### Added

- Default input and output periods to Simulation constructor.

## [3.16.6] - 2025-04-09 09:40:30

### Added

- Error handling for HF downloads.

## [3.16.5] - 2025-04-02 09:54:58

### Fixed

- Subsampling logic.

## [3.16.4] - 2025-03-25 15:06:42

### Fixed

- Bug causing some reforms to fail.

## [3.16.3] - 2025-02-06 15:38:10

### Fixed

- Fix file writing on windows.

## [3.16.2] - 2025-01-28 07:08:07

### Fixed

- Bug in parametric reforms.

## [3.16.1] - 2024-12-20 12:56:31

### Changed

- Explicitly set local directory when downloading datasets from Hugging Face

## [3.16.0] - 2024-12-18 15:12:25

### Changed

- Refactor all Hugging Face downloads to use the same download function
- Attempt to determine whether a token is necessary before downloading from Hugging Face
- Add tests for this new functionality

## [3.15.0] - 2024-12-05 14:47:01

### Added

- Chained reform handling in TaxBenefitSystems.

## [3.14.1] - 2024-12-02 16:35:14

### Changed

- Replaced coexistent standard/HuggingFace URL with standalone URL parameter
- Fixed bugs in download_from_huggingface() method
- Create utility function for pulling HuggingFace env var

## [3.14.0] - 2024-11-29 16:08:25

### Added

- Support for HuggingFace-hosted H5 file inputs.

## [3.13.0] - 2024-11-27 13:12:44

### Added

- HuggingFace upload/download functionality.

## [3.12.5] - 2024-11-20 13:13:13

### Changed

- update the psutil requirement to version 6
- update the furo requirment to <2025
- update the markupsafe requirement to <3

## [3.12.4] - 2024-11-11 14:20:12

### Fixed

- Datasets writing downloaded data now use an atomic_write to write it to disk. This prevents other processes attempting to read a partial file or clobbering each other.

## [3.12.3] - 2024-11-04 16:29:34

### Fixed

- Bug in labour supply responses.

## [3.12.2] - 2024-11-01 21:39:35

### Added

- Compatibility settings for editable installs

## [3.12.1] - 2024-11-01 11:36:53

### Fixed

- Bug causing Enums to fail in some simulations.

## [3.12.0] - 2024-10-30 18:46:15

### Changed

- update the ipython requirement to version 8

## [3.11.1] - 2024-10-29 20:04:02

### Changed

- Replace custom implementation of microdf with deployed version

## [3.11.0] - 2024-10-24 11:04:12

### Fixed

- Bug causing subsample to not work in some situations.

## [3.10.0] - 2024-10-17 15:59:10

### Added

- Two tests related to extensions that were previously removed

### Changed

- Shallow copy GroupEntities and PopulationEntity when cloning TaxBenefitSystem object

## [3.9.0] - 2024-10-09 20:29:35

### Changed

- Shallow copy entities between TaxBenefitSystem objects when cloning

## [3.8.2] - 2024-10-01 19:33:10

### Changed

- Updated README.md

## [3.8.1] - 2024-09-27 10:43:12

### Changed

- Set test runner's default period as underlying simulation's default period
- Prevented crashing when absolutely no date is provided anywhere for tests

## [3.8.0] - 2024-09-26 12:00:25

### Added

- Randomness based on entity IDs as seeds.
- OpenFisca-Core imports.

## [3.7.1] - 2024-09-26 00:13:13

### Changed

- Renamed sim_macro_cache.py to simulation_macro_cache.py

## [3.7.0] - 2024-09-24 18:10:25

### Added

- Simulation subsampling.

## [3.6.6] - 2024-09-09 13:52:47

### Changed

- Disable macro cache by default.

## [3.6.5] - 2024-09-04 21:19:20

### Fixed

- Corrected logic with Simulation.check_macro_cache to prevent undesirable caching

## [3.6.4] - 2024-09-03 18:42:55

### Changed

- Ensure that every instance of 'Simulation' class has 'dataset' attribute, even if equal to 'None'
- Add better safeguards to 'check_macro_cache' method of 'Simulation' class

## [3.6.3] - 2024-09-02 22:01:19

### Fixed

- Syntax error in Simulation class

## [3.6.2] - 2024-09-02 13:04:21

### Added

- Added class SimulationMacroCache for macro simulation caching purposes.

## [3.6.1] - 2024-08-31 16:13:07

### Added

- Added class SimulationMacroCache for macro simulation caching purposes.

## [3.6.0] - 2024-08-28 16:41:26

### Fixed

- Bugs in typing and Dataset saving.

## [3.5.3] - 2024-08-21 14:34:52

### Changed

- Fixed script to initialize a reform within the simulation

## [3.5.2] - 2024-08-17 19:28:38

### Changed

- change mypy version from 1.11.1 to <2

## [3.5.1] - 2024-08-08 15:17:05

### Fixed

- fixed bug where uprating was causing nan.

## [3.5.0] - 2024-08-08 15:16:12

## [3.4.0] - 2024-08-07 12:42:36

### Added

- Flat file export option to simulations.

## [3.3.0] - 2024-08-02 09:09:51

### Added

- Simulation loading from dataframes.
- Simulation `start_instant` attribute.

## [3.2.0] - 2024-07-28 19:28:05

### Changed

- Reform syntax to increase flexibility.

## [3.1.0] - 2024-07-26 00:28:31

### Added

- Flat file dataset option.
- Microdata weighting classes from microdf.
- Eternity dictionary reform options.

## [3.0.0] - 2024-06-26 17:08:24

### Changed

- Added support for Python 3.12

## [2.23.1] - 2024-06-06 09:09:41

### Added

- Visualization option when running tests

## [2.23.0] - 2024-06-04 19:43:13

### Added

- max_value and min_value in Variable class.

## [2.22.0] - 2024-05-31 11:12:13

### Fixed

- Bug causing reforms affecting data to not affect caches.

## [2.21.8] - 2024-05-14 15:33:07

### Fixed

- Uncap coverage.

## [2.21.7] - 2024-05-14 15:27:27

### Fixed

- Remove name metadata tag in docs.

## [2.21.6] - 2024-05-13 16:26:53

### Changed

- Replaced unsafe numpy-Python comparison with use of numpy dtype to convert byte-string arrays to Unicode ones within enums

## [2.21.5] - 2024-05-08 15:07:51

### Fixed

- Bug in macro cache logic.

## [2.21.4] - 2024-05-08 13:39:53

### Added

- Added `.vscode` and `venv` to `.gitignore` file.

## [2.21.3] - 2024-05-08 13:36:00

### Added

- Dependency upgrade for pytest, from 7 to 8.

## [2.21.2] - 2024-05-08 08:44:48

### Fixed

- Generation of enum-typed variables

## [2.21.1] - 2024-05-07 15:44:58

### Fixed

- Bug in macro caching logic.

## [2.21.0] - 2024-05-07 12:16:05

### Added

- Ability to turn off read and write features in the macro cache.

## [2.20.0] - 2024-05-06 14:24:08

### Added

- Macro impact caching.
- Dictionary-input start-stop date reform handling.

### Fixed

- Uprating bugs.

## [2.19.2] - 2024-05-06 12:47:34

### Added

- IPython to dependencies

## [2.19.1] - 2024-04-29 15:06:58

### Fixed

- FutureWarning issue with bools and enums.

## [2.19.0] - 2024-04-16 12:51:42

### Added

- Baseline parameter node.

## [2.18.0] - 2024-03-22 10:42:19

### Added

- Parameters can now be uprated based upon fixed cadences

## [2.17.1] - 2024-03-05 13:01:42

### Fixed

- Breakdown-added parameters no longer precede uprating indices.

## [2.17.0] - 2024-03-04 11:27:40

### Changed

- Add method for propagating units to descendants for ParameterScale objects

## [2.16.1] - 2024-02-29 16:03:09

### Fixed

- Fixed a bug in Core monthlyisation.

## [2.16.0] - 2024-02-14 14:49:15

## [2.15.0] - 2024-02-08 14:32:38

### Added

- Variable inheritance in declarations.

## [2.14.0] - 2024-02-06 17:28:06

### Changed

- A variable must have a label.
- If a variable has formulas then it must not have adds/subtracts, and vice versa.

## [2.13.1] - 2024-02-06 11:28:22

### Added

- Improvements to error handling in bad variable declarations.

## [2.13.0] - 2024-01-02 15:26:52

### Added

- Simulation helper to extract individual households from a microsimulation.

## [2.12.1] - 2023-12-27 13:28:08

### Fixed

- API to reform functionality made more editable.

## [2.12.0] - 2023-12-26 18:31:31

### Added

- API ID to reform object functionality.

## [2.11.5] - 2023-12-21 10:55:47

### Fixed

- Randomness issue.

## [2.11.4] - 2023-12-19 11:12:24

### Added

- Tools for branching

## [2.11.3] - 2023-12-16 15:34:37

### Fixed

- Random seed fixed for each simulation.

## [2.11.2] - 2023-12-14 11:38:52

### Fixed

- Bug causing random behaviour differences between situations with and without axes.

## [2.11.1] - 2023-11-30 18:45:01

### Fixed

- Bug causing `subtracts` to not accept strings.

## [2.11.0] - 2023-11-22 15:55:52

### Fixed

- Reforms always apply before parameter utilities.

## [2.10.0] - 2023-11-22 15:05:43

### Fixed

- Reforms always apply before parameter utilities.

## [2.9.0] - 2023-11-12 13:23:23

### Added

- PolicyEngine API integration for reforms.

## [2.8.2] - 2023-10-09 17:52:02

### Changed

- Unpinned lower NumPy pin.

## [2.8.1] - 2023-10-05 13:24:20

### Fixed

- Bug causing YAML tests to not populate `Simulation.input_variables`.

## [2.8.0] - 2023-10-05 11:41:53

### Added

- Support for adds/subtracts targeting parameters.
- Support for adds/subtracts targeting year ranges where no parameters exist.

### Changed

- Deprecated sum_of_variables.

## [2.7.1] - 2023-10-05 11:00:40

### Fixed

- Fix bug affecting microsimulation runs in countries which use automatic period adjustments.

## [2.7.0] - 2023-10-04 19:05:58

### Added

- Automatic period adjustment helper functionality.

### Changed

- Default error threshold for tests widened to 1e-3.

## [2.6.0] - 2023-10-04 14:51:40

### Fixed

- Bump numpy version
- Fix numpy record compatibility issue

## [2.5.0] - 2023-08-02 12:54:44

### Added

- Chart formatting utilities.

## [2.4.0] - 2023-07-21 14:55:15

### Added

- Chart formatting utilities.

## [2.3.0] - 2023-06-30 08:22:27

### Added

- Optional argument for saving datasets to a specific file path.
- Safety check for Path objects not being strings.

## [2.2.1] - 2023-06-02 15:22:29

### Fixed

- A bug causing variable not found errors to sometimes fail to throw.

## [2.2.0] - 2023-05-31 11:11:09

### Fixed

- Bug causing unhelpful errors when variables are not found.

## [2.1.1] - 2023-05-24 15:11:39

### Fixed

- Fixed pytest deprecated usages since version 7, and fixed a bug that prevented new package from publishing.

## [2.1.0] - 2023-05-23 13:22:04

### Added

- Python 3.10 support.

### Fixed

- PyTest syntax updated.

## [2.0.4] - 2023-05-23 07:35:11

### Fixed

- Bug causing simulations containing multiple group entities and axes to fail to simulate.

## [2.0.3] - 2023-04-14 10:06:10

### Changed

- Removed node homogenuity check for speed.

## [2.0.2] - 2023-03-31 18:27:52

### Changed

- Added ability to pull datasets from GitHub releases.

## [2.0.1] - 2023-03-23 08:55:46

### Fixed

- A bug where public datasets would fail to download.

## [2.0.0] - 2023-03-23 02:37:29

### Changed

- Datasets API simplified and made more consistent.

## [1.12.4] - 2023-03-08 21:35:17

### Fixed

- Removed bad dependency fixes.

## [1.12.3] - 2023-03-04 22:58:51

### Fixed

- Branches stay persistent between variables.

## [1.12.2] - 2023-02-09 21:59:16

### Added

- Option for loading non-year-specific datasets.

## [1.12.1] - 2023-01-28 15:58:38

### Added

- Abolition parameters for each variable under `gov.abolitions`.

## [1.12.0] - 2023-01-27 22:28:10

### Added

- Likely high time savings for simulations making heavy usage of reforms and branches.

## [1.11.4] - 2023-01-11 23:44:12

### Fixed

- Labels and names aren't propagated in parameters.

## [1.11.3] - 2023-01-10 17:32:23

## [1.11.2] - 2023-01-04 13:05:49

### Added

- Error message for an unknown variable.

## [1.11.1] - 2023-01-04 12:51:00

### Added

- A metadata option to specify which policies are modelled and not modelled.

## [1.11.0] - 2023-01-03 20:50:02

### Added

- Adds/subtracts option for parameter names.

## [1.10.24] - 2023-01-02 20:40:49

### Changed

- Pin all package versions.

## [1.10.23] - 2022-12-18 06:12:52

### Fixed

- Fix incorrect type annotation in policyengine_core/variables/variable.py

## [1.10.22] - 2022-12-18 06:07:32

### Added

- Fixed mypy errors in several files.

## [1.10.21] - 2022-12-17 21:51:59

### Changed

- Removed seemingly unused "N_" function

## [1.10.20] - 2022-12-17 16:36:53

### Fixed

- Fixed mypy errors in policyengine_core/tracers/tracing_parameter_node_at_instant.py

## [1.10.19] - 2022-12-17 09:23:10

### Fixed

- Fixed mypy errors in tests/core/test_entities.py

## [1.10.18] - 2022-12-15 15:27:35

### Fixed

- Bugs with Enum inputs.

## [1.10.17] - 2022-12-14 15:33:46

### Added

- Added `basic_inputs`, a metadata field for the basic inputs needed to get a country model running.

## [1.10.16] - 2022-12-13 23:40:47

### Added

- Added mypy to our test suite to prevent new type regressions

## [1.10.15] - 2022-12-12 15:28:47

### Added

- Hidden input field for variables.

## [1.10.14] - 2022-12-11 23:52:13

### Fixed

- Added documentation on populating changelog entries. Also created a CONTRIBUTING.md symlink to make contributing guidelines easier to find.

## [1.10.13] - 2022-12-11 23:46:33

### Fixed

- Git config now ignores JetBrains IDE config files

## [1.10.12] - 2022-12-07 13:41:29

### Fixed

- Uprating bug affecting the UK.

## [1.10.11] - 2022-12-07 12:51:49

### Fixed

- Include scale brackets in descendants.

## [1.10.10] - 2022-12-05 16:21:04

### Fixed

- Removed warning on Enum decoding.

## [1.10.9] - 2022-12-03 15:21:15

### Fixed

- Bug with Enum decoding.

## [1.10.8] - 2022-12-02 18:11:10

### Fixed

- Singleton files have a shorter moduleName.

## [1.10.7] - 2022-11-30 20:33:21

### Fixed

- Various safety checks.

## [1.10.6] - 2022-11-30 15:19:56

### Fixed

- README.md files in parameter trees now inform metadata.

## [1.10.5] - 2022-11-28 10:37:23

### Added

- Functionality for getting all known branch-period caches.

## [1.10.4] - 2022-11-27 16:16:29

### Fixed

- Removed debug lines.

## [1.10.3] - 2022-11-27 16:08:33

### Fixed

- Fixed a bug causing Windows tests to fail.

## [1.10.2] - 2022-11-27 14:33:53

### Fixed

- Bug in defined-for causing it to be ignored.
- Branched simulations now cache variables specifically for the branch and time period, not sharing with the parent simulation.

## [1.10.1] - 2022-11-24 00:33:05

### Added

- Documentation page on reforms.

### Fixed

- Moved the uprating logic to after formulas are checked.

## [1.10.0] - 2022-11-24 00:15:28

### Added

- Variables can now specify an 'uprating' parameter.
- Variables can now specify 'adds' and 'subtracts' variable dependencies.
- Variable folders are now automatically stored in a tree.

### Fixed

- Bugs in cloned simulations.

## [1.9.0] - 2022-11-08 15:00:26

### Fixed

- Various fixes for PolicyEngine's server app.

## [1.8.1] - 2022-11-02 01:31:48

## [1.8.0] - 2022-10-23 13:41:39

### Changed

- Parameter scale components now included in `get_descendants()`.

### Fixed

- Folder paths in `Dataset`s are parsed as `Path`s.
- Empty `input:` fields are parsed as `{}`.

## [1.7.0] - 2022-10-21 12:39:50

### Added

- Metadata dictionary input to Variables.

## [1.6.0] - 2022-10-19 22:44:19

### Added

- Derivative calculation in simulations.

## [1.5.0] - 2022-10-19 16:01:51

### Added

- Branched simulations.

## [1.4.1] - 2022-10-18 18:13:09

### Added

- Plotly to dependencies

## [1.4.0] - 2022-10-18 15:28:22

### Added

- Performance improvements
- Import sorting and code health improvements

### Fixed

- Axes now work in simulations

## [1.3.0] - 2022-10-14 17:18:21

### Added

- Tests and documentation.

## [1.2.0] - 2022-10-14 10:14:40

### Added

- Parameter operations from openfisca-tools
- Dataset classes from openfisca-tools

## [1.1.3] - 2022-10-12 18:08:43

### Fixed

- Git blame reassigns OpenFisca-Core authors.

## [1.1.2] - 2022-10-12 16:25:33

### Fixed

- Bug in the country template microsimulation class failing to load data.

## [1.1.1] - 2022-10-12 15:58:34

### Added

- Behaviour to handle default datasets.

## [1.1.0] - 2022-10-12 15:33:59

### Added

- Microsimulation features
- Documentation for the CLI interface

## [1.0.6] - 2022-10-09 23:00:35

### Fixed

- Python 3.9 used in all GitHub actions.

## [1.0.5] - 2022-10-09 22:55:14

### Added

- Test that documentation builds

## [1.0.4] - 2022-10-09 22:33:24

### Added

- Type hints to most functions and classes.
- Jupyter book documentation for all modules.

## [1.0.3] - 2022-10-02 16:59:49

### Fixed

- Build action always runs.

## [1.0.2] - 2022-10-02 16:45:22

### Fixed

- Push action doesn't attempt to publish nonexistent documentation.

## [1.0.1] - 2022-10-02 16:38:34

### Fixed

- Version update action.

## [1.0.0] - 2022-10-02 16:35:17

### Changed

- Non-essential (for Python simulations) code removed.

## [0.1.0] - 2022-10-02 16:02:00

### Added

- OpenFisca-Core forked.



[3.23.6]: https://github.com/PolicyEngine/policyengine-core/compare/3.23.5...3.23.6
[3.23.5]: https://github.com/PolicyEngine/policyengine-core/compare/3.23.4...3.23.5
[3.23.4]: https://github.com/PolicyEngine/policyengine-core/compare/3.23.3...3.23.4
[3.23.3]: https://github.com/PolicyEngine/policyengine-core/compare/3.23.2...3.23.3
[3.23.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.23.1...3.23.2
[3.23.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.23.0...3.23.1
[3.23.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.22.2...3.23.0
[3.22.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.22.1...3.22.2
[3.22.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.22.0...3.22.1
[3.22.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.21.0...3.22.0
[3.21.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.20.1...3.21.0
[3.20.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.20.0...3.20.1
[3.20.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.19.4...3.20.0
[3.19.4]: https://github.com/PolicyEngine/policyengine-core/compare/3.19.3...3.19.4
[3.19.3]: https://github.com/PolicyEngine/policyengine-core/compare/3.19.2...3.19.3
[3.19.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.19.1...3.19.2
[3.19.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.19.0...3.19.1
[3.19.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.18.0...3.19.0
[3.18.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.17.1...3.18.0
[3.17.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.17.0...3.17.1
[3.17.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.6...3.17.0
[3.16.6]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.5...3.16.6
[3.16.5]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.4...3.16.5
[3.16.4]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.3...3.16.4
[3.16.3]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.2...3.16.3
[3.16.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.1...3.16.2
[3.16.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.16.0...3.16.1
[3.16.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.15.0...3.16.0
[3.15.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.14.1...3.15.0
[3.14.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.14.0...3.14.1
[3.14.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.13.0...3.14.0
[3.13.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.12.5...3.13.0
[3.12.5]: https://github.com/PolicyEngine/policyengine-core/compare/3.12.4...3.12.5
[3.12.4]: https://github.com/PolicyEngine/policyengine-core/compare/3.12.3...3.12.4
[3.12.3]: https://github.com/PolicyEngine/policyengine-core/compare/3.12.2...3.12.3
[3.12.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.12.1...3.12.2
[3.12.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.12.0...3.12.1
[3.12.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.11.1...3.12.0
[3.11.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.11.0...3.11.1
[3.11.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.10.0...3.11.0
[3.10.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.9.0...3.10.0
[3.9.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.8.2...3.9.0
[3.8.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.8.1...3.8.2
[3.8.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.8.0...3.8.1
[3.8.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.7.1...3.8.0
[3.7.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.7.0...3.7.1
[3.7.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.6...3.7.0
[3.6.6]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.5...3.6.6
[3.6.5]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.4...3.6.5
[3.6.4]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.3...3.6.4
[3.6.3]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.2...3.6.3
[3.6.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.1...3.6.2
[3.6.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.6.0...3.6.1
[3.6.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.5.3...3.6.0
[3.5.3]: https://github.com/PolicyEngine/policyengine-core/compare/3.5.2...3.5.3
[3.5.2]: https://github.com/PolicyEngine/policyengine-core/compare/3.5.1...3.5.2
[3.5.1]: https://github.com/PolicyEngine/policyengine-core/compare/3.5.0...3.5.1
[3.5.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.4.0...3.5.0
[3.4.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.3.0...3.4.0
[3.3.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.2.0...3.3.0
[3.2.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.1.0...3.2.0
[3.1.0]: https://github.com/PolicyEngine/policyengine-core/compare/3.0.0...3.1.0
[3.0.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.23.1...3.0.0
[2.23.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.23.0...2.23.1
[2.23.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.22.0...2.23.0
[2.22.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.8...2.22.0
[2.21.8]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.7...2.21.8
[2.21.7]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.6...2.21.7
[2.21.6]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.5...2.21.6
[2.21.5]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.4...2.21.5
[2.21.4]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.3...2.21.4
[2.21.3]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.2...2.21.3
[2.21.2]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.1...2.21.2
[2.21.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.21.0...2.21.1
[2.21.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.20.0...2.21.0
[2.20.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.19.2...2.20.0
[2.19.2]: https://github.com/PolicyEngine/policyengine-core/compare/2.19.1...2.19.2
[2.19.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.19.0...2.19.1
[2.19.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.18.0...2.19.0
[2.18.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.17.1...2.18.0
[2.17.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.17.0...2.17.1
[2.17.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.16.1...2.17.0
[2.16.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.16.0...2.16.1
[2.16.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.15.0...2.16.0
[2.15.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.14.0...2.15.0
[2.14.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.13.1...2.14.0
[2.13.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.13.0...2.13.1
[2.13.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.12.1...2.13.0
[2.12.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.12.0...2.12.1
[2.12.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.11.5...2.12.0
[2.11.5]: https://github.com/PolicyEngine/policyengine-core/compare/2.11.4...2.11.5
[2.11.4]: https://github.com/PolicyEngine/policyengine-core/compare/2.11.3...2.11.4
[2.11.3]: https://github.com/PolicyEngine/policyengine-core/compare/2.11.2...2.11.3
[2.11.2]: https://github.com/PolicyEngine/policyengine-core/compare/2.11.1...2.11.2
[2.11.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.11.0...2.11.1
[2.11.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.10.0...2.11.0
[2.10.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.9.0...2.10.0
[2.9.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.8.2...2.9.0
[2.8.2]: https://github.com/PolicyEngine/policyengine-core/compare/2.8.1...2.8.2
[2.8.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.8.0...2.8.1
[2.8.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.7.1...2.8.0
[2.7.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.7.0...2.7.1
[2.7.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.6.0...2.7.0
[2.6.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.5.0...2.6.0
[2.5.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.4.0...2.5.0
[2.4.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.3.0...2.4.0
[2.3.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.2.1...2.3.0
[2.2.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.2.0...2.2.1
[2.2.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.1.1...2.2.0
[2.1.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.1.0...2.1.1
[2.1.0]: https://github.com/PolicyEngine/policyengine-core/compare/2.0.4...2.1.0
[2.0.4]: https://github.com/PolicyEngine/policyengine-core/compare/2.0.3...2.0.4
[2.0.3]: https://github.com/PolicyEngine/policyengine-core/compare/2.0.2...2.0.3
[2.0.2]: https://github.com/PolicyEngine/policyengine-core/compare/2.0.1...2.0.2
[2.0.1]: https://github.com/PolicyEngine/policyengine-core/compare/2.0.0...2.0.1
[2.0.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.12.4...2.0.0
[1.12.4]: https://github.com/PolicyEngine/policyengine-core/compare/1.12.3...1.12.4
[1.12.3]: https://github.com/PolicyEngine/policyengine-core/compare/1.12.2...1.12.3
[1.12.2]: https://github.com/PolicyEngine/policyengine-core/compare/1.12.1...1.12.2
[1.12.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.12.0...1.12.1
[1.12.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.11.4...1.12.0
[1.11.4]: https://github.com/PolicyEngine/policyengine-core/compare/1.11.3...1.11.4
[1.11.3]: https://github.com/PolicyEngine/policyengine-core/compare/1.11.2...1.11.3
[1.11.2]: https://github.com/PolicyEngine/policyengine-core/compare/1.11.1...1.11.2
[1.11.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.11.0...1.11.1
[1.11.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.24...1.11.0
[1.10.24]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.23...1.10.24
[1.10.23]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.22...1.10.23
[1.10.22]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.21...1.10.22
[1.10.21]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.20...1.10.21
[1.10.20]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.19...1.10.20
[1.10.19]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.18...1.10.19
[1.10.18]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.17...1.10.18
[1.10.17]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.16...1.10.17
[1.10.16]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.15...1.10.16
[1.10.15]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.14...1.10.15
[1.10.14]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.13...1.10.14
[1.10.13]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.12...1.10.13
[1.10.12]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.11...1.10.12
[1.10.11]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.10...1.10.11
[1.10.10]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.9...1.10.10
[1.10.9]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.8...1.10.9
[1.10.8]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.7...1.10.8
[1.10.7]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.6...1.10.7
[1.10.6]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.5...1.10.6
[1.10.5]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.4...1.10.5
[1.10.4]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.3...1.10.4
[1.10.3]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.2...1.10.3
[1.10.2]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.1...1.10.2
[1.10.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.10.0...1.10.1
[1.10.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.9.0...1.10.0
[1.9.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.8.1...1.9.0
[1.8.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.8.0...1.8.1
[1.8.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.7.0...1.8.0
[1.7.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.6.0...1.7.0
[1.6.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.5.0...1.6.0
[1.5.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.4.1...1.5.0
[1.4.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.4.0...1.4.1
[1.4.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.3.0...1.4.0
[1.3.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.2.0...1.3.0
[1.2.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.1.3...1.2.0
[1.1.3]: https://github.com/PolicyEngine/policyengine-core/compare/1.1.2...1.1.3
[1.1.2]: https://github.com/PolicyEngine/policyengine-core/compare/1.1.1...1.1.2
[1.1.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.1.0...1.1.1
[1.1.0]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.6...1.1.0
[1.0.6]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.5...1.0.6
[1.0.5]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.4...1.0.5
[1.0.4]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.3...1.0.4
[1.0.3]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.2...1.0.3
[1.0.2]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.1...1.0.2
[1.0.1]: https://github.com/PolicyEngine/policyengine-core/compare/1.0.0...1.0.1
[1.0.0]: https://github.com/PolicyEngine/policyengine-core/compare/0.1.0...1.0.0

