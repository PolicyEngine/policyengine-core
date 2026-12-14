# File length

Read this before splitting a long Python file, when the `file-length` check
fails, or before changing its list of long files.

## The rule

Rule `core.quality.python-file-length`. A tracked Python file has at most 800
lines. Test code has at most 1,500: a file under `tests/`, or under the rules
tool's own tests and their fixtures (`scripts/rules/tests/`). Every other file
counts as source code, including the other tests under `scripts/`. The
`file-length` check (`scripts/rules/file_length.py`), which
`scripts/run_quality_guards.py` runs in the "Rules registry" job, counts every
line of each `.py` file that `git ls-files` lists, blank lines, comments and
docstrings included.

To run it, run `python scripts/run_quality_guards.py` from the repository
root. That runs the other quality checks too; `ruff-baselines` needs the Ruff
release `pyproject.toml` pins. `git add` a new file first, because the check
reads only files Git tracks.

Ruff has no file-length rule (it doesn't implement pylint's `C0302`), and its
complexity, branch, statement and argument rules each measure one function, so
a file can keep growing while every function in it passes. A long file usually
holds several responsibilities, and is hard to review.

## The list of long files

`rules/baselines/file-length.txt` lists the files that were over their limit
when the check was added. Issue #793 tracks splitting them. The list has no
expiry date, and it may only shrink:

- a long file it doesn't list fails the check;
- a listed file that is back within its limit, or is no longer tracked, fails
  it until the entry is removed;
- the rule's baseline count in `rules/registry.toml` may not rise above the
  base branch's.

Never add a file to the list, or move one out of the rule's scope: that
weakens the rule, which only a person may decide (see
[the registry's baselines](rules-registry.md#baselines)). When a change takes
a file past its limit, split the file in the same pull request. Two things are
left to review: the count alone is compared with the base branch, so swapping
one entry for another passes, and a listed file can still grow. Put new code
for one in another module where you can.

**After splitting a listed file**, remove its entry, lower the rule's baseline
count, and run `python -m scripts.rules render`. The pull request that splits
the last one deletes the list and changes the rule in `rules/registry.toml`
before rendering: its status becomes `enforced`, its `[rule.baseline]` and
`[rule.downgrade]` sections go, and so do the list's path in its `scope` and
the part of its `statement` about the list. The registry check fails while
`scope` names a file that doesn't exist. That pull request closes issue #793;
closing it earlier fails the registry check on every pull request, because the
`[rule.downgrade]` section names it.

## Splitting a module

- **Group by responsibility.** Each new module holds one concern, such as
  sampling, dataset loading or the records of running calculations, and is
  named after it. Aim for about 400 lines; never split a file at an arbitrary
  point to reach a number.
- **Start the new module's file name with an underscore** when only core uses
  it, as in `_step_timings.py`, so the split adds no public import path.
- **Move code without changing behaviour.** Logic, messages, outputs, warnings
  and the order of operations stay the same, and no calculated value changes.
- **Keep every import path working.** policyengine-us, policyengine-uk and
  other packages import names from these modules, private ones included. The
  original module imports each moved name from its new module and lists in
  `__all__` the ones it no longer uses itself, underscore names included. If
  it has no `__all__` yet, the new one also lists every public name the module
  has today, defined or imported there, so that `import *` gives at least what
  it gave before.
- **Write `__all__` so the `ruff-baselines` check passes.** Ruff reports
  `from ._new import name as name` as PLC0414, and an unused import that
  `__all__` doesn't list as F401. Keep the list sorted (RUF022), and import by
  name any listed name that comes from an `import *` (F405). Leave out names
  imported only under `TYPE_CHECKING` (TC004): they don't exist at run time,
  so listing one makes `import *` fail.
- **Check how the file is run, not only how it is imported.**
  `compare-versions` runs `recorder.py` by its path with `python -I`, in an
  environment whose core can be an older release.
  `scripts/benchmark_country_packages.py` and `scripts/template_values.py` run
  themselves the same way. There, a relative import, an import of a file
  beside the script and an import of the new module from the installed core
  all fail. Run such a file after the split as the command runs it, with an
  older released core installed.
- **Keep moved methods on their class.** Country packages override methods of
  classes such as `Simulation` and `Holder`, or replace them at run time, so a
  method whose body moves to another module is still an attribute of the class
  and is still called through the instance.
- **Look for code that reads the file's source.** policyengine-us's
  `policyengine_us/tests/core/_social_security_state_backend.py` parses
  `simulation.py`, `simulation_builder.py` and `holder.py`, finds functions,
  methods and a module-level value by name in them, and uses their source. One
  that has moved isn't found, although every import still works. So change that
  test first, or leave what it looks for in the file; for a method, a short one
  that calls the moved function is enough.
- **Don't rename what you move.** A private name that two modules now need
  keeps its underscore and is imported from the module that defines it, even
  though a leading underscore normally means that only one class or module
  uses the name. Renaming is separate work, so that a split can be checked as
  moves alone. A name first written during a split has no leading underscore
  if another module uses it.
- **Give a reassigned module-level value one home.** When a function changes a
  module's value with a `global` statement, another module that imported the
  value keeps the old one. Keep every function that changes or reads it in one
  module. When they don't fit in one, hold the value in an object that they
  all import and change in place, or read it through a function in the module
  that holds it. Reading `module._name` from another module adds an SLF001
  finding.
- **Patch the module that looks the name up.** `monkeypatch.setattr` and
  `mock.patch` replace a name in one module only. After a move, a patch that
  still targets the original module no longer reaches the moved code, and the
  test keeps running with the real dependency. Target the module whose code
  reads the name now.
- **Keep tests intact.** A split test file keeps every test's name and body,
  apart from imports and patch targets, and the number of tests stays the
  same. Shared helpers move to `tests/fixtures/`, as [testing.md](testing.md)
  says.
- **Update the other baselines that name the file.** The Ruff, inline
  suppression and Pyright baselines list findings by path, so a move changes
  their entries, but no count may rise. For Ruff, run
  `python -m scripts.ruff_baselines --write`
  ([Ruff baselines](rules-registry.md#ruff-baselines)); for suppressions, edit
  the entries ([Inline suppressions](rules-registry.md#inline-suppressions));
  for Pyright, a person decides to rewrite the list
  ([When errors stay but their entries change](type-checking.md#when-errors-stay-but-their-entries-change)).
