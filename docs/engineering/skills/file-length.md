# File length

Read this before splitting a long Python file, or when the `file-length`
check fails.

## The rule

Rule `core.quality.python-file-length`. A tracked Python file has at most 800
lines. Test code has at most 1,500: a file under `tests/`, or under the rules
tool's own tests and their fixtures (`scripts/rules/tests/`). Every other file
counts as source code, including the other tests under `scripts/`. The
`file-length` check (`scripts/rules/file_length.py`), which
`scripts/run_quality_guards.py` runs in the "Rules registry" job, counts every
line of each `.py` file that `git ls-files` lists, blank lines, comments and
docstrings included.

Ruff has no file-length rule (it doesn't implement pylint's `C0302`), and its
complexity, branch, statement and argument rules each measure one function, so
a file can keep growing while every function in it passes. A long file usually
holds several responsibilities, and is hard to review.
