# Testing Skill

Use this skill whenever adding, moving, or reviewing tests.

## Commands

Use `uv run --frozen --all-extras` for Python commands, as the Makefile does,
so they run in `.venv` with the versions `uv.lock` records.

Common checks:

```bash
uv run --frozen --all-extras pytest tests/core/enums/test_enum.py -v
uv run --frozen --all-extras pytest tests/core/test_file.py::test_name -v
make quality
make test
make documentation
```

Run the narrowest test that proves the change while working. Before handing off a
broader behavioral change, run the relevant focused tests and formatting check.

pr.yaml's `Test` job runs `make install` and `make test` on Python 3.11, 3.12,
3.13 and 3.14, on Ubuntu and Windows. It sets `UV_PYTHON` to each run's version,
because uv otherwise uses the one in `.python-version` (rule
`core.ci.test-job-runs-each-python`).

## Placement

- Put core package tests under `tests/core/`.
- Put smoke tests under `tests/smoke/`.
- Keep fixtures under `tests/fixtures/` unless pytest fixture discovery requires
  a local `conftest.py`.
- Do not add tests inside `policyengine_core/`.

## Fixture and dependency boundaries

- Keep root `tests/conftest.py` lightweight.
- Avoid network access, cloud credentials, or country package imports in ordinary
  unit tests unless the test is explicitly a smoke/integration check. A pytest
  test under `tests/` without the `smoke` mark fails if it connects to another
  host, and runs without the credential variables: see
  [Tests stay off the network](#tests-stay-off-the-network).
- Prefer small synthetic fixtures for regression tests.
- When fixing a bug, add a regression test that fails without the fix and passes
  with it unless the change is documentation-only.

## Every test checks something

`core.quality.tests-assert`: every test function checks its outcome. A test
that checks nothing passes whatever the code returns, as long as nothing
raises. The `asserting-tests` quality check
(`scripts/rules/asserting_tests.py`, copied from API v1) reads every tracked
`test_*.py` and `*_test.py` file, apart from the rules' proof fixtures under
`rules/fixtures/` and `scripts/rules/tests/fixtures/`: the tests under
`tests/`, the country template's `test_microsimulation.py`, the tests of core's
own checks and of the Ruff baseline check, and any other module named like a
test file. It finds the tests pytest and unittest collect, and fails on a test
whose body contains none of:

- an `assert` statement, or `raise AssertionError`;
- `pytest.raises`, `pytest.warns`, `pytest.deprecated_call` or `pytest.fail`,
  also through `import pytest as pt` or `from pytest import raises`;
- a call to a function or method whose name starts with `assert` or
  `_assert`, such as `self.assertEqual`, a mock's `assert_called_once_with`
  or `assert_frame_equal` (also imported under another name), or unittest's
  `self.fail`;
- a call to a test helper that does one of these, followed through further
  helpers: a function of the same file called by name, a method of the
  test's own class called through `self`, `cls` or `super()` (looked up in
  Python's method resolution order), or a function imported by name
  (`from tests.core.support import check_result`, at the top of the file or
  inside the test, also through a re-export or a star import) from test code:
  a module under a `tests` directory, a test file or a `conftest.py`.

Only the test's body counts, not its decorators or default arguments. A
function, class or lambda assigned to a name in the body counts only when the
body refers to it by name: a stand-in that raises `AssertionError` when the
code calls it is a check once the test passes it to the code. `self` in a
stand-in class's methods is the stand-in, not the test's class. Production
code isn't a helper, even if it raises on bad input. A name resolves from
the call's own scope outward, as in Python: a parameter (such as a fixture
called like a function), a local variable, a lambda or comprehension
variable, or an import inside the test hides a module-level helper of the
same name, but a name bound only in a nested function doesn't.

The check collects tests as pytest does, for what it can read without
importing anything:

- module-level `test*` functions, also inside `if`, `try` and `with` blocks,
  except pytest fixtures;
- `test*` methods of `Test*` classes that have no `__init__` or `__new__` and
  aren't dataclasses, including methods and nested `Test*` classes inherited
  from bases in test code;
- methods of `unittest.TestCase` subclasses;
- test functions and classes imported into a test module, by name or with a
  star import, under the name the import binds.

Methods are looked up as Python looks them up, including those in `if`
blocks of a class body; a later definition replaces an earlier one, and an
attribute such as `test_inherited = None` switches an inherited test off.
The nearest `__test__` setting on a module or class decides whether it is
collected, as for pytest: `False` switches a class off, and `True` collects
a class whatever its name. `scripts/rules/tests/` and
`scripts/ruff_baselines/tests/` run under `unittest discover`, which collects
only `TestCase` subclasses and ignores `__test__`. A base class outside test
code isn't read, so an `__init__` there isn't seen. A test function defined
in both branches of an `if` is read once, from the branch that comes last.

A test that only shows that a call doesn't raise checks nothing: assert what
the call returns or what it changes instead. A test that shows a call gives
no warning of a kind records the warnings with
`warnings.catch_warnings(record=True)` and
`warnings.simplefilter("always", <the warning class>)`, and asserts that none
of the recorded warnings is of that class. A helper reached any other way
(`support.check(...)` after `import tests.core.support as support`, or a
method of another object) isn't followed, so name it `assert_...` or import
it by name.

The rule is enforced and lists no tolerated tests. The check runs in the
Quality checks job, through `make quality-check`, which runs
`scripts/run_quality_guards.py`.

## Tests stay off the network

`core.quality.tests-stay-off-the-network`: a pytest test under `tests/`
without the `smoke` mark opens no connection to another host and sees no
credential variable. The autouse fixture `no_network_or_credentials` in
`tests/conftest.py`, for each such test:

- removes `HUGGING_FACE_TOKEN`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` (which
  `huggingface_hub` reads when `HF_TOKEN` is unset),
  `GOOGLE_APPLICATION_CREDENTIALS`, `POLICYENGINE_GITHUB_MICRODATA_AUTH_TOKEN`,
  `GITHUB_TOKEN` and `GH_TOKEN` from the environment for the test's duration;
- enters `network_guard()` (`tests/fixtures/network_guard.py`), which
  replaces `socket.getaddrinfo`, `socket.socket.connect` and
  `socket.socket.connect_ex` with functions that fail the test, naming the
  host, unless the host is this machine: no host (`None` or `""`),
  `localhost`, an address in 127.0.0.0/8 or `::1`. A Unix socket may connect
  anywhere;
- holds these changes apart from the test's own `monkeypatch`, so a test that
  calls `monkeypatch.undo()` keeps them, and puts the original functions back
  after the test's `monkeypatch` has undone its own changes. If a monkeypatch
  or fixture ever put one of the replacements back after that, the next test
  without the smoke mark puts back what the replacement replaced and fails at
  setup, naming the function. `make test` then reruns that test, which passes,
  so there this shows only as a rerun.

A refusal raises pytest's `Failed` in the thread that made the call. In a
thread other than the test's own, code may swallow it, or pass it to the test
only through a future (asyncio's host lookups and `concurrent.futures` do), so
`network_guard()` also records the host and the thread's name and fails the
test when it ends, even if the test caught the exception from the future. The
message says whether the thread started while the test ran or was already
running when it began: one left running by an earlier test, or started by a
fixture with a wider scope or by a library, fails whichever test is running
when it makes the call. The label comes from the threads running when the
block began, so a thread pool's worker created earlier is named as already
running, and a thread started outside Python's `threading` module as started
while the test ran. `make test` reruns a failed test up to twice, so a
refusal from a thread left running may show only as a rerun. A test that
checks a refusal in another thread enters `network_guard()` itself, inside
the fixture's, as `tests/core/test_no_network.py` does; if that block raises,
its record of other threads' refusals is dropped.

`requests`, `urllib`, `httpx`, `huggingface_hub` and the Google Cloud
Storage client all look hosts up and connect through these functions, so a
test that reaches another host through them fails. Mock the call instead, as
`tests/core/tools/test_hugging_face.py` does. A test that needs the network,
such as the smoke tests that build released country packages or read data,
carries the `smoke` mark; the smoke job runs them with `pytest -m smoke`.
A test that needs a credential variable sets it itself, for example with
`monkeypatch.setenv` or `patch.dict(os.environ, ...)`.

What the fixture doesn't reach:

- the country template's tests, which `make test-country-template` runs from
  `policyengine_core/country_template/tests`, outside `tests/`, and the
  unittest tests under `scripts/`, which load no `conftest.py`;
- child processes a test starts, such as the `policyengine-core test` runs in
  `tests/core/test_yaml.py`: they inherit the environment without the
  credential variables, but not the replaced socket functions;
- host lookups through `socket.gethostbyname`, `gethostbyname_ex` and
  `gethostbyaddr`, which the fixture doesn't replace; a connection to an
  address they return still fails;
- a UDP datagram sent with `sendto` or `sendmsg` to a literal IP address
  without connecting first; a host name still goes through
  `socket.getaddrinfo`;
- a connection to a literal IP address through asyncio's default event loop
  on Windows (`ProactorEventLoop`), which connects without calling
  `socket.socket.connect`; a host name still goes through
  `socket.getaddrinfo`;
- a thread's calls between tests, or during a smoke test, when the original
  functions are in place;
- fixtures with module, class, package or session scope, which run before the
  function-scope fixture does;
- credential files, such as the token `hf auth login` writes under the
  Hugging Face home folder. A test can't send one anywhere once connections
  to other hosts fail, but it can still read one: `huggingface_hub.get_token()`
  reads the file when `HF_TOKEN` is unset, and
  `policyengine_core.tools.hugging_face` calls it to decide whether to ask for
  a token. A test whose result depends on that replaces `get_token`, as
  `tests/core/tools/test_hugging_face.py` does, so it passes the same way on
  a machine that is signed in to Hugging Face and on one that isn't.

`tests/core/test_no_network.py` tests the fixture and `network_guard()`.

## Comparing calculated values with a base version

A change to how core calculates (simulations, holders, periods, parameters,
reforms, datasets) must show which calculated values it changes, if any. Run:

```bash
make compare-template-values
make compare-template-values BASE=<git ref> OUTPUT_DIR=<folder>
```

It installs the base version (by default, where the branch left
`origin/master`; run `git fetch origin master` first) and the working tree,
uncommitted changes included, into two temporary environments with `uv`. It
calculates a fixed set of variables on the country template in each and lists
every value that differs, exactly, to the last bit of a float. The script
exits with 0 when nothing differs, 1 when a value differs and 2 when it fails;
`make` reports both 1 and 2 as an error. The report it prints says either
"No calculated value differs." or "Entries that differ: N" followed by each
entry; an error message instead of a report means the command failed.
`OUTPUT_DIR` keeps both value files and the report; give a folder outside the
repository, because the command copies every file in the working tree that git
does not ignore. Each run builds two new environments and takes a few minutes.

The base is installed with the working tree's versions of every other package,
so that only core differs between the two sides. A base whose own requirements
exclude one of those versions (an older core that needs an older pytest or
numpy, for example) is installed with the versions its requirements resolve to
instead. The report then lists each package whose version differs, and a
difference in values can come from those packages as well as from core.

Put its result in the PR description. A change meant to keep values should
report no difference. A change meant to alter values lists the entries that
change and why, and adds a `changed` changelog fragment. The command is
`scripts/template_values.py` and is not part of the published package. It is
not a test, and CI does not run it, because changes that are meant to alter
values would fail it.
