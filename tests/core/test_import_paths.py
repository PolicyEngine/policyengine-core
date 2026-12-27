"""The record's rule on import paths, ``[import_paths]``.

Only core's three public modules, and its example country, are import paths that
other packages can rely on. The record of deprecated names
(policyengine_core/_public_names/deprecated_names.toml) says so in one table, which
also lists the names that no public module exports, with what to do instead.
"""

import pytest

from policyengine_core._public_names import PUBLIC_MODULES, deprecated_names

ENTRY = (
    "[[deprecated_name]]\n"
    'name = "policyengine_core.tools.old"\n'
    'kind = "function"\n'
    'replacement = "policyengine_core.new"\n'
)
TABLE = (
    "[import_paths]\n"
    'kept = ["policyengine_core.country_template"]\n'
    "[import_paths.no_public_path]\n"
    '"policyengine_core.tools.other" = "Write your own."\n'
)


def installed_record() -> str:
    """Return the text of core's own record."""
    return deprecated_names.RECORD_FILE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "text", [TABLE + ENTRY, ENTRY + TABLE], ids=["table-first", "table-last"]
)
def test_the_record_holds_import_paths_beside_the_deprecated_names(text):
    assert list(deprecated_names.read_record(text)) == ["policyengine_core.tools.old"]
    assert deprecated_names.read_import_paths(text) == (
        ("policyengine_core.country_template",),
        {"policyengine_core.tools.other": "Write your own."},
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        pytest.param('[other]\nkept = ["a"]\n', "'other'", id="another-table"),
        pytest.param("import_paths = 1\n", "isn't a table", id="not-a-table"),
        pytest.param(
            TABLE.replace("kept", "public"), "doesn't use: public", id="unknown-key"
        ),
        pytest.param(
            TABLE.replace('["policyengine_core.country_template"]', '"a"'),
            "kept isn't a list",
            id="kept-is-text",
        ),
        pytest.param(
            TABLE.replace("policyengine_core.country_template", "numpy"),
            "numpy, which isn't in policyengine_core",
            id="kept-outside-core",
        ),
        pytest.param(
            TABLE.replace("policyengine_core.tools.other", "other"),
            "other, which isn't in policyengine_core",
            id="name-outside-core",
        ),
        pytest.param(
            TABLE.replace("Write your own.", " "),
            "policyengine_core.tools.other has no text",
            id="nothing-to-do-instead",
        ),
        pytest.param(
            TABLE.replace("tools.other", "tools.old") + ENTRY,
            "policyengine_core.tools.old has an entry of its own",
            id="two-answers",
        ),
    ],
)
def test_the_record_refuses_a_malformed_import_paths_table(text, problem):
    for read in (deprecated_names.read_record, deprecated_names.read_import_paths):
        with pytest.raises(ValueError, match=r"import_paths|other") as refused:
            read(text)
        assert problem in str(refused.value)


def test_core_keeps_the_paths_of_its_example_country_only():
    kept = deprecated_names.read_import_paths(installed_record()).kept

    assert kept == ("policyengine_core.country_template",)
    assert not set(kept) & set(PUBLIC_MODULES)
