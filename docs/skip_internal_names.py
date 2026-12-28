"""Leave the methods that core marks ``@internal`` out of the API reference.

``docs/_config.yml`` loads this Sphinx extension. Sphinx's autodoc extension asks it
about each member of a class or module that a page documents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core._public_names.internal import is_internal

if TYPE_CHECKING:
    from sphinx.application import Sphinx


def skip_internal(
    _app: object, _what: str, _name: str, member: object, *_event: object
) -> bool | None:
    """Skip a marked member, and leave the choice about any other to Sphinx.

    The event also gives Sphinx's own choice and the options of the page's directive.
    """
    return True if is_internal(member) else None


def setup(app: Sphinx) -> dict[str, bool]:
    """Connect the extension to autodoc, as Sphinx calls it."""
    app.connect("autodoc-skip-member", skip_internal)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
