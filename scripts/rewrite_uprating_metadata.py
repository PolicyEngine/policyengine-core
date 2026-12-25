"""Rewrite uprating metadata in parameter files into the four-part structure.

Core reads several older forms of ``metadata.uprating`` with a deprecation warning.
This command writes each of them as the structure that core reads it as, so every
grown value stays the same. "Uprating" in docs/usage/parameters.md describes the
structure and what each older form is read as.

    python scripts/rewrite_uprating_metadata.py <folder or file> ...
    python scripts/rewrite_uprating_metadata.py --check <folder or file> ...

Only the text of an ``uprating`` block changes, and the block's comments stay beside
the settings they were beside. ``--check`` changes nothing: it lists the files that
would change and exits with 1 when there are any. A block that the structure can't
state, such as one with a first date, stays as it is, and the command lists it with
the reason. So does a block whose text a YAML anchor shares with another. Before it
writes a file, the command reads the new text and checks that nothing else changed.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, cast

import yaml

from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    propagate_parameter_metadata,
)
from policyengine_core.parameters._todays_uprating_forms import (
    is_todays_form,
    read_todays_form,
)
from policyengine_core.parameters.config import FILE_EXTENSIONS, Loader
from policyengine_core.warnings import ParameterBracketWarning

KeyPath = tuple[str, ...]

#: The keys of a parameter's metadata that hold an uprating block.
BLOCK_KEYS = ("uprating", "threshold_uprating")

#: The order to write the parts in, and for ``self`` those of ``calculated``.
PARTS = ("index", "grow_from", "rounding", "limits", "function", "arguments")

#: Where the structure holds each setting of an older form, for the comments beside it
#: and, for a value the structure repeats, its text.
NEW_PATHS: dict[KeyPath, KeyPath] = {
    ("parameter",): ("index", "parameter"),
    ("start_instant",): ("grow_from", "base", "period"),
    ("base",): ("grow_from",),
    ("base", "period"): ("grow_from", "base", "period"),
    ("base", "value"): ("grow_from", "base", "value"),
    ("base", "floor"): ("limits", "minimum"),
    ("at_defined_interval",): ("index", "read"),
    ("at_defined_interval", "start"): ("index", "read"),
    ("at_defined_interval", "end"): ("index", "read"),
    ("at_defined_interval", "enactment"): ("index", "values_start"),
    ("rounding",): ("rounding",),
    ("rounding", "type"): ("rounding", "type"),
    ("rounding", "interval"): ("rounding", "interval"),
    ("rounding", "carry_unrounded"): ("grow_from",),
}


#: What a file in UTF-8 can start with.
BYTE_ORDER_MARK = "\ufeff"

#: What a bracket has. Its metadata can hold an uprating block for each of them.
COMPONENTS = ("threshold", "amount", "rate", "average_rate", "base")


class CannotRewriteError(Exception):
    """Why a block stays in its older form."""


class Block(NamedTuple):
    """An ``uprating`` key of a parameter file, its value and what it applies to."""

    key: yaml.ScalarNode
    value: yaml.Node
    in_braces: bool
    """Whether the key's mapping, or the value, is written in braces."""

    holder: yaml.MappingNode
    """The mapping that has the key."""

    container: Mapping[str, Any]
    """The parameter, bracket, scale or folder whose metadata has the key."""

    is_parameters_own: bool
    """Whether it is a parameter's own block, which nothing else takes."""

    @property
    def position(self) -> int:
        """Where the key starts in the file's text, which tells blocks apart."""
        return self.key.start_mark.index

    @property
    def line_number(self) -> int:
        """Which text line of the file the key is on, counted from 1."""
        return self.key.start_mark.line + 1


class Replacement(NamedTuple):
    """What takes the place of a block's text, and the rule it states."""

    text: str
    end: int
    """Where the block's own text ends in the file."""

    key: str
    rule: str | dict[str, Any]
    """The value of ``key``: a plain path, or the structure in the order written."""


@dataclass
class Setting:
    """A key to write: the text of its value, if it has one, and its comments."""

    text: str | None = None
    comments_above: list[str] = field(default_factory=list)
    comment_after: str = ""


def main(paths: Iterable[Path | str], *, check: bool = False) -> int:
    """Rewrite the parameter files under ``paths``, or with ``check`` list them.

    Returns 1 when ``check`` finds a file to change, and 0 otherwise.
    """
    changed = 0
    for file in _parameter_files(paths):
        whole_text = file.read_bytes().decode("utf-8")  # with the newlines it has
        # YAML's positions don't count a byte order mark.
        text = whole_text.removeprefix(BYTE_ORDER_MARK)
        mark = whole_text.removesuffix(text)
        new_text, unchanged = rewritten(text)
        for position, reason in unchanged:
            print(f"{file}:{position}: left as it is: {reason}", file=sys.stderr)
        if new_text != text:
            changed += 1
            print(file)
            if not check:
                file.write_bytes((mark + new_text).encode("utf-8"))
    return int(check and changed > 0)


def _parameter_files(paths: Iterable[Path | str]) -> Iterator[Path]:
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(
                file for file in path.rglob("*") if file.suffix in FILE_EXTENSIONS
            )
        else:
            yield path


def rewritten(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Return a parameter file's text with its uprating blocks in the structure.

    Also returns the blocks left in an older form, as text line numbers and reasons.
    """
    root = yaml.compose(text, Loader=Loader)
    if root is None or not any(key in text for key in BLOCK_KEYS):
        return text, []
    # Reading the values puts what a merge key (`<<`) names among a mapping's own keys.
    _constructed(root)
    blocks: dict[int, Block] = {}
    shared = set()
    for block in _blocks(root):
        if blocks.setdefault(block.position, block).container != block.container:
            shared.add(block.position)
    # Core's own classes raise these for a file that it can't read.
    try:
        parameters = _parameters_of_blocks(root)
    except (ParameterParsingError, AttributeError, TypeError, ValueError) as error:
        reason = f"core can't read the file: {error}"
        return text, [(blocks[key].line_number, reason) for key in sorted(blocks)]
    unchanged = []
    new_text = text
    replacements: dict[int, Replacement] = {}
    # From the last block to the first, so that each block's position still holds.
    for position, block in sorted(blocks.items(), reverse=True):
        if position in shared or _has_anchor(text, block):
            reason = "a YAML anchor shares its text with another place"
            unchanged.append((block.line_number, reason))
            continue
        try:
            replacement = _replacement(text, block, parameters.get(position, []))
        except CannotRewriteError as error:
            unchanged.append((block.line_number, str(error)))
            continue
        replacements[position] = replacement
        new_text = new_text[:position] + replacement.text + new_text[replacement.end :]
    if replacements and not _reads_back(text, new_text, replacements):
        reason = "the script can't write it so that it reads back as the same rule"
        unchanged += [(blocks[key].line_number, reason) for key in replacements]
        new_text = text
    return new_text, sorted(unchanged)


def _blocks(node: yaml.Node | None) -> Iterator[Block]:
    """Yield each block under ``node`` that is in one of the older forms."""
    if isinstance(node, yaml.SequenceNode):
        for item in node.value:
            yield from _blocks(item)
    if not isinstance(node, yaml.MappingNode):
        return
    for key, value in node.value:
        if key.value != "metadata" or not isinstance(value, yaml.MappingNode):
            yield from _blocks(value)
            continue
        overrides = [
            override
            for name, override in value.value
            if name.value in COMPONENTS and isinstance(override, yaml.MappingNode)
        ]
        for holder in (value, *overrides):
            for name, block in holder.value:
                if name.value in BLOCK_KEYS and is_todays_form(_constructed(block)):
                    in_braces = bool(
                        holder.flow_style
                        or (isinstance(block, yaml.MappingNode) and block.flow_style)
                    )
                    container = cast("Mapping[str, Any]", _constructed(node))
                    is_own = holder is value and "values" in container
                    yield Block(name, block, in_braces, holder, container, is_own)


def _parameters_of_blocks(root: yaml.Node) -> dict[int, list[Parameter]]:
    """Return the parameters that take their uprating from each block, by position.

    Core's own classes pass the metadata of a scale, a bracket or a folder on, with
    each block's position in the place of the block. This changes ``root``.

    Raises:
        ParameterParsingError: The file isn't one that core can read.

    """
    for block in list(_blocks(root)):
        mark = yaml.ScalarNode("tag:yaml.org,2002:int", str(block.position))
        block.holder.value = [
            (key, mark if key is block.key else value)
            for key, value in block.holder.value
        ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ParameterBracketWarning)
        tree = ParameterNode(data={"file": _constructed(root)})
    propagate_parameter_metadata(tree)
    parameters: dict[int, list[Parameter]] = {}
    for parameter in tree.get_descendants():
        position = parameter.metadata.get("uprating")
        if isinstance(parameter, Parameter) and isinstance(position, int):
            parameter.name = "the parameter"
            parameters.setdefault(position, []).append(parameter)
    return parameters


def _has_anchor(text: str, block: Block) -> bool:
    """Whether a block, or a setting in it, has an anchor or is another's alias."""
    nodes = [(block.key, block.value)]
    nodes += [(key, value) for _, key, value in _entries(block.value)]
    # The node of an alias is the anchor's, which is earlier in the text.
    return any(
        not block.key.start_mark.index <= key.start_mark.index < value.start_mark.index
        or text.startswith("&", value.start_mark.index)
        for key, value in nodes
    )


def _constructed(node: yaml.Node) -> object:
    """Return the value that core's loader reads from a node."""
    return Loader("").construct_document(node)


def _reads_back(
    text: str, new_text: str, replacements: Mapping[int, Replacement]
) -> bool:
    """Whether ``new_text`` holds what ``text`` does, with each block's new rule."""
    root = yaml.compose(text, Loader=Loader)
    _constructed(root)
    for block in list(_blocks(root)):
        replacement = replacements.get(block.position)
        if replacement is None:
            continue
        rule = yaml.compose(yaml.safe_dump(replacement.rule, sort_keys=False))
        name = yaml.ScalarNode("tag:yaml.org,2002:str", replacement.key)
        block.holder.value = [
            (name, rule) if key is block.key else (key, value)
            for key, value in block.holder.value
        ]
    try:
        new_values = _constructed(yaml.compose(new_text, Loader=Loader))
    except yaml.YAMLError:
        return False
    # The text of a value tells a whole number from a float, and holds for `.nan`.
    return repr(new_values) == repr(_constructed(root))


def _replacement(text: str, block: Block, parameters: list[Parameter]) -> Replacement:
    """Return what takes the place of one block, or raise if nothing can.

    ``parameters`` are those that take their uprating from the block.
    """
    structure = _structure(block, parameters)
    key = block.key.value
    if "calculated" in structure:
        if not block.is_parameters_own:
            message = "`self` becomes `calculated`, which only a parameter itself has"
            raise CannotRewriteError(message)
        key, structure = "calculated", structure["calculated"]
    structure = {part: structure[part] for part in sorted(structure, key=PARTS.index)}
    key_end, end = block.key.end_mark.index, _last_leaf(block.value).end_mark.index
    if isinstance(block.value, yaml.MappingNode) and not block.in_braces:
        end = _end_of_comment(text, end)
    has_comment = "#" in text[key_end:end]
    settings = _settings(structure, block)
    between = ": "
    rule: str | dict[str, Any] = structure
    if list(settings) == [("index",), ("index", "parameter")] and not has_comment:
        rule = structure["index"]["parameter"]
        new_value = settings["index", "parameter"].text
    elif block.in_braces:
        if has_comment:
            message = "it is written in braces and has a comment inside them"
            raise CannotRewriteError(message)
        new_value = _flow_text(settings)
    elif isinstance(block.value, yaml.MappingNode):
        between = text[key_end : block.value.start_mark.index]
        _place_comments(text, block.value, settings, key)
        new_value = _block_text(settings, block.value.start_mark.column).lstrip()
    else:
        between = ":\n"
        new_value = _block_text(settings, block.key.start_mark.column + 2)
    new_text = f"{key}{between}{new_value}"
    if "\r\n" in text:
        new_text = re.sub(r"\r?\n", "\r\n", new_text)
    return Replacement(new_text, end, key, rule)


def _structure(block: Block, parameters: list[Parameter]) -> dict[str, Any]:
    """Return the structure that gives every parameter under a block its values."""
    values = [block.value, *(value for _, _, value in _entries(block.value))]
    if any(getattr(value, "style", None) in {"|", ">"} for value in values):
        message = "a setting is written as a block of text (`|` or `>`)"
        raise CannotRewriteError(message)
    if block.is_parameters_own and not parameters:
        message = "another block takes its place, from the scale or folder it is in"
        raise CannotRewriteError(message)
    metadata = cast("str | dict[str, Any]", _constructed(block.value))
    try:
        forms = [read_todays_form(metadata, parameter) for parameter in parameters]
        forms = forms or [read_todays_form(metadata)]
    except ValueError as error:
        raise CannotRewriteError(str(error)) from error
    for form in forms:
        if form.unstated is not None:
            raise CannotRewriteError(form.unstated)
    structure = forms[0].structure
    if any(form.structure != structure for form in forms):
        message = "its parameters have different amounts at the base period"
        raise CannotRewriteError(message)
    grow_from = structure.get("grow_from")
    states_no_amount = isinstance(grow_from, dict) and "value" not in grow_from["base"]
    if states_no_amount and not parameters:
        if block.container["metadata"].get("propagate_metadata_to_children"):
            message = "the values it grows from are in other files"
        else:
            message = (
                "core gives it to no parameter, since the folder doesn't have "
                "`propagate_metadata_to_children`"
            )
        raise CannotRewriteError(message)
    return structure


def _settings(structure: Mapping[str, Any], block: Block) -> dict[KeyPath, Setting]:
    """Return the settings to write, each value in the text the block gives it."""
    old_texts = {
        _new_path(path): (node.value, _constructed(node), node.style)
        for path, _, node in _entries(block.value)
        if isinstance(node, yaml.ScalarNode)
    }
    settings: dict[KeyPath, Setting] = {}

    def add(part: Mapping[str, Any], prefix: KeyPath) -> None:
        for name, value in part.items():
            path = (*prefix, name)
            if isinstance(value, Mapping):
                settings[path] = Setting()
                add(value, path)
                continue
            written, old_value, style = old_texts.get(path, ("", None, None))
            is_same = old_value == value and type(old_value) is type(value)
            settings[path] = Setting(
                written
                if is_same and not style
                else _scalar_text(value, in_braces=block.in_braces)
            )

    add(structure, ())
    return settings


def _scalar_text(value: object, *, in_braces: bool) -> str:
    """Return a scalar as YAML, in quotes where it needs them in its place."""
    if in_braces:
        items = yaml.safe_dump([value], width=math.inf, default_flow_style=True)
        return items.strip().removeprefix("[").removesuffix("]")
    return (
        yaml.safe_dump(value, width=math.inf).removesuffix("\n").removesuffix("\n...")
    )


def _new_path(path: KeyPath) -> KeyPath:
    """Return where the structure holds the setting at ``path`` of an older form."""
    return NEW_PATHS.get(path, path)


def _entries(
    node: yaml.Node, prefix: KeyPath = ()
) -> Iterator[tuple[KeyPath, yaml.Node, yaml.Node]]:
    """Yield the path, the key and the value of each entry of a block, in order."""
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            path = (*prefix, key.value)
            yield path, key, value
            yield from _entries(value, path)


def _last_leaf(node: yaml.Node) -> yaml.Node:
    """Return the node that a block's text ends with."""
    if isinstance(node, yaml.MappingNode) and not node.flow_style and node.value:
        return _last_leaf(node.value[-1][1])
    return node


def _end_of_comment(text: str, position: int) -> int:
    """Return where the comment after ``position`` ends, or ``position`` without one."""
    end = text.find("\n", position)
    rest = text[position : end if end >= 0 else None]
    return position + len(rest.rstrip()) if rest.lstrip().startswith("#") else position


def _place_comments(
    text: str, block: yaml.Node, settings: dict[KeyPath, Setting], key: str
) -> None:
    """Put each comment of a block beside the setting that takes its place."""
    text_lines = text.split("\n")
    previous_line = block.start_mark.line
    for path, name, value in _entries(block):
        leaf_end = name.end_mark.index + 1
        if not isinstance(value, yaml.MappingNode) or value.flow_style:
            leaf_end = value.end_mark.index
        above = [
            line.strip()
            for line in text_lines[previous_line + 1 : name.start_mark.line]
            if line.strip().startswith("#")
        ]
        after = text[leaf_end : _end_of_comment(text, leaf_end)].strip()
        previous_line = name.start_mark.line
        if key != "calculated":
            new_path = _new_path(path)
        else:
            new_path = ("function",) if path == ("parameter",) else ("arguments", *path)
        while new_path and new_path not in settings:
            new_path = new_path[:-1]
        setting = settings[new_path or next(iter(settings))]
        above_setting = settings[new_path[:1]] if path == ("parameter",) else setting
        above_setting.comments_above += above
        if setting.comment_after and after:
            setting.comments_above.append(after)
        else:
            setting.comment_after = setting.comment_after or after


def _block_text(settings: Mapping[KeyPath, Setting], column: int) -> str:
    """Return the settings in block style, the first level at ``column``."""
    text_lines = []
    for path, setting in settings.items():
        indent = " " * (column + 2 * (len(path) - 1))
        text_lines += [f"{indent}{comment}" for comment in setting.comments_above]
        value = "" if setting.text is None else f" {setting.text}"
        comment = f" {setting.comment_after}" if setting.comment_after else ""
        text_lines.append(f"{indent}{path[-1]}:{value}{comment}")
    return "\n".join(text_lines)


def _flow_text(settings: Mapping[KeyPath, Setting], prefix: KeyPath = ()) -> str:
    """Return the settings under ``prefix`` in braces, on one text line."""
    entries = [
        f"{path[-1]}: "
        + (_flow_text(settings, path) if setting.text is None else setting.text)
        for path, setting in settings.items()
        if path[:-1] == prefix
    ]
    return "{" + ", ".join(entries) + "}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path, help="folders or files")
    parser.add_argument(
        "--check",
        action="store_true",
        help="change nothing, list the files that would change and exit with 1",
    )
    options = parser.parse_args()
    sys.exit(main(options.paths, check=options.check))
