"""A tax-benefit system that keeps its parameters where core doesn't look.

policyengine-us does so with each simulation's system: ``parameters`` is a
property that copies the tree, which systems share, when a reform reads it.
"""

from __future__ import annotations

from typing import Any


class TreeKeptElsewhere:
    """Keeps the tree under ``kept_tree``, and counts the reads of ``parameters``."""

    reads_of_parameters = 0

    @property
    def parameters(self) -> Any:
        self.reads_of_parameters += 1
        return self.__dict__["kept_tree"]

    @parameters.setter
    def parameters(self, tree: Any) -> None:
        self.__dict__["kept_tree"] = tree


class NamesItsTree(TreeKeptElsewhere):
    """Tells core which tree a reform writes to."""

    def record_reform_writes(self, tree: Any = None) -> None:
        own_tree = self.__dict__["kept_tree"]
        core_system: Any = super()
        core_system.record_reform_writes(own_tree if tree is None else tree)


class NamesItsTreeAtEachRead(TreeKeptElsewhere):
    """Tells core which tree a reform writes to when the reform reads it.

    What core finds by itself, before and after a reform, is no tree.
    """

    @property
    def parameters(self) -> Any:
        tree = self.__dict__["kept_tree"]
        core_system: Any = self
        core_system.record_reform_writes(tree)
        return tree

    @parameters.setter
    def parameters(self, tree: Any) -> None:
        self.__dict__["kept_tree"] = tree


def keep_tree_elsewhere(system: Any, kind: type = NamesItsTree) -> Any:
    """Move a built system's tree, and return the system, now of ``kind`` too."""
    system.__class__ = type(type(system).__name__, (kind, type(system)), {})
    system.parameters = system.__dict__.pop("parameters")
    return system
