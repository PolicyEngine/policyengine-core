"""The kinds of access that the shared formula rules refuse, one function for each."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules.expressions import (
    ENUMERATIONS,
    HISTORY,
    OTHERS,
    PARAMETER_KINDS,
    SYSTEMS,
    Kind,
    attribute_read,
    is_none,
    values_given_by,
)
from policyengine_core.tools._formula_rules.growth import GROWTH
from policyengine_core.tools._formula_rules.modules import (
    ImportedName,
    Module,
    Place,
    Scope,
    is_formula_name,
)
from policyengine_core.tools._rules.include import Finding

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from policyengine_core.tools._formula_rules.function_code import FunctionCode, Read
    from policyengine_core.tools._formula_rules.modules import (
        CallSite,
        FormulaCode,
        Value,
    )

    Finder = Callable[[FunctionCode], Iterable[Finding]]

CURRENT_LAW = "core.formulas.current-law"
POPULATION_CALLS = "core.formulas.population-calls"
BRANCHES = "core.formulas.branches"
STORED_VALUES = "core.formulas.stored-values"
STATE_OUTSIDE_VALUES = "core.formulas.state-outside-values"
PARAMETERS_ARGUMENT = "core.formulas.parameters-argument"
DATED_PARAMETERS = "core.formulas.dated-parameters"
FORMULA_FUNCTIONS = "core.formulas.formula-functions"
VARIABLE_DEFINITIONS = "core.formulas.variable-definitions"
OUTSIDE_DATA = "core.formulas.outside-data"
STORES_VALUES = "core.formulas.stores-values"
SUPPLIED_INPUTS = "core.formulas.supplied-inputs"
SURVEY_DATA = "core.formulas.survey-data"
RULES = (
    CURRENT_LAW,
    POPULATION_CALLS,
    BRANCHES,
    STORED_VALUES,
    STATE_OUTSIDE_VALUES,
    PARAMETERS_ARGUMENT,
    DATED_PARAMETERS,
    FORMULA_FUNCTIONS,
    VARIABLE_DEFINITIONS,
    OUTSIDE_DATA,
    STORES_VALUES,
    GROWTH,
    SUPPLIED_INPUTS,
    SURVEY_DATA,
)

_CURRENT_LAW_READS = frozenset(
    {
        "current_law_simulation",
        "current_law_system",
        "supplied_current_law_value",
        "base_tax_benefit_system",
        "default_tax_benefit_system_instance",
    }
)
_CALCULATIONS = frozenset(
    {
        "calculate",
        "calculate_add",
        "calculate_divide",
        "calculate_dataframe",
        "map_result",
    }
)
# A tax scale has a ``calc`` too, so these count on a simulation only.
_SHORT_NAMES_OF_CALCULATIONS = frozenset({"calc", "df"})
_BRANCH_READS = frozenset(
    {"branches", "get_branch", "parent_branch", "temporary_branch"}
)
_SYSTEM_CHANGES = frozenset(
    {
        "add_variable",
        "add_variables",
        "apply_parametric_reform",
        "apply_reform",
        "modify_parameters",
        "neutralize_variable",
        "replace_variable",
        "reset_parameters",
        "update_variable",
    }
)
_STORED_VALUES = frozenset(
    {
        "get_array",
        "get_known_branch_periods",
        "get_known_periods",
        "stored_after",
        "_disk_storage",
        "_fast_cache",
        "_holders",
        "_memory_storage",
    }
)
_CALCULATION_ORDER = "requires_computation_after"
_STORES = frozenset(
    {
        "delete_arrays",
        "drop_computed_arrays",
        "forget_store",
        "invalidate_cache_entry",
        "mark_supplied",
        "purge_cache_of_invalid_values",
        "put_in_cache",
        "set_input",
        "set_input_mask",
        "set_inputs_from_table",
        "supply_current_law_values",
    }
)
_CHANGES_IN_PLACE = frozenset(
    {
        "add",
        "append",
        "appendleft",
        "clear",
        "discard",
        "extend",
        "insert",
        "pop",
        "popitem",
        "remove",
        "setdefault",
        "update",
    }
)
# Where a parameter with no date stands when the code only takes it further. A
# function it's passed to is checked itself if the package has it.
_PASSES_A_VALUE_ON = (
    ast.AnnAssign,
    ast.Assign,
    ast.Attribute,
    ast.BoolOp,
    ast.Call,
    ast.IfExp,
    ast.List,
    ast.NamedExpr,
    ast.Return,
    ast.Subscript,
    ast.Tuple,
    ast.keyword,
)
_DEFINITION_READS = frozenset({"get_formula", "is_input_variable", "is_neutralized"})
_SYSTEM_MEMBERS_WITH_A_RULE = frozenset(
    {
        "baseline",
        "clone",
        "current_law_system",
        "get_parameters_at_instant",
        "get_variable",
        "parameters",
        "variables",
        *_CURRENT_LAW_READS,
        *_DEFINITION_READS,
        *_SYSTEM_CHANGES,
    }
)
_FILE_READERS = frozenset(
    {
        "open",
        "io.open",
        "h5py.File",
        "json.load",
        "numpy.genfromtxt",
        "numpy.load",
        "numpy.loadtxt",
        "pandas.HDFStore",
        "pickle.load",
        "tomllib.load",
        "yaml.load",
        "yaml.safe_load",
    }
)
_FAMILIES_OF_FILE_READERS = ("importlib.resources.", "pandas.read_")
_FILE_METHODS = frozenset({"open", "read_bytes", "read_text"})
_SUPPLIED = frozenset(
    {
        "get_input_mask",
        "get_input_periods",
        "get_input_variables",
        "get_partial_input",
        "get_partial_input_periods",
        "has_any_input",
        "input_variables",
        "is_derived",
        "supplied",
        "true_input_variables",
        "value_source",
        "_is_input",
        "_user_input_keys",
    }
)
_SURVEY = frozenset({"built_from_dataset", "is_over_dataset"})


def _is_current_law_read(function: FunctionCode, read: Read) -> bool:
    kind = function.kind(read.owner)
    if read.name in _CURRENT_LAW_READS:
        return kind not in PARAMETER_KINDS
    return read.name == "baseline" and kind not in {
        Kind.PARAMETER,
        Kind.DATED_PARAMETER,
        Kind.POPULATION,
        *OTHERS,
    }


def find_current_law(function: FunctionCode) -> Iterator[Finding]:
    """Find reads of current law other than by the calls that the rule accepts."""
    for read in function.reads:
        if not _is_current_law_read(function, read):
            continue
        node = function.with_call(read.node)
        parent = function.parent(read.node)
        if (
            read.name == "current_law_system"
            and isinstance(parent, ast.Attribute)
            and parent.attr == "parameters"
        ):
            node = function.with_call(parent)
        yield function.finding(CURRENT_LAW, node)
    yield from _own_system_members(function)


def _own_system_members(function: FunctionCode) -> Iterator[Finding]:
    """Find the package's own system read through an imported module."""
    holds = function.code.own_system.holds
    for read in function.reads:
        modules = [
            origin
            for origin in function.origins(read.owner)
            if isinstance(origin, Module)
        ]
        if modules and any(map(holds, function.origins(read.node))):
            yield Finding(
                CURRENT_LAW,
                function.scope.module.path,
                function.scope.dotted_name,
                f"{modules[0].name}.{read.name}",
            )


def find_own_system_imports(code: FormulaCode) -> Iterator[Finding]:
    """Find imports of the package's own system that formula code uses."""
    # Each import, and the scope whose code it is in: once, however many functions
    # use the name.
    imports = [
        (scope, each.imported) for scope in code.functions for each in scope.imports
    ]
    shared: dict[tuple[Scope, ImportedName], None] = {}
    for module in code.formula_modules:
        for each in module.scope.imports:
            shared[module.scope, each.imported] = None
    followed: set[tuple[Scope, str]] = set()
    for scope in code.functions:
        for name in _names_read(scope.nodes):
            for found in _imports_around(code, scope, name, followed):
                shared[found] = None
    outside = [each for each in shared if each[0] not in code.functions]
    for scope, imported in [*imports, *outside]:
        if code.own_system.holds_import(imported):
            yield Finding(
                CURRENT_LAW,
                scope.module.path,
                scope.dotted_name,
                imported.dotted_name,
            )


def _names_read(nodes: Iterable[ast.AST]) -> set[str]:
    return {node.id for node in nodes if isinstance(node, ast.Name)}


def _imports_around(
    code: FormulaCode, scope: Scope, name: str, followed: set[tuple[Scope, str]]
) -> Iterator[tuple[Scope, ImportedName]]:
    """Yield the imports outside a function that give a name its value.

    A module can also keep a part of what it imports under a name of its own.
    """
    visible = scope.visible(name)
    around = scope.module.scope if visible is None else visible[0]
    if (around is scope and scope.outer is not None) or (around, name) in followed:
        return
    followed.add((around, name))
    if visible is None:
        source = code.package.star_import_of(scope.module, name)
        if source is not None:
            yield around, ImportedName(source.name, name)
        return
    for each in around.imports:
        if each.bound_name == name:
            yield around, each.imported
    if around.outer is None:
        for value in visible[1]:
            if isinstance(value, ast.expr):
                for part in _names_read(ast.walk(value)):
                    yield from _imports_around(code, around, part, followed)


def find_population_calls(function: FunctionCode) -> Iterator[Finding]:
    """Find calculations asked of a simulation in place of the population."""
    for read in function.reads_of(_CALCULATIONS | _SHORT_NAMES_OF_CALCULATIONS):
        call = function.with_call(read.node)
        kind = function.kind(read.owner)
        can_be_a_simulation = (
            kind is None
            and call is not read.node
            and read.name in _CALCULATIONS
            and _is_an_object(function, read.owner)
        )
        if kind is Kind.SIMULATION or can_be_a_simulation:
            yield function.finding(POPULATION_CALLS, call)


def find_branches(function: FunctionCode) -> Iterator[Finding]:
    """Find a branch made, read or changed, and changes to a system."""
    for read in function.member_reads:
        kind = function.kind(read.owner)
        if (
            read.name in _BRANCH_READS
            or _compares_branch_name(function, read)
            or (read.name in _SYSTEM_CHANGES and kind in SYSTEMS)
            or (read.name == "clone" and kind in {Kind.SIMULATION, *SYSTEMS})
        ):
            yield function.finding(BRANCHES, function.with_call(read.node))
    for call in function.calls:
        copies = function.called_names(call) & {"copy.copy", "copy.deepcopy"}
        if copies and call.args:
            copied = function.kind(call.args[0])
            if copied in {Kind.SIMULATION, *SYSTEMS}:
                yield function.finding(BRANCHES, call)


def _compares_branch_name(function: FunctionCode, read: Read) -> bool:
    """Whether the code asks which branch it runs in."""
    return read.name == "branch_name" and isinstance(
        function.parent(read.node), ast.Compare
    )


def find_builds_simulations(function: FunctionCode) -> Iterator[Finding]:
    """Find a simulation or a tax-benefit system built by formula code."""
    for call in function.calls:
        if function.instance_of(call.func) in {Kind.SIMULATION, *SYSTEMS}:
            yield function.finding(BRANCHES, call)


def find_stored_values(function: FunctionCode) -> Iterator[Finding]:
    """Find reads of the arrays or periods that a holder has stored."""
    for read in function.reads_of(_STORED_VALUES):
        yield function.finding(STORED_VALUES, function.with_call(read.node))


def find_calculation_order(function: FunctionCode) -> Iterator[Finding]:
    """Find reads of the variable that has to be calculated first."""
    for read in function.reads_of(frozenset({_CALCULATION_ORDER})):
        yield function.finding(STORED_VALUES, read.node)


def find_declared_calculation_order(code: FormulaCode) -> Iterator[Finding]:
    """Find classes with a formula that declare what is calculated before them."""
    classes = {
        scope.outer: None
        for scope in code.functions
        if scope.outer is not None and scope.outer.is_class
    }
    for declaring in classes:
        for value in declaring.values.get(_CALCULATION_ORDER, []):
            if isinstance(value, ast.expr) and not is_none(value):
                yield Finding(
                    STORED_VALUES,
                    declaring.module.path,
                    declaring.dotted_name,
                    f"{_CALCULATION_ORDER} = {ast.unparse(value)}",
                )


def _members(node: ast.expr) -> Iterator[tuple[ast.expr, str]]:
    """Yield each object and attribute name in ``x.first.second[...]``, last first."""
    while True:
        if isinstance(node, ast.Subscript):
            node = node.value
            continue
        member = attribute_read(node)
        if isinstance(node, ast.Attribute):
            member = node.value, node.attr
        if member is None:
            return
        yield member
        node = member[0]


def _attached_to(function: FunctionCode, node: ast.expr, scope: Scope) -> bool:
    """Whether an expression is a simulation's or system's attribute, or part of it.

    A simulation's branches have a rule of their own.
    """
    members = list(_members(node))
    return all(name != "branches" for _, name in members) and any(
        function.kind(owner, scope) in {Kind.SIMULATION, *SYSTEMS}
        for owner, _ in members
    )


def _is_an_object(function: FunctionCode, owner: ast.expr) -> bool:
    """Whether ``x`` in ``x.append(...)`` is an object, whose method can change it.

    It isn't when ``x`` is a module or a class, or comes from outside the package, as
    in ``np.append(...)``.
    """
    return any(
        origin.startswith("os.environ")
        if isinstance(origin, str)
        else isinstance(origin, Place)
        for origin in function.origins(owner)
    )


def _is_module_variable(function: FunctionCode, node: ast.expr) -> bool:
    """Whether an expression is a variable of a module, or a part of one."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        if any(
            isinstance(origin, Module)
            for origin in function.origins(node.value)
            if isinstance(node, ast.Attribute)
        ):
            return True
        node = node.value
    if not isinstance(node, ast.Name):
        return False
    visible = function.scope.visible(node.id)
    return visible is not None and visible[0].outer is None


def _is_kept(function: FunctionCode, node: ast.expr) -> bool:
    """Whether an expression is a part of a simulation, a system or a module.

    It can have a local name first: ``cache = simulation.cache; cache[period] = 1``.
    """
    waiting = [(node, function.scope)]
    followed: set[ast.expr] = set()
    while waiting:
        node, scope = waiting.pop()
        if node in followed:
            continue
        followed.add(node)
        if _attached_to(function, node, scope):
            return True
        for place in _behind_first_name(function, node, scope):
            if not place.scope.is_function:
                return True
            held = _objects_themselves(place.value)
            waiting.extend((value, place.scope) for value in held)
    return False


def _behind_first_name(
    function: FunctionCode, node: ast.expr, scope: Scope
) -> Iterator[Place]:
    """Yield what ``name`` stands for in ``name.first[...]``.

    A name that the function also gives to a copy, as in ``names = [*names, "tips"]``,
    counts as the copy's.
    """
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    if not isinstance(node, ast.Name):
        return
    places = [
        origin
        for origin in function.code.package.origins(node, scope)
        if isinstance(origin, Place)
    ]
    if not any(_is_made_from(place.value, node.id) for place in places):
        yield from places


def _is_made_from(value: Value, name: str) -> bool:
    """Whether a value is a new one that the code makes from what has this name."""
    return (
        isinstance(value, ast.expr)
        and not values_given_by(value)
        and attribute_read(value) is None
        and name in _names_read(ast.walk(value))
    )


def _objects_themselves(value: Value) -> Iterator[ast.expr]:
    """Yield the expressions whose objects a value can be, not a copy or a part of."""
    if not isinstance(value, ast.expr):
        return
    if isinstance(value, ast.Name) or attribute_read(value) is not None:
        yield value
    elif (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "setdefault"
    ):
        # It gives the value that the dictionary holds from now on.
        yield value.func.value
    for given in values_given_by(value):
        yield from _objects_themselves(given)


def _changed_in_place(function: FunctionCode) -> Iterator[tuple[ast.expr, ast.AST]]:
    """Yield each object whose attributes, items or members change, and the change."""
    for node in function.nodes:
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            yield node, node
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id in function.scope.module_names:
                yield node, node
        elif isinstance(node, ast.Call):
            read = attribute_read(node.func)
            if read is not None and read[1] in _CHANGES_IN_PLACE:
                if _is_an_object(function, read[0]):
                    yield read[0], node
            elif (
                isinstance(node.func, ast.Name)
                and node.func.id in {"setattr", "delattr"}
                and node.args
            ):
                yield ast.Attribute(node.args[0], "", ast.Store()), node


def find_state_outside_values(function: FunctionCode) -> Iterator[Finding]:
    """Find writes to a simulation's attributes or to a module's own variables."""
    for changed, change in _changed_in_place(function):
        if _is_module_variable(function, changed) or _is_kept(function, changed):
            yield function.finding(STATE_OUTSIDE_VALUES, change)


def find_parameters_argument(function: FunctionCode) -> Iterator[Finding]:
    """Find parameters reached through the system."""
    for read in function.reads_of(
        frozenset({"parameters", "get_parameters_at_instant"})
    ):
        kind = function.kind(read.owner)
        if kind is Kind.SYSTEM or (
            read.name == "get_parameters_at_instant"
            and kind is not Kind.CURRENT_LAW_SYSTEM
        ):
            yield function.finding(PARAMETERS_ARGUMENT, function.with_call(read.node))


def find_dated_parameters(function: FunctionCode) -> Iterator[Finding]:
    """Find parameters read before a date is given."""
    for node in function.nodes:
        if not isinstance(node, ast.expr):
            continue
        parent = function.parent(node)
        # Only a parameter has a history, whatever the code took it from.
        if _reads(node, HISTORY):
            yield function.finding(DATED_PARAMETERS, node)
            continue
        kind = function.kind(node)
        if isinstance(parent, ast.Attribute) and parent.attr in ENUMERATIONS:
            if kind is Kind.PARAMETER or (kind is None and _reads(node, "children")):
                yield function.finding(DATED_PARAMETERS, function.with_call(parent))
        elif (
            kind is Kind.PARAMETER
            and not _is_target(node)
            and not _is_taken_further(node, parent)
        ):
            yield function.finding(DATED_PARAMETERS, node)


def _reads(node: ast.expr, name: str) -> bool:
    read = attribute_read(node)
    return read is not None and read[1] == name


def _is_target(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)


def _is_taken_further(node: ast.expr, parent: ast.AST | None) -> bool:
    """Whether the code dates the parameter, goes into it, or passes it on as it is."""
    if isinstance(parent, ast.Compare):
        return all(isinstance(each, (ast.Is, ast.IsNot)) for each in parent.ops)
    if isinstance(parent, ast.Dict):
        # Not as a key, and not as **node.
        return any(
            value is node and key is not None
            for key, value in zip(parent.keys, parent.values, strict=True)
        )
    return isinstance(parent, _PASSES_A_VALUE_ON)


def find_formula_functions(function: FunctionCode) -> Iterator[Finding]:
    """Find another variable's formula taken or run as a function."""
    for read in function.member_reads:
        if is_formula_name(read.name) or read.name == "_run_formula":
            yield function.finding(FORMULA_FUNCTIONS, function.with_call(read.node))
    for call in function.calls:
        if _is_formula_lookup(function, call.func):
            yield function.finding(FORMULA_FUNCTIONS, call)


def _is_formula_lookup(function: FunctionCode, called: ast.expr) -> bool:
    values = [called]
    if isinstance(called, ast.Name):
        values = [
            origin.value
            for origin in function.origins(called)
            if isinstance(origin, Place) and isinstance(origin.value, ast.expr)
        ]
    return any(
        isinstance(value, ast.Call)
        and (read := attribute_read(value.func)) is not None
        and read[1] == "get_formula"
        for value in values
    )


def find_variable_definitions(function: FunctionCode) -> Iterator[Finding]:
    """Find reads of a variable's definition."""
    for read in function.member_reads:
        kind = function.kind(read.owner)
        if (
            (read.name == "variables" and kind in SYSTEMS)
            or read.name == "get_variable"
            or (read.name == "variable" and kind is Kind.HOLDER)
            or (read.name in _DEFINITION_READS and kind is not Kind.VARIABLE)
        ):
            node = function.with_call(read.node)
            if read.name == "variables":
                node = _item_read(function, read.node)
            yield function.finding(VARIABLE_DEFINITIONS, node)


def _item_read(function: FunctionCode, node: ast.expr) -> ast.expr:
    """Return ``x[...]`` or ``x.get(...)`` around ``x``, or ``x`` itself."""
    parent = function.parent(node)
    if isinstance(parent, ast.Subscript) and parent.value is node:
        return parent
    if isinstance(parent, ast.Attribute) and parent.attr == "get":
        return function.with_call(parent)
    return node


def find_system_comparison(function: FunctionCode) -> Iterator[Finding]:
    """Find two tax-benefit systems compared, or passed together to one call."""
    for node in function.nodes:
        compared: list[ast.expr] = []
        if isinstance(node, ast.Compare):
            compared = [node.left, *node.comparators]
        elif isinstance(node, ast.Call):
            compared = [*node.args, *(keyword.value for keyword in node.keywords)]
        if sum(function.kind(each) in SYSTEMS for each in compared) > 1:
            yield function.finding(VARIABLE_DEFINITIONS, node)


def find_system_objects(function: FunctionCode) -> Iterator[Finding]:
    """Find other objects attached to the system."""
    for read in function.reads:
        if (
            read.name not in _SYSTEM_MEMBERS_WITH_A_RULE
            and function.kind(read.owner) in SYSTEMS
        ):
            yield function.finding(OUTSIDE_DATA, function.with_call(read.node))


def find_dataset(function: FunctionCode) -> Iterator[Finding]:
    """Find reads of the simulation's dataset."""
    for read in function.reads_of(frozenset({"dataset"})):
        kind = function.kind(read.owner)
        if kind is Kind.SIMULATION or (
            kind is None and _is_an_object(function, read.owner)
        ):
            yield function.finding(OUTSIDE_DATA, read.node)


def find_data_files(function: FunctionCode) -> Iterator[Finding]:
    """Find data files opened by formula code."""
    for call in function.calls:
        read = attribute_read(call.func)
        if (read is not None and read[1] in _FILE_METHODS) or any(
            name in _FILE_READERS or name.startswith(_FAMILIES_OF_FILE_READERS)
            for name in function.called_names(call)
        ):
            yield function.finding(OUTSIDE_DATA, call)


def find_stores_values(function: FunctionCode) -> Iterator[Finding]:
    """Find values stored or deleted by formula code."""
    for read in function.reads_of(_STORES):
        yield function.finding(STORES_VALUES, function.with_call(read.node))


def find_supplied_inputs(function: FunctionCode) -> Iterator[Finding]:
    """Find a question whether a value was supplied."""
    for read in function.reads_of(_SUPPLIED):
        yield function.finding(SUPPLIED_INPUTS, function.with_call(read.node))


def find_survey_data(function: FunctionCode) -> Iterator[Finding]:
    """Find a question whether the simulation came from survey data."""
    for read in function.reads_of(_SURVEY):
        yield function.finding(SURVEY_DATA, function.with_call(read.node))


def find_helper_calls(code: FormulaCode, found: Iterable[Finding]) -> Iterator[Finding]:
    """Find calls of a helper that asks one of the last two questions for its caller.

    A helper asks if a finding is in it, or if it calls a function of its own module
    that asks. A function defined inside another is a part of that one.
    """
    functions = {
        (scope.module.path, scope.dotted_name): scope for scope in code.functions
    }
    calls: dict[Scope, list[tuple[Scope, CallSite]]] = {}
    for scope, function in code.functions.items():
        calls.setdefault(_outermost(scope), []).extend(
            (_outermost(site.scope), site) for site in function.call_sites
        )
    for rule in (SUPPLIED_INPUTS, SURVEY_DATA):
        asking = {
            _outermost(functions[each.path, each.function])
            for each in found
            if each.rule == rule
        }
        waiting = list(asking)
        while waiting:
            asked = waiting.pop()
            for caller, _ in calls[asked]:
                if caller.module is asked.module and caller not in asking:
                    asking.add(caller)
                    waiting.append(caller)
        for asked in asking:
            for caller, site in calls[asked]:
                if caller is not asked:
                    yield Finding(
                        rule,
                        site.scope.module.path,
                        site.scope.dotted_name,
                        ast.unparse(site.call),
                    )


def _outermost(scope: Scope) -> Scope:
    while scope.outer is not None and scope.outer.is_function:
        scope = scope.outer
    return scope
