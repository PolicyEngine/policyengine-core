# Parameter caches

Read this before changing how parameters are read, written, copied or cached:
`policyengine_core/parameters/`, `TaxBenefitSystem.get_parameters_at_instant`,
and the code that applies a reform.

## Rules

Issue #621 records these ten rules as decided.

1. **Filling.** `ParameterNode._at_instant_cache` is filled only by reading the node (`node(instant)`). A child of a node at an instant is resolved on its first read, under core's resolution lock, and kept.
2. **One cache per tree.** `TaxBenefitSystem.get_parameters_at_instant` returns the root's cached node. Core doesn't fill the second, per-system dictionary (`_parameters_at_instant_cache`). A country package may still put its own object there or on the root's `_at_instant_cache`, as policyengine-us's `isolate_parameter_tracing` does to record reads; core then reads and fills that object. Both uses are temporary: the attribute goes in core 4.0.0, once policyengine-us records its reads another way.
3. **Clearing.** Each tree has one state object that every node in it refers to. Every write (`Parameter.update`, `add_child`, replacing `values_list` or `brackets`, and a build step) adds one to its version. A cached node records the version it was made at and is made again when the tree's version is later. Clearing doesn't follow `parent` links, so a missing or shadowed parent can't leave a stale value.
4. **Counts of changes.** `_change_count` on a top node and `change_counting_nodes` keep giving a number that rises with every write below that node, because policyengine-us's record of reads and core's read-only simulations compare it. They answer from the state object.
5. **Copying.** `clone()`, `copy.deepcopy` and pickling give a tree with no parent, its own state object at version 0 and empty caches. A node at an instant that is copied resolves its children first.
6. **Sharing.** Two systems may read one tree. A system that writes clones the tree first, so a write never reaches another system. A reform's system always writes to its own clone. That clone shares the law's dated values (`ParameterAtInstant`) until code outside core reads or assigns a parameter's `values_list`, `stated_values` or `values_before_steps`, or updates, prints, copies or compares the parameter. Each of these gives the parameter copies of its own first. So what a reform sets in place never reaches the law. A dated value set in place in the law's tree does show in the clone, until the clone's parameter has its own copies.
7. **Tracing.** A node that records reads is made for each read and never stored in the tree, except in the object a country put there (rule 2).
8. **Values calculated from parameters.** `Simulation._fast_cache`, holders and the table behind `node[array]` (`_vectorial_node`, which goes with its node) are not parameter caches. `apply_reform` clears the first two, and a read-only simulation refuses to calculate when its parameters changed after it calculated (`_refuse_if_parameters_changed`).
9. **Writes after the build** stay allowed until core 4.0.0. They raise the version. Until a reform has been applied they mean what they mean today, the earlier value again after a range included. A later release deprecates them first.
10. **The YAML test runner's stored systems** are keyed by reforms, extensions and inline parameter values, and are never written to after they are built.

A parameter tree isn't frozen once its system is built (rule 9), because .py's
modifiers, the modifiers in policyengine-us files and many tests write to built
systems. Core can freeze it once those writes have been deprecated for 90 days.

## Where the code is

- `policyengine_core/parameters/_tree_state.py`: the state object of a tree
  (`TreeState`), how its members come to refer to it, and the version that a
  write raises. Each member holds it in a slot, not in `__dict__`, because
  country packages copy `__dict__` by hand and such a copy is a tree of its own.
- `policyengine_core/parameters/at_instant_like.py`: `mark_as_modified`, and what
  a shallow copy shares and a deep copy or pickle leaves out.
- `policyengine_core/parameters/parameter_node.py`: the cache of nodes at an
  instant, and `_change_count`.
- `policyengine_core/parameters/_reform_record.py`: what a parameter keeps of a
  reform's changes, so that growth can start from the law's values, and whether
  its dated values are its own.
- `policyengine_core/taxbenefitsystems/_reform_effects.py`: which parameters a
  reform wrote to, and whether the build steps before growth have to run again.
- `policyengine_core/parameters/_direct_edits.py`: what a reform changed without
  `Parameter.update`, which counts once the reform has applied.
- `policyengine_core/parameters/_edited_values.py`: which of those edits are the
  law's and which the reform's, from what core last wrote on each date.

## When you change it

- A new way to write to a parameter, a scale or a node has to raise the tree's
  version: call `mark_as_modified`, or `raise_tree_version` when the write must
  not set `modified`.
- Two trees can share members, as a tree and its shallow copy do. A change to a
  shared member raises both versions. So does a change to a member that moved
  from one tree to another, as with `merge`.
- Code of core's own that reads a parameter's dated values calls `held_values`,
  which copies nothing. Before it changes one of them in place, it calls
  `take_own_values`: the dated value can be the law's.
- Writing to a node's `children` dictionary raises no version. Add a child with
  `add_child`.
- Tests: `tests/core/parameters/test_parameter_tree_state.py`,
  `tests/core/parameters/test_parameter_node_at_instant_copies.py` and
  `tests/core/test_policy_copies.py`.
