"""The rules tool: it checks a repository's ``rules/registry.toml``.

The registry is the single list of rules that govern a repository. This
package validates it, checks that every rule is really enforced where it claims
to be, and renders the human- and agent-facing views.

It imports only the standard library, though importing ``policyengine_core``
needs core's dependencies. This is the copy other repositories install and run;
the checks that only core runs are in core's ``scripts/rules``.
"""
