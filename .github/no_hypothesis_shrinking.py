"""Turn off Hypothesis's shrinking for policyengine-uk's Python shards.

When a property test fails, Hypothesis shrinks its example: it runs the test
again, often dozens of times, to find a simpler failing example. A Core that
broke most of policyengine-uk's property tests had each of a shard's four
pytest workers shrinking at once, and ran six shard runners out of memory
before they wrote their outcome logs: one such test peaked at 4.7 GiB while
shrinking, against 0.6 GiB without, on runners whose shards already use 10
to 12 GiB of their 16. pr.yaml's PolicyEngineUKPython job therefore loads
this plugin (`-p no_hypothesis_shrinking`).

A test that fails still fails, since shrinking starts only after the first
failure; its report shows the first failing example found, not the simplest.
A test that passes runs exactly as before. Tests that set their own phases
keep them.

pytest imports the plugin before it imports the test modules, so the settings
each test's decorator makes start from the profile loaded here.
"""

from hypothesis import Phase, settings

PROFILE = "no-shrinking"
# Explain runs after shrinking, on the shrunk example.
LEFT_OUT = (Phase.shrink, Phase.explain)

# The profile keeps every other setting, and every other phase, of the one
# active now, such as Hypothesis's own profile for CI.
settings.register_profile(
    PROFILE,
    parent=settings.default,
    phases=[phase for phase in settings.default.phases if phase not in LEFT_OUT],
)
settings.load_profile(PROFILE)
