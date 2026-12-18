#!/usr/bin/env bash
# Run the test files `make test-policy-contrib-python` runs in policyengine-us
# through .github/country_main_tests.py, which fails if pytest stops early and
# writes the JUnit report to ../candidate/contrib-python.xml. Run by pr.yaml's
# PolicyEngineUSContrib job from the policyengine-us checkout; pytest reads
# PYTEST_ADDOPTS from the step's environment.
set -euo pipefail

find policyengine_us/tests/policy/contrib -name 'test*.py' -print | sort > ../contrib.txt
python ../core/.github/country_main_tests.py run ../contrib.txt ../candidate/contrib-python.xml
