`from policyengine_core.model_api import *` no longer binds `Never`, which it has passed on since 3.49.48 because `commons.formulas` imports it for a type annotation.
