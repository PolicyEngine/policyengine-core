"""Example extension of the country template: a local child allowance.

Extensions allow you to define new variables or parameters for a tax and
benefit system, while keeping their code separated from the main country
package.

They are for instance used to code local taxes and benefits.

See https://openfisca.org/doc/contribute/extensions.html

Deprecated, with no replacement: importing this package warns. No module of
policyengine_core imports it, so only code outside core gets the warning.
"""

from policyengine_core._public_names.deprecation import warn_deprecated

# TaxBenefitSystem.load_extension imports an extension for its caller.
warn_deprecated("policyengine_core.extension_template", outside_core="nearest")
