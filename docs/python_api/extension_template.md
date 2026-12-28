# Extension template

Deprecated, with no replacement: importing `policyengine_core.extension_template` gives a `CoreDeprecationWarning`, and core 4.0.0 removes it. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned. Loading an extension of your own with `load_extension` isn't deprecated.

The `policyengine_core.extension_template` module contains a template for an extension. An extension differs from a country model in that it is intended to be used as a plugin to an existing country model, rather than as a standalone model. To create a new extension, simply copy the contents into a new repo, renaming the `extension_template` folder to the name of your extension, then remove the starter code at will. 

Extensions don't have any specific initialisation (unlike a country package, which must define `CountryTaxBenefitSystem`).