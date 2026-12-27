# Charts

`policyengine_core.charts` is deprecated, and core 4.0.0 removes it. A call to one of its functions gives a `CoreDeprecationWarning`. [Core's record of deprecated names](https://github.com/PolicyEngine/policyengine-core/blob/master/policyengine_core/_public_names/deprecated_names.toml) gives the first release that warned.

Make charts with [Plotly](https://plotly.com/python/), and give them PolicyEngine's style with the `policyengine` package:

| Deprecated name | Use instead |
|---|---|
| `format_fig` and `display_fig` | `policyengine.utils.plotting.format_fig` |
| `bar_chart` and `cross_section_bar_chart` | `plotly.express.bar`, then `policyengine.utils.plotting.format_fig` |
| The colours, such as `BLUE` | The `COLORS` of `policyengine.utils.design`. Reading a colour from core gives no warning |
| `cardinal` | No replacement |
