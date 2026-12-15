# Experimental monetary precision

Core selects the default storage type for floating variables when Python
imports the package. To compare modes, set
`POLICYENGINE_EXPERIMENTAL_PRECISION` before starting each process.

| Value | Storage for floating variables | Arithmetic |
| --- | --- | --- |
| `float32` (default) | 4 bytes per value | Ordinary NumPy operations |
| `float64` | 8 bytes per value | Ordinary NumPy operations |
| `fraction` | 8 bytes per value | Additional handling for eligible currency operations |

All three modes leave integer and boolean storage unchanged. Wider arrays
increase memory use. Use fresh simulations for comparisons. Loading values
previously rounded to float32 cannot recover lost cents.

## What fraction mode does

Country formulas continue to use their existing operators. For example, a
formula can compare monthly income with a share of an annual guideline
divided by 12. The program determines which amounts to compare, when to
round and whether equality qualifies.

When a population reads a variable with a `currency-` unit, Core can use
integer numerators for addition, subtraction, multiplication and division.
Multiplication first tries 1,200 units per dollar, enough to represent
each twelfth of an annual amount given in cents. For example, an annual
income of 68,300 and a guideline of 27,320 at a rate of 2.5 both yield
the same monthly amount, even when the guideline is divided before
the rate is applied.

Addition, subtraction, division and household sums use a common denominator
of 2,772,000 (100 times the least common multiple of 1 through 12). This
also covers the case where January is specified separately and the
remaining cents are divided equally over the other eleven months.
When multiplying a share that needs this larger denominator, Core reduces
the fraction first. For example, 55,720 divided by 11 and multiplied by
1.65 gives exactly 8,358.
Cached results are regular NumPy arrays.
Core uses a numerator only when dividing it by the scale returns the
original stored value exactly. It never widens the comparison by a tolerance.

## Limits

- Each operand must round-trip at a supported scale. Equal shares of
  an annual cent amount over one to twelve months meet this condition.
  Array rates can have up to six decimal places. Scalar rates use their
  decimal spelling with a reduced denominator up to one million.
- Absolute input numerators must be below 2⁵⁰ and arithmetic numerators
  below 2⁵³ so the integer operations fit exactly in float64. For a group
  sum, the bound applies to the sum of absolute numerators.
- Unsupported rows or groups retain NumPy arithmetic. Explicit casts,
  masked operations, array transformations and other reductions can
  bypass this handling. A sequence of arbitrary fractions can still
  accumulate rounding error.

## Run the US boundary examples

With this checkout and `policyengine-us` 2.229.0 installed
in the same environment, run the following from the repository root.

```bash
POLICYENGINE_EXPERIMENTAL_PRECISION=fraction policyengine-core test \
  tests/fixtures/monetary_precision/policyengine_us -c policyengine_us
```

These optional examples exercise payment cliffs, a direct asset limit,
a ratio and strict and inclusive income limits. The ordinary Core unit
tests use synthetic variables and require no country package.
