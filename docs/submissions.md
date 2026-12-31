# Writing a comparison

A *comparison* is a TOML file that names two implementations of the same computation and the
data to run them on. The two implementations are called *sides* and are labelled A and B.
The file below compares ordinary least squares in R's `lm` with the same regression in
Python's statsmodels. It is
[`examples/candidates/01_ols_lm_vs_statsmodels.toml`](../examples/candidates/01_ols_lm_vs_statsmodels.toml).

```toml
title = "OLS: R lm vs statsmodels"
description = "Coefficients and classical standard errors of y on x1 and x2."

[a]
language = "r"
code = '''
extract <- function(fit) {
  ct <- summary(fit)$coefficients
  data.frame(term = rownames(ct), estimate = ct[, 1], std_error = ct[, 2], row.names = NULL)
}
function(data) lm(y ~ x1 + x2, data)
'''

[b]
language = "python"
code = '''
import pandas as pd
import statsmodels.formula.api as smf

def run(data):
    return smf.ols("y ~ x1 + x2", data=data).fit()

def extract(fit):
    return pd.DataFrame({"term": fit.params.index, "estimate": fit.params.values,
                         "std_error": fit.bse.values})
'''

[data]
generator = "cross_section/v1"
sizes = [1000, 10000]
seed = 1

[compare]
keys = ["term"]
```

`[a]` and `[b]` give each side's language and code. `[data]` describes the data both sides
receive, here simulated data at 1,000 and 10,000 rows. `[compare]` says how the two outputs
are matched before their digits of agreement are counted. Neither side lists its packages.
pyquivalent reads them from the code, which here imports pandas and statsmodels; an R
side's `library()` calls and `pkg::` prefixes are read the same way.

## The code on each side

An R side's code is run as a script whose last value must be a function of one argument,
`data`. A Python side's code must define `run(data)`. The function receives the data as an
R data frame or a pandas DataFrame, or a polars DataFrame when the side sets
`frame = "polars"`. Code outside the function runs once, before any call. Its time is
recorded as load time rather than call time, so library calls and settings belong there.

The function must return a table rather than a fitted model. pyquivalent accepts data
frames, vectors and Series (whose names become a key column), matrices (which become long
tables with columns `row`, `col` and `value`) and single values. It also accepts a named
list in R, or a dict in Python, of any of these. Each item then becomes a table of that
name. Tables are matched across the two sides by name. A side that returns a model object
stops with a message that lists what it may return.

A side may instead return the fitted model and define a function `extract` that turns it
into a table, as both sides above do. The speed comparison then covers only the fitting
function. `extract` runs after the timed calls and is timed separately, which keeps the time
spent tidying a model out of the time per call. Anything else `extract` computes is left out
as well, so the real work belongs in the timed function. In R, `extract` is assigned before
the function that ends the code. In Python, it is defined beside `run`. Only a function
defined in the side's own code counts. An `extract` imported from a package, or made by one
(such as `functools.partial`), is ignored, with a note in the side's log. Wrapping it (`def
extract(result): return f(result)`) makes it count.

Everything on a side is part of what is compared. A wrapper such as `broom::tidy()` works,
but a difference it introduces looks like a difference between the packages. The packages'
own accessors, such as `coef()` and `se()` in R or `fit.params` and `fit.bse` in
statsmodels, keep the comparison about the packages themselves.

### Known values

A side can return known values, such as published or analytical results, in place of computing
them. The report then says how far the other side is from them. That side's time means
nothing. [`examples/nist_longley.toml`](../examples/nist_longley.toml) compares R's `lm` with
the certified results of a NIST regression in this way.

### Side settings

Besides `language` and `code`, a side takes the settings below. All are optional.

| Setting | Meaning |
|---|---|
| `packages` | Packages to install, as pak references for R or PEP 508 requirements for Python. Pin a version as `fixest@0.12.1` or `pyfixest==0.30.0`. A package on GitHub is `github::owner/repo` for R and `name @ git+https://github.com/owner/repo` for Python. Add `@` and a tag or commit to choose its version. Packages the code loads are added without being listed. |
| `subject` | The package under test, by name. The default is the side's first package. The registry files results under the two sides' subjects. |
| `threads` | The number of threads, set through `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and similar variables. The default is all cores. A package with its own thread setting must also be told in the code, as in [`examples/fixest_threads.toml`](../examples/fixest_threads.toml). |
| `python` | The Python version of a Python side, such as `"3.12"`. Any version from 3.9 works. |
| `r` | The R version of an R side, such as `"4.3"` or `"4.3.2"`. [Setup](setup.md) explains where other R versions come from. |
| `frame` | `"pandas"` (the default) or `"polars"`, for Python sides. |
| `stochastic` | `true` when the code draws random numbers. Before every call, pyquivalent then seeds R's generator, or Python's `random` module and numpy's global generator. A generator the code creates itself, such as `numpy.random.default_rng()`, needs its own seed. |
| `seed` | The seed for a stochastic side. The default is 12345. |
| `environment` | An existing interpreter to run in instead of a managed environment. `"current"` means the Python running pyquivalent, or the default R. A path names another one. A Python there must have numpy and pandas (or polars, with `frame = "polars"`). It cannot be combined with `python`, `r` or `--sandbox systemd`. |

## Data

`[data]` names one source of data, which both sides receive in the same bit-exact format.
Each side reports back what it received, so the record shows whether both inputs matched
the source. The source is a generator or a CSV file.

A generator, `cross_section/v1` or `panel/v1`, simulates data from a recipe given under
`[data.params]`. Its output depends only on the generator's version, the recipe, `seed` and
the number of rows. `sizes` lists the numbers of rows to run, chosen from 1,000, 10,000,
100,000 and 1,000,000. Each size is a separate measurement. Without `sizes`, a comparison
runs at 10,000 rows. The default seed is 1.

A CSV file, `csv = "..."`, is read from a path relative to the comparison file's directory
or from an `http` or `https` address. Addresses that lead to a private or local network are
refused. Each column is read as whole numbers, decimal numbers, true/false values or text.
Empty cells and `NA` count as missing. The record keeps a file's name or the full address,
with a fingerprint of the contents. A CSV file is run once, on all its rows, whatever
`sizes` says. It may hold at most 1,000,000 rows. A download may be at most 100 MiB.

### Generator recipes

Without a recipe, `cross_section/v1` draws two standard normal covariates, `x1` and `x2`,
and an outcome `y = 0.5 + x1 − 0.5 x2 + e` with standard normal errors `e`. `panel/v1`
arranges the rows as units (`unit`) observed over 10 periods (`period`), with fixed effects
for both. A recipe changes any part of this, as in the example below.
`pyquivalent validate` names the first key or value a generator does not accept.

```toml
[data.params]
outcome = { model = "logit", coef = { x1 = 1.0, x2 = -0.5 } }
missing = { x1 = 0.05 }

[data.params.clusters]
n = 50
```

| Key | What it sets |
|---|---|
| `covariates` | The covariates, in order, each with a `dist`: `normal` (`mean`, `sd`), `uniform` (`low`, `high`), `binary` (`p`), `categorical` (`levels`, `probs`), `t` (`df`) or `skewed` (`alpha`). A continuous covariate can also take one of `corr` or `collinear_with` an earlier covariate, or `constant`. It can take `scale` as well and, unless it is `constant` or `collinear_with` another, `ties` (the number of distinct values). |
| `outcome` | `model` (`linear`, `logit`, `probit` or `poisson`), `coef` for each covariate, `intercept` and, for Poisson models, an `offset` covariate. |
| `errors` | `dist` (`normal`, `t` with `df`, or `skewed` with `alpha`) and `sd`. Optionally `heteroskedastic` (`by`, `strength`), `cluster_corr` (`by`, `rho`) and, in panels, `ar1`. |
| `clusters` | `n` clusters, in a `cluster` column. |
| `weights` | Weights drawn uniformly between `low` and `high`, in a `w` column. |
| `iv` | An endogenous covariate `endog`, the number of its `instruments` (columns `z1`, `z2` and so on), their `strength` and the `endogeneity`. |
| `missing` | The share of missing values in each named column. |
| `outliers` | A `rate` of outliers in `y` and their `scale`, for linear models. |
| `separation` | `true` makes `x1` separate a logit or probit outcome completely. |
| `periods`, `balanced`, `attrition`, `singletons`, `fixed_effects` | Panels only. `periods` per unit; `balanced = false` lets each unit leave with probability `attrition` in each period after the first; `singletons` adds one-row units; `fixed_effects` lists which of `unit` and `period` get fixed effects. |

## Matching the outputs

The two outputs are lined up by name before any values are compared. A standard error kept in
an unusual object therefore has to be put in the table by the side's code, for example as
`std_error = sqrt(diag(vcov(fit)))`.

Tables are matched by name, unless each side returns only one. Columns are matched by name and
rows by key columns. `keys` names the key columns. Without it, the text, category and
true/false columns that both sides share serve as keys, except a vector's own values. Without
any keys, rows are paired by position if both sides have the same number of rows and at most
one side has such columns. The summary lists what has no counterpart. The record also holds
every renamed column and term.

The default preset, `statistics`, knows the names that common packages give the same quantity.

| Common name | Also recognised, for example |
|---|---|
| `term` | row names, a pandas index, `Parameter`, `variable`, fixest's `Coefficient` |
| `estimate` | `Estimate`, `coef`, `coefficient`, `est`, `params` |
| `std_error` | `Std. Error`, `SE`, `std err`, `stderr`, `bse`, `se(coef)` |
| `statistic` | `t value`, `z value`, `tstat`, `t.ratio` |
| `p_value` | `Pr(>\|t\|)`, `P>\|z\|`, `Pr(>F)`, `pvalue`, `pval` |
| `conf_low`, `conf_high` | `2.5 %` and `97.5 %`, `[0.025` and `0.975]`, `CI_low` and `CI_high` |

`t` or `z` is read as the test statistic only if it equals the estimate divided by its standard
error, so a column of times keeps its name. `p` is read as the p-value only beside a test
statistic. Summary statistics such as `sd` and `std` or `n` and `count` are paired when each side
has only one of the two. A vector's values take the name of the other side's only numeric
column. Its names take that of the other side's only text, category or true/false column.

Term labels are matched across conventions as well. Examples are `(Intercept)` and `const`,
`factor(g)b` and `C(g)[T.b]`, `z:x` and `x:z`, `I(x^2)` and `I(x ** 2)`, `log(x)` and
`np.log(x)`. A wide covariance matrix is turned into the columns `row`, `col` and `value`.

Names that can mean different things, such as `beta`, `lower` or `robust_se`, are not matched.
With `preset = "none"`, columns match only when their names agree after normalisation (lower
case, with punctuation turned into underscores).

`column_map` renames one side's columns before matching, as in
`column_map = { b = { robust_se = "std_error" } }`. `order_matters = true` also reports
whether the matched rows appear in the same order on both sides.

## Checking and running a comparison

`pyquivalent validate comparison.toml` lists the problems in a file, though only the first one
in a generator recipe. A valid file is printed with the defaults filled in, except in the
recipe, and with the packages found in the code.

`pyquivalent run comparison.toml --out pyq-runs/name` builds both environments, runs both
sides at each size and writes the record. It replaces an earlier run in the same directory.
Starting a side may take up to 300 seconds, as may its first call. A side that runs out of
time is not run at larger sizes. `--sizes 1000` limits a run to one small size. `--quick`
times three rounds only. [Reading a record](records.md) explains the summary and the record.

Two top-level settings, `os` and `variation_of`, are used only by the registry.
