# pyquivalent

[![tests](https://github.com/michalovadek/pyquivalent/actions/workflows/tests.yml/badge.svg)](https://github.com/michalovadek/pyquivalent/actions/workflows/tests.yml)

pyquivalent runs two implementations of the same computation on identical data. It
records how many digits their outputs agree to and how fast each one is. It also records
what both sides ran in, down to package versions, the BLAS library and the CPU. The two
implementations can be in R and Python, both in R or both in Python. They can also be one
package under two settings, such as one thread against four.

A record states, for example, that the estimated coefficients agree to at least 14.2
digits or that B takes 2.02 times as long per call as A (95% interval 1.95–2.09). Digits
are the negative base-10 logarithm of the relative difference between two values. A
relative difference of about 6 parts in 10¹⁵ gives 14.2 digits.

## Install

pyquivalent needs [uv](https://docs.astral.sh/uv/) on `PATH` and, for R sides, an
installed R. Nothing is on PyPI yet, so install the command-line tool from GitHub.

```sh
uv tool install git+https://github.com/michalovadek/pyquivalent
```

## Example

The file below fits the same two-way fixed-effects regression with fixest in R and with
pyfixest in Python. Only the estimation call is timed. The `extract` functions turn each
fitted model into a table after the timed calls.

```toml
title = "fixest vs pyfixest"
description = "Two-way fixed effects regression with clustered standard errors."

[a]
language = "r"
packages = ["fixest"]
code = '''
library(fixest)
extract <- function(fit) {
  data.frame(term = names(coef(fit)), estimate = coef(fit), std_error = se(fit), row.names = NULL)
}
function(data) feols(y ~ x1 + x2 | unit + period, data, vcov = ~unit)
'''

[b]
language = "python"
packages = ["pyfixest"]
code = '''
import pandas as pd
import pyfixest as pf
def run(data):
    return pf.feols("y ~ x1 + x2 | unit + period", data, vcov={"CRV1": "unit"})
def extract(fit):
    return pd.DataFrame({"estimate": fit.coef(), "std_error": fit.se()})
'''

[data]
generator = "panel/v1"
sizes = [10000, 100000]
seed = 1

[compare]
preset = "statistics"
```

Running it builds both environments the first time, which takes a few minutes.
pyquivalent then prints a summary for each data size and writes the full record to
`record.json` in the output directory.

```sh
pyquivalent run examples/fixest_vs_pyfixest.toml --out pyq-runs/fixest
```

```text
size 100000
  input check     matched
  agreement       min 14.2 digits (estimate, term = x2)
  min by column   estimate 14.2, std_error 15.3
  estimates       max |A - B| / max(SE_A, SE_B) = 1.54e-12
  speed           B/A 2.198 [1.872, 2.581] A faster
  extract         A 1.4 ms, 5% of a call; B 3.74 ms, 6% of a call (not part of the speed ratio)
  self-agreement  A no variation (3 processes); B no variation (3 processes)
  outcomes        none
```

Three more comparisons are in [`examples/`](examples/). Another twenty, each with a header
that states what it is expected to show, are in [`examples/candidates/`](examples/candidates/).

## Documentation

[Writing a comparison](docs/submissions.md) describes the comparison file.
[Setup](docs/setup.md) covers R, the environments the sides run in and the cache.
[Reading a record](docs/records.md) explains the summary and the record.

## Development

```sh
uv sync
uv run pytest -q
```

R tests run when Rscript is found. Releases are git tags with release notes on GitHub.
Versions stay at 0.x while formats may change. Each record stores the version of
pyquivalent that made it.

## Licence

pyquivalent is released under the [MIT licence](LICENSE).
