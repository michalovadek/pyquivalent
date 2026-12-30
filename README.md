# pyquivalent

[![tests](https://github.com/michalovadek/pyquivalent/actions/workflows/tests.yml/badge.svg)](https://github.com/michalovadek/pyquivalent/actions/workflows/tests.yml)

pyquivalent runs two implementations of the same computation on identical data. It
records how many digits their outputs agree to and how fast each one is. It also records
what both sides ran in, down to package versions, the BLAS library and the CPU. The two
implementations can be in R and Python, both in R or both in Python. They can also be one
package under two settings, such as one thread against four.

It prints the largest difference between the two outputs as a percentage and the time each
side takes per call. It also lists the values that differ most and any that only one side
returned.

## Install

pyquivalent needs [uv](https://docs.astral.sh/uv/) on `PATH` and, for R sides, an
installed R. The command-line tool installs from GitHub.

```sh
uv tool install git+https://github.com/michalovadek/pyquivalent
```

## Example

The file below fits the same two-way fixed-effects regression with fixest in R and with
pyfixest in Python. The speed comparison covers only the estimation call. The `extract`
functions turn each fitted model into a table after the timed calls.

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

Save the file as `fixest.toml` and run it. The first run on a given day takes a few minutes,
because pyquivalent builds both environments. It then prints a summary and writes the full
record to `record.json` in the output directory.

```sh
pyquivalent run fixest.toml --out pyq-runs/fixest
```

```text
fixest vs pyfixest
A  R 4.4.3, 20 threads: fixest 0.14.2
B  Python 3.13.18 (CPython), 20 threads: pandas 3.1.2, pyfixest 0.70.1

                                  median time per call ± IQR/2
       size   differ by at most   A (R)           B (Python)       values compared
     10,000   0.000001%           16.0 ± 1.1 ms   17.5 ± 3.0 ms    4 of 4
    100,000   0.000001%           27.1 ± 4.7 ms   59.1 ± 10.8 ms   4 of 4

Most differing values
       size                      A             B            digits of agreement (at most 16)
    100,000   estimate of x2    -0.4998045    -0.4998045    ██████████████░░  14.2
    100,000   estimate of x1     0.9978195     0.9978195    ██████████████░░  14.3
     10,000   std_error of x1    0.01044046    0.01044046   ███████████████░  14.6
     10,000   estimate of x1     0.98913       0.98913      ███████████████░  14.7
     10,000   std_error of x2    0.01038897    0.01038897   ███████████████░  14.7
```

The two outputs differ by less than 0.000001%, the smallest percentage the table shows. The
bars show digits of agreement, the negative base-10 logarithm of the relative difference
between two values. A relative difference of about 6 parts in 10¹⁵ gives 14.2 digits.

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
