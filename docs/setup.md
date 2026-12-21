# Setup

pyquivalent needs [uv](https://docs.astral.sh/uv/) on `PATH`. uv installs pyquivalent,
fetching Python 3.12 or newer if needed, and builds the environment each Python side runs
in. R sides also need an installed R. The R code that pyquivalent runs uses base R only and
is written for R 3.6 or newer. Its tests run on R 4.4 and on the current R release.

## Where R comes from

The default R is the first one pyquivalent finds. It looks at `PYQ_RSCRIPT`, which may hold
the full path to Rscript, then at `PATH`, then at the standard install locations. These are
`C:\Program Files\R\R-*` on Windows, where the newest version is taken, and CRAN's
framework build on macOS. R therefore does not need to be on `PATH`.

A side that sets `r = "4.3"` runs on the default R if that is a 4.3 release. Otherwise it
runs on the newest 4.3 release that [rig](https://github.com/r-lib/rig) has installed. When
neither has it, the side runs on the default R, with a warning in the summary and a note in
the record. Setting `PYQ_RIG_ADD=1` lets pyquivalent install a missing version with
`rig add`. That needs administrator rights without a prompt (`sudo` without a password on
Linux, or an elevated shell on Windows), so it suits CI machines more than laptops. On
macOS, pyquivalent never adds a version, because rig keeps one R per minor version there
and adding one would replace another. With `PYQ_RIG_ADD=1`, a pinned side without `r` also
runs on the R release that was current on its as-of date.

## Environments

A side without an `environment` setting runs in an environment that pyquivalent builds for
it. A Python side gets a uv virtual environment with its packages, numpy and pandas or
polars. An R side gets a private package library, built by pak from Posit Package
Manager's CRAN binaries. Packages in a personal R library or Python installation are never
visible to a side. Environments are kept in a cache under a hash of everything that defines
them, so a later run of the same side reuses its environment.

How a side's packages are resolved depends on whether the side is *pinned*. A side is
pinned when it lists at least one package, every package it lists names an exact version
(`fixest@0.12.1`, `pyfixest==0.30.0` or a git commit) and its code loads no package it does
not list. A pinned side has an *as-of date*, the newest release date among its pins. Its other
dependencies are resolved as they stood on that date, from Posit Package Manager's dated
snapshots for R and from the PyPI uploads up to that date for Python. Without `python`, its
Python version is the newest one its pins had wheels for on that date. An unpinned side
resolves everything as of the current day and normally runs on Python 3.13 unless it sets
`python`. Its environment is rebuilt the first time it is used on a new day (in UTC).

## The cache

| System | Default location |
|---|---|
| Windows | `~/.local/share/pyquivalent/cache` |
| macOS | `~/Library/Caches/pyquivalent` |
| Linux and others | `$XDG_CACHE_HOME/pyquivalent`, or `~/.cache/pyquivalent` |

`PYQ_CACHE` moves the cache elsewhere. The cache holds the environments, and with them the
programs the sides run. If a machine does not allow programs to run from the cache folder,
pyquivalent stops with a message when it first builds a Python environment there.
`PYQ_CACHE` should then name a folder where programs may run. The cache grows over time,
because unpinned environments are rebuilt daily and the old ones are kept. It can be
deleted at any time.

## Network access

Building environments needs access to PyPI, Posit Package Manager and, once, r-lib's pak
repository, from which pyquivalent installs pak. Pinned sides also look up release dates
on PyPI, on crandb.r-pkg.org for CRAN packages and on GitHub for git commits. With
`PYQ_RIG_ADD=1`, R release dates come from api.r-hub.io. A CSV source given as an address
is downloaded too. GitHub answers 60 anonymous requests an hour, and `PYQ_GITHUB_TOKEN` can
hold a token that raises the limit. pyquivalent never reads `GITHUB_TOKEN` or `GH_TOKEN`,
so no token is sent unless it was set for this purpose. A run that reuses cached
environments needs little network access, apart from the date lookups of pinned sides.

| Variable | Effect |
|---|---|
| `PYQ_CACHE` | Where environments are kept. |
| `PYQ_RSCRIPT` | The full path to the default R's Rscript. |
| `PYQ_RIG_ADD=1` | Lets pyquivalent install R versions with rig. |
| `PYQ_GITHUB_TOKEN` | A GitHub token for dating git commits. |
