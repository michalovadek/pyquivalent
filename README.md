# pyquivalent

[![tests](https://github.com/michalovadek/pyquivalent/actions/workflows/tests.yml/badge.svg)](https://github.com/michalovadek/pyquivalent/actions/workflows/tests.yml)

Do two implementations of the same computation give the same numbers, and how fast is
each? pyquivalent runs two functions, in R and/or Python, on identical data. It then
records three things:

- **Agreement:** how closely the outputs agree, in digits.
- **Speed:** how fast each side is, with an interval.
- **Environment:** everything both sides ran in, down to package versions, BLAS and CPU.

The typical case is one statistical method implemented in two languages, such as
fixest against pyfixest, R against Python marginaleffects, or R `lm` against numpy. The
same engine handles Python vs Python and R vs R. It also handles one implementation under
two execution settings, such as 1 thread against 4.

## No verdicts

pyquivalent reports degrees and facts, never verdicts. A record says things like:

- "the estimates agree to 14.2 digits, worst at `x2`";
- "B's time per call is 2.02 times A's, 95% interval [1.95, 2.09]";
- "the inputs matched".

It never says "pass", "fail", "equivalent" or "better". What counts as agreement
depends on what you are doing, so thresholds belong to the reader. The command exits
with 0 whatever the agreement.

## Status

**The engine is done.** It covers:

- the bit-exact data format and the data generators;
- the bundled NIST certified datasets;
- building isolated environments: uv for Python, pak for R;
- the R and Python harnesses;
- output alignment, agreement, self-consistency and speed;
- the run record and the command-line tool.

`examples/candidates/` holds twenty example comparisons. Each file's header says what it
is expected to show.

**Not public yet:** the registry and its website. Comparisons will be submitted through
GitHub issues, run by GitHub Actions and rerun on a schedule. The registry will live in its
own repository.

Nothing is published to PyPI yet. Record formats may still change before the registry
launches.

## Requirements

- **[uv](https://docs.astral.sh/uv/) on `PATH`.** It installs pyquivalent and builds the
  Python environments the sides run in. The engine needs Python 3.12 or newer, which uv
  can fetch. Sides can use any Python from 3.9.
- **R, for R sides.** The harness uses base R only and is written for R 3.6 or newer.
  Only R 4.4.3 has been tested so far. R does not need to be on `PATH`. Rscript is
  looked for in this order:
  - `PYQ_RSCRIPT`;
  - `PATH`;
  - the standard install locations, including `C:\Program Files\R\R-*`.

  That is the default R. A side can ask for another version with `r` (see "Writing a
  side"); [rig](https://github.com/r-lib/rig) provides it.
- **Network access while environments are built:**
  - PyPI;
  - Posit Package Manager, for CRAN binaries;
  - r-lib's pak repository, fetched once to bootstrap pak.

  A run that reuses a cached environment needs little network access. The exception is
  a pinned side, which still looks up its release dates.

### Where environments live: `PYQ_CACHE`

Each side runs in its own managed environment. Python sides get a uv virtual
environment, and R sides get a private package library, so your personal R library and
Python packages are never visible to a side. Environments are cached by a hash of their
specification. Unpinned ("latest") environments are rebuilt once a day.

The cache is at:

| System  | Default cache location                              |
|---------|-----------------------------------------------------|
| Windows | `~/.local/share/pyquivalent/cache`                  |
| macOS   | `~/Library/Caches/pyquivalent`                      |
| Others  | `$XDG_CACHE_HOME/pyquivalent`, or `~/.cache/pyquivalent` |

Set **`PYQ_CACHE`** to put it somewhere else. This matters on managed machines. The
cache holds the Python interpreters and programs the sides run, and some institutional
Windows policies refuse to start programs from most of the user profile, including
`%LOCALAPPDATA%`. That is why the Windows default is not there. If your machine blocks
the default too, pyquivalent notices when it builds a Python environment and stops with
a message that says so. Point `PYQ_CACHE` at a directory where programs may run.

Python environments copy their files from uv's cache rather than hardlinking them. A
hardlinked file is shared with every other environment linked to it. If one of those
environments sits in a OneDrive folder, OneDrive turns the shared files into cloud
placeholders, and Windows then refuses new links to them.

The cache grows over time, because unpinned environments are rebuilt daily and old ones
are kept. You can delete it at any time.

Three other variables are optional:

- **`PYQ_RSCRIPT`:** the full path to Rscript: the default R.
- **`PYQ_RIG_ADD=1`:** let pyquivalent install R versions with rig, as on CI. A side that
  wants an R version rig doesn't have gets it with `rig add` (see `r` under "Writing a
  side" for what that needs). A pinned side without `r` also runs on the R release current
  at its as-of date instead of the default R. rig must be installed.
- **`PYQ_GITHUB_TOKEN`:** a token for GitHub's API, used only to date git sources.
  pyquivalent never reads `GITHUB_TOKEN` or `GH_TOKEN`.

## Install

Nothing is on PyPI yet. Install the command-line tool from GitHub, at a release tag or the
latest commit:

```sh
uv tool install git+https://github.com/michalovadek/pyquivalent@v0.1.0
uv tool install git+https://github.com/michalovadek/pyquivalent
pyquivalent --version
```

Or run it from a checkout without installing:

```sh
git clone https://github.com/michalovadek/pyquivalent
cd pyquivalent
uv run pyquivalent --help
```

## Quickstart

A comparison is a TOML file with two sides, `a` and `b`, and a description of the data.
This is [`examples/fixest_vs_pyfixest.toml`](examples/fixest_vs_pyfixest.toml), with
comments added:

```toml
title = "fixest vs pyfixest"
description = "Two-way fixed effects regression with clustered standard errors."

[a]
language = "r"
packages = ["fixest"]
code = '''
library(fixest)
# builds the table from the fitted model, after the timed calls
extract <- function(fit) {
  data.frame(term = names(coef(fit)), estimate = coef(fit), std_error = se(fit), row.names = NULL)
}
# the function that is timed: estimation only
function(data) feols(y ~ x1 + x2 | unit + period, data, vcov = ~unit)
'''

[b]
language = "python"
packages = ["pyfixest"]
code = '''
import pandas as pd
import pyfixest as pf
def run(data):          # timed
    return pf.feols("y ~ x1 + x2 | unit + period", data, vcov={"CRV1": "unit"})
def extract(fit):       # timed apart, not part of the speed ratio
    return pd.DataFrame({"estimate": fit.coef(), "std_error": fit.se()})
'''

[data]
generator = "panel/v1"    # units observed over periods, with unit and period effects
sizes = [10000, 100000]   # rows; each size is a separate measurement
seed = 1

[compare]
preset = "statistics"     # match terms and statistics columns across conventions
```

Run it:

```sh
pyquivalent run examples/fixest_vs_pyfixest.toml --out pyq-runs/fixest
```

The first run builds both environments, which takes a few minutes. Later runs reuse
them. Add `--sizes 1000` to try one small size. `--quick` runs one process pair
instead of three and stops it after three rounds, for a rough speed measurement with a
wide interval. Laptops that mix performance and efficiency cores (Intel 12th
generation and later, for example) time the same call up to three times slower from
one batch to the next, so their speed intervals stay wide whatever the settings. The summary looks like this,
from a run on Windows (R 4.4.3) on 2026-12-16. The agreement is the same as in the
acceptance run, which used `broom::tidy()`; the speed ratio no longer includes the tidying:

```text
pyquivalent: fixest vs pyfixest
run 20261216T200301Z-97598c (local)

size 10000
  input check     matched
  headline        14.6 digits (std_error; at x1)
  by column       estimate 14.7, std_error 14.6
  SE-scale z      2.02e-13
  speed           B/A 1.108 [1.042, 1.179] A faster
  extract         A 1.36 ms, 8% of a call; B 1.18 ms, 7% of a call (not part of the speed ratio)
  self-agreement  A no variation (3 processes); B no variation (3 processes)
  outcomes        none

size 100000
  input check     matched
  headline        14.2 digits (estimate; at x2)
  by column       estimate 14.2, std_error 15.3
  SE-scale z      1.54e-12
  speed           B/A 2.198 [1.872, 2.581] A faster
  extract         A 1.4 ms, 5% of a call; B 3.74 ms, 6% of a call (not part of the speed ratio)
  self-agreement  A no variation (3 processes); B no variation (3 processes)
  outcomes        none

A  R 4.4.3, 20 threads: fixest 0.14.2
B  Python 3.13.18 (CPython), 20 threads: pandas 3.1.2, pyfixest 0.70.1

record: /path/to/pyq-runs/fixest/record.json
```

The full record is in `pyq-runs/fixest/record.json`. There are four examples in
[`examples/`](examples/):

| Example                      | What it compares                                                     |
|------------------------------|----------------------------------------------------------------------|
| `fixest_vs_pyfixest.toml`    | fixest against pyfixest, two-way fixed effects, clustered SEs        |
| `marginaleffects_logit.toml` | `avg_slopes()` of a logit, R marginaleffects against Python's        |
| `fixest_threads.toml`        | fixest against itself, at 1 thread and at 4 threads                  |
| `nist_longley.toml`          | R `lm` against numpy least squares, both also against NIST's values  |

### Writing a side

- **R:** the code is evaluated, and its last value must be a function of one argument,
  `data`.
- **Python:** the code must define `run(data)`. `data` is a pandas DataFrame, or a polars
  one with `frame = "polars"`.
- **Top-level code** runs once and is timed as load time, not call time. Library calls
  and settings belong there.
- **Return a table, not a model.** Accepted:
  - data frames;
  - vectors or Series, whose names become a key column;
  - matrices, which become long `row`, `col`, `value` tables;
  - scalars;
  - a named list (R) or dict (Python) of these.

  A model object is rejected with a hint.
- **Or return the model, and define `extract(result)`** to make the table from it. In R,
  assign it at top level before the function (`extract <- function(fit) ...`; the
  function to time must still come last); in Python, define it beside `run`. Only a
  function the code itself defines counts, not one a package exports, but any top-level
  function named `extract` is used, so rename a helper that happens to have that name.
  A function taken from a package or made by one (`purrr::partial()`,
  `functools.partial`) is not used, and the side's log says so: wrap it, as in
  `extract <- function(result) f(result)`.
  The function is then what's timed, and `extract` runs after the timed calls, timed on
  its own: the summary and the record show its time against a call's, and the speed
  ratio leaves it out. So tidying a model never counts as the model's speed. The flip
  side: anything `extract` computes is not in the speed ratio either, so keep the real
  work in the function. When a side's `extract` takes longer than one of its calls, the
  size says `extract_outweighs_call`, and the registry flags the speed ratio.
- **Keep the glue thin.** Everything on a side is what gets compared. A wrapper such as
  `broom::tidy()` is fine, but a difference it introduced would look like the package's.
  The package's own accessors (`coef()`, `se()`, `fit.coef()`) keep the comparison about
  the package itself. `examples/fixest_vs_pyfixest.toml` shows both points.

Other side settings:

- **`packages`:** pak refs for R, or PEP 508 requirements for Python. Pin versions as
  `fixest@0.12.1` or `pyfixest==0.30.0`. Packages imported in the code are added
  automatically.
- **`subject`:** the package under test, by name, such as `"fixest"`. The registry files
  results under the subjects of the two sides ("fixest ↔ pyfixest") and lists a side's
  other packages as its helpers ("fixest (+ broom)"). Without it, the side's first package
  is the subject.
- **`threads`:** sets the thread variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`
  and others) for the side. The default is all cores. Packages with their own thread
  setting must be told in code; see `examples/fixest_threads.toml`.
- **`python`:** the Python version, such as `"3.12"`.
- **`r`:** the R version, such as `"4.3"` (any 4.3.x) or `"4.3.2"`. Managed sides only. The
  default R runs if it is that version; otherwise the newest matching version
  [rig](https://github.com/r-lib/rig) has installed. If there is none, or it doesn't
  start, the default R runs, with a warning, and the record and summary say the wanted
  version was not available. To have pyquivalent install a missing version with `rig add`,
  set `PYQ_RIG_ADD=1`. That needs administrator rights without a prompt: sudo without a
  password on Linux and macOS, or a shell that is already elevated on Windows. Otherwise
  run `rig add 4.3` yourself first. On macOS pyquivalent never adds a version, because
  rig keeps one R per minor version there and adding one replaces the other.
- **`frame`:** `"pandas"` or `"polars"`.
- **`stochastic`:** `true` if the side uses random numbers. Both sides are seeded the
  same way before every call.
- **`environment`:** run in an existing interpreter instead of a managed environment.
  Use `"current"` or a path. A relative path is read from the submission file's
  directory. The record keeps only the path's last component.

### Data

`[data]` names exactly one source:

- **`generator`:** `cross_section/v1` or `panel/v1`, with options under `[data.params]`.
  The options cover covariates, the outcome model (`linear`, `logit`, `probit`,
  `poisson`), errors, missing values, clusters, fixed effects and more. Generated data
  depends only on the generator version, its options, the seed and the size.
- **`dataset`:** `nist/longley` or `nist/filip`. These are NIST certified regression
  datasets, and each side is also compared with the certified values.
- **`csv`:** a file path or URL. A relative path is read from the submission file's
  directory, and the record keeps only the file's name and a fingerprint of its bytes.
  A URL must be `http` or `https`, without credentials, and must not lead (directly or by
  a redirect) to a loopback, private, link-local or multicast address. The record notes
  when it was fetched and whether the download cache supplied it.

Sizes are chosen from 1,000, 10,000, 100,000 and 1,000,000 rows. Each side receives the
data through a bit-exact columnar format. Each side then echoes back what it actually
received, and the record says whether both sides' inputs matched the source.

Use `pyquivalent data panel/v1 --size 1000 --seed 1 --out somewhere/` to look at
generated data.

### Commands

- `pyquivalent run <file> [--out DIR] [--sizes ...] [--quick]` runs a comparison and
  prints the summary. On a CI machine, `--side-user-a USER --side-user-b USER` runs
  each side as its own OS user through `sudo`, and the record's integrity becomes
  `isolated-users`. That level can't be claimed any other way. Without side users,
  `--integrity` is `local` (the default) or `shared-user`.
- `pyquivalent validate <file>` prints the normalised submission, or what is wrong with
  it.
- `pyquivalent compare <out-dir>` rebuilds `record.json` from the run's `raw/` directory.
- `pyquivalent data <generator> --size N --seed S --out DIR` writes generated data.

## What the record contains

Each run writes `<out>/record.json`, one versioned JSON document (`record_version`), plus:

- `<out>/envs/<hash>.json`, the full package list of each environment;
- `<out>/raw/`, everything measured, including logs and the sides' outputs.

The record's top-level keys:

| Key | Contents |
|-----|----------|
| `submission` | the normalised submission and its content hash |
| `run` | run id, start and finish times, trigger, integrity level, idempotency key, and the version and time of the compare stage that built the record |
| `machine` | OS and version, CPU model, cores, memory |
| `sides.a`, `sides.b` | language and version, code, requested and resolved packages (a requested package the environment lacks is marked `not_found_in_environment`), environment hash, BLAS/LAPACK, threadpoolctl's view where available, locale, threads and thread variables, cold-start conditions, timer resolution, install status |
| `sizes[]` | one entry per size; see below |
| `envs` | the environment hashes, which name the files in `envs/` |

Each `sizes[]` entry holds:

- **`data`:** the generator or dataset, its options, seed and fingerprint.
- **`input_check`:** whether both sides received exactly the source data, and if not,
  what differed.
- **`alignment`:** how outputs were matched:
  - tables, key columns and value columns;
  - every renamed column or term, such as `(Intercept)` to `Intercept` or `Std. Error`
    to `std_error`;
  - rows or columns found on one side only.
- **`agreement`:** per compared column:
  - digits of agreement: worst case with its row, and the 10th, 50th and 90th
    percentiles;
  - counts of identical, missing and infinite cells, and of cells that could not be
    compared (missing on one side only, or infinities that differ).

  Also: the headline and the standard-error-scale difference
  `max |est_a - est_b| / max(se_a, se_b)`. The headline is the worst case among
  estimates and standard errors, or among all compared columns when a table has neither.
  It never falls back from the first to the second. It also says how many of its cells
  had digits, how many could not be compared, and how many are missing or infinite on
  both sides (identical, so not an outcome). When no estimate or standard error has
  digits, the headline's digits are null, with the reason.
- **`certified`:** for NIST datasets, each side's agreement with the certified values.
- **`speed`:** the ratio of B's time per call to A's (the geometric mean of per-pair mean
  ratios, pairs weighted equally), a 95% interval, its reading, and the raw samples. Also
  the batch size per side, with any cap from the data's size.
- **`sides`:** per side:
  - status (`ok`, `load_error`, `call_error`, `timeout`, `install_failed`, ...) and any
    error;
  - load and first-call times;
  - whether the function modified its input, and any type the side's loader widened
    (an integer column with missing values becomes float64 in pandas);
  - self-agreement: whether repeated calls and fresh processes gave bit-identical
    output, and if not, by how many digits they differed;
  - warnings: each distinct warning the side raised during its calls and `extract`
    (Python's as `Category: message`, R's as the message), at most 20. Warnings raised
    while loading the code, and any the side's own code hides (warning filters,
    `suppressWarnings()`), are left out. A side that did not converge usually says so
    here, and a low agreement then means less.
- **`outcomes`:** structural facts, such as `inputs_differed`, `different_rows`,
  `primary_column_missing`, `values_not_comparable` or `could_not_install`. Four are
  informational: `modified_input` (a function modified its input),
  `extract_outweighs_call`, `warned` (a side raised warnings during its calls) and
  `stochastic_monte_carlo`.
- **`extracts`:** the worst rows per column, and each side's output up to 1,000 rows or
  256 KB.

`record.json` and `envs/` keep local paths out like this:

- A package installed from a local directory or file is recorded as `local`, with only
  that directory's or file's name.
- A package requested by a local path is shown as `<name> (local)`.
- A CSV file or environment path keeps only its last component.
- URL credentials are hidden.
- Error messages, warnings and log tails have the home directory, the run directory and
  the cache replaced by `~`, `<out>` and `<cache>`.

Other paths can still appear, such as R's install directory in an error message. So can
anything in the sides' code and outputs, which are published as given.

Digits are `-log10(|a - b| / max(|a|, |b|, 1e-8 * s))`, capped at 16. Here `s` is the
column's root mean square, so values that are tiny relative to their column are not
punished for noise. Bitwise-identical values count as 16. P-values are compared too,
but they are not used for the headline.

### Reading a record from Python

```python
import json

with open("pyq-runs/fixest/record.json", encoding="utf-8") as f:
    rec = json.load(f)

for size in rec["sizes"]:
    check = size["input_check"] or {}
    head = (size["agreement"] or {}).get("headline") or {}
    speed = size["speed"] or {}
    print(f"size {size['size']}: inputs matched {check.get('matched')}")
    print(f"  headline {head.get('digits')} digits ({head.get('column')})")
    print(f"  speed B/A {speed.get('ratio')} {speed.get('ci95')}")
    for table in (size["agreement"] or {}).get("tables", []):
        for col in table["columns"]:  # worst is None for text columns
            print(f"  {table['table']}.{col['column']}: {col['worst']} at {col['worst_key']}")
```

### Reading a record from R

```r
rec <- jsonlite::fromJSON("pyq-runs/fixest/record.json", simplifyVector = FALSE)
or_na <- function(x) if (is.null(x)) NA else x

do.call(rbind, lapply(rec$sizes, function(s) data.frame(
  size = s$size,
  inputs_matched = or_na(s$input_check$matched),
  headline_column = or_na(s$agreement$headline$column),
  headline_digits = or_na(s$agreement$headline$digits),
  speed_ratio = or_na(s$speed$ratio)
)))
```

## Development

```sh
uv sync
uv run pytest -q                    # R tests run when Rscript is found
uv run pytest -q -m "not network"   # without the tests that download packages
uv run ruff check && uv run ruff format --check && uv run ty check src
```

The [tests workflow](.github/workflows/tests.yml) runs all of these on Linux, Windows and
macOS, with R, on every push to `main` and every pull request.

## Versions

- The version is set in `pyproject.toml` only. `pyquivalent --version` prints it, and every
  record stores it: `pyquivalent_version` for the engine that ran the sides, and
  `compare_version` for the engine that compared their outputs.
- Versions stay at 0.x while formats may still change. The minor number goes up when
  records or behaviour change, and the patch number for fixes. Each release is a git tag
  (`v0.1.0`) with a GitHub release whose notes list the changes.
- Formats have their own version numbers, which change only when older files can no
  longer be read the same way: `record_version`, the pyq-frame data format, and each
  generator. A generator's output for a given recipe and seed never changes within its
  version (`cross_section/v1`).

## Licence

MIT. See [LICENSE](LICENSE).
