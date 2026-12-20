# Reading a record

Each run writes a directory whose `record.json` holds everything the run measured.
pyquivalent prints a summary of the record when the run ends. `envs/` in the same directory
describes each side's environment in full, with every installed package. `raw/` holds the
measurements the record was built from, including the sides' logs and outputs.
`pyquivalent compare <directory>` rebuilds `record.json` from `raw/` alone.

## The summary

The summary below comes from
[`examples/fixest_vs_pyfixest.toml`](../examples/fixest_vs_pyfixest.toml), run on Windows
with R 4.4.3 on 16 December 2026, at a size of 10,000 rows.

```text
pyquivalent: fixest vs pyfixest
run 20261216T200301Z-97598c (local)

size 10000
  input check     matched
  agreement       min 14.6 digits (std_error, term = x1)
  min by column   estimate 14.7, std_error 14.6
  estimates       max |A - B| / max(SE_A, SE_B) = 2.02e-13
  speed           B/A 1.108 [1.042, 1.179] A faster
  extract         A 1.36 ms, 8% of a call; B 1.18 ms, 7% of a call (not part of the speed ratio)
  self-agreement  A no variation (3 processes); B no variation (3 processes)
  outcomes        none

A  R 4.4.3, 20 threads: fixest 0.14.2
B  Python 3.13.18 (CPython), 20 threads: pandas 3.1.2, pyfixest 0.70.1
```

Each size gets a block of lines. The last two lines give each side's language and version,
its number of threads and the versions of the packages it asked for or loaded.

`input check` says whether both sides received exactly the source data. Each side reports
back the data it loaded. pyquivalent compares that report with the source on the number of
rows, which columns exist and in what order, and each column's type, missing values,
category labels and a checksum of its values. An integer column that a side loaded as
decimal numbers with the same values does not count as a difference.

### Digits of agreement

Agreement between two values a and b is measured in digits,
−log10(|a − b| / max(|a|, |b|, 10⁻⁸ s)). Here s is the root mean square of the column's
finite values on both sides. The term 10⁻⁸ s keeps values that are near zero, compared with
the rest of their column, from losing digits to differences that are negligible on the
column's scale. Equal values count as 16 digits, which is also the most any pair can count.
A relative difference of 10⁻¹⁰ gives 10 digits; values of equal size and opposite sign give
the fewest possible, −log10 2 or about −0.3. Only pairs of finite values have digits. A
value missing on one side only, or infinities that differ, cannot be compared and are
counted separately.

The `agreement` line gives the record's *headline*, the fewest digits over all cells of the
`estimate` and `std_error` columns. When the output has neither column, the headline is the
fewest digits over all compared numeric columns instead. P-values are compared too, after
clipping to the range 10⁻¹⁵ to 1, but they never enter the headline. The brackets name the
column and the row where the fewest digits were found. A row is named by its key columns
(`term = x1`), or by its position, counted from 0, when rows were paired by position. When
some cells of the headline's columns had no digits, the line says how many cells the
minimum covers and how many could not be compared. `min by column` gives the fewest digits
in each of the headline's columns.

The `estimates` line appears when both sides have `estimate` and `std_error` columns. For
each row where both values are finite on both sides and the standard errors are positive,
it divides the absolute difference between the two estimates by the larger of the two
standard errors. The line reports the largest of these ratios. For NIST datasets,
`certified` gives each side's agreement with NIST's certified values, in the same form as
`agreement`.

### Speed

Speed is measured on fresh processes, started in pairs of one process per side. After a
few discarded warm-up calls, each pair runs rounds in which both sides run one batch of
calls, in random order. The number of calls in a batch is set from the first call's time so
that a batch lasts at least 10 ms, with at most 10,000 calls and fewer when the copies of
the data would exceed 512 MB. Each call receives its own copy of the data, made before the
batch is timed. A round's ratio is B's time per call divided by A's, so a ratio above 1
means B took longer.

`speed` reports exp of the mean, over the pairs, of each pair's mean log ratio, so every
pair weighs the same. The 95% interval is a Student t-interval on those pair means, with
one degree of freedom fewer than there are pairs. It therefore reflects differences between
processes as well as within them. The reading after the interval is "A faster" when the
whole interval lies above 1, "B faster" when it lies below 1 and "indistinguishable"
otherwise. By default three pairs run, each until its interval is narrow enough or its
share of the time budget is spent. With `--quick`, one pair runs three rounds after one
warm-up call. Its interval comes from those rounds, widened by an allowance of 0.03 on the
log scale for differences between processes, and the line ends in `[single process]`.
`extract` gives each side's `extract` time and its share of one call's time. The speed
ratio leaves that time out.

### Self-agreement, warnings and outcomes

`self-agreement` says whether each side's outputs were bit-identical across its batches and
processes. Within a process, the last output of every batch is compared with the process's
first output. Across processes, each process's first output is compared with the first
process's. When an output differed, the line gives the fewest digits found in these
comparisons, over at most three differing outputs saved per process. `sides` appears when a
side did not run normally and gives its status and error. `warnings` gives the first
warning each side raised during its calls and `extract`, and how many more there were.
`outcomes` lists the structural facts described below.

## The record

`record.json` is one JSON document. Its `record_version` changes only when older records
can no longer be read the same way. The top-level keys are listed below.

| Key | Contents |
|---|---|
| `pyquivalent_version` | The version that installed and ran the sides. |
| `submission` | The comparison as pyquivalent read it, its id and a hash of its content. |
| `run` | The run's id, start and finish times, what started it, its integrity level (whether the sides ran as separate operating-system users) and the version and time of the compare stage that built the record. |
| `machine` | The operating system, CPU, cores and memory. |
| `sides.a`, `sides.b` | Each side's language and version, code, requested, inferred and installed packages, environment and as-of date, BLAS and LAPACK, locale, threads and thread variables, timer resolution and install status. |
| `sizes` | One entry per size, described below. |
| `envs` | The hashes that name each side's file in `envs/`. |

| Key in `sizes[]` | Contents |
|---|---|
| `data` | The source, recipe, seed and a fingerprint of the data. |
| `input_check` | Whether each side received exactly the source data, and each difference. |
| `alignment` | Each table's key and value columns, every renamed column and term, and the rows and columns found on one side only. |
| `agreement` | For each column, the fewest digits and the row where they occur, the 10th, 50th and 90th percentiles of the digits, and counts of identical, missing and infinite cells; the headline; the largest estimate difference in standard errors. |
| `certified` | For NIST datasets, each side against the certified values. |
| `speed` | The ratio, its interval and reading, the raw samples and the timing settings. |
| `sides` | Each side's status and error, load, first-call and `extract` times, whether it changed its input, its warnings and its self-agreement. |
| `outcomes` | The structural facts listed below. |
| `extracts` | The rows with the fewest digits in each column, and each side's output up to 1,000 rows or 256 KB. |

### Outcomes

Outcomes are structural facts about a size, such as data that differed between the sides or
rows found on one side only. Each appears once, in the order of the tables below. The last
four are informational.

| Outcome | Meaning |
|---|---|
| `inputs_differed` | A side did not receive exactly the source data. |
| `side_a_errored`, `side_b_errored`, `both_errored` | A side's code failed to load, raised an error or crashed. |
| `returned_unsupported_object` | A side returned something that cannot be turned into a table. |
| `timed_out` | A side ran out of time. |
| `not_run` | A side did not run at this size, for example after timing out at a smaller one. |
| `could_not_install` | A side's environment could not be built. |
| `could_not_fetch_source`, `input_too_large`, `data_invalid` | The data could not be read, had more than 1,000,000 rows or exceeded the download limit, or was malformed. |
| `output_too_large`, `output_unreadable` | An output exceeded 50 MiB, or could not be read. |
| the alignment outcomes | See the next table. |
| `values_not_comparable` | Some cells of a compared numeric column were missing on one side only, or held infinities that differ. |
| `modified_input` | A side's function changed the data it was given. |
| `extract_outweighs_call` | A side's `extract` took longer than one call. |
| `warned` | A side raised warnings during its calls. |
| `stochastic_monte_carlo` | A side is marked `stochastic`. |

The alignment outcomes say where the two outputs could not be lined up completely.

| Outcome | Meaning |
|---|---|
| `table_missing` | A table exists on one side only. |
| `declared_key_unused` | A column named in `keys` is in no table on either side. |
| `ambiguous_columns` | Two columns on one side map to the same name. Neither is compared. |
| `primary_column_missing` | `estimate` or `std_error` exists on one side only. |
| `empty_output`, `empty_output_a`, `empty_output_b` | A table has no rows on both sides, or on one. |
| `key_ambiguous` | A key column is among the ambiguous columns. Nothing in the table is compared. |
| `key_missing` | `keys` is set, and the table has none of them or has one on one side only. Nothing is compared. |
| `column_types_differ` | A column holds numbers on one side and not on the other, or labels of different kinds. It is neither a key nor compared. |
| `no_common_keys` | There are no keys, but both sides have label columns. Nothing is compared. |
| `cannot_align` | There are no keys, and the row counts differ. Nothing is compared. |
| `aligned_by_position` | Rows were paired by position. |
| `ambiguous_terms` | A term rule was skipped because it would not map labels one to one. |
| `key_types_differ` | A key column holds text on one side and numbers on the other. No row can match. |
| `keys_not_unique` | Key values repeat on a side, or a numeric key matches several rows within its relative tolerance of 10⁻⁹. Nothing is compared. |
| `different_rows` | Some rows exist on one side only. |
| `no_rows_matched` | No row matched by key. Nothing is compared. |
| `order_differs` | With `order_matters`, the matched rows come in a different order. |

### Local paths

The record keeps local paths out. A package installed from a local directory or file is
recorded with only that directory's or file's name; a CSV file or environment path keeps
only its last component. URL credentials are hidden. Error messages, warnings and log tails
have the home directory, the run directory and the cache replaced by `~`, `<out>` and
`<cache>`. Other paths can still appear, such as R's install directory in an error message.
So can anything in the sides' code and outputs, which the record keeps as given.

### Reading a record in Python or R

```python
import json

with open("pyq-runs/fixest/record.json", encoding="utf-8") as f:
    rec = json.load(f)

for size in rec["sizes"]:
    check = size["input_check"] or {}
    head = (size["agreement"] or {}).get("headline") or {}
    speed = size["speed"] or {}
    print(f"size {size['size']}: inputs matched {check.get('matched')}")
    print(f"  fewest digits {head.get('digits')} ({head.get('column')}, {head.get('key')})")
    print(f"  speed B/A {speed.get('ratio')} {speed.get('ci95')}")
    for table in (size["agreement"] or {}).get("tables", []):
        for col in table["columns"]:  # worst is None for text columns
            print(f"  {table['table']}.{col['column']}: {col['worst']} at {col['worst_key']}")
```

```r
rec <- jsonlite::fromJSON("pyq-runs/fixest/record.json", simplifyVector = FALSE)
or_na <- function(x) if (is.null(x)) NA else x

do.call(rbind, lapply(rec$sizes, function(s) data.frame(
  size = s$size,
  inputs_matched = or_na(s$input_check$matched),
  column = or_na(s$agreement$headline$column),
  digits = or_na(s$agreement$headline$digits),
  speed_ratio = or_na(s$speed$ratio)
)))
```
