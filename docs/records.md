# Reading a record

Each run writes a directory whose `record.json` holds everything the run measured.
pyquivalent prints a summary of the record when the run ends. `envs/` in the same directory
describes each side's environment in full, with every installed package. `raw/` holds the
measurements the record was built from, including the sides' logs and outputs.
`pyquivalent compare <directory>` rebuilds `record.json` from `raw/` alone.

## The summary

The summary below comes from
[`examples/fixest_vs_pyfixest.toml`](../examples/fixest_vs_pyfixest.toml), run on Windows
with R 4.4.3 on 16 December 2026.

```text
fixest vs pyfixest
A  R 4.4.3, 20 threads: fixest 0.14.2
B  Python 3.13.18 (CPython), 20 threads: pandas 3.1.2, pyfixest 0.70.1

                                  median time per call ± IQR
       size   differ by at most   A (R)           B (Python)       values compared
     10,000   0.000001%           16.0 ± 2.2 ms   17.5 ± 6.0 ms    4 of 4
    100,000   0.000001%           27.1 ± 9.3 ms   59.1 ± 21.6 ms   4 of 4

Most differing values
       size                      A             B            digits of agreement (at most 16)
    100,000   estimate of x2    -0.4998045    -0.4998045    ██████████████░░  14.2
    100,000   estimate of x1     0.9978195     0.9978195    ██████████████░░  14.3
     10,000   std_error of x1    0.01044046    0.01044046   ███████████████░  14.6
     10,000   estimate of x1     0.98913       0.98913      ███████████████░  14.7
     10,000   std_error of x2    0.01038897    0.01038897   ███████████████░  14.7
```

The first lines name the comparison and give each side's language, version, threads and
packages. The table has one row per size. The list below it covers all sizes.

### Differences

`differ by at most` is the largest relative difference between two numbers a and b, defined
as |a − b| / max(|a|, |b|, 10⁻⁸ s) and shown as a percentage. Here s is the root mean square
of all finite values compared of that kind, such as all estimates, from both sides. The term
10⁻⁸ s keeps values that are nearly zero, compared with the others, from showing large
differences. The percentage is rounded up to two significant digits and never shown below
0.000001%. It leaves out p-values, because two p-values close to zero can differ by a large
factor without consequence. P-values are recognised by their usual names, such as `p_value`,
`p.value`, `Pr(>|t|)` or `P>|z|`. A note gives their largest difference, with p-values below
10⁻¹⁵ counted as 10⁻¹⁵.

`0 (identical)` means that everything either side returned was compared and is equal. `0%`
means that the numbers compared are equal but something else differs or has no counterpart.
`text or p-values only` stands there when no other values could be compared. A number against
an infinity shows as `Inf`, as do two infinities of opposite sign. The formula is undefined
for these pairs, which pyquivalent counts as infinitely different. Two values that are
missing, or the same infinity, count as equal.

`Most differing values` lists the five largest differences between numbers, p-values left
out, with both values to seven significant digits. Infinite differences of one kind share a
line. The bar shows the *digits of agreement*, −log10 of the relative difference. A relative
difference of 10⁻¹⁰ gives 10 digits. Equal values count as 16 digits, the most any pair can
have. Values of equal size and opposite sign have about −0.3 digits and an infinite
difference has −Inf.

### Values without a counterpart

`values compared` counts the values that have a counterpart on the other side, out of those
returned. When one side returned more values than the other, the larger number is the total.

A value cannot be compared when it is missing on one side, when only one side returned it or
when it is a number on one side and text on the other. `! Not comparable` lists up to five
such cases with the reason. In the example below, side B returned its standard errors as
`robust_se`, a name that pyquivalent does not map to `std_error`.

```text
       size   differ by at most   values compared
!     1,000   0%                  3 of 6

! Not comparable
      1,000   std_error   only returned by A
      1,000   robust_se   only returned by B
```

A `!` in the table marks a size with such values, a failed side or input data that differed
between the sides. `not compared` replaces the percentage when no value could be compared.

### Time per call

The table gives each side's median time per call over the timed rounds. The figure after ± is
the interquartile range (IQR), the difference between the upper and the lower quartile of
these times. When both sides run the same code, the two ranges nearly always overlap.

Times are measured on fresh processes, started in pairs of one per side. After a few warm-up
calls, a pair runs rounds in which each side runs one batch of calls, in random order. The
median warm-up call sets the number of calls in a batch, so that a batch lasts at least 10
ms. A batch holds at most 10,000 calls, or fewer when the copies of the data would exceed 512
MiB. Each call receives its own copy of the data, made before the batch is timed.

By default three pairs run. Each stops once the relative speed of the two sides is settled to
about 2%, or when its share of the time is spent. Both sides together have 600 seconds per
size. Only one pair runs with `--quick`, which stops after three rounds, or when a first call
takes more than 30 seconds.

### Notes

Notes under a row report anything else that bears on it.

- P-values that differ by more than the percentage above, and text that differs.
- The largest difference between two estimates in standard errors, |a − b| / max(SE_A, SE_B),
  when an estimate differs most and agrees to fewer than four digits.
- How many values are missing or infinite on both sides.
- Input data that differed between the sides.
- Values paired in order, or the reason why values could not be matched.
- Outputs of one side that changed between repeated calls.
- Errors, warnings, a changed input and an `extract` slower than the call.
- Random draws, for a side marked `stochastic`.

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
| `alignment` | Each table's key and value columns, every renamed column and term, and the rows, columns and tables found on one side only. |
| `agreement` | The fewest digits and where they occur (`headline`), the numbers of values returned, compared and equal (`values`), everything without a counterpart (`not_comparable`) and figures for each column (`tables`). These are the fewest digits, percentiles of the digits, counts of equal, missing and infinite cells and the largest estimate difference in standard errors. |
| `speed` | Each side's time per call and `extract` time in every round, and the timing settings. |
| `sides` | Each side's status and error, load, first-call and `extract` times, whether it changed its input, its warnings and its self-agreement. |
| `outcomes` | The structural facts listed below. |
| `extracts` | The rows with the fewest digits in each column, and each side's output up to 1,000 rows or 256 KiB. |

### Outcomes

Outcomes are structural facts about a size, such as data that differed between the sides or
rows found on one side only. Each appears once. The last four in the table below are
informational.

| Outcome | Meaning |
|---|---|
| `inputs_differed` | A side did not receive exactly the source data. |
| `side_a_errored`, `side_b_errored`, `both_errored` | A side's code failed to load, raised an error or crashed. |
| `returned_unsupported_object` | A side returned something that cannot be turned into a table. |
| `timed_out` | A side ran out of time. |
| `not_run` | A side did not run at this size, for example after timing out at a smaller one. |
| `could_not_install` | A side's environment could not be built. |
| `could_not_fetch_source`, `input_too_large`, `data_invalid` | The data could not be read, was too large (over 1,000,000 rows or 100 MiB) or was malformed. |
| `output_too_large`, `output_unreadable` | An output exceeded 50 MiB, or could not be read. |
| the alignment outcomes | See the next table. |
| `values_not_comparable` | Some cells of a compared column were missing on one side only. |
| `modified_input` | A side's function changed the data it was given. |
| `extract_outweighs_call` | A side's `extract` took longer than one call. |
| `warned` | A side raised warnings during its calls. |
| `stochastic_monte_carlo` | A side is marked `stochastic`. |

The alignment outcomes say where the two outputs could not be lined up completely.

| Outcome | Meaning |
|---|---|
| `table_missing` | A table exists on one side only. |
| `declared_key_unused` | A column named in `keys` is in no table on either side. |
| `ambiguous_columns` | Two columns on one side map to the same name. Neither is compared, nor is the other side's column of that name. |
| `different_columns` | Some columns exist on one side only. |
| `empty_output`, `empty_output_a`, `empty_output_b` | A table has no rows on both sides, or on one. |
| `key_ambiguous` | A key column is among the ambiguous columns. Nothing in the table is compared. |
| `key_missing` | A table has none of the columns named in `keys`, or has one on one side only. Nothing is compared. |
| `column_types_differ` | A column holds numbers on one side and not on the other, or dates on one side and datetimes on the other. It is neither a key nor compared. |
| `no_common_keys` | There are no keys, but both sides have label columns. Nothing is compared. |
| `cannot_align` | Without keys, the row counts differ. Nothing is compared. |
| `aligned_by_position` | Rows were paired by position. |
| `ambiguous_terms` | A term rule was skipped because it would not map labels one to one. |
| `key_types_differ` | A key column holds different types on the two sides, such as text and numbers. No row can match. |
| `keys_not_unique` | Key values repeat on a side, or a numeric key matches several rows within its relative tolerance of 10⁻⁹. Nothing is compared. |
| `different_rows` | Some rows exist on one side only. |
| `no_rows_matched` | No row matched by key. Nothing is compared. |
| `order_differs` | With `order_matters`, the matched rows come in a different order. |

### Local paths

The record keeps local paths out. A package installed from a local directory or file is
recorded with only that directory's or file's name; a CSV file or environment path keeps
only its last component. URL credentials are hidden. Error messages, warnings and log tails
have the home directory, the run directory, the cache and pyquivalent's own scripts replaced
by `~`, `<out>`, `<cache>` and `<harness>`. Other paths can still appear, such as R's
install directory in an error message. So can anything in the sides' code and outputs, which
the record keeps as given.

### Reading a record in Python or R

JSON has no infinity, so an infinite difference has the text `"-inf"` as its digits. `float()`
and `as.numeric()` turn it into a number.

```python
import json
import statistics

with open("pyq-runs/fixest/record.json", encoding="utf-8") as f:
    rec = json.load(f)

for size in rec["sizes"]:
    agreement = size["agreement"] or {}
    values = agreement.get("values") or {}
    head = agreement.get("headline") or {}
    speed = size["speed"] or {}
    print(f"size {size['size']}: compared {values.get('compared')} values")
    print(f"  fewest digits {head.get('digits')} ({head.get('column')}, {head.get('key')})")
    for side in "ab":
        times = (speed.get(side) or {}).get("per_call_ns")
        print(f"  {side}: {statistics.median(times) / 1e6:.3g} ms" if times else f"  {side}: -")
    for table in agreement.get("tables", []):
        for col in table["columns"]:  # worst is None where no pair has digits
            print(f"  {table['table']}.{col['column']}: {col['worst']} at {col['worst_key']}")
```

```r
rec <- jsonlite::fromJSON("pyq-runs/fixest/record.json", simplifyVector = FALSE)
or_na <- function(x) if (is.null(x)) NA else x

do.call(rbind, lapply(rec$sizes, function(s) data.frame(
  size = s$size,
  inputs_matched = or_na(s$input_check$matched),
  column = or_na(s$agreement$headline$column),
  digits = as.numeric(or_na(s$agreement$headline$digits)),
  median_ms_a = median(as.numeric(s$speed$a$per_call_ns)) / 1e6,
  median_ms_b = median(as.numeric(s$speed$b$per_call_ns)) / 1e6
)))
```
