# pyquivalent R harness: runs one side's function behind a JSON-lines protocol.
#
# The engine launches this file with the side's own Rscript, so it is standalone: base R
# only (utils:: for package metadata), no syntax newer than R 3.6, and it never loads
# pyquivalent. This file is pure ASCII; non-ASCII text appears only as escapes.
#
# Usage:
#   Rscript harness.R run <job.R>
#   Rscript harness.R describe <out.json>
#
# job.R is one R expression: list(code_file =, data_dir =, echo_dir =, write_echo =,
# stochastic =, seed =). The protocol is the Python harness's (harness.py), with "lang": "r",
# except that the engine sends each command as one R literal, list(cmd = "call", n = 3L,
# save = "..."), since base R has no JSON parser; events are JSON.
#
# Channels. Protocol lines are written through the stdout() connection captured at
# startup, before any sink: "@@PYQ@@ " + pure-ASCII JSON (non-ASCII as \uXXXX escapes,
# surrogate pairs above the BMP), flushed per line. User code runs under
# sink(stderr(), type = "output"), so print(), cat() and writeLines() (whose stdout() is
# then the sink) land on stderr, as message() and warnings already do. Commands are read
# one line at a time from file("stdin"), opened once; CRLF is accepted, blank lines are
# skipped, and EOF exits with status 0.
#
# Limitations (base R cannot redirect file descriptors):
# - child processes (system(), system2()) and compiled code writing to C stdout reach the
#   real stdout. Their lines carry no prefix, so readers skip them, but a partial line
#   (no newline) can glue itself to the next protocol line.
# - user code that opens file("stdin") itself can consume protocol commands.
# - user code that calls quit() ends the process without an error event.
# - an unbalanced bare sink() in user code pops the harness's diversion, so that code's
#   later output reaches stdout (unprefixed, so skipped); the diversion is restored after
#   each load or call.
# - on Windows, R's stdout is in text mode, so protocol lines end in CRLF.
#
# Timing. Wall time is Sys.time() and CPU time is proc.time() (self + child), around the k
# calls only. R 4.x can return deferred ALTREP strings (as.character() on numbers formats
# lazily), so right after each call the harness walks the result (list elements, data.frame
# columns, names, row names, dimnames, factor levels) and calls anyNA() on each character
# vector. That forces the deferred work into the timed loop; on strings that already exist
# the walk costs about 0.5 ms per 1M (about 5 ms per 1M for once-deferred ones). The walker
# is warmed up at startup, so its JIT compilation is not timed. Set-up (copies, gc),
# conversion and writes are untimed.
#
# Data loading: a base data.frame with automatic row names. float64 -> double, int32 ->
# integer, bool -> logical, category -> factor with the manifest's levels in order
# (ordered when flagged), string -> character, date -> Date, datetime -> POSIXct (UTC).
# Masked cells are NA; an unmasked NaN stays NaN. An int32 column holding -2^31 (which is
# R's NA_integer_) is loaded as double so the value survives. LC_COLLATE is "C".
#
# Results become tables (the canonical rules of harness.py): a mask only if something is
# missing, masked values zeroed, NA and NaN both missing, string labels in first-appearance
# order. Automatic and integer-like row names are positional and dropped; other row names
# become the key column "rownames". A named vector gives "name" + "value"; a matrix gives
# row-major "row", "col" (1-based int32, or strings from dimnames) and "value". A matrix
# with a class (Date, POSIXct, difftime, ...) is unsupported rather than unclassed; only
# "table", "AsIs" and "noquote" count as plain.

# eval(quote(...)) rather than local(): no unevaluated promise holds the program, and the
# harness functions live in an environment whose parent is baseenv(), so user code that
# assigns into globalenv() cannot shadow what the harness calls.
eval(quote({

PREFIX <- "@@PYQ@@ "
FORMAT <- "pyq-frame"
LOAD_ERROR_EXIT <- 3L
MAX_VARIANTS <- 3L
# Warnings a side raised during its calls: the distinct texts, at most MAX_WARNINGS per
# process, each cut to WARNING_CHARS (the same limits as pyquivalent.worker).
MAX_WARNINGS <- 20L
WARNING_CHARS <- 500L
HINT_EXTRACT <- ", or define extract(result) to make one"
HINT <- paste0("return a table (a data.frame or named vector, or a named list of these, e.g. ",
               "list(estimate = coef(model)))", HINT_EXTRACT)
SUPPORTED <- "numbers, booleans, strings, categories, dates or datetimes"
INT32_MIN <- -2147483648
INT32_MAX <- 2147483647
PLAIN_CLASSES <- c("AsIs", "table", "noquote", "numeric", "integer", "character", "logical")
USAGE <- paste(
  "usage: Rscript harness.R run <job.R>",
  "       Rscript harness.R describe <out.json>",
  "", sep = "\n")


# ---------------------------------------------------------------- conditions

unsupported <- function(msg) {
  stop(structure(class = c("pyq_unsupported", "error", "condition"),
                 list(message = msg, call = NULL)))
}

fail <- function(...) stop(paste0(...), call. = FALSE)

is_string <- function(x) is.character(x) && length(x) == 1L && !is.na(x)


deparse_one <- function(call) {
  text <- paste(deparse(call, width.cutoff = 500L, nlines = 1L), collapse = " ")
  if (nchar(text) > 200L) text <- paste0(substr(text, 1L, 197L), "...")
  text
}

is_call_to <- function(cl, name) {
  is.call(cl) && is.name(cl[[1L]]) && identical(as.character(cl[[1L]]), name)
}

is_user_eval <- function(cl) {
  if (!is.call(cl)) return(FALSE)
  attributes(cl) <- NULL  # a srcref must not defeat the comparison
  identical(cl, quote(eval(user_expr, user_env)))
}

# The harness's own frames that call user code; tracebacks start after the last one.
is_entry_frame <- function(cl) is_call_to(cl, "thunk") || is_user_eval(cl)

condition_text <- function(e) {
  call <- conditionCall(e)
  if (is_user_eval(call)) call <- NULL
  if (is.null(call)) paste0("Error: ", conditionMessage(e))
  else paste0("Error in ", deparse_one(call), ": ", conditionMessage(e))
}

format_traceback <- function(calls) {
  n <- length(calls)
  entries <- which(vapply(calls, is_entry_frame, NA))
  from <- if (length(entries)) max(entries) + 1L else 1L
  ends <- which(vapply(calls, is_call_to, NA, name = ".handleSimpleError"))
  ends <- ends[ends >= from]
  to <- if (length(ends)) min(ends) - 1L else n - 1L  # drop the handler's own frame
  if (to < from) return(character(0))
  vapply(calls[from:to], function(cl) {
    text <- deparse_one(cl)
    sr <- attr(cl, "srcref")
    if (!is.null(sr)) {
      file <- attr(sr, "srcfile")
      name <- if (is.environment(file) && !is.null(file$filename)) basename(file$filename) else ""
      text <- paste0(text, " at ", name, "#", sr[1L])
    }
    paste0("  ", text)
  }, "")
}

# Runs thunk(); an error becomes a "pyq_failure" holding the condition and a traceback
# of the frames below thunk(), most recent last, ending with the error line.
guarded <- function(thunk) {
  calls <- character(0)
  tryCatch(
    withCallingHandlers(thunk(), error = function(e) {
      calls <<- tryCatch(format_traceback(sys.calls()), error = function(e2) character(0))
    }),
    error = function(e) {
      tb <- paste(c("Calls (most recent last):", calls, condition_text(e)), collapse = "\n")
      structure(list(condition = e, traceback = tb), class = "pyq_failure")
    })
}

error_event <- function(phase, kind, failure) {
  event <- list(event = "error", phase = phase)
  if (!is.null(kind)) event$kind <- kind
  event$message <- condition_text(failure$condition)
  event$traceback <- failure$traceback
  event
}

message_event <- function(phase, kind, message, traceback = NULL) {
  event <- list(event = "error", phase = phase, kind = kind, message = message)
  event["traceback"] <- list(traceback)
  event
}

protocol_error <- function(message) {
  list(event = "error", phase = "protocol", message = message, traceback = NULL)
}

# Runs expr with R-level output on stderr; restores the sink stack afterwards.
with_diverted <- function(expr) {
  depth <- sink.number()
  sink(stderr(), type = "output")
  on.exit(while (sink.number() > depth) sink(type = "output"))
  expr
}


# ---------------------------------------------------------------- JSON writing

json_array <- function(x) {
  if (is.null(x)) x <- list()
  class(x) <- "json_array"
  x
}

safe_utf8 <- function(s) {
  t <- tryCatch(iconv(s, "UTF-8", "UTF-8", sub = "byte"), error = function(e) NA_character_)
  if (is.na(t) || !validUTF8(t)) {
    b <- charToRaw(s)
    b[b >= as.raw(0x80)] <- as.raw(0x3f)
    t <- rawToChar(b)
  }
  t
}

json_escape_one <- function(s) {
  cp <- utf8ToInt(s)
  out <- character(length(cp))
  plain <- cp >= 32L & cp <= 126L & cp != 34L & cp != 92L
  if (any(plain)) out[plain] <- intToUtf8(cp[plain], multiple = TRUE)
  short <- c("34" = "\\\"", "92" = "\\\\", "8" = "\\b", "12" = "\\f", "10" = "\\n",
             "13" = "\\r", "9" = "\\t")
  key <- as.character(cp)
  named <- !plain & key %in% names(short)
  out[named] <- short[key[named]]
  bmp <- !plain & !named & cp < 65536L
  out[bmp] <- sprintf("\\u%04x", cp[bmp])
  astral <- cp >= 65536L
  if (any(astral)) {
    v <- cp[astral] - 65536L
    out[astral] <- sprintf("\\u%04x\\u%04x", 55296L + v %/% 1024L, 56320L + v %% 1024L)
  }
  paste(out, collapse = "")
}

# Escapes for a JSON string body; the result is pure ASCII.
json_escape <- function(x) {
  x <- as.character(x)
  live <- !is.na(x)
  x <- tryCatch(enc2utf8(x), error = function(e) x)
  invalid <- live & !validUTF8(x)
  if (any(invalid)) x[invalid] <- vapply(x[invalid], safe_utf8, "", USE.NAMES = FALSE)
  hard <- live & grepl("[^\\x20\\x21\\x23-\\x5b\\x5d-\\x7e]", x, perl = TRUE, useBytes = TRUE)
  if (any(hard)) x[hard] <- vapply(x[hard], json_escape_one, "", USE.NAMES = FALSE)
  x
}

json_atoms <- function(x) {
  if (!length(x)) return(character(0))  # paste0() would recycle an empty vector to ""
  if (is.factor(x)) x <- as.character(x)
  if (is.logical(x)) {
    out <- ifelse(x, "true", "false")
  } else if (is.integer(x)) {
    out <- as.character(x)
  } else if (is.double(x)) {
    out <- sprintf("%.17g", x)
  } else if (is.character(x)) {
    out <- paste0("\"", json_escape(x), "\"")
  } else {
    stop("cannot encode an object of type '", typeof(x), "' as JSON")
  }
  out[is.na(x) | (is.double(x) & !is.finite(x))] <- "null"
  out
}

to_json <- function(x) {
  if (is.null(x)) return("null")
  if (inherits(x, "json_array")) {
    x <- unclass(x)
    items <- if (is.list(x)) vapply(x, to_json, "", USE.NAMES = FALSE) else json_atoms(x)
    return(paste0("[", paste(items, collapse = ","), "]"))
  }
  if (is.list(x)) {
    keys <- names(x)
    if (is.null(keys)) {
      return(paste0("[", paste(vapply(x, to_json, ""), collapse = ","), "]"))
    }
    if (!length(x)) return("{}")
    parts <- vapply(x, to_json, "", USE.NAMES = FALSE)
    return(paste0("{", paste0("\"", json_escape(keys), "\":", parts, collapse = ","), "}"))
  }
  atoms <- json_atoms(x)
  if (length(atoms) == 1L) atoms else paste0("[", paste(atoms, collapse = ","), "]")
}

write_text <- function(text, path) writeBin(charToRaw(enc2utf8(text)), path)


# ---------------------------------------------------------------- commands

# One command line: a single call list(...) whose arguments are constants (no calls), as
# frame.r_literal writes it. Only the engine writes stdin, as it writes job.R.
read_command <- function(line) {
  e <- parse(text = line, keep.source = FALSE)
  if (length(e) != 1L || !is_call_to(e[[1L]], "list")) stop("a command is one list(...) call")
  args <- as.list(e[[1L]])[-1L]
  if (any(vapply(args, function(a) is.call(a) || is.name(a), logical(1L)))) {
    stop("command arguments must be constants")
  }
  eval(e[[1L]], baseenv())
}


# ---------------------------------------------------------------- pyq-frame reading

eval_file <- function(path) {
  if (!file.exists(path)) fail("cannot read ", path, ": no such file")
  exprs <- parse(file = path, keep.source = FALSE, encoding = "UTF-8")
  if (length(exprs) != 1L) fail(path, " must hold exactly one R expression")
  eval(exprs[[1L]], baseenv())
}

safe_file <- function(dir, name) {
  if (!is_string(name) || name %in% c("", ".", "..") || grepl("[/\\\\]", name)) {
    fail("invalid file name in manifest: ", paste(format(name), collapse = " "))
  }
  file.path(dir, name)
}

check_size <- function(path, expected) {
  size <- file.size(path)
  if (is.na(size)) fail("cannot read ", path)
  if (size != expected) {
    fail(sprintf("%s: expected %.0f bytes, found %.0f", path, expected, size))
  }
}

read_column <- function(col, dir, n) {
  name <- col[["name"]]
  type <- col[["type"]]
  if (!is_string(name) || !is_string(type)) fail("malformed column entry in ", dir)
  mask <- NULL
  if (!is.null(col[["mask"]])) {
    path <- safe_file(dir, col[["mask"]])
    check_size(path, n)
    mask <- readBin(path, "raw", n = n) != as.raw(0L)
  }
  masked <- if (is.null(mask)) logical(n) else mask
  path <- safe_file(dir, col[["file"]])
  if (type %in% c("float64", "datetime")) {
    check_size(path, n * 8)
    v <- readBin(path, "double", n = n, size = 8L, endian = "little")
    v[masked] <- NA_real_
    if (type == "datetime") v <- structure(v, class = c("POSIXct", "POSIXt"), tzone = "UTC")
    return(v)
  }
  if (type == "bool") {
    check_size(path, n)
    v <- as.logical(as.integer(readBin(path, "raw", n = n)))
    v[masked] <- NA
    return(v)
  }
  if (!(type %in% c("int32", "category", "string", "date"))) {
    fail(sprintf("column '%s' has unknown type '%s'", name, type))
  }
  check_size(path, n * 4)
  v <- readBin(path, "integer", n = n, size = 4L, endian = "little")
  int_min <- is.na(v) & !masked  # the bit pattern of -2^31 is R's NA_integer_
  if (type %in% c("category", "string")) {
    labels <- col[["labels"]]
    if (is.null(labels)) labels <- character(0)
    if (!is.character(labels)) fail(sprintf("column '%s': labels must be strings", name))
    if (any(int_min) || any(!masked & !is.na(v) & (v < 0L | v >= length(labels)))) {
      fail(sprintf("column '%s': code out of range", name))
    }
    v[masked] <- NA_integer_
    if (type == "string") return(labels[v + 1L])
    cls <- if (isTRUE(col[["ordered"]])) c("ordered", "factor") else "factor"
    return(structure(v + 1L, levels = labels, class = cls))
  }
  if (any(int_min)) {
    v <- as.double(v)
    v[int_min] <- INT32_MIN
  }
  v[masked] <- NA
  if (type == "date") return(structure(as.double(v), class = "Date"))
  v
}

read_frame <- function(dir) {
  m <- eval_file(file.path(dir, "manifest.R"))
  if (!is.list(m) || !identical(m[["format"]], FORMAT) || !identical(as.numeric(m[["version"]]), 1)) {
    fail(dir, " is not a pyq-frame version 1")
  }
  n <- m[["nrows"]]
  if (!is.numeric(n) || length(n) != 1L || is.na(n) || n < 0 || n != round(n)) {
    fail("malformed manifest in ", dir)
  }
  n <- as.integer(n)
  cols <- m[["columns"]]
  if (!is.list(cols)) fail("malformed manifest in ", dir)
  data <- lapply(cols, read_column, dir = dir, n = n)
  names(data) <- vapply(cols, function(col) enc2utf8(col[["name"]]), "")
  attr(data, "row.names") <- .set_row_names(n)
  class(data) <- "data.frame"
  list(name = m[["name"]], data = data)
}


# ---------------------------------------------------------------- conversion to tables

# A canonical column: a mask only if something is missing, masked values zeroed.
make_col <- function(name, type, values, mask = NULL, labels = NULL, ordered = FALSE) {
  attributes(values) <- NULL
  if (!is.null(mask)) {
    if (any(mask)) {
      values[mask] <- if (is.double(values)) 0 else 0L
    } else {
      mask <- NULL
    }
  }
  list(name = name, type = type, values = values, mask = mask, labels = labels,
       ordered = isTRUE(ordered))
}

col_name <- function(x) {
  x <- as.character(x)
  x[is.na(x)] <- "NA"
  enc2utf8(x)
}

unsupported_column <- function(name, what) {
  unsupported(sprintf("column '%s' has unsupported type '%s'; supported: %s",
                      name, what, SUPPORTED))
}

float_col <- function(name, v) {
  v <- as.double(v)
  make_col(name, "float64", v, is.na(v))  # NA and NaN are both missing
}

int_col <- function(name, v) make_col(name, "int32", as.integer(v), is.na(v))

bool_col <- function(name, v) make_col(name, "bool", as.integer(v), is.na(v))

string_col <- function(name, v) {
  v <- enc2utf8(as.character(v))
  mask <- is.na(v)
  labels <- unique(v[!mask])  # first-appearance order
  make_col(name, "string", match(v, labels) - 1L, mask, labels)
}

category_col <- function(name, f) {
  codes <- as.integer(unclass(f)) - 1L
  labels <- levels(f)
  if (is.null(labels)) labels <- character(0)
  labels[is.na(labels)] <- "NA"
  make_col(name, "category", codes, is.na(codes), enc2utf8(labels), is.ordered(f))
}

date_col <- function(name, d) {
  days <- floor(as.double(unclass(d)))
  mask <- !is.finite(days)
  live <- days[!mask]
  if (length(live) && (min(live) < INT32_MIN || max(live) > INT32_MAX)) {
    unsupported(sprintf("column '%s' holds dates outside the supported range", name))
  }
  days[mask] <- 0
  # -2^31 becomes NA_integer_, whose bits are exactly -2^31 when written
  make_col(name, "date", suppressWarnings(as.integer(days)), mask)
}

datetime_col <- function(name, t) {
  secs <- as.double(unclass(t))
  make_col(name, "datetime", secs, !is.finite(secs))
}

vector_column <- function(name, v) {
  if (is.factor(v)) return(category_col(name, v))
  if (inherits(v, "Date")) return(date_col(name, v))
  if (inherits(v, "POSIXct")) return(datetime_col(name, v))
  if (inherits(v, "POSIXlt")) return(datetime_col(name, as.POSIXct(v)))
  if (!is.null(dim(v))) unsupported_column(name, class(v)[1L])
  cls <- oldClass(v)
  if (!is.null(cls) && !all(cls %in% PLAIN_CLASSES)) unsupported_column(name, cls[1L])
  switch(typeof(v),
         double = float_col(name, v),
         integer = int_col(name, v),
         logical = bool_col(name, v),
         character = string_col(name, v),
         unsupported_column(name, typeof(v)))
}

frame_columns <- function(x) {
  x <- as.data.frame(x)  # tibble, data.table and other subclasses -> data.frame
  out <- list()
  rn <- attr(x, "row.names")
  if (is.character(rn) && !all(grepl("^[0-9]+$", rn))) {
    out[[1L]] <- string_col("rownames", rn)  # automatic or integer-like names are positional
  }
  nm <- col_name(names(x))
  for (j in seq_along(x)) out[[length(out) + 1L]] <- vector_column(nm[j], x[[j]])
  out
}

# "returned <what>", or for an element of a returned list, which element it was.
returned <- function(what, element = NULL) {
  if (is.null(element)) paste0("returned ", what)
  else sprintf("returned a list whose element '%s' is %s", element, what)
}

matrix_columns <- function(m, element = NULL) {
  cls <- setdiff(oldClass(m), c("matrix", "array", PLAIN_CLASSES))
  if (length(cls)) {  # unclass() would silently turn Date, POSIXct or difftime into numbers
    unsupported(paste0(returned(sprintf("a matrix of class '%s'", cls[1L]), element),
                       "; convert it to a data.frame or a plain matrix, or ", HINT))
  }
  nr <- nrow(m)
  nc <- ncol(m)
  dn <- dimnames(m)
  rows <- rep(seq_len(nr), each = nc)  # row-major, like numpy
  cols <- rep(seq_len(nc), times = nr)
  key <- function(name, labels, pos) {
    if (is.null(labels)) int_col(name, pos) else string_col(name, labels[pos])
  }
  flat <- as.vector(t(unclass(m)))
  value <- if (typeof(flat) %in% c("logical", "integer", "double")) {
    float_col("value", flat)
  } else {
    vector_column("value", flat)
  }
  list(key("row", dn[[1L]], rows), key("col", dn[[2L]], cols), value)
}

atomic_columns <- function(x) {
  nm <- names(x)
  names(x) <- NULL
  if (!is.null(dim(x))) dim(x) <- NULL
  value <- vector_column("value", x)
  if (is.null(nm)) list(value) else list(string_col("name", nm), value)
}

# One returned item -> list of columns, or NULL if it is not table-like. `element` names
# the list element being converted, for messages.
to_columns <- function(x, element = NULL) {
  if (is.data.frame(x)) return(frame_columns(x))
  if (inherits(x, "POSIXlt")) x <- as.POSIXct(x)
  if (!is.null(x) && is.atomic(x)) {
    d <- dim(x)
    if (length(d) == 2L) return(matrix_columns(x, element))
    if (length(d) > 2L) {
      unsupported(paste0(returned(sprintf("a %d-dimensional array", length(d)), element),
                         "; ", HINT))
    }
    return(atomic_columns(x))
  }
  NULL
}

make_table <- function(name, columns) {
  nrows <- if (length(columns)) length(columns[[1L]]$values) else 0L
  names_seen <- vapply(columns, function(col) col$name, "")
  dup <- names_seen[duplicated(names_seen)]
  if (length(dup)) {
    unsupported(sprintf(paste0("table '%s' has more than one column named '%s'; column ",
                               "names, row names included, must be unique"), name, dup[1L]))
  }
  list(name = name, nrows = as.integer(nrows), columns = columns)
}

class_of <- function(x) class(x)[1L]

# The function's return value -> list of tables (a named list gives one table per element).
convert_result <- function(x) {
  if (is.list(x) && !is.object(x)) {
    if (!length(x)) unsupported(paste0("returned an empty list; ", HINT))
    nm <- names(x)
    if (is.null(nm) || anyNA(nm) || !all(nzchar(nm))) {
      unsupported(paste0("returned an object of class 'list' without a name for every ",
                         "element; name the elements to return one table each, or ", HINT))
    }
    tables <- vector("list", length(x))
    seen <- character(0)
    for (i in seq_along(x)) {
      name <- col_name(nm[i])
      if (name %in% seen) {
        unsupported(sprintf("returned more than one table named '%s'; table names must be unique",
                            name))
      }
      seen <- c(seen, name)
      cols <- to_columns(x[[i]], name)
      if (is.null(cols)) {
        unsupported(paste0(returned(sprintf("an object of class '%s'", class_of(x[[i]])), name),
                           "; ", HINT))
      }
      tables[[i]] <- make_table(name, cols)
    }
    return(tables)
  }
  cols <- to_columns(x)
  if (is.null(cols)) {
    unsupported(sprintf("returned an object of class '%s'; %s", class_of(x), HINT))
  }
  list(make_table("result", cols))
}


# ---------------------------------------------------------------- pyq-frame writing

ensure_dir <- function(dir) {
  if (!dir.exists(dir)) dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(dir)) fail("cannot create directory ", dir)
}

write_values <- function(col, path) {
  v <- col$values
  if (col$type %in% c("float64", "datetime")) {
    writeBin(as.double(v), path, size = 8L, endian = "little")
  } else if (col$type == "bool") {
    writeBin(as.raw(v), path)
  } else {
    writeBin(as.integer(v), path, size = 4L, endian = "little")
  }
}

# Writes the column files first and manifest.json last (the engine reads JSON only).
write_frame <- function(table, dir) {
  ensure_dir(dir)
  entries <- vector("list", length(table$columns))
  for (i in seq_along(table$columns)) {
    col <- table$columns[[i]]
    file <- sprintf("c%d.bin", i - 1L)
    write_values(col, file.path(dir, file))
    mask_file <- NULL
    if (!is.null(col$mask)) {
      mask_file <- sprintf("c%d.na", i - 1L)
      writeBin(as.raw(col$mask), file.path(dir, mask_file))
    }
    entries[[i]] <- list(name = col$name, type = col$type, file = file, mask = mask_file,
                         labels = if (is.null(col$labels)) NULL else json_array(col$labels),
                         ordered = isTRUE(col$ordered))
  }
  manifest <- list(format = FORMAT, version = 1L, name = table$name, nrows = table$nrows,
                   columns = json_array(entries))
  write_text(to_json(manifest), file.path(dir, "manifest.json"))
}

write_tables <- function(tables, dir) {
  ensure_dir(dir)
  for (i in seq_along(tables)) write_frame(tables[[i]], file.path(dir, sprintf("t%d", i - 1L)))
  table_names <- vapply(tables, function(t) t$name, "")
  write_text(to_json(list(tables = json_array(table_names))), file.path(dir, "outputs.json"))
}


# ---------------------------------------------------------------- run: the session

cpu_seconds <- function(p) sum(as.double(p)[c(1L, 2L, 4L, 5L)], na.rm = TRUE)  # self + child

# Forces deferred (ALTREP) strings in a result, inside the timed loop: anyNA() on every
# character vector reachable as a list element (two levels: a named list of data.frames),
# a data.frame column, names, row names, dimnames or factor levels. attr() and
# .row_names_info(x, 0L) read attributes without method dispatch or expansion, and other
# objects (models, environments) are not walked: they are rejected later anyway.
force_strings <- function(x, depth = 0L) {
  if (!is.atomic(x) && !is.list(x)) return(invisible(NULL))
  if (is.character(x)) anyNA(x)
  nm <- attr(x, "names")
  if (is.character(nm)) anyNA(nm)
  lv <- attr(x, "levels")
  if (is.character(lv)) anyNA(lv)
  if (is.data.frame(x)) {
    rn <- .row_names_info(x, 0L)
    if (is.character(rn)) anyNA(rn)
  } else {
    dn <- attr(x, "dimnames")
    if (is.list(dn)) for (d in dn) if (is.character(d)) anyNA(d)
  }
  if (depth < 2L && is.list(x) && (!is.object(x) || is.data.frame(x))) {
    for (item in x) force_strings(item, depth + 1L)
  }
  invisible(NULL)
}

wall_clock <- function() as.double(Sys.time())

cpu_clock <- function() cpu_seconds(proc.time())

elapsed_ns <- function(t0, t1) round((as.double(t1) - as.double(t0)) * 1e9)

# Minimum positive delta between consecutive reads (keeps reading until one tick, cap 2 s).
resolution_ns <- function(clock, reads = 1000L, limit = 2) {
  best <- 0
  prev <- clock()
  count <- 0L
  start <- wall_clock()
  repeat {
    cur <- clock()
    delta <- cur - prev
    if (delta > 0 && (best == 0 || delta < best)) best <- delta
    prev <- cur
    count <- count + 1L
    if (count >= reads && (best > 0 || wall_clock() - start > limit)) break
  }
  round(best * 1e9)
}

abs_path <- function(p) {
  if (grepl("^([/\\\\~]|[A-Za-z]:[/\\\\])", p)) path.expand(p) else file.path(getwd(), p)
}


# Reads the code as raw bytes and lets parse(encoding = "UTF-8") mark the string literals,
# as parse(file =, encoding = "UTF-8") does. readLines(encoding = "UTF-8") followed by
# parse(text =) would translate to the native encoding first, which mangles non-ASCII
# literals on R < 4.2 on Windows (CP1252).
load_code <- function(path) {
  lines <- readLines(path, warn = FALSE)
  if (length(lines)) lines[1L] <- sub("^\xef\xbb\xbf", "", lines[1L], useBytes = TRUE)  # BOM
  exprs <- tryCatch(
    parse(text = lines, keep.source = TRUE, srcfile = srcfilecopy(path, lines),
          encoding = "UTF-8"),
    error = function(e) fail(conditionMessage(e)))
  user_env <- new.env(parent = globalenv())
  value <- NULL
  for (user_expr in exprs) value <- eval(user_expr, user_env)
  if (!is.function(value)) {
    fail("the code's last expression must be a function taking one argument, data; ",
         "it is an object of class '", class_of(value), "'")
  }
  # extract(result), if the code itself defines one, turns what the function returned into
  # tables, after the timed calls and timed on its own. An attached package's extract()
  # (tidyr, magrittr) is not found, and one a package exports, assigned to the name
  # (extract <- magrittr::extract), is not the code's own: neither counts, as in Python.
  ex <- get0("extract", envir = user_env, inherits = FALSE)
  if (is.function(ex) && identical(value, ex, ignore.srcref = FALSE)) {
    fail("the code's last expression is extract(); define extract() before the function to ",
         "time, which must come last")
  }
  own <- is.function(ex) && !is.primitive(ex) && !isNamespace(topenv(environment(ex)))
  if (is.function(ex) && !own) {
    message("pyquivalent: extract is a package's function, or made by one, so it is not ",
            "used; wrap it to use it: extract <- function(result) f(result)")
  }
  list(fn = value, extract = if (own) ex else NULL)
}

start_session <- function(job_path) {
  wall_res <- resolution_ns(wall_clock)
  cpu_res <- resolution_ns(cpu_clock)
  job <- eval_file(job_path)  # written by the engine
  s <- new.env(parent = emptyenv())
  s$stochastic <- job[["stochastic"]]
  s$seed <- job[["seed"]]
  echo_dir <- abs_path(job[["echo_dir"]])
  s$variant_root <- dirname(echo_dir)
  s$first <- NULL
  s$variants <- 0L
  s$input_checked <- FALSE
  s$warnings_seen <- character(0)
  s$warnings_new <- character(0)
  s$warnings_capped <- FALSE

  t0 <- Sys.time()
  frame <- read_frame(job[["data_dir"]])
  data_load_ns <- elapsed_ns(t0, Sys.time())
  s$master <- frame$data

  if (!identical(job[["write_echo"]], FALSE)) {  # only a side's first process writes it
    echo <- convert_result(s$master)[[1L]]
    echo$name <- frame$name
    write_frame(echo, echo_dir)
    rm(echo)
  }
  rm(frame)

  t0 <- Sys.time()
  code <- load_code(job[["code_file"]])
  s$fn <- code$fn
  s$extract <- code$extract
  code_load_ns <- elapsed_ns(t0, Sys.time())
  # R's JIT compiles force_strings() on its first use (about 15 ms), which must not land
  # inside the first timed call.
  warm <- list(t = data.frame(x = "a", f = factor("b"), row.names = "r"),
               m = matrix(1, dimnames = list("a", "b")))
  for (i in 1:2) force_strings(warm)
  s$ready <- list(
    event = "ready",
    lang = "r",
    lang_version = paste(R.version$major, R.version$minor, sep = "."),
    timer_resolution_ns = list(wall = wall_res, cpu = cpu_res),
    data_load_ns = data_load_ns,
    code_load_ns = code_load_ns)
  s
}

# TRUE if the copy the function received no longer converts like the master copy.
input_modified <- function(s, copy) {
  if (identical(copy, s$master, num.eq = FALSE)) return(FALSE)
  got <- tryCatch(convert_result(copy)[[1L]]$columns, error = function(e) NULL)
  if (is.null(got)) return(TRUE)
  !identical(got, convert_result(s$master)[[1L]]$columns, num.eq = FALSE)
}

# Notes a warning raised during a call or extract(): its text once per process, cut to
# WARNING_CHARS, at most MAX_WARNINGS texts. R still prints it (options(warn = 1)); a
# warning the side's code muffles (suppressWarnings) never reaches this handler.
note_warning <- function(s, w) {
  note <- function() {
    text <- trimws(gsub("[[:space:]]+", " ", paste(conditionMessage(w), collapse = " ")))
    if (!nzchar(text)) return(invisible(NULL))
    if (nchar(text) > WARNING_CHARS) {
      text <- paste0(substr(text, 1L, WARNING_CHARS - 3L), "...")
    }
    if (text %in% s$warnings_seen) return(invisible(NULL))
    if (length(s$warnings_seen) >= MAX_WARNINGS) {
      s$warnings_capped <- TRUE
      return(invisible(NULL))
    }
    s$warnings_seen <- c(s$warnings_seen, text)
    s$warnings_new <- c(s$warnings_new, text)
  }
  tryCatch(note(), error = function(e) NULL)  # noting must never change what the code does
  invisible(NULL)
}

noting_warnings <- function(s, thunk) {
  function() withCallingHandlers(thunk(), warning = function(w) note_warning(s, w))
}

take_warnings <- function(s) {
  new <- s$warnings_new
  s$warnings_new <- character(0)
  new
}

session_call <- function(s, cmd) {
  n <- cmd[["n"]]
  if (!is.numeric(n) || length(n) != 1L || is.na(n) || n != round(n) || n < 1 ||
      n > INT32_MAX) {
    return(protocol_error("'n' must be a positive integer"))
  }
  n <- as.integer(n)
  save <- if ("save" %in% names(cmd)) cmd[["save"]] else ""
  if (!is_string(save)) return(protocol_error("'save' must be a string"))

  master <- s$master
  # The name `copies` is relied on by tests/test_harness_r.py::test_r_modified_input_detected,
  # which replaces this binding from user code to simulate a by-reference modification.
  copies <- vector("list", n)
  for (i in seq_len(n)) copies[[i]] <- unserialize(serialize(master, NULL))
  rm(master)
  invisible(gc(full = TRUE))  # before every sample, on both sides
  fn <- s$fn
  seed <- s$seed
  thunk <- if (s$stochastic) {
    function() {
      w0 <- Sys.time()
      c0 <- proc.time()
      for (data in copies) {
        set.seed(seed)
        result <- fn(data)
        force_strings(result)  # deferred ALTREP strings are built inside the timing
      }
      c1 <- proc.time()
      w1 <- Sys.time()
      list(result = result, wall = elapsed_ns(w0, w1),
           cpu = round((cpu_seconds(c1) - cpu_seconds(c0)) * 1e9))
    }
  } else {
    function() {
      w0 <- Sys.time()
      c0 <- proc.time()
      for (data in copies) {
        result <- fn(data)
        force_strings(result)  # deferred ALTREP strings are built inside the timing
      }
      c1 <- proc.time()
      w1 <- Sys.time()
      list(result = result, wall = elapsed_ns(w0, w1),
           cpu = round((cpu_seconds(c1) - cpu_seconds(c0)) * 1e9))
    }
  }
  timed <- with_diverted(guarded(noting_warnings(s, thunk)))
  if (inherits(timed, "pyq_failure")) return(error_event("call", "exception", timed))

  modified <- NULL  # checked before extract runs: what extract does is not the call's
  if (!s$input_checked) {
    s$input_checked <- TRUE
    modified <- input_modified(s, copies[[1L]])
  }
  extract_ns <- NULL
  phase <- "call"
  prefix <- ""
  if (!is.null(s$extract)) {
    phase <- "extract"
    prefix <- "extract(result) "
    extract <- s$extract  # these names make an error read "Error in extract(result)"
    result <- timed$result
    extracted <- with_diverted(guarded(noting_warnings(s, function() {
      w0 <- Sys.time()
      out <- extract(result)
      force_strings(out)
      list(result = out, wall = elapsed_ns(w0, Sys.time()))
    })))
    rm(result)
    if (inherits(extracted, "pyq_failure")) return(error_event("extract", "exception", extracted))
    timed$result <- extracted$result
    extract_ns <- extracted$wall
    rm(extracted)
  }
  tables <- with_diverted(guarded(function() convert_result(timed$result)))
  if (inherits(tables, "pyq_failure")) {
    cond <- tables$condition
    if (inherits(cond, "pyq_unsupported")) {
      msg <- conditionMessage(cond)
      if (nzchar(prefix)) msg <- sub(HINT_EXTRACT, "", msg, fixed = TRUE)
      return(message_event(phase, "unsupported", paste0(prefix, msg)))
    }
    return(message_event(phase, "unsupported",
                         paste0(prefix, "could not convert the returned value: ",
                                condition_text(cond)),
                         tables$traceback))
  }
  timed$result <- NULL

  if (is.null(s$first)) s$first <- tables
  same <- identical(tables, s$first, num.eq = FALSE)
  if (nzchar(save)) write_tables(tables, save)
  variant_dir <- NULL
  if (!same && s$variants < MAX_VARIANTS) {
    target <- file.path(s$variant_root, sprintf("variant_%d", s$variants + 1L))
    write_tables(tables, target)
    s$variants <- s$variants + 1L  # counted only once the write has succeeded
    variant_dir <- target
  }
  list(event = "result", n = n, wall_ns = timed$wall, cpu_ns = timed$cpu,
       extract_ns = extract_ns, same_as_first = same, variant_dir = variant_dir,
       modified_input = modified, warnings = json_array(take_warnings(s)),
       warnings_capped = s$warnings_capped)
}

cmd_run <- function(job_path) {
  proto <- stdout()  # captured before any sink: the real stdout, kept for protocol lines
  emit <- function(event) {
    cat(PREFIX, to_json(event), "\n", file = proto, sep = "")
    flush(proto)
  }
  input <- file("stdin")
  open(input, "r")
  Sys.setlocale("LC_COLLATE", "C")
  options(warn = 1L)  # warnings go to stderr as they happen

  session <- with_diverted(guarded(function() start_session(job_path)))
  if (inherits(session, "pyq_failure")) {
    emit(error_event("load", NULL, session))
    return(LOAD_ERROR_EXIT)
  }
  emit(session$ready)

  repeat {
    line <- readLines(input, n = 1L, encoding = "UTF-8", warn = FALSE)
    if (!length(line)) return(0L)  # the engine closed stdin
    line <- trimws(line)
    if (!nzchar(line)) next
    cmd <- tryCatch(read_command(line), error = function(e) e)
    if (inherits(cmd, "error")) {
      emit(protocol_error(paste0("command is not an R list literal: ", conditionMessage(cmd))))
      next
    }
    name <- if (is.list(cmd) && !is.null(names(cmd))) cmd[["cmd"]] else NULL
    if (is_string(name) && name == "exit") {
      emit(list(event = "bye"))
      return(0L)
    }
    if (is_string(name) && name == "call") {
      event <- guarded(function() session_call(session, cmd))
      if (inherits(event, "pyq_failure")) event <- error_event("call", "harness", event)
      emit(event)
      next
    }
    shown <- if (is_string(name)) paste0("'", name, "'") else to_json(name)
    emit(protocol_error(paste0("unknown command ", shown)))
  }
}


# ---------------------------------------------------------------- describe

or_null <- function(expr) tryCatch(expr, error = function(e) NULL)

# Every package on .libPaths(), with the index of its library (1 is searched first).
packages_info <- function() {
  libs <- .libPaths()
  out <- list()
  for (k in seq_along(libs)) {
    ip <- utils::installed.packages(lib.loc = libs[k], noCache = TRUE,
                                    fields = c("RemoteSha", "RemoteUrl", "RemoteType",
                                               "Repository"))
    field <- function(i, key) if (key %in% colnames(ip)) unname(ip[i, key]) else NA_character_
    for (i in seq_len(nrow(ip))) {
      out[[length(out) + 1L]] <- list(
        name = field(i, "Package"), version = field(i, "Version"),
        repository = field(i, "Repository"), remote_sha = field(i, "RemoteSha"),
        remote_url = field(i, "RemoteUrl"), remote_type = field(i, "RemoteType"),
        library = k)
    }
  }
  out
}

nonempty <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)

# The BLAS or LAPACK library in use, never "": sessionInfo() names an external library;
# when it gives "" (R's own Rblas/Rlapack, as on Windows) and extSoftVersion() and
# La_library() name no external one either, R's internal reference library is in use;
# otherwise it is unknown.
linear_algebra <- function(named, external, internal) {
  if (nonempty(named)) return(named)
  if (!any(vapply(external, nonempty, logical(1L)))) return(internal)
  "unknown"
}

cmd_describe <- function(out_path) {
  Sys.setlocale("LC_COLLATE", "C")  # as in run, so the recorded locale is the one used
  info <- or_null(utils::sessionInfo())
  ext <- or_null(extSoftVersion())
  la_library <- if (exists("La_library", baseenv())) or_null(La_library()) else NULL
  ext_blas <- if ("BLAS" %in% names(ext)) unname(ext[["BLAS"]]) else NULL
  platform <- R.version$platform
  if (!is.null(info$running)) platform <- paste0(platform, "; ", info$running)
  external <- list(ext_blas, la_library)
  description <- list(
    lang_version = paste(R.version$major, R.version$minor, sep = "."),
    platform = platform,
    blas = list(library = linear_algebra(info$BLAS, external, "R internal BLAS (reference)"),
                version = ext_blas),
    lapack = list(library = linear_algebra(la_library, list(ext_blas, info$LAPACK),
                                           "R internal LAPACK (reference)"),
                  version = or_null(La_version())),
    locale = Sys.getlocale(),
    packages = json_array(packages_info()))
  write_text(to_json(description), out_path)
  0L
}


# ---------------------------------------------------------------- main

main <- function(args) {
  if (length(args) == 2L && args[1L] == "run") return(cmd_run(args[2L]))
  if (length(args) == 2L && args[1L] == "describe") return(cmd_describe(args[2L]))
  cat(USAGE, file = stderr())
  2L
}

quit(save = "no", status = main(commandArgs(trailingOnly = TRUE)))

}), new.env(parent = baseenv()))
