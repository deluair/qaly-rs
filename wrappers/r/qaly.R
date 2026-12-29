# Zero-dependency R wrapper for the compiled pure-Rust `qaly` (`qaly-cli`) binary.
#
# Marshals R data.frames/data.tables to temporary CSV via `data.table::fwrite`
# (falling back to `utils::write.csv` only if `data.table` is absent), executes
# the compiled `qaly` binary, parses JSON output (via `jsonlite` when installed,
# or an embedded pure-base-R RFC 8259 parser otherwise), and returns tidy R
# lists and data.frames.
#
# Public functions:
#   - qaly_find_bin(bin_path = NULL)
#   - qaly_aldvmm(data, y = "y", x = NULL, w = NULL, ...)
#   - qaly_daly(data, draws = 0L, comorbidity = "analytical", ...)
#   - qaly_score(state, country = "us", bin_path = NULL)
#   - qaly_eq5d(data, threads = NULL, bin_path = NULL)
#   - qaly_estimate(data, mode = "auto", ...)

.qaly_detect_wrapper_dir <- function() {
  for (i in rev(seq_len(sys.nframe()))) {
    ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
    if (is.character(ofile) && length(ofile) == 1L && nzchar(ofile)) {
      return(dirname(normalizePath(ofile, winslash = "/", mustWork = FALSE)))
    }
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- sub("^--file=", "", file_arg[1L])
    return(dirname(normalizePath(script_path, winslash = "/", mustWork = FALSE)))
  }
  NULL
}

.QALY_WRAPPER_DIR <- .qaly_detect_wrapper_dir()

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

qaly_find_bin <- function(bin_path = NULL) {
  exe <- if (.Platform$OS.type == "windows") ".exe" else ""
  bin_names <- c(paste0("qaly", exe), paste0("qaly-cli", exe))

  is_exec <- function(p) {
    is.character(p) && length(p) == 1L && nzchar(p) &&
      file.exists(p) && !dir.exists(p)
  }

  if (!is.null(bin_path)) {
    p <- path.expand(as.character(bin_path)[1L])
    if (is_exec(p)) {
      return(normalizePath(p, winslash = "/", mustWork = TRUE))
    }
    stop(sprintf("Explicit qaly binary not found: %s", p), call. = FALSE)
  }

  candidates <- character(0L)
  for (env_var in c("QALY_BIN", "QALY_CLI_BIN")) {
    val <- Sys.getenv(env_var, unset = "")
    if (nzchar(val)) {
      candidates <- c(candidates, path.expand(val))
    }
  }

  target_roots <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    target_roots <- c(target_roots, path.expand(cargo_target))
  }
  if (!is.null(.QALY_WRAPPER_DIR)) {
    repo_root <- normalizePath(file.path(.QALY_WRAPPER_DIR, "..", ".."),
                               winslash = "/", mustWork = FALSE)
    target_roots <- c(target_roots, file.path(repo_root, "target"))
  }
  target_roots <- c(target_roots, file.path(getwd(), "target"))

  for (root in unique(target_roots)) {
    for (profile in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(root, profile, nm))
      }
    }
  }

  for (cand in candidates) {
    if (is_exec(cand)) {
      return(normalizePath(cand, winslash = "/", mustWork = TRUE))
    }
  }

  found <- Sys.which(c("qaly", "qaly-cli"))
  found <- found[nzchar(found)]
  if (length(found) > 0L) {
    return(unname(found[1L]))
  }

  stop(
    paste0(
      "Could not locate compiled `qaly` binary. Build it with ",
      "`cargo build --release` or set the QALY_BIN environment variable."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Zero-dependency RFC 8259 JSON parser (fallback when jsonlite is absent)
# ---------------------------------------------------------------------------

.qaly_parse_json_base <- function(text) {
  raw_bytes <- charToRaw(enc2utf8(text))
  bytes <- as.integer(raw_bytes)
  n <- length(bytes)
  state <- new.env(parent = emptyenv())
  state$pos <- 1L

  skip_ws <- function() {
    while (state$pos <= n) {
      b <- bytes[state$pos]
      if (b == 32L || b == 9L || b == 10L || b == 13L) {
        state$pos <- state$pos + 1L
      } else {
        break
      }
    }
  }

  parse_string <- function() {
    state$pos <- state$pos + 1L # consume opening '"'
    chunks <- character(0L)
    seg_start <- state$pos
    while (state$pos <= n) {
      b <- bytes[state$pos]
      if (b == 34L) { # closing '"'
        if (state$pos > seg_start) {
          chunks <- c(chunks, rawToChar(raw_bytes[seg_start:(state$pos - 1L)]))
        }
        state$pos <- state$pos + 1L
        return(paste(chunks, collapse = ""))
      }
      if (b == 92L) { # backslash escape
        if (state$pos > seg_start) {
          chunks <- c(chunks, rawToChar(raw_bytes[seg_start:(state$pos - 1L)]))
        }
        state$pos <- state$pos + 1L
        if (state$pos > n) stop("Unterminated escape in JSON string", call. = FALSE)
        esc <- bytes[state$pos]
        if (esc == 34L) {
          chunks <- c(chunks, "\"")
        } else if (esc == 92L) {
          chunks <- c(chunks, "\\")
        } else if (esc == 47L) {
          chunks <- c(chunks, "/")
        } else if (esc == 98L) {
          chunks <- c(chunks, "\b")
        } else if (esc == 102L) {
          chunks <- c(chunks, "\f")
        } else if (esc == 110L) {
          chunks <- c(chunks, "\n")
        } else if (esc == 114L) {
          chunks <- c(chunks, "\r")
        } else if (esc == 116L) {
          chunks <- c(chunks, "\t")
        } else if (esc == 117L) {
          if (state$pos + 4L > n) stop("Truncated \\u escape in JSON", call. = FALSE)
          hex4 <- rawToChar(raw_bytes[(state$pos + 1L):(state$pos + 4L)])
          chunks <- c(chunks, intToUtf8(strtoi(hex4, 16L)))
          state$pos <- state$pos + 4L
        } else {
          chunks <- c(chunks, rawToChar(raw_bytes[state$pos]))
        }
        state$pos <- state$pos + 1L
        seg_start <- state$pos
      } else {
        state$pos <- state$pos + 1L
      }
    }
    stop("Unterminated JSON string", call. = FALSE)
  }

  parse_number <- function() {
    start <- state$pos
    while (state$pos <= n) {
      b <- bytes[state$pos]
      is_num_byte <- (b >= 48L && b <= 57L) ||
        b == 45L || b == 43L || b == 46L || b == 101L || b == 69L
      if (is_num_byte) {
        state$pos <- state$pos + 1L
      } else {
        break
      }
    }
    as.numeric(rawToChar(raw_bytes[start:(state$pos - 1L)]))
  }

  parse_array <- function() {
    state$pos <- state$pos + 1L # consume '['
    skip_ws()
    if (state$pos <= n && bytes[state$pos] == 93L) {
      state$pos <- state$pos + 1L
      return(list())
    }
    items <- list()
    idx <- 0L
    repeat {
      idx <- idx + 1L
      items[[idx]] <- parse_value()
      skip_ws()
      if (state$pos > n) stop("Unterminated JSON array", call. = FALSE)
      b <- bytes[state$pos]
      if (b == 44L) { # ','
        state$pos <- state$pos + 1L
        skip_ws()
      } else if (b == 93L) { # ']'
        state$pos <- state$pos + 1L
        break
      } else {
        stop(sprintf("Unexpected byte in JSON array at pos %d", state$pos), call. = FALSE)
      }
    }

    # Simplify homogeneous 1D scalar arrays (matches jsonlite simplifyVector = TRUE, simplifyMatrix = FALSE)
    is_num_or_null <- vapply(
      items,
      function(x) is.null(x) || (is.numeric(x) && length(x) == 1L),
      logical(1L)
    )
    has_num <- any(vapply(items, is.numeric, logical(1L)))
    if (all(is_num_or_null) && has_num) {
      return(vapply(
        items,
        function(x) if (is.null(x)) NA_real_ else as.numeric(x),
        numeric(1L)
      ))
    }
    if (all(vapply(items, function(x) is.character(x) && length(x) == 1L, logical(1L)))) {
      return(unlist(items, use.names = FALSE))
    }
    if (all(vapply(items, function(x) is.logical(x) && length(x) == 1L, logical(1L)))) {
      return(unlist(items, use.names = FALSE))
    }
    items
  }

  parse_object <- function() {
    state$pos <- state$pos + 1L # consume '{'
    skip_ws()
    if (state$pos <= n && bytes[state$pos] == 125L) {
      state$pos <- state$pos + 1L
      return(structure(list(), names = character(0L)))
    }
    keys <- character(0L)
    vals <- list()
    idx <- 0L
    repeat {
      skip_ws()
      if (state$pos > n || bytes[state$pos] != 34L) {
        stop(sprintf("Expected string key in JSON object at pos %d", state$pos), call. = FALSE)
      }
      key <- parse_string()
      skip_ws()
      if (state$pos > n || bytes[state$pos] != 58L) {
        stop(sprintf("Expected ':' in JSON object at pos %d", state$pos), call. = FALSE)
      }
      state$pos <- state$pos + 1L
      idx <- idx + 1L
      keys[idx] <- key
      vals[[idx]] <- parse_value()
      skip_ws()
      if (state$pos > n) stop("Unterminated JSON object", call. = FALSE)
      b <- bytes[state$pos]
      if (b == 44L) {
        state$pos <- state$pos + 1L
      } else if (b == 125L) {
        state$pos <- state$pos + 1L
        break
      } else {
        stop(sprintf("Unexpected byte in JSON object at pos %d", state$pos), call. = FALSE)
      }
    }
    names(vals) <- keys
    vals
  }

  parse_value <- function() {
    skip_ws()
    if (state$pos > n) stop("Unexpected end of JSON input", call. = FALSE)
    b <- bytes[state$pos]
    if (b == 123L) return(parse_object())
    if (b == 91L) return(parse_array())
    if (b == 34L) return(parse_string())
    if (b == 116L) { # true
      state$pos <- state$pos + 4L
      return(TRUE)
    }
    if (b == 102L) { # false
      state$pos <- state$pos + 5L
      return(FALSE)
    }
    if (b == 110L) { # null
      state$pos <- state$pos + 4L
      return(NULL)
    }
    if (b == 45L || (b >= 48L && b <= 57L)) {
      return(parse_number())
    }
    stop(sprintf("Invalid JSON token at pos %d", state$pos), call. = FALSE)
  }

  parse_value()
}

.qaly_read_json_file <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(
      path,
      simplifyVector = TRUE,
      simplifyDataFrame = FALSE,
      simplifyMatrix = FALSE
    ))
  }
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .qaly_parse_json_base(txt)
}

.qaly_read_json_text <- function(txt) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(
      txt,
      simplifyVector = TRUE,
      simplifyDataFrame = FALSE,
      simplifyMatrix = FALSE
    ))
  }
  .qaly_parse_json_base(txt)
}

# ---------------------------------------------------------------------------
# Fast CSV marshaling (data.table::fwrite) & subprocess execution
# ---------------------------------------------------------------------------

.qaly_write_csv <- function(df, path) {
  if (!is.data.frame(df)) {
    df <- as.data.frame(df, stringsAsFactors = FALSE)
  }
  if (nrow(df) == 0L) {
    stop("Cannot marshal an empty data.frame (0 rows) to qaly", call. = FALSE)
  }
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path, row.names = FALSE, col.names = TRUE, na = "")
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, na = "", quote = FALSE)
  }
}

.qaly_run_cli_json <- function(args, bin_path = NULL, use_output_file = TRUE) {
  bin <- qaly_find_bin(bin_path)
  if (!use_output_file) {
    out_txt <- suppressWarnings(system2(bin, args = args, stdout = TRUE, stderr = TRUE))
    status <- attr(out_txt, "status")
    if (!is.null(status) && status != 0L) {
      stop(sprintf("qaly failed (exit %d): %s", status, paste(out_txt, collapse = "\n")), call. = FALSE)
    }
    return(.qaly_read_json_text(paste(out_txt, collapse = "\n")))
  }

  tmp_json <- tempfile(pattern = "qaly_out_", fileext = ".json")
  tmp_err <- tempfile(pattern = "qaly_err_", fileext = ".log")
  on.exit(unlink(c(tmp_json, tmp_err), force = TRUE), add = TRUE)

  full_args <- c(args, "--output", tmp_json)
  status <- system2(bin, args = full_args, stdout = FALSE, stderr = tmp_err)
  if (!identical(as.integer(status), 0L)) {
    err_msg <- if (file.exists(tmp_err)) {
      paste(readLines(tmp_err, warn = FALSE), collapse = "\n")
    } else {
      "unknown error"
    }
    stop(sprintf("qaly failed (exit %s): %s", status, err_msg), call. = FALSE)
  }
  if (!file.exists(tmp_json)) {
    stop("qaly completed without writing expected JSON output", call. = FALSE)
  }
  .qaly_read_json_file(tmp_json)
}

# ---------------------------------------------------------------------------
# 1. ALDVMM Mixture MLE
# ---------------------------------------------------------------------------

.qaly_to_matrix <- function(x, nrow_exp, ncol_exp) {
  if (nrow_exp <= 0L) {
    return(matrix(numeric(0L), nrow = 0L, ncol = ncol_exp))
  }
  if (is.matrix(x)) return(x)
  if (is.list(x)) return(do.call(rbind, lapply(x, as.numeric)))
  matrix(as.numeric(x), nrow = nrow_exp, ncol = ncol_exp, byrow = TRUE)
}

.qaly_build_aldvmm_table <- function(payload, normalize_w_const = NULL) {
  est <- payload$estimates
  fit <- est$fit
  x_cols <- as.character(est$x_columns)
  w_cols <- as.character(est$w_columns)
  if (!is.null(normalize_w_const)) {
    w_cols[w_cols == normalize_w_const] <- "intercept"
  }

  n_comp <- as.integer(fit$n_components)
  p <- length(x_cols)
  q <- length(w_cols)

  terms <- character(0L)
  blocks <- character(0L)
  comps <- integer(0L)

  for (c_idx in seq_len(n_comp)) {
    terms <- c(terms, paste0("comp", c_idx, ":", x_cols))
    blocks <- c(blocks, rep("beta", p))
    comps <- c(comps, rep(c_idx, p))
  }
  for (c_idx in seq_len(n_comp)) {
    terms <- c(terms, paste0("log_sigma:comp", c_idx))
    blocks <- c(blocks, "log_sigma")
    comps <- c(comps, c_idx)
  }
  if (n_comp > 1L) {
    for (m_idx in seq_len(n_comp - 1L)) {
      terms <- c(terms, paste0("prob", m_idx, ":", w_cols))
      blocks <- c(blocks, rep("delta", q))
      comps <- c(comps, rep(m_idx, q))
    }
  }

  theta <- as.numeric(fit$theta)
  se_default <- as.numeric(fit$std_errors)
  se_hess <- as.numeric(est$std_errors_hessian)
  se_sw <- as.numeric(est$std_errors_sandwich)
  se_dof <- as.numeric(est$std_errors_sandwich_dof)
  z_stats <- as.numeric(fit$z_stats)
  p_vals <- as.numeric(fit$p_values)
  ci_lo <- as.numeric(fit$ci_lower)
  ci_hi <- as.numeric(fit$ci_upper)

  names(theta) <- terms
  names(se_default) <- terms
  names(se_hess) <- terms
  names(se_sw) <- terms
  names(se_dof) <- terms
  names(z_stats) <- terms
  names(p_vals) <- terms
  names(ci_lo) <- terms
  names(ci_hi) <- terms

  betas_mat <- .qaly_to_matrix(est$betas, n_comp, p)
  rownames(betas_mat) <- paste0("comp", seq_len(n_comp))
  colnames(betas_mat) <- x_cols

  if (n_comp > 1L && length(est$deltas) > 0L) {
    deltas_mat <- .qaly_to_matrix(est$deltas, n_comp - 1L, q)
    rownames(deltas_mat) <- paste0("prob", seq_len(n_comp - 1L))
    colnames(deltas_mat) <- w_cols
  } else {
    deltas_mat <- matrix(numeric(0L), nrow = 0L, ncol = q, dimnames = list(NULL, w_cols))
  }

  log_sigmas <- as.numeric(est$log_sigmas)
  sigmas <- as.numeric(fit$sigmas)
  shares <- as.numeric(fit$component_shares)
  names(log_sigmas) <- paste0("comp", seq_len(n_comp))
  names(sigmas) <- paste0("comp", seq_len(n_comp))
  names(shares) <- paste0("comp", seq_len(n_comp))

  coef_df <- data.frame(
    term = terms,
    block = blocks,
    component = comps,
    estimate = unname(theta),
    std_error = unname(se_default),
    se_hessian = unname(se_hess),
    se_sandwich = unname(se_sw),
    se_sandwich_dof = unname(se_dof),
    z_stat = unname(z_stats),
    p_value = unname(p_vals),
    ci_lower = unname(ci_lo),
    ci_upper = unname(ci_hi),
    stringsAsFactors = FALSE
  )

  glance_df <- data.frame(
    n_obs = as.integer(fit$n_obs),
    n_components = n_comp,
    n_params = as.integer(fit$n_params),
    converged = isTRUE(fit$converged),
    log_likelihood = as.numeric(fit$log_likelihood),
    aic = as.numeric(fit$aic),
    aicc = as.numeric(fit$aicc),
    bic = as.numeric(fit$bic),
    grad_inf_norm = as.numeric(fit$grad_inf_norm),
    em_iterations = as.integer(fit$em_iterations),
    bfgs_iterations = as.integer(fit$bfgs_iterations),
    dof_residual = as.integer(fit$dof_residual),
    hessian_cond_est = as.numeric(fit$hessian_cond_est),
    fitted_mean = as.numeric(est$fitted_mean),
    elapsed_ms = as.numeric(payload$elapsed_ms),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      coefficients = coef_df,
      glance = glance_df,
      theta = theta,
      betas = betas_mat,
      log_sigmas = log_sigmas,
      sigmas = sigmas,
      deltas = deltas_mat,
      component_shares = shares,
      std_errors = se_default,
      std_errors_hessian = se_hess,
      std_errors_sandwich = se_sw,
      std_errors_sandwich_dof = se_dof,
      z_stats = z_stats,
      p_values = p_vals,
      ci_lower = ci_lo,
      ci_upper = ci_hi,
      fitted_mean = as.numeric(est$fitted_mean),
      fitted_first_10 = as.numeric(est$fitted_first_10),
      x_columns = x_cols,
      w_columns = w_cols,
      elapsed_ms = as.numeric(payload$elapsed_ms),
      raw = payload
    ),
    class = c("qaly_aldvmm", "list")
  )
}

qaly_aldvmm <- function(
  data,
  y = "y",
  x = NULL,
  w = NULL,
  components = 3L,
  country = NULL,
  lower = NULL,
  upper_gap = NULL,
  no_intercept = FALSE,
  restarts = 5L,
  seed = 20260505L,
  threads = NULL,
  bin_path = NULL
) {
  components <- as.integer(components)
  restarts <- as.integer(restarts)
  if (is.na(components) || components < 1L) stop("components must be >= 1", call. = FALSE)
  if (is.na(restarts) || restarts < 1L) stop("restarts must be >= 1", call. = FALSE)
  if (!is.null(threads) && as.integer(threads) < 1L) stop("threads must be >= 1", call. = FALSE)

  tmp_csv <- NULL
  normalize_w_const <- NULL
  eff_y <- NULL
  eff_x <- x
  eff_w <- w

  if (is.character(data) && length(data) == 1L) {
    input_path <- path.expand(data)
    if (!file.exists(input_path)) stop(sprintf("CSV file not found: %s", input_path), call. = FALSE)
    if (!identical(y, "y") || !is.null(x) || !is.null(w)) {
      eff_y <- as.character(y)[1L]
    }
  } else {
    df <- as.data.frame(data, stringsAsFactors = FALSE)
    if (!(y %in% names(df))) {
      stop(sprintf("Outcome column '%s' not found in data", y), call. = FALSE)
    }
    eff_y <- as.character(y)[1L]

    if (!is.null(x)) {
      missing_x <- setdiff(x, names(df))
      if (length(missing_x) > 0L) {
        stop(sprintf("Covariate column(s) not found in data: %s", paste(missing_x, collapse = ", ")), call. = FALSE)
      }
    }
    if (!is.null(w)) {
      missing_w <- setdiff(w, names(df))
      if (length(missing_w) > 0L) {
        stop(sprintf("Probability column(s) not found in data: %s", paste(missing_w, collapse = ", ")), call. = FALSE)
      }
    }

    if (!is.null(x) && is.null(w)) {
      # Keep only requested columns + constant W column to prevent w*-prefixed X columns leaking into W.
      keep_cols <- unique(c(eff_y, x))
      df_out <- df[, keep_cols, drop = FALSE]
      w_const <- if ("intercept" %in% names(df_out)) "_qaly_w_const" else "intercept"
      df_out[[w_const]] <- rep(1.0, nrow(df_out))
      if (w_const != "intercept") normalize_w_const <- w_const
      eff_w <- w_const
    } else if (!is.null(x) && !is.null(w)) {
      keep_cols <- unique(c(eff_y, x, w))
      df_out <- df[, keep_cols, drop = FALSE]
    } else {
      df_out <- df
    }

    for (col_nm in names(df_out)) {
      if (is.numeric(df_out[[col_nm]]) && any(!is.finite(df_out[[col_nm]]))) {
        stop(sprintf("Column '%s' contains NA/NaN/Inf values", col_nm), call. = FALSE)
      }
    }

    tmp_csv <- tempfile(pattern = "qaly_aldvmm_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .qaly_write_csv(df_out, tmp_csv)
    input_path <- tmp_csv
  }

  args <- c(
    "estimate",
    "--input", input_path,
    "--mode", "aldvmm",
    "--components", as.character(components),
    "--restarts", as.character(restarts),
    "--seed", format(as.numeric(seed), scientific = FALSE, trim = TRUE)
  )
  if (!is.null(eff_y)) args <- c(args, "--y", eff_y)
  if (!is.null(eff_x) && length(eff_x) > 0L) args <- c(args, "--x", paste(eff_x, collapse = ","))
  if (!is.null(eff_w) && length(eff_w) > 0L) args <- c(args, "--w", paste(eff_w, collapse = ","))
  if (isTRUE(no_intercept)) args <- c(args, "--no-intercept")
  if (!is.null(country)) args <- c(args, "--country", as.character(country)[1L])
  if (!is.null(lower)) {
    if (isFALSE(lower) || (is.character(lower) && tolower(trimws(lower)) == "none")) {
      args <- c(args, "--lower", "none")
    } else {
      args <- c(args, "--lower", sprintf("%.17g", as.numeric(lower)[1L]))
    }
  }
  if (!is.null(upper_gap)) {
    args <- c(args, "--upper-gap", sprintf("%.17g", as.numeric(upper_gap)[1L]))
  }
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }

  payload <- .qaly_run_cli_json(args, bin_path = bin_path, use_output_file = TRUE)
  .qaly_build_aldvmm_table(payload, normalize_w_const = normalize_w_const)
}

print.qaly_aldvmm <- function(x, digits = 4L, ...) {
  g <- x$glance
  cat(sprintf(
    "ALDVMM Mixture MLE (qaly-rs) | N = %d | C = %d | K = %d | %.2f ms\n",
    g$n_obs, g$n_components, g$n_params, g$elapsed_ms
  ))
  cat(sprintf(
    "LogLik = %.6f | AIC = %.4f | BIC = %.4f | Converged = %s\n\n",
    g$log_likelihood, g$aic, g$bic, g$converged
  ))
  tbl <- x$coefficients[, c("term", "estimate", "std_error", "z_stat", "p_value", "ci_lower", "ci_upper")]
  print(tbl, row.names = FALSE, digits = digits)
  invisible(x)
}

summary.qaly_aldvmm <- function(object, ...) {
  print.qaly_aldvmm(object, ...)
  cat("\nComponent shares:", paste(sprintf("%s=%.4f", names(object$component_shares), object$component_shares), collapse = ", "), "\n")
  cat(sprintf("Fitted mean utility: %.6f\n", object$fitted_mean))
  invisible(object)
}

coef.qaly_aldvmm <- function(object, ...) {
  object$theta
}

# ---------------------------------------------------------------------------
# 2. GBD YLL / YLD / DALY + Monte Carlo UIs
# ---------------------------------------------------------------------------

qaly_daly <- function(
  data,
  draws = 0L,
  comorbidity = "analytical",
  seed = 20261000L,
  threads = NULL,
  bin_path = NULL
) {
  if (!is.null(draws)) {
    draws <- as.integer(draws)
    if (is.na(draws) || draws < 0L || draws == 1L) {
      stop("draws must be 0 (deterministic), >= 2 (Monte Carlo), or NULL", call. = FALSE)
    }
  }
  if (!is.null(threads) && as.integer(threads) < 1L) stop("threads must be >= 1", call. = FALSE)

  if (is.character(data) && length(data) == 1L) {
    input_path <- path.expand(data)
    if (!file.exists(input_path)) stop(sprintf("CSV file not found: %s", input_path), call. = FALSE)
  } else {
    tmp_csv <- tempfile(pattern = "qaly_daly_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .qaly_write_csv(data, tmp_csv)
    input_path <- tmp_csv
  }

  args <- c(
    "estimate",
    "--input", input_path,
    "--mode", "daly",
    "--comorbidity", as.character(comorbidity)[1L],
    "--seed", format(as.numeric(seed), scientific = FALSE, trim = TRUE)
  )
  if (!is.null(draws)) args <- c(args, "--draws", as.character(draws))
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))

  payload <- .qaly_run_cli_json(args, bin_path = bin_path, use_output_file = TRUE)
  est <- payload$estimates

  if (!is.null(est$deterministic)) {
    det <- est$deterministic
    mc <- est$monte_carlo
    mc_df <- data.frame(
      metric = c("total_yll", "total_yld", "total_daly"),
      n_draws = rep(as.integer(mc$n_draws), 3L),
      point = c(mc$total_yll$point, mc$total_yld$point, mc$total_daly$point),
      mean = c(mc$total_yll$mean, mc$total_yld$mean, mc$total_daly$mean),
      median = c(mc$total_yll$median, mc$total_yld$median, mc$total_daly$median),
      sd = c(mc$total_yll$sd, mc$total_yld$sd, mc$total_daly$sd),
      ui_lower_95 = c(mc$total_yll$ui_lower_95, mc$total_yld$ui_lower_95, mc$total_daly$ui_lower_95),
      ui_upper_95 = c(mc$total_yll$ui_upper_95, mc$total_yld$ui_upper_95, mc$total_daly$ui_upper_95),
      stringsAsFactors = FALSE
    )
  } else {
    det <- est
    mc_df <- NULL
  }

  causes <- det$by_cause
  if (length(causes) > 0L) {
    by_cause_df <- data.frame(
      cause_id = vapply(causes, function(c) as.integer(c$cause_id), integer(1L)),
      cause_name = vapply(causes, function(c) as.character(c$cause_name), character(1L)),
      yll = vapply(causes, function(c) as.numeric(c$yll), numeric(1L)),
      yld = vapply(causes, function(c) as.numeric(c$yld), numeric(1L)),
      daly = vapply(causes, function(c) as.numeric(c$daly), numeric(1L)),
      crude_daly_rate_100k = vapply(causes, function(c) as.numeric(c$crude_daly_rate_100k), numeric(1L)),
      asr_daly_rate_100k = vapply(
        causes,
        function(c) if (is.null(c$asr_daly_rate_100k)) NA_real_ else as.numeric(c$asr_daly_rate_100k),
        numeric(1L)
      ),
      stringsAsFactors = FALSE
    )
  } else {
    by_cause_df <- data.frame(
      cause_id = integer(0L),
      cause_name = character(0L),
      yll = numeric(0L),
      yld = numeric(0L),
      daly = numeric(0L),
      crude_daly_rate_100k = numeric(0L),
      asr_daly_rate_100k = numeric(0L),
      stringsAsFactors = FALSE
    )
  }

  totals_df <- data.frame(
    total_population = as.numeric(det$total_population),
    total_yll = as.numeric(det$total_yll),
    total_yld = as.numeric(det$total_yld),
    total_daly = as.numeric(det$total_daly),
    total_crude_daly_rate_100k = as.numeric(det$total_crude_daly_rate_100k),
    n_causes = as.integer(det$n_causes),
    n_ages = as.integer(det$n_ages),
    elapsed_ms = as.numeric(payload$elapsed_ms),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      totals = totals_df,
      by_cause = by_cause_df,
      monte_carlo = mc_df,
      elapsed_ms = as.numeric(payload$elapsed_ms),
      raw = payload
    ),
    class = c("qaly_daly", "list")
  )
}

print.qaly_daly <- function(x, ...) {
  t <- x$totals
  cat(sprintf(
    "GBD Burden of Disease (qaly-rs) | %d ages x %d causes | Pop = %.0f | %.2f ms\n",
    t$n_ages, t$n_causes, t$total_population, t$elapsed_ms
  ))
  cat(sprintf(
    "YLL = %.2f | YLD = %.2f | DALY = %.2f (%.2f per 100k)\n",
    t$total_yll, t$total_yld, t$total_daly, t$total_crude_daly_rate_100k
  ))
  if (!is.null(x$monte_carlo)) {
    cat("\nMonte Carlo Uncertainty Intervals:\n")
    print(x$monte_carlo, row.names = FALSE)
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# 3. EQ-5D-5L Value-Set Scoring & Unified Estimator Entry Point
# ---------------------------------------------------------------------------

qaly_score <- function(state, country = "us", bin_path = NULL) {
  if (length(state) == 5L && is.numeric(state)) {
    d <- as.integer(state)
    code <- d[1L] * 10000L + d[2L] * 1000L + d[3L] * 100L + d[4L] * 10L + d[5L]
  } else {
    code <- as.integer(state)[1L]
  }
  payload <- .qaly_run_cli_json(
    c("score", "--country", as.character(country)[1L], "--state", as.character(code)),
    bin_path = bin_path,
    use_output_file = FALSE
  )
  as.numeric(payload$utility)
}

qaly_eq5d <- function(data, threads = NULL, bin_path = NULL) {
  if (is.character(data) && length(data) == 1L) {
    input_path <- path.expand(data)
    if (!file.exists(input_path)) stop(sprintf("CSV file not found: %s", input_path), call. = FALSE)
  } else {
    df <- if (is.data.frame(data)) {
      data
    } else if (is.matrix(data) && ncol(data) == 5L) {
      d <- as.data.frame(data)
      names(d) <- c("mo", "sc", "ua", "pd", "ad")
      d
    } else {
      data.frame(state = as.integer(data))
    }
    tmp_csv <- tempfile(pattern = "qaly_eq5d_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .qaly_write_csv(df, tmp_csv)
    input_path <- tmp_csv
  }

  args <- c("estimate", "--input", input_path, "--mode", "eq5d")
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  payload <- .qaly_run_cli_json(args, bin_path = bin_path, use_output_file = TRUE)
  est <- payload$estimates
  countries <- c("US", "UK", "DE")

  rows <- lapply(countries, function(ctry) {
    s <- est[[ctry]]
    data.frame(
      country = ctry,
      count = as.integer(s$count),
      mean = as.numeric(s$mean),
      sd = as.numeric(s$sd),
      min = as.numeric(s$min),
      q25 = as.numeric(s$q25),
      median = as.numeric(s$median),
      q75 = as.numeric(s$q75),
      max = as.numeric(s$max),
      prop_full_health = as.numeric(s$prop_full_health),
      prop_worse_than_dead = as.numeric(s$prop_worse_than_dead),
      stringsAsFactors = FALSE
    )
  })
  out <- do.call(rbind, rows)
  attr(out, "elapsed_ms") <- as.numeric(payload$elapsed_ms)
  out
}

qaly_estimate <- function(data, mode = "auto", ..., bin_path = NULL) {
  mode_lc <- tolower(trimws(as.character(mode)[1L]))
  if (mode_lc == "aldvmm") return(qaly_aldvmm(data, ..., bin_path = bin_path))
  if (mode_lc %in% c("daly", "gbd")) return(qaly_daly(data, ..., bin_path = bin_path))
  if (mode_lc %in% c("eq5d", "eq5d5l")) return(qaly_eq5d(data, ..., bin_path = bin_path))

  if (is.character(data) && length(data) == 1L) {
    input_path <- path.expand(data)
    if (!file.exists(input_path)) stop(sprintf("CSV file not found: %s", input_path), call. = FALSE)
  } else {
    tmp_csv <- tempfile(pattern = "qaly_est_", fileext = ".csv")
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
    .qaly_write_csv(data, tmp_csv)
    input_path <- tmp_csv
  }
  .qaly_run_cli_json(
    c("estimate", "--input", input_path, "--mode", mode_lc),
    bin_path = bin_path,
    use_output_file = TRUE
  )
}

# ---------------------------------------------------------------------------
# Runnable example when executed via `Rscript wrappers/r/qaly.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  cat("Using qaly binary:", qaly_find_bin(), "\n")
  cat(sprintf("EQ-5D-5L U_US(21231) = %.3f\n\n", qaly_score(21231L, "us")))

  repo_root <- if (!is.null(.QALY_WRAPPER_DIR)) {
    normalizePath(file.path(.QALY_WRAPPER_DIR, "..", ".."), winslash = "/", mustWork = FALSE)
  } else {
    getwd()
  }
  parity_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  if (file.exists(parity_csv)) {
    df <- if (requireNamespace("data.table", quietly = TRUE)) {
      data.table::fread(parity_csv)
    } else {
      utils::read.csv(parity_csv)
    }
    fit <- qaly_aldvmm(df, y = "y", x = c("x1", "x2", "x3"), w = c("w1", "w2"),
                       components = 3L, restarts = 3L, threads = 4L)
    print(fit)
  }
}
