#!/usr/bin/env Rscript
# Independent R reference oracle and benchmark for qaly-rs.
#
# Uses ONLY pre-installed packages on the R benchmark host:
#   base, stats, utils, methods, data.table (zero install.packages() calls).
#
# Implements from primary-source equations matching docs/MATH_SPEC.md and
# benchmarks/bench_python.py:
#   1. Multi-country EQ-5D-5L value-set scoring (US Pickard 2019, UK Devlin 2018,
#      DE Ludwig 2018) and exact continuous-exponentially-discounted QALY AUC.
#   2. GBD/Chiang abridged period life table (Classic & Silcocks SEs), GBD 2010
#      reference table, deterministic YLL/YLD (multiplicative comorbidity)/DALY,
#      and chunked vectorized 10,000-draw Monte Carlo UIs.
#   3. Hernandez Alava et al. (2012/2014/2015) ALDVMM 3-component truncated/
#      censored normal mixture MLE with gap-at-full-health mass, EM warm-start,
#      stats::optim(..., method = "BFGS") with exact analytical gradient,
#      observed Hessian via central FD of gradient, OPG, Huber-White sandwich SEs
#      (asymptotic and N/(N-K) small-sample DOF), and expected utility predictions.
#
# Outputs RFC 8259 JSON via base R formatting (no jsonlite) to:
#   benchmarks/r_results.json

suppressPackageStartupMessages({
  library(stats)
  library(utils)
})

HAS_DATA_TABLE <- requireNamespace("data.table", quietly = TRUE)

read_csv_fast <- function(path) {
  if (HAS_DATA_TABLE) {
    data.table::fread(path, data.table = FALSE)
  } else {
    utils::read.csv(path, stringsAsFactors = FALSE)
  }
}

# ---------------------------------------------------------------------------
# Path resolution (relative to repo root, robust to caller cwd)
# ---------------------------------------------------------------------------

detect_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- sub("^--file=", "", file_arg[1L])
    script_dir <- dirname(normalizePath(script_path, winslash = "/", mustWork = TRUE))
    cand <- normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = FALSE)
    if (file.exists(file.path(cand, "benchmarks", "data", "parity.csv"))) {
      return(cand)
    }
  }
  if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    return(normalizePath(".", winslash = "/", mustWork = TRUE))
  }
  if (file.exists(file.path("data", "parity.csv"))) {
    return(normalizePath("..", winslash = "/", mustWork = TRUE))
  }
  normalizePath(".", winslash = "/", mustWork = TRUE)
}

REPO_ROOT <- detect_repo_root()
DATA_DIR <- file.path(REPO_ROOT, "benchmarks", "data")
OUT_PATH <- file.path(REPO_ROOT, "benchmarks", "r_results.json")

# ---------------------------------------------------------------------------
# Constants and primary-source tables
# ---------------------------------------------------------------------------

HALF_LN_2PI <- 0.5 * log(2.0 * pi)
INV_SQRT_2PI <- 1.0 / sqrt(2.0 * pi)

# EQ-5D-5L decrement matrices: 5 rows (MO, SC, UA, PD, AD) x 5 cols (levels 1..5)
EQ5D_TARIFFS <- list(
  US = matrix(
    c(
      0.000, 0.096, 0.122, 0.237, 0.322,
      0.000, 0.089, 0.107, 0.220, 0.261,
      0.000, 0.068, 0.101, 0.255, 0.255,
      0.000, 0.060, 0.098, 0.318, 0.414,
      0.000, 0.057, 0.123, 0.299, 0.321
    ),
    nrow = 5L, ncol = 5L, byrow = TRUE
  ),
  UK = matrix(
    c(
      0.000, 0.058, 0.076, 0.207, 0.274,
      0.000, 0.050, 0.080, 0.164, 0.203,
      0.000, 0.050, 0.063, 0.162, 0.184,
      0.000, 0.063, 0.084, 0.276, 0.335,
      0.000, 0.078, 0.104, 0.285, 0.289
    ),
    nrow = 5L, ncol = 5L, byrow = TRUE
  ),
  DE = matrix(
    c(
      0.000, 0.026, 0.042, 0.139, 0.224,
      0.000, 0.050, 0.056, 0.169, 0.260,
      0.000, 0.036, 0.049, 0.129, 0.209,
      0.000, 0.057, 0.109, 0.404, 0.612,
      0.000, 0.030, 0.082, 0.244, 0.356
    ),
    nrow = 5L, ncol = 5L, byrow = TRUE
  )
)

# Murray et al. (2012, The Lancet Table 1) GBD 2010 standard reference life table
GBD_2010_AGES <- c(
  0, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55,
  60, 65, 70, 75, 80, 85, 90, 95, 100, 105
)
GBD_2010_EX <- c(
  86.02, 85.21, 81.25, 76.27, 71.29, 66.35, 61.40, 56.46, 51.53, 46.64,
  41.79, 37.05, 32.38, 27.81, 23.29, 18.93, 14.80, 10.99, 7.61, 5.05,
  3.31, 2.23, 1.56
)

# ---------------------------------------------------------------------------
# Base R JSON serializer (RFC 8259 compliant, zero external packages)
# ---------------------------------------------------------------------------

as_json_array <- function(x) {
  structure(x, class = c("json_array", oldClass(x)))
}

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  raw_b <- charToRaw(enc2utf8(s))
  b_int <- as.integer(raw_b)
  if (any(b_int < 32L)) {
    pcs <- character(length(raw_b))
    for (i in seq_along(raw_b)) {
      pcs[i] <- if (b_int[i] < 32L) sprintf("\\u%04x", b_int[i]) else rawToChar(raw_b[i])
    }
    s <- paste0(pcs, collapse = "")
  }
  paste0("\"", s, "\"")
}

json_format_scalar <- function(v) {
  if (is.null(v)) {
    return("null")
  }
  if (is.logical(v)) {
    if (is.na(v)) return("null")
    return(if (v) "true" else "false")
  }
  if (is.integer(v)) {
    if (is.na(v)) return("null")
    return(sprintf("%d", v))
  }
  if (is.numeric(v)) {
    if (!is.finite(v)) return("null")
    if (v == 0.0) return("0")
    return(sprintf("%.17g", v))
  }
  if (is.character(v)) {
    if (is.na(v)) return("null")
    return(json_escape_string(v))
  }
  json_escape_string(as.character(v))
}

to_json <- function(x, indent = 0L) {
  force_array <- inherits(x, "json_array")
  if (force_array) {
    x <- unclass(x)
  }

  if (is.null(x)) {
    return("null")
  }

  if (is.matrix(x)) {
    nr <- nrow(x)
    if (nr == 0L) return("[]")
    pad_in <- strrep(" ", indent + 2L)
    pad_out <- strrep(" ", indent)
    rows <- character(nr)
    for (i in seq_len(nr)) {
      row_vals <- vapply(x[i, ], json_format_scalar, character(1L))
      rows[i] <- paste0("[", paste(row_vals, collapse = ", "), "]")
    }
    return(paste0("[\n", pad_in, paste(rows, collapse = paste0(",\n", pad_in)), "\n", pad_out, "]"))
  }

  if (is.list(x)) {
    nm <- names(x)
    n <- length(x)
    if (n == 0L) {
      return(if (!is.null(nm) && !force_array) "{}" else "[]")
    }
    pad_in <- strrep(" ", indent + 2L)
    pad_out <- strrep(" ", indent)
    if (!is.null(nm) && !force_array) {
      parts <- character(n)
      for (i in seq_len(n)) {
        key_s <- json_escape_string(nm[i])
        val_s <- to_json(x[[i]], indent + 2L)
        parts[i] <- paste0(pad_in, key_s, ": ", val_s)
      }
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad_out, "}"))
    } else {
      parts <- character(n)
      for (i in seq_len(n)) {
        parts[i] <- paste0(pad_in, to_json(x[[i]], indent + 2L))
      }
      return(paste0("[\n", paste(parts, collapse = ",\n"), "\n", pad_out, "]"))
    }
  }

  if (is.atomic(x)) {
    n <- length(x)
    if (n == 0L) return("[]")
    if (n == 1L && !force_array) {
      return(json_format_scalar(x))
    }
    vals <- vapply(x, json_format_scalar, character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  json_escape_string(as.character(x))
}

# ---------------------------------------------------------------------------
# Numerical stability helpers
# ---------------------------------------------------------------------------

row_max <- function(mat) {
  m <- mat[, 1L]
  nc <- ncol(mat)
  if (nc > 1L) {
    for (j in 2L:nc) {
      m <- pmax(m, mat[, j])
    }
  }
  m
}

row_logsumexp <- function(mat) {
  m <- row_max(mat)
  m + log(rowSums(exp(mat - m)))
}

log_cdf_and_imr_lower <- function(z) {
  lf <- pnorm(z, lower.tail = TRUE, log.p = TRUE)
  log_pdf <- -HALF_LN_2PI - 0.5 * z * z
  lam <- exp(pmin(pmax(log_pdf - lf, -700.0), 700.0))
  list(lf = lf, lam = lam)
}

log_sf_and_imr_upper <- function(z) {
  lf <- pnorm(z, lower.tail = FALSE, log.p = TRUE)
  log_pdf <- -HALF_LN_2PI - 0.5 * z * z
  lam <- exp(pmin(pmax(log_pdf - lf, -700.0), 700.0))
  list(lf = lf, lam = lam)
}

# ---------------------------------------------------------------------------
# 1. EQ-5D-5L scoring, QALY integration, and abridged life table
# ---------------------------------------------------------------------------

score_eq5d5l <- function(levels_mat, country) {
  dec <- EQ5D_TARIFFS[[country]]
  total_dec <- dec[1L, levels_mat[, 1L]] +
    dec[2L, levels_mat[, 2L]] +
    dec[3L, levels_mat[, 3L]] +
    dec[4L, levels_mat[, 4L]] +
    dec[5L, levels_mat[, 5L]]
  1.0 - total_dec
}

summarize_eq5d <- function(u) {
  n <- length(u)
  qs <- as.numeric(quantile(u, probs = c(0.25, 0.50, 0.75), names = FALSE, type = 7L))
  list(
    count = as.integer(n),
    mean = mean(u),
    sd = if (n > 1L) sd(u) else 0.0,
    min = min(u),
    q25 = qs[1L],
    median = qs[2L],
    q75 = qs[3L],
    max = max(u),
    prop_full_health = mean(abs(u - 1.0) <= 1e-12),
    prop_worse_than_dead = mean(u < 0.0)
  )
}

compute_qaly_trapezoidal <- function(times, utils, rate) {
  dt <- diff(times)
  n_seg <- length(dt)
  if (rate == 0.0) {
    return(sum(0.5 * (utils[1L:n_seg] + utils[2L:(n_seg + 1L)]) * dt))
  }
  rho <- log1p(rate)
  t0 <- times[1L:n_seg]
  u0 <- utils[1L:n_seg]
  du <- diff(utils)
  z <- -rho * dt
  small <- abs(z) < 0.1
  z_safe <- ifelse(small, 1.0, z)
  phi1 <- ifelse(
    small,
    1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z * (1.0 / 720.0 + z * (1.0 / 5040.0 + z * (1.0 / 40320.0 + z / 362880.0))))))),
    expm1(z_safe) / z_safe
  )
  psi2 <- ifelse(
    small,
    0.5 + z * (1.0 / 3.0 + z * (1.0 / 8.0 + z * (1.0 / 30.0 + z * (1.0 / 144.0 + z * (1.0 / 840.0 + z * (1.0 / 5760.0 + z * (1.0 / 45360.0 + z / 403200.0))))))),
    (z_safe * exp(z_safe) - expm1(z_safe)) / (z_safe * z_safe)
  )
  sum(exp(-rho * t0) * dt * (u0 * phi1 + du * psi2))
}

build_abridged_life_table <- function(pops, deaths, radix = 100000.0, silcocks = TRUE) {
  n_g <- length(pops)
  widths <- c(1.0, 4.0, rep(5.0, n_g - 3L), Inf)
  mx <- deaths / pops
  ax <- rep(2.5, n_g)
  ax[1L] <- if (mx[1L] < 0.107) 0.07 + 1.7 * mx[1L] else 0.330
  ax[2L] <- 1.50
  ax[n_g] <- 1.0 / mx[n_g]

  qx <- numeric(n_g)
  cl <- 1L:(n_g - 1L)
  qx[cl] <- pmin(pmax((widths[cl] * mx[cl]) / (1.0 + (widths[cl] - ax[cl]) * mx[cl]), 0.0), 1.0)
  qx[n_g] <- 1.0

  lx <- numeric(n_g)
  dx <- numeric(n_g)
  lx[1L] <- radix
  for (i in seq_len(n_g)) {
    dx[i] <- lx[i] * qx[i]
    if (i < n_g) {
      lx[i + 1L] <- max(0.0, lx[i] - dx[i])
    }
  }

  big_lx <- numeric(n_g)
  big_lx[cl] <- widths[cl] * lx[cl + 1L] + ax[cl] * dx[cl]
  big_lx[n_g] <- lx[n_g] * ax[n_g]
  tx <- rev(cumsum(rev(big_lx)))
  ex <- ifelse(lx > 0.0, tx / lx, 0.0)

  var_qx <- numeric(n_g)
  valid <- deaths[cl] > 0.0
  var_qx[cl[valid]] <- (qx[cl[valid]]^2 * (1.0 - qx[cl[valid]])) / deaths[cl[valid]]
  var_e_omega <- if (silcocks && deaths[n_g] > 0.0 && mx[n_g] > 0.0) {
    1.0 / (deaths[n_g] * mx[n_g]^2)
  } else {
    0.0
  }

  se_ex <- numeric(n_g)
  se_ex[n_g] <- sqrt(var_e_omega)
  for (i in cl) {
    idx <- i:(n_g - 1L)
    w_term <- (widths[idx] - ax[idx]) + ex[idx + 1L]
    var_e <- (sum((lx[idx]^2) * (w_term^2) * var_qx[idx]) + lx[n_g]^2 * var_e_omega) / (lx[i]^2)
    se_ex[i] <- sqrt(max(0.0, var_e))
  }

  list(
    e0 = ex[1L],
    se_e0 = se_ex[1L],
    mx = mx,
    ax = ax,
    qx = qx,
    lx = lx,
    dx = dx,
    Lx = big_lx,
    Tx = tx,
    ex = ex,
    se_ex = se_ex
  )
}

compute_reference_checks <- function() {
  probe_codes <- c(11111L, 11112L, 12111L, 21111L, 21231L, 33333L, 55555L)
  probe_levels <- cbind(
    (probe_codes %/% 10000L) %% 10L,
    (probe_codes %/% 1000L) %% 10L,
    (probe_codes %/% 100L) %% 10L,
    (probe_codes %/% 10L) %% 10L,
    probe_codes %% 10L
  )
  times <- c(0.0, 0.5, 1.0, 2.0)
  utils <- c(0.738, 0.820, 0.880, 0.943)

  mort_rates <- c(
    0.0056, 0.00024, 0.00012, 0.00015, 0.00051, 0.00095, 0.00120, 0.00145, 0.00175, 0.00220,
    0.00310, 0.00480, 0.00740, 0.01120, 0.01680, 0.02650, 0.04350, 0.07400, 0.13000, 0.24500
  )
  pops <- c(
    38000.0, 155000.0, 200000.0, 205000.0, 210000.0, 215000.0, 220000.0, 215000.0,
    205000.0, 200000.0, 205000.0, 210000.0, 205000.0, 185000.0, 155000.0, 120000.0,
    85000.0, 55000.0, 28000.0, 14000.0
  )
  deaths <- pops * mort_rates
  lt_classic <- build_abridged_life_table(pops, deaths, silcocks = FALSE)
  lt_silcocks <- build_abridged_life_table(pops, deaths, silcocks = TRUE)

  list(
    eq5d5l = list(
      probe_states = as_json_array(probe_codes),
      US = as_json_array(score_eq5d5l(probe_levels, "US")),
      UK = as_json_array(score_eq5d5l(probe_levels, "UK")),
      DE = as_json_array(score_eq5d5l(probe_levels, "DE")),
      qaly_undiscounted = compute_qaly_trapezoidal(times, utils, 0.0),
      qaly_discounted_3pct = compute_qaly_trapezoidal(times, utils, 0.03)
    ),
    life_table = list(
      chiang_classic_e0 = lt_classic$e0,
      chiang_classic_se_e0 = lt_classic$se_e0,
      chiang_silcocks_e0 = lt_silcocks$e0,
      chiang_silcocks_se_e0 = lt_silcocks$se_e0,
      gbd2010_e_star_0 = approx(GBD_2010_AGES, GBD_2010_EX, xout = 0.0, rule = 2L)$y,
      gbd2010_e_star_22_5 = approx(GBD_2010_AGES, GBD_2010_EX, xout = 22.5, rule = 2L)$y,
      ex = as_json_array(lt_silcocks$ex),
      se_ex = as_json_array(lt_silcocks$se_ex),
      qx = as_json_array(lt_silcocks$qx),
      lx = as_json_array(lt_silcocks$lx),
      Lx = as_json_array(lt_silcocks$Lx),
      Tx = as_json_array(lt_silcocks$Tx)
    )
  )
}

run_eq5d_batch_benchmark <- function(path, runs = 3L) {
  df <- read_csv_fast(path)
  levels_mat <- as.matrix(df[, c("mo", "sc", "ua", "pd", "ad")])
  storage.mode(levels_mat) <- "integer"

  timings <- numeric(runs)
  summaries <- NULL
  for (r in seq_len(runs)) {
    t0 <- proc.time()[["elapsed"]]
    summaries <- list(
      US = summarize_eq5d(score_eq5d5l(levels_mat, "US")),
      UK = summarize_eq5d(score_eq5d5l(levels_mat, "UK")),
      DE = summarize_eq5d(score_eq5d5l(levels_mat, "DE"))
    )
    timings[r] <- (proc.time()[["elapsed"]] - t0) * 1000.0
  }

  list(
    input = path,
    runs_ms = as_json_array(timings),
    median_ms = median(timings),
    summaries = summaries
  )
}

# ---------------------------------------------------------------------------
# 2. GBD DALY (20 ages x 50 causes) + 10,000-draw Monte Carlo UIs
# ---------------------------------------------------------------------------

run_daly_benchmark <- function(path, n_draws = 10000L, runs = 1L) {
  df <- read_csv_fast(path)
  ord <- order(df$age_index, df$cause_id)
  df <- df[ord, , drop = FALSE]

  age_ids <- sort(unique(df$age_index))
  cause_ids <- sort(unique(df$cause_id))
  n_ages <- length(age_ids)
  n_causes <- length(cause_ids)

  pop <- matrix(as.numeric(df$population), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  deaths <- matrix(as.numeric(df$deaths), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  deaths_se <- matrix(as.numeric(df$deaths_se), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  prev <- matrix(as.numeric(df$prevalence), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  prev_se <- matrix(as.numeric(df$prevalence_se), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  dw <- matrix(as.numeric(df$disability_weight), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  dw_se <- matrix(as.numeric(df$disability_weight_se), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  age_start <- matrix(as.numeric(df$age_start), nrow = n_ages, ncol = n_causes, byrow = TRUE)[, 1L]
  default_ax <- matrix(as.numeric(df$default_ax), nrow = n_ages, ncol = n_causes, byrow = TRUE)[, 1L]
  rem_le <- approx(GBD_2010_AGES, GBD_2010_EX, xout = age_start + default_ax, rule = 2L)$y

  # Deterministic GBD 2010+ YLL / comorbidity-adjusted YLD / DALY
  yll_det <- deaths * rem_le
  raw_w <- prev * dw
  s_raw <- rowSums(raw_w)
  dw_comb <- -expm1(rowSums(log1p(-pmin(pmax(raw_w, 0.0), 1.0 - 1e-15))))
  kappa <- ifelse(s_raw > 0.0, pmin(pmax(dw_comb / s_raw, 0.0), 1.0), 1.0)
  yld_det <- pop * raw_w * kappa
  daly_det <- yll_det + yld_det

  age_pop <- pop[, 1L]
  total_pop <- sum(age_pop)
  # Sum in row-major (age, cause) order matching Rust, NumPy, and Mata
  total_yll <- sum(t(yll_det))
  total_yld <- sum(t(yld_det))
  total_daly <- sum(t(daly_det))

  cause_name_mat <- matrix(as.character(df$cause_name), nrow = n_ages, ncol = n_causes, byrow = TRUE)
  cause_names <- cause_name_mat[1L, ]
  by_cause <- vector("list", n_causes)
  for (c_idx in seq_len(n_causes)) {
    c_yll <- sum(yll_det[, c_idx])
    c_yld <- sum(yld_det[, c_idx])
    c_daly <- c_yll + c_yld
    by_cause[[c_idx]] <- list(
      cause_id = as.integer(cause_ids[c_idx]),
      cause_name = cause_names[c_idx],
      yll = c_yll,
      yld = c_yld,
      daly = c_daly,
      crude_daly_rate_100k = 100000.0 * c_daly / total_pop
    )
  }

  # Moment-matched Gamma/Beta parameters matching MATH_SPEC Section 4.6
  d_pos <- (deaths > 0.0) & (deaths_se > 0.0)
  d_se_safe <- ifelse(d_pos, deaths_se, 1.0)
  d_d_safe <- ifelse(d_pos, deaths, 1.0)
  d_k <- ifelse(d_pos, (deaths / d_se_safe)^2, 1.0)
  d_scale <- ifelse(d_pos, (deaths_se^2) / d_d_safe, 1.0)

  p_act <- (prev > 0.0) & (prev < 1.0) & (prev_se > 0.0)
  p_v <- pmin(prev_se^2, 0.99 * prev * (1.0 - prev))
  p_nu <- ifelse(p_act, prev * (1.0 - prev) / ifelse(p_act, p_v, 1.0) - 1.0, 2.0)
  p_alpha <- ifelse(p_act, prev * p_nu, 1.0)
  p_beta <- ifelse(p_act, (1.0 - prev) * p_nu, 1.0)

  dw_c <- dw[1L, ]
  dw_se_c <- dw_se[1L, ]
  dw_act <- (dw_c > 0.0) & (dw_c < 1.0) & (dw_se_c > 0.0)
  dw_v <- pmin(dw_se_c^2, 0.99 * dw_c * (1.0 - dw_c))
  dw_nu <- ifelse(dw_act, dw_c * (1.0 - dw_c) / ifelse(dw_act, dw_v, 1.0) - 1.0, 2.0)
  dw_alpha <- ifelse(dw_act, dw_c * dw_nu, 1.0)
  dw_beta <- ifelse(dw_act, (1.0 - dw_c) * dw_nu, 1.0)

  # Flatten (n_ages x n_causes) column-major for fast vectorized draws per chunk
  n_cell <- n_ages * n_causes
  d_vec <- as.vector(deaths)
  d_pos_v <- as.vector(d_pos)
  d_k_v <- as.vector(d_k)
  d_scale_v <- as.vector(d_scale)
  p_vec <- as.vector(prev)
  p_act_v <- as.vector(p_act)
  p_alpha_v <- as.vector(p_alpha)
  p_beta_v <- as.vector(p_beta)
  rem_le_v <- rep(rem_le, times = n_causes)

  timings <- numeric(runs)
  mc_stats <- NULL
  chunk_size <- 200L

  for (r_idx in seq_len(runs)) {
    t0 <- proc.time()[["elapsed"]]
    set.seed(20261000L + r_idx - 1L)
    tot_yll_draws <- numeric(n_draws)
    tot_yld_draws <- numeric(n_draws)
    cause_yll_draws <- matrix(0.0, nrow = n_causes, ncol = n_draws)
    cause_yld_draws <- matrix(0.0, nrow = n_causes, ncol = n_draws)
    age_yll_draws <- matrix(0.0, nrow = n_ages, ncol = n_draws)
    age_yld_draws <- matrix(0.0, nrow = n_ages, ncol = n_draws)

    starts <- seq.int(1L, n_draws, by = chunk_size)
    for (st in starts) {
      en <- min(st + chunk_size - 1L, n_draws)
      bsz <- en - st + 1L

      d_r <- matrix(rep(d_vec, times = bsz), nrow = n_cell, ncol = bsz)
      if (any(d_pos_v)) {
        idx_d <- which(d_pos_v)
        n_d <- length(idx_d)
        d_r[idx_d, ] <- rgamma(n_d * bsz, shape = rep(d_k_v[idx_d], times = bsz), scale = rep(d_scale_v[idx_d], times = bsz))
      }

      p_r <- matrix(rep(p_vec, times = bsz), nrow = n_cell, ncol = bsz)
      if (any(p_act_v)) {
        idx_p <- which(p_act_v)
        n_p <- length(idx_p)
        p_r[idx_p, ] <- rbeta(n_p * bsz, shape1 = rep(p_alpha_v[idx_p], times = bsz), shape2 = rep(p_beta_v[idx_p], times = bsz))
      }

      dw_r <- matrix(rep(dw_c, times = bsz), nrow = n_causes, ncol = bsz)
      if (any(dw_act)) {
        idx_w <- which(dw_act)
        n_w <- length(idx_w)
        dw_r[idx_w, ] <- rbeta(n_w * bsz, shape1 = rep(dw_alpha[idx_w], times = bsz), shape2 = rep(dw_beta[idx_w], times = bsz))
      }

      # Full cause-level and age-level comorbidity-attributed draws matching Rust & Python
      # (using C-level vectorized array ops without slow apply() overhead)
      yll_cell <- d_r * rem_le_v
      dim(yll_cell) <- c(n_ages, n_causes, bsz)

      dw_expanded <- dw_r[rep(seq_len(n_causes), each = n_ages), , drop = FALSE]
      rw <- pmin(pmax(p_r * dw_expanded, 0.0), 1.0 - 1e-15)
      log_surv <- log1p(-rw)
      dim(rw) <- c(n_ages, n_causes, bsz)
      dim(log_surv) <- c(n_ages, n_causes, bsz)

      s_raw_r <- matrix(0.0, nrow = n_ages, ncol = bsz)
      log_surv_sum <- matrix(0.0, nrow = n_ages, ncol = bsz)
      a_yll <- matrix(0.0, nrow = n_ages, ncol = bsz)
      for (c_idx in seq_len(n_causes)) {
        s_raw_r <- s_raw_r + rw[, c_idx, ]
        log_surv_sum <- log_surv_sum + log_surv[, c_idx, ]
        a_yll <- a_yll + yll_cell[, c_idx, ]
      }
      dw_comb_r <- -expm1(log_surv_sum)
      kappa_r <- ifelse(s_raw_r > 0.0, pmin(pmax(dw_comb_r / ifelse(s_raw_r > 0.0, s_raw_r, 1.0), 0.0), 1.0), 1.0)
      scale_age <- kappa_r * age_pop
      scale_exp <- scale_age[, rep(seq_len(bsz), each = n_causes), drop = FALSE]
      dim(scale_exp) <- c(n_ages, n_causes, bsz)
      yld_cell <- rw * scale_exp

      a_yld <- age_pop * dw_comb_r
      c_yll <- colSums(yll_cell, dims = 1L)
      c_yld <- colSums(yld_cell, dims = 1L)

      age_yll_draws[, st:en] <- a_yll
      age_yld_draws[, st:en] <- a_yld
      cause_yll_draws[, st:en] <- c_yll
      cause_yld_draws[, st:en] <- c_yld
      tot_yll_draws[st:en] <- colSums(a_yll)
      tot_yld_draws[st:en] <- colSums(a_yld)
    }

    tot_daly_draws <- tot_yll_draws + tot_yld_draws
    cause_daly_draws <- cause_yll_draws + cause_yld_draws
    age_daly_draws <- age_yll_draws + age_yld_draws

    # Summarize all 213 series (totals + 50 causes x 3 + 20 ages x 3) identically to Rust
    for (mat in list(cause_yll_draws, cause_yld_draws, cause_daly_draws, age_yll_draws, age_yld_draws, age_daly_draws)) {
      invisible(rowMeans(mat))
      invisible(apply(mat, 1L, sd))
      invisible(apply(mat, 1L, quantile, probs = c(0.025, 0.50, 0.975), names = FALSE, type = 7L))
    }

    yll_q <- as.numeric(quantile(tot_yll_draws, probs = c(0.025, 0.50, 0.975), names = FALSE, type = 7L))
    yld_q <- as.numeric(quantile(tot_yld_draws, probs = c(0.025, 0.50, 0.975), names = FALSE, type = 7L))
    daly_q <- as.numeric(quantile(tot_daly_draws, probs = c(0.025, 0.50, 0.975), names = FALSE, type = 7L))
    timings[r_idx] <- (proc.time()[["elapsed"]] - t0) * 1000.0
    mc_stats <- list(
      yll_mean = mean(tot_yll_draws),
      yll_ui_lower_95 = yll_q[1L],
      yll_ui_upper_95 = yll_q[3L],
      yld_mean = mean(tot_yld_draws),
      yld_ui_lower_95 = yld_q[1L],
      yld_ui_upper_95 = yld_q[3L],
      daly_mean = mean(tot_daly_draws),
      daly_sd = sd(tot_daly_draws),
      daly_ui_lower_95 = daly_q[1L],
      daly_ui_upper_95 = daly_q[3L]
    )
  }

  list(
    n_ages = as.integer(n_ages),
    n_causes = as.integer(n_causes),
    n_draws = as.integer(n_draws),
    deterministic = list(
      total_population = total_pop,
      total_yll = total_yll,
      total_yld = total_yld,
      total_daly = total_daly,
      total_crude_daly_rate_100k = 100000.0 * total_daly / total_pop,
      by_cause = as_json_array(by_cause)
    ),
    monte_carlo = mc_stats,
    runs_ms = as_json_array(timings),
    median_ms = median(timings)
  )
}

# ---------------------------------------------------------------------------
# 3. ALDVMM Mixture MLE (EM warm-start + stats::optim BFGS + Sandwich SEs)
# ---------------------------------------------------------------------------

aldvmm_unpack <- function(theta, c_comp, p, q) {
  cp <- c_comp * p
  betas <- matrix(theta[1L:cp], nrow = c_comp, ncol = p, byrow = TRUE)
  log_sigmas <- theta[(cp + 1L):(cp + c_comp)]
  if (c_comp > 1L) {
    deltas <- matrix(theta[(cp + c_comp + 1L):length(theta)], nrow = c_comp - 1L, ncol = q, byrow = TRUE)
  } else {
    deltas <- matrix(0.0, nrow = 0L, ncol = q)
  }
  list(betas = betas, log_sigmas = log_sigmas, deltas = deltas)
}

aldvmm_pack <- function(betas, log_sigmas, deltas) {
  if (nrow(deltas) > 0L) {
    c(as.vector(t(betas)), as.vector(log_sigmas), as.vector(t(deltas)))
  } else {
    c(as.vector(t(betas)), as.vector(log_sigmas))
  }
}

aldvmm_log_probs <- function(w, deltas, c_comp) {
  n <- nrow(w)
  if (c_comp == 1L) {
    return(list(log_pi = matrix(0.0, nrow = n, ncol = 1L), pi = matrix(1.0, nrow = n, ncol = 1L)))
  }
  nu <- matrix(0.0, nrow = n, ncol = c_comp)
  nu[, 1L:(c_comp - 1L)] <- tcrossprod(w, deltas)
  lse <- row_logsumexp(nu)
  log_pi <- nu - lse
  list(log_pi = log_pi, pi = exp(log_pi))
}

aldvmm_ll_grad <- function(theta, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = FALSE) {
  n <- nrow(x)
  p <- ncol(x)
  q <- ncol(w)
  k <- c_comp * p + c_comp + (c_comp - 1L) * q
  unp <- aldvmm_unpack(theta, c_comp, p, q)
  betas <- unp$betas
  log_sigmas <- unp$log_sigmas
  deltas <- unp$deltas

  if (any(!is.finite(log_sigmas)) || any(log_sigmas < log(1e-4)) || any(log_sigmas > log(1e2))) {
    return(list(ll = -Inf, grad = rep(0.0, k), scores = NULL))
  }

  sigmas <- exp(log_sigmas)
  inv_sigmas <- 1.0 / sigmas
  lp <- aldvmm_log_probs(w, deltas, c_comp)
  log_pi <- lp$log_pi
  pi_mat <- lp$pi
  mu <- tcrossprod(x, betas) # (N, C)

  log_f <- matrix(0.0, nrow = n, ncol = c_comp)
  d_mu <- matrix(0.0, nrow = n, ncol = c_comp)
  d_eta <- matrix(0.0, nrow = n, ncol = c_comp)

  n_lo <- length(idx_lo)
  if (n_lo > 0L) {
    inv_s_lo <- rep(inv_sigmas, each = n_lo)
    z1 <- (psi1 - mu[idx_lo, , drop = FALSE]) * inv_s_lo
    lc <- log_cdf_and_imr_lower(z1)
    log_f[idx_lo, ] <- lc$lf
    d_mu[idx_lo, ] <- -lc$lam * inv_s_lo
    d_eta[idx_lo, ] <- -z1 * lc$lam
  }

  n_in <- length(idx_in)
  if (n_in > 0L) {
    inv_s_in <- rep(inv_sigmas, each = n_in)
    ls_in <- rep(log_sigmas, each = n_in)
    z <- (y[idx_in] - mu[idx_in, , drop = FALSE]) * inv_s_in
    log_f[idx_in, ] <- -ls_in - HALF_LN_2PI - 0.5 * z * z
    d_mu[idx_in, ] <- z * inv_s_in
    d_eta[idx_in, ] <- z * z - 1.0
  }

  n_hi <- length(idx_hi)
  if (n_hi > 0L) {
    inv_s_hi <- rep(inv_sigmas, each = n_hi)
    z2 <- (psi2 - mu[idx_hi, , drop = FALSE]) * inv_s_hi
    ls <- log_sf_and_imr_upper(z2)
    log_f[idx_hi, ] <- ls$lf
    d_mu[idx_hi, ] <- ls$lam * inv_s_hi
    d_eta[idx_hi, ] <- z2 * ls$lam
  }

  log_joint <- log_pi + log_f
  ell_i <- row_logsumexp(log_joint)
  ll <- sum(ell_i)
  gamma <- exp(log_joint - ell_i)

  g_mu <- gamma * d_mu
  g_eta <- gamma * d_eta

  if (need_scores) {
    scores <- matrix(0.0, nrow = n, ncol = k)
    for (comp in seq_len(c_comp)) {
      off <- (comp - 1L) * p
      scores[, (off + 1L):(off + p)] <- x * g_mu[, comp]
    }
    scores[, (c_comp * p + 1L):(c_comp * p + c_comp)] <- g_eta
    if (c_comp > 1L) {
      for (m in seq_len(c_comp - 1L)) {
        off <- c_comp * p + c_comp + (m - 1L) * q
        scores[, (off + 1L):(off + q)] <- w * (gamma[, m] - pi_mat[, m])
      }
    }
    return(list(ll = ll, grad = colSums(scores), scores = scores))
  }

  grad <- numeric(k)
  grad[1L:(c_comp * p)] <- as.vector(crossprod(x, g_mu))
  grad[(c_comp * p + 1L):(c_comp * p + c_comp)] <- colSums(g_eta)
  if (c_comp > 1L) {
    diff_gp <- gamma[, 1L:(c_comp - 1L), drop = FALSE] - pi_mat[, 1L:(c_comp - 1L), drop = FALSE]
    grad[(c_comp * p + c_comp + 1L):k] <- as.vector(crossprod(w, diff_gp))
  }
  list(ll = ll, grad = grad, scores = NULL)
}

aldvmm_init_theta <- function(y, x, w, c_comp, restart_idx, seed = 20260505L) {
  n <- nrow(x)
  p <- ncol(x)
  q <- ncol(w)
  beta_ols <- as.vector(solve(crossprod(x) + 1e-8 * diag(p), crossprod(x, y)))
  resid_ols <- y - as.vector(x %*% beta_ols)
  s_ols <- min(max(sqrt(mean(resid_ols^2)), 0.05), 0.5)
  ord <- order(y)

  betas <- matrix(0.0, nrow = c_comp, ncol = p)
  log_sigmas <- numeric(c_comp)
  deltas <- matrix(0.0, nrow = max(c_comp - 1L, 0L), ncol = q)

  if (restart_idx == 0L) {
    for (comp in seq_len(c_comp)) {
      lo <- ((comp - 1L) * n) %/% c_comp + 1L
      hi <- min(n, max(lo, (comp * n) %/% c_comp))
      sub <- ord[lo:hi]
      if (length(sub) >= p + 5L) {
        x_sub <- x[sub, , drop = FALSE]
        y_sub <- y[sub]
        b_c <- as.vector(solve(crossprod(x_sub) + 1e-3 * diag(p), crossprod(x_sub, y_sub)))
      } else {
        b_c <- beta_ols
        b_c[1L] <- b_c[1L] + mean(y[sub]) - mean(y)
      }
      r_sub <- y[sub] - as.vector(x[sub, , drop = FALSE] %*% b_c)
      sd_sub <- sqrt(mean(r_sub^2))
      sig <- min(max(max(0.4 * s_ols, sd_sub), 0.03), 1.0)
      betas[comp, ] <- b_c
      log_sigmas[comp] <- log(sig)
    }
  } else {
    set.seed(seed + 1009L * restart_idx)
    y_min <- min(y)
    y_max <- max(y)
    span <- max(0.2, y_max - y_min)
    g_mean <- mean(y)
    for (comp in seq_len(c_comp)) {
      frac <- (comp - 0.5) / c_comp
      loc <- y_min + frac * span + 0.1 * span * rnorm(1L)
      b_c <- beta_ols
      b_c[1L] <- b_c[1L] + loc - g_mean
      if (p > 1L) {
        b_c[2L:p] <- b_c[2L:p] * (1.0 + 0.25 * rnorm(p - 1L)) + 0.05 * s_ols * rnorm(p - 1L)
      }
      sig <- min(max((0.35 + 0.85 * runif(1L)) * s_ols, 0.03), 1.0)
      betas[comp, ] <- b_c
      log_sigmas[comp] <- log(sig)
    }
    if (nrow(deltas) > 0L) {
      deltas[,] <- 0.15 * rnorm(length(deltas))
    }
  }

  aldvmm_pack(betas, log_sigmas, deltas)
}

aldvmm_em_warm_start <- function(y, x, w, theta_init, idx_lo, idx_in, idx_hi,
                                 c_comp, psi1, psi2, max_iter = 150L, tol = 1e-7) {
  n <- nrow(x)
  p <- ncol(x)
  q <- ncol(w)
  unp <- aldvmm_unpack(theta_init, c_comp, p, q)
  betas <- unp$betas
  log_sigmas <- unp$log_sigmas
  deltas <- unp$deltas

  prev_ll <- -Inf
  y_tilde <- matrix(0.0, nrow = n, ncol = c_comp)
  v_tilde <- matrix(0.0, nrow = n, ncol = c_comp)
  log_f <- matrix(0.0, nrow = n, ncol = c_comp)
  eye_p <- 1e-6 * diag(p)
  n_lo <- length(idx_lo)
  n_in <- length(idx_in)
  n_hi <- length(idx_hi)
  d_len <- (c_comp - 1L) * q
  eye_d <- if (d_len > 0L) 1e-6 * diag(d_len) else NULL
  iters <- 0L

  for (it in seq_len(max_iter)) {
    iters <- it
    log_sigmas <- pmin(pmax(log_sigmas, log(1e-4)), log(1e2))
    sigmas <- exp(log_sigmas)
    inv_sigmas <- 1.0 / sigmas
    lp <- aldvmm_log_probs(w, deltas, c_comp)
    log_pi <- lp$log_pi
    mu <- tcrossprod(x, betas)

    if (n_lo > 0L) {
      s_lo <- rep(sigmas, each = n_lo)
      inv_s_lo <- rep(inv_sigmas, each = n_lo)
      mu_lo <- mu[idx_lo, , drop = FALSE]
      z1 <- (psi1 - mu_lo) * inv_s_lo
      lc <- log_cdf_and_imr_lower(z1)
      log_f[idx_lo, ] <- lc$lf
      y_tilde[idx_lo, ] <- mu_lo - s_lo * lc$lam
      inv_z1_sq <- ifelse(z1 < -20.0, 1.0 / (z1 * z1), 0.0)
      vf <- ifelse(z1 < -20.0, pmax(0.0, inv_z1_sq * (1.0 - 6.0 * inv_z1_sq)), pmax(0.0, 1.0 - lc$lam * (z1 + lc$lam)))
      v_tilde[idx_lo, ] <- (s_lo^2) * vf
    }

    if (n_in > 0L) {
      inv_s_in <- rep(inv_sigmas, each = n_in)
      ls_in <- rep(log_sigmas, each = n_in)
      mu_in <- mu[idx_in, , drop = FALSE]
      z <- (y[idx_in] - mu_in) * inv_s_in
      log_f[idx_in, ] <- -ls_in - HALF_LN_2PI - 0.5 * z * z
      y_tilde[idx_in, ] <- y[idx_in]
      v_tilde[idx_in, ] <- 0.0
    }

    if (n_hi > 0L) {
      s_hi <- rep(sigmas, each = n_hi)
      inv_s_hi <- rep(inv_sigmas, each = n_hi)
      mu_hi <- mu[idx_hi, , drop = FALSE]
      z2 <- (psi2 - mu_hi) * inv_s_hi
      ls <- log_sf_and_imr_upper(z2)
      log_f[idx_hi, ] <- ls$lf
      y_tilde[idx_hi, ] <- mu_hi + s_hi * ls$lam
      inv_z2_sq <- ifelse(z2 > 20.0, 1.0 / (z2 * z2), 0.0)
      vf <- ifelse(z2 > 20.0, pmax(0.0, inv_z2_sq * (1.0 - 6.0 * inv_z2_sq)), pmax(0.0, 1.0 + ls$lam * (z2 - ls$lam)))
      v_tilde[idx_hi, ] <- (s_hi^2) * vf
    }

    log_joint <- log_pi + log_f
    ell_i <- row_logsumexp(log_joint)
    curr_ll <- sum(ell_i)
    gamma <- exp(log_joint - ell_i)

    if (it >= 6L && is.finite(prev_ll) && abs(curr_ll - prev_ll) / (1.0 + abs(prev_ll)) < tol) {
      break
    }
    prev_ll <- curr_ll

    n_eff <- colSums(gamma)
    for (comp in seq_len(c_comp)) {
      if (n_eff[comp] < max(p + 1.0, 1e-6 * n)) {
        next
      }
      g <- gamma[, comp]
      wx <- x * g
      b_new <- as.vector(solve(crossprod(wx, x) + eye_p, crossprod(wx, y_tilde[, comp])))
      betas[comp, ] <- b_new
      resid <- y_tilde[, comp] - as.vector(x %*% b_new)
      var_new <- sum(g * (resid * resid + v_tilde[, comp])) / n_eff[comp]
      log_sigmas[comp] <- log(min(max(sqrt(max(0.0, var_new)), 1e-4), 1e2))
    }

    if (c_comp > 1L) {
      for (nr_it in seq_len(2L)) {
        pi_mat <- aldvmm_log_probs(w, deltas, c_comp)$pi
        diff_gp <- gamma[, 1L:(c_comp - 1L), drop = FALSE] - pi_mat[, 1L:(c_comp - 1L), drop = FALSE]
        g_d <- as.vector(crossprod(w, diff_gp))
        if (max(abs(g_d)) < 1e-10) {
          break
        }
        h_d <- matrix(0.0, nrow = d_len, ncol = d_len)
        for (m in seq_len(c_comp - 1L)) {
          rm_idx <- ((m - 1L) * q + 1L):(m * q)
          for (r in m:(c_comp - 1L)) {
            rc_idx <- ((r - 1L) * q + 1L):(r * q)
            wt <- if (m == r) pi_mat[, m] * (1.0 - pi_mat[, m]) else -pi_mat[, m] * pi_mat[, r]
            blk <- crossprod(w * wt, w)
            h_d[rm_idx, rc_idx] <- blk
            if (r > m) {
              h_d[rc_idx, rm_idx] <- t(blk)
            }
          }
        }
        step_vec <- as.vector(solve(h_d + eye_d, g_d))
        step_mat <- matrix(step_vec, nrow = c_comp - 1L, ncol = q, byrow = TRUE)
        deltas <- pmin(pmax(deltas + step_mat, -30.0), 30.0)
      }
    }
  }

  list(theta = aldvmm_pack(betas, log_sigmas, deltas), em_iterations = iters)
}

aldvmm_canonicalize <- function(theta, x, c_comp) {
  if (c_comp <= 1L) {
    return(theta)
  }
  p <- ncol(x)
  q <- (length(theta) - c_comp * p - c_comp) %/% (c_comp - 1L)
  unp <- aldvmm_unpack(theta, c_comp, p, q)
  x_bar <- colMeans(x)
  mean_mu <- as.vector(unp$betas %*% x_bar)
  perm <- order(mean_mu)
  betas_new <- unp$betas[perm, , drop = FALSE]
  ls_new <- unp$log_sigmas[perm]
  full_deltas <- rbind(unp$deltas, matrix(0.0, nrow = 1L, ncol = q))
  ref <- full_deltas[perm[c_comp], ]
  deltas_new <- sweep(full_deltas[perm[1L:(c_comp - 1L)], , drop = FALSE], 2L, ref, "-")
  aldvmm_pack(betas_new, ls_new, deltas_new)
}

aldvmm_expected_utility <- function(theta, x, w, c_comp, psi1, psi2, ymax = 1.0) {
  n <- nrow(x)
  p <- ncol(x)
  q <- ncol(w)
  unp <- aldvmm_unpack(theta, c_comp, p, q)
  sigmas <- exp(unp$log_sigmas)
  s_rep <- rep(sigmas, each = n)
  inv_s_rep <- 1.0 / s_rep
  pi_mat <- aldvmm_log_probs(w, unp$deltas, c_comp)$pi
  mu <- tcrossprod(x, unp$betas)
  z1 <- (psi1 - mu) * inv_s_rep
  z2 <- (psi2 - mu) * inv_s_rep
  cdf1 <- pnorm(z1)
  pdf1 <- dnorm(z1)
  cdf2 <- pnorm(z2)
  sf2 <- pnorm(z2, lower.tail = FALSE)
  pdf2 <- dnorm(z2)
  e_c <- psi1 * cdf1 + ymax * sf2 + mu * pmax(0.0, cdf2 - cdf1) + s_rep * (pdf1 - pdf2)
  rowSums(pi_mat * e_c)
}

fit_aldvmm_r <- function(y, x, w, c_comp = 3L, psi1 = -0.573, psi2 = 0.943,
                         ymax = 1.0, n_restarts = 5L) {
  tol_bd <- 1e-10
  has_gap <- abs(ymax - psi2) > tol_bd
  if (has_gap && any(y > psi2 + tol_bd & y < ymax - tol_bd)) {
    stop(sprintf("Observation strictly inside structural gap (%g, %g)", psi2, ymax))
  }
  idx_lo <- which(y <= psi1 + tol_bd)
  idx_hi <- which(y >= (if (has_gap) ymax - tol_bd else psi2 - tol_bd))
  idx_in <- which(y > psi1 + tol_bd & (if (has_gap) y <= psi2 + tol_bd else y < psi2 - tol_bd))

  n <- nrow(x)
  p <- ncol(x)
  q <- ncol(w)
  k <- c_comp * p + c_comp + (c_comp - 1L) * q

  cache_env <- new.env(parent = emptyenv())
  cache_env$last_theta <- NULL
  cache_env$last_res <- NULL

  eval_cached <- function(th) {
    if (!is.null(cache_env$last_theta) && identical(th, cache_env$last_theta)) {
      return(cache_env$last_res)
    }
    res <- aldvmm_ll_grad(th, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = FALSE)
    cache_env$last_theta <- th
    cache_env$last_res <- res
    res
  }

  obj_fn <- function(th) {
    res <- eval_cached(th)
    if (!is.finite(res$ll) || any(!is.finite(res$grad))) {
      return(1e30)
    }
    -res$ll
  }

  gr_fn <- function(th) {
    res <- eval_cached(th)
    if (!is.finite(res$ll) || any(!is.finite(res$grad))) {
      return(rep(0.0, k))
    }
    -res$grad
  }

  best_ll <- -Inf
  best_theta <- NULL
  best_em <- 0L
  best_bfgs <- 0L
  best_conv <- FALSE

  for (r_idx in 0L:(n_restarts - 1L)) {
    th0 <- aldvmm_init_theta(y, x, w, c_comp, r_idx)
    em_out <- aldvmm_em_warm_start(y, x, w, th0, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2)
    cache_env$last_theta <- NULL

    opt <- tryCatch(
      optim(
        par = em_out$theta,
        fn = obj_fn,
        gr = gr_fn,
        method = "BFGS",
        control = list(reltol = 1e-14, maxit = 500L)
      ),
      error = function(e) NULL
    )
    if (is.null(opt)) {
      next
    }

    # Short polish pass if BFGS stopped before tight gradient norm (< 1e-7)
    g_chk <- eval_cached(opt$par)$grad
    tot_bfgs <- as.integer(opt$counts[["function"]])
    if (is.finite(opt$value) && all(is.finite(g_chk)) && max(abs(g_chk)) > 1e-7) {
      opt2 <- tryCatch(
        optim(
          par = opt$par,
          fn = obj_fn,
          gr = gr_fn,
          method = "BFGS",
          control = list(reltol = 1e-15, maxit = 200L)
        ),
        error = function(e) NULL
      )
      if (!is.null(opt2) && is.finite(opt2$value) && opt2$value <= opt$value) {
        opt <- opt2
        tot_bfgs <- tot_bfgs + as.integer(opt2$counts[["function"]])
      }
    }

    ll_r <- -opt$value
    if (is.finite(ll_r) && ll_r > best_ll + 1e-12) {
      best_ll <- ll_r
      best_theta <- opt$par
      best_em <- em_out$em_iterations
      best_bfgs <- tot_bfgs
      best_conv <- (opt$convergence == 0L)
    }
  }

  if (is.null(best_theta)) {
    stop("ALDVMM optimization failed across all restarts.")
  }

  theta_hat <- aldvmm_canonicalize(best_theta, x, c_comp)

  # Central finite difference of exact analytical gradient for observed information H
  eps_cbrt <- .Machine$double.eps^(1.0 / 3.0)
  compute_h_obs <- function(th_vec) {
    h_raw <- matrix(0.0, nrow = k, ncol = k)
    for (j in seq_len(k)) {
      hj <- eps_cbrt * max(1.0, abs(th_vec[j]))
      th_p <- th_vec
      th_m <- th_vec
      th_p[j] <- th_p[j] + hj
      th_m[j] <- th_m[j] - hj
      gp <- aldvmm_ll_grad(th_p, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = FALSE)$grad
      gm <- aldvmm_ll_grad(th_m, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = FALSE)$grad
      h_raw[, j] <- -(gp - gm) / (2.0 * hj)
    }
    0.5 * (h_raw + t(h_raw))
  }

  # Damped Newton-Raphson polish when BFGS reltol stops above tight gradient norm
  cur_ev <- aldvmm_ll_grad(theta_hat, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = FALSE)
  for (nr_step in seq_len(4L)) {
    g_norm <- max(abs(cur_ev$grad))
    if (!is.finite(g_norm) || g_norm <= 1e-11) {
      break
    }
    h_try <- compute_h_obs(theta_hat)
    delta <- tryCatch(as.vector(solve(h_try, cur_ev$grad)), error = function(e) NULL)
    if (is.null(delta) || any(!is.finite(delta))) {
      break
    }
    accepted <- FALSE
    ll_tol <- 1e-11 * max(1.0, abs(cur_ev$ll))
    for (alpha in c(1.0, 0.5, 0.25, 0.125)) {
      th_cand <- theta_hat + alpha * delta
      ev_cand <- aldvmm_ll_grad(th_cand, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = FALSE)
      if (is.finite(ev_cand$ll) && all(is.finite(ev_cand$grad)) &&
          ev_cand$ll >= cur_ev$ll - ll_tol && max(abs(ev_cand$grad)) < 0.9 * g_norm) {
        theta_hat <- th_cand
        cur_ev <- ev_cand
        accepted <- TRUE
        break
      }
    }
    if (!accepted) {
      break
    }
  }

  theta_hat <- aldvmm_canonicalize(theta_hat, x, c_comp)
  final_eval <- aldvmm_ll_grad(theta_hat, y, x, w, idx_lo, idx_in, idx_hi, c_comp, psi1, psi2, need_scores = TRUE)
  ll <- final_eval$ll
  grad <- final_eval$grad
  scores <- final_eval$scores

  h_obs <- compute_h_obs(theta_hat)
  j_meat <- crossprod(scores)

  vcov_hess <- solve(h_obs)
  vcov_sw <- vcov_hess %*% j_meat %*% vcov_hess
  vcov_sw_dof <- (n / (n - k)) * vcov_sw

  se_hess <- sqrt(pmax(0.0, diag(vcov_hess)))
  se_sw <- sqrt(pmax(0.0, diag(vcov_sw)))
  se_sw_dof <- sqrt(pmax(0.0, diag(vcov_sw_dof)))

  fitted <- aldvmm_expected_utility(theta_hat, x, w, c_comp, psi1, psi2, ymax)
  aic <- -2.0 * ll + 2.0 * k
  bic <- -2.0 * ll + k * log(n)

  unp <- aldvmm_unpack(theta_hat, c_comp, p, q)
  list(
    n_obs = as.integer(n),
    n_components = as.integer(c_comp),
    n_params = as.integer(k),
    converged = isTRUE(best_conv),
    em_iterations = as.integer(best_em),
    bfgs_iterations = as.integer(best_bfgs),
    grad_inf_norm = max(abs(grad)),
    log_likelihood = ll,
    aic = aic,
    bic = bic,
    theta = as_json_array(as.numeric(theta_hat)),
    betas = unp$betas,
    log_sigmas = as_json_array(as.numeric(unp$log_sigmas)),
    sigmas = as_json_array(as.numeric(exp(unp$log_sigmas))),
    deltas = unp$deltas,
    std_errors_hessian = as_json_array(as.numeric(se_hess)),
    std_errors_sandwich = as_json_array(as.numeric(se_sw)),
    std_errors_sandwich_dof = as_json_array(as.numeric(se_sw_dof)),
    fitted_mean = mean(fitted),
    fitted_first_10 = as_json_array(as.numeric(fitted[1L:min(10L, length(fitted))]))
  )
}

load_aldvmm_csv <- function(path) {
  df <- read_csv_fast(path)
  y <- as.numeric(df$y)
  cols <- names(df)
  x_cols <- grep("^x[0-9]", cols, value = TRUE)
  w_cols <- grep("^w[0-9]", cols, value = TRUE)
  n <- length(y)
  x <- cbind(1.0, as.matrix(df[, x_cols, drop = FALSE]))
  w <- cbind(1.0, as.matrix(df[, w_cols, drop = FALSE]))
  storage.mode(x) <- "double"
  storage.mode(w) <- "double"
  colnames(x) <- NULL
  colnames(w) <- NULL
  list(y = y, x = x, w = w)
}

run_aldvmm_benchmark <- function(path, max_runs = 1L, n_restarts = 5L,
                                 single_run_cap_ms = 15000.0, total_cap_ms = 40000.0) {
  t_io <- proc.time()[["elapsed"]]
  dat <- load_aldvmm_csv(path)
  io_ms <- (proc.time()[["elapsed"]] - t_io) * 1000.0

  timings <- numeric(0L)
  fit <- NULL
  cum_ms <- 0.0
  for (r in seq_len(max_runs)) {
    t0 <- proc.time()[["elapsed"]]
    fit <- fit_aldvmm_r(dat$y, dat$x, dat$w, c_comp = 3L, n_restarts = n_restarts)
    elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
    timings <- c(timings, elapsed_ms)
    cum_ms <- cum_ms + elapsed_ms
    if (r == 1L && elapsed_ms > single_run_cap_ms) {
      break
    }
    if (cum_ms >= total_cap_ms) {
      break
    }
  }

  list(
    input = path,
    runs = as.integer(length(timings)),
    io_ms = io_ms,
    runs_ms = as_json_array(timings),
    median_ms = median(timings),
    cold_ms = io_ms + timings[1L],
    fit = fit
  )
}

# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

main <- function() {
  ref_checks <- compute_reference_checks()

  parity_res <- run_aldvmm_benchmark(
    file.path(DATA_DIR, "parity.csv"),
    max_runs = 1L,
    n_restarts = 5L
  )

  scale_res <- run_aldvmm_benchmark(
    file.path(DATA_DIR, "scale.csv"),
    max_runs = 3L,
    n_restarts = 5L,
    single_run_cap_ms = 15000.0,
    total_cap_ms = 40000.0
  )

  eq5d_path <- file.path(DATA_DIR, "eq5d_states.csv")
  eq5d_res <- if (file.exists(eq5d_path)) run_eq5d_batch_benchmark(eq5d_path, runs = 3L) else NULL

  daly_path <- file.path(DATA_DIR, "daly_20x50.csv")
  daly_res <- if (file.exists(daly_path)) run_daly_benchmark(daly_path, n_draws = 10000L, runs = 1L) else NULL

  # Flat parity_metrics matching python_results.json keys for compare_parity.py
  p_fit <- parity_res$fit
  parity_metrics <- list(
    log_likelihood = p_fit$log_likelihood,
    aic = p_fit$aic,
    bic = p_fit$bic,
    theta = p_fit$theta,
    betas = p_fit$betas,
    log_sigmas = p_fit$log_sigmas,
    sigmas = p_fit$sigmas,
    deltas = p_fit$deltas,
    std_errors_hessian = p_fit$std_errors_hessian,
    std_errors_sandwich = p_fit$std_errors_sandwich,
    std_errors_sandwich_dof = p_fit$std_errors_sandwich_dof,
    fitted_mean = p_fit$fitted_mean,
    fitted_first_10 = p_fit$fitted_first_10,
    grad_inf_norm = p_fit$grad_inf_norm,
    converged = p_fit$converged,
    eq5d5l = ref_checks$eq5d5l,
    life_table = ref_checks$life_table
  )
  if (!is.null(daly_res)) {
    parity_metrics$daly_total_population <- daly_res$deterministic$total_population
    parity_metrics$daly_total_yll <- daly_res$deterministic$total_yll
    parity_metrics$daly_total_yld <- daly_res$deterministic$total_yld
    parity_metrics$daly_total_daly <- daly_res$deterministic$total_daly
    parity_metrics$daly_total_crude_daly_rate_100k <- daly_res$deterministic$total_crude_daly_rate_100k
  }
  parity_metrics$reference_checks <- ref_checks
  parity_metrics$parity_aldvmm <- parity_res
  if (!is.null(eq5d_res)) {
    parity_metrics$eq5d_3125 <- eq5d_res
  }
  if (!is.null(daly_res)) {
    parity_metrics$daly_20x50 <- daly_res
  }

  results <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_metrics,
    parity_ms = parity_res$median_ms,
    scale_ms_median = scale_res$median_ms,
    scale_runs_ms = scale_res$runs_ms,
    scale_n = as.integer(scale_res$fit$n_obs),
    reference_checks = ref_checks,
    parity_aldvmm = parity_res,
    scale_aldvmm = scale_res
  )
  if (!is.null(eq5d_res)) {
    results$eq5d_3125 <- eq5d_res
  }
  if (!is.null(daly_res)) {
    results$daly_20x50 <- daly_res
  }

  dir.create(dirname(OUT_PATH), recursive = TRUE, showWarnings = FALSE)
  tmp_out <- paste0(OUT_PATH, ".tmp.", Sys.getpid())
  json_txt <- paste0(to_json(results, 0L), "\n")
  writeLines(json_txt, con = tmp_out, useBytes = TRUE, sep = "")
  if (!file.rename(tmp_out, OUT_PATH)) {
    file.copy(tmp_out, OUT_PATH, overwrite = TRUE)
    unlink(tmp_out)
  }

  summary_msg <- list(
    output = OUT_PATH,
    engine = "R",
    r_version = R.version.string,
    parity_ms = parity_res$median_ms,
    parity_ll = parity_res$fit$log_likelihood,
    parity_grad_inf = parity_res$fit$grad_inf_norm,
    scale_n = as.integer(scale_res$fit$n_obs),
    scale_runs = scale_res$runs,
    scale_ms_median = scale_res$median_ms,
    scale_ll = scale_res$fit$log_likelihood,
    daly_20x50_mc_ms = if (!is.null(daly_res)) daly_res$median_ms else NULL
  )
  cat(to_json(summary_msg, 0L), "\n", sep = "")
}

main()
