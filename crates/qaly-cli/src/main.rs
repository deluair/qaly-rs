//! Zero-dependency production CLI (`qaly`) for `qaly-core`.
//!
//! Supports:
//! - `estimate --input <csv> [--output <json>] [--threads N]`
//! - `parity   --input <csv> [--output <json>] [--threads N]`
//! - `bench    --input <csv> [--runs 3] [--threads N] [--output <json>]`
//! - `demo     [--threads N]`
//! - `tariffs`, `score`, `ref-lt`, `aldvmm`, `daly`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use qaly_core::io::{
    aldvmm_fit_to_json, daly_report_to_json, eq5d_summary_to_json, json_escape_string,
    json_format_f64, json_format_f64_array, life_table_to_json, mc_daly_report_to_json,
    read_cdc_places_csv, read_csv_file, read_usaleep_csv, CsvTable,
};
use qaly_core::linalg::{
    log_sum_exp, quantile_type7_sorted, summary_mean_sd_ui95_unsorted, WelfordAccumulator,
};
use qaly_core::rng::Xoshiro256PlusPlus;
use qaly_core::{
    all_3125_states, build_abridged_life_table, compute_daly_deterministic,
    compute_daly_monte_carlo, compute_qaly_trapezoidal, fit_aldvmm, gbd_2010_reference_life_table,
    score_batch_with_threads, score_state, standard_20_age_groups, summarize_utilities, AgeGroup,
    AldvmmConfig, AldvmmFit, AldvmmParams, CauseAgeInput, CdcPlacesRecord, ComorbidityMethod,
    CountryTariff, DalyReport, DiscountingConfig, Eq5dSummary, HealthState, LifeTableInputRow,
    LifeTableVarianceMethod, Matrix, MonteCarloConfig, MonteCarloDalyReport, QalyError, QalyResult,
    QalyTrajectory, UsaleepTractRecord, ValueSet,
};

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
}

fn print_usage() {
    println!(
        "qaly {} — Health Utility Mapping (EQ-5D-5L, ALDVMM MLE) & GBD Burden of Disease (YLL/YLD/DALY)\n\
         \n\
         USAGE:\n\
         \tqaly <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
         \testimate --input PATH [--output JSON] [--threads N] [--mode auto|aldvmm|daly|eq5d|usaleep|places]\n\
         \t         Run primary estimator on CSV data, write JSON, and print estimates + elapsed_ms\n\
         \tparity   --input PATH [--output JSON] [--threads N]\n\
         \t         Run exact parity suite on parity CSV and write full machine-readable JSON\n\
         \tbench    --input PATH [--runs 3] [--threads N] [--output JSON]\n\
         \t         Run cold + warm end-to-end timing and report median_ms + key estimates\n\
         \tdemo     [--threads N]\n\
         \t         Run self-contained synthetic benchmark across EQ-5D-5L, ALDVMM MLE, and GBD 10k MC\n\
         \n\
         UTILITY COMMANDS:\n\
         \ttariffs [--country us|uk|de]                     Print verified EQ-5D-5L tariff bounds\n\
         \tscore   --country us|uk|de --state CODE          Score a 5-digit EQ-5D-5L health state\n\
         \tref-lt                                           Print GBD 2010 standard reference life table\n\
         \taldvmm  --csv PATH --y COL --x C1,C2... [OPTS]   Direct ALDVMM mixture MLE\n\
         \tdaly    --csv PATH [--draws N] [--threads N]     Direct GBD YLL/YLD/DALY (+ MC UIs)\n\
         \t--help | -h                                      Show this help message\n\
         \t--version | -V                                   Print version",
        env!("CARGO_PKG_VERSION")
    );
}

fn write_json_output(output_path: Option<&str>, json: &str) -> QalyResult<()> {
    if let Some(path_str) = output_path {
        let path = Path::new(path_str);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, format!("{json}\n"))?;
    }
    println!("{json}");
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatasetMode {
    Auto,
    Aldvmm,
    Daly,
    Eq5d,
    Usaleep,
    Places,
}

impl DatasetMode {
    fn from_str(s: &str) -> QalyResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "aldvmm" => Ok(Self::Aldvmm),
            "daly" | "gbd" => Ok(Self::Daly),
            "eq5d" | "eq5d5l" => Ok(Self::Eq5d),
            "usaleep" => Ok(Self::Usaleep),
            "places" => Ok(Self::Places),
            other => Err(QalyError::InvalidParameter {
                name: "--mode",
                detail: format!(
                    "unknown mode `{other}` (expected auto|aldvmm|daly|eq5d|usaleep|places)"
                ),
            }),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Aldvmm => "aldvmm",
            Self::Daly => "daly",
            Self::Eq5d => "eq5d",
            Self::Usaleep => "usaleep",
            Self::Places => "places",
        }
    }
}

#[derive(Debug, Clone)]
struct CliRunOptions {
    input: Option<String>,
    output: Option<String>,
    threads: Option<usize>,
    runs: usize,
    mode: DatasetMode,
    y_col: Option<String>,
    x_cols: Vec<String>,
    w_cols: Vec<String>,
    no_intercept: bool,
    components: Option<usize>,
    country: Option<CountryTariff>,
    lower_limit: Option<Option<f64>>,
    upper_gap: Option<f64>,
    restarts: Option<usize>,
    seed: Option<u64>,
    draws: Option<usize>,
    comorbidity: ComorbidityMethod,
}

impl Default for CliRunOptions {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            threads: None,
            runs: 3,
            mode: DatasetMode::Auto,
            y_col: None,
            x_cols: Vec::new(),
            w_cols: Vec::new(),
            no_intercept: false,
            components: None,
            country: None,
            lower_limit: None,
            upper_gap: None,
            restarts: None,
            seed: None,
            draws: None,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
        }
    }
}

fn parse_run_options(args: &[String]) -> QalyResult<CliRunOptions> {
    let mut opts = CliRunOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "--csv" if i + 1 < args.len() => {
                opts.input = Some(args[i + 1].clone());
                i += 2;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                opts.output = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" | "-t" if i + 1 < args.len() => {
                let t = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--threads",
                        detail: format!("invalid integer `{}`", args[i + 1]),
                    })?;
                if t == 0 {
                    return Err(QalyError::InvalidParameter {
                        name: "--threads",
                        detail: "thread count must be >= 1".to_string(),
                    });
                }
                opts.threads = Some(t);
                i += 2;
            }
            "--runs" if i + 1 < args.len() => {
                let r = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--runs",
                        detail: format!("invalid integer `{}`", args[i + 1]),
                    })?;
                if r == 0 {
                    return Err(QalyError::InvalidParameter {
                        name: "--runs",
                        detail: "runs must be >= 1".to_string(),
                    });
                }
                opts.runs = r;
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                opts.mode = DatasetMode::from_str(&args[i + 1])?;
                i += 2;
            }
            "--y" if i + 1 < args.len() => {
                opts.y_col = Some(args[i + 1].clone());
                i += 2;
            }
            "--x" if i + 1 < args.len() => {
                opts.x_cols = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--w" if i + 1 < args.len() => {
                opts.w_cols = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--no-intercept" => {
                opts.no_intercept = true;
                i += 1;
            }
            "--components" if i + 1 < args.len() => {
                let c = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--components",
                        detail: format!("invalid integer `{}`", args[i + 1]),
                    })?;
                opts.components = Some(c);
                i += 2;
            }
            "--country" if i + 1 < args.len() => {
                opts.country = Some(CountryTariff::from_code(&args[i + 1])?);
                i += 2;
            }
            "--lower" if i + 1 < args.len() => {
                let raw = args[i + 1].trim();
                let parsed = if raw.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(
                        raw.parse::<f64>()
                            .map_err(|_| QalyError::InvalidParameter {
                                name: "--lower",
                                detail: format!("invalid f64 `{raw}`"),
                            })?,
                    )
                };
                opts.lower_limit = Some(parsed);
                i += 2;
            }
            "--upper-gap" if i + 1 < args.len() => {
                let v = args[i + 1]
                    .parse::<f64>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--upper-gap",
                        detail: format!("invalid f64 `{}`", args[i + 1]),
                    })?;
                opts.upper_gap = Some(v);
                i += 2;
            }
            "--restarts" if i + 1 < args.len() => {
                let r = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--restarts",
                        detail: format!("invalid integer `{}`", args[i + 1]),
                    })?;
                opts.restarts = Some(r);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                let s = args[i + 1]
                    .parse::<u64>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--seed",
                        detail: format!("invalid u64 `{}`", args[i + 1]),
                    })?;
                opts.seed = Some(s);
                i += 2;
            }
            "--draws" if i + 1 < args.len() => {
                let d = args[i + 1]
                    .parse::<usize>()
                    .map_err(|_| QalyError::InvalidParameter {
                        name: "--draws",
                        detail: format!("invalid integer `{}`", args[i + 1]),
                    })?;
                opts.draws = Some(d);
                i += 2;
            }
            "--comorbidity" if i + 1 < args.len() => {
                opts.comorbidity = match args[i + 1].trim().to_ascii_lowercase().as_str() {
                    "none" => ComorbidityMethod::None,
                    "analytical" => ComorbidityMethod::AnalyticalMultiplicative,
                    "microsim" => ComorbidityMethod::Microsimulation {
                        n_simulants: 40_000,
                    },
                    other => {
                        return Err(QalyError::InvalidParameter {
                            name: "--comorbidity",
                            detail: format!(
                                "unknown method `{other}` (expected none|analytical|microsim)"
                            ),
                        });
                    }
                };
                i += 2;
            }
            other => {
                return Err(QalyError::InvalidParameter {
                    name: "flag",
                    detail: format!("unrecognized or incomplete option `{other}`"),
                });
            }
        }
    }
    Ok(opts)
}

fn has_col_ci(headers: &[String], name: &str) -> bool {
    headers.iter().any(|h| h.eq_ignore_ascii_case(name))
}

fn find_col_ci(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for &cand in candidates {
        if let Some(pos) = headers.iter().position(|h| h.eq_ignore_ascii_case(cand)) {
            return Some(pos);
        }
    }
    None
}

fn detect_dataset_mode(headers: &[String]) -> DatasetMode {
    if has_col_ci(headers, "tract_fips_10") && has_col_ci(headers, "le_birth_yr") {
        return DatasetMode::Usaleep;
    }
    if has_col_ci(headers, "measure_id")
        && has_col_ci(headers, "data_value")
        && has_col_ci(headers, "total_population")
    {
        return DatasetMode::Places;
    }
    if has_col_ci(headers, "cause_id")
        && has_col_ci(headers, "deaths")
        && has_col_ci(headers, "prevalence")
        && has_col_ci(headers, "disability_weight")
    {
        return DatasetMode::Daly;
    }
    if find_col_ci(
        headers,
        &["y", "utility", "eq5d", "eq5d_utility", "eq5d5l", "score"],
    )
    .is_some()
    {
        return DatasetMode::Aldvmm;
    }
    if has_col_ci(headers, "state")
        || has_col_ci(headers, "state_code")
        || (has_col_ci(headers, "mo")
            && has_col_ci(headers, "sc")
            && has_col_ci(headers, "ua")
            && has_col_ci(headers, "pd")
            && has_col_ci(headers, "ad"))
    {
        return DatasetMode::Eq5d;
    }
    DatasetMode::Aldvmm
}

struct LoadedAldvmm {
    y: Vec<f64>,
    x: Matrix,
    w: Matrix,
    config: AldvmmConfig,
    x_names: Vec<String>,
    w_names: Vec<String>,
}

fn is_prefixed_cov_col(name: &str, prefix: char) -> bool {
    let lower = name.to_ascii_lowercase();
    let mut chars = lower.chars();
    matches!(
        (chars.next(), chars.next()),
        (Some(c), Some(d)) if c == prefix && (d.is_ascii_digit() || d == '_')
    )
}

fn is_ignored_meta_col(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "id" | "obs_id"
            | "row_id"
            | "index"
            | "component"
            | "true_component"
            | "class"
            | "latent_class"
            | "state"
            | "state_code"
    )
}

fn load_aldvmm_from_table(table: &CsvTable, opts: &CliRunOptions) -> QalyResult<LoadedAldvmm> {
    let n = table.rows.len();
    if n == 0 {
        return Err(QalyError::EmptyInput {
            context: "load_aldvmm_from_table",
        });
    }

    let y_idx = match &opts.y_col {
        Some(name) => table.column_index(name)?,
        None => find_col_ci(
            &table.headers,
            &["y", "utility", "eq5d", "eq5d_utility", "eq5d5l", "score"],
        )
        .ok_or_else(|| QalyError::ParseError {
            line: 1,
            detail: "could not auto-detect outcome column (expected y/utility/eq5d or pass --y)"
                .to_string(),
        })?,
    };

    let w_idxs: Vec<usize> = if !opts.w_cols.is_empty() {
        let mut out = Vec::with_capacity(opts.w_cols.len());
        for c in &opts.w_cols {
            out.push(table.column_index(c)?);
        }
        out
    } else {
        table
            .headers
            .iter()
            .enumerate()
            .filter(|&(idx, name)| idx != y_idx && is_prefixed_cov_col(name, 'w'))
            .map(|(idx, _)| idx)
            .collect()
    };

    let x_idxs: Vec<usize> = if !opts.x_cols.is_empty() {
        let mut out = Vec::with_capacity(opts.x_cols.len());
        for c in &opts.x_cols {
            out.push(table.column_index(c)?);
        }
        out
    } else {
        let prefixed_x: Vec<usize> = table
            .headers
            .iter()
            .enumerate()
            .filter(|&(idx, name)| idx != y_idx && is_prefixed_cov_col(name, 'x'))
            .map(|(idx, _)| idx)
            .collect();
        if !prefixed_x.is_empty() {
            prefixed_x
        } else {
            table
                .headers
                .iter()
                .enumerate()
                .filter(|&(idx, name)| {
                    idx != y_idx && !w_idxs.contains(&idx) && !is_ignored_meta_col(name)
                })
                .map(|(idx, _)| idx)
                .collect()
        }
    };

    let mut y = Vec::with_capacity(n);
    for r in 0..n {
        y.push(table.parse_f64(r, y_idx)?);
    }

    let col_is_all_ones = |col_idx: usize| -> QalyResult<bool> {
        for r in 0..n {
            if (table.parse_f64(r, col_idx)? - 1.0).abs() > 1e-12 {
                return Ok(false);
            }
        }
        Ok(true)
    };

    let mut x_has_const = false;
    for &col_idx in &x_idxs {
        if col_is_all_ones(col_idx)? {
            x_has_const = true;
            break;
        }
    }
    let mut w_has_const = false;
    for &col_idx in &w_idxs {
        if col_is_all_ones(col_idx)? {
            w_has_const = true;
            break;
        }
    }

    let add_x_intercept = !opts.no_intercept && !x_has_const;
    let add_w_intercept = !w_has_const;
    let p = x_idxs.len() + usize::from(add_x_intercept);
    let q = w_idxs.len() + usize::from(add_w_intercept);
    if p == 0 {
        return Err(QalyError::InvalidParameter {
            name: "--x",
            detail: "at least one covariate column or intercept is required".to_string(),
        });
    }

    let mut x_names = Vec::with_capacity(p);
    if add_x_intercept {
        x_names.push("intercept".to_string());
    }
    for &ci in &x_idxs {
        x_names.push(table.headers[ci].clone());
    }
    let mut w_names = Vec::with_capacity(q);
    if add_w_intercept {
        w_names.push("intercept".to_string());
    }
    for &ci in &w_idxs {
        w_names.push(table.headers[ci].clone());
    }

    let mut x_data = Vec::with_capacity(n * p);
    let mut w_data = Vec::with_capacity(n * q);
    for r in 0..n {
        if add_x_intercept {
            x_data.push(1.0);
        }
        for &ci in &x_idxs {
            x_data.push(table.parse_f64(r, ci)?);
        }
        if add_w_intercept {
            w_data.push(1.0);
        }
        for &ci in &w_idxs {
            w_data.push(table.parse_f64(r, ci)?);
        }
    }

    let mut cfg = AldvmmConfig {
        n_components: opts.components.unwrap_or(3),
        n_threads: opts.threads,
        ..AldvmmConfig::default()
    };
    if let Some(restarts) = opts.restarts {
        cfg.n_restarts = restarts;
    }
    if let Some(seed) = opts.seed {
        cfg.seed = seed;
    }
    if let Some(country) = opts.country {
        let vs = ValueSet::for_country(country);
        cfg.lower_limit = Some(vs.min_value);
        cfg.upper_gap_limit = vs.next_best_value;
        cfg.full_health_value = vs.full_health_value;
    }
    if let Some(lo) = opts.lower_limit {
        cfg.lower_limit = lo;
    }
    if let Some(ug) = opts.upper_gap {
        cfg.upper_gap_limit = ug;
    }

    // If neither country nor explicit bounds were supplied, ensure observed y fits the default US
    // tariff bounds; otherwise auto-adapt to UK/Germany tariffs or gap-free censoring cleanly.
    if opts.country.is_none() && opts.lower_limit.is_none() && opts.upper_gap.is_none() {
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut max_below_one = f64::NEG_INFINITY;
        for &yi in &y {
            if yi < y_min {
                y_min = yi;
            }
            if yi > y_max {
                y_max = yi;
            }
            if yi < 1.0 - 1e-10 && yi > max_below_one {
                max_below_one = yi;
            }
        }
        let fits = |lo: f64, hi_gap: f64| -> bool {
            y_min >= lo - 1e-9
                && y_max <= 1.0 + 1e-9
                && (max_below_one == f64::NEG_INFINITY || max_below_one <= hi_gap + 1e-9)
        };
        if fits(-0.573, 0.943) {
            cfg.lower_limit = Some(-0.573);
            cfg.upper_gap_limit = 0.943;
        } else if fits(-0.285, 0.950) {
            cfg.lower_limit = Some(-0.285);
            cfg.upper_gap_limit = 0.950;
        } else if fits(-0.661, 0.974) {
            cfg.lower_limit = Some(-0.661);
            cfg.upper_gap_limit = 0.974;
        } else {
            cfg.lower_limit = Some(y_min);
            cfg.full_health_value = y_max.max(1.0);
            cfg.upper_gap_limit = cfg.full_health_value;
        }
    }

    Ok(LoadedAldvmm {
        y,
        x: Matrix::from_row_major(n, p, x_data)?,
        w: Matrix::from_row_major(n, q, w_data)?,
        config: cfg,
        x_names,
        w_names,
    })
}

struct LoadedDaly {
    age_groups: Vec<AgeGroup>,
    inputs: Vec<CauseAgeInput>,
    has_uncertainty: bool,
}

fn load_daly_from_table(table: &CsvTable) -> QalyResult<LoadedDaly> {
    let c_cause_id = table.column_index("cause_id")?;
    let c_cause_name = table.column_index("cause_name").ok();
    let c_age_idx = table.column_index("age_index")?;
    let c_age_label = table.column_index("age_label").ok();
    let c_age_start = table.column_index("age_start").ok();
    let c_width = table.column_index("width").ok();
    let c_ax = table.column_index("default_ax").ok();
    let c_pop = table.column_index("population")?;
    let c_deaths = table.column_index("deaths")?;
    let c_deaths_se = table.column_index("deaths_se").ok();
    let c_prev = table.column_index("prevalence")?;
    let c_prev_se = table.column_index("prevalence_se").ok();
    let c_dw = table.column_index("disability_weight")?;
    let c_dw_se = table.column_index("disability_weight_se").ok();
    let c_rem_le_se = table.column_index("remaining_le_se").ok();

    let default_groups = standard_20_age_groups();
    let mut age_map: BTreeMap<usize, AgeGroup> = BTreeMap::new();
    let mut inputs = Vec::with_capacity(table.rows.len());
    let mut has_uncertainty = false;

    for r in 0..table.rows.len() {
        let cause_id_raw = table.parse_i64(r, c_cause_id)?;
        let cause_id = usize::try_from(cause_id_raw).map_err(|_| QalyError::ParseError {
            line: r + 2,
            detail: format!("negative cause_id `{cause_id_raw}`"),
        })?;
        let cause_name = match c_cause_name {
            Some(c) => table.get_str(r, c)?.to_string(),
            None => format!("Cause_{cause_id:02}"),
        };
        let age_index_raw = table.parse_i64(r, c_age_idx)?;
        let age_index = usize::try_from(age_index_raw).map_err(|_| QalyError::ParseError {
            line: r + 2,
            detail: format!("negative age_index `{age_index_raw}`"),
        })?;
        let fallback_ag = default_groups.get(age_index);

        let age_label = match c_age_label {
            Some(c) => table.get_str(r, c)?.to_string(),
            None => fallback_ag
                .map(|g| g.label.clone())
                .unwrap_or_else(|| format!("Age_{age_index}")),
        };
        let age_start = match c_age_start {
            Some(c) => table.parse_f64(r, c)?,
            None => fallback_ag
                .map(|g| g.age_start)
                .unwrap_or((age_index as f64) * 5.0),
        };
        let width = match c_width {
            Some(cw) => {
                let s = table.get_str(r, cw)?;
                if s.is_empty() || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("inf") {
                    None
                } else {
                    Some(table.parse_f64(r, cw)?)
                }
            }
            None => fallback_ag.map(|g| g.width).unwrap_or(Some(5.0)),
        };
        let default_ax = match c_ax {
            Some(c) => table.parse_f64(r, c)?,
            None => fallback_ag.map(|g| g.default_ax).unwrap_or(2.5),
        };
        age_map.entry(age_index).or_insert_with(|| AgeGroup {
            index: age_index,
            label: age_label,
            age_start,
            width,
            default_ax,
        });

        let deaths_se = match c_deaths_se {
            Some(c) => table.parse_f64(r, c)?,
            None => 0.0,
        };
        let prevalence_se = match c_prev_se {
            Some(c) => table.parse_f64(r, c)?,
            None => 0.0,
        };
        let disability_weight_se = match c_dw_se {
            Some(c) => table.parse_f64(r, c)?,
            None => 0.0,
        };
        let remaining_le_se = match c_rem_le_se {
            Some(c) => table.parse_f64(r, c)?,
            None => 0.0,
        };
        if deaths_se > 0.0
            || prevalence_se > 0.0
            || disability_weight_se > 0.0
            || remaining_le_se > 0.0
        {
            has_uncertainty = true;
        }

        inputs.push(CauseAgeInput {
            cause_id,
            cause_name,
            age_index,
            population: table.parse_f64(r, c_pop)?,
            deaths: table.parse_f64(r, c_deaths)?,
            deaths_se,
            prevalence: table.parse_f64(r, c_prev)?,
            prevalence_se,
            disability_weight: table.parse_f64(r, c_dw)?,
            disability_weight_se,
            mean_age_at_death: None,
            remaining_le_se,
        });
    }

    Ok(LoadedDaly {
        age_groups: age_map.into_values().collect(),
        inputs,
        has_uncertainty,
    })
}

fn load_eq5d_states_from_table(table: &CsvTable) -> QalyResult<Vec<HealthState>> {
    let n = table.rows.len();
    if n == 0 {
        return Err(QalyError::EmptyInput {
            context: "load_eq5d_states_from_table",
        });
    }
    let mut states = Vec::with_capacity(n);
    if let Some(c_state) = find_col_ci(&table.headers, &["state", "state_code", "eq5d_state"]) {
        for r in 0..n {
            let code = table.parse_i64(r, c_state)?;
            if !(11_111..=55_555).contains(&code) {
                return Err(QalyError::InvalidHealthState {
                    detail: format!("row {} state code {code} outside 11111..=55555", r + 2),
                });
            }
            states.push(HealthState::from_code(code as u32)?);
        }
    } else {
        let c_mo = find_col_ci(&table.headers, &["mo", "mobility"]).ok_or_else(|| {
            QalyError::ParseError {
                line: 1,
                detail: "missing EQ-5D column `mo` or `state`".to_string(),
            }
        })?;
        let c_sc = find_col_ci(&table.headers, &["sc", "self_care"]).ok_or_else(|| {
            QalyError::ParseError {
                line: 1,
                detail: "missing EQ-5D column `sc`".to_string(),
            }
        })?;
        let c_ua = find_col_ci(&table.headers, &["ua", "usual_activities"]).ok_or_else(|| {
            QalyError::ParseError {
                line: 1,
                detail: "missing EQ-5D column `ua`".to_string(),
            }
        })?;
        let c_pd = find_col_ci(&table.headers, &["pd", "pain_discomfort"]).ok_or_else(|| {
            QalyError::ParseError {
                line: 1,
                detail: "missing EQ-5D column `pd`".to_string(),
            }
        })?;
        let c_ad = find_col_ci(&table.headers, &["ad", "anxiety_depression"]).ok_or_else(|| {
            QalyError::ParseError {
                line: 1,
                detail: "missing EQ-5D column `ad`".to_string(),
            }
        })?;
        let parse_level = |row_idx: usize, col_idx: usize, dim: &str| -> QalyResult<u8> {
            let raw = table.parse_i64(row_idx, col_idx)?;
            u8::try_from(raw).map_err(|_| QalyError::InvalidHealthState {
                detail: format!(
                    "row {} dimension {dim} level {raw} outside 1..=5",
                    row_idx + 2
                ),
            })
        };
        for r in 0..n {
            let mo = parse_level(r, c_mo, "MO")?;
            let sc = parse_level(r, c_sc, "SC")?;
            let ua = parse_level(r, c_ua, "UA")?;
            let pd = parse_level(r, c_pd, "PD")?;
            let ad = parse_level(r, c_ad, "AD")?;
            states.push(HealthState::new(mo, sc, ua, pd, ad)?);
        }
    }
    Ok(states)
}

/// Real empirical CDC USALEEP tract-level life-expectancy & GBD 2010 normative gap analysis
/// with multi-threaded 10,000-draw Monte Carlo uncertainty propagation.
struct UsaleepAnalysis {
    n_tracts: usize,
    n_states: usize,
    e0_mean: f64,
    e0_sd: f64,
    e0_min: f64,
    e0_q25: f64,
    e0_median: f64,
    e0_q75: f64,
    e0_max: f64,
    se_mean: f64,
    gbd2010_gap_mean: f64,
    mc_draws: usize,
    mc_e0_mean: f64,
    mc_e0_ui_lower_95: f64,
    mc_e0_ui_upper_95: f64,
    mc_gap_mean: f64,
    mc_gap_ui_lower_95: f64,
    mc_gap_ui_upper_95: f64,
}

fn analyze_usaleep_records(
    records: &[UsaleepTractRecord],
    n_draws: usize,
    seed: u64,
    n_threads: usize,
) -> QalyResult<UsaleepAnalysis> {
    let n = records.len();
    let ref_e0 = gbd_2010_reference_life_table().remaining_life_expectancy(0.0)?;

    let mut wf_e0 = WelfordAccumulator::new();
    let mut wf_se = WelfordAccumulator::new();
    let mut wf_gap = WelfordAccumulator::new();
    let mut e0_vals = Vec::with_capacity(n);
    let mut se_vals = Vec::with_capacity(n);
    let mut states_seen: BTreeMap<&str, usize> = BTreeMap::new();

    for rec in records {
        wf_e0.push(rec.le_birth_yr)?;
        wf_se.push(rec.se_le_birth_yr)?;
        wf_gap.push((ref_e0 - rec.le_birth_yr).max(0.0))?;
        e0_vals.push(rec.le_birth_yr);
        se_vals.push(rec.se_le_birth_yr);
        *states_seen.entry(rec.state_fips.as_str()).or_insert(0) += 1;
    }

    let mut sorted_e0 = e0_vals.clone();
    sorted_e0.sort_by(f64::total_cmp);

    let draws = n_draws.max(2);
    let workers = n_threads.max(1).min(draws);
    let chunk_size = draws.div_ceil(workers);
    let e0_slice = e0_vals.as_slice();
    let se_slice = se_vals.as_slice();
    let inv_n = 1.0 / (n as f64);

    let mut mc_e0 = vec![0.0_f64; draws];
    let mut mc_gap = vec![0.0_f64; draws];

    if workers <= 1 {
        for r in 0..draws {
            let mut rng = Xoshiro256PlusPlus::from_stream(seed, r as u64);
            let mut s_e0 = 0.0_f64;
            let mut s_gap = 0.0_f64;
            for i in 0..n {
                let draw_e0 = (e0_slice[i] + se_slice[i] * rng.next_standard_normal()).max(0.0);
                s_e0 += draw_e0;
                s_gap += (ref_e0 - draw_e0).max(0.0);
            }
            mc_e0[r] = s_e0 * inv_n;
            mc_gap[r] = s_gap * inv_n;
        }
    } else {
        std::thread::scope(|s| {
            for (c_idx, (e0_ch, gap_ch)) in mc_e0
                .chunks_mut(chunk_size)
                .zip(mc_gap.chunks_mut(chunk_size))
                .enumerate()
            {
                let start_r = c_idx * chunk_size;
                s.spawn(move || {
                    for (local_r, (dst_e0, dst_gap)) in
                        e0_ch.iter_mut().zip(gap_ch.iter_mut()).enumerate()
                    {
                        let r = start_r + local_r;
                        let mut rng = Xoshiro256PlusPlus::from_stream(seed, r as u64);
                        let mut s_e0 = 0.0_f64;
                        let mut s_gap = 0.0_f64;
                        for i in 0..n {
                            let draw_e0 =
                                (e0_slice[i] + se_slice[i] * rng.next_standard_normal()).max(0.0);
                            s_e0 += draw_e0;
                            s_gap += (ref_e0 - draw_e0).max(0.0);
                        }
                        *dst_e0 = s_e0 * inv_n;
                        *dst_gap = s_gap * inv_n;
                    }
                });
            }
        });
    }

    let (mc_e0_mean, _, mc_e0_ui_lower_95, _, mc_e0_ui_upper_95) =
        summary_mean_sd_ui95_unsorted(&mut mc_e0)?;
    let (mc_gap_mean, _, mc_gap_ui_lower_95, _, mc_gap_ui_upper_95) =
        summary_mean_sd_ui95_unsorted(&mut mc_gap)?;

    Ok(UsaleepAnalysis {
        n_tracts: n,
        n_states: states_seen.len(),
        e0_mean: wf_e0.mean().unwrap_or(0.0),
        e0_sd: wf_e0.sample_sd().unwrap_or(0.0),
        e0_min: wf_e0.min().unwrap_or(0.0),
        e0_q25: quantile_type7_sorted(&sorted_e0, 0.25)?,
        e0_median: quantile_type7_sorted(&sorted_e0, 0.50)?,
        e0_q75: quantile_type7_sorted(&sorted_e0, 0.75)?,
        e0_max: wf_e0.max().unwrap_or(0.0),
        se_mean: wf_se.mean().unwrap_or(0.0),
        gbd2010_gap_mean: wf_gap.mean().unwrap_or(0.0),
        mc_draws: draws,
        mc_e0_mean,
        mc_e0_ui_lower_95,
        mc_e0_ui_upper_95,
        mc_gap_mean,
        mc_gap_ui_lower_95,
        mc_gap_ui_upper_95,
    })
}

fn usaleep_analysis_to_json(a: &UsaleepAnalysis) -> String {
    format!(
        "{{\"n_tracts\":{},\"n_states\":{},\"e0_mean\":{},\"e0_sd\":{},\"e0_min\":{},\"e0_q25\":{},\"e0_median\":{},\"e0_q75\":{},\"e0_max\":{},\"se_mean\":{},\"gbd2010_yll_gap_mean\":{},\"mc_draws\":{},\"mc_e0_mean\":{},\"mc_e0_ui_lower_95\":{},\"mc_e0_ui_upper_95\":{},\"mc_gap_mean\":{},\"mc_gap_ui_lower_95\":{},\"mc_gap_ui_upper_95\":{}}}",
        a.n_tracts,
        a.n_states,
        json_format_f64(a.e0_mean),
        json_format_f64(a.e0_sd),
        json_format_f64(a.e0_min),
        json_format_f64(a.e0_q25),
        json_format_f64(a.e0_median),
        json_format_f64(a.e0_q75),
        json_format_f64(a.e0_max),
        json_format_f64(a.se_mean),
        json_format_f64(a.gbd2010_gap_mean),
        a.mc_draws,
        json_format_f64(a.mc_e0_mean),
        json_format_f64(a.mc_e0_ui_lower_95),
        json_format_f64(a.mc_e0_ui_upper_95),
        json_format_f64(a.mc_gap_mean),
        json_format_f64(a.mc_gap_ui_lower_95),
        json_format_f64(a.mc_gap_ui_upper_95),
    )
}

/// Converts real empirical CDC PLACES / ACS tract records into population-aggregated
/// GBD cause-age inputs for real-data prevalence/YLD + Monte Carlo UI estimation.
fn build_places_daly_inputs(records: &[CdcPlacesRecord]) -> (Vec<AgeGroup>, Vec<CauseAgeInput>) {
    // Aggregate by measure_id using population-weighted prevalence and pooled ACS SE.
    struct MeasureAgg {
        n_rows: usize,
        pop_sum: f64,
        weighted_prev_sum: f64,
        weighted_var_sum: f64,
    }
    let mut by_measure: BTreeMap<&str, MeasureAgg> = BTreeMap::new();
    for rec in records {
        let pop = rec.total_population.max(1.0);
        let p = (rec.data_value / 100.0).clamp(0.0, 1.0);
        let se = (rec.moe / 100.0 / 1.644_853_626_951_472_2).max(0.0);
        let entry = by_measure
            .entry(rec.measure_id.as_str())
            .or_insert(MeasureAgg {
                n_rows: 0,
                pop_sum: 0.0,
                weighted_prev_sum: 0.0,
                weighted_var_sum: 0.0,
            });
        entry.n_rows += 1;
        entry.pop_sum += pop;
        entry.weighted_prev_sum += pop * p;
        entry.weighted_var_sum += pop * pop * se * se;
    }

    let age_groups = vec![AgeGroup {
        index: 0,
        label: "All-Ages-Tracts".to_string(),
        age_start: 0.0,
        width: None,
        default_ax: 40.0,
    }];

    let mean_pop = if by_measure.is_empty() {
        1.0
    } else {
        by_measure.values().map(|a| a.pop_sum).sum::<f64>() / (by_measure.len() as f64)
    };

    let mut inputs = Vec::with_capacity(by_measure.len());
    for (cause_id, (measure_id, agg)) in by_measure.into_iter().enumerate() {
        let prev = (agg.weighted_prev_sum / agg.pop_sum).clamp(0.0, 1.0);
        let prev_se = (agg.weighted_var_sum.sqrt() / agg.pop_sum).clamp(0.0, 0.25);
        // Standardized illustrative disability weight mapping by SDOH/risk domain (0.04..0.09)
        let dw = 0.05 + 0.005 * ((cause_id % 8) as f64);
        inputs.push(CauseAgeInput {
            cause_id,
            cause_name: format!("{measure_id} (n={})", agg.n_rows),
            age_index: 0,
            population: mean_pop,
            deaths: 0.0,
            deaths_se: 0.0,
            prevalence: prev,
            prevalence_se: prev_se,
            disability_weight: dw,
            disability_weight_se: 0.10 * dw,
            mean_age_at_death: None,
            remaining_le_se: 0.0,
        });
    }
    (age_groups, inputs)
}

enum LoadedWorkload {
    Aldvmm(Box<LoadedAldvmm>),
    Daly(LoadedDaly),
    Eq5d(Vec<HealthState>),
    Usaleep(Vec<UsaleepTractRecord>),
    Places(Vec<CdcPlacesRecord>),
}

enum ExecutionOutcome {
    Aldvmm {
        fit: Box<AldvmmFit>,
        x_names: Vec<String>,
        w_names: Vec<String>,
    },
    DalyDet(Box<DalyReport>),
    DalyMc(Box<MonteCarloDalyReport>),
    Eq5d {
        us: Eq5dSummary,
        uk: Eq5dSummary,
        de: Eq5dSummary,
    },
    Usaleep(UsaleepAnalysis),
    PlacesMc {
        n_records: usize,
        report: Box<MonteCarloDalyReport>,
    },
}

fn load_workload(path: &Path, opts: &CliRunOptions) -> QalyResult<(DatasetMode, LoadedWorkload)> {
    let mut mode = opts.mode;
    if mode == DatasetMode::Auto {
        // Peek headers cheaply via CsvStreamReader to avoid loading huge real datasets as generic tables.
        let stream = qaly_core::io::CsvStreamReader::open(path)?;
        mode = detect_dataset_mode(stream.headers());
    }
    match mode {
        DatasetMode::Usaleep => {
            let recs = read_usaleep_csv(path)?;
            Ok((DatasetMode::Usaleep, LoadedWorkload::Usaleep(recs)))
        }
        DatasetMode::Places => {
            let recs = read_cdc_places_csv(path)?;
            Ok((DatasetMode::Places, LoadedWorkload::Places(recs)))
        }
        DatasetMode::Aldvmm => {
            let table = read_csv_file(path)?;
            let loaded = load_aldvmm_from_table(&table, opts)?;
            Ok((
                DatasetMode::Aldvmm,
                LoadedWorkload::Aldvmm(Box::new(loaded)),
            ))
        }
        DatasetMode::Daly => {
            let table = read_csv_file(path)?;
            let loaded = load_daly_from_table(&table)?;
            Ok((DatasetMode::Daly, LoadedWorkload::Daly(loaded)))
        }
        DatasetMode::Eq5d => {
            let table = read_csv_file(path)?;
            let states = load_eq5d_states_from_table(&table)?;
            Ok((DatasetMode::Eq5d, LoadedWorkload::Eq5d(states)))
        }
        DatasetMode::Auto => Err(QalyError::InvalidParameter {
            name: "--mode",
            detail: "failed to resolve automatic dataset mode".to_string(),
        }),
    }
}

fn execute_workload(
    workload: &LoadedWorkload,
    opts: &CliRunOptions,
    threads: usize,
    default_mc_draws: usize,
) -> QalyResult<ExecutionOutcome> {
    match workload {
        LoadedWorkload::Aldvmm(data) => {
            let mut cfg = data.config.clone();
            cfg.n_threads = Some(threads);
            let fit = fit_aldvmm(&data.y, &data.x, &data.w, &cfg)?;
            Ok(ExecutionOutcome::Aldvmm {
                fit: Box::new(fit),
                x_names: data.x_names.clone(),
                w_names: data.w_names.clone(),
            })
        }
        LoadedWorkload::Daly(data) => {
            let ref_lt = gbd_2010_reference_life_table();
            let draws = opts.draws.unwrap_or(if data.has_uncertainty {
                default_mc_draws
            } else {
                0
            });
            if draws >= 2 {
                let mc_cfg = MonteCarloConfig {
                    n_draws: draws,
                    seed: opts.seed.unwrap_or(2026_1000),
                    comorbidity: opts.comorbidity,
                    discounting: DiscountingConfig::default(),
                    n_threads: Some(threads),
                };
                let report = compute_daly_monte_carlo(
                    &data.age_groups,
                    &data.inputs,
                    &ref_lt,
                    mc_cfg,
                    None,
                )?;
                Ok(ExecutionOutcome::DalyMc(Box::new(report)))
            } else {
                let report = compute_daly_deterministic(
                    &data.age_groups,
                    &data.inputs,
                    &ref_lt,
                    opts.comorbidity,
                    DiscountingConfig::default(),
                    None,
                )?;
                Ok(ExecutionOutcome::DalyDet(Box::new(report)))
            }
        }
        LoadedWorkload::Eq5d(states) => {
            let us_vs = ValueSet::for_country(CountryTariff::UnitedStates);
            let uk_vs = ValueSet::for_country(CountryTariff::UnitedKingdom);
            let de_vs = ValueSet::for_country(CountryTariff::Germany);
            let u_us = score_batch_with_threads(states, &us_vs, Some(threads))?;
            let u_uk = score_batch_with_threads(states, &uk_vs, Some(threads))?;
            let u_de = score_batch_with_threads(states, &de_vs, Some(threads))?;
            Ok(ExecutionOutcome::Eq5d {
                us: summarize_utilities(&u_us)?,
                uk: summarize_utilities(&u_uk)?,
                de: summarize_utilities(&u_de)?,
            })
        }
        LoadedWorkload::Usaleep(records) => {
            let draws = opts.draws.unwrap_or(default_mc_draws.max(2));
            let seed = opts.seed.unwrap_or(2026_1000);
            let analysis = analyze_usaleep_records(records, draws, seed, threads)?;
            Ok(ExecutionOutcome::Usaleep(analysis))
        }
        LoadedWorkload::Places(records) => {
            let (age_groups, inputs) = build_places_daly_inputs(records);
            let ref_lt = gbd_2010_reference_life_table();
            let draws = opts.draws.unwrap_or(default_mc_draws.max(2));
            let mc_cfg = MonteCarloConfig {
                n_draws: draws,
                seed: opts.seed.unwrap_or(2026_1000),
                comorbidity: opts.comorbidity,
                discounting: DiscountingConfig::default(),
                n_threads: Some(threads),
            };
            let report = compute_daly_monte_carlo(&age_groups, &inputs, &ref_lt, mc_cfg, None)?;
            Ok(ExecutionOutcome::PlacesMc {
                n_records: records.len(),
                report: Box::new(report),
            })
        }
    }
}

fn diag_se_from_matrix(mat: &Matrix) -> QalyResult<Vec<f64>> {
    let k = mat.rows();
    let mut ses = Vec::with_capacity(k);
    for j in 0..k {
        ses.push(mat.get(j, j)?.max(0.0).sqrt());
    }
    Ok(ses)
}

fn json_string_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape_string(s));
    }
    out.push(']');
    out
}

fn json_nested_f64_arrays(rows: &[Vec<f64>]) -> String {
    let mut out = String::from("[");
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_format_f64_array(r));
    }
    out.push(']');
    out
}

fn outcome_to_estimate_json(outcome: &ExecutionOutcome) -> QalyResult<String> {
    match outcome {
        ExecutionOutcome::Aldvmm {
            fit,
            x_names,
            w_names,
        } => {
            let se_hess = diag_se_from_matrix(&fit.inference.vcov_hessian)?;
            let se_sw = diag_se_from_matrix(&fit.inference.vcov_sandwich)?;
            let se_sw_dof = diag_se_from_matrix(&fit.inference.vcov_sandwich_dof)?;
            let fitted_mean =
                fit.fitted_values.iter().sum::<f64>() / (fit.fitted_values.len() as f64);
            let fitted_head_len = fit.fitted_values.len().min(10);
            Ok(format!(
                "{{\"x_columns\":{},\"w_columns\":{},\"betas\":{},\"log_sigmas\":{},\"deltas\":{},\"std_errors_hessian\":{},\"std_errors_sandwich\":{},\"std_errors_sandwich_dof\":{},\"fitted_mean\":{},\"fitted_first_10\":{},\"fit\":{}}}",
                json_string_array(x_names),
                json_string_array(w_names),
                json_nested_f64_arrays(&fit.params.betas),
                json_format_f64_array(&fit.params.log_sigmas),
                json_nested_f64_arrays(&fit.params.deltas),
                json_format_f64_array(&se_hess),
                json_format_f64_array(&se_sw),
                json_format_f64_array(&se_sw_dof),
                json_format_f64(fitted_mean),
                json_format_f64_array(&fit.fitted_values[..fitted_head_len]),
                aldvmm_fit_to_json(fit),
            ))
        }
        ExecutionOutcome::DalyDet(report) => Ok(daly_report_to_json(report)),
        ExecutionOutcome::DalyMc(report) => Ok(format!(
            "{{\"monte_carlo\":{},\"deterministic\":{}}}",
            mc_daly_report_to_json(report),
            daly_report_to_json(&report.deterministic)
        )),
        ExecutionOutcome::Eq5d { us, uk, de } => Ok(format!(
            "{{\"US\":{},\"UK\":{},\"DE\":{}}}",
            eq5d_summary_to_json(us),
            eq5d_summary_to_json(uk),
            eq5d_summary_to_json(de),
        )),
        ExecutionOutcome::Usaleep(analysis) => Ok(usaleep_analysis_to_json(analysis)),
        ExecutionOutcome::PlacesMc { n_records, report } => Ok(format!(
            "{{\"n_records\":{},\"monte_carlo\":{},\"deterministic\":{}}}",
            n_records,
            mc_daly_report_to_json(report),
            daly_report_to_json(&report.deterministic),
        )),
    }
}

fn outcome_to_key_metrics_json(outcome: &ExecutionOutcome) -> String {
    match outcome {
        ExecutionOutcome::Aldvmm { fit, .. } => format!(
            "{{\"n_obs\":{},\"n_components\":{},\"n_params\":{},\"converged\":{},\"log_likelihood\":{},\"aic\":{},\"bic\":{},\"grad_inf_norm\":{},\"theta\":{},\"std_errors\":{}}}",
            fit.diagnostics.n_obs,
            fit.config.n_components,
            fit.diagnostics.n_params,
            fit.diagnostics.converged,
            json_format_f64(fit.diagnostics.log_likelihood),
            json_format_f64(fit.diagnostics.aic),
            json_format_f64(fit.diagnostics.bic),
            json_format_f64(fit.diagnostics.grad_inf_norm),
            json_format_f64_array(&fit.params.pack()),
            json_format_f64_array(&fit.inference.std_errors),
        ),
        ExecutionOutcome::DalyDet(r) => format!(
            "{{\"total_yll\":{},\"total_yld\":{},\"total_daly\":{},\"total_crude_daly_rate_100k\":{}}}",
            json_format_f64(r.total_yll),
            json_format_f64(r.total_yld),
            json_format_f64(r.total_daly),
            json_format_f64(r.total_crude_daly_rate_100k),
        ),
        ExecutionOutcome::DalyMc(r) => format!(
            "{{\"n_draws\":{},\"total_yll_point\":{},\"total_yld_point\":{},\"total_daly_point\":{},\"total_daly_ui_lower_95\":{},\"total_daly_ui_upper_95\":{}}}",
            r.n_draws,
            json_format_f64(r.total_yll.point),
            json_format_f64(r.total_yld.point),
            json_format_f64(r.total_daly.point),
            json_format_f64(r.total_daly.ui_lower_95),
            json_format_f64(r.total_daly.ui_upper_95),
        ),
        ExecutionOutcome::Eq5d { us, uk, de } => format!(
            "{{\"count\":{},\"us_mean\":{},\"uk_mean\":{},\"de_mean\":{}}}",
            us.count,
            json_format_f64(us.mean),
            json_format_f64(uk.mean),
            json_format_f64(de.mean),
        ),
        ExecutionOutcome::Usaleep(a) => format!(
            "{{\"n_tracts\":{},\"e0_mean\":{},\"gbd2010_yll_gap_mean\":{},\"mc_draws\":{},\"mc_e0_ui_lower_95\":{},\"mc_e0_ui_upper_95\":{}}}",
            a.n_tracts,
            json_format_f64(a.e0_mean),
            json_format_f64(a.gbd2010_gap_mean),
            a.mc_draws,
            json_format_f64(a.mc_e0_ui_lower_95),
            json_format_f64(a.mc_e0_ui_upper_95),
        ),
        ExecutionOutcome::PlacesMc { n_records, report } => format!(
            "{{\"n_records\":{},\"n_draws\":{},\"total_yld_point\":{},\"total_yld_ui_lower_95\":{},\"total_yld_ui_upper_95\":{}}}",
            n_records,
            report.n_draws,
            json_format_f64(report.total_yld.point),
            json_format_f64(report.total_yld.ui_lower_95),
            json_format_f64(report.total_yld.ui_upper_95),
        ),
    }
}

/// Deterministic EQ-5D-5L + GBD life-table parity checksums embedded in `qaly parity`.
fn deterministic_reference_parity_json() -> QalyResult<String> {
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let uk = ValueSet::for_country(CountryTariff::UnitedKingdom);
    let de = ValueSet::for_country(CountryTariff::Germany);
    let probe_codes = [11_111_u32, 11_112, 12_111, 21_111, 21_231, 33_333, 55_555];

    let mut us_scores = Vec::with_capacity(probe_codes.len());
    let mut uk_scores = Vec::with_capacity(probe_codes.len());
    let mut de_scores = Vec::with_capacity(probe_codes.len());
    for &code in &probe_codes {
        let st = HealthState::from_code(code)?;
        us_scores.push(score_state(st, &us));
        uk_scores.push(score_state(st, &uk));
        de_scores.push(score_state(st, &de));
    }

    let traj = QalyTrajectory {
        times_years: vec![0.0, 0.5, 1.0, 2.0],
        utilities: vec![0.738, 0.820, 0.880, 0.943],
    };
    let qaly_undisc = compute_qaly_trapezoidal(&traj, 0.0)?;
    let qaly_disc_3pct = compute_qaly_trapezoidal(&traj, 0.03)?;

    let age_groups = standard_20_age_groups();
    let mort_rates = [
        0.0056, 0.00024, 0.00012, 0.00015, 0.00051, 0.00095, 0.00120, 0.00145, 0.00175, 0.00220,
        0.00310, 0.00480, 0.00740, 0.01120, 0.01680, 0.02650, 0.04350, 0.07400, 0.13000, 0.24500,
    ];
    let pops = [
        38_000.0, 155_000.0, 200_000.0, 205_000.0, 210_000.0, 215_000.0, 220_000.0, 215_000.0,
        205_000.0, 200_000.0, 205_000.0, 210_000.0, 205_000.0, 185_000.0, 155_000.0, 120_000.0,
        85_000.0, 55_000.0, 28_000.0, 14_000.0,
    ];
    let lt_inputs: Vec<LifeTableInputRow> = age_groups
        .iter()
        .enumerate()
        .map(|(i, ag)| LifeTableInputRow {
            age_group: ag.clone(),
            population: pops[i],
            deaths: pops[i] * mort_rates[i],
            custom_ax: None,
        })
        .collect();
    let lt_classic = build_abridged_life_table(
        &lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangClassic,
    )?;
    let lt_silcocks = build_abridged_life_table(
        &lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangSilcocks,
    )?;

    let ref_lt = gbd_2010_reference_life_table();
    let e_star_0 = ref_lt.remaining_life_expectancy(0.0)?;
    let e_star_22_5 = ref_lt.remaining_life_expectancy(22.5)?;

    Ok(format!(
        "{{\"eq5d5l\":{{\"probe_states\":[11111,11112,12111,21111,21231,33333,55555],\"US\":{},\"UK\":{},\"DE\":{},\"qaly_undiscounted\":{},\"qaly_discounted_3pct\":{}}},\"life_table\":{{\"chiang_classic_e0\":{},\"chiang_classic_se_e0\":{},\"chiang_silcocks_e0\":{},\"chiang_silcocks_se_e0\":{},\"gbd2010_e_star_0\":{},\"gbd2010_e_star_22_5\":{},\"table\":{}}}}}",
        json_format_f64_array(&us_scores),
        json_format_f64_array(&uk_scores),
        json_format_f64_array(&de_scores),
        json_format_f64(qaly_undisc),
        json_format_f64(qaly_disc_3pct),
        json_format_f64(lt_classic.life_expectancy_at_birth),
        json_format_f64(lt_classic.se_life_expectancy_at_birth),
        json_format_f64(lt_silcocks.life_expectancy_at_birth),
        json_format_f64(lt_silcocks.se_life_expectancy_at_birth),
        json_format_f64(e_star_0),
        json_format_f64(e_star_22_5),
        life_table_to_json(&lt_silcocks),
    ))
}

fn run_estimate(args: &[String]) -> QalyResult<()> {
    let opts = parse_run_options(args)?;
    let input_path = opts.input.as_deref().ok_or(QalyError::InvalidParameter {
        name: "--input",
        detail: "required path to input CSV dataset".to_string(),
    })?;
    let threads = opts.threads.unwrap_or_else(default_threads);

    let t0 = Instant::now();
    let (resolved_mode, workload) = load_workload(Path::new(input_path), &opts)?;
    let outcome = execute_workload(&workload, &opts, threads, 10_000)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let payload = outcome_to_estimate_json(&outcome)?;
    let json = format!(
        "{{\"command\":\"estimate\",\"mode\":{},\"input\":{},\"threads\":{},\"elapsed_ms\":{},\"estimates\":{}}}",
        json_escape_string(resolved_mode.as_str()),
        json_escape_string(input_path),
        threads,
        json_format_f64(elapsed_ms),
        payload,
    );
    write_json_output(opts.output.as_deref(), &json)
}

fn run_parity(args: &[String]) -> QalyResult<()> {
    let opts = parse_run_options(args)?;
    let input_path = opts.input.as_deref().ok_or(QalyError::InvalidParameter {
        name: "--input",
        detail: "required path to parity CSV dataset".to_string(),
    })?;
    let threads = opts.threads.unwrap_or_else(default_threads);

    let t0 = Instant::now();
    let (resolved_mode, workload) = load_workload(Path::new(input_path), &opts)?;
    let outcome = execute_workload(&workload, &opts, threads, 1_000)?;
    let reference = deterministic_reference_parity_json()?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let payload = outcome_to_estimate_json(&outcome)?;
    let json = format!(
        "{{\"command\":\"parity\",\"mode\":{},\"input\":{},\"threads\":{},\"elapsed_ms\":{},\"parity\":{},\"reference_checks\":{}}}",
        json_escape_string(resolved_mode.as_str()),
        json_escape_string(input_path),
        threads,
        json_format_f64(elapsed_ms),
        payload,
        reference,
    );
    write_json_output(opts.output.as_deref(), &json)
}

fn run_bench(args: &[String]) -> QalyResult<()> {
    let opts = parse_run_options(args)?;
    let input_path = opts.input.as_deref().ok_or(QalyError::InvalidParameter {
        name: "--input",
        detail: "required path to benchmark CSV dataset".to_string(),
    })?;
    let threads = opts.threads.unwrap_or_else(default_threads);
    let runs = opts.runs;

    // Cold end-to-end run (includes CSV I/O + parsing + full compute).
    let t_cold_start = Instant::now();
    let t_io_start = Instant::now();
    let (resolved_mode, workload) = load_workload(Path::new(input_path), &opts)?;
    let io_ms = t_io_start.elapsed().as_secs_f64() * 1000.0;
    let cold_outcome = execute_workload(&workload, &opts, threads, 10_000)?;
    let cold_ms = t_cold_start.elapsed().as_secs_f64() * 1000.0;

    // Warm compute runs on in-memory workload.
    let mut warm_runs_ms = Vec::with_capacity(runs);
    let mut last_outcome = cold_outcome;
    for _ in 0..runs {
        let t_w = Instant::now();
        last_outcome = execute_workload(&workload, &opts, threads, 10_000)?;
        warm_runs_ms.push(t_w.elapsed().as_secs_f64() * 1000.0);
    }

    let mut sorted_warm = warm_runs_ms.clone();
    sorted_warm.sort_by(f64::total_cmp);
    let warm_median_ms = quantile_type7_sorted(&sorted_warm, 0.50)?;
    let warm_min_ms = sorted_warm[0];
    let warm_max_ms = sorted_warm[sorted_warm.len() - 1];

    // Measure 1-thread baseline when running multi-threaded so threads_scaling (1 vs N) is reported.
    let threads_1_ms = if threads > 1 {
        let t1 = Instant::now();
        let _ = execute_workload(&workload, &opts, 1, 10_000)?;
        t1.elapsed().as_secs_f64() * 1000.0
    } else {
        warm_median_ms
    };
    let scaling_speedup_x = if warm_median_ms > 0.0 {
        threads_1_ms / warm_median_ms
    } else {
        1.0
    };
    let threads_scaling_json = format!(
        "{{\"threads_1_ms\":{},\"threads_n\":{},\"threads_n_ms\":{},\"speedup_x\":{}}}",
        json_format_f64(threads_1_ms),
        threads,
        json_format_f64(warm_median_ms),
        json_format_f64(scaling_speedup_x),
    );

    let json = format!(
        "{{\"command\":\"bench\",\"mode\":{},\"input\":{},\"runs\":{},\"threads\":{},\"io_ms\":{},\"cold_ms\":{},\"warm_runs_ms\":{},\"warm_median_ms\":{},\"warm_min_ms\":{},\"warm_max_ms\":{},\"median_ms\":{},\"scale_ms_median\":{},\"threads_scaling\":{},\"key_estimates\":{}}}",
        json_escape_string(resolved_mode.as_str()),
        json_escape_string(input_path),
        runs,
        threads,
        json_format_f64(io_ms),
        json_format_f64(cold_ms),
        json_format_f64_array(&warm_runs_ms),
        json_format_f64(warm_median_ms),
        json_format_f64(warm_min_ms),
        json_format_f64(warm_max_ms),
        json_format_f64(warm_median_ms),
        json_format_f64(warm_median_ms),
        threads_scaling_json,
        outcome_to_key_metrics_json(&last_outcome),
    );
    write_json_output(opts.output.as_deref(), &json)
}

fn simulate_demo_aldvmm(
    n: usize,
    true_params: &AldvmmParams,
    cfg: &AldvmmConfig,
    seed: u64,
) -> QalyResult<(Vec<f64>, Matrix, Matrix)> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let c_count = true_params.betas.len();
    let p = true_params.betas[0].len();
    let q = if c_count > 1 {
        true_params.deltas[0].len()
    } else {
        1
    };
    let sigmas = true_params.sigmas();

    let mut x_data = Vec::with_capacity(n * p);
    let mut w_data = Vec::with_capacity(n * q);
    let mut y = Vec::with_capacity(n);
    let mut nu = vec![0.0_f64; c_count];

    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        let xi = [1.0, x1, x2];
        let wi = [1.0, x1];

        for m in 0..(c_count - 1) {
            nu[m] = wi[0] * true_params.deltas[m][0] + wi[1] * true_params.deltas[m][1];
        }
        nu[c_count - 1] = 0.0;
        let lse = log_sum_exp(&nu)?;
        let u = rng.next_f64();
        let mut cum = 0.0;
        let mut comp = c_count - 1;
        for (c, &nv) in nu.iter().enumerate() {
            cum += (nv - lse).exp();
            if u <= cum {
                comp = c;
                break;
            }
        }

        let mu = xi[0] * true_params.betas[comp][0]
            + xi[1] * true_params.betas[comp][1]
            + xi[2] * true_params.betas[comp][2];
        let y_star = mu + sigmas[comp] * rng.next_standard_normal();
        let yi = if let Some(psi1) = cfg.lower_limit {
            if y_star <= psi1 {
                psi1
            } else if y_star >= cfg.upper_gap_limit {
                cfg.full_health_value
            } else {
                y_star
            }
        } else if y_star >= cfg.upper_gap_limit {
            cfg.full_health_value
        } else {
            y_star
        };

        x_data.extend_from_slice(&xi);
        w_data.extend_from_slice(&wi);
        y.push(yi);
    }

    Ok((
        y,
        Matrix::from_row_major(n, p, x_data)?,
        Matrix::from_row_major(n, q, w_data)?,
    ))
}

fn run_demo(args: &[String]) -> QalyResult<()> {
    let opts = parse_run_options(args)?;
    let threads = opts.threads.unwrap_or_else(default_threads);

    println!(
        "=== qaly-rs v{} Demo (Pure Base Rust, {} thread(s)) ===",
        env!("CARGO_PKG_VERSION"),
        threads
    );

    // 1. Multi-country EQ-5D-5L scoring + QALY trajectory
    let t_eq = Instant::now();
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let uk = ValueSet::for_country(CountryTariff::UnitedKingdom);
    let de = ValueSet::for_country(CountryTariff::Germany);
    let states_3125: Vec<HealthState> = all_3125_states(&us).into_iter().map(|(s, _)| s).collect();
    let us_all = score_batch_with_threads(&states_3125, &us, Some(threads))?;
    let uk_all = score_batch_with_threads(&states_3125, &uk, Some(threads))?;
    let de_all = score_batch_with_threads(&states_3125, &de, Some(threads))?;
    let us_sum = summarize_utilities(&us_all)?;
    let uk_sum = summarize_utilities(&uk_all)?;
    let de_sum = summarize_utilities(&de_all)?;
    let probe = HealthState::from_code(21_231)?;
    let traj = QalyTrajectory {
        times_years: vec![0.0, 0.5, 1.0, 2.0],
        utilities: vec![
            score_state(probe, &us),
            0.820,
            0.880,
            score_state(HealthState::from_code(11_112)?, &us),
        ],
    };
    let qaly_0 = compute_qaly_trapezoidal(&traj, 0.0)?;
    let qaly_3 = compute_qaly_trapezoidal(&traj, 0.03)?;
    let eq_ms = t_eq.elapsed().as_secs_f64() * 1000.0;

    println!("\n[1] EQ-5D-5L Value-Set Scoring (3,125 canonical states, {eq_ms:.2} ms)");
    println!(
        "    US (Pickard 2019): U(21231)={:.3} | range=[{:.3}, {:.3}] | mean={:.4} | WTD={:.1}%",
        score_state(probe, &us),
        us_sum.min,
        us_sum.max,
        us_sum.mean,
        us_sum.prop_worse_than_dead * 100.0
    );
    println!(
        "    UK (Devlin 2018):  U(21231)={:.3} | range=[{:.3}, {:.3}] | mean={:.4} | WTD={:.1}%",
        score_state(probe, &uk),
        uk_sum.min,
        uk_sum.max,
        uk_sum.mean,
        uk_sum.prop_worse_than_dead * 100.0
    );
    println!(
        "    DE (Ludwig 2018):  U(21231)={:.3} | range=[{:.3}, {:.3}] | mean={:.4} | WTD={:.1}%",
        score_state(probe, &de),
        de_sum.min,
        de_sum.max,
        de_sum.mean,
        de_sum.prop_worse_than_dead * 100.0
    );
    println!(
        "    2-Year QALY AUC:   undiscounted={qaly_0:.6} QALYs | 3% discounted={qaly_3:.6} QALYs"
    );

    // 2. 3-Component ALDVMM MLE with Huber–White Sandwich SEs (N = 2,000)
    let t_ald = Instant::now();
    let aldvmm_cfg = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 4,
        seed: 2026_0505,
        n_threads: Some(threads),
        ..AldvmmConfig::default()
    };
    let true_params = AldvmmParams {
        betas: vec![
            vec![-0.12, -0.14, 0.08],
            vec![0.48, -0.10, 0.06],
            vec![0.91, -0.04, 0.03],
        ],
        log_sigmas: vec![0.20_f64.ln(), 0.14_f64.ln(), 0.08_f64.ln()],
        deltas: vec![vec![-0.60, 0.35], vec![0.25, -0.20]],
    };
    let (y_sim, x_sim, w_sim) = simulate_demo_aldvmm(2_000, &true_params, &aldvmm_cfg, 2026)?;
    let fit = fit_aldvmm(&y_sim, &x_sim, &w_sim, &aldvmm_cfg)?;
    let ald_ms = t_ald.elapsed().as_secs_f64() * 1000.0;
    let sigmas = fit.params.sigmas();

    println!(
        "\n[2] 3-Component ALDVMM Mixture MLE (N={}, K={}, {ald_ms:.2} ms)",
        fit.diagnostics.n_obs, fit.diagnostics.n_params
    );
    println!(
        "    Converged={} | LogLik={:.4} | AIC={:.2} | BIC={:.2} | ||g||_inf={:.2e}",
        fit.diagnostics.converged,
        fit.diagnostics.log_likelihood,
        fit.diagnostics.aic,
        fit.diagnostics.bic,
        fit.diagnostics.grad_inf_norm
    );
    for c in 0..3 {
        println!(
            "    Comp {}: share={:.3} | beta=[{:.4}, {:.4}, {:.4}] | sigma={:.4}",
            c + 1,
            fit.diagnostics.component_shares[c],
            fit.params.betas[c][0],
            fit.params.betas[c][1],
            fit.params.betas[c][2],
            sigmas[c]
        );
    }

    // 3. GBD 20-Age x 50-Cause Abridged Life Table + DALY + 10,000-draw Monte Carlo UIs
    let t_gbd = Instant::now();
    let age_groups = standard_20_age_groups();
    let mort_rates = [
        0.0056, 0.00024, 0.00012, 0.00015, 0.00051, 0.00095, 0.00120, 0.00145, 0.00175, 0.00220,
        0.00310, 0.00480, 0.00740, 0.01120, 0.01680, 0.02650, 0.04350, 0.07400, 0.13000, 0.24500,
    ];
    let pops = [
        38_000.0, 155_000.0, 200_000.0, 205_000.0, 210_000.0, 215_000.0, 220_000.0, 215_000.0,
        205_000.0, 200_000.0, 205_000.0, 210_000.0, 205_000.0, 185_000.0, 155_000.0, 120_000.0,
        85_000.0, 55_000.0, 28_000.0, 14_000.0,
    ];
    let lt_inputs: Vec<LifeTableInputRow> = age_groups
        .iter()
        .enumerate()
        .map(|(i, ag)| LifeTableInputRow {
            age_group: ag.clone(),
            population: pops[i],
            deaths: pops[i] * mort_rates[i],
            custom_ax: None,
        })
        .collect();
    let lt = build_abridged_life_table(
        &lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangSilcocks,
    )?;

    let mut inputs = Vec::with_capacity(20 * 50);
    for (a, ag) in age_groups.iter().enumerate() {
        for c in 0..50 {
            let deaths = (0.02 * pops[a] * mort_rates[a]) * (1.0 + (c % 7) as f64 * 0.05);
            let prev = (0.002 + 0.0005 * (a as f64) + 0.0003 * (c as f64)).min(0.25);
            let dw = 0.03 + 0.008 * ((c % 15) as f64);
            inputs.push(CauseAgeInput {
                cause_id: c,
                cause_name: format!("Cause_{c:02}"),
                age_index: ag.index,
                population: pops[a],
                deaths,
                deaths_se: 0.08 * deaths,
                prevalence: prev,
                prevalence_se: 0.10 * prev,
                disability_weight: dw,
                disability_weight_se: 0.12 * dw,
                mean_age_at_death: None,
                remaining_le_se: 0.0,
            });
        }
    }
    let ref_lt = gbd_2010_reference_life_table();
    let mc_draws = opts.draws.unwrap_or(10_000);
    let mc_report = compute_daly_monte_carlo(
        &age_groups,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: mc_draws,
            seed: 2026_1000,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: Some(threads),
        },
        None,
    )?;
    let gbd_ms = t_gbd.elapsed().as_secs_f64() * 1000.0;

    println!(
        "\n[3] GBD Burden of Disease (20 ages x 50 causes, {} MC draws, {gbd_ms:.2} ms)",
        mc_report.n_draws
    );
    println!(
        "    Abridged Life Table: e0={:.3} yr (Chiang-Silcocks SE={:.4} yr)",
        lt.life_expectancy_at_birth, lt.se_life_expectancy_at_birth
    );
    println!(
        "    Total YLL:  {:>12.1}  (95% UI: [{:.1}, {:.1}])",
        mc_report.total_yll.point, mc_report.total_yll.ui_lower_95, mc_report.total_yll.ui_upper_95
    );
    println!(
        "    Total YLD:  {:>12.1}  (95% UI: [{:.1}, {:.1}])",
        mc_report.total_yld.point, mc_report.total_yld.ui_lower_95, mc_report.total_yld.ui_upper_95
    );
    println!(
        "    Total DALY: {:>12.1}  (95% UI: [{:.1}, {:.1}])",
        mc_report.total_daly.point,
        mc_report.total_daly.ui_lower_95,
        mc_report.total_daly.ui_upper_95
    );
    Ok(())
}

fn run_tariffs(args: &[String]) -> QalyResult<()> {
    let countries: Vec<CountryTariff> = if args.is_empty() {
        vec![
            CountryTariff::UnitedStates,
            CountryTariff::UnitedKingdom,
            CountryTariff::Germany,
        ]
    } else if args.len() == 2 && args[0] == "--country" {
        vec![CountryTariff::from_code(&args[1])?]
    } else {
        return Err(QalyError::InvalidParameter {
            name: "args",
            detail: "expected `qaly tariffs [--country us|uk|de]`".to_string(),
        });
    };

    for country in countries {
        let vs = ValueSet::for_country(country);
        let (psi1, psi2) = vs.aldvmm_bounds();
        println!(
            "[{}] {} | U(11111)={:.3} | Psi2={:.3} | U(55555)={:.3} | {}",
            country.code(),
            vs.name,
            vs.full_health_value,
            psi2,
            psi1,
            vs.citation
        );
    }
    Ok(())
}

fn run_score(args: &[String]) -> QalyResult<()> {
    let mut country = CountryTariff::UnitedStates;
    let mut state_code: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--country" if i + 1 < args.len() => {
                country = CountryTariff::from_code(&args[i + 1])?;
                i += 2;
            }
            "--state" if i + 1 < args.len() => {
                let parsed =
                    args[i + 1]
                        .parse::<u32>()
                        .map_err(|_| QalyError::InvalidHealthState {
                            detail: format!("could not parse state code `{}`", args[i + 1]),
                        })?;
                state_code = Some(parsed);
                i += 2;
            }
            other => {
                return Err(QalyError::InvalidParameter {
                    name: "flag",
                    detail: format!("unrecognized or incomplete option `{other}`"),
                });
            }
        }
    }

    let code = state_code.ok_or(QalyError::InvalidParameter {
        name: "--state",
        detail: "required 5-digit EQ-5D-5L state code (e.g., 21231)".to_string(),
    })?;
    let state = HealthState::from_code(code)?;
    let vs = ValueSet::for_country(country);
    let utility = score_state(state, &vs);
    println!(
        "{{\"country\":\"{}\",\"state\":{},\"utility\":{:.6}}}",
        country.code(),
        state.to_code(),
        utility
    );
    Ok(())
}

fn run_ref_lt() -> QalyResult<()> {
    let lt = gbd_2010_reference_life_table();
    println!("{} ({} age knots)", lt.name, lt.ages.len());
    for (age, le) in lt.ages.iter().zip(lt.remaining_le.iter()) {
        println!("age={age:>5.1}\te*={le:.2}");
    }
    Ok(())
}

fn run_aldvmm(args: &[String]) -> QalyResult<()> {
    let mut opts = parse_run_options(args)?;
    opts.mode = DatasetMode::Aldvmm;
    let path_str = opts.input.as_deref().ok_or(QalyError::InvalidParameter {
        name: "--csv",
        detail: "required path to CSV dataset".to_string(),
    })?;
    let threads = opts.threads.unwrap_or_else(default_threads);
    let table = read_csv_file(Path::new(path_str))?;
    let mut loaded = load_aldvmm_from_table(&table, &opts)?;
    loaded.config.n_threads = Some(threads);
    let fit = fit_aldvmm(&loaded.y, &loaded.x, &loaded.w, &loaded.config)?;
    write_json_output(opts.output.as_deref(), &aldvmm_fit_to_json(&fit))
}

fn run_daly(args: &[String]) -> QalyResult<()> {
    let mut opts = parse_run_options(args)?;
    opts.mode = DatasetMode::Daly;
    let path_str = opts.input.as_deref().ok_or(QalyError::InvalidParameter {
        name: "--csv",
        detail: "required path to cause-age DALY CSV".to_string(),
    })?;
    let threads = opts.threads.unwrap_or_else(default_threads);
    let table = read_csv_file(Path::new(path_str))?;
    let loaded = load_daly_from_table(&table)?;
    let ref_lt = gbd_2010_reference_life_table();
    let draws = opts.draws.unwrap_or(0);
    let json = if draws >= 2 {
        let mc_cfg = MonteCarloConfig {
            n_draws: draws,
            seed: opts.seed.unwrap_or(2026_1000),
            comorbidity: opts.comorbidity,
            discounting: DiscountingConfig::default(),
            n_threads: Some(threads),
        };
        let report =
            compute_daly_monte_carlo(&loaded.age_groups, &loaded.inputs, &ref_lt, mc_cfg, None)?;
        mc_daly_report_to_json(&report)
    } else {
        let report = compute_daly_deterministic(
            &loaded.age_groups,
            &loaded.inputs,
            &ref_lt,
            opts.comorbidity,
            DiscountingConfig::default(),
            None,
        )?;
        daly_report_to_json(&report)
    };
    write_json_output(opts.output.as_deref(), &json)
}

fn dispatch(args: &[String]) -> QalyResult<()> {
    if args.is_empty() {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("qaly {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "estimate" => run_estimate(&args[1..]),
        "parity" => run_parity(&args[1..]),
        "bench" => run_bench(&args[1..]),
        "demo" => run_demo(&args[1..]),
        "tariffs" => run_tariffs(&args[1..]),
        "score" => run_score(&args[1..]),
        "ref-lt" => run_ref_lt(),
        "aldvmm" => run_aldvmm(&args[1..]),
        "daly" => run_daly(&args[1..]),
        other => Err(QalyError::InvalidParameter {
            name: "command",
            detail: format!("unknown subcommand `{other}` (run `qaly --help`)"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
