//! Worked PhD Empirical Replication, Monte Carlo Finite-Sample Size & Power Study,
//! and Publication-Ready LaTeX Table Generator for `qaly-rs`.
//!
//! Run from the workspace root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Pure Rust `std` + `qaly-core` only (zero external dependencies, `#![forbid(unsafe_code)]`,
//! zero `unwrap()`/`expect()`/`panic!`). All parallel work uses `std::thread::scope` with
//! deterministic per-stream `Xoshiro256PlusPlus::from_stream` RNG keys so every number is
//! bit-exact regardless of CPU core count.

#![forbid(unsafe_code)]

use std::time::Instant;

use qaly_core::linalg::{log_sum_exp, norm_cdf, norm_pdf, norm_sf};
use qaly_core::{
    build_abridged_life_table, compute_daly_deterministic, compute_daly_monte_carlo,
    compute_qaly_trapezoidal, fit_aldvmm, gbd_2010_reference_life_table, predict_aldvmm,
    score_state, standard_20_age_groups, AgeGroup, AldvmmConfig, AldvmmFit, AldvmmParams,
    CauseAgeInput, ComorbidityMethod, CountryTariff, DiscountingConfig, HealthState,
    LifeTableInputRow, LifeTableVarianceMethod, Matrix, MonteCarloConfig, NeumaierSum, QalyError,
    QalyResult, QalyTrajectory, ValueSet, WelfordAccumulator, Xoshiro256PlusPlus,
};

const MASTER_SEED_MC: u64 = 2026_1229_0001;
const MASTER_SEED_EMP: u64 = 2026_1229_0002;
const Z_975: f64 = 1.959_963_984_540_054;
const N_REPS: usize = 200;
const N_GRID: [usize; 3] = [400, 1_000, 2_500];

// ============================================================================
// Helper: Exact OLS with HC1 (DOF-corrected White) sandwich covariance
// ============================================================================

struct OlsFit {
    beta: Vec<f64>,
    vcov_hc1: Matrix,
    rmse: f64,
    mae: f64,
    infeasible_pct: f64,
}

fn fit_ols_hc1(y: &[f64], x: &Matrix, upper_gap: f64, full_health: f64) -> QalyResult<OlsFit> {
    let n = y.len();
    let p = x.cols();
    if x.rows() != n || n <= p {
        return Err(QalyError::InvalidParameter {
            name: "ols_dimensions",
            detail: format!("require x.rows()==y.len() and n>p, got n={n}, p={p}"),
        });
    }

    let xt = x.transpose()?;
    let xtx = xt.matmul(x)?;
    let xtx_inv = xtx.invert_lu()?;
    let xty = xt.matvec(y)?;
    let beta = xtx_inv.matvec(&xty)?;
    let fitted = x.matvec(&beta)?;

    let mut meat = Matrix::zeros(p, p)?;
    let mut sq_err = NeumaierSum::new();
    let mut abs_err = NeumaierSum::new();
    let mut infeasible_count = 0_usize;

    for i in 0..n {
        let e = y[i] - fitted[i];
        let e2 = e * e;
        sq_err.add(e2);
        abs_err.add(e.abs());
        if fitted[i] > full_health || (fitted[i] > upper_gap && fitted[i] < full_health) {
            infeasible_count += 1;
        }
        let xi = x.row(i)?;
        for (r, &xr) in xi.iter().enumerate().take(p) {
            let er = e2 * xr;
            for (c, &xc) in xi.iter().enumerate().take(p) {
                let prev = meat.get(r, c)?;
                meat.set(r, c, prev + er * xc)?;
            }
        }
    }

    let dof_scale = (n as f64) / ((n - p) as f64);
    let mid = xtx_inv.matmul(&meat)?;
    let vcov_hc1 = mid.matmul(&xtx_inv)?.scale(dof_scale)?;

    let rmse = (sq_err.total() / (n as f64)).sqrt();
    let mae = abs_err.total() / (n as f64);
    let infeasible_pct = 100.0 * (infeasible_count as f64) / (n as f64);

    Ok(OlsFit {
        beta,
        vcov_hc1,
        rmse,
        mae,
        infeasible_pct,
    })
}

fn predict_ols_with_se(fit: &OlsFit, x_row: &[f64]) -> QalyResult<(f64, f64)> {
    let p = fit.beta.len();
    if x_row.len() != p {
        return Err(QalyError::DimensionMismatch {
            context: "predict_ols_with_se",
            expected: p.to_string(),
            actual: x_row.len().to_string(),
        });
    }
    let mut pred = NeumaierSum::new();
    for j in 0..p {
        pred.add(x_row[j] * fit.beta[j]);
    }
    let vx = fit.vcov_hc1.matvec(x_row)?;
    let mut var = NeumaierSum::new();
    for j in 0..p {
        var.add(x_row[j] * vx[j]);
    }
    Ok((pred.total(), var.total().max(0.0).sqrt()))
}

// ============================================================================
// Helper: Exact population conditional expectation E[Y | x, w; theta*]
// ============================================================================

fn exact_expected_utility(
    params: &AldvmmParams,
    cfg: &AldvmmConfig,
    x_row: &[f64],
    w_row: &[f64],
) -> QalyResult<f64> {
    let c_count = params.betas.len();
    let p = x_row.len();
    let q = w_row.len();
    let sigmas = params.sigmas();
    let psi2 = cfg.upper_gap_limit;
    let ymax = cfg.full_health_value;

    let mut nu = vec![0.0_f64; c_count];
    for m in 0..c_count.saturating_sub(1) {
        let mut s = NeumaierSum::new();
        for j in 0..q {
            s.add(w_row[j] * params.deltas[m][j]);
        }
        nu[m] = s.total();
    }
    let lse = log_sum_exp(&nu)?;

    let mut ey = NeumaierSum::new();
    for c in 0..c_count {
        let pi_c = (nu[c] - lse).exp();
        let mut mu_s = NeumaierSum::new();
        for j in 0..p {
            mu_s.add(x_row[j] * params.betas[c][j]);
        }
        let mu = mu_s.total();
        let sigma = sigmas[c];
        let z2 = (psi2 - mu) / sigma;
        let cdf2 = norm_cdf(z2)?;
        let sf2 = norm_sf(z2)?;
        let pdf2 = norm_pdf(z2);

        let (psi1_term, cdf1, pdf1) = if let Some(psi1) = cfg.lower_limit {
            let z1 = (psi1 - mu) / sigma;
            let c1 = norm_cdf(z1)?;
            let p1 = norm_pdf(z1);
            (psi1 * c1, c1, p1)
        } else {
            (0.0, 0.0, 0.0)
        };

        let e_c = psi1_term + ymax * sf2 + mu * (cdf2 - cdf1) + sigma * (pdf1 - pdf2);
        ey.add(pi_c * e_c);
    }
    Ok(ey.total())
}

// ============================================================================
// Helper: Deterministic ALDVMM cohort simulators
// ============================================================================

fn draw_from_params(
    rng: &mut Xoshiro256PlusPlus,
    params: &AldvmmParams,
    cfg: &AldvmmConfig,
    xi: &[f64],
    wi: &[f64],
    sigmas: &[f64],
) -> QalyResult<(f64, usize)> {
    let c_count = params.betas.len();
    let comp = if c_count == 1 {
        0
    } else {
        let mut nu = vec![0.0_f64; c_count];
        for m in 0..(c_count - 1) {
            let mut s = 0.0;
            for (j, &wj) in wi.iter().enumerate() {
                s += wj * params.deltas[m][j];
            }
            nu[m] = s;
        }
        let lse = log_sum_exp(&nu)?;
        let u = rng.next_f64();
        let mut cum = 0.0;
        let mut chosen = c_count - 1;
        for (c, &nv) in nu.iter().enumerate() {
            cum += (nv - lse).exp();
            if u <= cum {
                chosen = c;
                break;
            }
        }
        chosen
    };

    let mut mu = 0.0;
    for (j, &xj) in xi.iter().enumerate() {
        mu += xj * params.betas[comp][j];
    }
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
    Ok((yi, comp))
}

fn simulate_mc_cohort(
    n: usize,
    params: &AldvmmParams,
    cfg: &AldvmmConfig,
    seed_stream: u64,
) -> QalyResult<(Vec<f64>, Matrix, Matrix)> {
    let mut rng = Xoshiro256PlusPlus::from_stream(MASTER_SEED_MC, seed_stream);
    let sigmas = params.sigmas();
    let p = 3;
    let q = 2;
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * p);
    let mut w_data = Vec::with_capacity(n * q);

    for _ in 0..n {
        let sev = rng.next_standard_normal();
        let treat = if rng.next_bernoulli(0.5) { 1.0 } else { 0.0 };
        let xi = [1.0, sev, treat];
        let wi = [1.0, sev];
        let (yi, _) = draw_from_params(&mut rng, params, cfg, &xi, &wi, &sigmas)?;
        y.push(yi);
        x_data.extend_from_slice(&xi);
        w_data.extend_from_slice(&wi);
    }

    Ok((
        y,
        Matrix::from_row_major(n, p, x_data)?,
        Matrix::from_row_major(n, q, w_data)?,
    ))
}

struct ClinicalCohort {
    y: Vec<f64>,
    x: Matrix,
    w: Matrix,
    true_classes: Vec<usize>,
    n_lower: usize,
    n_interior: usize,
    n_full_health: usize,
}

fn simulate_clinical_cohort(
    n: usize,
    params: &AldvmmParams,
    cfg: &AldvmmConfig,
) -> QalyResult<ClinicalCohort> {
    let mut rng = Xoshiro256PlusPlus::from_seed(MASTER_SEED_EMP);
    let sigmas = params.sigmas();
    let p = 4;
    let q = 3;
    let tol = cfg.boundary_tol;
    let psi1 = cfg.lower_limit.unwrap_or(f64::NEG_INFINITY);

    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * p);
    let mut w_data = Vec::with_capacity(n * q);
    let mut true_classes = Vec::with_capacity(n);
    let mut n_lower = 0_usize;
    let mut n_interior = 0_usize;
    let mut n_full_health = 0_usize;

    for _ in 0..n {
        let haq = rng.next_standard_normal();
        let age_std = rng.next_standard_normal();
        let pain_vas = (0.55 * haq + 0.835_164_654_4 * rng.next_standard_normal()).clamp(-3.0, 3.0);
        let treat = if rng.next_bernoulli(0.5) { 1.0 } else { 0.0 };
        let xi = [1.0, haq, age_std, treat];
        let wi = [1.0, haq, pain_vas];
        let (yi, comp) = draw_from_params(&mut rng, params, cfg, &xi, &wi, &sigmas)?;

        if yi <= psi1 + tol {
            n_lower += 1;
        } else if yi >= cfg.full_health_value - tol {
            n_full_health += 1;
        } else {
            n_interior += 1;
        }

        y.push(yi);
        x_data.extend_from_slice(&xi);
        w_data.extend_from_slice(&wi);
        true_classes.push(comp);
    }

    Ok(ClinicalCohort {
        y,
        x: Matrix::from_row_major(n, p, x_data)?,
        w: Matrix::from_row_major(n, q, w_data)?,
        true_classes,
        n_lower,
        n_interior,
        n_full_health,
    })
}

// ============================================================================
// Part 1: Monte Carlo Finite-Sample Size, Power, Bias, RMSE & 95% CI Coverage
// ============================================================================

#[derive(Clone, Copy)]
struct ParamSummary {
    bias: f64,
    emp_sd: f64,
    mean_se_sw: f64,
    mean_se_hess: f64,
    rmse: f64,
    cov_sw_95: f64,
    reject_sw_05: f64,
}

#[derive(Clone, Copy)]
struct PredSummary {
    true_val: f64,
    bias: f64,
    rmse: f64,
    cov_95: f64,
}

#[derive(Clone)]
struct McRepRecord {
    converged: bool,
    ok: bool,
    theta: [f64; 10],
    se_sw: [f64; 10],
    se_hess: [f64; 10],
    ald_mild: (f64, f64),
    ald_sev: (f64, f64),
    ols_mild: (f64, f64),
    ols_sev: (f64, f64),
    ols_infeasible_pct: f64,
}

struct McCellSummary {
    n: usize,
    is_h1: bool,
    n_ok: usize,
    n_conv: usize,
    conv_pct: f64,
    // Tracked indices: 2=beta0_treat, 5=beta1_treat, 1=beta0_sev, 9=delta0_sev
    b0_treat: ParamSummary,
    b1_treat: ParamSummary,
    b0_sev: ParamSummary,
    d0_sev: ParamSummary,
    ald_mild: PredSummary,
    ald_sev: PredSummary,
    ols_mild: PredSummary,
    ols_sev: PredSummary,
    ols_infeasible_pct: f64,
    elapsed_ms: f64,
}

fn summarize_param(recs: &[McRepRecord], idx: usize, truth: f64) -> QalyResult<ParamSummary> {
    let mut est_acc = WelfordAccumulator::new();
    let mut se_sw_sum = NeumaierSum::new();
    let mut se_hess_sum = NeumaierSum::new();
    let mut sq_err = NeumaierSum::new();
    let mut cov_cnt = 0_usize;
    let mut rej_cnt = 0_usize;
    let mut n_used = 0_usize;

    for r in recs {
        if !r.ok {
            continue;
        }
        let est = r.theta[idx];
        let se_sw = r.se_sw[idx];
        let se_hess = r.se_hess[idx];
        if !est.is_finite() || !se_sw.is_finite() || se_sw <= 0.0 || !se_hess.is_finite() {
            continue;
        }
        n_used += 1;
        est_acc.push(est)?;
        se_sw_sum.add(se_sw);
        se_hess_sum.add(se_hess);
        let err = est - truth;
        sq_err.add(err * err);
        if (est - truth).abs() <= Z_975 * se_sw {
            cov_cnt += 1;
        }
        if est.abs() > Z_975 * se_sw {
            rej_cnt += 1;
        }
    }

    let nf = n_used.max(1) as f64;
    let mean = est_acc.mean().unwrap_or(f64::NAN);
    Ok(ParamSummary {
        bias: mean - truth,
        emp_sd: est_acc.sample_sd().unwrap_or(f64::NAN),
        mean_se_sw: se_sw_sum.total() / nf,
        mean_se_hess: se_hess_sum.total() / nf,
        rmse: (sq_err.total() / nf).sqrt(),
        cov_sw_95: 100.0 * (cov_cnt as f64) / nf,
        reject_sw_05: 100.0 * (rej_cnt as f64) / nf,
    })
}

fn summarize_pred<F>(recs: &[McRepRecord], truth: f64, extract: F) -> PredSummary
where
    F: Fn(&McRepRecord) -> (f64, f64),
{
    let mut err_sum = NeumaierSum::new();
    let mut sq_err = NeumaierSum::new();
    let mut cov_cnt = 0_usize;
    let mut n_used = 0_usize;

    for r in recs {
        if !r.ok {
            continue;
        }
        let (pred, se) = extract(r);
        if !pred.is_finite() || !se.is_finite() || se <= 0.0 {
            continue;
        }
        n_used += 1;
        let e = pred - truth;
        err_sum.add(e);
        sq_err.add(e * e);
        if e.abs() <= Z_975 * se {
            cov_cnt += 1;
        }
    }

    let nf = n_used.max(1) as f64;
    PredSummary {
        true_val: truth,
        bias: err_sum.total() / nf,
        rmse: (sq_err.total() / nf).sqrt(),
        cov_95: 100.0 * (cov_cnt as f64) / nf,
    }
}

fn run_mc_cell(
    n: usize,
    tau0: f64,
    tau1: f64,
    is_h1: bool,
    cell_id: u64,
    n_threads: usize,
) -> QalyResult<McCellSummary> {
    let t0 = Instant::now();
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let (psi1, psi2) = us.aldvmm_bounds();

    let true_params = AldvmmParams {
        betas: vec![vec![0.22, -0.22, tau0], vec![0.84, -0.06, tau1]],
        log_sigmas: vec![0.18_f64.ln(), 0.08_f64.ln()],
        deltas: vec![vec![-0.30, 0.90]],
    };
    let true_theta = true_params.pack();

    let base_cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(psi1),
        upper_gap_limit: psi2,
        full_health_value: 1.0,
        em_max_iter: 120,
        em_tol: 1e-7,
        bfgs_max_iter: 400,
        grad_tol: 1e-7,
        n_restarts: 3,
        n_threads: Some(1),
        small_sample_dof: true,
        ..AldvmmConfig::default()
    };

    // Extreme clinical evaluation profiles (treated arm): mild (sev = -2) & severe (sev = +2)
    let x_mild = [1.0, -2.0, 1.0];
    let w_mild = [1.0, -2.0];
    let x_sev = [1.0, 2.0, 1.0];
    let w_sev = [1.0, 2.0];
    let x_eval = Matrix::from_row_major(2, 3, vec![1.0, -2.0, 1.0, 1.0, 2.0, 1.0])?;
    let w_eval = Matrix::from_row_major(2, 2, vec![1.0, -2.0, 1.0, 2.0])?;

    let true_ey_mild = exact_expected_utility(&true_params, &base_cfg, &x_mild, &w_mild)?;
    let true_ey_sev = exact_expected_utility(&true_params, &base_cfg, &x_sev, &w_sev)?;

    let workers = n_threads.clamp(1, N_REPS);
    let chunk_size = N_REPS.div_ceil(workers);
    let mut all_recs = Vec::with_capacity(N_REPS);

    let thread_results: Vec<Vec<McRepRecord>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w_idx in 0..workers {
            let start = w_idx * chunk_size;
            let end = (start + chunk_size).min(N_REPS);
            if start >= end {
                continue;
            }
            let tp_ref = &true_params;
            let cfg_ref = &base_cfg;
            let x_eval_ref = &x_eval;
            let w_eval_ref = &w_eval;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for r in start..end {
                    let stream = cell_id * 100_000 + (r as u64);
                    let mut rep_cfg = cfg_ref.clone();
                    rep_cfg.seed = MASTER_SEED_MC ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15);

                    let fail = McRepRecord {
                        converged: false,
                        ok: false,
                        theta: [f64::NAN; 10],
                        se_sw: [f64::NAN; 10],
                        se_hess: [f64::NAN; 10],
                        ald_mild: (f64::NAN, f64::NAN),
                        ald_sev: (f64::NAN, f64::NAN),
                        ols_mild: (f64::NAN, f64::NAN),
                        ols_sev: (f64::NAN, f64::NAN),
                        ols_infeasible_pct: f64::NAN,
                    };

                    let Ok((y, x, w)) = simulate_mc_cohort(n, tp_ref, &rep_cfg, stream) else {
                        local.push(fail);
                        continue;
                    };
                    let Ok(fit) = fit_aldvmm(&y, &x, &w, &rep_cfg) else {
                        local.push(fail);
                        continue;
                    };
                    let Ok(pred) = predict_aldvmm(&fit, x_eval_ref, w_eval_ref, true) else {
                        local.push(fail);
                        continue;
                    };
                    let Ok(ols) = fit_ols_hc1(&y, &x, psi2, 1.0) else {
                        local.push(fail);
                        continue;
                    };
                    let Ok(ols_mild) = predict_ols_with_se(&ols, &x_mild) else {
                        local.push(fail);
                        continue;
                    };
                    let Ok(ols_sev) = predict_ols_with_se(&ols, &x_sev) else {
                        local.push(fail);
                        continue;
                    };

                    let flat = fit.params.pack();
                    let mut theta_arr = [0.0_f64; 10];
                    let mut se_sw_arr = [0.0_f64; 10];
                    let mut se_hess_arr = [0.0_f64; 10];
                    let mut ok = flat.len() == 10 && fit.inference.std_errors.len() == 10;
                    if ok {
                        for j in 0..10 {
                            theta_arr[j] = flat[j];
                            se_sw_arr[j] = fit.inference.std_errors[j];
                            let vh = fit.inference.vcov_hessian.get(j, j).unwrap_or(-1.0);
                            se_hess_arr[j] = if vh >= 0.0 { vh.sqrt() } else { f64::NAN };
                            if !theta_arr[j].is_finite() || !se_sw_arr[j].is_finite() {
                                ok = false;
                            }
                        }
                    }

                    let (ald_mild_se, ald_sev_se) = match pred.std_error {
                        Some(ref ses) if ses.len() == 2 => (ses[0], ses[1]),
                        _ => (f64::NAN, f64::NAN),
                    };

                    local.push(McRepRecord {
                        converged: fit.diagnostics.converged,
                        ok,
                        theta: theta_arr,
                        se_sw: se_sw_arr,
                        se_hess: se_hess_arr,
                        ald_mild: (pred.expected_utility[0], ald_mild_se),
                        ald_sev: (pred.expected_utility[1], ald_sev_se),
                        ols_mild,
                        ols_sev,
                        ols_infeasible_pct: ols.infeasible_pct,
                    });
                }
                local
            }));
        }
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    for batch in thread_results {
        all_recs.extend(batch);
    }

    let n_ok = all_recs.iter().filter(|r| r.ok).count();
    let n_conv = all_recs.iter().filter(|r| r.ok && r.converged).count();
    let conv_pct = 100.0 * (n_conv as f64) / (N_REPS as f64);

    let mut infeas_sum = NeumaierSum::new();
    let mut infeas_cnt = 0_usize;
    for r in &all_recs {
        if r.ok && r.ols_infeasible_pct.is_finite() {
            infeas_sum.add(r.ols_infeasible_pct);
            infeas_cnt += 1;
        }
    }

    Ok(McCellSummary {
        n,
        is_h1,
        n_ok,
        n_conv,
        conv_pct,
        b0_treat: summarize_param(&all_recs, 2, true_theta[2])?,
        b1_treat: summarize_param(&all_recs, 5, true_theta[5])?,
        b0_sev: summarize_param(&all_recs, 1, true_theta[1])?,
        d0_sev: summarize_param(&all_recs, 9, true_theta[9])?,
        ald_mild: summarize_pred(&all_recs, true_ey_mild, |r| r.ald_mild),
        ald_sev: summarize_pred(&all_recs, true_ey_sev, |r| r.ald_sev),
        ols_mild: summarize_pred(&all_recs, true_ey_mild, |r| r.ols_mild),
        ols_sev: summarize_pred(&all_recs, true_ey_sev, |r| r.ols_sev),
        ols_infeasible_pct: infeas_sum.total() / (infeas_cnt.max(1) as f64),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// Part 2A: Clinical Specification Ladder Helpers
// ============================================================================

struct SpecRow {
    label: String,
    k: usize,
    log_lik: Option<f64>,
    aic: Option<f64>,
    aicc: Option<f64>,
    bic: Option<f64>,
    rmse: f64,
    mae: f64,
    pred_p_full: f64,
    infeasible_pct: f64,
    grad_inf: Option<f64>,
    cond_h: Option<f64>,
    converged: bool,
}

fn eval_aldvmm_spec(
    label: &str,
    fit: &AldvmmFit,
    y: &[f64],
    x: &Matrix,
    w: &Matrix,
) -> QalyResult<SpecRow> {
    let pred = predict_aldvmm(fit, x, w, false)?;
    let n = y.len();
    let mut sq = NeumaierSum::new();
    let mut ab = NeumaierSum::new();
    let mut pf = NeumaierSum::new();
    let mut infeas = 0_usize;
    let ymax = fit.config.full_health_value;

    for i in 0..n {
        let e = y[i] - pred.expected_utility[i];
        sq.add(e * e);
        ab.add(e.abs());
        pf.add(pred.prob_full_health[i]);
        let yh = pred.expected_utility[i];
        if yh > ymax || yh < fit.config.lower_limit.unwrap_or(f64::NEG_INFINITY) {
            infeas += 1;
        }
    }

    Ok(SpecRow {
        label: label.to_string(),
        k: fit.diagnostics.n_params,
        log_lik: Some(fit.diagnostics.log_likelihood),
        aic: Some(fit.diagnostics.aic),
        aicc: Some(fit.diagnostics.aicc),
        bic: Some(fit.diagnostics.bic),
        rmse: (sq.total() / (n as f64)).sqrt(),
        mae: ab.total() / (n as f64),
        pred_p_full: pf.total() / (n as f64),
        infeasible_pct: 100.0 * (infeas as f64) / (n as f64),
        grad_inf: Some(fit.diagnostics.grad_inf_norm),
        cond_h: Some(fit.inference.hessian_cond_est),
        converged: fit.diagnostics.converged,
    })
}

fn build_treatment_counterfactual(
    x: &Matrix,
    treat_col: usize,
    treat_val: f64,
) -> QalyResult<Matrix> {
    let rows = x.rows();
    let cols = x.cols();
    let mut data = x.as_slice().to_vec();
    for i in 0..rows {
        data[i * cols + treat_col] = treat_val;
    }
    Matrix::from_row_major(rows, cols, data)
}

// ============================================================================
// Part 2C: Stylized National GBD 20x6 Burden of Disease Setup
// ============================================================================

struct NationalGbdData {
    age_groups: Vec<AgeGroup>,
    lt_inputs: Vec<LifeTableInputRow>,
    cause_inputs: Vec<CauseAgeInput>,
    std_weights: Vec<f64>,
    cause_names: Vec<&'static str>,
}

fn build_national_gbd_data() -> NationalGbdData {
    let age_groups = standard_20_age_groups();
    // US-like stylized 20-group population (~330M total) and mortality rates
    let pops: [f64; 20] = [
        3_700_000.0,
        15_400_000.0,
        20_100_000.0,
        20_800_000.0,
        21_400_000.0,
        22_200_000.0,
        22_800_000.0,
        22_300_000.0,
        21_100_000.0,
        20_400_000.0,
        20_700_000.0,
        21_200_000.0,
        20_600_000.0,
        18_400_000.0,
        15_100_000.0,
        11_200_000.0,
        7_600_000.0,
        4_600_000.0,
        2_300_000.0,
        1_100_000.0,
    ];
    let mort_rates: [f64; 20] = [
        0.00560, 0.00024, 0.00012, 0.00015, 0.00051, 0.00095, 0.00120, 0.00145, 0.00175, 0.00220,
        0.00310, 0.00480, 0.00740, 0.01120, 0.01680, 0.02650, 0.04350, 0.07400, 0.13000, 0.24500,
    ];
    // WHO-style stylized standard population weights summing to 1.0
    let std_weights: Vec<f64> = vec![
        0.0179, 0.0707, 0.0869, 0.0860, 0.0847, 0.0822, 0.0793, 0.0761, 0.0715, 0.0659, 0.0604,
        0.0537, 0.0455, 0.0372, 0.0296, 0.0221, 0.0152, 0.0091, 0.0044, 0.0016,
    ];

    let lt_inputs: Vec<LifeTableInputRow> = age_groups
        .iter()
        .enumerate()
        .map(|(a, ag)| LifeTableInputRow {
            age_group: ag.clone(),
            population: pops[a],
            deaths: pops[a] * mort_rates[a],
            custom_ax: None,
        })
        .collect();

    // 6 major NCD/infectious causes with distinct mortality vs. morbidity profiles
    let cause_names = vec![
        "Ischemic Heart Disease",
        "Stroke (Cerebrovascular)",
        "Rheumatoid Arthritis & MSK",
        "COPD",
        "Type 2 Diabetes",
        "Lower Respiratory Infections",
    ];
    let death_shares: [f64; 6] = [0.22, 0.07, 0.008, 0.06, 0.035, 0.025];
    let dws: [f64; 6] = [0.179, 0.248, 0.215, 0.185, 0.133, 0.051];
    let dw_rel_se: [f64; 6] = [0.12, 0.14, 0.15, 0.13, 0.14, 0.18];
    let prev_base: [f64; 6] = [0.002, 0.001, 0.018, 0.004, 0.006, 0.012];
    let prev_slope: [f64; 6] = [0.007, 0.004, 0.012, 0.006, 0.010, 0.0015];

    let mut cause_inputs = Vec::with_capacity(20 * 6);
    for (a, ag) in age_groups.iter().enumerate() {
        let total_d = pops[a] * mort_rates[a];
        let af = a as f64;
        for c in 0..6 {
            let age_death_mult = match c {
                // LRI hits youngest and oldest harder
                5 => {
                    if a <= 1 {
                        3.5
                    } else if a >= 14 {
                        1.4
                    } else {
                        0.6
                    }
                }
                // RA/MSK slightly higher in mid/older life
                2 => {
                    if a >= 8 {
                        1.2
                    } else {
                        0.4
                    }
                }
                // IHD/Stroke/COPD concentrate at older ages
                0 | 1 | 3 => {
                    if a < 6 {
                        0.15
                    } else {
                        0.7 + 0.05 * af
                    }
                }
                _ => {
                    if a < 5 {
                        0.2
                    } else {
                        0.8 + 0.03 * af
                    }
                }
            };
            let deaths = (total_d * death_shares[c] * age_death_mult).max(0.0);
            let deaths_se = if deaths > 0.0 {
                // Poisson + modest vital-registration uncertainty
                (deaths + (0.025 * deaths).powi(2)).sqrt()
            } else {
                0.0
            };

            let prev = match c {
                5 => (prev_base[c] + prev_slope[c] * (af - 9.0).abs() * 0.6).clamp(0.001, 0.15),
                2 => (prev_base[c] + prev_slope[c] * (af - 3.0).max(0.0) * 1.15).clamp(0.001, 0.30),
                _ => (prev_base[c] + prev_slope[c] * (af - 4.0).max(0.0)).clamp(0.0005, 0.28),
            };
            let prev_se = 0.08 * prev;

            cause_inputs.push(CauseAgeInput {
                cause_id: c,
                cause_name: cause_names[c].to_string(),
                age_index: ag.index,
                population: pops[a],
                deaths,
                deaths_se,
                prevalence: prev,
                prevalence_se: prev_se,
                disability_weight: dws[c],
                disability_weight_se: dws[c] * dw_rel_se[c],
                mean_age_at_death: None,
                remaining_le_se: 0.0,
            });
        }
    }

    NationalGbdData {
        age_groups,
        lt_inputs,
        cause_inputs,
        std_weights,
        cause_names,
    }
}

// ============================================================================
// Main Driver & LaTeX Table Emitters
// ============================================================================

fn main() -> QalyResult<()> {
    let total_start = Instant::now();
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);

    println!("=============================================================================");
    println!("  qaly-rs Deepening Pass 3: PhD Empirical Replication & Monte Carlo Study");
    println!(
        "  Threads available: {n_threads} | MC replications/cell: {N_REPS} | GBD draws: 10,000"
    );
    println!("=============================================================================");

    // ------------------------------------------------------------------------
    // PART 1: Monte Carlo Finite-Sample Size, Power, Bias, RMSE & Coverage
    // ------------------------------------------------------------------------
    println!(
        "\n[Part 1] Running Monte Carlo Study (2-comp ALDVMM, US Pickard 2019 [-0.573, 0.943])"
    );
    println!("  True DGP: C=2, p=3 [1,sev,treat], q=2 [1,sev], K=10");
    println!("  H0: tau_0 = 0.000, tau_1 = 0.000 | H1: tau_0 = 0.080, tau_1 = 0.030");

    let mut mc_h0 = Vec::with_capacity(N_GRID.len());
    let mut mc_h1 = Vec::with_capacity(N_GRID.len());

    for (idx, &n) in N_GRID.iter().enumerate() {
        let cell0 = run_mc_cell(n, 0.0, 0.0, false, 1 + idx as u64, n_threads)?;
        println!(
            "  H0 N={n:>4}: ok={}/{} conv={} ({:.1}%) | b0_t size={:.1}% cov={:.1}% rmse={:.4} (SE_SW={:.4}, SE_H={:.4}) | b1_t size={:.1}% cov={:.1}% rmse={:.4} | b0_sev bias={:+.4} cov={:.1}% | {:.0} ms",
            cell0.n_ok,
            N_REPS,
            cell0.n_conv,
            cell0.conv_pct,
            cell0.b0_treat.reject_sw_05,
            cell0.b0_treat.cov_sw_95,
            cell0.b0_treat.rmse,
            cell0.b0_treat.mean_se_sw,
            cell0.b0_treat.mean_se_hess,
            cell0.b1_treat.reject_sw_05,
            cell0.b1_treat.cov_sw_95,
            cell0.b1_treat.rmse,
            cell0.b0_sev.bias,
            cell0.b0_sev.cov_sw_95,
            cell0.elapsed_ms,
        );
        mc_h0.push(cell0);

        let cell1 = run_mc_cell(n, 0.080, 0.030, true, 11 + idx as u64, n_threads)?;
        println!(
            "  H1 N={n:>4}: ok={}/{} conv={} ({:.1}%) | b0_t pow={:.1}% cov={:.1}% rmse={:.4} (SE_SW={:.4}, SE_H={:.4}) | b1_t pow={:.1}% cov={:.1}% rmse={:.4} | {:.0} ms",
            cell1.n_ok,
            N_REPS,
            cell1.n_conv,
            cell1.conv_pct,
            cell1.b0_treat.reject_sw_05,
            cell1.b0_treat.cov_sw_95,
            cell1.b0_treat.rmse,
            cell1.b0_treat.mean_se_sw,
            cell1.b0_treat.mean_se_hess,
            cell1.b1_treat.reject_sw_05,
            cell1.b1_treat.cov_sw_95,
            cell1.b1_treat.rmse,
            cell1.elapsed_ms,
        );
        mc_h1.push(cell1);
    }

    println!("\n  [Part 1B] Extreme-Severity Conditional Utility E[Y | sev, treat=1] (H1): ALDVMM vs OLS");
    for c in &mc_h1 {
        println!(
            "  N={:>4} | Mild(sev=-2, true={:.4}): ALDVMM bias={:+.4} rmse={:.4} cov={:.1}% vs OLS bias={:+.4} rmse={:.4} cov={:.1}%",
            c.n, c.ald_mild.true_val, c.ald_mild.bias, c.ald_mild.rmse, c.ald_mild.cov_95,
            c.ols_mild.bias, c.ols_mild.rmse, c.ols_mild.cov_95,
        );
        println!(
            "         | Sev (sev=+2, true={:.4}): ALDVMM bias={:+.4} rmse={:.4} cov={:.1}% vs OLS bias={:+.4} rmse={:.4} cov={:.1}% | OLS infeas={:.2}%",
            c.ald_sev.true_val, c.ald_sev.bias, c.ald_sev.rmse, c.ald_sev.cov_95,
            c.ols_sev.bias, c.ols_sev.rmse, c.ols_sev.cov_95, c.ols_infeasible_pct,
        );
    }

    // ------------------------------------------------------------------------
    // PART 2A: Worked Clinical RA Registry Specification Ladder (N = 2,500)
    // ------------------------------------------------------------------------
    println!("\n[Part 2A] Clinical RA Biologic vs. SoC Specification Ladder (N = 2,500)");
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let (psi1_us, psi2_us) = us.aldvmm_bounds();

    let true_clin = AldvmmParams {
        betas: vec![
            vec![0.02, -0.18, -0.05, 0.09], // Severe refractory
            vec![0.52, -0.10, -0.03, 0.06], // Moderate flare
            vec![0.91, -0.04, -0.01, 0.02], // Remission / near-full-health
        ],
        log_sigmas: vec![0.20_f64.ln(), 0.13_f64.ln(), 0.07_f64.ln()],
        deltas: vec![
            vec![-0.90, 0.85, 0.40], // Class 0 vs 2
            vec![-0.10, 0.35, 0.20], // Class 1 vs 2
        ],
    };
    let clin_cfg_3 = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(psi1_us),
        upper_gap_limit: psi2_us,
        full_health_value: 1.0,
        n_restarts: 5,
        seed: MASTER_SEED_EMP + 3,
        n_threads: Some(n_threads),
        ..AldvmmConfig::default()
    };
    let cohort = simulate_clinical_cohort(2_500, &true_clin, &clin_cfg_3)?;
    let n_clin = cohort.y.len();
    let obs_p_full = (cohort.n_full_health as f64) / (n_clin as f64);
    let c_shares: Vec<f64> = (0..3)
        .map(|c| cohort.true_classes.iter().filter(|&&k| k == c).count() as f64 / (n_clin as f64))
        .collect();
    println!(
        "  Regimes: lower(={psi1_us:.3})={}, interior={}, full_health(=1.000)={} ({:.2}%)",
        cohort.n_lower,
        cohort.n_interior,
        cohort.n_full_health,
        100.0 * obs_p_full
    );
    println!(
        "  Latent class shares: Severe={:.3}, Moderate={:.3}, Remission={:.3}",
        c_shares[0], c_shares[1], c_shares[2]
    );

    // (1) OLS
    let ols_clin = fit_ols_hc1(&cohort.y, &cohort.x, psi2_us, 1.0)?;
    let ols_row = SpecRow {
        label: "OLS (HC1)".to_string(),
        k: cohort.x.cols(),
        log_lik: None,
        aic: None,
        aicc: None,
        bic: None,
        rmse: ols_clin.rmse,
        mae: ols_clin.mae,
        pred_p_full: 0.0,
        infeasible_pct: ols_clin.infeasible_pct,
        grad_inf: None,
        cond_h: None,
        converged: true,
    };

    // (2) 1-Component Gap-Free Two-Limit Tobit (Psi_2 = 1.0)
    let tobit_cfg = AldvmmConfig {
        n_components: 1,
        lower_limit: Some(psi1_us),
        upper_gap_limit: 1.0,
        full_health_value: 1.0,
        n_restarts: 3,
        seed: MASTER_SEED_EMP + 1,
        n_threads: Some(n_threads),
        ..AldvmmConfig::default()
    };
    let fit_tobit = fit_aldvmm(&cohort.y, &cohort.x, &cohort.w, &tobit_cfg)?;
    let tobit_row = eval_aldvmm_spec(
        "1-Comp Tobit (no gap)",
        &fit_tobit,
        &cohort.y,
        &cohort.x,
        &cohort.w,
    )?;

    // (3) 1-Component ALDVMM (with structural gap Psi_2 = 0.943)
    let ald1_cfg = AldvmmConfig {
        n_components: 1,
        lower_limit: Some(psi1_us),
        upper_gap_limit: psi2_us,
        full_health_value: 1.0,
        n_restarts: 3,
        seed: MASTER_SEED_EMP + 2,
        n_threads: Some(n_threads),
        ..AldvmmConfig::default()
    };
    let fit_ald1 = fit_aldvmm(&cohort.y, &cohort.x, &cohort.w, &ald1_cfg)?;
    let ald1_row = eval_aldvmm_spec(
        "1-Comp ALDVMM (gap)",
        &fit_ald1,
        &cohort.y,
        &cohort.x,
        &cohort.w,
    )?;

    // (4) 2-Component ALDVMM
    let ald2_cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(psi1_us),
        upper_gap_limit: psi2_us,
        full_health_value: 1.0,
        n_restarts: 5,
        seed: MASTER_SEED_EMP + 4,
        n_threads: Some(n_threads),
        ..AldvmmConfig::default()
    };
    let fit_ald2 = fit_aldvmm(&cohort.y, &cohort.x, &cohort.w, &ald2_cfg)?;
    let ald2_row = eval_aldvmm_spec("2-Comp ALDVMM", &fit_ald2, &cohort.y, &cohort.x, &cohort.w)?;

    // (5) 3-Component ALDVMM
    let fit_ald3 = fit_aldvmm(&cohort.y, &cohort.x, &cohort.w, &clin_cfg_3)?;
    let ald3_row = eval_aldvmm_spec("3-Comp ALDVMM", &fit_ald3, &cohort.y, &cohort.x, &cohort.w)?;

    let spec_rows = vec![ols_row, tobit_row, ald1_row, ald2_row, ald3_row];
    for sr in &spec_rows {
        println!(
            "  {:<22} K={:>2} ll={:>10} AICc={:>9} BIC={:>10} RMSE={:.4} MAE={:.4} P(Y=1)={:.3} (obs {:.3}) infeas={:.2}% ||g||={:>8} conv={}",
            sr.label,
            sr.k,
            sr.log_lik.map_or("—".to_string(), |v| format!("{v:.2}")),
            sr.aicc.map_or("—".to_string(), |v| format!("{v:.2}")),
            sr.bic.map_or("—".to_string(), |v| format!("{v:.2}")),
            sr.rmse,
            sr.mae,
            sr.pred_p_full,
            obs_p_full,
            sr.infeasible_pct,
            sr.grad_inf.map_or("—".to_string(), |v| format!("{v:.1e}")),
            sr.converged,
        );
    }

    // Detailed parameter table for BIC-selected 3-component ALDVMM
    let param_names = [
        "beta0_const",
        "beta0_haq",
        "beta0_age",
        "beta0_treat",
        "beta1_const",
        "beta1_haq",
        "beta1_age",
        "beta1_treat",
        "beta2_const",
        "beta2_haq",
        "beta2_age",
        "beta2_treat",
        "log_sigma0",
        "log_sigma1",
        "log_sigma2",
        "delta0_const",
        "delta0_haq",
        "delta0_pain",
        "delta1_const",
        "delta1_haq",
        "delta1_pain",
    ];
    let true_clin_flat = true_clin.pack();
    let est_clin_flat = fit_ald3.params.pack();
    println!("\n  3-Comp ALDVMM Parameter Estimates (Sandwich-DOF vs. Hessian SE):");
    println!(
        "  {:<13} {:>8} {:>8} {:>9} {:>9} {:>7} {:>8}",
        "Parameter", "True", "Est", "SE(SW-d)", "SE(Hess)", "SW/H", "z(SW-d)"
    );
    for (j, name) in param_names.iter().enumerate() {
        let se_sw = fit_ald3.inference.std_errors[j];
        let se_h = fit_ald3.inference.vcov_hessian.get(j, j)?.max(0.0).sqrt();
        let ratio = if se_h > 0.0 { se_sw / se_h } else { f64::NAN };
        println!(
            "  {:<13} {:>8.4} {:>8.4} {:>9.4} {:>9.4} {:>7.3} {:>8.2}",
            name,
            true_clin_flat[j],
            est_clin_flat[j],
            se_sw,
            se_h,
            ratio,
            fit_ald3.inference.z_stats[j]
        );
    }

    // ------------------------------------------------------------------------
    // PART 2B: Cross-Country EQ-5D-5L Tariff Sensitivity & 5-Year QALY / ICER
    // ------------------------------------------------------------------------
    println!("\n[Part 2B] Cross-Country EQ-5D-5L Tariff Sensitivity & 5-Year QALY / ICER");
    let uk = ValueSet::for_country(CountryTariff::UnitedKingdom);
    let de = ValueSet::for_country(CountryTariff::Germany);
    let probe_codes: [(u32, &str); 5] = [
        (11_111, "Full health"),
        (11_121, "Slight pain (RA rem.)"),
        (22_232, "Moderate RA"),
        (33_443, "Severe flare"),
        (55_555, "Pit state"),
    ];
    println!(
        "  {:<8} {:<24} {:>8} {:>8} {:>8}",
        "State", "Description", "US(19)", "UK(18)", "DE(18)"
    );
    for (code, desc) in probe_codes {
        let st = HealthState::from_code(code)?;
        println!(
            "  {code:<8} {:<24} {:>8.3} {:>8.3} {:>8.3}",
            desc,
            score_state(st, &us),
            score_state(st, &uk),
            score_state(st, &de),
        );
    }

    // Counterfactual ATE from 3-component ALDVMM: E[Y | treat=1] - E[Y | treat=0]
    let x_t1 = build_treatment_counterfactual(&cohort.x, 3, 1.0)?;
    let x_t0 = build_treatment_counterfactual(&cohort.x, 3, 0.0)?;
    let pred_t1 = predict_aldvmm(&fit_ald3, &x_t1, &cohort.w, true)?;
    let pred_t0 = predict_aldvmm(&fit_ald3, &x_t0, &cohort.w, true)?;
    let mut ate_sum = NeumaierSum::new();
    let mut y1_mean = NeumaierSum::new();
    let mut y0_mean = NeumaierSum::new();
    for i in 0..n_clin {
        y1_mean.add(pred_t1.expected_utility[i]);
        y0_mean.add(pred_t0.expected_utility[i]);
        ate_sum.add(pred_t1.expected_utility[i] - pred_t0.expected_utility[i]);
    }
    let u_bio_0 = y1_mean.total() / (n_clin as f64);
    let u_soc_0 = y0_mean.total() / (n_clin as f64);
    let ate_utility = ate_sum.total() / (n_clin as f64);
    // Conservative mean individual Delta-Method SE (ignoring cross-row covariance)
    let mut avg_se_bio = NeumaierSum::new();
    if let Some(ref ses) = pred_t1.std_error {
        for &s in ses {
            avg_se_bio.add(s);
        }
    }
    let mean_ind_se_t1 = avg_se_bio.total() / (n_clin as f64);

    // 5-year clinical trajectory (annual visits 0..=5)
    let times = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let bio_traj = QalyTrajectory {
        times_years: times.clone(),
        utilities: vec![
            u_soc_0,
            u_bio_0 + 0.03,
            u_bio_0 + 0.04,
            u_bio_0 + 0.035,
            u_bio_0 + 0.025,
            u_bio_0 + 0.015,
        ],
    };
    let soc_traj = QalyTrajectory {
        times_years: times,
        utilities: vec![
            u_soc_0,
            u_soc_0 - 0.01,
            u_soc_0 - 0.025,
            u_soc_0 - 0.04,
            u_soc_0 - 0.055,
            u_soc_0 - 0.07,
        ],
    };
    let delta_cost = 42_000.0;
    println!(
        "\n  ALDVMM Counterfactual: E[U|Bio]={u_bio_0:.4} (mean ind. SE={mean_ind_se_t1:.4}), E[U|SoC]={u_soc_0:.4}, ATE={ate_utility:+.4}"
    );
    for (label, r) in [
        ("Undiscounted (0%)", 0.0),
        ("US ICER (3.0%)", 0.03),
        ("UK NICE (3.5%)", 0.035),
    ] {
        let q_bio = compute_qaly_trapezoidal(&bio_traj, r)?;
        let q_soc = compute_qaly_trapezoidal(&soc_traj, r)?;
        let dq = q_bio - q_soc;
        let icer = delta_cost / dq;
        println!(
            "  {label:<19}: QALY_Bio={q_bio:.4}, QALY_SoC={q_soc:.4}, dQALY={dq:.4}, ICER=${icer:>9.0}/QALY"
        );
    }

    // ------------------------------------------------------------------------
    // PART 2C: National GBD Burden of Disease & 10,000-Draw Monte Carlo UIs
    // ------------------------------------------------------------------------
    println!(
        "\n[Part 2C] Stylized National GBD Burden of Disease (20 ages x 6 causes, R = 10,000)"
    );
    let gbd = build_national_gbd_data();
    let ref_lt = gbd_2010_reference_life_table();

    let lt_classic = build_abridged_life_table(
        &gbd.lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangClassic,
    )?;
    let lt_silcocks = build_abridged_life_table(
        &gbd.lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangSilcocks,
    )?;
    println!(
        "  Abridged LT e_0 = {:.4} yr | Chiang Classic SE = {:.5} yr | Chiang-Silcocks SE = {:.5} yr",
        lt_classic.life_expectancy_at_birth,
        lt_classic.se_life_expectancy_at_birth,
        lt_silcocks.se_life_expectancy_at_birth
    );
    println!(
        "  GBD 2010 Reference: e*(0)={:.2}, e*(50)={:.2}, e*(85)={:.2}, e*(105)={:.2}",
        ref_lt.remaining_life_expectancy(0.0)?,
        ref_lt.remaining_life_expectancy(50.0)?,
        ref_lt.remaining_life_expectancy(85.0)?,
        ref_lt.remaining_life_expectancy(105.0)?,
    );

    let det_raw = compute_daly_deterministic(
        &gbd.age_groups,
        &gbd.cause_inputs,
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        Some(&gbd.std_weights),
    )?;

    let mc_cfg = MonteCarloConfig {
        n_draws: 10_000,
        seed: MASTER_SEED_EMP + 100,
        comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
        discounting: DiscountingConfig::default(),
        n_threads: Some(n_threads),
    };
    let gbd_t0 = Instant::now();
    let mc_gbd = compute_daly_monte_carlo(
        &gbd.age_groups,
        &gbd.cause_inputs,
        &ref_lt,
        mc_cfg,
        Some(&gbd.std_weights),
    )?;
    let gbd_ms = gbd_t0.elapsed().as_secs_f64() * 1000.0;

    let comorb_reduction_pct = 100.0 * (1.0 - mc_gbd.deterministic.total_yld / det_raw.total_yld);
    println!(
        "  Total Pop: {:.0} | Raw YLD: {:.0} | Adj YLD: {:.0} (comorb adj: -{comorb_reduction_pct:.2}%)",
        mc_gbd.deterministic.total_population, det_raw.total_yld, mc_gbd.deterministic.total_yld
    );
    println!(
        "  Total YLL: {:.0} | Total DALY: {:.0} (95% UI: [{:.0}, {:.0}]) | Crude: {:.1}/100k | {:.1} ms",
        mc_gbd.deterministic.total_yll,
        mc_gbd.total_daly.point,
        mc_gbd.total_daly.ui_lower_95,
        mc_gbd.total_daly.ui_upper_95,
        mc_gbd.deterministic.total_crude_daly_rate_100k,
        gbd_ms,
    );

    // ------------------------------------------------------------------------
    // PART 2D: Publication-Ready LaTeX Tables (booktabs + threeparttable)
    // ------------------------------------------------------------------------
    let tex_lines = |lines: &[&str]| {
        for line in lines {
            println!("{line}");
        }
    };

    println!("\n% ==================== BEGIN LATEX TABLE 1 ====================");
    tex_lines(&[
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Monte Carlo Finite-Sample Size, Power, Bias, RMSE, and 95\% CI Coverage: 2-Component ALDVMM ($R = 200$ Replications)}",
        r"\label{tab:mc_aldvmm_power}",
        r"\small",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Scenario & Parameter / Metric & $N$ & Conv.\ (\%) & Bias & Emp.\ SD & Mean SE$^{\text{SW}}$ & RMSE & Cov.\ / Rej.\ (\%) \\",
        r"\midrule",
    ]);
    for c in &mc_h0 {
        println!(
            r"$H_0$ (Size) & $\beta_{{0,\text{{treat}}}} = 0.000$ & {} & {:.1} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} / {:.1} \\",
            c.n,
            c.conv_pct,
            c.b0_treat.bias,
            c.b0_treat.emp_sd,
            c.b0_treat.mean_se_sw,
            c.b0_treat.rmse,
            c.b0_treat.cov_sw_95,
            c.b0_treat.reject_sw_05
        );
        println!(
            r"$H_0$ (Size) & $\beta_{{1,\text{{treat}}}} = 0.000$ & {} & {:.1} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} / {:.1} \\",
            c.n,
            c.conv_pct,
            c.b1_treat.bias,
            c.b1_treat.emp_sd,
            c.b1_treat.mean_se_sw,
            c.b1_treat.rmse,
            c.b1_treat.cov_sw_95,
            c.b1_treat.reject_sw_05
        );
        println!(
            r"$H_0$ (Nuis.) & $\delta_{{0,\text{{sev}}}} = 0.900$ & {} & {:.1} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} / -- \\",
            c.n,
            c.conv_pct,
            c.d0_sev.bias,
            c.d0_sev.emp_sd,
            c.d0_sev.mean_se_sw,
            c.d0_sev.rmse,
            c.d0_sev.cov_sw_95
        );
    }
    tex_lines(&[r"\midrule"]);
    for c in &mc_h1 {
        let _ = c.is_h1;
        println!(
            r"$H_1$ (Power) & $\beta_{{0,\text{{treat}}}} = 0.080$ & {} & {:.1} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} / {:.1} \\",
            c.n,
            c.conv_pct,
            c.b0_treat.bias,
            c.b0_treat.emp_sd,
            c.b0_treat.mean_se_sw,
            c.b0_treat.rmse,
            c.b0_treat.cov_sw_95,
            c.b0_treat.reject_sw_05
        );
        println!(
            r"$H_1$ (Power) & $\beta_{{1,\text{{treat}}}} = 0.030$ & {} & {:.1} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1} / {:.1} \\",
            c.n,
            c.conv_pct,
            c.b1_treat.bias,
            c.b1_treat.emp_sd,
            c.b1_treat.mean_se_sw,
            c.b1_treat.rmse,
            c.b1_treat.cov_sw_95,
            c.b1_treat.reject_sw_05
        );
    }
    tex_lines(&[
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Conditional Expected Utility $\mathbb{E}[Y \mid \text{sev}, \text{treat}=1]$ under $H_1$ --- ALDVMM vs.\ Naive OLS}} \\",
    ]);
    for c in &mc_h1 {
        println!(
            r"Mild ($-2$) & ALDVMM (true ${:.4}$) & {} & {:.1} & {:+.4} & -- & -- & {:.4} & {:.1} / -- \\",
            c.ald_mild.true_val,
            c.n,
            c.conv_pct,
            c.ald_mild.bias,
            c.ald_mild.rmse,
            c.ald_mild.cov_95
        );
        println!(
            r"Mild ($-2$) & OLS HC1 (infeas.\ {:.1}\%) & {} & 100.0 & {:+.4} & -- & -- & {:.4} & {:.1} / -- \\",
            c.ols_infeasible_pct, c.n, c.ols_mild.bias, c.ols_mild.rmse, c.ols_mild.cov_95
        );
        println!(
            r"Severe ($+2$) & ALDVMM (true ${:.4}$) & {} & {:.1} & {:+.4} & -- & -- & {:.4} & {:.1} / -- \\",
            c.ald_sev.true_val, c.n, c.conv_pct, c.ald_sev.bias, c.ald_sev.rmse, c.ald_sev.cov_95
        );
        println!(
            r"Severe ($+2$) & OLS HC1 (infeas.\ {:.1}\%) & {} & 100.0 & {:+.4} & -- & -- & {:.4} & {:.1} / -- \\",
            c.ols_infeasible_pct, c.n, c.ols_sev.bias, c.ols_sev.rmse, c.ols_sev.cov_95
        );
    }
    tex_lines(&[
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}\footnotesize",
        r"\item Notes: US Pickard et al.\ (2019) EQ-5D-5L tariff bounds ($\Psi_1 = -0.573$, $\Psi_2 = 0.943$, $y_{\max} = 1.0$). SE$^{\text{SW}}$ denotes DOF-corrected Huber--White sandwich standard errors; Panel B ALDVMM coverage uses exact gap-jump Delta-Method SEs. Last column reports 95\% CI coverage / $\alpha = 0.05$ rejection rate (size under $H_0$, power under $H_1$).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
    ]);
    println!("% ===================== END LATEX TABLE 1 =====================\n");

    println!("% ==================== BEGIN LATEX TABLE 2 ====================");
    tex_lines(&[
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Clinical EQ-5D-5L Utility Mapping Specification Ladder ($N = 2{,}500$, US Pickard 2019 Tariff)}",
        r"\label{tab:spec_ladder}",
        r"\small",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Model & $K$ & $\ell(\hat{\boldsymbol{\theta}})$ & AIC & BIC & RMSE & MAE & $\widehat{\Pr}(Y=1)$ & $\kappa_1(\mathbf{H})$ \\",
        r"\midrule",
    ]);
    for sr in &spec_rows {
        println!(
            r"{} & {} & {} & {} & {} & {:.4} & {:.4} & {:.3} & {} \\",
            sr.label,
            sr.k,
            sr.log_lik.map_or("--".to_string(), |v| format!("{v:.2}")),
            sr.aic.map_or("--".to_string(), |v| format!("{v:.2}")),
            sr.bic.map_or("--".to_string(), |v| format!("{v:.2}")),
            sr.rmse,
            sr.mae,
            sr.pred_p_full,
            sr.cond_h.map_or("--".to_string(), |v| format!("{v:.1e}")),
        );
    }
    tex_lines(&[
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}\footnotesize",
    ]);
    println!(
        r"\item Notes: Observed full-health mass is $\Pr(Y=1) = {:.3}$ ({} of 2,500 patients); lower-censored mass at $-0.573$ is {} ({:.2}\%). OLS produces {:.2}\% infeasible predictions ($\hat{{y}}_i > 1$ or $\hat{{y}}_i \in (0.943, 1)$).",
        obs_p_full,
        cohort.n_full_health,
        cohort.n_lower,
        100.0 * (cohort.n_lower as f64) / (n_clin as f64),
        ols_clin.infeasible_pct
    );
    tex_lines(&[r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]);
    println!("% ===================== END LATEX TABLE 2 =====================\n");

    println!("% ==================== BEGIN LATEX TABLE 3 ====================");
    tex_lines(&[
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Stylized National GBD Burden of Disease with Multiplicative Comorbidity Adjustment and 10,000-Draw Monte Carlo 95\% UIs}",
        r"\label{tab:gbd_national}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cause & YLL & YLD$^{\text{raw}}$ & YLD$^{\text{adj}}$ & DALY (95\% UI) & Crude & ASR \\",
        r"\midrule",
    ]);
    for c in 0..gbd.cause_names.len() {
        let raw_c = &det_raw.by_cause[c];
        let adj_c = &mc_gbd.deterministic.by_cause[c];
        let mc_c = &mc_gbd.by_cause[c];
        let asr = adj_c.asr_daly_rate_100k.unwrap_or(f64::NAN);
        println!(
            r"{} & {:.0} & {:.0} & {:.0} & {:.0} [{:.0}, {:.0}] & {:.1} & {:.1} \\",
            gbd.cause_names[c].replace('&', r"\&"),
            adj_c.yll,
            raw_c.yld,
            adj_c.yld,
            mc_c.daly.point,
            mc_c.daly.ui_lower_95,
            mc_c.daly.ui_upper_95,
            adj_c.crude_daly_rate_100k,
            asr,
        );
    }
    tex_lines(&[r"\midrule"]);
    println!(
        r"\textbf{{All 6 Causes}} & \textbf{{{:.0}}} & \textbf{{{:.0}}} & \textbf{{{:.0}}} & \textbf{{{:.0} [{:.0}, {:.0}]}} & \textbf{{{:.1}}} & -- \\",
        mc_gbd.deterministic.total_yll,
        det_raw.total_yld,
        mc_gbd.deterministic.total_yld,
        mc_gbd.total_daly.point,
        mc_gbd.total_daly.ui_lower_95,
        mc_gbd.total_daly.ui_upper_95,
        mc_gbd.deterministic.total_crude_daly_rate_100k,
    );
    tex_lines(&[
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}\footnotesize",
    ]);
    println!(
        r"\item Notes: 20 abridged age groups (total population {:.0} million); GBD 2010 normative standard reference life table ($e^*(0) = 86.02$ yr). Crude and ASR are DALYs per 100,000 population. Exact analytical multiplicative comorbidity adjustment reduces total YLD by {:.2}\%. Uncertainty intervals reflect $R = 10{{,}}000$ independent draws with Gamma deaths, Beta prevalences, and across-age shared Beta disability weights.",
        mc_gbd.deterministic.total_population / 1e6,
        comorb_reduction_pct
    );
    tex_lines(&[r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]);
    println!("% ===================== END LATEX TABLE 3 =====================\n");

    println!(
        "Total elapsed wall-clock: {:.2} s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}
