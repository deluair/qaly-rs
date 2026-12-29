//! Adjusted Limited Dependent Variable Mixture Model (ALDVMM) maximum likelihood estimation
//! and Huber–White sandwich inference.
//!
//! Implements Hernández Alava, Wailoo & Ara (2012, *Value in Health* 15(3): 550–561),
//! Hernández Alava et al. (2014, *Medical Decision Making* 34(7): 919–930), and
//! Hernández Alava & Wailoo (2015, *The Stata Journal* 15(3): 737–750).
//!
//! Parity target: `<= 1e-7` on MLE parameter estimates, log-likelihood, expected utilities,
//! and Huber–White sandwich standard errors.

use crate::error::{QalyError, QalyResult};
use crate::linalg::{
    axpy_unrolled4, dot, dot_unrolled4, log_norm_cdf_and_inv_mills_lower,
    log_norm_sf_and_inv_mills_upper, log_sum_exp_small, norm_cdf_and_sf, norm_inf, norm_inv_cdf,
    norm_pdf, norm_sf, softmax_and_lse_small, solve_lu_flat, solve_spd_flat, Matrix, NeumaierSum,
};
use crate::rng::Xoshiro256PlusPlus;

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const Z_975: f64 = 1.959_963_984_540_054;

/// Configuration for ALDVMM multi-component truncated/censored normal mixture MLE.
#[derive(Debug, Clone)]
pub struct AldvmmConfig {
    /// Number of latent Gaussian mixture components `C >= 1`.
    pub n_components: usize,
    /// Optional lower censoring threshold `Psi_1` (e.g., `-0.573` for US EQ-5D-5L; `None` disables lower censoring).
    pub lower_limit: Option<f64>,
    /// Upper structural-gap censoring threshold `Psi_2 <= full_health_value` (e.g., `0.943` for US EQ-5D-5L).
    pub upper_gap_limit: f64,
    /// Utility mass point at full health (`1.0` for standard EQ-5D tariffs).
    pub full_health_value: f64,
    /// Boundary classification tolerance around `Psi_1` and `Psi_2` (default `1e-10`).
    pub boundary_tol: f64,
    /// Maximum EM warm-start iterations per restart.
    pub em_max_iter: usize,
    /// Relative log-likelihood convergence tolerance for EM warm-start.
    pub em_tol: f64,
    /// Maximum BFGS polish iterations per restart.
    pub bfgs_max_iter: usize,
    /// Infinity-norm gradient tolerance for BFGS convergence (default `1e-8`).
    pub grad_tol: f64,
    /// Infinity-norm parameter step tolerance for BFGS convergence.
    pub step_tol: f64,
    /// Relative objective tolerance for BFGS convergence.
    pub rel_tol: f64,
    /// Number of deterministic seeded multi-start initializations (`>= 1`).
    pub n_restarts: usize,
    /// Deterministic 64-bit master seed for multi-start initialization.
    pub seed: u64,
    /// Small ridge stabilizer applied only during early EM weighted regressions (`0.0` during BFGS).
    pub em_ridge: f64,
    /// Clamping bounds `(sigma_min, sigma_max)` preventing collapsed or divergent components.
    pub sigma_bounds: (f64, f64),
    /// Whether to apply small-sample `N / (N - K)` DOF scaling to default sandwich standard errors.
    pub small_sample_dof: bool,
    /// Optional worker thread count for `std::thread::scope` evaluation (`None` uses available parallelism).
    pub n_threads: Option<usize>,
}

impl Default for AldvmmConfig {
    fn default() -> Self {
        Self {
            n_components: 3,
            lower_limit: Some(-0.573),
            upper_gap_limit: 0.943,
            full_health_value: 1.0,
            boundary_tol: 1e-10,
            em_max_iter: 150,
            em_tol: 1e-7,
            bfgs_max_iter: 500,
            grad_tol: 1e-8,
            step_tol: 1e-10,
            rel_tol: 1e-12,
            n_restarts: 5,
            seed: 2026_0505,
            em_ridge: 1e-6,
            sigma_bounds: (1e-4, 1e2),
            small_sample_dof: true,
            n_threads: None,
        }
    }
}

impl AldvmmConfig {
    /// Validates mathematical consistency of the ALDVMM configuration.
    pub fn validate(&self) -> QalyResult<()> {
        if self.n_components == 0 {
            return Err(QalyError::InvalidParameter {
                name: "n_components",
                detail: "must be >= 1".to_string(),
            });
        }
        if !self.upper_gap_limit.is_finite()
            || !self.full_health_value.is_finite()
            || !self.boundary_tol.is_finite()
            || self.boundary_tol < 0.0
        {
            return Err(QalyError::NonFiniteValue {
                context: "AldvmmConfig::validate",
            });
        }
        if self.upper_gap_limit > self.full_health_value {
            return Err(QalyError::InvalidParameter {
                name: "upper_gap_limit",
                detail: format!(
                    "Psi_2 ({}) must be <= full_health_value ({})",
                    self.upper_gap_limit, self.full_health_value
                ),
            });
        }
        if let Some(lo) = self.lower_limit {
            if !lo.is_finite() || lo >= self.upper_gap_limit {
                return Err(QalyError::InvalidParameter {
                    name: "lower_limit",
                    detail: format!(
                        "Psi_1 ({lo}) must be finite and strictly < Psi_2 ({})",
                        self.upper_gap_limit
                    ),
                });
            }
        }
        if self.n_restarts == 0 {
            return Err(QalyError::InvalidParameter {
                name: "n_restarts",
                detail: "must be >= 1".to_string(),
            });
        }
        if !(self.sigma_bounds.0.is_finite()
            && self.sigma_bounds.1.is_finite()
            && self.sigma_bounds.0 > 0.0
            && self.sigma_bounds.0 < self.sigma_bounds.1)
        {
            return Err(QalyError::InvalidParameter {
                name: "sigma_bounds",
                detail: "must satisfy 0 < sigma_min < sigma_max".to_string(),
            });
        }
        Ok(())
    }

    fn effective_threads(&self) -> usize {
        match self.n_threads {
            Some(t) => t.max(1),
            None => std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1),
        }
    }
}

/// Structured parameter blocks of a `C`-component ALDVMM model.
///
/// Canonical flat vector ordering (`K = C * p + C + (C - 1) * q`):
/// `[beta_0, ..., beta_{C-1}, log_sigma_0, ..., log_sigma_{C-1}, delta_0, ..., delta_{C-2}]`.
#[derive(Debug, Clone)]
pub struct AldvmmParams {
    /// Component mean regression coefficients: `betas[c]` has length `p` (`c = 0..C`).
    pub betas: Vec<Vec<f64>>,
    /// Unconstrained log standard deviations `eta_c = ln(sigma_c)` (`c = 0..C`).
    pub log_sigmas: Vec<f64>,
    /// Multinomial logit mixing coefficients: `deltas[m]` has length `q` (`m = 0..C-1`);
    /// reference component `C - 1` is fixed at `0`.
    pub deltas: Vec<Vec<f64>>,
}

impl AldvmmParams {
    /// Returns the total free parameter count `K = C*p + C + (C-1)*q`.
    pub fn num_params(&self) -> usize {
        let c = self.betas.len();
        let p = self.betas.first().map_or(0, Vec::len);
        let q = self.deltas.first().map_or(0, Vec::len);
        c * p + c + c.saturating_sub(1) * q
    }

    /// Packs the structured parameter blocks into the canonical flat vector `theta` of length `K`.
    pub fn pack(&self) -> Vec<f64> {
        let mut theta = Vec::with_capacity(self.num_params());
        for b in &self.betas {
            theta.extend_from_slice(b);
        }
        theta.extend_from_slice(&self.log_sigmas);
        for d in &self.deltas {
            theta.extend_from_slice(d);
        }
        theta
    }

    /// Unpacks a flat parameter vector `theta` of length `K = C*p + C + (C-1)*q` into blocks.
    pub fn unpack(theta: &[f64], n_components: usize, p: usize, q: usize) -> QalyResult<Self> {
        let expected = n_components * p + n_components + n_components.saturating_sub(1) * q;
        if theta.len() != expected {
            return Err(QalyError::DimensionMismatch {
                context: "AldvmmParams::unpack",
                expected: expected.to_string(),
                actual: theta.len().to_string(),
            });
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err(QalyError::NonFiniteValue {
                context: "AldvmmParams::unpack",
            });
        }
        let mut cursor = 0;
        let mut betas = Vec::with_capacity(n_components);
        for _ in 0..n_components {
            betas.push(theta[cursor..cursor + p].to_vec());
            cursor += p;
        }
        let log_sigmas = theta[cursor..cursor + n_components].to_vec();
        cursor += n_components;
        let mut deltas = Vec::with_capacity(n_components.saturating_sub(1));
        for _ in 0..n_components.saturating_sub(1) {
            deltas.push(theta[cursor..cursor + q].to_vec());
            cursor += q;
        }
        Ok(Self {
            betas,
            log_sigmas,
            deltas,
        })
    }

    /// Returns the component standard deviations `sigma_c = exp(log_sigmas[c])`.
    pub fn sigmas(&self) -> Vec<f64> {
        self.log_sigmas.iter().map(|&eta| eta.exp()).collect()
    }
}

/// Covariance estimator family for ALDVMM inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceType {
    /// Model-based inverse observed information `H^{-1}`.
    InverseHessian,
    /// Outer product of gradients (BHHH) `J^{-1}`.
    Opg,
    /// Asymptotic Huber–White robust sandwich `H^{-1} J H^{-1}`.
    Sandwich,
    /// Small-sample DOF-adjusted Huber–White sandwich `(N / (N - K)) H^{-1} J H^{-1}`.
    SandwichSmallSample,
}

/// Complete asymptotic and finite-sample inference results at the ALDVMM MLE.
#[derive(Debug, Clone)]
pub struct AldvmmInference {
    /// Primary covariance estimator used for `std_errors`, `z_stats`, `p_values`, and CIs.
    pub primary_covariance: CovarianceType,
    /// Parameter standard errors aligned with canonical flat `theta`.
    pub std_errors: Vec<f64>,
    /// Wald `z`-statistics `theta_hat / SE`.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal `p`-values `2 * (1 - Phi(|z|))`.
    pub p_values: Vec<f64>,
    /// Lower 95% confidence bounds.
    pub ci_lower: Vec<f64>,
    /// Upper 95% confidence bounds.
    pub ci_upper: Vec<f64>,
    /// Observed negative Hessian inverse `H^{-1}` (`K x K`).
    pub vcov_hessian: Matrix,
    /// Outer-product-of-gradients inverse `J^{-1}` (`K x K`), when invertible.
    pub vcov_opg: Option<Matrix>,
    /// Asymptotic Huber–White sandwich covariance `H^{-1} J H^{-1}` (`K x K`).
    pub vcov_sandwich: Matrix,
    /// Small-sample DOF-corrected sandwich covariance `(N / (N - K)) H^{-1} J H^{-1}` (`K x K`).
    pub vcov_sandwich_dof: Matrix,
    /// 1-norm condition number estimate of the observed information matrix `H`.
    pub hessian_cond_est: f64,
    /// Residual degrees of freedom `N - K`.
    pub dof_residual: usize,
}

/// Convergence, likelihood, and model-selection diagnostics for a fitted ALDVMM.
#[derive(Debug, Clone)]
pub struct AldvmmDiagnostics {
    /// Maximized sample log-likelihood `ell(theta_hat)`.
    pub log_likelihood: f64,
    /// Akaike Information Criterion `-2 ell + 2 K`.
    pub aic: f64,
    /// Small-sample corrected AIC (`AIC + 2 K (K + 1) / (N - K - 1)`).
    pub aicc: f64,
    /// Bayesian Information Criterion `-2 ell + K ln(N)`.
    pub bic: f64,
    /// Whether the BFGS polish met gradient or step/relative tolerances.
    pub converged: bool,
    /// EM warm-start iterations taken by the winning restart.
    pub em_iterations: usize,
    /// BFGS polish iterations taken by the winning restart.
    pub bfgs_iterations: usize,
    /// Final infinity norm of the analytical gradient `||g(theta_hat)||_inf`.
    pub grad_inf_norm: f64,
    /// Sample-average posterior mixing probabilities across the `C` components.
    pub component_shares: Vec<f64>,
    /// Sample size `N`.
    pub n_obs: usize,
    /// Free parameter count `K`.
    pub n_params: usize,
}

/// Complete fitted ALDVMM object returned by [`fit_aldvmm`].
#[derive(Debug, Clone)]
pub struct AldvmmFit {
    /// Model and optimizer configuration used for estimation.
    pub config: AldvmmConfig,
    /// Converged, label-canonicalized parameter estimates.
    pub params: AldvmmParams,
    /// Observed-Hessian, OPG, and Huber–White sandwich covariance inference.
    pub inference: AldvmmInference,
    /// Log-likelihood, AIC/AICc/BIC, and convergence metrics.
    pub diagnostics: AldvmmDiagnostics,
    /// In-sample expected utilities `E[Y_i | x_i, w_i; theta_hat]`.
    pub fitted_values: Vec<f64>,
    /// In-sample posterior responsibility matrix `Gamma` (`N x C`).
    pub posterior_probs: Matrix,
    /// In-sample residuals `y_i - y_hat_i`.
    pub residuals: Vec<f64>,
}

/// Predicted utility summary from a fitted ALDVMM model.
#[derive(Debug, Clone)]
pub struct AldvmmPrediction {
    /// Exact expected observed utility `E[Y_i | x_i, w_i]` accounting for `Psi_1` and gap `[Psi_2, 1]`.
    pub expected_utility: Vec<f64>,
    /// Predicted probability mass at the lower bound `P(Y_i <= Psi_1)`.
    pub prob_lower: Vec<f64>,
    /// Predicted probability mass in the interior `P(Psi_1 < Y_i < Psi_2)`.
    pub prob_interior: Vec<f64>,
    /// Predicted probability mass at full health `P(Y_i = y_max)`.
    pub prob_full_health: Vec<f64>,
    /// Optional Delta-Method prediction standard errors `SE(E[Y_i])`.
    pub std_error: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObsRegime {
    Lower,
    Interior,
    Upper,
}

fn classify_observations(y: &[f64], config: &AldvmmConfig) -> QalyResult<Vec<ObsRegime>> {
    let tol = config.boundary_tol;
    let psi2 = config.upper_gap_limit;
    let ymax = config.full_health_value;
    let has_gap = (ymax - psi2).abs() > tol;

    let mut regimes = Vec::with_capacity(y.len());
    for (idx, &yi) in y.iter().enumerate() {
        if !yi.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "classify_observations",
            });
        }
        if yi > ymax + tol {
            return Err(QalyError::InvalidParameter {
                name: "y",
                detail: format!("observation {idx} ({yi}) exceeds full_health_value ({ymax})"),
            });
        }
        if let Some(psi1) = config.lower_limit {
            if yi < psi1 - tol {
                return Err(QalyError::InvalidParameter {
                    name: "y",
                    detail: format!("observation {idx} ({yi}) is below lower_limit ({psi1})"),
                });
            }
        }
        if yi >= ymax - tol {
            regimes.push(ObsRegime::Upper);
        } else if has_gap && yi > psi2 + tol {
            return Err(QalyError::InvalidParameter {
                name: "y",
                detail: format!(
                    "observation {idx} ({yi}) lies strictly inside structural gap ({psi2}, {ymax})"
                ),
            });
        } else if !has_gap && yi >= psi2 - tol {
            regimes.push(ObsRegime::Upper);
        } else if let Some(psi1) = config.lower_limit {
            if yi <= psi1 + tol {
                regimes.push(ObsRegime::Lower);
            } else {
                regimes.push(ObsRegime::Interior);
            }
        } else {
            regimes.push(ObsRegime::Interior);
        }
    }
    Ok(regimes)
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    dot_unrolled4(a, b)
}

/// Contiguous observation arrays partitioned once into `[Lower | Interior | Upper]`
/// regimes so hot EM, IRLS, BFGS, Newton, Hessian, and OPG loops execute branchlessly
/// with zero `match regime` mispredictions and zero `erfc` calls on interior rows.
struct PartitionedData {
    n: usize,
    n_lo: usize,
    n_in: usize,
    p: usize,
    q: usize,
    y: Vec<f64>,
    x_data: Vec<f64>,
    w_data: Vec<f64>,
    orig_indices: Vec<usize>,
}

impl PartitionedData {
    fn from_matrices(y: &[f64], regimes: &[ObsRegime], x: &Matrix, w: &Matrix) -> Self {
        let n = y.len();
        let p = x.cols();
        let q = w.cols();
        let x_src = x.as_slice();
        let w_src = w.as_slice();

        let mut n_lo = 0_usize;
        let mut n_in = 0_usize;
        for &r in regimes {
            match r {
                ObsRegime::Lower => n_lo += 1,
                ObsRegime::Interior => n_in += 1,
                ObsRegime::Upper => {}
            }
        }

        let mut y_part = vec![0.0_f64; n];
        let mut x_part = vec![0.0_f64; n * p];
        let mut w_part = vec![0.0_f64; n * q];
        let mut orig_indices = vec![0_usize; n];

        let mut cur_lo = 0_usize;
        let mut cur_in = n_lo;
        let mut cur_hi = n_lo + n_in;

        for (i, &r) in regimes.iter().enumerate() {
            let dst = match r {
                ObsRegime::Lower => {
                    let d = cur_lo;
                    cur_lo += 1;
                    d
                }
                ObsRegime::Interior => {
                    let d = cur_in;
                    cur_in += 1;
                    d
                }
                ObsRegime::Upper => {
                    let d = cur_hi;
                    cur_hi += 1;
                    d
                }
            };
            y_part[dst] = y[i];
            x_part[dst * p..(dst + 1) * p].copy_from_slice(&x_src[i * p..(i + 1) * p]);
            w_part[dst * q..(dst + 1) * q].copy_from_slice(&w_src[i * q..(i + 1) * q]);
            orig_indices[dst] = i;
        }

        Self {
            n,
            n_lo,
            n_in,
            p,
            q,
            y: y_part,
            x_data: x_part,
            w_data: w_part,
            orig_indices,
        }
    }

    #[inline]
    fn lo_end(&self) -> usize {
        self.n_lo
    }

    #[inline]
    fn in_end(&self) -> usize {
        self.n_lo + self.n_in
    }
}

/// Register-friendly upper-triangle rank-1 accumulation `xty += g * yt * xi`,
/// `xtx += g * xi * xi^T` with a loop-free fast path for `p == 4`.
#[inline]
fn accum_weighted_normal_eq(g: f64, yt: f64, xi: &[f64], xty_c: &mut [f64], xtx_c: &mut [f64]) {
    let p = xi.len();
    if p == 4 {
        let x0 = xi[0];
        let x1 = xi[1];
        let x2 = xi[2];
        let x3 = xi[3];
        let gy = g * yt;
        xty_c[0] += gy * x0;
        xty_c[1] += gy * x1;
        xty_c[2] += gy * x2;
        xty_c[3] += gy * x3;
        let g0 = g * x0;
        let g1 = g * x1;
        let g2 = g * x2;
        let g3 = g * x3;
        xtx_c[0] += g0 * x0;
        xtx_c[1] += g0 * x1;
        xtx_c[2] += g0 * x2;
        xtx_c[3] += g0 * x3;
        xtx_c[5] += g1 * x1;
        xtx_c[6] += g1 * x2;
        xtx_c[7] += g1 * x3;
        xtx_c[10] += g2 * x2;
        xtx_c[11] += g2 * x3;
        xtx_c[15] += g3 * x3;
    } else {
        axpy_unrolled4(g * yt, xi, xty_c);
        for r in 0..p {
            let gxr = g * xi[r];
            axpy_unrolled4(gxr, &xi[r..p], &mut xtx_c[r * p + r..r * p + p]);
        }
    }
}

/// Computes mixing probabilities `pi` (and returns `lse_nu`) using fused single-pass
/// softmax over stack-friendly slices.
#[inline]
fn eval_mixing_probs(
    wi: &[f64],
    delta_slice: &[f64],
    q: usize,
    c_count: usize,
    nu: &mut [f64],
    pi: &mut [f64],
) -> QalyResult<f64> {
    if c_count == 1 {
        pi[0] = 1.0;
        return Ok(0.0);
    }
    for m in 0..(c_count - 1) {
        nu[m] = dot_unrolled4(wi, &delta_slice[m * q..(m + 1) * q]);
    }
    nu[c_count - 1] = 0.0;
    let lse_nu = softmax_and_lse_small(&nu[..c_count], &mut pi[..c_count])?;
    if !lse_nu.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "eval_mixing_probs(lse_nu)",
        });
    }
    Ok(lse_nu)
}

/// Reusable contiguous flat workspace for zero-allocation ALDVMM log-likelihood and
/// analytical score evaluations inside BFGS / line-search / finite-difference loops.
#[derive(Clone)]
struct LlGradWorkspace {
    inv_sigmas: Vec<f64>,
    neg_eta_const: Vec<f64>,
    grad_local: Vec<f64>,
    grad_comp: Vec<f64>,
    grad_block: Vec<f64>,
    nu: Vec<f64>,
    pi: Vec<f64>,
    d_mu: Vec<f64>,
    d_eta: Vec<f64>,
    log_joint: Vec<f64>,
    gamma: Vec<f64>,
}

impl LlGradWorkspace {
    fn new(c_count: usize, k: usize) -> Self {
        Self {
            inv_sigmas: vec![0.0_f64; c_count],
            neg_eta_const: vec![0.0_f64; c_count],
            grad_local: vec![0.0_f64; k],
            grad_comp: vec![0.0_f64; k],
            grad_block: vec![0.0_f64; k],
            nu: vec![0.0_f64; c_count],
            pi: vec![0.0_f64; c_count],
            d_mu: vec![0.0_f64; c_count],
            d_eta: vec![0.0_f64; c_count],
            log_joint: vec![0.0_f64; c_count],
            gamma: vec![0.0_f64; c_count],
        }
    }
}

/// Evaluates one observation's gradient contribution into `grad_block` using fused
/// posterior probabilities `gamma` and mixing probabilities `pi`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_ll_grad_row(
    xi: &[f64],
    wi: &[f64],
    p: usize,
    q: usize,
    c_count: usize,
    eta_off: usize,
    delta_off: usize,
    gamma: &[f64],
    pi: &[f64],
    d_mu: &[f64],
    d_eta: &[f64],
    grad_block: &mut [f64],
) {
    for c in 0..c_count {
        let g = gamma[c];
        if g > 0.0 {
            let g_mu = g * d_mu[c];
            let b_off = c * p;
            axpy_unrolled4(g_mu, xi, &mut grad_block[b_off..b_off + p]);
            grad_block[eta_off + c] += g * d_eta[c];
        }
        if c + 1 < c_count {
            let diff = g - pi[c];
            let d_off = delta_off + c * q;
            axpy_unrolled4(diff, wi, &mut grad_block[d_off..d_off + q]);
        }
    }
}

#[inline]
fn flush_grad_block(ws: &mut LlGradWorkspace, k: usize) {
    for j in 0..k {
        neumaier_add_in_place(
            &mut ws.grad_local[j],
            &mut ws.grad_comp[j],
            ws.grad_block[j],
        );
        ws.grad_block[j] = 0.0;
    }
}

/// Evaluates log-likelihood and analytical gradient over a slice of [`PartitionedData`]
/// `[start..end)` using three branchless regime loops blocked in 256-row chunks, fused
/// softmax (half the `.exp()` calls), hoisted `-eta - 0.5*ln(2pi)`, and zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn eval_ll_grad_partitioned_chunk_ws(
    start: usize,
    end: usize,
    part: &PartitionedData,
    theta: &[f64],
    config: &AldvmmConfig,
    ws: &mut LlGradWorkspace,
) -> QalyResult<f64> {
    let p = part.p;
    let q = part.q;
    let c_count = config.n_components;
    let k = theta.len();
    let eta_off = c_count * p;
    let delta_off = eta_off + c_count;
    let psi1 = config.lower_limit.unwrap_or(f64::NEG_INFINITY);
    let psi2 = config.upper_gap_limit;
    let delta_slice = &theta[delta_off..];

    for c in 0..c_count {
        let eta = theta[eta_off + c];
        if !eta.is_finite() || !(-30.0..=30.0).contains(&eta) {
            return Err(QalyError::NonFiniteValue {
                context: "eval_ll_grad_partitioned_chunk_ws(log_sigma)",
            });
        }
        ws.inv_sigmas[c] = (-eta).exp();
        ws.neg_eta_const[c] = -eta - HALF_LN_2PI;
    }

    let mut ll_sum = NeumaierSum::new();
    ws.grad_local[..k].fill(0.0);
    ws.grad_comp[..k].fill(0.0);
    ws.grad_block[..k].fill(0.0);

    let lo_end = part.lo_end();
    let in_end = part.in_end();
    let y_data = &part.y;
    let x_data = &part.x_data;
    let w_data = &part.w_data;
    const BLOCK: usize = 256;

    // 1. Lower-censored regime [max(start, 0)..min(end, lo_end))
    let r_lo_s = start.min(lo_end);
    let r_lo_e = end.min(lo_end);
    let mut b_st = r_lo_s;
    while b_st < r_lo_e {
        let b_en = (b_st + BLOCK).min(r_lo_e);
        for i in b_st..b_en {
            let xi = &x_data[i * p..(i + 1) * p];
            let wi = &w_data[i * q..(i + 1) * q];
            let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;
            for c in 0..c_count {
                let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                let inv_s = ws.inv_sigmas[c];
                let z1 = (psi1 - mu) * inv_s;
                let (lf, lam) = log_norm_cdf_and_inv_mills_lower(z1)?;
                ws.d_mu[c] = -lam * inv_s;
                ws.d_eta[c] = -z1 * lam;
                let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
                ws.log_joint[c] = (nu_c - lse_nu) + lf;
            }
            let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
            if !ell_i.is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "eval_ll_grad_partitioned_chunk_ws(lo)",
                });
            }
            ll_sum.add(ell_i);
            accum_ll_grad_row(
                xi,
                wi,
                p,
                q,
                c_count,
                eta_off,
                delta_off,
                &ws.gamma,
                &ws.pi,
                &ws.d_mu,
                &ws.d_eta,
                &mut ws.grad_block,
            );
        }
        flush_grad_block(ws, k);
        b_st = b_en;
    }

    // 2. Interior uncensored regime (zero special-function calls, hoisted constants)
    let r_in_s = start.max(lo_end).min(in_end);
    let r_in_e = end.max(lo_end).min(in_end);
    let mut b_st = r_in_s;
    while b_st < r_in_e {
        let b_en = (b_st + BLOCK).min(r_in_e);
        for i in b_st..b_en {
            let xi = &x_data[i * p..(i + 1) * p];
            let wi = &w_data[i * q..(i + 1) * q];
            let yi = y_data[i];
            let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;
            for c in 0..c_count {
                let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                let inv_s = ws.inv_sigmas[c];
                let z = (yi - mu) * inv_s;
                let z2 = z * z;
                let lf = ws.neg_eta_const[c] - 0.5 * z2;
                ws.d_mu[c] = z * inv_s;
                ws.d_eta[c] = z2 - 1.0;
                let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
                ws.log_joint[c] = (nu_c - lse_nu) + lf;
            }
            let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
            if !ell_i.is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "eval_ll_grad_partitioned_chunk_ws(in)",
                });
            }
            ll_sum.add(ell_i);
            accum_ll_grad_row(
                xi,
                wi,
                p,
                q,
                c_count,
                eta_off,
                delta_off,
                &ws.gamma,
                &ws.pi,
                &ws.d_mu,
                &ws.d_eta,
                &mut ws.grad_block,
            );
        }
        flush_grad_block(ws, k);
        b_st = b_en;
    }

    // 3. Upper-censored / full-health gap regime
    let r_hi_s = start.max(in_end);
    let r_hi_e = end.max(in_end);
    let mut b_st = r_hi_s;
    while b_st < r_hi_e {
        let b_en = (b_st + BLOCK).min(r_hi_e);
        for i in b_st..b_en {
            let xi = &x_data[i * p..(i + 1) * p];
            let wi = &w_data[i * q..(i + 1) * q];
            let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;
            for c in 0..c_count {
                let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                let inv_s = ws.inv_sigmas[c];
                let z2 = (psi2 - mu) * inv_s;
                let (lf, lam) = log_norm_sf_and_inv_mills_upper(z2)?;
                ws.d_mu[c] = lam * inv_s;
                ws.d_eta[c] = z2 * lam;
                let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
                ws.log_joint[c] = (nu_c - lse_nu) + lf;
            }
            let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
            if !ell_i.is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "eval_ll_grad_partitioned_chunk_ws(hi)",
                });
            }
            ll_sum.add(ell_i);
            accum_ll_grad_row(
                xi,
                wi,
                p,
                q,
                c_count,
                eta_off,
                delta_off,
                &ws.gamma,
                &ws.pi,
                &ws.d_mu,
                &ws.d_eta,
                &mut ws.grad_block,
            );
        }
        flush_grad_block(ws, k);
        b_st = b_en;
    }

    for j in 0..k {
        ws.grad_local[j] += ws.grad_comp[j];
    }
    Ok(ll_sum.total())
}

/// Evaluates log-likelihood and analytical gradient over `[start..end)` into `ws.grad_local`
/// with zero heap allocations, fused softmax, fused normal-tail/IMR calls, and block-Neumaier
/// vectorized gradient accumulation.
#[allow(clippy::too_many_arguments)]
fn eval_ll_grad_chunk_ws(
    start: usize,
    end: usize,
    y: &[f64],
    regimes: &[ObsRegime],
    x_data: &[f64],
    w_data: &[f64],
    p: usize,
    q: usize,
    c_count: usize,
    theta: &[f64],
    config: &AldvmmConfig,
    ws: &mut LlGradWorkspace,
) -> QalyResult<f64> {
    let k = theta.len();
    let eta_off = c_count * p;
    let delta_off = eta_off + c_count;
    let psi1 = config.lower_limit.unwrap_or(f64::NEG_INFINITY);
    let psi2 = config.upper_gap_limit;
    let delta_slice = &theta[delta_off..];

    for c in 0..c_count {
        let eta = theta[eta_off + c];
        if !eta.is_finite() || !(-30.0..=30.0).contains(&eta) {
            return Err(QalyError::NonFiniteValue {
                context: "eval_ll_grad_chunk(log_sigma)",
            });
        }
        ws.inv_sigmas[c] = (-eta).exp();
        ws.neg_eta_const[c] = -eta - HALF_LN_2PI;
    }

    let mut ll_sum = NeumaierSum::new();
    ws.grad_local[..k].fill(0.0);
    ws.grad_comp[..k].fill(0.0);
    ws.grad_block[..k].fill(0.0);
    let mut b_st = start;
    while b_st < end {
        let b_en = (b_st + 256).min(end);
        for i in b_st..b_en {
            let xi = &x_data[i * p..(i + 1) * p];
            let wi = &w_data[i * q..(i + 1) * q];
            let yi = y[i];
            let regime = regimes[i];

            let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;

            for c in 0..c_count {
                let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                let inv_s = ws.inv_sigmas[c];
                let lf = match regime {
                    ObsRegime::Lower => {
                        let z1 = (psi1 - mu) * inv_s;
                        let (lf_val, lam) = log_norm_cdf_and_inv_mills_lower(z1)?;
                        ws.d_mu[c] = -lam * inv_s;
                        ws.d_eta[c] = -z1 * lam;
                        lf_val
                    }
                    ObsRegime::Interior => {
                        let z = (yi - mu) * inv_s;
                        let z2 = z * z;
                        ws.d_mu[c] = z * inv_s;
                        ws.d_eta[c] = z2 - 1.0;
                        ws.neg_eta_const[c] - 0.5 * z2
                    }
                    ObsRegime::Upper => {
                        let z2 = (psi2 - mu) * inv_s;
                        let (lf_val, lam) = log_norm_sf_and_inv_mills_upper(z2)?;
                        ws.d_mu[c] = lam * inv_s;
                        ws.d_eta[c] = z2 * lam;
                        lf_val
                    }
                };
                let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
                ws.log_joint[c] = (nu_c - lse_nu) + lf;
            }

            let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
            if !ell_i.is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "eval_ll_grad_chunk(ell_i)",
                });
            }
            ll_sum.add(ell_i);
            accum_ll_grad_row(
                xi,
                wi,
                p,
                q,
                c_count,
                eta_off,
                delta_off,
                &ws.gamma,
                &ws.pi,
                &ws.d_mu,
                &ws.d_eta,
                &mut ws.grad_block,
            );
        }
        flush_grad_block(ws, k);
        b_st = b_en;
    }

    for j in 0..k {
        ws.grad_local[j] += ws.grad_comp[j];
    }
    Ok(ll_sum.total())
}

#[inline]
fn neumaier_add_in_place(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Evaluates ALDVMM log-likelihood and gradient on [`PartitionedData`] reusing `pool`.
fn eval_ll_grad_partitioned_with_pool(
    part: &PartitionedData,
    theta: &[f64],
    config: &AldvmmConfig,
    pool: &mut [LlGradWorkspace],
    grad_out: &mut [f64],
) -> QalyResult<f64> {
    let n = part.n;
    let k = theta.len();
    let n_workers = pool.len();

    if n < 8_192 || n_workers <= 1 {
        let ll = eval_ll_grad_partitioned_chunk_ws(0, n, part, theta, config, &mut pool[0])?;
        grad_out[..k].copy_from_slice(&pool[0].grad_local[..k]);
        return Ok(ll);
    }

    let chunk_size = n.div_ceil(n_workers);
    let active_workers = n.div_ceil(chunk_size);
    let chunk_lls: Vec<QalyResult<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(active_workers);
        for (w_idx, ws) in pool[..active_workers].iter_mut().enumerate() {
            let st = w_idx * chunk_size;
            let en = (st + chunk_size).min(n);
            handles.push(
                s.spawn(move || eval_ll_grad_partitioned_chunk_ws(st, en, part, theta, config, ws)),
            );
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                    algorithm: "eval_ll_grad_partitioned_with_pool(thread)",
                    iterations: 0,
                    metric: f64::NAN,
                }))
            })
            .collect()
    });

    let mut ll_acc = NeumaierSum::new();
    for res in chunk_lls {
        ll_acc.add(res?);
    }
    for (j, g_dst) in grad_out[..k].iter_mut().enumerate() {
        let mut g_acc = NeumaierSum::new();
        for ws in &pool[..active_workers] {
            g_acc.add(ws.grad_local[j]);
        }
        *g_dst = g_acc.total();
    }
    Ok(ll_acc.total())
}

fn eval_ll_grad_partitioned_internal(
    part: &PartitionedData,
    theta: &[f64],
    config: &AldvmmConfig,
    n_threads: usize,
) -> QalyResult<(f64, Vec<f64>)> {
    let k = theta.len();
    let workers = if part.n < 8_192 { 1 } else { n_threads.max(1) };
    let mut pool = vec![LlGradWorkspace::new(config.n_components, k); workers];
    let mut grad = vec![0.0_f64; k];
    let ll = eval_ll_grad_partitioned_with_pool(part, theta, config, &mut pool, &mut grad)?;
    Ok((ll, grad))
}

/// Evaluates ALDVMM log-likelihood and gradient into `grad_out` reusing `pool` workspaces.
#[allow(clippy::too_many_arguments)]
fn eval_ll_grad_with_pool(
    y: &[f64],
    regimes: &[ObsRegime],
    x: &Matrix,
    w: &Matrix,
    theta: &[f64],
    config: &AldvmmConfig,
    pool: &mut [LlGradWorkspace],
    grad_out: &mut [f64],
) -> QalyResult<f64> {
    let n = y.len();
    let p = x.cols();
    let q = w.cols();
    let k = theta.len();
    let c_count = config.n_components;
    let x_data = x.as_slice();
    let w_data = w.as_slice();
    let n_workers = pool.len();

    if n < 8_192 || n_workers <= 1 {
        let ll = eval_ll_grad_chunk_ws(
            0,
            n,
            y,
            regimes,
            x_data,
            w_data,
            p,
            q,
            c_count,
            theta,
            config,
            &mut pool[0],
        )?;
        grad_out[..k].copy_from_slice(&pool[0].grad_local[..k]);
        return Ok(ll);
    }

    let chunk_size = n.div_ceil(n_workers);
    let active_workers = n.div_ceil(chunk_size);
    let chunk_lls: Vec<QalyResult<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(active_workers);
        for (w_idx, ws) in pool[..active_workers].iter_mut().enumerate() {
            let st = w_idx * chunk_size;
            let en = (st + chunk_size).min(n);
            handles.push(s.spawn(move || {
                eval_ll_grad_chunk_ws(
                    st, en, y, regimes, x_data, w_data, p, q, c_count, theta, config, ws,
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                    algorithm: "eval_ll_grad_with_pool(thread)",
                    iterations: 0,
                    metric: f64::NAN,
                }))
            })
            .collect()
    });

    let mut ll_acc = NeumaierSum::new();
    for res in chunk_lls {
        ll_acc.add(res?);
    }
    for (j, g_dst) in grad_out[..k].iter_mut().enumerate() {
        let mut g_acc = NeumaierSum::new();
        for ws in &pool[..active_workers] {
            g_acc.add(ws.grad_local[j]);
        }
        *g_dst = g_acc.total();
    }
    Ok(ll_acc.total())
}

fn eval_ll_grad_internal(
    y: &[f64],
    regimes: &[ObsRegime],
    x: &Matrix,
    w: &Matrix,
    theta: &[f64],
    config: &AldvmmConfig,
    n_threads: usize,
) -> QalyResult<(f64, Vec<f64>)> {
    let k = theta.len();
    let workers = if y.len() < 8_192 { 1 } else { n_threads.max(1) };
    let mut pool = vec![LlGradWorkspace::new(config.n_components, k); workers];
    let mut grad = vec![0.0_f64; k];
    let ll = eval_ll_grad_with_pool(y, regimes, x, w, theta, config, &mut pool, &mut grad)?;
    Ok((ll, grad))
}

/// Evaluates the exact ALDVMM log-likelihood `ell(theta)` and analytical score vector
/// `nabla ell(theta)` of length `K`.
pub fn log_likelihood_and_gradient(
    y: &[f64],
    x: &Matrix,
    w: &Matrix,
    theta: &[f64],
    config: &AldvmmConfig,
) -> QalyResult<(f64, Vec<f64>)> {
    config.validate()?;
    if y.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "log_likelihood_and_gradient",
        });
    }
    if x.rows() != y.len() || w.rows() != y.len() {
        return Err(QalyError::DimensionMismatch {
            context: "log_likelihood_and_gradient",
            expected: format!("X.rows == W.rows == {}", y.len()),
            actual: format!("X.rows = {}, W.rows = {}", x.rows(), w.rows()),
        });
    }
    if x.cols() == 0 || w.cols() == 0 {
        return Err(QalyError::InvalidParameter {
            name: "design_matrix",
            detail: "X and W must each have at least 1 column".to_string(),
        });
    }
    let _ = AldvmmParams::unpack(theta, config.n_components, x.cols(), w.cols())?;
    let regimes = classify_observations(y, config)?;
    eval_ll_grad_internal(y, &regimes, x, w, theta, config, config.effective_threads())
}

/// Zero-allocation weighted ridge regression `(X^T diag(weights) X + ridge * I) beta = X^T diag(weights) y`
/// writing the solution directly into `beta_out` using pre-allocated flat workspace buffers.
#[allow(clippy::too_many_arguments)]
fn weighted_ols_in_place(
    x_data: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    weights: &[f64],
    ridge: f64,
    xtx: &mut [f64],
    xty: &mut [f64],
    chol_buf: &mut [f64],
    lu_buf: &mut [f64],
    perm_buf: &mut [usize],
    y_buf: &mut [f64],
    beta_out: &mut [f64],
) -> QalyResult<()> {
    xtx[..p * p].fill(0.0);
    xty[..p].fill(0.0);

    for i in 0..n {
        let wi = weights[i];
        if wi <= 0.0 {
            continue;
        }
        let xi = &x_data[i * p..(i + 1) * p];
        let wy = wi * y[i];
        for r in 0..p {
            let xir = xi[r];
            let wxr = wi * xir;
            xty[r] += wy * xir;
            axpy_unrolled4(wxr, &xi[r..p], &mut xtx[r * p + r..r * p + p]);
        }
    }
    for r in 0..p {
        xtx[r * p + r] += ridge;
        for c in 0..r {
            xtx[r * p + c] = xtx[c * p + r];
        }
    }
    if solve_spd_flat(p, xtx, xty, chol_buf, y_buf, beta_out).is_ok() {
        Ok(())
    } else {
        solve_lu_flat(p, xtx, xty, lu_buf, perm_buf, beta_out)
    }
}

/// Solves a weighted ridge regression `(X^T diag(weights) X + ridge * I) beta = X^T diag(weights) y`.
fn weighted_ols(x: &Matrix, y: &[f64], weights: &[f64], ridge: f64) -> QalyResult<Vec<f64>> {
    let n = x.rows();
    let p = x.cols();
    let mut xtx = vec![0.0_f64; p * p];
    let mut xty = vec![0.0_f64; p];
    let mut chol_buf = vec![0.0_f64; p * p];
    let mut lu_buf = vec![0.0_f64; p * p];
    let mut perm_buf = vec![0_usize; p];
    let mut y_buf = vec![0.0_f64; p];
    let mut beta_out = vec![0.0_f64; p];
    weighted_ols_in_place(
        x.as_slice(),
        n,
        p,
        y,
        weights,
        ridge,
        &mut xtx,
        &mut xty,
        &mut chol_buf,
        &mut lu_buf,
        &mut perm_buf,
        &mut y_buf,
        &mut beta_out,
    )?;
    Ok(beta_out)
}

/// Builds deterministic initial parameter vector for restart index `restart_idx`.
fn build_initial_theta(
    y: &[f64],
    x: &Matrix,
    w: &Matrix,
    config: &AldvmmConfig,
    restart_idx: usize,
) -> QalyResult<Vec<f64>> {
    let n = y.len();
    let p = x.cols();
    let q = w.cols();
    let c_count = config.n_components;
    let (smin, smax) = config.sigma_bounds;

    // Global OLS baseline for slope scaling and intercept detection.
    let ones = vec![1.0_f64; n];
    let beta_ols = weighted_ols(x, y, &ones, 1e-6).unwrap_or_else(|_| vec![0.0; p]);
    let mut resid_sq_sum = 0.0;
    let x_data = x.as_slice();
    for i in 0..n {
        let mu = dot_slice(&x_data[i * p..(i + 1) * p], &beta_ols);
        let r = y[i] - mu;
        resid_sq_sum += r * r;
    }
    let s_ols = (resid_sq_sum / (n as f64)).sqrt().clamp(0.05, 0.5);

    // Find intercept column if one exists (all values ~ 1.0), else column 0.
    let mut intercept_col = None;
    for col in 0..p {
        let mut is_const = true;
        for i in 0..n {
            if (x_data[i * p + col] - 1.0).abs() > 1e-12 {
                is_const = false;
                break;
            }
        }
        if is_const {
            intercept_col = Some(col);
            break;
        }
    }

    // Sort observation indices by y for quantile-stratified initializations.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| y[a].total_cmp(&y[b]));

    let mut betas = Vec::with_capacity(c_count);
    let mut log_sigmas = Vec::with_capacity(c_count);
    let mut deltas = vec![vec![0.0_f64; q]; c_count.saturating_sub(1)];

    if restart_idx == 0 {
        for c in 0..c_count {
            let lo_idx = (c * n) / c_count;
            let hi_idx = (((c + 1) * n) / c_count).max(lo_idx + 1).min(n);
            let mut weights = vec![0.0_f64; n];
            let mut y_sum = 0.0;
            for &idx in &order[lo_idx..hi_idx] {
                weights[idx] = 1.0;
                y_sum += y[idx];
            }
            let cnt = (hi_idx - lo_idx) as f64;
            let y_bar = y_sum / cnt;

            let beta_c = if hi_idx - lo_idx >= p + 5 {
                match weighted_ols(x, y, &weights, 1e-3) {
                    Ok(b) => b,
                    Err(_) => {
                        let mut b = beta_ols.clone();
                        if let Some(ic) = intercept_col {
                            let global_mean = y.iter().sum::<f64>() / (n as f64);
                            b[ic] += y_bar - global_mean;
                        }
                        b
                    }
                }
            } else {
                let mut b = beta_ols.clone();
                if let Some(ic) = intercept_col {
                    let global_mean = y.iter().sum::<f64>() / (n as f64);
                    b[ic] += y_bar - global_mean;
                }
                b
            };

            let mut v_sum = 0.0;
            for &idx in &order[lo_idx..hi_idx] {
                let mu = dot_slice(&x_data[idx * p..(idx + 1) * p], &beta_c);
                let d = y[idx] - mu;
                v_sum += d * d;
            }
            let sig = (v_sum / cnt)
                .sqrt()
                .max(0.4 * s_ols)
                .clamp(smin.max(0.03), smax.min(1.0));
            betas.push(beta_c);
            log_sigmas.push(sig.ln());
        }
    } else {
        let mut rng = Xoshiro256PlusPlus::from_stream(config.seed, restart_idx as u64);
        let y_min = y[order[0]];
        let y_max = y[order[n - 1]];
        let span = (y_max - y_min).max(0.2);
        let global_mean = y.iter().sum::<f64>() / (n as f64);

        for c in 0..c_count {
            let frac = if c_count == 1 {
                0.5
            } else {
                (c as f64 + 0.5) / (c_count as f64)
            };
            let target_loc = y_min + frac * span + 0.1 * span * rng.next_standard_normal();
            let mut b = beta_ols.clone();
            for (j, bj) in b.iter_mut().enumerate() {
                if Some(j) == intercept_col {
                    *bj += target_loc - global_mean;
                } else {
                    *bj *= 1.0 + 0.25 * rng.next_standard_normal();
                    *bj += 0.05 * s_ols * rng.next_standard_normal();
                }
            }
            let sig_factor = (0.35 + 0.85 * rng.next_f64()) * s_ols;
            let sig = sig_factor.clamp(smin.max(0.03), smax.min(1.0));
            betas.push(b);
            log_sigmas.push(sig.ln());
        }
        for d_vec in &mut deltas {
            for val in d_vec.iter_mut() {
                *val = 0.15 * rng.next_standard_normal();
            }
        }
    }

    let params = AldvmmParams {
        betas,
        log_sigmas,
        deltas,
    };
    Ok(params.pack())
}

/// Reusable per-worker scratch workspace for zero-allocation parallel E-step + sufficient
/// statistics (`X^T Gamma_c X`, `X^T Gamma_c y_tilde_c`, `N_eff`, `sum g (y_tilde^2 + v_tilde)`)
/// accumulation.
#[derive(Clone)]
struct EmWorkerWorkspace {
    nu: Vec<f64>,
    pi: Vec<f64>,
    log_joint: Vec<f64>,
    gamma: Vec<f64>,
    y_tilde: Vec<f64>,
    n_eff: Vec<f64>,
    xtx_all: Vec<f64>,
    xty_all: Vec<f64>,
    yy_v: Vec<f64>,
    yy_v_comp: Vec<f64>,
    neg_eta_const: Vec<f64>,
}

impl EmWorkerWorkspace {
    fn new(c_count: usize, p: usize) -> Self {
        Self {
            nu: vec![0.0_f64; c_count],
            pi: vec![0.0_f64; c_count],
            log_joint: vec![0.0_f64; c_count],
            gamma: vec![0.0_f64; c_count],
            y_tilde: vec![0.0_f64; c_count],
            n_eff: vec![0.0_f64; c_count],
            xtx_all: vec![0.0_f64; c_count * p * p],
            xty_all: vec![0.0_f64; c_count * p],
            yy_v: vec![0.0_f64; c_count],
            yy_v_comp: vec![0.0_f64; c_count],
            neg_eta_const: vec![0.0_f64; c_count],
        }
    }
}

/// Executes one fused branchless E-step + weighted normal-equation sufficient-statistics chunk
/// over [`PartitionedData`] `[start..end)` (zero heap allocations, no `y_tilde_rm`/`v_tilde_rm`
/// materialization, fused softmax, compensated `yy_v` for `O(p^2)` M-step variance updates).
#[allow(clippy::too_many_arguments)]
fn em_estep_partitioned_chunk_ws(
    start: usize,
    end: usize,
    part: &PartitionedData,
    c_count: usize,
    theta: &[f64],
    sigmas: &[f64],
    inv_sigmas: &[f64],
    psi1: f64,
    psi2: f64,
    gammas_rm: &mut [f64],
    ws: &mut EmWorkerWorkspace,
) -> QalyResult<f64> {
    let p = part.p;
    let q = part.q;
    let eta_off = c_count * p;
    let delta_off = eta_off + c_count;
    let delta_slice = &theta[delta_off..];
    let pp = p * p;

    for c in 0..c_count {
        ws.neg_eta_const[c] = -theta[eta_off + c] - HALF_LN_2PI;
    }

    ws.n_eff.fill(0.0);
    ws.xtx_all.fill(0.0);
    ws.xty_all.fill(0.0);
    ws.yy_v.fill(0.0);
    ws.yy_v_comp.fill(0.0);
    let mut ll_sum = NeumaierSum::new();

    let lo_end = part.lo_end();
    let in_end = part.in_end();
    let y_data = &part.y;
    let x_data = &part.x_data;
    let w_data = &part.w_data;

    // 1. Lower-censored regime [max(start, 0)..min(end, lo_end))
    let r_lo_s = start.min(lo_end);
    let r_lo_e = end.min(lo_end);
    for i in r_lo_s..r_lo_e {
        let local = i - start;
        let row_off = local * c_count;
        let xi = &x_data[i * p..(i + 1) * p];
        let wi = &w_data[i * q..(i + 1) * q];
        let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;
        let mut v_buf = [0.0_f64; 8];
        let mut v_vec = Vec::new();
        let v_slice: &mut [f64] = if c_count <= 8 {
            &mut v_buf[..c_count]
        } else {
            v_vec.resize(c_count, 0.0);
            &mut v_vec
        };

        for c in 0..c_count {
            let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
            let s = sigmas[c];
            let inv_s = inv_sigmas[c];
            let z1 = (psi1 - mu) * inv_s;
            let (lf_val, lam) = log_norm_cdf_and_inv_mills_lower(z1)?;
            ws.y_tilde[c] = mu - s * lam;
            let v_factor = if z1 < -20.0 {
                let inv_z2 = 1.0 / (z1 * z1);
                (inv_z2 * (1.0 - 6.0 * inv_z2)).max(0.0)
            } else {
                (1.0 - lam * (z1 + lam)).max(0.0)
            };
            v_slice[c] = s * s * v_factor;
            let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
            ws.log_joint[c] = (nu_c - lse_nu) + lf_val;
        }
        let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
        ll_sum.add(ell_i);

        for c in 0..c_count {
            let g = ws.gamma[c];
            gammas_rm[row_off + c] = g;
            ws.n_eff[c] += g;
            if g > 0.0 {
                let yt = ws.y_tilde[c];
                neumaier_add_in_place(
                    &mut ws.yy_v[c],
                    &mut ws.yy_v_comp[c],
                    g * (yt * yt + v_slice[c]),
                );
                accum_weighted_normal_eq(
                    g,
                    yt,
                    xi,
                    &mut ws.xty_all[c * p..(c + 1) * p],
                    &mut ws.xtx_all[c * pp..(c + 1) * pp],
                );
            }
        }
    }

    // 2. Interior uncensored regime (zero special-function calls, y_tilde == yi, v_tilde == 0)
    let r_in_s = start.max(lo_end).min(in_end);
    let r_in_e = end.max(lo_end).min(in_end);
    for i in r_in_s..r_in_e {
        let local = i - start;
        let row_off = local * c_count;
        let xi = &x_data[i * p..(i + 1) * p];
        let wi = &w_data[i * q..(i + 1) * q];
        let yi = y_data[i];
        let yi_sq = yi * yi;
        let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;

        for c in 0..c_count {
            let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
            let z = (yi - mu) * inv_sigmas[c];
            let lf_val = ws.neg_eta_const[c] - 0.5 * z * z;
            let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
            ws.log_joint[c] = (nu_c - lse_nu) + lf_val;
        }
        let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
        ll_sum.add(ell_i);

        for c in 0..c_count {
            let g = ws.gamma[c];
            gammas_rm[row_off + c] = g;
            ws.n_eff[c] += g;
            if g > 0.0 {
                neumaier_add_in_place(&mut ws.yy_v[c], &mut ws.yy_v_comp[c], g * yi_sq);
                accum_weighted_normal_eq(
                    g,
                    yi,
                    xi,
                    &mut ws.xty_all[c * p..(c + 1) * p],
                    &mut ws.xtx_all[c * pp..(c + 1) * pp],
                );
            }
        }
    }

    // 3. Upper-censored / full-health gap regime
    let r_hi_s = start.max(in_end);
    let r_hi_e = end.max(in_end);
    for i in r_hi_s..r_hi_e {
        let local = i - start;
        let row_off = local * c_count;
        let xi = &x_data[i * p..(i + 1) * p];
        let wi = &w_data[i * q..(i + 1) * q];
        let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut ws.nu, &mut ws.pi)?;
        let mut v_buf = [0.0_f64; 8];
        let mut v_vec = Vec::new();
        let v_slice: &mut [f64] = if c_count <= 8 {
            &mut v_buf[..c_count]
        } else {
            v_vec.resize(c_count, 0.0);
            &mut v_vec
        };

        for c in 0..c_count {
            let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
            let s = sigmas[c];
            let inv_s = inv_sigmas[c];
            let z2 = (psi2 - mu) * inv_s;
            let (lf_val, lam) = log_norm_sf_and_inv_mills_upper(z2)?;
            ws.y_tilde[c] = mu + s * lam;
            let v_factor = if z2 > 20.0 {
                let inv_z2 = 1.0 / (z2 * z2);
                (inv_z2 * (1.0 - 6.0 * inv_z2)).max(0.0)
            } else {
                (1.0 + lam * (z2 - lam)).max(0.0)
            };
            v_slice[c] = s * s * v_factor;
            let nu_c = if c + 1 < c_count { ws.nu[c] } else { 0.0 };
            ws.log_joint[c] = (nu_c - lse_nu) + lf_val;
        }
        let ell_i = softmax_and_lse_small(&ws.log_joint[..c_count], &mut ws.gamma[..c_count])?;
        ll_sum.add(ell_i);

        for c in 0..c_count {
            let g = ws.gamma[c];
            gammas_rm[row_off + c] = g;
            ws.n_eff[c] += g;
            if g > 0.0 {
                let yt = ws.y_tilde[c];
                neumaier_add_in_place(
                    &mut ws.yy_v[c],
                    &mut ws.yy_v_comp[c],
                    g * (yt * yt + v_slice[c]),
                );
                accum_weighted_normal_eq(
                    g,
                    yt,
                    xi,
                    &mut ws.xty_all[c * p..(c + 1) * p],
                    &mut ws.xtx_all[c * pp..(c + 1) * pp],
                );
            }
        }
    }

    for c in 0..c_count {
        ws.yy_v[c] += ws.yy_v_comp[c];
    }
    Ok(ll_sum.total())
}

/// Rare exact fallback computing complete-data residual sum of squares for one component when
/// the `O(p^2)` quadratic-form variance identity detects potential catastrophic cancellation.
#[allow(clippy::too_many_arguments)]
fn em_rss_fallback_component(
    part: &PartitionedData,
    c: usize,
    c_count: usize,
    beta_old: &[f64],
    beta_new: &[f64],
    sigma: f64,
    inv_sigma: f64,
    psi1: f64,
    psi2: f64,
    gammas_rm: &[f64],
) -> QalyResult<f64> {
    let p = part.p;
    let lo_end = part.lo_end();
    let in_end = part.in_end();
    let mut rss = NeumaierSum::new();

    for i in 0..lo_end {
        let g = gammas_rm[i * c_count + c];
        if g <= 0.0 {
            continue;
        }
        let xi = &part.x_data[i * p..(i + 1) * p];
        let mu_old = dot_unrolled4(xi, beta_old);
        let z1 = (psi1 - mu_old) * inv_sigma;
        let (_, lam) = log_norm_cdf_and_inv_mills_lower(z1)?;
        let yt = mu_old - sigma * lam;
        let v_factor = if z1 < -20.0 {
            let inv_z2 = 1.0 / (z1 * z1);
            (inv_z2 * (1.0 - 6.0 * inv_z2)).max(0.0)
        } else {
            (1.0 - lam * (z1 + lam)).max(0.0)
        };
        let diff = yt - dot_unrolled4(xi, beta_new);
        rss.add(g * (diff * diff + sigma * sigma * v_factor));
    }
    for i in lo_end..in_end {
        let g = gammas_rm[i * c_count + c];
        if g <= 0.0 {
            continue;
        }
        let xi = &part.x_data[i * p..(i + 1) * p];
        let diff = part.y[i] - dot_unrolled4(xi, beta_new);
        rss.add(g * diff * diff);
    }
    for i in in_end..part.n {
        let g = gammas_rm[i * c_count + c];
        if g <= 0.0 {
            continue;
        }
        let xi = &part.x_data[i * p..(i + 1) * p];
        let mu_old = dot_unrolled4(xi, beta_old);
        let z2 = (psi2 - mu_old) * inv_sigma;
        let (_, lam) = log_norm_sf_and_inv_mills_upper(z2)?;
        let yt = mu_old + sigma * lam;
        let v_factor = if z2 > 20.0 {
            let inv_z2 = 1.0 / (z2 * z2);
            (inv_z2 * (1.0 - 6.0 * inv_z2)).max(0.0)
        } else {
            (1.0 + lam * (z2 - lam)).max(0.0)
        };
        let diff = yt - dot_unrolled4(xi, beta_new);
        rss.add(g * (diff * diff + sigma * sigma * v_factor));
    }
    Ok(rss.total())
}

/// Runs Stage A: Censored/Gap EM warm-start with branchless regime partitioning, fused E/M
/// sufficient statistics, `O(p^2)` variance updates (eliminating the second pass over `N` and
/// `y_tilde_rm`/`v_tilde_rm` allocations), fused IRLS objective, and zero allocations per iter.
fn run_em_warm_start(
    part: &PartitionedData,
    theta_init: Vec<f64>,
    config: &AldvmmConfig,
    inner_threads: usize,
) -> QalyResult<(Vec<f64>, f64, usize)> {
    let n = part.n;
    let p = part.p;
    let q = part.q;
    let c_count = config.n_components;
    let pp = p * p;
    let mut theta = theta_init;

    if config.em_max_iter == 0 {
        let (ll, _) = eval_ll_grad_partitioned_internal(part, &theta, config, inner_threads)?;
        return Ok((theta, ll, 0));
    }

    let eta_off = c_count * p;
    let delta_off = eta_off + c_count;
    let psi1 = config.lower_limit.unwrap_or(f64::NEG_INFINITY);
    let psi2 = config.upper_gap_limit;
    let log_smin = config.sigma_bounds.0.ln();
    let log_smax = config.sigma_bounds.1.ln();

    let n_workers = if n < 8_192 { 1 } else { inner_threads.max(1) };

    // Only materialize posterior weights when C > 1 (for IRLS) or rare variance fallback.
    let mut gammas_rm = vec![0.0_f64; n * c_count];
    let mut worker_pool = vec![EmWorkerWorkspace::new(c_count, p); n_workers];
    let mut n_eff = vec![0.0_f64; c_count];
    let mut xtx_total = vec![0.0_f64; c_count * pp];
    let mut xty_total = vec![0.0_f64; c_count * p];
    let mut yy_v_total = vec![0.0_f64; c_count];
    let mut sigmas = vec![0.0_f64; c_count];
    let mut inv_sigmas = vec![0.0_f64; c_count];

    // Weighted OLS solver scratch buffers (reused across all components and EM iterations).
    let mut beta_old = vec![0.0_f64; p];
    let mut beta_new = vec![0.0_f64; p];
    let mut xtx_b = vec![0.0_f64; p];
    let mut ols_chol = vec![0.0_f64; pp];
    let mut ols_lu = vec![0.0_f64; pp];
    let mut ols_perm = vec![0_usize; p];
    let mut ols_y = vec![0.0_f64; p];

    // Multinomial logit IRLS workspace buffers (reused across all EM iterations).
    let d_len = c_count.saturating_sub(1) * q;
    let mut irls_ws = IrlsWorkspace::new(c_count, d_len, n_workers);

    let mut prev_ll = f64::NEG_INFINITY;
    let mut iters = 0;

    for iter in 0..config.em_max_iter {
        iters = iter + 1;

        for c in 0..c_count {
            let eta = theta[eta_off + c].clamp(log_smin, log_smax);
            theta[eta_off + c] = eta;
            sigmas[c] = eta.exp();
            inv_sigmas[c] = 1.0 / sigmas[c];
        }

        // Fused branchless E-step + weighted normal-equation sufficient statistics + yy_v.
        let curr_ll = if n_workers <= 1 {
            let ll = em_estep_partitioned_chunk_ws(
                0,
                n,
                part,
                c_count,
                &theta,
                &sigmas,
                &inv_sigmas,
                psi1,
                psi2,
                &mut gammas_rm,
                &mut worker_pool[0],
            )?;
            n_eff.copy_from_slice(&worker_pool[0].n_eff);
            xtx_total.copy_from_slice(&worker_pool[0].xtx_all);
            xty_total.copy_from_slice(&worker_pool[0].xty_all);
            yy_v_total.copy_from_slice(&worker_pool[0].yy_v);
            ll
        } else {
            let chunk_rows = n.div_ceil(n_workers);
            let active_workers = n.div_ceil(chunk_rows);
            let chunk_elems = chunk_rows * c_count;
            let theta_ref = theta.as_slice();
            let sigmas_ref = sigmas.as_slice();
            let inv_sigmas_ref = inv_sigmas.as_slice();
            let chunk_lls: Vec<QalyResult<f64>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(active_workers);
                for (w_idx, (ws, g_ch)) in worker_pool[..active_workers]
                    .iter_mut()
                    .zip(gammas_rm.chunks_mut(chunk_elems))
                    .enumerate()
                {
                    let st = w_idx * chunk_rows;
                    let en = (st + chunk_rows).min(n);
                    handles.push(s.spawn(move || {
                        em_estep_partitioned_chunk_ws(
                            st,
                            en,
                            part,
                            c_count,
                            theta_ref,
                            sigmas_ref,
                            inv_sigmas_ref,
                            psi1,
                            psi2,
                            g_ch,
                            ws,
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                            algorithm: "run_em_warm_start(estep_thread)",
                            iterations: iter,
                            metric: f64::NAN,
                        }))
                    })
                    .collect()
            });

            let mut ll_acc = NeumaierSum::new();
            for res in chunk_lls {
                ll_acc.add(res?);
            }
            n_eff.fill(0.0);
            xtx_total.fill(0.0);
            xty_total.fill(0.0);
            yy_v_total.fill(0.0);
            for ws in &worker_pool[..active_workers] {
                for c in 0..c_count {
                    n_eff[c] += ws.n_eff[c];
                    yy_v_total[c] += ws.yy_v[c];
                }
                axpy_unrolled4(1.0, &ws.xtx_all, &mut xtx_total);
                axpy_unrolled4(1.0, &ws.xty_all, &mut xty_total);
            }
            ll_acc.total()
        };

        if iter >= 5 && prev_ll.is_finite() {
            let rel = (curr_ll - prev_ll).abs() / (1.0 + prev_ll.abs());
            if rel < config.em_tol {
                prev_ll = curr_ll;
                break;
            }
        }
        prev_ll = curr_ll;

        // M-step: solve C small p x p component systems and compute variance via O(p^2) quadratic
        // form (falling back to exact row-wise RSS only under rare cancellation).
        for c in 0..c_count {
            if n_eff[c] < (p as f64 + 1.0).max(1e-6 * (n as f64)) {
                continue;
            }
            let xtx_c = &mut xtx_total[c * pp..(c + 1) * pp];
            let xty_c = &xty_total[c * p..(c + 1) * p];
            for r in 0..p {
                xtx_c[r * p + r] += config.em_ridge;
                for col in 0..r {
                    xtx_c[r * p + col] = xtx_c[col * p + r];
                }
            }
            let solved = solve_spd_flat(p, xtx_c, xty_c, &mut ols_chol, &mut ols_y, &mut beta_new)
                .or_else(|_| {
                    solve_lu_flat(p, xtx_c, xty_c, &mut ols_lu, &mut ols_perm, &mut beta_new)
                });
            if solved.is_ok() {
                beta_old.copy_from_slice(&theta[c * p..(c + 1) * p]);
                // Exact un-ridged quadratic form: b^T (X^T G_c X) b = b^T xtx_ridged b - ridge * ||b||^2.
                for r in 0..p {
                    xtx_b[r] = dot_unrolled4(&xtx_c[r * p..(r + 1) * p], &beta_new);
                }
                let b_xtx_b = dot_unrolled4(&beta_new, &xtx_b)
                    - config.em_ridge * dot_unrolled4(&beta_new, &beta_new);
                let b_xty = dot_unrolled4(&beta_new, xty_c);
                let yy_c = yy_v_total[c];
                let rss_fast = yy_c - 2.0 * b_xty + b_xtx_b;
                let rss_c = if rss_fast.is_finite() && yy_c > 0.0 && rss_fast >= 1e-4 * yy_c {
                    rss_fast
                } else {
                    em_rss_fallback_component(
                        part,
                        c,
                        c_count,
                        &beta_old,
                        &beta_new,
                        sigmas[c],
                        inv_sigmas[c],
                        psi1,
                        psi2,
                        &gammas_rm,
                    )?
                };
                theta[c * p..(c + 1) * p].copy_from_slice(&beta_new);
                let var_new = (rss_c / n_eff[c]).max(0.0);
                let sig_new = var_new
                    .sqrt()
                    .clamp(config.sigma_bounds.0, config.sigma_bounds.1);
                theta[eta_off + c] = sig_new.ln();
            }
        }

        // M-step: multinomial logit IRLS for mixing coefficients delta (if C > 1)
        if c_count > 1 {
            update_multinomial_logit_irls_ws(
                &part.w_data,
                n,
                q,
                c_count,
                &gammas_rm,
                &mut theta[delta_off..],
                config.em_ridge.max(1e-8),
                n_workers,
                &mut irls_ws,
            )?;
        }
    }

    Ok((theta, prev_ll, iters))
}

#[derive(Clone)]
struct IrlsWorkerBuf {
    nu: Vec<f64>,
    pi: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
}

impl IrlsWorkerBuf {
    fn new(c_count: usize, d_len: usize) -> Self {
        Self {
            nu: vec![0.0_f64; c_count],
            pi: vec![0.0_f64; c_count],
            grad: vec![0.0_f64; d_len],
            hess: vec![0.0_f64; d_len * d_len],
        }
    }
}

struct IrlsWorkspace {
    workers: Vec<IrlsWorkerBuf>,
    grad: Vec<f64>,
    hess: Vec<f64>,
    candidate: Vec<f64>,
    step_dir: Vec<f64>,
    chol_buf: Vec<f64>,
    lu_buf: Vec<f64>,
    perm_buf: Vec<usize>,
    y_buf: Vec<f64>,
}

impl IrlsWorkspace {
    fn new(c_count: usize, d_len: usize, n_workers: usize) -> Self {
        Self {
            workers: vec![IrlsWorkerBuf::new(c_count, d_len); n_workers.max(1)],
            grad: vec![0.0_f64; d_len],
            hess: vec![0.0_f64; d_len * d_len],
            candidate: vec![0.0_f64; d_len],
            step_dir: vec![0.0_f64; d_len],
            chol_buf: vec![0.0_f64; d_len * d_len],
            lu_buf: vec![0.0_f64; d_len * d_len],
            perm_buf: vec![0_usize; d_len],
            y_buf: vec![0.0_f64; d_len],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_multinomial_q_chunk(
    start: usize,
    end: usize,
    w_data: &[f64],
    q: usize,
    c_count: usize,
    gammas: &[f64],
    delta: &[f64],
    nu: &mut [f64],
) -> QalyResult<f64> {
    let mut acc = NeumaierSum::new();
    for i in start..end {
        let wi = &w_data[i * q..(i + 1) * q];
        for m in 0..(c_count - 1) {
            nu[m] = dot_unrolled4(wi, &delta[m * q..(m + 1) * q]);
        }
        nu[c_count - 1] = 0.0;
        let lse = log_sum_exp_small(&nu[..c_count])?;
        if !lse.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "eval_multinomial_q_chunk(lse)",
            });
        }
        for c in 0..c_count {
            acc.add(gammas[i * c_count + c] * (nu[c] - lse));
        }
    }
    Ok(acc.total())
}

#[allow(clippy::too_many_arguments)]
fn eval_multinomial_q_ws(
    w_data: &[f64],
    n: usize,
    q: usize,
    c_count: usize,
    gammas: &[f64],
    delta: &[f64],
    n_workers: usize,
    workers: &mut [IrlsWorkerBuf],
) -> QalyResult<f64> {
    if n < 8_192 || n_workers <= 1 {
        return eval_multinomial_q_chunk(
            0,
            n,
            w_data,
            q,
            c_count,
            gammas,
            delta,
            &mut workers[0].nu,
        );
    }
    let chunk_rows = n.div_ceil(n_workers);
    let active = n.div_ceil(chunk_rows);
    let parts: Vec<QalyResult<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(active);
        for (w_idx, wb) in workers[..active].iter_mut().enumerate() {
            let st = w_idx * chunk_rows;
            let en = (st + chunk_rows).min(n);
            handles.push(s.spawn(move || {
                eval_multinomial_q_chunk(st, en, w_data, q, c_count, gammas, delta, &mut wb.nu)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                    algorithm: "eval_multinomial_q_ws(thread)",
                    iterations: 0,
                    metric: f64::NAN,
                }))
            })
            .collect()
    });
    let mut acc = NeumaierSum::new();
    for res in parts {
        acc.add(res?);
    }
    Ok(acc.total())
}

#[allow(clippy::too_many_arguments)]
fn irls_grad_hess_chunk(
    start: usize,
    end: usize,
    w_data: &[f64],
    q: usize,
    c_count: usize,
    gammas: &[f64],
    delta: &[f64],
    wb: &mut IrlsWorkerBuf,
) -> QalyResult<f64> {
    let d_len = (c_count - 1) * q;
    wb.grad.fill(0.0);
    wb.hess.fill(0.0);
    let mut q_acc = NeumaierSum::new();
    for i in start..end {
        let wi = &w_data[i * q..(i + 1) * q];
        for m in 0..(c_count - 1) {
            wb.nu[m] = dot_unrolled4(wi, &delta[m * q..(m + 1) * q]);
        }
        wb.nu[c_count - 1] = 0.0;
        let lse = softmax_and_lse_small(&wb.nu[..c_count], &mut wb.pi[..c_count])?;
        if !lse.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "irls_grad_hess_chunk(lse)",
            });
        }
        let g_row = &gammas[i * c_count..(i + 1) * c_count];
        for c in 0..c_count {
            q_acc.add(g_row[c] * (wb.nu[c] - lse));
        }
        for m in 0..(c_count - 1) {
            let pm = wb.pi[m];
            let g_im = g_row[m] - pm;
            let m_off = m * q;
            axpy_unrolled4(g_im, wi, &mut wb.grad[m_off..m_off + q]);
            for r in m..(c_count - 1) {
                let h_mr = if m == r {
                    pm * (1.0 - pm)
                } else {
                    -pm * wb.pi[r]
                };
                let r_off = r * q;
                for a in 0..q {
                    let hw = h_mr * wi[a];
                    let row_start = (m_off + a) * d_len + r_off;
                    axpy_unrolled4(hw, wi, &mut wb.hess[row_start..row_start + q]);
                }
            }
        }
    }
    Ok(q_acc.total())
}

#[allow(clippy::too_many_arguments)]
fn update_multinomial_logit_irls_ws(
    w_data: &[f64],
    n: usize,
    q: usize,
    c_count: usize,
    gammas: &[f64],
    delta: &mut [f64],
    ridge: f64,
    n_workers: usize,
    ws: &mut IrlsWorkspace,
) -> QalyResult<()> {
    let d_len = (c_count - 1) * q;
    let mut q_curr_known: Option<f64> = None;

    for _step in 0..3 {
        let q_curr = if n < 8_192 || n_workers <= 1 {
            let qv =
                irls_grad_hess_chunk(0, n, w_data, q, c_count, gammas, delta, &mut ws.workers[0])?;
            ws.grad.copy_from_slice(&ws.workers[0].grad);
            ws.hess.copy_from_slice(&ws.workers[0].hess);
            qv
        } else {
            let chunk_rows = n.div_ceil(n_workers);
            let active = n.div_ceil(chunk_rows);
            let delta_ref: &[f64] = delta;
            let res_vec: Vec<QalyResult<f64>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(active);
                for (w_idx, wb) in ws.workers[..active].iter_mut().enumerate() {
                    let st = w_idx * chunk_rows;
                    let en = (st + chunk_rows).min(n);
                    handles.push(s.spawn(move || {
                        irls_grad_hess_chunk(st, en, w_data, q, c_count, gammas, delta_ref, wb)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                            algorithm: "update_multinomial_logit_irls_ws(thread)",
                            iterations: 0,
                            metric: f64::NAN,
                        }))
                    })
                    .collect()
            });
            let mut q_acc = NeumaierSum::new();
            for r in res_vec {
                q_acc.add(r?);
            }
            ws.grad.fill(0.0);
            ws.hess.fill(0.0);
            for wb in &ws.workers[..active] {
                axpy_unrolled4(1.0, &wb.grad, &mut ws.grad);
                axpy_unrolled4(1.0, &wb.hess, &mut ws.hess);
            }
            q_acc.total()
        };
        let q_base = q_curr_known.unwrap_or(q_curr);

        // Fill lower triangle symmetrically and add small ridge for positive-definiteness.
        for m in 0..(c_count - 1) {
            for r in (m + 1)..(c_count - 1) {
                for a in 0..q {
                    for b in 0..q {
                        let val = ws.hess[(m * q + a) * d_len + (r * q + b)];
                        ws.hess[(r * q + b) * d_len + (m * q + a)] = val;
                    }
                }
            }
        }
        for idx in 0..d_len {
            ws.hess[idx * d_len + idx] += ridge;
        }

        if norm_inf(&ws.grad) < 1e-10 {
            break;
        }

        let solved = solve_spd_flat(
            d_len,
            &ws.hess,
            &ws.grad,
            &mut ws.chol_buf,
            &mut ws.y_buf,
            &mut ws.step_dir,
        )
        .or_else(|_| {
            solve_lu_flat(
                d_len,
                &ws.hess,
                &ws.grad,
                &mut ws.lu_buf,
                &mut ws.perm_buf,
                &mut ws.step_dir,
            )
        });
        if solved.is_err() {
            break;
        }

        // Backtracking line search to guarantee Q_delta increases.
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..12 {
            for j in 0..d_len {
                ws.candidate[j] = (delta[j] + alpha * ws.step_dir[j]).clamp(-30.0, 30.0);
            }
            if let Ok(q_new) = eval_multinomial_q_ws(
                w_data,
                n,
                q,
                c_count,
                gammas,
                &ws.candidate,
                n_workers,
                &mut ws.workers,
            ) {
                if q_new >= q_base - 1e-12 {
                    delta.copy_from_slice(&ws.candidate);
                    q_curr_known = Some(q_new);
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Ok(())
}

/// Checks whether all `log_sigma` components remain inside configured `sigma_bounds`.
#[inline]
fn within_sigma_bounds(
    theta: &[f64],
    eta_off: usize,
    c_count: usize,
    log_smin: f64,
    log_smax: f64,
) -> bool {
    for c in 0..c_count {
        let eta = theta[eta_off + c];
        if !eta.is_finite() || eta < log_smin || eta > log_smax {
            return false;
        }
    }
    true
}

/// Evaluates negative log-likelihood and its gradient (`f = -ll`, `g = -nabla ll`) on
/// [`PartitionedData`] into `grad_out` reusing `pool` workspaces (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn eval_nll_ws(
    part: &PartitionedData,
    theta: &[f64],
    config: &AldvmmConfig,
    eta_off: usize,
    log_smin: f64,
    log_smax: f64,
    pool: &mut [LlGradWorkspace],
    grad_out: &mut [f64],
) -> Option<f64> {
    if !within_sigma_bounds(theta, eta_off, config.n_components, log_smin, log_smax) {
        return None;
    }
    let ll = eval_ll_grad_partitioned_with_pool(part, theta, config, pool, grad_out).ok()?;
    if !ll.is_finite() || grad_out.iter().any(|v| !v.is_finite()) {
        return None;
    }
    for g in grad_out.iter_mut() {
        *g = -*g;
    }
    Some(-ll)
}

/// Reusable pre-allocated line-search scratch buffers so Strong Wolfe bracketing and zoom
/// perform zero heap allocations across all BFGS iterations.
struct LineSearchWorkspace {
    curr_theta: Vec<f64>,
    curr_grad: Vec<f64>,
    next_theta: Vec<f64>,
    next_grad: Vec<f64>,
    zoom_theta: Vec<f64>,
    zoom_grad: Vec<f64>,
    best_theta: Vec<f64>,
    best_grad: Vec<f64>,
    out_theta: Vec<f64>,
    out_grad: Vec<f64>,
}

impl LineSearchWorkspace {
    fn new(k: usize) -> Self {
        Self {
            curr_theta: vec![0.0_f64; k],
            curr_grad: vec![0.0_f64; k],
            next_theta: vec![0.0_f64; k],
            next_grad: vec![0.0_f64; k],
            zoom_theta: vec![0.0_f64; k],
            zoom_grad: vec![0.0_f64; k],
            best_theta: vec![0.0_f64; k],
            best_grad: vec![0.0_f64; k],
            out_theta: vec![0.0_f64; k],
            out_grad: vec![0.0_f64; k],
        }
    }
}

#[inline]
fn fill_trial_step(theta: &[f64], p_dir: &[f64], alpha: f64, out: &mut [f64]) {
    out.copy_from_slice(theta);
    axpy_unrolled4(alpha, p_dir, out);
}

/// Zero-allocation Strong Wolfe line search writing accepted `(theta, grad)` into
/// `(ls.out_theta, ls.out_grad)` and returning `(alpha, f_next)`.
#[allow(clippy::too_many_arguments)]
fn strong_wolfe_line_search_ws<F>(
    theta: &[f64],
    p_dir: &[f64],
    f0: f64,
    g0: &[f64],
    ls: &mut LineSearchWorkspace,
    eval: &mut F,
) -> Option<(f64, f64)>
where
    F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
{
    const C1: f64 = 1e-4;
    const C2: f64 = 0.9;

    let d0 = dot_unrolled4(g0, p_dir);
    if !d0.is_finite() || d0 >= 0.0 {
        return None;
    }

    let mut alpha_curr = 1.0_f64;
    fill_trial_step(theta, p_dir, alpha_curr, &mut ls.curr_theta);
    let mut f_curr_opt = eval(&ls.curr_theta, &mut ls.curr_grad);
    let mut shrinks = 0;
    while f_curr_opt.is_none() && shrinks < 30 {
        alpha_curr *= 0.5;
        fill_trial_step(theta, p_dir, alpha_curr, &mut ls.curr_theta);
        f_curr_opt = eval(&ls.curr_theta, &mut ls.curr_grad);
        shrinks += 1;
    }
    let mut f_curr = f_curr_opt?;

    let mut alpha_prev = 0.0_f64;
    let mut f_prev = f0;
    let mut d_prev = d0;
    let alpha_max = 64.0_f64;

    for iter in 0..20 {
        if f_curr > f0 + C1 * alpha_curr * d0 || (iter > 0 && f_curr >= f_prev) {
            if let Some((a_z, f_z)) = wolfe_zoom_ws(
                theta, p_dir, alpha_prev, f_prev, d_prev, alpha_curr, f_curr, f0, d0, C1, C2, ls,
                eval,
            ) {
                return Some((a_z, f_z));
            }
            if f_curr < f0 {
                ls.out_theta.copy_from_slice(&ls.curr_theta);
                ls.out_grad.copy_from_slice(&ls.curr_grad);
                return Some((alpha_curr, f_curr));
            }
            return None;
        }

        let d_curr = dot_unrolled4(&ls.curr_grad, p_dir);
        if d_curr.abs() <= -C2 * d0 {
            ls.out_theta.copy_from_slice(&ls.curr_theta);
            ls.out_grad.copy_from_slice(&ls.curr_grad);
            return Some((alpha_curr, f_curr));
        }
        if d_curr >= 0.0 {
            if let Some((a_z, f_z)) = wolfe_zoom_ws(
                theta, p_dir, alpha_curr, f_curr, d_curr, alpha_prev, f_prev, f0, d0, C1, C2, ls,
                eval,
            ) {
                return Some((a_z, f_z));
            }
            ls.out_theta.copy_from_slice(&ls.curr_theta);
            ls.out_grad.copy_from_slice(&ls.curr_grad);
            return Some((alpha_curr, f_curr));
        }

        alpha_prev = alpha_curr;
        f_prev = f_curr;
        d_prev = d_curr;
        let next_alpha = (2.0 * alpha_curr).min(alpha_max);
        if (next_alpha - alpha_curr).abs() <= 1e-15 {
            ls.out_theta.copy_from_slice(&ls.curr_theta);
            ls.out_grad.copy_from_slice(&ls.curr_grad);
            return Some((alpha_curr, f_curr));
        }
        fill_trial_step(theta, p_dir, next_alpha, &mut ls.next_theta);
        if let Some(fnx) = eval(&ls.next_theta, &mut ls.next_grad) {
            alpha_curr = next_alpha;
            f_curr = fnx;
            std::mem::swap(&mut ls.curr_theta, &mut ls.next_theta);
            std::mem::swap(&mut ls.curr_grad, &mut ls.next_grad);
        } else {
            ls.out_theta.copy_from_slice(&ls.curr_theta);
            ls.out_grad.copy_from_slice(&ls.curr_grad);
            return Some((alpha_curr, f_curr));
        }
    }

    if f_curr < f0 {
        ls.out_theta.copy_from_slice(&ls.curr_theta);
        ls.out_grad.copy_from_slice(&ls.curr_grad);
        Some((alpha_curr, f_curr))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn wolfe_zoom_ws<F>(
    theta: &[f64],
    p_dir: &[f64],
    mut a_lo: f64,
    mut f_lo: f64,
    mut d_lo: f64,
    mut a_hi: f64,
    mut f_hi: f64,
    f0: f64,
    d0: f64,
    c1: f64,
    c2: f64,
    ls: &mut LineSearchWorkspace,
    eval: &mut F,
) -> Option<(f64, f64)>
where
    F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
{
    let mut best_af: Option<(f64, f64)> = None;

    for _ in 0..25 {
        let span = (a_hi - a_lo).abs();
        if span <= 1e-14 * (1.0 + a_lo.abs()) {
            break;
        }
        let mut a_j = 0.5 * (a_lo + a_hi);
        let denom = 2.0 * (f_hi - f_lo - d_lo * (a_hi - a_lo));
        if denom.abs() > 1e-18 {
            let q_step = a_lo - d_lo * (a_hi - a_lo) * (a_hi - a_lo) / denom;
            let lo_min = a_lo.min(a_hi);
            let hi_max = a_lo.max(a_hi);
            let margin = 0.1 * (hi_max - lo_min);
            if q_step.is_finite() && q_step > lo_min + margin && q_step < hi_max - margin {
                a_j = q_step;
            }
        }

        fill_trial_step(theta, p_dir, a_j, &mut ls.zoom_theta);
        let f_j = match eval(&ls.zoom_theta, &mut ls.zoom_grad) {
            Some(v) => v,
            None => {
                a_hi = a_j;
                continue;
            }
        };

        if f_j < f0 {
            let replace = match best_af {
                None => true,
                Some((_, fb)) => f_j < fb,
            };
            if replace {
                best_af = Some((a_j, f_j));
                ls.best_theta.copy_from_slice(&ls.zoom_theta);
                ls.best_grad.copy_from_slice(&ls.zoom_grad);
            }
        }

        if f_j > f0 + c1 * a_j * d0 || f_j >= f_lo {
            a_hi = a_j;
            f_hi = f_j;
        } else {
            let d_j = dot_unrolled4(&ls.zoom_grad, p_dir);
            if d_j.abs() <= -c2 * d0 {
                ls.out_theta.copy_from_slice(&ls.zoom_theta);
                ls.out_grad.copy_from_slice(&ls.zoom_grad);
                return Some((a_j, f_j));
            }
            if d_j * (a_hi - a_lo) >= 0.0 {
                a_hi = a_lo;
                f_hi = f_lo;
            }
            a_lo = a_j;
            f_lo = f_j;
            d_lo = d_j;
        }
    }

    if let Some((a_b, f_b)) = best_af {
        ls.out_theta.copy_from_slice(&ls.best_theta);
        ls.out_grad.copy_from_slice(&ls.best_grad);
        Some((a_b, f_b))
    } else {
        None
    }
}

struct PolishOutcome {
    theta: Vec<f64>,
    ll: f64,
    grad: Vec<f64>,
    iters: usize,
    converged: bool,
}

/// Stage B: BFGS quasi-Newton polish with zero-allocation workspace reuse across iterations.
fn run_bfgs_polish(
    part: &PartitionedData,
    theta_init: Vec<f64>,
    config: &AldvmmConfig,
    inner_threads: usize,
) -> QalyResult<PolishOutcome> {
    let k = theta_init.len();
    let eta_off = config.n_components * part.p;
    let log_smin = config.sigma_bounds.0.ln();
    let log_smax = config.sigma_bounds.1.ln();

    let n_workers = if part.n < 8_192 {
        1
    } else {
        inner_threads.max(1)
    };
    let mut pool = vec![LlGradWorkspace::new(config.n_components, k); n_workers];
    let mut ls = LineSearchWorkspace::new(k);

    let mut eval = |th: &[f64], g_out: &mut [f64]| -> Option<f64> {
        eval_nll_ws(
            part, th, config, eta_off, log_smin, log_smax, &mut pool, g_out,
        )
    };

    let mut theta = theta_init;
    for c in 0..config.n_components {
        theta[eta_off + c] = theta[eta_off + c].clamp(log_smin, log_smax);
    }
    let mut grad = vec![0.0_f64; k];
    let mut f_val = eval(&theta, &mut grad).ok_or(QalyError::NonFiniteValue {
        context: "run_bfgs_polish(init)",
    })?;

    let mut best_theta = theta.clone();
    let mut best_f = f_val;
    let mut best_grad = grad.clone();

    let mut inv_h = vec![0.0_f64; k * k];
    for i in 0..k {
        inv_h[i * k + i] = 1.0;
    }

    let mut converged = norm_inf(&grad) < config.grad_tol;
    let mut iters = 0;

    if !converged {
        let mut p_dir = vec![0.0_f64; k];
        let mut s_vec = vec![0.0_f64; k];
        let mut y_vec = vec![0.0_f64; k];
        let mut hy = vec![0.0_f64; k];

        for iter in 0..config.bfgs_max_iter {
            iters = iter + 1;
            if norm_inf(&grad) < config.grad_tol {
                converged = true;
                break;
            }

            // Descent direction p_k = -B_k g_k (4x-unrolled row dot products)
            for i in 0..k {
                p_dir[i] = -dot_unrolled4(&inv_h[i * k..(i + 1) * k], &grad);
            }

            let mut gp = dot_unrolled4(&grad, &p_dir);
            if !gp.is_finite() || gp >= 0.0 {
                inv_h.fill(0.0);
                for i in 0..k {
                    inv_h[i * k + i] = 1.0;
                    p_dir[i] = -grad[i];
                }
                gp = dot_unrolled4(&grad, &p_dir);
                if gp >= 0.0 {
                    break;
                }
            }

            // Zero-allocation Strong Wolfe line search with steepest-descent backtracking fallback.
            let ls_res =
                strong_wolfe_line_search_ws(&theta, &p_dir, f_val, &grad, &mut ls, &mut eval)
                    .or_else(|| {
                        let mut alpha = 1.0_f64;
                        for _ in 0..40 {
                            ls.out_theta.copy_from_slice(&theta);
                            axpy_unrolled4(-alpha, &grad, &mut ls.out_theta);
                            if let Some(ft) = eval(&ls.out_theta, &mut ls.out_grad) {
                                if ft < f_val {
                                    return Some((alpha, ft));
                                }
                            }
                            alpha *= 0.5;
                        }
                        None
                    });

            let (_alpha, f_next) = match ls_res {
                Some(res) => res,
                None => {
                    if norm_inf(&grad) < config.grad_tol {
                        converged = true;
                    }
                    break;
                }
            };

            for j in 0..k {
                s_vec[j] = ls.out_theta[j] - theta[j];
                y_vec[j] = ls.out_grad[j] - grad[j];
            }

            let f_prev = f_val;
            theta.copy_from_slice(&ls.out_theta);
            f_val = f_next;
            grad.copy_from_slice(&ls.out_grad);

            if f_val < best_f {
                best_f = f_val;
                best_theta.copy_from_slice(&theta);
                best_grad.copy_from_slice(&grad);
            }

            let g_inf = norm_inf(&grad);
            let s_inf = norm_inf(&s_vec);
            let rel_f = (f_prev - f_val).abs() / (1.0 + f_prev.abs());
            if g_inf < config.grad_tol
                || (s_inf < config.step_tol && rel_f < config.rel_tol && g_inf < 1e-5)
            {
                converged = true;
                break;
            }

            let sy = dot_unrolled4(&s_vec, &y_vec);
            let yy = dot_unrolled4(&y_vec, &y_vec);
            let ss = dot_unrolled4(&s_vec, &s_vec);
            if sy > 1e-12 * (ss * yy).sqrt() {
                if iter == 0 && yy > 0.0 {
                    let scale = sy / yy;
                    inv_h.fill(0.0);
                    for i in 0..k {
                        inv_h[i * k + i] = scale;
                    }
                }
                let rho = 1.0 / sy;
                for i in 0..k {
                    hy[i] = dot_unrolled4(&inv_h[i * k..(i + 1) * k], &y_vec);
                }
                let yhy = dot_unrolled4(&y_vec, &hy);
                let coeff_ss = rho * (1.0 + rho * yhy);
                for i in 0..k {
                    let si = s_vec[i];
                    let hyi = hy[i];
                    for j in i..k {
                        let delta = coeff_ss * si * s_vec[j] - rho * (si * hy[j] + hyi * s_vec[j]);
                        let updated = inv_h[i * k + j] + delta;
                        inv_h[i * k + j] = updated;
                        inv_h[j * k + i] = updated;
                    }
                }
            }
        }
    }

    let mut grad_ll = best_grad;
    for g in &mut grad_ll {
        *g = -*g;
    }
    Ok(PolishOutcome {
        theta: best_theta,
        ll: -best_f,
        grad: grad_ll,
        iters,
        converged,
    })
}

/// Optional safeguarded damped Newton-Raphson polish if BFGS stopped with residual gradient above `grad_tol`.
#[allow(clippy::too_many_arguments)]
fn newton_polish_if_needed(
    part: &PartitionedData,
    initial: PolishOutcome,
    config: &AldvmmConfig,
) -> QalyResult<PolishOutcome> {
    let mut theta = initial.theta;
    let mut ll = initial.ll;
    let mut grad = initial.grad;
    let mut g_inf = norm_inf(&grad);
    if g_inf < config.grad_tol {
        return Ok(PolishOutcome {
            theta,
            ll,
            grad,
            iters: 0,
            converged: true,
        });
    }

    let k = theta.len();
    let eta_off = config.n_components * part.p;
    let log_smin = config.sigma_bounds.0.ln();
    let log_smax = config.sigma_bounds.1.ln();
    let n_threads = config.effective_threads();
    let n_workers = if part.n < 8_192 { 1 } else { n_threads };
    let mut pool = vec![LlGradWorkspace::new(config.n_components, k); n_workers];
    let mut h_reg = vec![0.0_f64; k * k];
    let mut step = vec![0.0_f64; k];
    let mut chol_buf = vec![0.0_f64; k * k];
    let mut lu_buf = vec![0.0_f64; k * k];
    let mut perm_buf = vec![0_usize; k];
    let mut y_buf = vec![0.0_f64; k];
    let mut trial = vec![0.0_f64; k];
    let mut g_new = vec![0.0_f64; k];
    let mut extra_iters = 0;

    for _ in 0..12 {
        if g_inf < config.grad_tol {
            return Ok(PolishOutcome {
                theta,
                ll,
                grad,
                iters: extra_iters,
                converged: true,
            });
        }
        let h_info = compute_observed_information(part, &theta, config)?;
        let mut accepted = false;
        for &damp in &[0.0, 1e-8, 1e-6, 1e-4, 1e-2] {
            h_reg.copy_from_slice(h_info.as_slice());
            if damp > 0.0 {
                for j in 0..k {
                    h_reg[j * k + j] += damp;
                }
            }
            let solved = solve_spd_flat(k, &h_reg, &grad, &mut chol_buf, &mut y_buf, &mut step)
                .or_else(|_| {
                    solve_lu_flat(k, &h_reg, &grad, &mut lu_buf, &mut perm_buf, &mut step)
                });
            if solved.is_err() || dot(&grad, &step)? <= 0.0 {
                continue;
            }
            let mut alpha = 1.0_f64;
            for _ in 0..15 {
                trial.copy_from_slice(&theta);
                axpy_unrolled4(alpha, &step, &mut trial);
                if within_sigma_bounds(&trial, eta_off, config.n_components, log_smin, log_smax) {
                    if let Ok(ll_new) = eval_ll_grad_partitioned_with_pool(
                        part, &trial, config, &mut pool, &mut g_new,
                    ) {
                        if ll_new >= ll - 1e-12 && (ll_new > ll || norm_inf(&g_new) < g_inf) {
                            theta.copy_from_slice(&trial);
                            ll = ll_new;
                            grad.copy_from_slice(&g_new);
                            g_inf = norm_inf(&grad);
                            extra_iters += 1;
                            accepted = true;
                            break;
                        }
                    }
                }
                alpha *= 0.5;
            }
            if accepted {
                break;
            }
        }
        if !accepted {
            break;
        }
    }

    Ok(PolishOutcome {
        theta,
        ll,
        grad,
        iters: extra_iters,
        converged: g_inf < config.grad_tol,
    })
}

/// Canonicalizes component label ordering so sample-mean latent locations satisfy
/// `mean(mu_0) <= mean(mu_1) <= ... <= mean(mu_{C-1})`, re-referencing `deltas` so `delta_{C-1} == 0`.
fn canonicalize_params(params: &AldvmmParams, x: &Matrix) -> AldvmmParams {
    let c_count = params.betas.len();
    if c_count <= 1 {
        return params.clone();
    }
    let n = x.rows();
    let p = x.cols();
    let q = params.deltas.first().map_or(0, Vec::len);
    let x_data = x.as_slice();

    // Compute sample column mean x_bar once in O(N p), then mean(X beta_c) = x_bar^T beta_c
    // using a contiguous flat beta buffer (zero Vec<Vec<f64>> in inner loops).
    let mut x_bar_acc = vec![NeumaierSum::new(); p];
    for i in 0..n {
        let xi = &x_data[i * p..(i + 1) * p];
        for j in 0..p {
            x_bar_acc[j].add(xi[j]);
        }
    }
    let inv_n = 1.0 / (n as f64);
    let x_bar: Vec<f64> = x_bar_acc.into_iter().map(|a| a.total() * inv_n).collect();
    let mut betas_flat = Vec::with_capacity(c_count * p);
    for b in &params.betas {
        betas_flat.extend_from_slice(b);
    }
    let mut mean_mu = vec![0.0_f64; c_count];
    for c in 0..c_count {
        mean_mu[c] = dot_unrolled4(&x_bar, &betas_flat[c * p..(c + 1) * p]);
    }

    let mut perm: Vec<usize> = (0..c_count).collect();
    perm.sort_by(|&a, &b| mean_mu[a].total_cmp(&mean_mu[b]));

    let mut betas = Vec::with_capacity(c_count);
    let mut log_sigmas = Vec::with_capacity(c_count);
    for &old_c in &perm {
        betas.push(params.betas[old_c].clone());
        log_sigmas.push(params.log_sigmas[old_c]);
    }

    let get_old_delta = |old_c: usize| -> Vec<f64> {
        if old_c < c_count - 1 {
            params.deltas[old_c].clone()
        } else {
            vec![0.0; q]
        }
    };
    let ref_delta = get_old_delta(perm[c_count - 1]);
    let mut deltas = Vec::with_capacity(c_count - 1);
    for &old_c in &perm[..(c_count - 1)] {
        let old_d = get_old_delta(old_c);
        let new_d = old_d
            .iter()
            .zip(ref_delta.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        deltas.push(new_d);
    }

    AldvmmParams {
        betas,
        log_sigmas,
        deltas,
    }
}

/// Computes the observed information matrix `H = -nabla^2 ell(theta)` via central finite
/// differences of the exact analytical gradient (`h_j = eps^{1/3} * max(1, |theta_j|)`),
/// symmetrized as `0.5 * (H_tilde + H_tilde^T)`.
fn compute_observed_information(
    part: &PartitionedData,
    theta: &[f64],
    config: &AldvmmConfig,
) -> QalyResult<Matrix> {
    let k = theta.len();
    let eps_cbrt = f64::EPSILON.cbrt();
    let n_threads = config.effective_threads();

    let eval_col_ws = |j: usize,
                       ws: &mut LlGradWorkspace,
                       th_work: &mut [f64],
                       g_plus: &mut [f64],
                       g_minus: &mut [f64]|
     -> QalyResult<Vec<f64>> {
        let h_j = eps_cbrt * theta[j].abs().max(1.0);
        let orig = th_work[j];
        th_work[j] = orig + h_j;
        let _ = eval_ll_grad_partitioned_chunk_ws(0, part.n, part, th_work, config, ws)?;
        g_plus.copy_from_slice(&ws.grad_local[..k]);

        th_work[j] = orig - h_j;
        let _ = eval_ll_grad_partitioned_chunk_ws(0, part.n, part, th_work, config, ws)?;
        g_minus.copy_from_slice(&ws.grad_local[..k]);
        th_work[j] = orig;

        let inv_2h = 0.5 / h_j;
        let mut col = Vec::with_capacity(k);
        for i in 0..k {
            col.push(-(g_plus[i] - g_minus[i]) * inv_2h);
        }
        Ok(col)
    };

    let cols: Vec<QalyResult<Vec<f64>>> = if n_threads > 1 && k > 1 {
        std::thread::scope(|s| {
            let chunk = k.div_ceil(n_threads);
            let mut handles = Vec::new();
            let mut start = 0;
            while start < k {
                let end = (start + chunk).min(k);
                handles.push(s.spawn(move || {
                    let mut ws = LlGradWorkspace::new(config.n_components, k);
                    let mut th_work = theta.to_vec();
                    let mut g_plus = vec![0.0_f64; k];
                    let mut g_minus = vec![0.0_f64; k];
                    let mut out = Vec::with_capacity(end - start);
                    for j in start..end {
                        out.push(eval_col_ws(
                            j,
                            &mut ws,
                            &mut th_work,
                            &mut g_plus,
                            &mut g_minus,
                        ));
                    }
                    out
                }));
                start = end;
            }
            let mut all = Vec::with_capacity(k);
            for h in handles {
                match h.join() {
                    Ok(v) => all.extend(v),
                    Err(_) => all.push(Err(QalyError::ConvergenceFailure {
                        algorithm: "compute_observed_information(thread)",
                        iterations: 0,
                        metric: f64::NAN,
                    })),
                }
            }
            all
        })
    } else {
        let mut ws = LlGradWorkspace::new(config.n_components, k);
        let mut th_work = theta.to_vec();
        let mut g_plus = vec![0.0_f64; k];
        let mut g_minus = vec![0.0_f64; k];
        (0..k)
            .map(|j| eval_col_ws(j, &mut ws, &mut th_work, &mut g_plus, &mut g_minus))
            .collect()
    };

    let mut h_raw = vec![0.0_f64; k * k];
    for (j, col_res) in cols.into_iter().enumerate() {
        let col = col_res?;
        for i in 0..k {
            h_raw[i * k + j] = col[i];
        }
    }
    let mut h_sym = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..k {
            h_sym[i * k + j] = 0.5 * (h_raw[i * k + j] + h_raw[j * k + i]);
        }
    }
    Matrix::from_row_major(k, k, h_sym)
}

/// Computes the outer product of per-observation score vectors `J = sum_i s_i s_i^T` (`K x K`),
/// posterior responsibility matrix `Gamma` (`N x C` in original row order), and sample-average
/// component shares over [`PartitionedData`] with fused softmax and branchless regime loops.
fn compute_opg_and_posteriors(
    part: &PartitionedData,
    theta: &[f64],
    config: &AldvmmConfig,
) -> QalyResult<(Matrix, Matrix, Vec<f64>)> {
    let n = part.n;
    let p = part.p;
    let q = part.q;
    let c_count = config.n_components;
    let k = theta.len();
    let eta_off = c_count * p;
    let delta_off = eta_off + c_count;
    let delta_slice = &theta[delta_off..];
    let psi1 = config.lower_limit.unwrap_or(f64::NEG_INFINITY);
    let psi2 = config.upper_gap_limit;
    let lo_end = part.lo_end();
    let in_end = part.in_end();
    let y_data = &part.y;
    let x_data = &part.x_data;
    let w_data = &part.w_data;

    let mut inv_sigmas = vec![0.0_f64; c_count];
    let mut neg_eta_const = vec![0.0_f64; c_count];
    for c in 0..c_count {
        let eta = theta[eta_off + c];
        inv_sigmas[c] = (-eta).exp();
        neg_eta_const[c] = -eta - HALF_LN_2PI;
    }

    let mut post_part = vec![0.0_f64; n * c_count];
    let n_threads = config.effective_threads();

    let eval_opg_slice =
        |start: usize, end: usize, post_out: &mut [f64]| -> QalyResult<(Vec<f64>, Vec<f64>)> {
            let mut opg_local = vec![0.0_f64; k * k];
            let mut share_acc = vec![NeumaierSum::new(); c_count];
            let mut nu = vec![0.0_f64; c_count];
            let mut pi = vec![0.0_f64; c_count];
            let mut d_mu = vec![0.0_f64; c_count];
            let mut d_eta = vec![0.0_f64; c_count];
            let mut log_joint = vec![0.0_f64; c_count];
            let mut gamma_buf = vec![0.0_f64; c_count];
            let mut s_i = vec![0.0_f64; k];

            let accum_row = |i: usize,
                             xi: &[f64],
                             wi: &[f64],
                             pi_v: &[f64],
                             gamma_v: &[f64],
                             d_mu_v: &[f64],
                             d_eta_v: &[f64],
                             post_buf: &mut [f64],
                             sh_acc: &mut [NeumaierSum],
                             s_vec: &mut [f64],
                             opg_buf: &mut [f64]| {
                let local_row = i - start;
                for c in 0..c_count {
                    let gamma = gamma_v[c];
                    post_buf[local_row * c_count + c] = gamma;
                    sh_acc[c].add(gamma);
                    let g_mu = gamma * d_mu_v[c];
                    let b_off = c * p;
                    for j in 0..p {
                        s_vec[b_off + j] = g_mu * xi[j];
                    }
                    s_vec[eta_off + c] = gamma * d_eta_v[c];
                    if c + 1 < c_count {
                        let diff = gamma - pi_v[c];
                        let d_off = delta_off + c * q;
                        for j in 0..q {
                            s_vec[d_off + j] = diff * wi[j];
                        }
                    }
                }
                for a in 0..k {
                    let sa = s_vec[a];
                    if sa != 0.0 {
                        axpy_unrolled4(sa, &s_vec[a..k], &mut opg_buf[a * k + a..a * k + k]);
                    }
                }
            };

            let r_lo_s = start.min(lo_end);
            let r_lo_e = end.min(lo_end);
            for i in r_lo_s..r_lo_e {
                let xi = &x_data[i * p..(i + 1) * p];
                let wi = &w_data[i * q..(i + 1) * q];
                let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut nu, &mut pi)?;
                for c in 0..c_count {
                    let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                    let inv_s = inv_sigmas[c];
                    let z1 = (psi1 - mu) * inv_s;
                    let (lf, lam) = log_norm_cdf_and_inv_mills_lower(z1)?;
                    d_mu[c] = -lam * inv_s;
                    d_eta[c] = -z1 * lam;
                    let nu_c = if c + 1 < c_count { nu[c] } else { 0.0 };
                    log_joint[c] = (nu_c - lse_nu) + lf;
                }
                let _ = softmax_and_lse_small(&log_joint[..c_count], &mut gamma_buf[..c_count])?;
                accum_row(
                    i,
                    xi,
                    wi,
                    &pi,
                    &gamma_buf,
                    &d_mu,
                    &d_eta,
                    post_out,
                    &mut share_acc,
                    &mut s_i,
                    &mut opg_local,
                );
            }

            let r_in_s = start.max(lo_end).min(in_end);
            let r_in_e = end.max(lo_end).min(in_end);
            for i in r_in_s..r_in_e {
                let xi = &x_data[i * p..(i + 1) * p];
                let wi = &w_data[i * q..(i + 1) * q];
                let yi = y_data[i];
                let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut nu, &mut pi)?;
                for c in 0..c_count {
                    let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                    let inv_s = inv_sigmas[c];
                    let z = (yi - mu) * inv_s;
                    let z2 = z * z;
                    d_mu[c] = z * inv_s;
                    d_eta[c] = z2 - 1.0;
                    let nu_c = if c + 1 < c_count { nu[c] } else { 0.0 };
                    log_joint[c] = (nu_c - lse_nu) + (neg_eta_const[c] - 0.5 * z2);
                }
                let _ = softmax_and_lse_small(&log_joint[..c_count], &mut gamma_buf[..c_count])?;
                accum_row(
                    i,
                    xi,
                    wi,
                    &pi,
                    &gamma_buf,
                    &d_mu,
                    &d_eta,
                    post_out,
                    &mut share_acc,
                    &mut s_i,
                    &mut opg_local,
                );
            }

            let r_hi_s = start.max(in_end);
            let r_hi_e = end.max(in_end);
            for i in r_hi_s..r_hi_e {
                let xi = &x_data[i * p..(i + 1) * p];
                let wi = &w_data[i * q..(i + 1) * q];
                let lse_nu = eval_mixing_probs(wi, delta_slice, q, c_count, &mut nu, &mut pi)?;
                for c in 0..c_count {
                    let mu = dot_unrolled4(xi, &theta[c * p..(c + 1) * p]);
                    let inv_s = inv_sigmas[c];
                    let z2 = (psi2 - mu) * inv_s;
                    let (lf, lam) = log_norm_sf_and_inv_mills_upper(z2)?;
                    d_mu[c] = lam * inv_s;
                    d_eta[c] = z2 * lam;
                    let nu_c = if c + 1 < c_count { nu[c] } else { 0.0 };
                    log_joint[c] = (nu_c - lse_nu) + lf;
                }
                let _ = softmax_and_lse_small(&log_joint[..c_count], &mut gamma_buf[..c_count])?;
                accum_row(
                    i,
                    xi,
                    wi,
                    &pi,
                    &gamma_buf,
                    &d_mu,
                    &d_eta,
                    post_out,
                    &mut share_acc,
                    &mut s_i,
                    &mut opg_local,
                );
            }

            let share_sums = share_acc.into_iter().map(|acc| acc.total()).collect();
            Ok((opg_local, share_sums))
        };

    let mut opg = vec![0.0_f64; k * k];
    let mut total_shares = vec![NeumaierSum::new(); c_count];

    if n < 2_048 || n_threads <= 1 {
        let (opg_l, sh_l) = eval_opg_slice(0, n, &mut post_part)?;
        opg = opg_l;
        for c in 0..c_count {
            total_shares[c].add(sh_l[c]);
        }
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let parts: Vec<QalyResult<(Vec<f64>, Vec<f64>)>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (c_idx, post_chunk) in post_part.chunks_mut(chunk_rows * c_count).enumerate() {
                let st = c_idx * chunk_rows;
                let en = (st + chunk_rows).min(n);
                handles.push(s.spawn(move || eval_opg_slice(st, en, post_chunk)));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                        algorithm: "compute_opg_and_posteriors(thread)",
                        iterations: 0,
                        metric: f64::NAN,
                    }))
                })
                .collect()
        });
        for p_res in parts {
            let (opg_l, sh_l) = p_res?;
            axpy_unrolled4(1.0, &opg_l, &mut opg);
            for c in 0..c_count {
                total_shares[c].add(sh_l[c]);
            }
        }
    }

    for a in 0..k {
        for b in 0..a {
            opg[a * k + b] = opg[b * k + a];
        }
    }

    // Restore posterior responsibilities to original caller row ordering.
    let mut posteriors = vec![0.0_f64; n * c_count];
    for (p_idx, &orig_i) in part.orig_indices.iter().enumerate() {
        posteriors[orig_i * c_count..(orig_i + 1) * c_count]
            .copy_from_slice(&post_part[p_idx * c_count..(p_idx + 1) * c_count]);
    }

    let shares: Vec<f64> = total_shares
        .into_iter()
        .map(|acc| acc.total() / (n as f64))
        .collect();
    Ok((
        Matrix::from_row_major(k, k, opg)?,
        Matrix::from_row_major(n, c_count, posteriors)?,
        shares,
    ))
}

/// Evaluates expected utilities, regime probabilities, and optional Delta-Method SEs from
/// unpacked parameters using flat contiguous parameter buffers and `std::thread::scope`
/// parallelism (zero `Vec<Vec<f64>>` and zero heap allocations inside inner loops).
fn predict_from_params(
    params: &AldvmmParams,
    config: &AldvmmConfig,
    x: &Matrix,
    w: &Matrix,
    vcov: Option<&Matrix>,
) -> QalyResult<AldvmmPrediction> {
    let n = x.rows();
    let p = x.cols();
    let q = w.cols();
    let c_count = params.betas.len();
    let expected_p = params.betas.first().map_or(0, Vec::len);
    if p != expected_p {
        return Err(QalyError::DimensionMismatch {
            context: "predict_aldvmm(X.cols)",
            expected: expected_p.to_string(),
            actual: p.to_string(),
        });
    }
    if c_count > 1 {
        let expected_q = params.deltas.first().map_or(0, Vec::len);
        if q != expected_q {
            return Err(QalyError::DimensionMismatch {
                context: "predict_aldvmm(W.cols)",
                expected: expected_q.to_string(),
                actual: q.to_string(),
            });
        }
    }

    let k = params.num_params();
    let eta_off = c_count * p;
    let delta_off = eta_off + c_count;
    let x_data = x.as_slice();
    let w_data = w.as_slice();
    let sigmas = params.sigmas();
    let inv_sigmas: Vec<f64> = sigmas.iter().map(|&s| 1.0 / s).collect();
    let psi1_opt = config.lower_limit;
    let psi2 = config.upper_gap_limit;
    let ymax = config.full_health_value;

    // Flatten betas and deltas into contiguous Vec<f64> buffers outside the observation loop.
    let mut betas_flat = Vec::with_capacity(c_count * p);
    for b in &params.betas {
        betas_flat.extend_from_slice(b);
    }
    let mut deltas_flat = Vec::with_capacity(c_count.saturating_sub(1) * q);
    for d in &params.deltas {
        deltas_flat.extend_from_slice(d);
    }

    let mut expected_utility = vec![0.0_f64; n];
    let mut prob_lower = vec![0.0_f64; n];
    let mut prob_interior = vec![0.0_f64; n];
    let mut prob_full_health = vec![0.0_f64; n];
    let mut std_error = vcov.map(|_| vec![0.0_f64; n]);

    let predict_chunk = |start: usize,
                         eu_out: &mut [f64],
                         plo_out: &mut [f64],
                         pint_out: &mut [f64],
                         phi_out: &mut [f64],
                         mut se_out: Option<&mut [f64]>|
     -> QalyResult<()> {
        let mut nu = vec![0.0_f64; c_count];
        let mut pi = vec![0.0_f64; c_count];
        let mut e_c = vec![0.0_f64; c_count];
        let mut de_dmu = vec![0.0_f64; c_count];
        let mut de_deta = vec![0.0_f64; c_count];
        let mut grad_e = vec![0.0_f64; k];
        let mut vg_buf = vec![0.0_f64; k];

        for local_i in 0..eu_out.len() {
            let i = start + local_i;
            let xi = &x_data[i * p..(i + 1) * p];
            let wi = &w_data[i * q..(i + 1) * q];

            if c_count == 1 {
                pi[0] = 1.0;
            } else {
                for m in 0..(c_count - 1) {
                    nu[m] = dot_unrolled4(wi, &deltas_flat[m * q..(m + 1) * q]);
                }
                nu[c_count - 1] = 0.0;
                let lse = log_sum_exp_small(&nu)?;
                if !lse.is_finite() {
                    return Err(QalyError::NonFiniteValue {
                        context: "predict_from_params(lse)",
                    });
                }
                for c in 0..c_count {
                    pi[c] = (nu[c] - lse).exp();
                }
            }

            let mut ey = 0.0;
            let mut p_lo_i = 0.0;
            let mut p_int_i = 0.0;
            let mut p_hi_i = 0.0;

            for c in 0..c_count {
                let mu = dot_unrolled4(xi, &betas_flat[c * p..(c + 1) * p]);
                let s = sigmas[c];
                let inv_s = inv_sigmas[c];

                let (z1_opt, phi1_cdf, phi1_sf, phi1_pdf, term_psi1) = if let Some(psi1) = psi1_opt
                {
                    let z1 = (psi1 - mu) * inv_s;
                    let (cdf1, sf1) = norm_cdf_and_sf(z1)?;
                    let pdf1 = norm_pdf(z1);
                    (Some(z1), cdf1, sf1, pdf1, psi1 * cdf1)
                } else {
                    (None, 0.0, 1.0, 0.0, 0.0)
                };

                let z2 = (psi2 - mu) * inv_s;
                let (phi2_cdf, phi2_sf) = norm_cdf_and_sf(z2)?;
                let phi2_pdf = norm_pdf(z2);
                // Avoid catastrophic cancellation near 1.0 when both z1, z2 > 0.
                let p_int_c = match z1_opt {
                    Some(z1) if z1 > 0.0 => (phi1_sf - phi2_sf).max(0.0),
                    _ => (phi2_cdf - phi1_cdf).max(0.0),
                };

                let ec = term_psi1 + ymax * phi2_sf + mu * p_int_c + s * (phi1_pdf - phi2_pdf);
                e_c[c] = ec;
                ey += pi[c] * ec;
                p_lo_i += pi[c] * phi1_cdf;
                p_int_i += pi[c] * p_int_c;
                p_hi_i += pi[c] * phi2_sf;

                if vcov.is_some() {
                    let gap = ymax - psi2;
                    de_dmu[c] = p_int_c + (gap * inv_s) * phi2_pdf;
                    de_deta[c] = s * (phi1_pdf - phi2_pdf) + gap * z2 * phi2_pdf;
                }
            }

            eu_out[local_i] = ey;
            plo_out[local_i] = p_lo_i;
            pint_out[local_i] = p_int_i;
            phi_out[local_i] = p_hi_i;

            if let (Some(v_mat), Some(se_slice)) = (vcov, se_out.as_deref_mut()) {
                grad_e.fill(0.0);
                for c in 0..c_count {
                    let w_mu = pi[c] * de_dmu[c];
                    let b_off = c * p;
                    for j in 0..p {
                        grad_e[b_off + j] = w_mu * xi[j];
                    }
                    grad_e[eta_off + c] = pi[c] * de_deta[c];
                    if c + 1 < c_count {
                        let w_d = pi[c] * (e_c[c] - ey);
                        let d_off = delta_off + c * q;
                        for j in 0..q {
                            grad_e[d_off + j] = w_d * wi[j];
                        }
                    }
                }
                v_mat.matvec_into(&grad_e, &mut vg_buf)?;
                let var_y = dot_unrolled4(&grad_e, &vg_buf).max(0.0);
                se_slice[local_i] = var_y.sqrt();
            }
        }
        Ok(())
    };

    let n_threads = config.effective_threads();
    if n < 2_048 || n_threads <= 1 {
        predict_chunk(
            0,
            &mut expected_utility,
            &mut prob_lower,
            &mut prob_interior,
            &mut prob_full_health,
            std_error.as_deref_mut(),
        )?;
    } else {
        let chunk_size = n.div_ceil(n_threads);
        let res_vec: Vec<QalyResult<()>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            let eu_it = expected_utility.chunks_mut(chunk_size);
            let plo_it = prob_lower.chunks_mut(chunk_size);
            let pint_it = prob_interior.chunks_mut(chunk_size);
            let phi_it = prob_full_health.chunks_mut(chunk_size);

            if let Some(ref mut se_all) = std_error {
                for (c_idx, ((((eu_c, plo_c), pint_c), phi_c), se_c)) in eu_it
                    .zip(plo_it)
                    .zip(pint_it)
                    .zip(phi_it)
                    .zip(se_all.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let st = c_idx * chunk_size;
                    handles.push(
                        s.spawn(move || predict_chunk(st, eu_c, plo_c, pint_c, phi_c, Some(se_c))),
                    );
                }
            } else {
                for (c_idx, (((eu_c, plo_c), pint_c), phi_c)) in
                    eu_it.zip(plo_it).zip(pint_it).zip(phi_it).enumerate()
                {
                    let st = c_idx * chunk_size;
                    handles
                        .push(s.spawn(move || predict_chunk(st, eu_c, plo_c, pint_c, phi_c, None)));
                }
            }

            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                        algorithm: "predict_from_params(thread)",
                        iterations: 0,
                        metric: f64::NAN,
                    }))
                })
                .collect()
        });
        for r in res_vec {
            r?;
        }
    }

    Ok(AldvmmPrediction {
        expected_utility,
        prob_lower,
        prob_interior,
        prob_full_health,
        std_error,
    })
}

fn check_full_column_rank(mat: &Matrix, context: &'static str) -> QalyResult<()> {
    let n = mat.rows();
    let d = mat.cols();
    let data = mat.as_slice();
    // Overflow-safe column max scaling before squaring so large-scale covariates (>= 1e155)
    // cannot overflow column norms to infinity.
    let mut col_max = vec![0.0_f64; d];
    for i in 0..n {
        let row = &data[i * d..(i + 1) * d];
        for j in 0..d {
            let av = row[j].abs();
            if !av.is_finite() {
                return Err(QalyError::NonFiniteValue { context });
            }
            if av > col_max[j] {
                col_max[j] = av;
            }
        }
    }
    for (j, &cm) in col_max.iter().enumerate() {
        if cm <= 0.0 {
            return Err(QalyError::SingularMatrix {
                context,
                pivot_index: j,
                pivot_value: 0.0,
            });
        }
    }
    let mut scaled_sq = vec![0.0_f64; d];
    for i in 0..n {
        let row = &data[i * d..(i + 1) * d];
        for j in 0..d {
            let s = row[j] / col_max[j];
            scaled_sq[j] += s * s;
        }
    }
    let mut scaled_norms = vec![0.0_f64; d];
    for j in 0..d {
        if !scaled_sq[j].is_finite() || scaled_sq[j] <= 0.0 {
            return Err(QalyError::SingularMatrix {
                context,
                pivot_index: j,
                pivot_value: 0.0,
            });
        }
        scaled_norms[j] = scaled_sq[j].sqrt();
    }
    if d == 1 {
        return Ok(());
    }
    let mut gram = vec![0.0_f64; d * d];
    for i in 0..n {
        let row = &data[i * d..(i + 1) * d];
        for r in 0..d {
            let xr = row[r] / col_max[r];
            for c in r..d {
                gram[r * d + c] += xr * (row[c] / col_max[c]);
            }
        }
    }
    for r in 0..d {
        gram[r * d + r] = 1.0;
        for c in (r + 1)..d {
            let val = gram[r * d + c] / (scaled_norms[r] * scaled_norms[c]);
            gram[r * d + c] = val;
            gram[c * d + r] = val;
        }
    }
    let gram_mat = Matrix::from_row_major(d, d, gram)?;
    let _ = gram_mat
        .invert_lu()
        .map_err(|_| QalyError::SingularMatrix {
            context,
            pivot_index: d - 1,
            pivot_value: 0.0,
        })?;
    Ok(())
}

/// Symmetrizes a square matrix in-place as `0.5 * (M + M^T)` to eliminate `1e-16` LU asymmetry.
fn symmetrize_square(mat: &mut Matrix) {
    let k = mat.rows();
    if k != mat.cols() {
        return;
    }
    let data = mat.as_mut_slice();
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (data[i * k + j] + data[j * k + i]);
            data[i * k + j] = avg;
            data[j * k + i] = avg;
        }
    }
}

/// Fits a multi-component ALDVMM via multi-start EM warm-start + BFGS Strong Wolfe polish
/// and computes observed-Hessian and Huber–White sandwich standard errors.
pub fn fit_aldvmm(
    y: &[f64],
    x: &Matrix,
    w: &Matrix,
    config: &AldvmmConfig,
) -> QalyResult<AldvmmFit> {
    config.validate()?;
    if y.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "fit_aldvmm",
        });
    }
    if x.rows() != y.len() || w.rows() != y.len() {
        return Err(QalyError::DimensionMismatch {
            context: "fit_aldvmm",
            expected: format!("X.rows == W.rows == {}", y.len()),
            actual: format!("X.rows = {}, W.rows = {}", x.rows(), w.rows()),
        });
    }
    if x.cols() == 0 || w.cols() == 0 {
        return Err(QalyError::InvalidParameter {
            name: "design_matrix",
            detail: "X and W must each have at least 1 column".to_string(),
        });
    }

    let n = y.len();
    let p = x.cols();
    let q = w.cols();
    let c_count = config.n_components;
    let k = c_count * p + c_count + c_count.saturating_sub(1) * q;
    if n <= k {
        return Err(QalyError::InvalidParameter {
            name: "n_obs",
            detail: format!("sample size ({n}) must exceed parameter count K ({k})"),
        });
    }

    check_full_column_rank(x, "fit_aldvmm(X)")?;
    if c_count > 1 {
        check_full_column_rank(w, "fit_aldvmm(W)")?;
    }

    let regimes = classify_observations(y, config)?;
    let part = PartitionedData::from_matrices(y, &regimes, x, w);
    let n_threads = config.effective_threads();

    struct RestartOutcome {
        restart_idx: usize,
        theta: Vec<f64>,
        ll: f64,
        grad: Vec<f64>,
        em_iters: usize,
        bfgs_iters: usize,
        converged: bool,
    }

    let run_single_restart = |r: usize, inner_threads: usize| -> QalyResult<RestartOutcome> {
        let theta_init = build_initial_theta(y, x, w, config, r)?;
        let (theta_em, _ll_em, em_iters) =
            run_em_warm_start(&part, theta_init, config, inner_threads)?;
        let polished = run_bfgs_polish(&part, theta_em, config, inner_threads)?;
        Ok(RestartOutcome {
            restart_idx: r,
            theta: polished.theta,
            ll: polished.ll,
            grad: polished.grad,
            em_iters,
            bfgs_iters: polished.iters,
            converged: polished.converged,
        })
    };

    let outcomes: Vec<QalyResult<RestartOutcome>> = if config.n_restarts > 1 && n_threads > 1 {
        let max_workers = config.n_restarts.min(n_threads);
        let inner_threads = (n_threads / max_workers).max(1);
        let chunk = config.n_restarts.div_ceil(max_workers);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut start = 0;
            while start < config.n_restarts {
                let end = (start + chunk).min(config.n_restarts);
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(end - start);
                    for r in start..end {
                        local.push(run_single_restart(r, inner_threads));
                    }
                    local
                }));
                start = end;
            }
            let mut all = Vec::with_capacity(config.n_restarts);
            for h in handles {
                match h.join() {
                    Ok(v) => all.extend(v),
                    Err(_) => all.push(Err(QalyError::ConvergenceFailure {
                        algorithm: "fit_aldvmm(restart_thread)",
                        iterations: 0,
                        metric: f64::NAN,
                    })),
                }
            }
            all
        })
    } else {
        (0..config.n_restarts)
            .map(|r| run_single_restart(r, n_threads))
            .collect()
    };

    // Select deterministic winning restart (highest finite log-likelihood; tie-break by lowest restart_idx).
    let mut best: Option<RestartOutcome> = None;
    let mut last_err: Option<QalyError> = None;
    for res in outcomes {
        match res {
            Ok(out) => {
                if !out.ll.is_finite() {
                    continue;
                }
                let take = match &best {
                    None => true,
                    Some(prev) => {
                        out.ll > prev.ll + 1e-12
                            || ((out.ll - prev.ll).abs() <= 1e-12
                                && out.restart_idx < prev.restart_idx)
                    }
                };
                if take {
                    best = Some(out);
                }
            }
            Err(e) => last_err = Some(e),
        }
    }

    let winner = match best {
        Some(w) => w,
        None => {
            return Err(last_err.unwrap_or(QalyError::ConvergenceFailure {
                algorithm: "fit_aldvmm",
                iterations: config.bfgs_max_iter,
                metric: f64::NAN,
            }));
        }
    };

    // Safeguarded Newton polish on the winning restart if BFGS left gradient above tolerance.
    let newton_out = newton_polish_if_needed(
        &part,
        PolishOutcome {
            theta: winner.theta,
            ll: winner.ll,
            grad: winner.grad,
            iters: winner.bfgs_iters,
            converged: winner.converged,
        },
        config,
    )?;
    let theta_polished = newton_out.theta;
    let ll_final = newton_out.ll;
    let grad_final = newton_out.grad;
    let bfgs_iterations = winner.bfgs_iters + newton_out.iters;

    // Canonicalize component labels so mean latent locations are non-decreasing.
    let raw_params = AldvmmParams::unpack(&theta_polished, c_count, p, q)?;
    let params = canonicalize_params(&raw_params, x);
    let theta_canon = params.pack();
    let (ll_canon, grad_canon) =
        eval_ll_grad_partitioned_internal(&part, &theta_canon, config, n_threads)?;
    let log_likelihood = if ll_canon.is_finite() {
        ll_canon
    } else {
        ll_final
    };
    let grad_inf_norm = if grad_canon.iter().all(|v| v.is_finite()) {
        norm_inf(&grad_canon)
    } else {
        norm_inf(&grad_final)
    };
    let converged = newton_out.converged || (winner.converged && grad_inf_norm < 1e-5);

    // Observed information H, inverse H^{-1}, OPG meat J, sandwich covariances.
    let h_obs = compute_observed_information(&part, &theta_canon, config)?;
    let mut vcov_hessian = h_obs.invert_lu()?;
    symmetrize_square(&mut vcov_hessian);
    let hessian_cond_est = h_obs.condition_number_1(&vcov_hessian)?;

    let (j_meat, posterior_probs, component_shares) =
        compute_opg_and_posteriors(&part, &theta_canon, config)?;
    let vcov_opg = j_meat.invert_lu().ok().map(|mut m| {
        symmetrize_square(&mut m);
        m
    });

    let h_inv_j = vcov_hessian.matmul(&j_meat)?;
    let mut vcov_sandwich = h_inv_j.matmul(&vcov_hessian)?;
    symmetrize_square(&mut vcov_sandwich);
    let dof_residual = n - k;
    let dof_scale = (n as f64) / (dof_residual as f64);
    let vcov_sandwich_dof = vcov_sandwich.scale(dof_scale)?;

    let (primary_covariance, primary_vcov) = if config.small_sample_dof {
        (CovarianceType::SandwichSmallSample, &vcov_sandwich_dof)
    } else {
        (CovarianceType::Sandwich, &vcov_sandwich)
    };

    let z_crit = norm_inv_cdf(0.975).unwrap_or(Z_975);
    let mut std_errors = Vec::with_capacity(k);
    let mut z_stats = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    let mut ci_lower = Vec::with_capacity(k);
    let mut ci_upper = Vec::with_capacity(k);

    for (j, &th_j) in theta_canon.iter().enumerate() {
        let var_j = primary_vcov.get(j, j)?.max(0.0);
        let se_j = var_j.sqrt();
        let (z_j, p_j) = if se_j > 0.0 {
            let z = th_j / se_j;
            let p = if z.is_finite() {
                (2.0 * norm_sf(z.abs())?).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (z, p)
        } else if th_j == 0.0 {
            (0.0, 1.0)
        } else {
            (th_j.signum() * f64::INFINITY, 0.0)
        };
        std_errors.push(se_j);
        z_stats.push(z_j);
        p_values.push(p_j);
        ci_lower.push(th_j - z_crit * se_j);
        ci_upper.push(th_j + z_crit * se_j);
    }

    let aic = -2.0 * log_likelihood + 2.0 * (k as f64);
    let aicc = if n > k + 1 {
        aic + (2.0 * (k as f64) * ((k + 1) as f64)) / ((n - k - 1) as f64)
    } else {
        f64::INFINITY
    };
    let bic = -2.0 * log_likelihood + (k as f64) * (n as f64).ln();

    let pred = predict_from_params(&params, config, x, w, None)?;
    let fitted_values = pred.expected_utility;
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted_values.iter())
        .map(|(&yi, &yhat)| yi - yhat)
        .collect();

    Ok(AldvmmFit {
        config: config.clone(),
        params,
        inference: AldvmmInference {
            primary_covariance,
            std_errors,
            z_stats,
            p_values,
            ci_lower,
            ci_upper,
            vcov_hessian,
            vcov_opg,
            vcov_sandwich,
            vcov_sandwich_dof,
            hessian_cond_est,
            dof_residual,
        },
        diagnostics: AldvmmDiagnostics {
            log_likelihood,
            aic,
            aicc,
            bic,
            converged,
            em_iterations: winner.em_iters,
            bfgs_iterations,
            grad_inf_norm,
            component_shares,
            n_obs: n,
            n_params: k,
        },
        fitted_values,
        posterior_probs,
        residuals,
    })
}

/// Computes exact expected observed utilities, regime probabilities, and optional Delta-Method
/// prediction standard errors for covariate matrices `(x, w)`.
pub fn predict_aldvmm(
    fit: &AldvmmFit,
    x: &Matrix,
    w: &Matrix,
    compute_delta_se: bool,
) -> QalyResult<AldvmmPrediction> {
    if x.rows() == 0 || x.rows() != w.rows() {
        return Err(QalyError::DimensionMismatch {
            context: "predict_aldvmm",
            expected: "non-empty X and W with equal row counts".to_string(),
            actual: format!("X.rows = {}, W.rows = {}", x.rows(), w.rows()),
        });
    }
    let vcov = if compute_delta_se {
        Some(match fit.inference.primary_covariance {
            CovarianceType::InverseHessian => &fit.inference.vcov_hessian,
            CovarianceType::Opg => fit
                .inference
                .vcov_opg
                .as_ref()
                .unwrap_or(&fit.inference.vcov_sandwich),
            CovarianceType::Sandwich => &fit.inference.vcov_sandwich,
            CovarianceType::SandwichSmallSample => &fit.inference.vcov_sandwich_dof,
        })
    } else {
        None
    };
    predict_from_params(&fit.params, &fit.config, x, w, vcov)
}
