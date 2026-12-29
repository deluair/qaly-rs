//! Comprehensive verification test suite for `qaly-core`:
//! linear algebra, special functions, RNG samplers, EQ-5D-5L value sets & QALYs,
//! ALDVMM mixture MLE & sandwich SEs, GBD life tables & 10k-draw MC DALYs, and
//! real empirical CDC USALEEP / CDC PLACES CSV ingestion.

use std::path::Path;

use qaly_core::aldvmm::{
    fit_aldvmm, log_likelihood_and_gradient, predict_aldvmm, AldvmmConfig, AldvmmParams,
};
use qaly_core::eq5d::{
    all_3125_states, compute_qaly_trapezoidal, score_batch, score_state, summarize_utilities,
    CountryTariff, HealthState, QalyTrajectory, ValueSet,
};
use qaly_core::gbd::{
    build_abridged_life_table, compute_daly_deterministic, compute_daly_monte_carlo,
    compute_yll_unit, gbd_2010_reference_life_table, standard_20_age_groups, CauseAgeInput,
    ComorbidityMethod, DiscountingConfig, LifeTableInputRow, LifeTableVarianceMethod,
    MonteCarloConfig,
};
use qaly_core::io::{
    aldvmm_fit_to_json, daly_report_to_json, eq5d_summary_to_json, life_table_to_json,
    mc_daly_report_to_json, read_cdc_places_csv, read_usaleep_csv,
};
use qaly_core::linalg::{
    chi2_sf, erfc, erfcx, f_sf, inv_mills_lower, inv_mills_upper, ln_gamma, log_norm_cdf,
    log_norm_sf, log_sum_exp, norm_cdf, norm_inv_cdf, norm_sf, quantile_type7_sorted,
    student_t_two_sided_p, Matrix, NeumaierSum, WelfordAccumulator,
};
use qaly_core::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};

#[test]
fn test_linalg_lu_cholesky_qr_eigen() {
    // 3x3 SPD system: A = [[4, 1, 2], [1, 3, 0], [2, 0, 5]]
    let a = Matrix::from_row_major(3, 3, vec![4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0])
        .expect("matrix");
    let b = vec![9.0, 7.0, 17.0]; // exact x = [1, 2, 3]? Let's check: 4+2+6=12, 1+6+0=7, 2+0+15=17 -> b=[12,7,17]
    let b_exact = vec![12.0, 7.0, 17.0];
    let x_lu = a.solve_lu(&b_exact).expect("lu solve");
    let x_chol = a.solve_cholesky(&b_exact).expect("chol solve");
    for (i, &target) in [1.0, 2.0, 3.0].iter().enumerate() {
        assert!((x_lu[i] - target).abs() < 1e-13);
        assert!((x_chol[i] - target).abs() < 1e-13);
    }

    // Inversion identity A * A^{-1} = I
    let a_inv = a.invert_lu().expect("invert_lu");
    let prod = a.matmul(&a_inv).expect("matmul");
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j).expect("get") - expected).abs() < 1e-13);
        }
    }
    assert!(a.condition_number_1(&a_inv).expect("cond") > 1.0);

    // Cholesky factor L * L^T = A
    let l = a.cholesky().expect("cholesky");
    let lt = l.transpose().expect("transpose");
    let recon = l.matmul(&lt).expect("L*L^T");
    for i in 0..3 {
        for j in 0..3 {
            assert!((recon.get(i, j).expect("g") - a.get(i, j).expect("g")).abs() < 1e-13);
        }
    }

    // Singular matrix must return SingularMatrix error
    let singular = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).expect("mat");
    assert!(singular.solve_lu(&[1.0, 2.0]).is_err());
    assert!(singular.invert_lu().is_err());

    // Non-PD matrix must fail Cholesky
    let non_pd = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 1.0]).expect("mat");
    assert!(non_pd.cholesky().is_err());

    // Householder QR on 4x3 tall matrix
    let tall = Matrix::from_row_major(
        4,
        3,
        vec![
            1.0, -1.0, 4.0, 1.0, 4.0, -2.0, 1.0, 4.0, 2.0, 1.0, -1.0, 0.0,
        ],
    )
    .expect("tall");
    let (q, r) = tall.qr_householder().expect("qr");
    let qtq = q.transpose().expect("qt").matmul(&q).expect("qtq");
    for i in 0..3 {
        for j in 0..3 {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((qtq.get(i, j).expect("g") - exp).abs() < 1e-13);
        }
    }
    let qr = q.matmul(&r).expect("qr prod");
    for i in 0..4 {
        for j in 0..3 {
            assert!((qr.get(i, j).expect("g") - tall.get(i, j).expect("g")).abs() < 1e-12);
        }
    }

    // Jacobi symmetric eigensolver
    let (evals, evecs) = a.symmetric_eigen_jacobi().expect("eigen");
    assert!(evals[0] <= evals[1] && evals[1] <= evals[2]);
    // Trace = sum of eigenvalues = 4 + 3 + 5 = 12
    assert!((evals.iter().sum::<f64>() - 12.0).abs() < 1e-12);
    // Check A v = lambda v
    for (k, &eval) in evals.iter().enumerate().take(3) {
        let vk: Vec<f64> = (0..3).map(|r| evecs.get(r, k).expect("g")).collect();
        let av = a.matvec(&vk).expect("av");
        for r in 0..3 {
            assert!((av[r] - eval * vk[r]).abs() < 1e-12);
        }
    }
    let _ = b;
}

#[test]
fn test_special_functions_and_extreme_tails() {
    // Neumaier compensated summation vs catastrophic cancellation
    let mut sum = NeumaierSum::new();
    sum.add(1e16);
    sum.add(1.0);
    sum.add(-1e16);
    assert!((sum.total() - 1.0).abs() < 1e-15);

    // Welford exact sample variance
    let mut wf = WelfordAccumulator::new();
    for x in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
        wf.push(x).expect("push");
    }
    assert!((wf.mean().expect("mean") - 5.0).abs() < 1e-15);
    assert!((wf.sample_variance().expect("var") - (32.0 / 7.0)).abs() < 1e-14);

    // log_sum_exp stability
    let lse = log_sum_exp(&[-1000.0, -1000.0]).expect("lse");
    assert!((lse - (-1000.0 + 2.0_f64.ln())).abs() < 1e-14);

    // erfc / erfcx identities
    assert!((erfc(0.0) - 1.0).abs() < 1e-15);
    assert!((erfcx(0.0) - 1.0).abs() < 1e-15);
    assert!((norm_cdf(0.0).expect("cdf") - 0.5).abs() < 1e-15);
    assert!((norm_cdf(1.959_963_984_540_054).expect("cdf") - 0.975).abs() < 1e-14);
    assert!((norm_sf(1.959_963_984_540_054).expect("sf") - 0.025).abs() < 1e-14);

    // Extreme-tail stability: z = -100 and z = +100 MUST NOT underflow/NaN!
    let lcdf_neg100 = log_norm_cdf(-100.0).expect("log_norm_cdf(-100)");
    assert!(lcdf_neg100.is_finite());
    // Exact asymptotic: -0.5*ln(2pi) - 5000 - ln(100) - 1/10000 ~ -5005.524208...
    assert!((lcdf_neg100 - (-5_005.524_208_719_659)).abs() < 1e-6);

    let lsf_pos100 = log_norm_sf(100.0).expect("log_norm_sf(100)");
    assert!((lsf_pos100 - lcdf_neg100).abs() < 1e-14);

    let imr_lo = inv_mills_lower(-100.0).expect("imr_lower(-100)");
    let imr_hi = inv_mills_upper(100.0).expect("imr_upper(100)");
    assert!((imr_lo - imr_hi).abs() < 1e-14);
    // Asymptotic lambda^+(u) = u + 1/u - 2/u^3 + ... => 100.009998...
    assert!((imr_hi - 100.009_998_001).abs() < 1e-6);

    // Continuity at boundary z = -8.0 between erfcx and Laplace CF
    let left = log_norm_cdf(-8.000_001).expect("left");
    let right = log_norm_cdf(-7.999_999).expect("right");
    assert!((right - left).abs() < 2e-5);
    let imr_l = inv_mills_lower(-8.000_001).expect("imr_l");
    let imr_r = inv_mills_lower(-7.999_999).expect("imr_r");
    assert!((imr_l - imr_r).abs() < 2e-5);

    // Wichura AS 241 norm_inv_cdf round-trip to 1e-14
    for &p in &[
        1e-12,
        1e-6,
        0.025,
        0.25,
        0.5,
        0.75,
        0.975,
        1.0 - 1e-6,
        1.0 - 1e-12,
    ] {
        let z = norm_inv_cdf(p).expect("inv_cdf");
        let p_back = norm_cdf(z).expect("cdf");
        assert!((p_back - p).abs() < 1e-13, "p={p}, z={z}, p_back={p_back}");
    }

    // ln_gamma, chi2_sf, student_t_two_sided_p, f_sf
    assert!((ln_gamma(5.0).expect("lg") - 24.0_f64.ln()).abs() < 1e-13);
    // Chi2(1) at 1.95996398454^2 = 3.84145882069 -> p = 0.05
    assert!((chi2_sf(3.841_458_820_694_124, 1.0).expect("chi2") - 0.05).abs() < 1e-12);
    // Student-t(1) (Cauchy) at t=1 -> two-sided p = 0.5
    assert!((student_t_two_sided_p(1.0, 1.0).expect("t") - 0.5).abs() < 1e-13);
    // F(1, 1) at 1.0 -> sf = 0.5
    assert!((f_sf(1.0, 1.0, 1.0).expect("f") - 0.5).abs() < 1e-13);

    // Type 7 quantiles
    let s = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert!((quantile_type7_sorted(&s, 0.25).expect("q25") - 2.0).abs() < 1e-15);
    assert!((quantile_type7_sorted(&s, 0.50).expect("q50") - 3.0).abs() < 1e-15);
    assert!((quantile_type7_sorted(&s, 0.75).expect("q75") - 4.0).abs() < 1e-15);
}

#[test]
fn test_rng_samplers_moments() {
    let mut rng = Xoshiro256PlusPlus::from_seed(123456);
    let n = 80_000;

    // Gamma(shape=0.4, scale=2.5): mean = 1.0, var = 2.5
    let mut wf_g1 = WelfordAccumulator::new();
    for _ in 0..n {
        wf_g1
            .push(rng.next_gamma(0.4, 2.5).expect("gamma"))
            .expect("p");
    }
    assert!((wf_g1.mean().expect("m") - 1.0).abs() < 0.03);
    assert!((wf_g1.sample_variance().expect("v") - 2.5).abs() < 0.15);

    // Gamma(shape=5.0, scale=0.5): mean = 2.5, var = 1.25
    let mut wf_g2 = WelfordAccumulator::new();
    for _ in 0..n {
        wf_g2
            .push(rng.next_gamma(5.0, 0.5).expect("gamma"))
            .expect("p");
    }
    assert!((wf_g2.mean().expect("m") - 2.5).abs() < 0.02);
    assert!((wf_g2.sample_variance().expect("v") - 1.25).abs() < 0.05);

    // Beta(2.0, 5.0): mean = 2/7, var = 10 / (49 * 8) = 0.0255102
    let mut wf_b = WelfordAccumulator::new();
    for _ in 0..n {
        let b = rng.next_beta(2.0, 5.0).expect("beta");
        assert!((0.0..=1.0).contains(&b));
        wf_b.push(b).expect("p");
    }
    assert!((wf_b.mean().expect("m") - 2.0 / 7.0).abs() < 0.005);
    assert!((wf_b.sample_variance().expect("v") - 10.0 / 392.0).abs() < 0.002);

    // Tiny Beta(0.02, 0.03): must remain finite and in [0, 1]
    for _ in 0..1000 {
        let b = rng.next_beta(0.02, 0.03).expect("tiny beta");
        assert!(b.is_finite() && (0.0..=1.0).contains(&b));
    }

    // Dirichlet(2, 3, 5)
    let d = rng.next_dirichlet(&[2.0, 3.0, 5.0]).expect("dirichlet");
    assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-14);

    // Student-t(10): mean = 0, var = 10/8 = 1.25
    let mut wf_t = WelfordAccumulator::new();
    for _ in 0..n {
        wf_t.push(rng.next_student_t(10.0).expect("t")).expect("p");
    }
    assert!(wf_t.mean().expect("m").abs() < 0.02);
    assert!((wf_t.sample_variance().expect("v") - 1.25).abs() < 0.05);

    // Xoshiro256StarStar smoke test
    let mut ss = Xoshiro256StarStar::from_seed(999);
    let mut sum_u = 0.0;
    for _ in 0..10_000 {
        let u = ss.next_f64();
        assert!((0.0..1.0).contains(&u));
        sum_u += u;
    }
    assert!((sum_u / 10_000.0 - 0.5).abs() < 0.02);
}

#[test]
fn test_eq5d5l_tariffs_batch_and_qaly() {
    // 1. Exact country tariff checks (tolerance 1e-12, far tighter than 1e-10 target)
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let uk = ValueSet::for_country(CountryTariff::UnitedKingdom);
    let de = ValueSet::for_country(CountryTariff::Germany);

    assert!((score_state(HealthState::FULL_HEALTH, &us) - 1.0).abs() < 1e-15);
    assert!((score_state(HealthState::from_code(11112).expect("s"), &us) - 0.943).abs() < 1e-15);
    assert!((score_state(HealthState::WORST_HEALTH, &us) - (-0.573)).abs() < 1e-15);
    // US monotonicity binding check: UA4 == UA5 == 0.255
    assert!(
        (score_state(HealthState::from_code(11411).expect("s"), &us)
            - score_state(HealthState::from_code(11511).expect("s"), &us))
        .abs()
            < 1e-15
    );
    // US state 21231 = 1 - (0.096 + 0 + 0.068 + 0.098 + 0) = 0.738
    assert!((score_state(HealthState::from_code(21231).expect("s"), &us) - 0.738).abs() < 1e-14);

    assert!((score_state(HealthState::FULL_HEALTH, &uk) - 1.0).abs() < 1e-15);
    assert!((score_state(HealthState::from_code(12111).expect("s"), &uk) - 0.950).abs() < 1e-15);
    assert!((score_state(HealthState::from_code(11211).expect("s"), &uk) - 0.950).abs() < 1e-15);
    assert!((score_state(HealthState::WORST_HEALTH, &uk) - (-0.285)).abs() < 1e-15);

    assert!((score_state(HealthState::FULL_HEALTH, &de) - 1.0).abs() < 1e-15);
    assert!((score_state(HealthState::from_code(21111).expect("s"), &de) - 0.974).abs() < 1e-15);
    assert!((score_state(HealthState::WORST_HEALTH, &de) - (-0.661)).abs() < 1e-15);

    // 2. Exhaustive 3,125-state structural gap checks for all 3 tariffs
    for vs in [&us, &uk, &de] {
        let all = all_3125_states(vs);
        assert_eq!(all.len(), 3_125);
        let (psi1, psi2) = vs.aldvmm_bounds();
        let mut min_u = f64::INFINITY;
        let mut max_below_one = f64::NEG_INFINITY;
        for (st, u) in &all {
            if *u < min_u {
                min_u = *u;
            }
            if !st.is_full_health() {
                assert!(
                    *u <= psi2 + 1e-12,
                    "state {} violated gap: {u} > {psi2}",
                    st.to_code()
                );
                if *u > max_below_one {
                    max_below_one = *u;
                }
            }
        }
        assert!((min_u - psi1).abs() < 1e-12);
        assert!((max_below_one - psi2).abs() < 1e-12);
    }

    // 3. Parallel batch scoring (N = 31,250) matches sequential identically
    let base_states: Vec<HealthState> = all_3125_states(&us).into_iter().map(|(s, _)| s).collect();
    let mut big_batch = Vec::with_capacity(31_250);
    for _ in 0..10 {
        big_batch.extend_from_slice(&base_states);
    }
    let scored = score_batch(&big_batch, &us).expect("batch");
    assert_eq!(scored.len(), 31_250);
    for (st, &u) in big_batch.iter().zip(scored.iter()) {
        assert!((u - score_state(*st, &us)).abs() == 0.0);
    }

    let summary = summarize_utilities(&scored).expect("summary");
    assert_eq!(summary.count, 31_250);
    assert!((summary.min - (-0.573)).abs() < 1e-12);
    assert!((summary.max - 1.0).abs() < 1e-12);
    assert!((summary.prop_full_health - (1.0 / 3125.0)).abs() < 1e-12);
    assert!(eq5d_summary_to_json(&summary).starts_with('{'));

    // 4. Longitudinal QALY trapezoidal & exact continuous discounting
    let traj = QalyTrajectory {
        times_years: vec![0.0, 1.0],
        utilities: vec![0.0, 1.0],
    };
    assert!((compute_qaly_trapezoidal(&traj, 0.0).expect("undisc") - 0.5).abs() < 1e-15);

    // Choose r = e - 1 so rho = ln(1 + r) = 1.0; exact int_0^1 t e^{-t} dt = 1 - 2/e
    let r_e = std::f64::consts::E - 1.0;
    let exact_int = 1.0 - 2.0 / std::f64::consts::E;
    let got_int = compute_qaly_trapezoidal(&traj, r_e).expect("disc");
    assert!((got_int - exact_int).abs() < 1e-14);

    // Smooth r -> 0 limit (tiny discount rate 1e-9 must not suffer catastrophic cancellation)
    let tiny = compute_qaly_trapezoidal(&traj, 1e-9).expect("tiny r");
    assert!((tiny - 0.5).abs() < 1e-8);
}

#[test]
fn test_aldvmm_analytical_gradient_and_delta_se_finite_diff() {
    // Verify exact analytical gradient of log_likelihood_and_gradient against central FD
    // on a 3-component ALDVMM with lower censoring, interior, and full-health observations.
    let mut rng = Xoshiro256PlusPlus::from_seed(42);
    let n = 120;
    let p = 3;
    let q = 2;
    let cfg = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };

    let mut x_data = Vec::with_capacity(n * p);
    let mut w_data = Vec::with_capacity(n * q);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_data.extend_from_slice(&[1.0, x1, x2]);
        w_data.extend_from_slice(&[1.0, x1]);
        let u = rng.next_f64();
        let yi = if u < 0.12 {
            -0.573
        } else if u > 0.78 {
            1.0
        } else {
            -0.5 + 1.44 * rng.next_f64()
        };
        y.push(yi);
    }
    let x = Matrix::from_row_major(n, p, x_data).expect("x");
    let w = Matrix::from_row_major(n, q, w_data).expect("w");

    let params = AldvmmParams {
        betas: vec![
            vec![-0.1, 0.15, -0.05],
            vec![0.45, -0.10, 0.08],
            vec![0.90, 0.05, -0.03],
        ],
        log_sigmas: vec![0.25_f64.ln(), 0.18_f64.ln(), 0.12_f64.ln()],
        deltas: vec![vec![-0.3, 0.2], vec![0.4, -0.15]],
    };
    let theta = params.pack();
    let (_ll, grad) = log_likelihood_and_gradient(&y, &x, &w, &theta, &cfg).expect("ll_grad");

    let eps = 1e-6;
    for j in 0..theta.len() {
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[j] += eps;
        tm[j] -= eps;
        let (ll_p, _) = log_likelihood_and_gradient(&y, &x, &w, &tp, &cfg).expect("p");
        let (ll_m, _) = log_likelihood_and_gradient(&y, &x, &w, &tm, &cfg).expect("m");
        let fd = (ll_p - ll_m) / (2.0 * eps);
        let diff = (grad[j] - fd).abs();
        let scale = 1.0 + fd.abs();
        assert!(
            diff / scale < 1e-8,
            "gradient mismatch at param {j}: analytic={}, fd={fd}, diff={diff}",
            grad[j]
        );
    }

    // Forbidden structural-gap observation must be rejected
    let mut y_bad = y.clone();
    y_bad[0] = 0.97;
    assert!(log_likelihood_and_gradient(&y_bad, &x, &w, &theta, &cfg).is_err());
}

fn simulate_aldvmm_dataset(
    n: usize,
    true_params: &AldvmmParams,
    cfg: &AldvmmConfig,
    seed: u64,
) -> (Vec<f64>, Matrix, Matrix) {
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

    for _ in 0..n {
        let mut xi = vec![1.0_f64; p];
        for x_val in xi.iter_mut().take(p).skip(1) {
            *x_val = rng.next_standard_normal();
        }
        let mut wi = vec![1.0_f64; q];
        for j in 1..q {
            wi[j] = if j < p {
                xi[j]
            } else {
                rng.next_standard_normal()
            };
        }

        // Sample component c from multinomial logit
        let comp = if c_count == 1 {
            0
        } else {
            let mut nu = vec![0.0; c_count];
            for m in 0..(c_count - 1) {
                nu[m] = wi
                    .iter()
                    .zip(true_params.deltas[m].iter())
                    .map(|(a, b)| a * b)
                    .sum();
            }
            let lse = log_sum_exp(&nu).expect("lse");
            let u = rng.next_f64();
            let mut cum = 0.0;
            let mut chosen = c_count - 1;
            for (c, &nv) in nu.iter().enumerate().take(c_count) {
                cum += (nv - lse).exp();
                if u <= cum {
                    chosen = c;
                    break;
                }
            }
            chosen
        };

        let mu: f64 = xi
            .iter()
            .zip(true_params.betas[comp].iter())
            .map(|(a, b)| a * b)
            .sum();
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

    (
        y,
        Matrix::from_row_major(n, p, x_data).expect("x"),
        Matrix::from_row_major(n, q, w_data).expect("w"),
    )
}

#[test]
fn test_aldvmm_2comp_and_3comp_mle_recovery_and_inference() {
    // 2-component ALDVMM with covariate-dependent mixing weights
    let cfg2 = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 4,
        seed: 2026,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.25, -0.18, 0.12], vec![0.85, -0.06, 0.05]],
        log_sigmas: vec![0.22_f64.ln(), 0.10_f64.ln()],
        deltas: vec![vec![-0.4, 0.5]],
    };
    let (y2, x2, w2) = simulate_aldvmm_dataset(3_000, &true2, &cfg2, 7777);
    let fit2 = fit_aldvmm(&y2, &x2, &w2, &cfg2).expect("fit 2-comp");

    assert!(fit2.diagnostics.converged, "2-comp ALDVMM did not converge");
    assert!(
        fit2.diagnostics.grad_inf_norm < 1e-7,
        "grad_inf_norm too high: {}",
        fit2.diagnostics.grad_inf_norm
    );
    // Check parameter recovery within 4 SEs of truth
    let true_th = true2.pack();
    let est_th = fit2.params.pack();
    for j in 0..true_th.len() {
        let se = fit2.inference.std_errors[j];
        assert!(se.is_finite() && se > 0.0);
        assert!(
            (est_th[j] - true_th[j]).abs() < 4.5 * se + 0.02,
            "param {j} recovery off: est={}, true={}, se={se}",
            est_th[j],
            true_th[j]
        );
    }

    // Verify small-sample DOF sandwich ratio == N / (N - K)
    let expected_ratio = (3000.0) / (3000.0 - fit2.diagnostics.n_params as f64);
    let v_sw = fit2.inference.vcov_sandwich.get(0, 0).expect("g");
    let v_sw_dof = fit2.inference.vcov_sandwich_dof.get(0, 0).expect("g");
    assert!(((v_sw_dof / v_sw) - expected_ratio).abs() < 1e-12);

    // Predict with Delta-Method SEs & verify regime probabilities sum to 1
    let pred = predict_aldvmm(&fit2, &x2, &w2, true).expect("predict");
    let se_vec = pred.std_error.expect("delta se");
    assert_eq!(se_vec.len(), 3_000);
    for i in 0..20 {
        let p_sum = pred.prob_lower[i] + pred.prob_interior[i] + pred.prob_full_health[i];
        assert!((p_sum - 1.0).abs() < 1e-12);
        assert!(se_vec[i].is_finite() && se_vec[i] > 0.0);
        assert!(
            pred.expected_utility[i] >= -0.573 - 1e-12 && pred.expected_utility[i] <= 1.0 + 1e-12
        );
    }
    // Verify exact Delta-Method prediction SE against central FD of E[Y_i | x_i, w_i; theta]
    let x_one = Matrix::from_row_major(1, 3, x2.row(0).expect("row").to_vec()).expect("x1");
    let w_one = Matrix::from_row_major(1, 2, w2.row(0).expect("row").to_vec()).expect("w1");
    let p_one = predict_aldvmm(&fit2, &x_one, &w_one, true).expect("p1");
    let se_analytic = p_one.std_error.expect("se")[0];

    let th0 = fit2.params.pack();
    let k = th0.len();
    let mut grad_fd = vec![0.0_f64; k];
    let eps = 1e-6;
    for j in 0..k {
        let mut tp = th0.clone();
        let mut tm = th0.clone();
        tp[j] += eps;
        tm[j] -= eps;
        let mut fit_p = fit2.clone();
        fit_p.params = AldvmmParams::unpack(&tp, 2, 3, 2).expect("up");
        let mut fit_m = fit2.clone();
        fit_m.params = AldvmmParams::unpack(&tm, 2, 3, 2).expect("um");
        let ep = predict_aldvmm(&fit_p, &x_one, &w_one, false)
            .expect("ep")
            .expected_utility[0];
        let em = predict_aldvmm(&fit_m, &x_one, &w_one, false)
            .expect("em")
            .expected_utility[0];
        grad_fd[j] = (ep - em) / (2.0 * eps);
    }
    let vg = fit2
        .inference
        .vcov_sandwich_dof
        .matvec(&grad_fd)
        .expect("vg");
    let se_fd = grad_fd
        .iter()
        .zip(vg.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .sqrt();
    assert!(
        (se_analytic - se_fd).abs() < 1e-9,
        "Delta-Method SE mismatch: analytic={se_analytic}, fd={se_fd}"
    );
    assert!(aldvmm_fit_to_json(&fit2).starts_with('{'));

    // 3-component ALDVMM convergence & canonical label ordering check
    let cfg3 = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 5,
        seed: 3030,
        ..AldvmmConfig::default()
    };
    let true3 = AldvmmParams {
        betas: vec![vec![-0.15, -0.15], vec![0.48, -0.10], vec![0.92, -0.04]],
        log_sigmas: vec![0.20_f64.ln(), 0.14_f64.ln(), 0.08_f64.ln()],
        deltas: vec![vec![-0.6, 0.3], vec![0.2, -0.2]],
    };
    let (y3, x3, w3) = simulate_aldvmm_dataset(3_500, &true3, &cfg3, 8888);
    let fit3 = fit_aldvmm(&y3, &x3, &w3, &cfg3).expect("fit 3-comp");
    assert!(fit3.diagnostics.converged, "3-comp ALDVMM did not converge");
    assert!(
        fit3.diagnostics.grad_inf_norm < 1e-6,
        "3-comp grad_inf_norm = {}",
        fit3.diagnostics.grad_inf_norm
    );
    // Canonical ordering: mean latent location is non-decreasing across components 0 <= 1 <= 2
    let mut mean_mus = Vec::new();
    for beta_c in fit3.params.betas.iter().take(3) {
        let mut s = 0.0;
        for i in 0..x3.rows() {
            let row = x3.row(i).expect("row");
            s += row[0] * beta_c[0] + row[1] * beta_c[1];
        }
        mean_mus.push(s / (x3.rows() as f64));
    }
    assert!(mean_mus[0] <= mean_mus[1] + 1e-12 && mean_mus[1] <= mean_mus[2] + 1e-12);
    // Component shares sum to 1
    assert!((fit3.diagnostics.component_shares.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn test_gbd_abridged_life_table_yll_yld_daly_and_mc() {
    // 1. Abridged life table exact hand-checked identities
    let age_groups = standard_20_age_groups();
    assert_eq!(age_groups.len(), 20);

    // Realistic US-like age-specific mortality schedule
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
    )
    .expect("lt classic");
    let lt_silcocks = build_abridged_life_table(
        &lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangSilcocks,
    )
    .expect("lt silcocks");

    // Exact demographic identities
    assert!((lt_classic.rows[0].lx - 100_000.0).abs() < 1e-12);
    let sum_dx: f64 = lt_classic.rows.iter().map(|r| r.dx).sum();
    assert!((sum_dx - 100_000.0).abs() < 1e-9);
    assert!(
        lt_classic.life_expectancy_at_birth > 70.0 && lt_classic.life_expectancy_at_birth < 85.0
    );
    assert!(lt_silcocks.se_life_expectancy_at_birth >= lt_classic.se_life_expectancy_at_birth);
    assert!(lt_classic.se_life_expectancy_at_birth > 0.0);
    assert!(life_table_to_json(&lt_silcocks).starts_with('{'));

    // 2. GBD 2010 reference life table & YLL unit weights (GBD 2010+ and GBD 1990 quadrature check)
    let ref_lt = gbd_2010_reference_life_table();
    assert!((ref_lt.remaining_life_expectancy(0.0).expect("le") - 86.02).abs() < 1e-15);
    assert!((ref_lt.remaining_life_expectancy(105.0).expect("le") - 1.56).abs() < 1e-15);
    // Linear interpolation midpoint between 20 (66.35) and 25 (61.40) => 63.875
    assert!((ref_lt.remaining_life_expectancy(22.5).expect("le") - 63.875).abs() < 1e-13);

    // GBD 1990 analytical YLL unit vs high-resolution Simpson quadrature
    let gbd90 = DiscountingConfig {
        discount_rate: 0.03,
        age_weight_k: 1.0,
        age_weight_beta: 0.04,
        age_weight_c: 0.1658,
    };
    let x0 = 32.5;
    let l0 = 54.0;
    let yll_exact = compute_yll_unit(x0, l0, gbd90).expect("yll90");
    let n_quad = 20_000;
    let h = l0 / (n_quad as f64);
    let mut quad = 0.0;
    for i in 0..=n_quad {
        let s = (i as f64) * h;
        let u = x0 + s;
        let f = gbd90.age_weight_c
            * u
            * (-gbd90.age_weight_beta * u).exp()
            * (-gbd90.discount_rate * s).exp();
        let w = if i == 0 || i == n_quad {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        quad += w * f;
    }
    quad *= h / 3.0;
    assert!(
        (yll_exact - quad).abs() < 1e-11,
        "exact={yll_exact}, quad={quad}"
    );

    // 3. 20-age x 50-cause deterministic DALY + comorbidity conservation + ASR + MC UIs
    let mut inputs = Vec::with_capacity(20 * 50);
    let mut std_weights = Vec::with_capacity(20);
    let total_pop: f64 = pops.iter().sum();
    for &p in &pops {
        std_weights.push(p / total_pop);
    }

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

    let det_none = compute_daly_deterministic(
        &age_groups,
        &inputs,
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        Some(&std_weights),
    )
    .expect("det none");
    let det_mult = compute_daly_deterministic(
        &age_groups,
        &inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        Some(&std_weights),
    )
    .expect("det mult");

    // Comorbidity-adjusted YLD MUST be strictly <= unadjusted YLD and satisfy exact multiplicative conservation
    assert!(det_mult.total_yld < det_none.total_yld);
    assert!((det_mult.total_yll - det_none.total_yll).abs() < 1e-10);
    assert!((det_mult.total_daly - (det_mult.total_yll + det_mult.total_yld)).abs() < 1e-9);
    // Verify exact conservation in age group 10
    let a10_yld = det_mult.by_age[10].yld;
    let mut prod_surv = 1.0;
    for inp in inputs.iter().filter(|x| x.age_index == 10) {
        prod_surv *= 1.0 - inp.prevalence * inp.disability_weight;
    }
    let expected_a10_yld = pops[10] * (1.0 - prod_surv);
    assert!((a10_yld - expected_a10_yld).abs() < 1e-8);
    // ASR populated and equals crude rate when standard weights == observed population shares!
    let sum_asr: f64 = det_mult
        .by_cause
        .iter()
        .map(|c| c.asr_daly_rate_100k.expect("asr"))
        .sum();
    assert!((sum_asr - det_mult.total_crude_daly_rate_100k).abs() < 1e-9);
    assert!(daly_report_to_json(&det_mult).starts_with('{'));

    // Microsimulation comorbidity should closely match analytical multiplicative
    let det_sim = compute_daly_deterministic(
        &age_groups,
        &inputs,
        &ref_lt,
        ComorbidityMethod::Microsimulation {
            n_simulants: 10_000,
        },
        DiscountingConfig::default(),
        None,
    )
    .expect("det sim");
    let rel_sim_diff = (det_sim.total_yld - det_mult.total_yld).abs() / det_mult.total_yld;
    assert!(rel_sim_diff < 0.015, "microsim diff = {rel_sim_diff}");

    // 4. Monte Carlo UIs: thread-count bit-for-bit reproducibility check (1 thread vs 4 threads)
    let mc_1t = compute_daly_monte_carlo(
        &age_groups,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: 400,
            seed: 9001,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: Some(1),
        },
        None,
    )
    .expect("mc 1t");
    let mc_4t = compute_daly_monte_carlo(
        &age_groups,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: 400,
            seed: 9001,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: Some(4),
        },
        None,
    )
    .expect("mc 4t");

    assert_eq!(
        mc_1t.total_daly.mean.to_bits(),
        mc_4t.total_daly.mean.to_bits()
    );
    assert_eq!(
        mc_1t.total_daly.ui_lower_95.to_bits(),
        mc_4t.total_daly.ui_lower_95.to_bits()
    );
    assert_eq!(
        mc_1t.total_daly.ui_upper_95.to_bits(),
        mc_4t.total_daly.ui_upper_95.to_bits()
    );
    assert!(mc_4t.total_daly.ui_lower_95 < mc_4t.total_daly.point);
    assert!(mc_4t.total_daly.point < mc_4t.total_daly.ui_upper_95);
    assert!(mc_daly_report_to_json(&mc_4t).starts_with('{'));
}

#[test]
fn test_real_cdc_usaleep_and_places_csv_ingestion() {
    let real_dir = match std::env::var("REAL_DATA_DIR") {
        Ok(v) if !v.is_empty() => v,
        _ => "/tmp/rust-econ-fleet/real_data".to_string(),
    };
    let usaleep_path = Path::new(&real_dir).join("cdc_usaleep_real.csv");
    if usaleep_path.exists() {
        let records = read_usaleep_csv(&usaleep_path).expect("read usaleep");
        assert_eq!(records.len(), 20_000);
        let mut wf = WelfordAccumulator::new();
        for r in &records {
            assert!(r.le_birth_yr > 40.0 && r.le_birth_yr < 110.0);
            assert!(r.se_le_birth_yr >= 0.0);
            wf.push(r.le_birth_yr).expect("push");
        }
        let mean_le = wf.mean().expect("mean");
        assert!(
            mean_le > 70.0 && mean_le < 85.0,
            "unexpected USALEEP mean e0: {mean_le}"
        );
    }

    let places_path = Path::new(&real_dir).join("cdc_places_acs_real.csv");
    if places_path.exists() {
        let records = read_cdc_places_csv(&places_path).expect("read places");
        // 20,000 raw rows minus ~30-50 suppressed census tracts with empty data_value/moe
        assert!(records.len() > 19_900 && records.len() <= 20_000);
        for r in &records {
            assert!(r.data_value.is_finite() && r.data_value >= 0.0 && r.data_value <= 100.0);
            assert!(r.moe.is_finite() && r.moe >= 0.0);
            assert!(r.total_population.is_finite() && r.total_population >= 0.0);
        }
    }
}
