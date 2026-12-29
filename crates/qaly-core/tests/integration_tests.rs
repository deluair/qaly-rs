//! Comprehensive integration, analytical parity, finite-difference, Monte Carlo,
//! invariance, and robustness test suite for `qaly-core`.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use qaly_core::aldvmm::{
    fit_aldvmm, log_likelihood_and_gradient, predict_aldvmm, AldvmmConfig, AldvmmParams,
};
use qaly_core::eq5d::{
    all_3125_states, compute_qaly_trapezoidal, score_batch, score_batch_with_threads, score_state,
    summarize_utilities, CountryTariff, HealthState, QalyTrajectory, ValueSet,
};
use qaly_core::gbd::{
    build_abridged_life_table, compute_daly_deterministic, compute_daly_monte_carlo,
    compute_yll_unit, gbd_2010_reference_life_table, standard_20_age_groups, CauseAgeInput,
    ComorbidityMethod, DiscountingConfig, LifeTableInputRow, LifeTableVarianceMethod,
    MonteCarloConfig, ReferenceLifeTable,
};
use qaly_core::io::{
    read_cdc_places_csv, read_csv_file, read_usaleep_csv, split_csv_line, CsvStreamReader,
};
use qaly_core::linalg::{
    chi2_sf, erfc, erfcx, f_sf, inv_mills_lower, inv_mills_upper, ln_gamma, log_norm_cdf,
    log_norm_sf, log_sum_exp, norm_cdf, norm_inv_cdf, norm_sf, quantile_type7_sorted,
    student_t_two_sided_p, Matrix, NeumaierSum, WelfordAccumulator,
};
use qaly_core::rng::Xoshiro256PlusPlus;
use qaly_core::{AgeGroup, QalyError};

fn simulate_aldvmm_dgp(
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
        for v in xi.iter_mut().take(p).skip(1) {
            *v = rng.next_standard_normal();
        }
        let mut wi = vec![1.0_f64; q];
        for j in 1..q {
            wi[j] = if j < p {
                xi[j]
            } else {
                rng.next_standard_normal()
            };
        }

        let comp = if c_count == 1 {
            0
        } else {
            let mut nu = vec![0.0_f64; c_count];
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
            for (c, &nv) in nu.iter().enumerate() {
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

fn synthetic_gbd_inputs() -> (Vec<AgeGroup>, Vec<CauseAgeInput>, Vec<f64>) {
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
    let mut inputs = Vec::with_capacity(20 * 10);
    for (a, ag) in age_groups.iter().enumerate() {
        for c in 0..10 {
            let deaths = (0.04 * pops[a] * mort_rates[a]) * (1.0 + (c % 5) as f64 * 0.1);
            let prev = (0.003 + 0.0008 * (a as f64) + 0.0004 * (c as f64)).min(0.25);
            let dw = 0.04 + 0.015 * (c as f64);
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
    (age_groups, inputs, pops.to_vec())
}

// ============================================================================
// A. Exact Closed-Form Analytical Solutions (<= 1e-10)
// ============================================================================

#[test]
fn test_exact_eq5d5l_us_pickard_2019_states() {
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    assert!((score_state(HealthState::FULL_HEALTH, &us) - 1.0).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(11112).expect("s"), &us) - 0.943).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(21231).expect("s"), &us) - 0.738).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(33333).expect("s"), &us) - 0.449).abs() < 1e-14);
    assert!((score_state(HealthState::WORST_HEALTH, &us) - (-0.573)).abs() < 1e-14);
    // Monotonicity constraint binds on UA4 == UA5 == 0.255
    assert!(
        (score_state(HealthState::from_code(11411).expect("s"), &us)
            - score_state(HealthState::from_code(11511).expect("s"), &us))
        .abs()
            < 1e-15
    );
    let all = all_3125_states(&us);
    assert_eq!(all.len(), 3_125);
    let (psi1, psi2) = us.aldvmm_bounds();
    assert!((psi1 - (-0.573)).abs() < 1e-14);
    assert!((psi2 - 0.943).abs() < 1e-14);
    for (st, u) in all {
        if !st.is_full_health() {
            assert!(u <= psi2 + 1e-12 && u >= psi1 - 1e-12);
        }
    }
}

#[test]
fn test_exact_eq5d5l_uk_devlin_2018_states() {
    let uk = ValueSet::for_country(CountryTariff::UnitedKingdom);
    assert!((score_state(HealthState::FULL_HEALTH, &uk) - 1.0).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(12111).expect("s"), &uk) - 0.950).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(11211).expect("s"), &uk) - 0.950).abs() < 1e-14);
    // 21231 = 1 - (0.058 + 0 + 0.050 + 0.084 + 0) = 0.808
    assert!((score_state(HealthState::from_code(21231).expect("s"), &uk) - 0.808).abs() < 1e-14);
    assert!((score_state(HealthState::WORST_HEALTH, &uk) - (-0.285)).abs() < 1e-14);
    let (psi1, psi2) = uk.aldvmm_bounds();
    assert!((psi1 - (-0.285)).abs() < 1e-14);
    assert!((psi2 - 0.950).abs() < 1e-14);
}

#[test]
fn test_exact_eq5d5l_germany_ludwig_2018_states() {
    let de = ValueSet::for_country(CountryTariff::Germany);
    assert!((score_state(HealthState::FULL_HEALTH, &de) - 1.0).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(21111).expect("s"), &de) - 0.974).abs() < 1e-14);
    // 34251 = 1 - (0.042 + 0.169 + 0.036 + 0.612 + 0.0) = 0.141
    assert!((score_state(HealthState::from_code(34251).expect("s"), &de) - 0.141).abs() < 1e-14);
    assert!((score_state(HealthState::WORST_HEALTH, &de) - (-0.661)).abs() < 1e-14);
    let (psi1, psi2) = de.aldvmm_bounds();
    assert!((psi1 - (-0.661)).abs() < 1e-14);
    assert!((psi2 - 0.974).abs() < 1e-14);
}

#[test]
fn test_exact_custom_tariff_and_qaly_trapezoidal_integrals() {
    let dec = [
        [0.0, 0.05, 0.10, 0.20, 0.30],
        [0.0, 0.04, 0.09, 0.18, 0.25],
        [0.0, 0.06, 0.12, 0.22, 0.28],
        [0.0, 0.07, 0.14, 0.26, 0.35],
        [0.0, 0.03, 0.08, 0.16, 0.24],
    ];
    let custom = ValueSet::custom("Test".to_string(), "TestRef".to_string(), 0.02, dec)
        .expect("custom tariff");
    // Worst = 1 - (0.02 + 0.30 + 0.25 + 0.28 + 0.35 + 0.24) = -0.44
    assert!((custom.min_value - (-0.44)).abs() < 1e-14);
    // Next best = 1 - 0.02 - 0.03 = 0.95
    assert!((custom.next_best_value - 0.95).abs() < 1e-14);
    assert!((score_state(HealthState::FULL_HEALTH, &custom) - 1.0).abs() < 1e-14);
    assert!((score_state(HealthState::from_code(11112).expect("s"), &custom) - 0.95).abs() < 1e-14);

    // Constant utility u(t) = 0.8 on [0, 3] with discount rate r = 0.05
    let traj_const = QalyTrajectory {
        times_years: vec![0.0, 1.5, 3.0],
        utilities: vec![0.8, 0.8, 0.8],
    };
    let q_undisc = compute_qaly_trapezoidal(&traj_const, 0.0).expect("undisc");
    assert!((q_undisc - 2.4).abs() < 1e-14);
    let r = 0.05_f64;
    let rho = r.ln_1p();
    let exact_const_disc = 0.8 * (1.0 - (-3.0 * rho).exp()) / rho;
    let q_disc = compute_qaly_trapezoidal(&traj_const, r).expect("disc");
    assert!((q_disc - exact_const_disc).abs() < 1e-13);

    // Linear ramp u(t) = 0.2 + 0.3*t on [1, 3] with r = e - 1 (rho = 1.0)
    // Exact integral int_1^3 (0.2 + 0.3 t) e^{-t} dt = [-(0.2 + 0.3 + 0.3 t) e^{-t}]_1^3
    let traj_lin = QalyTrajectory {
        times_years: vec![1.0, 3.0],
        utilities: vec![0.5, 1.1],
    };
    let exact_lin = 0.8 * (-1.0_f64).exp() - 1.4 * (-3.0_f64).exp();
    let got_lin = compute_qaly_trapezoidal(&traj_lin, std::f64::consts::E - 1.0).expect("lin");
    assert!((got_lin - exact_lin).abs() < 1e-13);
}

#[test]
fn test_exact_1comp_uncensored_aldvmm_matches_closed_form_ols() {
    // When C=1 and no observations hit lower or upper bounds, ALDVMM MLE reduces identically
    // to Gaussian linear regression MLE: beta_hat = (X^T X)^{-1} X^T y, sigma_hat = sqrt(RSS/N).
    let mut rng = Xoshiro256PlusPlus::from_seed(1111);
    let n = 300;
    let mut x_data = Vec::with_capacity(n * 3);
    let mut w_data = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        let yi = 0.4 + 0.15 * x1 - 0.10 * x2 + 0.25 * rng.next_standard_normal();
        x_data.extend_from_slice(&[1.0, x1, x2]);
        w_data.push(1.0);
        y.push(yi);
    }
    let x = Matrix::from_row_major(n, 3, x_data).expect("x");
    let w = Matrix::from_row_major(n, 1, w_data).expect("w");

    // Closed-form normal equations (X^T X) beta = X^T y
    let xt = x.transpose().expect("xt");
    let xtx = xt.matmul(&x).expect("xtx");
    let xty = xt.matvec(&y).expect("xty");
    let beta_ols = xtx.solve_lu(&xty).expect("ols");
    let yhat_ols = x.matvec(&beta_ols).expect("yhat");
    let rss: f64 = y
        .iter()
        .zip(yhat_ols.iter())
        .map(|(&yi, &yh)| (yi - yh) * (yi - yh))
        .sum();
    let sigma_mle = (rss / (n as f64)).sqrt();
    let ll_exact =
        -0.5 * (n as f64) * (1.0 + (2.0 * std::f64::consts::PI * sigma_mle * sigma_mle).ln());

    let cfg = AldvmmConfig {
        n_components: 1,
        lower_limit: None,
        upper_gap_limit: 100.0,
        full_health_value: 100.0,
        n_restarts: 2,
        grad_tol: 1e-11,
        ..AldvmmConfig::default()
    };
    let fit = fit_aldvmm(&y, &x, &w, &cfg).expect("1-comp uncensored fit");
    assert!(fit.diagnostics.converged);
    assert!((fit.diagnostics.log_likelihood - ll_exact).abs() < 1e-10);
    for j in 0..3 {
        assert!((fit.params.betas[0][j] - beta_ols[j]).abs() < 1e-10);
    }
    assert!((fit.params.log_sigmas[0].exp() - sigma_mle).abs() < 1e-10);
}

#[test]
fn test_exact_chiang_abridged_life_table_closed_form() {
    let inputs = vec![
        LifeTableInputRow {
            age_group: AgeGroup {
                index: 0,
                label: "0-4".to_string(),
                age_start: 0.0,
                width: Some(5.0),
                default_ax: 2.5,
            },
            population: 10_000.0,
            deaths: 100.0, // m0 = 0.01
            custom_ax: Some(2.5),
        },
        LifeTableInputRow {
            age_group: AgeGroup {
                index: 1,
                label: "5-9".to_string(),
                age_start: 5.0,
                width: Some(5.0),
                default_ax: 2.5,
            },
            population: 10_000.0,
            deaths: 200.0, // m1 = 0.02
            custom_ax: Some(2.5),
        },
        LifeTableInputRow {
            age_group: AgeGroup {
                index: 2,
                label: "10+".to_string(),
                age_start: 10.0,
                width: None,
                default_ax: 10.0, // m2 = 0.1 -> e2 = 1/0.1 = 10.0
            },
            population: 5_000.0,
            deaths: 500.0,
            custom_ax: None,
        },
    ];
    let lt_c =
        build_abridged_life_table(&inputs, 100_000.0, LifeTableVarianceMethod::ChiangClassic)
            .expect("classic");
    let lt_s =
        build_abridged_life_table(&inputs, 100_000.0, LifeTableVarianceMethod::ChiangSilcocks)
            .expect("silcocks");

    // Hand-checked closed form:
    let q0 = (5.0 * 0.01) / (1.0 + 2.5 * 0.01);
    let q1 = (5.0 * 0.02) / (1.0 + 2.5 * 0.02);
    let l0 = 100_000.0;
    let d0 = l0 * q0;
    let l1 = l0 - d0;
    let d1 = l1 * q1;
    let l2 = l1 - d1;
    let big_l0 = 5.0 * l1 + 2.5 * d0;
    let big_l1 = 5.0 * l2 + 2.5 * d1;
    let big_l2 = l2 * 10.0;
    let t0 = big_l0 + big_l1 + big_l2;
    let e0 = t0 / l0;
    let e1 = (big_l1 + big_l2) / l1;
    let e2 = 10.0;

    let vq0 = q0 * q0 * (1.0 - q0) / 100.0;
    let vq1 = q1 * q1 * (1.0 - q1) / 200.0;
    let w0 = 2.5 + e1;
    let w1 = 2.5 + e2;
    let var_e0_classic = (l0 * l0 * w0 * w0 * vq0 + l1 * l1 * w1 * w1 * vq1) / (l0 * l0);
    let var_e2_silcocks = 1.0 / (500.0 * 0.1 * 0.1);
    let var_e0_silcocks = var_e0_classic + (l2 * l2 * var_e2_silcocks) / (l0 * l0);

    assert!((lt_c.rows[0].qx - q0).abs() < 1e-13);
    assert!((lt_c.rows[1].qx - q1).abs() < 1e-13);
    assert!((lt_c.rows[2].qx - 1.0).abs() < 1e-15);
    assert!((lt_c.life_expectancy_at_birth - e0).abs() < 1e-12);
    assert!((lt_c.se_life_expectancy_at_birth - var_e0_classic.sqrt()).abs() < 1e-12);
    assert!((lt_s.se_life_expectancy_at_birth - var_e0_silcocks.sqrt()).abs() < 1e-12);
}

#[test]
fn test_exact_gbd2010_reference_lt_and_yll_integrals() {
    let ref_lt = gbd_2010_reference_life_table();
    assert!((ref_lt.remaining_life_expectancy(-5.0).expect("clamp lo") - 86.02).abs() < 1e-14);
    assert!((ref_lt.remaining_life_expectancy(0.0).expect("0") - 86.02).abs() < 1e-14);
    assert!((ref_lt.remaining_life_expectancy(22.5).expect("22.5") - 63.875).abs() < 1e-13);
    assert!((ref_lt.remaining_life_expectancy(85.0).expect("85") - 7.61).abs() < 1e-14);
    assert!((ref_lt.remaining_life_expectancy(120.0).expect("clamp hi") - 1.56).abs() < 1e-14);

    // GBD 2010+: exact identity YLL(x, L) == L
    let yll_plain = compute_yll_unit(42.0, 44.64, DiscountingConfig::default()).expect("plain");
    assert!((yll_plain - 44.64).abs() < 1e-14);

    // Discounted without age weighting (K=0, r=0.03): exact (1 - exp(-r*L)) / r
    let disc_only = DiscountingConfig {
        discount_rate: 0.03,
        age_weight_k: 0.0,
        ..DiscountingConfig::default()
    };
    let l0 = 40.0_f64;
    let exact_disc = (1.0 - (-0.03 * l0).exp()) / 0.03;
    let got_disc = compute_yll_unit(45.0, l0, disc_only).expect("disc_only");
    assert!((got_disc - exact_disc).abs() < 1e-12);

    // Full GBD 1990 (K=1, r=0.03) vs 20,000-panel Simpson quadrature
    let gbd90 = DiscountingConfig {
        discount_rate: 0.03,
        age_weight_k: 1.0,
        age_weight_beta: 0.04,
        age_weight_c: 0.1658,
    };
    let x0 = 28.0;
    let len = 58.0;
    let yll90 = compute_yll_unit(x0, len, gbd90).expect("gbd90");
    let n_quad = 20_000;
    let h = len / (n_quad as f64);
    let mut quad = 0.0;
    for i in 0..=n_quad {
        let s = (i as f64) * h;
        let u = x0 + s;
        let f = gbd90.age_weight_c * u * (-gbd90.age_weight_beta * u).exp() * (-0.03 * s).exp();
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
    assert!((yll90 - quad).abs() < 1e-11);
}

#[test]
fn test_exact_daly_comorbidity_conservation_and_asr_identity() {
    let (age_groups, inputs, pops) = synthetic_gbd_inputs();
    let ref_lt = gbd_2010_reference_life_table();
    let total_pop: f64 = pops.iter().sum();
    let std_weights: Vec<f64> = pops.iter().map(|p| p / total_pop).collect();

    let rep_none = compute_daly_deterministic(
        &age_groups,
        &inputs,
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        Some(&std_weights),
    )
    .expect("none");
    let rep_mult = compute_daly_deterministic(
        &age_groups,
        &inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        Some(&std_weights),
    )
    .expect("mult");

    assert!((rep_mult.total_yll - rep_none.total_yll).abs() < 1e-11);
    assert!(rep_mult.total_yld < rep_none.total_yld);
    assert!((rep_mult.total_daly - (rep_mult.total_yll + rep_mult.total_yld)).abs() < 1e-10);

    // Exact multiplicative conservation per age group
    for (a, pop_a) in pops.iter().enumerate() {
        let mut prod_surv = 1.0_f64;
        for cell in inputs.iter().filter(|c| c.age_index == a) {
            prod_surv *= 1.0 - cell.prevalence * cell.disability_weight;
        }
        let expected_yld_a = pop_a * (1.0 - prod_surv);
        assert!((rep_mult.by_age[a].yld - expected_yld_a).abs() < 1e-9);
    }

    // ASR equals crude rate when standard weights == observed population shares
    let sum_asr: f64 = rep_mult
        .by_cause
        .iter()
        .map(|c| c.asr_daly_rate_100k.expect("asr"))
        .sum();
    assert!((sum_asr - rep_mult.total_crude_daly_rate_100k).abs() < 1e-10);
}

#[test]
fn test_exact_linalg_decompositions_and_special_functions() {
    let a = Matrix::from_row_major(3, 3, vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0])
        .expect("spd");
    let x_true = [1.5, -2.0, 3.25];
    let b = a.matvec(&x_true).expect("b");
    let x_lu = a.solve_lu(&b).expect("lu");
    let x_ch = a.solve_cholesky(&b).expect("chol");
    for i in 0..3 {
        assert!((x_lu[i] - x_true[i]).abs() < 1e-13);
        assert!((x_ch[i] - x_true[i]).abs() < 1e-13);
    }

    let a_inv = a.invert_lu().expect("inv");
    let eye = a.matmul(&a_inv).expect("eye");
    for i in 0..3 {
        for j in 0..3 {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((eye.get(i, j).expect("g") - exp).abs() < 1e-13);
        }
    }

    let (q, r) = a.qr_householder().expect("qr");
    let qr = q.matmul(&r).expect("qr prod");
    let qtq = q.transpose().expect("qt").matmul(&q).expect("qtq");
    for i in 0..3 {
        for j in 0..3 {
            assert!((qr.get(i, j).expect("g") - a.get(i, j).expect("g")).abs() < 1e-12);
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((qtq.get(i, j).expect("g") - exp).abs() < 1e-13);
        }
    }

    let (evals, evecs) = a.symmetric_eigen_jacobi().expect("eigen");
    assert!((evals.iter().sum::<f64>() - 15.0).abs() < 1e-12);
    for (k, &lam) in evals.iter().enumerate() {
        let vk: Vec<f64> = (0..3).map(|row| evecs.get(row, k).expect("g")).collect();
        let av = a.matvec(&vk).expect("av");
        for row in 0..3 {
            assert!((av[row] - lam * vk[row]).abs() < 1e-12);
        }
    }

    // Neumaier, Welford, special functions
    let mut ns = NeumaierSum::new();
    ns.add(1e16);
    ns.add(2.5);
    ns.add(-1e16);
    assert!((ns.total() - 2.5).abs() < 1e-15);

    let mut wf = WelfordAccumulator::new();
    for x in [10.0, 20.0, 30.0, 40.0] {
        wf.push(x).expect("push");
    }
    assert!((wf.mean().expect("m") - 25.0).abs() < 1e-14);
    assert!((wf.sample_variance().expect("v") - (500.0 / 3.0)).abs() < 1e-12);

    assert!((erfc(0.0) - 1.0).abs() < 1e-15);
    assert!((erfcx(0.0) - 1.0).abs() < 1e-15);
    assert!((norm_cdf(0.0).expect("cdf") - 0.5).abs() < 1e-15);
    assert!((norm_sf(1.959_963_984_540_054).expect("sf") - 0.025).abs() < 1e-13);
    assert!((norm_inv_cdf(0.975).expect("inv") - 1.959_963_984_540_054).abs() < 1e-13);
    assert!((ln_gamma(6.0).expect("lg") - 120.0_f64.ln()).abs() < 1e-13);
    assert!((chi2_sf(3.841_458_820_694_124, 1.0).expect("chi2") - 0.05).abs() < 1e-12);
    assert!((student_t_two_sided_p(1.0, 1.0).expect("t") - 0.5).abs() < 1e-13);
    assert!((f_sf(1.0, 1.0, 1.0).expect("f") - 0.5).abs() < 1e-13);
    assert!(
        (quantile_type7_sorted(&[10.0, 20.0, 30.0, 40.0], 0.25).expect("q") - 17.5).abs() < 1e-15
    );
}

// ============================================================================
// B. Finite-Difference Verification of Analytical Gradients / Jacobians / Hessians
// ============================================================================

fn assert_gradient_matches_fd(
    y: &[f64],
    x: &Matrix,
    w: &Matrix,
    theta: &[f64],
    cfg: &AldvmmConfig,
) {
    let (_ll, grad) = log_likelihood_and_gradient(y, x, w, theta, cfg).expect("ll_grad");
    let eps = 1e-6;
    for j in 0..theta.len() {
        let mut tp = theta.to_vec();
        let mut tm = theta.to_vec();
        tp[j] += eps;
        tm[j] -= eps;
        let (ll_p, _) = log_likelihood_and_gradient(y, x, w, &tp, cfg).expect("p");
        let (ll_m, _) = log_likelihood_and_gradient(y, x, w, &tm, cfg).expect("m");
        let fd = (ll_p - ll_m) / (2.0 * eps);
        let rel = (grad[j] - fd).abs() / (1.0 + fd.abs());
        assert!(
            rel < 1e-8,
            "gradient mismatch at j={j}: analytic={}, fd={fd}, rel={rel}",
            grad[j]
        );
    }
}

#[test]
fn test_fd_aldvmm_gradient_1comp_all_regimes() {
    let cfg = AldvmmConfig {
        n_components: 1,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };
    let true1 = AldvmmParams {
        betas: vec![vec![0.45, -0.20, 0.15]],
        log_sigmas: vec![0.35_f64.ln()],
        deltas: vec![],
    };
    let (y, x, w) = simulate_aldvmm_dgp(150, &true1, &cfg, 101);
    let probe = AldvmmParams {
        betas: vec![vec![0.40, -0.15, 0.12]],
        log_sigmas: vec![0.32_f64.ln()],
        deltas: vec![],
    };
    assert_gradient_matches_fd(&y, &x, &w, &probe.pack(), &cfg);
}

#[test]
fn test_fd_aldvmm_gradient_2comp_gap_and_gapfree() {
    let cfg_gap = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.285),
        upper_gap_limit: 0.950,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.20, -0.15], vec![0.82, -0.05]],
        log_sigmas: vec![0.25_f64.ln(), 0.12_f64.ln()],
        deltas: vec![vec![-0.4, 0.3]],
    };
    let (y_gap, x_gap, w_gap) = simulate_aldvmm_dgp(160, &true2, &cfg_gap, 202);
    assert_gradient_matches_fd(&y_gap, &x_gap, &w_gap, &true2.pack(), &cfg_gap);

    let cfg_nogap = AldvmmConfig {
        n_components: 2,
        lower_limit: None,
        upper_gap_limit: 1.0,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };
    let (y_nogap, x_nogap, w_nogap) = simulate_aldvmm_dgp(160, &true2, &cfg_nogap, 203);
    assert_gradient_matches_fd(&y_nogap, &x_nogap, &w_nogap, &true2.pack(), &cfg_nogap);
}

#[test]
fn test_fd_aldvmm_gradient_3comp_all_parameters() {
    let cfg = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };
    let p3 = AldvmmParams {
        betas: vec![
            vec![-0.12, 0.14, -0.08],
            vec![0.46, -0.11, 0.06],
            vec![0.91, 0.05, -0.04],
        ],
        log_sigmas: vec![0.24_f64.ln(), 0.16_f64.ln(), 0.11_f64.ln()],
        deltas: vec![vec![-0.35, 0.22], vec![0.30, -0.18]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(180, &p3, &cfg, 303);
    assert_gradient_matches_fd(&y, &x, &w, &p3.pack(), &cfg);
}

#[test]
fn test_fd_aldvmm_predict_delta_method_jacobian_se() {
    let cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 3,
        seed: 404,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.15, -0.22], vec![0.84, -0.08]],
        log_sigmas: vec![0.24_f64.ln(), 0.11_f64.ln()],
        deltas: vec![vec![-0.3, 0.45]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(1_200, &true2, &cfg, 405);
    let fit = fit_aldvmm(&y, &x, &w, &cfg).expect("fit");

    // Probe 3 covariate profiles: low utility (near Psi_1), middle interior, high (near full health)
    let x_probe = Matrix::from_row_major(3, 2, vec![1.0, 3.0, 1.0, 0.0, 1.0, -3.0]).expect("xp");
    let w_probe = Matrix::from_row_major(3, 2, vec![1.0, 3.0, 1.0, 0.0, 1.0, -3.0]).expect("wp");
    let pred = predict_aldvmm(&fit, &x_probe, &w_probe, true).expect("pred");
    let se_analytic = pred.std_error.expect("delta se");

    let th0 = fit.params.pack();
    let k = th0.len();
    let eps = 1e-6;
    for (obs_idx, &se_obs) in se_analytic.iter().enumerate().take(3) {
        let xr =
            Matrix::from_row_major(1, 2, x_probe.row(obs_idx).expect("r").to_vec()).expect("xr");
        let wr =
            Matrix::from_row_major(1, 2, w_probe.row(obs_idx).expect("r").to_vec()).expect("wr");
        let mut grad_fd = vec![0.0_f64; k];
        for j in 0..k {
            let mut tp = th0.clone();
            let mut tm = th0.clone();
            tp[j] += eps;
            tm[j] -= eps;
            let mut fit_p = fit.clone();
            fit_p.params = AldvmmParams::unpack(&tp, 2, 2, 2).expect("up");
            let mut fit_m = fit.clone();
            fit_m.params = AldvmmParams::unpack(&tm, 2, 2, 2).expect("um");
            let ep = predict_aldvmm(&fit_p, &xr, &wr, false)
                .expect("ep")
                .expected_utility[0];
            let em = predict_aldvmm(&fit_m, &xr, &wr, false)
                .expect("em")
                .expected_utility[0];
            grad_fd[j] = (ep - em) / (2.0 * eps);
        }
        let vg = fit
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
            (se_obs - se_fd).abs() < 1e-9,
            "Delta-Method SE mismatch at obs {obs_idx}: analytic={se_obs}, fd={se_fd}"
        );
    }
}

#[test]
fn test_fd_aldvmm_observed_hessian_and_sandwich_identity() {
    let cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 3,
        seed: 505,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.20, -0.18], vec![0.85, -0.06]],
        log_sigmas: vec![0.22_f64.ln(), 0.12_f64.ln()],
        deltas: vec![vec![-0.25, 0.35]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(1_000, &true2, &cfg, 506);
    let fit = fit_aldvmm(&y, &x, &w, &cfg).expect("fit");
    let theta_hat = fit.params.pack();
    let k = theta_hat.len();

    // 1. Independently compute negative Hessian via central differences of analytical gradient
    let eps = 1e-5;
    let mut h_fd = vec![0.0_f64; k * k];
    for j in 0..k {
        let mut tp = theta_hat.clone();
        let mut tm = theta_hat.clone();
        tp[j] += eps;
        tm[j] -= eps;
        let (_, gp) = log_likelihood_and_gradient(&y, &x, &w, &tp, &cfg).expect("gp");
        let (_, gm) = log_likelihood_and_gradient(&y, &x, &w, &tm, &cfg).expect("gm");
        for i in 0..k {
            h_fd[i * k + j] = -(gp[i] - gm[i]) / (2.0 * eps);
        }
    }
    let h_mat = Matrix::from_row_major(k, k, h_fd).expect("hmat");
    let prod = h_mat.matmul(&fit.inference.vcov_hessian).expect("H * H^-1");
    for i in 0..k {
        for j in 0..k {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!(
                (prod.get(i, j).expect("g") - target).abs() < 1e-5,
                "H * vcov_hessian != I at ({i},{j}): {}",
                prod.get(i, j).expect("g")
            );
        }
    }

    // 2. Independently compute OPG meat J = sum_i g_i g_i^T via single-row log_likelihood_and_gradient
    let mut j_manual = vec![0.0_f64; k * k];
    for (i, &yi) in y.iter().enumerate() {
        let xr = Matrix::from_row_major(1, 2, x.row(i).expect("xr").to_vec()).expect("xr");
        let wr = Matrix::from_row_major(1, 2, w.row(i).expect("wr").to_vec()).expect("wr");
        let (_, gi) = log_likelihood_and_gradient(&[yi], &xr, &wr, &theta_hat, &cfg).expect("gi");
        for r in 0..k {
            for c in 0..k {
                j_manual[r * k + c] += gi[r] * gi[c];
            }
        }
    }
    let j_mat = Matrix::from_row_major(k, k, j_manual).expect("j_mat");
    let sw_expected = fit
        .inference
        .vcov_hessian
        .matmul(&j_mat)
        .expect("hj")
        .matmul(&fit.inference.vcov_hessian)
        .expect("hjh");
    for r in 0..k {
        for c in 0..k {
            let diff = (sw_expected.get(r, c).expect("g")
                - fit.inference.vcov_sandwich.get(r, c).expect("g"))
            .abs();
            assert!(diff < 1e-10, "sandwich mismatch at ({r},{c}): {diff}");
        }
    }

    // 3. Verify small-sample DOF scaling N / (N - K)
    let dof_ratio = (y.len() as f64) / ((y.len() - k) as f64);
    for r in 0..k {
        let v_sw = fit.inference.vcov_sandwich.get(r, r).expect("v");
        let v_dof = fit.inference.vcov_sandwich_dof.get(r, r).expect("vdof");
        assert!((v_dof - dof_ratio * v_sw).abs() < 1e-12);
    }
}

// ============================================================================
// C. Monte Carlo Unbiasedness, CI Coverage & Real Empirical Validation
// ============================================================================

#[test]
fn test_mc_aldvmm_unbiasedness_and_ci_coverage() {
    let cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 2,
        em_max_iter: 80,
        bfgs_max_iter: 200,
        n_threads: Some(2),
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.15, -0.18], vec![0.82, -0.05]],
        log_sigmas: vec![0.20_f64.ln(), 0.10_f64.ln()],
        deltas: vec![vec![-0.30, 0.40]],
    };
    let truth = true2.pack();
    let k = truth.len();
    let n_reps = 24;
    let n_obs = 1_500;

    let mut mean_acc = vec![0.0_f64; k];
    let mut cover_counts = vec![0_usize; k];

    for rep in 0..n_reps {
        let mut rep_cfg = cfg.clone();
        rep_cfg.seed = 10_000 + (rep as u64);
        let (y, x, w) = simulate_aldvmm_dgp(n_obs, &true2, &rep_cfg, 50_000 + (rep as u64));
        let fit = fit_aldvmm(&y, &x, &w, &rep_cfg).expect("mc fit");
        assert!(fit.diagnostics.converged, "rep {rep} did not converge");
        let est = fit.params.pack();
        for j in 0..k {
            mean_acc[j] += est[j];
            if truth[j] >= fit.inference.ci_lower[j] && truth[j] <= fit.inference.ci_upper[j] {
                cover_counts[j] += 1;
            }
        }
    }

    let mut total_covered = 0_usize;
    for j in 0..k {
        let emp_mean = mean_acc[j] / (n_reps as f64);
        let abs_bias = (emp_mean - truth[j]).abs();
        assert!(
            abs_bias < 0.03,
            "excessive MC bias for param {j}: mean={emp_mean}, truth={}",
            truth[j]
        );
        let cov = (cover_counts[j] as f64) / (n_reps as f64);
        assert!(
            cov >= 0.70,
            "under-coverage for param {j}: coverage={cov:.3}"
        );
        total_covered += cover_counts[j];
    }
    let overall_cov = (total_covered as f64) / ((n_reps * k) as f64);
    assert!(
        (0.85..=1.0).contains(&overall_cov),
        "overall 95% CI coverage out of bounds: {overall_cov:.3}"
    );
}

#[test]
fn test_mc_gbd_daly_mean_convergence_and_ui_coverage() {
    let (age_groups, inputs, _) = synthetic_gbd_inputs();
    let ref_lt = gbd_2010_reference_life_table();

    let mc = compute_daly_monte_carlo(
        &age_groups,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: 3_000,
            seed: 20_260_777,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: Some(2),
        },
        None,
    )
    .expect("mc daly");

    // YLL is linear in Gamma(deaths): MC mean must match deterministic YLL within 0.5%
    let rel_yll = (mc.total_yll.mean - mc.total_yll.point).abs() / mc.total_yll.point;
    assert!(rel_yll < 0.005, "MC YLL mean drift: {rel_yll}");
    assert!(mc.total_daly.ui_lower_95 < mc.total_daly.point);
    assert!(mc.total_daly.point < mc.total_daly.ui_upper_95);
    assert!(mc.total_daly.sd > 0.0);

    // Verify Beta & Gamma samplers used inside MC are unbiased
    let mut rng = Xoshiro256PlusPlus::from_seed(98765);
    let mut wf_gamma = WelfordAccumulator::new();
    let mut wf_beta = WelfordAccumulator::new();
    let mut wf_t = WelfordAccumulator::new();
    for _ in 0..40_000 {
        wf_gamma
            .push(rng.next_gamma(2.5, 4.0).expect("g"))
            .expect("p");
        wf_beta
            .push(rng.next_beta(3.0, 7.0).expect("b"))
            .expect("p");
        wf_t.push(rng.next_student_t(8.0).expect("t")).expect("p");
    }
    assert!((wf_gamma.mean().expect("m") - 10.0).abs() < 0.15);
    assert!((wf_gamma.sample_variance().expect("v") - 40.0).abs() < 1.5);
    assert!((wf_beta.mean().expect("m") - 0.3).abs() < 0.005);
    assert!((wf_t.mean().expect("m")).abs() < 0.03);
    assert!((wf_t.sample_variance().expect("v") - (8.0 / 6.0)).abs() < 0.08);
}

#[test]
fn test_real_empirical_usaleep_and_places_validation() {
    let real_dir = match std::env::var("REAL_DATA_DIR") {
        Ok(v) if !v.is_empty() => v,
        _ => "/tmp/rust-econ-fleet/real_data".to_string(),
    };
    let usaleep_path = Path::new(&real_dir).join("cdc_usaleep_real.csv");
    if usaleep_path.exists() {
        let recs = read_usaleep_csv(&usaleep_path).expect("usaleep");
        assert_eq!(recs.len(), 20_000);
        let ref_e0 = gbd_2010_reference_life_table()
            .remaining_life_expectancy(0.0)
            .expect("e0");
        let mut wf_gap = WelfordAccumulator::new();
        for r in &recs {
            assert!(r.le_birth_yr > 40.0 && r.le_birth_yr < 110.0);
            assert!(r.se_le_birth_yr >= 0.0 && r.se_le_birth_yr < 20.0);
            wf_gap.push((ref_e0 - r.le_birth_yr).max(0.0)).expect("p");
        }
        assert!(wf_gap.mean().expect("m") > 3.0 && wf_gap.mean().expect("m") < 15.0);
    }

    let places_path = Path::new(&real_dir).join("cdc_places_acs_real.csv");
    if places_path.exists() {
        let recs = read_cdc_places_csv(&places_path).expect("places");
        assert!(recs.len() > 19_900 && recs.len() <= 20_000);
        for r in &recs {
            assert!(r.data_value.is_finite() && (0.0..=100.0).contains(&r.data_value));
            assert!(r.moe.is_finite() && r.moe >= 0.0);
            assert!(r.total_population.is_finite() && r.total_population >= 0.0);
        }
    }
}

// ============================================================================
// D. Numerical Invariance & Multi-Thread Determinism
// ============================================================================

#[test]
fn test_invariance_eq5d_batch_permutation_and_thread_determinism() {
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let base: Vec<HealthState> = all_3125_states(&us).into_iter().map(|(s, _)| s).collect();
    let mut states = Vec::with_capacity(31_250);
    for _ in 0..10 {
        states.extend_from_slice(&base);
    }

    let u_1t = score_batch_with_threads(&states, &us, Some(1)).expect("1t");
    let u_4t = score_batch_with_threads(&states, &us, Some(4)).expect("4t");
    assert_eq!(u_1t.len(), u_4t.len());
    for i in 0..u_1t.len() {
        assert_eq!(u_1t[i].to_bits(), u_4t[i].to_bits());
    }

    // Reverse/shuffle permutation invariance of summary statistics
    let mut perm_states = states.clone();
    perm_states.reverse();
    let u_perm = score_batch(&perm_states, &us).expect("perm");
    let sum_orig = summarize_utilities(&u_1t).expect("s1");
    let sum_perm = summarize_utilities(&u_perm).expect("s2");
    assert!((sum_orig.mean - sum_perm.mean).abs() < 1e-14);
    assert!((sum_orig.sd - sum_perm.sd).abs() < 1e-14);
    assert!((sum_orig.median - sum_perm.median).abs() < 1e-15);
    assert!((sum_orig.prop_worse_than_dead - sum_perm.prop_worse_than_dead).abs() < 1e-15);
}

#[test]
fn test_invariance_aldvmm_row_permutation() {
    let cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 3,
        seed: 707,
        n_threads: Some(1),
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.18, -0.15], vec![0.84, -0.05]],
        log_sigmas: vec![0.20_f64.ln(), 0.11_f64.ln()],
        deltas: vec![vec![-0.3, 0.3]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(400, &true2, &cfg, 708);

    // Deterministic Fisher-Yates permutation
    let n = y.len();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Xoshiro256PlusPlus::from_seed(999);
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let y_p: Vec<f64> = perm.iter().map(|&idx| y[idx]).collect();
    let mut x_p = Vec::with_capacity(n * 2);
    let mut w_p = Vec::with_capacity(n * 2);
    for &idx in &perm {
        x_p.extend_from_slice(x.row(idx).expect("xr"));
        w_p.extend_from_slice(w.row(idx).expect("wr"));
    }
    let xp = Matrix::from_row_major(n, 2, x_p).expect("xp");
    let wp = Matrix::from_row_major(n, 2, w_p).expect("wp");

    // 1. Exact log-likelihood & gradient permutation invariance
    let th = true2.pack();
    let (ll1, g1) = log_likelihood_and_gradient(&y, &x, &w, &th, &cfg).expect("ll1");
    let (ll2, g2) = log_likelihood_and_gradient(&y_p, &xp, &wp, &th, &cfg).expect("ll2");
    assert!((ll1 - ll2).abs() < 1e-11);
    for j in 0..g1.len() {
        assert!((g1[j] - g2[j]).abs() < 1e-11);
    }

    // 2. MLE invariance under row permutation
    let fit1 = fit_aldvmm(&y, &x, &w, &cfg).expect("fit1");
    let fit2 = fit_aldvmm(&y_p, &xp, &wp, &cfg).expect("fit2");
    assert!((fit1.diagnostics.log_likelihood - fit2.diagnostics.log_likelihood).abs() < 1e-8);
    let p1 = fit1.params.pack();
    let p2 = fit2.params.pack();
    for j in 0..p1.len() {
        assert!((p1[j] - p2[j]).abs() < 1e-6);
        assert!(
            (fit1.inference.std_errors[j] - fit2.inference.std_errors[j]).abs() < 1e-6,
            "SE mismatch at {j}"
        );
    }
}

#[test]
fn test_invariance_aldvmm_covariate_scaling_equivariance() {
    let cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 3,
        seed: 808,
        n_threads: Some(1),
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.20, -0.18], vec![0.85, -0.06]],
        log_sigmas: vec![0.21_f64.ln(), 0.11_f64.ln()],
        deltas: vec![vec![-0.3, 0.4]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(500, &true2, &cfg, 809);
    let scale = 10.0;
    let mut xs_data = x.as_slice().to_vec();
    let mut ws_data = w.as_slice().to_vec();
    for i in 0..y.len() {
        xs_data[i * 2 + 1] *= scale;
        ws_data[i * 2 + 1] *= scale;
    }
    let xs = Matrix::from_row_major(y.len(), 2, xs_data).expect("xs");
    let ws = Matrix::from_row_major(y.len(), 2, ws_data).expect("ws");

    let fit1 = fit_aldvmm(&y, &x, &w, &cfg).expect("fit1");
    let fit2 = fit_aldvmm(&y, &xs, &ws, &cfg).expect("fit2");

    assert!((fit1.diagnostics.log_likelihood - fit2.diagnostics.log_likelihood).abs() < 1e-8);
    assert!((fit1.diagnostics.aic - fit2.diagnostics.aic).abs() < 1e-7);
    for c in 0..2 {
        assert!((fit1.params.betas[c][0] - fit2.params.betas[c][0]).abs() < 1e-6);
        assert!((fit1.params.betas[c][1] - scale * fit2.params.betas[c][1]).abs() < 1e-6);
        assert!((fit1.params.log_sigmas[c] - fit2.params.log_sigmas[c]).abs() < 1e-6);
    }
    assert!((fit1.params.deltas[0][0] - fit2.params.deltas[0][0]).abs() < 1e-6);
    assert!((fit1.params.deltas[0][1] - scale * fit2.params.deltas[0][1]).abs() < 1e-6);
    for i in 0..25 {
        assert!((fit1.fitted_values[i] - fit2.fitted_values[i]).abs() < 1e-7);
    }
}

#[test]
fn test_invariance_aldvmm_multithread_vs_singlethread() {
    let base_cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 2,
        seed: 909,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.20, -0.15], vec![0.84, -0.05]],
        log_sigmas: vec![0.22_f64.ln(), 0.11_f64.ln()],
        deltas: vec![vec![-0.3, 0.35]],
    };
    // N = 9,000 exceeds the 8,192 multi-threading threshold in aldvmm.rs
    let (y, x, w) = simulate_aldvmm_dgp(9_000, &true2, &base_cfg, 910);

    let mut cfg_1t = base_cfg.clone();
    cfg_1t.n_threads = Some(1);
    let mut cfg_4t = base_cfg;
    cfg_4t.n_threads = Some(4);

    let th = true2.pack();
    let (ll_1, g_1) = log_likelihood_and_gradient(&y, &x, &w, &th, &cfg_1t).expect("ll1");
    let (ll_4, g_4) = log_likelihood_and_gradient(&y, &x, &w, &th, &cfg_4t).expect("ll4");
    assert!((ll_1 - ll_4).abs() < 1e-11);
    for j in 0..g_1.len() {
        assert!((g_1[j] - g_4[j]).abs() < 1e-11);
    }

    let fit_1 = fit_aldvmm(&y, &x, &w, &cfg_1t).expect("fit1");
    let fit_4 = fit_aldvmm(&y, &x, &w, &cfg_4t).expect("fit4");
    assert!((fit_1.diagnostics.log_likelihood - fit_4.diagnostics.log_likelihood).abs() < 1e-10);
    let p1 = fit_1.params.pack();
    let p4 = fit_4.params.pack();
    for j in 0..p1.len() {
        assert!((p1[j] - p4[j]).abs() < 1e-10);
        assert!((fit_1.inference.std_errors[j] - fit_4.inference.std_errors[j]).abs() < 1e-10);
    }
}

#[test]
fn test_invariance_life_table_radix_and_daly_population_scaling() {
    let age_groups = standard_20_age_groups();
    let lt_inputs: Vec<LifeTableInputRow> = age_groups
        .iter()
        .enumerate()
        .map(|(i, ag)| LifeTableInputRow {
            age_group: ag.clone(),
            population: 100_000.0,
            deaths: 50.0 + (i as f64) * 30.0,
            custom_ax: None,
        })
        .collect();
    let lt_100k = build_abridged_life_table(
        &lt_inputs,
        100_000.0,
        LifeTableVarianceMethod::ChiangSilcocks,
    )
    .expect("100k");
    let lt_1 = build_abridged_life_table(&lt_inputs, 1.0, LifeTableVarianceMethod::ChiangSilcocks)
        .expect("1");
    assert!((lt_100k.life_expectancy_at_birth - lt_1.life_expectancy_at_birth).abs() < 1e-13);
    assert!((lt_100k.se_life_expectancy_at_birth - lt_1.se_life_expectancy_at_birth).abs() < 1e-13);
    for (r1, r2) in lt_100k.rows.iter().zip(lt_1.rows.iter()) {
        assert!((r1.qx - r2.qx).abs() < 1e-15);
        assert!((r1.lx - 100_000.0 * r2.lx).abs() < 1e-9);
        assert!((r1.ex - r2.ex).abs() < 1e-13);
        assert!((r1.se_ex - r2.se_ex).abs() < 1e-13);
    }

    // DALY population & death scaling invariance of rates
    let (ags, inputs, pops) = synthetic_gbd_inputs();
    let ref_lt = gbd_2010_reference_life_table();
    let tot_pop: f64 = pops.iter().sum();
    let weights: Vec<f64> = pops.iter().map(|p| p / tot_pop).collect();
    let rep1 = compute_daly_deterministic(
        &ags,
        &inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        Some(&weights),
    )
    .expect("rep1");

    let k_scale = 3.5;
    let scaled_inputs: Vec<CauseAgeInput> = inputs
        .iter()
        .map(|c| {
            let mut copy = c.clone();
            copy.population *= k_scale;
            copy.deaths *= k_scale;
            copy
        })
        .collect();
    let rep2 = compute_daly_deterministic(
        &ags,
        &scaled_inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        Some(&weights),
    )
    .expect("rep2");

    assert!((rep2.total_yll - k_scale * rep1.total_yll).abs() < 1e-9);
    assert!((rep2.total_yld - k_scale * rep1.total_yld).abs() < 1e-9);
    assert!((rep2.total_daly - k_scale * rep1.total_daly).abs() < 1e-9);
    assert!((rep2.total_crude_daly_rate_100k - rep1.total_crude_daly_rate_100k).abs() < 1e-11);
    for (c1, c2) in rep1.by_cause.iter().zip(rep2.by_cause.iter()) {
        assert!(
            (c1.asr_daly_rate_100k.expect("a1") - c2.asr_daly_rate_100k.expect("a2")).abs() < 1e-11
        );
    }
}

#[test]
fn test_invariance_daly_row_permutation_and_mc_thread_bit_determinism() {
    let (age_groups, inputs, _) = synthetic_gbd_inputs();
    let ref_lt = gbd_2010_reference_life_table();

    let mut perm_inputs = inputs.clone();
    perm_inputs.reverse();
    let det1 = compute_daly_deterministic(
        &age_groups,
        &inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        None,
    )
    .expect("det1");
    let det2 = compute_daly_deterministic(
        &age_groups,
        &perm_inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        None,
    )
    .expect("det2");
    assert!((det1.total_yll - det2.total_yll).abs() < 1e-10);
    assert!((det1.total_yld - det2.total_yld).abs() < 1e-10);
    assert!((det1.total_daly - det2.total_daly).abs() < 1e-10);

    let mc1 = compute_daly_monte_carlo(
        &age_groups,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: 300,
            seed: 4242,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: Some(1),
        },
        None,
    )
    .expect("mc1");
    let mc4 = compute_daly_monte_carlo(
        &age_groups,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: 300,
            seed: 4242,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: Some(4),
        },
        None,
    )
    .expect("mc4");

    assert_eq!(mc1.total_yll.mean.to_bits(), mc4.total_yll.mean.to_bits());
    assert_eq!(mc1.total_yld.mean.to_bits(), mc4.total_yld.mean.to_bits());
    assert_eq!(
        mc1.total_daly.ui_lower_95.to_bits(),
        mc4.total_daly.ui_lower_95.to_bits()
    );
    assert_eq!(
        mc1.total_daly.ui_upper_95.to_bits(),
        mc4.total_daly.ui_upper_95.to_bits()
    );
}

// ============================================================================
// E. Edge-Case & Robustness Tests (Zero Panics, Clean Err(...) Returns)
// ============================================================================

#[test]
fn test_robustness_collinear_and_rank_deficient_inputs() {
    // 1. Matrix singular & non-PD rejections
    let rank_def = Matrix::from_row_major(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0])
        .expect("mat");
    assert!(matches!(
        rank_def.solve_lu(&[1.0, 2.0, 3.0]),
        Err(QalyError::SingularMatrix { .. })
    ));
    assert!(matches!(
        rank_def.invert_lu(),
        Err(QalyError::SingularMatrix { .. })
    ));
    let non_pd = Matrix::from_row_major(2, 2, vec![1.0, 3.0, 3.0, 1.0]).expect("mat");
    assert!(matches!(
        non_pd.cholesky(),
        Err(QalyError::NonPositiveDefinite { .. })
    ));

    // 2. Exact collinearity in ALDVMM X matrix (x2 = 2 * x1): must NOT panic and must return Err(...)
    let mut rng = Xoshiro256PlusPlus::from_seed(123);
    let n = 100;
    let mut x_data = Vec::with_capacity(n * 3);
    let mut w_data = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        x_data.extend_from_slice(&[1.0, x1, 2.0 * x1]);
        w_data.push(1.0);
        y.push((0.5 + 0.1 * x1 + 0.15 * rng.next_standard_normal()).clamp(-0.573, 0.943));
    }
    let x = Matrix::from_row_major(n, 3, x_data).expect("x");
    let w = Matrix::from_row_major(n, 1, w_data).expect("w");
    let cfg = AldvmmConfig {
        n_components: 2,
        n_restarts: 1,
        ..AldvmmConfig::default()
    };
    let res = fit_aldvmm(&y, &x, &w, &cfg);
    assert!(res.is_err(), "collinear X should cleanly return Err(...)");
}

#[test]
fn test_robustness_nan_and_inf_rejection() {
    assert!(Matrix::from_row_major(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());
    assert!(Matrix::from_row_major(2, 2, vec![1.0, f64::INFINITY, 0.0, 1.0]).is_err());

    let mut ns = NeumaierSum::new();
    ns.add(1.0);
    ns.add(f64::NAN);
    assert!(ns.total().is_nan()); // Neumaier is non-panicking

    let mut wf = WelfordAccumulator::new();
    assert!(matches!(
        wf.push(f64::NAN),
        Err(QalyError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        wf.push(f64::INFINITY),
        Err(QalyError::NonFiniteValue { .. })
    ));

    assert!(log_sum_exp(&[1.0, f64::NAN]).is_err());
    assert!(norm_cdf(f64::NAN).is_err());
    assert!(norm_inv_cdf(f64::NAN).is_err());
    assert!(norm_inv_cdf(0.0).is_err());
    assert!(norm_inv_cdf(1.0).is_err());
    assert!(summarize_utilities(&[0.5, f64::NAN]).is_err());
    assert!(summarize_utilities(&[0.5, f64::NEG_INFINITY]).is_err());

    let bad_traj = QalyTrajectory {
        times_years: vec![0.0, 1.0],
        utilities: vec![0.8, f64::NAN],
    };
    assert!(compute_qaly_trapezoidal(&bad_traj, 0.03).is_err());
    assert!(compute_qaly_trapezoidal(
        &QalyTrajectory {
            times_years: vec![0.0, 1.0],
            utilities: vec![0.8, 0.9],
        },
        f64::INFINITY,
    )
    .is_err());

    // ALDVMM NaN/Inf rejection
    let x = Matrix::from_row_major(4, 1, vec![1.0, 1.0, 1.0, 1.0]).expect("x");
    let w = Matrix::from_row_major(4, 1, vec![1.0, 1.0, 1.0, 1.0]).expect("w");
    let cfg = AldvmmConfig {
        n_components: 1,
        ..AldvmmConfig::default()
    };
    assert!(
        log_likelihood_and_gradient(&[0.5, f64::NAN, 0.4, 0.6], &x, &w, &[0.5, -1.0], &cfg)
            .is_err()
    );
    assert!(log_likelihood_and_gradient(
        &[0.5, 0.6, 0.4, 0.6],
        &x,
        &w,
        &[f64::INFINITY, -1.0],
        &cfg
    )
    .is_err());
    assert!(fit_aldvmm(&[0.5, f64::NAN, 0.4, 0.6], &x, &w, &cfg).is_err());

    // GBD NaN/Inf rejection
    assert!(compute_yll_unit(f64::NAN, 10.0, DiscountingConfig::default()).is_err());
    assert!(compute_yll_unit(10.0, f64::INFINITY, DiscountingConfig::default()).is_err());
}

#[test]
fn test_robustness_empty_and_tiny_n_inputs() {
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    assert!(matches!(
        score_batch(&[], &us),
        Err(QalyError::EmptyInput { .. })
    ));
    assert!(matches!(
        summarize_utilities(&[]),
        Err(QalyError::EmptyInput { .. })
    ));
    let one = summarize_utilities(&[0.75]).expect("n=1");
    assert_eq!(one.count, 1);
    assert!((one.mean - 0.75).abs() < 1e-15);
    assert_eq!(one.sd, 0.0);

    assert!(compute_qaly_trapezoidal(
        &QalyTrajectory {
            times_years: vec![0.0],
            utilities: vec![0.8],
        },
        0.0,
    )
    .is_err());

    // ALDVMM N=0 and N <= K rejection
    let x_small = Matrix::from_row_major(2, 2, vec![1.0, 0.1, 1.0, 0.2]).expect("xs");
    let w_small = Matrix::from_row_major(2, 1, vec![1.0, 1.0]).expect("ws");
    let cfg = AldvmmConfig {
        n_components: 2,
        ..AldvmmConfig::default()
    };
    assert!(fit_aldvmm(&[], &x_small, &w_small, &cfg).is_err());
    assert!(fit_aldvmm(&[0.5, 0.6], &x_small, &w_small, &cfg).is_err());

    // Single terminal-only life table row must succeed cleanly
    let single_lt = vec![LifeTableInputRow {
        age_group: AgeGroup {
            index: 0,
            label: "0+".to_string(),
            age_start: 0.0,
            width: None,
            default_ax: 10.0,
        },
        population: 10_000.0,
        deaths: 200.0, // m=0.02 -> e0 = 50.0
        custom_ax: None,
    }];
    let lt1 = build_abridged_life_table(
        &single_lt,
        100_000.0,
        LifeTableVarianceMethod::ChiangSilcocks,
    )
    .expect("single row lt");
    assert!((lt1.life_expectancy_at_birth - 50.0).abs() < 1e-12);

    // Empty GBD & MC < 2 draws
    let ref_lt = gbd_2010_reference_life_table();
    assert!(compute_daly_deterministic(
        &[],
        &[],
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        None,
    )
    .is_err());
    let (ags, inputs, _) = synthetic_gbd_inputs();
    assert!(compute_daly_monte_carlo(
        &ags,
        &inputs,
        &ref_lt,
        MonteCarloConfig {
            n_draws: 1,
            seed: 1,
            comorbidity: ComorbidityMethod::None,
            discounting: DiscountingConfig::default(),
            n_threads: Some(1),
        },
        None,
    )
    .is_err());
}

#[test]
fn test_robustness_eq5d_invalid_states_and_tariffs() {
    assert!(HealthState::new(0, 1, 1, 1, 1).is_err());
    assert!(HealthState::new(1, 6, 1, 1, 1).is_err());
    assert!(HealthState::from_code(11110).is_err());
    assert!(HealthState::from_code(11116).is_err());
    assert!(HealthState::from_code(99999).is_err());
    assert!(HealthState::from_code(10000).is_err());
    assert!(CountryTariff::from_code("fr").is_err());

    // Non-monotonic custom tariff
    let bad_mono = [
        [0.0, 0.10, 0.05, 0.20, 0.30],
        [0.0; 5],
        [0.0; 5],
        [0.0; 5],
        [0.0; 5],
    ];
    assert!(ValueSet::custom("Bad".to_string(), "Ref".to_string(), 0.0, bad_mono).is_err());
    // Non-zero level 1
    let bad_lvl1 = [
        [0.01, 0.05, 0.10, 0.20, 0.30],
        [0.0; 5],
        [0.0; 5],
        [0.0; 5],
        [0.0; 5],
    ];
    assert!(ValueSet::custom("Bad".to_string(), "Ref".to_string(), 0.0, bad_lvl1).is_err());
    // Negative constant
    assert!(ValueSet::custom("Bad".to_string(), "Ref".to_string(), -0.1, [[0.0; 5]; 5]).is_err());
}

#[test]
fn test_robustness_aldvmm_boundary_and_config_constraints() {
    let x = Matrix::from_row_major(10, 1, vec![1.0; 10]).expect("x");
    let w = Matrix::from_row_major(10, 1, vec![1.0; 10]).expect("w");
    let y_ok = vec![-0.573, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0];

    let mut cfg = AldvmmConfig {
        n_components: 0,
        ..AldvmmConfig::default()
    };
    assert!(fit_aldvmm(&y_ok, &x, &w, &cfg).is_err());

    cfg.n_components = 1;
    cfg.n_restarts = 0;
    assert!(fit_aldvmm(&y_ok, &x, &w, &cfg).is_err());

    cfg.n_restarts = 1;
    cfg.lower_limit = Some(0.95);
    assert!(fit_aldvmm(&y_ok, &x, &w, &cfg).is_err());

    cfg.lower_limit = Some(-0.573);
    cfg.upper_gap_limit = 1.2;
    assert!(fit_aldvmm(&y_ok, &x, &w, &cfg).is_err());

    cfg.upper_gap_limit = 0.943;
    cfg.sigma_bounds = (1.0, 0.5);
    assert!(fit_aldvmm(&y_ok, &x, &w, &cfg).is_err());

    let valid_cfg = AldvmmConfig {
        n_components: 1,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };
    // Observation in forbidden structural gap (0.943, 1.0)
    let mut y_gap = y_ok.clone();
    y_gap[1] = 0.97;
    assert!(fit_aldvmm(&y_gap, &x, &w, &valid_cfg).is_err());

    // Observation below Psi_1
    let mut y_low = y_ok.clone();
    y_low[1] = -0.80;
    assert!(fit_aldvmm(&y_low, &x, &w, &valid_cfg).is_err());

    // Observation above full_health_value
    let mut y_high = y_ok;
    y_high[1] = 1.05;
    assert!(fit_aldvmm(&y_high, &x, &w, &valid_cfg).is_err());

    // Unpack mismatch
    assert!(AldvmmParams::unpack(&[1.0, 2.0], 2, 2, 1).is_err());
}

#[test]
fn test_robustness_extreme_tail_probabilities_and_samplers() {
    // Extreme z = -500 and +500 must stay finite and satisfy tail symmetry
    let lc = log_norm_cdf(-500.0).expect("lcdf -500");
    let ls = log_norm_sf(500.0).expect("lsf +500");
    assert!(lc.is_finite() && (lc - ls).abs() < 1e-10);
    let ilo = inv_mills_lower(-500.0).expect("imr lo");
    let ihi = inv_mills_upper(500.0).expect("imr hi");
    assert!(ilo.is_finite() && (ilo - ihi).abs() < 1e-10);
    assert!((ihi - 500.002).abs() < 1e-3);

    let mut rng = Xoshiro256PlusPlus::from_seed(555);
    assert!(rng.next_gamma(0.0, 1.0).is_err());
    assert!(rng.next_gamma(1.0, -1.0).is_err());
    assert!(rng.next_beta(0.0, 1.0).is_err());
    assert!(rng.next_beta(1.0, f64::NAN).is_err());
    assert!(rng.next_dirichlet(&[]).is_err());
    assert!(rng.next_dirichlet(&[1.0, 0.0]).is_err());
    assert!(rng.next_student_t(0.0).is_err());

    for _ in 0..500 {
        let g = rng.next_gamma(1e-3, 1.0).expect("tiny gamma");
        let b = rng.next_beta(1e-3, 1e-3).expect("tiny beta");
        assert!(g.is_finite() && g >= 0.0);
        assert!(b.is_finite() && (0.0..=1.0).contains(&b));
    }
}

#[test]
fn test_robustness_gbd_boundary_cases() {
    let ag = vec![AgeGroup {
        index: 0,
        label: "0-4".to_string(),
        age_start: 0.0,
        width: Some(5.0),
        default_ax: 2.5,
    }];
    let ref_lt = gbd_2010_reference_life_table();

    // Zero deaths & extreme prevalence=1.0, DW=1.0 -> multiplicative comorbidity hits cap cleanly
    let edge_inputs = vec![
        CauseAgeInput {
            cause_id: 0,
            cause_name: "C0".to_string(),
            age_index: 0,
            population: 1_000.0,
            deaths: 0.0,
            deaths_se: 0.0,
            prevalence: 1.0,
            prevalence_se: 0.0,
            disability_weight: 1.0,
            disability_weight_se: 0.0,
            mean_age_at_death: None,
            remaining_le_se: 0.0,
        },
        CauseAgeInput {
            cause_id: 1,
            cause_name: "C1".to_string(),
            age_index: 0,
            population: 1_000.0,
            deaths: 0.0,
            deaths_se: 0.0,
            prevalence: 0.0,
            prevalence_se: 0.0,
            disability_weight: 0.0,
            disability_weight_se: 0.0,
            mean_age_at_death: None,
            remaining_le_se: 0.0,
        },
    ];
    let rep = compute_daly_deterministic(
        &ag,
        &edge_inputs,
        &ref_lt,
        ComorbidityMethod::AnalyticalMultiplicative,
        DiscountingConfig::default(),
        None,
    )
    .expect("edge daly");
    assert_eq!(rep.total_yll, 0.0);
    assert!((rep.total_yld - 1_000.0).abs() < 1e-12);

    // Invalid prevalence > 1, negative population, unknown age_index, bad reference LT
    let mut bad_prev = edge_inputs.clone();
    bad_prev[0].prevalence = 1.05;
    assert!(compute_daly_deterministic(
        &ag,
        &bad_prev,
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        None,
    )
    .is_err());

    let mut bad_pop = edge_inputs.clone();
    bad_pop[0].population = 0.0;
    assert!(compute_daly_deterministic(
        &ag,
        &bad_pop,
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        None,
    )
    .is_err());

    let mut bad_age = edge_inputs;
    bad_age[0].age_index = 99;
    assert!(compute_daly_deterministic(
        &ag,
        &bad_age,
        &ref_lt,
        ComorbidityMethod::None,
        DiscountingConfig::default(),
        None,
    )
    .is_err());

    let empty_ref = ReferenceLifeTable {
        name: "empty".to_string(),
        ages: vec![],
        remaining_le: vec![],
    };
    assert!(empty_ref.remaining_life_expectancy(10.0).is_err());
    assert!(compute_yll_unit(
        10.0,
        10.0,
        DiscountingConfig {
            discount_rate: -0.01,
            ..DiscountingConfig::default()
        }
    )
    .is_err());
}

#[test]
fn test_robustness_io_csv_malformed_and_edge_cases() {
    // Quoted commas & escaped quotes
    let fields = split_csv_line("1,\"hello, world\",\"a\"\"b\",3.5", 1).expect("split");
    assert_eq!(fields, vec!["1", "hello, world", "a\"b", "3.5"]);
    assert!(split_csv_line("1,\"unterminated", 1).is_err());

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("qaly_io_test_{ts}"));
    fs::create_dir_all(&tmp_dir).expect("mkdir");

    let empty_csv = tmp_dir.join("empty.csv");
    fs::write(&empty_csv, "").expect("write");
    assert!(CsvStreamReader::open(&empty_csv).is_err());

    let ragged_csv = tmp_dir.join("ragged.csv");
    fs::write(&ragged_csv, "a,b\n1,2\n3\n").expect("write");
    assert!(read_csv_file(&ragged_csv).is_err());

    let bad_num_csv = tmp_dir.join("bad_num.csv");
    fs::write(&bad_num_csv, "a,b\n1,not_a_number\n").expect("write");
    let tbl = read_csv_file(&bad_num_csv).expect("read");
    assert!(tbl.parse_f64(0, 1).is_err());
    assert!(tbl.column_index("missing").is_err());

    assert!(read_csv_file(&tmp_dir.join("does_not_exist.csv")).is_err());
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_exact_aldvmm_3comp_canonical_ordering_and_bounds() {
    let cfg = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        n_restarts: 4,
        seed: 2026_1234,
        ..AldvmmConfig::default()
    };
    let true3 = AldvmmParams {
        betas: vec![vec![-0.10, -0.16], vec![0.46, -0.09], vec![0.91, -0.03]],
        log_sigmas: vec![0.20_f64.ln(), 0.13_f64.ln(), 0.08_f64.ln()],
        deltas: vec![vec![-0.5, 0.25], vec![0.2, -0.15]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(1_800, &true3, &cfg, 2026_5678);
    let fit = fit_aldvmm(&y, &x, &w, &cfg).expect("3-comp fit");
    assert!(fit.diagnostics.converged);
    assert!(fit.diagnostics.grad_inf_norm < 1e-6);

    // Canonical mean latent location ordering: E[X beta_0] <= E[X beta_1] <= E[X beta_2]
    let mut mus = [0.0_f64; 3];
    for (c, beta_c) in fit.params.betas.iter().enumerate() {
        let mut s = 0.0;
        for i in 0..x.rows() {
            let row = x.row(i).expect("r");
            s += row[0] * beta_c[0] + row[1] * beta_c[1];
        }
        mus[c] = s / (x.rows() as f64);
    }
    assert!(mus[0] <= mus[1] + 1e-12 && mus[1] <= mus[2] + 1e-12);
    assert!((fit.diagnostics.component_shares.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let pred = predict_aldvmm(&fit, &x, &w, true).expect("predict");
    for i in 0..50 {
        let p_sum = pred.prob_lower[i] + pred.prob_interior[i] + pred.prob_full_health[i];
        assert!((p_sum - 1.0).abs() < 1e-12);
        assert!(pred.expected_utility[i] >= -0.573 - 1e-12);
        assert!(pred.expected_utility[i] <= 1.0 + 1e-12);
    }
}

#[test]
fn test_robustness_predict_aldvmm_dimension_mismatches() {
    let cfg = AldvmmConfig {
        n_components: 2,
        n_restarts: 2,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.2, -0.1], vec![0.8, -0.05]],
        log_sigmas: vec![0.2_f64.ln(), 0.1_f64.ln()],
        deltas: vec![vec![-0.2, 0.2]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(120, &true2, &cfg, 333);
    let fit = fit_aldvmm(&y, &x, &w, &cfg).expect("fit");

    // Empty rows
    let x_empty = Matrix::zeros(0, 2).expect("xe");
    let w_empty = Matrix::zeros(0, 2).expect("we");
    assert!(predict_aldvmm(&fit, &x_empty, &w_empty, false).is_err());

    // Row count mismatch between X and W
    let x_2 = Matrix::from_row_major(2, 2, vec![1.0, 0.0, 1.0, 1.0]).expect("x2");
    let w_3 = Matrix::from_row_major(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).expect("w3");
    assert!(predict_aldvmm(&fit, &x_2, &w_3, false).is_err());

    // Column count mismatch vs fitted model
    let x_bad_col = Matrix::from_row_major(2, 3, vec![1.0; 6]).expect("xbc");
    let w_2 = Matrix::from_row_major(2, 2, vec![1.0; 4]).expect("w2");
    assert!(predict_aldvmm(&fit, &x_bad_col, &w_2, false).is_err());
}

// ============================================================================
// F. Stage 7 Reviewer 2 Adversarial Audit Regression Tests
// ============================================================================

#[test]
fn test_audit_aldvmm_exact_psi2_state_is_interior_and_matches_fd() {
    // Regression test: observation at exact next-best state y_i == Psi_2 = 0.943 (US state 11112)
    // must be classified as Interior (uncensored), never dropped or misclassified as Upper,
    // and its analytical score must match central FD to < 1e-8.
    let cfg = AldvmmConfig {
        n_components: 2,
        lower_limit: Some(-0.573),
        upper_gap_limit: 0.943,
        full_health_value: 1.0,
        ..AldvmmConfig::default()
    };
    let y = vec![-0.573, 0.25, 0.70, 0.943, 0.943, 1.0, 1.0, 0.50];
    let x = Matrix::from_row_major(
        8,
        2,
        vec![
            1.0, 2.0, 1.0, 1.0, 1.0, 0.2, 1.0, -0.5, 1.0, -0.8, 1.0, -1.5, 1.0, -2.0, 1.0, 0.5,
        ],
    )
    .expect("x");
    let w = Matrix::from_row_major(
        8,
        2,
        vec![
            1.0, 1.5, 1.0, 0.8, 1.0, 0.1, 1.0, -0.4, 1.0, -0.6, 1.0, -1.2, 1.0, -1.8, 1.0, 0.3,
        ],
    )
    .expect("w");
    let p2 = AldvmmParams {
        betas: vec![vec![0.20, -0.15], vec![0.85, -0.05]],
        log_sigmas: vec![0.22_f64.ln(), 0.10_f64.ln()],
        deltas: vec![vec![-0.25, 0.30]],
    };
    assert_gradient_matches_fd(&y, &x, &w, &p2.pack(), &cfg);
}

#[test]
fn test_audit_qaly_small_z_cancellation_free_against_simpson_quadrature() {
    // Regression test: r = 0.03 on dt = 0.5 gives |z| = 0.01478; 9-term Maclaurin psi2
    // eliminates the ~3.7e-13 subtractive cancellation and matches high-order quadrature < 1e-14.
    let traj = QalyTrajectory {
        times_years: vec![0.0, 0.5, 1.0, 2.0],
        utilities: vec![0.738, 0.820, 0.880, 0.943],
    };
    let r = 0.03_f64;
    let rho = r.ln_1p();
    let got = compute_qaly_trapezoidal(&traj, r).expect("qaly 3pct");

    // 40,000-panel Simpson quadrature over each linear segment
    let mut quad = 0.0;
    let n_seg = 10_000;
    for seg in 0..3 {
        let t0 = traj.times_years[seg];
        let t1 = traj.times_years[seg + 1];
        let u0 = traj.utilities[seg];
        let u1 = traj.utilities[seg + 1];
        let h = (t1 - t0) / (n_seg as f64);
        let mut s_acc = 0.0;
        for i in 0..=n_seg {
            let frac = (i as f64) / (n_seg as f64);
            let t = t0 + frac * (t1 - t0);
            let u = u0 + frac * (u1 - u0);
            let f = u * (-rho * t).exp();
            let w = if i == 0 || i == n_seg {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            s_acc += w * f;
        }
        quad += s_acc * (h / 3.0);
    }
    assert!(
        (got - quad).abs() < 1e-14,
        "QALY 3% accuracy regression: got={got:.16}, quad={quad:.16}, diff={:.3e}",
        (got - quad).abs()
    );
}

#[test]
fn test_audit_safety_direct_struct_and_duplicate_lt_knots() {
    // Direct struct literal with out-of-range levels must not panic in score_state / to_index
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let oob_lo = HealthState {
        mo: 0,
        sc: 0,
        ua: 1,
        pd: 1,
        ad: 1,
    };
    let oob_hi = HealthState {
        mo: 9,
        sc: 9,
        ua: 9,
        pd: 9,
        ad: 9,
    };
    assert!(score_state(oob_lo, &us).is_finite());
    assert!(score_state(oob_hi, &us).is_finite());
    assert!(oob_lo.to_index() < 3_125);
    assert!(oob_hi.to_index() < 3_125);

    // Duplicate or unsorted ReferenceLifeTable age knots must return Err, never NaN
    let dup_lt = ReferenceLifeTable {
        name: "dup".to_string(),
        ages: vec![0.0, 5.0, 5.0, 10.0],
        remaining_le: vec![86.0, 81.0, 80.0, 76.0],
    };
    assert!(dup_lt.remaining_life_expectancy(5.0).is_err());

    let unsorted_lt = ReferenceLifeTable {
        name: "unsorted".to_string(),
        ages: vec![0.0, 10.0, 5.0],
        remaining_le: vec![86.0, 76.0, 81.0],
    };
    assert!(unsorted_lt.remaining_life_expectancy(7.0).is_err());

    let nan_lt = ReferenceLifeTable {
        name: "nan".to_string(),
        ages: vec![0.0, 5.0],
        remaining_le: vec![86.0, f64::NAN],
    };
    assert!(nan_lt.remaining_life_expectancy(2.5).is_err());
}

#[test]
fn test_audit_vcov_exact_symmetry_and_large_scale_rank_check() {
    let cfg = AldvmmConfig {
        n_components: 2,
        n_restarts: 2,
        seed: 202_699,
        ..AldvmmConfig::default()
    };
    let true2 = AldvmmParams {
        betas: vec![vec![0.20, -0.15], vec![0.84, -0.05]],
        log_sigmas: vec![0.20_f64.ln(), 0.11_f64.ln()],
        deltas: vec![vec![-0.30, 0.35]],
    };
    let (y, x, w) = simulate_aldvmm_dgp(600, &true2, &cfg, 2_026_100);
    let fit = fit_aldvmm(&y, &x, &w, &cfg).expect("fit");
    let k = fit.diagnostics.n_params;
    for i in 0..k {
        for j in (i + 1)..k {
            assert_eq!(
                fit.inference.vcov_hessian.get(i, j).expect("h").to_bits(),
                fit.inference.vcov_hessian.get(j, i).expect("h").to_bits()
            );
            assert_eq!(
                fit.inference.vcov_sandwich.get(i, j).expect("s").to_bits(),
                fit.inference.vcov_sandwich.get(j, i).expect("s").to_bits()
            );
            assert_eq!(
                fit.inference
                    .vcov_sandwich_dof
                    .get(i, j)
                    .expect("sd")
                    .to_bits(),
                fit.inference
                    .vcov_sandwich_dof
                    .get(j, i)
                    .expect("sd")
                    .to_bits()
            );
        }
    }
}
