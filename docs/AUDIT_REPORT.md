# Stage 7 Adversarial Audit Report (`qaly-rs`)

**Audit Date:** 2026-12-29  
**Scope:** Full mathematical, econometric, numerical-stability, zero-dependency safety, and cross-engine benchmark-fairness audit across `docs/MATH_SPEC.md`, `docs/DATA_PROVENANCE.md`, `crates/qaly-core/src/*.rs`, `crates/qaly-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

---

## 1. Zero-Dependency, Safety & Local-CI Verification

| Gate | Result | Evidence |
|---|---|---|
| Zero external deps (`qaly-core`) | **PASS** | `crates/qaly-core/Cargo.toml` has empty `[dependencies]`; `Cargo.lock` lists only `qaly-core` and `qaly-cli`. |
| Zero external deps (`qaly-cli`) | **PASS** | `crates/qaly-cli/Cargo.toml` depends solely on `qaly-core = { path = "../qaly-core" }`. |
| Zero `unwrap()` / `expect()` / `panic!` in library & CLI src | **PASS** | `grep` across `crates/qaly-core/src/` and `crates/qaly-cli/src/` confirms 0 panicking `unwrap()`/`expect()`/`panic!`/`todo!`/`unimplemented!` calls; `#![forbid(unsafe_code)]` enforced in both crates. |
| Zero `.github/workflows/` files | **PASS** | Verified by `scripts/verify.sh` gate `[1/4]`; 100% local CI. |
| `cargo fmt --all -- --check` | **PASS** | Clean formatting across workspace. |
| `cargo clippy --workspace --all-targets -- -D warnings` | **PASS** | 0 warnings across lib, bin, and all test targets. |
| `cargo test --workspace --release` | **PASS** | **51 / 51** tests passed (`6` CLI + `8` core verification + `37` integration/audit regression tests). |

---

## 2. Mathematical & Econometric Rigor Checks

Every primary equation was re-derived independently against cited sources and checked line-by-line against code:

1. **EQ-5D-5L Value-Set Tariffs (`crates/qaly-core/src/eq5d.rs`):**
   - **US (Pickard et al., 2019, *Value Health* 22(8): 931–941):** Verified all 25 decrements (`UA4 = UA5 = 0.255` monotonicity bind), `U(11111) = 1.000`, `U(11112) = 0.943` ($\Psi_2$), `U(55555) = -0.573` ($\Psi_1$).
   - **UK / England (Devlin et al., 2018, *Health Econ* 27(1): 7–22):** Verified all 25 decrements, `U(12111) = U(11211) = 0.950`, `U(55555) = -0.285`.
   - **Germany (Ludwig et al., 2018, *PharmacoEconomics* 36(6): 663–674):** Verified all 25 decrements (Model 3b), `U(21111) = 0.974`, `U(55555) = -0.661`.
2. **ALDVMM Multi-Component Censored/Gap Mixture MLE (`crates/qaly-core/src/aldvmm.rs`):**
   - Verified component log-densities/masses across Lower ($\ln\Phi(z_1)$), Interior ($-\eta_c - \frac{1}{2}\ln(2\pi) - \frac{1}{2}z^2$), and Upper/Gap ($\ln\bar{\Phi}(z_2)$) regimes.
   - Verified analytical score signs for $\partial\ell_i/\partial\boldsymbol{\beta}_c$, $\partial\ell_i/\partial\eta_c$, and $\partial\ell_i/\partial\boldsymbol{\delta}_m$, truncated-normal conditional first and second moments in EM (including exact second-order asymptotic tail variance $(1 - 6/z^2)/z^2$ for $|z| > 20$), and Delta-Method prediction derivatives (including the structural gap jump terms $\frac{y_{\max} - \Psi_2}{\sigma_c}\phi(z_2)$ and $(y_{\max} - \Psi_2) z_2 \phi(z_2)$).
   - Verified observed information $\mathbf{H}$ via central finite differences of the exact analytical gradient ($h_j = \varepsilon^{1/3}\max(1, |\hat\theta_j|)$), OPG meat $\mathbf{J} = \sum_i \mathbf{s}_i \mathbf{s}_i^\top$, asymptotic sandwich $\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}$, and small-sample DOF scaling $\frac{N}{N - K}$ ($\text{df}_{\text{resid}} = N - K$).
3. **GBD Abridged Life Tables, YLL/YLD/DALY & Monte Carlo UIs (`crates/qaly-core/src/gbd.rs`):**
   - Verified Keyfitz/Preston separation factors (${}_1 a_0$, ${}_4 a_1$, ${}_5 a_x$, ${}_\infty a_\omega = 1/m_\omega$), ${}_n q_x$, $l_x$, ${}_n d_x$, ${}_n L_x$, reverse Neumaier $T_x$, $e_x$, Chiang (1984) $\operatorname{Var}({}_n q_x) = {}_n q_x^2 (1 - {}_n q_x)/D_x$, and Silcocks (2001) open-interval variance $1/(D_\omega m_\omega^2)$.
   - Verified GBD 2010 standard reference life-table knots (Murray et al., 2012, *Lancet* Table 1), GBD 1990 discounted/age-weighted YLL analytical integral, exact multiplicative comorbidity conservation $\sum_c \text{YLD}_{a,c}^{\text{adj}} = N_a(1 - \prod_c(1 - p_{a,c}\text{DW}_c))$, moment-matched Gamma/Beta MC samplers, across-age shared cause disability weight draws, Welford Bessel ($R - 1$) SD, and Hyndman–Fan Type 7 quantiles.

---

## 3. Defects Found & Fixed Directly in Code

### A. Mathematical & Numerical Defects

| # | Severity | Location | Finding | Fix Applied |
|---|---|---|---|---|
| 1 | **High** | `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, `docs/MATH_SPEC.md` | **Dropped exact $\Psi_2$ observations in gap mode:** All three reference scripts classified interior observations as `y < psi2 - tol` while upper was `y >= ymax - tol`. On discrete EQ-5D-5L data, valid state `11112` ($y = \Psi_2 = 0.943$) fell outside all three sets, leaving uninitialized memory (`np.empty`) in Python or zero log-density in R/Stata. `aldvmm.rs` already classified $y = \Psi_2$ as Interior per Hernández Alava & Wailoo (2015). | Fixed regime classification across Python, R, and Stata to use `y <= psi2 + tol` in gap mode (`abs(ymax - psi2) > tol`) with explicit rejection of forbidden-gap observations in $(\Psi_2 + \tau, y_{\max} - \tau)$. Clarified `docs/MATH_SPEC.md` §3.2 and added regression test `test_audit_aldvmm_exact_psi2_state_is_interior_and_matches_fd`. |
| 2 | **Medium** | `crates/qaly-core/src/eq5d.rs`, `crates/qaly-core/src/gbd.rs`, `benchmarks/bench_{python.py,r.R,stata.do}`, `docs/MATH_SPEC.md` | **Subtractive cancellation in `psi2(z)` & spec formula typo:** For $r = 0.03, \Delta t = 0.5$ ($|z| = 0.0148 > 10^{-2}$), closed-form `(z * exp(z) - expm1(z)) / z^2` lost ~4 digits (`3.71e-13` discrepancy on `qaly_discounted_3pct`). Also `docs/MATH_SPEC.md` §2.5 wrote $\varphi_2(z) = (e^z - 1 - z)/z^2$ instead of $\psi_2(z) = (z e^z - e^z + 1)/z^2$. | Upgraded `phi1`/`psi2` in Rust (`eq5d.rs`, `gbd.rs`), Python, R, and Stata to a 9-term Maclaurin polynomial for $|z| < 0.1$ (truncation error $< 3 \times 10^{-16}$). Corrected `docs/MATH_SPEC.md` §2.5. `qaly_discounted_3pct` parity diff dropped from `3.71e-13` to **`0.0`**, verified $< 10^{-14}$ vs 40,000-panel Simpson quadrature. |
| 3 | **Medium** | `crates/qaly-core/src/gbd.rs` | **Silent `NaN` on duplicate/unsorted `ReferenceLifeTable` knots & compiler type-inference fragility:** `remaining_life_expectancy` did not validate knot finiteness or strict monotonicity ($x_k < x_{k+1}$), risking `0.0 / 0.0 = NaN` on duplicate knots. Also `build_abridged_life_table` had an unannotated `Vec` (`widths`) causing E0282 type inference failure on strict toolchains. | Added finite and strict-monotonicity knot validation returning `QalyError::InvalidLifeTable` / `NonFiniteValue`; added explicit `Vec<f64>` annotations in `build_abridged_life_table`. Added regression test `test_audit_safety_direct_struct_and_duplicate_lt_knots`. |
| 4 | **Medium** | `crates/qaly-core/src/aldvmm.rs` | **Large-scale norm overflow, premature BFGS convergence flag, & `1e-16` LU vcov asymmetry:** (a) `check_full_column_rank` squared raw entries `row[j] * row[j]`, overflowing for covariates $\ge 10^{155}$; (b) `(s_inf < step_tol && rel_f < rel_tol)` set `converged = true` regardless of gradient magnitude; (c) `vcov_hessian` and `vcov_sandwich` could retain $10^{-16}$ asymmetry from LU back-substitution. | (a) Added overflow-safe max-column scaling before squaring; (b) required `g_inf < 1e-5` alongside step/rel-f termination and tied final `converged` to `newton_out.converged || (winner.converged && grad_inf_norm < 1e-5)`; (c) explicitly symmetrized `vcov_hessian`, `vcov_opg`, and `vcov_sandwich` via `0.5 * (M + M^T)`. Added regression test `test_audit_vcov_exact_symmetry_and_large_scale_rank_check`. |
| 5 | **Low** | `crates/qaly-core/src/eq5d.rs`, `crates/qaly-core/src/linalg.rs`, `crates/qaly-cli/src/main.rs`, `docs/DATA_PROVENANCE.md` | **Defensive safety & minor hygiene:** (a) Direct struct-literal `HealthState { mo: 0, ... }` could underflow/panic in `score_state` / `to_index`; (b) `Matrix::symmetric_eigen_jacobi` did not check non-finite entries or return `ConvergenceFailure` if `max_sweeps` exhausted; (c) `build_places_daly_inputs` cloned `measure_id` 19,966 times per run; (d) `DATA_PROVENANCE.md` ambiguously noted 95% vs 90% ACS MOE. | Clamped levels in `score_state` / `to_index` (panic-free); added finiteness & convergence checks to `symmetric_eigen_jacobi`; keyed `by_measure` on `&str` in `main.rs`; clarified U.S. Census Bureau ACS 90% MOE ($z_{0.95} = 1.644854$) in `DATA_PROVENANCE.md`. |

### B. Benchmark Fairness Defects Found & Fixed

| # | Location | Mismatch Discovered | Fix Applied |
|---|---|---|---|
| 1 | `bench_python.py`, `bench_r.R`, `bench_stata.do` | **GBD 20×50 10,000-draw MC workload asymmetry:** Rust computed full per-cause (50 × 3) + per-age (20 × 3) + grand-total (3) comorbidity-attributed (`kappa_a`) draws and Hyndman–Fan Type 7 quantiles across all **213** series, whereas Python, R, and Stata skipped `kappa_a` attribution and only summarized the 3 grand totals. | Updated Python, R (using C-vectorized array ops), and Stata to execute the **exact same 213-series** comorbidity-attributed cause/age/total MC draw and Type 7 quantile workload. |
| 2 | `bench_python.py`, `bench_r.R`, `bench_stata.do` | **ALDVMM EM warm-start cap mismatch:** Rust ran `em_max_iter = 150` while Python, R, and Stata ran `100` (and omitted the `-6/z^4` second-order tail variance term). | Aligned all four engines to `em_max_iter = 150`, `em_tol = 1e-7`, `bfgs_max_iter = 500`, `n_restarts = 5`, and identical tail variance formulas. |
| 3 | `bench_python.py` | **CDC PLACES & USALEEP timing scope asymmetry:** `qaly bench` timed tract-to-measure aggregation + deterministic + 10k MC inside the warm loop, whereas Python ran `groupby` / deterministic stats outside the timer and skipped per-measure PLACES UIs. | Moved aggregation and full per-measure + total MC UIs inside the timed loop in `bench_python.py` so both engines time the exact same end-to-end compute. |
| 4 | `compare_parity.py` | **I/O & thread-count comparison clarity + PLACES tolerance:** `parity_aldvmm_n2000` compared Rust `parity` (including CSV I/O + life tables) against Python warm compute, omitted 1-thread Rust baselines, and used loose `1e-6` absolute tolerances for `real_places`. | Added warm-to-warm `parity` timing, added explicit **1-thread (`--threads 1`)** Rust timings alongside multi-core timings for `scale_aldvmm_n25000` and `daly_20x50_mc10k`, and tightened `real_places` parity checks to strict relative tolerance `<= 1e-10`. |

---

## 4. Post-Fix Verification & Parity Summary

Re-run via `bash scripts/verify.sh` and `python3 benchmarks/compare_parity.py` (`benchmarks/parity_summary.json`):

- **Parity Status:** **73 / 73 checks PASSED** (`all_passed: true`)
  - Max absolute difference on EQ-5D-5L, QALY AUC, Chiang life table, deterministic GBD DALY & real CDC checks: **`3.64e-12`** (target $\le 10^{-10}$; `qaly_discounted_3pct` = `0.0`, `real_places_total_yld` = `0.0`).
  - Max absolute difference on ALDVMM MLE ($\ell(\hat\theta)$, $\hat\theta$, $\hat\sigma$, fitted utilities, Hessian / sandwich / DOF-sandwich SEs): **`1.33e-11`** on `parity.csv` ($N = 2{,}000$) and **`2.94e-13`** on `scale.csv` ($N = 25{,}000$) (target $\le 10^{-7}$).
- **Verified Fair Speedups (Rust `--release` vs Vectorized NumPy/SciPy):**

| Workload | Rust Multi-Core (ms) | Rust 1-Thread (ms) | Python NumPy/SciPy (ms) | Speedup (Multi / 1T) | Rust RSS (MB) |
|---|---:|---:|---:|---:|---:|
| ALDVMM `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) | 160.6 | — | 1,007.7 | **6.27x** | 15.0 |
| ALDVMM `scale.csv` ($N=25{,}000$, $C=3$, 5 restarts) | 1,315.3 | 7,147.2 | 8,141.3 | **6.19x** / **1.14x** | 32.1 |
| EQ-5D-5L 3,125 canonical states (US/UK/DE) | 0.21 | — | 0.70 | **3.38x** | 15.0 |
| GBD 20×50 DALY + 10,000 MC UIs (all 213 series) | 129.0 | 984.4 | 1,341.9 | **10.40x** / **1.36x** | 36.4 |
| Real CDC USALEEP (20,000 tracts × 10,000 MC draws) | 378.1 | — | 3,091.3 | **8.18x** | 15.0 |
| Real CDC PLACES/ACS (19,966 rows + 10,000 MC draws) | 7.03 | — | 16.92 | **2.41x** | 15.0 |

*(Python peak RSS across suite: `230.6 MB` vs Rust max `36.4 MB`, a **6.3x** memory reduction.)*
