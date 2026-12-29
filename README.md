# `qaly-rs`

**Health Utility Mapping (EQ-5D-5L, ALDVMM Mixture MLE) & GBD Burden of Disease (YLL/YLD/DALY) in Pure Base Rust**

`qaly-rs` is a zero-dependency (`std`-only) IEEE-754 `f64` library and CLI for quantitative health economics and epidemiological burden-of-disease estimation. It implements multi-country EQ-5D-5L value-set scoring and QALY integration, the Adjusted Limited Dependent Variable Mixture Model (ALDVMM) with analytical gradients and Huber–White sandwich inference, and Global Burden of Disease (GBD) abridged period life tables, YLL/YLD/DALY aggregation, multiplicative comorbidity adjustment, and 10,000-draw Monte Carlo uncertainty intervals (UIs).

---

## Why Pure Base Rust?

Health-state utility distributions break standard regression estimators. EQ-5D-5L utilities exhibit:
- a point mass at full health ($y = 1$),
- a **discrete structural gap** $(\Psi_2, 1)$ where no valid health state exists (e.g., $(0.943, 1)$ under the US Pickard et al. 2019 tariff),
- left-skewness, multimodality across severity clusters, and
- worse-than-dead values bounded below by $\Psi_1 < 0$ (e.g., $-0.573$ US, $-0.285$ UK, $-0.661$ Germany).

OLS produces biased predictions outside the feasible support and fails to capture the gap jump at full health; single-component Tobit cannot separate healthy and severely impaired sub-populations. On the empirical parity dataset (`parity.csv`, $N = 2{,}000$), a 3-component ALDVMM achieves $\ell = -959.68$ versus native StataNow `tobit` $\ell = -1{,}411.08$ ($\Delta\ell = +451.40$).

Meanwhile, reproducible HTA submissions (NICE, ICER) and national GBD pipelines routinely suffer from dependency drift across BLAS/LAPACK builds, Python virtual environments, R package versions, and proprietary Stata licenses. `qaly-rs` eliminates that dependency surface:

- **`qaly-core`** (`crates/qaly-core/Cargo.toml`): **empty `[dependencies]` table** — pure Rust `std` only.
- **`qaly-cli`** (`crates/qaly-cli/Cargo.toml`): depends solely on `qaly-core` (zero-dependency CLI argument, CSV, and JSON helpers in `std`).
- **Safety:** `#![forbid(unsafe_code)]` in both crates; zero `unwrap()` / `expect()` / `panic!` calls in library or CLI source; fallible results return `Result<T, QalyError>`.
- **Numerical stability:** Neumaier compensated summation, Welford single-pass moments (Bessel $N-1$ correction), log-sum-exp, Cody rational Chebyshev `erfc`, Laplace continued-fraction inverse Mills ratios for $|z| > 8$ (no `0/0` NaNs even at $|z| = 100$), 9-term Maclaurin stabilization for discounted QALYs, and partial-pivoting LU / Cholesky decomposition.
- **Deterministic parallelism:** Multi-core work uses `std::thread::scope`. Monte Carlo draws use per-draw `SplitMix64` $\to$ `Xoshiro256++` substreams keyed on `(master_seed, draw_index)` for bit-identical outputs regardless of thread count.

---

## Live Measured Benchmarks

All figures below are copied directly from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc: 2026-12-29T10:48:45Z`; diagnostics exit codes: `primary_rc: 0`, `r_rc: 0`, `stata_rc: 0`, `m4_rc: 0`, `ms5_rc: 0`) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json). No numbers are extrapolated or fabricated.

### A. Cross-Architecture & Cross-Engine Scale Benchmark (`scale.csv`)

Workload: **3-component ALDVMM MLE**, $N = 25{,}000$, $p = 4$, $q = 3$, $K = 21$, 5 seeded EM+BFGS restarts (`em_max_iter = 150`, `em_tol = 1e-7`, `bfgs_max_iter = 500`), US bounds $\Psi_1 = -0.573, \Psi_2 = 0.943$.

| Host | Engine | Threads | Warm Runs (ms) | Warm Median (ms) | Cold (ms) | I/O (ms) | Same-Host Speedup |
|---|---|---:|---|---:|---:|---:|---:|
| **`mm4`** (Mac Mini M4) | Rust `qaly` | 10 | `[2231.33, 1962.14, 1757.05]` | **1,962.14** | 2,013.59 | 20.85 | **13.27x** vs. StataNow |
| **`mm4`** (Mac Mini M4) | StataNow 19.5 SE¹ | SE | `[26044]` (1 full run) | 26,044 | — | — | baseline |
| **`m5`** (MacBook Air M5) | Rust `qaly` | 10 | `[1126.54, 1077.35, 1109.24]` | **1,109.24** | 1,070.38 | 14.97 | **5.93x** vs. R 4.6.2 |
| **`m5`** (MacBook Air M5) | R 4.6.2 (2026-10-29)² | 1 | `[6963, 6575, 6373]` | 6,575 | 6,967 | 4.00 | baseline |
| **`m4`** (MacBook Air M4) | Rust `qaly` | 10 | `[1416.81, 2014.50, 1820.09]` | **1,820.09** | 1,668.80 | 16.51 | **2.23x** vs. Python |
| **`m4`** (MacBook Air M4) | Python 3.12.13 NumPy/SciPy³ | BLAS | `[4154.84, 4047.01, 4056.56]` | 4,056.56 | 4,158.01 | 3.17 | baseline (312.31 MB RSS) |
| **`ms5`** (Apple Silicon) | Rust `qaly` | 18 | `[606.41, 744.67, 599.83]` | **606.41** | 675.39 | 18.60 | — (Rust only) |
| **`b2`** (AMD Ryzen 7 6800H, 8C/16T) | Rust `qaly`⁴ | 16 / 1 | — | **1,064.05** / 6,951.48 | 1,072.56 | — | **7.26x** / **1.11x** vs. Python |
| **`b2`** (AMD Ryzen 7 6800H, 8C/16T) | Python 3.12.3 NumPy/SciPy | BLAS | `[11113.56, 7727.95, 7622.39]` | 7,727.95 | 11,121.28 | 7.72 | baseline (231.63 MB RSS) |

¹ *StataNow 19.5 SE (`mm4`) ran 1 full $N = 25{,}000$, 5-restart iteration (no row cap) and reported `converged: false` on `scale.csv` despite reaching `grad_inf_norm = 3.09e-11` and matching Rust $\hat{\boldsymbol{\theta}}$ to `2.498e-16`. Additional `mm4` StataNow 19.5 SE timings in `benchmarks/results.json`: `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) = **2,000 ms** (`ll = -959.680165937153`, vs. native `tobit` `ll = -1411.078238185244`, $\Delta\ell = +451.40$); EQ-5D-5L 3,125 states × 3 countries = **3 ms** (runs `[3, 4, 3]`); GBD 20×50 DALY + 10,000 MC UIs (all 213 series) = **2,816 ms** (runs `[2671, 2821, 2816]`).*

² *R 4.6.2 (`m5`) additional timings in `benchmarks/results.json`: `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) = **600 ms** (`cold_ms = 609`, `io_ms = 9.0`, `ll = -959.680165937153`); EQ-5D-5L 3,125 states × 3 countries = **1 ms** (runs `[2, 1, 0]`); GBD 20×50 DALY + 10,000 MC UIs (all 213 series) = **1,052 ms** (1 run).*

³ *Python 3.12.13 (`m4`) reported `converged: false` on `scale.csv` (`grad_inf_norm = 1.98e-8`, just above SciPy's `1e-8` threshold) and `parity.csv` (`grad_inf_norm = 2.69e-8`), while matching Rust $\hat{\boldsymbol{\theta}}$ to `3.388e-13` and $\ell$ to `3.638e-12` on `scale.csv`.*

⁴ *In `benchmarks/results.json`, `rust_b2` and `rust_parity` are `null`; the `b2` Rust timings above come directly from [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), which pairs with the exact same `python_b2` run (identical to full float precision: `parity = 774.157681997167 ms`, `scale = 7727.945510996506 ms`, `eq5d = 0.6578119937330484 ms`, `daly = 741.4833320071921 ms`, `usaleep = 2734.5826600212604 ms`, `places = 14.812248991802335 ms`).*

### B. Full 6-Workload Same-Host Suite on `b2` (AMD Ryzen 7 6800H, 8C/16T)

Source: [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) paired with `python_b2` in [`benchmarks/results.json`](benchmarks/results.json). Every workload runs identical algorithms, restart counts, comorbidity attribution, and 213-series quantile summaries.

| Workload | Rust Multi-Core (ms) | Rust 1-Thread (ms) | Python 3.12.3 NumPy/SciPy (ms) | Speedup (Multi / 1T) | Rust RSS (MB) |
|---|---:|---:|---:|---:|---:|
| ALDVMM `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) | **134.57** | — | 774.16 | **5.75x** | 14.50 |
| ALDVMM `scale.csv` ($N=25{,}000$, $C=3$, 5 restarts) | **1,064.05** | 6,951.48 | 7,727.95 | **7.26x** / **1.11x** | 27.25 |
| EQ-5D-5L 3,125 canonical states (US, UK, DE) | **0.216** | — | 0.658 | **3.04x** | 14.63 |
| GBD 20×50 DALY + 10,000 MC UIs (all 213 series) | **150.01** | 868.12 | 741.48 | **4.94x** / **0.85x** | 36.14 |
| Real CDC USALEEP (20,000 tracts × 10,000 MC draws) | **281.01** | — | 2,734.58 | **9.73x** | 14.63 |
| Real CDC PLACES/ACS (19,966 rows + 10,000 MC draws) | **4.68** | — | 14.81 | **3.16x** | 14.63 |

Peak RSS on `b2`: **231.63 MB** for Python NumPy/SciPy versus **36.14 MB** max (**6.41x** lower) and **14.50 MB** min (**15.97x** lower) for Rust.

### C. Empirical Public-Health Benchmark Outputs

Real CDC datasets documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) (never committed verbatim when $> 500\text{ KB}$) plus the deterministic 20×50 GBD benchmark ([`benchmarks/results.json`](benchmarks/results.json)):

- **CDC/NCHS USALEEP (2010–2015; 20,000 US Census tracts, 14 states):**
  mean $e_0 = 78.776$ yr ($\text{SD} = 3.970$, range $[59.9, 93.4]$, mean Chiang $\text{SE} = 1.925$ yr); GBD 2010 normative YLL gap $= 7.281$ yr. 10,000-draw MC $e_0$ 95% UI: $[78.748, 78.803]$ yr; gap 95% UI: $[7.321, 7.373]$ yr.
- **CDC PLACES / ACS (2017–2021; 19,966 tract-measure records across 9 SDOH measures, total population $8{,}354{,}301.22$):**
  deterministic total YLD $= 844{,}974.54$; 10,000-draw MC mean $= 845{,}256.68$, 95% UI: $[780{,}135.16, 913{,}496.87]$.
- **Deterministic 20-Age × 50-Cause GBD Grid (population $3{,}125{,}000$):**
  YLL $= 503{,}349.28$, comorbidity-adjusted YLD $= 191{,}372.79$, total DALY $= 694{,}722.08$ (crude rate $22{,}231.11$ per 100k); 10,000-draw MC mean $= 694{,}722.65$, 95% UI: $[685{,}689.02, 703{,}872.82]$ (`SD = 4,636.26`).

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge cases, and complete 5×5 tariff tables are in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Multi-Country EQ-5D-5L Value-Set Scoring & QALY Integration

For a health state $s = (\text{MO}, \text{SC}, \text{UA}, \text{PD}, \text{AD}) \in \{1,\dots,5\}^5$ ($5^5 = 3{,}125$ states) and additive decrement matrix $\boldsymbol{\Delta} = [\delta_{d,\ell}]$ with $\delta_{d,1} \equiv 0$:

$$U(s) = 1 - c_0\,\mathbb{I}(s \ne (1,1,1,1,1)) - \sum_{d=1}^{5} \delta_{d, s_d}$$

| Country | Primary Citation | $c_0$ | $U(11111)$ | Next-Best $\Psi_2$ | Pit State $\Psi_1 = U(55555)$ |
|---|---|---:|---:|---:|---:|
| United States | Pickard et al. (2019, *Value Health*) | 0.0 | 1.000 | 0.943 (`11112`) | $-0.573$ |
| United Kingdom (England) | Devlin et al. (2018, *Health Econ*) | 0.0 | 1.000 | 0.950 (`12111`/`11211`) | $-0.285$ |
| Germany | Ludwig et al. (2018, *PharmacoEconomics*) | 0.0 | 1.000 | 0.974 (`21111`) | $-0.661$ |

Custom monotonic additive tariffs are supported via `ValueSet::custom(...)`, which derives $(\Psi_1, \Psi_2)$ automatically.

For longitudinal utility trajectories $(t_k, u_k)$ with continuous discount rate $\rho = \ln(1 + r)$ and $\Delta t_k = t_{k+1} - t_k$:

$$\text{QALY} = \sum_{k=0}^{M-2} e^{-\rho t_k}\,\Delta t_k \Big[u_k\,\varphi_1(-\rho \Delta t_k) + (u_{k+1} - u_k)\,\psi_2(-\rho \Delta t_k)\Big]$$

where $\varphi_1(z) = (e^z - 1)/z$ and $\psi_2(z) = (z e^z - e^z + 1)/z^2$ use a 9-term Maclaurin polynomial for $|z| < 0.1$ (truncation error $< 3 \times 10^{-16}$), smoothly reducing to the undiscounted trapezoid $\frac{u_k + u_{k+1}}{2}\Delta t_k$ as $r \to 0$.

### 2. ALDVMM Multi-Component Censored/Gap Mixture MLE

Following Hernández Alava, Wailoo & Ara (2012, *Value Health*; 2014, *MDM*) and Hernández Alava & Wailoo (2015, *Stata J*), with $C$ latent Gaussian components $Y_{ic}^* \sim \mathcal{N}(\mathbf{x}_i^\top\boldsymbol{\beta}_c, \sigma_c^2)$ ($\sigma_c = e^{\eta_c}$) and multinomial logit mixing weights $\pi_{ic}(\boldsymbol{\delta})$ ($\boldsymbol{\delta}_C \equiv \mathbf{0}$, total free parameters $K = Cp + C + (C-1)q$):

$$Y_i = \begin{cases} \Psi_1 & Y_{ic}^* \le \Psi_1 \quad (\text{lower censoring}), \\ Y_{ic}^* & \Psi_1 < Y_{ic}^* < \Psi_2 \quad (\text{interior, including } y_i = \Psi_2), \\ y_{\max} & Y_{ic}^* \ge \Psi_2 \quad (\text{upper censoring + gap absorption onto } 1). \end{cases}$$

The component log-density / log-mass and mixture log-likelihood are:

$$\ln f_c(y_i) = \begin{cases} \ln\Phi\!\left(z_{ic}^{(1)}\right) & r_i = \text{L}, \\ -\eta_c - \tfrac{1}{2}\ln(2\pi) - \tfrac{1}{2}z_{ic}^2 & r_i = \text{I}, \\ \ln\bar{\Phi}\!\left(z_{ic}^{(2)}\right) & r_i = \text{U}, \end{cases} \qquad \ell(\boldsymbol{\theta}) = \sum_{i=1}^{N} \operatorname{LSE}_{c=1}^{C}\!\big(\ln \pi_{ic}(\boldsymbol{\delta}) + \ln f_c(y_i)\big)$$

with exact analytical scores weighted by posterior responsibilities $\gamma_{ic} = \exp(\ln\pi_{ic} + \ln f_c(y_i) - \ell_i)$ and Laplace continued-fraction inverse Mills ratios $\lambda^-(z_1) = \phi(z_1)/\Phi(z_1)$ and $\lambda^+(z_2) = \phi(z_2)/\bar{\Phi}(z_2)$:

$$\frac{\partial\ell_i}{\partial\boldsymbol{\beta}_c} = \gamma_{ic}\frac{\partial\ln f_c}{\partial\mu_{ic}}\mathbf{x}_i, \qquad \frac{\partial\ell_i}{\partial\eta_c} = \gamma_{ic}\frac{\partial\ln f_c}{\partial\eta_c}, \qquad \frac{\partial\ell_i}{\partial\boldsymbol{\delta}_m} = (\gamma_{im} - \pi_{im})\mathbf{w}_i.$$

- **Optimization:** Multi-start hybrid two-stage solver — censored/gap EM warm-start (exact truncated-normal conditional first/second moments + weighted normal equations + damped IRLS for $\boldsymbol{\delta}$) followed by BFGS quasi-Newton polish with Strong Wolfe zoom line search ($c_1 = 10^{-4}, c_2 = 0.9$). Components are canonicalized post-convergence by non-decreasing mean $\bar{\mu}_1 \le \dots \le \bar{\mu}_C$.
- **Expected utility & Delta-Method SEs:**
  $$\hat{E}_{ic} = \Psi_1 \Phi\!\left(z_{ic}^{(1)}\right) + y_{\max}\bar{\Phi}\!\left(z_{ic}^{(2)}\right) + \mu_{ic}\!\left(\Phi\!\left(z_{ic}^{(2)}\right) - \Phi\!\left(z_{ic}^{(1)}\right)\right) + \sigma_c\!\left(\phi\!\left(z_{ic}^{(1)}\right) - \phi\!\left(z_{ic}^{(2)}\right)\right)$$
  with analytical derivatives including the discontinuous gap jump terms $\frac{y_{\max} - \Psi_2}{\sigma_c}\phi(z_{ic}^{(2)})$ (w.r.t. $\mu_{ic}$) and $(y_{\max} - \Psi_2)z_{ic}^{(2)}\phi(z_{ic}^{(2)})$ (w.r.t. $\eta_c$).
- **Covariance estimators:** Observed negative Hessian $\mathbf{H}$ via central differences of the exact analytical gradient ($h_j = \varepsilon^{1/3}\max(1, |\hat{\theta}_j|)$), OPG meat $\mathbf{J} = \sum_i \mathbf{s}_i\mathbf{s}_i^\top$, inverse Hessian $\mathbf{H}^{-1}$, OPG $\mathbf{J}^{-1}$, asymptotic Huber–White sandwich $\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}$, and small-sample DOF-corrected sandwich $\frac{N}{N-K}\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}$ (all explicitly symmetrized).

### 3. GBD Abridged Life Tables, YLL, YLD, Comorbidity & Monte Carlo UIs

Following Murray et al. (2012, *Lancet*), Salomon et al. (2012, *Lancet*), Chiang (1984), and Arias et al. (2018, CDC USALEEP):

- **Abridged life table:** Computes ${}_{n_a}m_{x_a} = D_a/P_a$, Keyfitz/Preston separation factors ${}_{n_a}a_{x_a}$, ${}_{n_a}q_{x_a}$, $l_x$, ${}_nd_x$, ${}_nL_x$, reverse Neumaier $T_x$, and $e_x = T_x / l_x$. Analytical Chiang variance propagates $\operatorname{Var}({}_nq_x) = {}_nq_x^2(1 - {}_nq_x)/D_x$ with both classical Chiang ($\operatorname{Var}(e_\omega) = 0$) and Chiang–Silcocks / USALEEP ($\operatorname{Var}(e_\omega) = 1/(D_\omega m_\omega^2)$) modes.
- **YLL:** Uses the 23-knot GBD 2010 standard reference life table ($e^*(0) = 86.02$ yr, $e^*(105) = 1.56$ yr; piecewise linear interpolation): $\text{YLL}_{a,c} = D_{a,c}\,e^*(\tilde{x}_a)$, plus optional generalized GBD 1990 discounting and age weighting ($r, K, \beta, C$).
- **YLD & multiplicative comorbidity:** Exact analytical expected combined disability weight $\overline{\text{DW}}_a^{\text{comb}} = 1 - \prod_{c}(1 - p_{a,c}\text{DW}_c)$ evaluated via $-\operatorname{expm1}(\sum_c \ln(1 - p_{a,c}\text{DW}_c))$, proportionally attributed via $\kappa_a = \overline{\text{DW}}_a^{\text{comb}} / \sum_c p_{a,c}\text{DW}_c$ to guarantee $\sum_c \text{YLD}_{a,c}^{\text{adj}} = N_a\,\overline{\text{DW}}_a^{\text{comb}} \le N_a$. Optional synthetic-cohort microsimulation is also supported.
- **10,000-draw Monte Carlo UIs:** Moment-matched Gamma draws for deaths ($D_{a,c}^{(r)}$) and Beta draws for prevalence ($p_{a,c}^{(r)}$) and across-age shared cause disability weights ($\text{DW}_c^{(r)}$). Computes point estimate, Welford posterior mean and Bessel ($R-1$) SD, median, and Hyndman–Fan Type 7 95% UI $[Q(0.025), Q(0.975)]$ across all cause, age, and grand-total series (213 series on the 20×50 grid).

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

This compiles `target/release/qaly` using only the Rust standard library (verified with `rustc 1.101.0`, Rust 2021 edition, LTO `fat`, `codegen-units = 1`). No network access or package downloads are required.

### CLI Commands

```bash
# Self-contained synthetic demo (EQ-5D-5L, ALDVMM MLE, and GBD 10,000-draw MC)
./target/release/qaly demo

# Estimate primary model on a CSV dataset (auto-detects aldvmm/daly/eq5d/usaleep/places)
./target/release/qaly estimate --input benchmarks/data/scale.csv --output out/estimate.json --threads 8

# Run exact parity suite and write machine-readable JSON
./target/release/qaly parity --input benchmarks/data/parity.csv --output out/parity.json

# Cold + warm benchmark timing with median_ms and key estimates
./target/release/qaly bench --input benchmarks/data/scale.csv --runs 3 --threads 8 --output out/bench.json

# Utility subcommands
./target/release/qaly tariffs --country us
./target/release/qaly score --country us --state 21231
./target/release/qaly ref-lt
./target/release/qaly aldvmm --csv benchmarks/data/parity.csv --y y --x x1,x2,x3 --components 3
./target/release/qaly daly --csv benchmarks/data/daly_20x50.csv --draws 10000 --threads 8
```

### Rust Library API Example

Add `qaly-core = { path = "crates/qaly-core" }` to your `Cargo.toml`:

```rust
use qaly_core::{
    compute_daly_monte_carlo, compute_qaly_trapezoidal, fit_aldvmm,
    gbd_2010_reference_life_table, predict_aldvmm, score_state, standard_20_age_groups,
    AldvmmConfig, CauseAgeInput, CountryTariff, HealthState, Matrix, MonteCarloConfig,
    QalyResult, QalyTrajectory, ValueSet,
};

fn main() -> QalyResult<()> {
    // 1. EQ-5D-5L scoring (US Pickard et al. 2019) & discounted QALY integration
    let us = ValueSet::for_country(CountryTariff::UnitedStates);
    let u = score_state(HealthState::from_code(21231)?, &us); // 0.738
    let traj = QalyTrajectory {
        times_years: vec![0.0, 0.5, 1.0, 2.0],
        utilities: vec![u, 0.80, 0.85, 0.90],
    };
    let qaly_3pct = compute_qaly_trapezoidal(&traj, 0.03)?;
    println!("U(21231) = {u:.3}, discounted QALY (3%) = {qaly_3pct:.6}");

    // 2. ALDVMM MLE with structural gap bounds (Psi_1 = -0.573, Psi_2 = 0.943)
    let (psi1, psi2) = us.aldvmm_bounds();
    let cfg = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(psi1),
        upper_gap_limit: psi2,
        n_restarts: 5,
        ..AldvmmConfig::default()
    };
    // Assuming observed utilities `y: Vec<f64>` and design matrices `x: Matrix`, `w: Matrix`:
    // let fit = fit_aldvmm(&y, &x, &w, &cfg)?;
    // let pred = predict_aldvmm(&fit, &x, &w, true)?; // includes Delta-Method SEs

    // 3. GBD 2010 DALY + 10,000-draw Monte Carlo UIs
    let age_groups = standard_20_age_groups();
    let ref_lt = gbd_2010_reference_life_table();
    let inputs = vec![CauseAgeInput {
        cause_id: 0,
        cause_name: "ExampleCause".to_string(),
        age_index: 12,
        population: 200_000.0,
        deaths: 120.0,
        deaths_se: 10.95,
        prevalence: 0.08,
        prevalence_se: 0.005,
        disability_weight: 0.15,
        disability_weight_se: 0.02,
        mean_age_at_death: None,
        remaining_le_se: 0.0,
    }];
    let mc = compute_daly_monte_carlo(&age_groups, &inputs, &ref_lt, MonteCarloConfig::default(), None)?;
    println!(
        "DALY = {:.2} (95% UI: [{:.2}, {:.2}])",
        mc.total_daly.point, mc.total_daly.ui_lower_95, mc.total_daly.ui_upper_95
    );
    Ok(())
}
```

*(For a runnable end-to-end call to `fit_aldvmm` and `predict_aldvmm`, see [`crates/qaly-cli/src/main.rs`](crates/qaly-cli/src/main.rs) and [`crates/qaly-core/tests/integration_tests.rs`](crates/qaly-core/tests/integration_tests.rs).)*

### Zero-Dependency Wrappers for Python, R, and Stata

Economics and health-economics users can invoke the compiled `qaly` binary (`cargo build --release`) directly from Python, R, or Stata with zero additional Rust crates or compilation toolchains. Each wrapper auto-discovers `qaly` from `QALY_BIN`, `CARGO_TARGET_DIR`, `./target/release/qaly`, or `PATH`, marshals in-memory data via temporary CSV/JSON at full IEEE-754 double precision, and returns native objects.

#### Python ([`wrappers/python/qaly_py.py`](wrappers/python/qaly_py.py))

Requires only the Python standard library and `numpy` (`pandas.DataFrame` inputs are also accepted via duck typing). Returns typed dataclasses (`AldvmmResult`, `DalyResult`, `Eq5dResult`) backed by `numpy.ndarray` (`float64`).

```python
from wrappers.python.qaly_py import compute_daly, fit_aldvmm, score_eq5d, summarize_eq5d

# Single-state and batch EQ-5D-5L scoring
u = score_eq5d(21231, country="us")        # 0.738
eq = summarize_eq5d([11111, 21231, 55555]) # eq.means -> NumPy array [US, UK, DE]

# 3-component ALDVMM MLE from CSV or directly from NumPy arrays: fit_aldvmm(y, X, W)
fit = fit_aldvmm(csv_path="benchmarks/data/parity.csv", components=3, restarts=5, threads=4)
print(fit.summary())
# fit.theta, fit.betas, fit.deltas, fit.std_errors_sandwich_dof -> np.ndarray

# GBD 20x50 DALY + Monte Carlo 95% UIs
daly = compute_daly(csv_path="benchmarks/data/daly_20x50.csv", draws=1000, threads=4)
```

Run built-in doctests or the end-to-end example:

```bash
python3 -m doctest -v wrappers/python/qaly_py.py
python3 wrappers/python/qaly_py.py
```

#### R ([`wrappers/r/qaly.R`](wrappers/r/qaly.R))

Uses `data.table::fwrite` for fast CSV marshaling and includes an embedded base-R RFC 8259 JSON parser (using `jsonlite` when available, zero extra CRAN installs required). Returns tidy S3 lists and `data.frame`s (`coefficients`, `glance`, `by_cause`, `monte_carlo`).

```r
source("wrappers/r/qaly.R")

qaly_score(21231, country = "us")  # 0.738
df <- data.table::fread("benchmarks/data/parity.csv")
fit <- qaly_aldvmm(df, y = "y", x = c("x1", "x2", "x3"), w = c("w1", "w2"),
                   components = 3L, restarts = 5L, threads = 4L)
print(fit)            # tidy coefficient table
head(fit$coefficients) # data.frame with Hessian, sandwich, and DOF-sandwich SEs

daly_df <- data.table::fread("benchmarks/data/daly_20x50.csv")
daly <- qaly_daly(daly_df, draws = 1000L, threads = 4L)
head(daly$by_cause)
```

#### Stata ([`wrappers/stata/qaly.ado`](wrappers/stata/qaly.ado))

Drop `wrappers/stata` onto your `adopath` (zero SSC packages required; JSON parsing runs in built-in Mata). Marshals the active estimation sample via `export delimited` + `shell` and posts standard `e()` estimation results for ALDVMM (compatible with `ereturn display`, `_b[]`, `_se[]`) and `r()` scalars/matrices for DALY and EQ-5D-5L.

```stata
adopath ++ "wrappers/stata"

* 1. ALDVMM MLE -> posts e(b), e(V), e(ll), e(aic), e(bic), e(betas), e(sigmas), e(deltas), e(se_sandwich_dof)
import delimited "benchmarks/data/parity.csv", clear
qaly y x1 x2 x3, prob(w1 w2) components(3) country(us) restarts(5) threads(4)
ereturn list

* 2. GBD DALY + Monte Carlo UIs -> posts r(total_yll), r(total_yld), r(total_daly), r(daly_ui_lower_95), r(by_cause)
import delimited "benchmarks/data/daly_20x50.csv", clear
qaly, mode(daly) draws(1000) threads(4)
return list

* 3. EQ-5D-5L single-state score & batch summary -> posts r(utility) / r(us_mean), r(uk_mean), r(de_mean)
qaly, mode(score) state(21231) country(us)
```

---

## Numerical Parity & Verification

### Cross-Engine Parity Summary (Rust, Python 3.12, R 4.6.2, StataNow 19.5 SE)

- **Rust vs. Python 3.12.3 NumPy/SciPy (`benchmarks/parity_summary.json`):** **73 / 73 checks PASSED** (`all_passed: true`).
- **Four-engine cross-verification (`benchmarks/results.json`):** All four engines agree well inside target tolerances across EQ-5D-5L, QALY AUC, Chiang abridged life tables, GBD 20×50 deterministic DALY, `parity.csv`, and `scale.csv`.

| Check | Comparison | `max_abs_diff` | Target Tolerance | Status |
|---|---|---:|---:|---|
| EQ-5D-5L probes (US, UK, DE) & QALY AUC (0%, 3%) | Rust / R 4.6.2 / StataNow vs. Python | `0.0` | `<= 1e-10` | PASS |
| EQ-5D-5L 3,125-state means (US / UK / DE) | Rust vs. Python | `4.996e-16` | `<= 1e-10` | PASS |
| Abridged life table (20 groups: $e_x$ / $\text{SE}(e_x)$) | Rust vs. Python | `1.421e-14` / `1.388e-17` | `<= 1e-10` | PASS |
| Abridged life table (20 groups: $e_x$ / $\text{SE}(e_x)$) | R 4.6.2 / StataNow vs. Python | `0.0` / `1.388e-17` | `<= 1e-10` | PASS |
| GBD 20×50 deterministic totals / per-cause YLL & YLD | Rust vs. Python | `0.0` / `3.638e-12` | `<= 1e-10` | PASS |
| GBD 20×50 deterministic total DALY | R 4.6.2 vs. Python / StataNow vs. Python | `2.328e-10` (`3.351e-16` rel.) | `<= 1e-10` rel. | PASS |
| Real CDC USALEEP $e_0$ mean / PLACES total YLD | Rust vs. Python | `1.847e-13` / `0.0` | `<= 1e-10` | PASS |
| ALDVMM `parity.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust vs. Python | `1.137e-13` / `1.329e-11` / `2.081e-12` | `<= 1e-7` | PASS |
| ALDVMM `parity.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | R 4.6.2 vs. Python | `1.137e-12` / `8.649e-14` / `3.651e-12` | `<= 1e-7` | PASS |
| ALDVMM `parity.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | StataNow vs. Python | `1.137e-12` / `8.704e-14` / `3.331e-12` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`b2`) vs. Python (`b2`) | `0.0` / `8.971e-14` / `2.937e-13` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`m5`) vs. R 4.6.2 (`m5`) | `5.821e-11` / `1.110e-16` / `2.857e-13` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`mm4`) vs. StataNow (`mm4`) | `6.003e-11` / `2.498e-16` / `4.912e-13` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`m4`) vs. Python (`m4`) | `3.638e-12` / `3.388e-13` / `2.424e-13` | `<= 1e-7` | PASS |

**Cross-architecture Rust determinism (`scale.csv` across `mm4`, `m5`, `m4`, `ms5`):** `0.0` difference on $\ell(\hat{\boldsymbol{\theta}})$, `<= 2.220e-16` on $\hat{\boldsymbol{\theta}}$, and `<= 1.646e-13` on DOF-corrected sandwich SEs (`mm4` vs. `m5` and `mm4` vs. `m4` are bit-for-bit `0.0` across all three metrics).

### Running Local CI & Parity Checks

All CI is 100% local (zero `.github/workflows/` files). Run the 4-gate ship check:

```bash
bash scripts/verify.sh
```

Gates executed by `scripts/verify.sh`:
1. Confirm zero files exist under `.github/workflows/`.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` (51 tests across CLI, core verification, and Stage 7 audit regressions).

To regenerate the Rust-vs-Python parity table locally:

```bash
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** Multi-core ALDVMM MLE (**2.23x–7.26x** faster than vectorized NumPy/SciPy on the same host; **5.93x** faster than R 4.6.2 on `m5`; **13.27x** faster than StataNow 19.5 SE on `mm4`), large-scale Monte Carlo UI propagation (**4.94x–9.73x** vs. NumPy/SciPy), and resident memory (**6.41x–15.97x** lower RSS than Python on `b2`).
- **Single-core vs. multi-core scaling:** On 1 thread on `b2`, `daly_20x50_mc10k` runs in `868.12 ms` versus NumPy's `741.48 ms` (**0.85x**) because NumPy's C-level SIMD vectorized Gamma/Beta draws outperform scalar per-draw loops on a compact 20×50 grid; `scale.csv` runs in `6,951.48 ms` versus BLAS-backed NumPy/SciPy's `7,727.95 ms` (**1.11x**). Enabling `std::thread::scope` across 16 threads flips these to **4.94x** (`150.01 ms`) and **7.26x** (`1,064.05 ms`), respectively, while preserving bit-exact reproducibility across thread counts.
- **Thermal variance on fanless laptops:** On fanless `m4` (MacBook Air M4), `scale.csv` Rust warm runs ranged from `1,416.81 ms` to `2,014.50 ms` (median `1,820.09 ms`), reflecting thermal throttling compared to actively cooled `b2` and `ms5` (`[606.41, 744.67, 599.83] ms`).
- **No BLAS/LAPACK:** Pure Rust dense LU/Cholesky excels for ALDVMM workloads where $N \gg K$ ($K \approx 20\text{--}60$ parameters) because row-wise likelihood and gradient evaluations dominate $K^3$ factorization. Very high-dimensional Hessians ($K > 500$) would favor vendor BLAS/LAPACK.
- **Structural gap validation & exact $\Psi_2$:** Observations strictly inside the forbidden gap $(\Psi_2 + \tau, y_{\max} - \tau)$ return `QalyError::InvalidParameter` unless gap-free Tobit mode ($\Psi_2 = y_{\max}$) is explicitly configured. Discrete next-best states sitting exactly at $y_i = \Psi_2$ (e.g., US `11112` at `0.943`) are classified as Interior, matching Hernández Alava & Wailoo (2015).
- **Non-convex mixture likelihood:** Default `--restarts 5` reliably finds the global mode on well-separated components; severely overlapping mixtures or small samples may benefit from increasing `--restarts`.
- **Tariff coverage & `results.json` schema note:** Built-in national tariffs cover US, UK/England, and Germany (other countries require `ValueSet::custom`). In `benchmarks/results.json`, `rust_b2` and `rust_parity` are `null`; the full 6-workload `b2` Rust timings and 73-check parity suite live in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), paired with the exact same `python_b2` run.

---

## Repository Layout

```text
qaly-rs/
├── Cargo.toml                  # Workspace manifest (opt-level 3, fat LTO, codegen-units = 1)
├── crates/
│   ├── qaly-core/              # Pure std library: eq5d, aldvmm, gbd, linalg, rng, io, error
│   └── qaly-cli/               # Zero-dep CLI binary `qaly` (estimate, parity, bench, demo, ...)
├── wrappers/
│   ├── python/qaly_py.py       # Zero-extra-crate Python/NumPy wrapper + doctests
│   ├── r/qaly.R                # Tidy R wrapper using data.table::fwrite + base JSON fallback
│   └── stata/qaly.ado          # Stata e()/r() wrapper via temporary CSV, shell, and Mata
├── docs/
│   ├── MATH_SPEC.md            # Complete derivations, tariff tables, edge cases, complexity
│   ├── DATA_PROVENANCE.md      # CDC USALEEP & PLACES/ACS schemas, row counts, citations
│   └── AUDIT_REPORT.md         # Stage 7 adversarial audit & fairness fixes
├── benchmarks/
│   ├── bench_python.py         # Python NumPy/SciPy reference benchmark
│   ├── bench_r.R               # R 4.6.2 reference benchmark
│   ├── bench_stata.do          # StataNow 19.5 SE reference benchmark
│   ├── compare_parity.py       # Automated 73-check cross-engine parity verifier
│   ├── results.json            # Live fleet benchmark output (all 4 engines, rc=0)
│   └── parity_summary.json     # Live b2 Rust-vs-Python parity & 1T/multi-core timings
└── scripts/
    └── verify.sh               # 4-gate local CI script
```

---

## References

1. **Pickard AS, Law EH, Jiang R, Pullenayegum E, Shaw JW, Xie F, Oppe M, Boye KS, Chapman RH, Gong CL, Balch A, Busschbach JJV.** (2019). United States Valuation of EQ-5D-5L Health States Using an International Protocol. *Value in Health*, 22(8): 931–941. doi:10.1016/j.jval.2019.02.009.
2. **Devlin NJ, Shah KK, Feng Y, Mulhern B, van Hout B.** (2018). Valuing health-related quality of life: An EQ-5D-5L value set for England. *Health Economics*, 27(1): 7–22. doi:10.1002/hec.3564.
3. **Ludwig K, Graf von der Schulenburg JM, Greiner W.** (2018). German Value Set for the EQ-5D-5L. *PharmacoEconomics*, 36(6): 663–674. doi:10.1007/s40273-018-0615-8.
4. **Hernández Alava M, Wailoo AJ, Ara R.** (2012). Tails from the Peak District: Adjusted Limited Dependent Variable Mixture Models of EQ-5D Questionnaire Health State Utility Values. *Value in Health*, 15(3): 550–561. doi:10.1016/j.jval.2011.12.014.
5. **Hernández Alava M, Wailoo A, Wolfe F, Michaud K.** (2014). A Comparison of Direct and Indirect Methods for the Estimation of Health Utilities from Clinical Outcomes. *Medical Decision Making*, 34(7): 919–930. doi:10.1177/0272989X13500720.
6. **Hernández Alava M, Wailoo A.** (2015). Fitting adjusted limited dependent variable mixture models to EQ-5D. *The Stata Journal*, 15(3): 737–750. doi:10.1177/1536867X1501500307.
7. **Murray CJL, Vos T, Lozano R, Naghavi M, Flaxman AD, Michaud C, et al.** (2012). Disability-adjusted life years (DALYs) for 291 diseases and injuries in 21 regions, 1990–2010: a systematic analysis for the Global Burden of Disease Study 2010. *The Lancet*, 380(9859): 2197–2223. doi:10.1016/S0140-6736(12)61689-4.
8. **Salomon JA, Vos T, Hogan DR, Gagnon M, Naghavi M, Mokdad A, et al.** (2012). Common values in assessing health outcomes from disease and injury: disability weights measurement study for the Global Burden of Disease Study 2010. *The Lancet*, 380(9859): 2129–2143.
9. **Chiang CL.** (1984). *The Life Table and Its Applications.* Krieger Publishing.
10. **Arias E, Escobedo LA, Kennedy J, Fu C, Cisewski J.** (2018). U.S. Small-Area Life Expectancy Estimates Project: Methodology and Results Summary. *Vital and Health Statistics*, Series 2, No. 181. NCHS/CDC.

## License

MIT — see [`LICENSE`](LICENSE).
