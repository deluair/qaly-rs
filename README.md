# `qaly-rs`

**Health Utility Mapping (EQ-5D-5L, ALDVMM Mixture MLE) & GBD Burden of Disease (YLL/YLD/DALY) in Pure Base Rust**

`qaly-rs` (`qaly-core` / `qaly-cli`, binary `qaly`) is a zero-dependency (`std`-only), `#![forbid(unsafe_code)]`, IEEE-754 `f64` computational health economics and epidemiological burden-of-disease crate. It implements multi-country EQ-5D-5L value-set scoring and QALY integration, the Adjusted Limited Dependent Variable Mixture Model (ALDVMM) with analytical gradients and Huber–White sandwich inference, and Global Burden of Disease (GBD) abridged period life tables, YLL/YLD/DALY aggregation, multiplicative comorbidity adjustment, and 10,000-draw Monte Carlo uncertainty intervals (UIs).

---

## Why Pure Base Rust?

Health-state utility distributions break standard regression estimators. EQ-5D-5L utilities exhibit:
- a point mass at full health ($y = 1$),
- a **discrete structural gap** $(\Psi_2, 1)$ where no valid health state exists (e.g., $(0.943, 1)$ under the US Pickard et al. 2019 value set),
- pronounced left-skewness and multimodality across clinical severity clusters, and
- worse-than-dead valuations bounded below at $\Psi_1 < 0$ ($-0.573$ US, $-0.285$ UK, $-0.661$ Germany).

Linear OLS yields biased predictions outside feasible utility support and misses the discontinuous jump across $(\Psi_2, 1)$; single-component Tobit cannot separate healthy and severely impaired sub-populations. On the empirical parity sample (`parity.csv`, $N = 2{,}000$), a 3-component ALDVMM attains $\ell = -959.680$ versus native StataNow `tobit` $\ell = -1{,}411.078$ ($\Delta\ell = +451.40$).

Meanwhile, reproducible health technology assessments (NICE, ICER) and national GBD pipelines routinely suffer from dependency drift across BLAS/LAPACK builds, Python environments, R CRAN snapshots, and proprietary Stata licenses. `qaly-rs` removes that entire dependency surface:

- **Zero external dependencies:** `crates/qaly-core/Cargo.toml` has an empty `[dependencies]` table (`std` only); `crates/qaly-cli/Cargo.toml` depends solely on `qaly-core` (with zero-dependency CLI argument, CSV, and JSON parsers in `std`).
- **Memory & error safety:** `#![forbid(unsafe_code)]` across both crates; zero `unwrap()`, `expect()`, or `panic!` calls in library or CLI source (`Result<T, QalyError>` throughout).
- **Numerical rigor:** Neumaier compensated summation, Welford single-pass moments (Bessel $N-1$ correction), log-sum-exp, Cody rational Chebyshev `erfc`, Laplace continued-fraction inverse Mills ratios for $|z| > 8$ (preventing `0/0` NaNs even at $|z| = 100$), 9-term Maclaurin stabilization for discounted QALYs, and partial-pivoting LU / Cholesky linear solvers.
- **Deterministic multi-core parallelism:** Work-stealing-free static chunking over `std::thread::scope`, with per-draw `SplitMix64` $\to$ `Xoshiro256++` RNG substreams keyed on `(master_seed, draw_index)` for bit-exact Monte Carlo outputs across any thread count.

---

## Live Measured Benchmarks

All cross-architecture and cross-engine figures below come directly from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc: 2026-12-29T17:19:00Z`; diagnostics exit codes: `primary_rc: 0`, `r_rc: 0`, `stata_rc: 0`, `m4_rc: 0`, `ms5_rc: 0`). Because `rust_b2` and `rust_parity` are `null` in `benchmarks/results.json`, the same-host `b2` Rust timings and 73-check Rust-vs-Python parity suite are reported separately from [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), which pairs with the exact `python_b2` run in `benchmarks/results.json`. No figures are extrapolated or fabricated.

### A. Cross-Architecture & Cross-Engine Scale Benchmark (`scale.csv`)

Workload: **3-component ALDVMM MLE**, $N = 25{,}000$, $p = 4$, $q = 3$, $K = 21$, 5 seeded EM+BFGS restarts (`em_max_iter = 150`, `em_tol = 1e-7`, `bfgs_max_iter = 500`), US bounds $\Psi_1 = -0.573, \Psi_2 = 0.943$.

| Host | Engine | Threads | Warm Runs (ms) | Warm Median (ms) | Cold (ms) | I/O (ms) | Same-Host Speedup |
|---|---|---:|---|---:|---:|---:|---:|
| **`mm4`** (Mac Mini M4) | Rust `qaly` | 10 | `[956.85, 998.50, 997.46]` | **997.46** | 1,024.05 | 43.25 | **22.79x** vs. StataNow |
| **`mm4`** (Mac Mini M4) | StataNow 19.5 SE¹ | SE | `[22731]` (1 full run) | 22,731 | — | — | baseline |
| **`m5`** (MacBook Air M5) | Rust `qaly` | 10 | `[686.63, 709.33, 697.09]` | **697.09** | 689.51 | 27.62 | **8.77x** vs. R 4.6.2 |
| **`m5`** (MacBook Air M5) | R 4.6.2 (2026-10-29)² | 1 | `[6092, 6142, 6111]` | 6,111.00 | 6,095 | 3.00 | baseline |
| **`m4`** (MacBook Air M4) | Rust `qaly` | 10 | `[816.50, 844.77, 843.65]` | **843.65** | 812.15 | 19.40 | **4.62x** vs. Python |
| **`m4`** (MacBook Air M4) | Python 3.12.13 NumPy/SciPy³ | BLAS | `[3894.71, 3894.73, 3897.47]` | 3,894.73 | 3,897.35 | 2.64 | baseline (303.80 MB RSS) |
| **`ms5`** (Apple Silicon) | Rust `qaly` | 18 | `[524.58, 515.77, 514.62]` | **515.77** | 502.67 | 13.88 | **5.90x** vs. 1T Rust |
| **`b2`** (AMD Ryzen 7 6800H) | Python 3.12.3 NumPy/SciPy⁴ | BLAS | `[16088.12, 11290.10, 9423.65]` | 11,290.10 | 16,103.47 | 15.34 | baseline (231.25 MB RSS) |

*Single-thread vs. multi-core `rust_*` scaling on `scale.csv` in `benchmarks/results.json`:* `mm4` `3,709.62 ms` (1T) $\to$ `997.46 ms` (10T, **3.72x**); `m5` `3,104.39 ms` (1T) $\to$ `697.09 ms` (10T, **4.45x**); `m4` `3,577.78 ms` (1T) $\to$ `843.65 ms` (10T, **4.24x**); `ms5` `3,043.87 ms` (1T) $\to$ `515.77 ms` (18T, **5.90x**).

¹ *StataNow 19.5 SE (`mm4`) ran 1 full $N = 25{,}000$, 5-restart iteration (no row cap) instead of 3 repeats to stay within the Stata SE 60s timeout; it reported `converged: false` on `scale.csv` despite reaching `grad_inf_norm = 3.09e-11` (`ll = -12335.358683828754`) and matching Rust $\hat{\boldsymbol{\theta}}$ to `2.220e-16`. Additional `mm4` StataNow 19.5 SE timings in `benchmarks/results.json`: `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) = **1,194 ms** (`converged: true`, `ll = -959.6801659371527`, vs. native `tobit` `ll = -1411.0782381852437`, $\Delta\ell = +451.40$); EQ-5D-5L 3,125 states $\times$ 3 countries = **3 ms** (runs `[3, 3, 4]`); GBD 20×50 DALY + 10,000 MC UIs (all 213 series) = **2,622 ms** (runs `[2622, 2620, 2635]`).*

² *Additional `m5` R 4.6.2 timings in `benchmarks/results.json`: `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) = **552 ms** (`cold_ms = 556`, `io_ms = 4.00`, `converged: true`, `ll = -959.6801659371527`); EQ-5D-5L 3,125 states $\times$ 3 countries = **1 ms** (runs `[2, 1, 0]`); GBD 20×50 DALY + 10,000 MC UIs (all 213 series) = **1,005 ms** (1 run).*

³ *Python 3.12.13 (`m4`) reported `converged: false` on `scale.csv` (`grad_inf_norm = 1.98e-8`, slightly above SciPy's `1e-8` tolerance) and `parity.csv` (`422.66 ms`, `grad_inf_norm = 2.69e-8`), while matching Rust $\hat{\boldsymbol{\theta}}$ to `3.388e-13` and $\ell$ to `1.819e-12` on `scale.csv`.*

⁴ *In `benchmarks/results.json`, `rust_b2` and `rust_parity` are `null`. Same-host `b2` Rust timings and parity comparisons are given in Table B from [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json), paired against the identical `python_b2` measurements.*

### B. Full 6-Workload Same-Host Suite on `b2` (AMD Ryzen 7 6800H, 8C/16T)

Source: [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) paired with `python_b2` in [`benchmarks/results.json`](benchmarks/results.json). Every workload executes identical algorithms, restart counts, multiplicative comorbidity attribution, and 213-series Hyndman–Fan Type 7 quantile summaries.

| Workload | Rust Multi-Core (ms) | Rust 1-Thread (ms) | Python 3.12.3 NumPy/SciPy (ms) | Speedup (Multi / 1T) | Rust RSS (MB) |
|---|---:|---:|---:|---:|---:|
| ALDVMM `parity.csv` ($N=2{,}000$, $C=3$, 5 restarts) | **118.11** | — | 1,446.62 | **12.25x** | 14.38 |
| ALDVMM `scale.csv` ($N=25{,}000$, $C=3$, 5 restarts) | **1,074.73** | 5,952.13 | 11,290.10 | **10.51x** / **1.90x** | 22.30 |
| EQ-5D-5L 3,125 canonical states (US, UK, DE) | **0.084** | — | 0.700 | **8.36x** | 14.38 |
| GBD 20×50 DALY + 10,000 MC UIs (all 213 series) | **81.93** | 488.62 | 1,680.10 | **20.51x** / **3.44x** | 52.27 |
| Real CDC USALEEP (20,000 tracts × 10,000 MC draws) | **155.51** | — | 3,164.23 | **20.35x** | 14.38 |
| Real CDC PLACES/ACS (19,966 rows + 10,000 MC draws) | **3.60** | — | 17.10 | **4.75x** | 15.08 |

Peak RSS on `b2`: **231.25 MB** for Python NumPy/SciPy versus **52.27 MB** max (**4.42x** lower) and **14.38 MB** min (**16.08x** lower) for Rust.

### C. Empirical Public-Health & Deterministic GBD Outputs

Real CDC datasets documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) (kept out of git when $> 500\text{ KB}$) plus the 20×50 GBD benchmark ([`benchmarks/results.json`](benchmarks/results.json)):

- **CDC/NCHS USALEEP (2010–2015; 20,000 US Census tracts across 14 states):**
  mean $e_0 = 78.776\text{ yr}$ ($\text{SD} = 3.970$, range $[59.9, 93.4]$, mean Chiang $\text{SE} = 1.925\text{ yr}$); GBD 2010 normative YLL gap $= 7.281\text{ yr}$. 10,000-draw MC $e_0$ 95% UI: $[78.748, 78.803]\text{ yr}$; gap 95% UI: $[7.321, 7.373]\text{ yr}$.
- **CDC PLACES / ACS (2017–2021; 19,966 clean tract-measure records across 9 SDOH measures, total population $8{,}354{,}301.22$):**
  deterministic total YLD $= 844{,}974.54$; 10,000-draw MC mean $= 845{,}256.68$, 95% UI: $[780{,}135.16, 913{,}496.87]$.
- **Deterministic 20-Age × 50-Cause GBD Grid (population $3{,}125{,}000$):**
  YLL $= 503{,}349.28$, comorbidity-adjusted YLD $= 191{,}372.79$, total DALY $= 694{,}722.08$ (crude rate $22{,}231.11$ per 100k); 10,000-draw MC mean $= 694{,}722.65$, 95% UI: $[685{,}689.02, 703{,}872.82]$ ($\text{SD} = 4{,}636.26$).

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, edge-case guards, and full $5 \times 5$ country tariff tables are in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Multi-Country EQ-5D-5L Value-Set Scoring & QALY Integration

For health state $s = (\text{MO}, \text{SC}, \text{UA}, \text{PD}, \text{AD}) \in \{1,\dots,5\}^5$ ($5^5 = 3{,}125$ canonical states) and additive decrement matrix $\boldsymbol{\Delta} = [\delta_{d,\ell}]$ with $\delta_{d,1} \equiv 0$:

$$U(s) = 1 - c_0\,\mathbb{I}(s \ne (1,1,1,1,1)) - \sum_{d=1}^{5} \delta_{d, s_d}$$

| Country | Primary Citation | $c_0$ | $U(11111)$ | Next-Best $\Psi_2$ | Pit State $\Psi_1 = U(55555)$ |
|---|---|---:|---:|---:|---:|
| United States | Pickard et al. (2019, *Value Health* 22(8): 931–941) | 0.0 | 1.000 | 0.943 (`11112`) | $-0.573$ |
| United Kingdom (England) | Devlin et al. (2018, *Health Econ* 27(1): 7–22) | 0.0 | 1.000 | 0.950 (`12111`/`11211`) | $-0.285$ |
| Germany | Ludwig, Graf von der Schulenburg & Greiner (2018, *PharmacoEconomics* 36(6): 663–674) | 0.0 | 1.000 | 0.974 (`21111`) | $-0.661$ |

Custom monotonic additive tariffs are supported via `ValueSet::custom(...)`, which derives $(\Psi_1, \Psi_2)$ automatically.

For longitudinal utility trajectories $(t_k, u_k)$ with continuous discount rate $\rho = \ln(1 + r)$ and $\Delta t_k = t_{k+1} - t_k$:

$$\text{QALY} = \sum_{k=0}^{M-2} e^{-\rho t_k}\,\Delta t_k \Big[u_k\,\varphi_1(-\rho \Delta t_k) + (u_{k+1} - u_k)\,\psi_2(-\rho \Delta t_k)\Big]$$

where $\varphi_1(z) = (e^z - 1)/z$ and $\psi_2(z) = (z e^z - e^z + 1)/z^2$ evaluate via a 9-term Maclaurin polynomial for $|z| < 0.1$ (truncation error $< 3 \times 10^{-16}$), smoothly reducing to the undiscounted trapezoid $\frac{u_k + u_{k+1}}{2}\Delta t_k$ as $r \to 0$.

### 2. ALDVMM Multi-Component Censored/Gap Mixture MLE

Following Hernández Alava, Wailoo & Ara (2012, *Value Health* 15(3): 550–561), Hernández Alava et al. (2014, *Med Decis Making* 34(7): 919–930), and Hernández Alava & Wailoo (2015, *Stata J* 15(3): 737–750), with $C$ latent Gaussian components $Y_{ic}^* \sim \mathcal{N}(\mathbf{x}_i^\top\boldsymbol{\beta}_c, \sigma_c^2)$ ($\sigma_c = e^{\eta_c}$) and multinomial logit mixing weights $\pi_{ic}(\boldsymbol{\delta})$ ($\boldsymbol{\delta}_C \equiv \mathbf{0}$, total free parameters $K = Cp + C + (C-1)q$):

$$Y_i = \begin{cases} \Psi_1 & Y_{ic}^* \le \Psi_1 \quad (\text{lower censoring}), \\ Y_{ic}^* & \Psi_1 < Y_{ic}^* < \Psi_2 \quad (\text{interior, including } y_i = \Psi_2), \\ y_{\max} & Y_{ic}^* \ge \Psi_2 \quad (\text{upper censoring + gap absorption onto } 1). \end{cases}$$

With standardized thresholds $z_{ic}^{(1)} = (\Psi_1 - \mu_{ic})/\sigma_c$, $z_{ic} = (y_i - \mu_{ic})/\sigma_c$, and $z_{ic}^{(2)} = (\Psi_2 - \mu_{ic})/\sigma_c$, the component log-density / log-mass and mixture log-likelihood are:

$$\ln f_c(y_i) = \begin{cases} \ln\Phi\!\left(z_{ic}^{(1)}\right) & r_i = \text{L}, \\ -\eta_c - \tfrac{1}{2}\ln(2\pi) - \tfrac{1}{2}z_{ic}^2 & r_i = \text{I}, \\ \ln\bar{\Phi}\!\left(z_{ic}^{(2)}\right) & r_i = \text{U}, \end{cases} \qquad \ell(\boldsymbol{\theta}) = \sum_{i=1}^{N} \operatorname{LSE}_{c=1}^{C}\!\big(\ln \pi_{ic}(\boldsymbol{\delta}) + \ln f_c(y_i)\big)$$

with exact analytical scores weighted by posterior responsibilities $\gamma_{ic} = \exp(\ln\pi_{ic} + \ln f_c(y_i) - \ell_i)$ and Laplace continued-fraction inverse Mills ratios $\lambda^-(z_1) = \phi(z_1)/\Phi(z_1)$ and $\lambda^+(z_2) = \phi(z_2)/\bar{\Phi}(z_2)$:

$$\frac{\partial\ell_i}{\partial\boldsymbol{\beta}_c} = \gamma_{ic}\frac{\partial\ln f_c}{\partial\mu_{ic}}\mathbf{x}_i, \qquad \frac{\partial\ell_i}{\partial\eta_c} = \gamma_{ic}\frac{\partial\ln f_c}{\partial\eta_c}, \qquad \frac{\partial\ell_i}{\partial\boldsymbol{\delta}_m} = (\gamma_{im} - \pi_{im})\mathbf{w}_i.$$

- **Two-stage optimization:** Multi-start hybrid solver — censored/gap EM warm-start (exact truncated-normal conditional first and second moments + weighted normal equations + damped IRLS for $\boldsymbol{\delta}$) followed by BFGS quasi-Newton polish with Strong Wolfe zoom line search ($c_1 = 10^{-4}, c_2 = 0.9$). Post-convergence, components are canonicalized in non-decreasing latent mean order $\bar{\mu}_1 \le \dots \le \bar{\mu}_C$.
- **Expected utility & Delta-Method SEs:**
  $$\hat{E}_{ic} = \Psi_1 \Phi\!\left(z_{ic}^{(1)}\right) + y_{\max}\bar{\Phi}\!\left(z_{ic}^{(2)}\right) + \mu_{ic}\!\left(\Phi\!\left(z_{ic}^{(2)}\right) - \Phi\!\left(z_{ic}^{(1)}\right)\right) + \sigma_c\!\left(\phi\!\left(z_{ic}^{(1)}\right) - \phi\!\left(z_{ic}^{(2)}\right)\right)$$
  with analytical derivatives incorporating the discontinuous structural-gap jump terms $\frac{y_{\max} - \Psi_2}{\sigma_c}\phi(z_{ic}^{(2)})$ (w.r.t. $\mu_{ic}$) and $(y_{\max} - \Psi_2)z_{ic}^{(2)}\phi(z_{ic}^{(2)})$ (w.r.t. $\eta_c$).
- **Covariance estimators:** Observed negative Hessian $\mathbf{H}$ via central finite differences of the analytical gradient ($h_j = \varepsilon^{1/3}\max(1, |\hat{\theta}_j|)$), OPG meat $\mathbf{J} = \sum_i \mathbf{s}_i\mathbf{s}_i^\top$, inverse Hessian $\mathbf{H}^{-1}$, OPG $\mathbf{J}^{-1}$, asymptotic Huber–White sandwich $\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}$, and small-sample DOF-corrected sandwich $\frac{N}{N-K}\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}$ (all explicitly symmetrized).

### 3. GBD Abridged Life Tables, YLL, YLD, Comorbidity & Monte Carlo UIs

Following Murray et al. (2012, *The Lancet* 380(9859): 2197–2223), Salomon et al. (2012, *The Lancet* 380(9859): 2129–2143), Chiang (1984), and Arias et al. (2018, CDC NCHS USALEEP):

- **Abridged period life table:** Computes ${}_{n_a}m_{x_a} = D_a/P_a$, Keyfitz/Preston separation factors ${}_{n_a}a_{x_a}$, ${}_{n_a}q_{x_a}$, $l_x$, ${}_nd_x$, ${}_nL_x$, reverse Neumaier $T_x$, and $e_x = T_x / l_x$. Analytical Chiang variance propagates $\operatorname{Var}({}_nq_x) = {}_nq_x^2(1 - {}_nq_x)/D_x$ under both strict Chiang ($\operatorname{Var}(e_\omega) = 0$) and Chiang–Silcocks / USALEEP ($\operatorname{Var}(e_\omega) = 1/(D_\omega m_\omega^2)$) modes.
- **YLL:** Evaluates the 23-knot GBD 2010 standard reference life table ($e^*(0) = 86.02\text{ yr}$, $e^*(105) = 1.56\text{ yr}$; piecewise linear interpolation): $\text{YLL}_{a,c} = D_{a,c}\,e^*(\tilde{x}_a)$, plus optional generalized GBD 1990 discounting and age weighting ($r, K, \beta, C$).
- **YLD & multiplicative comorbidity:** Exact analytical expected combined disability weight $\overline{\text{DW}}_a^{\text{comb}} = 1 - \prod_{c}(1 - p_{a,c}\text{DW}_c)$ evaluated via $-\operatorname{expm1}(\sum_c \ln(1 - p_{a,c}\text{DW}_c))$, proportionally attributed via $\kappa_a = \overline{\text{DW}}_a^{\text{comb}} / \sum_c p_{a,c}\text{DW}_c$ so $\sum_c \text{YLD}_{a,c}^{\text{adj}} = N_a\,\overline{\text{DW}}_a^{\text{comb}} \le N_a$. Synthetic-cohort microsimulation is also supported.
- **10,000-draw Monte Carlo UIs:** Moment-matched Gamma draws for deaths ($D_{a,c}^{(r)}$) and Beta draws for prevalence ($p_{a,c}^{(r)}$) and across-age shared cause disability weights ($\text{DW}_c^{(r)}$). Summarizes point estimate, Welford posterior mean and Bessel ($R-1$) SD, median, and Hyndman–Fan Type 7 95% UI $[Q(0.025), Q(0.975)]$ across all 213 cause, age, and grand-total series.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

Compiles `target/release/qaly` using only the Rust standard library (`rustc 1.101.0`, Rust 2021 edition, `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`). No network access or external crates are required.

### CLI Commands

```bash
# Self-contained synthetic demo (EQ-5D-5L, ALDVMM MLE, and GBD 10,000-draw MC)
./target/release/qaly demo

# Estimate primary model on CSV data (auto-detects aldvmm, daly, eq5d, usaleep, or places)
./target/release/qaly estimate --input benchmarks/data/scale.csv --output out/estimate.json --threads 8

# Run exact parity suite and write machine-readable JSON
./target/release/qaly parity --input benchmarks/data/parity.csv --output out/parity.json

# Cold + warm end-to-end benchmark timing and key estimates
./target/release/qaly bench --input benchmarks/data/scale.csv --runs 3 --threads 8 --output out/bench.json

# Utility subcommands
./target/release/qaly tariffs --country us
./target/release/qaly score --country us --state 21231
./target/release/qaly ref-lt
./target/release/qaly aldvmm --csv benchmarks/data/parity.csv --y y --x x1,x2,x3 --w w1,w2 --components 3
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
    let _cfg = AldvmmConfig {
        n_components: 3,
        lower_limit: Some(psi1),
        upper_gap_limit: psi2,
        n_restarts: 5,
        ..AldvmmConfig::default()
    };
    // Given observed utilities `y: Vec<f64>` and design matrices `x: Matrix`, `w: Matrix`:
    // let fit = fit_aldvmm(&y, &x, &w, &_cfg)?;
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

For full runnable replications (including `fit_aldvmm` and `predict_aldvmm`), see [`examples/phd_replication.rs`](examples/phd_replication.rs), [`crates/qaly-cli/src/main.rs`](crates/qaly-cli/src/main.rs), and [`crates/qaly-core/tests/integration_tests.rs`](crates/qaly-core/tests/integration_tests.rs).

### Zero-Dependency Wrappers for Python, R, and Stata

The compiled `qaly` binary can also be invoked directly from Python ([`wrappers/python/qaly_py.py`](wrappers/python/qaly_py.py)), R ([`wrappers/r/qaly.R`](wrappers/r/qaly.R)), and Stata ([`wrappers/stata/qaly.ado`](wrappers/stata/qaly.ado)) with zero additional Rust crates. Each wrapper auto-discovers `qaly` (`QALY_BIN`, `CARGO_TARGET_DIR`, `./target/release/qaly`, or `PATH`) and marshals IEEE-754 double-precision data via temporary CSV/JSON.

---

## Numerical Parity & Verification

### Cross-Engine Parity Summary (Rust, Python 3.12, R 4.6.2, StataNow 19.5 SE)

- **Rust vs. Python 3.12.3 NumPy/SciPy (`benchmarks/parity_summary.json`):** **73 / 73 checks PASSED** (`all_passed: true`; max diff `3.638e-12` on EQ-5D-5L/GBD, `5.484e-12` on ALDVMM MLE).
- **Four-engine cross-verification (`benchmarks/results.json`):** All four engines agree well inside the parity targets (`<= 1e-10` for EQ-5D-5L/GBD; `<= 1e-7` for ALDVMM MLE).

| Check | Comparison | `max_abs_diff` | Target Tolerance | Status |
|---|---|---:|---:|---|
| EQ-5D-5L probes (US, UK, DE) & QALY AUC (0%, 3%) | Rust / R 4.6.2 / StataNow vs. Python | `0.0` | `<= 1e-10` | PASS |
| EQ-5D-5L 3,125-state means (US / UK / DE) | Rust vs. Python | `3.608e-16` / `7.772e-16` / `0.0` | `<= 1e-10` | PASS |
| Abridged life table (20 groups: $e_x$ / $\text{SE}(e_x)$) | Rust vs. Python | `1.421e-14` / `1.388e-17` | `<= 1e-10` | PASS |
| Abridged life table (20 groups: $e_x$ / $\text{SE}(e_x)$) | R 4.6.2 / StataNow vs. Python | `0.0` / `1.388e-17` | `<= 1e-10` | PASS |
| GBD 20×50 deterministic totals / per-cause YLL & YLD | Rust vs. Python | `0.0` / `3.638e-12` | `<= 1e-10` | PASS |
| GBD 20×50 deterministic total DALY | R 4.6.2 / StataNow vs. Python | `2.328e-10` (`3.351e-16` rel.) | `<= 1e-10` rel. | PASS |
| Real CDC USALEEP $e_0$ mean / PLACES total YLD | Rust vs. Python | `1.847e-13` / `0.0` | `<= 1e-10` | PASS |
| ALDVMM `parity.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust vs. Python (`b2`) | `1.137e-13` / `8.710e-14` / `5.484e-12` | `<= 1e-7` | PASS |
| ALDVMM `parity.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | R 4.6.2 vs. Python (`b2`) | `1.137e-12` / `8.649e-14` / `3.651e-12` | `<= 1e-7` | PASS |
| ALDVMM `parity.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | StataNow vs. Python (`b2`) | `1.137e-12` / `8.704e-14` / `3.331e-12` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`b2`) vs. Python (`b2`) | `0.0` / `8.982e-14` / `5.597e-13` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`m5`) vs. R 4.6.2 (`m5`) | `5.639e-11` / `2.220e-16` / `5.080e-13` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`mm4`) vs. StataNow (`mm4`) | `5.821e-11` / `2.220e-16` / `3.865e-13` | `<= 1e-7` | PASS |
| ALDVMM `scale.csv` ($\ell$ / $\hat{\boldsymbol{\theta}}$ / DOF sandwich SE) | Rust (`m4`) vs. Python (`m4`) | `1.819e-12` / `3.388e-13` / `2.998e-13` | `<= 1e-7` | PASS |

**Cross-architecture Rust determinism (`scale.csv` across `mm4`, `m5`, `m4`, `ms5`):** `mm4`, `m5`, and `m4` agree to `0.0` (bit-for-bit) on $\ell(\hat{\boldsymbol{\theta}})$, $\hat{\boldsymbol{\theta}}$, and DOF-corrected sandwich SEs; `ms5` agrees with them to `1.819e-12` on $\ell$, `2.220e-16` on $\hat{\boldsymbol{\theta}}$, and `1.677e-13` on SEs.

### Running Local CI & Parity Checks

All CI is 100% local (zero `.github/workflows/` files). Run the 4-gate ship check:

```bash
bash scripts/verify.sh
```

Gates executed by [`scripts/verify.sh`](scripts/verify.sh):
1. Confirm zero files exist under `.github/workflows/`.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release`

To regenerate the Rust-vs-Python parity suite locally:

```bash
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** Multi-core ALDVMM MLE (**4.62x** faster than vectorized NumPy/SciPy on `m4`, **10.51x** on `b2`; **8.77x** faster than R 4.6.2 on `m5`; **22.79x** faster than StataNow 19.5 SE on `mm4`), 10,000-draw Monte Carlo UIs (**20.35x–20.51x** vs. Python on `b2`), and resident memory (**4.42x–16.08x** lower RSS than Python on `b2`).
- **Single-core vs. multi-core scaling:** On `b2`, even single-threaded Rust beats Python on both `scale.csv` (`5,952.13 ms` vs. `11,290.10 ms`, **1.90x**) and `daly_20x50_mc10k` (`488.62 ms` vs. `1,680.10 ms`, **3.44x**). Enabling `std::thread::scope` across 16 threads extends those gains to **10.51x** (`1,074.73 ms`) and **20.51x** (`81.93 ms`), respectively, with bit-exact reproducibility across thread counts. Across Apple Silicon hosts (`mm4`, `m4`, `m5`, `ms5`), multi-core scaling ranges from **3.72x** to **5.90x**.
- **Engine convergence & measurement notes:** In `benchmarks/results.json`, `rust_b2` and `rust_parity` are `null` (covered instead via [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)); `stata_mm4` ran 1 full `scale.csv` iteration instead of 3 to stay inside the 60s Stata SE timeout and flagged `converged: false` despite `grad_inf_norm = 3.09e-11`; `python_m4` flagged `converged: false` on `parity.csv` (`2.69e-8`) and `scale.csv` (`1.98e-8`) against SciPy's `1e-8` tolerance despite `3.39e-13` parameter parity.
- **No BLAS/LAPACK:** Pure Rust dense LU/Cholesky excels when $N \gg K$ ($K \approx 20\text{--}60$), where row-wise likelihood and gradient evaluations dominate $O(K^3)$ matrix inversion. Very high-dimensional parameter spaces ($K > 500$) would favor vendor BLAS/LAPACK.
- **Structural gap validation & exact $\Psi_2$:** Observations strictly inside the forbidden gap $(\Psi_2 + \tau, y_{\max} - \tau)$ return `QalyError::InvalidParameter` unless gap-free Tobit mode ($\Psi_2 = y_{\max}$) is explicitly configured. Discrete next-best states sitting exactly at $y_i = \Psi_2$ (e.g., US `11112` at `0.943`) are classified as Interior, matching Hernández Alava & Wailoo (2015).
- **Non-convex mixture likelihood:** Default `--restarts 5` reliably locates the global mode on well-separated components; severely overlapping mixtures or small samples may benefit from increasing `--restarts`. Built-in national tariffs cover US, UK/England, and Germany (other countries require `ValueSet::custom`).

---

## Repository Layout

```text
qaly-rs/
├── Cargo.toml                  # Workspace manifest (opt-level 3, fat LTO, codegen-units = 1)
├── crates/
│   ├── qaly-core/              # Pure std library: eq5d, aldvmm, gbd, linalg, rng, io, error
│   └── qaly-cli/               # Zero-dep CLI binary `qaly` (estimate, parity, bench, demo, ...)
├── examples/
│   └── phd_replication.rs      # Worked PhD replication, Monte Carlo study & LaTeX tables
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
