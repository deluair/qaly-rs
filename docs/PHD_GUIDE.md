# PhD Econometrics & Health Economics Guide to `qaly-rs`

**Target Audience:** Doctoral students, applied econometricians, health economists, and HTA / GBD researchers migrating from Stata, R, or Python/SciPy to reproducible, zero-dependency pure Rust (`qaly-core` and `qaly-cli`).  
**Companion Files:** [`examples/phd_replication.rs`](../examples/phd_replication.rs) (runnable Monte Carlo + empirical study with LaTeX table output), [`docs/MATH_SPEC.md`](MATH_SPEC.md) (full derivations and tariff tables), [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md) (CDC USALEEP and PLACES/ACS schemas).

---

## 1. Why Health Utilities and Burden Data Break Standard Estimators

Preference-based health-related quality-of-life (HRQoL) outcomes such as EQ-5D-5L utilities violate every textbook regularity condition of OLS and single-index Tobit:

1. **Boundary point mass at full health ($y = 1$):** Clinical cohorts routinely place 15–55% of patients at `11111` ($U = 1.0$).
2. **Discrete structural gap $(\Psi_2, 1)$:** No valid health state exists between the next-best imperfect state $\Psi_2$ and full health $1.0$ (e.g., $(0.943, 1)$ under US Pickard et al. 2019; $(0.950, 1)$ under UK Devlin et al. 2018; $(0.974, 1)$ under Germany Ludwig et al. 2018).
3. **Lower censoring & worse-than-dead support:** Values are bounded below at the pit state $\Psi_1 = U(55555) < 0$ ($-0.573$ US, $-0.285$ UK, $-0.661$ DE).
4. **Multimodality & left skew:** Patients cluster into distinct latent severity regimes (e.g., severe refractory, moderate flare, remission) with strongly heteroskedastic within-class variance.
5. **Multimorbidity double-counting in burden-of-disease:** Summing prevalence-based $\text{YLD}_{a,c} = N_a p_{a,c} \text{DW}_c$ across co-occurring conditions lets combined disability weights exceed $1.0$ (worse than death), violating bounded utility accounting.

As demonstrated quantitatively in `examples/phd_replication.rs` (Section 6), naive OLS collapses to **0.0% 95% CI coverage** at both mild ($\text{sev} = -2$) and severe ($\text{sev} = +2$) clinical extremes at $N = 2{,}500$, predicts infeasible utilities outside valid tariff support, and estimates $\widehat{\Pr}(Y = 1) = 0.000$ against an observed full-health mass of $0.210$.

---

## 2. Exact Equations & Implemented Estimators

All calculations run in IEEE-754 `f64` with Neumaier (1974) compensated summation, Welford (1962) online moments ($N - 1$ Bessel variance), log-sum-exp, Cody (1969) rational Chebyshev `erfc`, Laplace continued-fraction inverse Mills ratios for $|z| > 8$, and deterministic `SplitMix64` $\to$ `Xoshiro256++` substreams keyed on `(master_seed, stream_index)`.

### 2.1 EQ-5D-5L Valuation & Discounted QALY Integration

For health state $s = (\text{MO}, \text{SC}, \text{UA}, \text{PD}, \text{AD}) \in \{1, \dots, 5\}^5$ and additive decrement matrix $\boldsymbol{\Delta} = [\delta_{d,\ell}]$ ($\delta_{d,1} \equiv 0$, $c_0 = 0$ for US, UK, DE):

$$U(s) = 1 - c_0\,\mathbb{I}(s \ne (1,1,1,1,1)) - \sum_{d=1}^{5} \delta_{d, s_d}, \qquad \Psi_1 = U(55555), \qquad \Psi_2 = 1 - c_0 - \min_{\delta_{d,\ell} > 0} \delta_{d,\ell}.$$

For piecewise-linear utility trajectories $(t_k, u_k)_{k=0}^{M-1}$ with continuous discount rate $\rho = \ln(1 + r)$ and $\Delta t_k = t_{k+1} - t_k$:

$$\text{QALY} = \sum_{k=0}^{M-2} e^{-\rho t_k}\,\Delta t_k \Big[u_k\,\varphi_1(-\rho \Delta t_k) + (u_{k+1} - u_k)\,\psi_2(-\rho \Delta t_k)\Big],$$

where $\varphi_1(z) = (e^z - 1)/z$ and $\psi_2(z) = (ze^z - e^z + 1)/z^2$ switch to 9-term Maclaurin polynomials for $|z| < 0.1$ (truncation error $< 3 \times 10^{-16}$), converging smoothly to the undiscounted trapezoid as $r \to 0$.

### 2.2 ALDVMM Multi-Component Censored/Gap Mixture MLE

Following Hernández Alava, Wailoo & Ara (2012, *Value Health*) and Hernández Alava & Wailoo (2015, *Stata J*), with $C$ latent Gaussian components $Y_{ic}^* \mid (C_i = c, \mathbf{x}_i) \sim \mathcal{N}(\mathbf{x}_i^\top \boldsymbol{\beta}_c, \sigma_c^2)$, $\sigma_c = e^{\eta_c}$, and multinomial logit mixing weights ($\boldsymbol{\delta}_C \equiv \mathbf{0}_q$, total free parameters $K = Cp + C + (C - 1)q$):

$$Y_i = \begin{cases} \Psi_1 & Y_{ic}^* \le \Psi_1 \quad (r_i = \text{L}), \\ Y_{ic}^* & \Psi_1 < Y_{ic}^* < \Psi_2 \quad (r_i = \text{I}, \text{ incl. } y_i = \Psi_2), \\ y_{\max} & Y_{ic}^* \ge \Psi_2 \quad (r_i = \text{U}). \end{cases}$$

With standardized thresholds $z_{ic}^{(1)} = (\Psi_1 - \mu_{ic})/\sigma_c$, $z_{ic} = (y_i - \mu_{ic})/\sigma_c$, $z_{ic}^{(2)} = (\Psi_2 - \mu_{ic})/\sigma_c$, and $\ln \pi_{ic} = \nu_{ic} - \operatorname{LSE}_c(\nu_{ic})$:

$$\ln f_c(y_i) = \begin{cases} \ln\Phi\!\left(z_{ic}^{(1)}\right) & r_i = \text{L}, \\ -\eta_c - \tfrac{1}{2}\ln(2\pi) - \tfrac{1}{2}z_{ic}^2 & r_i = \text{I}, \\ \ln\bar{\Phi}\!\left(z_{ic}^{(2)}\right) & r_i = \text{U}, \end{cases} \qquad \ell(\boldsymbol{\theta}) = \sum_{i=1}^{N} \operatorname{LSE}_{c=1}^{C}\!\big(\ln \pi_{ic} + \ln f_c(y_i)\big).$$

**Exact analytical score vector** with posterior responsibilities $\gamma_{ic} = \exp(\ln\pi_{ic} + \ln f_c(y_i) - \ell_i)$ and Laplace-CF inverse Mills ratios $\lambda^-(z_1) = \phi(z_1)/\Phi(z_1)$, $\lambda^+(z_2) = \phi(z_2)/\bar{\Phi}(z_2)$:

$$\frac{\partial \ell_i}{\partial \boldsymbol{\beta}_c} = \gamma_{ic}\frac{\partial\ln f_c}{\partial \mu_{ic}}\mathbf{x}_i, \qquad \frac{\partial \ell_i}{\partial \eta_c} = \gamma_{ic}\frac{\partial\ln f_c}{\partial \eta_c}, \qquad \frac{\partial \ell_i}{\partial \boldsymbol{\delta}_m} = (\gamma_{im} - \pi_{im})\mathbf{w}_i,$$

where $(\partial\ln f_c/\partial\mu_{ic},\, \partial\ln f_c/\partial\eta_c)$ equals $(-\lambda^-(z_1)/\sigma_c,\, -z_1\lambda^-(z_1))$ on regime L, $(z/\sigma_c,\, z^2 - 1)$ on regime I, and $(+\lambda^+(z_2)/\sigma_c,\, +z_2\lambda^+(z_2))$ on regime U.

**Optimization:** Deterministic multi-start two-stage solver: (A) censored/gap EM warm-start with exact truncated-normal conditional first/second moments and damped IRLS for $\boldsymbol{\delta}$; (B) BFGS quasi-Newton polish with Strong Wolfe zoom line search ($c_1 = 10^{-4}, c_2 = 0.9$) and zero ridge.

**Exact expected utility & gap-jump Delta-Method SEs:**

$$\hat{E}_{ic} = \Psi_1\Phi\!\left(z_{ic}^{(1)}\right) + y_{\max}\bar{\Phi}\!\left(z_{ic}^{(2)}\right) + \mu_{ic}\!\left(\Phi\!\left(z_{ic}^{(2)}\right) - \Phi\!\left(z_{ic}^{(1)}\right)\right) + \sigma_c\!\left(\phi\!\left(z_{ic}^{(1)}\right) - \phi\!\left(z_{ic}^{(2)}\right)\right),$$

$$\mathbb{E}[Y_i \mid \mathbf{x}_i, \mathbf{w}_i; \hat{\boldsymbol{\theta}}] = \sum_{c=1}^{C} \hat{\pi}_{ic}\hat{E}_{ic}, \qquad \frac{\partial\hat{E}_{ic}}{\partial\mu_{ic}} = \Phi\!\left(z_{ic}^{(2)}\right) - \Phi\!\left(z_{ic}^{(1)}\right) + \underbrace{\frac{y_{\max} - \Psi_2}{\sigma_c}\phi\!\left(z_{ic}^{(2)}\right)}_{\text{structural gap jump}},$$

$$\frac{\partial\hat{E}_{ic}}{\partial\eta_c} = \sigma_c\!\left(\phi\!\left(z_{ic}^{(1)}\right) - \phi\!\left(z_{ic}^{(2)}\right)\right) + (y_{\max} - \Psi_2)z_{ic}^{(2)}\phi\!\left(z_{ic}^{(2)}\right), \qquad \frac{\partial\mathbb{E}[Y_i]}{\partial\boldsymbol{\delta}_m} = \hat{\pi}_{im}\!\left(\hat{E}_{im} - \mathbb{E}[Y_i]\right)\mathbf{w}_i.$$

**Covariance estimators:** From observed negative Hessian $\mathbf{H}$ (central differences of the exact analytical gradient, $h_j = \varepsilon^{1/3}\max(1, |\hat{\theta}_j|)$) and OPG meat $\mathbf{J} = \sum_{i=1}^N \mathbf{s}_i\mathbf{s}_i^\top$:

$$\widehat{\mathbf{V}}_{\text{Hess}} = \mathbf{H}^{-1}, \qquad \widehat{\mathbf{V}}_{\text{OPG}} = \mathbf{J}^{-1}, \qquad \widehat{\mathbf{V}}_{\text{SW}} = \mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}, \qquad \widehat{\mathbf{V}}_{\text{SW,dof}} = \frac{N}{N - K}\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}.$$

### 2.3 GBD Abridged Life Tables, YLL/YLD/DALY & Coherent 10,000-Draw UIs

- **Abridged life table:** ${}_nm_x = D_a/P_a$, ${}_nq_x = \min\!\big(1, \frac{n_a m_a}{1 + (n_a - a_a)m_a}\big)$, reverse Neumaier $T_x$, $e_x = T_x/l_x$, and Chiang (1984) variance:
  $$\operatorname{Var}(e_{x_a}) = \frac{1}{l_{x_a}^2}\sum_{j=a}^{A-2} l_{x_j}^2\big[(n_j - a_j) + e_{x_{j+1}}\big]^2 \frac{q_j^2(1 - q_j)}{D_j} + \frac{l_\omega^2}{l_{x_a}^2}\operatorname{Var}(e_\omega),$$
  with $\operatorname{Var}(e_\omega) = 0$ (`ChiangClassic`) or $\operatorname{Var}(e_\omega) = 1/(D_\omega m_\omega^2)$ (`ChiangSilcocks`, USALEEP small-area standard).
- **YLL (GBD 2010+):** $\text{YLL}_{a,c} = D_{a,c}\,e^*(\tilde{x}_a)$ using piecewise linear interpolation over the 23-knot GBD 2010 standard life table ($e^*(0) = 86.02$, $e^*(105) = 1.56$ yr). Optional GBD 1990 discounting/age-weighting $(r, K, \beta, C)$ is built into `DiscountingConfig`.
- **Exact analytical multiplicative comorbidity adjustment:**
  $$\overline{\text{DW}}_a^{\text{comb}} = 1 - \prod_{c=1}^{M}(1 - p_{a,c}\text{DW}_c) = -\operatorname{expm1}\!\left(\sum_{c=1}^{M}\ln(1 - p_{a,c}\text{DW}_c)\right), \qquad \kappa_a = \frac{\overline{\text{DW}}_a^{\text{comb}}}{\sum_{c} p_{a,c}\text{DW}_c}, \qquad \text{YLD}_{a,c}^{\text{adj}} = \kappa_a N_a p_{a,c}\text{DW}_c.$$
- **Monte Carlo UIs ($R = 10{,}000$):** Moment-matched Gamma deaths $D_{a,c}^{(r)}$, Beta prevalences $p_{a,c}^{(r)}$, and **across-age shared** Beta disability weights $\text{DW}_c^{(r)}$ evaluated coherently on every draw before summarizing via Welford mean/SD and Hyndman–Fan Type 7 95% UI $[Q(0.025), Q(0.975)]$.

---

## 3. Formal Identification Assumptions & Asymptotic Theory

| Assumption | Mathematical Statement | What Breaks If Violated |
|---|---|---|
| **A1. Tariff-bound alignment** | Observed support satisfies $y_i \in \{\Psi_1\} \cup (\Psi_1, \Psi_2] \cup \{y_{\max}\}$ with known tariff $(\Psi_1, \Psi_2)$. | Forbidden-gap observations raise `QalyError::InvalidParameter`; wrong $\Psi_2$ biases upper-tail IMR and $\widehat{\Pr}(Y = 1)$. |
| **A2. Conditional independence / exogeneity** | $(Y_{ic}^*, C_i) \perp \text{omitted shocks} \mid (\mathbf{X}_i, \mathbf{W}_i)$ (for causal $\tau$, randomized or valid selection-on-observables). | Estimated $\hat{\boldsymbol{\beta}}_c$ remains a valid predictive mapping $\mathbb{E}[Y \mid \mathbf{X}, \mathbf{W}]$ but loses causal ATE interpretation. |
| **A3. Full rank & class overlap** | $\mathbf{X} \in \mathbb{R}^{N \times p}$ and $\mathbf{W} \in \mathbb{R}^{N \times q}$ have full column rank; each latent class receives non-vanishing mass ($N_c \gg p + 1$). | Near-singular Hessian ($\kappa_1(\mathbf{H}) > 10^8$), inflated SEs, or `SingularMatrix`. |
| **A4. Label & reference normalization** | $\boldsymbol{\delta}_C \equiv \mathbf{0}_q$ fixes multinomial logit shift invariance; post-convergence permutation enforces $\bar{\mu}_1 \le \dots \le \bar{\mu}_C$ to eliminate $C!$ label switching. | Comparing raw component indices across un-canonicalized engines flips signs or swaps classes. |
| **A5. Bounded component scale** | $\sigma_c \in [\sigma_{\min}, \sigma_{\max}]$ (default $[10^{-4}, 10^2]$). | Unbounded Gaussian mixtures have infinite likelihood as $\sigma_c \to 0$ on any single observation (Dirac spike). |
| **A6. Quasi-MLE sandwich validity** | Under smooth misspecification, $\sqrt{N}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^*) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{H}_0^{-1}\mathbf{J}_0\mathbf{H}_0^{-1})$ (White 1982). | When the model is correctly specified, $\mathbf{H}_0 = \mathbf{J}_0$ and $\text{SE}_{\text{SW}} / \text{SE}_{\text{Hess}} \approx 1$; large ratios signal misspecification or residual clustering. |
| **A7. Choosing $C$ (Davies 1987 problem)** | Under $H_0: C = C_0$ vs. $H_1: C = C_0 + 1$, mixing probabilities lie on the boundary and new mean/scale parameters are unidentified nuisance parameters. | Naive likelihood-ratio tests $2\Delta\ell \sim \chi^2_{\Delta K}$ are **invalid** (non-standard asymptotic null). Select $C$ via **BIC**, **AICc**, regime-mass calibration ($\widehat{\Pr}(Y=1)$ vs. observed), and out-of-sample RMSE/MAE. |
| **A8. Independent comorbidity & DW sharing** | Within age group $a$, $I_{a,c} \sim \operatorname{Bernoulli}(p_{a,c})$ independent across causes $c$; $\text{DW}_c^{(r)}$ shared across ages within draw $r$. | Positively correlated multimorbidity (e.g., T2D + IHD) slightly overstates $\overline{\text{DW}}_a^{\text{comb}}$ under independence; failing to share $\text{DW}_c^{(r)}$ across ages severely understates aggregate YLD UI width. |

---

## 4. Eight Common Pitfalls & Remedies

1. **Wrong country tariff bounds:** Fitting UK data with default US bounds (`Psi_1 = -0.573, Psi_2 = 0.943`) fails validation on UK states in `(0.943, 0.950]` or mis-models the gap. **Fix:** Always pass `country = "uk"` / `CountryTariff::UnitedKingdom` (or `ValueSet::custom` for non-built-in tariffs).
2. **Misclassifying the exact next-best state $y_i = \Psi_2$:** Treating `11112` (`0.943` US) as upper-censored instead of Interior contradicts Hernández Alava & Wailoo (2015). **Fix:** `qaly-core` classifies $y_i = \Psi_2$ as Interior when a gap exists and Upper only in gap-free Tobit mode ($\Psi_2 = y_{\max}$).
3. **Single-start optimization hitting local optima:** Non-concave mixture likelihoods routinely trap single-start optimizers in spurious modes with collapsed classes. **Fix:** Keep `restarts >= 5` (raise to `10–20` for $C \ge 4$ or overlapping cohorts).
4. **Confusing latent $\beta_{c,j}$ with observable marginal effects:** $\beta_{c,j}$ is the slope on the *latent* index $Y_{ic}^*$, NOT $\partial \mathbb{E}[Y_i] / \partial x_{ij}$. Furthermore, ignoring the gap-jump term $\frac{y_{\max} - \Psi_2}{\sigma_c}\phi(z_{ic}^{(2)})$ biases Delta-Method SEs. **Fix:** Always evaluate counterfactuals $\mathbb{E}[Y \mid x_1, w] - \mathbb{E}[Y \mid x_0, w]$ via `predict_aldvmm(..., true)`.
5. **Unscaled covariates blowing up $\kappa_1(\mathbf{H})$:** Mixing age in years (`20..90`) with binary indicators and income in dollars produces Hessian condition numbers $> 10^8$ and lost digits in $\mathbf{H}^{-1}$. **Fix:** Standardize continuous covariates to mean 0, SD 1 before fitting, then back-transform predictions.
6. **Using naive LR tests to pick $C$:** Because of Davies' (1987) nuisance-parameter problem, report $\ell$ and $\Delta\ell$ descriptively, but choose $C$ using BIC/AICc and calibration of $\widehat{\Pr}(Y = 1)$ and $\widehat{\Pr}(Y = \Psi_1)$.
7. **Omitting multiplicative comorbidity adjustment in GBD YLD:** Raw additive YLD systematically overcounts multi-disease burden (even $-2.37\%$ on just 6 stylized causes in `phd_replication.rs`, and much more on 291-cause grids). **Fix:** Use `ComorbidityMethod::AnalyticalMultiplicative` (or `Microsimulation`).
8. **Using `ChiangClassic` on small-area life tables:** Setting $\operatorname{Var}(e_\omega) = 0$ ignores terminal-interval mortality-rate variance, noticeably understating $\text{SE}(e_0)$ when $D_\omega$ is small (census tracts, districts). **Fix:** Use `LifeTableVarianceMethod::ChiangSilcocks` for sub-national/USALEEP work.

---

## 5. Diagnostic Interpretation Checklist

| Diagnostic Field | Module | Healthy Range | Warning Sign & Remedy |
|---|---|---|---|
| `diagnostics.converged` | ALDVMM | `true` | `false`: inspect `grad_inf_norm`; increase `bfgs_max_iter`, scale covariates, or increase `n_restarts`. |
| `diagnostics.grad_inf_norm` | ALDVMM | `< 1e-8` (excellent: `1e-12`) | `> 1e-6`: non-stationary point; verify data scaling and check for duplicate/collinear columns. |
| `inference.hessian_cond_est` ($\kappa_1(\mathbf{H})$) | ALDVMM | `< 1e5` | `> 1e7`: ill-conditioned or weakly identified class; standardize `X`/`W`, drop collinear predictors, or lower `C`. |
| $\text{SE}_{\text{SW,dof}} / \text{SE}_{\text{Hess}}$ | ALDVMM | `[0.85, 1.25]` | `> 1.5` or `< 0.7`: distributional misspecification (increase `C`, check gap/bounds, inspect outliers). |
| `diagnostics.component_shares` | ALDVMM | Every class $\ge 0.05$ | Class share $< 0.02$: over-parameterized mixture (reduce `C` by 1) or spurious boundary spike. |
| $\widehat{\Pr}(Y = 1)$ vs. observed | `AldvmmPrediction` | Within $\pm 0.015$ | Off by $> 0.03$: gap bound $\Psi_2$ mismatched or too few components `C`. |
| `aic` / `aicc` / `bic` | ALDVMM | Monotone drop to minimum | BIC turns up while AIC dips slightly: prefer sparser `C` (avoid overfitting noise clusters). |
| `lt.se_life_expectancy_at_birth` | GBD | Smooth; Silcocks $\ge$ Classic | Large gap between `ChiangClassic` and `ChiangSilcocks`: sparse $90+$ deaths; report Silcocks. |
| `by_age[a].comorbidity_factor` ($\kappa_a$) | GBD | $(0.70, 1.00]$ | Very low $\kappa_a$ ($< 0.6$): verify prevalences are fractions in $[0, 1]$, not percentages (`0..100`)! |
| `total_daly.mean` vs. `.point` | GBD MC | Within `< 0.5%` | Large Jensen gap: highly skewed small-sample Gamma deaths or truncated Beta prevalence near 0/1. |

---

## 6. Worked Walkthrough of `examples/phd_replication.rs`

Run from the workspace root (zero extra crates, deterministic parallel execution in ~12.6 s on 16 threads):

```bash
cargo run --release --example phd_replication
```

### 6.1 Part 1 — Monte Carlo Finite-Sample Size, Power, Bias, RMSE & Coverage ($R = 200$/cell)

DGP: 2-component ALDVMM, US Pickard (2019) bounds ($\Psi_1 = -0.573, \Psi_2 = 0.943$), `X = [1, sev, treat]`, `W = [1, sev]` ($K = 10$), $\boldsymbol{\beta}_0 = [0.22, -0.22, \tau_0]$, $\boldsymbol{\beta}_1 = [0.84, -0.06, \tau_1]$, $\sigma = [0.18, 0.08]$, $\boldsymbol{\delta}_0 = [-0.30, 0.90]$.

All **1,200 / 1,200 replications converged** (`100.0%`). Verified results:

- **Empirical size under $H_0$ ($\tau_0 = \tau_1 = 0$, nominal $\alpha = 0.05$):**
  - $N = 400$: $\beta_{0,\text{treat}}$ size `6.0%` (cov `94.0%`, RMSE `0.0290`, mean $\text{SE}_{\text{SW}} = 0.0289$, $\text{SE}_H = 0.0284$); $\beta_{1,\text{treat}}$ size `4.0%` (cov `96.0%`, RMSE `0.0110`); $\delta_{0,\text{sev}}$ cov `95.5%`.
  - $N = 1{,}000$: $\beta_{0,\text{treat}}$ size `5.0%` (cov `95.0%`, RMSE `0.0181`, $\text{SE}_{\text{SW}} = 0.0181$); $\beta_{1,\text{treat}}$ size `5.5%` (cov `94.5%`, RMSE `0.0070`); $\delta_{0,\text{sev}}$ cov `95.5%`.
  - $N = 2{,}500$: $\beta_{0,\text{treat}}$ size `4.5%` (cov `95.5%`, RMSE `0.0113`, $\text{SE}_{\text{SW}} = 0.0114$); $\beta_{1,\text{treat}}$ size `5.5%` (cov `94.5%`, RMSE `0.0047`); $\delta_{0,\text{sev}}$ cov `94.0%`.
  - Notice exact $\sqrt{N}$ scaling: $0.0290 / 0.0113 = 2.57 \approx \sqrt{2500 / 400} = 2.50$.
- **Empirical power under $H_1$ ($\tau_0 = 0.080, \tau_1 = 0.030$):**
  - $N = 400$: `83.0%` ($\beta_{0,\text{treat}}$) / `74.0%` ($\beta_{1,\text{treat}}$).
  - $N = 1{,}000$: `99.5%` / `98.0%`.
  - $N = 2{,}500$: `100.0%` / `100.0%`.
- **Specification bias on extreme-severity $\mathbb{E}[Y \mid \text{sev}, \text{treat} = 1]$ ($H_1$, ALDVMM vs. OLS HC1):**
  - Mild ($\text{sev} = -2$, true `0.9448`), $N = 2{,}500$: ALDVMM bias `-0.0003` (RMSE `0.0043`, cov **`92.5%`**) vs. OLS bias **`+0.1311`** (RMSE `0.1318`, cov **`0.0%`**).
  - Severe ($\text{sev} = +2$, true `0.0228`), $N = 2{,}500$: ALDVMM bias `-0.0007` (RMSE `0.0164`, cov **`97.0%`**) vs. OLS bias **`+0.0817`** (RMSE `0.0834`, cov **`0.0%`**).
  - OLS generates **5.9%–6.1%** infeasible predictions across all sample sizes.

### 6.2 Part 2A — Clinical RA Registry Specification Ladder ($N = 2{,}500$)

True 3-class cohort: lower-censored (`-0.573`) = `14` (`0.56%`), interior = `1,961`, full health (`1.000`) = `525` (`21.00%`); latent shares `0.194 / 0.362 / 0.444`.

| Model | $K$ | $\ell(\hat{\boldsymbol{\theta}})$ | AICc | BIC | RMSE | MAE | $\widehat{\Pr}(Y=1)$ | $\|\nabla\ell\|_\infty$ | $\kappa_1(\mathbf{H})$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OLS (HC1) | 4 | — | — | — | 0.3372 | 0.2704 | 0.000 | — | — |
| 1-Comp Tobit (no gap) | 5 | -1453.14 | 2916.30 | 2945.40 | 0.3343 | 0.2688 | 0.242 | 6.6e-13 | 1.0e1 |
| 1-Comp ALDVMM (gap) | 5 | -1373.75 | 2757.52 | 2786.61 | 0.3345 | 0.2696 | 0.266 | 4.0e-13 | 1.0e1 |
| 2-Comp ALDVMM | 13 | -1109.19 | 2244.53 | 2320.10 | 0.3316 | 0.2651 | 0.215 | 5.4e-12 | 5.1e3 |
| **3-Comp ALDVMM** | **21** | **-1030.37** | **2103.10** | **2225.04** | **0.3305** | **0.2632** | **0.209** | **1.1e-12** | **1.2e4** |

Adding the structural gap alone (same $K = 5$) jumps $\ell$ by **$+79.39$** ($\Delta\text{BIC} = -158.79$). Adding components 2 and 3 drops BIC to `2225.04` and pins $\widehat{\Pr}(Y=1) = 0.209$ (vs. observed `0.210`). Across all 21 parameters of the selected 3-component ALDVMM, every `SW/H` ratio lies tightly in **`[0.971, 1.112]`**, confirming well-specified curvature and exact analytical scores.

### 6.3 Part 2B & 2C — Tariff Sensitivity, 5-Year ICER & National GBD 10,000-Draw UIs

- **Tariff sensitivity:** Severe flare (`33443`) scores `0.075` (US), `0.302` (UK), and `0.287` (DE) — a 0.227 utility swing purely from national valuation weights.
- **ALDVMM counterfactual & 5-year ICER ($\Delta\text{Cost} = \$42{,}000$):** `E[U|Bio] = 0.6228` (mean ind. Delta-Method SE `0.0129`), `E[U|SoC] = 0.5844`, `ATE = +0.0384`. Undiscounted (`0%`): `dQALY = 0.4754` (`$88,342/QALY`); US ICER (`3.0%`): `dQALY = 0.4364` (`$96,231/QALY`); UK NICE (`3.5%`): `dQALY = 0.4304` (`$97,576/QALY`).
- **National GBD burden (20 ages × 6 causes, pop. 313M, $R = 10{,}000$ draws in `24.2 ms`):** $e_0 = 77.4488$ yr (Chiang Classic SE `0.00824` yr, Chiang–Silcocks SE `0.00838` yr). Multiplicative comorbidity reduces total YLD from `13,577,844` to `13,255,827` (**`-2.37%`**). Total DALY = `37,691,755` (`95% UI: [35,762,386, 39,740,459]`, crude `12,042.1 / 100k`).

`examples/phd_replication.rs` emits three compile-ready `booktabs` + `threeparttable` LaTeX tables (`tab:mc_aldvmm_power`, `tab:spec_ladder`, `tab:gbd_national`) straight to stdout.

---

## 7. Migrating Existing Stata, R, and Python Code to `qaly-rs`

Build the zero-dependency Rust binary once:

```bash
cargo build --release
```

All three wrappers (`wrappers/stata/qaly.ado`, `wrappers/r/qaly.R`, `wrappers/python/qaly_py.py`) auto-discover `target/release/qaly` (or `QALY_BIN`), marshal in-memory data at full IEEE-754 precision, and return native objects.

### 7.1 From Stata (`tobit` / SSC `aldvmm`) to `wrappers/stata/qaly.ado`

```stata
* --- BEFORE (slow interpreted ado, no structural gap in native tobit) ---
* tobit y x1 x2 x3, ll(-0.573) ul(1)
* aldvmm y x1 x2 x3, ncomponents(3) llimit(-0.573) ulimit(0.943) prob(w1 w2)

* --- AFTER (pure-Rust multi-core MLE, posts standard e() / r() results) ---
adopath ++ "wrappers/stata"

import delimited "benchmarks/data/parity.csv", clear
qaly y x1 x2 x3, prob(w1 w2) components(3) country(us) restarts(5) threads(4)
ereturn list                // e(b), e(V), e(ll), e(aic), e(aicc), e(bic), e(hessian_cond)
matrix list e(se_sandwich_dof)
matrix list e(se_hessian)

import delimited "benchmarks/data/daly_20x50.csv", clear
qaly, mode(daly) draws(10000) threads(8)
return list                 // r(total_yll), r(total_yld), r(total_daly), r(by_cause)

qaly, mode(score) state(21231) country(us)
```

**Key migration note:** `qaly.ado` canonicalizes components in non-decreasing sample-mean order $\bar{\mu}_1 \le \dots \le \bar{\mu}_C$ with component $C$ as the multinomial logit reference (`delta_C = 0`).

### 7.2 From R (`aldvmm::aldvmm` / `eq5d`) to `wrappers/r/qaly.R`

```r
# --- BEFORE ---
# fit <- aldvmm::aldvmm(y ~ x1 + x2 + x3 | w1 + w2, data = df,
#                       psi = c(-0.573, 0.943), ncmp = 3)

# --- AFTER (uses data.table::fwrite + base-R JSON fallback; zero extra CRAN installs) ---
source("wrappers/r/qaly.R")

df <- data.table::fread("benchmarks/data/parity.csv")
fit <- qaly_aldvmm(df, y = "y", x = c("x1", "x2", "x3"), w = c("w1", "w2"),
                   components = 3L, country = "us", restarts = 5L, threads = 4L)
print(fit)
head(fit$coefficients)      # Hessian, sandwich, and DOF-sandwich SEs

daly_df <- data.table::fread("benchmarks/data/daly_20x50.csv")
daly <- qaly_daly(daly_df, draws = 10000L, comorbidity = "analytical", threads = 8L)
head(daly$by_cause)

qaly_score(21231, country = "us")  # 0.738
```

### 7.3 From Python (`scipy.optimize` / NumPy MC) to `wrappers/python/qaly_py.py` or Native Rust

```python
# --- AFTER (std + numpy only; 2.23x-7.26x faster ALDVMM & 4.94x-9.73x faster MC) ---
from wrappers.python.qaly_py import compute_daly, fit_aldvmm, score_eq5d, summarize_eq5d

u = score_eq5d(21231, country="us")            # 0.738
eq = summarize_eq5d([11111, 21231, 55555])     # eq.means -> np.ndarray [US, UK, DE]

# Works with csv_path, pandas/dict tabular data, or raw NumPy arrays fit_aldvmm(y, X, W)
fit = fit_aldvmm(csv_path="benchmarks/data/parity.csv",
                 components=3, country="us", restarts=5, threads=4)
print(fit.summary())                           # fit.theta, fit.betas, fit.std_errors_sandwich_dof

daly = compute_daly(csv_path="benchmarks/data/daly_20x50.csv",
                    draws=10000, comorbidity="analytical", threads=8)
```

For maximum speed inside Rust pipelines or simulation studies, link `qaly-core = { path = "crates/qaly-core" }` directly as shown in [`examples/phd_replication.rs`](../examples/phd_replication.rs).

### 7.4 Verifying Exact Parity After Migration

Always confirm numerical equivalence on your machine before replacing legacy pipelines:

```bash
./target/release/qaly parity --input benchmarks/data/parity.csv --output /tmp/parity.json
python3 benchmarks/compare_parity.py   # 73 / 73 automated cross-engine checks
```

Measured cross-engine agreement in [`benchmarks/results.json`](../benchmarks/results.json) and [`benchmarks/parity_summary.json`](../benchmarks/parity_summary.json): $\le 1.137 \times 10^{-13}$ on `parity.csv` $\ell(\hat{\boldsymbol{\theta}})$, $\le 1.329 \times 10^{-11}$ on $\hat{\boldsymbol{\theta}}$, and $\le 3.651 \times 10^{-12}$ on DOF-corrected sandwich SEs across Rust, Python 3.12, R 4.6.2, and StataNow 19.5 SE.

---

## 8. Academic References

1. **Pickard AS, Law EH, Jiang R, et al.** (2019). United States Valuation of EQ-5D-5L Health States Using an International Protocol. *Value in Health*, 22(8): 931–941. doi:10.1016/j.jval.2019.02.009.
2. **Devlin NJ, Shah KK, Feng Y, Mulhern B, van Hout B.** (2018). Valuing health-related quality of life: An EQ-5D-5L value set for England. *Health Economics*, 27(1): 7–22. doi:10.1002/hec.3564.
3. **Ludwig K, Graf von der Schulenburg JM, Greiner W.** (2018). German Value Set for the EQ-5D-5L. *PharmacoEconomics*, 36(6): 663–674. doi:10.1007/s40273-018-0615-8.
4. **Hernández Alava M, Wailoo AJ, Ara R.** (2012). Tails from the Peak District: Adjusted Limited Dependent Variable Mixture Models of EQ-5D Questionnaire Health State Utility Values. *Value in Health*, 15(3): 550–561. doi:10.1016/j.jval.2011.12.014.
5. **Hernández Alava M, Wailoo A, Wolfe F, Michaud K.** (2014). A Comparison of Direct and Indirect Methods for the Estimation of Health Utilities from Clinical Outcomes. *Medical Decision Making*, 34(7): 919–930. doi:10.1177/0272989X13500720.
6. **Hernández Alava M, Wailoo A.** (2015). Fitting adjusted limited dependent variable mixture models to EQ-5D. *The Stata Journal*, 15(3): 737–750. doi:10.1177/1536867X1501500307.
7. **White H.** (1982). Maximum Likelihood Estimation of Misspecified Models. *Econometrica*, 50(1): 1–25. doi:10.2307/1912526.
8. **Davies RB.** (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. *Biometrika*, 74(1): 33–43. doi:10.1093/biomet/74.1.33.
9. **Murray CJL, Vos T, Lozano R, et al.** (2012). Disability-adjusted life years (DALYs) for 291 diseases and injuries in 21 regions, 1990–2010: GBD 2010. *The Lancet*, 380(9859): 2197–2223. doi:10.1016/S0140-6736(12)61689-4.
10. **Salomon JA, Vos T, Hogan DR, et al.** (2012). Common values in assessing health outcomes from disease and injury: GBD 2010 disability weights. *The Lancet*, 380(9859): 2129–2143. doi:10.1016/S0140-6736(12)61680-8.
11. **Chiang CL.** (1984). *The Life Table and Its Applications.* Krieger Publishing.
12. **Silcocks PBS, Jenner DA, Reza R.** (2001). Life expectancy as a summary of mortality in a population: statistical considerations and suitability for use by health authorities. *Journal of Epidemiology & Community Health*, 55(1): 38–43. doi:10.1136/jech.55.1.38.
13. **Arias E, Escobedo LA, Kennedy J, Fu C, Cisewski J.** (2018). U.S. Small-Area Life Expectancy Estimates Project: Methodology and Results Summary. *Vital and Health Statistics*, Series 2, No. 181. NCHS/CDC.
14. **Longworth L, Rowen D.** (2011). *NICE DSU Technical Support Document 10: The Use of Mapping Methods to Estimate Health State Utility Values.* NICE Decision Support Unit.
15. **Hernández Alava M, Pudney S, Wailoo A.** (2022). *NICE DSU Technical Support Document 22: Estimating EQ-5D by Mapping.* NICE Decision Support Unit.
