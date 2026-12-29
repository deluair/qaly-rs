# Mathematical Specification: `qaly-rs`

**Crate:** `qaly-core` / `qaly-cli` (Pure Base Rust, `std` only, IEEE-754 `f64`)  
**Scope:** Multi-country EQ-5D-5L value-set scoring and QALY integration; Adjusted Limited Dependent Variable Mixture Model (ALDVMM) multi-component MLE with analytical gradients, EM warm-start, BFGS optimization, and Huber–White sandwich inference; Global Burden of Disease (GBD) abridged period life tables, YLL, disability-weighted YLD with multiplicative comorbidity adjustment, DALY aggregation, and 10,000-draw Monte Carlo uncertainty intervals (UIs).

---

## 1. Global Numerical Standards, Notation, and Parity Targets

### 1.1 Floating-Point Arithmetic and Stability Primitives
All computations execute in IEEE-754 binary64 (`f64`, machine epsilon $\varepsilon = 2^{-52} \approx 2.220446049250313 \times 10^{-16}$) with zero external crate dependencies.

1. **Compensated Summation (Neumaier 1974):** For any accumulation $\sum_{i=1}^{N} x_i$ over large $N$ or mixed-sign terms (log-likelihood sums, score sums, life-table reverse $T_x$ sums, DALY aggregation):
   $$s_k = s_{k-1} + x_k, \qquad c_k = c_{k-1} + \begin{cases} (s_{k-1} - s_k) + x_k & |s_{k-1}| \ge |x_k|, \\ (x_k - s_k) + s_{k-1} & \text{otherwise}, \end{cases} \qquad \widehat{S} = s_N + c_N.$$
2. **Online Moments (Welford 1962):** Sample mean $\bar{x}_N$ and unbiased sample variance $s^2 = M_{2,N} / (N - 1)$ (exact Bessel $N-1$ degrees-of-freedom correction) via single-pass recurrence:
   $$\delta_i = x_i - \bar{x}_{i-1}, \quad \bar{x}_i = \bar{x}_{i-1} + \frac{\delta_i}{i}, \quad \delta_{2,i} = x_i - \bar{x}_i, \quad M_{2,i} = M_{2,i-1} + \delta_i \delta_{2,i}.$$
3. **Log-Sum-Exp ($\operatorname{LSE}$):** For $a_1, \dots, a_C \in \mathbb{R}$ with $m = \max_c a_c$:
   $$\operatorname{LSE}(a_1, \dots, a_C) = m + \ln\!\left(\sum_{c=1}^{C} \exp(a_c - m)\right).$$
4. **Standard Normal Density, Tail CDF, and Inverse Mills Ratios:**
   - Standard normal PDF: $\phi(z) = \frac{1}{\sqrt{2\pi}} \exp\!\left(-\tfrac{1}{2} z^2\right)$.
   - Standard normal CDF and survival function via complementary error function $\operatorname{erfc}$ (rational Chebyshev minimax approximation accurate to $< 1.5 \times 10^{-15}$ across $\mathbb{R}$, Cody 1969):
     $$\Phi(z) = \frac{1}{2}\operatorname{erfc}\!\left(-\frac{z}{\sqrt{2}}\right), \qquad \bar{\Phi}(z) = 1 - \Phi(z) = \Phi(-z) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{z}{\sqrt{2}}\right).$$
   - **Numerically Stable Log-CDF and Inverse Mills Ratios:** Naive evaluation of $\ln \Phi(z)$ or $\lambda^-(z) = \phi(z)/\Phi(z)$ overflows/underflows to $0/0$ for $z < -38$ (and loses accuracy for $z < -8$). Using the scaled complementary error function $\operatorname{erfcx}(u) = e^{u^2} \operatorname{erfc}(u)$ (or Laplace continued fraction for $|z| > 8$):
     $$\lambda^-(z) = \frac{\phi(z)}{\Phi(z)} = \begin{cases} \dfrac{\phi(z)}{\Phi(z)} & z \ge -8, \\[8pt] -z \left(1 - \dfrac{1}{z^2} + \dfrac{3}{z^4} - \dfrac{15}{z^6} + \dfrac{105}{z^8} - \cdots\right)^{-1} & z < -8 \text{ (via Laplace CF)}, \end{cases}$$
     where the exact Laplace continued fraction for $R(u) = \bar{\Phi}(u)/\phi(u)$ ($u > 0$) is
     $$R(u) = \cfrac{1}{u + \cfrac{1}{u + \cfrac{2}{u + \cfrac{3}{u + \cfrac{4}{u + \cdots}}}}}, \qquad \lambda^+(u) = \frac{\phi(u)}{\bar{\Phi}(u)} = \frac{1}{R(u)}, \qquad \lambda^-(z) = \lambda^+(-z).$$
     Consequently, in the extreme lower tail ($z < -8$, $u = -z > 8$):
     $$\ln \Phi(z) = -\frac{1}{2}\ln(2\pi) - \frac{1}{2}z^2 + \ln R(-z), \qquad \ln \bar{\Phi}(u) = -\frac{1}{2}\ln(2\pi) - \frac{1}{2}u^2 + \ln R(u).$$
     This eliminates `0/0` NaNs and preserves full 15-digit accuracy even at $|z| = 100$.
5. **Linear Systems and Matrix Inversion:** Dense $K \times K$ linear systems use LU decomposition with partial pivoting (or Cholesky $LL^\top$ for strictly symmetric positive-definite matrices), with explicit singularity threshold $|U_{ii}| \le \tau_{\text{sing}} \max_j |U_{jj}|$ ($\tau_{\text{sing}} = 10^{-14}$) and 1-norm condition-number estimation.
6. **Empirical Quantiles (Hyndman & Fan 1996, Type 7):** Given sorted observations $x_{(0)} \le x_{(1)} \le \dots \le x_{(R-1)}$ and probability $p \in [0, 1]$:
   $$h = p (R - 1), \qquad j = \lfloor h \rfloor, \qquad f = h - j, \qquad Q(p) = (1 - f) x_{(j)} + f x_{(\min(j+1, R-1))}.$$
   This matches R (`quantile(..., type = 7)`) and NumPy (`np.quantile(..., method="linear")`) to machine precision.

### 1.2 Parity Tolerance Targets
| Module | Reference Baseline | Absolute / Relative Tolerance |
|---|---|---|
| EQ-5D-5L utility scoring & QALY AUC | Exact EuroQol published tariffs (R `eq5d`) | $\le 10^{-10}$ |
| Abridged life table, Chiang SE, deterministic YLL/YLD/DALY | Preston/Chiang & GBD 2010 reference formulas | $\le 10^{-10}$ |
| ALDVMM MLE ($\hat{\boldsymbol{\theta}}, \ell(\hat{\boldsymbol{\theta}}), \hat{y}_i$, sandwich SEs) | R `aldvmm` / Stata `aldvmm` / SciPy reference | $\le 10^{-7}$ |

---

## 2. Multi-Country EQ-5D-5L Value-Set Scoring & QALY Integration

### 2.1 Descriptive System and Health State Bijection
The EuroQol EQ-5D-5L instrument characterizes health across $D = 5$ ordered dimensions:
1. **MO:** Mobility
2. **SC:** Self-Care
3. **UA:** Usual Activities
4. **PD:** Pain / Discomfort
5. **AD:** Anxiety / Depression

Each dimension $d \in \{1, 2, 3, 4, 5\}$ takes an integer severity level $s_d \in \{1, 2, 3, 4, 5\}$ (1 = no problems, 2 = slight, 3 = moderate, 4 = severe, 5 = extreme / unable). The full health state space is $\mathcal{S} = \{1, 2, 3, 4, 5\}^5$ with $|\mathcal{S}| = 5^5 = 3{,}125$ distinct states.

- **5-Digit Canonical Code:**
  $$\operatorname{code}(s) = 10^4 s_1 + 10^3 s_2 + 10^2 s_3 + 10 s_4 + s_5 \in [11111, 55555].$$
- **Zero-Based Lexicographic Index:**
  $$\iota(s) = \sum_{d=1}^{5} (s_d - 1) 5^{5-d} \in \{0, 1, \dots, 3124\},$$
  with $\iota(11111) = 0$ (full health) and $\iota(55555) = 3124$ (pit state).

### 2.2 Additive Main-Effects Scoring Function
For a country value set characterized by optional non-full-health constant $c_0 \ge 0$ and $5 \times 5$ decrement matrix $\boldsymbol{\Delta} = [\delta_{d,\ell}]$ with reference constraint $\delta_{d,1} \equiv 0$ for all $d \in \{1,\dots,5\}$:
$$U(s) = 1 - c_0 \, \mathbb{I}(s \ne (1,1,1,1,1)) - \sum_{d=1}^{5} \delta_{d, s_d}.$$
For all three primary national EQ-5D-5L value sets below (US, UK/England, Germany), the preferred valuation model has **no intercept** ($c_0 = 0$), so $U(11111) = 1.000$ identically and every state is an exact additive sum of at most 5 dimension decrements.

### 2.3 Exact Verified Dimension-Level Tariff Tables

#### Table 2.1: United States — Pickard et al. (2019, *Value in Health* 22(8): 931–941)
Estimated via constrained cTTO Tobit regression ($n = 1{,}062$ US adults, EQ-VT 2.1). Monotonicity constraint binds on Usual Activities levels 4 and 5 ($\delta_{\text{UA},4} = \delta_{\text{UA},5} = 0.255$). Constant $c_0 = 0$.

| Dimension | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
|---|---:|---:|---:|---:|---:|
| **MO** (Mobility) | 0.000 | 0.096 | 0.122 | 0.237 | 0.322 |
| **SC** (Self-Care) | 0.000 | 0.089 | 0.107 | 0.220 | 0.261 |
| **UA** (Usual Activities) | 0.000 | 0.068 | 0.101 | 0.255 | 0.255 |
| **PD** (Pain/Discomfort) | 0.000 | 0.060 | 0.098 | 0.318 | 0.414 |
| **AD** (Anxiety/Depression) | 0.000 | 0.057 | 0.123 | 0.299 | 0.321 |

- **Verification Identities:**
  - Full health `11111`: $U(11111) = 1.000$.
  - Next-best state `11112`: $U(11112) = 1 - 0.057 = 0.943$ (structural gap width $= 0.057$, $\Psi_2^{\text{US}} = 0.943$).
  - Worst state `55555`: $U(55555) = 1 - (0.322 + 0.261 + 0.255 + 0.414 + 0.321) = 1 - 1.573 = -0.573$ ($\Psi_1^{\text{US}} = -0.573$).

#### Table 2.2: United Kingdom (England) — Devlin et al. (2018, *Health Economics* 27(1): 7–22)
Estimated via 20-parameter hybrid cTTO + DCE model ($n = 996$ adults in England). Constant $c_0 = 0$.

| Dimension | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
|---|---:|---:|---:|---:|---:|
| **MO** (Mobility) | 0.000 | 0.058 | 0.076 | 0.207 | 0.274 |
| **SC** (Self-Care) | 0.000 | 0.050 | 0.080 | 0.164 | 0.203 |
| **UA** (Usual Activities) | 0.000 | 0.050 | 0.063 | 0.162 | 0.184 |
| **PD** (Pain/Discomfort) | 0.000 | 0.063 | 0.084 | 0.276 | 0.335 |
| **AD** (Anxiety/Depression) | 0.000 | 0.078 | 0.104 | 0.285 | 0.289 |

- **Verification Identities:**
  - Full health `11111`: $U(11111) = 1.000$.
  - Next-best states `12111` and `11211`: $U = 1 - 0.050 = 0.950$ (structural gap width $= 0.050$, $\Psi_2^{\text{UK}} = 0.950$).
  - Worst state `55555`: $U(55555) = 1 - (0.274 + 0.203 + 0.184 + 0.335 + 0.289) = 1 - 1.285 = -0.285$ ($\Psi_1^{\text{UK}} = -0.285$).

#### Table 2.3: Germany — Ludwig, Graf von der Schulenburg & Greiner (2018, *PharmacoEconomics* 36(6): 663–674)
Estimated via Model 3b heteroskedastic hybrid cTTO + DCE model ($n = 1{,}158$ German adults, EQ-VT 2.0). Constant $c_0 = 0$.

| Dimension | Level 1 | Level 2 | Level 3 | Level 4 | Level 5 |
|---|---:|---:|---:|---:|---:|
| **MO** (Mobility) | 0.000 | 0.026 | 0.042 | 0.139 | 0.224 |
| **SC** (Self-Care) | 0.000 | 0.050 | 0.056 | 0.169 | 0.260 |
| **UA** (Usual Activities) | 0.000 | 0.036 | 0.049 | 0.129 | 0.209 |
| **PD** (Pain/Discomfort) | 0.000 | 0.057 | 0.109 | 0.404 | 0.612 |
| **AD** (Anxiety/Depression) | 0.000 | 0.030 | 0.082 | 0.244 | 0.356 |

- **Verification Identities:**
  - Full health `11111`: $U(11111) = 1.000$.
  - Next-best state `21111`: $U(21111) = 1 - 0.026 = 0.974$ (structural gap width $= 0.026$, $\Psi_2^{\text{DE}} = 0.974$).
  - Worst state `55555`: $U(55555) = 1 - (0.224 + 0.260 + 0.209 + 0.612 + 0.356) = 1 - 1.661 = -0.661$ ($\Psi_1^{\text{DE}} = -0.661$).

### 2.4 Structural Bounds Derivation for ALDVMM Coupling
For any valid monotonic value set $(\boldsymbol{\Delta}, c_0)$ with $\delta_{d,1} = 0$ and $\delta_{d,1} \le \delta_{d,2} \le \dots \le \delta_{d,5}$:
$$\Psi_1 = 1 - c_0 - \sum_{d=1}^{5} \delta_{d,5}, \qquad \Psi_2 = 1 - c_0 - \min_{d \in \{1..5\},\, \ell \in \{2..5\},\, \delta_{d,\ell} > 0} \delta_{d,\ell}.$$
No valid health state can obtain a utility strictly inside the structural gap $(\Psi_2, 1)$.

### 2.5 Longitudinal QALY Integration (Area Under the Utility Curve)
Given strictly increasing time points $0 \le t_0 < t_1 < \dots < t_{M-1}$ (in years) and observed utilities $u_0, u_1, \dots, u_{M-1}$ with linear interpolation $u(t) = u_k + \frac{u_{k+1} - u_k}{\Delta t_k} (t - t_k)$ on $[t_k, t_{k+1}]$ ($\Delta t_k = t_{k+1} - t_k$):

1. **Undiscounted Trapezoidal QALYs ($r = 0$):**
   $$\text{QALY} = \sum_{k=0}^{M-2} \frac{u_k + u_{k+1}}{2} \Delta t_k.$$
2. **Continuous Exponentially Discounted QALYs ($r > 0$, exact analytical integral):**
   Let $\rho = \ln(1 + r)$ (annual effective discount rate $r$, or direct continuous rate $\rho$). Integrating $u(t) e^{-\rho t}$ over $[t_k, t_{k+1}]$ with slope $m_k = (u_{k+1} - u_k)/\Delta t_k$ yields:
   $$\int_{t_k}^{t_{k+1}} u(t) e^{-\rho t}\, dt = \frac{u_k e^{-\rho t_k} - u_{k+1} e^{-\rho t_{k+1}}}{\rho} + m_k \frac{e^{-\rho t_k} - e^{-\rho t_{k+1}}}{\rho^2}.$$
   To avoid catastrophic cancellation when $\rho \Delta t_k < 0.1$, evaluate via $e^{-\rho t_k} \Delta t_k \big[ u_k \varphi_1(-\rho \Delta t_k) + (u_{k+1} - u_k) \psi_2(-\rho \Delta t_k) \big]$ using the exact 9-term Maclaurin series of $\varphi_1(z) = \int_0^1 e^{z s}\,ds = (e^z - 1)/z$ and $\psi_2(z) = \int_0^1 s e^{z s}\,ds = (z e^z - e^z + 1)/z^2$, reducing smoothly to $\frac{u_k + u_{k+1}}{2} \Delta t_k$ as $\rho \to 0$.

### 2.6 Edge Cases and Complexity
- **Edge Cases:** Any dimension level outside $\{1, 2, 3, 4, 5\}$ returns `QalyError::InvalidHealthState`. Custom tariffs must have finite decrements with $\delta_{d,1} = 0$. Empty trajectories or non-monotonic time grids return `QalyError::InvalidParameter`.
- **Complexity:** $O(1)$ per state; $O(N)$ for batch scoring (parallelized cleanly across threads via `std::thread::scope` for large $N$); $O(3125)$ for exhaustive tariff table enumeration.

---

## 3. Adjusted Limited Dependent Variable Mixture Model (ALDVMM)

Based on Hernández Alava, Wailoo & Ara (2012, *Value in Health* 15(3): 550–561), Hernández Alava, Wailoo, Wolfe & Michaud (2014, *Medical Decision Making* 34(7): 919–930), and Hernández Alava & Wailoo (2015, *The Stata Journal* 15(3): 737–750).

### 3.1 Model Specification and Matrix Dimensions
Let $N$ be the sample size, $C \ge 1$ the number of latent Gaussian mixture components, and:
- $\mathbf{y} \in \mathbb{R}^N$: observed health-state utility vector, bounded above by full health $y_{\max} = 1$ (with structural gap $(\Psi_2, 1)$ where $\Psi_2 \le 1$) and optionally bounded below by $\Psi_1 < \Psi_2$ (or $\Psi_1 = -\infty$ when lower censoring is disabled).
- $\mathbf{X} \in \mathbb{R}^{N \times p}$: component-mean covariate design matrix (including intercept column if desired; $p \ge 1$).
- $\mathbf{W} \in \mathbb{R}^{N \times q}$: component-probability covariate design matrix ($q \ge 1$; for constant mixing weights, $\mathbf{W} = \mathbf{1}_N$, $q = 1$; ignored when $C = 1$).

#### Parameter Vector Layout ($\boldsymbol{\theta} \in \mathbb{R}^K$)
Total free parameter count:
$$K = C p + C + (C - 1) q.$$
Ordered canonically as:
$$\boldsymbol{\theta} = \big[\underbrace{\boldsymbol{\beta}_1^\top, \dots, \boldsymbol{\beta}_C^\top}_{C p}, \;\underbrace{\eta_1, \dots, \eta_C}_{C}, \;\underbrace{\boldsymbol{\delta}_1^\top, \dots, \boldsymbol{\delta}_{C-1}^\top}_{(C-1) q}\big]^\top,$$
where:
- $\boldsymbol{\beta}_c \in \mathbb{R}^p$ gives component $c$ mean $\mu_{ic} = \mathbf{x}_i^\top \boldsymbol{\beta}_c$ for $c = 1, \dots, C$.
- $\eta_c = \ln \sigma_c \in [\eta_{\min}, \eta_{\max}]$ gives strictly positive component standard deviation $\sigma_c = \exp(\eta_c) > 0$ (unconstrained optimization in log-scale).
- $\boldsymbol{\delta}_m \in \mathbb{R}^q$ for $m = 1, \dots, C-1$ parameterizes the multinomial logit class membership probabilities, with identification normalization $\boldsymbol{\delta}_C \equiv \mathbf{0}_q$:
  $$\nu_{ic} = \begin{cases} \mathbf{w}_i^\top \boldsymbol{\delta}_c & c = 1, \dots, C-1, \\ 0 & c = C, \end{cases} \qquad \ln \pi_{ic} = \nu_{ic} - \operatorname{LSE}(\nu_{i1}, \dots, \nu_{iC}), \qquad \pi_{ic} = \exp(\ln \pi_{ic}).$$
  When $C = 1$, $\pi_{i1} \equiv 1$ and the $\boldsymbol{\delta}$ block has length $0$.

### 3.2 Latent-to-Observed Piecewise Censoring and Gap Mapping
Conditional on latent class $c$, the latent utility $Y_{ic}^* \sim \mathcal{N}(\mu_{ic}, \sigma_c^2)$ maps to observed utility $Y_i$ via:
$$Y_i = \begin{cases} \Psi_1 & \text{if } Y_{ic}^* \le \Psi_1 \quad (\text{lower censoring, active when } \Psi_1 > -\infty), \\ Y_{ic}^* & \text{if } \Psi_1 < Y_{ic}^* < \Psi_2 \quad (\text{interior uncensored region}), \\ y_{\max} & \text{if } Y_{ic}^* \ge \Psi_2 \quad (\text{upper censoring + structural gap absorption onto } y_{\max} = 1). \end{cases}$$
Define standardized thresholds for observation $i$ and component $c$:
$$z_{ic}^{(1)} = \frac{\Psi_1 - \mu_{ic}}{\sigma_c}, \qquad z_{ic} = \frac{y_i - \mu_{ic}}{\sigma_c}, \qquad z_{ic}^{(2)} = \frac{\Psi_2 - \mu_{ic}}{\sigma_c}.$$
Let observation $i$ belong to regime $r_i \in \{\text{L}, \text{I}, \text{U}\}$:
- **Lower boundary ($r_i = \text{L}$):** $\Psi_1$ enabled and $y_i \le \Psi_1 + \tau_{\text{bd}}$.
- **Upper / Full-health boundary ($r_i = \text{U}$):** When a structural gap is present ($\Psi_2 < y_{\max} - \tau_{\text{bd}}$), $y_i \ge y_{\max} - \tau_{\text{bd}}$ (strictly full health $y_i = 1$); observations strictly inside the forbidden gap $(\Psi_2 + \tau_{\text{bd}}, y_{\max} - \tau_{\text{bd}})$ are rejected with `QalyError::InvalidParameter`. In gap-free Tobit mode ($\Psi_2 = y_{\max}$), $y_i \ge \Psi_2 - \tau_{\text{bd}}$.
- **Interior ($r_i = \text{I}$):** When a structural gap is present, $\Psi_1 + \tau_{\text{bd}} < y_i \le \Psi_2 + \tau_{\text{bd}}$ (so the next-best discrete state at $y_i = \Psi_2$, e.g. US `11112` at $0.943$, is properly interior); in gap-free mode, $\Psi_1 + \tau_{\text{bd}} < y_i < \Psi_2 - \tau_{\text{bd}}$.

The exact component log-density / log-mass $\ln f_c(y_i \mid \mathbf{x}_i; \boldsymbol{\beta}_c, \eta_c)$ is:
$$\ln f_c(y_i) = \begin{cases} \ln \Phi\!\left(z_{ic}^{(1)}\right) & r_i = \text{L}, \\[6pt] -\eta_c - \dfrac{1}{2}\ln(2\pi) - \dfrac{1}{2} z_{ic}^2 & r_i = \text{I}, \\[6pt] \ln \bar{\Phi}\!\left(z_{ic}^{(2)}\right) = \ln \Phi\!\left(-z_{ic}^{(2)}\right) & r_i = \text{U}. \end{cases}$$

The observation log-likelihood and total log-likelihood are:
$$\ell_i(\boldsymbol{\theta}) = \operatorname{LSE}_{c=1}^{C} \Big( \ln \pi_{ic}(\boldsymbol{\delta}) + \ln f_c(y_i) \Big), \qquad \ell(\boldsymbol{\theta}) = \sum_{i=1}^{N} \ell_i(\boldsymbol{\theta}).$$

### 3.3 Exact Analytical Score Vector ($\nabla_{\boldsymbol{\theta}} \ell(\boldsymbol{\theta}) \in \mathbb{R}^K$)
Define the posterior component responsibility for observation $i$ and component $c$:
$$\gamma_{ic} = \Pr(C_i = c \mid y_i, \mathbf{x}_i, \mathbf{w}_i; \boldsymbol{\theta}) = \exp\!\Big(\ln \pi_{ic} + \ln f_c(y_i) - \ell_i(\boldsymbol{\theta})\Big), \qquad \sum_{c=1}^{C} \gamma_{ic} = 1.$$

By the mixture score identity $\nabla \ell_i = \sum_{c=1}^C \gamma_{ic} \big(\nabla \ln \pi_{ic} + \nabla \ln f_c(y_i)\big)$, we derive the exact partial derivatives of $\ln f_c(y_i)$ with respect to $(\mu_{ic}, \eta_c)$ across all three regimes:

1. **Lower-Censored Regime ($r_i = \text{L}$, $z_1 = z_{ic}^{(1)}$):**
   Since $\frac{\partial z_1}{\partial \mu_{ic}} = -\frac{1}{\sigma_c}$ and $\frac{\partial z_1}{\partial \eta_c} = -z_1$, with $\lambda^-(z_1) = \phi(z_1)/\Phi(z_1) > 0$:
   $$\frac{\partial \ln f_c}{\partial \mu_{ic}} = -\frac{\lambda^-(z_1)}{\sigma_c}, \qquad \frac{\partial \ln f_c}{\partial \eta_c} = -z_1 \, \lambda^-(z_1).$$
2. **Interior Uncensored Regime ($r_i = \text{I}$, $z = z_{ic}$):**
   Since $\frac{\partial z}{\partial \mu_{ic}} = -\frac{1}{\sigma_c}$ and $\frac{\partial z}{\partial \eta_c} = -z$:
   $$\frac{\partial \ln f_c}{\partial \mu_{ic}} = \frac{z}{\sigma_c}, \qquad \frac{\partial \ln f_c}{\partial \eta_c} = z^2 - 1.$$
3. **Upper / Gap-Censored Regime ($r_i = \text{U}$, $z_2 = z_{ic}^{(2)}$):**
   Since $\frac{d}{dz_2} \ln \bar{\Phi}(z_2) = -\frac{\phi(z_2)}{\bar{\Phi}(z_2)} = -\lambda^+(z_2)$, with $\frac{\partial z_2}{\partial \mu_{ic}} = -\frac{1}{\sigma_c}$ and $\frac{\partial z_2}{\partial \eta_c} = -z_2$:
   $$\frac{\partial \ln f_c}{\partial \mu_{ic}} = +\frac{\lambda^+(z_2)}{\sigma_c}, \qquad \frac{\partial \ln f_c}{\partial \eta_c} = +z_2 \, \lambda^+(z_2).$$

Combining with the posterior responsibilities $\gamma_{ic}$ yields the exact per-observation score blocks $\mathbf{s}_i = \nabla_{\boldsymbol{\theta}} \ell_i(\boldsymbol{\theta}) \in \mathbb{R}^K$:
$$\frac{\partial \ell_i}{\partial \boldsymbol{\beta}_c} = \gamma_{ic} \frac{\partial \ln f_c}{\partial \mu_{ic}} \, \mathbf{x}_i \in \mathbb{R}^p \qquad (c = 1, \dots, C),$$
$$\frac{\partial \ell_i}{\partial \eta_c} = \gamma_{ic} \frac{\partial \ln f_c}{\partial \eta_c} \in \mathbb{R} \qquad (c = 1, \dots, C),$$
$$\frac{\partial \ell_i}{\partial \boldsymbol{\delta}_m} = (\gamma_{im} - \pi_{im}) \, \mathbf{w}_i \in \mathbb{R}^q \qquad (m = 1, \dots, C - 1).$$
The total analytical gradient is $\mathbf{g}(\boldsymbol{\theta}) = \sum_{i=1}^{N} \mathbf{s}_i(\boldsymbol{\theta}) \in \mathbb{R}^K$.

### 3.4 Two-Stage Hybrid EM + BFGS Optimization Algorithm
Mixture log-likelihoods with censoring and structural gaps are non-concave with multiple local maxima and boundary singularities. `qaly-core` executes a deterministic two-stage optimizer across $S_{\text{restart}} \ge 1$ seeded initializations, retaining the converged solution with highest $\ell(\hat{\boldsymbol{\theta}})$.

#### Stage A: Censored/Gap EM Warm-Start
Given current parameters $\boldsymbol{\theta}^{(t)}$:

1. **E-Step (Posterior Responsibilities & Exact Truncated-Normal Conditional Moments):**
   Compute $\gamma_{ic}^{(t)}$ as in Section 3.3, together with the conditional first moment $\tilde{y}_{ic} = \mathbb{E}[Y_{ic}^* \mid y_i, C_i = c; \boldsymbol{\theta}^{(t)}]$ and conditional variance $\tilde{v}_{ic} = \operatorname{Var}(Y_{ic}^* \mid y_i, C_i = c; \boldsymbol{\theta}^{(t)})$:
   - **Lower-censored ($Y^* \le \Psi_1$, $z_1 = z_{ic}^{(1)}$):**
     $$\tilde{y}_{ic} = \mu_{ic} - \sigma_c \lambda^-(z_1), \qquad \tilde{v}_{ic} = \sigma_c^2 \Big( 1 - \lambda^-(z_1)\big(z_1 + \lambda^-(z_1)\big) \Big) \ge 0.$$
   - **Interior ($Y^* = y_i$):**
     $$\tilde{y}_{ic} = y_i, \qquad \tilde{v}_{ic} = 0.$$
   - **Upper / gap-censored ($Y^* \ge \Psi_2$, $z_2 = z_{ic}^{(2)}$):**
     $$\tilde{y}_{ic} = \mu_{ic} + \sigma_c \lambda^+(z_2), \qquad \tilde{v}_{ic} = \sigma_c^2 \Big( 1 + \lambda^+(z_2)\big(z_2 - \lambda^+(z_2)\big) \Big) \ge 0.$$
   *(Numerical verification: since $0 < \lambda^+(z)(\lambda^+(z) - z) < 1$ for all $z \in \mathbb{R}$ and $0 < \lambda^-(z)(z + \lambda^-(z)) < 1$ for all $z \in \mathbb{R}$, $\tilde{v}_{ic}$ is clamped at $\ge 0$ in extreme tails to prevent round-off negativity.)*

2. **M-Step (Closed-Form Weighted Regression + Variance + Multinomial Logit Newton):**
   For each component $c = 1, \dots, C$, with effective component mass $N_c = \sum_{i=1}^N \gamma_{ic}$:
   - Update $\boldsymbol{\beta}_c^{(t+1)}$ by solving the $p \times p$ weighted normal equations (with optional tiny ridge $\lambda_{\text{ridge}} \ge 0$ for numerical stability during early EM steps, set to $0$ during BFGS polish):
     $$\left(\mathbf{X}^\top \boldsymbol{\Gamma}_c \mathbf{X} + \lambda_{\text{ridge}} \mathbf{I}_p\right) \boldsymbol{\beta}_c^{(t+1)} = \mathbf{X}^\top \boldsymbol{\Gamma}_c \tilde{\mathbf{y}}_c, \qquad \boldsymbol{\Gamma}_c = \operatorname{diag}(\gamma_{1c}, \dots, \gamma_{Nc}).$$
   - Update $\sigma_c^{(t+1)}$ using the exact complete-data expected squared residual:
     $$\big(\sigma_c^{(t+1)}\big)^2 = \frac{1}{N_c} \sum_{i=1}^{N} \gamma_{ic} \Big[ \big(\tilde{y}_{ic} - \mathbf{x}_i^\top \boldsymbol{\beta}_c^{(t+1)}\big)^2 + \tilde{v}_{ic} \Big],$$
     clamped to $[\exp(\eta_{\min}), \exp(\eta_{\max})]$ (default $\sigma_c \in [10^{-4}, 10^2]$) to prevent Dirac-spike degeneracy.
   - For $C > 1$, update $\boldsymbol{\delta}^{(t+1)} \in \mathbb{R}^{(C-1)q}$ by maximizing $Q_{\delta}(\boldsymbol{\delta}) = \sum_{i=1}^N \sum_{c=1}^C \gamma_{ic} \ln \pi_{ic}(\boldsymbol{\delta})$ via 1–3 damped Newton–Raphson (IRLS) steps with exact gradient $\mathbf{g}_{\delta,m} = \sum_i (\gamma_{im} - \pi_{im}) \mathbf{w}_i$ and block Hessian
     $$\mathbf{H}_{\delta,(m, r)} = -\frac{\partial^2 Q_\delta}{\partial \boldsymbol{\delta}_m \partial \boldsymbol{\delta}_r^\top} = \sum_{i=1}^{N} \pi_{im} (\delta_{mr} - \pi_{ir}) \mathbf{w}_i \mathbf{w}_i^\top \in \mathbb{R}^{q \times q}.$$
   - Terminate EM when $|\ell^{(t+1)} - \ell^{(t)}| / (1 + |\ell^{(t)}|) < \varepsilon_{\text{EM}}$ or $t = T_{\text{EM}}$.

#### Stage B: BFGS Quasi-Newton Polish with Strong Wolfe Line Search
Starting from the EM solution $\boldsymbol{\theta}_0$, minimize $f(\boldsymbol{\theta}) = -\ell(\boldsymbol{\theta})$ with exact analytical gradient $\mathbf{g}_k = -\nabla_{\boldsymbol{\theta}} \ell(\boldsymbol{\theta}_k)$:
1. Maintain inverse Hessian approximation $\mathbf{B}_k \in \mathbb{R}^{K \times K}$ initialized at $\mathbf{B}_0 = \mathbf{I}_K$ (with Nocedal–Wright scaling $\mathbf{B}_1 = \frac{\mathbf{s}_0^\top \mathbf{y}_0}{\mathbf{y}_0^\top \mathbf{y}_0} \mathbf{I}_K$ after the first step).
2. Compute descent direction $\mathbf{p}_k = -\mathbf{B}_k \mathbf{g}_k$; if $\mathbf{g}_k^\top \mathbf{p}_k \ge 0$, reset $\mathbf{B}_k = \mathbf{I}_K$ and $\mathbf{p}_k = -\mathbf{g}_k$.
3. Execute Moré–Thuente / Nocedal–Wright zoom Strong Wolfe line search for step $\alpha_k > 0$ satisfying:
   $$f(\boldsymbol{\theta}_k + \alpha_k \mathbf{p}_k) \le f(\boldsymbol{\theta}_k) + c_1 \alpha_k \mathbf{g}_k^\top \mathbf{p}_k, \qquad |\mathbf{g}(\boldsymbol{\theta}_k + \alpha_k \mathbf{p}_k)^\top \mathbf{p}_k| \le c_2 |\mathbf{g}_k^\top \mathbf{p}_k|,$$
   with $c_1 = 10^{-4}$, $c_2 = 0.9$.
4. Update $\mathbf{s}_k = \alpha_k \mathbf{p}_k$, $\mathbf{y}_k = \mathbf{g}_{k+1} - \mathbf{g}_k$, $\rho_k = 1 / (\mathbf{y}_k^\top \mathbf{s}_k)$. If $\mathbf{y}_k^\top \mathbf{s}_k > 10^{-12} \|\mathbf{s}_k\|_2 \|\mathbf{y}_k\|_2$, apply the symmetric rank-2 BFGS update:
   $$\mathbf{B}_{k+1} = (\mathbf{I}_K - \rho_k \mathbf{s}_k \mathbf{y}_k^\top) \mathbf{B}_k (\mathbf{I}_K - \rho_k \mathbf{y}_k \mathbf{s}_k^\top) + \rho_k \mathbf{s}_k \mathbf{s}_k^\top.$$
5. Converge when $\|\mathbf{g}_k\|_\infty < \varepsilon_g$ (default $10^{-8}$) OR ($\|\mathbf{s}_k\|_\infty < \varepsilon_s$ and $|f_{k+1} - f_k| / (1 + |f_k|) < \varepsilon_r$, default $10^{-12}$).
6. **Canonical Label Identification:** Because mixture likelihoods are invariant under component permutations, post-convergence components are permuted so that sample-mean latent locations are non-decreasing: $\bar{\mu}_1 \le \bar{\mu}_2 \le \dots \le \bar{\mu}_C$, re-referencing $\boldsymbol{\delta}_m \leftarrow \boldsymbol{\delta}_{\pi(m)} - \boldsymbol{\delta}_{\pi(C)}$ so $\boldsymbol{\delta}_C = \mathbf{0}$.

### 3.5 Exact Expected Utility Prediction and Delta-Method SEs
Following Hernández Alava et al. (2012, Eq. 5) and Hernández Alava & Wailoo (2015, Eq. 4), for any covariate pair $(\mathbf{x}_i, \mathbf{w}_i)$:
$$\mathbb{E}[Y_i \mid \mathbf{x}_i, \mathbf{w}_i; \hat{\boldsymbol{\theta}}] = \sum_{c=1}^{C} \hat{\pi}_{ic} \, \hat{E}_{ic},$$
where the exact component conditional expectation accounting for lower censoring at $\Psi_1$ and the structural gap jump from $\Psi_2$ to $y_{\max} = 1$ is:
$$\hat{E}_{ic} = \Psi_1 \, \Phi\!\left(z_{ic}^{(1)}\right) + y_{\max} \, \bar{\Phi}\!\left(z_{ic}^{(2)}\right) + \mu_{ic} \Big(\Phi\!\left(z_{ic}^{(2)}\right) - \Phi\!\left(z_{ic}^{(1)}\right)\Big) + \sigma_c \Big(\phi\!\left(z_{ic}^{(1)}\right) - \phi\!\left(z_{ic}^{(2)}\right)\Big).$$
*(When lower censoring is disabled, $\Psi_1 = -\infty \implies \Phi(z_{ic}^{(1)}) = 0$, $\phi(z_{ic}^{(1)}) = 0$, and $\Psi_1 \Phi(z_{ic}^{(1)}) = 0$.)*

The exact analytical derivatives of $\hat{E}_{ic}$ for Delta-Method prediction standard errors are:
$$\frac{\partial \hat{E}_{ic}}{\partial \mu_{ic}} = \Phi\!\left(z_{ic}^{(2)}\right) - \Phi\!\left(z_{ic}^{(1)}\right) + \frac{y_{\max} - \Psi_2}{\sigma_c} \phi\!\left(z_{ic}^{(2)}\right),$$
$$\frac{\partial \hat{E}_{ic}}{\partial \eta_c} = \sigma_c \Big(\phi\!\left(z_{ic}^{(1)}\right) - \phi\!\left(z_{ic}^{(2)}\right)\Big) + (y_{\max} - \Psi_2) z_{ic}^{(2)} \phi\!\left(z_{ic}^{(2)}\right),$$
$$\frac{\partial \mathbb{E}[Y_i]}{\partial \boldsymbol{\delta}_m} = \hat{\pi}_{im} \Big(\hat{E}_{im} - \mathbb{E}[Y_i]\Big) \mathbf{w}_i \qquad (m = 1, \dots, C-1),$$
yielding $\nabla_{\boldsymbol{\theta}} \mathbb{E}[Y_i] \in \mathbb{R}^K$ and $\operatorname{SE}(\hat{y}_i) = \sqrt{\nabla_{\boldsymbol{\theta}} \mathbb{E}[Y_i]^\top \widehat{\mathbf{V}} \, \nabla_{\boldsymbol{\theta}} \mathbb{E}[Y_i]}$.
*(Note the extra term $\frac{y_{\max} - \Psi_2}{\sigma_c}\phi(z_{ic}^{(2)})$ arising directly from the discontinuous jump of height $y_{\max} - \Psi_2$ across the structural gap! When $\Psi_2 = y_{\max}$, that jump vanishes and $\partial \hat{E}_{ic}/\partial \mu_{ic}$ simplifies to the classic two-limit Tobit marginal effect $\Phi(z_2) - \Phi(z_1)$.)*

### 3.6 Observed Hessian, OPG, Huber–White Sandwich Covariance & DOF Corrections
At the converged MLE $\hat{\boldsymbol{\theta}} \in \mathbb{R}^K$ (assuming $N > K$):
1. **Per-Observation Score Matrix:** $\mathbf{S} \in \mathbb{R}^{N \times K}$ with row $i$ equal to $\mathbf{s}_i(\hat{\boldsymbol{\theta}})^\top = \nabla_{\boldsymbol{\theta}} \ell_i(\hat{\boldsymbol{\theta}})^\top$.
2. **Outer Product of Gradients (OPG / Meat):**
   $$\mathbf{J} = \sum_{i=1}^{N} \mathbf{s}_i \mathbf{s}_i^\top = \mathbf{S}^\top \mathbf{S} \in \mathbb{R}^{K \times K}.$$
3. **Observed Information Matrix (Negative Hessian / Bread):**
   Computed via central finite differences of the **exact analytical gradient** $\mathbf{g}(\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \ell(\boldsymbol{\theta})$ using optimal step $h_j = \varepsilon^{1/3} \max(1, |\hat{\theta}_j|)$ ($\varepsilon^{1/3} \approx 6.055 \times 10^{-6}$, yielding truncation error $O(\varepsilon^{2/3}) \approx 10^{-11}$):
   $$\tilde{H}_{:, j} = -\frac{\mathbf{g}(\hat{\boldsymbol{\theta}} + h_j \mathbf{e}_j) - \mathbf{g}(\hat{\boldsymbol{\theta}} - h_j \mathbf{e}_j)}{2 h_j}, \qquad \mathbf{H} = \frac{1}{2}\big(\tilde{\mathbf{H}} + \tilde{\mathbf{H}}^\top\big) \in \mathbb{R}^{K \times K}.$$
4. **Covariance Estimators:**
   - **Model-Based Inverse Hessian:** $\widehat{\mathbf{V}}_{\text{Hess}} = \mathbf{H}^{-1}$.
   - **OPG (BHHH):** $\widehat{\mathbf{V}}_{\text{OPG}} = \mathbf{J}^{-1}$.
   - **Asymptotic Huber–White Sandwich (White 1982):**
     $$\widehat{\mathbf{V}}_{\text{SW}} = \mathbf{H}^{-1} \mathbf{J} \mathbf{H}^{-1}.$$
   - **Small-Sample DOF-Corrected Huber–White Sandwich:**
     $$\widehat{\mathbf{V}}_{\text{SW,dof}} = \frac{N}{N - K} \, \mathbf{H}^{-1} \mathbf{J} \mathbf{H}^{-1}, \qquad \text{df}_{\text{resid}} = N - K.$$
   - **Standard Errors, Wald $z$-Statistics, Two-Sided $p$-Values, and 95% CIs:**
     $$\operatorname{SE}(\hat{\theta}_j) = \sqrt{[\widehat{\mathbf{V}}]_{jj}}, \qquad z_j = \frac{\hat{\theta}_j}{\operatorname{SE}(\hat{\theta}_j)}, \qquad p_j = 2 \bar{\Phi}(|z_j|), \qquad \text{CI}_{95\%} = \hat{\theta}_j \pm z_{0.975} \operatorname{SE}(\hat{\theta}_j).$$
5. **Model Selection Criteria:**
   $$\text{AIC} = -2\ell(\hat{\boldsymbol{\theta}}) + 2K, \qquad \text{AICc} = \text{AIC} + \frac{2K(K+1)}{N - K - 1} \;\; (N > K + 1), \qquad \text{BIC} = -2\ell(\hat{\boldsymbol{\theta}}) + K \ln N.$$

### 3.7 Edge Cases and Algorithmic Complexity
- **Edge Cases:** $N \le K$ rejects inference with `QalyError::InvalidParameter`. Collinear columns in $\mathbf{X}$ or $\mathbf{W}$ or collapsed components ($N_c < p + 1$) are caught cleanly during pivoting/inversion (`SingularMatrix` / `NonPositiveDefinite`). Observations inside the forbidden gap $(\Psi_2, y_{\max})$ raise `QalyError::InvalidParameter` unless gap-free censoring ($\Psi_2 = y_{\max}$) is explicitly configured.
- **Complexity:**
  - Single log-likelihood + analytical gradient evaluation: $O\big(N C (p + q)\big)$ (parallelized over row chunks via `std::thread::scope`).
  - EM iteration: $O\big(N C (p^2 + q^2) + C p^3 + (C-1)^3 q^3\big)$.
  - BFGS iteration: $O\big(N C (p + q) + K^2\big)$.
  - Final Hessian + sandwich covariance: $O\big(K \cdot N C (p + q) + N K^2 + K^3\big)$.

---

## 4. GBD-Style Abridged Life-Table, YLL, YLD, Comorbidity & DALY with 10,000-Draw Monte Carlo UIs

Based on Murray et al. (2012, *The Lancet* 380(9859): 2197–2223), Salomon et al. (2012, *The Lancet* 380: 2129–2143), Chiang (1984), Preston, Heuveline & Guillot (2001), and Arias et al. (2018, CDC NCHS USALEEP).

### 4.1 Abridged Period Life Table and Chiang Analytical Variance
Consider $A$ contiguous age intervals $[x_a, x_a + n_a)$ for $a = 0, 1, \dots, A - 1$, where intervals $0, \dots, A-2$ are closed ($n_a > 0$) and interval $A-1$ is open-ended ($[x_\omega, \infty)$, $n_{A-1} = \infty$). Standard 20-age-group GBD/USALEEP partition: `<1, 1–4, 5–9, 10–14, ..., 85–89, 90+` (or 19 groups ending at `85+`).

Given mid-year population $P_a > 0$ and death counts $D_a \ge 0$ in each age group $a$, radix $l_0 = 100{,}000$:

1. **Age-Specific Mortality Rate:**
   $${}_{n_a} m_{x_a} = \frac{D_a}{P_a}.$$
2. **Separation Factor (${}_{n_a} a_{x_a}$, average person-years lived in $[x_a, x_a+n_a)$ by decedents):**
   User-supplied ${}_{n_a} a_{x_a} \in (0, n_a)$, or standard Preston/Keyfitz defaults:
   - Infant ($x_0 = 0, n_0 = 1$): ${}_1 a_0 = 0.07 + 1.7 \, {}_1 m_0$ if ${}_1 m_0 < 0.107$, else $0.330$ (standard Coale–Demeny/Keyfitz linear schedule).
   - Early childhood ($x_1 = 1, n_1 = 4$): ${}_4 a_1 = 1.50$ (or $1.522 - 1.518 \, {}_1 m_0$ when ${}_1 m_0 < 0.107$).
   - Closed 5-year intervals ($n_a = 5$): ${}_5 a_{x_a} = 2.50$.
   - Open terminal interval ($a = A-1$): ${}_\infty a_\omega = 1 / m_\omega$ (requiring $m_\omega > 0$).
3. **Probability of Dying (${}_{n_a} q_{x_a}$) and Survival (${}_{n_a} p_{x_a}$):**
   $${}_{n_a} q_{x_a} = \min\!\left(1, \; \frac{n_a \cdot {}_{n_a} m_{x_a}}{1 + (n_a - {}_{n_a} a_{x_a}) \, {}_{n_a} m_{x_a}}\right) \;\; (a < A - 1), \qquad {}_{\infty} q_\omega = 1, \qquad {}_{n_a} p_{x_a} = 1 - {}_{n_a} q_{x_a}.$$
4. **Survivorship ($l_x$) and Life-Table Deaths (${}_n d_x$):**
   $$l_{x_0} = l_0 = 100{,}000, \qquad {}_{n_a} d_{x_a} = l_{x_a} \, {}_{n_a} q_{x_a}, \qquad l_{x_{a+1}} = l_{x_a} - {}_{n_a} d_{x_a}.$$
5. **Person-Years Lived (${}_n L_x$), Cumulative Person-Years ($T_x$), and Life Expectancy ($e_x$):**
   $${}_{n_a} L_{x_a} = n_a l_{x_{a+1}} + {}_{n_a} a_{x_a} \, {}_{n_a} d_{x_a} \;\; (a < A - 1), \qquad {}_{\infty} L_\omega = \frac{l_\omega}{m_\omega},$$
   $$T_{x_a} = \sum_{j=a}^{A-1} {}_{n_j} L_{x_j} \quad (\text{reverse Neumaier sum}), \qquad e_{x_a} = \frac{T_{x_a}}{l_{x_a}} \quad (l_{x_a} > 0).$$
6. **Chiang (1984) Analytical Variance and Standard Error of $e_x$:**
   Using Chiang's binomial variance of ${}_n q_x$ (with ${}_n \hat{N}_x = D_a / {}_n q_{x_a}$ effective cohort exposed, equivalently $P_a / (1 - (1 - a_a/n_a) {}_n q_{x_a})$):
   $$\operatorname{Var}({}_{n_a} q_{x_a}) = \begin{cases} \dfrac{{}_{n_a} q_{x_a}^2 (1 - {}_{n_a} q_{x_a})}{D_a} & D_a > 0,\; a < A-1, \\ 0 & D_a = 0 \text{ or } a = A-1. \end{cases}$$
   Propagating via the Delta Method gives the exact Chiang (1984) variance of $e_{x_a}$:
   $$\operatorname{Var}(e_{x_a}) = \frac{1}{l_{x_a}^2} \sum_{j=a}^{A-2} l_{x_j}^2 \Big[(n_j - {}_{n_j} a_{x_j}) + e_{x_{j+1}}\Big]^2 \operatorname{Var}({}_{n_j} q_{x_j}) + \frac{l_\omega^2}{l_{x_a}^2} \operatorname{Var}(e_\omega),$$
   where $\operatorname{Var}(e_\omega) = 0$ in strict Chiang (1984) and $\operatorname{Var}(e_\omega) = \frac{1}{D_\omega m_\omega^2}$ (for $D_\omega > 0$) under the Silcocks et al. (2001) / USALEEP open-interval mortality-rate variance correction. Both modes are exposed in `LifeTableVarianceMethod`. $\operatorname{SE}(e_{x_a}) = \sqrt{\operatorname{Var}(e_{x_a})}$.

### 4.2 GBD 2010 Normative Standard Reference Life Table
From Murray et al. (2012, *The Lancet* 380(9859): 2197–2223, Table 1), constructed from the lowest observed age-specific mortality rates in populations $> 5$ million, unified across sexes ($e^*(0) = 86.02$ years):

| Exact Age $x$ | $e^*(x)$ (years) | Exact Age $x$ | $e^*(x)$ (years) | Exact Age $x$ | $e^*(x)$ (years) |
|---:|---:|---:|---:|---:|---:|
| 0 | 86.02 | 35 | 51.53 | 75 | 14.80 |
| 1 | 85.21 | 40 | 46.64 | 80 | 10.99 |
| 5 | 81.25 | 45 | 41.79 | 85 | 7.61 |
| 10 | 76.27 | 50 | 37.05 | 90 | 5.05 |
| 15 | 71.29 | 55 | 32.38 | 95 | 3.31 |
| 20 | 66.35 | 60 | 27.81 | 100 | 2.23 |
| 25 | 61.40 | 65 | 23.29 | 105 | 1.56 |
| 30 | 56.46 | 70 | 18.93 | | |

For any continuous mean age at death $\tilde{x} \in [x_k, x_{k+1}]$, standard remaining life expectancy $e^*(\tilde{x})$ is evaluated by exact piecewise linear interpolation:
$$e^*(\tilde{x}) = e^*(x_k) + \frac{\tilde{x} - x_k}{x_{k+1} - x_k} \big(e^*(x_{k+1}) - e^*(x_k)\big),$$
clamped to $e^*(0) = 86.02$ for $\tilde{x} \le 0$ and $e^*(105) = 1.56$ for $\tilde{x} \ge 105$ (or exponential decay tail if configured).

### 4.3 Years of Life Lost (YLL)
For age group $a \in \{0,\dots,A-1\}$ (mean age at death $\tilde{x}_a = x_a + \bar{a}_a$) and cause $c \in \{0,\dots,M-1\}$ with deaths $D_{a,c} \ge 0$ and standard remaining life expectancy $L_a^* = e^*(\tilde{x}_a)$:

1. **GBD 2010+ Standard (Murray et al. 2012; undiscounted $r = 0$, uniform age weighting $K = 0$):**
   $$\text{YLL}_{a, c} = D_{a, c} \cdot L_a^*.$$
2. **Generalized GBD 1990 Discounted & Age-Weighted Form (Murray 1994; optional $r \ge 0, K \in [0, 1], \beta > 0, C > 0$):**
   $$\text{YLL}_{\text{unit}}(\tilde{x}, L; r, K, \beta, C) = \int_{\tilde{x}}^{\tilde{x}+L} \Big[ K C u e^{-\beta u} + (1 - K) \Big] e^{-r(u - \tilde{x})}\, du.$$
   Evaluating analytically for $r > 0$ and $\gamma = r + \beta$:
   $$\text{YLL}_{\text{unit}} = \frac{K C e^{r \tilde{x}}}{\gamma^2} \Big[ e^{-\gamma(\tilde{x}+L)}\big(-\gamma(\tilde{x}+L) - 1\big) - e^{-\gamma \tilde{x}}\big(-\gamma \tilde{x} - 1\big) \Big] + \frac{1 - K}{r}\big(1 - e^{-r L}\big),$$
   with smooth analytical limit $\frac{1-K}{r}(1 - e^{-r L}) \to (1-K)L$ as $r \to 0$ (via $-\operatorname{expm1}(-r L)/r$).

### 4.4 Years Lived with Disability (YLD) and Comorbidity Adjustment
In GBD 2010+ (Murray et al. 2012; Salomon et al. 2012), YLD is prevalence-based rather than incidence-based. For age group $a$ (population $N_a > 0$) and cause/sequela $c$ with prevalence $p_{a,c} \in [0, 1]$ and disability weight $\text{DW}_c \in [0, 1]$:

1. **Unadjusted (Raw) YLD:**
   $$\text{YLD}_{a, c}^{\text{raw}} = N_a \cdot p_{a, c} \cdot \text{DW}_c.$$
2. **Multiplicative Comorbidity Adjustment (Preventing $\text{DW} > 1$):**
   Under independent co-occurrence $I_{a,c} \sim \operatorname{Bernoulli}(p_{a,c})$ across causes $c = 1, \dots, M$, an individual's combined disability weight is
   $$\text{DW}_{\text{comb}} = 1 - \prod_{c=1}^{M} (1 - I_{a,c} \, \text{DW}_c) \in [0, 1].$$
   `qaly-core` supports two comorbidity adjustment estimators:
   - **Exact Analytical Multiplicative Adjustment (Deterministic, $O(M)$ per age group, parity $\le 10^{-10}$):**
     By independence of $I_{a,c}$, the exact expected population-average combined disability weight in age group $a$ is:
     $$\overline{\text{DW}}_a^{\text{comb}} = \mathbb{E}\!\left[1 - \prod_{c=1}^{M} (1 - I_{a,c} \, \text{DW}_c)\right] = 1 - \prod_{c=1}^{M} (1 - p_{a,c} \, \text{DW}_c) = -\operatorname{expm1}\!\left(\sum_{c=1}^{M} \ln(1 - p_{a,c} \, \text{DW}_c)\right).$$
     Let $S_a^{\text{raw}} = \sum_{c=1}^{M} p_{a,c} \, \text{DW}_c$. When $S_a^{\text{raw}} > 0$, proportional attribution allocates the combined disability burden back to each cause $c$:
     $$\kappa_a = \frac{\overline{\text{DW}}_a^{\text{comb}}}{S_a^{\text{raw}}} \in (0, 1], \qquad \text{YLD}_{a,c}^{\text{adj}} = \kappa_a \, \text{YLD}_{a,c}^{\text{raw}},$$
     guaranteeing exact conservation $\sum_{c=1}^{M} \text{YLD}_{a,c}^{\text{adj}} = N_a \, \overline{\text{DW}}_a^{\text{comb}} \le N_a$.
   - **GBD Microsimulation Comorbidity Adjustment (Murray et al. 2012, Appendix):**
     Draw $S$ synthetic individuals ($S = 40{,}000$ default) per age group $a$ with independent $I_{s,c} \sim \operatorname{Bernoulli}(p_{a,c})$, compute $\text{DW}_s = 1 - \prod_{c: I_{s,c}=1} (1 - \text{DW}_c)$ and additive sum $W_s = \sum_{c: I_{s,c}=1} \text{DW}_c$, attribute $\text{DW}_{s,c}^{\text{adj}} = \text{DW}_s \cdot \frac{I_{s,c} \text{DW}_c}{W_s}$ whenever $W_s > 0$, and scale $\text{YLD}_{a,c}^{\text{sim}} = \frac{N_a}{S} \sum_{s=1}^{S} \text{DW}_{s,c}^{\text{adj}}$.

### 4.5 DALY Aggregation and Age-Standardized Rates
$$\text{DALY}_{a, c} = \text{YLL}_{a, c} + \text{YLD}_{a, c}, \qquad \text{DALY}_{\cdot, c} = \sum_{a=0}^{A-1} \text{DALY}_{a, c}, \qquad \text{DALY}_{a, \cdot} = \sum_{c=0}^{M-1} \text{DALY}_{a, c}, \qquad \text{DALY}_{\text{total}} = \sum_{a, c} \text{DALY}_{a, c}.$$
Rates per 100,000 population:
- Age-specific rate: $R_{a, c} = 10^5 \cdot \frac{\text{DALY}_{a,c}}{N_a}$.
- Crude rate: $R_{\text{crude}, c} = 10^5 \cdot \frac{\text{DALY}_{\cdot, c}}{\sum_a N_a}$.
- Age-Standardized Rate (ASR) with standard weights $w_a \ge 0$, $\sum_{a=0}^{A-1} w_a = 1$:
  $$\text{ASR}_c = \sum_{a=0}^{A-1} w_a R_{a, c} = 10^5 \sum_{a=0}^{A-1} w_a \frac{\text{DALY}_{a, c}}{N_a}.$$

### 4.6 10,000-Draw Monte Carlo Uncertainty Intervals (UIs)
For $R = 10{,}000$ independent draws $r = 0, 1, \dots, R-1$, each draw $r$ receives an independent deterministic RNG state derived from `(master_seed, draw_index)` via `SplitMix64` $\to$ `Xoshiro256++`, guaranteeing bit-for-bit identical output across any thread count under `std::thread::scope`.

#### Draw-Level Sampling Distributions
1. **Deaths ($D_{a,c}^{(r)} \ge 0$, Gamma moment-matched):**
   Given mean $\mu_D = D_{a,c} > 0$ and standard error $s_D = \text{SE}(D_{a,c}) > 0$:
   $$k = \left(\frac{\mu_D}{s_D}\right)^2, \qquad \theta = \frac{s_D^2}{\mu_D}, \qquad D_{a,c}^{(r)} \sim \operatorname{Gamma}(k, \theta)$$
   sampled via Marsaglia & Tsang (2000) (exact mean $\mu_D$, variance $s_D^2$, strictly non-negative). If $s_D = 0$ or $\mu_D = 0$, $D_{a,c}^{(r)} = \mu_D$.
2. **Prevalence ($p_{a,c}^{(r)} \in [0, 1]$, Beta moment-matched):**
   Given mean $\mu_p \in (0, 1)$ and standard error $s_p > 0$, enforce feasibility variance cap $v = \min\big(s_p^2, 0.99 \, \mu_p (1 - \mu_p)\big)$ and set:
   $$\nu = \frac{\mu_p (1 - \mu_p)}{v} - 1 > 0, \qquad \alpha = \mu_p \nu, \qquad \beta = (1 - \mu_p) \nu, \qquad p_{a,c}^{(r)} = \frac{G_1}{G_1 + G_2},$$
   with independent $G_1 \sim \operatorname{Gamma}(\alpha, 1)$, $G_2 \sim \operatorname{Gamma}(\beta, 1)$.
3. **Disability Weight ($\text{DW}_c^{(r)} \in [0, 1]$, Beta moment-matched):**
   Same exact Beta moment-matching from $(\text{DW}_c, \text{SE}(\text{DW}_c))$, shared across age groups within draw $r$ (preserving GBD across-age correlation of cause disability weight!).
4. **Life Expectancy Uncertainty (Optional, e.g., CDC USALEEP `se_le_birth_yr`):**
   When standard/empirical remaining life expectancy carries $\text{SE}(L_a) > 0$, draw $L_a^{(r)} = \max\big(0, L_a + \text{SE}(L_a) Z^{(r)}\big)$ (or Gamma moment-matched).

#### Coherence and Summary Quantiles
On every draw $r \in \{0, \dots, R-1\}$, compute $\text{YLL}_{a,c}^{(r)}$, comorbidity-adjusted $\text{YLD}_{a,c}^{(r)}$, and $\text{DALY}_{a,c}^{(r)} = \text{YLL}_{a,c}^{(r)} + \text{YLD}_{a,c}^{(r)}$ before aggregating to cause, age, and grand totals. For every reported metric $M$:
- Point estimate $M_{\text{point}}$ (from deterministic evaluation at mean inputs),
- Posterior mean $\bar{M} = \frac{1}{R}\sum_{r=0}^{R-1} M^{(r)}$ and SD $s_M$ (Welford $R-1$),
- Median $Q(0.50)$ and 95% Uncertainty Interval $\big[Q(0.025), \; Q(0.975)\big]$ via Hyndman–Fan Type 7 quantiles.

### 4.7 Edge Cases and Algorithmic Complexity
- **Edge Cases:** Zero population $P_a \le 0$ or non-positive terminal mortality $m_\omega \le 0$ returns `QalyError::InvalidLifeTable`. Prevalence or disability weight outside $[0, 1]$ or negative SE returns `QalyError::InvalidParameter`. $R < 2$ draws returns `QalyError::InvalidMonteCarloConfig`.
- **Complexity:**
  - Abridged life table + Chiang SE: $O(A^2)$ ($A = 20 \implies < 1\,\mu\text{s}$).
  - Deterministic YLL/YLD/DALY ($A$ age groups $\times M$ causes): $O(A M)$.
  - $R$-draw Monte Carlo UIs ($A = 20, M = 50, R = 10{,}000$): $O\big(R A M + (A + M + 1) R \log R\big)$ parallelized cleanly across cores.

---

## 5. Benchmark & Empirical Validation Specifications

1. **Real Empirical CDC Data (`$REAL_DATA_DIR`):**
   - `cdc_usaleep_real.csv` (20,000 US Census tracts, NCHS/CDC USALEEP 2010–2015): census-tract life expectancy at birth (`le_birth_yr`) and Chiang SE (`se_le_birth_yr`) for empirical life-expectancy uncertainty and YLL gap validation.
   - `cdc_places_acs_real.csv` (20,000 tract-measure rows, CDC PLACES/ACS 2017–2021): small-area prevalence (`data_value`), margin of error (`moe`), and population (`total_population`) for real-data prevalence Beta-UI and population-weighted burden benchmarks.
2. **Scale & Parity Datasets (Deterministic Seeded Generators):**
   - **GBD Scale Benchmark:** 20 age groups $\times$ 50 causes deterministic YLL/YLD/DALY + 10,000-draw Monte Carlo UIs.
   - **ALDVMM Scale Benchmark:** $N = 25{,}000$ synthetic EQ-5D-5L utility observations generated from a known 3-component ALDVMM ($p = 4$ covariates, $q = 3$ mixing covariates, US tariff bounds $\Psi_1 = -0.573, \Psi_2 = 0.943$).
   - **ALDVMM Parity Dataset:** $N = 2{,}000$ multi-component EQ-5D-5L dataset cross-verified against an independent Python/SciPy (or R `aldvmm`) reference to $\le 10^{-7}$.

---

## 6. Academic References

1. **Pickard AS, Law EH, Jiang R, Pullenayegum E, Shaw JW, Xie F, Oppe M, Boye KS, Chapman RH, Gong CL, Balch A, Busschbach JJV.** (2019). *United States Valuation of EQ-5D-5L Health States Using an International Protocol.* **Value in Health**, 22(8): 931–941. doi:10.1016/j.jval.2019.02.009.
2. **Devlin NJ, Shah KK, Feng Y, Mulhern B, van Hout B.** (2018). *Valuing health-related quality of life: An EQ-5D-5L value set for England.* **Health Economics**, 27(1): 7–22. doi:10.1002/hec.3564.
3. **Ludwig K, Graf von der Schulenburg JM, Greiner W.** (2018). *German Value Set for the EQ-5D-5L.* **PharmacoEconomics**, 36(6): 663–674. doi:10.1007/s40273-018-0615-8.
4. **Hernández Alava M, Wailoo AJ, Ara R.** (2012). *Tails from the Peak District: Adjusted Limited Dependent Variable Mixture Models of EQ-5D Questionnaire Health State Utility Values.* **Value in Health**, 15(3): 550–561. doi:10.1016/j.jval.2011.12.014.
5. **Hernández Alava M, Wailoo A, Wolfe F, Michaud K.** (2014). *A Comparison of Direct and Indirect Methods for the Estimation of Health Utilities from Clinical Outcomes.* **Medical Decision Making**, 34(7): 919–930. doi:10.1177/0272989X13500720.
6. **Hernández Alava M, Wailoo A.** (2015). *Fitting adjusted limited dependent variable mixture models to EQ-5D.* **The Stata Journal**, 15(3): 737–750. doi:10.1177/1536867X1501500307.
7. **Murray CJL, Vos T, Lozano R, Naghavi M, Flaxman AD, Michaud C, Ezzati M, Shibuya K, Salomon JA, et al.** (2012). *Disability-adjusted life years (DALYs) for 291 diseases and injuries in 21 regions, 1990–2010: a systematic analysis for the Global Burden of Disease Study 2010.* **The Lancet**, 380(9859): 2197–2223. doi:10.1016/S0140-6736(12)61689-4.
8. **Salomon JA, Vos T, Hogan DR, Gagnon M, Naghavi M, Mokdad A, et al.** (2012). *Common values in assessing health outcomes from disease and injury: disability weights measurement study for the Global Burden of Disease Study 2010.* **The Lancet**, 380(9859): 2129–2143.
9. **Chiang CL.** (1984). *The Life Table and Its Applications.* Malabar, FL: Robert E. Krieger Publishing Company.
10. **Preston SH, Heuveline P, Guillot M.** (2001). *Demography: Measuring and Modeling Population Processes.* Oxford: Blackwell Publishing.
11. **Arias E, Escobedo LA, Kennedy J, Fu C, Cisewski J.** (2018). *U.S. Small-Area Life Expectancy Estimates Project: Methodology and Results Summary.* Vital and Health Statistics, Series 2, No. 181. Hyattsville, MD: National Center for Health Statistics.
12. **White H.** (1982). *Maximum Likelihood Estimation of Misspecified Models.* **Econometrica**, 50(1): 1–25.
13. **Marsaglia G, Tsang WW.** (2000). *A Simple Method for Generating Gamma Variables.* **ACM Transactions on Mathematical Software**, 26(3): 363–372.
14. **Hyndman RJ, Fan Y.** (1996). *Sample Quantiles in Statistical Packages.* **The American Statistician**, 50(4): 361–365.
15. **Neumaier A.** (1974). *Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen.* **Zeitschrift für Angewandte Mathematik und Mechanik**, 54(1): 39–51.
