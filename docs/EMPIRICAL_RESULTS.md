# Empirical Public-Data Replication Results (`qaly-rs`)

All estimates, uncertainty intervals, model-selection criteria, and timings in this document were generated directly by executing the compiled pure-Rust `qaly` binary (`qaly 0.1.0`) via [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) on authoritative federal public-health datasets in `$REAL_DATA_DIR` (run timestamp: `2026-12-29T17:28:56Z`, host: `agentbox2`, `x86_64`). No values are simulated, hand-transcribed, or extrapolated.

## 1. Primary Agency Provenance & Data Audit

| Dataset | Primary Federal Agency | Vintage / Period | Fleet File (`$REAL_DATA_DIR`) | Size (bytes) | Raw Rows | Clean Valid Rows | Geographic Coverage |
|---|---|---|---|---:|---:|---:|---|
| **USALEEP** | CDC / National Center for Health Statistics (NCHS), RWJF & NAPHSIS | `2010-2015` (2010 Census tracts) | `cdc_usaleep_real.csv` | 1,137,880 | 20,000 | 20,000 (0 dropped) | 14 states/jurisdictions, 20,000 tracts |
| **PLACES / ACS SDOH** | CDC PLACES (*Local Data for Better Health*) & U.S. Census Bureau ACS 5-Year | `2017-2021` (2010 Census tracts) | `cdc_places_acs_real.csv` | 2,737,007 | 20,000 | 19,966 (34 missing/zero-pop dropped) | 29 states, 2,689 unique tracts, 9 SDOH measures |
| **USALEEP × PLACES Linked Panel** | Exact 11-digit 2010 Census Tract FIPS inner join | 2010–2015 $e_0$ $\bowtie$ 2017–2021 SDOH | In-memory / temp CSV (ephemeral) | — | 1,679 overlapping tracts | 1,372 complete 9-measure tracts | 3 states: AL (859), AZ (379), AK (134) |

**Normative reference standard embedded in `qaly-core`:** GBD 2010 Standard Reference Life Table (Murray et al., 2012, *The Lancet* 380(9859): 2197–2223, Table 1), with normative life expectancy at birth $e^*(0) = 86.02$ years. All raw source CSVs remain outside version control (`benchmarks/data/*.csv` is gitignored).

## 2. Panel A — CDC / NCHS USALEEP Census-Tract Life Expectancy & GBD 2010 Gap

Executed via `qaly estimate --input $REAL_DATA_DIR/cdc_usaleep_real.csv --mode usaleep --draws 10000 --seed 20261000 --threads 16` (**126.03 ms** end-to-end, propagating 200,000,000 tract-draw normal perturbations of published Chiang standard errors).

### 2.1 National 14-State Summary ($N = 20{,}000$ Census Tracts)

| Metric | Observed Estimate | Unit / Notes |
|---|---:|---|
| Valid Census Tracts ($N$) | 20,000 | 14 states/jurisdictions (`01`–`17`) |
| Mean Life Expectancy at Birth ($\bar{e}_0$) | **78.7756** | years (SD = 3.9696 yr) |
| Distribution: Min / Q25 / Median / Q75 / Max | 59.9 / 76.2 / 79.0 / 81.5 / 93.4 | years (range = 33.5 yr) |
| Mean Published Chiang Standard Error ($\overline{\text{SE}}(e_0)$) | 1.9250 | years |
| Tracts At or Above GBD 2010 Frontier ($e_0 \ge 86.02$ yr) | 534 (2.67%) | zero normative gap ($\max(e^*(0) - e_0, 0) = 0$) |
| Mean GBD 2010 Normative Gap ($\bar{g} = \frac{1}{N}\sum \max(86.02 - e_{0,i}, 0)$) | **7.2812** | years lost per birth relative to GBD 2010 standard |
| 10,000-Draw Monte Carlo Mean $e_0$ (95% UI) | 78.7754 [78.7472, 78.8041] | Chiang SE propagation (`Xoshiro256++`) |
| 10,000-Draw Monte Carlo Mean GBD Gap (95% UI) | 7.3469 [7.3203, 7.3733] | Jensen upward shift (+0.0657 yr) from $\max(\cdot, 0)$ convexity near 86.02 yr |

### 2.2 State-Level Decomposition (All 14 States/Jurisdictions, Ranked by Mean $e_0$)

| Rank | State | Tracts | Mean $e_0$ (yr) | SD (yr) | IQR [Q25, Q75] | Min–Max (yr) | Mean Chiang SE | GBD 2010 Gap (yr) | MC Gap 95% UI (yr) | `qaly` (ms) |
|---:|---|---:|---:|---:|---|---|---:|---:|---|---:|
| 1 | HI (Hawaii) | 282 | 81.315 | 3.420 | [79.0, 83.6] | 70.8–92.2 | 1.949 | 4.841 | [4.771, 5.191] | 2.63 |
| 2 | CA (California) | 7,516 | 80.231 | 3.417 | [77.9, 82.4] | 64.4–93.4 | 1.970 | 5.846 | [5.898, 5.984] | 56.56 |
| 3 | CT (Connecticut) | 783 | 80.101 | 3.295 | [78.0, 82.3] | 68.9–89.1 | 1.788 | 5.942 | [5.883, 6.132] | 5.64 |
| 4 | CO (Colorado) | 1,075 | 79.466 | 3.440 | [77.4, 81.7] | 67.3–89.5 | 2.053 | 6.580 | [6.535, 6.781] | 7.62 |
| 5 | ID (Idaho) | 286 | 79.086 | 2.925 | [77.0, 81.0] | 70.1–89.2 | 1.688 | 6.952 | [6.783, 7.181] | 3.03 |
| 6 | AK (Alaska) | 148 | 78.916 | 3.493 | [77.1, 81.0] | 65.7–86.9 | 2.014 | 7.118 | [6.859, 7.515] | 1.99 |
| 7 | FL (Florida) | 3,762 | 78.375 | 3.989 | [75.8, 81.0] | 61.1–91.6 | 1.943 | 7.679 | [7.678, 7.803] | 24.26 |
| 8 | AZ (Arizona) | 1,299 | 78.365 | 3.365 | [76.1, 80.5] | 65.8–90.8 | 2.005 | 7.682 | [7.615, 7.837] | 8.83 |
| 9 | IL (Illinois) | 953 | 78.092 | 4.607 | [75.6, 81.2] | 59.9–90.0 | 1.999 | 7.960 | [7.888, 8.145] | 7.02 |
| 10 | DE (Delaware) | 198 | 77.794 | 3.226 | [75.8, 80.0] | 68.2–86.1 | 1.822 | 8.226 | [7.994, 8.519] | 2.01 |
| 11 | GA (Georgia) | 1,774 | 76.615 | 3.536 | [74.2, 79.0] | 63.3–87.6 | 1.818 | 9.409 | [9.340, 9.516] | 12.23 |
| 12 | DC (District of Columbia) | 165 | 76.408 | 5.182 | [72.3, 80.5] | 63.2–90.7 | 2.023 | 9.693 | [9.422, 10.041] | 1.95 |
| 13 | AR (Arkansas) | 658 | 75.627 | 3.373 | [73.4, 77.6] | 65.8–89.6 | 1.707 | 10.399 | [10.277, 10.548] | 4.98 |
| 14 | AL (Alabama) | 1,101 | 74.814 | 3.525 | [72.6, 77.1] | 63.6–88.2 | 1.718 | 11.208 | [11.107, 11.322] | 8.14 |

Across the 14 jurisdictions in the USALEEP extract, tract-mean life expectancy spans **6.50 years** from Hawaii (81.315 yr, GBD gap 4.841 yr) to Alabama (74.814 yr, GBD gap 11.208 yr). Within-state tract dispersion is widest in the District of Columbia (SD = 5.182 yr, range 63.2–90.7 yr).

### 2.3 USALEEP Abridged Life-Table Estimation Flag Stratification

| USALEEP Estimation Flag | Tracts | Share (%) | Mean $e_0$ (yr) | SD (yr) | Mean Chiang SE (yr) | GBD 2010 Gap (yr) | MC $e_0$ 95% UI (yr) |
|---|---:|---:|---:|---:|---:|---:|---|
| Flag 1 — Observed (direct abridged life table) | 1,441 | 7.21% | 76.804 | 3.893 | 1.876 | 9.227 | [76.699, 76.905] |
| Flag 2 — Predicted (model-imputed mortality) | 2,947 | 14.73% | 78.088 | 2.705 | 1.635 | 7.932 | [78.024, 78.151] |
| Flag 3 — Hybrid (observed + predicted) | 15,612 | 78.06% | 79.087 | 4.106 | 1.984 | 6.979 | [79.054, 79.120] |

## 3. Panel B — CDC PLACES / ACS 5-Year SDOH Burden & Multiplicative Comorbidity

Executed via `qaly estimate --input $REAL_DATA_DIR/cdc_places_acs_real.csv --mode places --draws 10000 --seed 20261000 --threads 16` (**15.72 ms** end-to-end across 19,966 clean tract-measure observations covering 2,689 tracts in 29 states; 34 rows with missing values or zero tract population excluded).

> **Methodological Scope Note:** CDC PLACES SDOH measures capture tract-level socioeconomic vulnerability rather than clinical ICD-10 diagnoses. In `qaly --mode places`, each SDOH domain is paired with a standardized illustrative disability weight ($0.050\text{--}0.085$, $\text{SE} = 10\%\,\text{DW}$) to benchmark GBD analytical multiplicative comorbidity compression ($\kappa = \overline{\text{DW}}^{\text{comb}} / \sum_c p_c \text{DW}_c$) and real ACS 90% margin-of-error propagation ($\text{SE} = \text{MOE} / z_{0.95}$). The resulting YLD figures measure a standardized SDOH-weighted burden index, not clinical GBD disease YLDs.

| Measure ID | CDC PLACES / ACS Description | Clean Tracts | Pop-Weighted Prev. (%) | Pooled ACS SE (pp) | Illustr. DW | Adj. YLD (Det.) | Crude Rate / 100k |
|---|---|---:|---:|---:|---:|---:|---:|
| `AGE65` | Persons aged 65 years or older | 2,208 | 16.24% | 0.0629 | 0.050 | 64,950.78 | 777.45 |
| `BROAD` | No broadband internet subscription among households | 2,201 | 16.60% | 0.1951 | 0.055 | 73,037.23 | 874.25 |
| `CROWD` | Crowding among housing units | 2,360 | 3.66% | 0.0578 | 0.060 | 17,566.31 | 210.27 |
| `HCOST` | Housing cost burden among households | 2,206 | 24.94% | 0.1370 | 0.065 | 129,676.94 | 1,552.22 |
| `NOHSDP` | No high school diploma among adults aged 25 years or older | 2,196 | 13.01% | 0.0808 | 0.070 | 72,851.50 | 872.02 |
| `POV150` | Persons living below 150% of the poverty level | 2,184 | 24.88% | 0.1321 | 0.075 | 149,295.75 | 1,787.05 |
| `REMNRTY` | Persons of racial or ethnic minority status | 2,206 | 41.36% | 0.1379 | 0.080 | 264,734.22 | 3,168.84 |
| `SNGPNT` | Single-parent households | 2,206 | 7.25% | 0.0826 | 0.085 | 49,270.84 | 589.77 |
| `UNEMP` | Unemployment among people 16 years and older in the labor force | 2,199 | 5.90% | 0.0660 | 0.050 | 23,590.96 | 282.38 |
| **TOTAL (Comorbidity-Adjusted)** | **All 9 SDOH domains (mean pop = 8,354,301.22)** | **19,966** | — | — | — | **844,974.54** | **10,114.25** |

- **Multiplicative comorbidity compression:** Unadjusted additive YLD sum = `882,373.81`; exact GBD multiplicative comorbidity-adjusted YLD = `844,974.54` (independent analytical check: `844,974.54`, diff = `1.16e-10`), yielding scaling factor $\kappa = 0.957615$ (a **4.24%** double-counting reduction from overlapping SDOH risks).
- **10,000-Draw Monte Carlo Uncertainty Summary:** Posterior mean = `844,638.19`, median = `843,674.13`, SD = `34,226.96`, **95% UI = [`779,338.49`, `913,900.75`]**.

## 4. Panel C — Linked Census-Tract ALDVMM Mixture MLE (USALEEP × PLACES/ACS)

To evaluate `qaly-rs`'s core Adjusted Limited Dependent Variable Mixture Model (ALDVMM) on real empirical federal data, we inner-joined `cdc_usaleep_real.csv` (2010–2015) and `cdc_places_acs_real.csv` (2017–2021) on exact 11-digit 2010 Census Tract FIPS codes, yielding **1,372 complete tracts** with all 9 SDOH measures across Alabama (859), Arizona (379), and Alaska (134).

### 4.1 Model Formulation & Sample Diagnostics

Define each tract's **GBD 2010 Bounded Longevity Attainment Index** relative to the Murray et al. (2012) normative frontier $e^*(0) = 86.02$ years:

$$y_i = \min\!\left(\frac{e_{0,i}}{86.02},\; 1.0\right) \in (0, 1]$$

- **Outcome distribution ($N = 1,372$):** mean $e_0 = 75.768$ yr (SD = 3.803, range [63.6, 89.3]); mean $y_i = 0.88078$ (SD = 0.04408, range [0.73936, 1.00000]); **4 tracts (0.29%)** meet or exceed the 86.02-year normative frontier and censor at $y_i = 1.0$. Bounds passed to `qaly estimate --mode aldvmm`: `--lower 0.0 --upper-gap 1.0` (gap-free bounded censoring at the normative ceiling).
- **Standardized (z-scored) component-mean covariates ($X$):** `POV150` (mean 28.02%, SD 14.96 pp), `NOHSDP` (mean 14.23%, SD 9.28 pp), `UNEMP` (mean 6.58%, SD 4.95 pp), `AGE65` (mean 16.96%, SD 7.60 pp), plus state indicators (`x_az`, `x_ak` vs. `AL` reference) in State-FE specifications.
- **Standardized component-membership covariates ($W$):** `POV150` (mean 28.02%, SD 14.96 pp), `BROAD` (mean 19.87%, SD 13.22 pp).
- **Temporal alignment note:** USALEEP life expectancy covers 2010–2015 while PLACES/ACS SDOH covariates cover 2017–2021 (both on 2010 Census tract geography). Estimates capture persistent structural tract-level socioeconomic–longevity heterogeneity rather than causal effects.

### 4.2 Six-Specification Model Selection Ladder (Pure-Rust `qaly` Binary)

| Specification | $C$ | $K$ | Log-Lik ($\ell$) | $\Delta\ell$ vs. $C=1$ | AIC | AICc | BIC | $\|\mathbf{g}\|_\infty$ | Cond($H$) | Converged | Component Shares | `qaly` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|---:|
| Pooled C=1 (Tobit) | 1 | 6 | 2617.9135 | +0.0000 | -5223.83 | -5223.77 | -5192.48 | 1.57e-11 | 9.01e+02 | YES | [1.000] | 6.76 |
| Pooled C=2 (ALDVMM) | 2 | 15 | 2705.1810 | +87.2676 | -5380.36 | -5380.01 | -5302.00 | 2.42e-11 | 1.87e+06 | YES | [0.608, 0.392] | 101.90 |
| Pooled C=3 (ALDVMM) | 3 | 24 | 2735.5404 | +117.6269 | -5423.08 | -5422.19 | -5297.70 | 7.62e-12 | 1.40e+06 | YES | [0.541, 0.301, 0.158] | 162.13 |
| State FE C=1 (Tobit) | 1 | 8 | 2767.9970 | +0.0000 | -5519.99 | -5519.89 | -5478.20 | 5.97e-11 | 1.17e+03 | YES | [1.000] | 11.81 |
| State FE C=2 (ALDVMM) | 2 | 19 | 2839.6148 | +71.6178 | -5641.23 | -5640.67 | -5541.97 **★** | 2.53e-11 | 5.45e+06 | YES | [0.694, 0.306] | 110.54 |
| State FE C=3 (ALDVMM) | 3 | 30 | 2876.4571 | +108.4601 | -5692.91 **★** | -5691.53 | -5536.19 | 4.31e-11 | 6.71e+06 | YES | [0.327, 0.377, 0.297] | 164.27 |

*Key model-selection findings:* Every specification converged cleanly to machine-precision gradients (max $\|\mathbf{g}\|_\infty = 5.97e-11$) in **6.76–164.27 ms**. Moving from single-component censored Tobit ($C=1$) to a 2-component ALDVMM ($C=2$) improves log-likelihood by **+87.27** ($2\Delta\ell = 174.54$, $\Delta\text{BIC} = -109.52$) in pooled specifications and by **+71.62** ($2\Delta\ell = 143.24$, $\Delta\text{BIC} = -63.77$) even **after controlling for state fixed effects** (`AZ`, `AK` vs. `AL`). Under BIC, **State FE C=2 (ALDVMM)** (`BIC = -5541.97`) is optimal; under AIC/AICc, **State FE C=3 (ALDVMM)** (`AIC = -5692.91`, $2\Delta\ell_{3\text{ vs }2} = 73.68$) captures a third latent longevity cluster.

### 4.3 Full Parameter Estimates — BIC-Optimal `State FE C=2 (ALDVMM)` ($N = 1,372$, $K = 19$)

Standard errors are small-sample DOF-corrected Huber–White sandwich SEs ($\sqrt{\frac{N}{N-K}[\mathbf{H}^{-1}\mathbf{J}\mathbf{H}^{-1}]_{jj}}$), shown alongside model-based inverse-Hessian SEs.

| Parameter | Estimate ($\hat{\theta}$) | Sandwich SE (DOF) | Hessian SE | $z$-stat | $p$-value | 95% CI (Sandwich) |
|---|---:|---:|---:|---:|---:|---|
| `Comp 1 beta[intercept]` | +0.86034 | 0.00224 | 0.00190 | +384.26 | <0.0001 | [+0.85595, +0.86473] |
| `Comp 1 beta[x_pov150]` | -0.01275 | 0.00168 | 0.00169 | -7.60 | <0.0001 | [-0.01604, -0.00946] |
| `Comp 1 beta[x_nohsdp]` | -0.00368 | 0.00152 | 0.00142 | -2.43 | 0.0153 | [-0.00665, -0.00071] |
| `Comp 1 beta[x_unemp]` | -0.00127 | 0.00121 | 0.00116 | -1.05 | 0.2932 | [-0.00365, +0.00110] |
| `Comp 1 beta[x_age65]` | -0.00070 | 0.00167 | 0.00134 | -0.42 | 0.6730 | [-0.00398, +0.00257] |
| `Comp 1 beta[x_az]` | +0.03840 | 0.00306 | 0.00291 | +12.55 | <0.0001 | [+0.03241, +0.04440] |
| `Comp 1 beta[x_ak]` | +0.04229 | 0.01070 | 0.00595 | +3.95 | <0.0001 | [+0.02132, +0.06325] |
| `Comp 2 beta[intercept]` | +0.87058 | 0.00627 | 0.00527 | +138.90 | <0.0001 | [+0.85829, +0.88286] |
| `Comp 2 beta[x_pov150]` | -0.01687 | 0.00552 | 0.00476 | -3.05 | 0.0023 | [-0.02769, -0.00604] |
| `Comp 2 beta[x_nohsdp]` | -0.02248 | 0.00658 | 0.00432 | -3.42 | 0.0006 | [-0.03538, -0.00958] |
| `Comp 2 beta[x_unemp]` | -0.00421 | 0.00281 | 0.00276 | -1.50 | 0.1336 | [-0.00971, +0.00129] |
| `Comp 2 beta[x_age65]` | +0.00394 | 0.00162 | 0.00136 | +2.44 | 0.0148 | [+0.00077, +0.00711] |
| `Comp 2 beta[x_az]` | +0.01738 | 0.00436 | 0.00351 | +3.98 | <0.0001 | [+0.00883, +0.02593] |
| `Comp 2 beta[x_ak]` | +0.01992 | 0.00714 | 0.00500 | +2.79 | 0.0052 | [+0.00594, +0.03391] |
| `Comp 1 ln(sigma)` | -3.42086 | 0.03979 | 0.02631 | -85.98 | <0.0001 | [-3.49884, -3.34288] |
| `Comp 2 ln(sigma)` | -3.77178 | 0.06931 | 0.05805 | -54.42 | <0.0001 | [-3.90762, -3.63595] |
| `Mix logit delta_1[intercept]` | +2.55624 | 1.52105 | 0.99060 | +1.68 | 0.0928 | [-0.42496, +5.53744] |
| `Mix logit delta_1[w_pov150]` | +2.76789 | 1.13744 | 0.87376 | +2.43 | 0.0150 | [+0.53855, +4.99724] |
| `Mix logit delta_1[w_broad]` | +1.61379 | 1.53353 | 0.97123 | +1.05 | 0.2926 | [-1.39187, +4.61945] |

**Substantive health-economics interpretation (State FE C=2 (ALDVMM)):** The 2-component ALDVMM separates real U.S. Census tracts into two distinct conditional longevity regimes that single-component Tobit conflates:
1. **Component 1 (69.4% posterior share, higher dispersion $\hat{\sigma}_1 = 0.0327 \approx 2.81$ yr):** poverty (`POV150`) reduces longevity attainment by `-0.01275` (**-1.10 yr per SD of poverty**, $p < 0.0001$), while `AGE65` is statistically indistinguishable from zero once state fixed effects are included (`-0.00070`, $p = 0.6730$). Higher tract poverty strongly sorts tracts into this higher-dispersion regime (`delta_1[w_pov150] = +2.76789`, $z = +2.43$, $p = 0.0150$).
2. **Component 2 (30.6% posterior share, tighter dispersion $\hat{\sigma}_2 = 0.0230 \approx 1.98$ yr):** educational deprivation (`NOHSDP`) carries a much steeper longevity penalty (`-0.02248`, **-1.93 yr per SD**, $p = 0.0006$), while `AGE65` is positive and statistically significant (`+0.00394`, **+0.34 yr per SD**, $p = 0.0148$), consistent with affluent retirement tracts (especially in Arizona) combining high 65+ population shares with high life expectancy.

## 5. Reproducibility Command

```bash
cargo build --release
python3 examples/real_data_analysis.py
bash scripts/verify.sh
```
