//! Global Burden of Disease (GBD) abridged period life tables, YLL, disability-weighted YLD
//! with multiplicative comorbidity adjustment, DALY aggregation, and 10,000-draw Monte Carlo
//! uncertainty intervals (UIs).
//!
//! References:
//! - Murray et al. (2012, *The Lancet* 380(9859): 2197–2223)
//! - Salomon et al. (2012, *The Lancet* 380(9859): 2129–2143)
//! - Chiang (1984, *The Life Table and Its Applications*)
//! - Arias et al. (2018, CDC/NCHS USALEEP, Vital Health Stat 2(181))
//!
//! Parity target: `<= 1e-10` on abridged life-table quantities, Chiang SEs, and deterministic
//! YLL / YLD / DALY totals.

use std::collections::{BTreeMap, HashMap};

use crate::error::{QalyError, QalyResult};
use crate::linalg::{scale_slice_unrolled4, summary_mean_sd_ui95_unsorted, NeumaierSum};
use crate::rng::{PrecomputedMomentBeta, PrecomputedMomentGamma, Xoshiro256PlusPlus};

/// Exact GBD 2010 standard reference life table knots `(exact_age_x, e_star_x)` from
/// Murray et al. (2012, *The Lancet* 380(9859): 2197–2223, Table 1), unified across sexes.
pub const GBD_2010_STANDARD_LIFE_TABLE: [(f64, f64); 23] = [
    (0.0, 86.02),
    (1.0, 85.21),
    (5.0, 81.25),
    (10.0, 76.27),
    (15.0, 71.29),
    (20.0, 66.35),
    (25.0, 61.40),
    (30.0, 56.46),
    (35.0, 51.53),
    (40.0, 46.64),
    (45.0, 41.79),
    (50.0, 37.05),
    (55.0, 32.38),
    (60.0, 27.81),
    (65.0, 23.29),
    (70.0, 18.93),
    (75.0, 14.80),
    (80.0, 10.99),
    (85.0, 7.61),
    (90.0, 5.05),
    (95.0, 3.31),
    (100.0, 2.23),
    (105.0, 1.56),
];

/// Metadata defining one age interval `[age_start, age_start + width)` in an abridged life table.
#[derive(Debug, Clone)]
pub struct AgeGroup {
    /// 0-based contiguous age-group index.
    pub index: usize,
    /// Human-readable label (e.g., `"<1"`, `"1-4"`, `"5-9"`, ..., `"90+"`).
    pub label: String,
    /// Lower exact age bound `x_a` in years.
    pub age_start: f64,
    /// Interval width `n_a` in years, or `None` for the open-ended terminal age group (`x_omega+`).
    pub width: Option<f64>,
    /// Default average person-years lived in the interval by decedents (`_n a_x`).
    pub default_ax: f64,
}

/// Returns the standard 20-age-group GBD/USALEEP abridged partition:
/// `<1`, `1-4`, `5-9`, `10-14`, ..., `85-89`, `90+`.
pub fn standard_20_age_groups() -> Vec<AgeGroup> {
    let mut groups = Vec::with_capacity(20);
    groups.push(AgeGroup {
        index: 0,
        label: "<1".to_string(),
        age_start: 0.0,
        width: Some(1.0),
        default_ax: 0.10,
    });
    groups.push(AgeGroup {
        index: 1,
        label: "1-4".to_string(),
        age_start: 1.0,
        width: Some(4.0),
        default_ax: 1.50,
    });
    for k in 0..17 {
        let start = (k + 1) * 5;
        let end = start + 4;
        groups.push(AgeGroup {
            index: k + 2,
            label: format!("{start}-{end}"),
            age_start: start as f64,
            width: Some(5.0),
            default_ax: 2.50,
        });
    }
    groups.push(AgeGroup {
        index: 19,
        label: "90+".to_string(),
        age_start: 90.0,
        width: None,
        default_ax: 4.50,
    });
    groups
}

/// Input mortality observation for one age interval of an abridged period life table.
#[derive(Debug, Clone)]
pub struct LifeTableInputRow {
    /// Age-group metadata.
    pub age_group: AgeGroup,
    /// Mid-year population (person-years at risk `P_a > 0`).
    pub population: f64,
    /// Observed death count (`D_a >= 0`).
    pub deaths: f64,
    /// Optional explicit separation factor `_n a_x` overriding Keyfitz/Preston defaults.
    pub custom_ax: Option<f64>,
}

/// Terminal-interval variance convention for Chiang life-expectancy standard errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifeTableVarianceMethod {
    /// Classical Chiang (1984) assuming `Var(e_omega) = 0` in the open terminal interval.
    ChiangClassic,
    /// Chiang–Silcocks (2001) / USALEEP adding open-interval variance `1 / (D_omega * m_omega^2)`.
    ChiangSilcocks,
}

/// Output row of a computed abridged period life table.
#[derive(Debug, Clone)]
pub struct LifeTableRow {
    /// Age-group metadata.
    pub age_group: AgeGroup,
    /// Age-specific mortality rate `_n m_x = D / P`.
    pub mx: f64,
    /// Effective separation factor `_n a_x` used in calculation.
    pub ax: f64,
    /// Interval probability of dying `_n q_x`.
    pub qx: f64,
    /// Interval survival probability `_n p_x = 1 - _n q_x`.
    pub px: f64,
    /// Radix-scaled survivors at exact age `x` (`l_x`).
    pub lx: f64,
    /// Radix-scaled deaths in interval (`_n d_x`).
    pub dx: f64,
    /// Person-years lived in interval (`_n L_x`).
    pub big_lx: f64,
    /// Cumulative person-years lived above exact age `x` (`T_x`).
    pub tx: f64,
    /// Remaining life expectancy at exact age `x` (`e_x = T_x / l_x`).
    pub ex: f64,
    /// Analytical variance `Var(_n q_x)`.
    pub var_qx: f64,
    /// Analytical standard error `SE(e_x)`.
    pub se_ex: f64,
}

/// Complete computed abridged period life table.
#[derive(Debug, Clone)]
pub struct AbridgedLifeTable {
    /// Life-table rows ordered from youngest to open terminal age group.
    pub rows: Vec<LifeTableRow>,
    /// Starting radix `l_0` (typically `100_000.0`).
    pub radix: f64,
    /// Variance convention applied.
    pub variance_method: LifeTableVarianceMethod,
    /// Life expectancy at birth `e_0`.
    pub life_expectancy_at_birth: f64,
    /// Standard error of life expectancy at birth `SE(e_0)`.
    pub se_life_expectancy_at_birth: f64,
}

/// Normative standard reference life table (e.g., GBD 2010) for YLL lookup and interpolation.
#[derive(Debug, Clone)]
pub struct ReferenceLifeTable {
    /// Descriptive name of the reference standard.
    pub name: String,
    /// Strictly increasing exact-age knots `x_k`.
    pub ages: Vec<f64>,
    /// Standard remaining life expectancies `e*(x_k)` corresponding to `ages`.
    pub remaining_le: Vec<f64>,
}

impl ReferenceLifeTable {
    /// Evaluates standard remaining life expectancy `e*(age)` by exact piecewise linear
    /// interpolation, clamped at the boundary knots.
    pub fn remaining_life_expectancy(&self, age: f64) -> QalyResult<f64> {
        if !age.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "ReferenceLifeTable::remaining_life_expectancy",
            });
        }
        if self.ages.is_empty() || self.ages.len() != self.remaining_le.len() {
            return Err(QalyError::InvalidLifeTable {
                detail: "reference life table has empty or mismatched age/expectancy vectors"
                    .to_string(),
            });
        }
        for k in 0..self.ages.len() {
            if !self.ages[k].is_finite() || !self.remaining_le[k].is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "ReferenceLifeTable::remaining_life_expectancy(knots)",
                });
            }
            if k > 0 && self.ages[k] <= self.ages[k - 1] {
                return Err(QalyError::InvalidLifeTable {
                    detail: format!(
                        "reference life table age knots must be strictly increasing: ages[{k}]={} <= ages[{}]={}",
                        self.ages[k],
                        k - 1,
                        self.ages[k - 1]
                    ),
                });
            }
        }
        if age <= self.ages[0] {
            return Ok(self.remaining_le[0]);
        }
        let last = self.ages.len() - 1;
        if age >= self.ages[last] {
            return Ok(self.remaining_le[last]);
        }
        for k in 0..last {
            let x0 = self.ages[k];
            let x1 = self.ages[k + 1];
            if age >= x0 && age <= x1 {
                let w = (age - x0) / (x1 - x0);
                return Ok(
                    self.remaining_le[k] + w * (self.remaining_le[k + 1] - self.remaining_le[k])
                );
            }
        }
        Ok(self.remaining_le[last])
    }
}

/// Returns the verified GBD 2010 standard reference life table (Murray et al., 2012, *Lancet*).
pub fn gbd_2010_reference_life_table() -> ReferenceLifeTable {
    let mut ages = Vec::with_capacity(GBD_2010_STANDARD_LIFE_TABLE.len());
    let mut remaining_le = Vec::with_capacity(GBD_2010_STANDARD_LIFE_TABLE.len());
    for &(age, le) in &GBD_2010_STANDARD_LIFE_TABLE {
        ages.push(age);
        remaining_le.push(le);
    }
    ReferenceLifeTable {
        name: "GBD 2010 Standard Reference Life Table (Murray et al., 2012)".to_string(),
        ages,
        remaining_le,
    }
}

/// Time-discounting and age-weighting parameters for YLL evaluation.
///
/// Defaults to GBD 2010+ standard (`discount_rate = 0.0`, `age_weight_k = 0.0`).
#[derive(Debug, Clone, Copy)]
pub struct DiscountingConfig {
    /// Continuous/annual discount rate `r >= 0.0` (`0.0` in GBD 2010+).
    pub discount_rate: f64,
    /// Age-weighting modulation factor `K in [0, 1]` (`0.0` in GBD 2010+, `1.0` in GBD 1990).
    pub age_weight_k: f64,
    /// Age-weighting decay parameter `beta > 0` (`0.04` in GBD 1990).
    pub age_weight_beta: f64,
    /// Age-weighting normalizing constant `C > 0` (`0.1658` in GBD 1990).
    pub age_weight_c: f64,
}

impl Default for DiscountingConfig {
    fn default() -> Self {
        Self {
            discount_rate: 0.0,
            age_weight_k: 0.0,
            age_weight_beta: 0.04,
            age_weight_c: 0.1658,
        }
    }
}

/// Comorbidity adjustment strategy applied across causes within each age group for YLD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComorbidityMethod {
    /// No comorbidity adjustment (`YLD = N * p * DW`).
    None,
    /// Exact closed-form analytical multiplicative adjustment (`1 - prod(1 - p_c DW_c)`).
    AnalyticalMultiplicative,
    /// Independent-Bernoulli GBD microsimulation with `n_simulants` synthetic persons per age group.
    Microsimulation {
        /// Number of simulants per age group (e.g., `40_000`).
        n_simulants: usize,
    },
}

/// One `(cause, age_group)` observation for deterministic and Monte Carlo GBD burden calculations.
#[derive(Debug, Clone)]
pub struct CauseAgeInput {
    /// Zero-based or canonical cause index.
    pub cause_id: usize,
    /// Cause or sequela display name.
    pub cause_name: String,
    /// Age-group index matching the corresponding [`AgeGroup`].
    pub age_index: usize,
    /// Mid-year population `N_a > 0`.
    pub population: f64,
    /// Point-estimate deaths `D_{a,c} >= 0`.
    pub deaths: f64,
    /// Standard error of deaths (`>= 0.0`; `0.0` treats deaths as deterministic).
    pub deaths_se: f64,
    /// Point-estimate disease prevalence `p_{a,c} in [0, 1]`.
    pub prevalence: f64,
    /// Standard error of prevalence (`>= 0.0`).
    pub prevalence_se: f64,
    /// Point-estimate GBD disability weight `DW_c in [0, 1]`.
    pub disability_weight: f64,
    /// Standard error of disability weight (`>= 0.0`).
    pub disability_weight_se: f64,
    /// Optional explicit mean age at death `x_tilde` in years (defaults to `age_start + default_ax`).
    pub mean_age_at_death: Option<f64>,
    /// Optional explicit standard/empirical remaining life expectancy SE (`>= 0.0`).
    pub remaining_le_se: f64,
}

/// Deterministic burden breakdown for a single `(cause, age_group)` cell.
#[derive(Debug, Clone, Copy)]
pub struct BurdenCell {
    /// Cause index.
    pub cause_id: usize,
    /// Age-group index.
    pub age_index: usize,
    /// Years of Life Lost.
    pub yll: f64,
    /// Unadjusted raw Years Lived with Disability.
    pub yld_raw: f64,
    /// Comorbidity-adjusted Years Lived with Disability.
    pub yld: f64,
    /// Total DALYs (`yll + yld`).
    pub daly: f64,
    /// YLL rate per 100,000 population.
    pub yll_rate_100k: f64,
    /// YLD rate per 100,000 population.
    pub yld_rate_100k: f64,
    /// DALY rate per 100,000 population.
    pub daly_rate_100k: f64,
}

/// Aggregated deterministic burden summary for one cause across all age groups.
#[derive(Debug, Clone)]
pub struct CauseBurdenSummary {
    /// Cause index.
    pub cause_id: usize,
    /// Cause display name.
    pub cause_name: String,
    /// Total YLL across ages.
    pub yll: f64,
    /// Total comorbidity-adjusted YLD across ages.
    pub yld: f64,
    /// Total DALY across ages (`yll + yld`).
    pub daly: f64,
    /// Crude DALY rate per 100,000 population.
    pub crude_daly_rate_100k: f64,
    /// Age-standardized DALY rate per 100,000 (populated when standard weights are supplied).
    pub asr_daly_rate_100k: Option<f64>,
}

/// Aggregated deterministic burden summary for one age group across all causes.
#[derive(Debug, Clone)]
pub struct AgeBurdenSummary {
    /// Age-group index.
    pub age_index: usize,
    /// Age-group label.
    pub age_label: String,
    /// Population `N_a`.
    pub population: f64,
    /// Total YLL across causes.
    pub yll: f64,
    /// Total comorbidity-adjusted YLD across causes.
    pub yld: f64,
    /// Total DALY across causes.
    pub daly: f64,
    /// Comorbidity scaling factor `kappa_a in (0, 1]` applied in this age group.
    pub comorbidity_factor: f64,
}

/// Full deterministic GBD YLL / YLD / DALY report.
#[derive(Debug, Clone)]
pub struct DalyReport {
    /// Cell-level `(cause, age)` results.
    pub cells: Vec<BurdenCell>,
    /// Cause-level aggregates.
    pub by_cause: Vec<CauseBurdenSummary>,
    /// Age-group aggregates.
    pub by_age: Vec<AgeBurdenSummary>,
    /// Grand total YLL.
    pub total_yll: f64,
    /// Grand total YLD.
    pub total_yld: f64,
    /// Grand total DALY (`total_yll + total_yld`).
    pub total_daly: f64,
    /// Total population summed across age groups.
    pub total_population: f64,
    /// Grand crude DALY rate per 100,000.
    pub total_crude_daly_rate_100k: f64,
}

/// Configuration for `R`-draw Monte Carlo uncertainty interval propagation (default `R = 10,000`).
#[derive(Debug, Clone, Copy)]
pub struct MonteCarloConfig {
    /// Number of independent Monte Carlo draws (`>= 2`; GBD benchmark default `10_000`).
    pub n_draws: usize,
    /// Deterministic 64-bit master seed for reproducible per-draw substreams.
    pub seed: u64,
    /// Comorbidity adjustment method applied inside every draw.
    pub comorbidity: ComorbidityMethod,
    /// Discounting / age-weighting configuration.
    pub discounting: DiscountingConfig,
    /// Optional worker thread count for `std::thread::scope` (`None` = available parallelism).
    pub n_threads: Option<usize>,
}

impl Default for MonteCarloConfig {
    fn default() -> Self {
        Self {
            n_draws: 10_000,
            seed: 2026_1000,
            comorbidity: ComorbidityMethod::AnalyticalMultiplicative,
            discounting: DiscountingConfig::default(),
            n_threads: None,
        }
    }
}

/// Point estimate plus Monte Carlo posterior mean, median, SD, and 95% UI `[q0.025, q0.975]`.
#[derive(Debug, Clone, Copy)]
pub struct UncertaintySummary {
    /// Deterministic point estimate evaluated at mean inputs.
    pub point: f64,
    /// Monte Carlo posterior mean across `R` draws.
    pub mean: f64,
    /// Monte Carlo median (`Q(0.50)`).
    pub median: f64,
    /// Monte Carlo sample standard deviation (`R - 1` DOF).
    pub sd: f64,
    /// Lower 95% uncertainty interval bound (`Q(0.025)`, Hyndman–Fan Type 7).
    pub ui_lower_95: f64,
    /// Upper 95% uncertainty interval bound (`Q(0.975)`, Hyndman–Fan Type 7).
    pub ui_upper_95: f64,
}

/// Cause-level Monte Carlo uncertainty report for YLL, YLD, and DALY.
#[derive(Debug, Clone)]
pub struct CauseMonteCarloSummary {
    /// Cause index.
    pub cause_id: usize,
    /// Cause display name.
    pub cause_name: String,
    /// YLL uncertainty summary.
    pub yll: UncertaintySummary,
    /// YLD uncertainty summary.
    pub yld: UncertaintySummary,
    /// DALY uncertainty summary.
    pub daly: UncertaintySummary,
}

/// Age-group Monte Carlo uncertainty report for YLL, YLD, and DALY.
#[derive(Debug, Clone)]
pub struct AgeMonteCarloSummary {
    /// Age-group index.
    pub age_index: usize,
    /// Age-group label.
    pub age_label: String,
    /// YLL uncertainty summary.
    pub yll: UncertaintySummary,
    /// YLD uncertainty summary.
    pub yld: UncertaintySummary,
    /// DALY uncertainty summary.
    pub daly: UncertaintySummary,
}

/// Complete Monte Carlo GBD uncertainty report combining deterministic point estimates with
/// `R`-draw posterior summaries and 95% UIs.
#[derive(Debug, Clone)]
pub struct MonteCarloDalyReport {
    /// Deterministic baseline report evaluated at point inputs.
    pub deterministic: DalyReport,
    /// Number of Monte Carlo draws executed (`R`).
    pub n_draws: usize,
    /// Grand total YLL uncertainty summary.
    pub total_yll: UncertaintySummary,
    /// Grand total YLD uncertainty summary.
    pub total_yld: UncertaintySummary,
    /// Grand total DALY uncertainty summary.
    pub total_daly: UncertaintySummary,
    /// Cause-level uncertainty summaries.
    pub by_cause: Vec<CauseMonteCarloSummary>,
    /// Age-level uncertainty summaries.
    pub by_age: Vec<AgeMonteCarloSummary>,
}

/// Real empirical record from CDC / NCHS USALEEP (`$REAL_DATA_DIR/cdc_usaleep_real.csv`).
#[derive(Debug, Clone)]
pub struct UsaleepTractRecord {
    /// 11-digit 2010 Census tract FIPS code.
    pub tract_fips_10: String,
    /// 2-digit state FIPS code.
    pub state_fips: String,
    /// 5-digit county FIPS code.
    pub county_fips_10: String,
    /// Abridged period life expectancy at birth `e_0` (years).
    pub le_birth_yr: f64,
    /// Chiang-based standard error of `e_0` (years).
    pub se_le_birth_yr: f64,
    /// USALEEP abridged life-table estimation flag (`1` observed, `2` predicted, `3` hybrid).
    pub abridged_lt_flag: u8,
}

/// Real empirical record from CDC PLACES / ACS (`$REAL_DATA_DIR/cdc_places_acs_real.csv`).
#[derive(Debug, Clone)]
pub struct CdcPlacesRecord {
    /// 2-letter state postal abbreviation.
    pub state_abbr: String,
    /// 5-digit county FIPS code.
    pub county_fips: String,
    /// 11-digit Census tract FIPS code.
    pub tract_fips: String,
    /// CDC PLACES / ACS measure identifier (e.g., `AGE65`, `POV150`, `UNEMP`).
    pub measure_id: String,
    /// Estimated percentage value (`0.0..=100.0`).
    pub data_value: f64,
    /// Margin of error (percentage points).
    pub moe: f64,
    /// Census tract total population denominator.
    pub total_population: f64,
}

/// Builds a complete Chiang abridged period life table with analytical `SE(e_x)`.
pub fn build_abridged_life_table(
    inputs: &[LifeTableInputRow],
    radix: f64,
    variance_method: LifeTableVarianceMethod,
) -> QalyResult<AbridgedLifeTable> {
    if inputs.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "build_abridged_life_table",
        });
    }
    if !radix.is_finite() || radix <= 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "radix",
            detail: format!("life-table radix must be finite and > 0, got {radix}"),
        });
    }

    let n_groups = inputs.len();
    let mut mx: Vec<f64> = Vec::with_capacity(n_groups);
    let mut ax: Vec<f64> = Vec::with_capacity(n_groups);
    let mut qx: Vec<f64> = Vec::with_capacity(n_groups);
    let mut px: Vec<f64> = Vec::with_capacity(n_groups);
    let mut widths: Vec<f64> = Vec::with_capacity(n_groups);

    for (i, row) in inputs.iter().enumerate() {
        let is_last = i + 1 == n_groups;
        if !row.population.is_finite() || row.population <= 0.0 {
            return Err(QalyError::InvalidLifeTable {
                detail: format!(
                    "age group `{}` population must be finite and > 0, got {}",
                    row.age_group.label, row.population
                ),
            });
        }
        if !row.deaths.is_finite() || row.deaths < 0.0 {
            return Err(QalyError::InvalidLifeTable {
                detail: format!(
                    "age group `{}` deaths must be finite and >= 0, got {}",
                    row.age_group.label, row.deaths
                ),
            });
        }
        if !row.age_group.age_start.is_finite() || row.age_group.age_start < 0.0 {
            return Err(QalyError::InvalidLifeTable {
                detail: format!("invalid age_start {}", row.age_group.age_start),
            });
        }
        if i > 0 {
            if row.age_group.age_start <= inputs[i - 1].age_group.age_start {
                return Err(QalyError::InvalidLifeTable {
                    detail: format!(
                        "age intervals must be strictly increasing: {} <= {}",
                        row.age_group.age_start,
                        inputs[i - 1].age_group.age_start
                    ),
                });
            }
            let prev_end = inputs[i - 1].age_group.age_start + widths[i - 1];
            if (row.age_group.age_start - prev_end).abs() > 1e-9 {
                return Err(QalyError::InvalidLifeTable {
                    detail: format!(
                        "non-contiguous age intervals: previous interval ends at {prev_end}, next starts at {}",
                        row.age_group.age_start
                    ),
                });
            }
        }

        let m_i = row.deaths / row.population;
        if is_last {
            if row.age_group.width.is_some() {
                return Err(QalyError::InvalidLifeTable {
                    detail: "terminal age group must be open-ended (width = None)".to_string(),
                });
            }
            if m_i <= 0.0 {
                return Err(QalyError::InvalidLifeTable {
                    detail: "open terminal age group requires strictly positive mortality rate m_omega > 0"
                        .to_string(),
                });
            }
            let a_i = match row.custom_ax {
                Some(v) => {
                    if !v.is_finite() || v <= 0.0 {
                        return Err(QalyError::InvalidLifeTable {
                            detail: format!("terminal custom_ax must be finite and > 0, got {v}"),
                        });
                    }
                    v
                }
                None => 1.0 / m_i,
            };
            mx.push(m_i);
            ax.push(a_i);
            qx.push(1.0);
            px.push(0.0);
            widths.push(f64::INFINITY);
        } else {
            let n_i = match row.age_group.width {
                Some(w) if w.is_finite() && w > 0.0 => w,
                other => {
                    return Err(QalyError::InvalidLifeTable {
                        detail: format!(
                            "non-terminal age group `{}` must have finite positive width, got {other:?}",
                            row.age_group.label
                        ),
                    });
                }
            };
            let a_i = match row.custom_ax {
                Some(v) => {
                    if !v.is_finite() || v <= 0.0 || v >= n_i {
                        return Err(QalyError::InvalidLifeTable {
                            detail: format!(
                                "custom_ax ({v}) for `{}` must lie strictly in (0, {n_i})",
                                row.age_group.label
                            ),
                        });
                    }
                    v
                }
                None => {
                    if (row.age_group.age_start - 0.0).abs() <= 1e-12 && (n_i - 1.0).abs() <= 1e-12
                    {
                        if m_i < 0.107 {
                            0.07 + 1.7 * m_i
                        } else {
                            0.330
                        }
                    } else if (row.age_group.age_start - 1.0).abs() <= 1e-12
                        && (n_i - 4.0).abs() <= 1e-12
                    {
                        1.50
                    } else if row.age_group.default_ax.is_finite()
                        && row.age_group.default_ax > 0.0
                        && row.age_group.default_ax < n_i
                    {
                        row.age_group.default_ax
                    } else {
                        0.5 * n_i
                    }
                }
            };
            let q_i = ((n_i * m_i) / (1.0 + (n_i - a_i) * m_i)).clamp(0.0, 1.0);
            mx.push(m_i);
            ax.push(a_i);
            qx.push(q_i);
            px.push(1.0 - q_i);
            widths.push(n_i);
        }
    }

    // Survivorship l_x and life-table deaths _n d_x
    let mut lx = vec![0.0_f64; n_groups];
    let mut dx = vec![0.0_f64; n_groups];
    lx[0] = radix;
    for i in 0..n_groups {
        dx[i] = lx[i] * qx[i];
        if i + 1 < n_groups {
            lx[i + 1] = (lx[i] - dx[i]).max(0.0);
        }
    }

    // Person-years lived _n L_x
    let mut big_lx = vec![0.0_f64; n_groups];
    for i in 0..n_groups {
        if i + 1 < n_groups {
            big_lx[i] = widths[i] * lx[i + 1] + ax[i] * dx[i];
        } else {
            big_lx[i] = lx[i] * ax[i];
        }
    }

    // Reverse Neumaier sum for T_x and remaining life expectancy e_x
    let mut tx = vec![0.0_f64; n_groups];
    let mut ex = vec![0.0_f64; n_groups];
    let mut t_acc = NeumaierSum::new();
    for i in (0..n_groups).rev() {
        t_acc.add(big_lx[i]);
        tx[i] = t_acc.total();
        ex[i] = if lx[i] > 0.0 { tx[i] / lx[i] } else { 0.0 };
    }

    // Chiang (1984) / Silcocks (2001) analytical variance of q_x and SE(e_x)
    let mut var_qx = vec![0.0_f64; n_groups];
    for i in 0..(n_groups - 1) {
        let d_obs = inputs[i].deaths;
        if d_obs > 0.0 {
            var_qx[i] = (qx[i] * qx[i] * (1.0 - qx[i])) / d_obs;
        }
    }

    let last = n_groups - 1;
    let var_e_omega = match variance_method {
        LifeTableVarianceMethod::ChiangClassic => 0.0,
        LifeTableVarianceMethod::ChiangSilcocks => {
            let d_omega = inputs[last].deaths;
            let m_omega = mx[last];
            if d_omega > 0.0 && m_omega > 0.0 {
                1.0 / (d_omega * m_omega * m_omega)
            } else {
                0.0
            }
        }
    };

    let mut se_ex = vec![0.0_f64; n_groups];
    for i in 0..n_groups {
        if lx[i] <= 0.0 {
            se_ex[i] = 0.0;
        } else if i == last {
            se_ex[i] = var_e_omega.sqrt();
        } else {
            let mut sum = NeumaierSum::new();
            for j in i..last {
                let weight = (widths[j] - ax[j]) + ex[j + 1];
                sum.add(lx[j] * lx[j] * weight * weight * var_qx[j]);
            }
            sum.add(lx[last] * lx[last] * var_e_omega);
            let var_e = (sum.total() / (lx[i] * lx[i])).max(0.0);
            se_ex[i] = var_e.sqrt();
        }
    }

    let mut rows = Vec::with_capacity(n_groups);
    for i in 0..n_groups {
        rows.push(LifeTableRow {
            age_group: inputs[i].age_group.clone(),
            mx: mx[i],
            ax: ax[i],
            qx: qx[i],
            px: px[i],
            lx: lx[i],
            dx: dx[i],
            big_lx: big_lx[i],
            tx: tx[i],
            ex: ex[i],
            var_qx: var_qx[i],
            se_ex: se_ex[i],
        });
    }

    Ok(AbridgedLifeTable {
        life_expectancy_at_birth: rows[0].ex,
        se_life_expectancy_at_birth: rows[0].se_ex,
        rows,
        radix,
        variance_method,
    })
}

/// Evaluates `phi_1(z) = (exp(z) - 1) / z` stably near `z = 0`.
#[inline]
fn phi1_stable(z: f64) -> f64 {
    if z.abs() < 0.1 {
        1.0 + z
            * (0.5
                + z * (1.0 / 6.0
                    + z * (1.0 / 24.0
                        + z * (1.0 / 120.0
                            + z * (1.0 / 720.0
                                + z * (1.0 / 5_040.0 + z * (1.0 / 40_320.0 + z / 362_880.0)))))))
    } else {
        z.exp_m1() / z
    }
}

/// Evaluates `psi_2(z) = int_0^1 s exp(z s) ds = (z exp(z) - exp(z) + 1) / z^2` stably near `z = 0`.
#[inline]
fn psi2_stable(z: f64) -> f64 {
    if z.abs() < 0.1 {
        0.5 + z
            * (1.0 / 3.0
                + z * (1.0 / 8.0
                    + z * (1.0 / 30.0
                        + z * (1.0 / 144.0
                            + z * (1.0 / 840.0
                                + z * (1.0 / 5_760.0 + z * (1.0 / 45_360.0 + z / 403_200.0)))))))
    } else {
        let em1 = z.exp_m1();
        (z * (em1 + 1.0) - em1) / (z * z)
    }
}

/// Evaluates the unit YLL weight per death at mean death age `age_at_death` with remaining
/// standard life expectancy `remaining_le` under [`DiscountingConfig`].
pub fn compute_yll_unit(
    age_at_death: f64,
    remaining_le: f64,
    discounting: DiscountingConfig,
) -> QalyResult<f64> {
    if !age_at_death.is_finite() || age_at_death < 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "age_at_death",
            detail: format!("must be finite and >= 0, got {age_at_death}"),
        });
    }
    if !remaining_le.is_finite() || remaining_le < 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "remaining_le",
            detail: format!("must be finite and >= 0, got {remaining_le}"),
        });
    }
    let r = discounting.discount_rate;
    let k = discounting.age_weight_k;
    let beta = discounting.age_weight_beta;
    let c = discounting.age_weight_c;
    if !r.is_finite() || r < 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "discount_rate",
            detail: format!("must be finite and >= 0, got {r}"),
        });
    }
    if !k.is_finite() || !(0.0..=1.0).contains(&k) {
        return Err(QalyError::InvalidParameter {
            name: "age_weight_k",
            detail: format!("must be finite and in [0, 1], got {k}"),
        });
    }
    if k > 0.0 && (!beta.is_finite() || beta <= 0.0 || !c.is_finite() || c <= 0.0) {
        return Err(QalyError::InvalidParameter {
            name: "age_weight_beta/c",
            detail: format!("age-weighting beta ({beta}) and C ({c}) must be finite and > 0"),
        });
    }
    if remaining_le == 0.0 {
        return Ok(0.0);
    }
    if r == 0.0 && k == 0.0 {
        return Ok(remaining_le);
    }

    // Uniform component: (1 - K) * int_0^L exp(-r s) ds = (1 - K) * L * phi1(-r L)
    let uniform_term = (1.0 - k) * remaining_le * phi1_stable(-r * remaining_le);

    // Age-weighted component: K C exp(-beta x) * int_0^L (x + s) exp(-(r + beta) s) ds
    let aw_term = if k > 0.0 {
        let gamma = r + beta;
        let z = -gamma * remaining_le;
        let int_const = remaining_le * phi1_stable(z);
        let int_lin = remaining_le * remaining_le * psi2_stable(z);
        k * c * (-beta * age_at_death).exp() * (age_at_death * int_const + int_lin)
    } else {
        0.0
    };

    Ok(uniform_term + aw_term)
}

/// Validates and applies comorbidity adjustment to a single age group's `(prevalence, dw)` slices,
/// writing adjusted YLD values into `yld_out` and returning the effective comorbidity factor `kappa_a`.
/// Reuses caller-owned `sim_accum` and `sim_active` scratch buffers to avoid allocations in MC loops.
#[allow(clippy::too_many_arguments)]
fn apply_age_comorbidity_ws(
    population: f64,
    prevalences: &[f64],
    dws: &[f64],
    method: ComorbidityMethod,
    age_seed: u64,
    use_exact_log: bool,
    yld_out: &mut [f64],
    sim_accum: &mut [f64],
    sim_active: &mut Vec<usize>,
) -> QalyResult<f64> {
    let m = prevalences.len();
    let mut s_raw = NeumaierSum::new();
    for i in 0..m {
        let raw_w = prevalences[i] * dws[i];
        s_raw.add(raw_w);
        yld_out[i] = raw_w;
    }
    let s_raw_tot = s_raw.total();
    if s_raw_tot <= 0.0 {
        yld_out[..m].fill(0.0);
        return Ok(1.0);
    }

    match method {
        ComorbidityMethod::None => {
            scale_slice_unrolled4(population, &mut yld_out[..m]);
            Ok(1.0)
        }
        ComorbidityMethod::AnalyticalMultiplicative => {
            let dw_comb = if use_exact_log {
                let mut log_surv = NeumaierSum::new();
                let mut hit_one = false;
                for &raw_w in &yld_out[..m] {
                    let prod = raw_w.clamp(0.0, 1.0);
                    if prod >= 1.0 {
                        hit_one = true;
                        break;
                    }
                    log_surv.add((-prod).ln_1p());
                }
                if hit_one {
                    1.0
                } else {
                    (-log_surv.total().exp_m1()).clamp(0.0, 1.0)
                }
            } else {
                // Fast cancellation-safe multiplicative survival product inside MC loops:
                // avoids m ln_1p() + exp_m1() calls per age-draw while staying < 1e-15 relative.
                let mut surv = 1.0_f64;
                let mut hit_one = false;
                for &raw_w in &yld_out[..m] {
                    let prod = raw_w.clamp(0.0, 1.0);
                    if prod >= 1.0 {
                        hit_one = true;
                        break;
                    }
                    surv *= 1.0 - prod;
                }
                if hit_one {
                    1.0
                } else if s_raw_tot >= 1e-4 && surv >= 1e-12 {
                    (1.0 - surv).clamp(0.0, 1.0)
                } else {
                    let mut log_surv = NeumaierSum::new();
                    for &raw_w in &yld_out[..m] {
                        let prod = raw_w.clamp(0.0, 1.0);
                        log_surv.add((-prod).ln_1p());
                    }
                    (-log_surv.total().exp_m1()).clamp(0.0, 1.0)
                }
            };
            let kappa = (dw_comb / s_raw_tot).clamp(0.0, 1.0);
            scale_slice_unrolled4(population * kappa, &mut yld_out[..m]);
            Ok(kappa)
        }
        ComorbidityMethod::Microsimulation { n_simulants } => {
            if n_simulants == 0 {
                return Err(QalyError::InvalidParameter {
                    name: "n_simulants",
                    detail: "microsimulation requires n_simulants >= 1".to_string(),
                });
            }
            let mut rng = Xoshiro256PlusPlus::from_seed(age_seed);
            sim_accum[..m].fill(0.0);
            for _ in 0..n_simulants {
                sim_active.clear();
                let mut surv = 1.0_f64;
                let mut w_sum = 0.0_f64;
                for i in 0..m {
                    if prevalences[i] > 0.0 && dws[i] > 0.0 && rng.next_bernoulli(prevalences[i]) {
                        sim_active.push(i);
                        surv *= 1.0 - dws[i];
                        w_sum += dws[i];
                    }
                }
                if w_sum > 0.0 {
                    let dw_comb = 1.0 - surv;
                    let ratio = dw_comb / w_sum;
                    for &idx in sim_active.iter() {
                        sim_accum[idx] += dws[idx] * ratio;
                    }
                }
            }
            let scale = population / (n_simulants as f64);
            let mut adj_tot = NeumaierSum::new();
            for i in 0..m {
                let val = sim_accum[i] * scale;
                yld_out[i] = val;
                adj_tot.add(val);
            }
            let raw_tot = population * s_raw_tot;
            Ok((adj_tot.total() / raw_tot).clamp(0.0, 1.0))
        }
    }
}

/// Validates and applies comorbidity adjustment to a single age group's `(prevalence, dw)` slices.
fn apply_age_comorbidity(
    population: f64,
    prevalences: &[f64],
    dws: &[f64],
    method: ComorbidityMethod,
    age_seed: u64,
    yld_out: &mut [f64],
) -> QalyResult<f64> {
    let mut sim_accum = vec![0.0_f64; prevalences.len()];
    let mut sim_active = Vec::with_capacity(prevalences.len().min(16));
    apply_age_comorbidity_ws(
        population,
        prevalences,
        dws,
        method,
        age_seed,
        true,
        yld_out,
        &mut sim_accum,
        &mut sim_active,
    )
}

fn validate_cause_age_inputs(
    age_groups: &[AgeGroup],
    inputs: &[CauseAgeInput],
) -> QalyResult<HashMap<usize, usize>> {
    let mut age_pos_map = HashMap::with_capacity(age_groups.len());
    for (pos, ag) in age_groups.iter().enumerate() {
        if age_pos_map.insert(ag.index, pos).is_some() {
            return Err(QalyError::InvalidParameter {
                name: "age_groups",
                detail: format!("duplicate age_group index {}", ag.index),
            });
        }
    }
    let mut seen_cells = std::collections::HashSet::with_capacity(inputs.len());
    let mut age_pop_check: Vec<Option<f64>> = vec![None; age_groups.len()];
    for (idx, inp) in inputs.iter().enumerate() {
        let &ap = age_pos_map
            .get(&inp.age_index)
            .ok_or_else(|| QalyError::InvalidParameter {
                name: "age_index",
                detail: format!("input {idx} references unknown age_index {}", inp.age_index),
            })?;
        if !seen_cells.insert((inp.cause_id, inp.age_index)) {
            return Err(QalyError::InvalidParameter {
                name: "cause_id/age_index",
                detail: format!(
                    "duplicate burden cell (cause_id={}, age_index={}) at input {idx}",
                    inp.cause_id, inp.age_index
                ),
            });
        }
        if !inp.population.is_finite() || inp.population <= 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "population",
                detail: format!(
                    "input {idx} population must be finite and > 0, got {}",
                    inp.population
                ),
            });
        }
        if let Some(prev_pop) = age_pop_check[ap] {
            if (inp.population - prev_pop).abs() > 1e-6 * prev_pop.max(1.0) {
                return Err(QalyError::InvalidParameter {
                    name: "population",
                    detail: format!(
                        "inconsistent population within age_index {}: got {} vs {}",
                        inp.age_index, inp.population, prev_pop
                    ),
                });
            }
        } else {
            age_pop_check[ap] = Some(inp.population);
        }
        if !inp.deaths.is_finite()
            || inp.deaths < 0.0
            || !inp.deaths_se.is_finite()
            || inp.deaths_se < 0.0
        {
            return Err(QalyError::InvalidParameter {
                name: "deaths",
                detail: format!("input {idx} deaths and deaths_se must be finite and >= 0"),
            });
        }
        if !inp.prevalence.is_finite()
            || !(0.0..=1.0).contains(&inp.prevalence)
            || !inp.prevalence_se.is_finite()
            || inp.prevalence_se < 0.0
        {
            return Err(QalyError::InvalidParameter {
                name: "prevalence",
                detail: format!("input {idx} prevalence must be in [0, 1] with finite SE >= 0"),
            });
        }
        if !inp.disability_weight.is_finite()
            || !(0.0..=1.0).contains(&inp.disability_weight)
            || !inp.disability_weight_se.is_finite()
            || inp.disability_weight_se < 0.0
        {
            return Err(QalyError::InvalidParameter {
                name: "disability_weight",
                detail: format!(
                    "input {idx} disability_weight must be in [0, 1] with finite SE >= 0"
                ),
            });
        }
        if !inp.remaining_le_se.is_finite() || inp.remaining_le_se < 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "remaining_le_se",
                detail: format!("input {idx} remaining_le_se must be finite and >= 0"),
            });
        }
        if let Some(m_age) = inp.mean_age_at_death {
            if !m_age.is_finite() || m_age < 0.0 {
                return Err(QalyError::InvalidParameter {
                    name: "mean_age_at_death",
                    detail: format!("input {idx} mean_age_at_death must be finite and >= 0"),
                });
            }
        }
    }
    Ok(age_pos_map)
}

/// Computes deterministic GBD-style YLL, disability-weighted YLD (with optional comorbidity
/// adjustment), DALY totals, and age-standardized rates.
pub fn compute_daly_deterministic(
    age_groups: &[AgeGroup],
    inputs: &[CauseAgeInput],
    reference_lt: &ReferenceLifeTable,
    comorbidity: ComorbidityMethod,
    discounting: DiscountingConfig,
    standard_pop_weights: Option<&[f64]>,
) -> QalyResult<DalyReport> {
    if age_groups.is_empty() || inputs.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "compute_daly_deterministic",
        });
    }
    let norm_weights: Option<Vec<f64>> = if let Some(weights) = standard_pop_weights {
        if weights.len() != age_groups.len() {
            return Err(QalyError::DimensionMismatch {
                context: "compute_daly_deterministic(standard_pop_weights)",
                expected: age_groups.len().to_string(),
                actual: weights.len().to_string(),
            });
        }
        let mut w_sum = NeumaierSum::new();
        for &w in weights {
            if !w.is_finite() || w < 0.0 {
                return Err(QalyError::InvalidParameter {
                    name: "standard_pop_weights",
                    detail: format!("standard weight must be finite and >= 0, got {w}"),
                });
            }
            w_sum.add(w);
        }
        let tot = w_sum.total();
        if (tot - 1.0).abs() > 1e-6 {
            return Err(QalyError::InvalidParameter {
                name: "standard_pop_weights",
                detail: format!("standard weights must sum to 1.0 (got {tot})"),
            });
        }
        Some(weights.iter().map(|&w| w / tot).collect())
    } else {
        None
    };

    let age_pos_map = validate_cause_age_inputs(age_groups, inputs)?;
    let n_ages = age_groups.len();
    let n_inputs = inputs.len();

    // Group input indices by age position.
    let mut inputs_by_age: Vec<Vec<usize>> = vec![Vec::new(); n_ages];
    let mut age_pop = vec![0.0_f64; n_ages];
    for (idx, inp) in inputs.iter().enumerate() {
        let ap = age_pos_map[&inp.age_index];
        inputs_by_age[ap].push(idx);
        if age_pop[ap] == 0.0 {
            age_pop[ap] = inp.population;
        }
    }

    let mut cells = vec![
        BurdenCell {
            cause_id: 0,
            age_index: 0,
            yll: 0.0,
            yld_raw: 0.0,
            yld: 0.0,
            daly: 0.0,
            yll_rate_100k: 0.0,
            yld_rate_100k: 0.0,
            daly_rate_100k: 0.0,
        };
        n_inputs
    ];

    let mut age_summaries = Vec::with_capacity(n_ages);
    let mut cause_map: BTreeMap<
        usize,
        (String, NeumaierSum, NeumaierSum, NeumaierSum, NeumaierSum),
    > = BTreeMap::new();

    for (ap, ag) in age_groups.iter().enumerate() {
        let indices = &inputs_by_age[ap];
        let pop = age_pop[ap];
        let mut prevs = Vec::with_capacity(indices.len());
        let mut dws = Vec::with_capacity(indices.len());
        let mut yld_adj = vec![0.0_f64; indices.len()];
        for &idx in indices {
            prevs.push(inputs[idx].prevalence);
            dws.push(inputs[idx].disability_weight);
        }

        let kappa = if indices.is_empty() {
            1.0
        } else {
            let age_seed =
                0x4742_444D_4943_524F_u64 ^ ((ag.index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            apply_age_comorbidity(pop, &prevs, &dws, comorbidity, age_seed, &mut yld_adj)?
        };

        let mut age_yll = NeumaierSum::new();
        let mut age_yld = NeumaierSum::new();
        let mut age_daly = NeumaierSum::new();

        for (local_i, &idx) in indices.iter().enumerate() {
            let inp = &inputs[idx];
            let mean_age = inp
                .mean_age_at_death
                .unwrap_or(ag.age_start + ag.default_ax);
            let rem_le = reference_lt.remaining_life_expectancy(mean_age)?;
            let yll_unit = compute_yll_unit(mean_age, rem_le, discounting)?;
            let yll = inp.deaths * yll_unit;
            let yld_raw = inp.population * inp.prevalence * inp.disability_weight;
            let yld = yld_adj[local_i];
            let daly = yll + yld;
            let scale_100k = 100_000.0 / inp.population;

            cells[idx] = BurdenCell {
                cause_id: inp.cause_id,
                age_index: inp.age_index,
                yll,
                yld_raw,
                yld,
                daly,
                yll_rate_100k: yll * scale_100k,
                yld_rate_100k: yld * scale_100k,
                daly_rate_100k: daly * scale_100k,
            };

            age_yll.add(yll);
            age_yld.add(yld);
            age_daly.add(daly);

            let entry = cause_map.entry(inp.cause_id).or_insert_with(|| {
                (
                    inp.cause_name.clone(),
                    NeumaierSum::new(),
                    NeumaierSum::new(),
                    NeumaierSum::new(),
                    NeumaierSum::new(),
                )
            });
            entry.1.add(yll);
            entry.2.add(yld);
            entry.3.add(daly);
            if let Some(ref w) = norm_weights {
                entry.4.add(w[ap] * daly * scale_100k);
            }
        }

        age_summaries.push(AgeBurdenSummary {
            age_index: ag.index,
            age_label: ag.label.clone(),
            population: pop,
            yll: age_yll.total(),
            yld: age_yld.total(),
            daly: age_daly.total(),
            comorbidity_factor: kappa,
        });
    }

    let mut tot_pop = NeumaierSum::new();
    let mut tot_yll = NeumaierSum::new();
    let mut tot_yld = NeumaierSum::new();
    let mut tot_daly = NeumaierSum::new();
    for a in &age_summaries {
        tot_pop.add(a.population);
        tot_yll.add(a.yll);
        tot_yld.add(a.yld);
        tot_daly.add(a.daly);
    }
    let total_population = tot_pop.total();
    let total_yll = tot_yll.total();
    let total_yld = tot_yld.total();
    let total_daly = tot_daly.total();
    let total_crude_daly_rate_100k = if total_population > 0.0 {
        100_000.0 * total_daly / total_population
    } else {
        0.0
    };

    let mut by_cause = Vec::with_capacity(cause_map.len());
    for (cause_id, (cause_name, yll_acc, yld_acc, daly_acc, asr_acc)) in cause_map {
        let daly = daly_acc.total();
        by_cause.push(CauseBurdenSummary {
            cause_id,
            cause_name,
            yll: yll_acc.total(),
            yld: yld_acc.total(),
            daly,
            crude_daly_rate_100k: if total_population > 0.0 {
                100_000.0 * daly / total_population
            } else {
                0.0
            },
            asr_daly_rate_100k: norm_weights.as_ref().map(|_| asr_acc.total()),
        });
    }

    Ok(DalyReport {
        cells,
        by_cause,
        by_age: age_summaries,
        total_yll,
        total_yld,
        total_daly,
        total_population,
        total_crude_daly_rate_100k,
    })
}

fn summarize_mc_draws(point: f64, draws: &mut [f64]) -> QalyResult<UncertaintySummary> {
    let (mean, sd, ui_lower_95, median, ui_upper_95) = summary_mean_sd_ui95_unsorted(draws)?;
    Ok(UncertaintySummary {
        point,
        mean,
        median,
        sd,
        ui_lower_95,
        ui_upper_95,
    })
}

/// Summarizes `count` contiguous rows of length `n_draws` from three flat draw matrices
/// (`yll`, `yld`, `daly`), parallelized across `n_threads` via `std::thread::scope`.
#[allow(clippy::too_many_arguments)]
fn summarize_entity_triples_parallel(
    points_yll: &[f64],
    points_yld: &[f64],
    points_daly: &[f64],
    flat_yll: &mut [f64],
    flat_yld: &mut [f64],
    flat_daly: &mut [f64],
    n_draws: usize,
    n_threads: usize,
) -> QalyResult<Vec<(UncertaintySummary, UncertaintySummary, UncertaintySummary)>> {
    let count = points_yll.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    if n_threads <= 1 || count <= 2 {
        let mut out = Vec::with_capacity(count);
        for idx in 0..count {
            let off = idx * n_draws;
            let s_yll = summarize_mc_draws(points_yll[idx], &mut flat_yll[off..off + n_draws])?;
            let s_yld = summarize_mc_draws(points_yld[idx], &mut flat_yld[off..off + n_draws])?;
            let s_daly = summarize_mc_draws(points_daly[idx], &mut flat_daly[off..off + n_draws])?;
            out.push((s_yll, s_yld, s_daly));
        }
        return Ok(out);
    }

    let chunk_entities = count.div_ceil(n_threads);
    let chunk_elems = chunk_entities * n_draws;
    let parts: Vec<QalyResult<Vec<(UncertaintySummary, UncertaintySummary, UncertaintySummary)>>> =
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (c_idx, ((yll_ch, yld_ch), daly_ch)) in flat_yll
                .chunks_mut(chunk_elems)
                .zip(flat_yld.chunks_mut(chunk_elems))
                .zip(flat_daly.chunks_mut(chunk_elems))
                .enumerate()
            {
                let start_e = c_idx * chunk_entities;
                let n_local = yll_ch.len() / n_draws;
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(n_local);
                    for local_i in 0..n_local {
                        let e_idx = start_e + local_i;
                        let off = local_i * n_draws;
                        let s_yll =
                            summarize_mc_draws(points_yll[e_idx], &mut yll_ch[off..off + n_draws])?;
                        let s_yld =
                            summarize_mc_draws(points_yld[e_idx], &mut yld_ch[off..off + n_draws])?;
                        let s_daly = summarize_mc_draws(
                            points_daly[e_idx],
                            &mut daly_ch[off..off + n_draws],
                        )?;
                        local.push((s_yll, s_yld, s_daly));
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                        algorithm: "summarize_entity_triples_parallel(thread)",
                        iterations: 0,
                        metric: f64::NAN,
                    }))
                })
                .collect()
        });

    let mut out = Vec::with_capacity(count);
    for part in parts {
        out.extend(part?);
    }
    Ok(out)
}

/// Propagates death, prevalence, disability-weight, and life-expectancy uncertainty across
/// `config.n_draws` (default `10,000`) parallel deterministic Monte Carlo draws to produce
/// exact 95% Uncertainty Intervals (`[q0.025, q0.975]`).
pub fn compute_daly_monte_carlo(
    age_groups: &[AgeGroup],
    inputs: &[CauseAgeInput],
    reference_lt: &ReferenceLifeTable,
    config: MonteCarloConfig,
    standard_pop_weights: Option<&[f64]>,
) -> QalyResult<MonteCarloDalyReport> {
    if age_groups.is_empty() || inputs.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "compute_daly_monte_carlo",
        });
    }
    if config.n_draws < 2 {
        return Err(QalyError::InvalidMonteCarloConfig {
            detail: format!("n_draws must be >= 2, got {}", config.n_draws),
        });
    }
    if let ComorbidityMethod::Microsimulation { n_simulants } = config.comorbidity {
        if n_simulants == 0 {
            return Err(QalyError::InvalidMonteCarloConfig {
                detail: "microsimulation n_simulants must be >= 1".to_string(),
            });
        }
    }

    let deterministic = compute_daly_deterministic(
        age_groups,
        inputs,
        reference_lt,
        config.comorbidity,
        config.discounting,
        standard_pop_weights,
    )?;

    let n_ages = age_groups.len();
    let n_causes = deterministic.by_cause.len();
    let n_draws = config.n_draws;

    let mut age_pos_map = HashMap::with_capacity(n_ages);
    for (ap, ag) in age_groups.iter().enumerate() {
        age_pos_map.insert(ag.index, ap);
    }
    let mut cause_pos_map = HashMap::with_capacity(n_causes);
    for (cp, csum) in deterministic.by_cause.iter().enumerate() {
        cause_pos_map.insert(csum.cause_id, cp);
    }

    // Shared cause-level disability weight samplers (precomputed Marsaglia–Tsang constants).
    // If a cause has age-varying (dw, dw_se), fall back to cell-level samplers for that cause.
    let mut cause_dw_samplers = vec![PrecomputedMomentBeta::Deterministic(0.0); n_causes];
    let mut cause_dw_ref: Vec<Option<(f64, f64)>> = vec![None; n_causes];
    let mut cause_dw_varies = vec![false; n_causes];

    #[derive(Clone, Copy)]
    struct CompactCell {
        cause_pos: usize,
        deaths_sampler: PrecomputedMomentGamma,
        prev_sampler: PrecomputedMomentBeta,
        dw_sampler: PrecomputedMomentBeta,
        mean_age: f64,
        base_rem_le: f64,
        base_yll_unit: f64,
        rem_le_se: f64,
    }

    // Build contiguous flat CSR storage `cells_flat` + `age_offsets` (zero Vec<Vec> in hot loops).
    let mut age_counts = vec![0_usize; n_ages];
    for inp in inputs {
        age_counts[age_pos_map[&inp.age_index]] += 1;
    }
    let mut age_offsets = vec![0_usize; n_ages + 1];
    let mut max_age_cells = 0_usize;
    for ap in 0..n_ages {
        age_offsets[ap + 1] = age_offsets[ap] + age_counts[ap];
        if age_counts[ap] > max_age_cells {
            max_age_cells = age_counts[ap];
        }
    }

    let placeholder_cell = CompactCell {
        cause_pos: 0,
        deaths_sampler: PrecomputedMomentGamma::Deterministic(0.0),
        prev_sampler: PrecomputedMomentBeta::Deterministic(0.0),
        dw_sampler: PrecomputedMomentBeta::Deterministic(0.0),
        mean_age: 0.0,
        base_rem_le: 0.0,
        base_yll_unit: 0.0,
        rem_le_se: 0.0,
    };
    let mut cells_flat = vec![placeholder_cell; inputs.len()];
    let mut write_cursor = age_offsets[..n_ages].to_vec();
    let mut age_has_le_se = vec![false; n_ages];
    let mut age_pop = vec![0.0_f64; n_ages];

    for inp in inputs {
        let ap = age_pos_map[&inp.age_index];
        let cp = cause_pos_map[&inp.cause_id];
        let cell_dw_sampler =
            PrecomputedMomentBeta::from_mean_se(inp.disability_weight, inp.disability_weight_se);
        match cause_dw_ref[cp] {
            None => {
                cause_dw_ref[cp] = Some((inp.disability_weight, inp.disability_weight_se));
                cause_dw_samplers[cp] = cell_dw_sampler;
            }
            Some((dw0, se0)) => {
                if (inp.disability_weight - dw0).abs() > 1e-12
                    || (inp.disability_weight_se - se0).abs() > 1e-12
                {
                    cause_dw_varies[cp] = true;
                }
            }
        }
        let ag = &age_groups[ap];
        let mean_age = inp
            .mean_age_at_death
            .unwrap_or(ag.age_start + ag.default_ax);
        let base_rem_le = reference_lt.remaining_life_expectancy(mean_age)?;
        let base_yll_unit = compute_yll_unit(mean_age, base_rem_le, config.discounting)?;
        if inp.remaining_le_se > 0.0 {
            age_has_le_se[ap] = true;
        }
        if age_pop[ap] == 0.0 {
            age_pop[ap] = inp.population;
        }
        let dst = write_cursor[ap];
        write_cursor[ap] += 1;
        cells_flat[dst] = CompactCell {
            cause_pos: cp,
            deaths_sampler: PrecomputedMomentGamma::from_mean_se(inp.deaths, inp.deaths_se),
            prev_sampler: PrecomputedMomentBeta::from_mean_se(inp.prevalence, inp.prevalence_se),
            dw_sampler: cell_dw_sampler,
            mean_age,
            base_rem_le,
            base_yll_unit,
            rem_le_se: inp.remaining_le_se,
        };
    }

    let simple_yll =
        config.discounting.discount_rate == 0.0 && config.discounting.age_weight_k == 0.0;

    let n_threads = match config.n_threads {
        Some(t) => t.max(1),
        None => std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1),
    }
    .min(n_draws);

    // Flat contiguous chunk draw storage (`[entity * chunk_len + local_r]`, zero Vec<Vec>).
    struct FlatChunkDraws {
        start_r: usize,
        len: usize,
        tot_yll: Vec<f64>,
        tot_yld: Vec<f64>,
        tot_daly: Vec<f64>,
        cause_yll: Vec<f64>,
        cause_yld: Vec<f64>,
        cause_daly: Vec<f64>,
        age_yll: Vec<f64>,
        age_yld: Vec<f64>,
        age_daly: Vec<f64>,
    }

    let cells_slice = cells_flat.as_slice();
    let offsets_slice = age_offsets.as_slice();
    let cause_dw_slice = cause_dw_samplers.as_slice();
    let cause_dw_varies_slice = cause_dw_varies.as_slice();
    let age_has_le_slice = age_has_le_se.as_slice();
    let age_pop_slice = age_pop.as_slice();

    let run_chunk = |start_r: usize, end_r: usize| -> QalyResult<FlatChunkDraws> {
        let len = end_r - start_r;
        let mut tot_yll = vec![0.0_f64; len];
        let mut tot_yld = vec![0.0_f64; len];
        let mut tot_daly = vec![0.0_f64; len];
        let mut cause_yll = vec![0.0_f64; n_causes * len];
        let mut cause_yld = vec![0.0_f64; n_causes * len];
        let mut cause_daly = vec![0.0_f64; n_causes * len];
        let mut age_yll = vec![0.0_f64; n_ages * len];
        let mut age_yld = vec![0.0_f64; n_ages * len];
        let mut age_daly = vec![0.0_f64; n_ages * len];

        // Per-worker reusable scratch buffers (zero heap allocations across all draws).
        let mut dw_draw = vec![0.0_f64; n_causes];
        let mut z_age = vec![0.0_f64; n_ages];
        let mut prev_buf = vec![0.0_f64; max_age_cells];
        let mut dw_buf = vec![0.0_f64; max_age_cells];
        let mut yld_buf = vec![0.0_f64; max_age_cells];
        let mut sim_accum = vec![0.0_f64; max_age_cells];
        let mut sim_active = Vec::with_capacity(max_age_cells.min(16));
        let mut c_yll_r = vec![0.0_f64; n_causes];
        let mut c_yld_r = vec![0.0_f64; n_causes];

        for local_r in 0..len {
            let r = start_r + local_r;
            let mut rng = Xoshiro256PlusPlus::from_stream(config.seed, r as u64);

            // 1. Draw cause-level disability weights once per draw (across-age GBD correlation)
            //    for causes whose DW is constant across age groups.
            for (cp, sampler) in cause_dw_slice.iter().enumerate() {
                dw_draw[cp] = if cause_dw_varies_slice[cp] {
                    0.0
                } else {
                    sampler.sample(&mut rng)
                };
            }

            // 2. Draw age-level life-expectancy normal shocks if configured.
            for (ap, &has_se) in age_has_le_slice.iter().enumerate() {
                z_age[ap] = if has_se {
                    rng.next_standard_normal()
                } else {
                    0.0
                };
            }

            c_yll_r.fill(0.0);
            c_yld_r.fill(0.0);
            let mut draw_tot_yll = NeumaierSum::new();
            let mut draw_tot_yld = NeumaierSum::new();

            for ap in 0..n_ages {
                let cells_a = &cells_slice[offsets_slice[ap]..offsets_slice[ap + 1]];
                let m = cells_a.len();
                let mut a_yll = NeumaierSum::new();
                let mut a_yld = NeumaierSum::new();

                for (i, cell) in cells_a.iter().enumerate() {
                    let d_r = cell.deaths_sampler.sample(&mut rng);
                    let p_r = cell.prev_sampler.sample(&mut rng);

                    let yll_unit = if cell.rem_le_se > 0.0 {
                        let le_r = (cell.base_rem_le + cell.rem_le_se * z_age[ap]).max(0.0);
                        if simple_yll {
                            le_r
                        } else {
                            compute_yll_unit(cell.mean_age, le_r, config.discounting)?
                        }
                    } else {
                        cell.base_yll_unit
                    };
                    let yll_cell = d_r * yll_unit;
                    a_yll.add(yll_cell);
                    c_yll_r[cell.cause_pos] += yll_cell;

                    prev_buf[i] = p_r;
                    dw_buf[i] = if cause_dw_varies_slice[cell.cause_pos] {
                        cell.dw_sampler.sample(&mut rng)
                    } else {
                        dw_draw[cell.cause_pos]
                    };
                }

                if m > 0 {
                    let sim_seed = config.seed
                        ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((ap as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    let _ = apply_age_comorbidity_ws(
                        age_pop_slice[ap],
                        &prev_buf[..m],
                        &dw_buf[..m],
                        config.comorbidity,
                        sim_seed,
                        false,
                        &mut yld_buf[..m],
                        &mut sim_accum[..m],
                        &mut sim_active,
                    )?;
                    for (i, cell) in cells_a.iter().enumerate() {
                        let yld_cell = yld_buf[i];
                        a_yld.add(yld_cell);
                        c_yld_r[cell.cause_pos] += yld_cell;
                    }
                }

                let ay = a_yll.total();
                let ad = a_yld.total();
                age_yll[ap * len + local_r] = ay;
                age_yld[ap * len + local_r] = ad;
                age_daly[ap * len + local_r] = ay + ad;
                draw_tot_yll.add(ay);
                draw_tot_yld.add(ad);
            }

            let ty = draw_tot_yll.total();
            let td = draw_tot_yld.total();
            tot_yll[local_r] = ty;
            tot_yld[local_r] = td;
            tot_daly[local_r] = ty + td;

            for cp in 0..n_causes {
                let off = cp * len + local_r;
                cause_yll[off] = c_yll_r[cp];
                cause_yld[off] = c_yld_r[cp];
                cause_daly[off] = c_yll_r[cp] + c_yld_r[cp];
            }
        }

        Ok(FlatChunkDraws {
            start_r,
            len,
            tot_yll,
            tot_yld,
            tot_daly,
            cause_yll,
            cause_yld,
            cause_daly,
            age_yll,
            age_yld,
            age_daly,
        })
    };

    let chunks: Vec<QalyResult<FlatChunkDraws>> = if n_threads > 1 {
        let chunk_size = n_draws.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut start = 0;
            while start < n_draws {
                let end = (start + chunk_size).min(n_draws);
                handles.push(s.spawn(move || run_chunk(start, end)));
                start = end;
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or(Err(QalyError::ConvergenceFailure {
                        algorithm: "compute_daly_monte_carlo(thread)",
                        iterations: 0,
                        metric: f64::NAN,
                    }))
                })
                .collect()
        })
    } else {
        vec![run_chunk(0, n_draws)]
    };

    // Assemble into flat contiguous draw matrices in exact draw order `0..n_draws` via memcpy.
    let mut all_tot_yll = vec![0.0_f64; n_draws];
    let mut all_tot_yld = vec![0.0_f64; n_draws];
    let mut all_tot_daly = vec![0.0_f64; n_draws];
    let mut all_cause_yll = vec![0.0_f64; n_causes * n_draws];
    let mut all_cause_yld = vec![0.0_f64; n_causes * n_draws];
    let mut all_cause_daly = vec![0.0_f64; n_causes * n_draws];
    let mut all_age_yll = vec![0.0_f64; n_ages * n_draws];
    let mut all_age_yld = vec![0.0_f64; n_ages * n_draws];
    let mut all_age_daly = vec![0.0_f64; n_ages * n_draws];

    for chunk_res in chunks {
        let ch = chunk_res?;
        let st = ch.start_r;
        let ln = ch.len;
        all_tot_yll[st..st + ln].copy_from_slice(&ch.tot_yll);
        all_tot_yld[st..st + ln].copy_from_slice(&ch.tot_yld);
        all_tot_daly[st..st + ln].copy_from_slice(&ch.tot_daly);
        for cp in 0..n_causes {
            let dst_off = cp * n_draws + st;
            let src_off = cp * ln;
            all_cause_yll[dst_off..dst_off + ln]
                .copy_from_slice(&ch.cause_yll[src_off..src_off + ln]);
            all_cause_yld[dst_off..dst_off + ln]
                .copy_from_slice(&ch.cause_yld[src_off..src_off + ln]);
            all_cause_daly[dst_off..dst_off + ln]
                .copy_from_slice(&ch.cause_daly[src_off..src_off + ln]);
        }
        for ap in 0..n_ages {
            let dst_off = ap * n_draws + st;
            let src_off = ap * ln;
            all_age_yll[dst_off..dst_off + ln].copy_from_slice(&ch.age_yll[src_off..src_off + ln]);
            all_age_yld[dst_off..dst_off + ln].copy_from_slice(&ch.age_yld[src_off..src_off + ln]);
            all_age_daly[dst_off..dst_off + ln]
                .copy_from_slice(&ch.age_daly[src_off..src_off + ln]);
        }
    }

    let total_yll = summarize_mc_draws(deterministic.total_yll, &mut all_tot_yll)?;
    let total_yld = summarize_mc_draws(deterministic.total_yld, &mut all_tot_yld)?;
    let total_daly = summarize_mc_draws(deterministic.total_daly, &mut all_tot_daly)?;

    let c_pts_yll: Vec<f64> = deterministic.by_cause.iter().map(|c| c.yll).collect();
    let c_pts_yld: Vec<f64> = deterministic.by_cause.iter().map(|c| c.yld).collect();
    let c_pts_daly: Vec<f64> = deterministic.by_cause.iter().map(|c| c.daly).collect();
    let cause_summaries = summarize_entity_triples_parallel(
        &c_pts_yll,
        &c_pts_yld,
        &c_pts_daly,
        &mut all_cause_yll,
        &mut all_cause_yld,
        &mut all_cause_daly,
        n_draws,
        n_threads,
    )?;
    let mut by_cause = Vec::with_capacity(n_causes);
    for (csum, (yll, yld, daly)) in deterministic.by_cause.iter().zip(cause_summaries) {
        by_cause.push(CauseMonteCarloSummary {
            cause_id: csum.cause_id,
            cause_name: csum.cause_name.clone(),
            yll,
            yld,
            daly,
        });
    }

    let a_pts_yll: Vec<f64> = deterministic.by_age.iter().map(|a| a.yll).collect();
    let a_pts_yld: Vec<f64> = deterministic.by_age.iter().map(|a| a.yld).collect();
    let a_pts_daly: Vec<f64> = deterministic.by_age.iter().map(|a| a.daly).collect();
    let age_summaries = summarize_entity_triples_parallel(
        &a_pts_yll,
        &a_pts_yld,
        &a_pts_daly,
        &mut all_age_yll,
        &mut all_age_yld,
        &mut all_age_daly,
        n_draws,
        n_threads,
    )?;
    let mut by_age = Vec::with_capacity(n_ages);
    for (asum, (yll, yld, daly)) in deterministic.by_age.iter().zip(age_summaries) {
        by_age.push(AgeMonteCarloSummary {
            age_index: asum.age_index,
            age_label: asum.age_label.clone(),
            yll,
            yld,
            daly,
        });
    }

    Ok(MonteCarloDalyReport {
        deterministic,
        n_draws,
        total_yll,
        total_yld,
        total_daly,
        by_cause,
        by_age,
    })
}
