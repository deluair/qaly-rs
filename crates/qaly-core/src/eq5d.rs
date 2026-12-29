//! Multi-country EQ-5D-5L health state utility scoring and longitudinal QALY integration.
//!
//! Embeds exact primary-source dimension-level decrement tables for:
//! - **United States**: Pickard et al. (2019, *Value in Health* 22(8): 931–941)
//! - **United Kingdom (England)**: Devlin et al. (2018, *Health Economics* 27(1): 7–22)
//! - **Germany**: Ludwig, Graf von der Schulenburg & Greiner (2018, *PharmacoEconomics* 36(6): 663–674)
//!
//! Parity target: `<= 1e-10` against published EuroQol scoring algorithms.

use crate::error::{QalyError, QalyResult};
use crate::linalg::{quantile_type7_select, NeumaierSum};

/// Total number of distinct EQ-5D-5L health states (`5^5 = 3,125`).
pub const EQ5D5L_NUM_STATES: usize = 3_125;

/// Supported built-in national EQ-5D-5L valuation sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CountryTariff {
    /// United States EQ-5D-5L value set (Pickard et al., 2019, *Value in Health*).
    UnitedStates,
    /// United Kingdom (England) EQ-5D-5L value set (Devlin et al., 2018, *Health Economics*).
    UnitedKingdom,
    /// Germany EQ-5D-5L value set (Ludwig et al., 2018, *PharmacoEconomics*).
    Germany,
}

impl CountryTariff {
    /// Parses a case-insensitive country code (`"us"`, `"usa"`, `"uk"`, `"england"`, `"de"`, `"germany"`).
    pub fn from_code(code: &str) -> QalyResult<Self> {
        match code.trim().to_ascii_lowercase().as_str() {
            "us" | "usa" | "united_states" | "pickard2019" => Ok(Self::UnitedStates),
            "uk" | "gb" | "england" | "united_kingdom" | "devlin2018" => Ok(Self::UnitedKingdom),
            "de" | "deu" | "germany" | "ludwig2018" => Ok(Self::Germany),
            other => Err(QalyError::InvalidTariff {
                detail: format!("unknown country tariff code `{other}` (expected us, uk, or de)"),
            }),
        }
    }

    /// Returns the short canonical ISO-like identifier (`"US"`, `"UK"`, `"DE"`).
    pub const fn code(self) -> &'static str {
        match self {
            Self::UnitedStates => "US",
            Self::UnitedKingdom => "UK",
            Self::Germany => "DE",
        }
    }
}

/// Validated five-dimension EQ-5D-5L health state profile `(MO, SC, UA, PD, AD)` in `{1..=5}^5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HealthState {
    /// Mobility severity level (`1` = no problems .. `5` = unable to walk).
    pub mo: u8,
    /// Self-care severity level (`1` = no problems .. `5` = unable to wash/dress).
    pub sc: u8,
    /// Usual activities severity level (`1` = no problems .. `5` = unable to do usual activities).
    pub ua: u8,
    /// Pain/discomfort severity level (`1` = none .. `5` = extreme).
    pub pd: u8,
    /// Anxiety/depression severity level (`1` = none .. `5` = extreme).
    pub ad: u8,
}

impl HealthState {
    /// Full health profile `11111`.
    pub const FULL_HEALTH: Self = Self {
        mo: 1,
        sc: 1,
        ua: 1,
        pd: 1,
        ad: 1,
    };

    /// Worst (pit) health profile `55555`.
    pub const WORST_HEALTH: Self = Self {
        mo: 5,
        sc: 5,
        ua: 5,
        pd: 5,
        ad: 5,
    };

    /// Constructs a validated EQ-5D-5L health state from individual dimension levels in `1..=5`.
    pub fn new(mo: u8, sc: u8, ua: u8, pd: u8, ad: u8) -> QalyResult<Self> {
        for (name, level) in [("MO", mo), ("SC", sc), ("UA", ua), ("PD", pd), ("AD", ad)] {
            if !(1..=5).contains(&level) {
                return Err(QalyError::InvalidHealthState {
                    detail: format!("dimension {name} level {level} outside 1..=5"),
                });
            }
        }
        Ok(Self { mo, sc, ua, pd, ad })
    }

    /// Parses a canonical 5-digit integer code (e.g., `11111`, `21231`, `55555`).
    pub fn from_code(code: u32) -> QalyResult<Self> {
        if !(11_111..=55_555).contains(&code) {
            return Err(QalyError::InvalidHealthState {
                detail: format!("5-digit health state code {code} outside 11111..=55555"),
            });
        }
        let mo = ((code / 10_000) % 10) as u8;
        let sc = ((code / 1_000) % 10) as u8;
        let ua = ((code / 100) % 10) as u8;
        let pd = ((code / 10) % 10) as u8;
        let ad = (code % 10) as u8;
        Self::new(mo, sc, ua, pd, ad)
    }

    /// Returns the 5-digit canonical integer representation `11111..=55555`.
    #[inline]
    pub const fn to_code(self) -> u32 {
        (self.mo as u32) * 10_000
            + (self.sc as u32) * 1_000
            + (self.ua as u32) * 100
            + (self.pd as u32) * 10
            + (self.ad as u32)
    }

    /// Returns the 0-based lexicographic index in `0..3125` (`11111 -> 0`, `55555 -> 3124`).
    #[inline]
    pub const fn to_index(self) -> usize {
        let mo = if self.mo < 1 {
            1
        } else if self.mo > 5 {
            5
        } else {
            self.mo
        };
        let sc = if self.sc < 1 {
            1
        } else if self.sc > 5 {
            5
        } else {
            self.sc
        };
        let ua = if self.ua < 1 {
            1
        } else if self.ua > 5 {
            5
        } else {
            self.ua
        };
        let pd = if self.pd < 1 {
            1
        } else if self.pd > 5 {
            5
        } else {
            self.pd
        };
        let ad = if self.ad < 1 {
            1
        } else if self.ad > 5 {
            5
        } else {
            self.ad
        };
        ((mo - 1) as usize) * 625
            + ((sc - 1) as usize) * 125
            + ((ua - 1) as usize) * 25
            + ((pd - 1) as usize) * 5
            + ((ad - 1) as usize)
    }

    /// Returns `true` if the state represents full health (`11111`).
    #[inline]
    pub const fn is_full_health(self) -> bool {
        self.mo == 1 && self.sc == 1 && self.ua == 1 && self.pd == 1 && self.ad == 1
    }

    /// Returns the five dimension levels as an array `[mo, sc, ua, pd, ad]`.
    #[inline]
    pub const fn levels(self) -> [u8; 5] {
        [self.mo, self.sc, self.ua, self.pd, self.ad]
    }
}

/// Complete additive EQ-5D-5L value-set specification with verified dimension-level decrements
/// and derived structural bounds `(Psi_1, Psi_2)` for ALDVMM coupling.
#[derive(Debug, Clone)]
pub struct ValueSet {
    /// Human-readable tariff name.
    pub name: String,
    /// Primary academic citation for the valuation study.
    pub citation: String,
    /// Optional non-full-health intercept decrement (`0.0` for US, UK/England, and Germany).
    pub constant: f64,
    /// Dimension-by-level decrement table `[dim][level - 1]`, with `decrements[d][0] == 0.0`.
    /// Dimension order: `0 = MO, 1 = SC, 2 = UA, 3 = PD, 4 = AD`.
    pub decrements: [[f64; 5]; 5],
    /// Worst possible utility `U(55555)` (ALDVMM lower bound `Psi_1`).
    pub min_value: f64,
    /// Highest utility strictly below full health (ALDVMM upper gap bound `Psi_2`).
    pub next_best_value: f64,
    /// Full health utility `U(11111) = 1.0`.
    pub full_health_value: f64,
}

/// Exact US EQ-5D-5L decrement matrix (Pickard et al., 2019, *Value in Health* 22(8): 931–941).
/// Monotonicity constraint binds on UA4 = UA5 = 0.255; `U(55555) = -0.573`, `U(11112) = 0.943`.
#[allow(clippy::approx_constant)]
pub const US_PICKARD_2019_DECREMENTS: [[f64; 5]; 5] = [
    [0.000, 0.096, 0.122, 0.237, 0.322], // MO
    [0.000, 0.089, 0.107, 0.220, 0.261], // SC
    [0.000, 0.068, 0.101, 0.255, 0.255], // UA
    [0.000, 0.060, 0.098, 0.318, 0.414], // PD
    [0.000, 0.057, 0.123, 0.299, 0.321], // AD
];

/// Exact UK (England) EQ-5D-5L decrement matrix (Devlin et al., 2018, *Health Economics* 27(1): 7–22).
/// `U(55555) = -0.285`, `U(12111) = U(11211) = 0.950`.
pub const UK_DEVLIN_2018_DECREMENTS: [[f64; 5]; 5] = [
    [0.000, 0.058, 0.076, 0.207, 0.274], // MO
    [0.000, 0.050, 0.080, 0.164, 0.203], // SC
    [0.000, 0.050, 0.063, 0.162, 0.184], // UA
    [0.000, 0.063, 0.084, 0.276, 0.335], // PD
    [0.000, 0.078, 0.104, 0.285, 0.289], // AD
];

/// Exact Germany EQ-5D-5L decrement matrix (Ludwig et al., 2018, *PharmacoEconomics* 36(6): 663–674).
/// Model 3b heteroskedastic hybrid; `U(55555) = -0.661`, `U(21111) = 0.974`.
pub const GERMANY_LUDWIG_2018_DECREMENTS: [[f64; 5]; 5] = [
    [0.000, 0.026, 0.042, 0.139, 0.224], // MO
    [0.000, 0.050, 0.056, 0.169, 0.260], // SC
    [0.000, 0.036, 0.049, 0.129, 0.209], // UA
    [0.000, 0.057, 0.109, 0.404, 0.612], // PD
    [0.000, 0.030, 0.082, 0.244, 0.356], // AD
];

impl ValueSet {
    /// Returns the built-in verified value set for a supported [`CountryTariff`].
    pub fn for_country(country: CountryTariff) -> Self {
        match country {
            CountryTariff::UnitedStates => Self {
                name: "United States EQ-5D-5L (Pickard et al., 2019)".to_string(),
                citation: "Pickard AS et al. (2019), Value in Health 22(8): 931-941".to_string(),
                constant: 0.0,
                decrements: US_PICKARD_2019_DECREMENTS,
                min_value: -0.573,
                next_best_value: 0.943,
                full_health_value: 1.0,
            },
            CountryTariff::UnitedKingdom => Self {
                name: "United Kingdom / England EQ-5D-5L (Devlin et al., 2018)".to_string(),
                citation: "Devlin NJ et al. (2018), Health Economics 27(1): 7-22".to_string(),
                constant: 0.0,
                decrements: UK_DEVLIN_2018_DECREMENTS,
                min_value: -0.285,
                next_best_value: 0.950,
                full_health_value: 1.0,
            },
            CountryTariff::Germany => Self {
                name: "Germany EQ-5D-5L (Ludwig et al., 2018)".to_string(),
                citation:
                    "Ludwig K, Graf von der Schulenburg JM, Greiner W (2018), PharmacoEconomics 36(6): 663-674"
                        .to_string(),
                constant: 0.0,
                decrements: GERMANY_LUDWIG_2018_DECREMENTS,
                min_value: -0.661,
                next_best_value: 0.974,
                full_health_value: 1.0,
            },
        }
    }

    /// Constructs and validates a custom additive EQ-5D-5L value set, deriving exact
    /// `(min_value, next_best_value)` structural bounds automatically.
    pub fn custom(
        name: String,
        citation: String,
        constant: f64,
        decrements: [[f64; 5]; 5],
    ) -> QalyResult<Self> {
        if !constant.is_finite() || constant < 0.0 {
            return Err(QalyError::InvalidTariff {
                detail: format!("constant decrement must be finite and >= 0, got {constant}"),
            });
        }
        let mut worst_sum = constant;
        let mut smallest_pos = f64::INFINITY;
        let mut min_level2 = f64::INFINITY;
        for (d, row) in decrements.iter().enumerate() {
            if !row[0].is_finite() || row[0].abs() > 0.0 {
                return Err(QalyError::InvalidTariff {
                    detail: format!("dimension {d} level 1 reference decrement must equal 0.0"),
                });
            }
            for l in 0..5 {
                if !row[l].is_finite() || row[l] < 0.0 {
                    return Err(QalyError::InvalidTariff {
                        detail: format!(
                            "dimension {d} level {} decrement must be finite and >= 0",
                            l + 1
                        ),
                    });
                }
                if l > 0 && row[l] < row[l - 1] {
                    return Err(QalyError::InvalidTariff {
                        detail: format!(
                            "non-monotonic decrement on dimension {d}: level {} ({}) < level {} ({})",
                            l + 1,
                            row[l],
                            l,
                            row[l - 1]
                        ),
                    });
                }
                if l > 0 && row[l] > 0.0 && row[l] < smallest_pos {
                    smallest_pos = row[l];
                }
            }
            if row[1] < min_level2 {
                min_level2 = row[1];
            }
            worst_sum += row[4];
        }
        let next_best_value = if constant > 0.0 {
            1.0 - constant - min_level2
        } else if smallest_pos.is_finite() {
            1.0 - smallest_pos
        } else {
            1.0
        };
        Ok(Self {
            name,
            citation,
            constant,
            decrements,
            min_value: 1.0 - worst_sum,
            next_best_value,
            full_health_value: 1.0,
        })
    }

    /// Returns the ALDVMM structural bounds `(Psi_1, Psi_2)` implied by this value set.
    #[inline]
    pub const fn aldvmm_bounds(&self) -> (f64, f64) {
        (self.min_value, self.next_best_value)
    }
}

/// Population-level summary statistics for a batch of EQ-5D-5L utility scores.
#[derive(Debug, Clone, Copy)]
pub struct Eq5dSummary {
    /// Sample size `N`.
    pub count: usize,
    /// Arithmetic mean utility.
    pub mean: f64,
    /// Unbiased sample standard deviation (`N - 1` Bessel correction; `0.0` if `N == 1`).
    pub sd: f64,
    /// Minimum observed utility.
    pub min: f64,
    /// 25th percentile (Hyndman–Fan Type 7).
    pub q25: f64,
    /// Median utility (50th percentile).
    pub median: f64,
    /// 75th percentile (Hyndman–Fan Type 7).
    pub q75: f64,
    /// Maximum observed utility.
    pub max: f64,
    /// Proportion of observations at full health (`U == 1.0` within `1e-12`).
    pub prop_full_health: f64,
    /// Proportion of observations in worse-than-dead states (`U < 0.0`).
    pub prop_worse_than_dead: f64,
}

/// Longitudinal utility trajectory for trapezoidal and exponentially discounted QALY integration.
#[derive(Debug, Clone)]
pub struct QalyTrajectory {
    /// Strictly increasing assessment times in years (`t_0 < t_1 < ... < t_{M-1}`).
    pub times_years: Vec<f64>,
    /// Utility values `u_k` corresponding to each time point `t_k`.
    pub utilities: Vec<f64>,
}

/// Scores a single validated [`HealthState`] under the specified [`ValueSet`].
#[inline]
pub fn score_state(state: HealthState, value_set: &ValueSet) -> f64 {
    if state.is_full_health() {
        return value_set.full_health_value;
    }
    let d = &value_set.decrements;
    let total_decrement = value_set.constant
        + d[0][(state.mo.clamp(1, 5) - 1) as usize]
        + d[1][(state.sc.clamp(1, 5) - 1) as usize]
        + d[2][(state.ua.clamp(1, 5) - 1) as usize]
        + d[3][(state.pd.clamp(1, 5) - 1) as usize]
        + d[4][(state.ad.clamp(1, 5) - 1) as usize];
    value_set.full_health_value - total_decrement
}

#[inline]
fn score_slice_unrolled4(states: &[HealthState], value_set: &ValueSet, out: &mut [f64]) {
    let n = states.len().min(out.len());
    let (s_chunks, s_rem) = states[..n].as_chunks::<4>();
    let (o_chunks, o_rem) = out[..n].as_chunks_mut::<4>();
    for (sc, oc) in s_chunks.iter().zip(o_chunks.iter_mut()) {
        oc[0] = score_state(sc[0], value_set);
        oc[1] = score_state(sc[1], value_set);
        oc[2] = score_state(sc[2], value_set);
        oc[3] = score_state(sc[3], value_set);
    }
    for (&st, dst) in s_rem.iter().zip(o_rem.iter_mut()) {
        *dst = score_state(st, value_set);
    }
}

/// Scores a slice of EQ-5D-5L health states into a `Vec<f64>` of utilities, parallelized
/// across CPU cores via `std::thread::scope` using an explicit optional worker thread count.
pub fn score_batch_with_threads(
    states: &[HealthState],
    value_set: &ValueSet,
    n_threads: Option<usize>,
) -> QalyResult<Vec<f64>> {
    if states.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "score_batch",
        });
    }
    let n = states.len();
    let workers = match n_threads {
        Some(t) => t.max(1),
        None => std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1),
    };
    let mut out = vec![0.0_f64; n];
    if n < 16_384 || workers <= 1 {
        score_slice_unrolled4(states, value_set, &mut out);
        return Ok(out);
    }

    let chunk_size = n.div_ceil(workers);
    std::thread::scope(|s| {
        for (in_chunk, out_chunk) in states.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
            s.spawn(move || {
                score_slice_unrolled4(in_chunk, value_set, out_chunk);
            });
        }
    });
    Ok(out)
}

/// Scores a slice of EQ-5D-5L health states into a `Vec<f64>` of utilities, parallelized
/// across CPU cores via `std::thread::scope` for large batches.
pub fn score_batch(states: &[HealthState], value_set: &ValueSet) -> QalyResult<Vec<f64>> {
    score_batch_with_threads(states, value_set, None)
}

/// Enumerates and scores all `3,125` canonical EQ-5D-5L health states in lexicographic order.
pub fn all_3125_states(value_set: &ValueSet) -> Vec<(HealthState, f64)> {
    let mut out = Vec::with_capacity(EQ5D5L_NUM_STATES);
    for mo in 1..=5_u8 {
        for sc in 1..=5_u8 {
            for ua in 1..=5_u8 {
                for pd in 1..=5_u8 {
                    for ad in 1..=5_u8 {
                        let st = HealthState { mo, sc, ua, pd, ad };
                        let u = score_state(st, value_set);
                        out.push((st, u));
                    }
                }
            }
        }
    }
    out
}

/// Computes population summary statistics for a slice of EQ-5D-5L utilities using
/// division-free two-pass moments and `O(n)` partial quickselect (zero full sort).
pub fn summarize_utilities(utilities: &[f64]) -> QalyResult<Eq5dSummary> {
    let count = utilities.len();
    if count == 0 {
        return Err(QalyError::EmptyInput {
            context: "summarize_utilities",
        });
    }
    let mut sum = 0.0_f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut n_full = 0_usize;
    let mut n_wtd = 0_usize;
    for &u in utilities {
        if !u.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "summarize_utilities",
            });
        }
        sum += u;
        if u < min {
            min = u;
        }
        if u > max {
            max = u;
        }
        if (u - 1.0).abs() <= 1e-12 {
            n_full += 1;
        }
        if u < 0.0 {
            n_wtd += 1;
        }
    }
    let mean = sum / (count as f64);
    let sd = if count < 2 {
        0.0
    } else {
        let mut m2 = 0.0_f64;
        for &u in utilities {
            let d = u - mean;
            m2 += d * d;
        }
        (m2 / ((count - 1) as f64)).max(0.0).sqrt()
    };
    let mut work = utilities.to_vec();
    let q25 = quantile_type7_select(&mut work, 0.25)?;
    let median = quantile_type7_select(&mut work, 0.50)?;
    let q75 = quantile_type7_select(&mut work, 0.75)?;

    Ok(Eq5dSummary {
        count,
        mean,
        sd,
        min,
        q25,
        median,
        q75,
        max,
        prop_full_health: (n_full as f64) / (count as f64),
        prop_worse_than_dead: (n_wtd as f64) / (count as f64),
    })
}

/// Exact integral `phi_1(z) = int_0^1 exp(z s) ds = (exp(z) - 1) / z`, cancellation-free near 0.
#[inline]
fn phi1(z: f64) -> f64 {
    if z.abs() < 0.1 {
        // 9-term Maclaurin series: truncation error < 0.1^9 / 10! < 3e-17 < eps_mach.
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

/// Exact integral `psi_2(z) = int_0^1 s exp(z s) ds = (z exp(z) - exp(z) + 1) / z^2`,
/// cancellation-free near 0 (sum_{k>=0} z^k / ((k + 2) * k!)).
#[inline]
fn psi2(z: f64) -> f64 {
    if z.abs() < 0.1 {
        // 9-term Maclaurin series: truncation error < 0.1^9 / (11 * 9!) < 3e-16.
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

/// Integrates a longitudinal [`QalyTrajectory`] via exact trapezoidal or continuous exponential
/// discounting (`annual_discount_rate >= 0.0`, where `0.0` is undiscounted QALYs).
pub fn compute_qaly_trapezoidal(
    trajectory: &QalyTrajectory,
    annual_discount_rate: f64,
) -> QalyResult<f64> {
    let m = trajectory.times_years.len();
    if m < 2 {
        return Err(QalyError::InvalidParameter {
            name: "trajectory",
            detail: "at least 2 time points are required for QALY integration".to_string(),
        });
    }
    if m != trajectory.utilities.len() {
        return Err(QalyError::DimensionMismatch {
            context: "compute_qaly_trapezoidal",
            expected: m.to_string(),
            actual: trajectory.utilities.len().to_string(),
        });
    }
    if !annual_discount_rate.is_finite() || annual_discount_rate < 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "annual_discount_rate",
            detail: format!("discount rate must be finite and >= 0, got {annual_discount_rate}"),
        });
    }
    for k in 0..m {
        let t = trajectory.times_years[k];
        let u = trajectory.utilities[k];
        if !t.is_finite() || !u.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "compute_qaly_trapezoidal",
            });
        }
        if k == 0 && t < 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "times_years",
                detail: format!("initial time must be >= 0, got {t}"),
            });
        }
        if k > 0 && t <= trajectory.times_years[k - 1] {
            return Err(QalyError::InvalidParameter {
                name: "times_years",
                detail: format!(
                    "times must be strictly increasing: t[{k}] = {t} <= t[{}] = {}",
                    k - 1,
                    trajectory.times_years[k - 1]
                ),
            });
        }
    }

    let mut total = NeumaierSum::new();
    if annual_discount_rate == 0.0 {
        for k in 0..(m - 1) {
            let dt = trajectory.times_years[k + 1] - trajectory.times_years[k];
            let avg_u = 0.5 * (trajectory.utilities[k] + trajectory.utilities[k + 1]);
            total.add(avg_u * dt);
        }
    } else {
        let rho = annual_discount_rate.ln_1p();
        for k in 0..(m - 1) {
            let t0 = trajectory.times_years[k];
            let dt = trajectory.times_years[k + 1] - t0;
            let u0 = trajectory.utilities[k];
            let du = trajectory.utilities[k + 1] - u0;
            let z = -rho * dt;
            let disc0 = (-rho * t0).exp();
            let seg = disc0 * dt * (u0 * phi1(z) + du * psi2(z));
            total.add(seg);
        }
    }

    Ok(total.total())
}
