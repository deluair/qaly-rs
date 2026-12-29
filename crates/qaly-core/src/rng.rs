//! Deterministic zero-dependency pseudorandom number generators and continuous/discrete
//! sampling distributions for ALDVMM multi-start seeding and GBD 10,000-draw Monte Carlo UIs.
//!
//! Uses `SplitMix64` for seed expansion and `Xoshiro256++` / `Xoshiro256**` for high-quality,
//! statistically independent per-draw substreams safe across `std::thread::scope` worker threads.

use std::sync::OnceLock;

use crate::error::{QalyError, QalyResult};

const ZIG_LAYERS: usize = 256;
const ZIG_R: f64 = 3.654_152_885_361_009_2;
const ZIG_V: f64 = 4.928_673_233_974_648e-3;

struct NormalZiggurat {
    x: [f64; ZIG_LAYERS + 1],
    f: [f64; ZIG_LAYERS + 1],
    df: [f64; ZIG_LAYERS],
}

fn normal_ziggurat() -> &'static NormalZiggurat {
    static TABLE: OnceLock<NormalZiggurat> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut x = [0.0_f64; ZIG_LAYERS + 1];
        let mut f = [0.0_f64; ZIG_LAYERS + 1];
        let mut df = [0.0_f64; ZIG_LAYERS];
        f[1] = (-0.5 * ZIG_R * ZIG_R).exp();
        x[0] = ZIG_V / f[1];
        x[1] = ZIG_R;
        for i in 2..ZIG_LAYERS {
            f[i] = f[i - 1] + ZIG_V / x[i - 1];
            x[i] = (-2.0 * f[i].ln()).sqrt();
        }
        f[ZIG_LAYERS] = 1.0;
        x[ZIG_LAYERS] = 0.0;
        for i in 0..ZIG_LAYERS {
            df[i] = f[i + 1] - f[i];
        }
        NormalZiggurat { x, f, df }
    })
}

/// SplitMix64 generator used to deterministically expand 64-bit seeds into full
/// `Xoshiro256` states and thread-independent substream keys.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a `SplitMix64` state from a 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next pseudorandom `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xoshiro256++ pseudorandom number generator (Blackman & Vigna, 2021).
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Seeds `Xoshiro256++` deterministically via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0; 4] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self { s }
    }

    /// Creates a deterministic substream keyed by `(master_seed, stream_index)`.
    ///
    /// Used in parallel Monte Carlo loops so draw `r` produces the exact same sequence
    /// regardless of thread scheduling or worker count.
    pub fn from_stream(master_seed: u64, stream_index: u64) -> Self {
        let mixed = master_seed
            ^ stream_index
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(17);
        Self::from_seed(mixed)
    }

    /// Generates the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform `f64` strictly in `(0.0, 1.0)` safe for logarithms.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Draws a Bernoulli(p) indicator (`true` with probability `p`).
    #[inline]
    pub fn next_bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    /// Draws a standard normal `N(0, 1)` variate via the exact 256-layer Ziggurat algorithm
    /// (Marsaglia & Tsang, 2000; Doornik, 2005 disjoint layer/sign/mantissa bits).
    ///
    /// Takes the zero-transcendental fast path 98.5% of the time (no `sin`/`cos`/`ln`/`sqrt`).
    #[inline]
    pub fn next_standard_normal(&mut self) -> f64 {
        let tab = normal_ziggurat();
        const INV_2POW53: f64 = 1.0 / ((1_u64 << 53) as f64);
        const INV_R: f64 = 1.0 / ZIG_R;
        loop {
            let u = self.next_u64();
            let i = (u & 0xFF) as usize;
            let sign = if (u & 0x100) != 0 { -1.0 } else { 1.0 };
            let m = ((u >> 11) as f64) * INV_2POW53;
            let x = m * tab.x[i];
            if x < tab.x[i + 1] {
                return sign * x;
            }
            if i == 0 {
                // Exact Marsaglia tail sampler for |Z| >= ZIG_R.
                loop {
                    let xx = -self.next_open01().ln() * INV_R;
                    let yy = -self.next_open01().ln();
                    if yy + yy > xx * xx {
                        return sign * (ZIG_R + xx);
                    }
                }
            }
            if tab.f[i] + self.next_f64() * tab.df[i] < (-0.5 * x * x).exp() {
                return sign * x;
            }
        }
    }

    /// Draws a unit-scale `Gamma(shape, 1)` variate using precomputed Marsaglia–Tsang
    /// constants `d = shape - 1/3` and `c = 1 / sqrt(9 d)` (`shape >= 1`).
    #[inline]
    pub(crate) fn next_gamma_ge1_precomputed(&mut self, d: f64, c: f64) -> f64 {
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Draws a unit-scale `Gamma(shape, 1)` variate via Marsaglia & Tsang (2000) for `shape >= 1`.
    #[inline]
    fn next_gamma_ge1(&mut self, shape: f64) -> f64 {
        let d = shape - 1.0 / 3.0;
        let c = (9.0 * d).sqrt().recip();
        self.next_gamma_ge1_precomputed(d, c)
    }

    /// Draws `ln(Gamma(shape, 1))` safely even for tiny `shape < 1` where `u^(1/shape)` would underflow.
    fn next_log_gamma_unit(&mut self, shape: f64) -> f64 {
        if shape >= 1.0 {
            self.next_gamma_ge1(shape).ln()
        } else {
            let g = self.next_gamma_ge1(shape + 1.0);
            let u = self.next_open01();
            g.ln() + u.ln() / shape
        }
    }

    /// Draws a `Gamma(shape, scale)` variate via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> QalyResult<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "shape",
                detail: format!("Gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "scale",
                detail: format!("Gamma scale must be finite and > 0, got {scale}"),
            });
        }
        let unit = if shape >= 1.0 {
            self.next_gamma_ge1(shape)
        } else {
            let g = self.next_gamma_ge1(shape + 1.0);
            let u = self.next_open01();
            g * (u.ln() / shape).exp()
        };
        Ok(unit * scale)
    }

    /// Draws a `Beta(alpha, beta)` variate on `[0, 1]` from two independent Gamma draws,
    /// with log-space fallback to avoid `0/0` underflow when both `alpha, beta << 1`.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> QalyResult<f64> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "alpha",
                detail: format!("Beta alpha must be finite and > 0, got {alpha}"),
            });
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "beta",
                detail: format!("Beta beta must be finite and > 0, got {beta}"),
            });
        }
        if alpha >= 0.05 && beta >= 0.05 {
            let g1 = self.next_gamma(alpha, 1.0)?;
            let g2 = self.next_gamma(beta, 1.0)?;
            let sum = g1 + g2;
            if sum > 0.0 && sum.is_finite() {
                return Ok((g1 / sum).clamp(0.0, 1.0));
            }
        }
        // Log-space fallback for extreme tiny shape parameters: X = 1 / (1 + exp(log_g2 - log_g1)).
        let lg1 = self.next_log_gamma_unit(alpha);
        let lg2 = self.next_log_gamma_unit(beta);
        let diff = lg2 - lg1;
        let val = if diff > 709.0 {
            0.0
        } else if diff < -709.0 {
            1.0
        } else {
            1.0 / (1.0 + diff.exp())
        };
        Ok(val.clamp(0.0, 1.0))
    }

    /// Draws a `Dirichlet(alphas)` probability vector summing to `1.0`.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> QalyResult<Vec<f64>> {
        if alphas.is_empty() {
            return Err(QalyError::EmptyInput {
                context: "Xoshiro256PlusPlus::next_dirichlet",
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0;
        for &a in alphas {
            if !a.is_finite() || a <= 0.0 {
                return Err(QalyError::InvalidParameter {
                    name: "alphas",
                    detail: format!("Dirichlet concentration must be finite and > 0, got {a}"),
                });
            }
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total > 0.0 && total.is_finite() {
            for d in &mut draws {
                *d /= total;
            }
            return Ok(draws);
        }
        // Log-space fallback for tiny concentrations
        let mut log_draws = Vec::with_capacity(alphas.len());
        let mut max_l = f64::NEG_INFINITY;
        for &a in alphas {
            let lg = self.next_log_gamma_unit(a);
            if lg > max_l {
                max_l = lg;
            }
            log_draws.push(lg);
        }
        let mut denom = 0.0;
        let mut out = Vec::with_capacity(alphas.len());
        for lg in log_draws {
            let w = (lg - max_l).exp();
            denom += w;
            out.push(w);
        }
        for w in &mut out {
            *w /= denom;
        }
        Ok(out)
    }

    /// Draws a Student-t variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> QalyResult<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(QalyError::InvalidParameter {
                name: "df",
                detail: format!("Student-t degrees of freedom must be > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        if chi2 > 0.0 && chi2.is_finite() {
            Ok(z / (chi2 / df).sqrt())
        } else {
            let log_scale = 0.5 * (self.next_log_gamma_unit(0.5 * df) + (2.0 / df).ln());
            Ok(z * (-log_scale).exp())
        }
    }
}

/// Xoshiro256** pseudorandom number generator (Blackman & Vigna, 2021).
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Seeds `Xoshiro256**` deterministically via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0; 4] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self { s }
    }

    /// Generates the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// Precomputed unit-scale `Gamma(shape, 1)` Marsaglia–Tsang constants eliminating redundant
/// `sqrt`/`recip` calls across 10,000-draw Monte Carlo inner loops while preserving exact
/// bit-for-bit IEEE-754 parity with [`Xoshiro256PlusPlus::next_gamma`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrecomputedUnitGamma {
    shape: f64,
    d: f64,
    c: f64,
    ge1: bool,
}

impl PrecomputedUnitGamma {
    #[inline]
    pub(crate) fn new(shape: f64) -> Self {
        let ge1 = shape >= 1.0;
        let eff_shape = if ge1 { shape } else { shape + 1.0 };
        let d = eff_shape - 1.0 / 3.0;
        let c = (9.0 * d).sqrt().recip();
        Self { shape, d, c, ge1 }
    }

    #[inline]
    pub(crate) fn sample(&self, rng: &mut Xoshiro256PlusPlus) -> f64 {
        if self.ge1 {
            rng.next_gamma_ge1_precomputed(self.d, self.c)
        } else {
            let g = rng.next_gamma_ge1_precomputed(self.d, self.c);
            let u = rng.next_open01();
            g * (u.ln() / self.shape).exp()
        }
    }

    #[inline]
    pub(crate) fn sample_log(&self, rng: &mut Xoshiro256PlusPlus) -> f64 {
        if self.ge1 {
            rng.next_gamma_ge1_precomputed(self.d, self.c).ln()
        } else {
            let g = rng.next_gamma_ge1_precomputed(self.d, self.c);
            let u = rng.next_open01();
            g.ln() + u.ln() / self.shape
        }
    }
}

/// Precomputed moment-matched Gamma sampler for GBD Monte Carlo death draws.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PrecomputedMomentGamma {
    Deterministic(f64),
    Random {
        unit: PrecomputedUnitGamma,
        scale: f64,
    },
}

impl PrecomputedMomentGamma {
    #[inline]
    pub(crate) fn from_mean_se(mean: f64, se: f64) -> Self {
        if mean <= 0.0 || se <= 0.0 {
            return Self::Deterministic(mean.max(0.0));
        }
        let ratio = mean / se;
        let shape = ratio * ratio;
        let scale = (se * se) / mean;
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Self::Deterministic(mean);
        }
        Self::Random {
            unit: PrecomputedUnitGamma::new(shape),
            scale,
        }
    }

    #[inline]
    pub(crate) fn sample(&self, rng: &mut Xoshiro256PlusPlus) -> f64 {
        match self {
            Self::Deterministic(v) => *v,
            Self::Random { unit, scale } => unit.sample(rng) * (*scale),
        }
    }
}

/// Precomputed moment-matched Beta sampler on `[0, 1]` for GBD Monte Carlo prevalence
/// and disability-weight draws (bit-for-bit identical to `draw_moment_matched_beta`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum PrecomputedMomentBeta {
    Deterministic(f64),
    Random {
        g1: PrecomputedUnitGamma,
        g2: PrecomputedUnitGamma,
        try_standard: bool,
    },
}

impl PrecomputedMomentBeta {
    #[inline]
    pub(crate) fn from_mean_se(mean: f64, se: f64) -> Self {
        if mean <= 0.0 {
            return Self::Deterministic(0.0);
        }
        if mean >= 1.0 {
            return Self::Deterministic(1.0);
        }
        if se <= 0.0 {
            return Self::Deterministic(mean);
        }
        let max_var = 0.99 * mean * (1.0 - mean);
        let var = (se * se).min(max_var);
        if var <= 0.0 {
            return Self::Deterministic(mean);
        }
        let nu = (mean * (1.0 - mean) / var) - 1.0;
        if nu <= 0.0 || !nu.is_finite() {
            return Self::Deterministic(mean);
        }
        let alpha = mean * nu;
        let beta = (1.0 - mean) * nu;
        Self::Random {
            g1: PrecomputedUnitGamma::new(alpha),
            g2: PrecomputedUnitGamma::new(beta),
            try_standard: alpha >= 0.05 && beta >= 0.05,
        }
    }

    #[inline]
    pub(crate) fn sample(&self, rng: &mut Xoshiro256PlusPlus) -> f64 {
        match self {
            Self::Deterministic(v) => *v,
            Self::Random {
                g1,
                g2,
                try_standard,
            } => {
                if *try_standard {
                    let x1 = g1.sample(rng);
                    let x2 = g2.sample(rng);
                    let sum = x1 + x2;
                    if sum > 0.0 && sum.is_finite() {
                        return (x1 / sum).clamp(0.0, 1.0);
                    }
                }
                let lg1 = g1.sample_log(rng);
                let lg2 = g2.sample_log(rng);
                let diff = lg2 - lg1;
                let val = if diff > 709.0 {
                    0.0
                } else if diff < -709.0 {
                    1.0
                } else {
                    1.0 / (1.0 + diff.exp())
                };
                val.clamp(0.0, 1.0)
            }
        }
    }
}
