//! # `qaly-core`: Health Utility Mapping & Global Burden of Disease in Pure Base Rust
//!
//! Zero-dependency (`std`-only) IEEE-754 `f64` computational health economics and
//! epidemiological burden-of-disease library implementing:
//!
//! - **Multi-country EQ-5D-5L value-set scoring** ([`eq5d`]): exact published dimension-level
//!   tariff tables for the United States (Pickard et al., 2019), United Kingdom / England
//!   (Devlin et al., 2018), and Germany (Ludwig et al., 2018), batch scoring, population
//!   summary statistics, and discounted/undiscounted QALY integration.
//! - **Adjusted Limited Dependent Variable Mixture Model (ALDVMM)** ([`aldvmm`]):
//!   multi-component truncated/censored normal mixture MLE with structural gap-at-full-health
//!   mass (Hernández Alava, Wailoo & Ara, 2012, 2014), analytical gradients, EM warm-start,
//!   BFGS with Strong Wolfe line search, exact expected utility prediction, and
//!   observed-Hessian / OPG / Huber–White sandwich standard errors with DOF adjustments.
//! - **GBD Burden of Disease & Abridged Life Tables** ([`gbd`]): Chiang abridged period life
//!   tables with analytical standard errors, GBD 2010 standard reference life table
//!   (Murray et al., 2012), YLL, disability-weighted YLD with multiplicative comorbidity
//!   adjustment, DALY aggregation, age-standardized rates, and 10,000-draw Monte Carlo
//!   uncertainty intervals parallelized via `std::thread::scope`.
//!
//! Full mathematical derivations, matrix dimensions, edge cases, and primary citations are
//! documented in `docs/MATH_SPEC.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod aldvmm;
pub mod eq5d;
pub mod error;
pub mod gbd;
pub mod io;
pub mod linalg;
pub mod rng;

pub use aldvmm::{
    fit_aldvmm, log_likelihood_and_gradient, predict_aldvmm, AldvmmConfig, AldvmmDiagnostics,
    AldvmmFit, AldvmmInference, AldvmmParams, AldvmmPrediction, CovarianceType,
};
pub use eq5d::{
    all_3125_states, compute_qaly_trapezoidal, score_batch, score_batch_with_threads, score_state,
    summarize_utilities, CountryTariff, Eq5dSummary, HealthState, QalyTrajectory, ValueSet,
};
pub use error::{QalyError, QalyResult};
pub use gbd::{
    build_abridged_life_table, compute_daly_deterministic, compute_daly_monte_carlo,
    compute_yll_unit, gbd_2010_reference_life_table, standard_20_age_groups, AbridgedLifeTable,
    AgeBurdenSummary, AgeGroup, BurdenCell, CauseAgeInput, CauseBurdenSummary, CdcPlacesRecord,
    ComorbidityMethod, DalyReport, DiscountingConfig, LifeTableInputRow, LifeTableRow,
    LifeTableVarianceMethod, MonteCarloConfig, MonteCarloDalyReport, ReferenceLifeTable,
    UncertaintySummary, UsaleepTractRecord,
};
pub use linalg::{
    axpy_unrolled4, dot_unrolled4, scale_slice_unrolled4, Matrix, NeumaierSum, WelfordAccumulator,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
