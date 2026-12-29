//! Structured error types for `qaly-core`.
//!
//! Library code forbids panicking unwrap/expect calls; all fallible operations
//! return [`QalyResult<T>`].

use std::fmt;

/// Convenience result alias for all fallible operations in `qaly-core`.
pub type QalyResult<T> = Result<T, QalyError>;

/// Exhaustive error taxonomy for health utility scoring, ALDVMM MLE, GBD life-table /
/// DALY calculations, linear algebra, and CSV/JSON I/O.
#[derive(Debug)]
pub enum QalyError {
    /// An EQ-5D-5L dimension level was outside `1..=5` or a 5-digit state code was malformed.
    InvalidHealthState {
        /// Human-readable description of the invalid health state.
        detail: String,
    },
    /// A custom or country tariff failed monotonicity, reference-zero, or finiteness checks.
    InvalidTariff {
        /// Human-readable description of the tariff defect.
        detail: String,
    },
    /// Matrix or vector shapes did not agree for an algebraic or statistical operation.
    DimensionMismatch {
        /// Context where the mismatch occurred.
        context: &'static str,
        /// Expected dimension(s).
        expected: String,
        /// Observed dimension(s).
        actual: String,
    },
    /// A model, estimator, or input parameter violated mathematical domain bounds.
    InvalidParameter {
        /// Name of the offending parameter or field.
        name: &'static str,
        /// Explanation of the violated domain constraint.
        detail: String,
    },
    /// An input slice, dataset, or table was empty when at least one record was required.
    EmptyInput {
        /// Name of the empty input.
        context: &'static str,
    },
    /// A `NaN` or infinite `f64` value was encountered where finite arithmetic is required.
    NonFiniteValue {
        /// Location or variable containing the non-finite value.
        context: &'static str,
    },
    /// A linear system or information matrix was numerically singular.
    SingularMatrix {
        /// Operation that encountered the singular pivot.
        context: &'static str,
        /// Pivot index where singularity occurred.
        pivot_index: usize,
        /// Magnitude of the deficient pivot.
        pivot_value: f64,
    },
    /// A symmetric matrix failed positive-definiteness (e.g., Cholesky decomposition).
    NonPositiveDefinite {
        /// Operation requiring positive-definiteness.
        context: &'static str,
        /// Diagonal index where a non-positive pivot was encountered.
        index: usize,
    },
    /// An iterative numerical solver (EM, BFGS, IRLS) failed to reach tolerance within max iterations.
    ConvergenceFailure {
        /// Algorithm that failed to converge.
        algorithm: &'static str,
        /// Number of iterations executed.
        iterations: usize,
        /// Final residual or gradient infinity norm.
        metric: f64,
    },
    /// An abridged period or reference life table violated demographic constraints.
    InvalidLifeTable {
        /// Detailed explanation of the demographic constraint violation.
        detail: String,
    },
    /// Monte Carlo simulation configuration was invalid (e.g., `< 2` draws or invalid variance).
    InvalidMonteCarloConfig {
        /// Detailed explanation of the invalid MC configuration.
        detail: String,
    },
    /// A CSV, numeric, or structured text input could not be parsed.
    ParseError {
        /// 1-based line number, if applicable.
        line: usize,
        /// Detailed parse failure message.
        detail: String,
    },
    /// An underlying filesystem or stream I/O error.
    IoError(std::io::Error),
    /// Placeholder error for Stage 1 architectural skeleton stubs implemented in Stage 2.
    NotImplemented {
        /// Name of the routine scheduled for implementation.
        routine: &'static str,
    },
}

impl fmt::Display for QalyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHealthState { detail } => {
                write!(f, "invalid EQ-5D-5L health state: {detail}")
            }
            Self::InvalidTariff { detail } => write!(f, "invalid EQ-5D-5L tariff: {detail}"),
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter `{name}`: {detail}")
            }
            Self::EmptyInput { context } => write!(f, "empty input in {context}"),
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value encountered in {context}")
            }
            Self::SingularMatrix {
                context,
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "singular matrix in {context} at pivot {pivot_index} (value = {pivot_value:.3e})"
            ),
            Self::NonPositiveDefinite { context, index } => {
                write!(f, "matrix is not positive definite in {context} at index {index}")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                metric,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (metric = {metric:.3e})"
            ),
            Self::InvalidLifeTable { detail } => write!(f, "invalid life table: {detail}"),
            Self::InvalidMonteCarloConfig { detail } => {
                write!(f, "invalid Monte Carlo configuration: {detail}")
            }
            Self::ParseError { line, detail } => {
                write!(f, "parse error at line {line}: {detail}")
            }
            Self::IoError(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { routine } => {
                write!(f, "routine `{routine}` is scaffolded in Stage 1 and pending Stage 2 implementation")
            }
        }
    }
}

impl std::error::Error for QalyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::IoError(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for QalyError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err)
    }
}
