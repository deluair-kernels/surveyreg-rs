//! Error types for the `surveyreg-core` complex-survey estimation engine.

use std::fmt;

/// Result type alias used throughout `surveyreg-core`.
pub type Result<T> = std::result::Result<T, SurveyError>;

/// Errors returned by survey design validation, estimation, calibration, or I/O.
#[derive(Debug, Clone, PartialEq)]
pub enum SurveyError {
    /// Invalid survey design specification (e.g., lonely PSU with Fail policy, negative weights, invalid FPC).
    InvalidDesign(String),
    /// Invalid model or procedure specification.
    InvalidSpec(String),
    /// Incompatible vector, matrix, or dataset dimensions.
    DimensionMismatch(String),
    /// Invalid numeric input (NaN, infinity, out-of-range probability/time).
    InvalidValue(String),
    /// Singular or rank-deficient matrix where invertibility is required.
    SingularMatrix(String),
    /// Nonlinear solver or calibration failed to converge.
    ConvergenceFailure(String),
    /// Invalid JSON or CSV serialization/deserialization input.
    ParseError(String),
    /// Missing or unknown variable/column name.
    UnknownColumn(String),
}

impl fmt::Display for SurveyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDesign(msg) => write!(f, "invalid survey design: {msg}"),
            Self::InvalidSpec(msg) => write!(f, "invalid specification: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::InvalidValue(msg) => write!(f, "invalid value: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::UnknownColumn(msg) => write!(f, "unknown column: {msg}"),
        }
    }
}

impl std::error::Error for SurveyError {}
