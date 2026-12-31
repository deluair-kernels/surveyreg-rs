//! Complex probability-survey estimation suite in pure `std` Rust:
//! - Multi-stage stratified cluster Taylor linearization with finite-population correction (FPC)
//! - Replicate weights: BRR, Fay's BRR, Delete-1 Jackknife (`JK1`/`JKn`), and Rao-Wu-Yue-Beaumont bootstrap
//! - Exact unconditional `DOMAIN` subpopulation variance (retaining zeroed out-of-domain PSUs)
//! - `PROC SURVEYREG` (weighted linear regression)
//! - `PROC SURVEYLOGISTIC` (binary, multinomial generalized logit, cumulative ordinal logit/probit/cloglog)
//! - `PROC SURVEYPHREG` (design-weighted Cox PH with Breslow/Efron ties and Lin-Wei-Ying score residuals)
//! - `PROC SURVEYFREQ` (1-way/2-way tables, 1st/2nd-order Rao-Scott chi-square & F, Wald F, DEFF)
//! - GREG (linear, raking, bounded logit) and IPF raking weight calibration

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod calibration;
pub mod data;
pub mod design;
pub mod error;
pub mod export;
pub mod json;
pub mod math;
mod qr;
mod robust;
pub use robust::Covariance;
pub mod simple;
pub mod surveyfreq;
pub mod surveylogistic;
pub mod surveyphreg;
pub mod surveyreg;

pub use calibration::{
    calibrate_design, calibrate_greg, rake_margins, CalibrationMethod, CalibrationResult,
    RakingMargin, RakingResult,
};
pub use data::{Column, Dataset};
pub use design::{
    build_hadamard, parse_domain_mask, FpcSpec, LonelyPsuPolicy, ReplicateWeights, SurveyDesign,
    VceMethod,
};
pub use error::{Result, SurveyError};
pub use export::{
    calibration_to_json, oneway_to_json, raking_to_json, replicates_to_json,
    surveylogistic_to_json, surveyphreg_to_json, surveyreg_to_json, twoway_to_json,
};
pub use json::JsonValue;
pub use surveyfreq::{
    surveyfreq_oneway, surveyfreq_twoway, OneWayCell, OneWayFreqResult, RaoScottTests,
    SurveyFreqSpec, TwoWayCell, TwoWayFreqResult,
};
pub use surveylogistic::{
    fit_surveylogistic, LogisticFamily, OrdinalLink, SurveyLogisticResult, SurveyLogisticSpec,
};
pub use surveyphreg::{fit_surveyphreg, SurveyPhregResult, SurveyPhregSpec, TieMethod};
pub use surveyreg::{fit_surveyreg, fit_surveyreg_with_covariance, SurveyRegResult, SurveyRegSpec};
