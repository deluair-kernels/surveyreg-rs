//! JSON and CSV formatting helpers for `surveyreg-core` estimation outputs.

use crate::calibration::{CalibrationResult, RakingResult};
use crate::design::ReplicateWeights;
use crate::json::JsonValue;
use crate::surveyfreq::{OneWayFreqResult, TwoWayFreqResult};
use crate::surveylogistic::SurveyLogisticResult;
use crate::surveyphreg::SurveyPhregResult;
use crate::surveyreg::SurveyRegResult;
use std::collections::BTreeMap;

fn matrix_to_json(mat: &[f64], dim: usize) -> JsonValue {
    let mut rows = Vec::with_capacity(dim);
    for i in 0..dim {
        rows.push(JsonValue::Array(
            mat[i * dim..(i + 1) * dim]
                .iter()
                .map(|&v| JsonValue::Number(v))
                .collect(),
        ));
    }
    JsonValue::Array(rows)
}

fn vec_to_json(v: &[f64]) -> JsonValue {
    JsonValue::Array(v.iter().map(|&x| JsonValue::Number(x)).collect())
}

/// Converts [`SurveyRegResult`] into a [`JsonValue`].
pub fn surveyreg_to_json(res: &SurveyRegResult) -> JsonValue {
    let p = res.coefficients.len();
    let mut rows = Vec::with_capacity(p);
    for j in 0..p {
        let mut row = BTreeMap::new();
        row.insert("name".into(), JsonValue::String(res.names[j].clone()));
        row.insert("estimate".into(), JsonValue::Number(res.coefficients[j]));
        row.insert("std_error".into(), JsonValue::Number(res.std_errors[j]));
        row.insert("t_stat".into(), JsonValue::Number(res.t_stats[j]));
        row.insert("p_value".into(), JsonValue::Number(res.p_values[j]));
        row.insert("deff".into(), JsonValue::Number(res.deff[j]));
        rows.push(JsonValue::Object(row));
    }
    let mut out = BTreeMap::new();
    out.insert("procedure".into(), JsonValue::String("SURVEYREG".into()));
    out.insert("rank".into(), JsonValue::Number(p as f64));
    out.insert(
        "omitted".into(),
        JsonValue::Array(res.omitted.iter().cloned().map(JsonValue::String).collect()),
    );
    out.insert("missing".into(), JsonValue::Number(res.missing as f64));
    out.insert("max_leverage".into(), JsonValue::Number(res.max_leverage));
    out.insert("n_obs".into(), JsonValue::Number(res.n_obs as f64));
    out.insert("n_domain".into(), JsonValue::Number(res.n_domain as f64));
    out.insert(
        "sum_weights_domain".into(),
        JsonValue::Number(res.sum_weights_domain),
    );
    out.insert("n_strata".into(), JsonValue::Number(res.n_strata as f64));
    out.insert("n_psus".into(), JsonValue::Number(res.n_psus as f64));
    out.insert("df".into(), JsonValue::Number(res.df as f64));
    out.insert("r_squared".into(), JsonValue::Number(res.r_squared));
    out.insert("root_mse".into(), JsonValue::Number(res.root_mse));
    out.insert("wald_chi2".into(), JsonValue::Number(res.wald_chi2));
    out.insert("wald_f".into(), JsonValue::Number(res.wald_f));
    out.insert("wald_df1".into(), JsonValue::Number(res.wald_df1 as f64));
    out.insert("wald_p_value".into(), JsonValue::Number(res.wald_p_value));
    out.insert("coefficients".into(), vec_to_json(&res.coefficients));
    out.insert("std_errors".into(), vec_to_json(&res.std_errors));
    out.insert("deff".into(), vec_to_json(&res.deff));
    out.insert("vcov".into(), matrix_to_json(&res.vcov, p));
    out.insert("table".into(), JsonValue::Array(rows));
    JsonValue::Object(out)
}

/// Converts [`SurveyLogisticResult`] into a [`JsonValue`].
pub fn surveylogistic_to_json(res: &SurveyLogisticResult) -> JsonValue {
    let p = res.coefficients.len();
    let mut rows = Vec::with_capacity(p);
    for j in 0..p {
        let mut row = BTreeMap::new();
        row.insert("name".into(), JsonValue::String(res.names[j].clone()));
        row.insert("estimate".into(), JsonValue::Number(res.coefficients[j]));
        row.insert("std_error".into(), JsonValue::Number(res.std_errors[j]));
        row.insert("t_stat".into(), JsonValue::Number(res.t_stats[j]));
        row.insert("p_value".into(), JsonValue::Number(res.p_values[j]));
        row.insert("odds_ratio".into(), JsonValue::Number(res.odds_ratios[j]));
        row.insert("or_ci_lower".into(), JsonValue::Number(res.or_ci_lower[j]));
        row.insert("or_ci_upper".into(), JsonValue::Number(res.or_ci_upper[j]));
        row.insert("deff".into(), JsonValue::Number(res.deff[j]));
        rows.push(JsonValue::Object(row));
    }
    let mut out = BTreeMap::new();
    out.insert(
        "procedure".into(),
        JsonValue::String("SURVEYLOGISTIC".into()),
    );
    out.insert("n_obs".into(), JsonValue::Number(res.n_obs as f64));
    out.insert("n_domain".into(), JsonValue::Number(res.n_domain as f64));
    out.insert(
        "n_categories".into(),
        JsonValue::Number(res.n_categories as f64),
    );
    out.insert(
        "sum_weights_domain".into(),
        JsonValue::Number(res.sum_weights_domain),
    );
    out.insert("n_strata".into(), JsonValue::Number(res.n_strata as f64));
    out.insert("n_psus".into(), JsonValue::Number(res.n_psus as f64));
    out.insert("df".into(), JsonValue::Number(res.df as f64));
    out.insert(
        "pseudo_log_likelihood".into(),
        JsonValue::Number(res.pseudo_log_likelihood),
    );
    out.insert(
        "null_log_likelihood".into(),
        JsonValue::Number(res.null_log_likelihood),
    );
    out.insert("pseudo_r2".into(), JsonValue::Number(res.pseudo_r2));
    out.insert(
        "iterations".into(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".into(), JsonValue::Bool(res.converged));
    out.insert("wald_chi2".into(), JsonValue::Number(res.wald_chi2));
    out.insert("wald_f".into(), JsonValue::Number(res.wald_f));
    out.insert("wald_df1".into(), JsonValue::Number(res.wald_df1 as f64));
    out.insert("wald_p_value".into(), JsonValue::Number(res.wald_p_value));
    out.insert("coefficients".into(), vec_to_json(&res.coefficients));
    out.insert("std_errors".into(), vec_to_json(&res.std_errors));
    out.insert("deff".into(), vec_to_json(&res.deff));
    out.insert("vcov".into(), matrix_to_json(&res.vcov, p));
    out.insert("table".into(), JsonValue::Array(rows));
    JsonValue::Object(out)
}

/// Converts [`SurveyPhregResult`] into a [`JsonValue`].
pub fn surveyphreg_to_json(res: &SurveyPhregResult) -> JsonValue {
    let p = res.coefficients.len();
    let mut rows = Vec::with_capacity(p);
    for j in 0..p {
        let mut row = BTreeMap::new();
        row.insert("name".into(), JsonValue::String(res.names[j].clone()));
        row.insert("estimate".into(), JsonValue::Number(res.coefficients[j]));
        row.insert("std_error".into(), JsonValue::Number(res.std_errors[j]));
        row.insert("t_stat".into(), JsonValue::Number(res.t_stats[j]));
        row.insert("p_value".into(), JsonValue::Number(res.p_values[j]));
        row.insert(
            "hazard_ratio".into(),
            JsonValue::Number(res.hazard_ratios[j]),
        );
        row.insert("hr_ci_lower".into(), JsonValue::Number(res.hr_ci_lower[j]));
        row.insert("hr_ci_upper".into(), JsonValue::Number(res.hr_ci_upper[j]));
        row.insert("deff".into(), JsonValue::Number(res.deff[j]));
        rows.push(JsonValue::Object(row));
    }
    let mut out = BTreeMap::new();
    out.insert("procedure".into(), JsonValue::String("SURVEYPHREG".into()));
    out.insert("n_obs".into(), JsonValue::Number(res.n_obs as f64));
    out.insert("n_domain".into(), JsonValue::Number(res.n_domain as f64));
    out.insert(
        "n_events_domain".into(),
        JsonValue::Number(res.n_events_domain as f64),
    );
    out.insert(
        "sum_weights_domain".into(),
        JsonValue::Number(res.sum_weights_domain),
    );
    out.insert("n_strata".into(), JsonValue::Number(res.n_strata as f64));
    out.insert("n_psus".into(), JsonValue::Number(res.n_psus as f64));
    out.insert("df".into(), JsonValue::Number(res.df as f64));
    out.insert(
        "log_likelihood".into(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert(
        "null_log_likelihood".into(),
        JsonValue::Number(res.null_log_likelihood),
    );
    out.insert("concordance".into(), JsonValue::Number(res.concordance));
    out.insert(
        "iterations".into(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".into(), JsonValue::Bool(res.converged));
    out.insert("wald_chi2".into(), JsonValue::Number(res.wald_chi2));
    out.insert("wald_f".into(), JsonValue::Number(res.wald_f));
    out.insert("wald_df1".into(), JsonValue::Number(res.wald_df1 as f64));
    out.insert("wald_p_value".into(), JsonValue::Number(res.wald_p_value));
    out.insert("coefficients".into(), vec_to_json(&res.coefficients));
    out.insert("std_errors".into(), vec_to_json(&res.std_errors));
    out.insert("deff".into(), vec_to_json(&res.deff));
    out.insert("vcov".into(), matrix_to_json(&res.vcov, p));
    out.insert("table".into(), JsonValue::Array(rows));
    JsonValue::Object(out)
}

/// Converts [`OneWayFreqResult`] into a [`JsonValue`].
pub fn oneway_to_json(res: &OneWayFreqResult) -> JsonValue {
    let mut cells = Vec::with_capacity(res.cells.len());
    for c in &res.cells {
        let mut obj = BTreeMap::new();
        obj.insert("level".into(), JsonValue::String(c.level.clone()));
        obj.insert("count".into(), JsonValue::Number(c.count as f64));
        obj.insert("weighted_total".into(), JsonValue::Number(c.weighted_total));
        obj.insert("total_se".into(), JsonValue::Number(c.total_se));
        obj.insert("proportion".into(), JsonValue::Number(c.proportion));
        obj.insert("proportion_se".into(), JsonValue::Number(c.proportion_se));
        obj.insert("deff".into(), JsonValue::Number(c.deff));
        cells.push(JsonValue::Object(obj));
    }
    let mut out = BTreeMap::new();
    out.insert(
        "procedure".into(),
        JsonValue::String("SURVEYFREQ_1WAY".into()),
    );
    out.insert("n_domain".into(), JsonValue::Number(res.n_domain as f64));
    out.insert(
        "sum_weights_domain".into(),
        JsonValue::Number(res.sum_weights_domain),
    );
    out.insert("df".into(), JsonValue::Number(res.df as f64));
    out.insert("pearson_chi2".into(), JsonValue::Number(res.pearson_chi2));
    out.insert(
        "rao_scott_first_chi2".into(),
        JsonValue::Number(res.rao_scott_first_chi2),
    );
    out.insert(
        "rao_scott_first_p".into(),
        JsonValue::Number(res.rao_scott_first_p),
    );
    out.insert(
        "rao_scott_second_chi2".into(),
        JsonValue::Number(res.rao_scott_second_chi2),
    );
    out.insert(
        "satterthwaite_df".into(),
        JsonValue::Number(res.satterthwaite_df),
    );
    out.insert(
        "rao_scott_second_f".into(),
        JsonValue::Number(res.rao_scott_second_f),
    );
    out.insert(
        "rao_scott_second_p".into(),
        JsonValue::Number(res.rao_scott_second_p),
    );
    out.insert("cells".into(), JsonValue::Array(cells));
    JsonValue::Object(out)
}

/// Converts [`TwoWayFreqResult`] into a [`JsonValue`].
pub fn twoway_to_json(res: &TwoWayFreqResult) -> JsonValue {
    let mut cells = Vec::with_capacity(res.cells.len());
    for c in &res.cells {
        let mut obj = BTreeMap::new();
        obj.insert("row_level".into(), JsonValue::String(c.row_level.clone()));
        obj.insert("col_level".into(), JsonValue::String(c.col_level.clone()));
        obj.insert("count".into(), JsonValue::Number(c.count as f64));
        obj.insert("weighted_total".into(), JsonValue::Number(c.weighted_total));
        obj.insert("total_se".into(), JsonValue::Number(c.total_se));
        obj.insert(
            "cell_proportion".into(),
            JsonValue::Number(c.cell_proportion),
        );
        obj.insert("cell_se".into(), JsonValue::Number(c.cell_se));
        obj.insert("row_proportion".into(), JsonValue::Number(c.row_proportion));
        obj.insert("col_proportion".into(), JsonValue::Number(c.col_proportion));
        obj.insert("deff".into(), JsonValue::Number(c.deff));
        cells.push(JsonValue::Object(obj));
    }

    let t = &res.tests;
    let mut tests = BTreeMap::new();
    tests.insert("pearson_chi2".into(), JsonValue::Number(t.pearson_chi2));
    tests.insert(
        "likelihood_ratio_g2".into(),
        JsonValue::Number(t.likelihood_ratio_g2),
    );
    tests.insert("df_nominal".into(), JsonValue::Number(t.df_nominal as f64));
    tests.insert("df_design".into(), JsonValue::Number(t.df_design as f64));
    tests.insert("mean_deff".into(), JsonValue::Number(t.mean_deff));
    tests.insert("cv_deff_sq".into(), JsonValue::Number(t.cv_deff_sq));
    tests.insert(
        "rao_scott_1_chi2".into(),
        JsonValue::Number(t.rao_scott_1_chi2),
    );
    tests.insert("rao_scott_1_p".into(), JsonValue::Number(t.rao_scott_1_p));
    tests.insert(
        "rao_scott_2_chi2".into(),
        JsonValue::Number(t.rao_scott_2_chi2),
    );
    tests.insert(
        "satterthwaite_df1".into(),
        JsonValue::Number(t.satterthwaite_df1),
    );
    tests.insert(
        "satterthwaite_df2".into(),
        JsonValue::Number(t.satterthwaite_df2),
    );
    tests.insert(
        "rao_scott_2_chi2_p".into(),
        JsonValue::Number(t.rao_scott_2_chi2_p),
    );
    tests.insert("rao_scott_f".into(), JsonValue::Number(t.rao_scott_f));
    tests.insert("rao_scott_f_p".into(), JsonValue::Number(t.rao_scott_f_p));
    tests.insert("wald_chi2".into(), JsonValue::Number(t.wald_chi2));
    tests.insert("wald_chi2_p".into(), JsonValue::Number(t.wald_chi2_p));
    tests.insert("wald_f".into(), JsonValue::Number(t.wald_f));
    tests.insert("wald_f_adj".into(), JsonValue::Number(t.wald_f_adj));
    tests.insert("wald_f_adj_p".into(), JsonValue::Number(t.wald_f_adj_p));

    let mut out = BTreeMap::new();
    out.insert(
        "procedure".into(),
        JsonValue::String("SURVEYFREQ_2WAY".into()),
    );
    out.insert("n_domain".into(), JsonValue::Number(res.n_domain as f64));
    out.insert(
        "sum_weights_domain".into(),
        JsonValue::Number(res.sum_weights_domain),
    );
    out.insert("n_strata".into(), JsonValue::Number(res.n_strata as f64));
    out.insert("n_psus".into(), JsonValue::Number(res.n_psus as f64));
    out.insert("tests".into(), JsonValue::Object(tests));
    out.insert("cells".into(), JsonValue::Array(cells));
    JsonValue::Object(out)
}

/// Converts [`CalibrationResult`] into a [`JsonValue`].
pub fn calibration_to_json(res: &CalibrationResult) -> JsonValue {
    let mut out = BTreeMap::new();
    out.insert(
        "procedure".into(),
        JsonValue::String("GREG_CALIBRATE".into()),
    );
    out.insert("weights".into(), vec_to_json(&res.weights));
    out.insert("g_weights".into(), vec_to_json(&res.g_weights));
    out.insert("lambda".into(), vec_to_json(&res.lambda));
    out.insert("max_residual".into(), JsonValue::Number(res.max_residual));
    out.insert(
        "iterations".into(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".into(), JsonValue::Bool(res.converged));
    JsonValue::Object(out)
}

/// Converts [`RakingResult`] into a [`JsonValue`].
pub fn raking_to_json(res: &RakingResult) -> JsonValue {
    let mut out = BTreeMap::new();
    out.insert("procedure".into(), JsonValue::String("IPF_RAKE".into()));
    out.insert("weights".into(), vec_to_json(&res.weights));
    out.insert("g_weights".into(), vec_to_json(&res.g_weights));
    out.insert("max_rel_error".into(), JsonValue::Number(res.max_rel_error));
    out.insert(
        "iterations".into(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".into(), JsonValue::Bool(res.converged));
    JsonValue::Object(out)
}

/// Converts [`ReplicateWeights`] into a [`JsonValue`].
pub fn replicates_to_json(rep: &ReplicateWeights) -> JsonValue {
    let mut out = BTreeMap::new();
    out.insert(
        "n_replicates".into(),
        JsonValue::Number(rep.n_replicates() as f64),
    );
    out.insert("scale".into(), JsonValue::Number(rep.scale));
    out.insert("mse".into(), JsonValue::Bool(rep.mse));
    if let Some(ref rs) = rep.r_scales {
        out.insert("r_scales".into(), vec_to_json(rs));
    }
    let cols = JsonValue::Array(rep.weights.iter().map(|c| vec_to_json(c)).collect());
    out.insert("weights".into(), cols);
    JsonValue::Object(out)
}
