//! Zero-dependency CLI for `surveyreg-rs`: complex probability-survey estimation
//! (`SURVEYREG`, `SURVEYLOGISTIC`, `SURVEYPHREG`, `SURVEYFREQ`, `DOMAIN`, replicate weights,
//! and GREG / IPF raking calibration).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use surveyreg_core::{
    calibrate_greg, calibration_to_json, fit_surveylogistic, fit_surveyphreg,
    fit_surveyreg_with_covariance, oneway_to_json, parse_domain_mask, rake_margins, raking_to_json,
    replicates_to_json, surveyfreq_oneway, surveyfreq_twoway, surveylogistic_to_json,
    surveyphreg_to_json, surveyreg_to_json, twoway_to_json, CalibrationMethod, Covariance, Dataset,
    JsonValue, LogisticFamily, OrdinalLink, RakingMargin, Result, SurveyDesign, SurveyError,
    SurveyFreqSpec, SurveyLogisticSpec, SurveyPhregSpec, SurveyRegSpec, TieMethod,
};

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run_cli() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(());
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("surveyreg {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    let sub = args[0].as_str();
    let opts = parse_cli_flags(&args[1..])?;
    let input_text = read_input(opts.input.as_deref())?;
    let root = JsonValue::parse(&input_text)?;

    let dataset = if let Some(csv_path) = opts.data.as_deref() {
        let csv_txt = fs::read_to_string(csv_path).map_err(|e| {
            SurveyError::ParseError(format!("failed reading CSV '{csv_path}': {e}"))
        })?;
        Dataset::from_csv(&csv_txt)?
    } else {
        let data_val = root
            .get("data")
            .ok_or_else(|| SurveyError::ParseError("input JSON requires 'data' object".into()))?;
        Dataset::from_json(data_val)?
    };

    let mut design = SurveyDesign::from_dataset_and_json(&dataset, root.get("design"))?;
    if let Some(t) = opts.threads {
        design = design.with_threads(Some(t));
    }
    let domain_mask = parse_domain_mask(&dataset, root.get("domain"))?;
    let domain_ref = domain_mask.as_deref();

    let result_json = match sub {
        "surveyreg" | "reg" => handle_surveyreg(&dataset, &design, domain_ref, &root)?,
        "surveylogistic" | "logistic" => {
            handle_surveylogistic(&dataset, &design, domain_ref, &root)?
        }
        "surveyphreg" | "phreg" | "cox" => {
            handle_surveyphreg(&dataset, &design, domain_ref, &root)?
        }
        "surveyfreq" | "freq" => handle_surveyfreq(&dataset, &design, domain_ref, &root)?,
        "calibrate" | "greg" | "rake" => handle_calibrate(&dataset, &design, &root)?,
        "replicates" | "replicate-weights" => handle_replicates(&design, &root)?,
        "run" => {
            let proc_name = root
                .get("procedure")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    SurveyError::InvalidSpec("'run' requires top-level 'procedure' string".into())
                })?;
            match proc_name.trim().to_ascii_lowercase().as_str() {
                "surveyreg" | "reg" => handle_surveyreg(&dataset, &design, domain_ref, &root)?,
                "surveylogistic" | "logistic" => {
                    handle_surveylogistic(&dataset, &design, domain_ref, &root)?
                }
                "surveyphreg" | "phreg" | "cox" => {
                    handle_surveyphreg(&dataset, &design, domain_ref, &root)?
                }
                "surveyfreq" | "freq" => handle_surveyfreq(&dataset, &design, domain_ref, &root)?,
                "calibrate" | "greg" | "rake" => handle_calibrate(&dataset, &design, &root)?,
                "replicates" => handle_replicates(&design, &root)?,
                other => {
                    return Err(SurveyError::InvalidSpec(format!(
                        "unknown procedure '{other}'"
                    )));
                }
            }
        }
        other => {
            return Err(SurveyError::InvalidSpec(format!(
                "unknown subcommand '{other}'. Run 'surveyreg --help' for usage."
            )));
        }
    };

    let text = if opts.pretty {
        result_json.to_json_pretty()
    } else {
        result_json.to_json_string()
    };
    write_output(opts.output.as_deref(), &text)?;
    Ok(())
}

struct CliFlags {
    input: Option<String>,
    data: Option<String>,
    output: Option<String>,
    threads: Option<usize>,
    pretty: bool,
}

fn parse_cli_flags(args: &[String]) -> Result<CliFlags> {
    let mut input = None;
    let mut data = None;
    let mut output = None;
    let mut threads = None;
    let mut pretty = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" => {
                i += 1;
                input = Some(
                    args.get(i)
                        .ok_or_else(|| SurveyError::InvalidSpec("missing --input path".into()))?
                        .clone(),
                );
            }
            "-d" | "--data" => {
                i += 1;
                data = Some(
                    args.get(i)
                        .ok_or_else(|| SurveyError::InvalidSpec("missing --data CSV path".into()))?
                        .clone(),
                );
            }
            "-o" | "--output" => {
                i += 1;
                output = Some(
                    args.get(i)
                        .ok_or_else(|| SurveyError::InvalidSpec("missing --output path".into()))?
                        .clone(),
                );
            }
            "-t" | "--threads" => {
                i += 1;
                let t_str = args
                    .get(i)
                    .ok_or_else(|| SurveyError::InvalidSpec("missing --threads value".into()))?;
                let t: usize = t_str.parse().map_err(|_| {
                    SurveyError::InvalidSpec(format!("invalid --threads '{t_str}'"))
                })?;
                if t == 0 {
                    return Err(SurveyError::InvalidSpec("--threads must be >= 1".into()));
                }
                threads = Some(t);
            }
            "--pretty" => pretty = true,
            other => {
                return Err(SurveyError::InvalidSpec(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }
    Ok(CliFlags {
        input,
        data,
        output,
        threads,
        pretty,
    })
}

fn read_input(path: Option<&str>) -> Result<String> {
    match path {
        None | Some("-") => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| SurveyError::ParseError(format!("failed reading stdin: {e}")))?;
            Ok(buf)
        }
        Some(p) => fs::read_to_string(p)
            .map_err(|e| SurveyError::ParseError(format!("failed reading '{p}': {e}"))),
    }
}

fn write_output(path: Option<&str>, content: &str) -> Result<()> {
    match path {
        None | Some("-") => {
            println!("{content}");
            Ok(())
        }
        Some(p) => fs::write(p, format!("{content}\n"))
            .map_err(|e| SurveyError::ParseError(format!("failed writing '{p}': {e}"))),
    }
}

fn build_x_matrix(ds: &Dataset, x_names: &[String], allow_missing: bool) -> Result<Vec<f64>> {
    let n = ds.n_rows();
    let p = x_names.len();
    let mut cols: Vec<&[f64]> = Vec::with_capacity(p);
    for name in x_names {
        cols.push(if allow_missing {
            ds.nullable_numeric(name)?
        } else {
            ds.numeric(name)?
        });
    }
    let mut mat = Vec::with_capacity(n * p);
    for i in 0..n {
        for c in &cols {
            mat.push(c[i]);
        }
    }
    Ok(mat)
}

fn parse_string_list(val: Option<&JsonValue>, field: &str) -> Result<Vec<String>> {
    let arr = val
        .and_then(|v| v.as_array())
        .ok_or_else(|| SurveyError::InvalidSpec(format!("missing array '{field}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            SurveyError::InvalidSpec(format!("'{field}' entries must be strings"))
        })?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn handle_surveyreg(
    ds: &Dataset,
    design: &SurveyDesign,
    domain: Option<&[bool]>,
    root: &JsonValue,
) -> Result<JsonValue> {
    let model = root
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("SURVEYREG requires 'model' object".into()))?;
    let y_name = model
        .get("y")
        .and_then(|v| v.as_str())
        .ok_or_else(|| SurveyError::InvalidSpec("model requires 'y' column name".into()))?;
    let x_names = parse_string_list(model.get("x"), "model.x")?;
    let add_intercept = model
        .get("intercept")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let n_boot = model
        .get("n_boot")
        .and_then(|v| v.as_f64())
        .map(|v| v.max(2.0).round() as usize)
        .unwrap_or(200);
    let seed = model
        .get("seed")
        .and_then(|v| v.as_f64())
        .map(|v| v as u64)
        .unwrap_or(2026_1231);

    let y = ds.nullable_numeric(y_name)?;
    let x = build_x_matrix(ds, &x_names, true)?;
    let spec = SurveyRegSpec {
        add_intercept,
        feature_names: x_names.clone(),
        n_boot,
        seed,
    };
    let method = match model
        .get("covariance")
        .map_or(Some("design"), JsonValue::as_str)
    {
        Some("design") => Covariance::Design,
        Some("hc0") => Covariance::Hc0,
        Some("hc1") => Covariance::Hc1,
        Some("hc2") => Covariance::Hc2,
        Some("hc3") => Covariance::Hc3,
        Some("crv1") => Covariance::Crv1,
        Some("crv2") => Covariance::Crv2,
        Some("crv3") => Covariance::Crv3,
        Some("hac") => Covariance::Hac(
            model
                .get("lags")
                .and_then(JsonValue::as_f64)
                .filter(|v| *v >= 0. && v.fract() == 0.)
                .ok_or_else(|| SurveyError::InvalidSpec("HAC requires integer lags >= 0".into()))?
                as usize,
        ),
        _ => return Err(SurveyError::InvalidSpec("unknown model.covariance".into())),
    };
    let res = fit_surveyreg_with_covariance(design, y, &x, x_names.len(), domain, &spec, method)?;
    Ok(surveyreg_to_json(&res))
}

fn handle_surveylogistic(
    ds: &Dataset,
    design: &SurveyDesign,
    domain: Option<&[bool]>,
    root: &JsonValue,
) -> Result<JsonValue> {
    let model = root
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("SURVEYLOGISTIC requires 'model' object".into()))?;
    let y_name = model
        .get("y")
        .and_then(|v| v.as_str())
        .ok_or_else(|| SurveyError::InvalidSpec("model requires 'y' column name".into()))?;
    let x_names = parse_string_list(model.get("x"), "model.x")?;
    let add_intercept = model
        .get("intercept")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let family_str = model
        .get("family")
        .and_then(|v| v.as_str())
        .unwrap_or("binary")
        .to_ascii_lowercase();
    let link_str = model
        .get("link")
        .and_then(|v| v.as_str())
        .unwrap_or("logit");
    let descending = model
        .get("descending")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let ref_cat = model
        .get("ref_category")
        .and_then(|v| v.as_f64())
        .map(|v| v.max(0.0).round() as usize)
        .unwrap_or(0);

    let family = match family_str.as_str() {
        "binary" | "binomial" => LogisticFamily::Binary,
        "multinomial" | "glogit" => LogisticFamily::Multinomial {
            ref_category: ref_cat,
        },
        "ordinal" | "cumulative" | "ologit" | "oprobit" => LogisticFamily::Ordinal {
            link: OrdinalLink::parse(link_str)?,
            descending,
        },
        other => {
            return Err(SurveyError::InvalidSpec(format!(
                "unknown logistic family '{other}'"
            )));
        }
    };

    let y_col = ds.numeric(y_name)?;
    let mut y_cat = Vec::with_capacity(y_col.len());
    for (i, &val) in y_col.iter().enumerate() {
        if val < 0.0 || (val - val.round()).abs() > 1e-9 {
            return Err(SurveyError::InvalidValue(format!(
                "logistic outcome y[{i}]={val} must be a non-negative integer"
            )));
        }
        y_cat.push(val.round() as usize);
    }

    let x = build_x_matrix(ds, &x_names, false)?;
    let spec = SurveyLogisticSpec {
        family,
        add_intercept,
        feature_names: x_names.clone(),
        category_names: Vec::new(),
        tol: model.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-10),
        max_iter: model
            .get("max_iter")
            .and_then(|v| v.as_f64())
            .map(|v| v.max(1.0).round() as usize)
            .unwrap_or(100),
        n_boot: model
            .get("n_boot")
            .and_then(|v| v.as_f64())
            .map(|v| v.max(2.0).round() as usize)
            .unwrap_or(200),
        seed: model
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .unwrap_or(2026_1231),
    };
    let res = fit_surveylogistic(design, &y_cat, &x, x_names.len(), domain, &spec)?;
    Ok(surveylogistic_to_json(&res))
}

fn handle_surveyphreg(
    ds: &Dataset,
    design: &SurveyDesign,
    domain: Option<&[bool]>,
    root: &JsonValue,
) -> Result<JsonValue> {
    let model = root
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("SURVEYPHREG requires 'model' object".into()))?;
    let time_name = model
        .get("time")
        .and_then(|v| v.as_str())
        .ok_or_else(|| SurveyError::InvalidSpec("model requires 'time' column name".into()))?;
    let status_name = model
        .get("status")
        .and_then(|v| v.as_str())
        .ok_or_else(|| SurveyError::InvalidSpec("model requires 'status' column name".into()))?;
    let x_names = parse_string_list(model.get("x"), "model.x")?;
    let ties = TieMethod::parse(
        model
            .get("ties")
            .and_then(|v| v.as_str())
            .unwrap_or("efron"),
    )?;
    let cox_strata = if let Some(cs_name) = model.get("cox_strata").and_then(|v| v.as_str()) {
        let (ids, _) = ds.column(cs_name)?.to_group_ids();
        Some(ids)
    } else {
        None
    };

    let time = ds.numeric(time_name)?;
    let status_num = ds.numeric(status_name)?;
    if status_num.iter().any(|&v| v != 0. && v != 1.) {
        return Err(SurveyError::InvalidValue("status must be 0 or 1".into()));
    }
    let status: Vec<bool> = status_num.iter().map(|&v| v > 0.0).collect();
    let x = build_x_matrix(ds, &x_names, false)?;

    let spec = SurveyPhregSpec {
        ties,
        feature_names: x_names.clone(),
        cox_strata,
        tol: model.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-10),
        max_iter: model
            .get("max_iter")
            .and_then(|v| v.as_f64())
            .map(|v| v.max(1.0).round() as usize)
            .unwrap_or(60),
        n_boot: model
            .get("n_boot")
            .and_then(|v| v.as_f64())
            .map(|v| v.max(2.0).round() as usize)
            .unwrap_or(200),
        seed: model
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .unwrap_or(2026_1231),
    };
    let res = fit_surveyphreg(design, time, &status, &x, x_names.len(), domain, &spec)?;
    Ok(surveyphreg_to_json(&res))
}

fn handle_surveyfreq(
    ds: &Dataset,
    design: &SurveyDesign,
    domain: Option<&[bool]>,
    root: &JsonValue,
) -> Result<JsonValue> {
    let model = root
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("SURVEYFREQ requires 'model' object".into()))?;
    let spec = SurveyFreqSpec {
        n_boot: model
            .get("n_boot")
            .and_then(|v| v.as_f64())
            .map(|v| v.max(2.0).round() as usize)
            .unwrap_or(200),
        seed: model
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .unwrap_or(2026_1231),
    };

    if let (Some(r_name), Some(c_name)) = (
        model.get("row").and_then(|v| v.as_str()),
        model.get("col").and_then(|v| v.as_str()),
    ) {
        let row_labels = ds.column(r_name)?.to_string_labels();
        let col_labels = ds.column(c_name)?.to_string_labels();
        let res = surveyfreq_twoway(design, &row_labels, &col_labels, domain, &spec)?;
        Ok(twoway_to_json(&res))
    } else if let Some(var_name) = model
        .get("var")
        .or_else(|| model.get("row"))
        .and_then(|v| v.as_str())
    {
        let labels = ds.column(var_name)?.to_string_labels();
        let null_probs = if let Some(np_arr) = model.get("null_probs").and_then(|v| v.as_array()) {
            let mut out = Vec::with_capacity(np_arr.len());
            for v in np_arr {
                out.push(v.as_f64().ok_or_else(|| {
                    SurveyError::InvalidSpec("null_probs entries must be numbers".into())
                })?);
            }
            Some(out)
        } else {
            None
        };
        let res = surveyfreq_oneway(design, &labels, null_probs.as_deref(), domain, &spec)?;
        Ok(oneway_to_json(&res))
    } else {
        Err(SurveyError::InvalidSpec(
            "SURVEYFREQ requires 'var' (1-way) or 'row' + 'col' (2-way)".into(),
        ))
    }
}

fn handle_calibrate(ds: &Dataset, design: &SurveyDesign, root: &JsonValue) -> Result<JsonValue> {
    let model = root
        .get("model")
        .ok_or_else(|| SurveyError::InvalidSpec("calibrate requires 'model' object".into()))?;
    let method_str = model
        .get("method")
        .and_then(|v| v.as_str())
        .unwrap_or("linear")
        .to_ascii_lowercase();
    let tol = model.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-10);
    let max_iter = model
        .get("max_iter")
        .and_then(|v| v.as_f64())
        .map(|v| v.max(1.0).round() as usize)
        .unwrap_or(200);

    if method_str == "ipf" || method_str == "ipf_rake" {
        let margins_arr = model
            .get("margins")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                SurveyError::InvalidSpec("IPF raking requires 'margins' array".into())
            })?;
        let mut margins = Vec::with_capacity(margins_arr.len());
        for m_val in margins_arr {
            let col_name = m_val
                .get("column")
                .and_then(|v| v.as_str())
                .ok_or_else(|| SurveyError::InvalidSpec("margin requires 'column'".into()))?;
            let targets_obj = m_val
                .get("targets")
                .and_then(|v| v.as_object())
                .ok_or_else(|| SurveyError::InvalidSpec("margin requires 'targets' map".into()))?;
            let labels = ds.column(col_name)?.to_string_labels();
            let mut key_to_idx: BTreeMap<String, usize> = BTreeMap::new();
            let mut targets = Vec::with_capacity(targets_obj.len());
            for (k, v) in targets_obj {
                let idx = key_to_idx.len();
                key_to_idx.insert(k.clone(), idx);
                let t = v.as_f64().ok_or_else(|| {
                    SurveyError::InvalidSpec(format!("margin target for '{k}' must be numeric"))
                })?;
                targets.push(t);
            }
            let mut cats = Vec::with_capacity(labels.len());
            for lbl in &labels {
                let cid = key_to_idx.get(lbl).ok_or_else(|| {
                    SurveyError::InvalidValue(format!(
                        "observed level '{lbl}' in '{col_name}' missing from targets"
                    ))
                })?;
                cats.push(*cid);
            }
            margins.push(RakingMargin {
                categories: cats,
                targets,
            });
        }
        let res = rake_margins(design.weights(), &margins, tol, max_iter)?;
        return Ok(raking_to_json(&res));
    }

    let x_names = parse_string_list(model.get("x"), "model.x")?;
    let totals_arr = model
        .get("totals")
        .and_then(|v| v.as_array())
        .ok_or_else(|| SurveyError::InvalidSpec("GREG calibrate requires 'totals' array".into()))?;
    let mut totals = Vec::with_capacity(totals_arr.len());
    for v in totals_arr {
        totals.push(v.as_f64().ok_or_else(|| {
            SurveyError::InvalidSpec("calibration 'totals' entries must be numeric".into())
        })?);
    }
    let add_intercept = model
        .get("intercept")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let x_raw = build_x_matrix(ds, &x_names, false)?;
    let n = ds.n_rows();
    let p_raw = x_names.len();
    let (x_mat, n_aux) = if add_intercept {
        let mut m = Vec::with_capacity(n * (p_raw + 1));
        for i in 0..n {
            m.push(1.0);
            m.extend_from_slice(&x_raw[i * p_raw..(i + 1) * p_raw]);
        }
        (m, p_raw + 1)
    } else {
        (x_raw, p_raw)
    };

    let cal_method = match method_str.as_str() {
        "linear" | "greg" => CalibrationMethod::Linear,
        "raking" | "rake" | "exp" => CalibrationMethod::Raking,
        "logit" => CalibrationMethod::Logit {
            lower: model.get("lower").and_then(|v| v.as_f64()).unwrap_or(0.2),
            upper: model.get("upper").and_then(|v| v.as_f64()).unwrap_or(5.0),
        },
        other => {
            return Err(SurveyError::InvalidSpec(format!(
                "unknown calibration method '{other}'"
            )));
        }
    };
    let res = calibrate_greg(
        design.weights(),
        &x_mat,
        n,
        n_aux,
        &totals,
        cal_method,
        tol,
        max_iter,
    )?;
    Ok(calibration_to_json(&res))
}

fn handle_replicates(design: &SurveyDesign, root: &JsonValue) -> Result<JsonValue> {
    let model = root.get("model");
    let n_boot = model
        .and_then(|m| m.get("n_boot"))
        .and_then(|v| v.as_f64())
        .map(|v| v.max(2.0).round() as usize)
        .unwrap_or(200);
    let seed = model
        .and_then(|m| m.get("seed"))
        .and_then(|v| v.as_f64())
        .map(|v| v as u64)
        .unwrap_or(2026_1231);
    let rep = design.ensure_replicates(n_boot, seed)?;
    Ok(replicates_to_json(&rep))
}

fn print_help() {
    println!(
        "surveyreg {} - Complex probability-survey estimation suite\n\n\
USAGE:\n  surveyreg <SUBCOMMAND> [OPTIONS]\n\n\
SUBCOMMANDS:\n  \
  surveyreg        Weighted linear regression (PROC SURVEYREG)\n  \
  surveylogistic   Binary, multinomial & ordinal logit/probit/cloglog (PROC SURVEYLOGISTIC)\n  \
  surveyphreg      Design-weighted Cox PH with Efron/Breslow ties (PROC SURVEYPHREG)\n  \
  surveyfreq       1-way & 2-way cross-tabs with Rao-Scott 1st/2nd-order & Wald F (PROC SURVEYFREQ)\n  \
  calibrate        GREG (linear/raking/logit) & IPF marginal raking calibration\n  \
  replicates       Generate BRR, Fay-BRR, JK1, JKn, or Rao-Wu-Yue-Beaumont bootstrap weights\n  \
  run              Dispatch using JSON 'procedure' field\n\n\
OPTIONS:\n  \
  -i, --input <FILE>     JSON spec/data input (defaults to stdin)\n  \
  -d, --data <CSV>       Optional CSV dataset file overriding JSON 'data'\n  \
  -o, --output <FILE>    Output file path (defaults to stdout)\n  \
  -t, --threads <N>      Worker threads for replicate estimation (default: auto)\n      \
  --pretty           Pretty-print JSON output\n  \
  -h, --help             Show help\n  \
  -V, --version          Show version",
        env!("CARGO_PKG_VERSION")
    );
}
