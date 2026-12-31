use surveyreg_core::{
    build_hadamard, calibrate_design, calibrate_greg, fit_surveylogistic, fit_surveyphreg,
    fit_surveyreg, rake_margins, surveyfreq_oneway, surveyfreq_twoway, CalibrationMethod, Dataset,
    FpcSpec, LogisticFamily, LonelyPsuPolicy, OrdinalLink, RakingMargin, SurveyDesign, SurveyError,
    SurveyFreqSpec, SurveyLogisticSpec, SurveyPhregSpec, SurveyRegSpec, TieMethod, VceMethod,
};

struct StratifiedFixture {
    w: Vec<f64>,
    strata: Vec<usize>,
    psu: Vec<usize>,
    x: Vec<f64>,
    y: Vec<f64>,
    domain: Vec<bool>,
}

fn build_stratified_design_data() -> StratifiedFixture {
    // 4 strata, 2 PSUs per stratum (8 PSUs total), 4 obs per PSU => 32 obs
    // Note: Stratum 3 (PSUs 6, 7) has NO in-domain observations!
    let mut weights = Vec::new();
    let mut strata = Vec::new();
    let mut psu = Vec::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut domain = Vec::new();

    for h in 0..4usize {
        for j in 0..2usize {
            let pid = h * 2 + j;
            for k in 0..4usize {
                let idx = (pid * 4 + k) as f64;
                let w = 10.0 + (h as f64) * 2.5 + (j as f64) * 1.2 + (k as f64) * 0.3;
                let xv = 0.5 + 0.3 * (k as f64) + 0.2 * (j as f64) - 0.1 * (h as f64);
                let yv = 2.0 + 1.8 * xv + 0.4 * ((idx * 1.7).sin()) + 0.3 * (j as f64);
                weights.push(w);
                strata.push(h);
                psu.push(pid);
                x.push(xv);
                y.push(yv);
                // Put stratum 3 (h == 3) and half of stratum 2 PSU 1 outside domain
                let in_dom = h < 3 && !(h == 2 && j == 1 && k >= 2);
                domain.push(in_dom);
            }
        }
    }
    StratifiedFixture {
        w: weights,
        strata,
        psu,
        x,
        y,
        domain,
    }
}

#[test]
fn test_taylor_and_fpc_and_multistage() {
    let StratifiedFixture {
        w,
        strata,
        psu,
        x,
        y,
        domain: _dom,
    } = build_stratified_design_data();
    let n = w.len();
    let fpc_pop = vec![40.0; n]; // N_h = 40 PSUs per stratum, n_h = 2 => f_h = 0.05

    let d_nofpc = SurveyDesign::new(
        w.clone(),
        Some(strata.clone()),
        Some(psu.clone()),
        None,
        LonelyPsuPolicy::Fail,
    )
    .unwrap();
    let d_fpc = SurveyDesign::new(
        w.clone(),
        Some(strata.clone()),
        Some(psu.clone()),
        Some(FpcSpec::PopulationSize(fpc_pop)),
        LonelyPsuPolicy::Fail,
    )
    .unwrap();

    let spec = SurveyRegSpec::default();
    let r_nofpc = fit_surveyreg(&d_nofpc, &y, &x, 1, None, &spec).unwrap();
    let r_fpc = fit_surveyreg(&d_fpc, &y, &x, 1, None, &spec).unwrap();

    // Coefficients are identical; SEs shrink by sqrt(1 - 0.05)
    assert!((r_nofpc.coefficients[0] - r_fpc.coefficients[0]).abs() < 1e-12);
    assert!((r_nofpc.coefficients[1] - r_fpc.coefficients[1]).abs() < 1e-12);
    let expected_ratio = (1.0_f64 - 0.05).sqrt();
    assert!(((r_fpc.std_errors[1] / r_nofpc.std_errors[1]) - expected_ratio).abs() < 1e-12);
    assert_eq!(r_nofpc.df, 4); // 8 PSUs - 4 strata

    // 2-stage variance adds positive Stage-2 contribution when f1 > 0
    let ssu: Vec<usize> = (0..n).map(|i| i / 2).collect();
    let s2_fpc = vec![0.2; n];
    let d_2stage = d_fpc.with_stage2(ssu, Some(s2_fpc)).unwrap();
    let r_2stage = fit_surveyreg(&d_2stage, &y, &x, 1, None, &spec).unwrap();
    assert!(r_2stage.std_errors[1] >= r_fpc.std_errors[1] - 1e-12);
}

#[test]
fn test_domain_retains_zeroed_psus_vs_naive_subset() {
    let StratifiedFixture {
        w,
        strata,
        psu,
        x,
        y,
        domain,
    } = build_stratified_design_data();
    let design = SurveyDesign::new(
        w.clone(),
        Some(strata.clone()),
        Some(psu.clone()),
        None,
        LonelyPsuPolicy::Fail,
    )
    .unwrap();

    let spec = SurveyRegSpec::default();
    let res_dom = fit_surveyreg(&design, &y, &x, 1, Some(&domain), &spec).unwrap();

    // Unconditional DOMAIN strictly retains all 4 strata and 8 PSUs (df = 4)
    assert_eq!(res_dom.n_strata, 4);
    assert_eq!(res_dom.n_psus, 8);
    assert_eq!(res_dom.df, 4);

    // Naive subsetting drops Stratum 3 completely (3 strata, 6 PSUs, df = 3)
    let mut sub_w = Vec::new();
    let mut sub_s = Vec::new();
    let mut sub_p = Vec::new();
    let mut sub_x = Vec::new();
    let mut sub_y = Vec::new();
    for i in 0..w.len() {
        if domain[i] {
            sub_w.push(w[i]);
            sub_s.push(strata[i]);
            sub_p.push(psu[i]);
            sub_x.push(x[i]);
            sub_y.push(y[i]);
        }
    }
    let sub_design =
        SurveyDesign::new(sub_w, Some(sub_s), Some(sub_p), None, LonelyPsuPolicy::Fail).unwrap();
    let res_sub = fit_surveyreg(&sub_design, &sub_y, &sub_x, 1, None, &spec).unwrap();
    assert_eq!(res_sub.df, 3);
    // Point estimates match, DF differs (and when zeroed PSUs are inside a retained stratum, SE also differs!)
    assert!((res_dom.coefficients[0] - res_sub.coefficients[0]).abs() < 1e-12);
    assert!((res_dom.coefficients[1] - res_sub.coefficients[1]).abs() < 1e-12);

    // Now drop an entire PSU INSIDE stratum 1 (PSU 3 out of domain while PSU 2 stays in domain!)
    let mut domain_partial_stratum = domain.clone();
    for i in 0..psu.len() {
        if psu[i] == 3 {
            domain_partial_stratum[i] = false;
        }
    }
    let res_dom2 = fit_surveyreg(&design, &y, &x, 1, Some(&domain_partial_stratum), &spec).unwrap();
    assert_eq!(res_dom2.df, 4);
    assert_eq!(res_dom2.n_psus, 8);
    // Because PSU 3 is retained with zero score in Stratum 1, Stratum 1 still contributes
    // (z_{1,0} - z_bar)^2 + (0 - z_bar)^2 != 0, whereas naive subsetting sees a lonely PSU!
    let mut sub2_w = Vec::new();
    let mut sub2_s = Vec::new();
    let mut sub2_p = Vec::new();
    let mut sub2_x = Vec::new();
    let mut sub2_y = Vec::new();
    for i in 0..w.len() {
        if domain_partial_stratum[i] {
            sub2_w.push(w[i]);
            sub2_s.push(strata[i]);
            sub2_p.push(psu[i]);
            sub2_x.push(x[i]);
            sub2_y.push(y[i]);
        }
    }
    let sub2_design = SurveyDesign::new(
        sub2_w,
        Some(sub2_s),
        Some(sub2_p),
        None,
        LonelyPsuPolicy::Certainty,
    )
    .unwrap();
    let res_sub2 = fit_surveyreg(&sub2_design, &sub2_y, &sub2_x, 1, None, &spec).unwrap();
    assert!((res_dom2.std_errors[0] - res_sub2.std_errors[0]).abs() > 1e-4);
}

#[test]
fn test_replicates_brr_fay_jk_bootstrap_and_threads() {
    // 4 strata x 2 PSUs, intercept-only (mean of y) => Taylor, BRR, Fay(0.3), and JKn
    // must give identical SEs for a linear total/mean when weights are constant within PSU!
    let mut w = Vec::new();
    let mut strata = Vec::new();
    let mut psu = Vec::new();
    let mut y = Vec::new();
    for h in 0..4usize {
        for j in 0..2usize {
            let pid = h * 2 + j;
            for k in 0..3usize {
                w.push(10.0); // uniform weights so linear mean variance is exact across BRR/JKn/Taylor
                strata.push(h);
                psu.push(pid);
                y.push(5.0 + (h as f64) * 1.3 + (j as f64) * 2.1 + (k as f64) * 0.2);
            }
        }
    }
    let x: Vec<f64> = Vec::new();
    let spec = SurveyRegSpec {
        add_intercept: true,
        ..Default::default()
    };

    let d_taylor = SurveyDesign::new(
        w.clone(),
        Some(strata.clone()),
        Some(psu.clone()),
        None,
        LonelyPsuPolicy::Fail,
    )
    .unwrap();
    let r_taylor = fit_surveyreg(&d_taylor, &y, &x, 0, None, &spec).unwrap();

    // BRR (rho = 0) and Fay's BRR (rho = 0.3) with Hadamard matrix
    let h_mat = build_hadamard(5).unwrap();
    assert_eq!(h_mat.len(), 8);

    let d_brr = d_taylor.clone().with_vce(VceMethod::Brr, None).unwrap();
    let r_brr = fit_surveyreg(&d_brr, &y, &x, 0, None, &spec).unwrap();
    assert!((r_brr.std_errors[0] - r_taylor.std_errors[0]).abs() < 1e-11);

    let d_fay = d_taylor
        .clone()
        .with_vce(VceMethod::FayBrr { rho: 0.3 }, None)
        .unwrap();
    let r_fay = fit_surveyreg(&d_fay, &y, &x, 0, None, &spec).unwrap();
    assert!((r_fay.std_errors[0] - r_taylor.std_errors[0]).abs() < 1e-11);

    // JKn stratified jackknife matches Taylor for linear mean
    let d_jkn = d_taylor
        .clone()
        .with_vce(VceMethod::JackknifeN, None)
        .unwrap();
    let r_jkn = fit_surveyreg(&d_jkn, &y, &x, 0, None, &spec).unwrap();
    assert!((r_jkn.std_errors[0] - r_taylor.std_errors[0]).abs() < 1e-11);

    // Parallel threads=1 vs threads=4 match bit-for-bit on BootstrapRaoWu
    let d_boot_1 = d_taylor
        .clone()
        .with_vce(VceMethod::BootstrapRaoWu, None)
        .unwrap()
        .with_threads(Some(1));
    let d_boot_4 = d_taylor
        .clone()
        .with_vce(VceMethod::BootstrapRaoWu, None)
        .unwrap()
        .with_threads(Some(4));
    let boot_reps = d_boot_1.ensure_replicates(50, 42).unwrap();
    for col in &boot_reps.weights {
        assert!(col.iter().all(|&val| val >= 0.0 && val.is_finite()));
    }
    let r_boot_1 = fit_surveyreg(&d_boot_1, &y, &x, 0, None, &spec).unwrap();
    let r_boot_4 = fit_surveyreg(&d_boot_4, &y, &x, 0, None, &spec).unwrap();
    assert!((r_boot_1.std_errors[0] - r_boot_4.std_errors[0]).abs() < 1e-14);
}

#[test]
fn test_surveylogistic_binary_multinomial_and_ordinal() {
    let n = 120usize;
    let mut w = Vec::with_capacity(n);
    let mut strata = Vec::with_capacity(n);
    let mut psu = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n * 2);
    let mut y_bin = Vec::with_capacity(n);
    let mut y_ord = Vec::with_capacity(n);

    for i in 0..n {
        strata.push(i / 20);
        psu.push(i / 5);
        w.push(1.0 + 0.5 * ((i % 4) as f64));
        let x1 = ((i as f64) - 60.0) / 30.0;
        let x2 = if i % 3 == 0 { 1.0 } else { 0.0 };
        x.push(x1);
        x.push(x2);
        let score = 0.8 * x1 + 0.7 * x2 + 0.2 * ((i as f64 * 1.1).sin());
        y_bin.push(usize::from(score > 0.1));
        y_ord.push(if score < -0.4 {
            0
        } else if score < 0.5 {
            1
        } else {
            2
        });
    }
    let design =
        SurveyDesign::new(w, Some(strata), Some(psu), None, LonelyPsuPolicy::Fail).unwrap();

    // Binary
    let res_bin =
        fit_surveylogistic(&design, &y_bin, &x, 2, None, &SurveyLogisticSpec::default()).unwrap();
    assert!(res_bin.converged);
    assert!(res_bin.coefficients[1] > 0.5);
    assert!(res_bin.odds_ratios[1] > 1.5);

    // Multinomial (3 categories, ref = 0)
    let res_multi = fit_surveylogistic(
        &design,
        &y_ord,
        &x,
        2,
        None,
        &SurveyLogisticSpec {
            family: LogisticFamily::Multinomial { ref_category: 0 },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res_multi.converged);
    assert_eq!(res_multi.coefficients.len(), 6); // 2 non-ref classes * 3 params

    // Ordinal Logit, Probit, CLogLog
    for link in [
        OrdinalLink::Logit,
        OrdinalLink::Probit,
        OrdinalLink::CLogLog,
    ] {
        let res_ord = fit_surveylogistic(
            &design,
            &y_ord,
            &x,
            2,
            None,
            &SurveyLogisticSpec {
                family: LogisticFamily::Ordinal {
                    link,
                    descending: true,
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_ord.converged);
        assert_eq!(res_ord.coefficients.len(), 4); // 2 thresholds + 2 slopes
        assert!(res_ord.coefficients[0] < res_ord.coefficients[1]);
        assert!(res_ord.coefficients[2] > 0.5);
    }
}

#[test]
fn test_surveyphreg_breslow_efron_and_domain() {
    let time = vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let status = vec![
        true, true, true, false, true, true, false, true, true, false, true, false,
    ];
    let x = vec![
        0.5, 1.0, 1.2, 0.0, -0.3, 1.0, 0.7, 1.0, 1.5, 0.0, -1.1, 1.0, 0.2, 0.0, 0.9, 0.0, -0.4,
        1.0, 1.1, 1.0, 0.6, 0.0, -0.8, 0.0,
    ];
    let w = vec![1.5, 2.0, 0.8, 1.2, 3.0, 1.1, 0.9, 2.2, 1.4, 1.7, 2.5, 1.3];
    let strata = vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let psu = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
    let domain = vec![
        true, true, true, true, true, true, true, true, false, false, false, false,
    ];

    let design =
        SurveyDesign::new(w, Some(strata), Some(psu), None, LonelyPsuPolicy::Fail).unwrap();
    for ties in [TieMethod::Efron, TieMethod::Breslow] {
        let res = fit_surveyphreg(
            &design,
            &time,
            &status,
            &x,
            2,
            Some(&domain),
            &SurveyPhregSpec {
                ties,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.converged);
        assert_eq!(res.n_domain, 8);
        assert_eq!(res.n_strata, 3);
        assert_eq!(res.n_psus, 6);
        assert_eq!(res.df, 3); // retained zeroed PSUs in stratum 2!
        assert!(res
            .hazard_ratios
            .iter()
            .all(|&hr| hr > 0.0 && hr.is_finite()));
    }
}

#[test]
fn test_surveyfreq_oneway_and_twoway_rao_scott() {
    let mut w = Vec::new();
    let mut strata = Vec::new();
    let mut psu = Vec::new();
    let mut row_lbl = Vec::new();
    let mut col_lbl = Vec::new();

    for i in 0..80usize {
        strata.push(i / 20);
        psu.push(i / 4);
        w.push(1.0 + (i % 5) as f64 * 0.4);
        row_lbl.push(format!("R{}", i % 3));
        col_lbl.push(format!("C{}", (i + (i / 10)) % 2));
    }
    let design =
        SurveyDesign::new(w, Some(strata), Some(psu), None, LonelyPsuPolicy::Fail).unwrap();
    let spec = SurveyFreqSpec::default();

    let one = surveyfreq_oneway(&design, &row_lbl, None, None, &spec).unwrap();
    let sum_p: f64 = one.cells.iter().map(|c| c.proportion).sum();
    assert!((sum_p - 1.0).abs() < 1e-12);

    let two = surveyfreq_twoway(&design, &row_lbl, &col_lbl, None, &spec).unwrap();
    assert_eq!(two.cells.len(), 6);
    assert_eq!(two.tests.df_nominal, 2);
    assert!(two.tests.mean_deff > 0.0);
    assert!(two.tests.rao_scott_1_chi2 > 0.0);
    assert!(two.tests.rao_scott_2_chi2 > 0.0);
    assert!(two.tests.rao_scott_f > 0.0);
    assert!(two.tests.wald_f_adj > 0.0);
}

#[test]
fn test_calibration_greg_logit_ipf_and_design() {
    let n = 40usize;
    let d_w: Vec<f64> = (0..n).map(|i| 10.0 + (i % 4) as f64).collect();
    let strata: Vec<usize> = (0..n).map(|i| i / 10).collect();
    let psu: Vec<usize> = (0..n).map(|i| i / 5).collect();
    let mut x_aux = Vec::with_capacity(n * 2);
    for i in 0..n {
        x_aux.push(1.0);
        x_aux.push((i % 5) as f64 + 1.0);
    }
    let totals = vec![500.0, 1550.0];

    for method in [
        CalibrationMethod::Linear,
        CalibrationMethod::Raking,
        CalibrationMethod::Logit {
            lower: 0.4,
            upper: 2.5,
        },
    ] {
        let cal = calibrate_greg(&d_w, &x_aux, n, 2, &totals, method, 1e-11, 100).unwrap();
        assert!(cal.converged);
        assert!(cal.max_residual < 1e-8);
        if let CalibrationMethod::Logit { lower, upper } = method {
            assert!(cal.g_weights.iter().all(|&g| g > lower && g < upper));
        }
    }

    // IPF Raking (genuinely crossed 2 x 3 margins summing to 500.0)
    let m1 = RakingMargin {
        categories: (0..n).map(|i| i % 2).collect(),
        targets: vec![240.0, 260.0],
    };
    let m2 = RakingMargin {
        categories: (0..n).map(|i| (i / 2) % 3).collect(),
        targets: vec![160.0, 170.0, 170.0],
    };
    let raked = rake_margins(&d_w, &[m1, m2], 1e-11, 200).unwrap();
    assert!(raked.converged);
    assert!(raked.max_rel_error < 1e-10);

    // Calibrate full design + JKn replicates
    let design = SurveyDesign::new(d_w, Some(strata), Some(psu), None, LonelyPsuPolicy::Fail)
        .unwrap()
        .with_vce(VceMethod::JackknifeN, None)
        .unwrap();
    let rep_init = design.ensure_replicates(10, 1).unwrap();
    let design_rep = design
        .with_vce(VceMethod::JackknifeN, Some(rep_init))
        .unwrap();
    let (cal_design, _) = calibrate_design(
        &design_rep,
        &x_aux,
        2,
        &totals,
        CalibrationMethod::Raking,
        1e-10,
        100,
    )
    .unwrap();
    let cal_w_sum: f64 = cal_design.weights().iter().sum();
    assert!((cal_w_sum - 500.0).abs() < 1e-7);
    for rcol in &cal_design.replicate_weights().unwrap().weights {
        let rsum: f64 = rcol.iter().sum();
        assert!((rsum - 500.0).abs() < 1e-7);
    }
}

#[test]
fn test_error_guards_no_panic() {
    // Lonely PSU with Fail policy returns Err
    let err = SurveyDesign::new(
        vec![1.0, 1.0, 1.0],
        Some(vec![0, 0, 1]),
        Some(vec![0, 1, 2]),
        None,
        LonelyPsuPolicy::Fail,
    );
    assert!(matches!(err, Err(SurveyError::InvalidDesign(_))));

    // CSV parsing guard
    let bad_csv = Dataset::from_csv("a,b\n1,2\n3");
    assert!(bad_csv.is_err());
}
