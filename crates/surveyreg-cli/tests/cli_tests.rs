use std::fs;
use std::process::Command;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_surveyreg")
}

#[test]
fn test_cli_help_and_version() {
    let out = Command::new(bin_path()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("SURVEYREG"));
    assert!(stdout.contains("SURVEYLOGISTIC"));
    assert!(stdout.contains("SURVEYPHREG"));
    assert!(stdout.contains("SURVEYFREQ"));

    let ver = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(ver.status.success());
}

#[test]
fn test_cli_csv_plus_json_spec_and_subcommands() {
    let tmp = std::env::temp_dir().join("surveyreg_cli_test_dir");
    let _ = fs::create_dir_all(&tmp);
    let csv_path = tmp.join("sample.csv");
    let spec_path = tmp.join("spec.json");

    let csv_data = "\
stratum,psu,weight,domain,x1,y,y_bin,time,status,grp_r,grp_c
0,0,10,1,0.5,3.2,0,2.0,1,A,X
0,0,10,1,1.0,4.1,0,3.0,1,A,Y
0,1,12,1,1.5,5.0,1,4.0,0,B,X
0,1,12,1,2.0,6.2,1,5.0,1,B,Y
1,0,15,1,0.8,3.8,0,2.5,1,A,X
1,0,15,1,1.3,4.7,1,3.5,1,B,Y
1,1,11,0,1.7,5.4,1,4.5,0,A,Y
1,1,11,0,2.2,6.6,1,6.0,1,B,X
";
    fs::write(&csv_path, csv_data).unwrap();

    // 1. SURVEYREG with DOMAIN + CSV
    let reg_spec = r#"{
        "design": {"weights": "weight", "strata": "stratum", "psu": "psu", "vce": "taylor"},
        "domain": "domain",
        "model": {"y": "y", "x": ["x1"]}
    }"#;
    fs::write(&spec_path, reg_spec).unwrap();
    let out_reg = Command::new(bin_path())
        .args([
            "surveyreg",
            "--data",
            csv_path.to_str().unwrap(),
            "--input",
            spec_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_reg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_reg.stderr)
    );
    let reg_txt = String::from_utf8_lossy(&out_reg.stdout);
    assert!(reg_txt.contains("\"procedure\":\"SURVEYREG\""));
    assert!(reg_txt.contains("\"n_domain\":6"));
    assert!(reg_txt.contains("\"n_psus\":4"));

    // 2. SURVEYPHREG
    let ph_spec = r#"{
        "design": {"weights": "weight", "strata": "stratum", "psu": "psu"},
        "model": {"time": "time", "status": "status", "x": ["x1"], "ties": "efron"}
    }"#;
    fs::write(&spec_path, ph_spec).unwrap();
    let out_ph = Command::new(bin_path())
        .args([
            "surveyphreg",
            "--data",
            csv_path.to_str().unwrap(),
            "--input",
            spec_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_ph.status.success());
    assert!(String::from_utf8_lossy(&out_ph.stdout).contains("\"procedure\":\"SURVEYPHREG\""));

    // 3. SURVEYFREQ
    let freq_spec = r#"{
        "design": {"weights": "weight", "strata": "stratum", "psu": "psu"},
        "model": {"row": "grp_r", "col": "grp_c"}
    }"#;
    fs::write(&spec_path, freq_spec).unwrap();
    let out_freq = Command::new(bin_path())
        .args([
            "surveyfreq",
            "--data",
            csv_path.to_str().unwrap(),
            "--input",
            spec_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_freq.status.success());
    assert!(String::from_utf8_lossy(&out_freq.stdout).contains("\"rao_scott_2_chi2\""));

    let _ = fs::remove_dir_all(&tmp);
}
