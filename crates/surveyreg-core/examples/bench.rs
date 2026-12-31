use std::{error::Error, fs, time::Instant};
use surveyreg_core::simple::SimpleTaylor;

fn main() -> Result<(), Box<dyn Error>> {
    let raw = fs::read_to_string("nhanes.csv")?;
    let data = surveyreg_core::Dataset::from_csv(&raw)?;
    let keys: Vec<_> = data
        .numeric("h")?
        .iter()
        .zip(data.numeric("psu")?)
        .map(|(&h, &p)| (h as usize, p as usize))
        .collect();
    let w = data.numeric("weight")?;
    let x = data.numeric("age10")?;
    let y = data.numeric("female")?;
    if std::env::args().nth(1).as_deref() == Some("qr") {
        use surveyreg_core::{fit_surveyreg, LonelyPsuPolicy, SurveyDesign};
        let (h, psu) = keys.iter().copied().unzip();
        let design =
            SurveyDesign::new(w.to_vec(), Some(h), Some(psu), None, LonelyPsuPolicy::Fail)?;
        let start = Instant::now();
        let r = fit_surveyreg(&design, y, x, 1, None, &Default::default())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "{ms} {} {} {} {} {} {}",
            r.coefficients[0],
            r.coefficients[1],
            r.std_errors[0],
            r.std_errors[1],
            r.vcov[1],
            r.n_obs
        );
        return Ok(());
    }
    let mut model = SimpleTaylor::new(&keys, w, x, y)?;
    let start = Instant::now();
    let result = model.fit()?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let [a, b] = result.beta;
    let [v, c, u] = result.covariance;
    println!("{ms} {a} {b} {} {} {c} {}", v.sqrt(), u.sqrt(), w.len());
    Ok(())
}
