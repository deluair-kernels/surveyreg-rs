//! Columnar dataset representation with zero-dependency JSON and CSV ingestion.

use crate::error::{Result, SurveyError};
use crate::json::JsonValue;
use std::collections::BTreeMap;

/// A column in a [`Dataset`]: numeric (`f64`) or categorical/identifier (`String`).
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    /// Floating-point numeric column.
    Numeric(Vec<f64>),
    /// String / categorical / identifier column.
    Categorical(Vec<String>),
}

impl Column {
    /// Returns the number of observations in this column.
    pub fn len(&self) -> usize {
        match self {
            Self::Numeric(v) => v.len(),
            Self::Categorical(v) => v.len(),
        }
    }

    /// Returns `true` if the column has zero rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Extracts a numeric slice if the column is [`Column::Numeric`].
    pub fn as_numeric(&self) -> Result<&[f64]> {
        match self {
            Self::Numeric(v) => Ok(v.as_slice()),
            Self::Categorical(_) => Err(SurveyError::InvalidValue(
                "expected numeric column, found categorical".into(),
            )),
        }
    }

    /// Converts numeric or categorical values into string labels (for strata/PSU/domain/freq).
    pub fn to_string_labels(&self) -> Vec<String> {
        match self {
            Self::Categorical(v) => v.clone(),
            Self::Numeric(v) => v
                .iter()
                .map(|&x| {
                    if (x - x.round()).abs() <= 1e-12 {
                        format!("{}", x.round() as i64)
                    } else {
                        format!("{x}")
                    }
                })
                .collect(),
        }
    }

    /// Converts numeric or string-encoded integer labels into integer IDs `0..k` preserving order of first appearance.
    pub fn to_group_ids(&self) -> (Vec<usize>, Vec<String>) {
        let labels = self.to_string_labels();
        let mut map: BTreeMap<String, usize> = BTreeMap::new();
        let mut levels = Vec::new();
        let mut ids = Vec::with_capacity(labels.len());
        for lbl in labels {
            let id = if let Some(&existing) = map.get(&lbl) {
                existing
            } else {
                let next = levels.len();
                map.insert(lbl.clone(), next);
                levels.push(lbl);
                next
            };
            ids.push(id);
        }
        (ids, levels)
    }
}

/// Columnar tabular dataset for survey estimation.
#[derive(Debug, Clone, Default)]
pub struct Dataset {
    n_rows: usize,
    columns: BTreeMap<String, Column>,
}

impl Dataset {
    /// Creates an empty dataset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a named column, enforcing uniform row count.
    pub fn insert_column(&mut self, name: impl Into<String>, col: Column) -> Result<()> {
        let name = name.into();
        if self.columns.is_empty() {
            self.n_rows = col.len();
        } else if col.len() != self.n_rows {
            return Err(SurveyError::DimensionMismatch(format!(
                "column '{name}' has {} rows, expected {}",
                col.len(),
                self.n_rows
            )));
        }
        self.columns.insert(name, col);
        Ok(())
    }

    /// Returns the number of rows in the dataset.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Returns a reference to a named column.
    pub fn column(&self, name: &str) -> Result<&Column> {
        let col = self
            .columns
            .get(name)
            .ok_or_else(|| SurveyError::UnknownColumn(name.to_string()))?;
        if match col {
            Column::Numeric(v) => v.iter().any(|x| !x.is_finite()),
            Column::Categorical(v) => v.iter().any(|s| missing(s.trim())),
        } {
            return Err(SurveyError::InvalidValue(format!(
                "missing value in column '{name}'"
            )));
        }
        Ok(col)
    }

    /// Numeric model column retaining missing observations as NaN.
    pub fn nullable_numeric(&self, name: &str) -> Result<&[f64]> {
        self.columns
            .get(name)
            .ok_or_else(|| SurveyError::UnknownColumn(name.to_string()))?
            .as_numeric()
    }

    /// Returns a numeric column slice by name.
    pub fn numeric(&self, name: &str) -> Result<&[f64]> {
        self.column(name)?.as_numeric()
    }

    /// Returns `true` if a column exists.
    pub fn has_column(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Parses a [`Dataset`] from a JSON object mapping column names to arrays.
    ///
    /// Supports either `{ "columns": { ... } }` or `{ "col1": [...], "col2": [...] }`.
    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| SurveyError::ParseError("dataset JSON must be an object".into()))?;
        let cols_obj = if let Some(inner) = obj.get("columns") {
            inner.as_object().ok_or_else(|| {
                SurveyError::ParseError("'data.columns' must be a JSON object".into())
            })?
        } else {
            obj
        };

        let mut ds = Dataset::new();
        for (col_name, col_val) in cols_obj {
            let arr = col_val.as_array().ok_or_else(|| {
                SurveyError::ParseError(format!("column '{col_name}' must be a JSON array"))
            })?;
            if arr.is_empty() {
                ds.insert_column(col_name.clone(), Column::Numeric(Vec::new()))?;
                continue;
            }
            let is_numeric = arr.iter().all(|v| {
                matches!(
                    v,
                    JsonValue::Number(_) | JsonValue::Bool(_) | JsonValue::Null
                )
            });
            if is_numeric {
                let mut vals = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        JsonValue::Null => vals.push(f64::NAN),
                        JsonValue::Number(x) => {
                            if !x.is_finite() {
                                return Err(SurveyError::InvalidValue(format!(
                                    "non-finite value in column '{col_name}'"
                                )));
                            }
                            vals.push(*x);
                        }
                        JsonValue::Bool(b) => vals.push(if *b { 1.0 } else { 0.0 }),
                        _ => {
                            return Err(SurveyError::ParseError(format!(
                                "mixed types in numeric column '{col_name}'"
                            )));
                        }
                    }
                }
                ds.insert_column(col_name.clone(), Column::Numeric(vals))?;
            } else {
                let mut vals = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        JsonValue::String(s) => vals.push(s.clone()),
                        JsonValue::Number(x) => vals.push(format!("{x}")),
                        JsonValue::Bool(b) => vals.push(if *b { "1".into() } else { "0".into() }),
                        JsonValue::Null => vals.push(String::new()),
                        _ => {
                            return Err(SurveyError::ParseError(format!(
                                "nested object/array inside column '{col_name}'"
                            )));
                        }
                    }
                }
                ds.insert_column(col_name.clone(), Column::Categorical(vals))?;
            }
        }
        Ok(ds)
    }

    /// Parses a [`Dataset`] from RFC 4180 CSV text with a header row.
    pub fn from_csv(csv_text: &str) -> Result<Self> {
        let csv_text = csv_text.trim_start_matches('\u{feff}');
        if !csv_text.contains('"') {
            if let Some(ds) = numeric_csv(csv_text) {
                return Ok(ds);
            }
        }
        let mut rows = parse_csv_rows(csv_text)?;
        if rows.is_empty() {
            return Err(SurveyError::ParseError("empty CSV input".into()));
        }
        let header = rows.remove(0);
        if header.is_empty() {
            return Err(SurveyError::ParseError("CSV header is empty".into()));
        }
        let n_cols = header.len();
        let n_rows = rows.len();
        let mut raw_cols: Vec<Vec<String>> = vec![Vec::with_capacity(n_rows); n_cols];
        for (r_idx, row) in rows.into_iter().enumerate() {
            if row.len() != n_cols {
                return Err(SurveyError::ParseError(format!(
                    "CSV row {} has {} fields, expected {n_cols}",
                    r_idx + 2,
                    row.len()
                )));
            }
            for (c_idx, cell) in row.into_iter().enumerate() {
                raw_cols[c_idx].push(cell);
            }
        }

        let mut ds = Dataset::new();
        for (name, raw) in header.into_iter().zip(raw_cols) {
            if name.trim().is_empty() || ds.has_column(&name) {
                return Err(SurveyError::ParseError(format!(
                    "blank or duplicate header '{name}'"
                )));
            }
            let mut parsed_nums = Vec::with_capacity(raw.len());
            let mut all_numeric = !raw.is_empty();
            for s in &raw {
                if missing(s.trim()) {
                    parsed_nums.push(f64::NAN);
                    continue;
                }
                if let Ok(v) = s.trim().parse::<f64>() {
                    if v.is_finite() {
                        parsed_nums.push(v);
                    } else {
                        all_numeric = false;
                        break;
                    }
                } else {
                    all_numeric = false;
                    break;
                }
            }
            if all_numeric {
                ds.insert_column(name, Column::Numeric(parsed_nums))?;
            } else {
                ds.insert_column(name, Column::Categorical(raw))?;
            }
        }
        Ok(ds)
    }
}

fn parse_csv_rows(input: &str) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    let mut current_row = Vec::new();
    let mut current_cell = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current_cell.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current_cell.push(ch);
            }
        } else {
            match ch {
                '"' => {
                    if !current_cell.is_empty() {
                        return Err(SurveyError::ParseError(
                            "unexpected quote inside unquoted CSV field".into(),
                        ));
                    }
                    in_quotes = true;
                }
                ',' => {
                    current_row.push(std::mem::take(&mut current_cell));
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    current_row.push(std::mem::take(&mut current_cell));
                    if !(current_row.len() == 1 && current_row[0].is_empty()) {
                        rows.push(std::mem::take(&mut current_row));
                    } else {
                        current_row.clear();
                    }
                }
                '\n' => {
                    current_row.push(std::mem::take(&mut current_cell));
                    if !(current_row.len() == 1 && current_row[0].is_empty()) {
                        rows.push(std::mem::take(&mut current_row));
                    } else {
                        current_row.clear();
                    }
                }
                other => current_cell.push(other),
            }
        }
    }
    if in_quotes {
        return Err(SurveyError::ParseError("unclosed quote in CSV".into()));
    }
    if !current_cell.is_empty() || !current_row.is_empty() {
        current_row.push(current_cell);
        rows.push(current_row);
    }
    Ok(rows)
}

fn missing(s: &str) -> bool {
    s.is_empty()
        || s == "."
        || ["na", "nan", "null", "n/a"]
            .iter()
            .any(|v| s.eq_ignore_ascii_case(v))
}

// Common unquoted numeric exports can bypass allocating a String per cell.
// Return None to let the full parser diagnose malformed or mixed-type input.
fn numeric_csv(text: &str) -> Option<Dataset> {
    let (header, body) = text.split_once('\n')?;
    let names: Vec<_> = header.trim_end_matches('\r').split(',').collect();
    let n = names.len();
    let parse = |part: &str| {
        let mut cols = vec![Vec::new(); n];
        for line in part.lines().filter(|line| !line.is_empty()) {
            let mut fields = line.split(',');
            for col in &mut cols {
                let cell = fields.next()?.trim();
                let v = match cell.parse::<f64>() {
                    Ok(v) if v.is_finite() => v,
                    _ if missing(cell) => f64::NAN,
                    _ => return None,
                };
                col.push(v);
            }
            if fields.next().is_some() {
                return None;
            }
        }
        Some(cols)
    };
    let mut columns = if body.len() < 512 * 1024 {
        parse(body)?
    } else {
        let mut ranges = vec![0];
        for i in 1..4 {
            let start = body.len() / 4 * i;
            let boundary = body.as_bytes()[start..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(body.len(), |j| start + j + 1);
            ranges.push(boundary);
        }
        ranges.push(body.len());
        std::thread::scope(|scope| {
            let tasks: Vec<_> = ranges
                .windows(2)
                .map(|w| scope.spawn(|| parse(&body[w[0]..w[1]])))
                .collect();
            let mut out = vec![Vec::new(); n];
            for task in tasks {
                for (dest, mut src) in out.iter_mut().zip(task.join().ok()??) {
                    dest.append(&mut src);
                }
            }
            Some(out)
        })?
    };
    let mut ds = Dataset::new();
    for (name, col) in names.into_iter().zip(columns.drain(..)) {
        if name.trim().is_empty() || ds.has_column(name) || col.is_empty() {
            return None;
        }
        ds.insert_column(name, Column::Numeric(col)).ok()?;
    }
    Some(ds)
}
