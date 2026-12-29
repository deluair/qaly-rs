//! Zero-dependency CSV and JSON I/O utilities for `qaly-core` and `qaly-cli`.
//!
//! Provides RFC-4180 compliant streaming and in-memory CSV parsing (`f64`/`i64`/string columns),
//! structured JSON serialization helpers, and typed readers for real empirical CDC USALEEP and
//! CDC PLACES CSV datasets.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::aldvmm::AldvmmFit;
use crate::eq5d::Eq5dSummary;
use crate::error::{QalyError, QalyResult};
use crate::gbd::{
    AbridgedLifeTable, CdcPlacesRecord, DalyReport, MonteCarloDalyReport, UncertaintySummary,
    UsaleepTractRecord,
};

/// In-memory parsed CSV table with header names and row-major string fields.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column header names from row 1.
    pub headers: Vec<String>,
    /// Data rows (each guaranteed to have length equal to `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Returns the 0-based column index matching `name`, or an error if absent.
    pub fn column_index(&self, name: &str) -> QalyResult<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| QalyError::ParseError {
                line: 1,
                detail: format!("required CSV column `{name}` not found"),
            })
    }

    /// Returns the raw trimmed string cell at `(row_idx, col_idx)`.
    pub fn get_str(&self, row_idx: usize, col_idx: usize) -> QalyResult<&str> {
        let row = self.rows.get(row_idx).ok_or(QalyError::DimensionMismatch {
            context: "CsvTable::get_str",
            expected: format!("row_idx < {}", self.rows.len()),
            actual: row_idx.to_string(),
        })?;
        let raw = row.get(col_idx).ok_or(QalyError::DimensionMismatch {
            context: "CsvTable::get_str",
            expected: format!("col_idx < {}", row.len()),
            actual: col_idx.to_string(),
        })?;
        Ok(raw.trim())
    }

    /// Parses a finite `f64` from cell `(row_idx, col_idx)`.
    pub fn parse_f64(&self, row_idx: usize, col_idx: usize) -> QalyResult<f64> {
        let trimmed = self.get_str(row_idx, col_idx)?;
        let val = trimmed.parse::<f64>().map_err(|_| QalyError::ParseError {
            line: row_idx + 2,
            detail: format!("could not parse `{trimmed}` as f64 in column {col_idx}"),
        })?;
        if !val.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "CsvTable::parse_f64",
            });
        }
        Ok(val)
    }

    /// Parses an `i64` from cell `(row_idx, col_idx)`.
    pub fn parse_i64(&self, row_idx: usize, col_idx: usize) -> QalyResult<i64> {
        let trimmed = self.get_str(row_idx, col_idx)?;
        trimmed.parse::<i64>().map_err(|_| QalyError::ParseError {
            line: row_idx + 2,
            detail: format!("could not parse `{trimmed}` as i64 in column {col_idx}"),
        })
    }
}

/// Fast streaming CSV reader backed by `BufReader<File>` (zero external crates).
pub struct CsvStreamReader {
    reader: BufReader<File>,
    headers: Vec<String>,
    line_buf: String,
    line_number: usize,
}

impl CsvStreamReader {
    /// Opens a UTF-8 CSV file and parses its header line.
    pub fn open(path: &Path) -> QalyResult<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut line_buf = String::new();
        let mut line_number = 0;

        loop {
            line_buf.clear();
            let bytes = reader.read_line(&mut line_buf)?;
            if bytes == 0 {
                return Err(QalyError::EmptyInput {
                    context: "CsvStreamReader::open",
                });
            }
            line_number += 1;
            let trimmed = line_buf.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            // Strip optional UTF-8 BOM from first header cell.
            let clean = trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed);
            let headers = split_csv_line(clean, line_number)?;
            return Ok(Self {
                reader,
                headers,
                line_buf,
                line_number,
            });
        }
    }

    /// Returns the parsed column header slice.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Looks up a column index by exact header name.
    pub fn column_index(&self, name: &str) -> QalyResult<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| QalyError::ParseError {
                line: 1,
                detail: format!("required CSV column `{name}` not found"),
            })
    }

    /// Reads and parses the next non-empty CSV data row into a reusable field buffer,
    /// returning `Ok(Some(line_number))` or `Ok(None)` at EOF (zero per-row `Vec` allocations).
    pub fn read_row_into(&mut self, fields: &mut Vec<String>) -> QalyResult<Option<usize>> {
        loop {
            self.line_buf.clear();
            let bytes = self.reader.read_line(&mut self.line_buf)?;
            if bytes == 0 {
                return Ok(None);
            }
            self.line_number += 1;
            let trimmed = self.line_buf.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            split_csv_line_into(trimmed, self.line_number, fields)?;
            if fields.len() != self.headers.len() {
                return Err(QalyError::ParseError {
                    line: self.line_number,
                    detail: format!(
                        "expected {} columns from header, found {}",
                        self.headers.len(),
                        fields.len()
                    ),
                });
            }
            return Ok(Some(self.line_number));
        }
    }

    /// Reads and parses the next non-empty CSV data row, returning `Ok(None)` at EOF.
    pub fn next_row(&mut self) -> QalyResult<Option<(usize, Vec<String>)>> {
        let mut fields = Vec::with_capacity(self.headers.len());
        match self.read_row_into(&mut fields)? {
            Some(line_no) => Ok(Some((line_no, fields))),
            None => Ok(None),
        }
    }
}

/// Splits an RFC-4180 CSV line into a reusable `Vec<String>`, reusing existing `String`
/// allocations and taking a fast byte-split path when no quotes are present.
fn split_csv_line_into(line: &str, line_number: usize, out: &mut Vec<String>) -> QalyResult<()> {
    let bytes = line.as_bytes();
    if !bytes.contains(&b'"') && !bytes.contains(&b'\r') {
        let mut count = 0;
        for part in line.split(',') {
            if count < out.len() {
                out[count].clear();
                out[count].push_str(part);
            } else {
                out.push(part.to_string());
            }
            count += 1;
        }
        out.truncate(count);
        return Ok(());
    }

    let mut count = 0;
    let push_slot = |slot_idx: usize, buf: &mut String, vec_out: &mut Vec<String>| {
        if slot_idx < vec_out.len() {
            vec_out[slot_idx].clear();
            vec_out[slot_idx].push_str(buf);
            buf.clear();
        } else {
            vec_out.push(std::mem::take(buf));
        }
    };

    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                '"' => in_quotes = true,
                ',' => {
                    push_slot(count, &mut current, out);
                    count += 1;
                }
                '\r' => {}
                other => current.push(other),
            }
        }
    }

    if in_quotes {
        return Err(QalyError::ParseError {
            line: line_number,
            detail: "unterminated quoted CSV field".to_string(),
        });
    }
    push_slot(count, &mut current, out);
    count += 1;
    out.truncate(count);
    Ok(())
}

/// Splits a single RFC-4180 CSV line into fields (supporting quoted commas and escaped `""`).
pub fn split_csv_line(line: &str, line_number: usize) -> QalyResult<Vec<String>> {
    let mut fields = Vec::new();
    split_csv_line_into(line, line_number, &mut fields)?;
    Ok(fields)
}

/// Reads a UTF-8 CSV file with a header row into an in-memory [`CsvTable`].
pub fn read_csv_file(path: &Path) -> QalyResult<CsvTable> {
    let mut stream = CsvStreamReader::open(path)?;
    let headers = stream.headers().to_vec();
    let mut rows = Vec::new();
    while let Some((_line_no, row)) = stream.next_row()? {
        rows.push(row);
    }
    Ok(CsvTable { headers, rows })
}

fn parse_finite_f64_field(raw: &str, line_no: usize, col_name: &str) -> QalyResult<f64> {
    let trimmed = raw.trim();
    let val = trimmed.parse::<f64>().map_err(|_| QalyError::ParseError {
        line: line_no,
        detail: format!("could not parse `{trimmed}` as f64 in column `{col_name}`"),
    })?;
    if !val.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "parse_finite_f64_field",
        });
    }
    Ok(val)
}

/// Reads real empirical CDC / NCHS USALEEP census-tract life expectancy records from CSV
/// via streaming buffered I/O.
pub fn read_usaleep_csv(path: &Path) -> QalyResult<Vec<UsaleepTractRecord>> {
    let mut stream = CsvStreamReader::open(path)?;
    let idx_tract = stream.column_index("tract_fips_10")?;
    let idx_state = stream.column_index("state_fips")?;
    let idx_county = stream.column_index("county_fips_10")?;
    let idx_le = stream.column_index("le_birth_yr")?;
    let idx_se = stream.column_index("se_le_birth_yr")?;
    let idx_flag = stream.column_index("abridged_lt_flag")?;

    let mut records = Vec::new();
    let mut row = Vec::with_capacity(stream.headers().len());
    while let Some(line_no) = stream.read_row_into(&mut row)? {
        let le_birth_yr = parse_finite_f64_field(&row[idx_le], line_no, "le_birth_yr")?;
        let se_le_birth_yr = parse_finite_f64_field(&row[idx_se], line_no, "se_le_birth_yr")?;
        let flag_raw = row[idx_flag].trim();
        let abridged_lt_flag = flag_raw.parse::<u8>().map_err(|_| QalyError::ParseError {
            line: line_no,
            detail: format!("could not parse `{flag_raw}` as u8 in column `abridged_lt_flag`"),
        })?;
        records.push(UsaleepTractRecord {
            tract_fips_10: row[idx_tract].trim().to_string(),
            state_fips: row[idx_state].trim().to_string(),
            county_fips_10: row[idx_county].trim().to_string(),
            le_birth_yr,
            se_le_birth_yr,
            abridged_lt_flag,
        });
    }
    if records.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "read_usaleep_csv",
        });
    }
    Ok(records)
}

/// Reads real empirical CDC PLACES / ACS small-area prevalence and MOE records from CSV
/// via streaming buffered I/O.
///
/// Suppressed census-tract rows where `data_value`, `moe`, or `total_population` is empty
/// are skipped cleanly; malformed non-empty numeric cells return [`QalyError::ParseError`].
pub fn read_cdc_places_csv(path: &Path) -> QalyResult<Vec<CdcPlacesRecord>> {
    let mut stream = CsvStreamReader::open(path)?;
    let idx_state = stream.column_index("state_abbr")?;
    let idx_county = stream.column_index("county_fips")?;
    let idx_tract = stream.column_index("tract_fips")?;
    let idx_measure = stream.column_index("measure_id")?;
    let idx_val = stream.column_index("data_value")?;
    let idx_moe = stream.column_index("moe")?;
    let idx_pop = stream.column_index("total_population")?;

    let mut records = Vec::new();
    let mut row = Vec::with_capacity(stream.headers().len());
    while let Some(line_no) = stream.read_row_into(&mut row)? {
        let dv_s = row[idx_val].trim();
        let moe_s = row[idx_moe].trim();
        let pop_s = row[idx_pop].trim();
        if dv_s.is_empty() || moe_s.is_empty() || pop_s.is_empty() {
            continue;
        }
        let data_value = parse_finite_f64_field(dv_s, line_no, "data_value")?;
        let moe = parse_finite_f64_field(moe_s, line_no, "moe")?;
        let total_population = parse_finite_f64_field(pop_s, line_no, "total_population")?;

        records.push(CdcPlacesRecord {
            state_abbr: row[idx_state].trim().to_string(),
            county_fips: row[idx_county].trim().to_string(),
            tract_fips: row[idx_tract].trim().to_string(),
            measure_id: row[idx_measure].trim().to_string(),
            data_value,
            moe,
            total_population,
        });
    }
    if records.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "read_cdc_places_csv",
        });
    }
    Ok(records)
}

/// Escapes a string slice as a valid JSON string literal (including surrounding quotes).
pub fn json_escape_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats an `f64` as a full-precision IEEE-754 JSON number token, emitting `"null"` if non-finite.
pub fn json_format_f64(value: f64) -> String {
    if !value.is_finite() {
        return "null".to_string();
    }
    if value == 0.0 {
        return "0.0".to_string();
    }
    let abs = value.abs();
    if !(1e-6..1e15).contains(&abs) {
        format!("{value:.16e}")
    } else {
        format!("{value}")
    }
}

/// Formats a slice of `f64` values as a JSON array.
pub fn json_format_f64_array(values: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_format_f64(v));
    }
    out.push(']');
    out
}

/// Serializes an [`Eq5dSummary`] to a clean JSON string.
pub fn eq5d_summary_to_json(summary: &Eq5dSummary) -> String {
    format!(
        "{{\"count\":{},\"mean\":{},\"sd\":{},\"min\":{},\"q25\":{},\"median\":{},\"q75\":{},\"max\":{},\"prop_full_health\":{},\"prop_worse_than_dead\":{}}}",
        summary.count,
        json_format_f64(summary.mean),
        json_format_f64(summary.sd),
        json_format_f64(summary.min),
        json_format_f64(summary.q25),
        json_format_f64(summary.median),
        json_format_f64(summary.q75),
        json_format_f64(summary.max),
        json_format_f64(summary.prop_full_health),
        json_format_f64(summary.prop_worse_than_dead),
    )
}

/// Serializes an [`AldvmmFit`] (parameters, diagnostics, and sandwich inference) to JSON.
pub fn aldvmm_fit_to_json(fit: &AldvmmFit) -> String {
    let theta = fit.params.pack();
    let sigmas = fit.params.sigmas();
    let d = &fit.diagnostics;
    let inf = &fit.inference;
    format!(
        "{{\"n_obs\":{},\"n_components\":{},\"n_params\":{},\"converged\":{},\"em_iterations\":{},\"bfgs_iterations\":{},\"grad_inf_norm\":{},\"log_likelihood\":{},\"aic\":{},\"aicc\":{},\"bic\":{},\"hessian_cond_est\":{},\"dof_residual\":{},\"theta\":{},\"sigmas\":{},\"component_shares\":{},\"std_errors\":{},\"z_stats\":{},\"p_values\":{},\"ci_lower\":{},\"ci_upper\":{}}}",
        d.n_obs,
        fit.config.n_components,
        d.n_params,
        d.converged,
        d.em_iterations,
        d.bfgs_iterations,
        json_format_f64(d.grad_inf_norm),
        json_format_f64(d.log_likelihood),
        json_format_f64(d.aic),
        json_format_f64(d.aicc),
        json_format_f64(d.bic),
        json_format_f64(inf.hessian_cond_est),
        inf.dof_residual,
        json_format_f64_array(&theta),
        json_format_f64_array(&sigmas),
        json_format_f64_array(&d.component_shares),
        json_format_f64_array(&inf.std_errors),
        json_format_f64_array(&inf.z_stats),
        json_format_f64_array(&inf.p_values),
        json_format_f64_array(&inf.ci_lower),
        json_format_f64_array(&inf.ci_upper),
    )
}

/// Serializes an [`AbridgedLifeTable`] to JSON.
pub fn life_table_to_json(lt: &AbridgedLifeTable) -> String {
    let mut rows_json = String::from("[");
    for (i, r) in lt.rows.iter().enumerate() {
        if i > 0 {
            rows_json.push(',');
        }
        rows_json.push_str(&format!(
            "{{\"label\":{},\"age_start\":{},\"mx\":{},\"ax\":{},\"qx\":{},\"lx\":{},\"dx\":{},\"Lx\":{},\"Tx\":{},\"ex\":{},\"se_ex\":{}}}",
            json_escape_string(&r.age_group.label),
            json_format_f64(r.age_group.age_start),
            json_format_f64(r.mx),
            json_format_f64(r.ax),
            json_format_f64(r.qx),
            json_format_f64(r.lx),
            json_format_f64(r.dx),
            json_format_f64(r.big_lx),
            json_format_f64(r.tx),
            json_format_f64(r.ex),
            json_format_f64(r.se_ex),
        ));
    }
    rows_json.push(']');
    format!(
        "{{\"radix\":{},\"e0\":{},\"se_e0\":{},\"rows\":{}}}",
        json_format_f64(lt.radix),
        json_format_f64(lt.life_expectancy_at_birth),
        json_format_f64(lt.se_life_expectancy_at_birth),
        rows_json,
    )
}

fn uncertainty_to_json(u: &UncertaintySummary) -> String {
    format!(
        "{{\"point\":{},\"mean\":{},\"median\":{},\"sd\":{},\"ui_lower_95\":{},\"ui_upper_95\":{}}}",
        json_format_f64(u.point),
        json_format_f64(u.mean),
        json_format_f64(u.median),
        json_format_f64(u.sd),
        json_format_f64(u.ui_lower_95),
        json_format_f64(u.ui_upper_95),
    )
}

/// Serializes a deterministic [`DalyReport`] to JSON.
pub fn daly_report_to_json(report: &DalyReport) -> String {
    let mut causes_json = String::from("[");
    for (i, c) in report.by_cause.iter().enumerate() {
        if i > 0 {
            causes_json.push(',');
        }
        let asr = c
            .asr_daly_rate_100k
            .map(json_format_f64)
            .unwrap_or_else(|| "null".to_string());
        causes_json.push_str(&format!(
            "{{\"cause_id\":{},\"cause_name\":{},\"yll\":{},\"yld\":{},\"daly\":{},\"crude_daly_rate_100k\":{},\"asr_daly_rate_100k\":{}}}",
            c.cause_id,
            json_escape_string(&c.cause_name),
            json_format_f64(c.yll),
            json_format_f64(c.yld),
            json_format_f64(c.daly),
            json_format_f64(c.crude_daly_rate_100k),
            asr,
        ));
    }
    causes_json.push(']');
    format!(
        "{{\"total_population\":{},\"total_yll\":{},\"total_yld\":{},\"total_daly\":{},\"total_crude_daly_rate_100k\":{},\"n_causes\":{},\"n_ages\":{},\"by_cause\":{}}}",
        json_format_f64(report.total_population),
        json_format_f64(report.total_yll),
        json_format_f64(report.total_yld),
        json_format_f64(report.total_daly),
        json_format_f64(report.total_crude_daly_rate_100k),
        report.by_cause.len(),
        report.by_age.len(),
        causes_json,
    )
}

/// Serializes a [`MonteCarloDalyReport`] to JSON.
pub fn mc_daly_report_to_json(report: &MonteCarloDalyReport) -> String {
    format!(
        "{{\"n_draws\":{},\"total_population\":{},\"total_yll\":{},\"total_yld\":{},\"total_daly\":{},\"n_causes\":{},\"n_ages\":{}}}",
        report.n_draws,
        json_format_f64(report.deterministic.total_population),
        uncertainty_to_json(&report.total_yll),
        uncertainty_to_json(&report.total_yld),
        uncertainty_to_json(&report.total_daly),
        report.by_cause.len(),
        report.by_age.len(),
    )
}
