use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{
    AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64, parse_inferred_attr,
};

/// Configuration for RFC 4180 CSV / TSV edge table parsing and writing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsvOptions {
    /// Field separator byte (`b','` for CSV, `b'\t'` for TSV).
    pub delimiter: u8,
    /// Whether the first row is a column header.
    pub has_header: bool,
    /// Whether parsed graphs are marked directed.
    pub directed: bool,
    /// Header name for source node column.
    pub source_col: String,
    /// Header name for target node column.
    pub target_col: String,
    /// Header name for optional numeric weight column.
    pub weight_col: String,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self::csv()
    }
}

impl CsvOptions {
    /// Standard comma-separated edge table options.
    pub fn csv() -> Self {
        Self {
            delimiter: b',',
            has_header: true,
            directed: false,
            source_col: "source".to_owned(),
            target_col: "target".to_owned(),
            weight_col: "weight".to_owned(),
        }
    }

    /// Standard tab-separated edge table options.
    pub fn tsv() -> Self {
        Self {
            delimiter: b'\t',
            ..Self::csv()
        }
    }
}

/// Parse an RFC 4180 CSV/TSV stream into a list of `(start_line, fields)` rows.
fn parse_rfc4180_rows(
    bytes: &[u8],
    delimiter: u8,
    fmt: &'static str,
) -> Result<Vec<(usize, Vec<String>)>, IoError> {
    let mut pos = 0usize;
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        pos = 3;
    }

    let mut rows: Vec<(usize, Vec<String>)> = Vec::new();
    let mut line_no = 1usize;
    let len = bytes.len();

    while pos < len {
        // Skip completely empty lines between records.
        if bytes[pos] == b'\n' {
            pos += 1;
            line_no += 1;
            continue;
        }
        if bytes[pos] == b'\r' {
            pos += 1;
            if pos < len && bytes[pos] == b'\n' {
                pos += 1;
            }
            line_no += 1;
            continue;
        }

        let row_start_line = line_no;
        let mut fields: Vec<String> = Vec::new();

        loop {
            if pos < len && bytes[pos] == b'"' {
                // Quoted field.
                let quote_start_line = line_no;
                pos += 1;
                let mut field = Vec::new();
                let mut closed = false;
                while pos < len {
                    let b = bytes[pos];
                    if b == b'"' {
                        pos += 1;
                        if pos < len && bytes[pos] == b'"' {
                            field.push(b'"');
                            pos += 1;
                        } else {
                            closed = true;
                            break;
                        }
                    } else {
                        if b == b'\n' {
                            line_no += 1;
                        } else if b == b'\r' {
                            if pos + 1 < len && bytes[pos + 1] == b'\n' {
                                field.push(b'\r');
                                field.push(b'\n');
                                pos += 2;
                                line_no += 1;
                                continue;
                            }
                            line_no += 1;
                        }
                        field.push(b);
                        pos += 1;
                    }
                }
                if !closed {
                    return Err(IoError::parse(
                        fmt,
                        quote_start_line,
                        "unterminated quoted field",
                    ));
                }
                let s = String::from_utf8(field)
                    .map_err(|e| IoError::parse(fmt, quote_start_line, format!("invalid UTF-8: {e}")))?;
                fields.push(s);

                if pos < len {
                    if bytes[pos] == delimiter {
                        pos += 1;
                        // Trailing delimiter means an empty final field on this row.
                        if pos == len || bytes[pos] == b'\n' || bytes[pos] == b'\r' {
                            fields.push(String::new());
                            if pos < len {
                                if bytes[pos] == b'\r' {
                                    pos += 1;
                                    if pos < len && bytes[pos] == b'\n' {
                                        pos += 1;
                                    }
                                } else if bytes[pos] == b'\n' {
                                    pos += 1;
                                }
                                line_no += 1;
                            }
                            break;
                        }
                        continue;
                    } else if bytes[pos] == b'\r' {
                        pos += 1;
                        if pos < len && bytes[pos] == b'\n' {
                            pos += 1;
                        }
                        line_no += 1;
                        break;
                    } else if bytes[pos] == b'\n' {
                        pos += 1;
                        line_no += 1;
                        break;
                    } else {
                        return Err(IoError::parse(
                            fmt,
                            line_no,
                            format!(
                                "unexpected character '{}' after closing quote",
                                bytes[pos] as char
                            ),
                        ));
                    }
                } else {
                    break;
                }
            } else {
                // Unquoted field.
                let start = pos;
                while pos < len && bytes[pos] != delimiter && bytes[pos] != b'\n' && bytes[pos] != b'\r'
                {
                    if bytes[pos] == b'"' {
                        return Err(IoError::parse(
                            fmt,
                            line_no,
                            "unexpected quote inside unquoted field",
                        ));
                    }
                    pos += 1;
                }
                let s = std::str::from_utf8(&bytes[start..pos])
                    .map_err(|e| IoError::parse(fmt, line_no, format!("invalid UTF-8: {e}")))?;
                fields.push(s.to_owned());

                if pos < len {
                    if bytes[pos] == delimiter {
                        pos += 1;
                        if pos == len || bytes[pos] == b'\n' || bytes[pos] == b'\r' {
                            fields.push(String::new());
                            if pos < len {
                                if bytes[pos] == b'\r' {
                                    pos += 1;
                                    if pos < len && bytes[pos] == b'\n' {
                                        pos += 1;
                                    }
                                } else if bytes[pos] == b'\n' {
                                    pos += 1;
                                }
                                line_no += 1;
                            }
                            break;
                        }
                        continue;
                    } else if bytes[pos] == b'\r' {
                        pos += 1;
                        if pos < len && bytes[pos] == b'\n' {
                            pos += 1;
                        }
                        line_no += 1;
                        break;
                    } else if bytes[pos] == b'\n' {
                        pos += 1;
                        line_no += 1;
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        rows.push((row_start_line, fields));
    }

    Ok(rows)
}

/// Read an edge table from a CSV/TSV stream using the given [`CsvOptions`].
pub fn read_csv<R: Read>(mut reader: R, options: &CsvOptions) -> Result<GraphData, IoError> {
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw)?;
    read_csv_bytes(&raw, options)
}

/// Read an edge table from a CSV/TSV string slice using the given [`CsvOptions`].
pub fn read_csv_str(input: &str, options: &CsvOptions) -> Result<GraphData, IoError> {
    read_csv_bytes(input.as_bytes(), options)
}

fn validate_csv_delimiter(delimiter: u8, fmt: &'static str) -> Result<(), IoError> {
    if !delimiter.is_ascii() || matches!(delimiter, b'"' | b'\r' | b'\n') {
        return Err(IoError::parse(
            fmt,
            0,
            format!(
                "invalid CSV delimiter byte 0x{delimiter:02x}: delimiter must be an ASCII byte other than '\"', '\\r', or '\\n'"
            ),
        ));
    }
    Ok(())
}

fn read_csv_bytes(bytes: &[u8], options: &CsvOptions) -> Result<GraphData, IoError> {
    let fmt = if options.delimiter == b'\t' {
        "tsv"
    } else {
        "csv"
    };
    validate_csv_delimiter(options.delimiter, fmt)?;
    let rows = parse_rfc4180_rows(bytes, options.delimiter, fmt)?;
    let mut data = GraphData::new(options.directed);
    if rows.is_empty() {
        return Ok(data);
    }

    let mut seen_nodes: HashSet<String> = HashSet::new();

    if options.has_header {
        let (header_line, headers) = &rows[0];
        if headers.len() < 2 {
            return Err(IoError::parse(
                fmt,
                *header_line,
                "header must contain at least 2 columns",
            ));
        }

        let src_col = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(&options.source_col));
        let tgt_col = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(&options.target_col));
        let (src_idx, tgt_idx) = match (src_col, tgt_col) {
            (Some(s), Some(t)) if s != t => (s, t),
            (None, None) => (0, 1),
            _ => {
                return Err(IoError::parse(
                    fmt,
                    *header_line,
                    format!(
                        "could not resolve distinct '{}' and '{}' columns in header",
                        options.source_col, options.target_col
                    ),
                ));
            }
        };
        let weight_idx = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(&options.weight_col))
            .filter(|&i| i != src_idx && i != tgt_idx);

        let expected_cols = headers.len();
        data.edges.reserve(rows.len().saturating_sub(1));

        for (line_no, fields) in &rows[1..] {
            if fields.len() != expected_cols {
                return Err(IoError::parse(
                    fmt,
                    *line_no,
                    format!(
                        "expected {expected_cols} columns to match header, found {}",
                        fields.len()
                    ),
                ));
            }
            let source = &fields[src_idx];
            let target = &fields[tgt_idx];
            if source.is_empty() || target.is_empty() {
                return Err(IoError::parse(
                    fmt,
                    *line_no,
                    "source and target node IDs must be non-empty",
                ));
            }

            let mut weight = None;
            let mut attrs = BTreeMap::new();
            for (idx, val) in fields.iter().enumerate() {
                if idx == src_idx || idx == tgt_idx {
                    continue;
                }
                if Some(idx) == weight_idx {
                    if !val.is_empty() {
                        let w: f64 = val.parse().map_err(|_| {
                            IoError::parse(
                                fmt,
                                *line_no,
                                format!("invalid numeric weight '{val}'"),
                            )
                        })?;
                        if !w.is_finite() {
                            return Err(IoError::parse(
                                fmt,
                                *line_no,
                                format!("non-finite weight '{val}'"),
                            ));
                        }
                        weight = Some(if w == 0.0 { 0.0 } else { w });
                    }
                } else if !val.is_empty() {
                    attrs.insert(headers[idx].clone(), parse_inferred_attr(val));
                }
            }

            if !seen_nodes.contains(source.as_str()) {
                seen_nodes.insert(source.clone());
                data.nodes.push(NodeRecord::new(source.clone()));
            }
            if !seen_nodes.contains(target.as_str()) {
                seen_nodes.insert(target.clone());
                data.nodes.push(NodeRecord::new(target.clone()));
            }
            data.edges.push(EdgeRecord {
                source: source.clone(),
                target: target.clone(),
                weight,
                attrs,
            });
        }
    } else {
        let expected_cols = rows[0].1.len();
        if expected_cols < 2 {
            return Err(IoError::parse(
                fmt,
                rows[0].0,
                "row must contain at least 2 columns",
            ));
        }
        data.edges.reserve(rows.len());

        for (line_no, fields) in &rows {
            if fields.len() < 2 {
                return Err(IoError::parse(
                    fmt,
                    *line_no,
                    "row must contain at least 2 columns",
                ));
            }
            let source = &fields[0];
            let target = &fields[1];
            if source.is_empty() || target.is_empty() {
                return Err(IoError::parse(
                    fmt,
                    *line_no,
                    "source and target node IDs must be non-empty",
                ));
            }
            let mut weight = None;
            let mut attrs = BTreeMap::new();
            if fields.len() >= 3 && !fields[2].is_empty() {
                if let Ok(w) = fields[2].parse::<f64>()
                    && w.is_finite()
                {
                    weight = Some(if w == 0.0 { 0.0 } else { w });
                } else {
                    attrs.insert("col_2".to_owned(), parse_inferred_attr(&fields[2]));
                }
            }
            for (idx, val) in fields.iter().enumerate().skip(3) {
                if !val.is_empty() {
                    attrs.insert(format!("col_{idx}"), parse_inferred_attr(val));
                }
            }
            if !seen_nodes.contains(source.as_str()) {
                seen_nodes.insert(source.clone());
                data.nodes.push(NodeRecord::new(source.clone()));
            }
            if !seen_nodes.contains(target.as_str()) {
                seen_nodes.insert(target.clone());
                data.nodes.push(NodeRecord::new(target.clone()));
            }
            data.edges.push(EdgeRecord {
                source: source.clone(),
                target: target.clone(),
                weight,
                attrs,
            });
        }
    }

    Ok(data)
}

fn write_csv_field<W: Write>(out: &mut W, field: &str, delimiter: u8) -> Result<(), IoError> {
    let needs_quotes = field
        .bytes()
        .any(|b| b == delimiter || b == b'"' || b == b'\n' || b == b'\r');
    if !needs_quotes {
        out.write_all(field.as_bytes())?;
        return Ok(());
    }
    out.write_all(b"\"")?;
    for b in field.bytes() {
        if b == b'"' {
            out.write_all(b"\"\"")?;
        } else {
            out.write_all(&[b])?;
        }
    }
    out.write_all(b"\"")?;
    Ok(())
}

/// Write a [`GraphData`] edge table in canonical RFC 4180 CSV/TSV format.
pub fn write_csv<W: Write>(
    writer: W,
    data: &GraphData,
    options: &CsvOptions,
) -> Result<(), IoError> {
    let fmt = if options.delimiter == b'\t' {
        "tsv"
    } else {
        "csv"
    };
    validate_csv_delimiter(options.delimiter, fmt)?;
    let mut out = BufWriter::new(writer);
    let delim = options.delimiter;
    let delim_slice = [delim];

    let has_weight = data.edges.iter().any(|e| e.effective_weight().is_some());
    let mut extra_keys: BTreeSet<&str> = BTreeSet::new();
    for edge in &data.edges {
        for k in edge.attrs.keys() {
            if k != &options.weight_col {
                extra_keys.insert(k.as_str());
            }
        }
    }
    let extra_cols: Vec<&str> = extra_keys.into_iter().collect();

    if options.has_header {
        write_csv_field(&mut out, &options.source_col, delim)?;
        out.write_all(&delim_slice)?;
        write_csv_field(&mut out, &options.target_col, delim)?;
        if has_weight {
            out.write_all(&delim_slice)?;
            write_csv_field(&mut out, &options.weight_col, delim)?;
        }
        for col in &extra_cols {
            out.write_all(&delim_slice)?;
            write_csv_field(&mut out, col, delim)?;
        }
        out.write_all(b"\n")?;
    }

    for edge in &data.edges {
        write_csv_field(&mut out, &edge.source, delim)?;
        out.write_all(&delim_slice)?;
        write_csv_field(&mut out, &edge.target, delim)?;
        if has_weight {
            out.write_all(&delim_slice)?;
            if let Some(w) = edge.effective_weight() {
                let s = format_f64(w);
                write_csv_field(&mut out, &s, delim)?;
            }
        }
        for col in &extra_cols {
            out.write_all(&delim_slice)?;
            if let Some(val) = edge.attrs.get(*col) {
                match val {
                    AttrValue::Str(s) => write_csv_field(&mut out, s, delim)?,
                    other => {
                        let s = other.to_canonical_string();
                        write_csv_field(&mut out, &s, delim)?;
                    }
                }
            }
        }
        out.write_all(b"\n")?;
    }

    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical CSV/TSV [`String`].
pub fn write_csv_string(data: &GraphData, options: &CsvOptions) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(data.edges.len().saturating_mul(24));
    write_csv(&mut buf, data, options)?;
    Ok(String::from_utf8(buf).expect("csv output is always valid UTF-8"))
}
