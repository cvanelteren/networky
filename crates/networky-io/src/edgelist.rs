use std::collections::HashSet;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{EdgeRecord, GraphData, NodeRecord, format_f64};

const FMT: &str = "edgelist";

/// Options for reading whitespace-delimited edge lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeListOptions {
    /// Whether the resulting [`GraphData`] is marked directed.
    pub directed: bool,
}

/// Read an undirected whitespace-delimited edge list (`u v [weight]`, `#` comments).
pub fn read_edgelist<R: Read>(reader: R) -> Result<GraphData, IoError> {
    read_edgelist_with_options(reader, EdgeListOptions::default())
}

/// Read a whitespace-delimited edge list with custom [`EdgeListOptions`].
pub fn read_edgelist_with_options<R: Read>(
    reader: R,
    options: EdgeListOptions,
) -> Result<GraphData, IoError> {
    let mut buf_reader = BufReader::new(reader);
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    let mut data = GraphData::new(options.directed);
    let mut seen_nodes: HashSet<String> = HashSet::new();

    loop {
        line_buf.clear();
        let n = buf_reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;

        let mut slice = line_buf.as_str();
        if line_no == 1
            && let Some(stripped) = slice.strip_prefix('\u{feff}')
        {
            slice = stripped;
        }
        if let Some(hash_idx) = slice.find('#') {
            slice = &slice[..hash_idx];
        }
        let trimmed = slice.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut parts = trimmed.split_ascii_whitespace();
        let source = parts.next().ok_or_else(|| {
            IoError::parse(FMT, line_no, "expected 'source target [weight]'")
        })?;
        let target = parts.next().ok_or_else(|| {
            IoError::parse(
                FMT,
                line_no,
                "missing target node; expected 'source target [weight]'",
            )
        })?;
        let weight = if let Some(w_tok) = parts.next() {
            if parts.next().is_some() {
                return Err(IoError::parse(
                    FMT,
                    line_no,
                    "too many columns; expected 'source target [weight]'",
                ));
            }
            let w: f64 = w_tok.parse().map_err(|_| {
                IoError::parse(FMT, line_no, format!("invalid numeric weight '{w_tok}'"))
            })?;
            if !w.is_finite() {
                return Err(IoError::parse(
                    FMT,
                    line_no,
                    format!("non-finite edge weight '{w_tok}'"),
                ));
            }
            Some(if w == 0.0 { 0.0 } else { w })
        } else {
            None
        };

        if !seen_nodes.contains(source) {
            let owned = source.to_owned();
            seen_nodes.insert(owned.clone());
            data.nodes.push(NodeRecord::new(owned));
        }
        if !seen_nodes.contains(target) {
            let owned = target.to_owned();
            seen_nodes.insert(owned.clone());
            data.nodes.push(NodeRecord::new(owned));
        }

        data.edges.push(EdgeRecord {
            source: source.to_owned(),
            target: target.to_owned(),
            weight,
            attrs: Default::default(),
        });
    }

    Ok(data)
}

/// Read an edge list from a string slice.
pub fn read_edgelist_str(input: &str) -> Result<GraphData, IoError> {
    read_edgelist(input.as_bytes())
}

fn validate_edgelist_id(id: &str) -> Result<(), IoError> {
    if id.is_empty() || id.contains('#') || id.chars().any(char::is_whitespace) {
        return Err(IoError::parse(
            FMT,
            0,
            format!(
                "node ID '{id}' cannot be represented in edge list format (must be non-empty without whitespace or '#')"
            ),
        ));
    }
    Ok(())
}

/// Write a [`GraphData`] in canonical whitespace-delimited edge list format.
pub fn write_edgelist<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    for edge in &data.edges {
        validate_edgelist_id(&edge.source)?;
        validate_edgelist_id(&edge.target)?;
        if let Some(w) = edge.effective_weight()
            && !w.is_finite()
        {
            return Err(IoError::parse(
                FMT,
                0,
                format!("non-finite edge weight '{w}' cannot be written to edge list"),
            ));
        }
    }
    let mut out = BufWriter::new(writer);
    for edge in &data.edges {
        if let Some(w) = edge.effective_weight() {
            writeln!(out, "{} {} {}", edge.source, edge.target, format_f64(w))?;
        } else {
            writeln!(out, "{} {}", edge.source, edge.target)?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical edge list [`String`].
pub fn write_edgelist_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(data.edges.len().saturating_mul(16));
    write_edgelist(&mut buf, data)?;
    // Safety: we only write valid UTF-8 strings and ASCII digits.
    Ok(String::from_utf8(buf).expect("edgelist output is always valid UTF-8"))
}
