use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{EdgeRecord, GraphData, NodeRecord, format_f64};

const FMT: &str = "mtx";
const MAX_ARRAY_NODES: usize = 5_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtxFormat {
    Coordinate,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtxField {
    Real,
    Integer,
    Pattern,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtxSymmetry {
    General,
    Symmetric,
    SkewSymmetric,
}

/// Read a Matrix Market (`.mtx`) graph from any reader.
///
/// Supports `coordinate` and `array` storage, `real` / `integer` / `pattern` fields, and
/// `general` / `symmetric` / `skew-symmetric` symmetry. Produces 0-based canonical node IDs
/// `"0".."N"` matching `scipy.sparse` and [`networky::Network`].
pub fn read_mtx<R: Read>(reader: R) -> Result<GraphData, IoError> {
    let mut buf_reader = BufReader::new(reader);
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    // 1. Parse banner line.
    let banner_read = buf_reader.read_line(&mut line_buf)?;
    if banner_read == 0 {
        return Err(IoError::parse(FMT, 1, "empty Matrix Market input"));
    }
    line_no += 1;
    let banner = line_buf
        .strip_prefix('\u{feff}')
        .unwrap_or(&line_buf)
        .trim();
    let header_parts: Vec<&str> = banner.split_ascii_whitespace().collect();
    if header_parts.len() != 5 || header_parts[0] != "%%MatrixMarket" {
        return Err(IoError::parse(
            FMT,
            line_no,
            "invalid Matrix Market header; expected '%%MatrixMarket matrix <format> <field> <symmetry>'",
        ));
    }
    if !header_parts[1].eq_ignore_ascii_case("matrix") {
        return Err(IoError::parse(
            FMT,
            line_no,
            format!("unsupported Matrix Market object '{}'", header_parts[1]),
        ));
    }
    let format = match header_parts[2].to_ascii_lowercase().as_str() {
        "coordinate" => MtxFormat::Coordinate,
        "array" => MtxFormat::Array,
        other => {
            return Err(IoError::parse(
                FMT,
                line_no,
                format!("unsupported Matrix Market format '{other}'"),
            ));
        }
    };
    let field = match header_parts[3].to_ascii_lowercase().as_str() {
        "real" => MtxField::Real,
        "integer" => MtxField::Integer,
        "pattern" => MtxField::Pattern,
        other => {
            return Err(IoError::parse(
                FMT,
                line_no,
                format!("unsupported Matrix Market field '{other}'"),
            ));
        }
    };
    let symmetry = match header_parts[4].to_ascii_lowercase().as_str() {
        "general" => MtxSymmetry::General,
        "symmetric" => MtxSymmetry::Symmetric,
        "skew-symmetric" => MtxSymmetry::SkewSymmetric,
        other => {
            return Err(IoError::parse(
                FMT,
                line_no,
                format!("unsupported Matrix Market symmetry '{other}'"),
            ));
        }
    };
    if format == MtxFormat::Array && field == MtxField::Pattern {
        return Err(IoError::parse(
            FMT,
            line_no,
            "Matrix Market array format cannot use 'pattern' field",
        ));
    }

    // Helper to read the next non-blank, non-comment line.
    let next_data_line = |buf_reader: &mut BufReader<R>,
                          line_buf: &mut String,
                          line_no: &mut usize|
     -> Result<Option<()>, IoError> {
        loop {
            line_buf.clear();
            let n = buf_reader.read_line(line_buf)?;
            if n == 0 {
                return Ok(None);
            }
            *line_no += 1;
            let trimmed = line_buf.trim();
            if trimmed.is_empty() || trimmed.starts_with('%') {
                continue;
            }
            return Ok(Some(()));
        }
    };

    // 2. Parse dimension line.
    if next_data_line(&mut buf_reader, &mut line_buf, &mut line_no)?.is_none() {
        return Err(IoError::parse(
            FMT,
            line_no,
            "missing Matrix Market dimension line",
        ));
    }
    let dim_line_no = line_no;
    let dim_parts: Vec<&str> = line_buf.split_ascii_whitespace().collect();
    let (nrows, ncols, nnz) = match format {
        MtxFormat::Coordinate => {
            if dim_parts.len() != 3 {
                return Err(IoError::parse(
                    FMT,
                    dim_line_no,
                    "coordinate dimension line must have 3 integers: nrows ncols nnz",
                ));
            }
            let r: usize = dim_parts[0].parse().map_err(|_| {
                IoError::parse(FMT, dim_line_no, format!("invalid nrows '{}'", dim_parts[0]))
            })?;
            let c: usize = dim_parts[1].parse().map_err(|_| {
                IoError::parse(FMT, dim_line_no, format!("invalid ncols '{}'", dim_parts[1]))
            })?;
            let z: usize = dim_parts[2].parse().map_err(|_| {
                IoError::parse(FMT, dim_line_no, format!("invalid nnz '{}'", dim_parts[2]))
            })?;
            (r, c, z)
        }
        MtxFormat::Array => {
            if dim_parts.len() != 2 {
                return Err(IoError::parse(
                    FMT,
                    dim_line_no,
                    "array dimension line must have 2 integers: nrows ncols",
                ));
            }
            let r: usize = dim_parts[0].parse().map_err(|_| {
                IoError::parse(FMT, dim_line_no, format!("invalid nrows '{}'", dim_parts[0]))
            })?;
            let c: usize = dim_parts[1].parse().map_err(|_| {
                IoError::parse(FMT, dim_line_no, format!("invalid ncols '{}'", dim_parts[1]))
            })?;
            (r, c, 0)
        }
    };

    if matches!(
        symmetry,
        MtxSymmetry::Symmetric | MtxSymmetry::SkewSymmetric
    ) && nrows != ncols
    {
        let sym_name = match symmetry {
            MtxSymmetry::Symmetric => "symmetric",
            MtxSymmetry::SkewSymmetric => "skew-symmetric",
            MtxSymmetry::General => unreachable!(),
        };
        return Err(IoError::parse(
            FMT,
            dim_line_no,
            format!("Matrix Market {sym_name} matrix must be square (got {nrows}x{ncols})"),
        ));
    }

    let n_nodes = nrows.max(ncols);
    if n_nodes > MAX_ARRAY_NODES {
        return Err(IoError::parse(
            FMT,
            dim_line_no,
            format!("matrix dimension {n_nodes} exceeds safety limit"),
        ));
    }

    let directed = symmetry != MtxSymmetry::Symmetric;
    let mut nodes = Vec::with_capacity(n_nodes);
    for i in 0..n_nodes {
        nodes.push(NodeRecord::new(i.to_string()));
    }

    let mut edges = Vec::new();
    match format {
        MtxFormat::Coordinate => {
            let mut seen_edges: HashMap<(usize, usize), usize> =
                HashMap::with_capacity(nnz.min(1_048_576));
            edges.reserve(nnz.min(1_048_576));

            let push_or_sum = |edges: &mut Vec<EdgeRecord>,
                               seen: &mut HashMap<(usize, usize), usize>,
                               src_idx: usize,
                               dst_idx: usize,
                               weight: Option<f64>,
                               line_no: usize|
             -> Result<(), IoError> {
                if let Some(&edge_idx) = seen.get(&(src_idx, dst_idx)) {
                    if let (Some(existing), Some(add)) = (edges[edge_idx].weight, weight) {
                        let sum = existing + add;
                        if !sum.is_finite() {
                            return Err(IoError::parse(
                                FMT,
                                line_no,
                                "summed duplicate Matrix Market weight is non-finite",
                            ));
                        }
                        edges[edge_idx].weight = Some(if sum == 0.0 { 0.0 } else { sum });
                    }
                } else {
                    let edge_idx = edges.len();
                    seen.insert((src_idx, dst_idx), edge_idx);
                    edges.push(EdgeRecord {
                        source: nodes[src_idx].id.clone(),
                        target: nodes[dst_idx].id.clone(),
                        weight,
                        attrs: BTreeMap::new(),
                    });
                }
                Ok(())
            };

            for entry_idx in 0..nnz {
                if next_data_line(&mut buf_reader, &mut line_buf, &mut line_no)?.is_none() {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        format!(
                            "unexpected EOF after {entry_idx} coordinate entries (header declared {nnz})"
                        ),
                    ));
                }
                let mut parts = line_buf.split_ascii_whitespace();
                let r_tok = parts.next().ok_or_else(|| {
                    IoError::parse(FMT, line_no, "missing row index in coordinate entry")
                })?;
                let c_tok = parts.next().ok_or_else(|| {
                    IoError::parse(FMT, line_no, "missing column index in coordinate entry")
                })?;
                let r: usize = r_tok.parse().map_err(|_| {
                    IoError::parse(FMT, line_no, format!("invalid row index '{r_tok}'"))
                })?;
                let c: usize = c_tok.parse().map_err(|_| {
                    IoError::parse(FMT, line_no, format!("invalid column index '{c_tok}'"))
                })?;
                if r == 0 || r > nrows || c == 0 || c > ncols {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        format!("coordinate ({r}, {c}) out of bounds for {nrows}x{ncols} matrix"),
                    ));
                }

                let weight = match field {
                    MtxField::Pattern => {
                        if parts.next().is_some() {
                            return Err(IoError::parse(
                                FMT,
                                line_no,
                                "unexpected value column in pattern Matrix Market entry",
                            ));
                        }
                        None
                    }
                    MtxField::Integer => {
                        let v_tok = parts.next().ok_or_else(|| {
                            IoError::parse(FMT, line_no, "missing integer value in coordinate entry")
                        })?;
                        if parts.next().is_some() {
                            return Err(IoError::parse(
                                FMT,
                                line_no,
                                "too many tokens in coordinate entry",
                            ));
                        }
                        let iv: i64 = v_tok.parse().map_err(|_| {
                            IoError::parse(FMT, line_no, format!("invalid integer value '{v_tok}'"))
                        })?;
                        Some(iv as f64)
                    }
                    MtxField::Real => {
                        let v_tok = parts.next().ok_or_else(|| {
                            IoError::parse(FMT, line_no, "missing real value in coordinate entry")
                        })?;
                        if parts.next().is_some() {
                            return Err(IoError::parse(
                                FMT,
                                line_no,
                                "too many tokens in coordinate entry",
                            ));
                        }
                        let fv: f64 = v_tok.parse().map_err(|_| {
                            IoError::parse(FMT, line_no, format!("invalid real value '{v_tok}'"))
                        })?;
                        if !fv.is_finite() {
                            return Err(IoError::parse(
                                FMT,
                                line_no,
                                format!("non-finite real value '{v_tok}'"),
                            ));
                        }
                        Some(if fv == 0.0 { 0.0 } else { fv })
                    }
                };

                let u = r - 1;
                let v = c - 1;
                match symmetry {
                    MtxSymmetry::Symmetric => {
                        let (a, b) = (u.min(v), u.max(v));
                        push_or_sum(&mut edges, &mut seen_edges, a, b, weight, line_no)?;
                    }
                    MtxSymmetry::General => {
                        push_or_sum(&mut edges, &mut seen_edges, u, v, weight, line_no)?;
                    }
                    MtxSymmetry::SkewSymmetric => {
                        if u == v {
                            return Err(IoError::parse(
                                FMT,
                                line_no,
                                format!(
                                    "diagonal entry ({r}, {c}) is invalid in skew-symmetric Matrix Market matrix"
                                ),
                            ));
                        }
                        push_or_sum(&mut edges, &mut seen_edges, u, v, weight, line_no)?;
                        push_or_sum(
                            &mut edges,
                            &mut seen_edges,
                            v,
                            u,
                            weight.map(|w| if w == 0.0 { 0.0 } else { -w }),
                            line_no,
                        )?;
                    }
                }
            }

            if next_data_line(&mut buf_reader, &mut line_buf, &mut line_no)?.is_some() {
                return Err(IoError::parse(
                    FMT,
                    line_no,
                    format!("unexpected extra data beyond declared {nnz} coordinate entries"),
                ));
            }
        }
        MtxFormat::Array => {
            // Column-major order per Matrix Market specification.
            for col in 0..ncols {
                let row_start = match symmetry {
                    MtxSymmetry::General => 0,
                    MtxSymmetry::Symmetric => col,
                    MtxSymmetry::SkewSymmetric => col + 1,
                };
                for row in row_start..nrows {
                    if next_data_line(&mut buf_reader, &mut line_buf, &mut line_no)?.is_none() {
                        return Err(IoError::parse(
                            FMT,
                            line_no,
                            "unexpected EOF while reading Matrix Market array entries",
                        ));
                    }
                    let trimmed = line_buf.trim();
                    let val: f64 = match field {
                        MtxField::Integer => {
                            let iv: i64 = trimmed.parse().map_err(|_| {
                                IoError::parse(
                                    FMT,
                                    line_no,
                                    format!("invalid integer array value '{trimmed}'"),
                                )
                            })?;
                            iv as f64
                        }
                        MtxField::Real => {
                            let fv: f64 = trimmed.parse().map_err(|_| {
                                IoError::parse(
                                    FMT,
                                    line_no,
                                    format!("invalid real array value '{trimmed}'"),
                                )
                            })?;
                            if !fv.is_finite() {
                                return Err(IoError::parse(
                                    FMT,
                                    line_no,
                                    format!("non-finite real array value '{trimmed}'"),
                                ));
                            }
                            fv
                        }
                        MtxField::Pattern => unreachable!(),
                    };
                    if val != 0.0 {
                        match symmetry {
                            MtxSymmetry::Symmetric => {
                                let (a, b) = (row.min(col), row.max(col));
                                edges.push(EdgeRecord::weighted(
                                    nodes[a].id.clone(),
                                    nodes[b].id.clone(),
                                    val,
                                ));
                            }
                            MtxSymmetry::General => {
                                edges.push(EdgeRecord::weighted(
                                    nodes[row].id.clone(),
                                    nodes[col].id.clone(),
                                    val,
                                ));
                            }
                            MtxSymmetry::SkewSymmetric => {
                                edges.push(EdgeRecord::weighted(
                                    nodes[row].id.clone(),
                                    nodes[col].id.clone(),
                                    val,
                                ));
                                if row != col {
                                    edges.push(EdgeRecord::weighted(
                                        nodes[col].id.clone(),
                                        nodes[row].id.clone(),
                                        -val,
                                    ));
                                }
                            }
                        }
                    }
                }
            }

            if next_data_line(&mut buf_reader, &mut line_buf, &mut line_no)?.is_some() {
                return Err(IoError::parse(
                    FMT,
                    line_no,
                    "unexpected extra data beyond declared Matrix Market array dimensions",
                ));
            }
        }
    }

    Ok(GraphData {
        directed,
        name: None,
        graph_attrs: BTreeMap::new(),
        nodes,
        edges,
    })
}

/// Read a Matrix Market (`.mtx`) graph from a string slice.
pub fn read_mtx_str(input: &str) -> Result<GraphData, IoError> {
    read_mtx(input.as_bytes())
}

/// Write a [`GraphData`] in canonical Matrix Market coordinate format.
pub fn write_mtx<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let (ids, id_map) = data.canonical_node_index();
    let n = ids.len();
    let weighted = data.edges.iter().any(|e| e.effective_weight().is_some());

    let field_str = if weighted { "real" } else { "pattern" };
    let sym_str = if data.directed {
        "general"
    } else {
        "symmetric"
    };

    let mut entries: Vec<(usize, usize, Option<f64>)> = Vec::with_capacity(data.edges.len());
    let mut entry_idx: HashMap<(usize, usize), usize> = HashMap::with_capacity(data.edges.len());
    for edge in &data.edges {
        let u = id_map[edge.source.as_str()] + 1;
        let v = id_map[edge.target.as_str()] + 1;
        // Matrix Market symmetric format stores lower triangle: row >= col.
        let (r, c) = if data.directed {
            (u, v)
        } else {
            (u.max(v), u.min(v))
        };
        let w = if weighted {
            let val = edge.effective_weight().unwrap_or(1.0);
            if !val.is_finite() {
                return Err(IoError::parse(
                    FMT,
                    0,
                    format!("non-finite edge weight '{val}' cannot be written to Matrix Market"),
                ));
            }
            Some(if val == 0.0 { 0.0 } else { val })
        } else {
            None
        };
        if let Some(&pos) = entry_idx.get(&(r, c)) {
            if let (Some(existing), Some(add)) = (entries[pos].2, w) {
                let sum = existing + add;
                if !sum.is_finite() {
                    return Err(IoError::parse(
                        FMT,
                        0,
                        "summed duplicate edge weight is non-finite in Matrix Market export",
                    ));
                }
                entries[pos].2 = Some(if sum == 0.0 { 0.0 } else { sum });
            }
        } else {
            let pos = entries.len();
            entry_idx.insert((r, c), pos);
            entries.push((r, c, w));
        }
    }

    // Deterministic column-major order.
    entries.sort_unstable_by_key(|&(r, c, _)| (c, r));

    let mut out = BufWriter::new(writer);
    writeln!(
        out,
        "%%MatrixMarket matrix coordinate {field_str} {sym_str}"
    )?;
    writeln!(out, "{n} {n} {}", entries.len())?;
    for (r, c, w) in entries {
        if let Some(val) = w {
            writeln!(out, "{r} {c} {}", format_f64(val))?;
        } else {
            writeln!(out, "{r} {c}")?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical Matrix Market [`String`].
pub fn write_mtx_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(64 + data.edges.len() * 16);
    write_mtx(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("mtx output is always valid UTF-8"))
}
