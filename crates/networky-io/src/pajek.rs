use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64, parse_inferred_attr};

const FMT: &str = "pajek";
const MAX_IMPLICIT_VERTICES: usize = 5_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    None,
    Vertices,
    Edges,
    Arcs,
    EdgesList,
    ArcsList,
}

/// Tokenize a Pajek line, handling quoted tokens `"..."` and bare tokens.
fn tokenize_pajek_line(line: &str, line_no: usize) -> Result<Vec<(String, bool)>, IoError> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        if bytes[i] == b'"' {
            i += 1;
            let mut out = String::new();
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len && (bytes[i + 1] == b'"' || bytes[i + 1] == b'\\')
                {
                    out.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    // NetworkX sometimes emits unescaped quotes inside Pajek attribute strings
                    // like `label "Quote "Node""`. Treat `"` as closing when followed by EOL or
                    // whitespace.
                    let at_boundary = i + 1 == len || bytes[i + 1].is_ascii_whitespace();
                    if at_boundary {
                        i += 1;
                        closed = true;
                        break;
                    }
                    // Otherwise treat as literal inner quote only if another closing quote exists later.
                    if bytes[i + 1..].contains(&b'"') {
                        out.push('"');
                        i += 1;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                let ch = line[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(IoError::parse(FMT, line_no, "unterminated quoted string"));
            }
            tokens.push((out, true));
        } else {
            let start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push((line[start..i].to_owned(), false));
        }
    }

    Ok(tokens)
}

/// Read a Pajek `.net` file from any reader.
///
/// When both `*Arcs`/`*Arcslist` and `*Edges`/`*Edgeslist` sections contain edges, the graph is
/// promoted to directed and each undirected non-loop edge `(u, v)` is expanded into reciprocal
/// arcs `(u, v)` and `(v, u)`. If vertex display labels collide (with each other or with an
/// implicit numeric vertex ID), canonical 1-based numeric vertex IDs are preserved and display
/// labels are stored in `attrs["label"]`.
pub fn read_pajek<R: Read>(reader: R) -> Result<GraphData, IoError> {
    let mut buf_reader = BufReader::new(reader);
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    let mut section = Section::None;
    let mut declared_vertices: Option<usize> = None;
    let mut saw_vertices_section = false;
    let mut saw_arcs = false;

    struct RawPajekNode {
        vid: usize,
        label: Option<String>,
        attrs: BTreeMap<String, AttrValue>,
    }

    struct RawPajekEdge {
        u: usize,
        v: usize,
        weight: Option<f64>,
        attrs: BTreeMap<String, AttrValue>,
        is_directed: bool,
        line: usize,
    }

    // 1-based Pajek vertex ID -> index in `raw_nodes`.
    let mut id_map: HashMap<usize, usize> = HashMap::new();
    let mut raw_nodes: Vec<RawPajekNode> = Vec::new();
    let mut raw_edges: Vec<RawPajekEdge> = Vec::new();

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
        let trimmed = slice.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }

        if let Some(directive) = trimmed.strip_prefix('*') {
            let mut parts = directive.split_ascii_whitespace();
            let kw = parts
                .next()
                .ok_or_else(|| IoError::parse(FMT, line_no, "empty section directive '*'"))?;
            let kw_lower = kw.to_ascii_lowercase();
            match kw_lower.as_str() {
                "vertices" => {
                    saw_vertices_section = true;
                    section = Section::Vertices;
                    if let Some(count_str) = parts.next() {
                        let count: usize = count_str.parse().map_err(|_| {
                            IoError::parse(
                                FMT,
                                line_no,
                                format!("invalid vertex count '{count_str}'"),
                            )
                        })?;
                        declared_vertices = Some(count);
                    }
                }
                "edges" => {
                    section = Section::Edges;
                }
                "arcs" => {
                    section = Section::Arcs;
                    saw_arcs = true;
                }
                "edgeslist" => {
                    section = Section::EdgesList;
                }
                "arcslist" => {
                    section = Section::ArcsList;
                    saw_arcs = true;
                }
                other => {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        format!("unsupported Pajek section '*{other}'"),
                    ));
                }
            }
            continue;
        }

        let tokens = tokenize_pajek_line(trimmed, line_no)?;
        if tokens.is_empty() {
            continue;
        }

        match section {
            Section::None => {
                return Err(IoError::parse(
                    FMT,
                    line_no,
                    "data found before '*Vertices' section header",
                ));
            }
            Section::Vertices => {
                let vid: usize = tokens[0].0.parse().map_err(|_| {
                    IoError::parse(
                        FMT,
                        line_no,
                        format!("invalid 1-based vertex ID '{}'", tokens[0].0),
                    )
                })?;
                if vid == 0 {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        "Pajek vertex IDs must be >= 1",
                    ));
                }
                if let Some(limit) = declared_vertices
                    && vid > limit
                {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        format!("vertex ID {vid} exceeds declared count {limit}"),
                    ));
                }
                let label = if tokens.len() >= 2 {
                    Some(tokens[1].0.clone())
                } else {
                    None
                };
                let mut attrs = BTreeMap::new();
                // Parse trailing optional coordinates/shape and key-value attribute pairs.
                let mut idx = 2usize;
                // Skip up to 3 numeric coordinates (x, y, z).
                let mut coord_count = 0usize;
                while idx < tokens.len()
                    && coord_count < 3
                    && !tokens[idx].1
                    && tokens[idx].0.parse::<f64>().is_ok()
                {
                    idx += 1;
                    coord_count += 1;
                }
                // Skip optional shape token if odd number of remaining tokens.
                if idx < tokens.len() && (tokens.len() - idx) % 2 == 1 {
                    idx += 1;
                }
                while idx + 1 < tokens.len() {
                    let k = &tokens[idx].0;
                    let v = &tokens[idx + 1].0;
                    let v_quoted = tokens[idx + 1].1;
                    if v_quoted {
                        attrs.insert(k.clone(), AttrValue::Str(v.clone()));
                    } else {
                        attrs.insert(k.clone(), parse_inferred_attr(v));
                    }
                    idx += 2;
                }

                if let Some(&existing) = id_map.get(&vid) {
                    if let Some(lbl) = label {
                        raw_nodes[existing].label = Some(lbl);
                    }
                    for (k, v) in attrs {
                        raw_nodes[existing].attrs.insert(k, v);
                    }
                } else {
                    let pos = raw_nodes.len();
                    id_map.insert(vid, pos);
                    raw_nodes.push(RawPajekNode { vid, label, attrs });
                }
            }
            Section::Edges | Section::Arcs => {
                if tokens.len() < 2 {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        "edge line requires at least source and target vertex IDs",
                    ));
                }
                let u: usize = tokens[0].0.parse().map_err(|_| {
                    IoError::parse(
                        FMT,
                        line_no,
                        format!("invalid source vertex ID '{}'", tokens[0].0),
                    )
                })?;
                let v: usize = tokens[1].0.parse().map_err(|_| {
                    IoError::parse(
                        FMT,
                        line_no,
                        format!("invalid target vertex ID '{}'", tokens[1].0),
                    )
                })?;
                if u == 0 || v == 0 {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        "Pajek vertex IDs must be >= 1",
                    ));
                }

                let mut weight = None;
                let mut idx = 2usize;
                if idx < tokens.len()
                    && !tokens[idx].1
                    && let Ok(w) = tokens[idx].0.parse::<f64>()
                {
                    if !w.is_finite() {
                        return Err(IoError::parse(
                            FMT,
                            line_no,
                            format!("non-finite edge weight '{}'", tokens[idx].0),
                        ));
                    }
                    weight = Some(if w == 0.0 { 0.0 } else { w });
                    idx += 1;
                }
                let mut attrs = BTreeMap::new();
                while idx + 1 < tokens.len() {
                    let k = &tokens[idx].0;
                    let val = &tokens[idx + 1].0;
                    let quoted = tokens[idx + 1].1;
                    if quoted {
                        attrs.insert(k.clone(), AttrValue::Str(val.clone()));
                    } else {
                        attrs.insert(k.clone(), parse_inferred_attr(val));
                    }
                    idx += 2;
                }
                raw_edges.push(RawPajekEdge {
                    u,
                    v,
                    weight,
                    attrs,
                    is_directed: section == Section::Arcs,
                    line: line_no,
                });
            }
            Section::EdgesList | Section::ArcsList => {
                let u: usize = tokens[0].0.parse().map_err(|_| {
                    IoError::parse(
                        FMT,
                        line_no,
                        format!("invalid source vertex ID '{}'", tokens[0].0),
                    )
                })?;
                if u == 0 {
                    return Err(IoError::parse(
                        FMT,
                        line_no,
                        "Pajek vertex IDs must be >= 1",
                    ));
                }
                for (tok, _) in &tokens[1..] {
                    let v: usize = tok.parse().map_err(|_| {
                        IoError::parse(FMT, line_no, format!("invalid target vertex ID '{tok}'"))
                    })?;
                    if v == 0 {
                        return Err(IoError::parse(
                            FMT,
                            line_no,
                            "Pajek vertex IDs must be >= 1",
                        ));
                    }
                    raw_edges.push(RawPajekEdge {
                        u,
                        v,
                        weight: None,
                        attrs: BTreeMap::new(),
                        is_directed: section == Section::ArcsList,
                        line: line_no,
                    });
                }
            }
        }
    }

    if !saw_vertices_section {
        return Err(IoError::parse(FMT, 1, "missing '*Vertices' header"));
    }

    if let Some(limit) = declared_vertices
        && raw_nodes.len() < limit
    {
        if limit > MAX_IMPLICIT_VERTICES {
            return Err(IoError::parse(
                FMT,
                1,
                format!("declared vertex count {limit} exceeds implicit vertex limit"),
            ));
        }
        for vid in 1..=limit {
            if let std::collections::hash_map::Entry::Vacant(e) = id_map.entry(vid) {
                let pos = raw_nodes.len();
                e.insert(pos);
                raw_nodes.push(RawPajekNode {
                    vid,
                    label: None,
                    attrs: BTreeMap::new(),
                });
            }
        }
    }

    // Check if candidate display names collide with each other or with implicit numeric IDs.
    let has_label_collision = {
        let mut seen_names: HashSet<String> = HashSet::with_capacity(raw_nodes.len());
        raw_nodes.iter().any(|rn| {
            let candidate = rn.label.clone().unwrap_or_else(|| rn.vid.to_string());
            !seen_names.insert(candidate)
        })
    };

    let mut nodes: Vec<NodeRecord> = Vec::with_capacity(raw_nodes.len());
    for mut rn in raw_nodes {
        let id = if has_label_collision {
            if let Some(lbl) = rn.label.take() {
                rn.attrs
                    .entry("label".to_owned())
                    .or_insert(AttrValue::Str(lbl));
            }
            rn.vid.to_string()
        } else {
            rn.label.unwrap_or_else(|| rn.vid.to_string())
        };
        nodes.push(NodeRecord {
            id,
            attrs: rn.attrs,
        });
    }

    let directed = if raw_edges.is_empty() {
        saw_arcs
    } else {
        raw_edges.iter().any(|e| e.is_directed)
    };
    let mut edges = Vec::with_capacity(raw_edges.len());
    for raw in raw_edges {
        let &u_idx = id_map.get(&raw.u).ok_or_else(|| {
            IoError::parse(
                FMT,
                raw.line,
                format!("edge references unknown vertex {}", raw.u),
            )
        })?;
        let &v_idx = id_map.get(&raw.v).ok_or_else(|| {
            IoError::parse(
                FMT,
                raw.line,
                format!("edge references unknown vertex {}", raw.v),
            )
        })?;
        let src = nodes[u_idx].id.clone();
        let dst = nodes[v_idx].id.clone();
        if directed && !raw.is_directed && u_idx != v_idx {
            let rev = EdgeRecord {
                source: dst.clone(),
                target: src.clone(),
                weight: raw.weight,
                attrs: raw.attrs.clone(),
            };
            edges.push(EdgeRecord {
                source: src,
                target: dst,
                weight: raw.weight,
                attrs: raw.attrs,
            });
            edges.push(rev);
        } else {
            edges.push(EdgeRecord {
                source: src,
                target: dst,
                weight: raw.weight,
                attrs: raw.attrs,
            });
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

/// Read a Pajek `.net` graph from a string slice.
pub fn read_pajek_str(input: &str) -> Result<GraphData, IoError> {
    read_pajek(input.as_bytes())
}

fn write_pajek_token<W: Write>(out: &mut W, s: &str, force_quote: bool) -> Result<(), IoError> {
    let needs_quote = force_quote
        || s.is_empty()
        || s.bytes()
            .any(|b| b.is_ascii_whitespace() || b == b'"' || b == b'\\');
    if !needs_quote {
        out.write_all(s.as_bytes())?;
        return Ok(());
    }
    out.write_all(b"\"")?;
    for ch in s.chars() {
        match ch {
            '"' => out.write_all(b"\\\"")?,
            '\\' => out.write_all(b"\\\\")?,
            '\n' | '\r' => out.write_all(b" ")?,
            c => {
                let mut tmp = [0u8; 4];
                out.write_all(c.encode_utf8(&mut tmp).as_bytes())?;
            }
        }
    }
    out.write_all(b"\"")?;
    Ok(())
}

/// Write a [`GraphData`] in canonical Pajek `.net` format.
pub fn write_pajek<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let (ids, id_map) = data.canonical_node_index();
    for &id in &ids {
        if id.contains('\n') || id.contains('\r') {
            return Err(IoError::parse(
                FMT,
                0,
                "Pajek node ID cannot contain newline or carriage return characters",
            ));
        }
    }
    for edge in &data.edges {
        if let Some(w) = edge.effective_weight()
            && !w.is_finite()
        {
            return Err(IoError::parse(
                FMT,
                0,
                format!("non-finite edge weight '{w}' cannot be written to Pajek"),
            ));
        }
    }

    let mut out = BufWriter::new(writer);

    writeln!(out, "*Vertices {}", ids.len())?;
    for (idx, &id) in ids.iter().enumerate() {
        write!(out, "{} ", idx + 1)?;
        write_pajek_token(&mut out, id, true)?;
        out.write_all(b"\n")?;
    }

    if data.directed {
        writeln!(out, "*Arcs")?;
    } else {
        writeln!(out, "*Edges")?;
    }

    for edge in &data.edges {
        let u = id_map[edge.source.as_str()] + 1;
        let v = id_map[edge.target.as_str()] + 1;
        if let Some(w) = edge.effective_weight() {
            writeln!(out, "{u} {v} {}", format_f64(w))?;
        } else {
            writeln!(out, "{u} {v}")?;
        }
    }

    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical Pajek `.net` [`String`].
pub fn write_pajek_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(data.nodes.len() * 16 + data.edges.len() * 16);
    write_pajek(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("pajek output is always valid UTF-8"))
}
