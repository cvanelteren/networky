use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64_with_decimal};
use crate::xml::unescape_xml;

const FMT: &str = "gml";
const MAX_GML_DEPTH: usize = 256;

#[derive(Clone, Debug)]
enum GmlToken {
    LBracket,
    RBracket,
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone, Debug)]
enum GmlValue {
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<(String, GmlValue)>),
}

fn tokenize_gml(input: &str) -> Result<Vec<(GmlToken, usize)>, IoError> {
    let src = input.strip_prefix('\u{feff}').unwrap_or(input);
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                line += 1;
            }
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'[' {
            tokens.push((GmlToken::LBracket, line));
            i += 1;
            continue;
        }
        if b == b']' {
            tokens.push((GmlToken::RBracket, line));
            i += 1;
            continue;
        }
        if b == b'"' {
            let start_line = line;
            i += 1;
            let mut raw = String::new();
            let mut closed = false;
            while i < len {
                let c = bytes[i];
                if c == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                if c == b'\n' {
                    line += 1;
                }
                let ch = src[i..].chars().next().unwrap();
                raw.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(IoError::parse(FMT, start_line, "unterminated GML string"));
            }
            let decoded = unescape_xml(&raw, FMT, start_line)?;
            tokens.push((GmlToken::Str(decoded), start_line));
            continue;
        }
        if b.is_ascii_digit() || b == b'-' || b == b'+' {
            let start = i;
            let tok_line = line;
            if b == b'-' || b == b'+' {
                i += 1;
            }
            let digit_start = i;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let mut is_float = false;
            if i < len && bytes[i] == b'.' {
                is_float = true;
                i += 1;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                let exp_digits = i;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exp_digits {
                    return Err(IoError::parse(FMT, tok_line, "invalid GML float exponent"));
                }
            }
            if i == digit_start {
                return Err(IoError::parse(
                    FMT,
                    tok_line,
                    format!("unexpected character '{}' in GML", b as char),
                ));
            }
            // Ensure number is not immediately glued to identifier chars.
            if i < len && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' || bytes[i] == b'.') {
                return Err(IoError::parse(
                    FMT,
                    tok_line,
                    format!("malformed numeric token starting at '{}'", &src[start..=i]),
                ));
            }
            let slice = &src[start..i];
            if is_float {
                let v: f64 = slice.parse().map_err(|_| {
                    IoError::parse(FMT, tok_line, format!("invalid GML float '{slice}'"))
                })?;
                if !v.is_finite() {
                    return Err(IoError::parse(
                        FMT,
                        tok_line,
                        format!("non-finite GML float '{slice}'"),
                    ));
                }
                tokens.push((GmlToken::Float(if v == 0.0 { 0.0 } else { v }), tok_line));
            } else {
                let v: i64 = slice.parse().map_err(|_| {
                    IoError::parse(FMT, tok_line, format!("invalid GML integer '{slice}'"))
                })?;
                tokens.push((GmlToken::Int(v), tok_line));
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            let tok_line = line;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push((GmlToken::Ident(src[start..i].to_owned()), tok_line));
            continue;
        }

        return Err(IoError::parse(
            FMT,
            line,
            format!("unexpected character '{}' in GML", b as char),
        ));
    }

    Ok(tokens)
}

struct GmlParser {
    tokens: Vec<(GmlToken, usize)>,
    pos: usize,
}

impl GmlParser {
    fn parse_kv_list(
        &mut self,
        stop_at_rbracket: bool,
        depth: usize,
    ) -> Result<Vec<(String, GmlValue)>, IoError> {
        if depth > MAX_GML_DEPTH {
            let line = self.current_line();
            return Err(IoError::parse(FMT, line, "GML nesting depth limit exceeded"));
        }
        let mut items = Vec::new();
        while self.pos < self.tokens.len() {
            match &self.tokens[self.pos] {
                (GmlToken::RBracket, line) => {
                    if stop_at_rbracket {
                        self.pos += 1;
                        return Ok(items);
                    }
                    return Err(IoError::parse(FMT, *line, "unexpected ']' at top level"));
                }
                (GmlToken::Ident(key), key_line) => {
                    let key = key.clone();
                    let key_line = *key_line;
                    self.pos += 1;
                    if self.pos >= self.tokens.len() {
                        return Err(IoError::parse(
                            FMT,
                            key_line,
                            format!("missing value for GML key '{key}'"),
                        ));
                    }
                    let val = match &self.tokens[self.pos] {
                        (GmlToken::Int(v), _) => {
                            let v = *v;
                            self.pos += 1;
                            GmlValue::Int(v)
                        }
                        (GmlToken::Float(v), _) => {
                            let v = *v;
                            self.pos += 1;
                            GmlValue::Float(v)
                        }
                        (GmlToken::Str(s), _) => {
                            let s = s.clone();
                            self.pos += 1;
                            GmlValue::Str(s)
                        }
                        (GmlToken::LBracket, _) => {
                            self.pos += 1;
                            let nested = self.parse_kv_list(true, depth + 1)?;
                            GmlValue::List(nested)
                        }
                        (_, vline) => {
                            return Err(IoError::parse(
                                FMT,
                                *vline,
                                format!("unexpected token as value for GML key '{key}'"),
                            ));
                        }
                    };
                    items.push((key, val));
                }
                (_, line) => {
                    return Err(IoError::parse(
                        FMT,
                        *line,
                        "expected GML key identifier",
                    ));
                }
            }
        }
        if stop_at_rbracket {
            return Err(IoError::parse(
                FMT,
                self.current_line(),
                "unterminated GML '[' block (missing ']')",
            ));
        }
        Ok(items)
    }

    fn current_line(&self) -> usize {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .map_or(1, |(_, l)| *l)
    }
}

fn gml_value_to_string(v: &GmlValue) -> Option<String> {
    match v {
        GmlValue::Int(i) => Some(i.to_string()),
        GmlValue::Float(f) => Some(format_f64_with_decimal(*f)),
        GmlValue::Str(s) => Some(s.clone()),
        GmlValue::List(_) => None,
    }
}

fn insert_gml_attrs(prefix: &str, items: &[(String, GmlValue)], out: &mut BTreeMap<String, AttrValue>) {
    for (k, v) in items {
        let full_key = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        match v {
            GmlValue::Int(i) => {
                out.insert(full_key, AttrValue::Int(*i));
            }
            GmlValue::Float(f) => {
                out.insert(full_key, AttrValue::Float(*f));
            }
            GmlValue::Str(s) => {
                out.insert(full_key, AttrValue::Str(s.clone()));
            }
            GmlValue::List(sub) => {
                insert_gml_attrs(&full_key, sub, out);
            }
        }
    }
}

/// Read a GML graph from any reader.
pub fn read_gml<R: Read>(mut reader: R) -> Result<GraphData, IoError> {
    let mut input = String::new();
    reader.read_to_string(&mut input)?;
    read_gml_str(&input)
}

/// Read a GML graph from a string slice.
pub fn read_gml_str(input: &str) -> Result<GraphData, IoError> {
    let tokens = tokenize_gml(input)?;
    if tokens.is_empty() {
        return Err(IoError::parse(FMT, 1, "empty GML input"));
    }
    let mut parser = GmlParser { tokens, pos: 0 };
    let top = parser.parse_kv_list(false, 0)?;

    let graph_items = top
        .into_iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("graph", GmlValue::List(items)) => Some(items),
            _ => None,
        })
        .ok_or_else(|| IoError::parse(FMT, 1, "missing top-level 'graph [ ... ]' block"))?;

    struct RawNode {
        gml_id: String,
        label: Option<String>,
        attrs: BTreeMap<String, AttrValue>,
    }

    struct RawEdge {
        source: String,
        target: String,
        weight: Option<f64>,
        attrs: BTreeMap<String, AttrValue>,
    }

    let mut directed = false;
    let mut name: Option<String> = None;
    let mut graph_attrs: BTreeMap<String, AttrValue> = BTreeMap::new();
    let mut raw_nodes: Vec<RawNode> = Vec::new();
    let mut raw_edges: Vec<RawEdge> = Vec::new();

    for (k, v) in graph_items {
        match k.as_str() {
            "directed" => match v {
                GmlValue::Int(0) => directed = false,
                GmlValue::Int(1) => directed = true,
                _ => {
                    return Err(IoError::parse(
                        FMT,
                        1,
                        "GML 'directed' attribute must be integer 0 or 1",
                    ));
                }
            },
            "name" => match v {
                GmlValue::Str(s) => name = Some(s),
                other => {
                    insert_gml_attrs("", &[("name".to_owned(), other)], &mut graph_attrs);
                }
            },
            "node" => {
                let GmlValue::List(fields) = v else {
                    return Err(IoError::parse(FMT, 1, "GML 'node' must be a '[ ... ]' block"));
                };
                let mut gml_id: Option<String> = None;
                let mut label: Option<String> = None;
                let mut attrs = BTreeMap::new();
                for (nk, nv) in fields {
                    match nk.as_str() {
                        "id" => {
                            gml_id = gml_value_to_string(&nv);
                        }
                        "label" => {
                            if let GmlValue::Str(s) = nv {
                                label = Some(s);
                            } else {
                                insert_gml_attrs("", &[(nk, nv)], &mut attrs);
                            }
                        }
                        _ => {
                            insert_gml_attrs("", &[(nk, nv)], &mut attrs);
                        }
                    }
                }
                let gml_id = gml_id.ok_or_else(|| {
                    IoError::parse(FMT, 1, "GML node block missing required 'id'")
                })?;
                raw_nodes.push(RawNode {
                    gml_id,
                    label,
                    attrs,
                });
            }
            "edge" => {
                let GmlValue::List(fields) = v else {
                    return Err(IoError::parse(FMT, 1, "GML 'edge' must be a '[ ... ]' block"));
                };
                let mut source: Option<String> = None;
                let mut target: Option<String> = None;
                let mut weight: Option<f64> = None;
                let mut attrs = BTreeMap::new();
                for (ek, ev) in fields {
                    match ek.as_str() {
                        "source" => source = gml_value_to_string(&ev),
                        "target" => target = gml_value_to_string(&ev),
                        "weight" => match ev {
                            GmlValue::Float(f) => weight = Some(f),
                            GmlValue::Int(i) => weight = Some(i as f64),
                            other => insert_gml_attrs("", &[(ek, other)], &mut attrs),
                        },
                        _ => insert_gml_attrs("", &[(ek, ev)], &mut attrs),
                    }
                }
                let source = source.ok_or_else(|| {
                    IoError::parse(FMT, 1, "GML edge block missing required 'source'")
                })?;
                let target = target.ok_or_else(|| {
                    IoError::parse(FMT, 1, "GML edge block missing required 'target'")
                })?;
                raw_edges.push(RawEdge {
                    source,
                    target,
                    weight,
                    attrs,
                });
            }
            _ => {
                insert_gml_attrs("", &[(k, v)], &mut graph_attrs);
            }
        }
    }

    // Match NetworkX `read_gml` semantics: if every node has a unique string `label`, use `label`
    // as the canonical `NodeRecord.id`. Otherwise use the GML `id` and retain `label` in attrs.
    let all_unique_labels = !raw_nodes.is_empty() && {
        let mut seen = HashSet::with_capacity(raw_nodes.len());
        raw_nodes.iter().all(|n| {
            n.label
                .as_deref()
                .is_some_and(|lbl| seen.insert(lbl))
        })
    };

    let mut gml_to_canonical: HashMap<String, String> = HashMap::with_capacity(raw_nodes.len());
    let mut nodes = Vec::with_capacity(raw_nodes.len());

    for mut rn in raw_nodes {
        let canonical = if all_unique_labels {
            rn.label.take().unwrap()
        } else {
            if let Some(lbl) = rn.label.take() {
                rn.attrs.insert("label".to_owned(), AttrValue::Str(lbl));
            }
            rn.gml_id.clone()
        };
        gml_to_canonical.insert(rn.gml_id, canonical.clone());
        nodes.push(NodeRecord {
            id: canonical,
            attrs: rn.attrs,
        });
    }

    let mut edges = Vec::with_capacity(raw_edges.len());
    for re in raw_edges {
        let source = gml_to_canonical
            .get(&re.source)
            .cloned()
            .unwrap_or(re.source);
        let target = gml_to_canonical
            .get(&re.target)
            .cloned()
            .unwrap_or(re.target);
        edges.push(EdgeRecord {
            source,
            target,
            weight: re.weight,
            attrs: re.attrs,
        });
    }

    Ok(GraphData {
        directed,
        name,
        graph_attrs,
        nodes,
        edges,
    })
}

/// Escape a string for GML using HTML numeric entities (`&#38;`, `&#34;`, `&#92;`, and `&#N;` for
/// control / non-ASCII chars), matching both the Himsolt GML spec and NetworkX `write_gml`.
fn write_gml_quoted<W: Write>(out: &mut W, s: &str) -> Result<(), IoError> {
    out.write_all(b"\"")?;
    for ch in s.chars() {
        let code = ch as u32;
        if ch == '&' {
            out.write_all(b"&#38;")?;
        } else if ch == '"' {
            out.write_all(b"&#34;")?;
        } else if ch == '\\' {
            out.write_all(b"&#92;")?;
        } else if !(32..=126).contains(&code) {
            write!(out, "&#{code};")?;
        } else {
            out.write_all(&[code as u8])?;
        }
    }
    out.write_all(b"\"")?;
    Ok(())
}

fn write_gml_attr<W: Write>(
    out: &mut W,
    indent: &str,
    key: &str,
    val: &AttrValue,
) -> Result<(), IoError> {
    out.write_all(indent.as_bytes())?;
    out.write_all(key.as_bytes())?;
    out.write_all(b" ")?;
    match val {
        AttrValue::Bool(b) => out.write_all(if *b { b"1" } else { b"0" })?,
        AttrValue::Int(i) => write!(out, "{i}")?,
        AttrValue::Float(f) => out.write_all(format_f64_with_decimal(*f).as_bytes())?,
        AttrValue::Str(s) => write_gml_quoted(out, s)?,
    }
    out.write_all(b"\n")?;
    Ok(())
}

fn is_valid_gml_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Write a [`GraphData`] in canonical, NetworkX-compatible GML format.
pub fn write_gml<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let (ids, id_map) = data.canonical_node_index();
    let mut node_attrs_by_idx: Vec<Option<&BTreeMap<String, AttrValue>>> = vec![None; ids.len()];
    for node in &data.nodes {
        if let Some(&idx) = id_map.get(node.id.as_str()) {
            node_attrs_by_idx[idx] = Some(&node.attrs);
        }
    }

    let mut out = BufWriter::new(writer);
    out.write_all(b"graph [\n")?;
    writeln!(out, "  directed {}", usize::from(data.directed))?;
    if let Some(ref name) = data.name {
        out.write_all(b"  name ")?;
        write_gml_quoted(&mut out, name)?;
        out.write_all(b"\n")?;
    }
    for (k, v) in &data.graph_attrs {
        if (k == "name" && data.name.is_some())
            || k == "directed"
            || k == "node"
            || k == "edge"
            || !is_valid_gml_key(k)
        {
            continue;
        }
        write_gml_attr(&mut out, "  ", k, v)?;
    }

    for (idx, &node_id) in ids.iter().enumerate() {
        out.write_all(b"  node [\n")?;
        writeln!(out, "    id {idx}")?;
        out.write_all(b"    label ")?;
        write_gml_quoted(&mut out, node_id)?;
        out.write_all(b"\n")?;
        if let Some(attrs) = node_attrs_by_idx[idx] {
            for (k, v) in attrs {
                if k == "id" || k == "label" || !is_valid_gml_key(k) {
                    continue;
                }
                write_gml_attr(&mut out, "    ", k, v)?;
            }
        }
        out.write_all(b"  ]\n")?;
    }

    for edge in &data.edges {
        let u = id_map[edge.source.as_str()];
        let v = id_map[edge.target.as_str()];
        out.write_all(b"  edge [\n")?;
        writeln!(out, "    source {u}")?;
        writeln!(out, "    target {v}")?;
        if let Some(w) = edge.weight {
            writeln!(out, "    weight {}", format_f64_with_decimal(w))?;
        }
        for (k, val) in &edge.attrs {
            if k == "source"
                || k == "target"
                || (k == "weight" && edge.weight.is_some())
                || !is_valid_gml_key(k)
            {
                continue;
            }
            write_gml_attr(&mut out, "    ", k, val)?;
        }
        out.write_all(b"  ]\n")?;
    }

    out.write_all(b"]\n")?;
    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical GML [`String`].
pub fn write_gml_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(256 + data.nodes.len() * 48 + data.edges.len() * 48);
    write_gml(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("gml output is always valid UTF-8"))
}
