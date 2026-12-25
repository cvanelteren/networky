use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufWriter, Read, Write};

use crate::error::IoError;
use crate::json::{JsonValue, json_to_compact_string, parse_json, write_json_string};
use crate::model::{AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64_with_decimal};

const FMT: &str = "json_nodelink";

/// Options for writing NetworkX node-link JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JsonNodeLinkOptions {
    /// Edge array field name (`"edges"` for NetworkX 3.5+/3.6, `"links"` for NetworkX 3.4).
    pub edges_key: &'static str,
    /// Pretty-print with 2-space indentation when `true`, compact single-line when `false`.
    pub pretty: bool,
}

impl Default for JsonNodeLinkOptions {
    fn default() -> Self {
        Self {
            edges_key: "edges",
            pretty: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonIdKind {
    Str,
    Int,
    Float,
    Bool,
}

impl JsonIdKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Str => "string",
            Self::Int => "integer",
            Self::Float => "float",
            Self::Bool => "boolean",
        }
    }
}

fn json_to_typed_id(val: &JsonValue, field: &str) -> Result<(String, JsonIdKind), IoError> {
    match val {
        JsonValue::Str(s) => Ok((s.clone(), JsonIdKind::Str)),
        JsonValue::Int(i) => Ok((i.to_string(), JsonIdKind::Int)),
        JsonValue::BigInt(raw) => Ok((raw.clone(), JsonIdKind::Int)),
        JsonValue::Float(f) => Ok((f.to_string(), JsonIdKind::Float)),
        JsonValue::Bool(b) => Ok((
            if *b { "true" } else { "false" }.to_owned(),
            JsonIdKind::Bool,
        )),
        _ => Err(IoError::parse(
            FMT,
            1,
            format!("node-link '{field}' must be a scalar string, integer, float, or bool"),
        )),
    }
}

fn register_typed_id(
    seen_kinds: &mut HashMap<String, JsonIdKind>,
    id: &str,
    kind: JsonIdKind,
) -> Result<(), IoError> {
    if let Some(&prev) = seen_kinds.get(id) {
        if prev != kind {
            return Err(IoError::parse(
                FMT,
                1,
                format!(
                    "node-link ID collision: distinct JSON types ({} and {}) both normalize to '{id}'",
                    prev.as_str(),
                    kind.as_str()
                ),
            ));
        }
    } else {
        seen_kinds.insert(id.to_owned(), kind);
    }
    Ok(())
}

fn json_to_attr(val: &JsonValue) -> Option<AttrValue> {
    match val {
        JsonValue::Null => None,
        JsonValue::Bool(b) => Some(AttrValue::Bool(*b)),
        JsonValue::Int(i) => Some(AttrValue::Int(*i)),
        JsonValue::BigInt(raw) => Some(AttrValue::Str(raw.clone())),
        JsonValue::Float(f) => Some(AttrValue::Float(*f)),
        JsonValue::Str(s) => Some(AttrValue::Str(s.clone())),
        JsonValue::Array(_) | JsonValue::Object(_) => {
            Some(AttrValue::Str(json_to_compact_string(val)))
        }
    }
}

fn write_json_f64<W: Write>(out: &mut W, f: f64) -> Result<(), IoError> {
    if !f.is_finite() {
        return Err(IoError::parse(
            FMT,
            0,
            format!("non-finite float '{f}' is not valid JSON"),
        ));
    }
    out.write_all(format_f64_with_decimal(f).as_bytes())?;
    Ok(())
}

fn write_attr_json<W: Write>(out: &mut W, val: &AttrValue) -> Result<(), IoError> {
    match val {
        AttrValue::Bool(b) => out.write_all(if *b { b"true" } else { b"false" })?,
        AttrValue::Int(i) => write!(out, "{i}")?,
        AttrValue::Float(f) => write_json_f64(out, *f)?,
        AttrValue::Str(s) => write_json_string(out, s)?,
    }
    Ok(())
}

/// Read a NetworkX node-link JSON document (supports both `"edges"` and `"links"` edge keys)
/// from any reader.
pub fn read_json_nodelink<R: Read>(mut reader: R) -> Result<GraphData, IoError> {
    let mut input = String::new();
    reader.read_to_string(&mut input)?;
    read_json_nodelink_str(&input)
}

/// Read a NetworkX node-link JSON document from a string slice.
pub fn read_json_nodelink_str(input: &str) -> Result<GraphData, IoError> {
    let root = parse_json(input)?;
    let JsonValue::Object(mut obj) = root else {
        return Err(IoError::parse(
            FMT,
            1,
            "node-link JSON root must be a JSON object",
        ));
    };

    let directed = match obj.remove("directed") {
        Some(JsonValue::Bool(b)) => b,
        None => false,
        Some(_) => {
            return Err(IoError::parse(
                FMT,
                1,
                "node-link 'directed' field must be a boolean",
            ));
        }
    };

    if let Some(mg) = obj.remove("multigraph")
        && !matches!(mg, JsonValue::Bool(_))
    {
        return Err(IoError::parse(
            FMT,
            1,
            "node-link 'multigraph' field must be a boolean",
        ));
    }

    let mut data = GraphData::new(directed);

    if let Some(graph_val) = obj.remove("graph") {
        let JsonValue::Object(gmap) = graph_val else {
            return Err(IoError::parse(
                FMT,
                1,
                "node-link 'graph' field must be a JSON object",
            ));
        };
        for (k, v) in gmap {
            if k == "name"
                && let JsonValue::Str(s) = v
            {
                data.name = Some(s);
            } else if let Some(attr) = json_to_attr(&v) {
                data.graph_attrs.insert(k, attr);
            }
        }
    }

    let nodes_val = obj
        .remove("nodes")
        .ok_or_else(|| IoError::parse(FMT, 1, "node-link JSON missing required 'nodes' array"))?;
    let JsonValue::Array(node_arr) = nodes_val else {
        return Err(IoError::parse(FMT, 1, "node-link 'nodes' must be a JSON array"));
    };

    let mut seen_nodes: HashMap<String, usize> = HashMap::with_capacity(node_arr.len());
    let mut seen_id_kinds: HashMap<String, JsonIdKind> = HashMap::with_capacity(node_arr.len());
    data.nodes.reserve(node_arr.len());

    for item in node_arr {
        let JsonValue::Object(mut nmap) = item else {
            return Err(IoError::parse(
                FMT,
                1,
                "each entry in node-link 'nodes' must be a JSON object",
            ));
        };
        let id_val = nmap
            .remove("id")
            .ok_or_else(|| IoError::parse(FMT, 1, "node object missing required 'id' field"))?;
        let (id, id_kind) = json_to_typed_id(&id_val, "id")?;
        register_typed_id(&mut seen_id_kinds, &id, id_kind)?;
        let mut attrs = BTreeMap::new();
        for (k, v) in nmap {
            if let Some(attr) = json_to_attr(&v) {
                attrs.insert(k, attr);
            }
        }
        if let Some(&idx) = seen_nodes.get(&id) {
            for (k, v) in attrs {
                data.nodes[idx].attrs.insert(k, v);
            }
        } else {
            let idx = data.nodes.len();
            seen_nodes.insert(id.clone(), idx);
            data.nodes.push(NodeRecord { id, attrs });
        }
    }

    // Accept both NetworkX 3.5+ ("edges") and NetworkX 3.4 ("links").
    let edges_val = obj
        .remove("edges")
        .or_else(|| obj.remove("links"))
        .ok_or_else(|| {
            IoError::parse(
                FMT,
                1,
                "node-link JSON missing required 'edges' (or 'links') array",
            )
        })?;
    let JsonValue::Array(edge_arr) = edges_val else {
        return Err(IoError::parse(
            FMT,
            1,
            "node-link 'edges'/'links' must be a JSON array",
        ));
    };

    data.edges.reserve(edge_arr.len());
    for item in edge_arr {
        let JsonValue::Object(mut emap) = item else {
            return Err(IoError::parse(
                FMT,
                1,
                "each entry in node-link 'edges'/'links' must be a JSON object",
            ));
        };
        let src_val = emap
            .remove("source")
            .ok_or_else(|| IoError::parse(FMT, 1, "edge object missing required 'source' field"))?;
        let tgt_val = emap
            .remove("target")
            .ok_or_else(|| IoError::parse(FMT, 1, "edge object missing required 'target' field"))?;
        let (source, src_kind) = json_to_typed_id(&src_val, "source")?;
        let (target, tgt_kind) = json_to_typed_id(&tgt_val, "target")?;
        register_typed_id(&mut seen_id_kinds, &source, src_kind)?;
        register_typed_id(&mut seen_id_kinds, &target, tgt_kind)?;

        let mut weight = None;
        let mut attrs = BTreeMap::new();
        for (k, v) in emap {
            if k == "weight" {
                match v {
                    JsonValue::Float(f) => weight = Some(f),
                    JsonValue::Int(i) => weight = Some(i as f64),
                    JsonValue::BigInt(raw) => {
                        let f: f64 = raw.parse().map_err(|_| {
                            IoError::parse(FMT, 1, format!("invalid numeric weight '{raw}'"))
                        })?;
                        if !f.is_finite() {
                            return Err(IoError::parse(
                                FMT,
                                1,
                                format!("non-finite numeric weight '{raw}'"),
                            ));
                        }
                        weight = Some(if f == 0.0 { 0.0 } else { f });
                    }
                    other => {
                        if let Some(attr) = json_to_attr(&other) {
                            attrs.insert(k, attr);
                        }
                    }
                }
            } else if let Some(attr) = json_to_attr(&v) {
                attrs.insert(k, attr);
            }
        }

        for ep in [&source, &target] {
            if !seen_nodes.contains_key(ep) {
                let idx = data.nodes.len();
                seen_nodes.insert(ep.clone(), idx);
                data.nodes.push(NodeRecord::new(ep.clone()));
            }
        }

        data.edges.push(EdgeRecord {
            source,
            target,
            weight,
            attrs,
        });
    }

    Ok(data)
}

/// Write a [`GraphData`] in canonical NetworkX 3.5+ JSON node-link format (`"edges"` key,
/// pretty-printed with sorted attribute keys).
pub fn write_json_nodelink<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    write_json_nodelink_with_options(writer, data, &JsonNodeLinkOptions::default())
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum EdgeKeyTag {
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    Str(String),
}

impl EdgeKeyTag {
    fn from_attr(v: &AttrValue) -> Self {
        match v {
            AttrValue::Bool(b) => Self::Bool(*b),
            AttrValue::Int(i) => Self::Int(*i),
            AttrValue::Float(f) => {
                let norm = if *f == 0.0 { 0.0 } else { *f };
                Self::FloatBits(norm.to_bits())
            }
            AttrValue::Str(s) => Self::Str(s.clone()),
        }
    }
}

fn canonical_pair<'a>(directed: bool, src: &'a str, dst: &'a str) -> (&'a str, &'a str) {
    if directed || src <= dst {
        (src, dst)
    } else {
        (dst, src)
    }
}

/// Detect parallel edges and, if present, compute unique NetworkX-compatible `"key"` values per edge.
fn resolve_multigraph_keys(data: &GraphData) -> Option<Vec<AttrValue>> {
    let mut seen_pairs: HashSet<(&str, &str)> = HashSet::with_capacity(data.edges.len());
    let mut has_parallel = false;
    for edge in &data.edges {
        let pair = canonical_pair(data.directed, &edge.source, &edge.target);
        if !seen_pairs.insert(pair) {
            has_parallel = true;
            break;
        }
    }
    if !has_parallel {
        return None;
    }

    let mut used_keys: HashMap<(&str, &str), HashSet<EdgeKeyTag>> =
        HashMap::with_capacity(seen_pairs.len());
    let mut assigned: Vec<Option<AttrValue>> = vec![None; data.edges.len()];

    // Pass 1: preserve existing unique `"key"` attributes on edges.
    for (idx, edge) in data.edges.iter().enumerate() {
        if let Some(existing_key) = edge.attrs.get("key") {
            let pair = canonical_pair(data.directed, &edge.source, &edge.target);
            let tag = EdgeKeyTag::from_attr(existing_key);
            if used_keys.entry(pair).or_default().insert(tag) {
                assigned[idx] = Some(existing_key.clone());
            }
        }
    }

    // Pass 2: assign smallest unused non-negative integer key per endpoint pair.
    let mut next_id: HashMap<(&str, &str), i64> = HashMap::with_capacity(used_keys.len());
    let mut out = Vec::with_capacity(data.edges.len());
    for (idx, edge) in data.edges.iter().enumerate() {
        if let Some(k) = assigned[idx].take() {
            out.push(k);
        } else {
            let pair = canonical_pair(data.directed, &edge.source, &edge.target);
            let used = used_keys.entry(pair).or_default();
            let counter = next_id.entry(pair).or_insert(0);
            while !used.insert(EdgeKeyTag::Int(*counter)) {
                *counter += 1;
            }
            let k = *counter;
            *counter += 1;
            out.push(AttrValue::Int(k));
        }
    }
    Some(out)
}

/// Write a [`GraphData`] in NetworkX JSON node-link format with custom [`JsonNodeLinkOptions`],
/// streaming directly to the writer without building an intermediate JSON DOM.
pub fn write_json_nodelink_with_options<W: Write>(
    writer: W,
    data: &GraphData,
    options: &JsonNodeLinkOptions,
) -> Result<(), IoError> {
    let multigraph_keys = resolve_multigraph_keys(data);
    let is_multigraph = multigraph_keys.is_some();

    let mut out = BufWriter::new(writer);
    let pretty = options.pretty;
    let sep_kv: &[u8] = if pretty { b": " } else { b":" };

    // Top-level keys in canonical alphabetical order:
    //   "directed", <edges_key> ("edges"), "graph", "multigraph", "nodes"
    // Note: "edges" sorts before "graph", whereas "links" sorts after "graph".
    let edges_before_graph = options.edges_key < "graph";
    let edges_before_multigraph = options.edges_key < "multigraph";
    let edges_before_nodes = options.edges_key < "nodes";

    let write_nl = |out: &mut BufWriter<W>, indent: &[u8]| -> Result<(), IoError> {
        if pretty {
            out.write_all(b"\n")?;
            out.write_all(indent)?;
        }
        Ok(())
    };

    out.write_all(b"{")?;

    // 1. "directed"
    write_nl(&mut out, b"  ")?;
    out.write_all(b"\"directed\"")?;
    out.write_all(sep_kv)?;
    out.write_all(if data.directed { b"true" } else { b"false" })?;

    if edges_before_graph {
        out.write_all(b",")?;
        write_nl(&mut out, b"  ")?;
        write_edges_field(
            &mut out,
            data,
            options.edges_key,
            multigraph_keys.as_deref(),
            pretty,
        )?;
    }

    // 2. "graph"
    out.write_all(b",")?;
    write_nl(&mut out, b"  ")?;
    out.write_all(b"\"graph\"")?;
    out.write_all(sep_kv)?;
    write_graph_attrs_obj(&mut out, data, pretty)?;

    if !edges_before_graph && edges_before_multigraph {
        out.write_all(b",")?;
        write_nl(&mut out, b"  ")?;
        write_edges_field(
            &mut out,
            data,
            options.edges_key,
            multigraph_keys.as_deref(),
            pretty,
        )?;
    }

    // 3. "multigraph"
    out.write_all(b",")?;
    write_nl(&mut out, b"  ")?;
    out.write_all(b"\"multigraph\"")?;
    out.write_all(sep_kv)?;
    out.write_all(if is_multigraph { b"true" } else { b"false" })?;

    if !edges_before_multigraph && edges_before_nodes {
        out.write_all(b",")?;
        write_nl(&mut out, b"  ")?;
        write_edges_field(
            &mut out,
            data,
            options.edges_key,
            multigraph_keys.as_deref(),
            pretty,
        )?;
    }

    // 4. "nodes"
    out.write_all(b",")?;
    write_nl(&mut out, b"  ")?;
    write_nodes_field(&mut out, data, pretty)?;

    if !edges_before_nodes {
        out.write_all(b",")?;
        write_nl(&mut out, b"  ")?;
        write_edges_field(
            &mut out,
            data,
            options.edges_key,
            multigraph_keys.as_deref(),
            pretty,
        )?;
    }

    if pretty {
        out.write_all(b"\n")?;
    }
    out.write_all(b"}\n")?;
    out.flush()?;
    Ok(())
}

fn write_graph_attrs_obj<W: Write>(
    out: &mut W,
    data: &GraphData,
    pretty: bool,
) -> Result<(), IoError> {
    let has_any = data.name.is_some() || !data.graph_attrs.is_empty();
    if !has_any {
        out.write_all(b"{}")?;
        return Ok(());
    }
    let sep_kv: &[u8] = if pretty { b": " } else { b":" };
    out.write_all(b"{")?;
    let mut first = true;
    let mut name_written = false;
    for (k, v) in &data.graph_attrs {
        if let Some(ref name) = data.name
            && !name_written
            && k.as_str() >= "name"
        {
            if !first {
                out.write_all(b",")?;
            }
            if pretty {
                out.write_all(b"\n    ")?;
            }
            out.write_all(b"\"name\"")?;
            out.write_all(sep_kv)?;
            write_json_string(out, name)?;
            first = false;
            name_written = true;
            if k == "name" {
                continue;
            }
        }
        if !first {
            out.write_all(b",")?;
        }
        if pretty {
            out.write_all(b"\n    ")?;
        }
        write_json_string(out, k)?;
        out.write_all(sep_kv)?;
        write_attr_json(out, v)?;
        first = false;
    }
    if let Some(ref name) = data.name
        && !name_written
    {
        if !first {
            out.write_all(b",")?;
        }
        if pretty {
            out.write_all(b"\n    ")?;
        }
        out.write_all(b"\"name\"")?;
        out.write_all(sep_kv)?;
        write_json_string(out, name)?;
    }
    if pretty {
        out.write_all(b"\n  ")?;
    }
    out.write_all(b"}")?;
    Ok(())
}

fn write_nodes_field<W: Write>(
    out: &mut W,
    data: &GraphData,
    pretty: bool,
) -> Result<(), IoError> {
    let sep_kv: &[u8] = if pretty { b": " } else { b":" };
    out.write_all(b"\"nodes\"")?;
    out.write_all(sep_kv)?;

    let mut emitted: HashMap<&str, ()> = HashMap::with_capacity(data.nodes.len());
    let mut extra_nodes: Vec<&str> = Vec::new();
    for node in &data.nodes {
        emitted.insert(node.id.as_str(), ());
    }
    for edge in &data.edges {
        for ep in [edge.source.as_str(), edge.target.as_str()] {
            if !emitted.contains_key(ep) {
                emitted.insert(ep, ());
                extra_nodes.push(ep);
            }
        }
    }

    if data.nodes.is_empty() && extra_nodes.is_empty() {
        out.write_all(b"[]")?;
        return Ok(());
    }

    out.write_all(b"[")?;
    let mut first_node = true;
    for node in &data.nodes {
        if !first_node {
            out.write_all(b",")?;
        }
        first_node = false;
        if pretty {
            out.write_all(b"\n    {")?;
        } else {
            out.write_all(b"{")?;
        }
        let mut first_kv = true;
        let mut id_written = false;
        for (k, v) in &node.attrs {
            if !id_written && k.as_str() >= "id" {
                if !first_kv {
                    out.write_all(b",")?;
                }
                if pretty {
                    out.write_all(b"\n      ")?;
                }
                out.write_all(b"\"id\"")?;
                out.write_all(sep_kv)?;
                write_json_string(out, &node.id)?;
                first_kv = false;
                id_written = true;
                if k == "id" {
                    continue;
                }
            }
            if !first_kv {
                out.write_all(b",")?;
            }
            if pretty {
                out.write_all(b"\n      ")?;
            }
            write_json_string(out, k)?;
            out.write_all(sep_kv)?;
            write_attr_json(out, v)?;
            first_kv = false;
        }
        if !id_written {
            if !first_kv {
                out.write_all(b",")?;
            }
            if pretty {
                out.write_all(b"\n      ")?;
            }
            out.write_all(b"\"id\"")?;
            out.write_all(sep_kv)?;
            write_json_string(out, &node.id)?;
        }
        if pretty {
            out.write_all(b"\n    }")?;
        } else {
            out.write_all(b"}")?;
        }
    }
    for ep in extra_nodes {
        if !first_node {
            out.write_all(b",")?;
        }
        first_node = false;
        if pretty {
            out.write_all(b"\n    {\n      \"id\": ")?;
            write_json_string(out, ep)?;
            out.write_all(b"\n    }")?;
        } else {
            out.write_all(b"{\"id\":")?;
            write_json_string(out, ep)?;
            out.write_all(b"}")?;
        }
    }
    if pretty {
        out.write_all(b"\n  ")?;
    }
    out.write_all(b"]")?;
    Ok(())
}

fn write_edges_field<W: Write>(
    out: &mut W,
    data: &GraphData,
    edges_key: &str,
    multigraph_keys: Option<&[AttrValue]>,
    pretty: bool,
) -> Result<(), IoError> {
    let sep_kv: &[u8] = if pretty { b": " } else { b":" };
    write_json_string(out, edges_key)?;
    out.write_all(sep_kv)?;
    if data.edges.is_empty() {
        out.write_all(b"[]")?;
        return Ok(());
    }
    out.write_all(b"[")?;
    for (idx, edge) in data.edges.iter().enumerate() {
        if idx > 0 {
            out.write_all(b",")?;
        }
        if pretty {
            out.write_all(b"\n    {")?;
        } else {
            out.write_all(b"{")?;
        }
        // Emit edge fields in canonical alphabetical order ("key", "source", "target", "weight", and attrs).
        let mg_key = multigraph_keys.map(|keys| &keys[idx]);
        let mut first_kv = true;
        let mut key_written = mg_key.is_none();
        let mut src_written = false;
        let mut tgt_written = false;
        let mut w_written = edge.weight.is_none();

        let write_sep = |out: &mut W, first: &mut bool| -> Result<(), IoError> {
            if !*first {
                out.write_all(b",")?;
            }
            *first = false;
            if pretty {
                out.write_all(b"\n      ")?;
            }
            Ok(())
        };

        for (k, v) in &edge.attrs {
            if !key_written && k.as_str() >= "key" {
                write_sep(out, &mut first_kv)?;
                out.write_all(b"\"key\"")?;
                out.write_all(sep_kv)?;
                write_attr_json(out, mg_key.unwrap())?;
                key_written = true;
                if k == "key" {
                    continue;
                }
            }
            if !src_written && k.as_str() >= "source" {
                write_sep(out, &mut first_kv)?;
                out.write_all(b"\"source\"")?;
                out.write_all(sep_kv)?;
                write_json_string(out, &edge.source)?;
                src_written = true;
                if k == "source" {
                    continue;
                }
            }
            if !tgt_written && k.as_str() >= "target" {
                write_sep(out, &mut first_kv)?;
                out.write_all(b"\"target\"")?;
                out.write_all(sep_kv)?;
                write_json_string(out, &edge.target)?;
                tgt_written = true;
                if k == "target" {
                    continue;
                }
            }
            if !w_written && k.as_str() >= "weight" {
                write_sep(out, &mut first_kv)?;
                out.write_all(b"\"weight\"")?;
                out.write_all(sep_kv)?;
                write_json_f64(out, edge.weight.unwrap())?;
                w_written = true;
                if k == "weight" {
                    continue;
                }
            }
            write_sep(out, &mut first_kv)?;
            write_json_string(out, k)?;
            out.write_all(sep_kv)?;
            write_attr_json(out, v)?;
        }
        if !key_written {
            write_sep(out, &mut first_kv)?;
            out.write_all(b"\"key\"")?;
            out.write_all(sep_kv)?;
            write_attr_json(out, mg_key.unwrap())?;
        }
        if !src_written {
            write_sep(out, &mut first_kv)?;
            out.write_all(b"\"source\"")?;
            out.write_all(sep_kv)?;
            write_json_string(out, &edge.source)?;
        }
        if !tgt_written {
            write_sep(out, &mut first_kv)?;
            out.write_all(b"\"target\"")?;
            out.write_all(sep_kv)?;
            write_json_string(out, &edge.target)?;
        }
        if !w_written {
            write_sep(out, &mut first_kv)?;
            out.write_all(b"\"weight\"")?;
            out.write_all(sep_kv)?;
            write_json_f64(out, edge.weight.unwrap())?;
        }

        if pretty {
            out.write_all(b"\n    }")?;
        } else {
            out.write_all(b"}")?;
        }
    }
    if pretty {
        out.write_all(b"\n  ")?;
    }
    out.write_all(b"]")?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical NetworkX JSON node-link [`String`].
pub fn write_json_nodelink_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(256 + data.nodes.len() * 48 + data.edges.len() * 64);
    write_json_nodelink(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("json_nodelink output is always valid UTF-8"))
}
