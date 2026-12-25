use std::collections::{BTreeMap, HashMap};
use std::io::{BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64};
use crate::xml::{parse_xml, write_xml_attr, write_xml_text};

const FMT: &str = "graphml";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyTarget {
    Graph,
    Node,
    Edge,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyType {
    Boolean,
    Int,
    Long,
    Float,
    Double,
    String,
}

impl KeyType {
    fn as_graphml_str(self) -> &'static str {
        match self {
            Self::Boolean => "boolean",
            Self::Int => "int",
            Self::Long => "long",
            Self::Float => "float",
            Self::Double => "double",
            Self::String => "string",
        }
    }

    fn merge(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::Int | Self::Long, Self::Int | Self::Long) => Self::Long,
            (
                Self::Int | Self::Long | Self::Float | Self::Double,
                Self::Int | Self::Long | Self::Float | Self::Double,
            ) => Self::Double,
            _ => Self::String,
        }
    }

    fn from_value(v: &AttrValue) -> Self {
        match v {
            AttrValue::Bool(_) => Self::Boolean,
            AttrValue::Int(_) => Self::Long,
            AttrValue::Float(_) => Self::Double,
            AttrValue::Str(_) => Self::String,
        }
    }
}

#[derive(Clone, Debug)]
struct KeyDef {
    target: KeyTarget,
    name: String,
    ty: KeyType,
    default: Option<AttrValue>,
}

fn parse_typed_value(
    raw: &str,
    ty: KeyType,
    line: usize,
) -> Result<AttrValue, IoError> {
    let trimmed = raw.trim();
    match ty {
        KeyType::Boolean => match trimmed.to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(AttrValue::Bool(true)),
            "false" | "0" => Ok(AttrValue::Bool(false)),
            _ => Err(IoError::parse(
                FMT,
                line,
                format!("invalid GraphML boolean value '{trimmed}'"),
            )),
        },
        KeyType::Int | KeyType::Long => {
            let v: i64 = trimmed.parse().map_err(|_| {
                IoError::parse(FMT, line, format!("invalid GraphML integer value '{trimmed}'"))
            })?;
            Ok(AttrValue::Int(v))
        }
        KeyType::Float | KeyType::Double => {
            let v: f64 = trimmed.parse().map_err(|_| {
                IoError::parse(FMT, line, format!("invalid GraphML float value '{trimmed}'"))
            })?;
            if !v.is_finite() {
                return Err(IoError::parse(
                    FMT,
                    line,
                    format!("non-finite GraphML float value '{trimmed}'"),
                ));
            }
            Ok(AttrValue::Float(if v == 0.0 { 0.0 } else { v }))
        }
        KeyType::String => Ok(AttrValue::Str(raw.to_owned())),
    }
}

/// Read a GraphML document from any reader.
pub fn read_graphml<R: Read>(mut reader: R) -> Result<GraphData, IoError> {
    let mut input = String::new();
    reader.read_to_string(&mut input)?;
    read_graphml_str(&input)
}

/// Read a GraphML document from a string slice.
///
/// Per-edge `directed="true"|"false"` overrides `<graph edgedefault="...">`. When a graph
/// contains both directed and undirected edges, the graph is promoted to directed and each
/// undirected non-loop edge `(u, v)` is expanded into reciprocal arcs `(u, v)` and `(v, u)`.
pub fn read_graphml_str(input: &str) -> Result<GraphData, IoError> {
    let root = parse_xml(input, FMT)?;
    if root.local_name() != "graphml" {
        return Err(IoError::parse(
            FMT,
            root.line,
            format!("expected <graphml> root element, found <{}>", root.tag),
        ));
    }

    let mut keys: HashMap<String, KeyDef> = HashMap::new();
    let mut graph_elem = None;

    for child in &root.children {
        match child.local_name() {
            "key" => {
                let id = child
                    .attr("id")
                    .ok_or_else(|| IoError::parse(FMT, child.line, "<key> missing 'id' attribute"))?;
                let target = match child.attr("for").unwrap_or("all") {
                    "graph" => KeyTarget::Graph,
                    "node" => KeyTarget::Node,
                    "edge" => KeyTarget::Edge,
                    "all" => KeyTarget::All,
                    other => {
                        return Err(IoError::parse(
                            FMT,
                            child.line,
                            format!("unsupported <key for=\"{other}\">"),
                        ));
                    }
                };
                let name = child.attr("attr.name").unwrap_or(id).to_owned();
                let ty = match child.attr("attr.type").unwrap_or("string") {
                    "boolean" => KeyType::Boolean,
                    "int" => KeyType::Int,
                    "long" => KeyType::Long,
                    "float" => KeyType::Float,
                    "double" => KeyType::Double,
                    "string" => KeyType::String,
                    other => {
                        return Err(IoError::parse(
                            FMT,
                            child.line,
                            format!("unsupported <key attr.type=\"{other}\">"),
                        ));
                    }
                };
                let mut default_val = None;
                for sub in &child.children {
                    if sub.local_name() == "default" {
                        default_val = Some(parse_typed_value(&sub.text, ty, sub.line)?);
                    }
                }
                keys.insert(
                    id.to_owned(),
                    KeyDef {
                        target,
                        name,
                        ty,
                        default: default_val,
                    },
                );
            }
            "graph" if graph_elem.is_none() => {
                graph_elem = Some(child);
            }
            _ => {}
        }
    }

    let graph = graph_elem
        .ok_or_else(|| IoError::parse(FMT, root.line, "missing <graph> element in <graphml>"))?;

    let default_directed = match graph.attr("edgedefault") {
        Some("directed") => true,
        Some("undirected") => false,
        Some(other) => {
            return Err(IoError::parse(
                FMT,
                graph.line,
                format!("invalid edgedefault=\"{other}\"; expected 'directed' or 'undirected'"),
            ));
        }
        None => {
            return Err(IoError::parse(
                FMT,
                graph.line,
                "<graph> missing required 'edgedefault' attribute",
            ));
        }
    };

    // Pre-collect default attributes by target for fast O(1) application.
    let mut graph_defaults: Vec<(&str, &AttrValue)> = Vec::new();
    let mut node_defaults: Vec<(&str, &AttrValue)> = Vec::new();
    let mut edge_defaults: Vec<(&str, &AttrValue)> = Vec::new();
    for def in keys.values() {
        if let Some(ref val) = def.default {
            match def.target {
                KeyTarget::Graph => graph_defaults.push((&def.name, val)),
                KeyTarget::Node => node_defaults.push((&def.name, val)),
                KeyTarget::Edge => edge_defaults.push((&def.name, val)),
                KeyTarget::All => {
                    graph_defaults.push((&def.name, val));
                    node_defaults.push((&def.name, val));
                    edge_defaults.push((&def.name, val));
                }
            }
        }
    }

    let mut data = GraphData::new(default_directed);
    for (k, v) in &graph_defaults {
        data.graph_attrs.insert((*k).to_owned(), (*v).clone());
    }

    let mut seen_nodes: HashMap<String, usize> = HashMap::new();
    let mut raw_edges: Vec<(EdgeRecord, bool)> = Vec::new();

    for child in &graph.children {
        match child.local_name() {
            "data" => {
                let key_id = child.attr("key").ok_or_else(|| {
                    IoError::parse(FMT, child.line, "<data> missing 'key' attribute")
                })?;
                let (attr_name, val) = if let Some(def) = keys.get(key_id) {
                    (def.name.clone(), parse_typed_value(&child.text, def.ty, child.line)?)
                } else {
                    (key_id.to_owned(), AttrValue::Str(child.text.clone()))
                };
                if attr_name == "name"
                    && let AttrValue::Str(ref s) = val
                {
                    data.name = Some(s.clone());
                } else {
                    data.graph_attrs.insert(attr_name, val);
                }
            }
            "node" => {
                let id = child.attr("id").ok_or_else(|| {
                    IoError::parse(FMT, child.line, "<node> missing 'id' attribute")
                })?;
                let mut attrs = BTreeMap::new();
                for (k, v) in &node_defaults {
                    attrs.insert((*k).to_owned(), (*v).clone());
                }
                for sub in &child.children {
                    if sub.local_name() == "data" {
                        let key_id = sub.attr("key").ok_or_else(|| {
                            IoError::parse(FMT, sub.line, "<data> missing 'key' attribute")
                        })?;
                        let (attr_name, val) = if let Some(def) = keys.get(key_id) {
                            (def.name.clone(), parse_typed_value(&sub.text, def.ty, sub.line)?)
                        } else {
                            (key_id.to_owned(), AttrValue::Str(sub.text.clone()))
                        };
                        attrs.insert(attr_name, val);
                    }
                }
                if let Some(&idx) = seen_nodes.get(id) {
                    for (k, v) in attrs {
                        data.nodes[idx].attrs.insert(k, v);
                    }
                } else {
                    let idx = data.nodes.len();
                    seen_nodes.insert(id.to_owned(), idx);
                    data.nodes.push(NodeRecord {
                        id: id.to_owned(),
                        attrs,
                    });
                }
            }
            "edge" => {
                let source = child.attr("source").ok_or_else(|| {
                    IoError::parse(FMT, child.line, "<edge> missing 'source' attribute")
                })?;
                let target = child.attr("target").ok_or_else(|| {
                    IoError::parse(FMT, child.line, "<edge> missing 'target' attribute")
                })?;
                let edge_directed = match child.attr("directed") {
                    None => default_directed,
                    Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" => true,
                        "false" | "0" => false,
                        _ => {
                            return Err(IoError::parse(
                                FMT,
                                child.line,
                                format!(
                                    "invalid <edge directed=\"{raw}\">; expected 'true' or 'false'"
                                ),
                            ));
                        }
                    },
                };
                let mut weight = None;
                let mut attrs = BTreeMap::new();
                for (k, v) in &edge_defaults {
                    if *k == "weight"
                        && let Some(w) = v.as_f64()
                    {
                        weight = Some(w);
                    } else {
                        attrs.insert((*k).to_owned(), (*v).clone());
                    }
                }
                for sub in &child.children {
                    if sub.local_name() == "data" {
                        let key_id = sub.attr("key").ok_or_else(|| {
                            IoError::parse(FMT, sub.line, "<data> missing 'key' attribute")
                        })?;
                        let (attr_name, val) = if let Some(def) = keys.get(key_id) {
                            (def.name.clone(), parse_typed_value(&sub.text, def.ty, sub.line)?)
                        } else {
                            (key_id.to_owned(), AttrValue::Str(sub.text.clone()))
                        };
                        if attr_name == "weight" {
                            if let Some(w) = val.as_f64() {
                                weight = Some(w);
                                attrs.remove("weight");
                            } else {
                                attrs.insert(attr_name, val);
                            }
                        } else {
                            attrs.insert(attr_name, val);
                        }
                    }
                }
                for ep in [source, target] {
                    if !seen_nodes.contains_key(ep) {
                        let idx = data.nodes.len();
                        seen_nodes.insert(ep.to_owned(), idx);
                        data.nodes.push(NodeRecord::new(ep));
                    }
                }
                raw_edges.push((
                    EdgeRecord {
                        source: source.to_owned(),
                        target: target.to_owned(),
                        weight,
                        attrs,
                    },
                    edge_directed,
                ));
            }
            _ => {}
        }
    }

    if !raw_edges.is_empty() {
        let any_directed = raw_edges.iter().any(|(_, d)| *d);
        data.directed = any_directed;
        data.edges.reserve(raw_edges.len());
        for (edge, edge_directed) in raw_edges {
            if any_directed && !edge_directed && edge.source != edge.target {
                let rev = EdgeRecord {
                    source: edge.target.clone(),
                    target: edge.source.clone(),
                    weight: edge.weight,
                    attrs: edge.attrs.clone(),
                };
                data.edges.push(edge);
                data.edges.push(rev);
            } else {
                data.edges.push(edge);
            }
        }
    }

    if data.name.is_none()
        && let Some(AttrValue::Str(s)) = data.graph_attrs.remove("name")
    {
        data.name = Some(s);
    }

    Ok(data)
}

/// Write a [`GraphData`] in canonical, NetworkX- and Gephi-compatible GraphML XML format.
pub fn write_graphml<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let mut out = BufWriter::new(writer);

    // Collect deterministic key schemas (sorted by attribute name within graph/node/edge).
    let mut graph_key_types: BTreeMap<&str, KeyType> = BTreeMap::new();
    if data.name.is_some() {
        graph_key_types.insert("name", KeyType::String);
    }
    for (k, v) in &data.graph_attrs {
        let ty = KeyType::from_value(v);
        graph_key_types
            .entry(k.as_str())
            .and_modify(|e| *e = e.merge(ty))
            .or_insert(ty);
    }

    let mut node_key_types: BTreeMap<&str, KeyType> = BTreeMap::new();
    for node in &data.nodes {
        for (k, v) in &node.attrs {
            let ty = KeyType::from_value(v);
            node_key_types
                .entry(k.as_str())
                .and_modify(|e| *e = e.merge(ty))
                .or_insert(ty);
        }
    }

    let mut edge_key_types: BTreeMap<&str, KeyType> = BTreeMap::new();
    for edge in &data.edges {
        if edge.weight.is_some() {
            edge_key_types
                .entry("weight")
                .and_modify(|e| *e = e.merge(KeyType::Double))
                .or_insert(KeyType::Double);
        }
        for (k, v) in &edge.attrs {
            let ty = KeyType::from_value(v);
            edge_key_types
                .entry(k.as_str())
                .and_modify(|e| *e = e.merge(ty))
                .or_insert(ty);
        }
    }

    let mut next_id = 0usize;
    let mut graph_key_ids: HashMap<&str, String> = HashMap::with_capacity(graph_key_types.len());
    let mut node_key_ids: HashMap<&str, String> = HashMap::with_capacity(node_key_types.len());
    let mut edge_key_ids: HashMap<&str, String> = HashMap::with_capacity(edge_key_types.len());

    out.write_all(b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")?;
    out.write_all(
        b"<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\" \
          xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
          xsi:schemaLocation=\"http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd\">\n",
    )?;

    for (&name, &ty) in &graph_key_types {
        let id = format!("d{next_id}");
        next_id += 1;
        out.write_all(b"  <key id=\"")?;
        out.write_all(id.as_bytes())?;
        out.write_all(b"\" for=\"graph\" attr.name=\"")?;
        write_xml_attr(&mut out, name)?;
        out.write_all(b"\" attr.type=\"")?;
        out.write_all(ty.as_graphml_str().as_bytes())?;
        out.write_all(b"\"/>\n")?;
        graph_key_ids.insert(name, id);
    }
    for (&name, &ty) in &node_key_types {
        let id = format!("d{next_id}");
        next_id += 1;
        out.write_all(b"  <key id=\"")?;
        out.write_all(id.as_bytes())?;
        out.write_all(b"\" for=\"node\" attr.name=\"")?;
        write_xml_attr(&mut out, name)?;
        out.write_all(b"\" attr.type=\"")?;
        out.write_all(ty.as_graphml_str().as_bytes())?;
        out.write_all(b"\"/>\n")?;
        node_key_ids.insert(name, id);
    }
    for (&name, &ty) in &edge_key_types {
        let id = format!("d{next_id}");
        next_id += 1;
        out.write_all(b"  <key id=\"")?;
        out.write_all(id.as_bytes())?;
        out.write_all(b"\" for=\"edge\" attr.name=\"")?;
        write_xml_attr(&mut out, name)?;
        out.write_all(b"\" attr.type=\"")?;
        out.write_all(ty.as_graphml_str().as_bytes())?;
        out.write_all(b"\"/>\n")?;
        edge_key_ids.insert(name, id);
    }

    let edgedefault = if data.directed {
        "directed"
    } else {
        "undirected"
    };
    writeln!(out, "  <graph edgedefault=\"{edgedefault}\">")?;

    if let Some(ref name) = data.name {
        let kid = &graph_key_ids["name"];
        out.write_all(b"    <data key=\"")?;
        out.write_all(kid.as_bytes())?;
        out.write_all(b"\">")?;
        write_xml_text(&mut out, name)?;
        out.write_all(b"</data>\n")?;
    }
    for (k, v) in &data.graph_attrs {
        if k == "name" && data.name.is_some() {
            continue;
        }
        let kid = &graph_key_ids[k.as_str()];
        write_data_elem(&mut out, kid, v)?;
    }

    // Emit declared nodes plus any undeclared edge endpoints.
    let mut emitted_nodes: HashMap<&str, ()> = HashMap::with_capacity(data.nodes.len());
    for node in &data.nodes {
        emitted_nodes.insert(node.id.as_str(), ());
        out.write_all(b"    <node id=\"")?;
        write_xml_attr(&mut out, &node.id)?;
        if node.attrs.is_empty() {
            out.write_all(b"\"/>\n")?;
        } else {
            out.write_all(b"\">\n")?;
            for (k, v) in &node.attrs {
                let kid = &node_key_ids[k.as_str()];
                write_data_elem_indented(&mut out, kid, v)?;
            }
            out.write_all(b"    </node>\n")?;
        }
    }
    for edge in &data.edges {
        for ep in [edge.source.as_str(), edge.target.as_str()] {
            if !emitted_nodes.contains_key(ep) {
                emitted_nodes.insert(ep, ());
                out.write_all(b"    <node id=\"")?;
                write_xml_attr(&mut out, ep)?;
                out.write_all(b"\"/>\n")?;
            }
        }
    }

    for edge in &data.edges {
        out.write_all(b"    <edge source=\"")?;
        write_xml_attr(&mut out, &edge.source)?;
        out.write_all(b"\" target=\"")?;
        write_xml_attr(&mut out, &edge.target)?;
        if edge.weight.is_none() && edge.attrs.is_empty() {
            out.write_all(b"\"/>\n")?;
        } else {
            out.write_all(b"\">\n")?;
            if let Some(w) = edge.weight {
                let kid = &edge_key_ids["weight"];
                out.write_all(b"      <data key=\"")?;
                out.write_all(kid.as_bytes())?;
                out.write_all(b"\">")?;
                out.write_all(format_f64(w).as_bytes())?;
                out.write_all(b"</data>\n")?;
            }
            for (k, v) in &edge.attrs {
                if k == "weight" && edge.weight.is_some() {
                    continue;
                }
                let kid = &edge_key_ids[k.as_str()];
                write_data_elem_indented(&mut out, kid, v)?;
            }
            out.write_all(b"    </edge>\n")?;
        }
    }

    out.write_all(b"  </graph>\n</graphml>\n")?;
    out.flush()?;
    Ok(())
}

fn write_data_elem<W: Write>(out: &mut W, key_id: &str, val: &AttrValue) -> Result<(), IoError> {
    out.write_all(b"    <data key=\"")?;
    out.write_all(key_id.as_bytes())?;
    out.write_all(b"\">")?;
    match val {
        AttrValue::Str(s) => write_xml_text(out, s)?,
        other => out.write_all(other.to_canonical_string().as_bytes())?,
    }
    out.write_all(b"</data>\n")?;
    Ok(())
}

fn write_data_elem_indented<W: Write>(
    out: &mut W,
    key_id: &str,
    val: &AttrValue,
) -> Result<(), IoError> {
    out.write_all(b"      <data key=\"")?;
    out.write_all(key_id.as_bytes())?;
    out.write_all(b"\">")?;
    match val {
        AttrValue::Str(s) => write_xml_text(out, s)?,
        other => out.write_all(other.to_canonical_string().as_bytes())?,
    }
    out.write_all(b"</data>\n")?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical GraphML XML [`String`].
pub fn write_graphml_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(512 + data.nodes.len() * 64 + data.edges.len() * 64);
    write_graphml(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("graphml output is always valid UTF-8"))
}
