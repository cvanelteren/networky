use std::collections::{BTreeMap, HashMap};
use std::io::{BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64};
use crate::xml::{parse_xml, write_xml_attr};

const FMT: &str = "gexf";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GexfType {
    Boolean,
    Integer,
    Long,
    Float,
    Double,
    String,
}

impl GexfType {
    fn as_gexf_str(self) -> &'static str {
        match self {
            Self::Boolean => "boolean",
            Self::Integer => "integer",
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
            (Self::Integer | Self::Long, Self::Integer | Self::Long) => Self::Long,
            (
                Self::Integer | Self::Long | Self::Float | Self::Double,
                Self::Integer | Self::Long | Self::Float | Self::Double,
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
struct GexfAttrDef {
    title: String,
    ty: GexfType,
    default: Option<AttrValue>,
}

fn parse_gexf_value(raw: &str, ty: GexfType, line: usize) -> Result<AttrValue, IoError> {
    let trimmed = raw.trim();
    match ty {
        GexfType::Boolean => match trimmed.to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(AttrValue::Bool(true)),
            "false" | "0" => Ok(AttrValue::Bool(false)),
            _ => Err(IoError::parse(
                FMT,
                line,
                format!("invalid GEXF boolean value '{trimmed}'"),
            )),
        },
        GexfType::Integer | GexfType::Long => {
            let v: i64 = trimmed.parse().map_err(|_| {
                IoError::parse(FMT, line, format!("invalid GEXF integer value '{trimmed}'"))
            })?;
            Ok(AttrValue::Int(v))
        }
        GexfType::Float | GexfType::Double => {
            let v: f64 = trimmed.parse().map_err(|_| {
                IoError::parse(FMT, line, format!("invalid GEXF float value '{trimmed}'"))
            })?;
            if !v.is_finite() {
                return Err(IoError::parse(
                    FMT,
                    line,
                    format!("non-finite GEXF float value '{trimmed}'"),
                ));
            }
            Ok(AttrValue::Float(if v == 0.0 { 0.0 } else { v }))
        }
        GexfType::String => Ok(AttrValue::Str(raw.to_owned())),
    }
}

/// Read a Gephi GEXF 1.2 / 1.3 document from any reader.
pub fn read_gexf<R: Read>(mut reader: R) -> Result<GraphData, IoError> {
    let mut input = String::new();
    reader.read_to_string(&mut input)?;
    read_gexf_str(&input)
}

/// Read a Gephi GEXF 1.2 / 1.3 document from a string slice.
///
/// Per-edge `type="directed"|"undirected"|"mutual"` overrides `<graph defaultedgetype="...">`.
/// When a graph contains both directed and undirected/mutual edges, the graph is promoted to
/// directed and each undirected/mutual non-loop edge `(u, v)` is expanded into reciprocal arcs
/// `(u, v)` and `(v, u)`.
pub fn read_gexf_str(input: &str) -> Result<GraphData, IoError> {
    let root = parse_xml(input, FMT)?;
    if root.local_name() != "gexf" {
        return Err(IoError::parse(
            FMT,
            root.line,
            format!("expected <gexf> root element, found <{}>", root.tag),
        ));
    }

    let graph = root
        .children
        .iter()
        .find(|c| c.local_name() == "graph")
        .ok_or_else(|| IoError::parse(FMT, root.line, "missing <graph> element in <gexf>"))?;

    let default_directed = match graph.attr("defaultedgetype").unwrap_or("undirected") {
        "directed" => true,
        "undirected" | "mutual" => false,
        other => {
            return Err(IoError::parse(
                FMT,
                graph.line,
                format!("unsupported GEXF defaultedgetype=\"{other}\""),
            ));
        }
    };

    let mut data = GraphData::new(default_directed);
    if let Some(name) = graph.attr("name")
        && !name.is_empty()
    {
        data.name = Some(name.to_owned());
    }

    let mut node_defs: HashMap<String, GexfAttrDef> = HashMap::new();
    let mut edge_defs: HashMap<String, GexfAttrDef> = HashMap::new();

    // First pass: collect <attributes> declarations (may appear in any order).
    for child in &graph.children {
        if child.local_name() == "attributes" {
            let target_map = match child.attr("class") {
                Some("node") => &mut node_defs,
                Some("edge") => &mut edge_defs,
                Some(other) => {
                    return Err(IoError::parse(
                        FMT,
                        child.line,
                        format!("unsupported GEXF <attributes class=\"{other}\">"),
                    ));
                }
                None => {
                    return Err(IoError::parse(
                        FMT,
                        child.line,
                        "<attributes> missing 'class' attribute",
                    ));
                }
            };
            for attr_el in &child.children {
                if attr_el.local_name() != "attribute" {
                    continue;
                }
                let id = attr_el.attr("id").ok_or_else(|| {
                    IoError::parse(FMT, attr_el.line, "<attribute> missing 'id'")
                })?;
                let title = attr_el.attr("title").unwrap_or(id).to_owned();
                let ty = match attr_el
                    .attr("type")
                    .unwrap_or("string")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "boolean" => GexfType::Boolean,
                    "integer" | "int" => GexfType::Integer,
                    "long" => GexfType::Long,
                    "float" => GexfType::Float,
                    "double" => GexfType::Double,
                    "string" | "anyuri" | "liststring" => GexfType::String,
                    other => {
                        return Err(IoError::parse(
                            FMT,
                            attr_el.line,
                            format!("unsupported GEXF attribute type '{other}'"),
                        ));
                    }
                };
                let mut default_val = None;
                for sub in &attr_el.children {
                    if sub.local_name() == "default" {
                        default_val = Some(parse_gexf_value(&sub.text, ty, sub.line)?);
                    }
                }
                target_map.insert(
                    id.to_owned(),
                    GexfAttrDef {
                        title,
                        ty,
                        default: default_val,
                    },
                );
            }
        }
    }

    let mut seen_nodes: HashMap<String, usize> = HashMap::new();
    let mut raw_edges: Vec<(EdgeRecord, bool)> = Vec::new();

    // Second pass: read <nodes> and <edges>.
    for child in &graph.children {
        match child.local_name() {
            "nodes" => {
                for node_el in &child.children {
                    if node_el.local_name() != "node" {
                        continue;
                    }
                    let id = node_el.attr("id").ok_or_else(|| {
                        IoError::parse(FMT, node_el.line, "<node> missing 'id' attribute")
                    })?;
                    let mut attrs = BTreeMap::new();
                    for def in node_defs.values() {
                        if let Some(ref dv) = def.default {
                            attrs.insert(def.title.clone(), dv.clone());
                        }
                    }
                    if let Some(label) = node_el.attr("label")
                        && label != id
                    {
                        attrs.insert("label".to_owned(), AttrValue::Str(label.to_owned()));
                    }
                    for sub in &node_el.children {
                        if sub.local_name() == "attvalues" {
                            for av in &sub.children {
                                if av.local_name() != "attvalue" {
                                    continue;
                                }
                                let key_id = av
                                    .attr("for")
                                    .or_else(|| av.attr("id"))
                                    .ok_or_else(|| {
                                        IoError::parse(
                                            FMT,
                                            av.line,
                                            "<attvalue> missing 'for' attribute",
                                        )
                                    })?;
                                let raw_val = av.attr("value").ok_or_else(|| {
                                    IoError::parse(
                                        FMT,
                                        av.line,
                                        "<attvalue> missing 'value' attribute",
                                    )
                                })?;
                                let (name, val) = if let Some(def) = node_defs.get(key_id) {
                                    (
                                        def.title.clone(),
                                        parse_gexf_value(raw_val, def.ty, av.line)?,
                                    )
                                } else {
                                    (key_id.to_owned(), AttrValue::Str(raw_val.to_owned()))
                                };
                                attrs.insert(name, val);
                            }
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
            }
            "edges" => {
                for edge_el in &child.children {
                    if edge_el.local_name() != "edge" {
                        continue;
                    }
                    let source = edge_el.attr("source").ok_or_else(|| {
                        IoError::parse(FMT, edge_el.line, "<edge> missing 'source' attribute")
                    })?;
                    let target = edge_el.attr("target").ok_or_else(|| {
                        IoError::parse(FMT, edge_el.line, "<edge> missing 'target' attribute")
                    })?;
                    let edge_directed = match edge_el.attr("type") {
                        None => default_directed,
                        Some("directed") => true,
                        Some("undirected" | "mutual") => false,
                        Some(other) => {
                            return Err(IoError::parse(
                                FMT,
                                edge_el.line,
                                format!("unsupported GEXF <edge type=\"{other}\">"),
                            ));
                        }
                    };
                    let mut weight = if let Some(w_str) = edge_el.attr("weight") {
                        let w: f64 = w_str.trim().parse().map_err(|_| {
                            IoError::parse(
                                FMT,
                                edge_el.line,
                                format!("invalid GEXF edge weight '{w_str}'"),
                            )
                        })?;
                        if !w.is_finite() {
                            return Err(IoError::parse(
                                FMT,
                                edge_el.line,
                                format!("non-finite GEXF edge weight '{w_str}'"),
                            ));
                        }
                        Some(if w == 0.0 { 0.0 } else { w })
                    } else {
                        None
                    };

                    let mut attrs = BTreeMap::new();
                    for def in edge_defs.values() {
                        if let Some(ref dv) = def.default {
                            if def.title == "weight" {
                                if weight.is_none()
                                    && let Some(w) = dv.as_f64()
                                {
                                    weight = Some(w);
                                }
                            } else {
                                attrs.insert(def.title.clone(), dv.clone());
                            }
                        }
                    }

                    if let Some(label) = edge_el.attr("label") {
                        attrs.insert("label".to_owned(), AttrValue::Str(label.to_owned()));
                    }

                    for sub in &edge_el.children {
                        if sub.local_name() == "attvalues" {
                            for av in &sub.children {
                                if av.local_name() != "attvalue" {
                                    continue;
                                }
                                let key_id = av
                                    .attr("for")
                                    .or_else(|| av.attr("id"))
                                    .ok_or_else(|| {
                                        IoError::parse(
                                            FMT,
                                            av.line,
                                            "<attvalue> missing 'for' attribute",
                                        )
                                    })?;
                                let raw_val = av.attr("value").ok_or_else(|| {
                                    IoError::parse(
                                        FMT,
                                        av.line,
                                        "<attvalue> missing 'value' attribute",
                                    )
                                })?;
                                let (name, val) = if let Some(def) = edge_defs.get(key_id) {
                                    (
                                        def.title.clone(),
                                        parse_gexf_value(raw_val, def.ty, av.line)?,
                                    )
                                } else {
                                    (key_id.to_owned(), AttrValue::Str(raw_val.to_owned()))
                                };
                                if name == "weight" {
                                    if let Some(w) = val.as_f64() {
                                        weight = Some(w);
                                        attrs.remove("weight");
                                    } else {
                                        attrs.insert(name, val);
                                    }
                                } else {
                                    attrs.insert(name, val);
                                }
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

    Ok(data)
}

/// Write a [`GraphData`] in canonical GEXF 1.2 XML format (compatible with Gephi 1.2/1.3 and
/// NetworkX 3.5).
pub fn write_gexf<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let mut out = BufWriter::new(writer);

    let mut node_key_types: BTreeMap<&str, GexfType> = BTreeMap::new();
    for node in &data.nodes {
        for (k, v) in &node.attrs {
            if k == "label" && matches!(v, AttrValue::Str(_)) {
                continue;
            }
            let ty = GexfType::from_value(v);
            node_key_types
                .entry(k.as_str())
                .and_modify(|e| *e = e.merge(ty))
                .or_insert(ty);
        }
    }

    let mut edge_key_types: BTreeMap<&str, GexfType> = BTreeMap::new();
    for edge in &data.edges {
        for (k, v) in &edge.attrs {
            if k == "weight" && edge.weight.is_some() {
                continue;
            }
            let ty = GexfType::from_value(v);
            edge_key_types
                .entry(k.as_str())
                .and_modify(|e| *e = e.merge(ty))
                .or_insert(ty);
        }
    }

    let mut next_id = 0usize;
    let mut node_key_ids: HashMap<&str, String> = HashMap::with_capacity(node_key_types.len());
    let mut edge_key_ids: HashMap<&str, String> = HashMap::with_capacity(edge_key_types.len());

    out.write_all(b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")?;
    out.write_all(
        b"<gexf xmlns=\"http://www.gexf.net/1.2draft\" \
          xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
          xsi:schemaLocation=\"http://www.gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd\" \
          version=\"1.2\">\n",
    )?;
    out.write_all(b"  <meta>\n    <creator>networky-io</creator>\n  </meta>\n")?;

    let edge_type = if data.directed {
        "directed"
    } else {
        "undirected"
    };
    out.write_all(b"  <graph defaultedgetype=\"")?;
    out.write_all(edge_type.as_bytes())?;
    out.write_all(b"\" mode=\"static\"")?;
    if let Some(ref name) = data.name {
        out.write_all(b" name=\"")?;
        write_xml_attr(&mut out, name)?;
        out.write_all(b"\"")?;
    }
    out.write_all(b">\n")?;

    if !node_key_types.is_empty() {
        out.write_all(b"    <attributes class=\"node\" mode=\"static\">\n")?;
        for (&title, &ty) in &node_key_types {
            let id = next_id.to_string();
            next_id += 1;
            out.write_all(b"      <attribute id=\"")?;
            out.write_all(id.as_bytes())?;
            out.write_all(b"\" title=\"")?;
            write_xml_attr(&mut out, title)?;
            out.write_all(b"\" type=\"")?;
            out.write_all(ty.as_gexf_str().as_bytes())?;
            out.write_all(b"\"/>\n")?;
            node_key_ids.insert(title, id);
        }
        out.write_all(b"    </attributes>\n")?;
    }

    if !edge_key_types.is_empty() {
        out.write_all(b"    <attributes class=\"edge\" mode=\"static\">\n")?;
        for (&title, &ty) in &edge_key_types {
            let id = next_id.to_string();
            next_id += 1;
            out.write_all(b"      <attribute id=\"")?;
            out.write_all(id.as_bytes())?;
            out.write_all(b"\" title=\"")?;
            write_xml_attr(&mut out, title)?;
            out.write_all(b"\" type=\"")?;
            out.write_all(ty.as_gexf_str().as_bytes())?;
            out.write_all(b"\"/>\n")?;
            edge_key_ids.insert(title, id);
        }
        out.write_all(b"    </attributes>\n")?;
    }

    // Nodes
    out.write_all(b"    <nodes>\n")?;
    let mut emitted_nodes: HashMap<&str, ()> = HashMap::with_capacity(data.nodes.len());
    for node in &data.nodes {
        emitted_nodes.insert(node.id.as_str(), ());
        let label = node
            .attrs
            .get("label")
            .and_then(AttrValue::as_str)
            .unwrap_or(node.id.as_str());
        let has_attvalues = node
            .attrs
            .iter()
            .any(|(k, v)| !(k == "label" && matches!(v, AttrValue::Str(_))));

        out.write_all(b"      <node id=\"")?;
        write_xml_attr(&mut out, &node.id)?;
        out.write_all(b"\" label=\"")?;
        write_xml_attr(&mut out, label)?;
        if !has_attvalues {
            out.write_all(b"\"/>\n")?;
        } else {
            out.write_all(b"\">\n        <attvalues>\n")?;
            for (k, v) in &node.attrs {
                if k == "label" && matches!(v, AttrValue::Str(_)) {
                    continue;
                }
                let kid = &node_key_ids[k.as_str()];
                out.write_all(b"          <attvalue for=\"")?;
                out.write_all(kid.as_bytes())?;
                out.write_all(b"\" value=\"")?;
                match v {
                    AttrValue::Str(s) => write_xml_attr(&mut out, s)?,
                    other => out.write_all(other.to_canonical_string().as_bytes())?,
                }
                out.write_all(b"\"/>\n")?;
            }
            out.write_all(b"        </attvalues>\n      </node>\n")?;
        }
    }
    for edge in &data.edges {
        for ep in [edge.source.as_str(), edge.target.as_str()] {
            if !emitted_nodes.contains_key(ep) {
                emitted_nodes.insert(ep, ());
                out.write_all(b"      <node id=\"")?;
                write_xml_attr(&mut out, ep)?;
                out.write_all(b"\" label=\"")?;
                write_xml_attr(&mut out, ep)?;
                out.write_all(b"\"/>\n")?;
            }
        }
    }
    out.write_all(b"    </nodes>\n")?;

    // Edges
    out.write_all(b"    <edges>\n")?;
    for (idx, edge) in data.edges.iter().enumerate() {
        let has_attvalues = edge
            .attrs
            .keys()
            .any(|k| !(k == "weight" && edge.weight.is_some()));

        out.write_all(b"      <edge id=\"")?;
        out.write_all(idx.to_string().as_bytes())?;
        out.write_all(b"\" source=\"")?;
        write_xml_attr(&mut out, &edge.source)?;
        out.write_all(b"\" target=\"")?;
        write_xml_attr(&mut out, &edge.target)?;
        if let Some(w) = edge.weight {
            out.write_all(b"\" weight=\"")?;
            out.write_all(format_f64(w).as_bytes())?;
        }
        if !has_attvalues {
            out.write_all(b"\"/>\n")?;
        } else {
            out.write_all(b"\">\n        <attvalues>\n")?;
            for (k, v) in &edge.attrs {
                if k == "weight" && edge.weight.is_some() {
                    continue;
                }
                let kid = &edge_key_ids[k.as_str()];
                out.write_all(b"          <attvalue for=\"")?;
                out.write_all(kid.as_bytes())?;
                out.write_all(b"\" value=\"")?;
                match v {
                    AttrValue::Str(s) => write_xml_attr(&mut out, s)?,
                    other => out.write_all(other.to_canonical_string().as_bytes())?,
                }
                out.write_all(b"\"/>\n")?;
            }
            out.write_all(b"        </attvalues>\n      </edge>\n")?;
        }
    }
    out.write_all(b"    </edges>\n")?;

    out.write_all(b"  </graph>\n</gexf>\n")?;
    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical GEXF XML [`String`].
pub fn write_gexf_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(512 + data.nodes.len() * 64 + data.edges.len() * 64);
    write_gexf(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("gexf output is always valid UTF-8"))
}
