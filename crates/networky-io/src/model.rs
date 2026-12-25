use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use networky::{DiNetwork, Network, NetworkError};

use crate::error::IoError;

/// Typed attribute value attached to a graph, node, or edge.
#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl AttrValue {
    /// Return the value as `f64` if it is [`AttrValue::Float`] or [`AttrValue::Int`].
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(v) => Some(v as f64),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    /// Return the value as `i64` if it is [`AttrValue::Int`].
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Bool(_) | Self::Float(_) | Self::Str(_) => None,
        }
    }

    /// Return the value as `&str` if it is [`AttrValue::Str`].
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Bool(_) | Self::Int(_) | Self::Float(_) => None,
        }
    }

    /// Return the value as `bool` if it is [`AttrValue::Bool`].
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::Int(_) | Self::Float(_) | Self::Str(_) => None,
        }
    }

    /// Format a canonical string representation of this value.
    pub fn to_canonical_string(&self) -> String {
        match self {
            Self::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
            Self::Int(i) => i.to_string(),
            Self::Float(v) => format_f64(*v),
            Self::Str(s) => s.clone(),
        }
    }
}

impl fmt::Display for AttrValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(b) => f.write_str(if *b { "true" } else { "false" }),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(v) => f.write_str(&format_f64(*v)),
            Self::Str(s) => f.write_str(s),
        }
    }
}

impl From<bool> for AttrValue {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for AttrValue {
    #[inline]
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for AttrValue {
    #[inline]
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<f64> for AttrValue {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<String> for AttrValue {
    #[inline]
    fn from(value: String) -> Self {
        Self::Str(value)
    }
}

impl From<&str> for AttrValue {
    #[inline]
    fn from(value: &str) -> Self {
        Self::Str(value.to_owned())
    }
}

/// Format an `f64` canonically (normalizing `-0.0` to `0.0`).
#[inline]
pub(crate) fn format_f64(v: f64) -> String {
    let normalized = if v == 0.0 { 0.0 } else { v };
    normalized.to_string()
}

/// Format an `f64` guaranteeing a decimal point or exponent so text formats
/// like GML and JSON preserve float type distinction from integers.
#[inline]
pub(crate) fn format_f64_with_decimal(v: f64) -> String {
    let normalized = if v == 0.0 { 0.0 } else { v };
    let mut s = normalized.to_string();
    if normalized.is_finite() && !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

/// Infer a typed [`AttrValue`] from an untyped string (used by schemaless formats
/// like CSV and DOT).
pub(crate) fn parse_inferred_attr(raw: &str) -> AttrValue {
    if raw == "true" {
        return AttrValue::Bool(true);
    }
    if raw == "false" {
        return AttrValue::Bool(false);
    }
    if !raw.is_empty() {
        let bytes = raw.as_bytes();
        let start = usize::from(bytes[0] == b'-' || bytes[0] == b'+');
        let rest = &bytes[start..];
        // Avoid interpreting leading-zero strings like "007" as integers.
        let looks_int = !rest.is_empty()
            && rest.iter().all(u8::is_ascii_digit)
            && (rest.len() == 1 || rest[0] != b'0');
        if looks_int && let Ok(i) = raw.parse::<i64>() {
            return AttrValue::Int(i);
        }
        let has_float_marker = rest.iter().any(|&b| b == b'.' || b == b'e' || b == b'E');
        if has_float_marker
            && let Ok(v) = raw.parse::<f64>()
            && v.is_finite()
        {
            return AttrValue::Float(if v == 0.0 { 0.0 } else { v });
        }
    }
    AttrValue::Str(raw.to_owned())
}

/// A node record in the canonical intermediate graph representation.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord {
    pub id: String,
    pub attrs: BTreeMap<String, AttrValue>,
}

impl NodeRecord {
    /// Create a node record with no attributes.
    #[inline]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            attrs: BTreeMap::new(),
        }
    }

    /// Insert an attribute and return `self` for chaining.
    #[inline]
    pub fn with_attr(mut self, key: impl Into<String>, value: impl Into<AttrValue>) -> Self {
        self.attrs.insert(key.into(), value.into());
        self
    }
}

/// An edge record in the canonical intermediate graph representation.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeRecord {
    pub source: String,
    pub target: String,
    pub weight: Option<f64>,
    pub attrs: BTreeMap<String, AttrValue>,
}

impl EdgeRecord {
    /// Create an unweighted edge record with no attributes.
    #[inline]
    pub fn new(source: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            weight: None,
            attrs: BTreeMap::new(),
        }
    }

    /// Create a weighted edge record with no extra attributes.
    #[inline]
    pub fn weighted(source: impl Into<String>, target: impl Into<String>, weight: f64) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            weight: Some(weight),
            attrs: BTreeMap::new(),
        }
    }

    /// Insert an attribute and return `self` for chaining.
    #[inline]
    pub fn with_attr(mut self, key: impl Into<String>, value: impl Into<AttrValue>) -> Self {
        self.attrs.insert(key.into(), value.into());
        self
    }

    /// Effective numeric weight from `self.weight` or `self.attrs["weight"]`.
    #[inline]
    pub fn effective_weight(&self) -> Option<f64> {
        self.weight
            .or_else(|| self.attrs.get("weight").and_then(AttrValue::as_f64))
    }
}

/// Options controlling how [`GraphData`] is converted into a simple undirected [`Network`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportOptions {
    /// When `true`, self-loops `(u, u)` are silently dropped instead of returning
    /// [`NetworkError::Loop`].
    pub allow_drop_self_loops: bool,
    /// When `true`, duplicate undirected edges `{u, v}` keep the first occurrence
    /// instead of returning [`NetworkError::Duplicate`].
    pub deduplicate_edges: bool,
}

impl ImportOptions {
    /// Strict import: reject self-loops and duplicate edges.
    #[inline]
    pub const fn strict() -> Self {
        Self {
            allow_drop_self_loops: false,
            deduplicate_edges: false,
        }
    }

    /// Permissive import: drop self-loops and deduplicate parallel/reciprocal edges.
    #[inline]
    pub const fn permissive() -> Self {
        Self {
            allow_drop_self_loops: true,
            deduplicate_edges: true,
        }
    }
}

pub(crate) type IndexedNodes = (Vec<NodeRecord>, Vec<String>, HashMap<String, u32>);

/// Canonical, format-independent intermediate graph representation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphData {
    pub directed: bool,
    pub name: Option<String>,
    pub graph_attrs: BTreeMap<String, AttrValue>,
    pub nodes: Vec<NodeRecord>,
    pub edges: Vec<EdgeRecord>,
}

impl GraphData {
    /// Create an empty graph.
    #[inline]
    pub fn new(directed: bool) -> Self {
        Self {
            directed,
            name: None,
            graph_attrs: BTreeMap::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Create an empty undirected graph.
    #[inline]
    pub fn undirected() -> Self {
        Self::new(false)
    }

    /// Create an empty directed graph.
    #[inline]
    pub fn directed() -> Self {
        Self::new(true)
    }

    /// Collect all node IDs in deterministic declared-first, then edge-endpoint first-seen order,
    /// returning `(node_records, id_list, id_to_index)`.
    pub(crate) fn indexed_nodes(&self) -> Result<IndexedNodes, IoError> {
        let estimated = self.nodes.len();
        let mut id_to_idx: HashMap<String, u32> = HashMap::with_capacity(estimated);
        let mut records: Vec<NodeRecord> = Vec::with_capacity(estimated);
        let mut ids: Vec<String> = Vec::with_capacity(estimated);

        for node in &self.nodes {
            if let Some(&idx) = id_to_idx.get(&node.id) {
                // Merge attributes deterministically if a node was declared more than once.
                for (k, v) in &node.attrs {
                    records[idx as usize].attrs.insert(k.clone(), v.clone());
                }
            } else {
                let idx = u32::try_from(records.len()).map_err(|_| NetworkError::TooLarge)?;
                id_to_idx.insert(node.id.clone(), idx);
                ids.push(node.id.clone());
                records.push(node.clone());
            }
        }

        for edge in &self.edges {
            for endpoint in [&edge.source, &edge.target] {
                if !id_to_idx.contains_key(endpoint) {
                    let idx = u32::try_from(records.len()).map_err(|_| NetworkError::TooLarge)?;
                    id_to_idx.insert(endpoint.clone(), idx);
                    ids.push(endpoint.clone());
                    records.push(NodeRecord::new(endpoint.clone()));
                }
            }
        }

        Ok((records, ids, id_to_idx))
    }

    /// Convert to a [`Network<NodeRecord, EdgeRecord>`] using strict [`ImportOptions`].
    ///
    /// Returns `(network, node_ids)` where `node_ids[i]` is the original string ID of internal
    /// node `i`.
    pub fn to_network(&self) -> Result<(Network<NodeRecord, EdgeRecord>, Vec<String>), IoError> {
        self.to_network_with_options(ImportOptions::strict())
    }

    /// Convert to a [`Network<NodeRecord, EdgeRecord>`] using the given [`ImportOptions`].
    pub fn to_network_with_options(
        &self,
        options: ImportOptions,
    ) -> Result<(Network<NodeRecord, EdgeRecord>, Vec<String>), IoError> {
        let (records, ids, id_to_idx) = self.indexed_nodes()?;
        let mut links: Vec<(u32, u32, EdgeRecord)> = Vec::with_capacity(self.edges.len());
        let mut seen: HashSet<u64> = if options.deduplicate_edges {
            HashSet::with_capacity(self.edges.len())
        } else {
            HashSet::new()
        };

        for edge in &self.edges {
            let u = id_to_idx[&edge.source];
            let v = id_to_idx[&edge.target];
            if u == v {
                if options.allow_drop_self_loops {
                    continue;
                }
                return Err(IoError::Network(NetworkError::Loop(u)));
            }
            if options.deduplicate_edges {
                let (a, b) = (u.min(v), u.max(v));
                let packed = (u64::from(a) << 32) | u64::from(b);
                if !seen.insert(packed) {
                    continue;
                }
            }
            links.push((u, v, edge.clone()));
        }

        let net = Network::from_parts(records, links)?;
        Ok((net, ids))
    }

    /// Convert to a weighted [`Network<String, f64>`] using strict [`ImportOptions`].
    pub fn to_weighted_network(
        &self,
        default_weight: f64,
    ) -> Result<(Network<String, f64>, Vec<String>), IoError> {
        self.to_weighted_network_with_options(default_weight, ImportOptions::strict())
    }

    /// Convert to a weighted [`Network<String, f64>`] using the given [`ImportOptions`].
    pub fn to_weighted_network_with_options(
        &self,
        default_weight: f64,
        options: ImportOptions,
    ) -> Result<(Network<String, f64>, Vec<String>), IoError> {
        let (_records, ids, id_to_idx) = self.indexed_nodes()?;
        let mut links: Vec<(u32, u32, f64)> = Vec::with_capacity(self.edges.len());
        let mut seen: HashSet<u64> = if options.deduplicate_edges {
            HashSet::with_capacity(self.edges.len())
        } else {
            HashSet::new()
        };

        for edge in &self.edges {
            let u = id_to_idx[&edge.source];
            let v = id_to_idx[&edge.target];
            if u == v {
                if options.allow_drop_self_loops {
                    continue;
                }
                return Err(IoError::Network(NetworkError::Loop(u)));
            }
            if options.deduplicate_edges {
                let (a, b) = (u.min(v), u.max(v));
                let packed = (u64::from(a) << 32) | u64::from(b);
                if !seen.insert(packed) {
                    continue;
                }
            }
            let w = edge.effective_weight().unwrap_or(default_weight);
            links.push((u, v, w));
        }

        let net = Network::from_parts(ids.clone(), links)?;
        Ok((net, ids))
    }

    /// Build a [`GraphData`] from a [`Network<N, E>`] with custom node and edge mappers.
    pub fn from_network<N, E>(
        net: &Network<N, E>,
        mut node_attrs: impl FnMut(u32, &N) -> (String, BTreeMap<String, AttrValue>),
        mut edge_attrs: impl FnMut(u32, u32, &E) -> (Option<f64>, BTreeMap<String, AttrValue>),
    ) -> Self {
        let n = net.node_count();
        let m = net.edge_count();
        let mut nodes = Vec::with_capacity(n);
        let mut node_ids = Vec::with_capacity(n);
        for (i, payload) in net.nodes().iter().enumerate() {
            let (id, attrs) = node_attrs(i as u32, payload);
            node_ids.push(id.clone());
            nodes.push(NodeRecord { id, attrs });
        }

        let mut edges = Vec::with_capacity(m);
        for (&(u, v), payload) in net.endpoints().iter().zip(net.edges().iter()) {
            let (weight, attrs) = edge_attrs(u, v, payload);
            edges.push(EdgeRecord {
                source: node_ids[u as usize].clone(),
                target: node_ids[v as usize].clone(),
                weight,
                attrs,
            });
        }

        Self {
            directed: false,
            name: None,
            graph_attrs: BTreeMap::new(),
            nodes,
            edges,
        }
    }

    /// Build an unweighted [`GraphData`] with stringified integer node IDs `"0".."n"` from a
    /// [`Network<N, E>`].
    pub fn from_unweighted_network<N, E>(net: &Network<N, E>) -> Self {
        let n = net.node_count();
        let m = net.edge_count();
        let mut nodes = Vec::with_capacity(n);
        for i in 0..n {
            nodes.push(NodeRecord::new(i.to_string()));
        }
        let mut edges = Vec::with_capacity(m);
        for &(u, v) in net.endpoints() {
            edges.push(EdgeRecord::new(
                nodes[u as usize].id.clone(),
                nodes[v as usize].id.clone(),
            ));
        }
        Self {
            directed: false,
            name: None,
            graph_attrs: BTreeMap::new(),
            nodes,
            edges,
        }
    }

    /// Convert to a [`DiNetwork<NodeRecord, EdgeRecord>`] using strict [`ImportOptions`].
    pub fn to_directed_network(
        &self,
    ) -> Result<(DiNetwork<NodeRecord, EdgeRecord>, Vec<String>), IoError> {
        self.to_directed_network_with_options(ImportOptions::strict())
    }

    /// Convert to a [`DiNetwork<NodeRecord, EdgeRecord>`] using the given [`ImportOptions`].
    ///
    /// Deduplication (when enabled) treats `(u, v)` and `(v, u)` as distinct directed arcs.
    pub fn to_directed_network_with_options(
        &self,
        options: ImportOptions,
    ) -> Result<(DiNetwork<NodeRecord, EdgeRecord>, Vec<String>), IoError> {
        let (records, ids, id_to_idx) = self.indexed_nodes()?;
        let mut links: Vec<(u32, u32, EdgeRecord)> = Vec::with_capacity(self.edges.len());
        let mut seen: HashSet<u64> = if options.deduplicate_edges {
            HashSet::with_capacity(self.edges.len())
        } else {
            HashSet::new()
        };

        for edge in &self.edges {
            let u = id_to_idx[&edge.source];
            let v = id_to_idx[&edge.target];
            if u == v {
                if options.allow_drop_self_loops {
                    continue;
                }
                return Err(IoError::Network(NetworkError::Loop(u)));
            }
            if options.deduplicate_edges {
                let packed = (u64::from(u) << 32) | u64::from(v);
                if !seen.insert(packed) {
                    continue;
                }
            }
            links.push((u, v, edge.clone()));
        }

        let net = DiNetwork::from_parts(records, links)?;
        Ok((net, ids))
    }

    /// Build a directed [`GraphData`] from a [`DiNetwork<N, E>`] with custom node and edge mappers.
    pub fn from_directed_network<N, E>(
        net: &DiNetwork<N, E>,
        mut node_attrs: impl FnMut(u32, &N) -> (String, BTreeMap<String, AttrValue>),
        mut edge_attrs: impl FnMut(u32, u32, &E) -> (Option<f64>, BTreeMap<String, AttrValue>),
    ) -> Self {
        let n = net.node_count();
        let m = net.edge_count();
        let mut nodes = Vec::with_capacity(n);
        let mut node_ids = Vec::with_capacity(n);
        for (i, payload) in net.nodes().iter().enumerate() {
            let (id, attrs) = node_attrs(i as u32, payload);
            node_ids.push(id.clone());
            nodes.push(NodeRecord { id, attrs });
        }

        let mut edges = Vec::with_capacity(m);
        for (&(u, v), payload) in net.endpoints().iter().zip(net.edges().iter()) {
            let (weight, attrs) = edge_attrs(u, v, payload);
            edges.push(EdgeRecord {
                source: node_ids[u as usize].clone(),
                target: node_ids[v as usize].clone(),
                weight,
                attrs,
            });
        }

        Self {
            directed: true,
            name: None,
            graph_attrs: BTreeMap::new(),
            nodes,
            edges,
        }
    }

    /// Build a directed [`GraphData`] from contiguous node count `n` and `(u, v, weight)` tuples.
    pub fn from_directed_edges(n: usize, edges: &[(u32, u32, Option<f64>)]) -> Self {
        let mut max_n = n;
        for &(u, v, _) in edges {
            max_n = max_n.max(u as usize + 1).max(v as usize + 1);
        }
        let mut nodes = Vec::with_capacity(max_n);
        for i in 0..max_n {
            nodes.push(NodeRecord::new(i.to_string()));
        }
        let mut out_edges = Vec::with_capacity(edges.len());
        for &(u, v, weight) in edges {
            out_edges.push(EdgeRecord {
                source: nodes[u as usize].id.clone(),
                target: nodes[v as usize].id.clone(),
                weight,
                attrs: BTreeMap::new(),
            });
        }
        Self {
            directed: true,
            name: None,
            graph_attrs: BTreeMap::new(),
            nodes,
            edges: out_edges,
        }
    }

    /// Collect all node IDs in deterministic order (declared nodes first, then any undeclared
    /// edge endpoints in first-seen order), without cloning attributes.
    pub(crate) fn canonical_node_index(&self) -> (Vec<&str>, HashMap<&str, usize>) {
        let mut ids: Vec<&str> = Vec::with_capacity(self.nodes.len());
        let mut map: HashMap<&str, usize> = HashMap::with_capacity(self.nodes.len());

        for node in &self.nodes {
            let s = node.id.as_str();
            if !map.contains_key(s) {
                let idx = ids.len();
                map.insert(s, idx);
                ids.push(s);
            }
        }
        for edge in &self.edges {
            for s in [edge.source.as_str(), edge.target.as_str()] {
                if !map.contains_key(s) {
                    let idx = ids.len();
                    map.insert(s, idx);
                    ids.push(s);
                }
            }
        }
        (ids, map)
    }
}
