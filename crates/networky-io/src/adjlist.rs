use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{EdgeRecord, GraphData, NodeRecord};

const FMT: &str = "adjlist";

/// Options for reading NetworkX-compatible adjacency lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdjListOptions {
    /// Whether the parsed graph is directed.
    pub directed: bool,
}

/// Read an undirected NetworkX-style adjacency list (`source target1 target2 ...`, `#` comments).
pub fn read_adjlist<R: Read>(reader: R) -> Result<GraphData, IoError> {
    read_adjlist_with_options(reader, AdjListOptions::default())
}

/// Read a NetworkX-style adjacency list with custom [`AdjListOptions`].
pub fn read_adjlist_with_options<R: Read>(
    reader: R,
    options: AdjListOptions,
) -> Result<GraphData, IoError> {
    let mut buf_reader = BufReader::new(reader);
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    let mut data = GraphData::new(options.directed);
    let mut node_index: HashMap<String, u32> = HashMap::new();
    let mut seen_undirected: HashSet<u64> = HashSet::new();

    let mut intern_node = |id: &str, nodes: &mut Vec<NodeRecord>| -> u32 {
        if let Some(&idx) = node_index.get(id) {
            idx
        } else {
            let idx = nodes.len() as u32;
            let owned = id.to_owned();
            node_index.insert(owned.clone(), idx);
            nodes.push(NodeRecord::new(owned));
            idx
        }
    };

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
        let Some(source) = parts.next() else {
            continue;
        };
        let u = intern_node(source, &mut data.nodes);

        for target in parts {
            let v = intern_node(target, &mut data.nodes);
            if !options.directed {
                let (a, b) = (u.min(v), u.max(v));
                let key = (u64::from(a) << 32) | u64::from(b);
                if !seen_undirected.insert(key) {
                    continue;
                }
            }
            data.edges.push(EdgeRecord::new(source, target));
        }
    }

    Ok(data)
}

/// Read an adjacency list from a string slice.
pub fn read_adjlist_str(input: &str) -> Result<GraphData, IoError> {
    read_adjlist(input.as_bytes())
}

/// Write a [`GraphData`] in canonical NetworkX-compatible adjacency list format in `O(N + M)` time.
pub fn write_adjlist<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let (ids, id_map) = data.canonical_node_index();
    for &id in &ids {
        if id.is_empty() || id.contains('#') || id.chars().any(char::is_whitespace) {
            return Err(IoError::parse(
                FMT,
                0,
                format!(
                    "node ID '{id}' cannot be represented in adjacency list format (must be non-empty without whitespace or '#')"
                ),
            ));
        }
    }
    let n = ids.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for edge in &data.edges {
        let u = id_map[edge.source.as_str()];
        let v = id_map[edge.target.as_str()];
        adj[u].push(v);
        if !data.directed && u != v {
            adj[v].push(u);
        }
    }

    let mut out = BufWriter::new(writer);
    if data.directed {
        for (u, neighbors) in adj.iter().enumerate() {
            out.write_all(ids[u].as_bytes())?;
            for &v in neighbors {
                out.write_all(b" ")?;
                out.write_all(ids[v].as_bytes())?;
            }
            out.write_all(b"\n")?;
        }
    } else {
        // Match NetworkX `generate_adjlist`: each undirected edge emitted once under the earlier node.
        let mut emitted = vec![false; n];
        for (u, neighbors) in adj.iter().enumerate() {
            emitted[u] = true;
            out.write_all(ids[u].as_bytes())?;
            let mut written_in_row: HashSet<usize> = HashSet::new();
            for &v in neighbors {
                if (!emitted[v] || v == u) && written_in_row.insert(v) {
                    out.write_all(b" ")?;
                    out.write_all(ids[v].as_bytes())?;
                }
            }
            out.write_all(b"\n")?;
        }
    }

    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical adjacency list [`String`].
pub fn write_adjlist_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(data.nodes.len().saturating_mul(16) + data.edges.len() * 8);
    write_adjlist(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("adjlist output is always valid UTF-8"))
}
