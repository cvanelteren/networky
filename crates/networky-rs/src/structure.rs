//! Whole-graph structure of undirected networks: components, density, triangles,
//! clustering, and hop-distance summaries.

use crate::{CentralityError, Network};

/// Connected components in order of their smallest node ID. Members ascend.
pub fn connected_components<N, E>(g: &Network<N, E>) -> Vec<Vec<u32>> {
    let mut seen = vec![false; g.node_count()];
    let mut components = Vec::new();
    for start in 0..g.node_count() as u32 {
        if seen[start as usize] {
            continue;
        }
        seen[start as usize] = true;
        let mut members = vec![start];
        let mut head = 0;
        while head < members.len() {
            for link in g.neighbors(members[head]).unwrap_or_default() {
                if !seen[link.node as usize] {
                    seen[link.node as usize] = true;
                    members.push(link.node);
                }
            }
            head += 1;
        }
        members.sort_unstable();
        components.push(members);
    }
    components
}

/// Fraction of possible edges that are present. Zero below two nodes.
pub fn density<N, E>(g: &Network<N, E>) -> f64 {
    let n = g.node_count() as f64;
    if n < 2.0 {
        return 0.0;
    }
    2.0 * g.edge_count() as f64 / (n * (n - 1.0))
}

/// Number of triangles through each node.
pub fn triangles<N, E>(g: &Network<N, E>) -> Vec<u64> {
    let mut twice = vec![0_u64; g.node_count()];
    for &(u, v) in g.endpoints() {
        let (a, b) = (
            g.neighbors(u).unwrap_or_default(),
            g.neighbors(v).unwrap_or_default(),
        );
        let (mut i, mut j, mut shared) = (0, 0, 0);
        while i < a.len() && j < b.len() {
            match a[i].node.cmp(&b[j].node) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    shared += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        // Each triangle at a node is met once per incident triangle edge, so twice.
        twice[u as usize] += shared;
        twice[v as usize] += shared;
    }
    twice.into_iter().map(|count| count / 2).collect()
}

fn neighbor_pairs(degree: usize) -> u64 {
    let d = degree as u64;
    d * d.saturating_sub(1) / 2
}

/// Local clustering coefficient of each node. Nodes with fewer than two neighbours
/// score zero.
pub fn clustering<N, E>(g: &Network<N, E>) -> Vec<f64> {
    triangles(g)
        .into_iter()
        .zip(g.rows())
        .map(|(count, row)| match neighbor_pairs(row.len()) {
            0 => 0.0,
            pairs => count as f64 / pairs as f64,
        })
        .collect()
}

/// Mean of [`clustering`] over all nodes. An empty graph scores zero.
pub fn average_clustering<N, E>(g: &Network<N, E>) -> f64 {
    if g.node_count() == 0 {
        return 0.0;
    }
    clustering(g).iter().sum::<f64>() / g.node_count() as f64
}

/// Global clustering: the fraction of connected node triples that close a triangle.
/// A graph without connected triples scores zero.
pub fn transitivity<N, E>(g: &Network<N, E>) -> f64 {
    let triples: u64 = g.rows().map(|row| neighbor_pairs(row.len())).sum();
    if triples == 0 {
        return 0.0;
    }
    // Summing over nodes counts every triangle three times, once per closed triple.
    triangles(g).iter().sum::<u64>() as f64 / triples as f64
}

/// Longest and mean shortest-path length of a connected network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HopSummary {
    pub diameter: u32,
    /// Mean over ordered pairs of distinct nodes. Zero for a singleton.
    pub average_path_length: f64,
}

/// Exact hop-distance summary by breadth-first search from every node, `O(n * m)`.
///
/// Returns [`CentralityError::EmptyGraph`] or [`CentralityError::Disconnected`] when the
/// quantities are undefined.
pub fn hop_summary<N, E>(g: &Network<N, E>) -> Result<HopSummary, CentralityError> {
    let n = g.node_count();
    if n == 0 {
        return Err(CentralityError::EmptyGraph);
    }
    let (mut diameter, mut total) = (0, 0_u64);
    let mut distance = vec![u32::MAX; n];
    let mut queue = Vec::with_capacity(n);
    for source in 0..n as u32 {
        distance.fill(u32::MAX);
        distance[source as usize] = 0;
        queue.clear();
        queue.push(source);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let next = distance[u as usize] + 1;
            for link in g.neighbors(u).unwrap_or_default() {
                let slot = &mut distance[link.node as usize];
                if *slot == u32::MAX {
                    *slot = next;
                    total += u64::from(next);
                    diameter = diameter.max(next);
                    queue.push(link.node);
                }
            }
        }
        if queue.len() < n {
            return Err(CentralityError::Disconnected);
        }
    }
    let pairs = n as f64 * (n as f64 - 1.0);
    Ok(HopSummary {
        diameter,
        average_path_length: if n == 1 { 0.0 } else { total as f64 / pairs },
    })
}
