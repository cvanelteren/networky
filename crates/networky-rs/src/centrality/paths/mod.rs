//! Dependency accumulation on the directed acyclic graph of shortest paths.

mod edge_brandes;
mod generic;
mod node_betweenness;
mod node_scratch;
#[cfg(test)]
mod tests;

use crate::centrality::{Error, distance::costs};
use crate::{CompactAdj, Network, Topology};
use edge_brandes::{edge_betweenness_unweighted, path_scores_unweighted};
use generic::accumulate_into;
use node_betweenness::betweenness_nodes_unweighted;

/// Which paths count towards a node's score. The default counts only interior
/// nodes and normalizes by all possible unordered pairs of other nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BetweennessOptions {
    pub normalized: bool,
    pub endpoints: bool,
}

impl Default for BetweennessOptions {
    fn default() -> Self {
        Self {
            normalized: true,
            endpoints: false,
        }
    }
}

/// Normalized Brandes betweenness using hop counts and excluding path endpoints.
/// Unreachable pairs contribute zero. Nodes in a two-node graph score zero.
pub fn betweenness_hops<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    betweenness_with(g, BetweennessOptions::default())
}

/// Node betweenness with explicit normalization and endpoint policy.
pub fn betweenness_with<N, E>(
    g: &Network<N, E>,
    options: BetweennessOptions,
) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::Nodes(options))
}

/// Normalized node betweenness with positive integer costs. Integer units keep
/// equal-length routes exactly comparable.
pub fn betweenness_by_distance<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    betweenness_by_distance_with(g, cost, BetweennessOptions::default())
}

/// Weighted node betweenness with an explicit endpoint and normalization policy.
pub fn betweenness_by_distance_with<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
    options: BetweennessOptions,
) -> Result<Vec<f64>, Error> {
    accumulate(g, Some(&costs(g.edges(), cost)?), Measure::Nodes(options))
}

/// Fraction of shortest paths crossing each edge, normalized by all unordered
/// node pairs. Scores are in the same order as [Network::endpoints].
pub fn edge_betweenness_hops<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::Edges)
}

/// Edge betweenness with positive integer path lengths.
pub fn edge_betweenness_by_distance<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    accumulate(g, Some(&costs(g.edges(), cost)?), Measure::Edges)
}

/// Scores for paths from a set of sources to a set of targets. The two sets
/// may overlap. The default in NetworkX for subsets is `normalized = false`
/// and counts each ordered path as half of an undirected pair.
#[derive(Clone, Copy, Debug)]
pub struct Pairs<'a> {
    pub sources: &'a [u32],
    pub targets: &'a [u32],
    pub normalized: bool,
}

/// Betweenness of interior nodes on paths between two node sets.
pub fn betweenness_subset<N, E>(g: &Network<N, E>, pairs: Pairs<'_>) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::Subset(pairs, false))
}

/// Edge betweenness between two node sets, using the NetworkX 3.5 subset rule.
/// At intermediate non-targets the dependency is shared equally by predecessor.
pub fn edge_betweenness_subset<N, E>(
    g: &Network<N, E>,
    pairs: Pairs<'_>,
) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::Subset(pairs, true))
}

/// Node betweenness between two node sets with positive integer path lengths.
pub fn betweenness_subset_by_distance<N, E>(
    g: &Network<N, E>,
    pairs: Pairs<'_>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    accumulate(
        g,
        Some(&costs(g.edges(), cost)?),
        Measure::Subset(pairs, false),
    )
}

/// Edge betweenness between two node sets with positive integer path lengths.
pub fn edge_betweenness_subset_by_distance<N, E>(
    g: &Network<N, E>,
    pairs: Pairs<'_>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    accumulate(
        g,
        Some(&costs(g.edges(), cost)?),
        Measure::Subset(pairs, true),
    )
}

/// Estimate normalized interior-node betweenness from distinct source IDs.
/// Draw sources uniformly without replacement, then save the actual IDs for
/// replay. NetworkX 3.5 excludes a sampled node's own turn from its denominator,
/// so at least two sources are required.
pub fn betweenness_sampled<N, E>(g: &Network<N, E>, sources: &[u32]) -> Result<Vec<f64>, Error> {
    if g.node_count() >= crate::centrality::sampled::COMPACT_SERIAL_MIN_NODES {
        crate::centrality::sampled::betweenness_sampled_compact(g, sources)
    } else {
        accumulate(g, None, Measure::Sample(sources))
    }
}

/// Sampled node betweenness with positive integer path lengths.
pub fn betweenness_sampled_by_distance<N, E>(
    g: &Network<N, E>,
    sources: &[u32],
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    accumulate(g, Some(&costs(g.edges(), cost)?), Measure::Sample(sources))
}

/// Percolation centrality with one nonnegative state per node, indexed by ID.
/// At least two nodes must have positive state so every denominator exists.
pub fn percolation<N, E>(g: &Network<N, E>, states: &[f64]) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::Percolation(states))
}

/// Percolation centrality using positive integer path lengths.
pub fn percolation_by_distance<N, E>(
    g: &Network<N, E>,
    states: &[f64],
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    accumulate(
        g,
        Some(&costs(g.edges(), cost)?),
        Measure::Percolation(states),
    )
}

/// Normalized Newman load, splitting credit equally among predecessors.
pub fn load_hops<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::Load)
}

/// Normalized load on minimum-cost paths. As in NetworkX 3.5, the presence
/// of the source as an immediate predecessor stops redistribution at that node.
pub fn load_by_distance<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    accumulate(g, Some(&costs(g.edges(), cost)?), Measure::Load)
}

/// Unnormalized Newman edge load. NetworkX gives both directions of an
/// undirected edge the same value. Here each edge ID occurs once.
pub fn edge_load<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    accumulate(g, None, Measure::EdgeLoad)
}

#[derive(Clone, Copy)]
enum Measure<'a> {
    Nodes(BetweennessOptions),
    Edges,
    Subset(Pairs<'a>, bool),
    Percolation(&'a [f64]),
    Sample(&'a [u32]),
    Load,
    EdgeLoad,
}

/// Four results sharing one shortest-path traversal per source. Node scores
/// follow IDs. Edge scores follow [Network::endpoints]. The two betweenness
/// measures are normalized and harmonic centrality is the raw sum.
#[derive(Clone, Debug, PartialEq)]
pub struct PathScores {
    pub closeness: Vec<f64>,
    pub harmonic: Vec<f64>,
    pub betweenness: Vec<f64>,
    pub edge_betweenness: Vec<f64>,
}

/// Compute closeness, harmonic and both betweenness measures in one pass.
pub fn path_scores<N, E>(g: &Network<N, E>) -> Result<PathScores, Error> {
    combined(g, None)
}

/// Compute four path scores using a single interpretation of edge length.
/// The cost callback runs once per edge.
pub fn path_scores_by_distance<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<PathScores, Error> {
    combined(g, Some(&costs(g.edges(), cost)?))
}

fn combined<N, E>(g: &Network<N, E>, lengths: Option<&[u32]>) -> Result<PathScores, Error> {
    let lengths = lengths.filter(|c| c.iter().any(|&x| x != 1));
    if lengths.is_none() {
        return path_scores_unweighted(g);
    }
    let n = g.node_count();
    let mut result = PathScores {
        closeness: vec![0.0; n],
        harmonic: vec![0.0; n],
        betweenness: Vec::new(),
        edge_betweenness: vec![0.0; g.edge_count()],
    };
    result.betweenness = accumulate_into(
        g,
        lengths,
        Measure::Nodes(BetweennessOptions::default()),
        Some(&mut result),
    )?;
    for v in &mut result.edge_betweenness {
        *v /= n as f64 * (n - 1) as f64;
    }
    Ok(result)
}

fn accumulate<N, E>(
    g: &Network<N, E>,
    lengths: Option<&[u32]>,
    measure: Measure<'_>,
) -> Result<Vec<f64>, Error> {
    let lengths = lengths.filter(|c| c.iter().any(|&x| x != 1));
    if lengths.is_none() {
        match measure {
            Measure::Nodes(options) => return betweenness_nodes_unweighted(g, options, None),
            Measure::Sample(sources) => {
                return betweenness_nodes_unweighted(
                    g,
                    BetweennessOptions::default(),
                    Some(sources),
                );
            }
            Measure::Edges => return edge_betweenness_unweighted(g),
            _ => {}
        }
    }
    accumulate_into(g, lengths, measure, None)
}

const UNVISITED: u32 = u32::MAX;

/// Compute the connected-component size of every node in one `O(n + m)` pass.
/// Knowing `component_size[s]` lets unweighted Brandes BFS halt as soon as all
/// nodes in `s`'s component are discovered and the penultimate layer finishes,
/// skipping all edge scans from the final BFS frontier (often 50-75% of edges).
fn component_sizes(adj: &CompactAdj<'_>) -> Vec<u32> {
    let n = adj.node_count();
    let mut sizes = vec![0u32; n];
    let mut queue = Vec::new();
    for start in 0..n {
        if sizes[start] != 0 {
            continue;
        }
        if adj.degree(start) == 0 {
            sizes[start] = 1;
            continue;
        }
        queue.clear();
        queue.push(start as u32);
        sizes[start] = 1;
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for &v_id in adj.neighbors(u) {
                let v = v_id as usize;
                if sizes[v] == 0 {
                    sizes[v] = 1;
                    queue.push(v_id);
                }
            }
        }
        let comp_len = queue.len() as u32;
        for &u_id in &queue {
            sizes[u_id as usize] = comp_len;
        }
    }
    sizes
}

fn component_sizes_topo(topo: &Topology) -> Vec<u32> {
    let n = topo.node_count();
    let mut sizes = vec![0u32; n];
    let mut queue = Vec::new();
    for start in 0..n {
        if sizes[start] != 0 {
            continue;
        }
        if topo.degree(start) == 0 {
            sizes[start] = 1;
            continue;
        }
        queue.clear();
        queue.push(start as u32);
        sizes[start] = 1;
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for link in topo.neighbors(u) {
                let v = link.node as usize;
                if sizes[v] == 0 {
                    sizes[v] = 1;
                    queue.push(link.node);
                }
            }
        }
        let comp_len = queue.len() as u32;
        for &u_id in &queue {
            sizes[u_id as usize] = comp_len;
        }
    }
    sizes
}

trait BrandesDist: Copy + PartialOrd + Eq {
    const UNVISITED: Self;
    const ZERO: Self;
    const ONE: Self;
    fn next(self) -> Self;
    fn as_u64(self) -> u64;
    fn as_f64(self) -> f64;
}

impl BrandesDist for u16 {
    const UNVISITED: Self = u16::MAX;
    const ZERO: Self = 0;
    const ONE: Self = 1;
    #[inline]
    fn next(self) -> Self {
        self + 1
    }
    #[inline]
    fn as_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}

impl BrandesDist for u32 {
    const UNVISITED: Self = u32::MAX;
    const ZERO: Self = 0;
    const ONE: Self = 1;
    #[inline]
    fn next(self) -> Self {
        self + 1
    }
    #[inline]
    fn as_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    fn as_f64(self) -> f64 {
        f64::from(self)
    }
}
