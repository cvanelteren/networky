//! Exact linear-time shortcuts for networks with unique paths.
//!
//! A parent-first traversal and subtree sizes suffice. Stop at the first
//! non-tree edge and let the caller use the general shortest-path routines.
use crate::Network;

pub(crate) enum Score<'a> {
    Closeness(Option<&'a [u32]>),
    Nodes { normalized: bool, endpoints: bool },
    Sampled { sources: &'a [bool], count: usize },
    Edges,
    EdgeLoad,
}

#[derive(Clone, Copy)]
struct Branch {
    parent: u32,
    edge: u32,
    size: u32,
}

pub(crate) fn scores<N, E>(g: &Network<N, E>, kind: Score<'_>) -> Option<Vec<f64>> {
    scores_into(g, kind, &mut [])
}

/// When preparing an unweighted closeness index, also retain exact distance
/// sums for later bridge joins and cuts. All other callers pass an empty slice.
pub(crate) fn scores_into<N, E>(
    g: &Network<N, E>,
    kind: Score<'_>,
    totals: &mut [u64],
) -> Option<Vec<f64>> {
    let n = g.node_count();
    if g.edge_count() >= n {
        return None;
    }
    let edge_output = matches!(kind, Score::Edges | Score::EdgeLoad);
    let mut scores = vec![0.0; if edge_output { g.edge_count() } else { n }];
    let mut tree = vec![
        Branch {
            parent: u32::MAX,
            edge: u32::MAX,
            size: 1
        };
        n
    ];
    let mut order = Vec::new();
    let mut samples = match kind {
        Score::Sampled { sources, .. } => sources.iter().map(|&v| u32::from(v)).collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    let mut sums = if matches!(kind, Score::Closeness(_)) {
        vec![0u128; n]
    } else {
        Vec::new()
    };
    for root in 0..n {
        if tree[root].parent != u32::MAX {
            continue;
        }
        tree[root].parent = root as u32;
        order.clear();
        order.push(root);
        let mut next = 0;
        while next < order.len() {
            let u = order[next];
            next += 1;
            for link in g.neighbors(u as u32).unwrap() {
                if link.node == tree[u].parent {
                    continue;
                }
                let v = link.node as usize;
                if tree[v].parent != u32::MAX {
                    return None;
                }
                tree[v].parent = u as u32;
                tree[v].edge = link.edge;
                order.push(v);
            }
        }
        let count = order.len();
        if count <= 1 {
            continue;
        }
        for &u in order[1..].iter().rev() {
            let branch = tree[u];
            tree[branch.parent as usize].size += branch.size;
            if !samples.is_empty() {
                samples[branch.parent as usize] += samples[u];
            }
        }
        match kind {
            Score::Closeness(lengths) => {
                let length = |v: usize| {
                    lengths.map_or(1u128, |cost| u128::from(cost[tree[v].edge as usize]))
                };
                // Each edge contributes once for every node beneath it.
                sums[root] = order[1..]
                    .iter()
                    .map(|&v| u128::from(tree[v].size) * length(v))
                    .sum();
                let peers = (count - 1) as f64;
                let scale = peers / (n - 1) as f64;
                scores[root] = peers / sums[root] as f64 * scale;
                for &v in &order[1..] {
                    let branch = tree[v];
                    // Reroot across the parent edge. Descendants get closer,
                    // while every other node is one edge farther away.
                    sums[v] = sums[branch.parent as usize] + length(v) * count as u128
                        - 2 * length(v) * u128::from(branch.size);
                    scores[v] = peers / sums[v] as f64 * scale;
                }
                if !totals.is_empty() {
                    debug_assert!(lengths.is_none());
                    for &v in &order {
                        totals[v] = sums[v] as u64;
                    }
                }
            }
            Score::Sampled { sources, count: k } => {
                if n <= 2 {
                    continue;
                }
                // Each branch contributes paths from its sampled sources
                // to all peers outside that branch other than the vertex.
                for &v in &order {
                    let peers = (count - 1) as u64;
                    let above = count as u64 - u64::from(tree[v].size);
                    let mut paths = u64::from(samples[root] - samples[v]) * (peers - above);
                    for link in g.neighbors(v as u32).unwrap() {
                        if link.node != tree[v].parent {
                            let child = link.node as usize;
                            paths +=
                                u64::from(samples[child]) * (peers - u64::from(tree[child].size));
                        }
                    }
                    let denominator = (k - usize::from(sources[v])) as f64 * (n - 2) as f64;
                    scores[v] = paths as f64 / denominator;
                }
            }
            Score::Nodes {
                normalized,
                endpoints,
            } => {
                let divisor = if !normalized {
                    2.0
                } else if endpoints {
                    n as f64 * (n - 1) as f64
                } else {
                    (n - 1) as f64 * n.saturating_sub(2) as f64
                };
                if divisor == 0.0 {
                    continue;
                }
                for &v in &order {
                    // Ordered pairs in different components after removing v.
                    let above = count as u64 - u64::from(tree[v].size);
                    let peers = (count - 1) as u64;
                    let mut paths = peers * peers - above * above;
                    for link in g.neighbors(v as u32).unwrap() {
                        if link.node != tree[v].parent {
                            paths -= u64::from(tree[link.node as usize].size).pow(2);
                        }
                    }
                    if endpoints {
                        paths += 2 * peers;
                    }
                    scores[v] = paths as f64 / divisor;
                }
            }
            Score::Edges | Score::EdgeLoad => {
                for &v in &order[1..] {
                    let branch = tree[v];
                    let side = u64::from(branch.size);
                    let paths = 2 * side * (count as u64 - side);
                    scores[branch.edge as usize] = if matches!(kind, Score::EdgeLoad) {
                        (paths + (n - count) as u64) as f64
                    } else {
                        paths as f64 / (n as f64 * (n - 1) as f64)
                    };
                }
            }
        }
    }
    Some(scores)
}
