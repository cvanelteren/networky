//! Community-ring (Circos/chord) and multipartite / bipartite parallel-column layouts.

use crate::geometry::{CompactGraph, Layout2D, Point2};
use networky::{Network, bipartite_coloring, degree, leiden};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Configuration for [`community_ring_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommunityRingOptions {
    /// Angular gap between adjacent communities as a fraction of the full circle (`0.0..0.5`).
    pub total_gap_fraction: f64,
    /// Circle radius.
    pub radius: f64,
}

impl Default for CommunityRingOptions {
    fn default() -> Self {
        Self {
            total_gap_fraction: 0.14,
            radius: 1.0,
        }
    }
}

/// Circos / Chord-style community ring layout: places Leiden communities on separated circular
/// arcs ordered greedily by inter-community edge weight so cross-cluster bridges stay short.
pub fn community_ring_layout<N, E>(
    net: &Network<N, E>,
    options: CommunityRingOptions,
) -> Layout2D {
    let n = net.node_count();
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    if n == 1 {
        return Layout2D {
            coords: vec![Point2::ZERO],
            iterations: 0,
            converged: true,
        };
    }

    let part = leiden(net);
    let c_count = part.community_count.max(1);
    let degs = degree(net);

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); c_count];
    for (u, &c) in part.membership.iter().enumerate() {
        members[c as usize].push(u);
    }

    // Count inter-community edges to order communities greedily around the ring.
    let mut cross: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c_count];
    let mut pair_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for &(u, v) in net.endpoints() {
        let cu = part.membership[u as usize] as usize;
        let cv = part.membership[v as usize] as usize;
        if cu != cv {
            let key = if cu < cv { (cu, cv) } else { (cv, cu) };
            *pair_counts.entry(key).or_insert(0) += 1;
        }
    }
    for ((a, b), w) in pair_counts {
        cross[a].push((b, w));
        cross[b].push((a, w));
    }

    let mut used = vec![false; c_count];
    let mut comm_order = Vec::with_capacity(c_count);
    // Start with the largest community.
    let start = (0..c_count)
        .max_by_key(|&c| (members[c].len(), usize::MAX - c))
        .unwrap_or(0);
    used[start] = true;
    comm_order.push(start);
    while comm_order.len() < c_count {
        let cur = *comm_order.last().unwrap();
        let mut next = None;
        let mut best_w = 0usize;
        for &(nbr, w) in &cross[cur] {
            if !used[nbr] && (w > best_w || (w == best_w && Some(nbr) < next)) {
                best_w = w;
                next = Some(nbr);
            }
        }
        let pick = next.unwrap_or_else(|| {
            (0..c_count)
                .filter(|&c| !used[c])
                .max_by_key(|&c| (members[c].len(), usize::MAX - c))
                .unwrap()
        });
        used[pick] = true;
        comm_order.push(pick);
    }

    // Sort members inside each community by degree descending (forming symmetric crests).
    for list in &mut members {
        list.sort_by(|&a, &b| degs[b].cmp(&degs[a]).then_with(|| a.cmp(&b)));
    }

    let gap_frac = if c_count <= 1 {
        0.0
    } else {
        options.total_gap_fraction.clamp(0.0, 0.45)
    };
    let gap_each = if c_count <= 1 {
        0.0
    } else {
        TAU * gap_frac / (c_count as f64)
    };
    let usable_angle = TAU - gap_each * (c_count as f64);
    let step_per_node = usable_angle / (n as f64);
    let r = options.radius.max(1e-3);

    let mut coords = vec![Point2::ZERO; n];
    let mut angle = 0.0_f64;
    for &c in &comm_order {
        for &u in &members[c] {
            let (s, cs) = angle.sin_cos();
            coords[u] = Point2::new(r * cs, r * s);
            angle += step_per_node;
        }
        angle += gap_each;
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// Configuration for [`multipartite_layout`] and [`bipartite_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultipartiteOptions {
    /// Horizontal spacing between columns.
    pub column_spacing: f64,
    /// Vertical spacing between nodes in the same column.
    pub node_spacing: f64,
    /// Number of alternating barycenter crossing-reduction sweeps.
    pub sweeps: usize,
}

impl Default for MultipartiteOptions {
    fn default() -> Self {
        Self {
            column_spacing: 2.2,
            node_spacing: 1.0,
            sweeps: 14,
        }
    }
}

/// Parallel-column multipartite layout with barycenter crossing minimization.
pub fn multipartite_layout<N, E>(
    net: &Network<N, E>,
    groups: &[usize],
    options: MultipartiteOptions,
) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    let n = graph.n;
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }

    let max_g = groups.iter().copied().max().unwrap_or(0);
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); max_g + 1];
    for u in 0..n {
        let g = groups.get(u).copied().unwrap_or(0).min(max_g);
        cols[g].push(u);
    }
    cols.retain(|c| !c.is_empty());
    let num_cols = cols.len();

    let mut node_col = vec![0usize; n];
    let mut pos_in_col = vec![0.0_f64; n];
    for (ci, col) in cols.iter().enumerate() {
        let len = col.len().max(1) as f64;
        for (ri, &u) in col.iter().enumerate() {
            node_col[u] = ci;
            pos_in_col[u] = (ri as f64 + 0.5) / len;
        }
    }

    for sweep in 0..options.sweeps {
        let iter_range: Vec<usize> = if sweep % 2 == 0 {
            (0..num_cols).collect()
        } else {
            (0..num_cols).rev().collect()
        };
        for ci in iter_range {
            let mut keyed: Vec<(f64, usize)> = cols[ci]
                .iter()
                .map(|&u| {
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for &v_u32 in graph.neighbors(u) {
                        let v = v_u32 as usize;
                        if node_col[v] != ci {
                            sum += pos_in_col[v];
                            cnt += 1;
                        }
                    }
                    let key = if cnt > 0 {
                        sum / (cnt as f64)
                    } else {
                        pos_in_col[u]
                    };
                    (key, u)
                })
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let len = keyed.len().max(1) as f64;
            for (ri, (_, u)) in keyed.into_iter().enumerate() {
                cols[ci][ri] = u;
                pos_in_col[u] = (ri as f64 + 0.5) / len;
            }
        }
    }

    let max_col_len = cols.iter().map(Vec::len).max().unwrap_or(1) as f64;
    let col_dx = options.column_spacing.max(0.2);
    let node_dy = options.node_spacing.max(0.1);
    let total_h = (max_col_len - 1.0).max(1.0) * node_dy;
    let mut coords = vec![Point2::ZERO; n];

    for (ci, col) in cols.iter().enumerate() {
        let x = (ci as f64 - 0.5 * (num_cols.saturating_sub(1) as f64)) * col_dx;
        let k = col.len();
        for (ri, &u) in col.iter().enumerate() {
            let y = if k <= 1 {
                0.0
            } else {
                0.5 * total_h - (ri as f64) * (total_h / ((k - 1) as f64))
            };
            coords[u] = Point2::new(x, y);
        }
    }

    Layout2D {
        coords,
        iterations: options.sweeps,
        converged: true,
    }
}

/// Bipartite 2-column layout (uses exact [`networky::bipartite_coloring`] when bipartite,
/// or falls back cleanly to a balanced Leiden split for non-bipartite graphs).
pub fn bipartite_layout<N, E>(net: &Network<N, E>, options: MultipartiteOptions) -> Layout2D {
    let groups: Vec<usize> = if let Some(colors) = bipartite_coloring(net) {
        colors.into_iter().map(usize::from).collect()
    } else {
        let part = leiden(net);
        part.membership.into_iter().map(|c| (c as usize) % 2).collect()
    };
    multipartite_layout(net, &groups, options)
}
