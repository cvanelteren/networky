//! Geometric 2D layouts: Poincaré hyperbolic disk, concentric score rings,
//! 3-axis Hive Plot, Archimedean/Fermat spiral, and 1D arc axis.

use crate::geometry::{CompactGraph, Layout2D, Point2};
use crate::spectral::fiedler_vector;
use crate::structured::CircularOrder;
use networky::{Network, degree, leiden};
use std::collections::VecDeque;
use std::f64::consts::TAU;

/// Hyperbolic Poincaré Disk ($\mathbb{H}^2$) radial tree embedding.
///
/// Embeds a BFS spanning tree from `root` into hyperbolic polar coordinates where depth `d`
/// maps to Euclidean radius `tanh(0.45 * d)` strictly inside the unit disk, giving exponentially
/// expanding space toward the boundary for deep trees and hubs.
pub fn hyperbolic_poincare_layout<N, E>(net: &Network<N, E>, root: u32) -> Layout2D {
    let graph = CompactGraph::from_network(net);
    let n = graph.n;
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

    let root = (root as usize).min(n - 1);
    let mut visited = vec![false; n];
    let mut children = vec![Vec::<usize>::new(); n];
    let mut depth = vec![0usize; n];
    let mut order = Vec::with_capacity(n);
    let mut roots = Vec::new();

    for start_candidate in std::iter::once(root).chain(0..n) {
        if visited[start_candidate] {
            continue;
        }
        roots.push(start_candidate);
        let mut q = VecDeque::new();
        visited[start_candidate] = true;
        q.push_back(start_candidate);
        while let Some(u) = q.pop_front() {
            order.push(u);
            for &v_u32 in graph.neighbors(u) {
                let v = v_u32 as usize;
                if !visited[v] {
                    visited[v] = true;
                    depth[v] = depth[u] + 1;
                    children[u].push(v);
                    q.push_back(v);
                }
            }
        }
    }

    let mut subtree = vec![1usize; n];
    for &u in order.iter().rev() {
        let mut sum = 1usize;
        for &ch in &children[u] {
            sum += subtree[ch];
        }
        subtree[u] = sum;
    }

    let max_depth = depth.iter().copied().max().unwrap_or(1).max(1);
    // Choose hyperbolic radial step so deepest layer sits cleanly around r ≈ 0.92.
    let hyp_step = (3.2 / max_depth as f64).clamp(0.28, 0.85);
    let mut coords = vec![Point2::ZERO; n];

    let mut place_tree = |r_node: usize, a_start: f64, a_end: f64, base_depth: usize| {
        let mut stack = vec![(r_node, a_start, a_end)];
        while let Some((u, s, e)) = stack.pop() {
            let d = depth[u] + base_depth;
            let rad = if d == 0 {
                0.0
            } else {
                (0.5 * hyp_step * (d as f64)).tanh().min(0.96)
            };
            let mid = 0.5 * (s + e);
            let (sn, cs) = mid.sin_cos();
            coords[u] = Point2::new(rad * cs, rad * sn);

            let total_w: usize = children[u].iter().map(|&c| subtree[c]).sum();
            if total_w == 0 {
                continue;
            }
            let mut cur = s;
            let span = e - s;
            for &ch in &children[u] {
                let frac = (subtree[ch] as f64) / (total_w as f64);
                let next = cur + span * frac;
                stack.push((ch, cur, next));
                cur = next;
            }
        }
    };

    if roots.len() == 1 {
        place_tree(roots[0], 0.0, TAU, 0);
    } else {
        let total: usize = roots.iter().map(|&r| subtree[r]).sum();
        let mut cur = 0.0;
        for &r_node in &roots {
            let frac = (subtree[r_node] as f64) / (total.max(1) as f64);
            let next = cur + TAU * frac;
            place_tree(r_node, cur, next, 1);
            cur = next;
        }
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// Configuration for [`concentric_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConcentricOptions {
    /// Number of concentric rings (`>= 2`).
    pub rings: usize,
    /// Radius of the first ring around the center.
    pub inner_radius: f64,
    /// Radial spacing between consecutive rings.
    pub ring_spacing: f64,
}

impl Default for ConcentricOptions {
    fn default() -> Self {
        Self {
            rings: 6,
            inner_radius: 0.45,
            ring_spacing: 0.55,
        }
    }
}

/// Concentric score-ranked layout: places highest-scoring nodes (e.g., PageRank, degree,
/// collective influence) near the center and orders each outer ring by the circular mean angle
/// of its already-placed inner neighbors.
pub fn concentric_layout<N, E>(
    net: &Network<N, E>,
    scores: &[f64],
    options: ConcentricOptions,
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
    if n == 1 {
        return Layout2D {
            coords: vec![Point2::ZERO],
            iterations: 0,
            converged: true,
        };
    }

    let mut ranked: Vec<usize> = (0..n).collect();
    ranked.sort_by(|&a, &b| {
        let sa = scores.get(a).copied().unwrap_or(0.0);
        let sb = scores.get(b).copied().unwrap_or(0.0);
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });

    let num_rings = options.rings.clamp(2, n);
    // Assign growing ring capacities proportional to ring circumference (1, 6, 12, 18, ...).
    let mut shells: Vec<Vec<usize>> = vec![Vec::new(); num_rings];
    let weights: Vec<f64> = (0..num_rings)
        .map(|r| if r == 0 { 1.0 } else { (r as f64) * 3.0 })
        .collect();
    let total_w: f64 = weights.iter().sum();
    let mut cursor = 0usize;
    for (r, &w) in weights.iter().enumerate() {
        let take = if r + 1 == num_rings {
            n.saturating_sub(cursor)
        } else {
            ((w / total_w) * (n as f64)).round().max(1.0) as usize
        };
        let end = (cursor + take).min(n);
        shells[r].extend_from_slice(&ranked[cursor..end]);
        cursor = end;
        if cursor >= n {
            break;
        }
    }

    let mut coords = vec![Point2::ZERO; n];
    let mut placed = vec![false; n];
    let mut angles = vec![0.0_f64; n];
    let inner_r = options.inner_radius.max(0.1);
    let step_r = options.ring_spacing.max(0.1);

    let mut ring_idx = 0usize;
    for shell in &mut shells {
        if shell.is_empty() {
            continue;
        }
        if ring_idx == 0 && shell.len() == 1 {
            let u = shell[0];
            coords[u] = Point2::ZERO;
            placed[u] = true;
            angles[u] = 0.0;
            ring_idx += 1;
            continue;
        }
        if ring_idx > 0 {
            let mut keyed: Vec<(f64, usize)> = shell
                .iter()
                .map(|&u| {
                    let mut sum_s = 0.0;
                    let mut sum_c = 0.0;
                    let mut cnt = 0usize;
                    for &v_u32 in graph.neighbors(u) {
                        let v = v_u32 as usize;
                        if placed[v] {
                            let (s, c) = angles[v].sin_cos();
                            sum_s += s;
                            sum_c += c;
                            cnt += 1;
                        }
                    }
                    let a = if cnt > 0 && (sum_s * sum_s + sum_c * sum_c) > 1e-12 {
                        let raw = sum_s.atan2(sum_c);
                        if raw < 0.0 { raw + TAU } else { raw }
                    } else {
                        TAU * (u as f64) / (n as f64)
                    };
                    (a, u)
                })
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (dst, (_, u)) in shell.iter_mut().zip(keyed) {
                *dst = u;
            }
        }

        let rad = inner_r + (ring_idx as f64) * step_r;
        let k = shell.len();
        let phase = if k > 1 {
            0.5 * TAU * ((ring_idx % 2) as f64) / (k as f64)
        } else {
            0.0
        };
        for (i, &u) in shell.iter().enumerate() {
            let a = (TAU * (i as f64) / (k as f64) + phase) % TAU;
            let (s, c) = a.sin_cos();
            coords[u] = Point2::new(rad * c, rad * s);
            placed[u] = true;
            angles[u] = a;
        }
        ring_idx += 1;
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// 3-axis Krzywinski Hive Plot layout: assigns nodes to 3 radial axes (`0°`, `120°`, `240°`)
/// by `axes` (or 3 Leiden/degree tiers when `None`) and spaces nodes radially along each axis
/// by `scores`.
pub fn hive_plot_layout<N, E>(
    net: &Network<N, E>,
    axes: Option<&[usize]>,
    scores: &[f64],
) -> Layout2D {
    let n = net.node_count();
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }

    let fallback_axes: Vec<usize> = if axes.is_none() {
        let part = leiden(net);
        if part.community_count >= 3 {
            part.membership.into_iter().map(|c| (c as usize) % 3).collect()
        } else {
            let mut ranked: Vec<usize> = (0..n).collect();
            ranked.sort_by(|&a, &b| {
                scores
                    .get(a)
                    .copied()
                    .unwrap_or(0.0)
                    .total_cmp(&scores.get(b).copied().unwrap_or(0.0))
                    .then_with(|| a.cmp(&b))
            });
            let mut out = vec![0usize; n];
            for (rank, &u) in ranked.iter().enumerate() {
                out[u] = (rank * 3) / n.max(1);
            }
            out
        }
    } else {
        Vec::new()
    };
    let axis_ids = axes.unwrap_or(&fallback_axes);

    let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for u in 0..n {
        let a = axis_ids.get(u).copied().unwrap_or(0) % 3;
        buckets[a].push(u);
    }

    let mut coords = vec![Point2::ZERO; n];
    let base_angles = [
        -std::f64::consts::FRAC_PI_2,
        -std::f64::consts::FRAC_PI_2 + TAU / 3.0,
        -std::f64::consts::FRAC_PI_2 + 2.0 * TAU / 3.0,
    ];

    for (ai, bucket) in buckets.iter_mut().enumerate() {
        bucket.sort_by(|&a, &b| {
            scores
                .get(a)
                .copied()
                .unwrap_or(0.0)
                .total_cmp(&scores.get(b).copied().unwrap_or(0.0))
                .then_with(|| a.cmp(&b))
        });
        let (s, c) = base_angles[ai].sin_cos();
        let k = bucket.len();
        for (idx, &u) in bucket.iter().enumerate() {
            let t = if k <= 1 {
                0.5
            } else {
                (idx as f64) / ((k - 1) as f64)
            };
            let r = 0.22 + 0.78 * t;
            coords[u] = Point2::new(r * c, r * s);
        }
    }

    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

fn node_linear_order<N, E>(net: &Network<N, E>, order: CircularOrder) -> Vec<usize> {
    let graph = CompactGraph::from_network(net);
    let n = graph.n;
    match order {
        CircularOrder::NodeId => (0..n).collect(),
        CircularOrder::Bfs { start } => {
            let mut visited = vec![false; n];
            let mut out = Vec::with_capacity(n);
            let mut q = VecDeque::new();
            let first = (start as usize).min(n.saturating_sub(1));
            for s in std::iter::once(first).chain(0..n) {
                if visited[s] {
                    continue;
                }
                visited[s] = true;
                q.push_back(s);
                while let Some(u) = q.pop_front() {
                    out.push(u);
                    for &v_u32 in graph.neighbors(u) {
                        let v = v_u32 as usize;
                        if !visited[v] {
                            visited[v] = true;
                            q.push_back(v);
                        }
                    }
                }
            }
            out
        }
        CircularOrder::Degree => {
            let degs = degree(net);
            let mut out: Vec<usize> = (0..n).collect();
            out.sort_by(|&a, &b| degs[b].cmp(&degs[a]).then_with(|| a.cmp(&b)));
            out
        }
        CircularOrder::Spectral => {
            let comps = graph.connected_components();
            let mut out = Vec::with_capacity(n);
            let mut local_id = vec![u32::MAX; n];
            for comp in &comps {
                if comp.len() <= 2 {
                    out.extend(comp.iter().copied());
                    continue;
                }
                let sub = graph.induced_subgraph_with_scratch(comp, &mut local_id);
                let fv = fiedler_vector(&sub, 42);
                let mut keyed: Vec<(f64, usize)> = comp
                    .iter()
                    .enumerate()
                    .map(|(li, &u)| (fv[li], u))
                    .collect();
                keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                out.extend(keyed.into_iter().map(|(_, u)| u));
            }
            out
        }
    }
}

/// Archimedean / Fermat spiral layout ordered by `order`.
pub fn spiral_layout<N, E>(net: &Network<N, E>, order: CircularOrder) -> Layout2D {
    let n = net.node_count();
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    let seq = node_linear_order(net, order);
    let mut coords = vec![Point2::ZERO; n];
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    for (rank, &u) in seq.iter().enumerate() {
        let r = ((rank + 1) as f64 / (n as f64)).sqrt();
        let theta = (rank as f64) * golden_angle;
        let (s, c) = theta.sin_cos();
        coords[u] = Point2::new(r * c, r * s);
    }
    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}

/// 1D linear axis layout for arc diagrams, ordered by `order` (Spectral, BFS, or NodeId).
pub fn arc_layout<N, E>(net: &Network<N, E>, order: CircularOrder) -> Layout2D {
    let n = net.node_count();
    if n == 0 {
        return Layout2D {
            coords: Vec::new(),
            iterations: 0,
            converged: true,
        };
    }
    let seq = node_linear_order(net, order);
    let mut coords = vec![Point2::ZERO; n];
    let denom = (n.saturating_sub(1)).max(1) as f64;
    for (rank, &u) in seq.iter().enumerate() {
        let x = -1.0 + 2.0 * (rank as f64) / denom;
        coords[u] = Point2::new(x, 0.0);
    }
    Layout2D {
        coords,
        iterations: 1,
        converged: true,
    }
}
